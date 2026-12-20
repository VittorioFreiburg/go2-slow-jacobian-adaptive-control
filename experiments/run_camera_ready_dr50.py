"""
E1: Pre-Registered N=50 Domain-Randomized ROS 2 Loopback Suite.

Self-contained (zero matplotlib imports).
Reads locked 50-seed roster from results/camera_ready_protocol_prereg.json
and frozen Adam/RLS hyperparameters from results/camera_ready_baselines.json.
Runs 12 main single-trajectory controllers + 5 DR ablations x 50 seeds = 850 trials.

Computes:
  - Survival k/50 & k/N_P3_reach with 95% exact Clopper-Pearson CIs
  - Per-terrain survival breakdown (15 compliant / 15 rigid / 10 slippery / 10 yielding)
  - Pre-fall & full-episode mean +/- SD, median [IQR], 95% percentile bootstrap CIs (10,000 resamples, seed 2027)
  - Exact two-sided McNemar test matrix on shared seeds
  - Two-sided Wilcoxon signed-rank test matrices on paired pre-fall RMSE, chattering, and t_P3

Writes results/dr50_camera_ready_results.json.
"""

import json
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.stats import binomtest, wilcoxon

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.bridges import ROS2BridgeConfig, UnitreeGo2ROS2Bridge
from src.learners import MLPCompensator, ReplaySample, SlowJacobianLearner
from src.plants import UnitreeGo2MuJoCoPlant

CACHE_SCHEMA_VERSION = "v3_shared_p1_lagF_kdcT_eta168"


class AblatedSlowJacobianLearner(SlowJacobianLearner):
    """Subclass supporting Mode 2 zero_secant / kinematic_only ablations cleanly."""

    def __init__(self, *args, mode2_variant: str = "full", **kwargs):
        super().__init__(*args, **kwargs)
        self.mode2_variant = mode2_variant

    def step_adaptation(
        self,
        x: np.ndarray,
        u: np.ndarray,
        e: np.ndarray,
        regime: int,
        step_idx: int,
        nominal_jacobians: Optional[
            Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        ] = None,
        adapt_enabled: bool = True,
    ) -> Dict[str, float]:
        if self.step_rule != "mode2_secant" or self.mode2_variant == "full":
            return super().step_adaptation(
                x, u, e, regime, step_idx, nominal_jacobians, adapt_enabled
            )

        if self.prev_regime is not None and regime != self.prev_regime:
            self.S_k = self.contact_damping * self.S_k
        self.prev_regime = regime

        S_curr, de_dx = self.propagate_sensitivity(x, u, nominal_jacobians)
        K_dc = self._compute_dc_gain(nominal_jacobians)
        if K_dc is not None:
            self._last_K_dc = K_dc

        g_curr = self.comp.forward(x, self.theta)
        sample = ReplaySample(
            x=x.copy(), u=u.copy(), e=e.copy(), g_old=g_curr.copy(),
            S=S_curr, de_dx=de_dx, regime=regime, step_idx=step_idx,
        )
        self.buffer.add(sample)
        self._last_live_sample = (x.copy(), e.copy())

        H_geom_unreg, H_hat, CRB_hat, G_buf = self.compute_buffer_operators(
            self.theta, K_dc=K_dc, compute_geom=True, compute_hessian=True, compute_crb=True
        )
        CRB_sym = 0.5 * (CRB_hat + CRB_hat.T)
        G_hat = G_buf
        H_sym = 0.5 * (H_hat + H_hat.T)
        J_total_sym = H_sym + CRB_sym

        sv = np.linalg.svd(H_geom_unreg, compute_uv=False)
        num_rank = int(np.sum(sv > 0.022 * max(float(sv[0]), 1e-8)))

        if len(self.theta_history) < 3:
            for _ in range(4):
                lam_max_H_pi, self.v_power = self.power_iteration_1step(H_sym, self.v_power)
                lam_max_J_pi, self.v_power_total = self.power_iteration_1step(J_total_sym, self.v_power_total)
        else:
            lam_max_H_pi, self.v_power = self.power_iteration_1step(H_sym, self.v_power)
            lam_max_J_pi, self.v_power_total = self.power_iteration_1step(J_total_sym, self.v_power_total)

        lam_H_est = lam_max_H_pi
        lam_J_est = lam_max_J_pi

        self.theta_history.append(self.theta.copy())
        self.grad_history.append(G_hat.copy())
        if len(self.theta_history) > (self.secant_window_tau + 4):
            self.theta_history.pop(0)
            self.grad_history.pop(0)

        norm_d_theta = 0.0
        if len(self.theta_history) > self.secant_window_tau:
            d_theta = self.theta - self.theta_history[-self.secant_window_tau - 1]
            norm_d_theta = float(np.linalg.norm(d_theta))
            self.gamma_fb_ema = self.secant_beta_ema * self.gamma_fb_ema

        omega_k = float(np.exp(-(norm_d_theta ** 2) / (self.secant_sigma_theta ** 2)))
        delta_lambda_kin = self.kinematic_lower_bound_gain * max(0.0, lam_J_est - lam_H_est)
        self.gamma_fb_ema = max(self.gamma_fb_ema, self.kinematic_clamp_factor * delta_lambda_kin)

        if self.mode2_variant == "zero_secant":
            L_mode2 = lam_H_est + (1.0 - omega_k) * self.gamma_fb_ema + omega_k * delta_lambda_kin
        elif self.mode2_variant == "kinematic_only":
            L_mode2 = lam_H_est + delta_lambda_kin
        else:
            raise ValueError(self.mode2_variant)

        delta_k = 0.0
        if adapt_enabled:
            delta_k = self.eta / max(L_mode2, 1e-6)
            update_vec = delta_k * G_hat
            self.theta_prev_2 = self.theta_prev_1.copy()
            self.theta_prev_1 = self.theta.copy()
            self.theta = self.theta - update_vec
            th_norm = float(np.linalg.norm(self.theta))
            if th_norm > 20.0:
                self.theta = self.theta * (20.0 / th_norm)
            self.theta_bar = self.theta.copy()
        else:
            self.theta_prev_2 = self.theta_prev_1.copy()
            self.theta_prev_1 = self.theta.copy()
            self.theta_bar = self.theta.copy()

        return {
            "delta_k": float(delta_k),
            "L_mode2": float(L_mode2),
            "num_rank_H": float(num_rank),
        }


def _run_one_dr_trial(job: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    ctrl = job["controller"]
    mode = job["mode"]
    seed = int(job["seed"])
    terrain = str(job["terrain"])
    payload = float(job["payload"])
    bsize = int(job.get("buffer_size", 32))
    strat = bool(job.get("stratified", True))
    eta = float(job.get("eta", 1.68))
    fixed_step = float(job.get("fixed_step_size", 0.045))
    kappa = float(job.get("kappa_norm_bound", 0.42))
    mode2_var = str(job.get("mode2_variant", "full"))
    adam_lr = float(job.get("adam_lr", 0.05))
    rls_gamma = float(job.get("rls_gamma", 0.99))
    rls_alpha = float(job.get("rls_alpha", 0.5))
    rls_init_p = float(job.get("rls_init_p", 1.0))

    is_fixed_nominal = mode == "fixed_nominal"
    learner_mode_cfg = "fixed_clipping" if is_fixed_nominal else mode
    provide_nom_jacs = mode != "slow_jacobian_mode2"

    bridge_cfg = ROS2BridgeConfig(
        control_rate_hz=100.0,
        learner_mode=learner_mode_cfg,
        buffer_size=bsize,
        num_regimes=4,
        eta=eta,
        damping_lambda=0.08,
        use_isaac_nominal_jacobians=provide_nom_jacs,
    )
    sim_plant = UnitreeGo2MuJoCoPlant(
        dt=0.01,
        sim_dt=0.002,
        process_noise_std=0.0018,
        provide_nominal_jacobians=True,
        payload_mass=payload,
        terrain_type=terrain,
        seed=seed,
    )
    plant = UnitreeGo2ROS2Bridge(config=bridge_cfg, sim_plant=sim_plant, seed=seed)

    comp = MLPCompensator(state_dim=12, control_dim=6, hidden_dim=10, seed=101)
    cal_lrn = SlowJacobianLearner(
        compensator=comp, state_dim=12, control_dim=6,
        mode="slow_jacobian_mode1", buffer_size=32, num_regimes=4, stratified=True,
        eta=1.68, damping_lambda=0.08, kappa_norm_bound=0.42,
        use_kdc_metric=True, use_lag_compensation=False, seed=seed + 5,
    )
    learner = AblatedSlowJacobianLearner(
        compensator=comp, state_dim=12, control_dim=6,
        mode=learner_mode_cfg, buffer_size=bsize, num_regimes=4, stratified=strat,
        eta=eta, damping_lambda=0.08, kappa_norm_bound=kappa,
        fixed_step_size=fixed_step, clip_threshold=0.50,
        use_kdc_metric=True, use_lag_compensation=False,
        adam_lr=adam_lr, rls_gamma=rls_gamma, rls_alpha=rls_alpha, rls_init_p=rls_init_p,
        seed=seed + 5, mode2_variant=mode2_var,
    )

    x = plant.reset()
    total_steps = 2600
    phase1_end, phase2_end = 350, 700
    tau12_prev = np.zeros(12, dtype=float)
    track_err = np.zeros(total_steps, dtype=float)
    torque_rate = np.zeros(total_steps, dtype=float)
    comp_tau12_hist = np.zeros((total_steps, 12), dtype=float)
    rank_arr = np.zeros(total_steps, dtype=float)
    fell_step = -1

    for k in range(total_steps):
        if k < phase1_end:
            sim_plant.set_deployment_mismatch(False)
            adapt_active = False
        elif k < phase2_end:
            sim_plant.set_deployment_mismatch(True)
            adapt_active = False
        else:
            sim_plant.set_deployment_mismatch(True)
            adapt_active = not is_fixed_nominal

        x_ref = plant.get_reference(k)
        u_base = plant.compute_base_control(x, x_ref)
        g_val = np.zeros(6, dtype=float) if is_fixed_nominal else learner.predict_compensator(x)
        u = u_base - g_val

        x_next = plant.step(x, u)
        if not np.all(np.isfinite(x_next)):
            if fell_step < 0:
                fell_step = k
            fallback_err = float(track_err[k - 1]) if k > 0 and np.isfinite(track_err[k - 1]) else 5.0
            track_err[k:] = fallback_err
            break
        e = plant.compute_residual_error(x, x_next, u, x_ref)
        regime = plant.get_regime_label(x)

        if k < phase1_end:
            j_nom = sim_plant.get_nominal_jacobians(x, u)
            info = learner.step_adaptation(
                x=x, u=u, e=e, regime=regime, step_idx=k,
                nominal_jacobians=(j_nom if provide_nom_jacs else None),
                adapt_enabled=False,
            )
            if not is_fixed_nominal:
                cal_lrn.step_adaptation(
                    x=x, u=u, e=e, regime=regime, step_idx=k,
                    nominal_jacobians=j_nom, adapt_enabled=True,
                )
                learner.theta = cal_lrn.theta.copy()
                learner.theta_bar = cal_lrn.theta.copy()
                learner.theta_prev_1 = cal_lrn.theta_prev_1.copy()
                learner.theta_prev_2 = cal_lrn.theta_prev_2.copy()
                if provide_nom_jacs:
                    learner.S_k = cal_lrn.S_k.copy()
        else:
            jacs = plant.get_nominal_jacobians(x, u)
            info = learner.step_adaptation(
                x=x, u=u, e=e, regime=regime, step_idx=k,
                nominal_jacobians=jacs, adapt_enabled=adapt_active,
            )

        tau12_eff = sim_plant.last_tau12.copy()
        torque_rate[k] = float(np.linalg.norm(tau12_eff - tau12_prev) / plant.dt)
        tau12_prev = tau12_eff
        track_err[k] = float(np.linalg.norm(x[:6] - x_ref[:6]))
        comp_tau12_hist[k] = sim_plant.last_comp_tau12.copy()
        rank_arr[k] = float(info["num_rank_H"])
        if sim_plant.is_fallen() and fell_step < 0:
            fell_step = k
        x = x_next

    p3 = np.arange(phase2_end, total_steps)
    hold = np.arange(1250, 1601)
    d2_full = 0.25 * np.diff(comp_tau12_hist[p3], n=2, axis=0)
    full_chatt = float(np.mean(np.sqrt(np.mean(d2_full ** 2, axis=1))))

    fell_at_s = float(fell_step * 0.01) if fell_step >= 0 else -1.0
    pre_phase3_fall = bool(0 <= fell_step < phase2_end)
    survived = bool(fell_step < 0)

    if pre_phase3_fall:
        pf_rmse = None
        pf_chatt = None
        pf_rate = None
        p3_time_s = 0.0
    else:
        end_k = fell_step if fell_step >= phase2_end else total_steps
        pf_idx = np.arange(phase2_end, max(phase2_end + 3, end_k))
        pf_rmse = float(np.sqrt(np.mean(track_err[pf_idx] ** 2)))
        pf_rate = float(np.mean(torque_rate[pf_idx]))
        d2_pf = 0.25 * np.diff(comp_tau12_hist[pf_idx], n=2, axis=0)
        pf_chatt = float(np.mean(np.sqrt(np.mean(d2_pf ** 2, axis=1))))
        p3_time_s = float((end_k - phase2_end) * 0.01)

    return ctrl, {
        "seed": seed,
        "terrain": terrain,
        "payload": payload,
        "survived": survived,
        "fell_at_s": fell_at_s,
        "pre_phase3_fall": pre_phase3_fall,
        "phase3_survival_time_s": p3_time_s,
        "prefall_rmse": pf_rmse,
        "prefall_chatt": pf_chatt,
        "prefall_torque_rate": pf_rate,
        "full_rmse": float(np.sqrt(np.mean(track_err[p3] ** 2))),
        "full_chatt": full_chatt,
        "full_torque_rate": float(np.mean(torque_rate[p3])),
        "min_rank_hold": float(np.min(rank_arr[hold])),
    }


def _clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> List[float]:
    if n <= 0:
        return [0.0, 0.0]
    ci = binomtest(k, n).proportion_ci(confidence_level=1.0 - alpha, method="exact")
    return [float(ci.low), float(ci.high)]


def _bootstrap_ci_mean(vals: List[float], n_boot: int = 10000, seed: int = 2027) -> List[float]:
    if not vals:
        return [0.0, 0.0]
    arr = np.asarray(vals, dtype=float)
    if arr.size == 1:
        return [float(arr[0]), float(arr[0])]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = np.mean(arr[idx], axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def _vec_stats(vals: List[float], n_boot: int = 10000, seed: int = 2027) -> Dict[str, Any]:
    if not vals:
        return {"n": 0, "mean": 0.0, "std": 0.0, "median": 0.0, "q25": 0.0, "q75": 0.0, "boot_ci95": [0.0, 0.0]}
    arr = np.asarray(vals, dtype=float)
    return {
        "n": int(arr.size),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "median": float(np.median(arr)),
        "q25": float(np.percentile(arr, 25)),
        "q75": float(np.percentile(arr, 75)),
        "boot_ci95": _bootstrap_ci_mean(vals, n_boot=n_boot, seed=seed),
    }


def _mcnemar_exact(a_surv: List[bool], b_surv: List[bool]) -> Dict[str, Any]:
    b = sum(1 for a, c in zip(a_surv, b_surv) if a and not c)
    c = sum(1 for a, d in zip(a_surv, b_surv) if (not a) and d)
    n_disc = b + c
    if n_disc == 0:
        p = 1.0
    else:
        p = float(binomtest(b, n_disc, p=0.5, alternative="two-sided").pvalue)
    return {"a_only": int(b), "b_only": int(c), "p_value": p}


def _wilcoxon_paired(a_vals: List[Optional[float]], b_vals: List[Optional[float]]) -> Dict[str, Any]:
    diffs = []
    for x, y in zip(a_vals, b_vals):
        if x is not None and y is not None and np.isfinite(x) and np.isfinite(y):
            diffs.append(float(x) - float(y))
    n_pairs = len(diffs)
    nonzero = [d for d in diffs if abs(d) > 1e-12]
    if len(nonzero) == 0:
        return {"n_pairs": n_pairs, "median_diff": 0.0, "p_value": 1.0}
    try:
        stat = wilcoxon(diffs, zero_method="wilcox", alternative="two-sided")
        p = float(stat.pvalue)
    except Exception:
        p = 1.0
    return {"n_pairs": n_pairs, "median_diff": float(np.median(diffs)), "p_value": p}


def main() -> None:
    t0 = time.time()
    prereg_path = ROOT / "results" / "camera_ready_protocol_prereg.json"
    with open(prereg_path, "r", encoding="utf-8") as f:
        prereg = json.load(f)

    baselines_path = ROOT / "results" / "camera_ready_baselines.json"
    with open(baselines_path, "r", encoding="utf-8") as f:
        baselines = json.load(f)
    adam_hp = baselines["frozen_hyperparams"]["online_adam"]
    rls_hp = baselines["frozen_hyperparams"]["rls_forgetting"]

    roster: List[Dict[str, Any]] = prereg["dr50_roster"]
    n_seeds = len(roster)
    assert n_seeds == 50, f"Expected 50 seeds, got {n_seeds}"

    ctrl_specs: List[Tuple[str, Dict[str, Any]]] = [
        ("fixed_nominal", {"mode": "fixed_nominal"}),
        ("unclipped_sgd", {"mode": "unclipped_sgd", "buffer_size": 1, "stratified": False, "fixed_step_size": 0.22}),
        ("fixed_clipping", {"mode": "fixed_clipping", "buffer_size": 32, "stratified": True, "fixed_step_size": 0.045}),
        ("fixed_ggn_nb1", {"mode": "fixed_dist_ggn", "buffer_size": 1, "stratified": False, "eta": 1.68}),
        ("fixed_ggn_fifo32", {"mode": "fixed_dist_ggn", "buffer_size": 32, "stratified": False, "eta": 1.68}),
        ("fixed_ggn_strat32", {"mode": "fixed_dist_ggn", "buffer_size": 32, "stratified": True, "eta": 1.68}),
        ("fixed_ggn_strat32_eta084", {"mode": "fixed_dist_ggn", "buffer_size": 32, "stratified": True, "eta": 0.84}),
        ("online_adam", {"mode": "online_adam", "buffer_size": 32, "stratified": True, "adam_lr": adam_hp["adam_lr"]}),
        ("rls_forgetting", {"mode": "rls_forgetting", "buffer_size": 32, "stratified": True, "rls_gamma": rls_hp["rls_gamma"], "rls_alpha": rls_hp["rls_alpha"], "rls_init_p": rls_hp["rls_init_p"]}),
        ("slow_jacobian_mode1", {"mode": "slow_jacobian_mode1", "buffer_size": 32, "stratified": True, "eta": 1.68}),
        ("slow_jacobian_mode2", {"mode": "slow_jacobian_mode2", "buffer_size": 32, "stratified": True, "eta": 1.68, "mode2_variant": "full"}),
        ("slow_jacobian_mode3", {"mode": "slow_jacobian_mode3", "buffer_size": 32, "stratified": True, "eta": 1.68, "kappa_norm_bound": 0.42}),
        # Table 5c DR ablations
        ("mode1_fifo32", {"mode": "slow_jacobian_mode1", "buffer_size": 32, "stratified": False, "eta": 1.68}),
        ("mode2_zero_secant", {"mode": "slow_jacobian_mode2", "buffer_size": 32, "stratified": True, "eta": 1.68, "mode2_variant": "zero_secant"}),
        ("mode2_kinematic_only", {"mode": "slow_jacobian_mode2", "buffer_size": 32, "stratified": True, "eta": 1.68, "mode2_variant": "kinematic_only"}),
        ("mode3_fifo32", {"mode": "slow_jacobian_mode3", "buffer_size": 32, "stratified": False, "eta": 1.68, "kappa_norm_bound": 0.42}),
        ("mode3_k100", {"mode": "slow_jacobian_mode3", "buffer_size": 32, "stratified": True, "eta": 1.68, "kappa_norm_bound": 1.00}),
    ]

    jobs: List[Dict[str, Any]] = []
    for ctrl_name, cfg in ctrl_specs:
        for entry in roster:
            j = dict(cfg)
            j.update({
                "controller": ctrl_name,
                "seed": entry["seed"],
                "terrain": entry["terrain"],
                "payload": entry["payload"],
            })
            jobs.append(j)

    n_workers = min(14, max(1, (os.cpu_count() or 4) - 2))
    print(f"[E1] Launching {len(jobs)} DR trials ({len(ctrl_specs)} controllers x {n_seeds} seeds) across {n_workers} workers...")
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        raw = list(ex.map(_run_one_dr_trial, jobs))

    per_ctrl: Dict[str, List[Dict[str, Any]]] = {c: [] for c, _ in ctrl_specs}
    for ctrl_name, row in raw:
        per_ctrl[ctrl_name].append(row)
    seed_order = {entry["seed"]: i for i, entry in enumerate(roster)}
    for ctrl_name in per_ctrl:
        per_ctrl[ctrl_name].sort(key=lambda r: seed_order[r["seed"]])

    # Common-survivor subset across main adaptive low-chattering controllers
    main_surv_check = [
        "fixed_ggn_fifo32",
        "fixed_ggn_strat32",
        "fixed_ggn_strat32_eta084",
        "online_adam",
        "rls_forgetting",
        "slow_jacobian_mode1",
        "slow_jacobian_mode2",
        "slow_jacobian_mode3",
    ]
    common_surv_indices = [
        i for i in range(n_seeds)
        if all(per_ctrl[c][i]["survived"] for c in main_surv_check)
    ]
    # Also common-survivor across original paper controllers (excl. Adam/RLS) in case Adam/RLS fail many
    orig_surv_check = [
        "fixed_ggn_fifo32",
        "fixed_ggn_strat32",
        "fixed_ggn_strat32_eta084",
        "slow_jacobian_mode1",
        "slow_jacobian_mode2",
        "slow_jacobian_mode3",
    ]
    orig_common_indices = [
        i for i in range(n_seeds)
        if all(per_ctrl[c][i]["survived"] for c in orig_surv_check)
    ]

    terrains = ["compliant", "rigid", "slippery", "yielding"]
    summaries: Dict[str, Dict[str, Any]] = {}
    for ctrl_name, _ in ctrl_specs:
        rows = per_ctrl[ctrl_name]
        surv_cnt = sum(1 for r in rows if r["survived"])
        pre_fail_cnt = sum(1 for r in rows if r["pre_phase3_fall"])
        p3_reach_rows = [r for r in rows if not r["pre_phase3_fall"]]
        n_reach = len(p3_reach_rows)
        p3_fail_cnt = sum(1 for r in p3_reach_rows if not r["survived"])

        terr_breakdown: Dict[str, Any] = {}
        for tr in terrains:
            t_rows = [r for r in rows if r["terrain"] == tr]
            t_surv = sum(1 for r in t_rows if r["survived"])
            terr_breakdown[tr] = {
                "n": len(t_rows),
                "surv_count": t_surv,
                "surv_rate": float(t_surv / len(t_rows)) if t_rows else 0.0,
                "cp_ci95": _clopper_pearson_ci(t_surv, len(t_rows)),
            }

        pf_rmses = [float(r["prefall_rmse"]) for r in p3_reach_rows if r["prefall_rmse"] is not None]
        pf_chatts = [float(r["prefall_chatt"]) for r in p3_reach_rows if r["prefall_chatt"] is not None]
        pf_rates = [float(r["prefall_torque_rate"]) for r in p3_reach_rows if r["prefall_torque_rate"] is not None]
        p3_times = [float(r["phase3_survival_time_s"]) for r in p3_reach_rows]

        full_rmses = [float(r["full_rmse"]) for r in rows]
        full_chatts = [float(r["full_chatt"]) for r in rows]
        full_rates = [float(r["full_torque_rate"]) for r in rows]

        comm_rmses = [float(rows[i]["full_rmse"]) for i in common_surv_indices]
        comm_orig_rmses = [float(rows[i]["full_rmse"]) for i in orig_common_indices]
        comm_orig_chatts = [float(rows[i]["full_chatt"]) for i in orig_common_indices]

        summaries[ctrl_name] = {
            "n_trials": n_seeds,
            "surv_count": surv_cnt,
            "fail_count": n_seeds - surv_cnt,
            "surv_rate": float(surv_cnt / n_seeds),
            "cp_ci95_all50": _clopper_pearson_ci(surv_cnt, n_seeds),
            "pre_phase3_fail_count": pre_fail_cnt,
            "phase3_reachable_count": n_reach,
            "phase3_fail_count": p3_fail_cnt,
            "surv_rate_reachable": float(surv_cnt / n_reach) if n_reach > 0 else 0.0,
            "cp_ci95_reachable": _clopper_pearson_ci(surv_cnt, n_reach),
            "by_terrain": terr_breakdown,
            "prefall_rmse": _vec_stats(pf_rmses, seed=2027),
            "prefall_chatt": _vec_stats(pf_chatts, seed=2028),
            "prefall_torque_rate": _vec_stats(pf_rates, seed=2029),
            "phase3_survival_time_s": _vec_stats(p3_times, seed=2030),
            "full_rmse": _vec_stats(full_rmses, seed=2031),
            "full_chatt": _vec_stats(full_chatts, seed=2032),
            "full_torque_rate": _vec_stats(full_rates, seed=2033),
            "common_all_main_rmse_mean": float(np.mean(comm_rmses)) if comm_rmses else 0.0,
            "common_orig_rmse_mean": float(np.mean(comm_orig_rmses)) if comm_orig_rmses else 0.0,
            "common_orig_chatt_mean": float(np.mean(comm_orig_chatts)) if comm_orig_chatts else 0.0,
            "min_rank_hold_mean": float(np.mean([r["min_rank_hold"] for r in rows])),
        }

    # Complete pairwise statistical matrices over all 17 controllers
    ctrl_names = [c for c, _ in ctrl_specs]
    mcnemar_matrix: Dict[str, Dict[str, Any]] = {c: {} for c in ctrl_names}
    wilcoxon_pf_rmse: Dict[str, Dict[str, Any]] = {c: {} for c in ctrl_names}
    wilcoxon_pf_chatt: Dict[str, Dict[str, Any]] = {c: {} for c in ctrl_names}
    wilcoxon_p3_time: Dict[str, Dict[str, Any]] = {c: {} for c in ctrl_names}

    for a in ctrl_names:
        a_rows = per_ctrl[a]
        a_surv = [bool(r["survived"]) for r in a_rows]
        a_pfr = [r["prefall_rmse"] for r in a_rows]
        a_pfc = [r["prefall_chatt"] for r in a_rows]
        a_p3t = [float(r["phase3_survival_time_s"]) for r in a_rows]
        for b in ctrl_names:
            if a == b:
                mcnemar_matrix[a][b] = {"a_only": 0, "b_only": 0, "p_value": 1.0}
                wilcoxon_pf_rmse[a][b] = {"n_pairs": n_seeds, "median_diff": 0.0, "p_value": 1.0}
                wilcoxon_pf_chatt[a][b] = {"n_pairs": n_seeds, "median_diff": 0.0, "p_value": 1.0}
                wilcoxon_p3_time[a][b] = {"n_pairs": n_seeds, "median_diff": 0.0, "p_value": 1.0}
                continue
            b_rows = per_ctrl[b]
            mcnemar_matrix[a][b] = _mcnemar_exact(a_surv, [bool(r["survived"]) for r in b_rows])
            wilcoxon_pf_rmse[a][b] = _wilcoxon_paired(a_pfr, [r["prefall_rmse"] for r in b_rows])
            wilcoxon_pf_chatt[a][b] = _wilcoxon_paired(a_pfc, [r["prefall_chatt"] for r in b_rows])
            wilcoxon_p3_time[a][b] = _wilcoxon_paired(a_p3t, [float(r["phase3_survival_time_s"]) for r in b_rows])

    # Sanity check against first 10 canonical seeds in results/galatolo_review_ablations.json
    sanity_checks: Dict[str, Any] = {}
    gal_path = ROOT / "results" / "galatolo_review_ablations.json"
    if gal_path.exists():
        with open(gal_path, "r", encoding="utf-8") as f:
            gal_dr = json.load(f).get("dr_ablations", {})
        map_check = [
            ("fixed_ggn_fifo32", "dr_ggn_fifo32"),
            ("fixed_ggn_strat32", "dr_ggn_strat32"),
            ("fixed_ggn_strat32_eta084", "dr_ggn_cons"),
            ("slow_jacobian_mode1", "dr_mode1_strat"),
            ("slow_jacobian_mode2", "dr_mode2_full"),
            ("slow_jacobian_mode3", "dr_mode3_strat"),
        ]
        for new_k, old_k in map_check:
            if old_k in gal_dr:
                first10_surv = sum(1 for r in per_ctrl[new_k][:10] if r["survived"])
                old_surv = int(gal_dr[old_k]["surv_count"])
                sanity_checks[new_k] = {
                    "first10_surv": first10_surv,
                    "galatolo_n10_surv": old_surv,
                    "exact_match": first10_surv == old_surv,
                }

    payload = {
        "cache_schema_version": CACHE_SCHEMA_VERSION,
        "elapsed_s": round(time.time() - t0, 2),
        "n_trials": n_seeds,
        "roster_rng_seed": 2027,
        "common_all_main_survivor_seeds": [roster[i]["seed"] for i in common_surv_indices],
        "common_orig_survivor_seeds": [roster[i]["seed"] for i in orig_common_indices],
        "frozen_hyperparams": {
            "online_adam": adam_hp,
            "rls_forgetting": rls_hp,
        },
        "sanity_checks_first10": sanity_checks,
        "summaries": summaries,
        "pairwise_tests": {
            "mcnemar_exact": mcnemar_matrix,
            "wilcoxon_prefall_rmse": wilcoxon_pf_rmse,
            "wilcoxon_prefall_chatt": wilcoxon_pf_chatt,
            "wilcoxon_p3_time": wilcoxon_p3_time,
        },
        "per_trial": per_ctrl,
    }

    out_path = ROOT / "results" / "dr50_camera_ready_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"\n[E1] Finished 850 trials in {time.time() - t0:.1f}s -> {out_path}")
    for c in ctrl_names:
        s = summaries[c]
        ci = s["cp_ci95_all50"]
        print(
            f"  {c:26s}: {s['surv_count']:2d}/50 [{ci[0]:.2f},{ci[1]:.2f}] "
            f"(reach {s['phase3_reachable_count']:2d}), "
            f"pfRMSE={s['prefall_rmse']['mean']:.3f}, pfChatt={s['prefall_chatt']['mean']:.3f}, "
            f"tP3={s['phase3_survival_time_s']['mean']:.2f}s"
        )
    if sanity_checks:
        print("  First-10 sanity checks vs galatolo_review_ablations.json:", sanity_checks)


if __name__ == "__main__":
    main()
