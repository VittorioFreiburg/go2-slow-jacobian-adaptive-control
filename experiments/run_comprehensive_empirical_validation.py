"""
Comprehensive Empirical Validation Suite for Unitree Go2 12-DOF Quadruped:
Domain-Randomized ROS 2 CycloneDDS Emulation (N=10 Multi-Trial Robustness,
Closed-Loop Perturbation Spectral Validation, & Mode 2 Hyperparameter Ablations)
over the Unified 26.0 s (`N=2600`) MuJoCo Protocol.
"""

import argparse
import json
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.plants import (
    UnitreeGo2Plant,
    UnitreeGo2MuJoCoPlant,
    UnitreeGo2MuJoCoEnsemble,
)
from src.plants.unitree_go2_mujoco import quat_to_rpy
from src.learners import (
    MLPCompensator,
    SlowJacobianLearner,
)
from src.bridges import UnitreeGo2ROS2Bridge, ROS2BridgeConfig

CACHE_SCHEMA_VERSION = "v3_shared_p1_lagF_kdcT_eta168"

CANONICAL_DR_CONFIGS: List[Tuple[int, str, float]] = [
    (42, "compliant", 3.8),
    (101, "compliant", 3.2),
    (202, "compliant", 4.4),
    (303, "rigid", 3.8),
    (404, "rigid", 3.0),
    (505, "rigid", 4.6),
    (606, "slippery", 3.8),
    (707, "slippery", 3.4),
    (808, "yielding", 3.8),
    (909, "yielding", 4.2),
]


def configure_matplotlib_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9.5,
        "axes.labelsize": 10.0,
        "axes.titlesize": 10.5,
        "legend.fontsize": 8.0,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "lines.linewidth": 1.5,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    })


def run_single_emulation_trial(
    mode: str,
    seed: int = 42,
    terrain_type: str = "compliant",
    payload_mass: float = 3.8,
    buffer_size: int = 32,
    stratified: bool = True,
    secant_beta_ema: float = 0.75,
    secant_eps: float = 1e-8,
    secant_window_tau: int = 4,
    min_novelty_dist: float = 0.03,
    total_steps: int = 2600,
    phase1_end: int = 350,
    phase2_end: int = 700,
    eta: float = 1.68,
    fixed_step_size: float = 0.045,
    clip_threshold: float = 0.50,
    use_kdc_metric: bool = True,
    use_lag_compensation: bool = False,
) -> Dict[str, Any]:
    """Execute a single domain-randomized 100 Hz ROS 2 CycloneDDS emulation trial on 18-DOF MuJoCo."""
    is_fixed_nominal = (mode == "fixed_nominal")
    learner_mode_cfg = "fixed_clipping" if is_fixed_nominal else mode
    provide_nom_jacs = (mode != "slow_jacobian_mode2")
    bridge_cfg = ROS2BridgeConfig(
        control_rate_hz=100.0,
        learner_mode=learner_mode_cfg,
        buffer_size=buffer_size,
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
        payload_mass=payload_mass,
        terrain_type=terrain_type,
        seed=seed,
    )
    plant = UnitreeGo2ROS2Bridge(config=bridge_cfg, sim_plant=sim_plant, seed=seed)

    comp = MLPCompensator(state_dim=12, control_dim=6, hidden_dim=10, seed=101)
    cal_lrn = SlowJacobianLearner(
        compensator=comp,
        state_dim=12,
        control_dim=6,
        mode="slow_jacobian_mode1",
        buffer_size=32,
        num_regimes=4,
        stratified=True,
        eta=1.68,
        damping_lambda=0.08,
        kappa_norm_bound=0.42,
        use_kdc_metric=True,
        use_lag_compensation=False,
        seed=seed + 5,
    )
    learner = SlowJacobianLearner(
        compensator=comp,
        state_dim=12,
        control_dim=6,
        mode=learner_mode_cfg,
        buffer_size=buffer_size,
        num_regimes=4,
        stratified=stratified,
        eta=eta,
        damping_lambda=0.08,
        kappa_norm_bound=0.42,
        secant_window_tau=secant_window_tau,
        secant_beta_ema=secant_beta_ema,
        secant_eps=secant_eps,
        min_novelty_dist=min_novelty_dist,
        fixed_step_size=fixed_step_size,
        clip_threshold=clip_threshold,
        use_kdc_metric=use_kdc_metric,
        use_lag_compensation=use_lag_compensation,
        seed=seed + 5,
    )

    x = plant.reset()
    tau12_prev = np.zeros(12, dtype=float)

    track_err = np.zeros(total_steps)
    torque_rate = np.zeros(total_steps)
    comp_tau12_hist = np.zeros((total_steps, 12), dtype=float)
    rank_arr = np.zeros(total_steps)
    fell_at_s = -1.0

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
        # Internal M0_trot_ff feedforward is applied inside MuJoCo substeps.
        u_base = plant.compute_base_control(x, x_ref)
        g_val = np.zeros(6, dtype=float) if is_fixed_nominal else learner.predict_compensator(x)
        u = u_base - g_val

        x_next = plant.step(x, u)
        if not np.all(np.isfinite(x_next)):
            if fell_at_s < 0.0:
                fell_at_s = float(k * plant.dt)
            fallback_err = float(track_err[k - 1]) if k > 0 and np.isfinite(track_err[k - 1]) else 5.0
            track_err[k:] = fallback_err
            break
        e = plant.compute_residual_error(x, x_next, u, x_ref)
        regime = plant.get_regime_label(x)

        if k < phase1_end:
            j_nom = sim_plant.get_nominal_jacobians(x, u)
            info = learner.step_adaptation(
                x=x,
                u=u,
                e=e,
                regime=regime,
                step_idx=k,
                nominal_jacobians=(j_nom if provide_nom_jacs else None),
                adapt_enabled=False,
            )
            if not is_fixed_nominal:
                cal_lrn.step_adaptation(
                    x=x,
                    u=u,
                    e=e,
                    regime=regime,
                    step_idx=k,
                    nominal_jacobians=j_nom,
                    adapt_enabled=True,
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
                x=x,
                u=u,
                e=e,
                regime=regime,
                step_idx=k,
                nominal_jacobians=jacs,
                adapt_enabled=adapt_active,
            )

        tau12_eff = sim_plant.last_tau12.copy()
        du12_dt = np.linalg.norm(tau12_eff - tau12_prev) / plant.dt
        tau12_prev = tau12_eff.copy()

        track_err[k] = float(np.linalg.norm(x[:6] - x_ref[:6]))
        torque_rate[k] = float(du12_dt)
        comp_tau12_hist[k] = sim_plant.last_comp_tau12.copy()
        rank_arr[k] = info["num_rank_H"]
        if sim_plant.is_fallen() and fell_at_s < 0.0:
            fell_at_s = float(k * plant.dt)
        x = x_next

    p3_idx = np.arange(phase2_end, total_steps)
    hold_idx = np.arange(1250, 1601)
    post_hold_idx = np.arange(1600, 1950)
    d2_comp = 0.25 * np.diff(comp_tau12_hist[p3_idx], n=2, axis=0)
    comp_chatt = float(np.mean(np.sqrt(np.mean(d2_comp ** 2, axis=1))))
    phase2_end_s = float(phase2_end * plant.dt)
    pre_phase3_fall = bool(0.0 <= fell_at_s < phase2_end_s)
    phase3_fall = bool(fell_at_s >= phase2_end_s)

    return {
        "seed": int(seed),
        "terrain": str(terrain_type),
        "payload": float(payload_mass),
        "phase3_rmse": float(np.sqrt(np.mean(track_err[p3_idx] ** 2))),
        "mean_torque_rate": float(np.mean(torque_rate[p3_idx])),
        "comp_chattering": comp_chatt,
        "post_hold_peak": float(np.max(track_err[post_hold_idx])),
        "min_rank_hold": float(np.min(rank_arr[hold_idx])),
        "fell": 1.0 if fell_at_s >= 0.0 else 0.0,
        "fell_at_s": float(fell_at_s),
        "pre_phase3_fall": pre_phase3_fall,
        "phase3_fall": phase3_fall,
    }


def run_single_ensemble_emulation_trial(
    mode: str,
    seed: int = 42,
    terrain_type: str = "compliant",
    payload_mass: float = 3.8,
    num_envs: int = 8,
    total_steps: int = 2600,
    phase1_end: int = 350,
    phase2_end: int = 700,
    eta: float = 1.68,
) -> Dict[str, Any]:
    """Execute a domain-randomized ensemble STO reference multi-robot trial on MuJoCo."""
    ens = UnitreeGo2MuJoCoEnsemble(
        num_envs=num_envs,
        dt=0.01,
        process_noise_std=0.0018,
        payload_mass=payload_mass,
        terrain_type=terrain_type,
        seed=seed,
    )
    comp = MLPCompensator(state_dim=12, control_dim=6, hidden_dim=10, seed=101)
    p = comp.param_dim
    rp = ens.ref_plant
    jacs = rp.get_nominal_jacobians(ens.x_ens[0], np.zeros(6, dtype=float))
    df_dx, df_du, du_base_dx, de_dx = jacs
    S_dc = np.linalg.solve(np.eye(12, dtype=float) - (df_dx + df_du @ du_base_dx), df_du)
    K_dc = de_dx @ S_dc

    X_curr = ens.reset()
    S_local = np.zeros((num_envs, 12, p), dtype=float)
    prev_regimes = np.full(num_envs, -1, dtype=int)
    theta_bar = comp.init_parameters(scale=0.01)
    tau12_prev = np.zeros(12, dtype=float)

    track_err = np.zeros(total_steps, dtype=float)
    torque_rate = np.zeros(total_steps, dtype=float)
    comp_tau12_hist = np.zeros((total_steps, 12), dtype=float)
    rank_arr = np.zeros(total_steps, dtype=float)
    fell_at_s = -1.0

    for k in range(total_steps):
        mismatch = k >= phase1_end
        adapt_en = k >= phase2_end
        if mismatch != ens.mismatch_active:
            ens.set_deployment_mismatch(mismatch)

        X_ref = ens.get_ensemble_references(k)
        U_base = ens.compute_ensemble_base_control(X_curr, X_ref)
        G_u = (
            np.array([comp.forward(X_curr[e], theta_bar) for e in range(num_envs)], dtype=float)
            if adapt_en
            else np.zeros((num_envs, 6), dtype=float)
        )
        U = U_base - G_u

        J_g_all = np.zeros((num_envs, 6, p), dtype=float)
        J_eff_all = np.zeros((num_envs, 6, p), dtype=float)
        deS_all = np.zeros((num_envs, 6, p), dtype=float)
        t_base = float(k) * 0.01
        for e in range(num_envs):
            _, _, _, _, aa_e = rp._eval_ref_full(t_base + float(ens.time_offsets[e]))
            if aa_e < 0.05:
                reg_e = 0
            elif float(X_curr[e, 1]) < 0.0 and float(X_curr[e, 3]) >= 0.0:
                reg_e = 1
            elif float(X_curr[e, 1]) < 0.0:
                reg_e = 2
            else:
                reg_e = 3
            if prev_regimes[e] != -1 and reg_e != prev_regimes[e]:
                S_local[e] *= 0.70
            prev_regimes[e] = reg_e

            J_g = comp.parameter_jacobian(X_curr[e], theta_bar)
            dg_dx = comp.state_jacobian(X_curr[e], theta_bar)
            Phi_k = df_dx + df_du @ (du_base_dx - 0.18 * dg_dx)
            sr = float(np.max(np.abs(np.linalg.eigvals(Phi_k))))
            if sr > 0.995:
                Phi_k *= 0.985 / sr
            J_g_all[e] = J_g
            J_eff_all[e] = K_dc @ J_g
            deS_all[e] = de_dx @ S_local[e]
            S_local[e] = (Phi_k @ S_local[e]) + (df_du @ J_g)

        X_next, _ = ens.step_ensemble(X_curr, U)
        if not np.all(np.isfinite(X_next)):
            if fell_at_s < 0.0:
                fell_at_s = float(k * 0.01)
            fallback_err = float(track_err[k - 1]) if k > 0 and np.isfinite(track_err[k - 1]) else 5.0
            track_err[k:] = fallback_err
            break
        E_local = ens.compute_ensemble_residuals(X_curr, X_next, U, X_ref)

        J_g_flat = J_g_all.reshape(-1, p)
        J_eff_flat = J_eff_all.reshape(-1, p)
        H_geom = (J_g_flat.T @ J_g_flat) / float(num_envs)
        H_hat = (J_eff_flat.T @ J_eff_flat) / float(num_envs) + 0.08 * np.eye(p)
        CRB_hat = (J_eff_flat.T @ deS_all.reshape(-1, p)) / float(num_envs)
        CRB_sym = 0.5 * (CRB_hat + CRB_hat.T)
        G_hat = (J_eff_flat.T @ E_local.reshape(-1)) / float(num_envs) + 0.08 * theta_bar

        H_sym = 0.5 * (H_hat + H_hat.T)
        lam_max_H = float(np.linalg.eigvalsh(H_sym)[-1])
        lam_max_J = max(lam_max_H, float(np.linalg.eigvalsh(H_sym + CRB_sym)[-1]))
        sv = np.linalg.svd(H_geom, compute_uv=False)
        num_rank = int(np.sum(sv > 0.022 * max(float(sv[0]), 1e-8)))

        if adapt_en:
            delta_k = eta / max(lam_max_J if "sto" in mode else lam_max_H, 1e-6)
            theta_next = theta_bar - delta_k * G_hat
            th_norm = float(np.linalg.norm(theta_next))
            if th_norm > 20.0:
                theta_next = theta_next * (20.0 / th_norm)
            theta_bar = theta_next

        tau12_0 = ens.ens_datas[0].ctrl.copy()
        du12_dt = float(np.linalg.norm(tau12_0 - tau12_prev) / 0.01)
        tau12_prev = tau12_0.copy()

        track_err[k] = float(np.linalg.norm(X_curr[0, :6] - X_ref[0, :6]))
        torque_rate[k] = du12_dt
        comp_tau12_hist[k] = rp.T_alloc @ (-G_u[0])
        rank_arr[k] = float(num_rank)
        z0 = float(ens.ens_datas[0].qpos[2])
        rpy0 = quat_to_rpy(ens.ens_datas[0].sensordata[0:4])
        if (z0 < 0.13 or abs(float(rpy0[0])) > 0.78 or abs(float(rpy0[1])) > 0.78) and fell_at_s < 0.0:
            fell_at_s = float(k * 0.01)
        X_curr = X_next

    p3_idx = np.arange(phase2_end, total_steps)
    hold_idx = np.arange(1250, 1601)
    post_hold_idx = np.arange(1600, 1950)
    d2_comp = 0.25 * np.diff(comp_tau12_hist[p3_idx], n=2, axis=0)
    comp_chatt = float(np.mean(np.sqrt(np.mean(d2_comp ** 2, axis=1))))
    phase2_end_s = float(phase2_end * 0.01)
    pre_phase3_fall = bool(0.0 <= fell_at_s < phase2_end_s)
    phase3_fall = bool(fell_at_s >= phase2_end_s)

    return {
        "seed": int(seed),
        "terrain": str(terrain_type),
        "payload": float(payload_mass),
        "phase3_rmse": float(np.sqrt(np.mean(track_err[p3_idx] ** 2))),
        "mean_torque_rate": float(np.mean(torque_rate[p3_idx])),
        "comp_chattering": comp_chatt,
        "post_hold_peak": float(np.max(track_err[post_hold_idx])),
        "min_rank_hold": float(np.min(rank_arr[hold_idx])),
        "fell": 1.0 if fell_at_s >= 0.0 else 0.0,
        "fell_at_s": float(fell_at_s),
        "pre_phase3_fall": pre_phase3_fall,
        "phase3_fall": phase3_fall,
    }


run_single_hardware_trial = run_single_emulation_trial


def _worker_robustness_trial(args: Tuple) -> Tuple[str, Dict[str, Any]]:
    name, actual_mode, bsize, is_strat, eta, fixed_step_size, seed, terrain, payload = args
    if name in ("offline_sto_emulation", "offline_ggn_emulation"):
        res = run_single_ensemble_emulation_trial(
            mode=actual_mode,
            seed=seed,
            terrain_type=terrain,
            payload_mass=payload,
            num_envs=8,
            eta=eta,
        )
    else:
        res = run_single_emulation_trial(
            mode=actual_mode,
            seed=seed,
            terrain_type=terrain,
            payload_mass=payload,
            buffer_size=bsize,
            stratified=is_strat,
            eta=eta,
            fixed_step_size=fixed_step_size,
        )
    return name, res


def _worker_ablation_trial(args: Tuple) -> Tuple[str, int, Dict[str, float]]:
    from experiments.run_mujoco_comprehensive_benchmark import run_mujoco_single_trajectory
    sweep_name, idx, kwargs = args
    res = run_mujoco_single_trajectory(
        mode="slow_jacobian_mode2",
        buffer_size=32,
        stratified=True,
        provide_nominal_jacobians=False,
        fixed_step_size=0.045,
        clip_threshold=0.50,
        eta=1.68,
        **kwargs
    )
    p3 = np.arange(700, 2600)
    hold = np.arange(1250, 1601)
    post_hold = np.arange(1600, 1950)
    d2_comp = 0.25 * np.diff(res["comp_tau12_hist"][p3], n=2, axis=0)
    rate_arr = res.get("torque_rate", res["chatter_rate"])
    metrics = {
        "phase3_rmse": float(np.sqrt(np.mean(res["track_err"][p3] ** 2))),
        "mean_torque_rate": float(np.mean(rate_arr[p3])),
        "comp_chattering": float(np.mean(np.sqrt(np.mean(d2_comp ** 2, axis=1)))),
        "post_hold_peak": float(np.max(res["track_err"][post_hold])),
        "min_rank_hold": float(np.min(res["rank_H"][hold])),
    }
    return sweep_name, idx, metrics


def _summarize_trial_subset(trial_list: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Summarize DR robustness metrics over any non-empty or empty trial subset."""
    if not trial_list:
        return {
            "rmse_mean": 0.0,
            "rmse_std": 0.0,
            "torque_rate_mean": 0.0,
            "torque_rate_std": 0.0,
            "comp_chattering_mean": 0.0,
            "comp_chattering_std": 0.0,
            "post_hold_peak_mean": 0.0,
            "post_hold_peak_std": 0.0,
            "min_rank": 0.0,
            "fail_count": 0,
            "pre_phase3_fail_count": 0,
            "phase3_fail_count": 0,
            "n_trials": 0,
        }
    rmse_vals = [float(t["phase3_rmse"]) for t in trial_list]
    chat_vals = [float(t["mean_torque_rate"]) for t in trial_list]
    cnyq_vals = [float(t["comp_chattering"]) for t in trial_list]
    peak_vals = [float(t["post_hold_peak"]) for t in trial_list]
    rank_vals = [float(t["min_rank_hold"]) for t in trial_list]
    return {
        "rmse_mean": float(np.mean(rmse_vals)),
        "rmse_std": float(np.std(rmse_vals)),
        "torque_rate_mean": float(np.mean(chat_vals)),
        "torque_rate_std": float(np.std(chat_vals)),
        "comp_chattering_mean": float(np.mean(cnyq_vals)),
        "comp_chattering_std": float(np.std(cnyq_vals)),
        "post_hold_peak_mean": float(np.mean(peak_vals)),
        "post_hold_peak_std": float(np.std(peak_vals)),
        "min_rank": float(np.min(rank_vals)),
        "fail_count": int(sum(1 for t in trial_list if t["fell"] >= 0.5)),
        "pre_phase3_fail_count": int(sum(1 for t in trial_list if t["pre_phase3_fall"])),
        "phase3_fail_count": int(sum(1 for t in trial_list if t["phase3_fall"])),
        "n_trials": int(len(trial_list)),
    }


def execute_multi_trial_robustness(skip_cache: bool = False) -> Dict[str, Any]:
    """
    Run domain-randomized multi-trial ROS 2 emulation experiments (N=10 configs
    spanning compliant, rigid, slippery, yielding terrains and 3.0-4.6 kg payloads).
    """
    print("\n" + "=" * 78)
    print("PHASE 1.1: Domain-Randomized ROS 2 Emulation Multi-Trial Robustness (N=10, lag=False)")
    print("=" * 78)

    out_file = ROOT / "experiments" / "robustness_multi_trial_results.json"
    if out_file.exists() and not skip_cache:
        with open(out_file, "r", encoding="utf-8") as f:
            stats = json.load(f)
        if (
            stats.get("cache_schema_version") == CACHE_SCHEMA_VERSION
            and "fixed_nominal" in stats
            and "offline_sto_emulation" in stats
            and "fixed_ggn_strat32" in stats
            and "fixed_ggn_strat32_eta084" in stats
            and "comp_chattering_mean" in stats["fixed_nominal"]
        ):
            print("Loaded existing multi-trial robustness statistics from:", out_file)
            return stats

    methods = [
        ("offline_sto_emulation", "barycentric_sto_ref", 256, True, 1.68, 0.045),
        ("offline_ggn_emulation", "barycentric_fixed_ggn", 256, True, 1.68, 0.045),
        ("fixed_nominal", "fixed_nominal", 1, False, 0.0, 0.0),
        ("unclipped_sgd", "unclipped_sgd", 1, False, 1.68, 0.22),
        ("fixed_clipping", "fixed_clipping", 1, False, 1.68, 0.042),
        ("fixed_ggn_nb1", "fixed_dist_ggn", 1, False, 1.68, 0.045),
        ("fixed_ggn_fifo32", "fixed_dist_ggn", 32, False, 1.68, 0.045),
        ("fixed_ggn_strat32", "fixed_dist_ggn", 32, True, 1.68, 0.045),
        ("fixed_ggn_strat32_eta084", "fixed_dist_ggn", 32, True, 0.84, 0.045),
        ("slow_jacobian_mode1", "slow_jacobian_mode1", 32, True, 1.68, 0.045),
        ("slow_jacobian_mode2", "slow_jacobian_mode2", 32, True, 1.68, 0.045),
        ("slow_jacobian_mode3", "slow_jacobian_mode3", 32, True, 1.68, 0.045),
    ]

    results_by_method: Dict[str, List[Dict[str, Any]]] = {m[0]: [] for m in methods}
    all_jobs = []
    for name, actual_mode, bsize, is_strat, eta_val, fixed_step in methods:
        for seed, terrain, payload in CANONICAL_DR_CONFIGS:
            all_jobs.append((name, actual_mode, bsize, is_strat, eta_val, fixed_step, seed, terrain, payload))

    n_workers = min(8, os.cpu_count() or 4)
    print(f"Executing {len(all_jobs)} domain-randomized 26.0 s runs across {n_workers} CPU cores...")
    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        for name, res in executor.map(_worker_robustness_trial, all_jobs):
            results_by_method[name].append(res)

    stats: Dict[str, Any] = {"cache_schema_version": CACHE_SCHEMA_VERSION}
    print("\nMulti-Trial ROS 2 Emulation Statistics (N = 10 trials across seeds/terrains/payloads):")
    print(f"{'Method':26s} | {'Phase 3 RMSE (rad)':20s} | {'12-DOF Rate (Nm/s)':22s} | {'Comp Chatt. (Nm)':18s} | {'Fails (Pre/P3)':14s}")
    print("-" * 116)

    for name, trial_list in results_by_method.items():
        all_10 = _summarize_trial_subset(trial_list)
        phase3_reachable = _summarize_trial_subset([t for t in trial_list if not t["pre_phase3_fall"]])
        survived_only = _summarize_trial_subset([t for t in trial_list if t["fell"] < 0.5])

        entry = dict(all_10)
        entry["all_10"] = all_10
        entry["phase3_reachable_7"] = phase3_reachable
        entry["survived_only"] = survived_only
        entry["per_trial"] = trial_list
        stats[name] = entry

        print(
            f"{name:26s} | {all_10['rmse_mean']:6.4f} +/- {all_10['rmse_std']:6.4f} rad | "
            f"{all_10['torque_rate_mean']:7.1f} +/- {all_10['torque_rate_std']:6.1f} | "
            f"{all_10['comp_chattering_mean']:6.3f} +/- {all_10['comp_chattering_std']:5.3f} | "
            f"{all_10['fail_count']:2d}/10 ({all_10['pre_phase3_fail_count']}/{all_10['phase3_fail_count']})"
        )

    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    print(f"\nSaved multi-trial robustness statistics to: {out_file}")
    return stats


def execute_hardware_perturbation_experiments(skip_cache: bool = False) -> Dict[str, float]:
    """
    Execute closed-loop directional perturbation experiments on 18-DOF MuJoCo dynamics
    over the 26.0 s protocol and evaluate live online spectral tracking error against
    the Offline Barycentric STO Reference (N_cal = 256).
    """
    print("\n" + "=" * 78)
    print("PHASE 1.2: Closed-Loop Perturbation Spectral Validation (26.0 s Protocol)")
    print("=" * 78)

    comp = MLPCompensator(state_dim=12, control_dim=6, hidden_dim=10, seed=101)
    plant = UnitreeGo2MuJoCoPlant(dt=0.01, sim_dt=0.002, process_noise_std=0.0012, seed=42)
    learner_m2 = SlowJacobianLearner(
        compensator=comp, state_dim=12, control_dim=6,
        mode="slow_jacobian_mode2", buffer_size=32, stratified=True, seed=101
    )
    x = plant.reset()

    cache_path = ROOT / "experiments" / "results_mujoco_cache.npz"
    sto_lam_J_arr = None
    sto_lam_H_arr = None
    if cache_path.exists():
        cache = np.load(cache_path)
        schema_ok = (
            "cache_schema_version" in cache.files
            and str(cache["cache_schema_version"][0]) == CACHE_SCHEMA_VERSION
        )
        if schema_ok and "ens_sto_lam_J_true" in cache.files and "ens_sto_lam_H" in cache.files:
            sto_lam_J_arr = cache["ens_sto_lam_J_true"]
            sto_lam_H_arr = cache["ens_sto_lam_H"]
    if sto_lam_J_arr is None or sto_lam_H_arr is None:
        from experiments.run_mujoco_comprehensive_benchmark import run_mujoco_ensemble_reference
        ens_res = run_mujoco_ensemble_reference(mode="barycentric_sto_bound", num_envs=256, skip_cache=skip_cache)
        sto_lam_J_arr = ens_res["lam_J_true"]
        sto_lam_H_arr = ens_res["lam_H"]

    rel_errs_vs_true = []
    rel_errs_vs_sto = []
    info_mid = None
    x_mid = None

    for k in range(2600):
        if k == 350:
            plant.set_deployment_mismatch(True)
        adapt_en = (k >= 700)
        x_ref = plant.get_reference(k)
        u = plant.compute_base_control(x, x_ref) - (learner_m2.predict_compensator(x) if adapt_en else 0.0)
        x_next = plant.step(x, u)
        e = plant.compute_residual_error(x, x_next, u, x_ref)
        jacs = plant.get_nominal_jacobians(x, u)
        saved_mode = learner_m2.mode
        if k < 350:
            learner_m2.mode = "slow_jacobian_mode1"
        info_k = learner_m2.step_adaptation(x, u, e, plant.get_regime_label(x), k, jacs, adapt_enabled=adapt_en)
        if k < 350:
            learner_m2.mode = saved_mode

        if k >= 700:
            l_true = max(float(info_k["lam_max_J_true_eff"]), 1e-6)
            l_sto = max(float(sto_lam_J_arr[min(k, len(sto_lam_J_arr) - 1)]), 1e-6)
            rel_errs_vs_true.append(abs(float(info_k["L_mode2"]) - l_true) / l_true)
            rel_errs_vs_sto.append(abs(float(info_k["L_mode2"]) - l_sto) / l_sto)

        if k == 1050:
            info_mid = dict(info_k)
            x_mid = x_next.copy()
            mid_snap = (learner_m2.theta.copy(), learner_m2.compute_buffer_operators())
        x = x_next

    mode2_estimate = float(info_mid["L_mode2"])
    fixed_ggn_estimate = float(info_mid["lam_max_H_pi"])
    hw_curv_max = float(info_mid["lam_max_J_true_eff"])
    sto_lam_max_J = float(sto_lam_J_arr[min(1050, len(sto_lam_J_arr) - 1)])

    mean_track_err_pct = float(100.0 * np.mean(rel_errs_vs_true))
    std_track_err_pct = float(100.0 * np.std(rel_errs_vs_true))
    mean_sto_err_pct = float(100.0 * np.mean(rel_errs_vs_sto))

    rel_err_sto_vs_hw = abs(sto_lam_max_J - hw_curv_max) / hw_curv_max
    rel_err_m2_vs_hw = abs(mode2_estimate - hw_curv_max) / hw_curv_max
    rel_err_m2_vs_sto = abs(mode2_estimate - sto_lam_max_J) / sto_lam_max_J
    fixed_ggn_underestimate = (hw_curv_max - fixed_ggn_estimate) / hw_curv_max

    pert_summary = {
        "eval_step_k": 1050,
        "sto_offline_spectral_radius": sto_lam_max_J,
        "hardware_perturbation_spectral_radius": hw_curv_max,
        "mode2_secant_online_estimate": mode2_estimate,
        "fixed_ggn_estimate": fixed_ggn_estimate,
        "fixed_ggn_underestimation_pct": float(100.0 * fixed_ggn_underestimate),
        "rel_err_sto_vs_hardware_pct": float(100.0 * rel_err_sto_vs_hw),
        "rel_err_mode2_vs_hardware_pct": float(100.0 * rel_err_m2_vs_hw),
        "rel_err_mode2_vs_sto_pct": float(100.0 * rel_err_m2_vs_sto),
        "phase3_mean_tracking_rel_err_pct": mean_track_err_pct,
        "phase3_std_tracking_rel_err_pct": std_track_err_pct,
        "phase3_mean_tracking_vs_sto_pct": mean_sto_err_pct,
    }

    print("\nEmpirical Closed-Loop Spectral Perturbation Results (k=1050, t=10.5 s & Phase 3 Mean):")
    print(f"  - Offline Barycentric STO Reference lambda_max(J_*): {sto_lam_max_J:.4f}")
    print(f"  - Closed-Loop Effective Curvature lambda_max(J_k):   {hw_curv_max:.4f}")
    print(f"  - Mode 2 Model-Free Secant Online Estimate:          {mode2_estimate:.4f}")
    print(f"  - Fixed-Dist. GGN Estimate (Neglecting C*R*B*):      {fixed_ggn_estimate:.4f} (-{100.0*fixed_ggn_underestimate:.2f}%)")
    print(f"  - Instantaneous Rel. Error (Mode 2 vs. True J_k):    {100.0*rel_err_m2_vs_hw:.2f}%")
    print(f"  - Phase 3 Mean Relative Spectral Error (Mode 2):     {mean_track_err_pct:.2f}% +/- {std_track_err_pct:.2f}%")

    out_file = ROOT / "experiments" / "hardware_perturbation_results.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(pert_summary, f, indent=2)
    print(f"Saved perturbation results to: {out_file}")
    return pert_summary


def execute_hyperparameter_ablations() -> Dict[str, Dict]:
    """
    Run comprehensive ablation studies on Slow-Jacobian Mode 2 on nominal MuJoCo 18-DOF:
      1. EMA smoothing factor beta_ema in [0.0, 0.25, 0.50, 0.75, 0.85, 0.95]
      2. Multi-step secant horizon tau in [1, 2, 4, 6, 8, 12]
      3. Contact-switching contractive damping gamma_contact in [0.40, 0.55, 0.70, 0.80, 0.90, 1.00]
      4. Adaptive stratum deduplication threshold d_min in [0.005, 0.01, 0.02, 0.03, 0.05, 0.10, 0.20]
    Saves results to `experiments/hyperparameter_ablations.json`.
    """
    print("\n" + "=" * 78)
    print("PHASE 1.3: Mode 2 Hyperparameter Ablation Studies (Nominal MuJoCo 18-DOF)")
    print("=" * 78)

    ablations = {}

    beta_vals = [0.0, 0.25, 0.50, 0.75, 0.85, 0.95]
    tau_vals = [1, 2, 4, 6, 8, 12]
    gamma_vals = [0.40, 0.55, 0.70, 0.80, 0.90, 1.00]
    dmin_vals = [0.005, 0.01, 0.02, 0.03, 0.05, 0.10, 0.20]

    # Prepare all ablation jobs on nominal MuJoCo plant
    ablation_jobs = []
    for idx, b in enumerate(beta_vals):
        ablation_jobs.append(("beta_ema", idx, {"secant_beta_ema": b, "secant_window_tau": 4, "contact_damping": 0.70, "min_novelty_dist": 0.03, "seed": 42}))
    for idx, t in enumerate(tau_vals):
        ablation_jobs.append(("tau", idx, {"secant_beta_ema": 0.75, "secant_window_tau": t, "contact_damping": 0.70, "min_novelty_dist": 0.03, "seed": 42}))
    for idx, g in enumerate(gamma_vals):
        ablation_jobs.append(("gamma_contact", idx, {"secant_beta_ema": 0.75, "secant_window_tau": 4, "contact_damping": g, "min_novelty_dist": 0.03, "seed": 42}))
    for idx, d in enumerate(dmin_vals):
        ablation_jobs.append(("d_min", idx, {"secant_beta_ema": 0.75, "secant_window_tau": 4, "contact_damping": 0.70, "min_novelty_dist": d, "seed": 42}))

    print(f"Executing {len(ablation_jobs)} hyperparameter ablation runs in parallel...")
    beta_results = [None] * len(beta_vals)
    tau_results = [None] * len(tau_vals)
    gamma_results = [None] * len(gamma_vals)
    dmin_results = [None] * len(dmin_vals)

    with ProcessPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as executor:
        for sweep_name, idx, res in executor.map(_worker_ablation_trial, ablation_jobs):
            if sweep_name == "beta_ema":
                beta_results[idx] = res
            elif sweep_name == "tau":
                tau_results[idx] = res
            elif sweep_name == "gamma_contact":
                gamma_results[idx] = res
            elif sweep_name == "d_min":
                dmin_results[idx] = res

    ablations["beta_ema"] = {"values": beta_vals, "metrics": beta_results}
    ablations["tau"] = {"values": tau_vals, "metrics": tau_results}
    ablations["gamma_contact"] = {"values": gamma_vals, "metrics": gamma_results}
    ablations["d_min"] = {"values": dmin_vals, "metrics": dmin_results}

    out_file = ROOT / "experiments" / "hyperparameter_ablations.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(ablations, f, indent=2)
    print(f"Saved hyperparameter ablations to: {out_file}")
    return ablations


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Domain-Randomized ROS 2 Emulation Multi-Trial & Hyperparameter Validation Suite"
    )
    parser.add_argument(
        "--skip-cache",
        action="store_true",
        help="Force full recomputation instead of loading cached robustness statistics or benchmark npz",
    )
    parser.add_argument(
        "--with-mode2-sweeps",
        action="store_true",
        help="Also run the standalone Mode 2 hyperparameter sweeps (default: off)",
    )
    args = parser.parse_args()

    print("=" * 78)
    print("STARTING EMPIRICAL VALIDATION SUITE FOR UNITREE GO2 12-DOF SETUP (26.0 s)")
    print("=" * 78)

    # 1. Domain-Randomized Multi-Trial Robustness Statistics
    execute_multi_trial_robustness(skip_cache=args.skip_cache)

    # 2. Closed-Loop Perturbation Spectral Validation
    execute_hardware_perturbation_experiments(skip_cache=args.skip_cache)

    # 3. Optional Mode 2 Hyperparameter Sweeps
    if args.with_mode2_sweeps:
        execute_hyperparameter_ablations()

    print("\n" + "=" * 78)
    print("ALL EMPIRICAL TRIALS AND ABLATION VALIDATIONS COMPLETED SUCCESSFULLY!")
    print("=" * 78)


if __name__ == "__main__":
    main()
