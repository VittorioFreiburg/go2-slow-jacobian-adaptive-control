"""
Targeted Ablations & Diagnostics Addressing Coauthor Review (Prof. S. Galatolo)
===============================================================================
Exact v3_shared_p1_lagF_kdcT_eta168 protocol parity.

Runs:
  1. DR N=10 Stratification Ablation: Mode 1 + FIFO-32 and Mode 3 + FIFO-32
     vs. Stratified Mode 1 and Mode 3 (identical settings otherwise), plus
     nominal Mode 3 + FIFO-32.
  2. Mode 2 Secant Ablation (Nominal 26.0 s + DR N=10):
     - Full Mode 2 (Secant + Kinematic Floor)
     - Mode 2 with raw secant zeroed (EMA clamp + blend kept)
     - Mode 2 pure Kinematic-Only (L = lam_H + Delta_lambda_kin, no secant)
  3. DR N=10 Pre-Fall Tracking & Survival Breakdown across all single-trajectory
     controllers (separating mission completion, time-to-fall, pre-fall Phase-3
     RMSE/chattering, common-survivor RMSE, and full-episode metrics).
  4. Exact v3 Mode 3 kappa_norm sweep & coverage fraction, plus full Phase-3
     direct comparison of delta_c^lin vs delta_c^sym (1900 steps) and hold
     eigenvalue/rank audit.
  5. Genuine MuJoCo central finite-difference directional curvature validation
     at t = 10.5 s (varying epsilon and rollout horizon H with fixed noise).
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

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.bridges import ROS2BridgeConfig, UnitreeGo2ROS2Bridge
from src.learners import MLPCompensator, SlowJacobianLearner
from src.plants import UnitreeGo2MuJoCoPlant
from experiments.run_comprehensive_empirical_validation import CANONICAL_DR_CONFIGS


class AblatedSlowJacobianLearner(SlowJacobianLearner):
    """Subclass supporting clean Mode 2 secant ablation without mutating core library."""

    def __init__(self, *args, mode2_variant: str = "full", **kwargs):
        super().__init__(*args, **kwargs)
        self.mode2_variant = mode2_variant  # "full", "zero_secant", "kinematic_only"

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

        # Mirror parent step_adaptation identically, differing ONLY in L_mode2
        if self.prev_regime is not None and regime != self.prev_regime:
            self.S_k = self.contact_damping * self.S_k
        self.prev_regime = regime

        S_curr, de_dx = self.propagate_sensitivity(x, u, nominal_jacobians)
        K_dc = self._compute_dc_gain(nominal_jacobians)
        if K_dc is not None:
            self._last_K_dc = K_dc

        g_curr = self.comp.forward(x, self.theta)
        from src.learners.slow_jacobian_learner import ReplaySample
        sample = ReplaySample(
            x=x.copy(), u=u.copy(), e=e.copy(), g_old=g_curr.copy(),
            S=S_curr, de_dx=de_dx, regime=regime, step_idx=step_idx,
        )
        self.buffer.add(sample)
        self._last_live_sample = (x.copy(), e.copy())

        H_geom_unreg, H_hat, CRB_hat, G_buf = self.compute_buffer_operators(
            self.theta, K_dc=K_dc
        )
        CRB_sym = 0.5 * (CRB_hat + CRB_hat.T)
        G_hat = G_buf

        H_sym = 0.5 * (H_hat + H_hat.T)
        J_total_sym = H_sym + CRB_sym
        eig_H = np.linalg.eigvalsh(H_sym)
        eig_J = np.linalg.eigvalsh(J_total_sym)
        lam_max_H_exact = float(eig_H[-1])
        lam_max_J_exact = float(eig_J[-1])
        lam_max_J_true_eff = max(lam_max_H_exact, lam_max_J_exact)

        sv = np.linalg.svd(H_geom_unreg, compute_uv=False)
        num_rank = int(np.sum(sv > 0.022 * max(float(sv[0]), 1e-8)))

        if len(self.theta_history) < 3:
            for _ in range(4):
                lam_max_H_pi, self.v_power = self.power_iteration_1step(H_sym, self.v_power)
                lam_max_J_pi, self.v_power_total = self.power_iteration_1step(
                    J_total_sym, self.v_power_total
                )
        else:
            lam_max_H_pi, self.v_power = self.power_iteration_1step(H_sym, self.v_power)
            lam_max_J_pi, self.v_power_total = self.power_iteration_1step(
                J_total_sym, self.v_power_total
            )

        lam_H_est = lam_max_H_exact if self.use_exact_eig else lam_max_H_pi
        lam_J_est = lam_max_J_exact if self.use_exact_eig else lam_max_J_pi

        self.theta_history.append(self.theta.copy())
        self.grad_history.append(G_hat.copy())
        if len(self.theta_history) > (self.secant_window_tau + 4):
            self.theta_history.pop(0)
            self.grad_history.pop(0)

        norm_d_theta = 0.0
        if len(self.theta_history) > self.secant_window_tau:
            d_theta = self.theta - self.theta_history[-self.secant_window_tau - 1]
            norm_d_theta = float(np.linalg.norm(d_theta))
            # Secant zeroed out:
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
            "L_active": float(L_mode2),
            "L_mode2": float(L_mode2),
            "lam_max_H_exact": lam_max_H_exact,
            "lam_max_H_pi": lam_max_H_pi,
            "lam_max_J_exact": lam_max_J_exact,
            "lam_max_J_true_eff": lam_max_J_true_eff,
            "num_rank_H": float(num_rank),
            "delta_lambda_kin": float(delta_lambda_kin),
        }


def run_trial_with_prefall(job: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    """Run one 26.0 s v3 trial and report full-episode + pre-fall Phase-3 metrics."""
    tag = job["tag"]
    mode = job["mode"]
    seed = job["seed"]
    terrain = job["terrain"]
    payload = job["payload"]
    bsize = job.get("buffer_size", 32)
    strat = job.get("stratified", True)
    eta = job.get("eta", 1.68)
    fixed_step = job.get("fixed_step_size", 0.045)
    kappa = job.get("kappa_norm_bound", 0.42)
    mode2_var = job.get("mode2_variant", "full")

    is_fixed_nominal = (mode == "fixed_nominal")
    learner_mode_cfg = "fixed_clipping" if is_fixed_nominal else mode
    provide_nom_jacs = (mode != "slow_jacobian_mode2")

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
        seed=seed + 5, mode2_variant=mode2_var,
    )

    x = plant.reset()
    total_steps = 2600
    phase1_end, phase2_end = 350, 700
    tau12_prev = np.zeros(12, dtype=float)
    track_err = np.zeros(total_steps)
    torque_rate = np.zeros(total_steps)
    comp_tau12_hist = np.zeros((total_steps, 12), dtype=float)
    rank_arr = np.zeros(total_steps)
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
        rank_arr[k] = info["num_rank_H"]
        if sim_plant.is_fallen() and fell_step < 0:
            fell_step = k
        x = x_next

    p3 = np.arange(phase2_end, total_steps)
    hold = np.arange(1250, 1601)
    post_hold = np.arange(1600, 1950)
    d2 = 0.25 * np.diff(comp_tau12_hist[p3], n=2, axis=0)
    comp_chatt = float(np.mean(np.sqrt(np.mean(d2 ** 2, axis=1))))

    fell_at_s = float(fell_step * 0.01) if fell_step >= 0 else -1.0
    pre_phase3_fall = bool(0 <= fell_step < phase2_end)
    phase3_fall = bool(fell_step >= phase2_end)

    # Pre-fall Phase-3 metrics (for Phase-3-reachable trials: [700, fell_step) or [700, 2600))
    if pre_phase3_fall:
        prefall_p3_rmse = None
        prefall_p3_chatt = None
        prefall_p3_rate = None
        p3_survived_s = 0.0
    else:
        end_k = fell_step if fell_step >= phase2_end else total_steps
        pf_idx = np.arange(phase2_end, max(phase2_end + 3, end_k))
        prefall_p3_rmse = float(np.sqrt(np.mean(track_err[pf_idx] ** 2)))
        prefall_p3_rate = float(np.mean(torque_rate[pf_idx]))
        d2_pf = 0.25 * np.diff(comp_tau12_hist[pf_idx], n=2, axis=0)
        prefall_p3_chatt = float(np.mean(np.sqrt(np.mean(d2_pf ** 2, axis=1))))
        p3_survived_s = float((end_k - phase2_end) * 0.01)

    return tag, {
        "seed": int(seed),
        "terrain": str(terrain),
        "payload": float(payload),
        "phase3_rmse": float(np.sqrt(np.mean(track_err[p3] ** 2))),
        "mean_torque_rate": float(np.mean(torque_rate[p3])),
        "comp_chattering": comp_chatt,
        "post_hold_peak": float(np.max(track_err[post_hold])),
        "min_rank_hold": float(np.min(rank_arr[hold])),
        "fell": 1.0 if fell_step >= 0 else 0.0,
        "fell_at_s": fell_at_s,
        "pre_phase3_fall": pre_phase3_fall,
        "phase3_fall": phase3_fall,
        "p3_survived_s": p3_survived_s,
        "prefall_p3_rmse": prefall_p3_rmse,
        "prefall_p3_chatt": prefall_p3_chatt,
        "prefall_p3_rate": prefall_p3_rate,
    }


def run_v3_spectral_and_mode3_checks() -> Dict[str, Any]:
    """Run exact v3 checks for Mode 3 kappa sweep, delta_c^lin vs delta_c^sym, and hold eigenvalues."""
    out: Dict[str, Any] = {}

    # 1. Mode 1 nominal v3: delta_c^lin vs delta_c^sym across all 1900 Phase-3 steps + Mode 3 ratio + hold eigenvalues
    seed = 42
    sim_plant = UnitreeGo2MuJoCoPlant(dt=0.01, sim_dt=0.002, process_noise_std=0.0018, provide_nominal_jacobians=True, seed=seed)
    bridge_cfg = ROS2BridgeConfig(control_rate_hz=100.0, learner_mode="slow_jacobian_mode1", buffer_size=32, num_regimes=4, eta=1.68, damping_lambda=0.08, use_isaac_nominal_jacobians=True)
    plant = UnitreeGo2ROS2Bridge(config=bridge_cfg, sim_plant=sim_plant, seed=seed)
    comp = MLPCompensator(state_dim=12, control_dim=6, hidden_dim=10, seed=101)
    cal_lrn = SlowJacobianLearner(compensator=comp, state_dim=12, control_dim=6, mode="slow_jacobian_mode1", buffer_size=32, num_regimes=4, stratified=True, eta=1.68, damping_lambda=0.08, kappa_norm_bound=0.42, use_kdc_metric=True, use_lag_compensation=False, seed=seed + 5)
    learner = SlowJacobianLearner(compensator=comp, state_dim=12, control_dim=6, mode="slow_jacobian_mode1", buffer_size=32, num_regimes=4, stratified=True, eta=1.68, damping_lambda=0.08, kappa_norm_bound=0.42, use_kdc_metric=True, use_lag_compensation=False, seed=seed + 5)

    x = plant.reset()
    rel_diffs, dc_lin_list, dc_sym_list, min_re_list, max_im_list = [], [], [], [], []
    r_frob_list, cov_042, cov_100, pi_H_err = [], [], [], []
    hold_lam24, hold_lb24, hold_sv1, hold_ranks = [], [], [], []

    for k in range(2600):
        sim_plant.set_deployment_mismatch(k >= 350)
        adapt_active = (k >= 700)
        x_ref = plant.get_reference(k)
        u = plant.compute_base_control(x, x_ref) - learner.predict_compensator(x)
        x_next = plant.step(x, u)
        e = plant.compute_residual_error(x, x_next, u, x_ref)
        regime = plant.get_regime_label(x)
        j_nom = sim_plant.get_nominal_jacobians(x, u)
        if k < 350:
            info = learner.step_adaptation(x, u, e, regime, k, nominal_jacobians=j_nom, adapt_enabled=False)
            cal_lrn.step_adaptation(x, u, e, regime, k, nominal_jacobians=j_nom, adapt_enabled=True)
            learner.theta = cal_lrn.theta.copy()
            learner.theta_bar = cal_lrn.theta.copy()
            learner.theta_prev_1 = cal_lrn.theta_prev_1.copy()
            learner.theta_prev_2 = cal_lrn.theta_prev_2.copy()
            learner.S_k = cal_lrn.S_k.copy()
        else:
            info = learner.step_adaptation(x, u, e, regime, k, nominal_jacobians=j_nom, adapt_enabled=adapt_active)

        if k >= 700:
            H_geom, H_k, CRB_k, _ = learner.compute_buffer_operators()
            J_k = H_k + CRB_k
            J_sym = 0.5 * (J_k + J_k.T)
            evs = np.linalg.eigvals(J_k)
            re, im = np.real(evs), np.imag(evs)
            valid = re > 1e-12
            dc_lin = float(np.min(2.0 * re[valid] / (np.abs(evs[valid]) ** 2)))
            lam_sym = float(np.max(np.linalg.eigvalsh(J_sym)))
            dc_sym = 2.0 / lam_sym
            dc_lin_list.append(dc_lin)
            dc_sym_list.append(dc_sym)
            rel_diffs.append(abs(dc_lin - dc_sym) / dc_lin)
            min_re_list.append(float(np.min(re)))
            max_im_list.append(float(np.max(np.abs(im))))

            CRB_sym = 0.5 * (CRB_k + CRB_k.T)
            frob = float(np.linalg.norm(CRB_k, ord="fro"))
            spec_crb = float(np.linalg.norm(CRB_sym, ord=2))
            lam_H_ex = float(np.max(np.linalg.eigvalsh(H_k)))
            r_frob_list.append(spec_crb / max(frob, 1e-12))
            cov_042.append(float((info["lam_max_H_pi"] + 0.42 * frob) >= lam_sym))
            cov_100.append(float((lam_H_ex + 1.0 * frob) >= lam_sym - 1e-9))
            pi_H_err.append(abs(info["lam_max_H_pi"] - lam_H_ex) / max(lam_H_ex, 1e-12))

            if 1250 <= k <= 1600:
                th1 = learner.theta[60:]
                dyn_s = [s for r_i in (1, 2, 3) for s in learner.buffer.buckets[r_i]]
                phi_dyn = np.array([np.tanh(comp.W_0 @ s.x + comp.b_0 + th1 * (comp.U_0 @ s.x)) for s in dyn_s])
                C_phi = (phi_dyn.T @ phi_dyn) / float(len(dyn_s))
                ev_phi = np.sort(np.linalg.eigvalsh(C_phi))[::-1]
                ev_sig = np.sort(np.linalg.eigvalsh(H_geom))[::-1]
                hold_lb24.append(0.75 * float(ev_phi[3]))
                hold_lam24.append(float(ev_sig[23]))
                hold_sv1.append(float(ev_sig[0]))
                hold_ranks.append(float(info["num_rank_H"]))
        x = x_next

    out["v3_delta_c_comparison"] = {
        "n_steps": len(rel_diffs),
        "dc_lin_mean": float(np.mean(dc_lin_list)),
        "dc_sym_mean": float(np.mean(dc_sym_list)),
        "rel_diff_mean_pct": float(100.0 * np.mean(rel_diffs)),
        "rel_diff_median_pct": float(100.0 * np.median(rel_diffs)),
        "rel_diff_max_pct": float(100.0 * np.max(rel_diffs)),
        "min_re_global": float(np.min(min_re_list)),
        "max_im_global": float(np.max(max_im_list)),
    }
    out["v3_mode3_ratio_check"] = {
        "r_frob_mean": float(np.mean(r_frob_list)),
        "r_frob_min": float(np.min(r_frob_list)),
        "r_frob_max": float(np.max(r_frob_list)),
        "frac_covered_kappa_042": float(np.mean(cov_042)),
        "frac_covered_weyl_100": float(np.mean(cov_100)),
        "pi_H_rel_err_mean_pct": float(100.0 * np.mean(pi_H_err)),
        "pi_H_rel_err_median_pct": float(100.0 * np.median(pi_H_err)),
    }
    out["v3_hold_eigenvalues"] = {
        "min_lb24": float(np.min(hold_lb24)),
        "min_act24": float(np.min(hold_lam24)),
        "min_lb24_over_sv1": float(np.min(np.array(hold_lb24) / np.array(hold_sv1))),
        "min_act24_over_sv1": float(np.min(np.array(hold_lam24) / np.array(hold_sv1))),
        "min_rank_eps": float(np.min(hold_ranks)),
    }
    return out


def run_genuine_fd_curvature_validation() -> Dict[str, Any]:
    """
    Genuine independent finite-difference closed-loop directional curvature
    validation in 18-DOF MuJoCo at t = 10.5 s (k_0 = 1050).

    Explicit protocol:
      - Snapshot full MuJoCo physics state (qpos, qvel, ctrl), bridge velocity
        filter state, and frozen parameter theta_0 at k_0 = 1050 on nominal Mode 1.
      - Differentiate the frozen-parameter closed-loop windowed surrogate gradient:
            G_roll(theta) = (1 / (H - H_burn)) sum_{j=H_burn}^{H-1} J_eff(x_j(theta), theta)^T e_j(theta) + lambda theta
        holding initial physics state, reference trajectory, and common random
        noise realization {w_j} fixed, with adaptation disabled (constant theta).
      - Central differences along leading unit eigenvector v_1 of sym(H_win + CRB_win)
        for perturbation amplitudes eps in {1e-4, 5e-4, 1e-3, 5e-3} and horizons
        H in {30, 50, 80} (H_burn = 10), comparing against:
          * Static curvature v_1^T H_win v_1 (fixed-state GGN),
          * Analytical chain-rule surrogate v_1^T sym(H_win + CRB_win) v_1.
    """
    seed = 42
    sim_plant = UnitreeGo2MuJoCoPlant(dt=0.01, sim_dt=0.002, process_noise_std=0.0018, provide_nominal_jacobians=True, seed=seed)
    bridge_cfg = ROS2BridgeConfig(control_rate_hz=100.0, learner_mode="slow_jacobian_mode1", buffer_size=32, num_regimes=4, eta=1.68, damping_lambda=0.08, use_isaac_nominal_jacobians=True)
    plant = UnitreeGo2ROS2Bridge(config=bridge_cfg, sim_plant=sim_plant, seed=seed)
    comp = MLPCompensator(state_dim=12, control_dim=6, hidden_dim=10, seed=101)
    cal_lrn = SlowJacobianLearner(compensator=comp, state_dim=12, control_dim=6, mode="slow_jacobian_mode1", buffer_size=32, num_regimes=4, stratified=True, eta=1.68, damping_lambda=0.08, kappa_norm_bound=0.42, use_kdc_metric=True, use_lag_compensation=False, seed=seed + 5)
    learner = SlowJacobianLearner(compensator=comp, state_dim=12, control_dim=6, mode="slow_jacobian_mode1", buffer_size=32, num_regimes=4, stratified=True, eta=1.68, damping_lambda=0.08, kappa_norm_bound=0.42, use_kdc_metric=True, use_lag_compensation=False, seed=seed + 5)

    x = plant.reset()
    k0 = 1050
    for k in range(k0):
        sim_plant.set_deployment_mismatch(k >= 350)
        adapt_active = (k >= 700)
        x_ref = plant.get_reference(k)
        u = plant.compute_base_control(x, x_ref) - learner.predict_compensator(x)
        x_next = plant.step(x, u)
        e = plant.compute_residual_error(x, x_next, u, x_ref)
        regime = plant.get_regime_label(x)
        j_nom = sim_plant.get_nominal_jacobians(x, u)
        if k < 350:
            learner.step_adaptation(x, u, e, regime, k, nominal_jacobians=j_nom, adapt_enabled=False)
            cal_lrn.step_adaptation(x, u, e, regime, k, nominal_jacobians=j_nom, adapt_enabled=True)
            learner.theta = cal_lrn.theta.copy()
            learner.theta_bar = cal_lrn.theta.copy()
            learner.theta_prev_1 = cal_lrn.theta_prev_1.copy()
            learner.theta_prev_2 = cal_lrn.theta_prev_2.copy()
            learner.S_k = cal_lrn.S_k.copy()
        else:
            learner.step_adaptation(x, u, e, regime, k, nominal_jacobians=j_nom, adapt_enabled=adapt_active)
        x = x_next

    # Snapshot exact MuJoCo & bridge state at k0 = 1050
    snap_qpos = sim_plant.data.qpos.copy()
    snap_qvel = sim_plant.data.qvel.copy()
    snap_ctrl = sim_plant.data.ctrl.copy()
    snap_time = float(sim_plant.data.time)
    snap_x = x.copy()
    snap_theta0 = learner.theta.copy()
    snap_K_dc = learner._last_K_dc.copy()
    snap_bridge_qdot = getattr(plant, "_qdot_filt", None)
    if snap_bridge_qdot is not None:
        snap_bridge_qdot = snap_bridge_qdot.copy()
    snap_plant_qdot = getattr(sim_plant, "_qdot_filt", None)
    if snap_plant_qdot is not None:
        snap_plant_qdot = snap_plant_qdot.copy()
    # Also snapshot buffer operators at k0
    _, H_buf, CRB_buf, _ = learner.compute_buffer_operators()

    def rollout_window(theta_val: np.ndarray, H: int, H_burn: int, noise_seed: int = 12345, collect_ops: bool = False):
        # Deterministic plant reset + exact snapshot restoration
        sp = UnitreeGo2MuJoCoPlant(dt=0.01, sim_dt=0.002, process_noise_std=0.0, provide_nominal_jacobians=True, seed=noise_seed)
        sp.reset()
        sp.set_deployment_mismatch(True)
        sp.data.qpos[:] = snap_qpos
        sp.data.qvel[:] = snap_qvel
        sp.data.ctrl[:] = snap_ctrl
        sp.data.time = snap_time
        import mujoco
        mujoco.mj_forward(sp.model, sp.data)
        if snap_plant_qdot is not None and hasattr(sp, "_qdot_filt"):
            sp._qdot_filt = snap_plant_qdot.copy()

        # Use deterministic zero-noise MuJoCo rollout (common random numbers = 0 noise)
        # so central finite differences isolate smooth closed-loop physics response
        xk = snap_x.copy()
        p = comp.param_dim
        G_acc = np.zeros(p, dtype=float)
        H_acc = np.zeros((p, p), dtype=float)
        CRB_acc = np.zeros((p, p), dtype=float)
        S_loc = np.zeros((12, p), dtype=float)
        prev_reg = None
        traj_x, traj_e = [], []

        for j in range(H):
            k_cur = k0 + j
            x_ref = sp.get_reference(k_cur)
            u = sp.compute_base_control(xk, x_ref) - comp.forward(xk, theta_val)
            x_next = sp.step(xk, u)
            e = sp.compute_residual_error(xk, x_next, u, x_ref)
            reg = sp.get_regime_label(xk)
            if collect_ops:
                if prev_reg is not None and reg != prev_reg:
                    S_loc *= 0.70
                prev_reg = reg
                df_dx, df_du, du_base_dx, de_dx = sp.get_nominal_jacobians(xk, u)
                J_g = comp.parameter_jacobian(xk, theta_val)
                dg_dx = comp.state_jacobian(xk, theta_val)
                Phi_k = df_dx + df_du @ (du_base_dx - 0.18 * dg_dx)
                sr = float(np.max(np.abs(np.linalg.eigvals(Phi_k))))
                if sr > 0.995:
                    Phi_k *= 0.985 / sr
                J_eff = snap_K_dc @ J_g
                if j >= H_burn:
                    H_acc += J_eff.T @ J_eff
                    CRB_acc += J_eff.T @ (de_dx @ S_loc)
                S_loc = Phi_k @ S_loc + df_du @ J_g

            if j >= H_burn:
                J_eff = snap_K_dc @ comp.parameter_jacobian(xk, theta_val)
                G_acc += J_eff.T @ e
                traj_x.append(xk.copy())
                traj_e.append(e.copy())
            xk = x_next

        n_eff = float(H - H_burn)
        G_bar = G_acc / n_eff + 0.08 * theta_val
        if collect_ops:
            H_win = H_acc / n_eff + 0.08 * np.eye(p)
            CRB_win = CRB_acc / n_eff
            return G_bar, H_win, CRB_win, traj_x, traj_e
        return G_bar

    results_by_H: Dict[str, Any] = {}
    for H, H_burn in [(30, 10), (50, 15), (80, 20)]:
        G0, H_win, CRB_win, traj_x, traj_e = rollout_window(snap_theta0, H, H_burn, collect_ops=True)
        J_win_sym = 0.5 * ((H_win + CRB_win) + (H_win + CRB_win).T)
        evals, evecs = np.linalg.eigh(J_win_sym)
        v1 = evecs[:, -1]
        v1 = v1 / np.linalg.norm(v1)

        # Also check buffer's leading eigenvector v_buf
        J_buf_sym = 0.5 * ((H_buf + CRB_buf) + (H_buf + CRB_buf).T)
        _, evecs_buf = np.linalg.eigh(J_buf_sym)
        v_buf = evecs_buf[:, -1]
        v_buf = v_buf / np.linalg.norm(v_buf)

        static_v1 = float(v1 @ H_win @ v1)
        chain_v1 = float(v1 @ J_win_sym @ v1)
        static_vbuf = float(v_buf @ H_win @ v_buf)
        chain_vbuf = float(v_buf @ J_win_sym @ v_buf)
        buf_H_vbuf = float(v_buf @ H_buf @ v_buf)
        buf_J_vbuf = float(v_buf @ J_buf_sym @ v_buf)

        eps_sweep = []
        for eps in [1e-4, 5e-4, 1e-3, 5e-3]:
            Gp = rollout_window(snap_theta0 + eps * v1, H, H_burn, collect_ops=False)
            Gm = rollout_window(snap_theta0 - eps * v1, H, H_burn, collect_ops=False)
            fd_v1 = float(v1 @ ((Gp - Gm) / (2.0 * eps)))

            # Fixed-state static FD (only compensator g(x_j, theta) perturbed via K_dc relinearization, states fixed)
            # Direct static derivative of G_roll holding x_j fixed (no closed-loop rollout feedback):
            # Note: with states x_j fixed and e_j fixed, only J_eff(x_j, theta) changes; with K_dc relinearization, e_j changes by K_dc dg
            Gp_b = rollout_window(snap_theta0 + eps * v_buf, H, H_burn, collect_ops=False)
            Gm_b = rollout_window(snap_theta0 - eps * v_buf, H, H_burn, collect_ops=False)
            fd_vbuf = float(v_buf @ ((Gp_b - Gm_b) / (2.0 * eps)))

            eps_sweep.append({
                "eps": eps,
                "fd_closed_loop_v1": fd_v1,
                "fd_closed_loop_vbuf": fd_vbuf,
            })

        results_by_H[f"H{H}_burn{H_burn}"] = {
            "H": H,
            "H_burn": H_burn,
            "v1_static_H_win": static_v1,
            "v1_chain_J_win": chain_v1,
            "vbuf_static_H_win": static_vbuf,
            "vbuf_chain_J_win": chain_vbuf,
            "vbuf_H_buf": buf_H_vbuf,
            "vbuf_J_buf": buf_J_vbuf,
            "eps_sweep": eps_sweep,
        }

    return {"k0": k0, "t0_s": 10.5, "horizons": results_by_H}


def summarize_dr_group(trials: List[Dict[str, Any]], common_seeds: List[int]) -> Dict[str, Any]:
    all_rmse = [t["phase3_rmse"] for t in trials]
    all_chatt = [t["comp_chattering"] for t in trials]
    all_rate = [t["mean_torque_rate"] for t in trials]
    reach = [t for t in trials if not t["pre_phase3_fall"]]
    surv = [t for t in trials if t["fell"] < 0.5]
    comm = [t for t in trials if t["seed"] in common_seeds]

    pf_rmses = [t["prefall_p3_rmse"] for t in reach if t["prefall_p3_rmse"] is not None]
    pf_chatts = [t["prefall_p3_chatt"] for t in reach if t["prefall_p3_chatt"] is not None]
    p3_surv_times = [t["p3_survived_s"] for t in reach]
    fall_times = [(t["seed"], t["terrain"], t["fell_at_s"]) for t in trials if t["fell"] >= 0.5]

    return {
        "n_trials": len(trials),
        "fails": int(sum(1 for t in trials if t["fell"] >= 0.5)),
        "pre_p3_fails": int(sum(1 for t in trials if t["pre_phase3_fall"])),
        "p3_fails": int(sum(1 for t in trials if t["phase3_fall"])),
        "surv_count": len(surv),
        "all10_rmse_mean": float(np.mean(all_rmse)),
        "all10_rmse_std": float(np.std(all_rmse)),
        "all10_chatt_mean": float(np.mean(all_chatt)),
        "all10_rate_mean": float(np.mean(all_rate)),
        "reach_n": len(reach),
        "reach_full_rmse_mean": float(np.mean([t["phase3_rmse"] for t in reach])) if reach else 0.0,
        "reach_prefall_rmse_mean": float(np.mean(pf_rmses)) if pf_rmses else 0.0,
        "reach_prefall_rmse_std": float(np.std(pf_rmses)) if pf_rmses else 0.0,
        "reach_prefall_chatt_mean": float(np.mean(pf_chatts)) if pf_chatts else 0.0,
        "reach_mean_p3_time_s": float(np.mean(p3_surv_times)) if p3_surv_times else 0.0,
        "surv_rmse_mean": float(np.mean([t["phase3_rmse"] for t in surv])) if surv else 0.0,
        "surv_chatt_mean": float(np.mean([t["comp_chattering"] for t in surv])) if surv else 0.0,
        "common5_rmse_mean": float(np.mean([t["phase3_rmse"] for t in comm])) if comm else 0.0,
        "common5_chatt_mean": float(np.mean([t["comp_chattering"] for t in comm])) if comm else 0.0,
        "fall_times": fall_times,
        "per_trial": trials,
    }


def main() -> None:
    t0 = time.time()
    jobs: List[Dict[str, Any]] = []

    # Nominal 26.0 s targeted ablations (exact seed=42, compliant, 3.8 kg)
    nom_specs = [
        ("nom_mode1_strat", "slow_jacobian_mode1", 32, True, 1.68, 0.045, 0.42, "full"),
        ("nom_mode1_fifo", "slow_jacobian_mode1", 32, False, 1.68, 0.045, 0.42, "full"),
        ("nom_mode3_strat", "slow_jacobian_mode3", 32, True, 1.68, 0.045, 0.42, "full"),
        ("nom_mode3_fifo", "slow_jacobian_mode3", 32, False, 1.68, 0.045, 0.42, "full"),
        ("nom_mode2_full", "slow_jacobian_mode2", 32, True, 1.68, 0.045, 0.42, "full"),
        ("nom_mode2_zero_secant", "slow_jacobian_mode2", 32, True, 1.68, 0.045, 0.42, "zero_secant"),
        ("nom_mode2_kinematic_only", "slow_jacobian_mode2", 32, True, 1.68, 0.045, 0.42, "kinematic_only"),
        # Mode 3 kappa sweep on exact v3 nominal
        ("nom_mode3_k000", "slow_jacobian_mode3", 32, True, 1.68, 0.045, 0.00, "full"),
        ("nom_mode3_k025", "slow_jacobian_mode3", 32, True, 1.68, 0.045, 0.25, "full"),
        ("nom_mode3_k065", "slow_jacobian_mode3", 32, True, 1.68, 0.045, 0.65, "full"),
        ("nom_mode3_k100", "slow_jacobian_mode3", 32, True, 1.68, 0.045, 1.00, "full"),
    ]
    for tag, mode, bsize, strat, eta, fs, kap, m2v in nom_specs:
        jobs.append({
            "tag": tag, "mode": mode, "seed": 42, "terrain": "compliant", "payload": 3.8,
            "buffer_size": bsize, "stratified": strat, "eta": eta, "fixed_step_size": fs,
            "kappa_norm_bound": kap, "mode2_variant": m2v,
        })

    # DR N=10 suite for all key single-trajectory methods + new ablations
    dr_specs = [
        ("dr_ggn_fifo32", "fixed_dist_ggn", 32, False, 1.68, 0.045, 0.42, "full"),
        ("dr_ggn_strat32", "fixed_dist_ggn", 32, True, 1.68, 0.045, 0.42, "full"),
        ("dr_ggn_cons", "fixed_dist_ggn", 32, True, 0.84, 0.045, 0.42, "full"),
        ("dr_mode1_strat", "slow_jacobian_mode1", 32, True, 1.68, 0.045, 0.42, "full"),
        ("dr_mode1_fifo", "slow_jacobian_mode1", 32, False, 1.68, 0.045, 0.42, "full"),
        ("dr_mode2_full", "slow_jacobian_mode2", 32, True, 1.68, 0.045, 0.42, "full"),
        ("dr_mode2_zero_secant", "slow_jacobian_mode2", 32, True, 1.68, 0.045, 0.42, "zero_secant"),
        ("dr_mode2_kinematic_only", "slow_jacobian_mode2", 32, True, 1.68, 0.045, 0.42, "kinematic_only"),
        ("dr_mode3_strat", "slow_jacobian_mode3", 32, True, 1.68, 0.045, 0.42, "full"),
        ("dr_mode3_fifo", "slow_jacobian_mode3", 32, False, 1.68, 0.045, 0.42, "full"),
        ("dr_mode3_k100", "slow_jacobian_mode3", 32, True, 1.68, 0.045, 1.00, "full"),
    ]
    for tag, mode, bsize, strat, eta, fs, kap, m2v in dr_specs:
        for seed, ter, pay in CANONICAL_DR_CONFIGS:
            jobs.append({
                "tag": tag, "mode": mode, "seed": seed, "terrain": ter, "payload": pay,
                "buffer_size": bsize, "stratified": strat, "eta": eta, "fixed_step_size": fs,
                "kappa_norm_bound": kap, "mode2_variant": m2v,
            })

    n_workers = min(8, os.cpu_count() or 4)
    print(f"Running {len(jobs)} targeted ablation trials across {n_workers} workers...", flush=True)
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for tag, res in ex.map(run_trial_with_prefall, jobs):
            grouped.setdefault(tag, []).append(res)

    print(f"Parallel trials done in {time.time() - t0:.1f}s. Running v3 spectral & FD curvature checks...", flush=True)
    v3_checks = run_v3_spectral_and_mode3_checks()
    fd_check = run_genuine_fd_curvature_validation()

    common5 = [42, 101, 202, 707, 808]
    nom_summary = {k: v[0] for k, v in grouped.items() if k.startswith("nom_")}
    dr_summary = {k: summarize_dr_group(v, common5) for k, v in grouped.items() if k.startswith("dr_")}

    out_payload = {
        "schema": "v3_shared_p1_lagF_kdcT_eta168",
        "elapsed_s": round(time.time() - t0, 2),
        "nominal_ablations": nom_summary,
        "dr_ablations": dr_summary,
        "v3_checks": v3_checks,
        "fd_curvature_validation": fd_check,
    }
    out_path = ROOT / "results" / "galatolo_review_ablations.json"
    out_path.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    print(f"\nSaved all results to {out_path} ({time.time() - t0:.1f}s total).\n")

    print("=== NOMINAL ABLATIONS ===")
    for k, r in nom_summary.items():
        print(f"  {k:26s}: RMSE={r['phase3_rmse']:.3f}  Rate={r['mean_torque_rate']:6.1f}  Chatt={r['comp_chattering']:.3f}  Pk={r['post_hold_peak']:.3f}  Rk={int(r['min_rank_hold']):2d}  Fell={r['fell_at_s']}")

    print("\n=== DR N=10 ABLATIONS (All10 / Reach-PreFall / Common-5 / Fails) ===")
    for k, s in dr_summary.items():
        print(
            f"  {k:24s}: Surv={s['surv_count']:2d}/10 (pre={s['pre_p3_fails']},p3={s['p3_fails']})  "
            f"MeanP3t={s['reach_mean_p3_time_s']:5.2f}s  "
            f"All10={s['all10_rmse_mean']:.3f}  PreFall={s['reach_prefall_rmse_mean']:.3f} (ch={s['reach_prefall_chatt_mean']:.3f})  "
            f"Comm5={s['common5_rmse_mean']:.3f} (ch={s['common5_chatt_mean']:.3f})  SurvOnly={s['surv_rmse_mean']:.3f}"
        )

    print("\n=== V3 SPECTRAL & MODE 3 CHECKS ===")
    print(json.dumps(v3_checks, indent=2))

    print("\n=== GENUINE MUJOCO FD CURVATURE VALIDATION (t=10.5s) ===")
    print(json.dumps(fd_check, indent=2))


if __name__ == "__main__":
    main()
