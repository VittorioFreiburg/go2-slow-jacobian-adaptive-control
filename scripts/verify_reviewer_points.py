"""
Standalone Deterministic Verification Script for Peer-Review Technical Points
Unitree Go2 Single-Trajectory STO Adaptive Control (Lippi & Galatolo, ROBOVIS 2027).

Related Theory:
  Galatolo & Lippi (2026), arXiv:2611.15649; Lippi (2026), ICINCO
  DOI: 10.5220/0015198100004979; Galatolo (2022), CMP DOI: 10.1007/s00220-022-04444-4.

Empirically verifies all 6 technical points raised in the peer review:
  1. Check 1 (Review Sec. 6.3): Isolating CRB_k on the SAME Stratified Buffer B_k
     across Nominal 18-DOF MuJoCo and N=10 Domain-Randomized ROS 2 emulation seeds.
  2. Check 2 (Review Sec. 2): Nonsymmetric linear stability threshold delta_c^lin
     vs. symmetric numerical-range proxy delta_c^sym in Eq. (7).
  3. Check 3 (Review Sec. 3.2): Omitted Gauss-Newton residual derivative ratio_GN(k)
     and regularized sensitivity filter S_k vs. unregularized S_k^exact.
  4. Check 4 (Review Sec. 4): Pointwise feature rank lambda_q(C_{phi,dyn}(theta_k))
     in Proposition 1 / Eq. (24) during standing hold k in [1250, 1600].
  5. Check 5 (Review Sec. 5): Mode 3 Frobenius ratio r_Frob(k), 1-step warm-started
     power iteration error, and common Lyapunov P-norm contraction (Appendix B).
  6. Check 6 (Review Sec. 6.1): Actuator saturation & wrench allocation clipping
     diagnostics in severe DR falls vs. survived trials (Mode 1 & Ideal STO).

Outputs:
  - results/reviewer_verification_summary.json
  - Concise Markdown summary tables printed to stdout.
"""

from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
from scipy.linalg import solve_discrete_lyapunov

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.bridges.go2_ros2_bridge import ROS2BridgeConfig, UnitreeGo2ROS2Bridge
from src.learners.slow_jacobian_learner import MLPCompensator, SlowJacobianLearner
from src.plants.unitree_go2_mujoco import (
    UnitreeGo2MuJoCoEnsemble,
    UnitreeGo2MuJoCoPlant,
    quat_to_rpy,
)

# Exact N = 10 Domain-Randomized ROS 2 Emulation configurations from Table 3
DR_CONFIGS: List[Dict[str, Any]] = [
    {"seed": 42, "terrain": "compliant", "payload": 3.8},
    {"seed": 101, "terrain": "compliant", "payload": 3.2},
    {"seed": 202, "terrain": "compliant", "payload": 4.4},
    {"seed": 303, "terrain": "rigid", "payload": 3.8},
    {"seed": 404, "terrain": "rigid", "payload": 3.0},
    {"seed": 505, "terrain": "rigid", "payload": 4.6},
    {"seed": 606, "terrain": "slippery", "payload": 3.8},
    {"seed": 707, "terrain": "slippery", "payload": 3.4},
    {"seed": 808, "terrain": "yielding", "payload": 3.8},
    {"seed": 909, "terrain": "yielding", "payload": 4.2},
]


# =============================================================================
# Core Helper Diagnostics (from Reviewer Verification Specification)
# =============================================================================

def check_nonsymmetric_stability_bound(H_k: np.ndarray, CRB_k: np.ndarray) -> dict:
    """
    Review Sec. 2: Compares exact nonsymmetric linear stability threshold
    delta_c^lin = min_j (2 Re lambda_j / |lambda_j|^2) against
    symmetric numerical-range proxy delta_c^sym = 2 / lambda_max(sym(J_k)).
    """
    J_k = H_k + CRB_k
    J_sym = 0.5 * (J_k + J_k.T)

    eigvals = np.linalg.eigvals(J_k)
    real_parts = np.real(eigvals)
    imag_parts = np.imag(eigvals)
    abs_sq = np.abs(eigvals) ** 2

    # Filter positive real parts (coercive modes)
    valid = real_parts > 1e-12
    delta_c_lin = float(np.min(2.0 * real_parts[valid] / abs_sq[valid]))
    lam_max_sym = float(np.max(np.linalg.eigvalsh(J_sym)))
    delta_c_sym = 2.0 / lam_max_sym

    max_imag_real_ratio = float(np.max(np.abs(imag_parts[valid]) / real_parts[valid]))
    rel_diff = abs(delta_c_lin - delta_c_sym) / delta_c_lin

    return {
        "delta_c_lin": delta_c_lin,
        "delta_c_sym": delta_c_sym,
        "rel_diff_delta_c": float(rel_diff),
        "max_imag_to_real_ratio": max_imag_real_ratio,
        "min_real_eig": float(np.min(real_parts)),
    }


def check_mode3_and_power_iter(
    H_k: np.ndarray, CRB_k: np.ndarray, lam_power_1step: float, kappa_norm: float = 0.42
) -> dict:
    """
    Review Sec. 5: Evaluates spectral-to-Frobenius ratio of CRB_k and
    1-step power iteration accuracy on H_k.
    """
    CRB_sym = 0.5 * (CRB_k + CRB_k.T)
    spec_norm_crb = float(np.linalg.norm(CRB_sym, ord=2))
    frob_norm_crb = float(np.linalg.norm(CRB_k, ord="fro"))
    frob_ratio = spec_norm_crb / max(frob_norm_crb, 1e-12)

    lam_exact_H = float(np.max(np.linalg.eigvalsh(H_k)))
    power_rel_err = abs(lam_power_1step - lam_exact_H) / max(lam_exact_H, 1e-12)

    J_sym = 0.5 * ((H_k + CRB_k) + (H_k + CRB_k).T)
    lam_max_J_sym = float(np.max(np.linalg.eigvalsh(J_sym)))
    mode3_surrogate = lam_power_1step + kappa_norm * frob_norm_crb
    weyl_certified = lam_exact_H + frob_norm_crb

    return {
        "spec_to_frob_ratio": frob_ratio,
        "covered_by_kappa_042": bool(mode3_surrogate >= lam_max_J_sym),
        "covered_by_weyl_100": bool(weyl_certified >= lam_max_J_sym - 1e-9),
        "power_iter_rel_err": float(power_rel_err),
    }


def check_common_p_norm(A_cl: np.ndarray, Phi_k: np.ndarray, rho_P: float = 0.90) -> dict:
    """
    Review Sec. 5 & Appendix B: Checks whether the time-varying tangent matrix Phi_k
    contracts in the common Lyapunov P-norm of A_cl.
    """
    n = A_cl.shape[0]
    A_scaled = A_cl / rho_P
    # Solve A_scaled^T P A_scaled - P = -I  =>  A_scaled^T P A_scaled - P + I = 0
    P = solve_discrete_lyapunov(A_scaled.T, np.eye(n))
    eigvals_P, eigvecs_P = np.linalg.eigh(P)
    P_half = eigvecs_P @ np.diag(np.sqrt(eigvals_P)) @ eigvecs_P.T
    P_inv_half = eigvecs_P @ np.diag(1.0 / np.sqrt(eigvals_P)) @ eigvecs_P.T

    Phi_P = float(np.linalg.norm(P_half @ Phi_k @ P_inv_half, ord=2))
    delta_Phi_P = float(np.linalg.norm(P_half @ (Phi_k - A_cl) @ P_inv_half, ord=2))
    rho_Phi = float(np.max(np.abs(np.linalg.eigvals(Phi_k))))

    return {
        "Phi_P_norm": Phi_P,
        "delta_Phi_P_norm": delta_Phi_P,
        "contracts_in_P_norm": bool(Phi_P < 1.0),
        "spectral_radius_Phi": rho_Phi,
    }


def check_pointwise_hold_feature_rank(phi_dyn_24x10: np.ndarray) -> dict:
    """
    Review Sec. 4 & Prop. 1: Evaluates eigenvalues of the 10x10 hidden feature
    covariance C_{phi,dyn}(theta_k) = (1/24) sum_{i=1}^{24} phi_i phi_i^T during a standing hold.
    """
    C_phi = (phi_dyn_24x10.T @ phi_dyn_24x10) / float(phi_dyn_24x10.shape[0])
    eigvals_desc = np.sort(np.linalg.eigvalsh(C_phi))[::-1]
    return {
        "lambda_3_C_phi": float(eigvals_desc[2]),
        "lambda_4_C_phi": float(eigvals_desc[3]),
        "lambda_5_C_phi": float(eigvals_desc[4]),
        "lower_bound_rank_24_eig": float(0.75 * eigvals_desc[3]),
    }


# =============================================================================
# Allocation & Substep Torque Diagnostics Helpers (Check 6)
# =============================================================================

def _compute_unclipped_substep_torque(
    plant: UnitreeGo2MuJoCoPlant,
    u_cmd: np.ndarray,
    k_step: int,
    g_hold: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Evaluate both:
      1) tau_alloc_unclip = T_alloc u_k + tau_null (literal Eq. (1) / Check 6 residual)
      2) ctrl_cmd_full = V u_base_sub - T_alloc g_hold + tau_vmc + tau_null (500 Hz substep command)
    """
    q12 = plant.data.qpos[7:19]
    dq12 = plant.data.qvel[6:18]
    rpy = quat_to_rpy(plant.data.sensordata[0:4])
    gyro = plant.data.sensordata[4:7]

    qr_step, dqr_step, ddqr_step, sp, aa = plant._eval_ref_full(float(k_step) * plant.dt)
    tau_null_nom = plant.Pi_null @ (-120.0 * (q12 - plant.q12_stand) - 4.0 * dq12)
    tau_alloc_unclip = (plant.T_alloc @ u_cmd) + tau_null_nom

    # Exact substep control command as in _vmc_step_substep
    u_base_sub = (
        -plant.kp_v * (plant.V_synergy.T @ (q12 - plant.q12_stand) - qr_step)
        - plant.kd_v * (plant.V_synergy.T @ dq12 - dqr_step)
        + (plant.M0_trot_ff * ddqr_step)
    )
    tau_syn_sub = (plant.V_synergy @ u_base_sub) - (plant.T_alloc @ g_hold)

    s_roll = np.array([-1.0, 1.0, -1.0, 1.0], dtype=float)
    s_pitch = np.array([1.0, 1.0, -1.0, -1.0], dtype=float)
    s_left = np.array([1.0, -1.0, 1.0, -1.0], dtype=float)
    is_st = (aa < 0.05) or plant.standing_only
    st = np.ones(4, dtype=float) if aa < 0.05 else np.clip(-sp + 0.2, 0.0, 1.0)
    fz_ff = (0.25 * 0.95 if aa < 0.05 else 0.35) * 15.0 * 9.81
    kpz, kdz = (160.0, 15.0) if aa < 0.05 else (185.0, 22.0)
    fz = np.clip(
        st * (
            fz_ff
            + kpz * (plant.z_stand_nom - float(plant.data.qpos[2]))
            - kdz * float(plant.data.qvel[2])
            + 0.14 * (290.0 * float(rpy[0]) + 29.0 * float(gyro[0])) * s_roll
            + 0.14 * (290.0 * float(rpy[1]) + 29.0 * float(gyro[1])) * s_pitch
        ),
        0.0,
        140.0,
    )
    c_psi, s_psi = float(np.cos(rpy[2])), float(np.sin(rpy[2]))
    y_err = float(rpy[2]) + float(np.clip(0.55 * plant.data.qpos[1], -0.45, 0.45))
    fx_st = st * np.clip(140.0 * y_err + 20.0 * float(gyro[2]), -55.0, 55.0) * s_left
    if is_st:
        fx_hold = float(np.clip(-45.0 * (plant.data.qpos[0] - plant._xy_anchor[0]) - 15.0 * plant.data.qvel[0], -25.0, 25.0))
        fy_hold = float(np.clip(-45.0 * (plant.data.qpos[1] - plant._xy_anchor[1]) - 15.0 * plant.data.qvel[1], -25.0, 25.0))
    else:
        fx_hold, fy_hold = 0.0, 0.0

    import mujoco
    tau_vmc = np.zeros(12, dtype=float)
    jacp = np.zeros((3, plant.model.nv), dtype=float)
    for li, sid in enumerate(plant.foot_site_ids):
        mujoco.mj_jacSite(plant.model, plant.data, jacp, None, sid)
        tau_vmc -= jacp[2, 6:18] * fz[li] + (c_psi * jacp[0, 6:18] + s_psi * jacp[1, 6:18]) * fx_st[li]
        if is_st:
            tau_vmc -= jacp[0, 6:18] * fx_hold + jacp[1, 6:18] * fy_hold

    vy_b = -s_psi * float(plant.data.qvel[0]) + c_psi * float(plant.data.qvel[1])
    q_cap = float(np.clip(0.14 * vy_b - 0.16 * float(rpy[0]) - 0.03 * float(gyro[0]), -0.18, 0.18))
    q_turn = float(np.clip(-0.45 * y_err - 0.05 * float(gyro[2]), -0.08, 0.08))
    q_sd = plant.q12_stand.copy()
    for li in range(4):
        q_sd[3 * li] += float(np.clip(sp[li], 0.0, 1.0)) * aa * (q_cap + (q_turn if li in (0, 1) else -q_turn))
    tau_null_sd = plant.Pi_null @ (-120.0 * (q12 - q_sd) - 4.0 * dq12)
    ctrl_cmd_full = tau_syn_sub + tau_vmc + tau_null_sd
    return tau_alloc_unclip, ctrl_cmd_full


# =============================================================================
# Check 1 & Check 6 Single-Trajectory / Ensemble Trial Runners
# =============================================================================

def _run_matched_buffer_trial(
    variant_key: str,
    phase3_mode: str,
    eta_p3: float,
    zero_crb_completely: bool,
    seed: int,
    terrain: str,
    payload: float,
    trial_label: str,
) -> Dict[str, Any]:
    """
    Execute one 26.0 s trajectory where EVERY configuration uses the EXACT same
    Stratified Replay Buffer B_k (N_B=32, R=4, n_r=8), initial Phase 1 calibration
    theta_cal, and filters; only Phase 3 (k >= 700) step-size scaling differs.
    """
    bridge_cfg = ROS2BridgeConfig(
        control_rate_hz=100.0,
        learner_mode="slow_jacobian_mode1",
        buffer_size=32,
        num_regimes=4,
        eta=1.68,
        damping_lambda=0.08,
        use_isaac_nominal_jacobians=True,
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
    learner = SlowJacobianLearner(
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
        seed=seed + 5,
    )

    x = plant.reset()
    total_steps = 2600
    tau12_prev = np.zeros(12, dtype=float)
    track_err = np.zeros(total_steps, dtype=float)
    torque_rate = np.zeros(total_steps, dtype=float)
    comp_tau12_hist = np.zeros((total_steps, 12), dtype=float)
    rank_arr = np.zeros(total_steps, dtype=float)
    sat_frac_arr = np.zeros(total_steps, dtype=float)
    any_sat_arr = np.zeros(total_steps, dtype=float)
    alloc_clip_res_arr = np.zeros(total_steps, dtype=float)
    substep_clip_res_arr = np.zeros(total_steps, dtype=float)
    theta_p3a: List[np.ndarray] = []
    delta_ratio_list: List[float] = []
    fell_at_s = -1.0

    for k in range(total_steps):
        if k < 350:
            sim_plant.set_deployment_mismatch(False)
            adapt_active = True
            learner.mode = "slow_jacobian_mode1"
            learner.eta = 1.68
        elif k < 700:
            sim_plant.set_deployment_mismatch(True)
            adapt_active = False
        else:
            sim_plant.set_deployment_mismatch(True)
            adapt_active = True
            learner.mode = phase3_mode
            learner.eta = eta_p3

        x_ref = plant.get_reference(k)
        u_base = plant.compute_base_control(x, x_ref)
        g_val = learner.predict_compensator(x)
        u = u_base - g_val

        tau_alloc_unclip, ctrl_cmd_full = _compute_unclipped_substep_torque(
            sim_plant, u, k, g_val
        )
        alloc_res = float(np.linalg.norm(np.clip(tau_alloc_unclip, -23.7, 23.7) - tau_alloc_unclip))
        sub_res = float(np.linalg.norm(np.clip(ctrl_cmd_full, -23.7, 23.7) - ctrl_cmd_full))

        x_next = plant.step(x, u)
        e = plant.compute_residual_error(x, x_next, u, x_ref)
        jacs = sim_plant.get_nominal_jacobians(x, u)
        regime = plant.get_regime_label(x)

        if k >= 700 and zero_crb_completely:
            orig_cb = learner.compute_buffer_operators

            def _cb_zero_crb(th=None, K_dc=None):
                Hg, Hh, _, Gb = orig_cb(th, K_dc)
                return Hg, Hh, np.zeros_like(Hh), Gb

            learner.compute_buffer_operators = _cb_zero_crb
            info = learner.step_adaptation(
                x=x, u=u, e=e, regime=regime, step_idx=k, nominal_jacobians=jacs, adapt_enabled=adapt_active
            )
            learner.compute_buffer_operators = orig_cb
        else:
            info = learner.step_adaptation(
                x=x, u=u, e=e, regime=regime, step_idx=k, nominal_jacobians=jacs, adapt_enabled=adapt_active
            )

        if k >= 700:
            delta_ggn = learner.eta / max(info["lam_max_H_pi"], 1e-6)
            delta_ratio_list.append(info["delta_k"] / max(delta_ggn, 1e-12))

        if 700 <= k < 1250:
            theta_p3a.append(learner.theta.copy())

        tau12_eff = sim_plant.last_tau12.copy()
        sat_mask = np.abs(tau12_eff) >= (23.7 - 1e-3)
        sat_frac_arr[k] = float(np.mean(sat_mask))
        any_sat_arr[k] = 1.0 if np.any(sat_mask) else 0.0
        alloc_clip_res_arr[k] = alloc_res
        substep_clip_res_arr[k] = sub_res

        torque_rate[k] = float(np.linalg.norm(tau12_eff - tau12_prev) / plant.dt)
        tau12_prev = tau12_eff
        track_err[k] = float(np.linalg.norm(x[:6] - x_ref[:6]))
        comp_tau12_hist[k] = sim_plant.last_comp_tau12.copy()
        rank_arr[k] = info["num_rank_H"]
        if sim_plant.is_fallen() and fell_at_s < 0.0:
            fell_at_s = float(k * plant.dt)

        x = x_next

    p3 = np.arange(700, 2600)
    p3a = np.arange(700, 1250)
    hold = np.arange(1250, 1601)
    post = np.arange(1600, 1951)

    d2 = 0.25 * np.diff(comp_tau12_hist[p3], n=2, axis=0)
    comp_chatt = float(np.mean(np.sqrt(np.mean(d2 ** 2, axis=1))))

    # Phase 3a parameter relaxation time (1/e convergence to Phase 3a steady-state theta)
    th_ss = np.mean(theta_p3a[-100:], axis=0)
    th_dist = np.array([np.linalg.norm(th - th_ss) for th in theta_p3a])
    idx_relax = np.where(th_dist <= th_dist[0] / np.e)[0]
    tau_relax_param_s = float(idx_relax[0] * 0.01) if len(idx_relax) > 0 else 5.50

    # Saturation window: 1.0 s (100 steps) preceding fall, or Phase 3 if survived
    if fell_at_s >= 0.0:
        fell_k = int(round(fell_at_s / 0.01))
        win_idx = np.arange(max(0, fell_k - 100), fell_k + 1)
    else:
        win_idx = p3

    return {
        "variant_key": variant_key,
        "trial_label": trial_label,
        "seed": seed,
        "terrain": terrain,
        "payload_mass": payload,
        "phase3_rmse": float(np.sqrt(np.mean(track_err[p3] ** 2))),
        "phase3a_rmse": float(np.sqrt(np.mean(track_err[p3a] ** 2))),
        "mean_torque_rate": float(np.mean(torque_rate[p3])),
        "comp_chattering": comp_chatt,
        "min_hold_rank": float(np.min(rank_arr[hold])),
        "post_hold_peak": float(np.max(track_err[post])),
        "phase3a_tau_relax_param_s": tau_relax_param_s,
        "mean_delta_over_delta_ggn": float(np.mean(delta_ratio_list)),
        "fell": bool(fell_at_s >= 0.0),
        "fell_at_s": float(fell_at_s),
        "sat_motor_frac_mean_win": float(np.mean(sat_frac_arr[win_idx])),
        "sat_motor_frac_max_win": float(np.max(sat_frac_arr[win_idx])),
        "sat_step_any_frac_win": float(np.mean(any_sat_arr[win_idx])),
        "alloc_clip_res_mean_win": float(np.mean(alloc_clip_res_arr[win_idx])),
        "alloc_clip_res_max_win": float(np.max(alloc_clip_res_arr[win_idx])),
        "substep_clip_res_mean_win": float(np.mean(substep_clip_res_arr[win_idx])),
        "substep_clip_res_max_win": float(np.max(substep_clip_res_arr[win_idx])),
    }


def _worker_check1(args: Tuple[Any, ...]) -> Dict[str, Any]:
    return _run_matched_buffer_trial(*args)


def _measure_standing_tau_relax(
    phase3_mode: str, eta_p3: float, zero_crb_completely: bool
) -> float:
    """
    Evaluate exact 1-step standing-hold gradient contraction time constant tau_relax [s]
    using the exact same standing benchmark as `run_eta_scaling_sweep`.
    """
    plant = UnitreeGo2MuJoCoPlant(
        dt=0.01,
        sim_dt=0.002,
        process_noise_std=0.0,
        payload_mass=3.8,
        terrain_type="compliant",
        standing_only=True,
        seed=42,
    )
    comp = MLPCompensator(state_dim=12, control_dim=6, hidden_dim=10, seed=101)
    learner = SlowJacobianLearner(
        comp,
        12,
        6,
        mode="slow_jacobian_mode1",
        buffer_size=32,
        num_regimes=4,
        stratified=True,
        eta=1.68,
        damping_lambda=0.08,
        seed=101,
    )
    x = plant.reset()
    G0_ref = None
    tau_relax_s = float("inf")

    for k in range(100):
        if k == 20:
            plant.set_deployment_mismatch(True)
        adapt_en = k >= 50
        if adapt_en:
            learner.mode = phase3_mode
            learner.eta = eta_p3

        xref = plant.get_reference(k)
        g_val = learner.predict_compensator(x) if adapt_en else np.zeros(6, dtype=float)
        u = plant.compute_base_control(x, xref) - g_val
        x_next = plant.step(x, u)
        e = plant.compute_residual_error(x, x_next, u, xref)
        jacs = plant.get_nominal_jacobians(x, u)
        reg = plant.get_regime_label(x)

        def _step_l(adapt_flag: bool) -> None:
            if k >= 50 and zero_crb_completely:
                orig_cb = learner.compute_buffer_operators

                def _cb_zero_crb(th=None, K_dc=None):
                    Hg, Hh, _, Gb = orig_cb(th, K_dc)
                    return Hg, Hh, np.zeros_like(Hh), Gb

                learner.compute_buffer_operators = _cb_zero_crb
                learner.step_adaptation(x, u, e, reg, k, jacs, adapt_enabled=adapt_flag)
                learner.compute_buffer_operators = orig_cb
            else:
                learner.step_adaptation(x, u, e, reg, k, jacs, adapt_enabled=adapt_flag)

        if k == 50:
            _step_l(False)
            _, _, _, G0_ref = learner.compute_buffer_operators()
            _step_l(True)
        elif k == 51 and G0_ref is not None:
            _step_l(False)
            _, _, _, G1_ref = learner.compute_buffer_operators()
            g0_sq = max(float(np.dot(G0_ref, G0_ref)), 1e-12)
            rate_inv = max(float(np.dot(G0_ref - G1_ref, G0_ref) / (g0_sq * plant.dt)), 1e-6)
            tau_relax_s = 1.0 / rate_inv
            _step_l(True)
            break
        else:
            _step_l(adapt_en)
        x = x_next

    return float(tau_relax_s)


def _run_ideal_sto_dr_trial(args: Tuple[int, str, float]) -> Dict[str, Any]:
    """
    Instrument the Ideal Ensemble STO Reference (`barycentric_sto_bound`, num_envs=8
    matching `execute_multi_trial_robustness`) on one DR seed for Check 6 saturation diagnostics.
    """
    seed, terrain, payload = args
    num_envs = 8
    total_steps = 2600
    phase1_end = 350
    phase2_end = 700
    eta = 1.68

    ens = UnitreeGo2MuJoCoEnsemble(
        num_envs=num_envs,
        dt=0.01,
        process_noise_std=0.0018,
        payload_mass=payload,
        terrain_type=terrain,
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
    theta_prev_1 = theta_bar.copy()
    theta_prev_2 = theta_bar.copy()

    sat_frac_arr = np.zeros(total_steps, dtype=float)
    any_sat_arr = np.zeros(total_steps, dtype=float)
    alloc_clip_res_arr = np.zeros(total_steps, dtype=float)
    substep_clip_res_arr = np.zeros(total_steps, dtype=float)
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

        # Check torque saturation & allocation clipping residual on reference member 0
        d0 = ens.ens_datas[0]
        q12_0 = d0.qpos[7:19]
        dq12_0 = d0.qvel[6:18]
        tau_null_0 = rp.Pi_null @ (-120.0 * (q12_0 - rp.q12_stand) - 4.0 * dq12_0)
        tau_alloc_unclip_0 = (rp.T_alloc @ U[0]) + tau_null_0
        alloc_res_0 = float(np.linalg.norm(np.clip(tau_alloc_unclip_0, -23.7, 23.7) - tau_alloc_unclip_0))

        # Exact substep command on member 0 before stepping
        t_e0 = float(k) * 0.01 + float(ens.time_offsets[0])
        qr0, dqr0, ddqr0, sp0, aa0 = rp._eval_ref_full(t_e0)
        rpy0 = quat_to_rpy(d0.sensordata[0:4])
        gyro0 = d0.sensordata[4:7]
        u_base_sub0 = (
            -rp.kp_v * (rp.V_synergy.T @ (q12_0 - rp.q12_stand) - qr0)
            - rp.kd_v * (rp.V_synergy.T @ dq12_0 - dqr0)
            + (rp.M0_trot_ff * ddqr0)
        )
        tau_syn_sub0 = (rp.V_synergy @ u_base_sub0) - (rp.T_alloc @ G_u[0])
        s_roll = np.array([-1.0, 1.0, -1.0, 1.0], dtype=float)
        s_pitch = np.array([1.0, 1.0, -1.0, -1.0], dtype=float)
        s_left = np.array([1.0, -1.0, 1.0, -1.0], dtype=float)
        is_st0 = aa0 < 0.05
        st0 = np.ones(4, dtype=float) if is_st0 else np.clip(-sp0 + 0.2, 0.0, 1.0)
        fz_ff0 = (0.25 * 0.95 if is_st0 else 0.35) * 15.0 * 9.81
        kpz0, kdz0 = (160.0, 15.0) if is_st0 else (185.0, 22.0)
        fz0 = np.clip(
            st0 * (
                fz_ff0
                + kpz0 * (rp.z_stand_nom - float(d0.qpos[2]))
                - kdz0 * float(d0.qvel[2])
                + 0.14 * (290.0 * float(rpy0[0]) + 29.0 * float(gyro0[0])) * s_roll
                + 0.14 * (290.0 * float(rpy0[1]) + 29.0 * float(gyro0[1])) * s_pitch
            ),
            0.0,
            140.0,
        )
        c_psi0, s_psi0 = float(np.cos(rpy0[2])), float(np.sin(rpy0[2]))
        y_err0 = float(rpy0[2]) + float(np.clip(0.55 * d0.qpos[1], -0.45, 0.45))
        fx_st0 = st0 * np.clip(140.0 * y_err0 + 20.0 * float(gyro0[2]), -55.0, 55.0) * s_left
        if is_st0:
            fx_hold0 = float(np.clip(-45.0 * (d0.qpos[0] - ens._xy_anchors[0][0]) - 15.0 * d0.qvel[0], -25.0, 25.0))
            fy_hold0 = float(np.clip(-45.0 * (d0.qpos[1] - ens._xy_anchors[0][1]) - 15.0 * d0.qvel[1], -25.0, 25.0))
        else:
            fx_hold0, fy_hold0 = 0.0, 0.0

        import mujoco
        tau_vmc0 = np.zeros(12, dtype=float)
        jacp0 = np.zeros((3, ens.ens_model.nv), dtype=float)
        for li, sid in enumerate(rp.foot_site_ids):
            mujoco.mj_jacSite(ens.ens_model, d0, jacp0, None, sid)
            tau_vmc0 -= jacp0[2, 6:18] * fz0[li] + (c_psi0 * jacp0[0, 6:18] + s_psi0 * jacp0[1, 6:18]) * fx_st0[li]
            if is_st0:
                tau_vmc0 -= jacp0[0, 6:18] * fx_hold0 + jacp0[1, 6:18] * fy_hold0
        vy_b0 = -s_psi0 * float(d0.qvel[0]) + c_psi0 * float(d0.qvel[1])
        q_cap0 = float(np.clip(0.14 * vy_b0 - 0.16 * float(rpy0[0]) - 0.03 * float(gyro0[0]), -0.18, 0.18))
        q_turn0 = float(np.clip(-0.45 * y_err0 - 0.05 * float(gyro0[2]), -0.08, 0.08))
        q_sd0 = rp.q12_stand.copy()
        for li in range(4):
            q_sd0[3 * li] += float(np.clip(sp0[li], 0.0, 1.0)) * aa0 * (q_cap0 + (q_turn0 if li in (0, 1) else -q_turn0))
        tau_null_sd0 = rp.Pi_null @ (-120.0 * (q12_0 - q_sd0) - 4.0 * dq12_0)
        ctrl_cmd_full0 = tau_syn_sub0 + tau_vmc0 + tau_null_sd0
        sub_res_0 = float(np.linalg.norm(np.clip(ctrl_cmd_full0, -23.7, 23.7) - ctrl_cmd_full0))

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
        E_local = ens.compute_ensemble_residuals(X_curr, X_next, U, X_ref)

        J_eff_flat = J_eff_all.reshape(-1, p)
        H_hat = (J_eff_flat.T @ J_eff_flat) / float(num_envs) + 0.08 * np.eye(p)
        CRB_hat = (J_eff_flat.T @ deS_all.reshape(-1, p)) / float(num_envs)
        CRB_sym = 0.5 * (CRB_hat + CRB_hat.T)
        th_lag = 0.5 * (theta_prev_1 + theta_prev_2)
        G_hat = (J_eff_flat.T @ E_local.reshape(-1)) / float(num_envs) + 0.08 * theta_bar + CRB_sym @ (theta_bar - th_lag)

        H_sym = 0.5 * (H_hat + H_hat.T)
        lam_max_H = float(np.linalg.eigvalsh(H_sym)[-1])
        lam_max_J = max(lam_max_H, float(np.linalg.eigvalsh(H_sym + CRB_sym)[-1]))

        if adapt_en:
            delta_k = eta / max(lam_max_J, 1e-6)
            theta_next = theta_bar - delta_k * G_hat
            th_norm = float(np.linalg.norm(theta_next))
            if th_norm > 20.0:
                theta_next = theta_next * (20.0 / th_norm)
            theta_prev_2 = theta_prev_1.copy()
            theta_prev_1 = theta_bar.copy()
            theta_bar = theta_next

        tau12_0 = ens.ens_datas[0].ctrl.copy()
        sat_mask = np.abs(tau12_0) >= (23.7 - 1e-3)
        sat_frac_arr[k] = float(np.mean(sat_mask))
        any_sat_arr[k] = 1.0 if np.any(sat_mask) else 0.0
        alloc_clip_res_arr[k] = alloc_res_0
        substep_clip_res_arr[k] = sub_res_0

        z0 = float(ens.ens_datas[0].sensordata[12])
        if z0 < 0.14 and fell_at_s < 0.0:
            fell_at_s = float(k * 0.01)
        X_curr = X_next

    p3 = np.arange(phase2_end, total_steps)
    if fell_at_s >= 0.0:
        fell_k = int(round(fell_at_s / 0.01))
        win_idx = np.arange(max(0, fell_k - 100), fell_k + 1)
    else:
        win_idx = p3

    return {
        "seed": seed,
        "terrain": terrain,
        "payload_mass": payload,
        "fell": bool(fell_at_s >= 0.0),
        "fell_at_s": float(fell_at_s),
        "sat_motor_frac_mean_win": float(np.mean(sat_frac_arr[win_idx])),
        "sat_motor_frac_max_win": float(np.max(sat_frac_arr[win_idx])),
        "sat_step_any_frac_win": float(np.mean(any_sat_arr[win_idx])),
        "alloc_clip_res_mean_win": float(np.mean(alloc_clip_res_arr[win_idx])),
        "alloc_clip_res_max_win": float(np.max(alloc_clip_res_arr[win_idx])),
        "substep_clip_res_mean_win": float(np.mean(substep_clip_res_arr[win_idx])),
        "substep_clip_res_max_win": float(np.max(substep_clip_res_arr[win_idx])),
    }


# =============================================================================
# Check 1 & Check 6 Aggregation
# =============================================================================

def run_check1_and_check6() -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Execute Check 1 (Matched Stratified Buffer B_k ablation across Nominal & N=10 DR)
    and Check 6 (Actuator Saturation Diagnostics in Severe DR Falls).
    """
    variants = [
        ("stratified_H_only_standard", "fixed_dist_ggn", 1.68, False, "Stratified H_k-only (Standard Step, eta=1.68)"),
        ("stratified_H_only_conservative", "fixed_dist_ggn", 0.84, False, "Stratified H_k-only (Conservative Step, eta=0.84)"),
        ("proposed_mode1", "slow_jacobian_mode1", 1.68, False, "Proposed Mode 1 (Stratified H_k + CRB_k, eta=1.68)"),
        ("stratified_Jeff_H_only_crb0_standard", "slow_jacobian_mode1", 1.68, True, "Stratified J_eff H_k-only (CRB_k=0, eta=1.68)"),
        ("stratified_Jeff_H_only_crb0_conservative", "slow_jacobian_mode1", 0.84, True, "Stratified J_eff H_k-only (CRB_k=0, eta=0.84)"),
    ]

    jobs: List[Tuple[Any, ...]] = []
    for vkey, p3_mode, eta_p3, zcrb, _ in variants:
        jobs.append((vkey, p3_mode, eta_p3, zcrb, 42, "compliant", 3.8, "nominal"))
        for cfg in DR_CONFIGS:
            jobs.append((vkey, p3_mode, eta_p3, zcrb, cfg["seed"], cfg["terrain"], cfg["payload"], "dr"))

    n_workers = min(8, os.cpu_count() or 4)
    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        raw_results = list(executor.map(_worker_check1, jobs))
        ideal_sto_dr = list(
            executor.map(
                _run_ideal_sto_dr_trial,
                [(c["seed"], c["terrain"], c["payload"]) for c in DR_CONFIGS],
            )
        )

    standing_tau = {}
    for vkey, p3_mode, eta_p3, zcrb, _ in variants:
        standing_tau[vkey] = _measure_standing_tau_relax(p3_mode, eta_p3, zcrb)

    check1_out: Dict[str, Any] = {}
    mode1_dr_trials: List[Dict[str, Any]] = []

    for vkey, _, _, _, label in variants:
        nom = [r for r in raw_results if r["variant_key"] == vkey and r["trial_label"] == "nominal"][0]
        drs = [r for r in raw_results if r["variant_key"] == vkey and r["trial_label"] == "dr"]
        if vkey == "proposed_mode1":
            mode1_dr_trials = drs

        check1_out[vkey] = {
            "label": label,
            "nominal": {
                "rmse_rad": nom["phase3_rmse"],
                "phase3a_rmse_rad": nom["phase3a_rmse"],
                "torque_slew_rate_nm_s": nom["mean_torque_rate"],
                "chattering_amplitude_nm": nom["comp_chattering"],
                "min_hold_rank": nom["min_hold_rank"],
                "post_hold_peak_err_rad": nom["post_hold_peak"],
                "phase3a_tau_relax_param_s": nom["phase3a_tau_relax_param_s"],
                "standing_tau_relax_s": standing_tau[vkey],
                "mean_delta_over_delta_ggn": nom["mean_delta_over_delta_ggn"],
                "fell": nom["fell"],
                "fell_at_s": nom["fell_at_s"],
            },
            "dr_n10": {
                "rmse_mean_rad": float(np.mean([d["phase3_rmse"] for d in drs])),
                "rmse_std_rad": float(np.std([d["phase3_rmse"] for d in drs])),
                "torque_rate_mean_nm_s": float(np.mean([d["mean_torque_rate"] for d in drs])),
                "torque_rate_std_nm_s": float(np.std([d["mean_torque_rate"] for d in drs])),
                "chattering_mean_nm": float(np.mean([d["comp_chattering"] for d in drs])),
                "chattering_std_nm": float(np.std([d["comp_chattering"] for d in drs])),
                "falls_count": int(sum(1 for d in drs if d["fell"])),
                "n_trials": len(drs),
            },
        }

    def _summarize_sat(trials: List[Dict[str, Any]]) -> Dict[str, Any]:
        fell_list = [t for t in trials if t["fell"]]
        surv_list = [t for t in trials if not t["fell"]]

        def _agg(sub: List[Dict[str, Any]]) -> Dict[str, Any]:
            if not sub:
                return {"n_runs": 0}
            return {
                "n_runs": len(sub),
                "seeds": [t["seed"] for t in sub],
                "terrains": [t["terrain"] for t in sub],
                "payloads_kg": [t["payload_mass"] for t in sub],
                "fell_at_s": [t["fell_at_s"] for t in sub],
                "sat_motor_frac_mean": float(np.mean([t["sat_motor_frac_mean_win"] for t in sub])),
                "sat_motor_frac_peak_mean": float(np.mean([t["sat_motor_frac_max_win"] for t in sub])),
                "sat_step_any_frac_mean": float(np.mean([t["sat_step_any_frac_win"] for t in sub])),
                "alloc_clip_res_mean_nm": float(np.mean([t["alloc_clip_res_mean_win"] for t in sub])),
                "alloc_clip_res_max_mean_nm": float(np.mean([t["alloc_clip_res_max_win"] for t in sub])),
                "substep_clip_res_mean_nm": float(np.mean([t["substep_clip_res_mean_win"] for t in sub])),
                "substep_clip_res_max_mean_nm": float(np.mean([t["substep_clip_res_max_win"] for t in sub])),
            }

        return {
            "fell_runs_1s_prefall_window": _agg(fell_list),
            "survived_runs_phase3": _agg(surv_list),
            "per_trial": trials,
        }

    check6_out = {
        "proposed_mode1_dr": _summarize_sat(mode1_dr_trials),
        "ideal_sto_256_proxy_dr": _summarize_sat(ideal_sto_dr),
    }
    return check1_out, check6_out


# =============================================================================
# Checks 2, 3, 4, 5 along Nominal 26.0 s Trajectory
# =============================================================================

def _run_sensitivity_closed_loop(use_regularized: bool) -> Dict[str, float]:
    """Run closed-loop nominal trajectory with regularized vs unregularized S_k filter."""
    seed = 42
    bridge_cfg = ROS2BridgeConfig(
        control_rate_hz=100.0,
        learner_mode="slow_jacobian_mode1",
        buffer_size=32,
        num_regimes=4,
        eta=1.68,
        damping_lambda=0.08,
        use_isaac_nominal_jacobians=True,
    )
    sim_plant = UnitreeGo2MuJoCoPlant(
        dt=0.01,
        sim_dt=0.002,
        process_noise_std=0.0018,
        provide_nominal_jacobians=True,
        seed=seed,
    )
    plant = UnitreeGo2ROS2Bridge(config=bridge_cfg, sim_plant=sim_plant, seed=seed)
    comp = MLPCompensator(state_dim=12, control_dim=6, hidden_dim=10, seed=101)
    c_g = 0.18 if use_regularized else 1.0
    gamma_c = 0.70 if use_regularized else 1.0
    learner = SlowJacobianLearner(
        compensator=comp,
        state_dim=12,
        control_dim=6,
        mode="slow_jacobian_mode1",
        buffer_size=32,
        num_regimes=4,
        stratified=True,
        eta=1.68,
        damping_lambda=0.08,
        contact_damping=gamma_c,
        seed=seed + 5,
    )

    if not use_regularized:
        def _propagate_unreg(x_in, u_in, nom_jacs):
            S_curr = learner.S_k.copy()
            J_g = comp.parameter_jacobian(x_in, learner.theta)
            dg_dx = comp.state_jacobian(x_in, learner.theta)
            df_dx, df_du, du_base_dx, de_dx = nom_jacs
            Phi_k = df_dx + df_du @ (du_base_dx - c_g * dg_dx)
            learner.S_k = (Phi_k @ learner.S_k) + (df_du @ J_g)
            return S_curr, de_dx.copy()

        learner.propagate_sensitivity = _propagate_unreg

    x = plant.reset()
    tau12_prev = np.zeros(12, dtype=float)
    track_err = np.zeros(2600, dtype=float)
    torque_rate = np.zeros(2600, dtype=float)
    comp_tau12_hist = np.zeros((2600, 12), dtype=float)
    s_norms: List[float] = []

    for k in range(2600):
        sim_plant.set_deployment_mismatch(k >= 350)
        adapt_active = (k < 350) or (k >= 700)
        x_ref = plant.get_reference(k)
        u = plant.compute_base_control(x, x_ref) - learner.predict_compensator(x)
        x_next = plant.step(x, u)
        e = plant.compute_residual_error(x, x_next, u, x_ref)
        jacs = sim_plant.get_nominal_jacobians(x, u)
        info = learner.step_adaptation(x, u, e, plant.get_regime_label(x), k, jacs, adapt_enabled=adapt_active)

        tau12_eff = sim_plant.last_tau12.copy()
        torque_rate[k] = float(np.linalg.norm(tau12_eff - tau12_prev) / plant.dt)
        tau12_prev = tau12_eff
        track_err[k] = float(np.linalg.norm(x[:6] - x_ref[:6]))
        comp_tau12_hist[k] = sim_plant.last_comp_tau12.copy()
        if k >= 700:
            s_norms.append(float(info["norm_S"]))
        x = x_next

    p3 = np.arange(700, 2600)
    d2 = 0.25 * np.diff(comp_tau12_hist[p3], n=2, axis=0)
    return {
        "phase3_rmse_rad": float(np.sqrt(np.mean(track_err[p3] ** 2))),
        "torque_slew_rate_nm_s": float(np.mean(torque_rate[p3])),
        "chattering_nm": float(np.mean(np.sqrt(np.mean(d2 ** 2, axis=1)))),
        "mean_norm_S": float(np.mean(s_norms)),
        "max_norm_S": float(np.max(s_norms)),
    }


def run_checks_2_to_5() -> Dict[str, Any]:
    """Execute Checks 2, 3, 4, and 5 across the nominal 26.0 s Mode 1 trajectory."""
    seed = 42
    bridge_cfg = ROS2BridgeConfig(
        control_rate_hz=100.0,
        learner_mode="slow_jacobian_mode1",
        buffer_size=32,
        num_regimes=4,
        eta=1.68,
        damping_lambda=0.08,
        use_isaac_nominal_jacobians=True,
    )
    sim_plant = UnitreeGo2MuJoCoPlant(
        dt=0.01,
        sim_dt=0.002,
        process_noise_std=0.0018,
        provide_nominal_jacobians=True,
        seed=seed,
    )
    plant = UnitreeGo2ROS2Bridge(config=bridge_cfg, sim_plant=sim_plant, seed=seed)
    comp = MLPCompensator(state_dim=12, control_dim=6, hidden_dim=10, seed=101)
    learner = SlowJacobianLearner(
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
        seed=seed + 5,
    )

    x = plant.reset()
    S_exact = np.zeros((12, comp.param_dim), dtype=float)
    A_cl = sim_plant.A_cl_zoh.copy()

    # Check 2 logs
    c2_dc_lin, c2_dc_sym, c2_rel_diff, c2_im_re, c2_min_re = [], [], [], [], []
    # Check 3 logs
    c3_gn_ratios, c3_s_reg, c3_s_unreg, c3_rho_unreg, c3_rho_reg = [], [], [], [], []
    c3_ratio_2400 = 0.0
    # Check 4 logs (k in [1250, 1600])
    theta1_1250: Optional[np.ndarray] = None
    X_dyn_1250: Optional[np.ndarray] = None
    c4_max_state_drift = 0.0
    c4_theta1_drift, c4_lam3, c4_lam4, c4_lam5 = [], [], [], []
    c4_lb18, c4_act18, c4_lb24, c4_act24, c4_lb30, c4_act30 = [], [], [], [], [], []
    # Check 5 logs
    c5_frob_ratios, c5_cov_042, c5_cov_100, c5_pi_errs = [], [], [], []
    c5_Phi_P, c5_dPhi_P, c5_contracts = [], [], []

    for k in range(2600):
        sim_plant.set_deployment_mismatch(k >= 350)
        adapt_active = (k < 350) or (k >= 700)
        x_ref = plant.get_reference(k)
        u_base = plant.compute_base_control(x, x_ref)
        u = u_base - learner.predict_compensator(x)
        x_next = plant.step(x, u)
        e = plant.compute_residual_error(x, x_next, u, x_ref)
        jacs = sim_plant.get_nominal_jacobians(x, u)
        df_dx, df_du, du_base_dx, _ = jacs

        dg_dx = comp.state_jacobian(x, learner.theta)
        J_g = comp.parameter_jacobian(x, learner.theta)
        Phi_reg = df_dx + df_du @ (du_base_dx - 0.18 * dg_dx)
        sr_reg = float(np.max(np.abs(np.linalg.eigvals(Phi_reg))))
        if sr_reg > 0.995:
            Phi_reg = Phi_reg * (0.985 / sr_reg)
        Phi_unreg = df_dx + df_du @ (du_base_dx - 1.0 * dg_dx)
        sr_unreg = float(np.max(np.abs(np.linalg.eigvals(Phi_unreg))))

        info = learner.step_adaptation(
            x=x, u=u, e=e, regime=plant.get_regime_label(x), step_idx=k, nominal_jacobians=jacs, adapt_enabled=adapt_active
        )
        S_exact = (Phi_unreg @ S_exact) + (df_du @ J_g)

        if k >= 700:
            H_geom, H_k, CRB_k, _ = learner.compute_buffer_operators()

            # Check 2
            res2 = check_nonsymmetric_stability_bound(H_k, CRB_k)
            c2_dc_lin.append(res2["delta_c_lin"])
            c2_dc_sym.append(res2["delta_c_sym"])
            c2_rel_diff.append(res2["rel_diff_delta_c"])
            c2_im_re.append(res2["max_imag_to_real_ratio"])
            c2_min_re.append(res2["min_real_eig"])

            # Check 3
            c3_s_reg.append(float(np.linalg.norm(learner.S_k, ord="fro")))
            c3_s_unreg.append(float(np.linalg.norm(S_exact, ord="fro")))
            c3_rho_unreg.append(sr_unreg)
            c3_rho_reg.append(sr_reg)

            if k % 10 == 0:
                K_dc = learner._last_K_dc
                samples = learner.buffer.get_all()
                th = learner.theta
                omitted_acc = np.zeros((comp.param_dim, comp.param_dim), dtype=float)
                eps_fd = 1e-6
                for s in samples:
                    g_c = comp.forward(s.x, th)
                    e_ev = s.e + (K_dc @ (g_c - s.g_old))
                    ke = K_dc.T @ e_ev
                    dh_dx = np.zeros((comp.param_dim, 12), dtype=float)
                    for d_i in range(12):
                        xp = s.x.copy()
                        xm = s.x.copy()
                        xp[d_i] += eps_fd
                        xm[d_i] -= eps_fd
                        hp = comp.parameter_jacobian(xp, th).T @ ke
                        hm = comp.parameter_jacobian(xm, th).T @ ke
                        dh_dx[:, d_i] = (hp - hm) / (2.0 * eps_fd)
                    omitted_acc += dh_dx @ s.S
                omitted_mat = omitted_acc / float(len(samples))
                ratio_gn = float(np.linalg.norm(omitted_mat, ord="fro") / max(np.linalg.norm(CRB_k, ord="fro"), 1e-12))
                c3_gn_ratios.append(ratio_gn)
                if k == 2400:
                    c3_ratio_2400 = ratio_gn

            # Check 4 (Standing Hold k in [1250, 1600])
            if 1250 <= k <= 1600:
                th1 = learner.theta[60:]
                dyn_samples = []
                for r_i in (1, 2, 3):
                    dyn_samples.extend(learner.buffer.buckets[r_i])
                X_dyn = np.array([s.x for s in dyn_samples], dtype=float)
                if theta1_1250 is None:
                    theta1_1250 = th1.copy()
                    X_dyn_1250 = X_dyn.copy()
                c4_max_state_drift = max(c4_max_state_drift, float(np.linalg.norm(X_dyn - X_dyn_1250, ord="fro")))
                c4_theta1_drift.append(float(np.linalg.norm(th1 - theta1_1250)))

                phi_dyn = np.array(
                    [np.tanh(comp.W_0 @ s.x + comp.b_0 + th1 * (comp.U_0 @ s.x)) for s in dyn_samples],
                    dtype=float,
                )
                res4 = check_pointwise_hold_feature_rank(phi_dyn)
                ev_sig = np.sort(np.linalg.eigvalsh(H_geom))[::-1]

                c4_lam3.append(res4["lambda_3_C_phi"])
                c4_lam4.append(res4["lambda_4_C_phi"])
                c4_lam5.append(res4["lambda_5_C_phi"])
                c4_lb18.append(0.75 * res4["lambda_3_C_phi"])
                c4_lb24.append(res4["lower_bound_rank_24_eig"])
                c4_lb30.append(0.75 * res4["lambda_5_C_phi"])
                c4_act18.append(float(ev_sig[17]))
                c4_act24.append(float(ev_sig[23]))
                c4_act30.append(float(ev_sig[29]))

            # Check 5
            res5 = check_mode3_and_power_iter(H_k, CRB_k, info["lam_max_H_pi"], kappa_norm=0.42)
            c5_frob_ratios.append(res5["spec_to_frob_ratio"])
            c5_cov_042.append(1.0 if res5["covered_by_kappa_042"] else 0.0)
            c5_cov_100.append(1.0 if res5["covered_by_weyl_100"] else 0.0)
            c5_pi_errs.append(res5["power_iter_rel_err"])

            res5_p = check_common_p_norm(A_cl, Phi_reg, rho_P=0.90)
            c5_Phi_P.append(res5_p["Phi_P_norm"])
            c5_dPhi_P.append(res5_p["delta_Phi_P_norm"])
            c5_contracts.append(1.0 if res5_p["contracts_in_P_norm"] else 0.0)

        x = x_next

    # Closed-loop comparison for Check 3
    cl_reg = _run_sensitivity_closed_loop(use_regularized=True)
    cl_unreg = _run_sensitivity_closed_loop(use_regularized=False)

    # Also compute kappa_P of P from Appendix B
    P_app = solve_discrete_lyapunov((A_cl / 0.90).T, np.eye(12))
    ev_P = np.linalg.eigvalsh(P_app)
    kappa_P = float(np.sqrt(ev_P[-1] / ev_P[0]))

    return {
        "check2_nonsymmetric_stability": {
            "n_steps": len(c2_dc_lin),
            "delta_c_lin_mean": float(np.mean(c2_dc_lin)),
            "delta_c_lin_min": float(np.min(c2_dc_lin)),
            "delta_c_lin_max": float(np.max(c2_dc_lin)),
            "delta_c_sym_mean": float(np.mean(c2_dc_sym)),
            "delta_c_sym_min": float(np.min(c2_dc_sym)),
            "delta_c_sym_max": float(np.max(c2_dc_sym)),
            "rel_diff_mean": float(np.mean(c2_rel_diff)),
            "rel_diff_median": float(np.median(c2_rel_diff)),
            "rel_diff_max": float(np.max(c2_rel_diff)),
            "max_imag_to_real_mean": float(np.mean(c2_im_re)),
            "max_imag_to_real_max": float(np.max(c2_im_re)),
            "min_real_eig_global": float(np.min(c2_min_re)),
        },
        "check3_gn_omitted_and_sensitivity_filter": {
            "ratio_gn_eval_count": len(c3_gn_ratios),
            "ratio_gn_mean": float(np.mean(c3_gn_ratios)),
            "ratio_gn_std": float(np.std(c3_gn_ratios)),
            "ratio_gn_median": float(np.median(c3_gn_ratios)),
            "ratio_gn_max": float(np.max(c3_gn_ratios)),
            "ratio_gn_at_24s": float(c3_ratio_2400),
            "shadow_traj_S_reg_mean": float(np.mean(c3_s_reg)),
            "shadow_traj_S_reg_max": float(np.max(c3_s_reg)),
            "shadow_traj_S_unreg_mean": float(np.mean(c3_s_unreg)),
            "shadow_traj_S_unreg_max": float(np.max(c3_s_unreg)),
            "rho_Phi_reg_max": float(np.max(c3_rho_reg)),
            "rho_Phi_unreg_max": float(np.max(c3_rho_unreg)),
            "frac_steps_rho_Phi_unreg_gt_1": float(np.mean(np.array(c3_rho_unreg) > 1.0)),
            "closed_loop_regularized": cl_reg,
            "closed_loop_unregularized": cl_unreg,
        },
        "check4_pointwise_hold_feature_rank": {
            "n_hold_steps": len(c4_theta1_drift),
            "max_dynamic_state_drift_fro": float(c4_max_state_drift),
            "theta1_drift_max": float(np.max(c4_theta1_drift)),
            "theta1_drift_final": float(c4_theta1_drift[-1]),
            "lambda_3_C_phi_min": float(np.min(c4_lam3)),
            "lambda_4_C_phi_min": float(np.min(c4_lam4)),
            "lambda_5_C_phi_min": float(np.min(c4_lam5)),
            "lower_bound_18_min": float(np.min(c4_lb18)),
            "actual_lambda_18_Sigma_min": float(np.min(c4_act18)),
            "lower_bound_24_min": float(np.min(c4_lb24)),
            "actual_lambda_24_Sigma_min": float(np.min(c4_act24)),
            "lower_bound_30_min": float(np.min(c4_lb30)),
            "actual_lambda_30_Sigma_min": float(np.min(c4_act30)),
            "bound_holds_all_steps_q4": bool(np.all(np.array(c4_act24) >= np.array(c4_lb24) - 1e-12)),
        },
        "check5_mode3_power_iter_and_p_norm": {
            "r_frob_mean": float(np.mean(c5_frob_ratios)),
            "r_frob_std": float(np.std(c5_frob_ratios)),
            "r_frob_min": float(np.min(c5_frob_ratios)),
            "r_frob_max": float(np.max(c5_frob_ratios)),
            "frac_r_frob_le_042": float(np.mean(np.array(c5_frob_ratios) <= 0.42)),
            "frac_covered_by_kappa_042": float(np.mean(c5_cov_042)),
            "frac_covered_by_weyl_100": float(np.mean(c5_cov_100)),
            "power_iter_rel_err_mean": float(np.mean(c5_pi_errs)),
            "power_iter_rel_err_median": float(np.median(c5_pi_errs)),
            "power_iter_rel_err_max": float(np.max(c5_pi_errs)),
            "kappa_P": kappa_P,
            "Phi_P_norm_mean": float(np.mean(c5_Phi_P)),
            "Phi_P_norm_max": float(np.max(c5_Phi_P)),
            "frac_Phi_P_lt_1": float(np.mean(c5_contracts)),
            "delta_Phi_P_norm_mean": float(np.mean(c5_dPhi_P)),
            "delta_Phi_P_norm_max": float(np.max(c5_dPhi_P)),
        },
    }


def print_markdown_summary(summary: Dict[str, Any]) -> None:
    """Print concise Markdown summary tables of all 6 verification checks."""
    c1 = summary["check1_stratified_crb_ablation"]
    c2 = summary["check2_nonsymmetric_stability"]
    c3 = summary["check3_gn_omitted_and_sensitivity_filter"]
    c4 = summary["check4_pointwise_hold_feature_rank"]
    c5 = summary["check5_mode3_power_iter_and_p_norm"]
    c6 = summary["check6_dr_actuator_saturation"]

    print("\n## Check 1: Matched Stratified Buffer B_k Ablation (N_B=32, R=4, n_r=8)")
    print("| Configuration | Nom RMSE [rad] | Nom Rate [Nm/s] | Nom Chatt [Nm] | Min Rank | Post-Hold Pk [rad] | P3a Tau_param [s] | Stand Tau [s] | DR RMSE [rad] | DR Rate [Nm/s] | DR Chatt [Nm] | DR Falls |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for k in [
        "stratified_H_only_standard",
        "stratified_H_only_conservative",
        "proposed_mode1",
        "stratified_Jeff_H_only_crb0_standard",
        "stratified_Jeff_H_only_crb0_conservative",
    ]:
        v = c1[k]
        n = v["nominal"]
        d = v["dr_n10"]
        print(
            f"| {v['label']} | {n['rmse_rad']:.4f} | {n['torque_slew_rate_nm_s']:.1f} | "
            f"{n['chattering_amplitude_nm']:.3f} | {n['min_hold_rank']:.0f} | {n['post_hold_peak_err_rad']:.4f} | "
            f"{n['phase3a_tau_relax_param_s']:.2f} | {n['standing_tau_relax_s']:.4f} | "
            f"{d['rmse_mean_rad']:.3f}+/-{d['rmse_std_rad']:.3f} | {d['torque_rate_mean_nm_s']:.1f} | "
            f"{d['chattering_mean_nm']:.3f} | {d['falls_count']}/10 |"
        )

    print("\n## Check 2: Nonsymmetric Linear Stability Threshold Eq. (7) (Phase 3, k=700..2599)")
    print("| Metric | Mean | Median | Max / Min |")
    print("|---|---:|---:|---:|")
    print(f"| delta_c^lin [rad] | {c2['delta_c_lin_mean']:.4f} | - | [{c2['delta_c_lin_min']:.4f}, {c2['delta_c_lin_max']:.4f}] |")
    print(f"| delta_c^sym [rad] | {c2['delta_c_sym_mean']:.4f} | - | [{c2['delta_c_sym_min']:.4f}, {c2['delta_c_sym_max']:.4f}] |")
    print(f"| Rel. Discrepancy |delta_c^lin - delta_c^sym|/delta_c^lin | {100*c2['rel_diff_mean']:.2f}% | {100*c2['rel_diff_median']:.2f}% | max {100*c2['rel_diff_max']:.2f}% |")
    print(f"| max_j |Im(lam_j)| / Re(lam_j) | {c2['max_imag_to_real_mean']:.4f} | - | max {c2['max_imag_to_real_max']:.4f} |")

    print("\n## Check 3: Omitted GN Residual Derivative & Sensitivity Filter Regularization")
    print("| Metric | Value |")
    print("|---|---|")
    print(f"| ratio_GN(k) (mean +/- std / median / max / t=24s) | {100*c3['ratio_gn_mean']:.2f}% +/- {100*c3['ratio_gn_std']:.2f}% / {100*c3['ratio_gn_median']:.2f}% / {100*c3['ratio_gn_max']:.2f}% / {100*c3['ratio_gn_at_24s']:.2f}% |")
    print(f"| ||S_k||_F regularized vs exact shadow (mean / max) | {c3['shadow_traj_S_reg_mean']:.3f} / {c3['shadow_traj_S_reg_max']:.3f} vs {c3['shadow_traj_S_unreg_mean']:.3f} / {c3['shadow_traj_S_unreg_max']:.3f} |")
    print(f"| max rho(Phi_k) regularized vs unregularized | {c3['rho_Phi_reg_max']:.4f} vs {c3['rho_Phi_unreg_max']:.4f} ({100*c3['frac_steps_rho_Phi_unreg_gt_1']:.2f}% steps > 1.0) |")

    print("\n## Check 4: Pointwise Feature Rank During Standing Hold (k=1250..1600)")
    print("| Metric | Value |")
    print("|---|---|")
    print(f"| Max dynamic state drift (strata 1..3) | {c4['max_dynamic_state_drift_fro']:.1e} |")
    print(f"| Parameter drift ||theta_{{1,k}} - theta_{{1,1250}}||_2 (max / final) | {c4['theta1_drift_max']:.4f} / {c4['theta1_drift_final']:.4f} |")
    print(f"| min lambda_q(C_{{phi,dyn}}) for q=3, 4, 5 | {c4['lambda_3_C_phi_min']:.4f}, {c4['lambda_4_C_phi_min']:.4f}, {c4['lambda_5_C_phi_min']:.4f} |")
    print(f"| Eq. (24) bound (3/4)*lambda_4 vs actual lambda_24(Sigma_k) | {c4['lower_bound_24_min']:.4f} <= {c4['actual_lambda_24_Sigma_min']:.4f} (100% hold: {c4['bound_holds_all_steps_q4']}) |")

    print("\n## Check 5: Mode 3 Frobenius Ratio, 1-Step Power Iteration & Common P-Norm")
    print("| Metric | Value |")
    print("|---|---|")
    print(f"| r_Frob = ||CRB_sym||_2 / ||CRB||_F (mean +/- std, [min, max]) | {c5['r_frob_mean']:.4f} +/- {c5['r_frob_std']:.4f} [{c5['r_frob_min']:.4f}, {c5['r_frob_max']:.4f}] |")
    print(f"| Frac r_Frob <= 0.42 / Mode 3 (0.42) covered / Weyl (1.0) covered | {100*c5['frac_r_frob_le_042']:.1f}% / {100*c5['frac_covered_by_kappa_042']:.1f}% / {100*c5['frac_covered_by_weyl_100']:.1f}% |")
    print(f"| 1-step power iter rel err (mean / median / max) | {100*c5['power_iter_rel_err_mean']:.2f}% / {100*c5['power_iter_rel_err_median']:.2f}% / {100*c5['power_iter_rel_err_max']:.2f}% |")
    print(f"| ||P^{{1/2}} Phi_k P^{{-1/2}}||_2 (mean / max / frac < 1) | {c5['Phi_P_norm_mean']:.4f} / {c5['Phi_P_norm_max']:.4f} / {100*c5['frac_Phi_P_lt_1']:.1f}% |")
    print(f"| ||P^{{1/2}} (Phi_k - A_cl) P^{{-1/2}}||_2 (mean / max) | {c5['delta_Phi_P_norm_mean']:.4f} / {c5['delta_Phi_P_norm_max']:.4f} |")

    print("\n## Check 6: Actuator Saturation & Wrench Clipping Residual in N=10 DR Trials")
    print("| Controller & Outcome | Runs | Motor Sat Frac (Mean / Peak) | Steps >=1 Motor Sat | Alloc Clip Res [Nm] (Mean / Max) | Substep Clip Res [Nm] (Mean / Max) |")
    print("|---|---:|---:|---:|---:|---:|")
    for ctrl_name, ctrl_key in [("Proposed Mode 1", "proposed_mode1_dr"), ("Ideal STO Ref", "ideal_sto_256_proxy_dr")]:
        for out_label, out_key in [("Fell (1s pre-fall)", "fell_runs_1s_prefall_window"), ("Survived (Phase 3)", "survived_runs_phase3")]:
            g = c6[ctrl_key][out_key]
            if g.get("n_runs", 0) == 0:
                continue
            print(
                f"| {ctrl_name} - {out_label} | {g['n_runs']} | "
                f"{100*g['sat_motor_frac_mean']:.2f}% / {100*g['sat_motor_frac_peak_mean']:.1f}% | "
                f"{100*g['sat_step_any_frac_mean']:.1f}% | "
                f"{g['alloc_clip_res_mean_nm']:.2f} / {g['alloc_clip_res_max_mean_nm']:.2f} | "
                f"{g['substep_clip_res_mean_nm']:.2f} / {g['substep_clip_res_max_mean_nm']:.2f} |"
            )


def main() -> None:
    check1_out, check6_out = run_check1_and_check6()
    checks_2_to_5 = run_checks_2_to_5()

    summary: Dict[str, Any] = {
        "check1_stratified_crb_ablation": check1_out,
        "check2_nonsymmetric_stability": checks_2_to_5["check2_nonsymmetric_stability"],
        "check3_gn_omitted_and_sensitivity_filter": checks_2_to_5["check3_gn_omitted_and_sensitivity_filter"],
        "check4_pointwise_hold_feature_rank": checks_2_to_5["check4_pointwise_hold_feature_rank"],
        "check5_mode3_power_iter_and_p_norm": checks_2_to_5["check5_mode3_power_iter_and_p_norm"],
        "check6_dr_actuator_saturation": check6_out,
    }

    out_path = ROOT / "results" / "reviewer_verification_summary.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print_markdown_summary(summary)
    print(f"\nSaved full verification results to: {out_path}")


if __name__ == "__main__":
    main()
