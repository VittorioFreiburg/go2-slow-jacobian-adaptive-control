"""
Phase 1 Root-Cause Diagnostic Suite for Confounded CRB_k, Mode 1, and Static GGN.

Executes three focused diagnostic experiments without modifying src/, experiments/, or paper/:
  - Experiment 1.1: Why J_eff-matched eta=0.84 (CRB_k=0) beats Mode 1 on tau_relax
    (1.58 s vs 3.38 s), separating self-referenced th_ss artifacts, over-braking /
    K_dc double-counting, FIR lag-term interference, and conditioning via objective
    mj_rne disturbance error, rolling RMSE, and shared-target relaxation.
  - Experiment 1.2: Forensic step-by-step autopsy of DR seeds 404 (8.63 s) and
    303 (23.91 s), full 6-variant x 10-seed DR comparison (all-10 vs Phase-3-only),
    and isolation of pre-Phase-3 falls (seeds 101, 505, 909).
  - Experiment 1.3: Genuine physical CRB_k dynamics with use_lag_compensation=False
    across gradient_source (replay_relinearized, replay_raw, live, mini_window_4/8),
    1step vs dc metric decomposition, standing & trotting eta-sweeps (Pareto frontier),
    Mode 2 pure-secant diagnostics, and strong closed-loop coupling regimes.

Outputs:
  - results/phase1_crb_diagnostics.json
  - Concise Markdown summary tables printed to stdout.
"""

from collections import deque
from concurrent.futures import ProcessPoolExecutor
import argparse
import json
import os
from pathlib import Path
import sys
import time
from dataclasses import dataclass
from typing import Any, Deque, Dict, List, Optional, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.verify_reviewer_points import DR_CONFIGS, _compute_unclipped_substep_torque
from src.bridges.go2_ros2_bridge import ROS2BridgeConfig, UnitreeGo2ROS2Bridge
from src.learners.slow_jacobian_learner import (
    MLPCompensator,
    SlowJacobianLearner,
    StratifiedReplayBuffer,
)
from src.plants.unitree_go2_mujoco import UnitreeGo2MuJoCoPlant, quat_to_rpy


# =============================================================================
# Orthogonal Diagnostic Learner (Zero Silent Mode Overrides)
# =============================================================================

@dataclass
class DiagnosticSample:
    """Replay sample storing both S_k and Phi_k @ S_k for dc vs 1step metrics."""
    x: np.ndarray
    u: np.ndarray
    e: np.ndarray
    g_old: np.ndarray
    S: np.ndarray
    Phi_S: np.ndarray
    de_dx: np.ndarray
    regime: int
    step_idx: int


class DiagnosticSlowJacobianLearner(SlowJacobianLearner):
    """
    SlowJacobianLearner subclass with strictly orthogonal configuration switches:
      - step_rule: 'ggn_H' | 'mode1_chain' | 'mode2_secant' | 'mode3_frob'
      - buffer_policy: 'stratified' | 'fifo' | 'none'
      - use_kdc_metric: bool
      - k_metric_type: 'dc' | '1step'
      - gradient_source: 'replay_relinearized' | 'replay_raw' | 'live' | 'mini_window_4' | 'mini_window_8'
      - use_lag_compensation: bool
    """

    def __init__(
        self,
        compensator: MLPCompensator,
        state_dim: int = 12,
        control_dim: int = 6,
        step_rule: str = "mode1_chain",
        buffer_policy: str = "stratified",
        buffer_size: int = 32,
        num_regimes: int = 4,
        eta: float = 1.68,
        damping_lambda: float = 0.08,
        kappa_norm_bound: float = 0.42,
        use_kdc_metric: bool = True,
        k_metric_type: str = "dc",
        gradient_source: str = "replay_relinearized",
        use_lag_compensation: bool = False,
        kinematic_lower_bound_gain: float = 1.75,
        kinematic_clamp_factor: float = 0.65,
        use_exact_eig: bool = False,
        legacy_crb0_mode1_eig: bool = False,
        seed: int = 7,
    ):
        super().__init__(
            compensator=compensator,
            state_dim=state_dim,
            control_dim=control_dim,
            mode="slow_jacobian_mode1",
            buffer_size=buffer_size,
            num_regimes=num_regimes,
            stratified=(buffer_policy == "stratified"),
            eta=eta,
            damping_lambda=damping_lambda,
            kappa_norm_bound=kappa_norm_bound,
            kinematic_lower_bound_gain=kinematic_lower_bound_gain,
            kinematic_clamp_factor=kinematic_clamp_factor,
            use_lag_compensation=use_lag_compensation,
            use_exact_eig=use_exact_eig,
            seed=seed,
        )
        self.step_rule = str(step_rule)
        self.buffer_policy = str(buffer_policy)
        self.use_kdc_metric = bool(use_kdc_metric)
        self.k_metric_type = str(k_metric_type)
        self.gradient_source = str(gradient_source)
        self.legacy_crb0_mode1_eig = bool(legacy_crb0_mode1_eig)

        eff_cap = 1 if self.buffer_policy == "none" else max(1, int(buffer_size))
        eff_strat = self.buffer_policy == "stratified"
        self.buffer = StratifiedReplayBuffer(
            capacity=eff_cap,
            num_regimes=num_regimes,
            stratified=eff_strat,
            min_novelty_dist=self.min_novelty_dist,
        )
        self.recent_live: Deque[Tuple[np.ndarray, np.ndarray]] = deque(maxlen=16)

    def _compute_metric_gain(
        self,
        nominal_jacobians: Optional[
            Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        ],
    ) -> Optional[np.ndarray]:
        """Compute residual gain K_dc (steady-state ZOH) or K_1step (single-step)."""
        use_kinematic = (self.step_rule == "mode2_secant") or (nominal_jacobians is None)
        if use_kinematic:
            if self.state_dim >= 6:
                Phi_kin, B_kin = self._kinematic_model_free_proxy()
                if self.k_metric_type == "1step":
                    return self.de_dx_broyden @ B_kin
                eye_n = np.eye(self.state_dim, dtype=float)
                S_kin_dc = np.linalg.solve(eye_n - Phi_kin, B_kin)
                return self.de_dx_broyden @ S_kin_dc
            return None

        df_dx, df_du, du_base_dx, de_dx = nominal_jacobians
        if self.k_metric_type == "1step":
            K_1s = de_dx @ df_du
            return K_1s if np.all(np.isfinite(K_1s)) else None

        A_cl = df_dx + df_du @ du_base_dx
        eye_n = np.eye(self.state_dim, dtype=float)
        try:
            S_dc = np.linalg.solve(eye_n - A_cl, df_du)
            K_dc = de_dx @ S_dc
            if np.all(np.isfinite(K_dc)):
                return K_dc
        except np.linalg.LinAlgError:
            pass
        return None

    def _propagate_with_phi(
        self,
        x: np.ndarray,
        u: np.ndarray,
        nominal_jacobians: Optional[
            Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        ],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Propagate S_{k+1} = Phi_k S_k + Lambda_k and return (S_k, Phi_k @ S_k, de_dx)."""
        S_curr = self.S_k.copy()
        J_g = self.comp.parameter_jacobian(x, self.theta)
        dg_dx = self.comp.state_jacobian(x, self.theta)

        if nominal_jacobians is not None and self.step_rule != "mode2_secant":
            df_dx, df_du, du_base_dx, de_dx = nominal_jacobians
            Phi_k = df_dx + df_du @ (du_base_dx - self.state_feedback_damping * dg_dx)
            Phi_k = self._clip_transition_matrix(Phi_k)
            Phi_S = Phi_k @ S_curr
            self.S_k = Phi_S + (df_du @ J_g)
            return S_curr, Phi_S, de_dx.copy()

        if self.state_dim >= 6:
            Phi_kin, B_kin = self._kinematic_model_free_proxy()
            Phi_k = Phi_kin - self.state_feedback_damping * (B_kin @ dg_dx)
            Phi_k = self._clip_transition_matrix(Phi_k)
            Phi_S = Phi_k @ S_curr
            self.S_k = Phi_S + (B_kin @ J_g)
            de_dx = self.de_dx_broyden.copy()
        else:
            Phi_S = 0.85 * S_curr
            de_dx = np.zeros((self.control_dim, self.state_dim), dtype=float)
            self.S_k = Phi_S.copy()
        return S_curr, Phi_S, de_dx

    def compute_buffer_operators(
        self,
        theta: Optional[np.ndarray] = None,
        K_dc: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compute H_geom_unreg, H_hat, CRB_hat, and G_buf with orthogonal flags."""
        th = self.theta if theta is None else theta
        samples = self.buffer.get_all()
        n_b = len(samples)
        p = self.param_dim

        if n_b == 0:
            return (
                np.zeros((p, p), dtype=float),
                self.damping_lambda * np.eye(p, dtype=float),
                np.zeros((p, p), dtype=float),
                np.zeros(p, dtype=float),
            )

        H_geom_accum = np.zeros((p, p), dtype=float)
        H_accum = np.zeros((p, p), dtype=float)
        CRB_accum = np.zeros((p, p), dtype=float)
        G_accum = np.zeros(p, dtype=float)

        K_eff = self._last_K_dc if K_dc is None else K_dc
        use_res = bool(self.use_kdc_metric and K_eff is not None)
        use_1step_s = self.k_metric_type == "1step"

        for s in samples:
            J_i = self.comp.parameter_jacobian(s.x, th)
            H_geom_accum += J_i.T @ J_i
            J_eff = (K_eff @ J_i) if use_res else J_i
            H_accum += J_eff.T @ J_eff

            S_crb = s.Phi_S if (use_1step_s and hasattr(s, "Phi_S")) else s.S
            CRB_accum += J_eff.T @ (s.de_dx @ S_crb)

            if self.gradient_source == "replay_relinearized":
                dg = self.comp.forward(s.x, th) - s.g_old
                e_eval = s.e + (K_eff @ dg if K_eff is not None else dg)
                G_accum += J_eff.T @ e_eval
            elif self.gradient_source == "replay_raw":
                G_accum += J_eff.T @ s.e

        inv_n = 1.0 / float(n_b)
        H_geom_unreg = inv_n * H_geom_accum
        H_hat = inv_n * H_accum + self.damping_lambda * np.eye(p, dtype=float)
        CRB_hat = inv_n * CRB_accum

        if self.gradient_source in ("replay_relinearized", "replay_raw"):
            G_buf = inv_n * G_accum + self.damping_lambda * th
        elif self.gradient_source == "live" and len(self.recent_live) > 0:
            x_live, e_live = self.recent_live[-1]
            J_live = self.comp.parameter_jacobian(x_live, th)
            J_eff_live = (K_eff @ J_live) if use_res else J_live
            G_buf = J_eff_live.T @ e_live + self.damping_lambda * th
        elif self.gradient_source in ("mini_window_4", "mini_window_8") and len(self.recent_live) > 0:
            win_len = 4 if self.gradient_source == "mini_window_4" else 8
            win = list(self.recent_live)[-win_len:]
            G_win = np.zeros(p, dtype=float)
            for x_w, e_w in win:
                J_w = self.comp.parameter_jacobian(x_w, th)
                J_eff_w = (K_eff @ J_w) if use_res else J_w
                G_win += J_eff_w.T @ e_w
            G_buf = (G_win / float(len(win))) + self.damping_lambda * th
        else:
            G_buf = self.damping_lambda * th

        return H_geom_unreg, H_hat, CRB_hat, G_buf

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
        """Run one adaptation step with clean orthogonal operators and rich diagnostics."""
        if self.prev_regime is not None and regime != self.prev_regime:
            self.S_k = self.contact_damping * self.S_k
        self.prev_regime = regime

        S_curr, Phi_S, de_dx = self._propagate_with_phi(x, u, nominal_jacobians)
        K_eff = self._compute_metric_gain(nominal_jacobians)
        if K_eff is not None:
            self._last_K_dc = K_eff

        g_curr = self.comp.forward(x, self.theta)
        sample = DiagnosticSample(
            x=x.copy(),
            u=u.copy(),
            e=e.copy(),
            g_old=g_curr.copy(),
            S=S_curr,
            Phi_S=Phi_S,
            de_dx=de_dx,
            regime=regime,
            step_idx=step_idx,
        )
        self.buffer.add(sample)
        self.recent_live.append((x.copy(), e.copy()))

        H_geom_unreg, H_hat, CRB_hat, G_buf = self.compute_buffer_operators(
            self.theta, K_dc=K_eff
        )
        if self.legacy_crb0_mode1_eig:
            CRB_hat = np.zeros_like(H_hat)

        CRB_sym = 0.5 * (CRB_hat + CRB_hat.T)
        th_lag = 0.5 * (self.theta_prev_1 + self.theta_prev_2)
        FIR_term = (
            CRB_sym @ (self.theta - th_lag)
            if self.use_lag_compensation
            else np.zeros(self.param_dim, dtype=float)
        )
        G_hat = G_buf + FIR_term

        H_sym = 0.5 * (H_hat + H_hat.T)
        J_total_sym = H_sym + CRB_sym
        eig_H = np.linalg.eigvalsh(H_sym)
        eig_J = np.linalg.eigvalsh(J_total_sym)
        eig_CRB = np.linalg.eigvalsh(CRB_sym)
        lam_max_H_exact = float(eig_H[-1])
        lam_max_J_exact = float(eig_J[-1])
        lam_max_CRB_sym = float(eig_CRB[-1])
        lam_max_J_true_eff = max(lam_max_H_exact, lam_max_J_exact)

        H_unreg = H_sym - self.damping_lambda * np.eye(self.param_dim, dtype=float)
        crb_vs_H_rel_diff = float(
            np.linalg.norm(CRB_sym - H_unreg, ord="fro")
            / max(float(np.linalg.norm(H_unreg, ord="fro")), 1e-12)
        )
        crb_to_H_spec_ratio = float(lam_max_CRB_sym / max(lam_max_H_exact, 1e-12))

        sv = np.linalg.svd(H_geom_unreg, compute_uv=False)
        num_rank = int(np.sum(sv > 0.022 * max(float(sv[0]), 1e-8)))
        sv_idx = 7 if self.control_dim == 2 else min(2 * self.control_dim - 1, len(sv) - 1)
        lam_min_H_exact = float(max(sv[min(sv_idx, len(sv) - 1)], 1e-8))
        sv0 = float(sv[0]) if len(sv) > 0 else 0.0
        sv17 = float(sv[17]) if len(sv) > 17 else 0.0
        sv23 = float(sv[23]) if len(sv) > 23 else 0.0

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

        L_mode1 = max(lam_H_est, lam_J_est)

        self.theta_history.append(self.theta.copy())
        self.grad_history.append(G_hat.copy())
        if len(self.theta_history) > (self.secant_window_tau + 4):
            self.theta_history.pop(0)
            self.grad_history.pop(0)

        norm_d_theta = 0.0
        gamma_raw = 0.0
        gamma_pos = 0.0
        if len(self.theta_history) > self.secant_window_tau:
            d_theta = self.theta - self.theta_history[-self.secant_window_tau - 1]
            d_grad = G_hat - self.grad_history[-self.secant_window_tau - 1]
            y_fb = d_grad - (H_hat @ d_theta)
            norm_d_theta_sq = float(np.dot(d_theta, d_theta))
            norm_d_theta = float(np.sqrt(norm_d_theta_sq))
            denom = norm_d_theta_sq + self.secant_eps
            gamma_raw = float(np.dot(d_theta, y_fb)) / denom
            gamma_pos = max(0.0, gamma_raw)
            self.gamma_fb_ema = (
                self.secant_beta_ema * self.gamma_fb_ema
                + (1.0 - self.secant_beta_ema) * gamma_pos
            )

        omega_k = float(np.exp(-(norm_d_theta ** 2) / (self.secant_sigma_theta ** 2)))
        delta_lambda_kin = self.kinematic_lower_bound_gain * max(0.0, lam_J_est - lam_H_est)
        clamp_floor = self.kinematic_clamp_factor * delta_lambda_kin
        secant_exceeds_clamp = 1.0 if (gamma_pos > clamp_floor and clamp_floor > 0.0) else 0.0
        self.gamma_fb_ema = max(self.gamma_fb_ema, clamp_floor)
        L_mode2 = (
            lam_H_est
            + (1.0 - omega_k) * self.gamma_fb_ema
            + omega_k * delta_lambda_kin
        )

        crb_fro_bound = float(np.linalg.norm(CRB_hat, ord="fro"))
        L_mode3 = lam_H_est + self.kappa_norm_bound * crb_fro_bound

        delta_k = 0.0
        grad_norm = float(np.linalg.norm(G_hat))
        grad_buf_norm = float(np.linalg.norm(G_buf))
        fir_term_norm = float(np.linalg.norm(FIR_term))
        fir_dot_gbuf = float(np.dot(G_buf, FIR_term))
        fir_cos_gbuf = float(fir_dot_gbuf / max(grad_buf_norm * fir_term_norm, 1e-12))

        if self.step_rule == "ggn_H":
            L_active = lam_H_est
        elif self.step_rule == "mode1_chain":
            L_active = L_mode1
        elif self.step_rule == "mode2_secant":
            L_active = L_mode2
        elif self.step_rule == "mode3_frob":
            L_active = L_mode3
        else:
            raise ValueError(f"Unknown step_rule: {self.step_rule}")

        if adapt_enabled:
            delta_k = self.eta / max(L_active, 1e-6)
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
            "L_active": float(L_active),
            "L_mode1": float(L_mode1),
            "L_mode2": float(L_mode2),
            "L_mode3": float(L_mode3),
            "lam_max_H_exact": lam_max_H_exact,
            "lam_max_H_pi": lam_max_H_pi,
            "lam_min_H_exact": lam_min_H_exact,
            "lam_max_J_exact": lam_max_J_exact,
            "lam_max_J_pi": lam_max_J_pi,
            "lam_max_J_true_eff": lam_max_J_true_eff,
            "lam_max_CRB_sym": lam_max_CRB_sym,
            "crb_vs_H_rel_diff": crb_vs_H_rel_diff,
            "crb_to_H_spec_ratio": crb_to_H_spec_ratio,
            "crb_fro_norm": crb_fro_bound,
            "num_rank_H": float(num_rank),
            "sv0": sv0,
            "sv17": sv17,
            "sv23": sv23,
            "norm_S": float(np.linalg.norm(S_curr, ord="fro")),
            "norm_e": float(np.linalg.norm(e)),
            "grad_norm": grad_norm,
            "grad_buf_norm": grad_buf_norm,
            "fir_term_norm": fir_term_norm,
            "fir_dot_gbuf": fir_dot_gbuf,
            "fir_cos_gbuf": fir_cos_gbuf,
            "theta_norm": float(np.linalg.norm(self.theta)),
            "theta1_norm": float(np.linalg.norm(self.theta[60:])),
            "norm_d_theta": float(norm_d_theta),
            "gamma_raw": float(gamma_raw),
            "gamma_pos": float(gamma_pos),
            "gamma_fb_ema": float(self.gamma_fb_ema),
            "delta_lambda_kin": float(delta_lambda_kin),
            "omega_k": float(omega_k),
            "secant_exceeds_clamp": float(secant_exceeds_clamp),
            "crit_delta_true": 2.0 / max(lam_max_J_true_eff, 1e-6),
            "crit_delta_fixed_dist": 2.0 / max(lam_max_H_exact, 1e-6),
        }


# =============================================================================
# Objective mj_rne Ground-Truth Disturbance Helper
# =============================================================================

def compute_rne_disturbance(sim_plant: UnitreeGo2MuJoCoPlant) -> Dict[str, np.ndarray]:
    """
    Evaluate nominal twin vs live model via MuJoCo mj_rne after updating nom_data kinematics.
    Projects the 6D unmodeled base wrench (dw_base = tau_act[:6] - tau_nom[:6]) onto
    vertical stance foot support to express total payload/bias disturbance in 6D synergy space.
    """
    sim_plant.nom_data.qpos[:] = sim_plant.data.qpos[:]
    sim_plant.nom_data.qvel[:] = sim_plant.data.qvel[:]
    sim_plant.nom_data.qacc[:] = sim_plant.data.qacc[:]
    mujoco.mj_kinematics(sim_plant.nom_model, sim_plant.nom_data)
    mujoco.mj_comPos(sim_plant.nom_model, sim_plant.nom_data)
    mujoco.mj_comVel(sim_plant.nom_model, sim_plant.nom_data)

    tau_nom_0 = np.zeros(sim_plant.nom_model.nv, dtype=float)
    tau_act_0 = np.zeros(sim_plant.model.nv, dtype=float)
    mujoco.mj_rne(sim_plant.nom_model, sim_plant.nom_data, 0, tau_nom_0)
    mujoco.mj_rne(sim_plant.model, sim_plant.data, 0, tau_act_0)

    tau_nom_1 = np.zeros(sim_plant.nom_model.nv, dtype=float)
    tau_act_1 = np.zeros(sim_plant.model.nv, dtype=float)
    mujoco.mj_rne(sim_plant.nom_model, sim_plant.nom_data, 1, tau_nom_1)
    mujoco.mj_rne(sim_plant.model, sim_plant.data, 1, tau_act_1)

    Jz_b = np.zeros((4, 6), dtype=float)
    Jz_j = np.zeros((4, 12), dtype=float)
    jacp = np.zeros((3, sim_plant.model.nv), dtype=float)
    for i, sid in enumerate(sim_plant.foot_site_ids):
        mujoco.mj_jacSite(sim_plant.model, sim_plant.data, jacp, None, sid)
        Jz_b[i] = jacp[2, :6]
        Jz_j[i] = jacp[2, 6:18]

    def _proj(dw: np.ndarray, dj: np.ndarray) -> np.ndarray:
        fz = np.linalg.lstsq(Jz_b[:, [2, 3, 4]].T, dw[[2, 3, 4]], rcond=1e-3)[0]
        return sim_plant.V_synergy.T @ (dj - (Jz_j.T @ fz))

    d_acc0 = _proj(tau_act_0[:6] - tau_nom_0[:6], tau_act_0[6:18] - tau_nom_0[6:18])
    d_acc1 = _proj(tau_act_1[:6] - tau_nom_1[:6], tau_act_1[6:18] - tau_nom_1[6:18])
    return {
        "d_acc0": d_acc0,
        "d_acc1": d_acc1,
        "dw_base_acc0": tau_act_0[:6] - tau_nom_0[:6],
    }


def _to_jsonable(obj: Any) -> Any:
    """Convert numpy objects and non-finite floats cleanly for JSON serialization."""
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _to_jsonable(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return None if not np.isfinite(val) else val
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


# =============================================================================
# Unified 26 s Simulation Runner
# =============================================================================

def run_diagnostic_trajectory(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """
    Execute one deterministic MuJoCo trajectory with matched Phase 1-2 pre-calibration
    (unless overridden) and orthogonal Phase 3 configuration.
    """
    variant_key = str(cfg["variant_key"])
    seed = int(cfg.get("seed", 42))
    terrain = str(cfg.get("terrain", "compliant"))
    payload = float(cfg.get("payload", 3.8))
    total_steps = int(cfg.get("total_steps", 2600))
    process_noise_std = float(cfg.get("process_noise_std", 0.0018))
    compliant_solref = tuple(cfg.get("compliant_solref", (0.022, 0.72)))
    compliant_friction = float(cfg.get("compliant_friction", 0.50))
    rapid_switch = bool(cfg.get("rapid_switch", False))

    p12_step_rule = str(cfg.get("p12_step_rule", "mode1_chain"))
    p12_eta = float(cfg.get("p12_eta", 1.68))
    p12_lag = bool(cfg.get("p12_lag", True))
    p12_adapt = bool(cfg.get("p12_adapt", True))

    p3_step_rule = str(cfg.get("step_rule", "mode1_chain"))
    p3_buffer_policy = str(cfg.get("buffer_policy", "stratified"))
    p3_eta = float(cfg.get("eta", 1.68))
    p3_use_kdc = bool(cfg.get("use_kdc_metric", True))
    p3_k_type = str(cfg.get("k_metric_type", "dc"))
    p3_grad_src = str(cfg.get("gradient_source", "replay_relinearized"))
    p3_lag = bool(cfg.get("use_lag_compensation", False))
    p3_adapt = bool(cfg.get("p3_adapt", True))
    p3_kin_gain = float(cfg.get("kinematic_lower_bound_gain", 1.75))
    p3_kin_clamp = float(cfg.get("kinematic_clamp_factor", 0.65))
    p3_exact_eig = bool(cfg.get("use_exact_eig", False))
    p3_legacy_crb0 = bool(cfg.get("legacy_crb0_mode1_eig", False))

    compute_alloc_sat = bool(cfg.get("compute_alloc_sat", False))
    compute_rne = bool(cfg.get("compute_rne", False))
    return_theta = bool(cfg.get("return_theta", False))
    return_arrays = bool(cfg.get("return_arrays", False))
    zoom_range = cfg.get("zoom_range", None)

    bridge_cfg = ROS2BridgeConfig(
        control_rate_hz=100.0,
        learner_mode="slow_jacobian_mode1",
        buffer_size=32,
        num_regimes=4,
        eta=p12_eta,
        damping_lambda=0.08,
        use_isaac_nominal_jacobians=True,
    )
    sim_plant = UnitreeGo2MuJoCoPlant(
        dt=0.01,
        sim_dt=0.002,
        process_noise_std=process_noise_std,
        provide_nominal_jacobians=True,
        payload_mass=payload,
        compliant_solref=compliant_solref,
        compliant_friction=compliant_friction,
        terrain_type=terrain,
        seed=seed,
    )
    plant = UnitreeGo2ROS2Bridge(config=bridge_cfg, sim_plant=sim_plant, seed=seed)
    comp = MLPCompensator(state_dim=12, control_dim=6, hidden_dim=10, seed=101)
    learner = DiagnosticSlowJacobianLearner(
        compensator=comp,
        state_dim=12,
        control_dim=6,
        step_rule=p12_step_rule,
        buffer_policy=p3_buffer_policy,
        buffer_size=32,
        num_regimes=4,
        eta=p12_eta,
        damping_lambda=0.08,
        kappa_norm_bound=0.42,
        use_kdc_metric=p3_use_kdc,
        k_metric_type="dc",
        gradient_source="replay_relinearized",
        use_lag_compensation=p12_lag,
        kinematic_lower_bound_gain=p3_kin_gain,
        kinematic_clamp_factor=p3_kin_clamp,
        use_exact_eig=p3_exact_eig,
        legacy_crb0_mode1_eig=False,
        seed=seed + 5,
    )

    x = plant.reset()
    tau12_prev = np.zeros(12, dtype=float)

    track_err = np.zeros(total_steps, dtype=float)
    torque_rate = np.zeros(total_steps, dtype=float)
    comp_tau12_hist = np.zeros((total_steps, 12), dtype=float)
    rank_arr = np.zeros(total_steps, dtype=float)
    delta_arr = np.zeros(total_steps, dtype=float)
    delta_ggn_arr = np.zeros(total_steps, dtype=float)
    lam_H_arr = np.zeros(total_steps, dtype=float)
    lam_J_arr = np.zeros(total_steps, dtype=float)
    lam_CRB_arr = np.zeros(total_steps, dtype=float)
    crb_vs_H_arr = np.zeros(total_steps, dtype=float)
    crb_ratio_arr = np.zeros(total_steps, dtype=float)
    norm_S_arr = np.zeros(total_steps, dtype=float)
    norm_e_arr = np.zeros(total_steps, dtype=float)
    gbuf_norm_arr = np.zeros(total_steps, dtype=float)
    fir_norm_arr = np.zeros(total_steps, dtype=float)
    fir_dot_arr = np.zeros(total_steps, dtype=float)
    fir_cos_arr = np.zeros(total_steps, dtype=float)
    ghat_norm_arr = np.zeros(total_steps, dtype=float)
    th_norm_arr = np.zeros(total_steps, dtype=float)
    th1_norm_arr = np.zeros(total_steps, dtype=float)
    sv0_arr = np.zeros(total_steps, dtype=float)
    sv17_arr = np.zeros(total_steps, dtype=float)
    sv23_arr = np.zeros(total_steps, dtype=float)
    gamma_raw_arr = np.zeros(total_steps, dtype=float)
    gamma_pos_arr = np.zeros(total_steps, dtype=float)
    gamma_ema_arr = np.zeros(total_steps, dtype=float)
    dlam_kin_arr = np.zeros(total_steps, dtype=float)
    omega_k_arr = np.zeros(total_steps, dtype=float)
    secant_exceeds_arr = np.zeros(total_steps, dtype=float)

    sat_frac_arr = np.zeros(total_steps, dtype=float)
    any_sat_arr = np.zeros(total_steps, dtype=float)
    alloc_res_arr = np.zeros(total_steps, dtype=float)
    sub_res_arr = np.zeros(total_steps, dtype=float)

    rne_bias_err_arr = np.zeros(total_steps, dtype=float)
    rne_full_err_arr = np.zeros(total_steps, dtype=float)
    rne_inc_bias_err_arr = np.zeros(total_steps, dtype=float)
    rne_bias_norm_arr = np.zeros(total_steps, dtype=float)

    theta_hist = np.zeros((total_steps, comp.param_dim), dtype=float)
    theta_p1_frozen: Optional[np.ndarray] = None

    fell_at_s = -1.0
    fall_trigger = "none"
    diverged = False
    zoom_steps: List[Dict[str, Any]] = []

    try:
        for k in range(total_steps):
            if k < 350:
                sim_plant.set_deployment_mismatch(False)
                adapt_active = p12_adapt
                learner.step_rule = p12_step_rule
                learner.eta = p12_eta
                learner.use_lag_compensation = p12_lag
                learner.k_metric_type = "dc"
                learner.gradient_source = "replay_relinearized"
                learner.legacy_crb0_mode1_eig = False
                learner.use_exact_eig = False
            elif k < 700:
                sim_plant.set_deployment_mismatch(True)
                adapt_active = False
                if theta_p1_frozen is None:
                    theta_p1_frozen = learner.theta.copy()
            else:
                if rapid_switch:
                    sim_plant.set_deployment_mismatch(True)
                    phase_on = ((k - 700) // 100) % 2 == 0
                    sim_plant.set_payload(payload if phase_on else 1e-6, sim_plant.payload_offset)
                else:
                    sim_plant.set_deployment_mismatch(True)
                adapt_active = p3_adapt
                learner.step_rule = p3_step_rule
                learner.eta = p3_eta
                learner.use_lag_compensation = p3_lag
                learner.k_metric_type = p3_k_type
                learner.gradient_source = p3_grad_src
                learner.legacy_crb0_mode1_eig = p3_legacy_crb0
                learner.use_exact_eig = p3_exact_eig

            x_ref = plant.get_reference(k)
            u_base = plant.compute_base_control(x, x_ref)
            g_val = learner.predict_compensator(x) if (adapt_active or k >= 350) else np.zeros(6, dtype=float)
            if not p12_adapt and k < 700:
                g_val = np.zeros(6, dtype=float)
            u = u_base - g_val

            alloc_res = 0.0
            sub_res = 0.0
            if compute_alloc_sat:
                tau_alloc_unclip, ctrl_cmd_full = _compute_unclipped_substep_torque(
                    sim_plant, u, k, g_val
                )
                alloc_res = float(np.linalg.norm(np.clip(tau_alloc_unclip, -23.7, 23.7) - tau_alloc_unclip))
                sub_res = float(np.linalg.norm(np.clip(ctrl_cmd_full, -23.7, 23.7) - ctrl_cmd_full))

            x_next = plant.step(x, u)
            if not np.all(np.isfinite(x_next)):
                diverged = True
                if fell_at_s < 0.0:
                    fell_at_s = float(k * plant.dt)
                    fall_trigger = "nan_divergence"
                break

            e = plant.compute_residual_error(x, x_next, u, x_ref)
            jacs = sim_plant.get_nominal_jacobians(x, u)
            regime = plant.get_regime_label(x)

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
            sat_mask = np.abs(tau12_eff) >= (23.7 - 1e-3)
            sat_frac = float(np.mean(sat_mask))
            sat_frac_arr[k] = sat_frac
            any_sat_arr[k] = 1.0 if np.any(sat_mask) else 0.0
            alloc_res_arr[k] = alloc_res
            sub_res_arr[k] = sub_res

            torque_rate[k] = float(np.linalg.norm(tau12_eff - tau12_prev) / plant.dt)
            tau12_prev = tau12_eff
            track_err[k] = float(np.linalg.norm(x[:6] - x_ref[:6]))
            comp_tau12_hist[k] = sim_plant.last_comp_tau12.copy()
            rank_arr[k] = info["num_rank_H"]
            delta_arr[k] = info["delta_k"]
            delta_ggn_arr[k] = p3_eta / max(info["lam_max_H_pi"], 1e-6)
            lam_H_arr[k] = info["lam_max_H_exact"]
            lam_J_arr[k] = info["lam_max_J_exact"]
            lam_CRB_arr[k] = info["lam_max_CRB_sym"]
            crb_vs_H_arr[k] = info["crb_vs_H_rel_diff"]
            crb_ratio_arr[k] = info["crb_to_H_spec_ratio"]
            norm_S_arr[k] = info["norm_S"]
            norm_e_arr[k] = info["norm_e"]
            gbuf_norm_arr[k] = info["grad_buf_norm"]
            fir_norm_arr[k] = info["fir_term_norm"]
            fir_dot_arr[k] = info["fir_dot_gbuf"]
            fir_cos_arr[k] = info["fir_cos_gbuf"]
            ghat_norm_arr[k] = info["grad_norm"]
            th_norm_arr[k] = info["theta_norm"]
            th1_norm_arr[k] = info["theta1_norm"]
            sv0_arr[k] = info["sv0"]
            sv17_arr[k] = info["sv17"]
            sv23_arr[k] = info["sv23"]
            gamma_raw_arr[k] = info["gamma_raw"]
            gamma_pos_arr[k] = info["gamma_pos"]
            gamma_ema_arr[k] = info["gamma_fb_ema"]
            dlam_kin_arr[k] = info["delta_lambda_kin"]
            omega_k_arr[k] = info["omega_k"]
            secant_exceeds_arr[k] = info["secant_exceeds_clamp"]
            theta_hist[k] = learner.theta.copy()

            if compute_rne and k >= 700:
                rne_out = compute_rne_disturbance(sim_plant)
                tau_comp_syn = -sim_plant.g_alloc * g_val
                g_p1 = comp.forward(x, theta_p1_frozen) if theta_p1_frozen is not None else np.zeros(6)
                delta_tau_comp_syn = -sim_plant.g_alloc * (g_val - g_p1)
                rne_bias_err_arr[k] = float(np.linalg.norm(tau_comp_syn - rne_out["d_acc0"]))
                rne_full_err_arr[k] = float(np.linalg.norm(tau_comp_syn - rne_out["d_acc1"]))
                rne_inc_bias_err_arr[k] = float(np.linalg.norm(delta_tau_comp_syn - rne_out["d_acc0"]))
                rne_bias_norm_arr[k] = float(np.linalg.norm(rne_out["d_acc0"]))

            rpy_now = quat_to_rpy(sim_plant.data.sensordata[0:4])
            z_now = float(sim_plant.data.qpos[2])
            if sim_plant.is_fallen() and fell_at_s < 0.0:
                fell_at_s = float(k * plant.dt)
                reasons = []
                if z_now < 0.13:
                    reasons.append("z<0.13")
                if abs(float(rpy_now[0])) > 0.78:
                    reasons.append("|roll|>0.78")
                if abs(float(rpy_now[1])) > 0.78:
                    reasons.append("|pitch|>0.78")
                fall_trigger = "+".join(reasons) if reasons else "fallen"

            if zoom_range is not None and zoom_range[0] <= k < zoom_range[1]:
                zoom_steps.append({
                    "k": int(k),
                    "t": round(float(k * plant.dt), 2),
                    "regime": int(regime),
                    "delta_k": float(info["delta_k"]),
                    "lam_max_H": float(info["lam_max_H_exact"]),
                    "lam_max_J": float(info["lam_max_J_exact"]),
                    "lam_max_CRB": float(info["lam_max_CRB_sym"]),
                    "grad_buf_norm": float(info["grad_buf_norm"]),
                    "fir_term_norm": float(info["fir_term_norm"]),
                    "norm_S": float(info["norm_S"]),
                    "crb_fro_norm": float(info["crb_fro_norm"]),
                    "norm_e": float(info["norm_e"]),
                    "theta_norm": float(info["theta_norm"]),
                    "comp_tau12_norm": float(np.linalg.norm(sim_plant.last_comp_tau12)),
                    "sat_motor_frac": sat_frac,
                    "alloc_clip_res": alloc_res,
                    "substep_clip_res": sub_res,
                    "z": z_now,
                    "roll": float(rpy_now[0]),
                    "pitch": float(rpy_now[1]),
                    "track_err": float(track_err[k]),
                    "fell": bool(sim_plant.is_fallen()),
                })

            x = x_next
    except Exception as exc:
        diverged = True
        fall_trigger = f"exception:{type(exc).__name__}"
        if fell_at_s < 0.0:
            fell_at_s = float(k * 0.01)

    p3 = np.arange(min(700, total_steps), total_steps)
    p3a = np.arange(min(700, total_steps), min(1250, total_steps))
    hold = np.arange(min(1250, total_steps), min(1601, total_steps))
    post = np.arange(min(1600, total_steps), min(1951, total_steps))

    def _chatt(sl: np.ndarray) -> float:
        if len(sl) < 4:
            return 0.0
        d2 = 0.25 * np.diff(comp_tau12_hist[sl], n=2, axis=0)
        return float(np.mean(np.sqrt(np.mean(d2 ** 2, axis=1))))

    comp_chatt = _chatt(p3)
    hold_chatt = _chatt(hold)

    tau_relax_self = 5.50
    th_ss_p3a = np.zeros(comp.param_dim)
    th_ss_end = np.zeros(comp.param_dim)
    if len(p3a) >= 100:
        th_p3a = theta_hist[p3a]
        th_ss_p3a = np.mean(th_p3a[-100:], axis=0)
        th_dist = np.linalg.norm(th_p3a - th_ss_p3a, axis=1)
        idx_relax = np.where(th_dist <= th_dist[0] / np.e)[0]
        tau_relax_self = float(idx_relax[0] * 0.01) if len(idx_relax) > 0 else 5.50
    if total_steps >= 2600:
        th_ss_end = np.mean(theta_hist[2500:2600], axis=0)

    if fell_at_s >= 0.0:
        fell_k = min(total_steps - 1, int(round(fell_at_s / 0.01)))
        win_idx = np.arange(max(0, fell_k - 100), fell_k + 1)
    else:
        win_idx = p3 if len(p3) > 0 else np.arange(total_steps)

    out: Dict[str, Any] = {
        "variant_key": variant_key,
        "seed": seed,
        "terrain": terrain,
        "payload": payload,
        "step_rule": p3_step_rule,
        "eta": p3_eta,
        "use_lag": p3_lag,
        "use_kdc": p3_use_kdc,
        "k_metric_type": p3_k_type,
        "gradient_source": p3_grad_src,
        "fell": bool(fell_at_s >= 0.0),
        "fell_at_s": float(fell_at_s),
        "fall_trigger": fall_trigger,
        "diverged": diverged,
        "phase3_rmse": float(np.sqrt(np.mean(track_err[p3] ** 2))) if len(p3) else 0.0,
        "phase3a_rmse": float(np.sqrt(np.mean(track_err[p3a] ** 2))) if len(p3a) else 0.0,
        "hold_rmse": float(np.sqrt(np.mean(track_err[hold] ** 2))) if len(hold) else 0.0,
        "post_hold_peak": float(np.max(track_err[post])) if len(post) else 0.0,
        "comp_chattering": comp_chatt,
        "hold_chattering": hold_chatt,
        "mean_torque_rate": float(np.mean(torque_rate[p3])) if len(p3) else 0.0,
        "min_hold_rank": float(np.min(rank_arr[hold])) if len(hold) else 0.0,
        "tau_relax_self_s": tau_relax_self,
        "mean_delta_p3": float(np.mean(delta_arr[p3])) if len(p3) else 0.0,
        "mean_delta_p3a": float(np.mean(delta_arr[p3a])) if len(p3a) else 0.0,
        "mean_delta_ratio_p3": float(np.mean(delta_arr[p3] / np.maximum(delta_ggn_arr[p3], 1e-12))) if len(p3) else 0.0,
        "mean_lam_H_p3": float(np.mean(lam_H_arr[p3])) if len(p3) else 0.0,
        "mean_lam_J_p3": float(np.mean(lam_J_arr[p3])) if len(p3) else 0.0,
        "mean_crb_vs_H_rel_diff_p3": float(np.mean(crb_vs_H_arr[p3])) if len(p3) else 0.0,
        "mean_crb_to_H_spec_ratio_p3": float(np.mean(crb_ratio_arr[p3])) if len(p3) else 0.0,
        "mean_norm_S_p3": float(np.mean(norm_S_arr[p3])) if len(p3) else 0.0,
        "mean_norm_e_p3": float(np.mean(norm_e_arr[p3])) if len(p3) else 0.0,
        "sat_motor_frac_mean_win": float(np.mean(sat_frac_arr[win_idx])),
        "sat_step_any_frac_win": float(np.mean(any_sat_arr[win_idx])),
        "alloc_clip_res_mean_win": float(np.mean(alloc_res_arr[win_idx])),
        "alloc_clip_res_max_win": float(np.max(alloc_res_arr[win_idx])),
        "substep_clip_res_mean_win": float(np.mean(sub_res_arr[win_idx])),
        "gamma_raw_mean_p3": float(np.mean(gamma_raw_arr[p3])) if len(p3) else 0.0,
        "gamma_raw_pos_frac_p3": float(np.mean(gamma_raw_arr[p3] > 0.0)) if len(p3) else 0.0,
        "gamma_pos_mean_p3": float(np.mean(gamma_pos_arr[p3])) if len(p3) else 0.0,
        "gamma_ema_mean_p3": float(np.mean(gamma_ema_arr[p3])) if len(p3) else 0.0,
        "dlam_kin_mean_p3": float(np.mean(dlam_kin_arr[p3])) if len(p3) else 0.0,
        "omega_k_mean_p3": float(np.mean(omega_k_arr[p3])) if len(p3) else 0.0,
        "secant_exceeds_clamp_frac_p3": float(np.mean(secant_exceeds_arr[p3])) if len(p3) else 0.0,
        "rne_bias_err_p3": float(np.mean(rne_bias_err_arr[p3])) if (compute_rne and len(p3)) else None,
        "rne_inc_bias_err_p3": float(np.mean(rne_inc_bias_err_arr[p3])) if (compute_rne and len(p3)) else None,
        "th_ss_p3a": th_ss_p3a,
        "th_ss_end": th_ss_end,
    }
    if zoom_range is not None:
        out["zoom_steps"] = zoom_steps
    if return_theta:
        out["theta_hist"] = theta_hist
    if return_arrays:
        out["arrays"] = {
            "track_err": track_err,
            "norm_e": norm_e_arr,
            "delta": delta_arr,
            "lam_H": lam_H_arr,
            "lam_J": lam_J_arr,
            "lam_CRB": lam_CRB_arr,
            "crb_vs_H": crb_vs_H_arr,
            "crb_ratio": crb_ratio_arr,
            "norm_S": norm_S_arr,
            "gbuf_norm": gbuf_norm_arr,
            "fir_norm": fir_norm_arr,
            "fir_dot": fir_dot_arr,
            "fir_cos": fir_cos_arr,
            "ghat_norm": ghat_norm_arr,
            "th_norm": th_norm_arr,
            "th1_norm": th1_norm_arr,
            "sv0": sv0_arr,
            "sv17": sv17_arr,
            "sv23": sv23_arr,
            "rank": rank_arr,
            "comp_tau12_hist": comp_tau12_hist,
            "rne_bias_err": rne_bias_err_arr,
            "rne_full_err": rne_full_err_arr,
            "rne_inc_bias_err": rne_inc_bias_err_arr,
            "rne_bias_norm": rne_bias_norm_arr,
        }
    return out


def _worker_trajectory(cfg: Dict[str, Any]) -> Dict[str, Any]:
    return run_diagnostic_trajectory(cfg)


# =============================================================================
# Standing-Hold Sweep Worker (Axis 2a)
# =============================================================================

def _run_standing_trial(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Run 250-step standing benchmark matching run_eta_scaling_sweep + multi-step diagnostics."""
    label = str(cfg["label"])
    step_rule = str(cfg["step_rule"])
    eta = float(cfg["eta"])
    use_lag = bool(cfg["use_lag"])
    grad_src = str(cfg["gradient_source"])
    k_type = str(cfg["k_metric_type"])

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
    learner = DiagnosticSlowJacobianLearner(
        comp,
        12,
        6,
        step_rule="mode1_chain",
        buffer_policy="stratified",
        buffer_size=32,
        num_regimes=4,
        eta=eta,
        damping_lambda=0.08,
        use_kdc_metric=True,
        k_metric_type="dc",
        gradient_source="replay_relinearized",
        use_lag_compensation=use_lag,
        seed=101,
    )

    x = plant.reset()
    G0_ref = None
    tau_relax_inv = None
    comp_tau_hist: List[np.ndarray] = []
    theta_hist: List[np.ndarray] = []
    posture_errors: List[float] = []
    res_norms: List[float] = []

    for k in range(250):
        if k == 20:
            plant.set_deployment_mismatch(True)
        adapt_en = k >= 50
        if adapt_en:
            learner.step_rule = step_rule
            learner.eta = eta
            learner.use_lag_compensation = use_lag
            learner.k_metric_type = k_type
            learner.gradient_source = grad_src

        xref = plant.get_reference(k)
        g_val = learner.predict_compensator(x) if adapt_en else np.zeros(6, dtype=float)
        u = plant.compute_base_control(x, xref) - g_val
        x_next = plant.step(x, u)
        e = plant.compute_residual_error(x, x_next, u, xref)
        jacs = plant.get_nominal_jacobians(x, u)
        reg = plant.get_regime_label(x)

        if k == 50:
            learner.step_adaptation(x, u, e, reg, k, jacs, adapt_enabled=False)
            _, _, _, G0_ref = learner.compute_buffer_operators()
            learner.step_adaptation(x, u, e, reg, k, jacs, adapt_enabled=True)
        elif k == 51 and G0_ref is not None:
            learner.step_adaptation(x, u, e, reg, k, jacs, adapt_enabled=False)
            _, _, _, G1_ref = learner.compute_buffer_operators()
            g0_sq = max(float(np.dot(G0_ref, G0_ref)), 1e-12)
            tau_relax_inv = max(float(np.dot(G0_ref - G1_ref, G0_ref) / (g0_sq * plant.dt)), 1e-6)
            learner.step_adaptation(x, u, e, reg, k, jacs, adapt_enabled=True)
        else:
            learner.step_adaptation(x, u, e, reg, k, jacs, adapt_enabled=adapt_en)

        if adapt_en:
            comp_tau_hist.append(plant.last_comp_tau12.copy())
            theta_hist.append(learner.theta.copy())
            posture_errors.append(float(np.linalg.norm(x[:6] - xref[:6])))
            res_norms.append(float(np.linalg.norm(e)))
        x = x_next

    comp_arr = np.array(comp_tau_hist, dtype=float)
    d2_tau = 0.25 * np.diff(comp_arr[10:], n=2, axis=0)
    comp_chattering_nm = float(np.mean(np.sqrt(np.mean(d2_tau ** 2, axis=1))))

    th_arr = np.array(theta_hist, dtype=float)
    d2_th = 0.25 * np.diff(th_arr[10:], n=2, axis=0)
    theta_osc_amp = float(np.mean(np.linalg.norm(d2_th, axis=1)))

    res_arr = np.array(res_norms, dtype=float)
    e_ss = float(np.mean(res_arr[-30:]))
    res_dist = np.abs(res_arr - e_ss)
    idx_e = np.where(res_dist <= max(res_dist[0] / np.e, 1e-9))[0]
    e_settle_s = float(idx_e[0] * 0.01) if len(idx_e) > 0 else 2.00

    tau_relax_1step_s = float(1.0 / tau_relax_inv) if tau_relax_inv and tau_relax_inv > 0 else float("inf")
    return {
        "label": label,
        "step_rule": step_rule,
        "eta": eta,
        "use_lag": use_lag,
        "gradient_source": grad_src,
        "k_metric_type": k_type,
        "tau_relax_1step_s": tau_relax_1step_s,
        "e_settle_1e_s": e_settle_s,
        "e_final_norm": float(np.mean(res_arr[-20:])),
        "posture_rmse_rad": float(np.sqrt(np.mean(np.array(posture_errors) ** 2))),
        "comp_chattering_nm": comp_chattering_nm,
        "theta_osc_amp": theta_osc_amp,
    }


# =============================================================================
# Experiment 1.1: Why crb0_eta084 Beats Mode 1 on tau_relax
# =============================================================================

def run_experiment_1_1() -> Dict[str, Any]:
    print("\n" + "=" * 80)
    print("EXPERIMENT 1.1: Investigating tau_relax (1.58 s vs 3.38 s) on Nominal 26 s")
    print("=" * 80)

    specs = [
        {"variant_key": "mode1_lagT", "step_rule": "mode1_chain", "eta": 1.68, "use_lag_compensation": True, "p3_adapt": True},
        {"variant_key": "mode1_lagF", "step_rule": "mode1_chain", "eta": 1.68, "use_lag_compensation": False, "p3_adapt": True},
        {"variant_key": "mode1_lagF_exact", "step_rule": "mode1_chain", "eta": 1.68, "use_lag_compensation": False, "use_exact_eig": True, "p3_adapt": True},
        {"variant_key": "crb0_eta084_legacy", "step_rule": "mode1_chain", "eta": 0.84, "use_lag_compensation": True, "legacy_crb0_mode1_eig": True, "p3_adapt": True},
        {"variant_key": "crb0_eta084", "step_rule": "ggn_H", "eta": 0.84, "use_lag_compensation": False, "p3_adapt": True},
        {"variant_key": "crb0_eta084_exact", "step_rule": "ggn_H", "eta": 0.84, "use_lag_compensation": False, "use_exact_eig": True, "p3_adapt": True},
        {"variant_key": "crb0_eta168_legacy", "step_rule": "mode1_chain", "eta": 1.68, "use_lag_compensation": True, "legacy_crb0_mode1_eig": True, "p3_adapt": True},
        {"variant_key": "crb0_eta168", "step_rule": "ggn_H", "eta": 1.68, "use_lag_compensation": False, "p3_adapt": True},
        {"variant_key": "fixed_nominal", "step_rule": "ggn_H", "eta": 1.68, "use_lag_compensation": False, "p3_adapt": False},
    ]
    cfgs = []
    for sp in specs:
        c = dict(sp)
        c.update({"compute_rne": True, "return_theta": True, "return_arrays": True})
        cfgs.append(c)

    with ProcessPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as ex:
        res_list = list(ex.map(_worker_trajectory, cfgs))
    by_key = {r["variant_key"]: r for r in res_list}

    # Regression assertions against verified baseline
    m1t = by_key["mode1_lagT"]
    c084_leg = by_key["crb0_eta084_legacy"]
    c168_leg = by_key["crb0_eta168_legacy"]
    assert abs(m1t["phase3_rmse"] - 0.18765) < 1e-4, f"mode1_lagT RMSE mismatch: {m1t['phase3_rmse']}"
    assert abs(m1t["comp_chattering"] - 0.14565) < 1e-4, f"mode1_lagT Chatt mismatch: {m1t['comp_chattering']}"
    assert abs(m1t["tau_relax_self_s"] - 3.38) < 1e-3, f"mode1_lagT tau_relax mismatch: {m1t['tau_relax_self_s']}"
    assert abs(c084_leg["tau_relax_self_s"] - 1.58) < 1e-3, f"crb0_eta084_legacy tau_relax mismatch: {c084_leg['tau_relax_self_s']}"
    assert abs(c168_leg["tau_relax_self_s"] - 4.57) < 1e-3, f"crb0_eta168_legacy tau_relax mismatch: {c168_leg['tau_relax_self_s']}"
    print("  [PASS] Exact regression checks against reviewer_verification_summary.json matched!")

    # Shared asymptotic target theta_* at t = 26 s
    th_shared = np.mean(
        [by_key[k]["th_ss_end"] for k in ("mode1_lagT", "mode1_lagF", "crb0_eta084_legacy", "crb0_eta084")],
        axis=0,
    )
    th_end_m1f = by_key["mode1_lagF"]["th_ss_end"]
    th_end_084 = by_key["crb0_eta084"]["th_ss_end"]

    def _tau_to_target(th_traj_p3a: np.ndarray, target: np.ndarray) -> float:
        d = np.linalg.norm(th_traj_p3a - target, axis=1)
        idx = np.where(d <= d[0] / np.e)[0]
        return float(idx[0] * 0.01) if len(idx) > 0 else 5.50

    def _rolling_rmse(err: np.ndarray, k_start: int, k_end: int, win: int = 50) -> np.ndarray:
        return np.array([
            float(np.sqrt(np.mean(err[max(k_start, k - win + 1) : k + 1] ** 2)))
            for k in range(k_start, k_end)
        ])

    def _sustained_settle(roll: np.ndarray, thresh: float) -> float:
        for i in range(len(roll)):
            if np.all(roll[i:] <= thresh):
                return float(i * 0.01)
        return float("nan")

    all_keys = [sp["variant_key"] for sp in specs]
    summary_rows: Dict[str, Any] = {}
    for key in all_keys:
        r = by_key[key]
        arr = r["arrays"]
        th_hist = r["theta_hist"]
        th_700 = th_hist[700]
        th_p3a = th_hist[700:1250]
        th_ss_1250 = r["th_ss_p3a"]
        th_ss_2600 = r["th_ss_end"]
        err = arr["track_err"]
        roll_p3a = _rolling_rmse(err, 700, 1250, win=50)

        # Rolling 0.5 s mj_rne incremental bias error decay
        rne_inc = arr["rne_inc_bias_err"]
        roll_rne = np.array([
            float(np.mean(rne_inc[max(700, k - 49) : k + 1]))
            for k in range(700, 1250)
        ])

        w_dict = {
            "rmse_7_8": float(np.sqrt(np.mean(err[700:800] ** 2))),
            "rmse_7_9": float(np.sqrt(np.mean(err[700:900] ** 2))),
            "rmse_7_105": float(np.sqrt(np.mean(err[700:1050] ** 2))),
            "rmse_7_12": float(np.sqrt(np.mean(err[700:1200] ** 2))),
            "rmse_7_125": float(np.sqrt(np.mean(err[700:1250] ** 2))),
            "rmse_hold": float(np.sqrt(np.mean(err[1250:1601] ** 2))),
            "rmse_post_hold": float(np.sqrt(np.mean(err[1600:1951] ** 2))),
            "rmse_7_26": float(np.sqrt(np.mean(err[700:2600] ** 2))),
            "e_norm_7_9": float(np.mean(arr["norm_e"][700:900])),
            "e_norm_7_125": float(np.mean(arr["norm_e"][700:1250])),
            "e_norm_7_26": float(np.mean(arr["norm_e"][700:2600])),
            "rne_bias_err_7_8": float(np.mean(arr["rne_bias_err"][700:800])),
            "rne_bias_err_7_9": float(np.mean(arr["rne_bias_err"][700:900])),
            "rne_bias_err_7_105": float(np.mean(arr["rne_bias_err"][700:1050])),
            "rne_bias_err_7_125": float(np.mean(arr["rne_bias_err"][700:1250])),
            "rne_bias_err_hold": float(np.mean(arr["rne_bias_err"][1250:1601])),
            "rne_bias_err_7_26": float(np.mean(arr["rne_bias_err"][700:2600])),
            "rne_inc_bias_err_7_9": float(np.mean(rne_inc[700:900])),
            "rne_inc_bias_err_7_125": float(np.mean(rne_inc[700:1250])),
            "rne_inc_bias_err_hold": float(np.mean(rne_inc[1250:1601])),
            "rne_inc_bias_err_7_26": float(np.mean(rne_inc[700:2600])),
            "rne_full_err_7_125": float(np.mean(arr["rne_full_err"][700:1250])),
            "rne_full_err_7_26": float(np.mean(arr["rne_full_err"][700:2600])),
            "roll_rne_inc_start": float(roll_rne[0]),
            "roll_rne_inc_end": float(roll_rne[-1]),
            "t_settle_rmse_020": _sustained_settle(roll_p3a, 0.20),
            "t_settle_rmse_018": _sustained_settle(roll_p3a, 0.18),
            "tau_relax_self_s": r["tau_relax_self_s"],
            "tau_relax_shared_26s": _tau_to_target(th_p3a, th_shared),
            "tau_relax_to_m1f_26s": _tau_to_target(th_p3a, th_end_m1f),
            "tau_relax_to_084_26s": _tau_to_target(th_p3a, th_end_084),
            "dist_th_ss1250_from_700": float(np.linalg.norm(th_ss_1250 - th_700)),
            "dist_th_ss2600_from_700": float(np.linalg.norm(th_ss_2600 - th_700)),
            "drift_1250_to_2600": float(np.linalg.norm(th_ss_2600 - th_ss_1250)),
            "dist_th_end_to_shared": float(np.linalg.norm(th_ss_2600 - th_shared)),
            "chattering_p3": r["comp_chattering"],
            "chattering_hold": r["hold_chattering"],
            "min_hold_rank": r["min_hold_rank"],
            "delta_mean_7_85": float(np.mean(arr["delta"][700:850])),
            "delta_mean_85_105": float(np.mean(arr["delta"][850:1050])),
            "delta_mean_105_125": float(np.mean(arr["delta"][1050:1250])),
            "delta_mean_7_125": float(np.mean(arr["delta"][700:1250])),
            "delta_min_7_125": float(np.min(arr["delta"][700:1250])),
            "delta_max_7_125": float(np.max(arr["delta"][700:1250])),
            "lam_H_mean_7_125": float(np.mean(arr["lam_H"][700:1250])),
            "lam_CRB_mean_7_125": float(np.mean(arr["lam_CRB"][700:1250])),
            "lam_J_mean_7_125": float(np.mean(arr["lam_J"][700:1250])),
            "crb_to_H_spec_ratio_7_125": float(np.mean(arr["crb_ratio"][700:1250])),
            "crb_vs_H_rel_diff_7_125": float(np.mean(arr["crb_vs_H"][700:1250])),
            "norm_S_mean_7_125": float(np.mean(arr["norm_S"][700:1250])),
            "theta_norm_end_p3a": float(arr["th_norm"][1249]),
            "theta1_norm_end_p3a": float(arr["th1_norm"][1249]),
            "theta1_drift_p3a": float(np.linalg.norm(th_hist[1249, 60:] - th_700[60:])),
            "sv0_mean_hold": float(np.mean(arr["sv0"][1250:1601])),
            "sv17_mean_hold": float(np.mean(arr["sv17"][1250:1601])),
            "sv23_mean_hold": float(np.mean(arr["sv23"][1250:1601])),
        }
        if key == "mode1_lagT":
            fir_ratio_p3a = arr["fir_norm"][700:1250] / np.maximum(arr["gbuf_norm"][700:1250], 1e-12)
            fir_ratio_hold = arr["fir_norm"][1250:1601] / np.maximum(arr["gbuf_norm"][1250:1601], 1e-12)
            w_dict["fir_over_gbuf_mean_p3a"] = float(np.mean(fir_ratio_p3a))
            w_dict["fir_over_gbuf_max_p3a"] = float(np.max(fir_ratio_p3a))
            w_dict["fir_cos_mean_p3a"] = float(np.mean(arr["fir_cos"][700:1250]))
            w_dict["fir_opposes_frac_p3a"] = float(np.mean(arr["fir_dot"][700:1250] < 0.0))
            w_dict["fir_over_gbuf_mean_hold"] = float(np.mean(fir_ratio_hold))
            w_dict["fir_cos_mean_hold"] = float(np.mean(arr["fir_cos"][1250:1601]))
            w_dict["fir_opposes_frac_hold"] = float(np.mean(arr["fir_dot"][1250:1601] < 0.0))
        summary_rows[key] = w_dict

    # Pointwise step-size comparisons vs crb0_eta084
    d_084 = by_key["crb0_eta084"]["arrays"]["delta"][700:1250]
    d_m1t = by_key["mode1_lagT"]["arrays"]["delta"][700:1250]
    d_m1f = by_key["mode1_lagF"]["arrays"]["delta"][700:1250]
    ratio_m1t_084 = d_m1t / np.maximum(d_084, 1e-12)
    ratio_m1f_084 = d_m1f / np.maximum(d_084, 1e-12)
    pairwise_th_dist = {
        "m1T_vs_m1F_p3a": float(np.linalg.norm(by_key["mode1_lagT"]["th_ss_p3a"] - by_key["mode1_lagF"]["th_ss_p3a"])),
        "m1T_vs_084_p3a": float(np.linalg.norm(by_key["mode1_lagT"]["th_ss_p3a"] - by_key["crb0_eta084"]["th_ss_p3a"])),
        "m1F_vs_084_p3a": float(np.linalg.norm(by_key["mode1_lagF"]["th_ss_p3a"] - by_key["crb0_eta084"]["th_ss_p3a"])),
        "m1T_vs_m1F_26s": float(np.linalg.norm(by_key["mode1_lagT"]["th_ss_end"] - by_key["mode1_lagF"]["th_ss_end"])),
        "m1F_vs_084_26s": float(np.linalg.norm(by_key["mode1_lagF"]["th_ss_end"] - by_key["crb0_eta084"]["th_ss_end"])),
        "m1T_vs_084_26s": float(np.linalg.norm(by_key["mode1_lagT"]["th_ss_end"] - by_key["crb0_eta084"]["th_ss_end"])),
    }

    print("\n| Variant | RMSE[7,9] | RMSE[7,12.5] | RMSE[7,26] | RNE_inc[7,12.5] | RNE_inc[7,26] | tau_self | tau_shared | ||th_ss12.5-th7|| | ||th_ss26-th_ss12.5|| | Chatt[7,26] | HoldChatt |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for key in all_keys:
        s = summary_rows[key]
        print(
            f"| {key} | {s['rmse_7_9']:.4f} | {s['rmse_7_125']:.4f} | {s['rmse_7_26']:.4f} | "
            f"{s['rne_inc_bias_err_7_125']:.3f} | {s['rne_inc_bias_err_7_26']:.3f} | "
            f"{s['tau_relax_self_s']:.2f} s | {s['tau_relax_shared_26s']:.2f} s | "
            f"{s['dist_th_ss1250_from_700']:.3f} | {s['drift_1250_to_2600']:.3f} | "
            f"{s['chattering_p3']:.3f} | {s['chattering_hold']:.3f} |"
        )

    s_m1t = summary_rows["mode1_lagT"]
    print(
        f"\n  H2 (Double-counting / over-braking in Mode 1): lam_H={s_m1t['lam_H_mean_7_125']:.2f}, "
        f"lam_CRB={s_m1t['lam_CRB_mean_7_125']:.2f}, CRB/H_spec={s_m1t['crb_to_H_spec_ratio_7_125']:.3f}, "
        f"||CRB_sym - H_unreg||/||H_unreg||={s_m1t['crb_vs_H_rel_diff_7_125']:.3f}"
    )
    print(
        f"  delta(mode1_lagT)/delta(084): mean={np.mean(ratio_m1t_084):.3f}, min={np.min(ratio_m1t_084):.3f}, "
        f"frac<1.0={np.mean(ratio_m1t_084 < 1.0):.3f}; "
        f"delta(mode1_lagF)/delta(084): mean={np.mean(ratio_m1f_084):.3f}, frac<1.0={np.mean(ratio_m1f_084 < 1.0):.3f}"
    )
    print(
        f"  H3 (FIR lag in mode1_lagT): p3a ||FIR||/||G_buf|| mean={s_m1t['fir_over_gbuf_mean_p3a']:.3f} "
        f"(max {s_m1t['fir_over_gbuf_max_p3a']:.3f}), cos(G_buf,FIR)={s_m1t['fir_cos_mean_p3a']:.3f}, "
        f"opposes_frac={s_m1t['fir_opposes_frac_p3a']:.3f}; hold cos={s_m1t['fir_cos_mean_hold']:.3f}"
    )

    return {
        "variants": summary_rows,
        "step_size_comparison_vs_084": {
            "mode1_lagT_over_084_mean": float(np.mean(ratio_m1t_084)),
            "mode1_lagT_over_084_min": float(np.min(ratio_m1t_084)),
            "mode1_lagT_over_084_max": float(np.max(ratio_m1t_084)),
            "mode1_lagT_lt_084_frac": float(np.mean(ratio_m1t_084 < 1.0)),
            "mode1_lagF_over_084_mean": float(np.mean(ratio_m1f_084)),
            "mode1_lagF_lt_084_frac": float(np.mean(ratio_m1f_084 < 1.0)),
        },
        "pairwise_theta_distances": pairwise_th_dist,
    }


# =============================================================================
# Experiment 1.2: Forensic Autopsy of DR Seeds 404 & 303 + Pre-Phase-3 Probe
# =============================================================================

def run_experiment_1_2() -> Dict[str, Any]:
    print("\n" + "=" * 80)
    print("EXPERIMENT 1.2: DR 6-Variant x 10-Seed Comparison & Seeds 404/303 Autopsy")
    print("=" * 80)

    variants = [
        ("mode1_lagT", "mode1_chain", 1.68, True, False, False),
        ("mode1_lagF", "mode1_chain", 1.68, False, False, False),
        ("crb0_eta168", "ggn_H", 1.68, False, False, False),
        ("crb0_eta084", "ggn_H", 0.84, False, False, False),
        ("crb0_eta084_legacy", "mode1_chain", 0.84, True, True, False),
        ("crb0_eta084_exact", "ggn_H", 0.84, False, False, True),
        ("mode2_lagF", "mode2_secant", 1.68, False, False, False),
        ("mode3_lagF", "mode3_frob", 1.68, False, False, False),
    ]

    jobs: List[Dict[str, Any]] = []
    for vkey, srule, eta, ulag, leg_crb0, ex_eig in variants:
        for cfg in DR_CONFIGS:
            zr = None
            if cfg["seed"] == 404:
                zr = (700, 900)
            elif cfg["seed"] == 303:
                zr = (2200, 2450)
            jobs.append({
                "variant_key": vkey,
                "step_rule": srule,
                "eta": eta,
                "use_lag_compensation": ulag,
                "legacy_crb0_mode1_eig": leg_crb0,
                "use_exact_eig": ex_eig,
                "seed": cfg["seed"],
                "terrain": cfg["terrain"],
                "payload": cfg["payload"],
                "compute_alloc_sat": True,
                "zoom_range": zr,
            })

    # Pre-Phase-3 falls probe on seeds 101, 505, 909 (stop at k=700)
    p12_probe_specs = [
        ("lagF_from_k0", True, False),
        ("no_adapt_p12", False, False),
        ("zero_noise", True, True),
    ]
    p12_jobs: List[Dict[str, Any]] = []
    for pname, adapt_p12, zero_noise in p12_probe_specs:
        for cfg in DR_CONFIGS:
            if cfg["seed"] in (101, 505, 909):
                p12_jobs.append({
                    "variant_key": pname,
                    "step_rule": "mode1_chain",
                    "eta": 1.68,
                    "use_lag_compensation": False if pname == "lagF_from_k0" else True,
                    "p12_lag": False if pname == "lagF_from_k0" else True,
                    "p12_adapt": adapt_p12,
                    "process_noise_std": 0.0 if zero_noise else 0.0018,
                    "seed": cfg["seed"],
                    "terrain": cfg["terrain"],
                    "payload": cfg["payload"],
                    "total_steps": 700,
                    "compute_alloc_sat": True,
                })

    n_workers = min(8, os.cpu_count() or 4)
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        dr_raw = list(ex.map(_worker_trajectory, jobs))
        p12_raw = list(ex.map(_worker_trajectory, p12_jobs))

    # Regression check on mode1_lagT fall times
    m1t_falls = {r["seed"]: r["fell_at_s"] for r in dr_raw if r["variant_key"] == "mode1_lagT"}
    expected_falls = {101: 3.13, 303: 23.91, 404: 8.63, 505: 4.75, 909: 2.52}
    for sd, exp_t in expected_falls.items():
        assert abs(m1t_falls[sd] - exp_t) < 1e-6, f"DR seed {sd} fall mismatch: {m1t_falls[sd]} vs {exp_t}"
    print("  [PASS] Exact DR fall times reproduced for seeds 101, 303, 404, 505, 909!")

    pre_p3_seeds = {101, 505, 909}
    agg_summary: Dict[str, Any] = {}
    zoom_404: Dict[str, Any] = {}
    zoom_303: Dict[str, Any] = {}
    per_seed_table: Dict[str, Any] = {}

    for vkey, _, _, _, _, _ in variants:
        rows = [r for r in dr_raw if r["variant_key"] == vkey]
        p3_only = [r for r in rows if r["seed"] not in pre_p3_seeds]
        surv = [r for r in rows if not r["fell"]]

        def _agg(sub: List[Dict[str, Any]]) -> Dict[str, Any]:
            if not sub:
                return {"n": 0}
            return {
                "n": len(sub),
                "falls": int(sum(1 for x in sub if x["fell"])),
                "fell_seeds": [{"seed": x["seed"], "terrain": x["terrain"], "payload": x["payload"], "fell_at_s": x["fell_at_s"], "trigger": x["fall_trigger"]} for x in sub if x["fell"]],
                "rmse_mean": float(np.mean([x["phase3_rmse"] for x in sub])),
                "rmse_std": float(np.std([x["phase3_rmse"] for x in sub])),
                "chatt_mean": float(np.mean([x["comp_chattering"] for x in sub])),
                "chatt_std": float(np.std([x["comp_chattering"] for x in sub])),
                "rate_mean": float(np.mean([x["mean_torque_rate"] for x in sub])),
                "sat_frac_mean": float(np.mean([x["sat_motor_frac_mean_win"] for x in sub])),
                "alloc_res_mean": float(np.mean([x["alloc_clip_res_mean_win"] for x in sub])),
            }

        agg_summary[vkey] = {
            "all_10": _agg(rows),
            "phase3_reachable_7": _agg(p3_only),
            "survived_only": _agg(surv),
        }
        per_seed_table[vkey] = {
            str(r["seed"]): {
                "terrain": r["terrain"],
                "payload": r["payload"],
                "fell": r["fell"],
                "fell_at_s": r["fell_at_s"],
                "fall_trigger": r["fall_trigger"],
                "phase3_rmse": r["phase3_rmse"],
                "comp_chattering": r["comp_chattering"],
                "mean_torque_rate": r["mean_torque_rate"],
                "min_hold_rank": r["min_hold_rank"],
                "sat_motor_frac_mean": r["sat_motor_frac_mean_win"],
                "alloc_clip_res_mean": r["alloc_clip_res_mean_win"],
            }
            for r in rows
        }
        for r in rows:
            if r["seed"] == 404:
                zoom_404[vkey] = _summarize_zoom(r.get("zoom_steps", []), r["fell_at_s"], 8.63)
            elif r["seed"] == 303:
                zoom_303[vkey] = _summarize_zoom(r.get("zoom_steps", []), r["fell_at_s"], 23.91)

    print("\n| Variant | All-10 Falls | All-10 RMSE | All-10 Chatt | P3-Reach-7 Falls | P3-Reach-7 RMSE | P3-Reach-7 Chatt | Seed 404 | Seed 303 |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for vkey, _, _, _, _, _ in variants:
        a10 = agg_summary[vkey]["all_10"]
        p7 = agg_summary[vkey]["phase3_reachable_7"]
        s404 = per_seed_table[vkey]["404"]
        s303 = per_seed_table[vkey]["303"]
        f404 = f"FELL@{s404['fell_at_s']:.2f}s" if s404["fell"] else f"OK({s404['phase3_rmse']:.3f})"
        f303 = f"FELL@{s303['fell_at_s']:.2f}s" if s303["fell"] else f"OK({s303['phase3_rmse']:.3f})"
        print(
            f"| {vkey} | {a10['falls']}/10 | {a10['rmse_mean']:.3f} | {a10['chatt_mean']:.3f} | "
            f"{p7['falls']}/7 | {p7['rmse_mean']:.3f} | {p7['chatt_mean']:.3f} | {f404} | {f303} |"
        )

    p12_summary = [
        {
            "probe": r["variant_key"],
            "seed": r["seed"],
            "terrain": r["terrain"],
            "payload": r["payload"],
            "fell": r["fell"],
            "fell_at_s": r["fell_at_s"],
            "fall_trigger": r["fall_trigger"],
        }
        for r in p12_raw
    ]
    print("\nPre-Phase-3 Falls Probe (k < 700, seeds 101, 505, 909):")
    for row in p12_summary:
        print(f"  {row['probe']:14s} seed={row['seed']} ({row['terrain']:9s}, {row['payload']:.1f} kg): fell={row['fell']} @ {row['fell_at_s']:.2f}s ({row['fall_trigger']})")

    return {
        "aggregates": agg_summary,
        "per_seed": per_seed_table,
        "zoom_seed_404": zoom_404,
        "zoom_seed_303": zoom_303,
        "pre_phase3_probe": p12_summary,
    }


def _summarize_zoom(steps: List[Dict[str, Any]], fell_at_s: float, ref_fall_s: float) -> Dict[str, Any]:
    """Extract compact checkpoint timeline + extrema from a forensic zoom trace."""
    if not steps:
        return {}
    ref_k = int(round(ref_fall_s / 0.01))
    checkpoints = []
    for st in steps:
        k = st["k"]
        is_coarse = (k % 20 == 0)
        is_fine_prefall = (ref_k - 50 <= k <= ref_k + 5) and (k % 5 == 0)
        is_last = (k == steps[-1]["k"])
        if is_coarse or is_fine_prefall or is_last:
            checkpoints.append(st)
    return {
        "fell_at_s": fell_at_s,
        "max_norm_S": float(max(s["norm_S"] for s in steps)),
        "max_lam_J": float(max(s["lam_max_J"] for s in steps)),
        "max_crb_fro": float(max(s["crb_fro_norm"] for s in steps)),
        "max_fir_norm": float(max(s["fir_term_norm"] for s in steps)),
        "max_alloc_clip_res": float(max(s["alloc_clip_res"] for s in steps)),
        "max_substep_clip_res": float(max(s["substep_clip_res"] for s in steps)),
        "max_sat_frac": float(max(s["sat_motor_frac"] for s in steps)),
        "min_z": float(min(s["z"] for s in steps)),
        "max_abs_pitch": float(max(abs(s["pitch"]) for s in steps)),
        "max_abs_roll": float(max(abs(s["roll"]) for s in steps)),
        "checkpoints": checkpoints,
    }


# =============================================================================
# Experiment 1.3: Genuine Physical CRB_k Dynamics (lag=False, use_kdc_metric=True)
# =============================================================================

def _compact_trotting_row(r: Dict[str, Any], th_shared_26: Optional[np.ndarray] = None) -> Dict[str, Any]:
    row = {
        k: r[k]
        for k in (
            "variant_key", "seed", "terrain", "payload", "step_rule", "eta",
            "use_lag", "use_kdc", "k_metric_type", "gradient_source",
            "fell", "fell_at_s", "fall_trigger", "diverged",
            "phase3_rmse", "phase3a_rmse", "hold_rmse", "post_hold_peak",
            "comp_chattering", "hold_chattering", "mean_torque_rate", "min_hold_rank",
            "tau_relax_self_s", "mean_delta_p3", "mean_delta_p3a", "mean_delta_ratio_p3",
            "mean_lam_H_p3", "mean_lam_J_p3", "mean_crb_vs_H_rel_diff_p3",
            "mean_crb_to_H_spec_ratio_p3", "mean_norm_S_p3", "mean_norm_e_p3",
            "rne_bias_err_p3", "rne_inc_bias_err_p3",
            "gamma_raw_mean_p3", "gamma_raw_pos_frac_p3", "gamma_pos_mean_p3",
            "gamma_ema_mean_p3", "dlam_kin_mean_p3", "omega_k_mean_p3", "secant_exceeds_clamp_frac_p3",
        )
    }
    if th_shared_26 is not None and "theta_hist" in r:
        th_p3a = r["theta_hist"][700:1250]
        d = np.linalg.norm(th_p3a - th_shared_26, axis=1)
        idx = np.where(d <= d[0] / np.e)[0]
        row["tau_relax_shared_s"] = float(idx[0] * 0.01) if len(idx) > 0 else 5.50
    return row


def run_experiment_1_3() -> Dict[str, Any]:
    print("\n" + "=" * 80)
    print("EXPERIMENT 1.3: Genuine Physical CRB_k (lag=False, use_kdc_metric=True)")
    print("=" * 80)

    # --- Axis 2a: Standing-Hold eta Sweep ---
    stand_jobs: List[Dict[str, Any]] = []
    stand_etas = [0.25, 0.50, 0.84, 1.20, 1.68, 1.90, 2.05, 2.20, 2.50, 3.00, 3.50, 4.00]
    stand_configs = [
        ("mode1_lagT_relin", "mode1_chain", True, "replay_relinearized", "dc"),
        ("mode1_lagF_relin", "mode1_chain", False, "replay_relinearized", "dc"),
        ("ggn_H_lagF_relin", "ggn_H", False, "replay_relinearized", "dc"),
        ("mode2_lagF_relin", "mode2_secant", False, "replay_relinearized", "dc"),
        ("mode3_lagF_relin", "mode3_frob", False, "replay_relinearized", "dc"),
        ("mode1_lagF_live", "mode1_chain", False, "live", "dc"),
        ("ggn_H_lagF_live", "ggn_H", False, "live", "dc"),
        ("mode2_lagF_live", "mode2_secant", False, "live", "dc"),
        ("mode1_1step_live", "mode1_chain", False, "live", "1step"),
        ("ggn_H_1step_live", "ggn_H", False, "live", "1step"),
    ]
    for lbl, srule, ulag, gsrc, ktype in stand_configs:
        for eta in stand_etas:
            stand_jobs.append({
                "label": lbl, "step_rule": srule, "eta": eta,
                "use_lag": ulag, "gradient_source": gsrc, "k_metric_type": ktype,
            })

    # --- Build deduplicated 26 s trotting jobs for Axes 1, 2b, and 3 ---
    job_map: Dict[Tuple[Any, ...], Dict[str, Any]] = {}

    def _add_job(tag: str, cfg: Dict[str, Any]) -> Tuple[Any, ...]:
        sig = (
            cfg.get("seed", 42),
            cfg.get("terrain", "compliant"),
            float(cfg.get("payload", 3.8)),
            tuple(cfg.get("compliant_solref", (0.022, 0.72))),
            float(cfg.get("compliant_friction", 0.50)),
            bool(cfg.get("rapid_switch", False)),
            cfg["step_rule"],
            float(cfg["eta"]),
            cfg.get("k_metric_type", "dc"),
            cfg.get("gradient_source", "replay_relinearized"),
            float(cfg.get("kinematic_lower_bound_gain", 1.75)),
            float(cfg.get("kinematic_clamp_factor", 0.65)),
        )
        if sig not in job_map:
            c = dict(cfg)
            c.setdefault("use_lag_compensation", False)
            c.setdefault("use_kdc_metric", True)
            c.setdefault("buffer_policy", "stratified")
            c["compute_rne"] = True
            c["return_theta"] = True
            c["variant_key"] = tag
            job_map[sig] = c
        return sig

    # Axis 1: gradient_source sweep (nominal seed=42, eta=1.68, lag=False)
    axis1_sigs: List[Tuple[str, Tuple[Any, ...]]] = []
    for gsrc in ("replay_relinearized", "replay_raw", "live", "mini_window_4", "mini_window_8"):
        for srule in ("ggn_H", "mode1_chain", "mode2_secant", "mode3_frob"):
            sig = _add_job(f"ax1_{srule}_{gsrc}", {"step_rule": srule, "eta": 1.68, "gradient_source": gsrc})
            axis1_sigs.append((f"{srule}|{gsrc}", sig))
    for gsrc in ("replay_relinearized", "replay_raw", "live", "mini_window_4"):
        sig = _add_job(
            f"ax1_mode2pure_{gsrc}",
            {
                "step_rule": "mode2_secant",
                "eta": 1.68,
                "gradient_source": gsrc,
                "kinematic_lower_bound_gain": 0.0,
                "kinematic_clamp_factor": 0.0,
            },
        )
        axis1_sigs.append((f"mode2_pure_secant|{gsrc}", sig))

    # Axis 2b: Trotting eta sweep (nominal seed=42, lag=False)
    axis2b_sigs: List[Tuple[str, Tuple[Any, ...]]] = []
    trot_etas_relin = [0.50, 0.84, 1.20, 1.68, 1.90, 2.05, 2.20, 2.50, 3.00]
    for srule in ("ggn_H", "mode1_chain", "mode2_secant", "mode3_frob"):
        for eta in trot_etas_relin:
            sig = _add_job(f"ax2b_relin_{srule}_{eta}", {"step_rule": srule, "eta": eta, "gradient_source": "replay_relinearized", "k_metric_type": "dc"})
            axis2b_sigs.append((f"relin_dc|{srule}|{eta:.2f}", sig))

    trot_etas_live = [0.50, 0.84, 1.20, 1.68, 2.05, 2.50, 3.00]
    for ktype in ("dc", "1step"):
        for srule in ("ggn_H", "mode1_chain"):
            for eta in trot_etas_live:
                sig = _add_job(f"ax2b_live_{ktype}_{srule}_{eta}", {"step_rule": srule, "eta": eta, "gradient_source": "live", "k_metric_type": ktype})
                axis2b_sigs.append((f"live_{ktype}|{srule}|{eta:.2f}", sig))

    # Axis 3: Strong Closed-Loop Coupling Regimes (lag=False)
    regimes = [
        ("high_payload_6kg", {"seed": 42, "terrain": "compliant", "payload": 6.0}),
        ("soft_terrain", {"seed": 42, "terrain": "compliant", "payload": 4.5, "compliant_solref": (0.040, 0.50), "compliant_friction": 0.40}),
        ("slippery_heavy", {"seed": 606, "terrain": "slippery", "payload": 4.5}),
        ("rapid_switch_1s", {"seed": 42, "terrain": "compliant", "payload": 4.5, "rapid_switch": True}),
    ]
    ax3_variants = [
        ("relin_dc_ggn168", "ggn_H", 1.68, "replay_relinearized", "dc"),
        ("relin_dc_ggn084", "ggn_H", 0.84, "replay_relinearized", "dc"),
        ("relin_dc_mode1", "mode1_chain", 1.68, "replay_relinearized", "dc"),
        ("relin_dc_mode2", "mode2_secant", 1.68, "replay_relinearized", "dc"),
        ("relin_dc_mode3", "mode3_frob", 1.68, "replay_relinearized", "dc"),
        ("live_dc_ggn168", "ggn_H", 1.68, "live", "dc"),
        ("live_dc_mode1", "mode1_chain", 1.68, "live", "dc"),
        ("live_1step_ggn168", "ggn_H", 1.68, "live", "1step"),
        ("live_1step_mode1", "mode1_chain", 1.68, "live", "1step"),
    ]
    axis3_sigs: List[Tuple[str, str, Tuple[Any, ...]]] = []
    for rname, rparams in regimes:
        for vname, srule, eta, gsrc, ktype in ax3_variants:
            c = dict(rparams)
            c.update({"step_rule": srule, "eta": eta, "gradient_source": gsrc, "k_metric_type": ktype})
            sig = _add_job(f"ax3_{rname}_{vname}", c)
            axis3_sigs.append((rname, vname, sig))

    unique_cfgs = list(job_map.values())
    unique_sigs = list(job_map.keys())
    print(f"  Running {len(stand_jobs)} standing trials + {len(unique_cfgs)} deduplicated 26 s trotting trials...")

    n_workers = min(8, os.cpu_count() or 4)
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        stand_results = list(ex.map(_run_standing_trial, stand_jobs))
        trot_results_list = list(ex.map(_worker_trajectory, unique_cfgs))

    trot_by_sig = dict(zip(unique_sigs, trot_results_list))

    # Shared asymptotic target from nominal mode1_chain eta=1.68 relin for tau_relax_shared
    ref_sig = (42, "compliant", 3.8, (0.022, 0.72), 0.50, False, "mode1_chain", 1.68, "dc", "replay_relinearized", 1.75, 0.65)
    th_ref_26 = trot_by_sig[ref_sig]["th_ss_end"]

    axis1_out = {}
    for key, sig in axis1_sigs:
        axis1_out[key] = _compact_trotting_row(trot_by_sig[sig], th_ref_26)

    axis2b_out = {}
    for key, sig in axis2b_sigs:
        axis2b_out[key] = _compact_trotting_row(trot_by_sig[sig], th_ref_26)

    axis3_out: Dict[str, Dict[str, Any]] = {}
    for rname, vname, sig in axis3_sigs:
        axis3_out.setdefault(rname, {})[vname] = _compact_trotting_row(trot_by_sig[sig])

    # Print concise summaries
    print("\n--- Axis 1: gradient_source (Nominal 26 s, lag=False, eta=1.68) ---")
    print("| Method | GradSource | RMSE | P3aRMSE | RNE_inc | Chatt | HoldChatt | Rank | delta_p3 | CRB/H_spec | Fell |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for key, row in axis1_out.items():
        meth, gsrc = key.split("|")
        print(
            f"| {meth} | {gsrc} | {row['phase3_rmse']:.4f} | {row['phase3a_rmse']:.4f} | "
            f"{row['rne_inc_bias_err_p3']:.3f} | {row['comp_chattering']:.3f} | {row['hold_chattering']:.3f} | "
            f"{row['min_hold_rank']:.0f} | {row['mean_delta_p3']:.4f} | {row['mean_crb_to_H_spec_ratio_p3']:.3f} | "
            f"{row['fell_at_s']:.2f}s |" if row["fell"] else
            f"| {meth} | {gsrc} | {row['phase3_rmse']:.4f} | {row['phase3a_rmse']:.4f} | "
            f"{row['rne_inc_bias_err_p3']:.3f} | {row['comp_chattering']:.3f} | {row['hold_chattering']:.3f} | "
            f"{row['min_hold_rank']:.0f} | {row['mean_delta_p3']:.4f} | {row['mean_crb_to_H_spec_ratio_p3']:.3f} | No |"
        )

    print("\n--- Axis 2a: Standing-Hold Chattering [Nm] across eta (lag=T vs lag=F) ---")
    print("| Config | " + " | ".join(f"{e:.2f}" for e in stand_etas) + " |")
    print("|---|" + "|".join(["---:"] * len(stand_etas)) + "|")
    for lbl, _, _, _, _ in stand_configs:
        vals = [next(r["comp_chattering_nm"] for r in stand_results if r["label"] == lbl and abs(r["eta"] - e) < 1e-6) for e in stand_etas]
        print(f"| {lbl} | " + " | ".join(f"{v:.3f}" for v in vals) + " |")

    print("\n--- Axis 2b: Trotting Pareto Frontier (Nominal 26 s, lag=False) ---")
    print("| MetricSet | Method | eta | RMSE | P3aRMSE | RNE_inc | tau_shared | Chatt | HoldChatt | Fell |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for key, row in axis2b_out.items():
        mset, meth, eta_s = key.split("|")
        fell_str = f"{row['fell_at_s']:.2f}s" if row["fell"] else "No"
        print(
            f"| {mset} | {meth} | {eta_s} | {row['phase3_rmse']:.4f} | {row['phase3a_rmse']:.4f} | "
            f"{row['rne_inc_bias_err_p3']:.3f} | {row.get('tau_relax_shared_s', -1):.2f} | "
            f"{row['comp_chattering']:.3f} | {row['hold_chattering']:.3f} | {fell_str} |"
        )

    print("\n--- Axis 3: Strong Closed-Loop Coupling Regimes (lag=False) ---")
    print("| Regime | Variant | RMSE | RNE_inc | Chatt | Rate | Rank | CRB/H | Fell |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for rname, vdict in axis3_out.items():
        for vname, row in vdict.items():
            fell_str = f"{row['fell_at_s']:.2f}s" if row["fell"] else "No"
            print(
                f"| {rname} | {vname} | {row['phase3_rmse']:.4f} | {row['rne_inc_bias_err_p3']:.3f} | "
                f"{row['comp_chattering']:.3f} | {row['mean_torque_rate']:.1f} | {row['min_hold_rank']:.0f} | "
                f"{row['mean_crb_to_H_spec_ratio_p3']:.3f} | {fell_str} |"
            )

    return {
        "axis1_gradient_source": axis1_out,
        "axis2a_standing_eta_sweep": stand_results,
        "axis2b_trotting_eta_sweep": axis2b_out,
        "axis3_strong_coupling_regimes": axis3_out,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 1 Root-Cause Diagnostics for CRB_k & Mode 1")
    parser.add_argument("--only", choices=["all", "1.1", "1.2", "1.3"], default="all")
    args = parser.parse_args()

    t0 = time.time()
    payload: Dict[str, Any] = {}
    out_path = ROOT / "results" / "phase1_crb_diagnostics.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if args.only in ("all", "1.1"):
        payload["experiment_1_1"] = run_experiment_1_1()
    if args.only in ("all", "1.2"):
        payload["experiment_1_2"] = run_experiment_1_2()
    if args.only in ("all", "1.3"):
        payload["experiment_1_3"] = run_experiment_1_3()

    payload["elapsed_s"] = round(time.time() - t0, 2)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(_to_jsonable(payload), f, indent=2)

    print(f"\nSaved Phase 1 diagnostic results to {out_path} in {payload['elapsed_s']:.2f} s.")


if __name__ == "__main__":
    main()
