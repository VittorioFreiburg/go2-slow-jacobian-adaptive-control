"""
Mode 2 Live-Gradient vs. Raw-Replay vs. Relinearized-Replay Secant Diagnostic (R2.6).

Self-contained (zero matplotlib imports).
Writes results/mode2_live_secant_diagnostic.json.
"""

import json
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import sys
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.bridges import ROS2BridgeConfig, UnitreeGo2ROS2Bridge
from src.learners import MLPCompensator, SlowJacobianLearner
from src.plants import UnitreeGo2MuJoCoPlant


def _run_mode2(gradient_source: str, seed: int = 42) -> Dict[str, Any]:
    bridge_cfg = ROS2BridgeConfig(
        control_rate_hz=100.0,
        learner_mode="slow_jacobian_mode2",
        buffer_size=32,
        num_regimes=4,
        eta=1.68,
        damping_lambda=0.08,
        use_isaac_nominal_jacobians=False,
    )
    sim_plant = UnitreeGo2MuJoCoPlant(
        dt=0.01,
        sim_dt=0.002,
        process_noise_std=0.0018,
        provide_nominal_jacobians=True,
        payload_mass=3.8,
        terrain_type="compliant",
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
    learner = SlowJacobianLearner(
        compensator=comp, state_dim=12, control_dim=6,
        mode="slow_jacobian_mode2", buffer_size=32, num_regimes=4, stratified=True,
        eta=1.68, damping_lambda=0.08, kappa_norm_bound=0.42,
        use_kdc_metric=True, use_lag_compensation=False,
        gradient_source=gradient_source, seed=seed + 5,
    )

    x = plant.reset()
    total_steps = 2600
    phase1_end, phase2_end = 350, 700
    tau12_prev = np.zeros(12, dtype=float)
    track_err = np.zeros(total_steps, dtype=float)
    torque_rate = np.zeros(total_steps, dtype=float)
    comp_tau12_hist = np.zeros((total_steps, 12), dtype=float)
    gamma_raw_arr = np.zeros(total_steps, dtype=float)
    gamma_pos_arr = np.zeros(total_steps, dtype=float)
    dlam_kin_arr = np.zeros(total_steps, dtype=float)
    omega_arr = np.zeros(total_steps, dtype=float)
    L_m2_arr = np.zeros(total_steps, dtype=float)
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
            adapt_active = True

        x_ref = plant.get_reference(k)
        u = plant.compute_base_control(x, x_ref) - learner.predict_compensator(x)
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
            info = learner.step_adaptation(x, u, e, regime, k, None, adapt_enabled=False)
            cal_lrn.step_adaptation(x, u, e, regime, k, j_nom, adapt_enabled=True)
            learner.theta = cal_lrn.theta.copy()
            learner.theta_bar = cal_lrn.theta.copy()
            learner.theta_prev_1 = cal_lrn.theta_prev_1.copy()
            learner.theta_prev_2 = cal_lrn.theta_prev_2.copy()
        else:
            info = learner.step_adaptation(x, u, e, regime, k, None, adapt_enabled=adapt_active)

        tau12_eff = sim_plant.last_tau12.copy()
        torque_rate[k] = float(np.linalg.norm(tau12_eff - tau12_prev) / plant.dt)
        tau12_prev = tau12_eff
        track_err[k] = float(np.linalg.norm(x[:6] - x_ref[:6]))
        comp_tau12_hist[k] = sim_plant.last_comp_tau12.copy()
        gamma_raw_arr[k] = float(info.get("gamma_raw", 0.0))
        gamma_pos_arr[k] = float(info.get("gamma_pos", 0.0))
        dlam_kin_arr[k] = float(info.get("delta_lambda_kin", 0.0))
        omega_arr[k] = float(info.get("omega_k", 0.0))
        L_m2_arr[k] = float(info.get("L_mode2", 0.0))
        if sim_plant.is_fallen() and fell_step < 0:
            fell_step = k
        x = x_next

    p3 = np.arange(phase2_end, total_steps)
    gr = gamma_raw_arr[p3]
    gp = gamma_pos_arr[p3]
    dk = dlam_kin_arr[p3]
    clamp = 0.65 * dk
    d2 = 0.25 * np.diff(comp_tau12_hist[p3], n=2, axis=0)
    comp_chatt = float(np.mean(np.sqrt(np.mean(d2 ** 2, axis=1))))

    idx = np.arange(phase2_end, total_steps, 4)
    return {
        "gradient_source": gradient_source,
        "phase3_rmse": float(np.sqrt(np.mean(track_err[p3] ** 2))),
        "mean_12dof_chattering_nm_s": float(np.mean(torque_rate[p3])),
        "comp_chattering_nm": comp_chatt,
        "fell_at_s": float(fell_step * 0.01) if fell_step >= 0 else -1.0,
        "gamma_raw_pos_pct": float(100.0 * np.mean(gr > 0.0)),
        "gamma_raw_mean": float(np.mean(gr)),
        "gamma_raw_median": float(np.median(gr)),
        "gamma_raw_p95": float(np.percentile(gr, 95)),
        "gamma_pos_mean": float(np.mean(gp)),
        "dlam_kin_mean": float(np.mean(dk)),
        "omega_mean": float(np.mean(omega_arr[p3])),
        "L_mode2_mean": float(np.mean(L_m2_arr[p3])),
        "pct_raw_exceeds_clamp": float(100.0 * np.mean(gr > clamp)),
        "trace_time_s": [round(float(k * 0.01), 2) for k in idx],
        "trace_gamma_raw": [round(float(gamma_raw_arr[k]), 4) for k in idx],
        "trace_dlam_kin": [round(float(dlam_kin_arr[k]), 4) for k in idx],
    }


def main() -> None:
    t0 = time.time()
    sources = ["replay_relinearized", "replay_raw", "live"]
    results = {}
    for src in sources:
        print(f"[Mode2Diag] Running gradient_source={src}...")
        res = _run_mode2(src)
        results[src] = res
        print(
            f"            pos={res['gamma_raw_pos_pct']:.1f}%, mean_raw={res['gamma_raw_mean']:.3f}, "
            f"mean_dlam_kin={res['dlam_kin_mean']:.3f}, >clamp={res['pct_raw_exceeds_clamp']:.1f}%, "
            f"RMSE={res['phase3_rmse']:.3f}, chatt={res['comp_chattering_nm']:.3f}, fell={res['fell_at_s']:.2f}s"
        )

    out_path = ROOT / "results" / "mode2_live_secant_diagnostic.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"elapsed_s": round(time.time() - t0, 2), "results": results}, f, indent=2)
    print(f"[Mode2Diag] Saved {out_path} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
