"""
Reproducible Design-Choice Ablations (Sections 3-4)
Unitree Go2 STO Single-Trajectory Adaptive Control (ROBOVIS 2027).

Isolates and empirically validates the five design choices flagged in
`paper/REVIEW_NOTES.txt` across the 26.0 s 18-DOF MuJoCo protocol, severe ice
slip (mu = 0.22), and N = 10 Domain-Randomized ROS 2 loopback trials:
  1. Lag-compensation FIR term in G_hat_k (Mode 1 with vs. without FIR)
  2. Mode 2 constants: EMA lower-bound clamp factor (0.65) and Gaussian blend
     width sigma_{theta,sec} (1.2)
  3. One-step warm-started power iteration accuracy vs. exact eigvalsh
  4. Sensitivity-filter regularization: state-feedback damping c_g (0.18) and
     spectral-radius clipping (rho(Phi_k) > 0.995 -> 0.985)
  5. Mode 3 Frobenius gain kappa_norm sweep ({0.00, 0.25, 0.42, 0.65, 1.00})

Outputs:
  - results/design_choice_ablations.json
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.bridges.go2_ros2_bridge import ROS2BridgeConfig, UnitreeGo2ROS2Bridge
from src.learners.slow_jacobian_learner import MLPCompensator, SlowJacobianLearner
from src.plants.unitree_go2_mujoco import UnitreeGo2MuJoCoPlant

DR_CONFIGS = [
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


def _run_ablation_trial(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Run a single 26.0 s MuJoCo / ROS 2 loopback ablation trajectory."""
    mode = cfg["mode"]
    seed = cfg.get("seed", 42)
    terrain = cfg.get("terrain", "compliant")
    payload = cfg.get("payload", 3.8)
    mu_override = cfg.get("mu_override", None)
    eta = cfg.get("eta", 1.68)
    kappa = cfg.get("kappa", 0.42)
    sigma_theta = cfg.get("sigma_theta", 1.2)
    clamp_factor = cfg.get("clamp_factor", 0.65)
    c_g = cfg.get("c_g", 0.18)
    clip_trigger = cfg.get("clip_trigger", 0.995)
    clip_target = cfg.get("clip_target", 0.985)
    use_fir = cfg.get("use_fir", True)
    fir_phase1 = cfg.get("fir_phase1", use_fir)
    use_exact_eig = cfg.get("use_exact_eig", False)

    provide_nom_jacs = mode != "slow_jacobian_mode2"
    bridge_cfg = ROS2BridgeConfig(
        control_rate_hz=100.0,
        learner_mode=mode,
        buffer_size=32,
        num_regimes=4,
        eta=eta,
        damping_lambda=0.08,
        use_isaac_nominal_jacobians=provide_nom_jacs,
    )
    sim_plant = UnitreeGo2MuJoCoPlant(
        dt=0.01,
        sim_dt=0.002,
        process_noise_std=0.0018,
        provide_nominal_jacobians=provide_nom_jacs,
        payload_mass=payload,
        terrain_type=terrain,
        seed=seed,
    )
    if mu_override is not None:
        sim_plant.model.geom_friction[sim_plant.floor_geom_id, 0] = mu_override
        for gid in sim_plant.foot_geom_ids:
            sim_plant.model.geom_friction[gid, 0] = mu_override

    plant = UnitreeGo2ROS2Bridge(config=bridge_cfg, sim_plant=sim_plant, seed=seed)
    comp = MLPCompensator(state_dim=12, control_dim=6, hidden_dim=10, seed=101)
    learner = SlowJacobianLearner(
        compensator=comp,
        state_dim=12,
        control_dim=6,
        mode=mode,
        buffer_size=32,
        num_regimes=4,
        stratified=True,
        eta=eta,
        damping_lambda=0.08,
        kappa_norm_bound=kappa,
        secant_sigma_theta=sigma_theta,
        seed=seed + 5,
        use_lag_compensation=use_fir,
        kinematic_clamp_factor=clamp_factor,
        state_feedback_damping=c_g,
        phi_clip_trigger=clip_trigger,
        phi_clip_target=clip_target,
        use_exact_eig=use_exact_eig,
    )

    x = plant.reset()
    total_steps = 2600
    tau12_prev = np.zeros(12, dtype=float)
    track_err = np.zeros(total_steps)
    torque_rate = np.zeros(total_steps)
    comp_tau12_hist = np.zeros((total_steps, 12))
    rank_arr = np.zeros(total_steps)
    s_norms = np.zeros(total_steps)
    dth_norms = np.zeros(total_steps)
    omegas = np.zeros(total_steps)
    pi_H_errs: List[float] = []
    pi_J_errs: List[float] = []
    delta_lt_crit: List[float] = []
    theta_p3a: List[np.ndarray] = []
    fell_at_s = -1.0

    for k in range(total_steps):
        saved_mode = learner.mode
        if k < 350:
            sim_plant.set_deployment_mismatch(False)
            adapt_active = True
            learner.mode = "slow_jacobian_mode1"
            learner.use_lag_compensation = fir_phase1
        else:
            sim_plant.set_deployment_mismatch(True)
            if mu_override is not None:
                sim_plant.model.geom_friction[sim_plant.floor_geom_id, 0] = mu_override
                for gid in sim_plant.foot_geom_ids:
                    sim_plant.model.geom_friction[gid, 0] = mu_override
            adapt_active = k >= 700
            learner.use_lag_compensation = use_fir

        x_ref = plant.get_reference(k)
        u = plant.compute_base_control(x, x_ref) - learner.predict_compensator(x)
        x_next = plant.step(x, u)
        e = plant.compute_residual_error(x, x_next, u, x_ref)
        jacs = sim_plant.get_nominal_jacobians(x, u) if k < 350 else plant.get_nominal_jacobians(x, u)
        info = learner.step_adaptation(
            x=x,
            u=u,
            e=e,
            regime=plant.get_regime_label(x),
            step_idx=k,
            nominal_jacobians=jacs,
            adapt_enabled=adapt_active,
        )
        if k < 350:
            learner.mode = saved_mode

        tau12_eff = sim_plant.last_tau12.copy()
        torque_rate[k] = float(np.linalg.norm(tau12_eff - tau12_prev) / plant.dt)
        tau12_prev = tau12_eff
        track_err[k] = float(np.linalg.norm(x[:6] - x_ref[:6]))
        comp_tau12_hist[k] = sim_plant.last_comp_tau12.copy()
        rank_arr[k] = info["num_rank_H"]
        s_norms[k] = info["norm_S"]
        dth_norms[k] = info["norm_d_theta"]
        omegas[k] = info["omega_k"]

        if 700 <= k < 1250:
            theta_p3a.append(learner.theta.copy())
        if k >= 700:
            pi_H_errs.append(
                abs(info["lam_max_H_pi"] - info["lam_max_H_exact"])
                / max(info["lam_max_H_exact"], 1e-12)
            )
            pi_J_errs.append(
                abs(info["lam_max_J_pi"] - info["lam_max_J_exact"])
                / max(info["lam_max_J_exact"], 1e-12)
            )
            if info["delta_k"] > 0.0:
                delta_lt_crit.append(
                    float(info["delta_k"] <= (2.0 / max(info["lam_max_J_true_eff"], 1e-12)))
                )
        if sim_plant.is_fallen() and fell_at_s < 0.0:
            fell_at_s = float(k * plant.dt)
        x = x_next

    p3 = np.arange(700, 2600)
    p3a = np.arange(700, 1250)
    hold = np.arange(1250, 1601)
    post = np.arange(1600, 1950)
    d2 = 0.25 * np.diff(comp_tau12_hist[p3], n=2, axis=0)

    theta_mat = np.array(theta_p3a)
    th_ss = np.mean(theta_mat[-100:], axis=0)
    th_dist = np.linalg.norm(theta_mat - th_ss, axis=1)
    idx_1e = np.where(th_dist <= th_dist[0] / np.e)[0]
    tau_relax_s = float(idx_1e[0] * 0.01) if len(idx_1e) > 0 else 5.50

    return {
        "tag": cfg["tag"],
        "phase3_rmse": float(np.sqrt(np.mean(track_err[p3] ** 2))),
        "phase3a_rmse": float(np.sqrt(np.mean(track_err[p3a] ** 2))),
        "tau_relax_s": tau_relax_s,
        "mean_torque_rate": float(np.mean(torque_rate[p3])),
        "comp_chattering": float(np.mean(np.sqrt(np.mean(d2 ** 2, axis=1)))),
        "post_hold_peak": float(np.max(track_err[post])),
        "min_rank_hold": float(np.min(rank_arr[hold])),
        "fell": bool(fell_at_s >= 0.0),
        "fell_at_s": fell_at_s,
        "mean_norm_S": float(np.mean(s_norms[p3])),
        "max_norm_S": float(np.max(s_norms[p3])),
        "clip_count": int(learner.clip_count),
        "max_rho_raw": float(learner.max_rho_Phi_raw),
        "max_rho_clipped": float(learner.max_rho_Phi_clipped),
        "dth_mean": float(np.mean(dth_norms[p3])),
        "dth_median": float(np.median(dth_norms[p3])),
        "dth_p90": float(np.percentile(dth_norms[p3], 90)),
        "omega_mean": float(np.mean(omegas[p3])),
        "pi_H_mean": float(np.mean(pi_H_errs)),
        "pi_H_median": float(np.median(pi_H_errs)),
        "pi_H_p95": float(np.percentile(pi_H_errs, 95)),
        "pi_H_max": float(np.max(pi_H_errs)),
        "pi_J_mean": float(np.mean(pi_J_errs)),
        "pi_J_median": float(np.median(pi_J_errs)),
        "pi_J_p95": float(np.percentile(pi_J_errs, 95)),
        "pi_J_max": float(np.max(pi_J_errs)),
        "delta_lt_crit_frac": float(np.mean(delta_lt_crit)) if delta_lt_crit else 0.0,
    }


def _build_jobs() -> List[Dict[str, Any]]:
    jobs: List[Dict[str, Any]] = []

    # 1. FIR Lag-Compensation Ablation (Mode 1)
    jobs.append({"tag": "fir_mode1_on_nom", "mode": "slow_jacobian_mode1", "use_fir": True})
    jobs.append({"tag": "fir_mode1_off_p3_nom", "mode": "slow_jacobian_mode1", "use_fir": False, "fir_phase1": True})
    jobs.append({"tag": "fir_mode1_off_all_nom", "mode": "slow_jacobian_mode1", "use_fir": False, "fir_phase1": False})
    for s, ter, pay in DR_CONFIGS:
        jobs.append({"tag": "fir_mode1_on_dr", "mode": "slow_jacobian_mode1", "use_fir": True, "seed": s, "terrain": ter, "payload": pay})
        jobs.append({"tag": "fir_mode1_off_p3_dr", "mode": "slow_jacobian_mode1", "use_fir": False, "fir_phase1": True, "seed": s, "terrain": ter, "payload": pay})

    # 2. Mode 2 constants: EMA lower-bound clamp factor & blend width sigma_{theta,sec}
    for cf in [0.0, 0.35, 0.65, 0.85, 1.00]:
        jobs.append({"tag": f"mode2_clamp_{cf:.2f}_nom", "mode": "slow_jacobian_mode2", "clamp_factor": cf})
        jobs.append({"tag": f"mode2_clamp_{cf:.2f}_ice", "mode": "slow_jacobian_mode2", "clamp_factor": cf, "terrain": "slippery", "mu_override": 0.22})
    for sig in [0.3, 0.6, 1.2, 2.4, 5.0]:
        jobs.append({"tag": f"mode2_sigma_{sig:.1f}_nom", "mode": "slow_jacobian_mode2", "sigma_theta": sig})
        jobs.append({"tag": f"mode2_sigma_{sig:.1f}_ice", "mode": "slow_jacobian_mode2", "sigma_theta": sig, "terrain": "slippery", "mu_override": 0.22})

    # 3. Exact eigvalsh vs. 1-step warm-started power iteration (Mode 1)
    jobs.append({"tag": "power_iter_exact_eig_nom", "mode": "slow_jacobian_mode1", "use_exact_eig": True})

    # 4. Sensitivity-filter damping c_g & spectral clipping (>0.995 -> 0.985)
    for cg in [0.0, 0.10, 0.18, 0.50, 1.00]:
        jobs.append({"tag": f"filter_cg_{cg:.2f}_nom", "mode": "slow_jacobian_mode1", "c_g": cg})
    jobs.append({"tag": "filter_cg_1.00_noclip_nom", "mode": "slow_jacobian_mode1", "c_g": 1.00, "clip_trigger": 999.0})
    for s, ter, pay in DR_CONFIGS:
        jobs.append({"tag": "filter_cg_1.00_dr", "mode": "slow_jacobian_mode1", "c_g": 1.00, "seed": s, "terrain": ter, "payload": pay})
        jobs.append({"tag": "filter_cg_1.00_noclip_dr", "mode": "slow_jacobian_mode1", "c_g": 1.00, "clip_trigger": 999.0, "seed": s, "terrain": ter, "payload": pay})

    # 5. Mode 3 Frobenius gain kappa_norm sweep
    for kp in [0.0, 0.25, 0.42, 0.65, 1.00]:
        jobs.append({"tag": f"mode3_kappa_{kp:.2f}_nom", "mode": "slow_jacobian_mode3", "kappa": kp})
        for s, ter, pay in DR_CONFIGS:
            jobs.append({"tag": f"mode3_kappa_{kp:.2f}_dr", "mode": "slow_jacobian_mode3", "kappa": kp, "seed": s, "terrain": ter, "payload": pay})

    return jobs


def _aggregate(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    by_tag: Dict[str, List[Dict[str, Any]]] = {}
    for row in results:
        by_tag.setdefault(row["tag"], []).append(row)

    summary: Dict[str, Any] = {}
    for tag, rows in by_tag.items():
        if len(rows) == 1:
            summary[tag] = rows[0]
        else:
            summary[tag] = {
                "n_trials": len(rows),
                "rmse_mean": float(np.mean([r["phase3_rmse"] for r in rows])),
                "rmse_std": float(np.std([r["phase3_rmse"] for r in rows])),
                "torque_rate_mean": float(np.mean([r["mean_torque_rate"] for r in rows])),
                "chattering_mean": float(np.mean([r["comp_chattering"] for r in rows])),
                "chattering_std": float(np.std([r["comp_chattering"] for r in rows])),
                "falls": int(sum(r["fell"] for r in rows)),
                "clip_total": int(sum(r["clip_count"] for r in rows)),
                "max_rho_raw": float(max(r["max_rho_raw"] for r in rows)),
                "delta_lt_crit_frac": float(np.mean([r["delta_lt_crit_frac"] for r in rows])),
            }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run isolated design-choice ablations (Sections 3-4)")
    parser.add_argument("--skip-cache", action="store_true", help="Recompute even if results/design_choice_ablations.json exists")
    parser.add_argument("--workers", type=int, default=min(6, os.cpu_count() or 4))
    args = parser.parse_args()

    out_path = ROOT / "results" / "design_choice_ablations.json"
    if out_path.exists() and not args.skip_cache:
        print(f"Loaded existing design-choice ablations from: {out_path}")
        return

    t0 = time.time()
    jobs = _build_jobs()
    print(f"Executing {len(jobs)} design-choice ablation trials across {args.workers} workers...", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        raw_results = list(ex.map(_run_ablation_trial, jobs))

    summary = _aggregate(raw_results)
    payload = {
        "metadata": {
            "title": "Isolated Design-Choice Ablations (Sections 3-4)",
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "n_total_runs": len(raw_results),
            "elapsed_s": round(time.time() - t0, 2),
        },
        "summary": summary,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved design-choice ablations in {time.time() - t0:.2f}s -> {out_path}")


if __name__ == "__main__":
    main()
