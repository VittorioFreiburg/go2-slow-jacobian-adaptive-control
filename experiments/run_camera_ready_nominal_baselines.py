"""
E3: Pre-Registered Nominal Tuning Sweeps, Nominal Benchmark, RLS Hold Windup,
and Strong-Coupling Stress Regimes for External Baselines (Online Adam & RLS).

Self-contained (zero matplotlib imports) with exact v3_shared_p1_lagF_kdcT_eta168 parity.
Reads frozen tuning grids from results/camera_ready_protocol_prereg.json.
Writes results/camera_ready_baselines.json.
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

CACHE_SCHEMA_VERSION = "v3_shared_p1_lagF_kdcT_eta168"


def _run_trial(job: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    tag = job["tag"]
    mode = job["mode"]
    seed = int(job.get("seed", 42))
    terrain = str(job.get("terrain_type", "compliant"))
    payload = float(job.get("payload_mass", 3.8))
    compliant_solref = tuple(job.get("compliant_solref", (0.022, 0.72)))
    compliant_friction = float(job.get("compliant_friction", 0.50))
    rapid_switch = bool(job.get("rapid_switch", False))
    buffer_size = int(job.get("buffer_size", 32))
    stratified = bool(job.get("stratified", True))
    eta = float(job.get("eta", 1.68))
    adam_lr = float(job.get("adam_lr", 0.05))
    rls_gamma = float(job.get("rls_gamma", 0.99))
    rls_alpha = float(job.get("rls_alpha", 0.5))
    rls_init_p = float(job.get("rls_init_p", 1.0))
    record_traces = bool(job.get("record_traces", False))

    provide_nom_jacs = mode != "slow_jacobian_mode2"
    bridge_cfg = ROS2BridgeConfig(
        control_rate_hz=100.0,
        learner_mode=mode,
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
        payload_mass=payload,
        terrain_type=terrain,
        compliant_solref=compliant_solref,
        compliant_friction=compliant_friction,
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
        mode=mode,
        buffer_size=buffer_size,
        num_regimes=4,
        stratified=stratified,
        eta=eta,
        damping_lambda=0.08,
        kappa_norm_bound=0.42,
        use_kdc_metric=True,
        use_lag_compensation=False,
        adam_lr=adam_lr,
        rls_gamma=rls_gamma,
        rls_alpha=rls_alpha,
        rls_init_p=rls_init_p,
        seed=seed + 5,
    )

    x = plant.reset()
    total_steps = 2600
    phase1_end, phase2_end = 350, 700
    tau12_prev = np.zeros(12, dtype=float)
    track_err = np.zeros(total_steps, dtype=float)
    torque_rate = np.zeros(total_steps, dtype=float)
    comp_tau12_hist = np.zeros((total_steps, 12), dtype=float)
    rank_arr = np.zeros(total_steps, dtype=float)
    rls_trace_arr = np.zeros(total_steps, dtype=float)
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
            if rapid_switch:
                phase_on = ((k - phase2_end) // 100) % 2 == 0
                sim_plant.set_payload(payload if phase_on else 1e-6, sim_plant.payload_offset)
            adapt_active = True

        x_ref = plant.get_reference(k)
        u_base = plant.compute_base_control(x, x_ref)
        g_val = learner.predict_compensator(x)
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
                x=x,
                u=u,
                e=e,
                regime=regime,
                step_idx=k,
                nominal_jacobians=(j_nom if provide_nom_jacs else None),
                adapt_enabled=False,
            )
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
        torque_rate[k] = float(np.linalg.norm(tau12_eff - tau12_prev) / plant.dt)
        tau12_prev = tau12_eff
        track_err[k] = float(np.linalg.norm(x[:6] - x_ref[:6]))
        comp_tau12_hist[k] = sim_plant.last_comp_tau12.copy()
        rank_arr[k] = float(info["num_rank_H"])
        rls_trace_arr[k] = float(info.get("rls_p_trace", 0.0))
        if sim_plant.is_fallen() and fell_step < 0:
            fell_step = k
        x = x_next

    p3 = np.arange(phase2_end, total_steps)
    hold = np.arange(1250, 1601)
    post_hold = np.arange(1600, 1950)
    d2_p3 = 0.25 * np.diff(comp_tau12_hist[p3], n=2, axis=0)
    comp_chatt = float(np.mean(np.sqrt(np.mean(d2_p3 ** 2, axis=1))))
    d2_hold = 0.25 * np.diff(comp_tau12_hist[hold], n=2, axis=0)
    comp_chatt_hold = float(np.mean(np.sqrt(np.mean(d2_hold ** 2, axis=1))))
    fell_at_s = float(fell_step * 0.01) if fell_step >= 0 else -1.0

    out: Dict[str, Any] = {
        "mode": mode,
        "adam_lr": adam_lr,
        "rls_gamma": rls_gamma,
        "rls_alpha": rls_alpha,
        "rls_init_p": rls_init_p,
        "phase3_rmse": float(np.sqrt(np.mean(track_err[p3] ** 2))),
        "phase3a_rmse": float(np.sqrt(np.mean(track_err[700:1250] ** 2))),
        "mean_12dof_chattering_nm_s": float(np.mean(torque_rate[p3])),
        "comp_chattering_nm": comp_chatt,
        "comp_chattering_hold_nm": comp_chatt_hold,
        "min_rank_in_stand_hold": float(np.min(rank_arr[hold])),
        "post_hold_peak_err": float(np.max(track_err[post_hold])),
        "fell_at_s": fell_at_s,
        "rls_p_trace_p3_start": float(rls_trace_arr[phase2_end]),
        "rls_p_trace_hold_start": float(rls_trace_arr[1250]),
        "rls_p_trace_hold_end": float(rls_trace_arr[1600]),
        "rls_p_trace_end": float(rls_trace_arr[-1]),
        "rls_p_trace_max": float(np.max(rls_trace_arr[p3])),
    }
    if record_traces:
        # Decimated by 2 (50 Hz) for compact storage & S3 vector plotting
        idx = np.arange(0, total_steps, 2)
        out["trace_time_s"] = [round(float(k * 0.01), 2) for k in idx]
        out["trace_track_err"] = [round(float(track_err[k]), 5) for k in idx]
        out["trace_rls_p_trace"] = [round(float(rls_trace_arr[k]), 4) for k in idx]
        out["trace_rank_H"] = [int(round(float(rank_arr[k]))) for k in idx]
    return tag, out


def _select_winner(rows: List[Dict[str, Any]]) -> Tuple[Dict[str, Any], str]:
    feasible = [r for r in rows if r["fell_at_s"] < 0.0 and r["comp_chattering_nm"] < 0.50]
    if feasible:
        winner = min(feasible, key=lambda r: r["phase3_rmse"])
        return winner, "lowest_phase3_rmse_among_nonfalling_chatt_lt_0.50"
    nonfalling = [r for r in rows if r["fell_at_s"] < 0.0]
    if nonfalling:
        winner = min(nonfalling, key=lambda r: r["phase3_rmse"])
        return winner, "fallback_lowest_phase3_rmse_among_nonfalling"
    winner = min(rows, key=lambda r: r["phase3_rmse"])
    return winner, "fallback_no_nonfalling_config_found"


def main() -> None:
    t0 = time.time()
    prereg_path = ROOT / "results" / "camera_ready_protocol_prereg.json"
    with open(prereg_path, "r", encoding="utf-8") as f:
        prereg = json.load(f)

    adam_lrs = prereg["tuning_grids"]["online_adam"]["adam_lr"]
    rls_gammas = prereg["tuning_grids"]["rls_forgetting"]["rls_gamma"]
    rls_alphas = prereg["tuning_grids"]["rls_forgetting"]["rls_alpha"]
    rls_init_ps = prereg["tuning_grids"]["rls_forgetting"]["rls_init_p"]

    sweep_jobs: List[Dict[str, Any]] = []
    for lr in adam_lrs:
        sweep_jobs.append({
            "tag": f"adam_sweep|{lr}",
            "mode": "online_adam",
            "adam_lr": float(lr),
            "seed": 42,
            "terrain_type": "compliant",
            "payload_mass": 3.8,
            "record_traces": True,
        })
    for g in rls_gammas:
        for a in rls_alphas:
            for ip in rls_init_ps:
                sweep_jobs.append({
                    "tag": f"rls_sweep|{g}|{a}|{ip}",
                    "mode": "rls_forgetting",
                    "rls_gamma": float(g),
                    "rls_alpha": float(a),
                    "rls_init_p": float(ip),
                    "seed": 42,
                    "terrain_type": "compliant",
                    "payload_mass": 3.8,
                    "record_traces": True,
                })

    n_workers = min(14, max(1, (os.cpu_count() or 4) - 2))
    print(f"[E3] Running {len(sweep_jobs)} nominal tuning jobs across {n_workers} workers...")
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        sweep_out = list(ex.map(_run_trial, sweep_jobs))

    adam_rows: List[Dict[str, Any]] = []
    rls_rows: List[Dict[str, Any]] = []
    for tag, res in sweep_out:
        if tag.startswith("adam_sweep|"):
            adam_rows.append(res)
        else:
            rls_rows.append(res)

    adam_rows.sort(key=lambda r: r["adam_lr"])
    rls_rows.sort(key=lambda r: (r["rls_gamma"], r["rls_alpha"], r["rls_init_p"]))

    adam_winner, adam_reason = _select_winner(adam_rows)
    rls_winner, rls_reason = _select_winner(rls_rows)

    print(
        f"[E3] Frozen Online Adam: lr={adam_winner['adam_lr']} "
        f"(RMSE={adam_winner['phase3_rmse']:.3f}, chatt={adam_winner['comp_chattering_nm']:.3f}, "
        f"fell={adam_winner['fell_at_s']:.2f}s, reason={adam_reason})"
    )
    print(
        f"[E3] Frozen RLS: gamma={rls_winner['rls_gamma']}, alpha={rls_winner['rls_alpha']}, "
        f"init_p={rls_winner['rls_init_p']} "
        f"(RMSE={rls_winner['phase3_rmse']:.3f}, chatt={rls_winner['comp_chattering_nm']:.3f}, "
        f"fell={rls_winner['fell_at_s']:.2f}s, hold_tr={rls_winner['rls_p_trace_hold_start']:.1f}->{rls_winner['rls_p_trace_hold_end']:.1f}, "
        f"reason={rls_reason})"
    )

    stress_regimes = {
        "high_payload_6kg": {
            "seed": 42,
            "terrain_type": "compliant",
            "payload_mass": 6.0,
        },
        "soft_terrain": {
            "seed": 42,
            "terrain_type": "compliant",
            "payload_mass": 4.5,
            "compliant_solref": [0.040, 0.50],
            "compliant_friction": 0.40,
        },
        "slippery_heavy": {
            "seed": 606,
            "terrain_type": "slippery",
            "payload_mass": 4.5,
        },
        "rapid_switch_1s": {
            "seed": 42,
            "terrain_type": "compliant",
            "payload_mass": 4.5,
            "rapid_switch": True,
        },
    }

    stress_jobs: List[Dict[str, Any]] = []
    for r_name, r_cfg in stress_regimes.items():
        j_adam = dict(r_cfg)
        j_adam.update({
            "tag": f"stress|{r_name}|online_adam",
            "mode": "online_adam",
            "adam_lr": adam_winner["adam_lr"],
        })
        stress_jobs.append(j_adam)

        j_rls = dict(r_cfg)
        j_rls.update({
            "tag": f"stress|{r_name}|rls_forgetting",
            "mode": "rls_forgetting",
            "rls_gamma": rls_winner["rls_gamma"],
            "rls_alpha": rls_winner["rls_alpha"],
            "rls_init_p": rls_winner["rls_init_p"],
        })
        stress_jobs.append(j_rls)

    print(f"[E3] Running {len(stress_jobs)} stress-regime jobs for frozen Adam & RLS...")
    with ProcessPoolExecutor(max_workers=min(8, n_workers)) as ex:
        stress_out = list(ex.map(_run_trial, stress_jobs))

    strong_coupling: Dict[str, Dict[str, Dict[str, Any]]] = {r: {} for r in stress_regimes}
    for tag, res in stress_out:
        _, r_name, v_name = tag.split("|")
        strong_coupling[r_name][v_name] = res

    # Strip bulky traces from sweep summaries except for the winning nominal configs
    adam_sweep_compact = [
        {k: v for k, v in r.items() if not k.startswith("trace_")} for r in adam_rows
    ]
    rls_sweep_compact = [
        {k: v for k, v in r.items() if not k.startswith("trace_")} for r in rls_rows
    ]

    payload = {
        "cache_schema_version": CACHE_SCHEMA_VERSION,
        "elapsed_s": round(time.time() - t0, 2),
        "selection_reasons": {
            "online_adam": adam_reason,
            "rls_forgetting": rls_reason,
        },
        "frozen_hyperparams": {
            "online_adam": {
                "adam_lr": adam_winner["adam_lr"],
                "adam_beta1": 0.9,
                "adam_beta2": 0.999,
                "adam_eps": 1e-8,
            },
            "rls_forgetting": {
                "rls_gamma": rls_winner["rls_gamma"],
                "rls_alpha": rls_winner["rls_alpha"],
                "rls_init_p": rls_winner["rls_init_p"],
                "rls_max_p_trace": 1e6,
            },
        },
        "nominal_winners": {
            "online_adam": adam_winner,
            "rls_forgetting": rls_winner,
        },
        "nominal_sweeps": {
            "online_adam": adam_sweep_compact,
            "rls_forgetting": rls_sweep_compact,
        },
        "strong_coupling": strong_coupling,
    }

    out_path = ROOT / "results" / "camera_ready_baselines.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"[E3] Saved {out_path} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
