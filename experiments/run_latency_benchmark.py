"""
E2: Real-Time Single-Threaded Execution-Time Profile (Deployment vs. Telemetry).

Measures ONLY controller compute time (predict_compensator + step_adaptation)
using time.perf_counter_ns(), excluding MuJoCo physics step, across all
2,600 steps (and Phase 3 = 1,900 steps) after one warm-up rollout.

Zero matplotlib imports. Writes results/latency_profile_camera_ready.json.
"""

import json
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.bridges import ROS2BridgeConfig, UnitreeGo2ROS2Bridge
from src.learners import MLPCompensator, SlowJacobianLearner
from src.plants import UnitreeGo2MuJoCoPlant


def _get_cpu_model() -> str:
    try:
        out = subprocess.check_output(
            ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor | Select-Object -First 1 -ExpandProperty Name)"],
            text=True,
            timeout=10,
        ).strip()
        if out:
            return out
    except Exception:
        pass
    return platform.processor() or "Unknown CPU"


def _get_blas_info() -> str:
    try:
        import io
        from contextlib import redirect_stdout
        buf = io.StringIO()
        with redirect_stdout(buf):
            np.show_config()
        txt = buf.getvalue()
        for line in txt.splitlines():
            if "openblas" in line.lower() or "mkl" in line.lower() or "libraries" in line.lower():
                return line.strip()[:140]
        return "numpy default"
    except Exception:
        return "unknown"


def _profile_one(
    mode: str,
    compute_diagnostics: bool,
    frozen_hp: Dict[str, Any],
    seed: int = 42,
) -> Dict[str, Any]:
    provide_nom_jacs = mode != "slow_jacobian_mode2"
    bridge_cfg = ROS2BridgeConfig(
        control_rate_hz=100.0,
        learner_mode=mode,
        buffer_size=32,
        num_regimes=4,
        eta=1.68,
        damping_lambda=0.08,
        use_isaac_nominal_jacobians=provide_nom_jacs,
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
        compute_diagnostics=False,
        seed=seed + 5,
    )
    adam_hp = frozen_hp.get("online_adam", {})
    rls_hp = frozen_hp.get("rls_forgetting", {})
    learner = SlowJacobianLearner(
        compensator=comp,
        state_dim=12,
        control_dim=6,
        mode=mode,
        buffer_size=32,
        num_regimes=4,
        stratified=True,
        eta=1.68,
        damping_lambda=0.08,
        kappa_norm_bound=0.42,
        use_kdc_metric=True,
        use_lag_compensation=False,
        compute_diagnostics=compute_diagnostics,
        adam_lr=float(adam_hp.get("adam_lr", 0.05)),
        rls_gamma=float(rls_hp.get("rls_gamma", 0.99)),
        rls_alpha=float(rls_hp.get("rls_alpha", 0.5)),
        rls_init_p=float(rls_hp.get("rls_init_p", 1.0)),
        seed=seed + 5,
    )

    x = plant.reset()
    total_steps = 2600
    phase1_end, phase2_end = 350, 700
    times_ms = np.zeros(total_steps, dtype=float)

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
        u_base = plant.compute_base_control(x, x_ref)

        t_a = time.perf_counter_ns()
        g_val = learner.predict_compensator(x)
        t_b = time.perf_counter_ns()

        u = u_base - g_val
        x_next = plant.step(x, u)
        if not np.all(np.isfinite(x_next)):
            times_ms = times_ms[:k]
            break
        e = plant.compute_residual_error(x, x_next, u, x_ref)
        regime = plant.get_regime_label(x)

        if k < phase1_end:
            j_nom = sim_plant.get_nominal_jacobians(x, u)
            t_c = time.perf_counter_ns()
            learner.step_adaptation(
                x=x, u=u, e=e, regime=regime, step_idx=k,
                nominal_jacobians=(j_nom if provide_nom_jacs else None),
                adapt_enabled=False,
            )
            t_d = time.perf_counter_ns()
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
            t_c = time.perf_counter_ns()
            learner.step_adaptation(
                x=x, u=u, e=e, regime=regime, step_idx=k,
                nominal_jacobians=jacs, adapt_enabled=adapt_active,
            )
            t_d = time.perf_counter_ns()

        times_ms[k] = ((t_b - t_a) + (t_d - t_c)) * 1e-6
        x = x_next

    def _stats(arr: np.ndarray) -> Dict[str, Any]:
        if arr.size == 0:
            return {"n": 0}
        miss_cnt = int(np.sum(arr > 10.0))
        edges = np.linspace(0.0, max(12.0, float(np.max(arr)) * 1.02), 61)
        counts, _ = np.histogram(arr, bins=edges)
        return {
            "n": int(arr.size),
            "median_ms": float(np.median(arr)),
            "mean_ms": float(np.mean(arr)),
            "std_ms": float(np.std(arr)),
            "p95_ms": float(np.percentile(arr, 95)),
            "p99_ms": float(np.percentile(arr, 99)),
            "max_ms": float(np.max(arr)),
            "min_ms": float(np.min(arr)),
            "miss_gt_10ms_count": miss_cnt,
            "miss_gt_10ms_pct": float(100.0 * miss_cnt / arr.size),
            "hist_edges_ms": [round(float(v), 4) for v in edges],
            "hist_counts": [int(c) for c in counts],
        }

    p3 = times_ms[phase2_end:] if times_ms.size > phase2_end else np.array([], dtype=float)
    return {
        "mode": mode,
        "compute_diagnostics": compute_diagnostics,
        "phase3_stats": _stats(p3),
        "all_steps_stats": _stats(times_ms),
    }


def main() -> None:
    t0 = time.time()
    baselines_path = ROOT / "results" / "camera_ready_baselines.json"
    frozen_hp: Dict[str, Any] = {}
    if baselines_path.exists():
        with open(baselines_path, "r", encoding="utf-8") as f:
            frozen_hp = json.load(f).get("frozen_hyperparams", {})

    modes = [
        "fixed_dist_ggn",
        "online_adam",
        "rls_forgetting",
        "slow_jacobian_mode1",
        "slow_jacobian_mode2",
        "slow_jacobian_mode3",
    ]

    print("[E2] Running warm-up rollout...")
    _profile_one("slow_jacobian_mode1", compute_diagnostics=False, frozen_hp=frozen_hp, seed=42)

    results: Dict[str, Dict[str, Any]] = {"deployment_hot_path": {}, "full_telemetry": {}}
    for mode in modes:
        print(f"[E2] Profiling {mode} (deployment hot path)...")
        dep = _profile_one(mode, compute_diagnostics=False, frozen_hp=frozen_hp, seed=42)
        results["deployment_hot_path"][mode] = dep
        s = dep["phase3_stats"]
        print(
            f"     Phase 3: med={s['median_ms']:.3f} ms, p95={s['p95_ms']:.3f} ms, "
            f"p99={s['p99_ms']:.3f} ms, max={s['max_ms']:.3f} ms, >10ms={s['miss_gt_10ms_count']}/{s['n']}"
        )

        print(f"[E2] Profiling {mode} (full telemetry)...")
        tel = _profile_one(mode, compute_diagnostics=True, frozen_hp=frozen_hp, seed=42)
        results["full_telemetry"][mode] = tel
        st = tel["phase3_stats"]
        print(
            f"     Phase 3: med={st['median_ms']:.3f} ms, p95={st['p95_ms']:.3f} ms, "
            f"p99={st['p99_ms']:.3f} ms, max={st['max_ms']:.3f} ms, >10ms={st['miss_gt_10ms_count']}/{st['n']}"
        )

    payload = {
        "system_info": {
            "cpu_model": _get_cpu_model(),
            "logical_cpus": os.cpu_count(),
            "os": platform.platform(),
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "blas_info": _get_blas_info(),
            "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
            "mkl_num_threads": os.environ.get("MKL_NUM_THREADS"),
            "openblas_num_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
        },
        "elapsed_s": round(time.time() - t0, 2),
        "timing_scope": "predict_compensator(x) + step_adaptation(...) via time.perf_counter_ns(); excludes MuJoCo physics step",
        "results": results,
    }
    out_path = ROOT / "results" / "latency_profile_camera_ready.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"[E2] Saved {out_path} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
