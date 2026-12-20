"""
Quickstart: one closed-loop MuJoCo rollout of the Unitree Go2 with an online
Slow-Jacobian learner -- the whole method in one short, readable loop.

Paper Reference:
  V. Lippi & S. Galatolo (ROBOVIS 2027), "From Distributional Operators to
  Single-Trajectory Simulated Quadruped Control: Online Slow-Jacobian
  Surrogates and Stratified Experience Replay."
  Companion theory: Galatolo & Lippi (2026), arXiv:2611.15649; Lippi (2026),
  ICINCO, DOI: 10.5220/0015198100004979 (arXiv:2610.22084).
  See FAQ.md for architecture Q&A and full research lineage.

This is a didactic, self-contained version of `run_mujoco_single_trajectory()`
in `experiments/run_mujoco_comprehensive_benchmark.py`. It uses the same
configuration and seeds, so a full 26.0 s run prints the same metrics as the
corresponding row of `experiments/results_mujoco.json`. It never writes to
`experiments/`, `results/` or `paper/`.

Protocol (100 Hz control, 5 x 500 Hz `mujoco.mj_step` per control step):
  Phase 1  [0.0, 3.5) s   nominal robot, rigid floor; learner pre-calibrates
  Phase 2  [3.5, 7.0) s   +3.8 kg front-left payload & compliant floor; adaptation disabled
  Phase 3  [7.0, 26.0] s  adaptation on; standing hold in [12.5, 16.0] s, then brisker trot

Usage:
  python examples/quickstart_closed_loop.py                      # Mode 2 (model-free), 26 s
  python examples/quickstart_closed_loop.py --method mode1       # chain-rule surrogate
  python examples/quickstart_closed_loop.py --method fixed_ggn_fifo32 --plot fixed_ggn.png
  python examples/quickstart_closed_loop.py --viewer --realtime  # watch it live
"""

import argparse
import sys
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.bridges.go2_ros2_bridge import ROS2BridgeConfig, UnitreeGo2ROS2Bridge
from src.learners.slow_jacobian_learner import MLPCompensator, SlowJacobianLearner
from src.plants.unitree_go2_mujoco import UnitreeGo2MuJoCoPlant

# Same presets as `methods_config` in the main benchmark:
#   name -> (learner mode, N_B, stratified, plant Jacobians available, fixed step, clip, eta)
PRESETS = {
    "fixed_nominal":    ("fixed_clipping",       1, False, True,  0.0,   0.50, 0.0),
    "unclipped_sgd":    ("unclipped_sgd",        1, False, True,  0.22,  0.50, 1.72),
    "fixed_clipping":   ("fixed_clipping",       1, False, True,  0.042, 0.50, 1.72),
    "fixed_ggn_nb1":    ("fixed_dist_ggn",       1, False, True,  0.045, 0.50, 1.72),
    "fixed_ggn_fifo32": ("fixed_dist_ggn",      32, False, True,  0.045, 0.50, 1.72),
    "mode1":            ("slow_jacobian_mode1", 32, True,  True,  0.045, 0.50, 1.68),
    "mode2":            ("slow_jacobian_mode2", 32, True,  False, 0.045, 0.50, 1.68),
    "mode3":            ("slow_jacobian_mode3", 32, True,  True,  0.045, 0.50, 1.68),
}
PHASE1_END, PHASE2_END = 350, 700  # control steps (dt = 0.01 s)


def build(method: str, seed: int = 42):
    """Create the MuJoCo plant, its ROS 2 HAL wrapper, and the online learner."""
    mode, n_b, strat, jacs_ok, step, clip, eta = PRESETS[method]
    sim = UnitreeGo2MuJoCoPlant(dt=0.01, sim_dt=0.002, process_noise_std=0.0018,
                                provide_nominal_jacobians=jacs_ok, seed=seed)
    cfg = ROS2BridgeConfig(control_rate_hz=100.0, learner_mode=mode, buffer_size=n_b,
                           num_regimes=4, eta=eta, damping_lambda=0.08,
                           use_isaac_nominal_jacobians=jacs_ok)
    plant = UnitreeGo2ROS2Bridge(config=cfg, sim_plant=sim, seed=seed)
    comp = MLPCompensator(state_dim=12, control_dim=6, hidden_dim=10, seed=101)  # p = 70
    learner = SlowJacobianLearner(
        compensator=comp, state_dim=12, control_dim=6, mode=mode, buffer_size=n_b,
        num_regimes=4, stratified=strat, eta=eta, damping_lambda=0.08,
        kappa_norm_bound=0.42, secant_window_tau=4, secant_beta_ema=0.75,
        secant_eps=1e-8, min_novelty_dist=0.03, contact_damping=0.70,
        fixed_step_size=step, clip_threshold=clip, seed=seed + 5,
    )
    return sim, plant, learner


def rollout(sim, plant, learner, adaptive: bool, n_steps: int,
            viewer=None, realtime: bool = False) -> Tuple[Dict[str, np.ndarray], Optional[float]]:
    """Run the 3-phase protocol and return (per-step log, fall time or None)."""
    x = plant.reset()
    log = {k: np.zeros(n_steps) for k in ("t", "track_err", "torque_rate", "delta", "rank", "act_err")}
    log["comp_tau"] = np.zeros((n_steps, 12))
    tau_prev = np.zeros(12)
    fell_at = None

    for k in range(n_steps):
        t_wall = time.time()
        # --- Scenario: payload + terrain switch at 3.5 s (MjModel fields edited in place)
        sim.set_deployment_mismatch(k >= PHASE1_END)
        adapt = adaptive and not (PHASE1_END <= k < PHASE2_END)
        configured_mode = learner.mode
        if adaptive and k < PHASE1_END:
            learner.mode = "slow_jacobian_mode1"  # common pre-calibration rule (as in the benchmark)

        # --- Control: baseline synergy PD minus learned compensation g(x, theta)
        x_ref = plant.get_reference(k)
        u_base = plant.compute_base_control(x, x_ref)  # must be called before step()
        g = learner.predict_compensator(x) if adaptive else np.zeros(6)
        u = u_base - g
        d_true = sim.compute_unmodeled_disturbance(x)  # ground truth via mj_rne: actual vs. nominal model

        # --- Physics: 5 x mj_step at 500 Hz, then the residual that drives learning
        x_next = plant.step(x, u)
        e = plant.compute_residual_error(x, x_next, u, x_ref)

        # --- Learning: replay buffer + Slow-Jacobian step-size brake delta_k = eta / L_hat_k
        jacs = sim.get_nominal_jacobians(x, u) if k < PHASE1_END else plant.get_nominal_jacobians(x, u)
        info = learner.step_adaptation(x=x, u=u, e=e, regime=plant.get_regime_label(x),
                                       step_idx=k, nominal_jacobians=jacs, adapt_enabled=adapt)
        learner.mode = configured_mode

        # --- Logging
        log["t"][k] = k * plant.dt
        log["track_err"][k] = np.linalg.norm(x[:6] - x_ref[:6])
        log["torque_rate"][k] = np.linalg.norm(sim.last_tau12 - tau_prev) / plant.dt
        log["delta"][k] = info["delta_k"]
        log["rank"][k] = info["num_rank_H"]
        log["act_err"][k] = np.linalg.norm(d_true - g)
        log["comp_tau"][k] = sim.last_comp_tau12
        tau_prev = sim.last_tau12.copy()
        if fell_at is None and sim.is_fallen():
            fell_at = k * plant.dt
        x = x_next

        if viewer is not None:
            if not viewer.is_running():  # window closed: truncate the log
                return {key: v[: k + 1] for key, v in log.items()}, fell_at
            viewer.sync()
            if realtime:
                time.sleep(max(0.0, plant.dt - (time.time() - t_wall)))
    return log, fell_at


def summarize(log: Dict[str, np.ndarray], fell_at: Optional[float]) -> None:
    """Print key metrics using the same definitions as `compute_metrics()` in the benchmark."""
    t = log["t"]
    p3, hold = t >= 7.0, (t >= 12.5) & (t <= 16.0)
    print("\n--- Summary ---")
    if np.count_nonzero(p3) > 4:
        d2 = 0.25 * np.diff(log["comp_tau"][p3], n=2, axis=0)
        print(f"Phase-3 posture RMSE        : {np.sqrt(np.mean(log['track_err'][p3] ** 2)):.3f} rad")
        print(f"Mean 12-motor torque rate   : {np.mean(log['torque_rate'][p3]):.1f} Nm/s")
        print(f"Compensator chattering      : {np.mean(np.sqrt(np.mean(d2 ** 2, axis=1))):.3f} Nm")
    if np.any(hold):
        print(f"Min GGN rank in hold        : {int(np.min(log['rank'][hold]))}")
    print(f"Fell                        : {'No' if fell_at is None else f'at {fell_at:.2f} s'}")


def save_plot(path: Path, log: Dict[str, np.ndarray], method: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = log["t"]
    fig, axes = plt.subplots(3, 1, figsize=(8, 6.5), sharex=True)
    panels = [("track_err", "posture error [rad]"), ("torque_rate", "torque rate [Nm/s]"),
              ("delta", r"step size $\delta_k$")]
    for ax, (key, label) in zip(axes, panels):
        ax.plot(t, log[key], lw=0.9)
        ax.set_ylabel(label)
        ax.axvspan(3.5, 7.0, color="tab:red", alpha=0.08, label="adaptation disabled")
        ax.axvspan(12.5, 16.0, color="tab:gray", alpha=0.15, label="standing hold")
        ax.grid(alpha=0.3)
    axes[0].legend(loc="upper right", fontsize=8)
    axes[0].set_title(f"Unitree Go2 (MuJoCo) - {method}")
    axes[-1].set_xlabel("time [s]")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    print(f"Saved plot to {path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", choices=sorted(PRESETS), default="mode2")
    ap.add_argument("--seconds", type=float, default=26.0, help="rollout length (paper: 26.0)")
    ap.add_argument("--viewer", action="store_true", help="show the MuJoCo passive viewer")
    ap.add_argument("--realtime", action="store_true", help="pace the viewer at wall-clock speed")
    ap.add_argument("--plot", type=Path, default=None, help="optional output PNG path")
    args = ap.parse_args()

    n_steps = int(round(args.seconds / 0.01))
    sim, plant, learner = build(args.method)
    adaptive = args.method != "fixed_nominal"
    print(f"Running '{args.method}' for {args.seconds:.1f} s ({n_steps} control steps)...")

    t0 = time.time()
    if args.viewer:
        import mujoco.viewer

        with mujoco.viewer.launch_passive(sim.model, sim.data) as viewer:
            viewer.cam.distance, viewer.cam.elevation, viewer.cam.azimuth = 1.6, -18.0, 135.0
            viewer.cam.lookat[:] = [0.05, 0.0, 0.25]
            log, fell_at = rollout(sim, plant, learner, adaptive, n_steps, viewer, args.realtime)
    else:
        log, fell_at = rollout(sim, plant, learner, adaptive, n_steps)
    print(f"Wall time: {time.time() - t0:.1f} s")

    summarize(log, fell_at)
    if args.plot is not None:
        save_plot(args.plot, log, args.method)


if __name__ == "__main__":
    main()
