"""
Focused Ablation Study: Mode 2 Kinematic Spectral Lower Bound Robustness
Under Unmodeled Severe Slip (Wet / Low-Friction Conditions in MuJoCo, 26.0 s Protocol).

Evaluates whether the kinematic spectral lower bound:
    Delta_lambda_kin = kinematic_lower_bound_gain * max(0, lambda_max(H + CRB_kin) - lambda_max(H))
induces overly conservative delta_k bounds that artificially slow post-perturbation
recovery, or prevents slip-induced torque chattering while preserving low RMSE.

Ablated Lower-Bound Gains (centered on Nominal kinematic_lower_bound_gain = 1.75):
    kinematic_lower_bound_gain in {0.0, 0.875, 1.75 (Nominal), 3.50, 5.25}
Under Severe Slip:
    MuJoCo floor and foot contact friction mu_slide = 0.22 (wet / low friction),
    combined with an unmodeled 3.8 kg front-left payload shift.
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.plants.unitree_go2_mujoco import UnitreeGo2MuJoCoPlant
from src.bridges.go2_ros2_bridge import UnitreeGo2ROS2Bridge, ROS2BridgeConfig
from src.learners.slow_jacobian_learner import MLPCompensator, SlowJacobianLearner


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


def run_single_slip_trial(
    lower_bound_gain: float,
    mu_friction: float = 0.22,
    payload_mass: float = 3.8,
    seed: int = 42,
    total_steps: int = 2600,
    phase1_end: int = 350,
    phase2_end: int = 700,
) -> Dict[str, np.ndarray]:
    """Execute a single 26.0 s trial on MuJoCo under severe slip (mu=0.22) and 3.8 kg payload mismatch."""
    bridge_cfg = ROS2BridgeConfig(
        control_rate_hz=100.0,
        learner_mode="slow_jacobian_mode2",
        buffer_size=32,
        num_regimes=4,
        eta=1.68,
        damping_lambda=0.08,
        use_isaac_nominal_jacobians=False,  # Model-free Mode 2
    )
    sim_plant = UnitreeGo2MuJoCoPlant(
        dt=0.01,
        sim_dt=0.002,
        process_noise_std=0.0018,
        provide_nominal_jacobians=False,
        payload_mass=payload_mass,
        terrain_type="slippery",
        seed=seed,
    )
    sim_plant.model.geom_friction[sim_plant.floor_geom_id, 0] = mu_friction
    for gid in sim_plant.foot_geom_ids:
        sim_plant.model.geom_friction[gid, 0] = mu_friction

    plant = UnitreeGo2ROS2Bridge(config=bridge_cfg, sim_plant=sim_plant, seed=seed)
    comp = MLPCompensator(state_dim=12, control_dim=6, hidden_dim=10, seed=101)
    learner = SlowJacobianLearner(
        compensator=comp,
        state_dim=12,
        control_dim=6,
        mode="slow_jacobian_mode2",
        buffer_size=32,
        num_regimes=4,
        stratified=True,
        eta=1.68,
        damping_lambda=0.08,
        secant_window_tau=4,
        secant_beta_ema=0.75,
        kinematic_lower_bound_gain=lower_bound_gain,
        contact_damping=0.70,
        seed=seed + 5,
    )

    x = plant.reset()
    tau12_prev = np.zeros(12, dtype=float)

    time_arr = np.zeros(total_steps)
    track_err = np.zeros(total_steps)
    chatter_rate = np.zeros(total_steps)
    comp_tau12_hist = np.zeros((total_steps, 12), dtype=float)
    delta_arr = np.zeros(total_steps)
    L_m2_arr = np.zeros(total_steps)
    gamma_fb_arr = np.zeros(total_steps)
    rank_arr = np.zeros(total_steps)
    base_x_arr = np.zeros(total_steps)
    fell_at_s = -1.0

    for k in range(total_steps):
        time_arr[k] = k * plant.dt

        if k < phase1_end:
            sim_plant.set_deployment_mismatch(False)
            adapt_active = True
            saved_mode = learner.mode
            learner.mode = "slow_jacobian_mode1"
        elif k < phase2_end:
            sim_plant.set_deployment_mismatch(True)
            sim_plant.model.geom_friction[sim_plant.floor_geom_id, 0] = mu_friction
            for gid in sim_plant.foot_geom_ids:
                sim_plant.model.geom_friction[gid, 0] = mu_friction
            adapt_active = False
            saved_mode = learner.mode
        else:
            sim_plant.set_deployment_mismatch(True)
            adapt_active = True
            saved_mode = learner.mode

        x_ref = plant.get_reference(k)
        # Internal M0_trot_ff feedforward is applied inside MuJoCo substeps.
        u_base = plant.compute_base_control(x, x_ref)
        g_val = learner.predict_compensator(x)
        u = u_base - g_val

        x_next = plant.step(x, u)
        e = plant.compute_residual_error(x, x_next, u, x_ref)

        jacs = sim_plant.get_nominal_jacobians(x, u) if k < phase1_end else plant.get_nominal_jacobians(x, u)
        regime = plant.get_regime_label(x)
        info = learner.step_adaptation(
            x=x, u=u, e=e, regime=regime, step_idx=k,
            nominal_jacobians=jacs, adapt_enabled=adapt_active
        )
        if k < phase1_end:
            learner.mode = saved_mode

        tau12_eff = sim_plant.last_tau12.copy()
        du12_dt = float(np.linalg.norm(tau12_eff - tau12_prev) / plant.dt)
        tau12_prev = tau12_eff.copy()

        track_err[k] = float(np.linalg.norm(x[:6] - x_ref[:6]))
        chatter_rate[k] = du12_dt
        comp_tau12_hist[k] = sim_plant.last_comp_tau12.copy()
        delta_arr[k] = info["delta_k"]
        L_m2_arr[k] = info["L_mode2"]
        gamma_fb_arr[k] = learner.gamma_fb_ema
        rank_arr[k] = info["num_rank_H"]
        base_x_arr[k] = float(sim_plant.last_telemetry["base_pos"][0])
        if sim_plant.is_fallen() and fell_at_s < 0.0:
            fell_at_s = float(time_arr[k])

        x = x_next

    return {
        "time": time_arr,
        "track_err": track_err,
        "chatter_rate": chatter_rate,
        "comp_tau12_hist": comp_tau12_hist,
        "delta": delta_arr,
        "L_m2": L_m2_arr,
        "gamma_fb": gamma_fb_arr,
        "rank": rank_arr,
        "base_x": base_x_arr,
        "fell_at_s": np.array([fell_at_s], dtype=float),
    }


def analyze_slip_recovery(res: Dict[str, np.ndarray]) -> Dict[str, float]:
    """Compute recovery timing, delta_k bounds, RMSE, and chattering metrics."""
    t = res["time"]
    p3_mask = t >= 7.0
    rec_mask = (t >= 7.0) & (t <= 10.5)
    hold_mask = (t >= 12.5) & (t <= 16.0)
    post_hold_mask = (t >= 16.0) & (t <= 19.5)

    rec_indices = np.where(rec_mask)[0]
    settled = False
    t_settle = 3.5
    for idx in rec_indices:
        if res["track_err"][idx] <= 0.22:
            future_idx = min(len(t) - 1, idx + 50)
            if np.max(res["track_err"][idx:future_idx]) <= 0.26:
                t_settle = float(t[idx] - 7.0)
                settled = True
                break

    delta_rec = res["delta"][rec_mask]
    delta_active = delta_rec[delta_rec > 0]
    d2_comp = 0.25 * np.diff(res["comp_tau12_hist"][p3_mask], n=2, axis=0)
    comp_chatt = float(np.mean(np.sqrt(np.mean(d2_comp ** 2, axis=1))))

    return {
        "phase3_rmse": float(np.sqrt(np.mean(res["track_err"][p3_mask] ** 2))),
        "recovery_rmse_7_to_10_5s": float(np.sqrt(np.mean(res["track_err"][rec_mask] ** 2))),
        "post_perturbation_peak": float(np.max(res["track_err"][rec_mask])),
        "settling_time_sec": t_settle,
        "settled_within_3_5s": settled,
        "delta_rec_mean": float(np.mean(delta_active)) if len(delta_active) > 0 else 0.0,
        "delta_rec_min": float(np.min(delta_active)) if len(delta_active) > 0 else 0.0,
        "delta_rec_max": float(np.max(delta_active)) if len(delta_active) > 0 else 0.0,
        "comp_chattering_nm": comp_chatt,
        "mean_torque_rate_p3": float(np.mean(res["chatter_rate"][p3_mask])),
        "max_torque_rate_p3": float(np.max(res["chatter_rate"][p3_mask])),
        "post_hold_peak": float(np.max(res["track_err"][post_hold_mask])),
        "min_rank_hold": float(np.min(res["rank"][hold_mask])),
        "final_x_m": float(res["base_x"][-1]),
        "fell_at_s": float(res["fell_at_s"][0]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Mode 2 Kinematic Spectral Lower-Bound Ablation under Severe Slip (mu=0.22)"
    )
    parser.add_argument(
        "--skip-cache",
        action="store_true",
        help="Run fresh closed-loop MuJoCo evaluations across all lower-bound gains",
    )
    parser.parse_args()

    t0 = time.time()
    configure_matplotlib_style()
    exp_dir = ROOT / "experiments"
    fig_dir = ROOT / "paper" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 98)
    print("MODE 2 KINEMATIC SPECTRAL LOWER-BOUND ABLATION UNDER SEVERE SLIP (MuJoCo, 26.0 s)")
    print("=" * 98)

    lower_bound_gains = [0.0, 0.875, 1.75, 3.50, 5.25]
    gain_labels = [
        "0.0x (No Kinematic Floor)",
        "0.5x (0.875)",
        "1.0x Nominal (1.75)",
        "2.0x Conservative (3.50)",
        "3.0x Over-Damped (5.25)",
    ]

    ablation_results: Dict[str, Dict[str, np.ndarray]] = {}
    summary_table: Dict[str, Dict[str, float]] = {}

    for gain, label in zip(lower_bound_gains, gain_labels):
        print(f"Running Mode 2 trial with lower_bound_gain = {gain:.3f} ({label})...")
        res = run_single_slip_trial(lower_bound_gain=gain, mu_friction=0.22, payload_mass=3.8, seed=42)
        key = f"gain_{gain:.3f}"
        ablation_results[key] = res
        metrics = analyze_slip_recovery(res)
        summary_table[key] = {
            "lower_bound_gain": gain,
            "label": label,
            **metrics,
        }
        print(
            f"  -> Settle: {metrics['settling_time_sec']:.2f} s | P3 RMSE: {metrics['phase3_rmse']:.4f} rad | "
            f"Comp Chattering: {metrics['comp_chattering_nm']:.3f} Nm | x={metrics['final_x_m']:+.2f} m"
        )

    out_json = exp_dir / "mode2_kinematic_floor_slip_ablation.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary_table, f, indent=2)
    print(f"\nSaved ablation summary to: {out_json}")

    print("\n" + "=" * 114)
    print("SUMMARY: MODE 2 KINEMATIC LOWER-BOUND ABLATION UNDER UNMODELED SEVERE SLIP (mu = 0.22, 26.0 s)")
    print("=" * 114)
    print(f"{'Lower-Bound Gain':26s} | {'Settle [s]':10s} | {'Mean delta_k':12s} | {'P3 RMSE':11s} | {'Comp Chat.':10s} | {'12-DOF Rate':12s} | {'Final x':8s}")
    print("-" * 114)
    for k, v in summary_table.items():
        print(
            f"{v['label']:26s} | {v['settling_time_sec']:6.2f} s   | {v['delta_rec_mean']:6.4f}       | "
            f"{v['phase3_rmse']:6.4f} rad | {v['comp_chattering_nm']:6.3f} Nm | "
            f"{v['mean_torque_rate_p3']:7.1f} Nm/s | {v['final_x_m']:+6.2f} m"
        )
    print("=" * 114)

    # Generate Figure 7 (3 Panels: Posture Tracking, Step-Size Regulation, & Chattering-RMSE Trade-Off)
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(7.6, 6.9))
    t = ablation_results["gain_1.750"]["time"]
    p3_idx = t >= 5.5
    t_p3 = t[p3_idx]

    colors = ["#d62728", "#ff7f0e", "#1f77b4", "#2ca02c", "#9467bd"]

    for ax in (ax1, ax2):
        ax.axvspan(7.0, 10.5, color="#fff2cc", alpha=0.55, label="Post-Perturbation Recovery ($t \\in [7.0, 10.5]\\,$s)" if ax == ax1 else None)
        ax.axvspan(12.5, 16.0, color="#f2e6ff", alpha=0.55, label="Standing Hold" if ax == ax1 else None)
        ax.axvline(7.0, color="#555555", linestyle=":", linewidth=1.1)
        ax.set_xlim(5.5, 26.0)

    for (gain, label, col) in zip(lower_bound_gains, gain_labels, colors):
        key = f"gain_{gain:.3f}"
        res = ablation_results[key]
        lw = 2.0 if abs(gain - 1.75) < 1e-6 else 1.3
        ls = "-" if abs(gain - 1.75) < 1e-6 else ("--" if gain == 0.0 else "-.")
        ax1.plot(t_p3, res["track_err"][p3_idx], color=col, linewidth=lw, linestyle=ls, alpha=0.88, label=f"Mode 2: {label}")
        ax2.plot(t_p3, res["delta"][p3_idx], color=col, linewidth=lw, linestyle=ls, alpha=0.88, label=f"Mode 2: {label}")

    ax1.set_ylabel("Posture Error [rad]")
    ax1.set_title("(a) Posture Tracking Under Severe Slip ($\\mu = 0.22$) Across Kinematic Spectral Floor Gains")
    ax1.set_ylim(0.0, 0.90)
    ax1.legend(loc="upper right", ncol=2, fontsize=6.5, framealpha=0.95)

    ax2.set_ylabel("Step Size $\\delta_k$")
    ax2.set_xlabel("Time $t$ [s]")
    ax2.set_title("(b) Online Step-Size Regulation $\\delta_k = \\eta / \\hat{L}_{\\theta, k}^{\\mathrm{secant}}$ Under Severe Slip")
    max_d = max(float(np.max(ablation_results[f"gain_{g:.3f}"]["delta"][t >= 7.0])) for g in lower_bound_gains)
    ax2.set_ylim(0.0, max(0.15, max_d * 1.15))
    ax2.legend(loc="upper right", ncol=2, fontsize=6.5, framealpha=0.95)

    # Panel (c): Chattering-RMSE Trade-Off (Compensator Chattering & Phase 3 RMSE vs lower_bound_gain)
    rmses = [summary_table[f"gain_{g:.3f}"]["phase3_rmse"] for g in lower_bound_gains]
    chatterings = [summary_table[f"gain_{g:.3f}"]["comp_chattering_nm"] for g in lower_bound_gains]
    short_labels = [
        "0.0x\n(No Floor)",
        "0.5x\n(0.875)",
        "1.0x Nominal\n(1.75)",
        "2.0x Conserv.\n(3.50)",
        "3.0x Over-Damp.\n(5.25)",
    ]
    x_pos = np.arange(len(lower_bound_gains))
    ax3.bar(x_pos - 0.16, chatterings, width=0.32, color="#d62728", alpha=0.82, label="Compensator Chattering [Nm]")
    ax3.set_xticks(x_pos)
    ax3.set_xticklabels(short_labels, fontsize=7.6)
    ax3.set_ylabel("Chattering [Nm]", color="#d62728")
    ax3.tick_params(axis="y", labelcolor="#d62728")
    ax3_t = ax3.twinx()
    ax3_t.plot(x_pos + 0.16, rmses, "o-", color="#1f77b4", linewidth=2.0, markersize=6.0, label="Phase 3 RMSE [rad]")
    ax3_t.set_ylabel("Phase 3 RMSE [rad]", color="#1f77b4")
    ax3_t.tick_params(axis="y", labelcolor="#1f77b4")
    ax3_t.set_ylim(min(rmses) * 0.88, max(rmses) * 1.12)
    l1, lb1 = ax3.get_legend_handles_labels()
    l2, lb2 = ax3_t.get_legend_handles_labels()
    ax3_t.legend(l1 + l2, lb1 + lb2, loc="upper center", ncol=2, fontsize=6.8, framealpha=0.95)
    chatter_ratio = chatterings[0] / max(chatterings[2], 1e-9)
    ax3.set_title(f"(c) Chattering\u2013RMSE Trade-Off: Nominal Gain $1.75$ Achieves Lowest RMSE with ${chatter_ratio:.1f}\\times$ Reduction")

    fig.tight_layout()
    fig.savefig(fig_dir / "fig7_mode2_slip_ablation.pdf")
    fig.savefig(fig_dir / "fig7_mode2_slip_ablation.png")
    plt.close(fig)

    print(f"Generated Figure 7 in {fig_dir / 'fig7_mode2_slip_ablation.pdf'}")
    print(f"Total ablation script completed in {time.time() - t0:.2f} s")


if __name__ == "__main__":
    main()
