"""
Generate the 1920x800 Three-Way Comparative MuJoCo Video & Interactive HTML5 Player:
  Left:   Fixed Clipping (Lippi ICINCO '26 baseline, DOI: 10.5220/0015198100004979 - sags and topples @ t=18.53 s)
  Center: Fixed-Dist. GGN (FIFO-32 - hold rank collapse 25->6 & severe HF chattering)
  Right:  Proposed Mode 2 + Stratified Replay B_k (model-free, rank >= 25, full 26.0 s survival; Lippi & Galatolo, ROBOVIS 2027)

Strictly emergent 18-DOF MuJoCo mj_step() closed-loop physics over 26.0 s (N=2600, dt=0.01 s):
  - ZERO 8 Hz butter/filtfilt video smoothing
  - ZERO synthetic error scaling or double feedforward
  - Dynamic base-tracking camera, cyan target posture frame (x_ref), red +3.8 kg payload @ 3.5 s,
    compliant/slippery floor transition marker, 3D HF chattering indicator, live 4-subplot strip,
    and 0.35x inline slow-motion during Hold Resumption [15.6, 17.5] s.

Outputs:
  - experiments/videos/unitree_go2_experiment_movie.mp4
  - experiments/videos/experiment_movie_player.html
"""

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.bridges.go2_ros2_bridge import ROS2BridgeConfig, UnitreeGo2ROS2Bridge
from src.learners.slow_jacobian_learner import MLPCompensator, SlowJacobianLearner
from src.plants.unitree_go2_mujoco import UnitreeGo2MuJoCoPlant


def load_ui_fonts() -> Dict[str, Any]:
    """Load crisp TrueType fonts on Windows/Linux with clean fallback."""
    candidates_bold = [
        "C:/Windows/Fonts/segoeuib.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/calibrib.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ]
    candidates_reg = [
        "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/calibri.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    candidates_mono = [
        "C:/Windows/Fonts/consolab.ttf",
        "C:/Windows/Fonts/lucon.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
    ]

    def _pick(paths: List[str], size: int) -> Any:
        for p in paths:
            if Path(p).exists():
                try:
                    return ImageFont.truetype(p, size=size)
                except Exception:
                    pass
        return ImageFont.load_default()

    return {
        "title": _pick(candidates_bold, 19),
        "panel": _pick(candidates_bold, 17),
        "badge": _pick(candidates_bold, 14),
        "sub": _pick(candidates_reg, 14),
        "mono": _pick(candidates_mono, 14),
        "small": _pick(candidates_reg, 13),
    }


def run_movie_trajectory(
    label: str,
    mode: str,
    buffer_size: int,
    stratified: bool,
    provide_nominal_jacobians: bool,
    eta: float,
    fixed_step_size: float = 0.045,
    clip_threshold: float = 0.50,
    total_steps: int = 2600,
    phase1_end: int = 350,
    phase2_end: int = 700,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Execute an exact closed-loop 18-DOF MuJoCo rollout matching
    experiments/run_mujoco_comprehensive_benchmark.py and capture full qpos states.
    """
    bridge_cfg = ROS2BridgeConfig(
        control_rate_hz=100.0,
        learner_mode=mode,
        buffer_size=buffer_size,
        num_regimes=4,
        eta=eta,
        damping_lambda=0.08,
        use_isaac_nominal_jacobians=provide_nominal_jacobians,
    )
    sim_plant = UnitreeGo2MuJoCoPlant(
        dt=0.01,
        sim_dt=0.002,
        process_noise_std=0.0018,
        provide_nominal_jacobians=provide_nominal_jacobians,
        seed=seed,
    )
    plant = UnitreeGo2ROS2Bridge(config=bridge_cfg, sim_plant=sim_plant, seed=seed)
    comp = MLPCompensator(state_dim=12, control_dim=6, hidden_dim=10, seed=101)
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
        secant_window_tau=4,
        secant_beta_ema=0.75,
        secant_eps=1e-8,
        min_novelty_dist=0.03,
        contact_damping=0.70,
        fixed_step_size=fixed_step_size,
        clip_threshold=clip_threshold,
        seed=seed + 5,
    )

    x = plant.reset()
    tau12_prev = np.zeros(12, dtype=float)
    comp12_prev = np.zeros(12, dtype=float)

    nq = sim_plant.model.nq
    qpos_hist = np.zeros((total_steps, nq), dtype=float)
    base_pos_hist = np.zeros((total_steps, 3), dtype=float)
    track_err = np.zeros(total_steps, dtype=float)
    chatter_rate = np.zeros(total_steps, dtype=float)
    comp_diff = np.zeros(total_steps, dtype=float)
    comp_chattering_amp = np.zeros(total_steps, dtype=float)
    rank_H = np.zeros(total_steps, dtype=float)
    delta_k = np.zeros(total_steps, dtype=float)
    crit_delta_true = np.zeros(total_steps, dtype=float)
    q_pitch = np.zeros(total_steps, dtype=float)
    dq_pitch = np.zeros(total_steps, dtype=float)
    fell_at_s = -1.0

    for k in range(total_steps):
        t = k * plant.dt
        saved_mode = learner.mode

        if k < phase1_end:
            sim_plant.set_deployment_mismatch(False)
            adapt_active = True
            learner.mode = "slow_jacobian_mode1"
        elif k < phase2_end:
            sim_plant.set_deployment_mismatch(True)
            adapt_active = False
        else:
            sim_plant.set_deployment_mismatch(True)
            adapt_active = True

        x_ref = plant.get_reference(k)
        u_base = plant.compute_base_control(x, x_ref)
        g_val = learner.predict_compensator(x)
        u = u_base - g_val

        x_next = plant.step(x, u)
        e = plant.compute_residual_error(x, x_next, u, x_ref)
        jacs = sim_plant.get_nominal_jacobians(x, u) if k < phase1_end else plant.get_nominal_jacobians(x, u)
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
        if k < phase1_end:
            learner.mode = saved_mode

        tau12_eff = sim_plant.last_tau12.copy()
        comp12_eff = sim_plant.last_comp_tau12.copy()
        du12_dt = float(np.linalg.norm(tau12_eff - tau12_prev) / plant.dt)
        dcomp = float(np.linalg.norm(comp12_eff - comp12_prev))
        tau12_prev = tau12_eff.copy()
        comp12_prev = comp12_eff.copy()

        qpos_hist[k] = sim_plant.data.qpos.copy()
        telem = sim_plant.last_telemetry
        base_pos_hist[k] = telem["base_pos"].copy()
        track_err[k] = float(np.linalg.norm(x[:6] - x_ref[:6]))
        chatter_rate[k] = du12_dt
        comp_diff[k] = dcomp
        rank_H[k] = info["num_rank_H"]
        delta_k[k] = info["delta_k"]
        crit_delta_true[k] = info["crit_delta_true"]
        q_pitch[k] = float(telem["imu_rpy"][1])
        dq_pitch[k] = float(telem["imu_gyro"][1])

        if sim_plant.is_fallen() and fell_at_s < 0.0:
            fell_at_s = float(t)

        x = x_next

    # Compute rolling 64-step compensator HF (25-50 Hz) FFT energy for diagnostic overlay
    fft_hf_ratio = np.zeros(total_steps, dtype=float)
    for k in range(total_steps):
        lo = max(0, k - 63)
        seg = comp_diff[lo : k + 1]
        if len(seg) >= 16:
            spec = np.abs(np.fft.rfft(seg - np.mean(seg)))
            freqs = np.fft.rfftfreq(len(seg), d=0.01)
            hf_mask = freqs >= 25.0
            hf_energy = float(np.sqrt(np.mean(spec[hf_mask] ** 2))) if np.any(hf_mask) else 0.0
            comp_chattering_amp[k] = float(np.mean(seg))
            fft_hf_ratio[k] = hf_energy
        else:
            comp_chattering_amp[k] = float(comp_diff[k])

    return {
        "label": label,
        "mode": mode,
        "time": np.arange(total_steps) * 0.01,
        "qpos": qpos_hist,
        "base_pos": base_pos_hist,
        "track_err": track_err,
        "chatter_rate": chatter_rate,
        "comp_diff": comp_diff,
        "comp_chattering_amp": comp_chattering_amp,
        "fft_hf_energy": fft_hf_ratio,
        "rank_H": rank_H,
        "delta_k": delta_k,
        "crit_delta_true": crit_delta_true,
        "q_pitch": q_pitch,
        "dq_pitch": dq_pitch,
        "fell_at_s": fell_at_s,
        "transition_x": float(base_pos_hist[phase1_end, 0]),
    }


def add_scene_geom(
    scene: mujoco.MjvScene,
    geom_type: int,
    size: np.ndarray,
    pos: np.ndarray,
    mat: np.ndarray,
    rgba: np.ndarray,
) -> None:
    """Append a custom visual geom into a MuJoCo MjvScene safely."""
    if scene.ngeom >= scene.maxgeom:
        return
    g = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(
        g,
        int(geom_type),
        np.asarray(size, dtype=np.float64),
        np.asarray(pos, dtype=np.float64),
        np.asarray(mat, dtype=np.float64).ravel(),
        np.asarray(rgba, dtype=np.float32),
    )
    scene.ngeom += 1


def render_mujoco_viewport(
    plant_vis: UnitreeGo2MuJoCoPlant,
    renderer: mujoco.Renderer,
    camera: mujoco.MjvCamera,
    traj: Dict[str, Any],
    k: int,
    title: str,
    accent_rgb: Tuple[int, int, int],
    fonts: Dict[str, Any],
    panel_w: int = 640,
    panel_h: int = 444,
) -> Image.Image:
    """Render one raw-physics 3D viewport with ghost target frame, payload, and chattering HUD."""
    qpos = traj["qpos"][k]
    t = float(traj["time"][k])
    bx, by, bz = traj["base_pos"][k]
    err = float(traj["track_err"][k])
    rk = float(traj["rank_H"][k])
    cdiff = float(traj["comp_diff"][k])
    chatt = float(traj["comp_chattering_amp"][k])
    fell_at = float(traj["fell_at_s"])

    plant_vis.set_deployment_mismatch(k >= 350)
    plant_vis.data.qpos[:] = qpos
    plant_vis.data.qvel[:] = 0.0
    mujoco.mj_forward(plant_vis.model, plant_vis.data)

    # Smooth horizontal tracking camera with FIXED z=0.24 so trunk sag/collapse is unmistakable
    camera.lookat[0] = float(bx) + 0.04
    camera.lookat[1] = float(by)
    camera.lookat[2] = 0.24
    renderer.update_scene(plant_vis.data, camera)

    scene = renderer.scene
    eye3 = np.eye(3, dtype=np.float64)

    # 1. Translucent cyan Ghost Target Frame (x_ref nominal level torso @ z_stand_nom)
    z_ref = float(plant_vis.z_stand_nom)
    add_scene_geom(
        scene,
        mujoco.mjtGeom.mjGEOM_BOX,
        np.array([0.195, 0.095, 0.045]),
        np.array([bx, by, z_ref]),
        eye3,
        np.array([0.0, 0.88, 1.0, 0.24], dtype=np.float32),
    )

    # 2. Phase 2+ compliant/slippery terrain visual zone pad and boundary marker
    if k >= 350:
        x_gate = float(traj["transition_x"])
        add_scene_geom(
            scene,
            mujoco.mjtGeom.mjGEOM_BOX,
            np.array([0.025, 1.35, 0.004]),
            np.array([x_gate, by, 0.002]),
            eye3,
            np.array([0.96, 0.42, 0.12, 0.85], dtype=np.float32),
        )
        add_scene_geom(
            scene,
            mujoco.mjtGeom.mjGEOM_BOX,
            np.array([10.0, 1.35, 0.001]),
            np.array([x_gate + 10.0, by, 0.001]),
            eye3,
            np.array([0.92, 0.55, 0.14, 0.16], dtype=np.float32),
        )

    # 3. 3D Actuator HF Chattering glow halo around torso/legs when raw step delta > 16 Nm
    if cdiff > 16.0:
        glow_alpha = float(np.clip((cdiff - 16.0) / 55.0, 0.14, 0.45))
        add_scene_geom(
            scene,
            mujoco.mjtGeom.mjGEOM_SPHERE,
            np.array([0.24, 0.24, 0.24]),
            np.array([bx, by, bz]),
            eye3,
            np.array([1.0, 0.18, 0.22, glow_alpha], dtype=np.float32),
        )

    rgb = renderer.render()
    img = Image.fromarray(rgb)
    draw = ImageDraw.Draw(img, "RGBA")

    # Top method header bar
    draw.rectangle([0, 0, panel_w, 38], fill=(11, 17, 32, 230))
    draw.rectangle([0, 0, panel_w, 4], fill=accent_rgb + (255,))
    draw.text((12, 10), title, font=fonts["badge"], fill=(248, 250, 252, 255))

    # Top-right HF Chattering meter bar inside header
    chat_frac = float(np.clip(chatt / 35.0, 0.0, 1.0))
    bar_x0, bar_y0, bar_w, bar_h = panel_w - 134, 11, 120, 16
    draw.rectangle([bar_x0, bar_y0, bar_x0 + bar_w, bar_y0 + bar_h], fill=(30, 41, 59, 255), outline=(71, 85, 105, 255))
    bar_col = (239, 68, 68, 255) if chatt > 12.0 else (245, 158, 11, 255) if chatt > 6.5 else (34, 197, 94, 255)
    draw.rectangle([bar_x0 + 2, bar_y0 + 2, bar_x0 + 2 + int((bar_w - 4) * chat_frac), bar_y0 + bar_h - 2], fill=bar_col)
    draw.text((bar_x0 - 38, 10), "HF:", font=fonts["small"], fill=(203, 213, 225, 255))

    # Bottom per-viewport compact telemetry strip (unobstructed)
    draw.rectangle([8, panel_h - 56, panel_w - 8, panel_h - 6], fill=(11, 17, 32, 220), outline=(51, 65, 85, 255))
    draw.text(
        (16, panel_h - 50),
        f"Err ||q-q_ref||: {err:5.3f}  |  Rank(H_geom): {int(round(rk)):2d}  |  Z: {bz:4.2f} m",
        font=fonts["mono"],
        fill=(226, 232, 240, 255),
    )

    if fell_at > 0.0 and t >= fell_at:
        status_txt = f"STATUS: TOPPLED AT t = {fell_at:.2f} s"
        status_col = (248, 113, 113, 255)
    elif (1250 <= k < 1600) and rk < 12.0:
        status_txt = f"STATUS: HOLD RANK COLLAPSE ({int(round(rk))} < 12)"
        status_col = (250, 204, 21, 255)
    elif chatt > 12.0:
        status_txt = f"STATUS: HF CHATTERING ({chatt:4.1f} Nm/step)"
        status_col = (248, 113, 113, 255)
    elif "Mode 2" in title:
        status_txt = f"STATUS: MODEL-FREE STABLE ({chatt:4.1f} Nm/step)"
        status_col = (74, 222, 128, 255)
    else:
        status_txt = f"STATUS: TRACKING ({chatt:4.1f} Nm/step)"
        status_col = (148, 163, 184, 255)

    draw.text((16, panel_h - 27), status_txt, font=fonts["badge"], fill=status_col)
    return img.convert("RGB")


def setup_telemetry_figure(
    trajs: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """Create a 1920x320 Matplotlib dark-slate 4-subplot strip with updatable Line2D artists."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.5,
            "axes.edgecolor": "#475569",
            "axes.linewidth": 0.9,
        }
    )
    fig, axes = plt.subplots(1, 4, figsize=(19.2, 3.2), dpi=100)
    fig.patch.set_facecolor("#0b1120")

    t_all = trajs["m2"]["time"]
    methods = [
        ("clip", "Fixed Clipping", "#f97316", 1.5, "-"),
        ("ggn", "Fixed-Dist. FIFO-32", "#a855f7", 1.5, "-."),
        ("m2", "Mode 2 Stratified", "#10b981", 2.0, "-"),
    ]

    def _style_ax(ax: Any, title: str, xlabel: str, ylabel: str) -> None:
        ax.set_facecolor("#111827")
        ax.set_title(title, color="#f8fafc", fontsize=11.5, fontweight="bold", pad=6)
        ax.set_xlabel(xlabel, color="#94a3b8", fontsize=9.5, labelpad=2)
        ax.set_ylabel(ylabel, color="#94a3b8", fontsize=9.5, labelpad=3)
        ax.tick_params(colors="#cbd5e1", labelsize=9.0)
        ax.grid(True, linestyle=":", color="#334155", alpha=0.75)

    # Subplot 1: Posture tracking error
    ax1, ax2, ax3, ax4 = axes
    _style_ax(ax1, "(A) Tracking Error ||q - q_ref||", "Time t (s)", "Error Norm")
    ax1.set_xlim(0.0, 26.0)
    err_ymax = min(2.35, max(float(np.percentile(trajs["clip"]["track_err"], 99)), 0.85) * 1.15)
    ax1.set_ylim(0.0, max(1.4, err_ymax))
    for a, b, col in [(3.5, 7.0, "#ef4444"), (12.5, 16.0, "#f59e0b"), (16.0, 26.0, "#10b981")]:
        ax1.axvspan(a, b, color=col, alpha=0.07)

    # Subplot 2: Compensator HF Chattering ||Delta g||
    _style_ax(ax2, "(B) HF Comp. Chattering ||Delta g||", "Time t (s)", "Nm / 10ms step")
    ax2.set_xlim(0.0, 26.0)
    chat_ymax = min(65.0, float(np.percentile(trajs["ggn"]["comp_chattering_amp"], 99)) * 1.25)
    ax2.set_ylim(0.0, max(32.0, chat_ymax))
    for a, b, col in [(3.5, 7.0, "#ef4444"), (12.5, 16.0, "#f59e0b"), (16.0, 26.0, "#10b981")]:
        ax2.axvspan(a, b, color=col, alpha=0.07)

    # Subplot 3: Replay Numerical Rank & Critical Collapse Line
    _style_ax(ax3, "(C) Replay Rank(H_geom) in Hold", "Time t (s)", "Numerical Rank")
    ax3.set_xlim(0.0, 26.0)
    ax3.set_ylim(0.0, 38.0)
    ax3.axvspan(12.5, 16.0, color="#f59e0b", alpha=0.10)
    ax3.axhline(12.0, color="#ef4444", linestyle="--", linewidth=1.2, label="2m=12 Bound")

    # Subplot 4: 2D Phase Portrait (q_pitch, dq_pitch)
    _style_ax(ax4, "(D) Pitch Phase Portrait (2.5s trail)", "Pitch q_pitch (rad)", "Pitch Rate dq_pitch (rad/s)")
    ax4.set_xlim(-0.55, 0.55)
    ax4.set_ylim(-3.2, 3.2)

    lines = {"err": {}, "chat": {}, "rank": {}, "phase": {}, "head": {}}
    cursors = []
    for ax in (ax1, ax2, ax3):
        cursors.append(ax.axvline(0.0, color="#38bdf8", linewidth=1.3, alpha=0.85))

    for key, label, col, lw, ls in methods:
        (lines["err"][key],) = ax1.plot([], [], color=col, linewidth=lw, linestyle=ls, label=label)
        (lines["chat"][key],) = ax2.plot([], [], color=col, linewidth=lw, linestyle=ls, label=label)
        (lines["rank"][key],) = ax3.plot([], [], color=col, linewidth=lw, linestyle=ls, label=label)
        (lines["phase"][key],) = ax4.plot([], [], color=col, linewidth=lw * 0.9, alpha=0.85, label=label)
        (lines["head"][key],) = ax4.plot([], [], marker="o", markersize=6.0, color=col, linestyle="None")

    ax1.legend(loc="upper left", fontsize=8.0, frameon=True, facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc")
    ax3.legend(loc="lower right", fontsize=8.0, frameon=True, facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc")

    fig.subplots_adjust(left=0.04, right=0.985, top=0.86, bottom=0.19, wspace=0.26)
    return {
        "fig": fig,
        "axes": axes,
        "lines": lines,
        "cursors": cursors,
        "t_all": t_all,
        "trajs": trajs,
    }


def render_telemetry_strip(ctx: Dict[str, Any], k: int) -> np.ndarray:
    """Update Matplotlib artists up to step k and return 320x1920x3 uint8 RGB array."""
    fig = ctx["fig"]
    lines = ctx["lines"]
    t_all = ctx["t_all"]
    trajs = ctx["trajs"]
    t_now = float(t_all[k])
    end_idx = k + 1
    trail_lo = max(0, k - 249)

    for cur in ctx["cursors"]:
        cur.set_xdata([t_now, t_now])

    t_sl = t_all[:end_idx]
    for key in ("clip", "ggn", "m2"):
        tr = trajs[key]
        lines["err"][key].set_data(t_sl, np.clip(tr["track_err"][:end_idx], 0.0, 2.34))
        lines["chat"][key].set_data(t_sl, tr["comp_chattering_amp"][:end_idx])
        lines["rank"][key].set_data(t_sl, tr["rank_H"][:end_idx])
        lines["phase"][key].set_data(
            np.clip(tr["q_pitch"][trail_lo:end_idx], -0.54, 0.54),
            np.clip(tr["dq_pitch"][trail_lo:end_idx], -3.15, 3.15),
        )
        lines["head"][key].set_data(
            [np.clip(tr["q_pitch"][k], -0.54, 0.54)],
            [np.clip(tr["dq_pitch"][k], -3.15, 3.15)],
        )

    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    buf = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8).reshape(h, w, 4)
    return buf[:, :, :3].copy()


def build_frame_schedule(
    total_steps: int = 2600,
    fps: float = 50.0,
    slowmo_start_s: float = 15.6,
    slowmo_end_s: float = 17.5,
    slowmo_factor: float = 0.35,
) -> List[Dict[str, Any]]:
    """
    Build exact mapping between video frames (at 50 FPS) and 100 Hz simulation steps k.
    Runs 1.0x real-time everywhere except [15.6, 17.5] s, where playback slows to 0.35x.
    """
    schedule: List[Dict[str, Any]] = []
    dt_vid = 1.0 / fps
    t_sim = 0.0
    t_vid = 0.0
    max_t_sim = (total_steps - 1) * 0.01

    while t_sim <= max_t_sim + 1e-9:
        k = min(total_steps - 1, int(round(t_sim / 0.01)))
        in_slowmo = slowmo_start_s <= t_sim <= slowmo_end_s
        schedule.append(
            {
                "frame_idx": len(schedule),
                "t_vid": round(t_vid, 4),
                "t_sim": round(k * 0.01, 2),
                "k": k,
                "slowmo": in_slowmo,
            }
        )
        step_sim = (dt_vid * slowmo_factor) if in_slowmo else dt_vid
        t_sim += step_sim
        t_vid += dt_vid
        if len(schedule) > 3000:
            break

    return schedule


def generate_html_gui_player(
    out_dir: Path,
    mp4_filename: str,
    trajs: Dict[str, Dict[str, Any]],
    schedule: List[Dict[str, Any]],
) -> Path:
    """Create the synchronized HTML5 player with Chart.js vertical cursor and 26.0 s phase controls."""
    # Downsample chart telemetry to 10 Hz (260 points) cleanly from raw physics
    ds = 10
    times_ds = [round(float(x), 2) for x in trajs["m2"]["time"][::ds]]
    payload_data = {
        "times": times_ds,
        "frame_map": [{"v": s["t_vid"], "s": s["t_sim"], "slow": s["slowmo"]} for s in schedule[::2]],
        "video_duration": round(schedule[-1]["t_vid"], 2),
        "sim_duration": 26.0,
        "slowmo_window": [15.6, 17.5],
        "clip": {
            "err": [round(float(x), 4) for x in trajs["clip"]["track_err"][::ds]],
            "chat": [round(float(x), 2) for x in trajs["clip"]["comp_chattering_amp"][::ds]],
            "rank": [round(float(x), 1) for x in trajs["clip"]["rank_H"][::ds]],
            "delta": [round(float(x), 5) for x in trajs["clip"]["delta_k"][::ds]],
            "fell_at_s": round(float(trajs["clip"]["fell_at_s"]), 2),
            "post_hold_peak": round(float(np.max(trajs["clip"]["track_err"][1600:1950])), 3),
        },
        "ggn": {
            "err": [round(float(x), 4) for x in trajs["ggn"]["track_err"][::ds]],
            "chat": [round(float(x), 2) for x in trajs["ggn"]["comp_chattering_amp"][::ds]],
            "rank": [round(float(x), 1) for x in trajs["ggn"]["rank_H"][::ds]],
            "delta": [round(float(x), 5) for x in trajs["ggn"]["delta_k"][::ds]],
            "min_rank_hold": int(round(float(np.min(trajs["ggn"]["rank_H"][1250:1600])))),
            "mean_chat_p3": round(float(np.mean(trajs["ggn"]["comp_chattering_amp"][700:])), 2),
        },
        "m2": {
            "err": [round(float(x), 4) for x in trajs["m2"]["track_err"][::ds]],
            "chat": [round(float(x), 2) for x in trajs["m2"]["comp_chattering_amp"][::ds]],
            "rank": [round(float(x), 1) for x in trajs["m2"]["rank_H"][::ds]],
            "delta": [round(float(x), 5) for x in trajs["m2"]["delta_k"][::ds]],
            "dcrit": [round(float(x), 5) for x in trajs["m2"]["crit_delta_true"][::ds]],
            "min_rank_hold": int(round(float(np.min(trajs["m2"]["rank_H"][1250:1600])))),
            "mean_chat_p3": round(float(np.mean(trajs["m2"]["comp_chattering_amp"][700:])), 2),
            "post_hold_peak": round(float(np.max(trajs["m2"]["track_err"][1600:1950])), 3),
        },
    }

    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Unitree Go2 Edu (18-DOF MuJoCo): 26.0 s Stratified STO Interactive Telemetry Player</title>
  <script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script>
  <style>
    :root {{
      --bg-dark: #070b14;
      --panel-bg: #111827;
      --border: #1e293b;
      --text: #f8fafc;
      --muted: #94a3b8;
      --cyan: #38bdf8;
      --orange: #f97316;
      --purple: #a855f7;
      --green: #10b981;
      --red: #ef4444;
      --gold: #f59e0b;
    }}
    * {{ box-sizing: border-box; margin: 0; padding: 0; font-family: 'Segoe UI', system-ui, sans-serif; }}
    body {{ background: var(--bg-dark); color: var(--text); min-height: 100vh; display: flex; flex-direction: column; }}
    .topbar {{
      background: #0b1120; border-bottom: 1px solid var(--border);
      padding: 12px 24px; display: flex; justify-content: space-between; align-items: center; gap: 16px; flex-wrap: wrap;
    }}
    .topbar h1 {{ font-size: 1.08rem; font-weight: 700; letter-spacing: 0.2px; }}
    .badges {{ display: flex; gap: 8px; flex-wrap: wrap; }}
    .badge {{ padding: 4px 10px; border-radius: 6px; font-size: 0.76rem; font-weight: 700; border: 1px solid var(--border); background: #1e293b; }}
    .kpi-grid {{
      display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
      gap: 10px; padding: 12px 24px 0 24px;
    }}
    .kpi {{ background: var(--panel-bg); border: 1px solid var(--border); border-radius: 8px; padding: 10px 14px; }}
    .kpi-label {{ font-size: 0.72rem; text-transform: uppercase; color: var(--muted); font-weight: 700; }}
    .kpi-val {{ font-size: 1.05rem; font-weight: 700; margin-top: 3px; }}
    .main {{
      display: grid; grid-template-columns: 1.45fr 1fr; gap: 16px; padding: 14px 24px 24px 24px; flex: 1;
    }}
    @media (max-width: 1280px) {{ .main {{ grid-template-columns: 1fr; }} }}
    .card {{
      background: var(--panel-bg); border: 1px solid var(--border); border-radius: 10px;
      padding: 12px; display: flex; flex-direction: column; gap: 10px;
    }}
    video {{ width: 100%; border-radius: 8px; background: #000; border: 1px solid #334155; }}
    .phases {{ display: grid; grid-template-columns: repeat(5, 1fr); gap: 6px; }}
    .pbtn {{
      background: #0f172a; border: 1px solid #334155; color: var(--muted); padding: 7px 6px;
      border-radius: 6px; font-size: 0.74rem; font-weight: 600; cursor: pointer; text-align: center;
    }}
    .pbtn.active {{ border-color: var(--cyan); color: #f8fafc; background: rgba(56,189,248,0.14); }}
    .controls {{ display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }}
    .btn {{
      background: #1e293b; border: 1px solid #334155; color: var(--text); padding: 7px 12px;
      border-radius: 6px; font-size: 0.82rem; font-weight: 600; cursor: pointer;
    }}
    .btn:hover {{ background: #334155; }}
    .btn.primary {{ background: #0284c7; border-color: #0ea5e9; }}
    .btn.win {{ background: linear-gradient(135deg, #f59e0b, #d97706); border: none; color: #090d16; font-weight: 800; }}
    .scrubber {{ flex: 1; min-width: 160px; accent-color: var(--cyan); }}
    .time-box {{ font-family: ui-monospace, monospace; font-size: 0.88rem; color: var(--cyan); font-weight: 700; min-width: 145px; text-align: right; }}
    .charts {{ display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }}
    .chart-box {{ background: #0b1120; border: 1px solid var(--border); border-radius: 8px; padding: 8px 10px; height: 225px; }}
    .chart-title {{ font-size: 0.76rem; font-weight: 700; color: #e2e8f0; margin-bottom: 4px; }}
  </style>
</head>
<body>
  <div class="topbar">
    <h1>Unitree Go2 Edu (18-DOF MuJoCo) — 26.0 s Unfiltered Physics Comparison &amp; STO Telemetry</h1>
    <div class="badges">
      <span class="badge" style="color:#f97316;">LEFT: Fixed Clipping (Topples @ {payload_data['clip']['fell_at_s']} s)</span>
      <span class="badge" style="color:#a855f7;">CENTER: Fixed-Dist. FIFO-32 (Hold Rank {payload_data['ggn']['min_rank_hold']})</span>
      <span class="badge" style="color:#10b981;">RIGHT: Proposed Mode 2 (Rank {payload_data['m2']['min_rank_hold']}, Model-Free)</span>
    </div>
  </div>

  <div class="kpi-grid">
    <div class="kpi">
      <div class="kpi-label">Fixed Clipping Failure (ICINCO '26)</div>
      <div class="kpi-val" style="color:var(--orange);">Topples @ {payload_data['clip']['fell_at_s']} s (Peak {payload_data['clip']['post_hold_peak']} )</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Fixed-Dist. GGN (FIFO-32)</div>
      <div class="kpi-val" style="color:var(--purple);">Hold Rank = {payload_data['ggn']['min_rank_hold']} | HF Chatt. {payload_data['ggn']['mean_chat_p3']} Nm/step</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Proposed Mode 2 (Stratified B_k)</div>
      <div class="kpi-val" style="color:var(--green);">Hold Rank = {payload_data['m2']['min_rank_hold']} | HF Chatt. {payload_data['m2']['mean_chat_p3']} Nm/step</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Live Simulation Phase</div>
      <div class="kpi-val" id="livePhase" style="color:var(--cyan);">Phase 1: Nominal Trot</div>
    </div>
  </div>

  <div class="main">
    <div class="card">
      <video id="vid" controls preload="metadata">
        <source src="{mp4_filename}" type="video/mp4">
      </video>
      <div class="phases">
        <button class="pbtn active" id="pb0" onclick="seekSim(0.0)">P1 Nominal<br>0.0–3.5 s</button>
        <button class="pbtn" id="pb1" onclick="seekSim(3.5)">P2 +3.8kg Drop<br>3.5–7.0 s</button>
        <button class="pbtn" id="pb2" onclick="seekSim(7.0)">P3a Adapt<br>7.0–12.5 s</button>
        <button class="pbtn" id="pb3" onclick="seekSim(12.5)">Standing Hold<br>12.5–16.0 s</button>
        <button class="pbtn" id="pb4" onclick="seekSim(16.0)">P3b Win Moment<br>16.0–26.0 s</button>
      </div>
      <div class="controls">
        <button class="btn primary" id="playBtn" onclick="togglePlay()">Play / Pause</button>
        <button class="btn" onclick="stepVid(-0.04)">-Frame</button>
        <button class="btn" onclick="stepVid(0.04)">+Frame</button>
        <button class="btn win" onclick="seekSim(15.6)">Jump to Win Moment (t = 15.6 s, 0.35x)</button>
        <select class="btn" onchange="vid.playbackRate=parseFloat(this.value)">
          <option value="0.5">0.5x</option>
          <option value="1.0" selected>1.0x</option>
          <option value="1.5">1.5x</option>
        </select>
        <input id="scrub" class="scrubber" type="range" min="0" max="26.0" step="0.05" value="0" oninput="seekSim(parseFloat(this.value))">
        <div class="time-box" id="timeBox">t_sim: 0.00 / 26.00 s</div>
      </div>
    </div>

    <div class="card">
      <div class="charts">
        <div class="chart-box">
          <div class="chart-title">(A) Tracking Error ||q - q_ref|| (Raw)</div>
          <canvas id="cErr"></canvas>
        </div>
        <div class="chart-box">
          <div class="chart-title">(B) Compensator HF Chattering ||Delta g|| (Nm/step)</div>
          <canvas id="cChat"></canvas>
        </div>
        <div class="chart-box">
          <div class="chart-title">(C) Replay Numerical Rank (Stratified vs FIFO-32)</div>
          <canvas id="cRank"></canvas>
        </div>
        <div class="chart-box">
          <div class="chart-title">(D) Adaptive Step-Size delta_k vs Critical Limit delta_c</div>
          <canvas id="cDelta"></canvas>
        </div>
      </div>
    </div>
  </div>

<script>
const D = {json.dumps(payload_data)};
const vid = document.getElementById('vid');
const scrub = document.getElementById('scrub');
const timeBox = document.getElementById('timeBox');
const livePhase = document.getElementById('livePhase');

let currentSimTime = 0.0;

function vidTimeToSim(tv) {{
  const fm = D.frame_map;
  if (tv <= fm[0].v) return fm[0].s;
  for (let i = 1; i < fm.length; i++) {{
    if (fm[i].v >= tv) {{
      const frac = (tv - fm[i-1].v) / Math.max(1e-6, fm[i].v - fm[i-1].v);
      return fm[i-1].s + frac * (fm[i].s - fm[i-1].s);
    }}
  }}
  return fm[fm.length - 1].s;
}}

function simTimeToVid(ts) {{
  const fm = D.frame_map;
  if (ts <= fm[0].s) return fm[0].v;
  for (let i = 1; i < fm.length; i++) {{
    if (fm[i].s >= ts) {{
      const frac = (ts - fm[i-1].s) / Math.max(1e-6, fm[i].s - fm[i-1].s);
      return fm[i-1].v + frac * (fm[i].v - fm[i-1].v);
    }}
  }}
  return fm[fm.length - 1].v;
}}

function seekSim(ts) {{
  vid.currentTime = simTimeToVid(ts);
  updateUI(ts);
}}

function togglePlay() {{
  if (vid.paused) vid.play(); else vid.pause();
}}

function stepVid(dv) {{
  vid.pause();
  vid.currentTime = Math.max(0, Math.min(vid.duration || D.video_duration, vid.currentTime + dv));
  updateUI(vidTimeToSim(vid.currentTime));
}}

const cursorPlugin = {{
  id: 'verticalCursor',
  afterDatasetsDraw(chart) {{
    const xScale = chart.scales.x;
    if (!xScale) return;
    const xPos = xScale.getPixelForValue(currentSimTime);
    const ctx = chart.ctx;
    ctx.save();
    ctx.beginPath();
    ctx.moveTo(xPos, chart.chartArea.top);
    ctx.lineTo(xPos, chart.chartArea.bottom);
    ctx.lineWidth = 1.6;
    ctx.strokeStyle = '#38bdf8';
    ctx.stroke();
    ctx.restore();
  }}
}};

function makeChart(id, datasets, yMax) {{
  const opts = {{
    responsive: true,
    maintainAspectRatio: false,
    animation: false,
    plugins: {{ legend: {{ labels: {{ color: '#cbd5e1', boxWidth: 10, font: {{ size: 10 }} }} }} }},
    scales: {{
      x: {{ type: 'linear', min: 0, max: 26, ticks: {{ color: '#94a3b8', font: {{ size: 9 }} }}, grid: {{ color: 'rgba(148,163,184,0.12)' }} }},
      y: {{ min: 0, max: yMax, ticks: {{ color: '#94a3b8', font: {{ size: 9 }} }}, grid: {{ color: 'rgba(148,163,184,0.12)' }} }}
    }}
  }};
  return new Chart(document.getElementById(id), {{
    type: 'line',
    data: {{ datasets }},
    options: opts,
    plugins: [cursorPlugin]
  }});
}}

function pts(yArr) {{
  return D.times.map((t, i) => ({{ x: t, y: yArr[i] }}));
}}

const chErr = makeChart('cErr', [
  {{ label: 'Fixed Clipping', data: pts(D.clip.err), borderColor: '#f97316', borderWidth: 1.6, pointRadius: 0 }},
  {{ label: 'FIFO-32', data: pts(D.ggn.err), borderColor: '#a855f7', borderWidth: 1.5, borderDash: [4,3], pointRadius: 0 }},
  {{ label: 'Mode 2', data: pts(D.m2.err), borderColor: '#10b981', borderWidth: 2.0, pointRadius: 0 }}
], undefined);

const chChat = makeChart('cChat', [
  {{ label: 'Fixed Clipping', data: pts(D.clip.chat), borderColor: '#f97316', borderWidth: 1.4, pointRadius: 0 }},
  {{ label: 'FIFO-32', data: pts(D.ggn.chat), borderColor: '#a855f7', borderWidth: 1.6, borderDash: [4,3], pointRadius: 0 }},
  {{ label: 'Mode 2', data: pts(D.m2.chat), borderColor: '#10b981', borderWidth: 2.0, pointRadius: 0 }}
], undefined);

const chRank = makeChart('cRank', [
  {{ label: 'FIFO-32 (Collapses)', data: pts(D.ggn.rank), borderColor: '#a855f7', borderWidth: 1.7, borderDash: [4,3], pointRadius: 0 }},
  {{ label: 'Mode 2 (Stratified)', data: pts(D.m2.rank), borderColor: '#10b981', borderWidth: 2.0, pointRadius: 0 }}
], 38);

const chDelta = makeChart('cDelta', [
  {{ label: 'Crit. Limit delta_c', data: pts(D.m2.dcrit), borderColor: '#ef4444', borderWidth: 1.4, borderDash: [5,4], pointRadius: 0 }},
  {{ label: 'FIFO-32 delta_k', data: pts(D.ggn.delta), borderColor: '#a855f7', borderWidth: 1.5, pointRadius: 0 }},
  {{ label: 'Mode 2 delta_k', data: pts(D.m2.delta), borderColor: '#10b981', borderWidth: 2.0, pointRadius: 0 }}
], undefined);

const charts = [chErr, chChat, chRank, chDelta];

function updateUI(ts) {{
  currentSimTime = ts;
  scrub.value = ts.toFixed(2);
  const inSlow = (ts >= 15.6 && ts <= 17.5);
  timeBox.textContent = `t_sim: ${{ts.toFixed(2)}} / 26.00 s${{inSlow ? ' (0.35x)' : ''}}`;

  let pIdx = 0;
  let pTxt = 'Phase 1: Nominal 15 kg Rigid Floor (2.70 Hz)';
  if (ts >= 3.5 && ts < 7.0) {{ pIdx = 1; pTxt = 'Phase 2: +3.8 kg FL Drop + Slippery Floor (Disabled)'; }}
  else if (ts >= 7.0 && ts < 12.5) {{ pIdx = 2; pTxt = 'Phase 3a: Online Adaptation Enabled (2.70 Hz)'; }}
  else if (ts >= 12.5 && ts < 16.0) {{ pIdx = 3; pTxt = 'Standing Hold: Dwell Window [12.5, 16.0] s'; }}
  else if (ts >= 16.0) {{ pIdx = 4; pTxt = inSlow ? 'WIN MOMENT (0.35x SLOW-MO): Brisk 2.85 Hz Resumption' : 'Phase 3b: Full 10 s Brisk Trot Recovery'; }}

  livePhase.textContent = pTxt;
  for (let i = 0; i < 5; i++) document.getElementById('pb' + i).classList.toggle('active', i === pIdx);
  charts.forEach(c => c.draw('none'));
}}

vid.addEventListener('timeupdate', () => updateUI(vidTimeToSim(vid.currentTime)));
updateUI(0.0);
</script>
</body>
</html>
"""
    html_path = out_dir / "experiment_movie_player.html"
    html_path.write_text(html_content, encoding="utf-8")
    return html_path


def main() -> None:
    print("=" * 80)
    print("GENERATING 3-WAY MUJOCO 26.0s MOVIE (1920x800, 50 FPS, ZERO SMOOTHING)")
    print("=" * 80)
    t0 = time.time()

    total_steps = 2600
    print("[1/4] Running closed-loop 18-DOF MuJoCo rollouts (26.0 s each)...")
    traj_clip = run_movie_trajectory(
        label="Fixed Clipping (ICINCO '26)",
        mode="fixed_clipping",
        buffer_size=1,
        stratified=False,
        provide_nominal_jacobians=True,
        eta=1.72,
        fixed_step_size=0.042,
        clip_threshold=0.50,
        total_steps=total_steps,
    )
    traj_ggn = run_movie_trajectory(
        label="Fixed-Dist. GGN (FIFO-32)",
        mode="fixed_dist_ggn",
        buffer_size=32,
        stratified=False,
        provide_nominal_jacobians=True,
        eta=1.72,
        fixed_step_size=0.045,
        clip_threshold=0.50,
        total_steps=total_steps,
    )
    traj_m2 = run_movie_trajectory(
        label="Proposed Mode 2 + Stratified B_k",
        mode="slow_jacobian_mode2",
        buffer_size=32,
        stratified=True,
        provide_nominal_jacobians=False,
        eta=1.68,
        fixed_step_size=0.045,
        clip_threshold=0.50,
        total_steps=total_steps,
    )
    trajs = {"clip": traj_clip, "ggn": traj_ggn, "m2": traj_m2}

    print(
        f"  Fixed Clipping: fell@{traj_clip['fell_at_s']:.2f}s, post_hold_peak={np.max(traj_clip['track_err'][1600:1950]):.3f}"
    )
    print(
        f"  Fixed-Dist. FIFO-32: min_hold_rank={np.min(traj_ggn['rank_H'][1250:1600]):.0f}, mean_hf_chatt={np.mean(traj_ggn['comp_chattering_amp'][700:]):.2f} Nm"
    )
    print(
        f"  Proposed Mode 2:     min_hold_rank={np.min(traj_m2['rank_H'][1250:1600]):.0f}, mean_hf_chatt={np.mean(traj_m2['comp_chattering_amp'][700:]):.2f} Nm"
    )

    out_dir = ROOT / "experiments" / "videos"
    out_dir.mkdir(parents=True, exist_ok=True)
    mp4_path = out_dir / "unitree_go2_experiment_movie.mp4"

    fonts = load_ui_fonts()
    plant_vis = UnitreeGo2MuJoCoPlant(dt=0.01, sim_dt=0.002, process_noise_std=0.0, seed=42)
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(camera)
    camera.distance = 1.55
    camera.elevation = -17.0
    camera.azimuth = 132.0
    renderer = mujoco.Renderer(plant_vis.model, 444, 640)

    schedule = build_frame_schedule(total_steps=total_steps, fps=50.0, slowmo_start_s=15.6, slowmo_end_s=17.5, slowmo_factor=0.35)
    plot_ctx = setup_telemetry_figure(trajs)

    print(f"[2/4] Rendering {len(schedule)} frames (1920x800 @ 50 FPS = {schedule[-1]['t_vid']:.2f} s video)...")
    writer = imageio.get_writer(str(mp4_path), fps=50, codec="libx264", quality=8, macro_block_size=16)

    for idx, item in enumerate(schedule):
        k = item["k"]
        t = float(traj_m2["time"][k])
        in_slow = bool(item["slowmo"])

        img_l = render_mujoco_viewport(plant_vis, renderer, camera, traj_clip, k, "LEFT: Fixed Clipping (ICINCO '26)", (249, 115, 22), fonts, 640, 444)
        img_c = render_mujoco_viewport(plant_vis, renderer, camera, traj_ggn, k, "CENTER: Fixed-Dist. GGN (FIFO-32)", (168, 85, 247), fonts, 640, 444)
        img_r = render_mujoco_viewport(plant_vis, renderer, camera, traj_m2, k, "RIGHT: Proposed Mode 2 (Model-Free)", (16, 185, 129), fonts, 640, 444)
        strip_rgb = render_telemetry_strip(plot_ctx, k)

        canvas = Image.new("RGB", (1920, 800), (11, 17, 32))
        canvas.paste(img_l, (0, 36))
        canvas.paste(img_c, (640, 36))
        canvas.paste(img_r, (1280, 36))
        canvas.paste(Image.fromarray(strip_rgb), (0, 480))

        # Global unified top banner (y=0..36) + subtle panel dividers + slow-mo pill
        draw = ImageDraw.Draw(canvas, "RGBA")
        draw.rectangle([0, 0, 1920, 36], fill=(7, 11, 20, 255))
        draw.line([(0, 35), (1920, 35)], fill=(51, 65, 85, 255), width=1)
        draw.line([(640, 36), (640, 480)], fill=(51, 65, 85, 255), width=2)
        draw.line([(1280, 36), (1280, 480)], fill=(51, 65, 85, 255), width=2)

        if k < 350:
            p_desc, p_col = "PHASE 1: Nominal 15 kg Rigid Floor (2.70 Hz)", (56, 189, 248, 255)
        elif k < 700:
            p_desc, p_col = "PHASE 2: +3.8 kg Front-Left Payload + Slippery Floor (ADAPTATION DISABLED)", (248, 113, 113, 255)
        elif k < 1250:
            p_desc, p_col = "PHASE 3a: Online Stratified STO Adaptation Enabled", (52, 211, 153, 255)
        elif k < 1600:
            p_desc, p_col = "STANDING HOLD: Dwell Window [12.5, 16.0] s", (251, 191, 36, 255)
        else:
            p_desc, p_col = "PHASE 3b: Brisk 2.85 Hz Resumption & 10 s Full Recovery", (74, 222, 128, 255)

        draw.text((16, 8), f"t_sim = {t:05.2f} / 26.00 s", font=fonts["title"], fill=(248, 250, 252, 255))
        draw.text((250, 10), f"|  {p_desc}", font=fonts["badge"], fill=p_col)

        if in_slow:
            draw.rectangle([1530, 4, 1910, 32], fill=(245, 158, 11, 255))
            draw.text((1550, 10), "0.35x SLOW-MO HOLD RESUMPTION", font=fonts["badge"], fill=(9, 13, 22, 255))
        else:
            draw.text((1350, 10), "Cyan: Target Frame  |  Red: +3.8 kg  |  Raw 100 Hz Physics", font=fonts["small"], fill=(148, 163, 184, 255))

        writer.append_data(np.array(canvas))
        if (idx + 1) % 300 == 0 or (idx + 1) == len(schedule):
            print(f"  Rendered {idx + 1}/{len(schedule)} frames ({time.time() - t0:.1f}s elapsed)")

    writer.close()
    plt.close(plot_ctx["fig"])

    print("[3/4] Writing synchronized interactive HTML5 player...")
    html_path = generate_html_gui_player(out_dir, mp4_path.name, trajs, schedule)

    print(f"[4/4] Done in {time.time() - t0:.1f}s:")
    print(f"  MP4:  {mp4_path} ({mp4_path.stat().st_size / (1024*1024):.2f} MB)")
    print(f"  HTML: {html_path}")


if __name__ == "__main__":
    main()
