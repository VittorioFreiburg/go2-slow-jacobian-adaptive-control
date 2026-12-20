"""
Interactive Real-Time 3D MuJoCo Viewer for Unitree Go2 Quadruped Adaptive Control
(Lippi & Galatolo, ROBOVIS 2027).

Features:
  - Runs in a native OpenGL window with zero recording overhead.
  - Controls:
      * SPACEBAR: Pause / Resume simulation.
      * MOUSE LEFT-DRAG: Orbit camera around robot.
      * MOUSE RIGHT-DRAG: Pan camera.
      * SCROLL: Zoom in / out.
      * DOUBLE CLICK: Select robot body (e.g. torso or foot).
      * CTRL + RIGHT-DRAG: Apply dynamic perturbation forces in real time!
"""

import sys
import time
from pathlib import Path
import numpy as np
import mujoco
import mujoco.viewer

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.plants.unitree_go2_mujoco import UnitreeGo2MuJoCoPlant
from src.bridges.go2_ros2_bridge import UnitreeGo2ROS2Bridge, ROS2BridgeConfig
from src.learners.slow_jacobian_learner import SlowJacobianLearner, MLPCompensator


def main():
    print("=" * 70)
    print("LAUNCHING INTERACTIVE REAL-TIME MUJOCO VIEWER (Unitree Go2)")
    print("=" * 70)
    print("Controls:")
    print("  - [Spacebar]: Pause / Resume simulation")
    print("  - [Mouse Left Drag]: Orbit camera")
    print("  - [Mouse Right Drag]: Pan camera")
    print("  - [Mouse Scroll]: Zoom")
    print("  - [Double Click + Ctrl + Right Drag]: Apply physical perturbation force")
    print("=" * 70)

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
        provide_nominal_jacobians=False,
        seed=42,
    )
    plant = UnitreeGo2ROS2Bridge(config=bridge_cfg, sim_plant=sim_plant, seed=42)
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
        kappa_norm_bound=0.42,
        secant_window_tau=4,
        secant_beta_ema=0.75,
        min_novelty_dist=0.03,
        contact_damping=0.70,
        seed=47,
    )

    x = plant.reset()

    # Launch passive viewer
    with mujoco.viewer.launch_passive(sim_plant.model, sim_plant.data) as viewer:
        viewer.cam.distance = 1.6
        viewer.cam.elevation = -18.0
        viewer.cam.azimuth = 135.0
        viewer.cam.lookat = [0.05, 0.0, 0.25]

        k = 0
        dt = plant.dt

        while viewer.is_running():
            step_start = time.time()
            t = k * dt

            # Phase scheduling matching unified 26.0 s protocol (dt = 0.01 s)
            if k < 350:
                sim_plant.set_deployment_mismatch(False)
                adapt_active = True
            elif k < 700:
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
            jacs = plant.get_nominal_jacobians(x, u)
            regime = plant.get_regime_label(x)

            learner.step_adaptation(
                x=x, u=u, e=e, regime=regime, step_idx=k,
                nominal_jacobians=jacs, adapt_enabled=adapt_active
            )
            x = x_next
            k += 1

            # Sync viewer state with physics
            viewer.sync()

            # Real-time sleep
            time_until_next_step = dt - (time.time() - step_start)
            if time_until_next_step > 0:
                time.sleep(time_until_next_step)


if __name__ == "__main__":
    main()
