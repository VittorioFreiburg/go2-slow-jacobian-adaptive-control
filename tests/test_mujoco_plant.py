"""
Unit tests for UnitreeGo2MuJoCoPlant, UnitreeGo2MuJoCoEnsemble,
and UnitreeGo2ROS2Bridge / UnitreeGo2RealPlant unified HAL interface.
"""

import sys
from pathlib import Path
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import mujoco
from src.plants.unitree_go2_mujoco import (
    UnitreeGo2MuJoCoPlant,
    UnitreeGo2MuJoCoEnsemble,
    ensure_go2_mjcf_asset,
    quat_to_rpy,
)
from src.bridges.go2_ros2_bridge import (
    UnitreeGo2ROS2Bridge,
    UnitreeGo2RealPlant,
    ROS2BridgeConfig,
)
from src.learners.slow_jacobian_learner import (
    MLPCompensator,
    SlowJacobianLearner,
)


def test_mujoco_model_loading_and_substepping():
    """Verify MuJoCo 18-DOF model loading (nq=19, nv=18, nu=12), stepping, and energy stability."""
    xml_path = ensure_go2_mjcf_asset()
    assert xml_path.exists()

    plant = UnitreeGo2MuJoCoPlant(dt=0.01, sim_dt=0.002, seed=42)
    assert plant.model.nq == 19
    assert plant.model.nv == 18
    assert plant.model.nu == 12
    assert plant.n_substeps == 5

    # Nominal mass verification (trunk + 4 legs = 15.0 kg)
    nominal_mass = plant.get_total_mass()
    assert abs(nominal_mass - 15.000) < 0.05, f"Nominal mass is {nominal_mass}, expected 15.0 kg"

    # Step physics with zero control input from standing pose
    x = plant.reset()
    assert x.shape == (12,)
    assert np.all(np.isfinite(x))

    # Advance 50 steps (0.5 s) and verify states remain bounded and finite
    for _ in range(50):
        x = plant.step(x, np.zeros(6))
        assert np.all(np.isfinite(x))
        assert np.linalg.norm(x) < 5.0, f"Unstable state norm: {np.linalg.norm(x)}"


def test_sensor_telemetry_and_synergy_torque_allocation():
    """Verify sensor telemetry extraction, generalized state projection, and torque allocation."""
    plant = UnitreeGo2MuJoCoPlant(seed=42)
    plant.reset()

    telemetry = plant.get_sensor_telemetry()
    assert "q12" in telemetry and telemetry["q12"].shape == (12,)
    assert "dq12" in telemetry and telemetry["dq12"].shape == (12,)
    assert "imu_quat" in telemetry and telemetry["imu_quat"].shape == (4,)
    assert "imu_rpy" in telemetry and telemetry["imu_rpy"].shape == (3,)
    assert "imu_gyro" in telemetry and telemetry["imu_gyro"].shape == (3,)
    assert "foot_forces" in telemetry and telemetry["foot_forces"].shape == (4,)
    assert "stance_mask" in telemetry and telemetry["stance_mask"].shape == (4,)

    # Verify foot contact forces are positive and ground contact is detected
    assert np.all(telemetry["foot_forces"] >= 0.0)

    # Generalized state extraction
    x_gen = plant.extract_generalized_state(telemetry)
    assert x_gen.shape == (12,)
    assert np.all(np.isfinite(x_gen))

    # Orthonormal whole-body synergy basis condition: V^T V = I_6
    VtV = plant.V_synergy.T @ plant.V_synergy
    assert np.allclose(VtV, np.eye(6), atol=1e-6), f"V_synergy is not orthonormal:\n{VtV}"

    # Remark 2 Nullspace Orthogonality: Pi_null @ T_alloc == 0
    pi_T = plant.Pi_null @ plant.T_alloc
    assert np.allclose(pi_T, np.zeros((12, 6)), atol=1e-10), "Pi_null @ T_alloc != 0"

    # Torque allocation & saturation limits (+/- 23.7 Nm)
    u_test = np.array([50.0, -40.0, 30.0, -20.0, 15.0, -25.0])
    tau12 = plant.map_to_12dof_torques(u_test)
    assert tau12.shape == (12,)
    assert np.all(tau12 <= 23.7 + 1e-6)
    assert np.all(tau12 >= -23.7 - 1e-6)


def test_dynamic_payload_attachment_and_terrain_variation():
    """Verify dynamic 3.8 kg asymmetric payload attachment and runtime contact modifications."""
    plant = UnitreeGo2MuJoCoPlant(payload_mass=3.8, seed=42)
    assert abs(plant.get_total_mass() - 15.0) < 0.05

    # Dynamically attach 3.8 kg payload front-left at t = 3.0 s
    plant.set_deployment_mismatch(True)
    assert abs(plant.get_total_mass() - 18.8) < 0.05, f"Mass after payload: {plant.get_total_mass()}"
    assert plant.mismatch_active is True

    # Test terrain property changes at runtime
    for t_type in ("rigid", "slippery", "yielding", "compliant"):
        plant.set_terrain_properties(t_type)
        assert plant.model.geom_friction[plant.floor_geom_id, 0] > 0.0

    # Dynamically detach payload
    plant.set_deployment_mismatch(False)
    assert abs(plant.get_total_mass() - 15.0) < 0.05
    assert plant.mismatch_active is False


def test_unified_hal_bridge_compatibility():
    """Verify UnitreeGo2ROS2Bridge and UnitreeGo2RealPlant provide identical HAL interface."""
    bridge = UnitreeGo2ROS2Bridge(seed=42)
    assert isinstance(bridge.backing_plant, UnitreeGo2MuJoCoPlant)

    x0 = bridge.reset()
    assert x0.shape == (12,)
    assert np.all(np.isfinite(x0))

    # Stepping through HAL bridge
    u = np.zeros(6)
    x1 = bridge.step(x0, u)
    assert x1.shape == (12,)

    # Residual calculation
    x_ref = bridge.get_reference(0)
    e0 = bridge.compute_residual_error(x0, x1, u, x_ref)
    assert e0.shape == (6,)
    assert np.all(np.isfinite(e0))

    # Deployment mismatch forwarding
    bridge.set_deployment_mismatch(True)
    assert bridge.backing_plant.mismatch_active is True
    bridge.set_deployment_mismatch(False)
    assert bridge.backing_plant.mismatch_active is False

    # UnitreeGo2RealPlant alias check
    assert UnitreeGo2RealPlant is UnitreeGo2ROS2Bridge


def test_natural_emergence_torque_chattering_and_rank_collapse():
    """
    Test natural emergence of:
      1. Fixed-Distribution GGN torque chattering vs Mode 1/2/3 chattering-free execution.
      2. FIFO buffer rank collapse (<= 6) vs Stratified Replay rank preservation (>= 18).
    """
    plant_fixed = UnitreeGo2MuJoCoPlant(seed=42)
    plant_mode1 = UnitreeGo2MuJoCoPlant(seed=42)

    comp_fixed = MLPCompensator(state_dim=12, control_dim=6, hidden_dim=10, seed=101)
    comp_mode1 = MLPCompensator(state_dim=12, control_dim=6, hidden_dim=10, seed=101)

    # Fixed-Distribution GGN with FIFO-32 buffer (past eta_c = 2.0 under lag=False)
    learner_fixed = SlowJacobianLearner(
        comp_fixed, 12, 6,
        mode="fixed_dist_ggn",
        buffer_size=32,
        num_regimes=4,
        stratified=False,
        eta=2.20,
        damping_lambda=0.06,
        seed=101,
    )

    # Slow-Jacobian Mode 1 with Stratified Replay
    learner_mode1 = SlowJacobianLearner(
        comp_mode1, 12, 6,
        mode="slow_jacobian_mode1",
        buffer_size=32,
        num_regimes=4,
        stratified=True,
        eta=2.20,
        damping_lambda=0.06,
        seed=101,
    )

    # Run full 2600-step (26.0 s) test spanning Phase 1, Phase 2 (k=350), Phase 3a (k=700), Hold [1250, 1600], and Phase 3b [1600, 2600)
    x_fixed = plant_fixed.reset()
    x_mode1 = plant_mode1.reset()

    tau_comp_fixed, tau_comp_mode1 = [], []
    hold_ranks_fixed, hold_ranks_mode1 = [], []

    for k in range(2600):
        if k == 350:
            plant_fixed.set_deployment_mismatch(True)
            plant_mode1.set_deployment_mismatch(True)

        adapt_en = (k >= 700)

        # Fixed-distribution GGN step
        x_ref_n = plant_fixed.get_reference(k)
        u_base_n = plant_fixed.compute_base_control(x_fixed, x_ref_n)
        g_n = learner_fixed.predict_compensator(x_fixed) if adapt_en else np.zeros(6)
        u_n = u_base_n - g_n
        x_next_n = plant_fixed.step(x_fixed, u_n)
        if adapt_en:
            tau_comp_fixed.append(plant_fixed.last_comp_tau12.copy())
        e_n = plant_fixed.compute_residual_error(x_fixed, x_next_n, u_n, x_ref_n)
        info_n = learner_fixed.step_adaptation(
            x_fixed, u_n, e_n, plant_fixed.get_regime_label(x_fixed), k,
            plant_fixed.get_nominal_jacobians(x_fixed, u_n), adapt_en
        )
        x_fixed = x_next_n

        # Mode 1 step
        x_ref_m = plant_mode1.get_reference(k)
        u_base_m = plant_mode1.compute_base_control(x_mode1, x_ref_m)
        g_m = learner_mode1.predict_compensator(x_mode1) if adapt_en else np.zeros(6)
        u_m = u_base_m - g_m
        x_next_m = plant_mode1.step(x_mode1, u_m)
        if adapt_en:
            tau_comp_mode1.append(plant_mode1.last_comp_tau12.copy())
        e_m = plant_mode1.compute_residual_error(x_mode1, x_next_m, u_m, x_ref_m)
        info_m = learner_mode1.step_adaptation(
            x_mode1, u_m, e_m, plant_mode1.get_regime_label(x_mode1), k,
            plant_mode1.get_nominal_jacobians(x_mode1, u_m), adapt_en
        )
        x_mode1 = x_next_m

        if 1350 <= k <= 1550:
            hold_ranks_fixed.append(info_n["num_rank_H"])
            hold_ranks_mode1.append(info_m["num_rank_H"])

    # 1. Compensator torque chattering: Fixed-Dist. GGN exhibits severe chattering (> 1.5 Nm), Mode 1 is smooth (< 0.25 Nm)
    d2_n = 0.25 * np.diff(np.asarray(tau_comp_fixed), n=2, axis=0)
    d2_m = 0.25 * np.diff(np.asarray(tau_comp_mode1), n=2, axis=0)
    mean_chat_fixed = float(np.mean(np.sqrt(np.mean(d2_n ** 2, axis=1))))
    mean_chat_mode1 = float(np.mean(np.sqrt(np.mean(d2_m ** 2, axis=1))))
    assert mean_chat_fixed > 1.5, f"Expected fixed-dist GGN chattering > 1.5 Nm, got {mean_chat_fixed:.3f}"
    assert mean_chat_mode1 < 0.25, f"Expected mode 1 chattering < 0.25 Nm, got {mean_chat_mode1:.3f}"

    # 2. Rank collapse comparison during hold: FIFO drops to <= 6, Stratified stays >= 18
    min_rank_fixed = np.min(hold_ranks_fixed)
    min_rank_mode1 = np.min(hold_ranks_mode1)
    assert min_rank_fixed <= 6, f"Expected FIFO hold rank <= 6, got {min_rank_fixed}"
    assert min_rank_mode1 >= 18, f"Expected stratified hold rank >= 18, got {min_rank_mode1}"
