"""
Unit tests for MLPCompensator, StratifiedReplayBuffer, SlowJacobianLearner,
and UnitreeGo2ROS2Bridge on the 18-DOF Unitree Go2 Edu MuJoCo system.
"""

import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.plants.unitree_go2_mujoco import UnitreeGo2MuJoCoPlant
from src.learners import (
    LearnerConfig,
    MLPCompensator,
    StratifiedReplayBuffer,
    SlowJacobianLearner,
    ReplaySample,
)
from src.bridges import UnitreeGo2ROS2Bridge, ROS2BridgeConfig


def test_mlp_compensator_jacobians():
    """Verify analytical parameter and state Jacobians against finite differences."""
    comp = MLPCompensator(state_dim=12, control_dim=6, hidden_dim=10, seed=42)
    theta = comp.init_parameters(scale=0.15)
    rng = np.random.default_rng(123)
    theta += rng.normal(0.0, 0.2, size=comp.param_dim)
    x = rng.normal(0.0, 0.5, size=12)

    # 1. Check parameter Jacobian J_g(x, theta)
    J_ana = comp.parameter_jacobian(x, theta)
    J_fd = np.zeros_like(J_ana)
    eps = 1e-6
    for j in range(comp.param_dim):
        th_p = theta.copy()
        th_m = theta.copy()
        th_p[j] += eps
        th_m[j] -= eps
        J_fd[:, j] = (comp.forward(x, th_p) - comp.forward(x, th_m)) / (2.0 * eps)

    rel_err_param = np.linalg.norm(J_ana - J_fd) / (np.linalg.norm(J_fd) + 1e-12)
    assert rel_err_param < 1e-5, f"Parameter Jacobian mismatch: {rel_err_param}"

    # 2. Check state Jacobian dg(x, theta)/dx
    Jx_ana = comp.state_jacobian(x, theta)
    Jx_fd = np.zeros_like(Jx_ana)
    for i in range(12):
        xp = x.copy()
        xm = x.copy()
        xp[i] += eps
        xm[i] -= eps
        Jx_fd[:, i] = (comp.forward(xp, theta) - comp.forward(xm, theta)) / (2.0 * eps)

    rel_err_state = np.linalg.norm(Jx_ana - Jx_fd) / (np.linalg.norm(Jx_fd) + 1e-12)
    assert rel_err_state < 1e-5, f"State Jacobian mismatch: {rel_err_state}"


def test_stratified_replay_buffer_preserves_regimes():
    """Verify that regime stratification retains samples from all 4 regimes during a hold."""
    buf = StratifiedReplayBuffer(capacity=16, num_regimes=4, stratified=True)
    rng = np.random.default_rng(99)

    # Populate all 4 regimes
    for r in range(4):
        for k in range(6):
            s = ReplaySample(
                x=rng.normal(r * 2.0, 0.5, size=12),
                u=np.zeros(6),
                e=np.zeros(6),
                g_old=np.zeros(6),
                S=np.zeros((12, 70)),
                de_dx=np.zeros((6, 12)),
                regime=r,
                step_idx=r * 10 + k,
            )
            buf.add(s)

    assert len(buf) == 16
    # Flooding Regime 0 with 100 near-identical equilibrium samples must NOT displace other regimes
    x_eq = np.zeros(12)
    for k in range(100, 200):
        s = ReplaySample(
            x=x_eq + rng.normal(0.0, 1e-4, size=12),
            u=np.zeros(6),
            e=np.zeros(6),
            g_old=np.zeros(6),
            S=np.zeros((12, 70)),
            de_dx=np.zeros((6, 12)),
            regime=0,
            step_idx=k,
        )
        buf.add(s)

    all_samples = buf.get_all()
    regimes_present = {s.regime for s in all_samples}
    assert regimes_present == {0, 1, 2, 3}, f"Expected all 4 regimes, got {regimes_present}"


def test_slow_jacobian_surrogates_track_spectral_radius_mujoco():
    """Verify that H_hat + CRB_hat captures the spectral expansion over H_hat on MuJoCo Go2."""
    plant = UnitreeGo2MuJoCoPlant(dt=0.01, sim_dt=0.002, process_noise_std=0.001, seed=42)
    plant.set_deployment_mismatch(True)
    comp = MLPCompensator(state_dim=12, control_dim=6, hidden_dim=10, seed=101)
    learner = SlowJacobianLearner(
        compensator=comp,
        state_dim=12,
        control_dim=6,
        mode="slow_jacobian_mode1",
        buffer_size=32,
        num_regimes=4,
        stratified=True,
    )

    x = plant.reset()
    ratios = []
    for k in range(50):
        x_ref = plant.get_reference(k)
        u_base = plant.compute_base_control(x, x_ref)
        u = u_base - learner.predict_compensator(x)
        x_next = plant.step(x, u)
        e = plant.compute_residual_error(x, x_next, u, x_ref)
        jacs = plant.get_nominal_jacobians(x, u)
        reg = plant.get_regime_label(x)
        info = learner.step_adaptation(
            x=x, u=u, e=e, regime=reg, step_idx=k, nominal_jacobians=jacs, adapt_enabled=True
        )
        if k >= 30:
            ratios.append(info["lam_max_J_true_eff"] / info["lam_max_H_exact"])
        x = x_next

    mean_ratio = float(np.mean(ratios))
    assert mean_ratio > 1.15, f"Expected J_k spectral expansion over H_k (>1.15x), got {mean_ratio:.3f}"


def test_unitree_go2_ros2_bridge_mode2_secant():
    """Verify Single-Trajectory ROS 2 Bridge in Model-Free Secant Mode 2 without plant Jacobians."""
    cfg_m2 = ROS2BridgeConfig(
        learner_mode="slow_jacobian_mode2",
        use_isaac_nominal_jacobians=False,
    )
    bridge = UnitreeGo2ROS2Bridge(config=cfg_m2, seed=77)
    bridge.backing_plant.set_deployment_mismatch(True)
    x = bridge.reset()
    for k in range(35):
        x_ref = bridge.get_reference(k)
        u = bridge.compute_base_control(x, x_ref) - bridge.learner.predict_compensator(x)
        x_next = bridge.step(x, u)
        e = bridge.compute_residual_error(x, x_next, u, x_ref)
        jacs = bridge.get_nominal_jacobians(x, u)
        assert jacs is None, "Expected None nominal Jacobians in Model-Free Secant Mode 2"
        info_m2 = bridge.learner.step_adaptation(
            x=x,
            u=u,
            e=e,
            regime=bridge.get_regime_label(x),
            step_idx=k,
            nominal_jacobians=jacs,
            adapt_enabled=True,
        )
        assert 0.0 < info_m2["delta_k"] < info_m2["crit_delta_fixed_dist"]
        x = x_next


def test_ros2_bridge_delay_compensation_and_ekf():
    """Verify variable 2-5 ms ROS 2 latency FOH compensation & contact-gated EKF velocity filter."""
    cfg_lat = ROS2BridgeConfig(
        learner_mode="slow_jacobian_mode2",
        use_isaac_nominal_jacobians=False,
        nominal_ros2_latency_ms=3.5,
        enable_delay_compensation=True,
    )
    bridge_lat = UnitreeGo2ROS2Bridge(config=cfg_lat, seed=88)
    x_lat = bridge_lat.reset()
    u_a = np.ones(6, dtype=float) * 2.0
    u_b = np.ones(6, dtype=float) * 6.0
    bridge_lat.push_action_delay_buffer(u_a, timestamp_s=0.0)
    bridge_lat.push_action_delay_buffer(u_b, timestamp_s=0.01)
    # At 3.5 ms latency and dt = 10 ms (100 Hz), alpha_lat = 0.35 -> 0.65 * u_b + 0.35 * u_a = 4.6
    u_eff = bridge_lat.get_delay_compensated_control(u_b, latency_ms=3.5)
    assert np.allclose(u_eff, 4.6 * np.ones(6)), f"Unexpected FOH delayed control: {u_eff}"
    x_lead = bridge_lat.predict_lead_state(x_lat, latency_ms=3.5)
    assert x_lead.shape == (12,)
    _, dz_filt, dq12_filt = bridge_lat.filter_ekf_torso_velocity(
        0.02, 0.50, np.ones(12), foot_forces=np.array([40.0, 40.0, 0.0, 0.0])
    )
    assert 0.0 < dz_filt < 0.50 and dq12_filt.shape == (12,)


def test_learner_config_no_silent_overrides():
    """Verify LearnerConfig defaults, explicit flags without silent mode overrides, and Mode 2 telemetry."""
    cfg_default = LearnerConfig()
    assert cfg_default.use_lag_compensation is False
    assert cfg_default.use_kdc_metric is True
    assert cfg_default.buffer_policy == "stratified"
    assert cfg_default.gradient_source == "replay_relinearized"

    comp = MLPCompensator(state_dim=12, control_dim=6, hidden_dim=10, seed=101)
    # Fixed-Dist GGN with stratified=True MUST NOT be silently forced back to FIFO
    lrn_ggn_strat = SlowJacobianLearner(
        comp, 12, 6, mode="fixed_dist_ggn", buffer_size=32, num_regimes=4, stratified=True
    )
    assert lrn_ggn_strat.buffer.stratified is True
    assert lrn_ggn_strat.use_lag_compensation is False

    # Verify use_kdc_metric=False vs True actually changes H_hat curvature on MuJoCo
    plant = UnitreeGo2MuJoCoPlant(dt=0.01, sim_dt=0.002, process_noise_std=0.0, seed=42)
    plant.set_deployment_mismatch(True)
    x = plant.reset()
    xref = plant.get_reference(0)
    u = plant.compute_base_control(x, xref)
    x_next = plant.step(x, u)
    e = plant.compute_residual_error(x, x_next, u, xref)
    jacs = plant.get_nominal_jacobians(x, u)

    lrn_kdc_on = SlowJacobianLearner(comp, 12, 6, mode="slow_jacobian_mode1", use_kdc_metric=True)
    lrn_kdc_off = SlowJacobianLearner(comp, 12, 6, mode="slow_jacobian_mode1", use_kdc_metric=False)
    info_on = lrn_kdc_on.step_adaptation(x, u, e, 0, 0, jacs, adapt_enabled=True)
    info_off = lrn_kdc_off.step_adaptation(x, u, e, 0, 0, jacs, adapt_enabled=True)
    assert abs(info_on["lam_max_H_exact"] - info_off["lam_max_H_exact"]) > 0.1

    # Verify Mode 2 honest secant telemetry keys
    lrn_m2 = SlowJacobianLearner(comp, 12, 6, mode="slow_jacobian_mode2", buffer_size=16, stratified=True)
    info_m2 = lrn_m2.step_adaptation(x, u, e, 0, 0, None, adapt_enabled=True)
    for k in ("gamma_raw", "gamma_pos", "delta_lambda_kin"):
        assert k in info_m2 and np.isfinite(info_m2[k])


def test_export_paper_artifacts_generates_tex():
    """Verify paper artifact generator scripts exist and generated LaTeX files contain zero N/A or NaN."""
    gen_dir = ROOT / "paper" / "generated"
    expected = [
        gen_dir / "table_consolidated.tex",
        gen_dir / "table_ablations.tex",
        gen_dir / "metrics_macros.tex",
    ]
    exp_ok = all(
        (ROOT / "experiments" / fn).exists()
        for fn in ("results_mujoco.json", "robustness_multi_trial_results.json", "focused_ablations.json")
    )
    if exp_ok:
        from experiments.export_paper_artifacts import main as export_main
        export_main()
        for path in expected:
            assert path.exists(), f"Missing generated LaTeX file: {path}"
            txt = path.read_text(encoding="utf-8")
            assert len(txt) > 100
            assert "N/A" not in txt and "NaN" not in txt and "nan" not in txt.lower()


def test_compute_diagnostics_false_theta_parity():
    """Verify compute_diagnostics=False yields machine-exact theta parity across modes."""
    plant = UnitreeGo2MuJoCoPlant(dt=0.01, sim_dt=0.002, process_noise_std=0.001, seed=42)
    plant.set_deployment_mismatch(True)
    x0 = plant.reset()
    steps = []
    x = x0.copy()
    for k in range(30):
        x_ref = plant.get_reference(k)
        u = plant.compute_base_control(x, x_ref)
        x_next = plant.step(x, u)
        e = plant.compute_residual_error(x, x_next, u, x_ref)
        jacs = plant.get_nominal_jacobians(x, u)
        reg = plant.get_regime_label(x)
        steps.append((x.copy(), u.copy(), e.copy(), reg, k, jacs))
        x = x_next

    for mode in ("fixed_dist_ggn", "slow_jacobian_mode1", "slow_jacobian_mode2", "slow_jacobian_mode3", "online_adam", "rls_forgetting"):
        comp = MLPCompensator(state_dim=12, control_dim=6, hidden_dim=10, seed=101)
        lrn_diag = SlowJacobianLearner(
            comp, 12, 6, mode=mode, buffer_size=16, stratified=True,
            compute_diagnostics=True, seed=7,
        )
        lrn_fast = SlowJacobianLearner(
            comp, 12, 6, mode=mode, buffer_size=16, stratified=True,
            compute_diagnostics=False, seed=7,
        )
        max_diff = 0.0
        for x_s, u_s, e_s, reg_s, k_s, jacs_s in steps:
            j_use = None if mode == "slow_jacobian_mode2" else jacs_s
            lrn_diag.step_adaptation(x_s, u_s, e_s, reg_s, k_s, j_use, adapt_enabled=True)
            lrn_fast.step_adaptation(x_s, u_s, e_s, reg_s, k_s, j_use, adapt_enabled=True)
            max_diff = max(max_diff, float(np.max(np.abs(lrn_diag.theta - lrn_fast.theta))))
        assert max_diff < 1e-12, f"Parity mismatch in {mode}: max_diff={max_diff}"


def test_online_adam_and_rls_forgetting_baselines():
    """Verify Online Adam and Forgetting-Factor RLS updates, projection bound, and RLS hold windup."""
    plant = UnitreeGo2MuJoCoPlant(dt=0.01, sim_dt=0.002, process_noise_std=0.001, seed=42)
    plant.set_deployment_mismatch(True)
    comp = MLPCompensator(state_dim=12, control_dim=6, hidden_dim=10, seed=101)

    # Online Adam short closed-loop rollout
    lrn_adam = SlowJacobianLearner(comp, 12, 6, mode="online_adam", adam_lr=0.05, seed=7)
    x = plant.reset()
    th0_adam = lrn_adam.theta.copy()
    for k in range(25):
        x_ref = plant.get_reference(k)
        u = plant.compute_base_control(x, x_ref) - lrn_adam.predict_compensator(x)
        x_next = plant.step(x, u)
        e = plant.compute_residual_error(x, x_next, u, x_ref)
        jacs = plant.get_nominal_jacobians(x, u)
        info = lrn_adam.step_adaptation(x, u, e, plant.get_regime_label(x), k, jacs, adapt_enabled=True)
        assert np.all(np.isfinite(lrn_adam.theta))
        assert np.linalg.norm(lrn_adam.theta) <= 20.0 + 1e-9
        assert np.isfinite(info["delta_k"])
        x = x_next
    assert np.linalg.norm(lrn_adam.theta - th0_adam) > 1e-3

    # Forgetting-Factor RLS: verify finite updates, projection, and covariance windup on repeated static state
    lrn_rls = SlowJacobianLearner(
        comp, 12, 6, mode="rls_forgetting", rls_gamma=0.985, rls_alpha=0.5, rls_init_p=1.0, seed=7
    )
    x = plant.reset()
    x_ref = plant.get_reference(0)
    u = plant.compute_base_control(x, x_ref)
    x_next = plant.step(x, u)
    e = plant.compute_residual_error(x, x_next, u, x_ref)
    jacs = plant.get_nominal_jacobians(x, u)
    traces = []
    for k in range(60):
        info = lrn_rls.step_adaptation(x, u, e, 0, k, jacs, adapt_enabled=True)
        assert np.all(np.isfinite(lrn_rls.theta))
        assert np.linalg.norm(lrn_rls.theta) <= 20.0 + 1e-9
        traces.append(info["rls_p_trace"])
    assert traces[-1] > traces[10] * 1.5, f"Expected RLS covariance trace windup on static state: {traces[10]:.2f} -> {traces[-1]:.2f}"
