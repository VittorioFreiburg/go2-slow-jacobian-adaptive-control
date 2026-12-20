"""
UnitreeGo2ROS2Bridge:
ROS 2 (`rclpy`) Hardware Abstraction Layer (HAL) bridge for the Unitree Go2 Edu
quadruped operating under online Slow-Jacobian Neural Adaptive Control
(Lippi & Galatolo, ROBOVIS 2027, Section 5.2 & Section 6.1).

Operating modes:
  - MuJoCo loopback / HAL emulation (used for every result in the paper): the
    bridge wraps a backing `AbstractPlant` (default: `UnitreeGo2MuJoCoPlant`)
    and exercises the same 12-DOF torque allocation, delay-compensation
    buffer, and `get_nominal_jacobians` routing that a live deployment uses.
  - Live ROS 2: if `rclpy` is importable *and* `rclpy.ok()` is True at
    construction time, the bridge additionally publishes `LowCmd`-style torque
    arrays and subscribes to `LowState`-style telemetry
    (`std_msgs/Float64MultiArray` on the topics in `ROS2BridgeConfig`).

Interfaces with:
  - Unitree ROS 2 SDK2 conventions (`LowState` / `LowCmd`, 12 motors ordered
    FL, FR, RL, RR x [HAA, HFE, KFE]).
  - `SlowJacobianLearner` (Modes 1, 2, and 3) and `UnitreeGo2Plant` (`AbstractPlant`).

Architecture highlights:
  - Maps the 12 physical Go2 joint states and IMU torso state (roll, pitch,
    heave, angular rates) into the 12D generalized posture-velocity state
    x_k in R^{12}.
  - Routes nominal (model-based) Jacobians into the learner when
    `use_isaac_nominal_jacobians=True` (enabling Mode 1 Chain-Rule and Mode 3
    Frobenius-Norm Bound), or returns `None` when False to exercise the Model-Free
    Barzilai-Borwein Secant estimator (Mode 2).

Legacy naming:
  The identifiers `use_isaac_nominal_jacobians`, `latest_isaac_jacobians` and
  the default `jacobian_topic` come from an earlier Isaac Sim prototype. They
  are kept unchanged for API / result compatibility; in this repository the
  nominal Jacobians are the analytic ZOH Jacobians of the MuJoCo plant
  (`UnitreeGo2MuJoCoPlant.get_nominal_jacobians`).
"""

from collections import deque
from dataclasses import dataclass
from typing import Callable, Deque, Dict, Optional, Tuple
import numpy as np

try:
    import rclpy  # type: ignore
    from rclpy.node import Node  # type: ignore
    from std_msgs.msg import Float64MultiArray  # type: ignore
    RCLPY_AVAILABLE = True
except ImportError:
    RCLPY_AVAILABLE = False
    Node = object

from ..plants.abstract_plant import AbstractPlant
from ..plants.unitree_go2_mujoco import UnitreeGo2MuJoCoPlant, UnitreeGo2MuJoCoPlant as UnitreeGo2Plant
from ..learners.slow_jacobian_learner import MLPCompensator, SlowJacobianLearner


@dataclass
class ROS2BridgeConfig:
    """Configuration for the Unitree Go2 Edu ROS 2 Sim-to-Real Bridge."""
    node_name: str = "unitree_go2_slow_jacobian_node"
    lowstate_topic: str = "/lowstate"
    lowcmd_topic: str = "/lowcmd"
    jacobian_topic: str = "/go2/isaac_nominal_jacobians"
    diagnostics_topic: str = "/go2/slow_jacobian_diagnostics"
    control_rate_hz: float = 100.0
    learner_mode: str = "slow_jacobian_mode2"  # Default to Model-Free Secant (no plant Jacobians needed)
    buffer_size: int = 32
    num_regimes: int = 4
    eta: float = 1.68
    damping_lambda: float = 0.08
    use_isaac_nominal_jacobians: bool = False  # True: route nominal (MuJoCo ZOH) Jacobians -> Modes 1/3; False: Mode 2. Legacy name.
    max_joint_torque_nm: float = 23.7          # Unitree Go2 Edu actuator saturation limit
    nominal_ros2_latency_ms: float = 3.5       # Nominal ROS 2 CycloneDDS round-trip delay [ms] (2-5 ms range)
    min_ros2_latency_ms: float = 2.0           # Lower bound on variable ROS 2 transport latency [ms]
    max_ros2_latency_ms: float = 5.0           # Upper bound on variable ROS 2 transport latency [ms]
    action_delay_buffer_len: int = 8           # Ring buffer capacity L_buf for delayed action compensation
    enable_delay_compensation: bool = False    # Enable FOH action delay compensation in residual calculation
    ekf_vel_alpha: float = 0.82                # Causal EKF velocity complementary filter weight
    foot_contact_threshold_n: float = 12.0     # Stance foot normal force threshold f_th [N]
    foot_contact_temp_n: float = 4.0           # Logistic temperature sigma_f [N] for contact probability


class UnitreeGo2ROS2Bridge(AbstractPlant):
    """
    Plant-agnostic ROS 2 Bridge implementing `AbstractPlant` for the Unitree Go2 Edu
    (Lippi & Galatolo, ROBOVIS 2027, Section 5.2 & Section 6.1).

    Can operate in:
      1. Live ROS 2 / Unitree SDK2 Mode (when `rclpy` is active, e.g. connected
         to the physical Go2 Edu Ethernet bus or to any simulator publishing
         the same topics).
      2. Deterministic Loopback / Hardware-in-the-Loop (HIL) Simulation Mode
         (wrapping `UnitreeGo2Plant` while exercising the exact 12-DOF sensor
         projection, motor torque allocation `T_alloc`, and `get_nominal_jacobians`
         routing). This is the mode used for all paper experiments.

    Example (MuJoCo loopback)::

        bridge = UnitreeGo2ROS2Bridge(ROS2BridgeConfig(learner_mode="slow_jacobian_mode2"))
        x = bridge.reset()
        x_ref = bridge.get_reference(0)
        u = bridge.compute_base_control(x, x_ref)   # must precede step()
        x_next = bridge.step(x, u)
    """

    def __init__(
        self,
        config: Optional[ROS2BridgeConfig] = None,
        sim_plant: Optional[AbstractPlant] = None,
        seed: int = 42,
    ):
        self.cfg = config if config is not None else ROS2BridgeConfig()
        dt = 1.0 / self.cfg.control_rate_hz
        super().__init__(
            state_dim=12,
            control_dim=6,
            dt=dt,
            num_regimes=self.cfg.num_regimes,
        )

        self.backing_plant = (
            sim_plant
            if sim_plant is not None
            else UnitreeGo2MuJoCoPlant(
                dt=dt,
                provide_nominal_jacobians=self.cfg.use_isaac_nominal_jacobians,
                seed=seed,
            )
        )

        # Latest sensor state buffers (12-DOF physical joints + IMU)
        self.latest_q12 = np.zeros(12, dtype=float)
        self.latest_dq12 = np.zeros(12, dtype=float)
        self.latest_imu_rpy = np.zeros(3, dtype=float)
        self.latest_imu_gyro = np.zeros(3, dtype=float)
        self.latest_foot_forces = np.zeros(4, dtype=float)  # [FL, FR, RL, RR] normal forces [N]
        self.latest_x = np.zeros(12, dtype=float)
        self.latest_isaac_jacobians: Optional[
            Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        ] = None

        # Action Delay Compensation Ring Buffer U_hist = {(t_j, u_j)} for variable 2-5 ms ROS 2 latency
        self.action_delay_buffer: Deque[Tuple[float, np.ndarray]] = deque(
            maxlen=max(2, int(self.cfg.action_delay_buffer_len))
        )
        self.latest_latency_ms: float = float(self.cfg.nominal_ros2_latency_ms)
        self._step_clock_s: float = 0.0

        # Internal EKF filtered velocity states for attenuating impact spikes in Mode 2 Secant
        self._ekf_dz_filtered: float = 0.0
        self._ekf_dq12_filtered: np.ndarray = np.zeros(12, dtype=float)

        # Instantiate neural compensator and SlowJacobianLearner
        self.compensator = MLPCompensator(
            state_dim=12, control_dim=6, hidden_dim=10, seed=101
        )
        self.learner = SlowJacobianLearner(
            compensator=self.compensator,
            state_dim=12,
            control_dim=6,
            mode=self.cfg.learner_mode,
            buffer_size=self.cfg.buffer_size,
            num_regimes=self.cfg.num_regimes,
            stratified=True,
            eta=self.cfg.eta,
            damping_lambda=self.cfg.damping_lambda,
        )

        # Optional live ROS 2 Node initialization
        self.ros_node: Optional[object] = None
        if RCLPY_AVAILABLE and rclpy.ok():
            self._init_ros2_interfaces()

    def _init_ros2_interfaces(self) -> None:
        """Initialize ROS 2 subscribers and publishers when `rclpy` is running."""
        self.ros_node = rclpy.create_node(self.cfg.node_name)
        self._pub_cmd = self.ros_node.create_publisher(
            Float64MultiArray, self.cfg.lowcmd_topic, 10
        )
        self._pub_diag = self.ros_node.create_publisher(
            Float64MultiArray, self.cfg.diagnostics_topic, 10
        )
        self._sub_state = self.ros_node.create_subscription(
            Float64MultiArray,
            self.cfg.lowstate_topic,
            self._on_lowstate_msg,
            10,
        )

    def _on_lowstate_msg(self, msg: object) -> None:
        """Parse incoming `/lowstate` telemetry array (simulator or Go2 SDK2 relay)."""
        data = np.asarray(getattr(msg, "data", []), dtype=float)
        if data.size >= 12:
            self.latest_x = data[:12].copy()
        if data.size >= 16:
            self.latest_foot_forces = data[12:16].copy()

    def project_12dof_to_generalized_state(
        self,
        q12: np.ndarray,
        dq12: np.ndarray,
        imu_rpy: np.ndarray,
        imu_gyro: np.ndarray,
        base_z_err: float = 0.0,
        base_dz: float = 0.0,
    ) -> np.ndarray:
        """
        Project raw 12-DOF Unitree Go2 joint measurements and IMU orientation
        into the 12D generalized state vector x_k = [q_k; dq_k] in R^{12}.

        This is a lightweight, hand-crafted projection intended for live ROS 2
        telemetry. The MuJoCo experiments do not use it: there the state comes
        from `UnitreeGo2MuJoCoPlant.extract_generalized_state` (synergy-basis
        projection blended with IMU attitude and base heave).
        """
        q_gen = np.array([
            base_z_err,
            imu_rpy[1],                          # Torso pitch
            imu_rpy[0],                          # Torso roll
            0.5 * (q12[1] + q12[4]),             # Front HFE mean (FL, FR)
            0.5 * (q12[7] + q12[10]),            # Rear HFE mean (RL, RR)
            0.25 * (q12[2] + q12[5] + q12[8] + q12[11]),  # Mean KFE
        ], dtype=float)
        dq_gen = np.array([
            base_dz,
            imu_gyro[1],
            imu_gyro[0],
            0.5 * (dq12[1] + dq12[4]),
            0.5 * (dq12[7] + dq12[10]),
            0.25 * (dq12[2] + dq12[5] + dq12[8] + dq12[11]),
        ], dtype=float)
        return np.concatenate([q_gen, dq_gen])

    def map_generalized_control_to_lowcmd(self, u_gen: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Convert generalized 6D control command u_k into the 12-joint Unitree Go2
        `LowCmd` motor command dictionary with hardware torque saturation limits.
        """
        tau_12 = self.backing_plant.map_to_12dof_torques(u_gen)
        tau_12 = np.clip(
            tau_12, -self.cfg.max_joint_torque_nm, self.cfg.max_joint_torque_nm
        )
        return {
            "tau_ff": tau_12,
            "q_des": np.zeros(12, dtype=float),
            "dq_des": np.zeros(12, dtype=float),
            "kp": np.zeros(12, dtype=float),
            "kd": np.zeros(12, dtype=float),
        }

    def filter_ekf_torso_velocity(
        self,
        raw_z_err: float,
        raw_dz: float,
        dq12: np.ndarray,
        foot_forces: Optional[np.ndarray] = None,
    ) -> Tuple[float, float, np.ndarray]:
        """
        Contact-probability-gated EKF velocity pre-filter attenuating torso heave
        velocity (dz) and joint velocity (dq12) impact spikes before finite-difference
        inverse dynamics and Mode 2 Secant curvature estimation.
        """
        forces = self.latest_foot_forces if foot_forces is None else np.asarray(foot_forces, dtype=float)
        # Logistic stance contact probabilities p_contact,i in (0, 1) across [FL, FR, RL, RR]
        logits = np.clip(
            (forces - self.cfg.foot_contact_threshold_n) / max(self.cfg.foot_contact_temp_n, 1e-3),
            -20.0,
            20.0,
        )
        p_contact = 1.0 / (1.0 + np.exp(-logits))
        stance_confidence = float(np.mean(p_contact))

        # Adaptive filter gain: stronger smoothing during low-confidence impact/slip transitions
        alpha_eff = float(np.clip(self.cfg.ekf_vel_alpha * (0.75 + 0.25 * stance_confidence), 0.50, 0.95))
        self._ekf_dz_filtered = (1.0 - alpha_eff) * self._ekf_dz_filtered + alpha_eff * float(raw_dz)
        self._ekf_dq12_filtered = (1.0 - alpha_eff) * self._ekf_dq12_filtered + alpha_eff * np.asarray(dq12, dtype=float)
        return float(raw_z_err), float(self._ekf_dz_filtered), self._ekf_dq12_filtered.copy()

    def push_action_delay_buffer(
        self, u_gen: np.ndarray, timestamp_s: Optional[float] = None
    ) -> None:
        """Record dispatched control command u_k with hardware timestamp into the ring buffer."""
        t_now = self._step_clock_s if timestamp_s is None else float(timestamp_s)
        self.action_delay_buffer.append((t_now, np.asarray(u_gen, dtype=float).copy()))

    def get_delay_compensated_control(
        self, u_current: np.ndarray, latency_ms: Optional[float] = None
    ) -> np.ndarray:
        """
        Reconstruct the effective control wrench u_k^{eff} acting over [t_k, t_{k+1}]
        under variable ROS 2 communication latency tau_lat in [2, 5] ms using
        Fractional First-Order Hold (FOH) interpolation:
            u_k^{eff} = (1 - alpha_lat) * u_k + alpha_lat * u_{k-d}
        where alpha_lat = clip(tau_lat / dt, 0, 1).
        """
        u_curr = np.asarray(u_current, dtype=float)
        if len(self.action_delay_buffer) == 0:
            return u_curr.copy()

        tau_ms = self.latest_latency_ms if latency_ms is None else float(latency_ms)
        tau_s = 1e-3 * float(
            np.clip(tau_ms, self.cfg.min_ros2_latency_ms, self.cfg.max_ros2_latency_ms)
        )
        frac_steps = tau_s / max(self.dt, 1e-6)
        int_delay = int(np.floor(frac_steps))
        alpha_lat = float(np.clip(frac_steps - int_delay, 0.0, 1.0))

        hist_list = list(self.action_delay_buffer)
        idx_recent = max(0, len(hist_list) - 1 - int_delay)
        idx_prev = max(0, idx_recent - 1)
        u_recent = hist_list[idx_recent][1] if int_delay > 0 else u_curr
        u_prev = hist_list[idx_prev][1]
        return (1.0 - alpha_lat) * u_recent + alpha_lat * u_prev

    def predict_lead_state(
        self, x_delayed: np.ndarray, latency_ms: Optional[float] = None
    ) -> np.ndarray:
        """
        Forward-propagate delayed state x_k by the measured ROS 2 transport latency
        tau_lat in [2, 5] ms (Smith-like tangent state predictor) to align control
        evaluation with physical actuator execution.
        """
        x_d = np.asarray(x_delayed, dtype=float)
        tau_ms = self.latest_latency_ms if latency_ms is None else float(latency_ms)
        tau_s = 1e-3 * float(
            np.clip(tau_ms, self.cfg.min_ros2_latency_ms, self.cfg.max_ros2_latency_ms)
        )
        u_last = (
            self.action_delay_buffer[-1][1]
            if len(self.action_delay_buffer) > 0
            else np.zeros(6, dtype=float)
        )
        f_nom = self.backing_plant._nominal_nonlinear_forces(x_d)
        ddq_pred = self.backing_plant.M0_inv @ (u_last - f_nom)
        q_pred = x_d[:6] + tau_s * x_d[6:] + 0.5 * (tau_s ** 2) * ddq_pred
        dq_pred = x_d[6:] + tau_s * ddq_pred
        return np.concatenate([q_pred, dq_pred])

    def reset(self, x0: Optional[np.ndarray] = None) -> np.ndarray:
        self.action_delay_buffer.clear()
        self._step_clock_s = 0.0
        self._ekf_dz_filtered = 0.0
        self._ekf_dq12_filtered.fill(0.0)
        self.latest_x = self.backing_plant.reset(x0)
        return self.latest_x.copy()

    def step(
        self,
        x: np.ndarray,
        u: np.ndarray,
        w: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        lowcmd = self.map_generalized_control_to_lowcmd(u)
        if self.ros_node is not None and RCLPY_AVAILABLE:
            msg = Float64MultiArray()
            msg.data = lowcmd["tau_ff"].tolist()
            self._pub_cmd.publish(msg)

        self.push_action_delay_buffer(u, timestamp_s=self._step_clock_s)
        self._step_clock_s += self.dt
        x_next = self.backing_plant.step(x, u, w=w)
        self.latest_x = x_next.copy()
        return x_next

    def compute_base_control(self, x: np.ndarray, x_ref: np.ndarray) -> np.ndarray:
        return self.backing_plant.compute_base_control(x, x_ref)

    def compute_residual_error(
        self,
        x: np.ndarray,
        x_next: np.ndarray,
        u: np.ndarray,
        x_ref: np.ndarray,
        x_ref_next: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        u_eval = (
            self.get_delay_compensated_control(u)
            if self.cfg.enable_delay_compensation
            else u
        )
        return self.backing_plant.compute_residual_error(x, x_next, u_eval, x_ref, x_ref_next)

    def get_nominal_jacobians(
        self, x: np.ndarray, u: np.ndarray
    ) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        """
        Return nominal (df_dx, df_du, du_base_dx, de_dx) when
        `use_isaac_nominal_jacobians` is True, or `None` when False to engage the
        Model-Free Secant (Mode 2) estimator.

        Priority: externally injected `latest_isaac_jacobians` (e.g. received
        over ROS 2) first, otherwise the analytic ZOH Jacobians of the backing
        MuJoCo plant.
        """
        if not self.cfg.use_isaac_nominal_jacobians:
            return None
        if self.latest_isaac_jacobians is not None:
            return self.latest_isaac_jacobians
        self.backing_plant.provide_nominal_jacobians = True
        return self.backing_plant.get_nominal_jacobians(x, u)

    def get_regime_label(self, x: np.ndarray) -> int:
        return self.backing_plant.get_regime_label(x)

    def get_reference(self, k: int) -> np.ndarray:
        return self.backing_plant.get_reference(k)

    def set_deployment_mismatch(self, active: bool) -> None:
        """Forward deployment mismatch toggle to the underlying plant."""
        if hasattr(self.backing_plant, "set_deployment_mismatch"):
            self.backing_plant.set_deployment_mismatch(active)


# Unified Hardware Abstraction Layer (HAL) alias:
# UnitreeGo2RealPlant and UnitreeGo2ROS2Bridge share the identical interface
UnitreeGo2RealPlant = UnitreeGo2ROS2Bridge
