"""
UnitreeGo2MuJoCoPlant & UnitreeGo2MuJoCoEnsemble:
Genuine 18-DOF articulated rigid-body physics simulation in MuJoCo (`mujoco`)
for the 12-DOF Unitree Go2 Edu quadruped robot, implementing the unified
Hardware Abstraction Layer (`AbstractPlant`).

Paper Reference:
    Benchmark plant for V. Lippi & S. Galatolo (ROBOVIS 2027), "From Distributional
    Operators to Single-Trajectory Simulated Quadruped Control: Online
    Slow-Jacobian Surrogates and Stratified Experience Replay."
    Connects the 256-robot distributional STO ensemble oracle of S. Galatolo &
    V. Lippi (2026, arXiv:2611.15649, https://github.com/VittorioFreiburg/sto-adaptive-control)
    with single-trajectory 100 Hz quadruped control and Action Error exposure
    (V. Lippi, ICINCO 2026, arXiv:2610.22084, https://github.com/VittorioFreiburg/Action-Error).

Physical Model Architecture (18-DOF Articulated Rigid-Body System):
  - Floating Base (`trunk`): 6 DOFs (3D position in R^3, unit quaternion in SO(3),
    `nq = 19`, `nv = 18`). Nominal robot mass = 15.0 kg (trunk + 4x [hip, thigh, calf]).
  - 12 Actuated Joints (`nu = 12`):
    Legs: FL (Front-Left), FR (Front-Right), RL (Rear-Left), RR (Rear-Right)
    Joints per leg: HAA (roll), HFE (pitch), KFE (knee pitch).
    Actuator torque limits: +/- 23.7 Nm, rotor armature inertia, joint damping,
    and spherical foot contact pads (nominal rigid mu = 0.85, solref = [0.006, 1.0]).
  - Dynamic Mismatch Scenarios (Runtime Reconfigurable at t = 3.5 s):
    1. Unmodeled 3.8 kg asymmetric cargo box mounted front-left on the torso
       at offset (+0.14, +0.06, +0.08) m (visual alpha 0.0 -> 0.95).
    2. Runtime alteration of ground contact friction cone and viscoelastic
       contact compliance (`compliant`: mu = 0.50, solref = [0.022, 0.72],
       `slippery`, `yielding`, `rigid`).
  - Substepped Physics Integration (100% Pure `mujoco.mj_step`):
    Advances full MuJoCo physics at 500 Hz substeps (`sim_dt = 0.002` s)
    with outer adaptive control updates at `dt = 0.01` s (100 Hz) over the
    26.0 s dynamic evaluation protocol (Phase 1 [0, 3.5), Phase 2 [3.5, 7.0),
    Phase 3a [7.0, 12.5), Phase 3-Hold [12.5, 16.0], Phase 3b [16.0, 26.0]).

MuJoCo features showcased in this module:
  - MJCF model with primitive geoms (box / capsule / cylinder / sphere), a free
    joint, 12 torque `motor` actuators, and IMU / frame / touch sensors.
    Solver options: `implicitfast` integrator, `elliptic` friction cone,
    `impratio = 10`.
  - Runtime model editing without recompilation: `model.body_mass`,
    `model.body_pos`, `model.body_inertia` (payload), `model.geom_friction`,
    `model.geom_solref` (terrain), `model.mat_rgba` (payload visibility).
  - `mj_jacSite` foot Jacobians for virtual-model (VMC) stance forces,
    `mj_contactForce` for foot normal forces, `mj_rne` on a nominal twin model
    to measure the true unmodeled disturbance (`compute_unmodeled_disturbance`).
  - Many `MjData` instances sharing one `MjModel` for the 256-robot ensemble
    (`UnitreeGo2MuJoCoEnsemble`).

Model fidelity note:
  The MJCF is a simplified Go2-like model (primitive geometry, hand-set
  inertias, total mass 15.0 kg); it is not the official Unitree mesh model.

MJCF single source of truth:
  The model lives in the `UNITREE_GO2_EDU_MJCF_XML` string below.
  `ensure_go2_mjcf_asset()` (called by every plant constructor) rewrites
  `assets/unitree_go2_edu.xml` whenever it differs from that string, so edit
  the string, not the XML file.

Generalized 12D state used by the learner, x_k = [q_k; dq_k] (see
`_build_synergy_basis` and `extract_generalized_state`):
  q[0] heave / crouch synergy (blended with base height)
  q[1] fore-aft pitch synergy (blended with IMU pitch)
  q[2] lateral HAA / roll synergy (blended with IMU roll)
  q[3] diagonal trot-pair HFE synergy (FL+RR vs FR+RL)
  q[4] diagonal trot-pair KFE synergy
  q[5] collective leg-flexion synergy
  dq[0..5] corresponding (EKF-smoothed) velocities.
  The control u_k in R^6 lives in the same synergy space and is mapped to the
  12 motors by `T_alloc = g_alloc * V_synergy`.
"""

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import mujoco
from scipy.linalg import expm

from .abstract_plant import AbstractPlant


@dataclass
class UnitreeGo2Config:
    """
    Physical and control parameters for the Unitree Go2 Edu quadruped.

    Coordinates (12-DOF Joint Space + Projected Base Dynamics):
      Leg order: 0: FL (Front-Left), 1: FR (Front-Right),
                 2: RL (Rear-Left),  3: RR (Rear-Right)
      Joints per leg (3): HAA (roll), HFE (hip pitch), KFE (knee pitch).
    """
    dt: float = 0.01                   # 100 Hz outer adaptive control loop
    nominal_mass: float = 15.0         # Unitree Go2 Edu nominal mass [kg]
    payload_mass_shift: float = 3.8    # Unmodeled asymmetric payload [kg]
    payload_com_offset: Tuple[float, float, float] = (0.14, 0.06, 0.08)
    standing_hip_angle: float = 0.8536 # Nominal IK standing HFE angle at z=-0.28 m [rad]
    standing_knee_angle: float = -1.7072 # Nominal IK standing KFE angle [rad]
    torque_limit: float = 23.7         # Unitree Go2 motor limit [Nm]
    num_regimes: int = 4               # 4 gait/contact regimes for StratifiedReplayBuffer


UNITREE_GO2_EDU_MJCF_XML = """<mujoco model="unitree_go2_edu">
  <compiler angle="radian" coordinate="local" inertiafromgeom="false"/>

  <visual>
    <global offwidth="1920" offheight="1080"/>
    <quality shadowsize="4096" offsamples="4"/>
    <headlight ambient="0.45 0.45 0.45" diffuse="0.75 0.75 0.75" specular="0.25 0.25 0.25"/>
  </visual>

  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic" impratio="10.0" iterations="50" ls_iterations="10"/>

  <default>
    <joint armature="0.018" damping="1.8" limited="true"/>
    <geom condim="3" contype="1" conaffinity="1" friction="0.85 0.02 0.01" solref="0.006 1.0" solimp="0.9 0.95 0.001"/>
    <motor ctrllimited="true" ctrlrange="-23.7 23.7" forcelimited="true" forcerange="-23.7 23.7" gear="1.0"/>
  </default>

  <asset>
    <texture name="grid" type="2d" builtin="checker" rgb1=".18 .24 .30" rgb2=".26 .34 .42" width="512" height="512" mark="edge" markrgb=".4 .5 .6"/>
    <material name="grid_mat" texture="grid" texrepeat="4 4" texuniform="true" reflectance="0.15"/>
    <material name="trunk_mat" rgba="0.22 0.25 0.30 1.0"/>
    <material name="leg_mat" rgba="0.32 0.36 0.42 1.0"/>
    <material name="foot_mat" rgba="0.10 0.72 0.55 1.0"/>
    <material name="payload_mat" rgba="0.88 0.24 0.16 0.0"/>
  </asset>

  <worldbody>
    <light directional="true" diffuse=".8 .8 .8" specular=".2 .2 .2" pos="0 0 4" dir="0 0 -1" castshadow="true"/>
    <geom name="floor" type="plane" size="25 25 0.1" material="grid_mat" contype="1" conaffinity="7" friction="0.85 0.02 0.01" solref="0.006 1.0"/>

    <!-- Floating-Base Torso (Nominal trunk mass = 6.920 kg; total robot mass = 15.000 kg) -->
    <body name="trunk" pos="0 0 0.342">
      <freejoint name="floating_base"/>
      <inertial pos="0.021 0.0 -0.005" mass="6.920" diaginertia="0.0792 0.2085 0.2265"/>
      <geom name="trunk_geom" type="box" size="0.188 0.095 0.057" material="trunk_mat" contype="2" conaffinity="1"/>
      <site name="imu" pos="0 0 0" size="0.01"/>

      <!-- Unmodeled Asymmetric Payload mounted Front-Left on Torso (+0.14, +0.06, +0.08 m) -->
      <body name="asymmetric_payload" pos="0.14 0.06 0.08">
        <inertial pos="0 0 0" mass="1e-6" diaginertia="1e-8 1e-8 1e-8"/>
        <geom name="payload_geom" type="box" size="0.055 0.045 0.035" material="payload_mat" contype="2" conaffinity="1"/>
      </body>

      <!-- ==================== FRONT-LEFT (FL) LEG ==================== -->
      <body name="FL_hip" pos="0.1934 0.0465 0.0">
        <inertial pos="-0.005 0.010 0.0" mass="0.678" diaginertia="0.0008 0.0011 0.0009"/>
        <joint name="FL_HAA" axis="1 0 0" range="-1.0472 1.0472" armature="0.015" damping="1.5"/>
        <geom name="FL_hip_geom" type="cylinder" size="0.032 0.025" euler="1.5708 0 0" material="leg_mat" contype="0" conaffinity="0"/>

        <body name="FL_thigh" pos="0.0 0.0955 0.0">
          <inertial pos="-0.003 0.0 -0.095" mass="1.152" diaginertia="0.0058 0.0055 0.0011"/>
          <joint name="FL_HFE" axis="0 1 0" range="-1.5708 3.4907" armature="0.018" damping="1.8"/>
          <geom name="FL_thigh_geom" type="capsule" fromto="0 0 0 0 0 -0.213" size="0.020" material="leg_mat" contype="0" conaffinity="0"/>

          <body name="FL_calf" pos="0.0 0.0 -0.213">
            <inertial pos="0.005 0.0 -0.115" mass="0.190" diaginertia="0.0012 0.0012 0.0002"/>
            <joint name="FL_KFE" axis="0 1 0" range="-2.7227 -0.8378" armature="0.018" damping="1.8"/>
            <geom name="FL_calf_geom" type="capsule" fromto="0 0 0 0 0 -0.213" size="0.015" material="leg_mat" contype="0" conaffinity="0"/>
            <geom name="FL_foot_geom" type="sphere" pos="0 0 -0.213" size="0.022" material="foot_mat" contype="4" conaffinity="1" friction="0.85 0.02 0.01" solref="0.006 0.95"/>
            <site name="FL_foot_site" pos="0 0 -0.213" size="0.023"/>
          </body>
        </body>
      </body>

      <!-- ==================== FRONT-RIGHT (FR) LEG ==================== -->
      <body name="FR_hip" pos="0.1934 -0.0465 0.0">
        <inertial pos="-0.005 -0.010 0.0" mass="0.678" diaginertia="0.0008 0.0011 0.0009"/>
        <joint name="FR_HAA" axis="1 0 0" range="-1.0472 1.0472" armature="0.015" damping="1.5"/>
        <geom name="FR_hip_geom" type="cylinder" size="0.032 0.025" euler="1.5708 0 0" material="leg_mat" contype="0" conaffinity="0"/>

        <body name="FR_thigh" pos="0.0 -0.0955 0.0">
          <inertial pos="-0.003 0.0 -0.095" mass="1.152" diaginertia="0.0058 0.0055 0.0011"/>
          <joint name="FR_HFE" axis="0 1 0" range="-1.5708 3.4907" armature="0.018" damping="1.8"/>
          <geom name="FR_thigh_geom" type="capsule" fromto="0 0 0 0 0 -0.213" size="0.020" material="leg_mat" contype="0" conaffinity="0"/>

          <body name="FR_calf" pos="0.0 0.0 -0.213">
            <inertial pos="0.005 0.0 -0.115" mass="0.190" diaginertia="0.0012 0.0012 0.0002"/>
            <joint name="FR_KFE" axis="0 1 0" range="-2.7227 -0.8378" armature="0.018" damping="1.8"/>
            <geom name="FR_calf_geom" type="capsule" fromto="0 0 0 0 0 -0.213" size="0.015" material="leg_mat" contype="0" conaffinity="0"/>
            <geom name="FR_foot_geom" type="sphere" pos="0 0 -0.213" size="0.022" material="foot_mat" contype="4" conaffinity="1" friction="0.85 0.02 0.01" solref="0.006 0.95"/>
            <site name="FR_foot_site" pos="0 0 -0.213" size="0.023"/>
          </body>
        </body>
      </body>

      <!-- ==================== REAR-LEFT (RL) LEG ==================== -->
      <body name="RL_hip" pos="-0.1934 0.0465 0.0">
        <inertial pos="0.005 0.010 0.0" mass="0.678" diaginertia="0.0008 0.0011 0.0009"/>
        <joint name="RL_HAA" axis="1 0 0" range="-1.0472 1.0472" armature="0.015" damping="1.5"/>
        <geom name="RL_hip_geom" type="cylinder" size="0.032 0.025" euler="1.5708 0 0" material="leg_mat" contype="0" conaffinity="0"/>

        <body name="RL_thigh" pos="0.0 0.0955 0.0">
          <inertial pos="-0.003 0.0 -0.095" mass="1.152" diaginertia="0.0058 0.0055 0.0011"/>
          <joint name="RL_HFE" axis="0 1 0" range="-1.5708 3.4907" armature="0.018" damping="1.8"/>
          <geom name="RL_thigh_geom" type="capsule" fromto="0 0 0 0 0 -0.213" size="0.020" material="leg_mat" contype="0" conaffinity="0"/>

          <body name="RL_calf" pos="0.0 0.0 -0.213">
            <inertial pos="0.005 0.0 -0.115" mass="0.190" diaginertia="0.0012 0.0012 0.0002"/>
            <joint name="RL_KFE" axis="0 1 0" range="-2.7227 -0.8378" armature="0.018" damping="1.8"/>
            <geom name="RL_calf_geom" type="capsule" fromto="0 0 0 0 0 -0.213" size="0.015" material="leg_mat" contype="0" conaffinity="0"/>
            <geom name="RL_foot_geom" type="sphere" pos="0 0 -0.213" size="0.022" material="foot_mat" contype="4" conaffinity="1" friction="0.85 0.02 0.01" solref="0.006 0.95"/>
            <site name="RL_foot_site" pos="0 0 -0.213" size="0.023"/>
          </body>
        </body>
      </body>

      <!-- ==================== REAR-RIGHT (RR) LEG ==================== -->
      <body name="RR_hip" pos="-0.1934 -0.0465 0.0">
        <inertial pos="0.005 -0.010 0.0" mass="0.678" diaginertia="0.0008 0.0011 0.0009"/>
        <joint name="RR_HAA" axis="1 0 0" range="-1.0472 1.0472" armature="0.015" damping="1.5"/>
        <geom name="RR_hip_geom" type="cylinder" size="0.032 0.025" euler="1.5708 0 0" material="leg_mat" contype="0" conaffinity="0"/>

        <body name="RR_thigh" pos="0.0 -0.0955 0.0">
          <inertial pos="-0.003 0.0 -0.095" mass="1.152" diaginertia="0.0058 0.0055 0.0011"/>
          <joint name="RR_HFE" axis="0 1 0" range="-1.5708 3.4907" armature="0.018" damping="1.8"/>
          <geom name="RR_thigh_geom" type="capsule" fromto="0 0 0 0 0 -0.213" size="0.020" material="leg_mat" contype="0" conaffinity="0"/>

          <body name="RR_calf" pos="0.0 0.0 -0.213">
            <inertial pos="0.005 0.0 -0.115" mass="0.190" diaginertia="0.0012 0.0012 0.0002"/>
            <joint name="RR_KFE" axis="0 1 0" range="-2.7227 -0.8378" armature="0.018" damping="1.8"/>
            <geom name="RR_calf_geom" type="capsule" fromto="0 0 0 0 0 -0.213" size="0.015" material="leg_mat" contype="0" conaffinity="0"/>
            <geom name="RR_foot_geom" type="sphere" pos="0 0 -0.213" size="0.022" material="foot_mat" contype="4" conaffinity="1" friction="0.85 0.02 0.01" solref="0.006 0.95"/>
            <site name="RR_foot_site" pos="0 0 -0.213" size="0.023"/>
          </body>
        </body>
      </body>
    </body>
  </worldbody>

  <actuator>
    <motor name="FL_HAA_motor" joint="FL_HAA"/>
    <motor name="FL_HFE_motor" joint="FL_HFE"/>
    <motor name="FL_KFE_motor" joint="FL_KFE"/>
    <motor name="FR_HAA_motor" joint="FR_HAA"/>
    <motor name="FR_HFE_motor" joint="FR_HFE"/>
    <motor name="FR_KFE_motor" joint="FR_KFE"/>
    <motor name="RL_HAA_motor" joint="RL_HAA"/>
    <motor name="RL_HFE_motor" joint="RL_HFE"/>
    <motor name="RL_KFE_motor" joint="RL_KFE"/>
    <motor name="RR_HAA_motor" joint="RR_HAA"/>
    <motor name="RR_HFE_motor" joint="RR_HFE"/>
    <motor name="RR_KFE_motor" joint="RR_KFE"/>
  </actuator>

  <sensor>
    <framequat name="imu_quat" objtype="site" objname="imu"/>
    <gyro name="imu_gyro" site="imu"/>
    <accelerometer name="imu_acc" site="imu"/>
    <framepos name="base_pos" objtype="site" objname="imu"/>
    <framelinvel name="base_linvel" objtype="site" objname="imu"/>
    <touch name="FL_touch" site="FL_foot_site"/>
    <touch name="FR_touch" site="FR_foot_site"/>
    <touch name="RL_touch" site="RL_foot_site"/>
    <touch name="RR_touch" site="RR_foot_site"/>
  </sensor>
</mujoco>
"""


def ensure_go2_mjcf_asset(asset_path: Optional[Path] = None) -> Path:
    """Write or verify the Unitree Go2 Edu MJCF XML asset file on disk."""
    if asset_path is None:
        asset_path = Path(__file__).resolve().parent / "assets" / "unitree_go2_edu.xml"
    asset_path.parent.mkdir(parents=True, exist_ok=True)
    if not asset_path.exists() or asset_path.read_text(encoding="utf-8") != UNITREE_GO2_EDU_MJCF_XML:
        asset_path.write_text(UNITREE_GO2_EDU_MJCF_XML, encoding="utf-8")
    return asset_path


def quat_to_rpy(quat_wxyz: np.ndarray) -> np.ndarray:
    """Convert unit quaternion [w, x, y, z] to roll-pitch-yaw [r, p, y] in radians."""
    w, x, y, z = float(quat_wxyz[0]), float(quat_wxyz[1]), float(quat_wxyz[2]), float(quat_wxyz[3])
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = np.arctan2(sinr_cosp, cosr_cosp)

    sinp = 2.0 * (w * y - z * x)
    pitch = np.arcsin(np.clip(sinp, -1.0, 1.0))

    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = np.arctan2(siny_cosp, cosy_cosp)
    return np.array([roll, pitch, yaw], dtype=float)


def rpy_to_quat(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Convert Euler [roll, pitch, yaw] in radians to unit quaternion [w, x, y, z]."""
    cr, sr = np.cos(0.5 * roll), np.sin(0.5 * roll)
    cp, sp = np.cos(0.5 * pitch), np.sin(0.5 * pitch)
    cy, sy = np.cos(0.5 * yaw), np.sin(0.5 * yaw)
    return np.array([
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ], dtype=float)


def ik_2link(xf: float, zf: float, L: float = 0.213) -> Tuple[float, float]:
    """Analytic 2-link sagittal leg inverse kinematics for Unitree Go2 thigh/calf."""
    r2 = float(np.clip(xf * xf + zf * zf, 0.04 * 0.04, (1.96 * L) ** 2))
    ck = float(np.clip((r2 - 2.0 * L * L) / (2.0 * L * L), -0.99, 0.99))
    kfe = -float(np.arccos(ck))
    hfe = -float(np.arctan2(xf, -zf)) - 0.5 * kfe
    return hfe, kfe


def zoh_discrete(A_c: np.ndarray, B_c: np.ndarray, dt: float) -> Tuple[np.ndarray, np.ndarray]:
    """Exact Zero-Order-Hold discretization via block matrix exponential."""
    nx = A_c.shape[0]
    nu = B_c.shape[1]
    M = np.zeros((nx + nu, nx + nu), dtype=float)
    M[:nx, :nx] = A_c * dt
    M[:nx, nx:] = B_c * dt
    em = expm(M)
    return em[:nx, :nx].copy(), em[:nx, nx:].copy()


def _build_synergy_basis() -> np.ndarray:
    """
    Construct the 12x6 orthonormal whole-body synergy basis V_synergy.

    Rows follow the motor order [FL, FR, RL, RR] x [HAA, HFE, KFE]; columns are:
      0: heave / crouch (all HFE vs. all KFE)    3: diagonal-pair HFE (FL+RR vs. FR+RL)
      1: pitch (front legs vs. rear legs)         4: diagonal-pair KFE (FL+RR vs. FR+RL)
      2: roll  (left HAA vs. right HAA)           5: collective HFE+KFE flexion
    The complementary projector Pi_null = I - V V^T spans the 6 joint-space
    directions not controlled by the synergy PD loop.
    """
    V = np.zeros((12, 6), dtype=float)
    s8 = 1.0 / np.sqrt(8.0)
    V[[1, 4, 7, 10], 0] = -s8
    V[[2, 5, 8, 11], 0] = s8
    V[[1, 2, 4, 5], 1] = s8
    V[[7, 8, 10, 11], 1] = -s8
    V[[0, 6], 2] = 0.5
    V[[3, 9], 2] = -0.5
    V[[1, 10], 3] = 0.5
    V[[4, 7], 3] = -0.5
    V[[2, 11], 4] = 0.5
    V[[5, 8], 4] = -0.5
    V[[1, 2, 4, 5, 7, 8, 10, 11], 5] = s8
    return V


def _trot_qref_and_phase(t: float, q12_s: np.ndarray, V: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    """Smooth 26.0 s trotting + Hold (12.5-16.0 s) + Phase 3b (2.70 -> 2.85 Hz) reference."""
    if t < 0.4:
        aa = 0.5 * (1.0 - np.cos(np.pi * t / 0.4))
    elif 12.15 <= t < 12.5:
        aa = 0.5 * (1.0 + np.cos(np.pi * (t - 12.15) / 0.35))
    elif 12.5 <= t <= 16.0:
        aa = 0.0
    elif 16.0 < t <= 16.4:
        aa = 0.5 * (1.0 - np.cos(np.pi * (t - 16.0) / 0.4))
    else:
        aa = 1.0

    s3b = 0.5 * (1.0 + np.tanh((t - 16.2) / 0.35))
    ax = (0.062 + 0.008 * s3b) * aa
    al = (0.058 + 0.007 * s3b) * aa
    ap = 0.004 * aa
    f1, f2 = 2.70, 2.85
    ph_b = (
        2.0 * np.pi * f1 * t
        if t <= 16.0
        else 2.0 * np.pi * f1 * 16.0 + 2.0 * np.pi * f2 * (t - 16.0)
    )

    phases_0 = [0.0, np.pi, np.pi, 0.0]
    sp = np.zeros(4, dtype=float)
    q12 = q12_s.copy()
    for i, ph0 in enumerate(phases_0):
        ph = ph_b + ph0
        s = float(np.sin(ph))
        sp[i] = s
        h, k = ik_2link(
            -ax * float(np.cos(ph)),
            -0.28 + (al * s * s if s > 0.0 else -ap * s * s),
        )
        q12[3 * i + 1] = h
        q12[3 * i + 2] = k
    return V.T @ (q12 - q12_s), sp, float(aa)


def _vmc_step_substep(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    V: np.ndarray,
    Pi_null: np.ndarray,
    T_alloc: np.ndarray,
    q12_s: np.ndarray,
    z0: float,
    kp_v: np.ndarray,
    kd_v: np.ndarray,
    M0_trot_ff: np.ndarray,
    foot_sids: List[int],
    jacp: np.ndarray,
    xy_anchor: np.ndarray,
    in_stand: List[bool],
    qr_step: np.ndarray,
    dqr_step: np.ndarray,
    ddqr_step: np.ndarray,
    g_hold: np.ndarray,
    sp: np.ndarray,
    aa: float,
    stand_only: bool = False,
    tau_noise: Optional[np.ndarray] = None,
    use_closed_loop_pd: bool = True,
    u_open_loop: Optional[np.ndarray] = None,
) -> None:
    """Execute one 500 Hz MuJoCo substep with onboard PD, 3D VMC posture stabilization, and nullspace passivity.

    Closed-loop mode (`use_closed_loop_pd=True`) composes the 12 motor torques as
        tau = V u_base_sub - T_alloc g_hold      (synergy PD + adaptive compensation)
            + tau_vmc                            (stance-foot virtual forces via mj_jacSite)
            + tau_null                           (null-space posture stiffness)
    then clips to +/- 23.7 Nm, writes `data.ctrl` and calls `mujoco.mj_step`.
    Open-loop mode applies `T_alloc @ u_open_loop` plus passive damping only.
    `xy_anchor` and `in_stand` are mutated in place (standing-hold anchoring).
    """
    s_roll = np.array([-1.0, 1.0, -1.0, 1.0], dtype=float)
    s_pitch = np.array([1.0, 1.0, -1.0, -1.0], dtype=float)
    s_left = np.array([1.0, -1.0, 1.0, -1.0], dtype=float)

    q12 = data.qpos[7:19]
    dq12 = data.qvel[6:18]

    if not use_closed_loop_pd:
        u_ol = np.zeros(6, dtype=float) if u_open_loop is None else u_open_loop
        tau_syn_sub = T_alloc @ u_ol
        # Passive hardware motor winding damping (zero feedforward torque holding)
        tau_damp = -3.5 * (V @ (V.T @ dq12))
        tau_null = Pi_null @ (-35.0 * (q12 - q12_s) - 4.5 * dq12)
        ctrl_cmd = tau_syn_sub + tau_damp + tau_null
        if tau_noise is not None:
            ctrl_cmd = ctrl_cmd + tau_noise
        data.ctrl[:] = np.clip(ctrl_cmd, -23.7, 23.7)
        data.qfrc_applied[:] = 0.0
        mujoco.mj_step(model, data)
        return

    rpy = quat_to_rpy(data.sensordata[0:4])
    gyro = data.sensordata[4:7]

    u_base_sub = (
        -kp_v * (V.T @ (q12 - q12_s) - qr_step)
        - kd_v * (V.T @ dq12 - dqr_step)
        + (M0_trot_ff * ddqr_step)
    )
    tau_syn_sub = (V @ u_base_sub) - (T_alloc @ g_hold)

    is_st = (aa < 0.05) or stand_only
    if is_st and not in_stand[0]:
        xy_anchor[0] = float(data.qpos[0])
        xy_anchor[1] = float(data.qpos[1])
    in_stand[0] = is_st

    st = np.ones(4, dtype=float) if aa < 0.05 else np.clip(-sp + 0.2, 0.0, 1.0)
    fz_ff = (0.25 * 0.95 if aa < 0.05 else 0.35) * 15.0 * 9.81
    kpz, kdz = (160.0, 15.0) if aa < 0.05 else (185.0, 22.0)
    fz = np.clip(
        st * (
            fz_ff
            + kpz * (z0 - float(data.qpos[2]))
            - kdz * float(data.qvel[2])
            + 0.14 * (290.0 * float(rpy[0]) + 29.0 * float(gyro[0])) * s_roll
            + 0.14 * (290.0 * float(rpy[1]) + 29.0 * float(gyro[1])) * s_pitch
        ),
        0.0,
        140.0,
    )

    c_psi, s_psi = float(np.cos(rpy[2])), float(np.sin(rpy[2]))
    y_err = float(rpy[2]) + float(np.clip(0.55 * data.qpos[1], -0.45, 0.45))
    fx_st = st * np.clip(140.0 * y_err + 20.0 * float(gyro[2]), -55.0, 55.0) * s_left

    if is_st:
        fx_hold = float(np.clip(-45.0 * (data.qpos[0] - xy_anchor[0]) - 15.0 * data.qvel[0], -25.0, 25.0))
        fy_hold = float(np.clip(-45.0 * (data.qpos[1] - xy_anchor[1]) - 15.0 * data.qvel[1], -25.0, 25.0))
    else:
        fx_hold, fy_hold = 0.0, 0.0

    tau_vmc = np.zeros(12, dtype=float)
    for li, sid in enumerate(foot_sids):
        mujoco.mj_jacSite(model, data, jacp, None, sid)
        tau_vmc -= jacp[2, 6:18] * fz[li] + (c_psi * jacp[0, 6:18] + s_psi * jacp[1, 6:18]) * fx_st[li]
        if is_st:
            tau_vmc -= jacp[0, 6:18] * fx_hold + jacp[1, 6:18] * fy_hold

    vy_b = -s_psi * float(data.qvel[0]) + c_psi * float(data.qvel[1])
    q_cap = float(np.clip(0.14 * vy_b - 0.16 * float(rpy[0]) - 0.03 * float(gyro[0]), -0.18, 0.18))
    q_turn = float(np.clip(-0.45 * y_err - 0.05 * float(gyro[2]), -0.08, 0.08))
    q_sd = q12_s.copy()
    for li in range(4):
        q_sd[3 * li] += float(np.clip(sp[li], 0.0, 1.0)) * aa * (q_cap + (q_turn if li in (0, 1) else -q_turn))

    tau_null = Pi_null @ (-120.0 * (q12 - q_sd) - 4.0 * dq12)
    ctrl_cmd = tau_syn_sub + tau_vmc + tau_null
    if tau_noise is not None:
        ctrl_cmd = ctrl_cmd + tau_noise
    data.ctrl[:] = np.clip(ctrl_cmd, -23.7, 23.7)
    data.qfrc_applied[:] = 0.0
    mujoco.mj_step(model, data)


class UnitreeGo2MuJoCoPlant(AbstractPlant):
    """
    Full 18-DOF Articulated Rigid-Body MuJoCo Plant for the Unitree Go2 Edu
    Quadruped implementing the unified Hardware Abstraction Layer (`AbstractPlant`)
    for V. Lippi & S. Galatolo (ROBOVIS 2027).

    All closed-loop state transitions execute genuine 500 Hz `mujoco.mj_step()` physics.

    Typical control-loop usage (one 100 Hz step)::

        x_ref = plant.get_reference(k)
        u_base = plant.compute_base_control(x, x_ref)   # caches u_base for step()
        u = u_base - learner.predict_compensator(x)
        x_next = plant.step(x, u)                       # 5 x mj_step at 500 Hz
        e = plant.compute_residual_error(x, x_next, u, x_ref)

    Calling order matters: `step()` runs the onboard closed-loop PD/VMC stack
    (and applies `g = u_base - u` as compensation) only if
    `compute_base_control()` was called since the previous `step()`; otherwise
    `u` is applied open-loop. `get_reference(k)` also sets the time index used
    by `step()` and `get_regime_label()`.

    Useful MuJoCo handles: `plant.model` / `plant.data` (the live simulation,
    e.g. for `mujoco.viewer.launch_passive` or `mujoco.Renderer`) and
    `plant.nom_model` / `plant.nom_data` (nominal twin without payload, used by
    `compute_unmodeled_disturbance`).
    """

    def __init__(
        self,
        dt: float = 0.01,
        sim_dt: float = 0.002,
        process_noise_std: float = 0.0,
        provide_nominal_jacobians: bool = True,
        payload_mass: float = 3.8,
        payload_offset: Tuple[float, float, float] = (0.14, 0.06, 0.08),
        compliant_solref: Tuple[float, float] = (0.022, 0.72),
        compliant_friction: float = 0.50,
        terrain_type: str = "compliant",
        standing_only: bool = False,
        seed: int = 42,
        xml_path: Optional[Path] = None,
    ):
        super().__init__(state_dim=12, control_dim=6, dt=dt, num_regimes=4)
        self.cfg = UnitreeGo2Config(dt=dt, payload_mass_shift=float(payload_mass), payload_com_offset=tuple(payload_offset))
        self.sim_dt = float(sim_dt)
        self.n_substeps = max(1, int(round(self.dt / self.sim_dt)))
        self.process_noise_std = float(process_noise_std)
        self.provide_nominal_jacobians = bool(provide_nominal_jacobians)
        self.payload_mass = float(payload_mass)
        self.payload_offset = tuple(float(v) for v in payload_offset)
        self.compliant_solref = (float(compliant_solref[0]), float(compliant_solref[1]))
        self.compliant_friction = float(compliant_friction)
        self.terrain_type = str(terrain_type).lower()
        self.standing_only = bool(standing_only)
        self.rng = np.random.default_rng(seed)

        asset_file = ensure_go2_mjcf_asset(xml_path)
        self.model = mujoco.MjModel.from_xml_path(str(asset_file))
        self.model.opt.timestep = self.sim_dt
        self.data = mujoco.MjData(self.model)

        self.nom_model = mujoco.MjModel.from_xml_path(str(asset_file))
        self.nom_model.opt.timestep = self.sim_dt
        self.nom_data = mujoco.MjData(self.nom_model)

        self.trunk_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "trunk")
        self.payload_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "asymmetric_payload")
        self.payload_mat_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_MATERIAL, "payload_mat")
        self.floor_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        self.foot_geom_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"{leg}_foot_geom")
            for leg in ("FL", "FR", "RL", "RR")
        ]
        self.foot_site_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, f"{leg}_foot_site")
            for leg in ("FL", "FR", "RL", "RR")
        ]
        self._jacp = np.zeros((3, self.model.nv), dtype=float)

        # Standing IK posture & whole-body synergy basis
        h0, k0 = ik_2link(0.0, -0.28)
        haa_w = 0.06
        self.q12_stand = np.array(
            [haa_w, h0, k0, -haa_w, h0, k0, haa_w, h0, k0, -haa_w, h0, k0],
            dtype=float,
        )
        self.z_stand_nom = float(0.28 * np.cos(haa_w) + 0.022)

        self.V_synergy = _build_synergy_basis()
        self.V = self.V_synergy
        self.g_alloc = 2.1
        self.T_alloc = self.g_alloc * self.V_synergy
        self.Pi_null = np.eye(12, dtype=float) - (self.V_synergy @ self.V_synergy.T)

        # Effective whole-body synergy PD gains & inertial model
        self.kp_v = np.array([52.0, 46.0, 46.0, 120.0, 120.0, 52.0], dtype=float)
        self.kd_v = np.array([3.6, 3.4, 3.4, 4.1, 4.1, 3.6], dtype=float)
        self.Kp = np.diag(self.kp_v)
        self.Kd = np.diag(self.kd_v)
        self.M_inv_eff = np.array([14.0, 22.0, 22.0, 12.0, 16.0, 18.0], dtype=float)
        self.M0_inv = np.diag(self.M_inv_eff)
        self.M0 = np.diag(1.0 / self.M_inv_eff)
        self.M0_trot_ff = np.array([0.0, 0.0, 0.0, 0.045, 0.025, 0.0], dtype=float)
        self.K_nom = np.zeros((6, 6), dtype=float)
        self.D_nom = np.zeros((6, 6), dtype=float)

        # Calibrated residual weighting & ZOH closed-loop Jacobians for Mode 1 / Mode 3 STO
        self.w_res = np.array([0.20, 0.56, 0.56, 0.17, 0.17, 0.42], dtype=float)
        self.c_s = 0.020
        self.D_q = np.diag(self.w_res * self.kp_v)
        self.D_v = np.diag(self.w_res * (self.kd_v + self.c_s * self.kp_v))
        self.K_cl = np.hstack([self.D_q, self.D_v])

        A_cont = np.zeros((12, 12), dtype=float)
        A_cont[:6, 6:] = np.eye(6, dtype=float)
        A_cont[6:, :6] = -np.diag(self.M_inv_eff * self.kp_v)
        A_cont[6:, 6:] = -np.diag(self.M_inv_eff * self.kd_v)
        B_cont = np.vstack([
            np.zeros((6, 6), dtype=float),
            np.diag(self.M_inv_eff * self.g_alloc),
        ])
        self.A_cl_zoh, self.B_state_zoh = zoh_discrete(A_cont, B_cont, self.dt)
        self.du_base_dx_eff = -np.hstack([self.Kp, self.Kd])
        # Exact identity: df_dx + df_du @ du_base_dx == A_cl_zoh, df_du == B_state_zoh
        self.df_dx_nom = self.A_cl_zoh - (self.B_state_zoh @ self.du_base_dx_eff)

        self.ekf_alpha = 0.25
        self.dq_ekf = np.zeros(6, dtype=float)
        self.x_raw = np.zeros(12, dtype=float)
        self._xy_anchor = np.zeros(2, dtype=float)
        self._in_stand = [True]
        self._last_x_ref: Optional[np.ndarray] = None
        self._last_u_base: Optional[np.ndarray] = None
        self._has_fresh_u_base: bool = False
        self._last_ref_k: int = 0

        self.mismatch_active: bool = False
        self.x = np.zeros(12, dtype=float)
        self.last_tau12 = np.zeros(12, dtype=float)
        self.prev_tau12 = np.zeros(12, dtype=float)
        self.last_comp_tau12 = np.zeros(12, dtype=float)
        self.prev_comp_tau12 = np.zeros(12, dtype=float)
        self.step_count: int = 0
        self.last_telemetry: Dict[str, np.ndarray] = {}

        self.reset()

    def _reset_mujoco_state(self, q12: np.ndarray, dq12: np.ndarray) -> None:
        """Set MuJoCo generalized positions and velocities and run mj_forward."""
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[0:3] = np.array([0.0, 0.0, self.z_stand_nom], dtype=float)
        self.data.qpos[3:7] = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
        self.data.qpos[7:19] = np.asarray(q12, dtype=float)
        self.data.qvel[6:18] = np.asarray(dq12, dtype=float)
        mujoco.mj_forward(self.model, self.data)

    def set_deployment_mismatch(self, active: bool) -> None:
        """Dynamically attach/remove the 3.8 kg payload, visual opacity, and ground compliance."""
        self.mismatch_active = bool(active)
        if self.mismatch_active:
            self.set_payload(self.payload_mass, self.payload_offset)
            self.set_terrain_properties(self.terrain_type)
            if self.payload_mat_id >= 0:
                self.model.mat_rgba[self.payload_mat_id, 3] = 0.95
        else:
            self.set_payload(1e-6, self.payload_offset)
            self.set_terrain_properties("nominal")
            if self.payload_mat_id >= 0:
                self.model.mat_rgba[self.payload_mat_id, 3] = 0.0

    def set_payload(
        self,
        mass_kg: float,
        com_offset: Tuple[float, float, float] = (0.14, 0.06, 0.08),
    ) -> None:
        """Dynamically modify asymmetric payload mass, inertia, and position in MjModel."""
        m_val = max(1e-6, float(mass_kg))
        self.model.body_mass[self.payload_body_id] = m_val
        self.model.body_pos[self.payload_body_id] = np.asarray(com_offset, dtype=float)
        if m_val < 1e-4:
            self.model.body_inertia[self.payload_body_id] = np.array([1e-8, 1e-8, 1e-8], dtype=float)
        else:
            scale = m_val / 3.8
            self.model.body_inertia[self.payload_body_id] = scale * np.array([0.008, 0.010, 0.012], dtype=float)
        mujoco.mj_forward(self.model, self.data)

    def set_terrain_properties(self, terrain_type: str) -> None:
        """Dynamically modify MuJoCo floor and foot contact friction and viscoelastic solref."""
        t_type = str(terrain_type).lower()
        if t_type in ("nominal", "rigid"):
            mu_slide, sol_time, sol_damp = 0.85, 0.006, 1.00
            spin_roll = (0.02, 0.01)
            foot_damp = 0.95
        elif t_type == "slippery":
            mu_slide, sol_time, sol_damp = 0.35, 0.009, 0.75
            spin_roll = (0.006, 0.0002)
            foot_damp = sol_damp
        elif t_type == "yielding":
            mu_slide, sol_time, sol_damp = 0.58, 0.024, 0.62
            spin_roll = (0.008, 0.0002)
            foot_damp = sol_damp
        else:  # "compliant"
            mu_slide = self.compliant_friction
            sol_time, sol_damp = self.compliant_solref
            spin_roll = (0.008, 0.0002)
            foot_damp = sol_damp

        self.model.geom_friction[self.floor_geom_id, :] = [mu_slide, spin_roll[0], spin_roll[1]]
        self.model.geom_solref[self.floor_geom_id, :] = [sol_time, sol_damp]
        for gid in self.foot_geom_ids:
            self.model.geom_friction[gid, :] = [mu_slide, spin_roll[0], spin_roll[1]]
            self.model.geom_solref[gid, :] = [sol_time, foot_damp]
        mujoco.mj_forward(self.model, self.data)

    def get_total_mass(self) -> float:
        """Return current total articulated mass [kg] of the MuJoCo quadruped."""
        return float(np.sum(self.model.body_mass[1:]))

    def get_sensor_telemetry(self) -> Dict[str, np.ndarray]:
        """Extract onboard sensor telemetry from MuJoCo matching Unitree Go2 SDK2 LowState."""
        q12 = self.data.qpos[7:19].copy()
        dq12 = self.data.qvel[6:18].copy()
        imu_quat = self.data.sensordata[0:4].copy()
        imu_gyro = self.data.sensordata[4:7].copy()
        imu_acc = self.data.sensordata[7:10].copy()
        base_pos = self.data.sensordata[10:13].copy()
        base_linvel = self.data.sensordata[13:16].copy()
        touch_forces = self.data.sensordata[16:20].copy()
        imu_rpy = quat_to_rpy(imu_quat)

        foot_forces = touch_forces.copy()
        c_wrench = np.zeros(6, dtype=float)
        for i_c in range(self.data.ncon):
            con = self.data.contact[i_c]
            g1, g2 = int(con.geom1), int(con.geom2)
            for leg_idx, fg_id in enumerate(self.foot_geom_ids):
                if g1 == fg_id or g2 == fg_id:
                    mujoco.mj_contactForce(self.model, self.data, i_c, c_wrench)
                    normal_f = abs(float(c_wrench[0]))
                    if normal_f > foot_forces[leg_idx]:
                        foot_forces[leg_idx] = normal_f

        stance_mask = (foot_forces > 5.0).astype(float)
        telemetry = {
            "q12": q12,
            "dq12": dq12,
            "imu_quat": imu_quat,
            "imu_rpy": imu_rpy,
            "imu_gyro": imu_gyro,
            "imu_acc": imu_acc,
            "base_pos": base_pos,
            "base_linvel": base_linvel,
            "foot_forces": foot_forces,
            "stance_mask": stance_mask,
        }
        self.last_telemetry = telemetry
        return telemetry

    def extract_generalized_state(self, telemetry: Optional[Dict[str, np.ndarray]] = None) -> np.ndarray:
        """Project 12-DOF encoders + onboard IMU attitude/heave into the 12D synergy state."""
        tel = self.get_sensor_telemetry() if telemetry is None else telemetry
        q12_r = tel["q12"] - self.q12_stand
        dq12 = tel["dq12"]
        rpy = tel["imu_rpy"]
        gyro = tel["imu_gyro"]
        q_s = self.V_synergy.T @ q12_r
        dq_s = self.V_synergy.T @ dq12

        q_g = q_s.copy()
        dq_g = dq_s.copy()
        q_g[0] = 0.50 * q_s[0] + 0.50 * (float(tel["base_pos"][2]) - self.z_stand_nom) * 4.0
        q_g[1] = 0.40 * q_s[1] - 0.60 * float(rpy[1])
        q_g[2] = 0.40 * q_s[2] + 0.60 * float(rpy[0])

        dq_g[0] = 0.50 * dq_s[0] + 0.50 * float(tel["base_linvel"][2]) * 4.0
        dq_g[1] = 0.40 * dq_s[1] - 0.60 * float(gyro[1])
        dq_g[2] = 0.40 * dq_s[2] + 0.60 * float(gyro[0])
        return np.concatenate([q_g, dq_g])

    def map_to_12dof_torques(self, u: np.ndarray) -> np.ndarray:
        """Map 6D generalized command u into 12 Go2 motor torques [Nm] within +/- 23.7 Nm."""
        tau_12 = self.T_alloc @ np.asarray(u, dtype=float)
        return np.clip(tau_12, -self.cfg.torque_limit, self.cfg.torque_limit)

    def is_fallen(self) -> bool:
        """Return True if the 18-DOF trunk has collapsed or pitched/rolled excessively."""
        rpy = quat_to_rpy(self.data.sensordata[0:4])
        return bool(float(self.data.qpos[2]) < 0.13 or abs(float(rpy[0])) > 0.78 or abs(float(rpy[1])) > 0.78)

    def reset(self, x0: Optional[np.ndarray] = None) -> np.ndarray:
        """Reset MuJoCo simulation, settle standing contact for 30 control periods, and zero planar drift."""
        self.set_deployment_mismatch(self.mismatch_active)
        self._reset_mujoco_state(self.q12_stand, np.zeros(12, dtype=float))
        self._xy_anchor[:] = 0.0
        self._in_stand = [True]

        zero6 = np.zeros(6, dtype=float)
        zero4 = np.zeros(4, dtype=float)
        for _ in range(30):
            for _ in range(self.n_substeps):
                _vmc_step_substep(
                    self.model, self.data, self.V_synergy, self.Pi_null, self.T_alloc,
                    self.q12_stand, self.z_stand_nom, self.kp_v, self.kd_v, self.M0_trot_ff,
                    self.foot_site_ids, self._jacp, self._xy_anchor, self._in_stand,
                    zero6, zero6, zero6, zero6, zero4, 0.0, stand_only=True,
                )

        if x0 is not None:
            x_req = np.asarray(x0, dtype=float)
            self.data.qpos[7:19] = self.q12_stand + (self.V_synergy @ x_req[:6])
            self.data.qvel[6:18] = self.V_synergy @ x_req[6:]

        self.data.qpos[0:2] = 0.0
        self.data.qvel[0:2] = 0.0
        self._xy_anchor[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

        x_raw = self.extract_generalized_state()
        self.x_raw = x_raw.copy()
        self.dq_ekf = x_raw[6:].copy()
        self.x = x_raw.copy()
        self.last_tau12 = np.zeros(12, dtype=float)
        self.prev_tau12 = np.zeros(12, dtype=float)
        self.last_comp_tau12 = np.zeros(12, dtype=float)
        self.prev_comp_tau12 = np.zeros(12, dtype=float)
        self.step_count = 0
        self._last_x_ref = None
        self._last_u_base = None
        self._has_fresh_u_base = False
        self._last_ref_k = 0
        return self.x.copy()

    def _nominal_nonlinear_forces(self, x: np.ndarray) -> np.ndarray:
        """Nominal synergy-space bias torque (zero around standing/trotting equilibrium)."""
        return np.zeros(6, dtype=float)

    def compute_unmodeled_disturbance(self, x: np.ndarray) -> np.ndarray:
        """
        Compute realized physical perturbation discrepancy in synergy coordinates directly
        from MuJoCo bias/inertial forces (`mj_rne` on nominal vs current model), never fabricated.
        """
        self.nom_data.qpos[:] = self.data.qpos[:]
        self.nom_data.qvel[:] = self.data.qvel[:]
        self.nom_data.qacc[:] = self.data.qacc[:]
        mujoco.mj_kinematics(self.nom_model, self.nom_data)
        mujoco.mj_comPos(self.nom_model, self.nom_data)
        mujoco.mj_comVel(self.nom_model, self.nom_data)
        tau_nom = np.zeros(self.nom_model.nv, dtype=float)
        mujoco.mj_rne(self.nom_model, self.nom_data, 1, tau_nom)
        tau_act = np.zeros(self.model.nv, dtype=float)
        mujoco.mj_rne(self.model, self.data, 1, tau_act)
        diff12 = tau_act[6:18] - tau_nom[6:18]
        return self.V_synergy.T @ diff12

    def _eval_ref_full(self, t: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        """Return (q_ref, dq_ref, ddq_ref, stance_phase, amp_alpha) at continuous time t."""
        if self.standing_only:
            z6 = np.zeros(6, dtype=float)
            return z6, z6, z6, np.zeros(4, dtype=float), 0.0

        h = 1e-3
        qr_0, sp_0, aa_0 = _trot_qref_and_phase(t, self.q12_stand, self.V_synergy)
        qr_p, _, _ = _trot_qref_and_phase(t + h, self.q12_stand, self.V_synergy)
        if t >= h:
            qr_m, _, _ = _trot_qref_and_phase(t - h, self.q12_stand, self.V_synergy)
            dqr = (qr_p - qr_m) / (2.0 * h)
            ddqr = np.clip((qr_p - 2.0 * qr_0 + qr_m) / (h * h), -40.0, 40.0)
        else:
            qr_p2, _, _ = _trot_qref_and_phase(t + 2.0 * h, self.q12_stand, self.V_synergy)
            dqr = (qr_p - qr_0) / h
            ddqr = np.clip((qr_p2 - 2.0 * qr_p + qr_0) / (h * h), -40.0, 40.0)
        return qr_0, dqr, ddqr, sp_0, aa_0

    def get_reference(self, k: int) -> np.ndarray:
        """Return 12D reference trajectory x_ref_k = [q_ref; dq_ref] at step index k."""
        self._last_ref_k = int(k)
        qr, dqr, _, _, _ = self._eval_ref_full(float(k) * self.dt)
        xref = np.concatenate([qr, dqr])
        self._last_x_ref = xref.copy()
        return xref

    def get_reference_accel(self, k: int) -> np.ndarray:
        """Return 6D reference synergy acceleration ddq_ref_k at step index k."""
        _, _, ddqr, _, _ = self._eval_ref_full(float(k) * self.dt)
        return ddqr

    def compute_base_control(self, x: np.ndarray, x_ref: np.ndarray) -> np.ndarray:
        """Baseline synergy PD controller u_base = -Kp*(q - q_ref) - Kd*(dq - dq_ref)."""
        q_err = np.asarray(x[:6], dtype=float) - np.asarray(x_ref[:6], dtype=float)
        dq_err = np.asarray(x[6:], dtype=float) - np.asarray(x_ref[6:], dtype=float)
        u_pd = -(self.Kp @ q_err) - (self.Kd @ dq_err)
        self._last_x_ref = np.asarray(x_ref, dtype=float).copy()
        self._last_u_base = u_pd.copy()
        self._has_fresh_u_base = True
        return u_pd

    def step(
        self,
        x: np.ndarray,
        u: np.ndarray,
        w: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Advance genuine 18-DOF MuJoCo physics by dt = 0.01 s (`n_substeps` x 500 Hz `mj_step`).

        If `compute_base_control()` was called since the last step, the onboard
        PD/VMC stack runs closed-loop and `g_hold = u_base - u` is applied as
        the adaptive compensation torque; otherwise `u` is applied open-loop.
        Velocities in the returned state are EKF-smoothed (`ekf_alpha`), and the
        optional `w` is added to the returned state (not to the physics).
        """
        u_vec = np.asarray(u, dtype=float)
        use_cl = bool(self._has_fresh_u_base and self._last_u_base is not None)
        g_hold = (self._last_u_base - u_vec) if use_cl else np.zeros(6, dtype=float)
        self._has_fresh_u_base = False

        t_step = float(self._last_ref_k if use_cl else self.step_count) * self.dt
        qr_step, dqr_step, ddqr_step, sp, aa = self._eval_ref_full(t_step)

        tau_comp = self.map_to_12dof_torques(g_hold)
        self.prev_comp_tau12 = self.last_comp_tau12.copy()
        self.last_comp_tau12 = tau_comp.copy()

        for _ in range(self.n_substeps):
            tau_noise = (
                self.rng.normal(0.0, self.process_noise_std, size=12)
                if self.process_noise_std > 0.0
                else None
            )
            _vmc_step_substep(
                self.model, self.data, self.V_synergy, self.Pi_null, self.T_alloc,
                self.q12_stand, self.z_stand_nom, self.kp_v, self.kd_v, self.M0_trot_ff,
                self.foot_site_ids, self._jacp, self._xy_anchor, self._in_stand,
                qr_step, dqr_step, ddqr_step, g_hold, sp, aa,
                stand_only=self.standing_only, tau_noise=tau_noise,
                use_closed_loop_pd=use_cl, u_open_loop=u_vec,
            )

        self.prev_tau12 = self.last_tau12.copy()
        self.last_tau12 = self.data.ctrl[:].copy()
        self.step_count += 1

        x_raw = self.extract_generalized_state()
        self.x_raw = x_raw.copy()
        self.dq_ekf = (1.0 - self.ekf_alpha) * self.dq_ekf + self.ekf_alpha * x_raw[6:]
        x_next = np.concatenate([x_raw[:6], self.dq_ekf])
        if w is not None:
            x_next = x_next + np.asarray(w, dtype=float)
        self.x = x_next.copy()
        return x_next.copy()

    def compute_residual_error(
        self,
        x: np.ndarray,
        x_next: np.ndarray,
        u: np.ndarray,
        x_ref: np.ndarray,
        x_ref_next: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Compute residual error e_k = -K_cl @ (x_{k+1} - x_ref_k) from realized MuJoCo state."""
        ref_eval = np.asarray(x_ref, dtype=float) if x_ref_next is None else np.asarray(x_ref_next, dtype=float)
        return -(self.K_cl @ (np.asarray(x_next, dtype=float) - ref_eval))

    def get_nominal_jacobians(
        self, x: np.ndarray, u: np.ndarray
    ) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        """Return exact ZOH (df_dx, df_du, du_base_dx, de_dx) or None when Model-Free."""
        if not self.provide_nominal_jacobians:
            return None
        return (
            self.df_dx_nom.copy(),
            self.B_state_zoh.copy(),
            self.du_base_dx_eff.copy(),
            self.K_cl.copy(),
        )

    def get_regime_label(self, x: np.ndarray) -> int:
        """
        Classify Unitree Go2 state into 4 physical operating regimes:
          0: Four-Leg Stance / Quasi-Stationary Standing Hold (gait amplitude aa < 0.05)
          1: Diagonal Trot Pair A (pitch synergy x[1] < 0, diagonal-HFE synergy x[3] >= 0)
          2: Compliant Deep-Flexion / Recovery (x[1] < 0, x[3] < 0)
          3: Diagonal Trot Pair B or Push-Off (x[1] >= 0)
        The gait amplitude is evaluated at the time index set by the last
        `get_reference(k)` call.
        """
        _, _, _, _, aa = self._eval_ref_full(float(self._last_ref_k) * self.dt)
        if self.standing_only or aa < 0.05:
            return 0
        if float(x[1]) < 0.0 and float(x[3]) >= 0.0:
            return 1
        elif float(x[1]) < 0.0:
            return 2
        else:
            return 3


class UnitreeGo2MuJoCoEnsemble:
    """
    Parallel 18-DOF Unitree Go2 MuJoCo Ensemble STO Reference
    (Distributional STO Barycentric Reference; ROBOVIS 2027 Section 2, Eq. 8).

    Evaluates the exact ensemble static Hessian H_*^{(N_env)} and closed-loop
    distributional feedback (C_* R_* B_*)^{(N_env)} across N_env=256 parallel
    robots, realizing the barycentric monokinetic reduction proved in
    S. Galatolo & V. Lippi (2026, arXiv:2611.15649).

    Each member e in {0, ..., N_env-1} owns an independent `mujoco.MjData`
    instance stepped via genuine 500 Hz `mujoco.mj_step` physics. All members
    share a single `mujoco.MjModel` (that of `ref_plant`), so payload / terrain
    changes apply to the whole ensemble at once. Members are de-phased along
    the gait cycle via `time_offsets` (warm-started from a nominal pre-roll).
    The `device` argument is accepted for API symmetry only; stepping is CPU-based.
    """

    def __init__(
        self,
        num_envs: int = 32,
        dt: float = 0.01,
        process_noise_std: float = 0.0,
        device: str = "cpu",
        payload_mass: float = 3.8,
        terrain_type: str = "compliant",
        seed: int = 42,
    ):
        self.num_envs = int(num_envs)
        self.dt = float(dt)
        self.process_noise_std = float(process_noise_std)
        self.device = device
        self.ref_plant = UnitreeGo2MuJoCoPlant(
            dt=dt,
            process_noise_std=process_noise_std,
            payload_mass=payload_mass,
            terrain_type=terrain_type,
            seed=seed,
        )
        self.state_dim = self.ref_plant.state_dim
        self.control_dim = self.ref_plant.control_dim
        self.rng = np.random.default_rng(seed)

        self.ens_model = self.ref_plant.model
        self.ens_datas: List[mujoco.MjData] = [
            mujoco.MjData(self.ens_model) for _ in range(self.num_envs)
        ]
        self.time_offsets = np.zeros(self.num_envs, dtype=float)
        if self.num_envs > 1:
            self.time_offsets[1:] = np.linspace(0.05, 0.37, self.num_envs - 1)
            n_exc = max(1, (self.num_envs - 1) // 4)
            self.time_offsets[-n_exc:] = np.linspace(0.8, 3.2, n_exc)

        self.dq_ekf = np.zeros((self.num_envs, 6), dtype=float)
        self._xy_anchors = np.zeros((self.num_envs, 2), dtype=float)
        self._in_stands: List[List[bool]] = [[True] for _ in range(self.num_envs)]
        self._jacp = np.zeros((3, self.ens_model.nv), dtype=float)
        self.x_ens = np.zeros((self.num_envs, self.state_dim), dtype=float)
        self.mismatch_active = False
        self._step_k = 0
        self.reset()

    def _extract_env_state(self, env_idx: int) -> np.ndarray:
        d = self.ens_datas[env_idx]
        q12_r = d.qpos[7:19] - self.ref_plant.q12_stand
        dq12 = d.qvel[6:18]
        rpy = quat_to_rpy(d.sensordata[0:4])
        gyro = d.sensordata[4:7]
        q_s = self.ref_plant.V_synergy.T @ q12_r
        dq_s = self.ref_plant.V_synergy.T @ dq12

        q_g = q_s.copy()
        dq_g = dq_s.copy()
        q_g[0] = 0.50 * q_s[0] + 0.50 * (float(d.sensordata[12]) - self.ref_plant.z_stand_nom) * 4.0
        q_g[1] = 0.40 * q_s[1] - 0.60 * float(rpy[1])
        q_g[2] = 0.40 * q_s[2] + 0.60 * float(rpy[0])
        dq_g[0] = 0.50 * dq_s[0] + 0.50 * float(d.sensordata[15]) * 4.0
        dq_g[1] = 0.40 * dq_s[1] - 0.60 * float(gyro[1])
        dq_g[2] = 0.40 * dq_s[2] + 0.60 * float(gyro[0])
        return np.concatenate([q_g, dq_g])

    def reset(self) -> np.ndarray:
        """Reset and settle all N_env parallel MuJoCo quadrupeds onto nominal phase offsets."""
        self.set_deployment_mismatch(self.mismatch_active)
        x0_settled = self.ref_plant.reset()

        max_off = float(np.max(self.time_offsets)) if len(self.time_offsets) > 0 else 0.0
        snaps = [(
            copy.copy(self.ref_plant.data),
            self.ref_plant._xy_anchor.copy(),
            list(self.ref_plant._in_stand),
            self.ref_plant.dq_ekf.copy(),
        )]
        if max_off > 1e-6:
            # Save mismatch state, pre-roll on nominal Phase-1 gait cycle, then restore mismatch flag
            prev_mismatch = self.mismatch_active
            warm_plant = UnitreeGo2MuJoCoPlant(
                dt=self.dt,
                sim_dt=self.ref_plant.sim_dt,
                process_noise_std=0.0,
                seed=42,
            )
            warm_plant.set_deployment_mismatch(False)
            xw = warm_plant.reset()
            max_k = int(np.ceil(max_off / self.dt)) + 2
            for sk in range(max_k):
                xref_w = warm_plant.get_reference(sk)
                uw = warm_plant.compute_base_control(xw, xref_w)
                xw = warm_plant.step(xw, uw)
                snaps.append((
                    copy.copy(warm_plant.data),
                    warm_plant._xy_anchor.copy(),
                    list(warm_plant._in_stand),
                    warm_plant.dq_ekf.copy(),
                ))
            self.set_deployment_mismatch(prev_mismatch)

        for e in range(self.num_envs):
            s_idx = min(len(snaps) - 1, int(round(max(0.0, float(self.time_offsets[e])) / self.dt)))
            dat_s, anch_s, inst_s, ekf_s = snaps[s_idx]
            self.ens_datas[e] = copy.copy(dat_s)
            if e > 0 or s_idx > 0:
                if e > 0:
                    self.ens_datas[e].qpos[7:19] += self.rng.normal(0.0, 0.008, size=12)
                mujoco.mj_forward(self.ens_model, self.ens_datas[e])
            self._xy_anchors[e] = anch_s.copy()
            self._in_stands[e] = list(inst_s)
            self.dq_ekf[e] = ekf_s.copy()
            xe = self._extract_env_state(e)
            self.x_ens[e] = xe.copy()
        if float(self.time_offsets[0]) == 0.0:
            self.x_ens[0] = x0_settled.copy()
        self._step_k = 0
        return self.x_ens.copy()

    def set_deployment_mismatch(self, active: bool) -> None:
        self.mismatch_active = bool(active)
        self.ref_plant.set_deployment_mismatch(active)

    def get_ensemble_references(self, k: int) -> np.ndarray:
        """Return X_ref_k in R^{N_env x 12} generated from the physical trot kinematics."""
        self._step_k = int(k)
        X_ref = np.zeros((self.num_envs, 12), dtype=float)
        t_base = float(k) * self.dt
        for e in range(self.num_envs):
            t_e = t_base + float(self.time_offsets[e])
            qr, dqr, _, _, _ = self.ref_plant._eval_ref_full(t_e)
            X_ref[e, :6] = qr
            X_ref[e, 6:] = dqr
        return X_ref

    def get_ensemble_reference_accels(self, k: int) -> np.ndarray:
        """Return DDQ_ref_k in R^{N_env x 6}."""
        DDQ_ref = np.zeros((self.num_envs, 6), dtype=float)
        t_base = float(k) * self.dt
        for e in range(self.num_envs):
            t_e = t_base + float(self.time_offsets[e])
            _, _, ddqr, _, _ = self.ref_plant._eval_ref_full(t_e)
            DDQ_ref[e] = ddqr
        return DDQ_ref

    def compute_ensemble_base_control(self, X: np.ndarray, X_ref: np.ndarray) -> np.ndarray:
        """Vectorized baseline PD control across all N_env MuJoCo Go2 robots."""
        Q_err = np.asarray(X, dtype=float)[:, :6] - np.asarray(X_ref, dtype=float)[:, :6]
        DQ_err = np.asarray(X, dtype=float)[:, 6:] - np.asarray(X_ref, dtype=float)[:, 6:]
        return -(Q_err @ self.ref_plant.Kp.T) - (DQ_err @ self.ref_plant.Kd.T)

    def step_ensemble(
        self, X: np.ndarray, U: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Advance all N_env parallel 18-DOF MuJoCo quadrupeds via `mujoco.mj_step`."""
        U_mat = np.asarray(U, dtype=float)
        X_ref_curr = self.get_ensemble_references(self._step_k)
        U_base = self.compute_ensemble_base_control(X, X_ref_curr)
        G_hold = U_base - U_mat

        t_base = float(self._step_k) * self.dt
        rp = self.ref_plant
        X_next = np.zeros((self.num_envs, self.state_dim), dtype=float)
        D_env = np.zeros((self.num_envs, self.control_dim), dtype=float)

        for e in range(self.num_envs):
            t_e = t_base + float(self.time_offsets[e])
            qr, dqr, ddqr, sp, aa = rp._eval_ref_full(t_e)
            d = self.ens_datas[e]
            g_e = G_hold[e]
            for _ in range(rp.n_substeps):
                t_noise = (
                    self.rng.normal(0.0, self.process_noise_std, size=12)
                    if self.process_noise_std > 0.0
                    else None
                )
                _vmc_step_substep(
                    self.ens_model, d, rp.V_synergy, rp.Pi_null, rp.T_alloc,
                    rp.q12_stand, rp.z_stand_nom, rp.kp_v, rp.kd_v, rp.M0_trot_ff,
                    rp.foot_site_ids, self._jacp, self._xy_anchors[e], self._in_stands[e],
                    qr, dqr, ddqr, g_e, sp, aa,
                    stand_only=rp.standing_only, tau_noise=t_noise,
                    use_closed_loop_pd=True,
                )
            x_raw = self._extract_env_state(e)
            self.dq_ekf[e] = (1.0 - rp.ekf_alpha) * self.dq_ekf[e] + rp.ekf_alpha * x_raw[6:]
            X_next[e, :6] = x_raw[:6]
            X_next[e, 6:] = self.dq_ekf[e]

        self._step_k += 1
        self.x_ens = X_next.copy()
        return X_next, D_env

    def compute_ensemble_residuals(
        self, X: np.ndarray, X_next: np.ndarray, U: np.ndarray, X_ref: np.ndarray
    ) -> np.ndarray:
        """Compute residual vectors E_k in R^{N_env x 6} from realized MuJoCo states."""
        return -((np.asarray(X_next, dtype=float) - np.asarray(X_ref, dtype=float)) @ self.ref_plant.K_cl.T)
