"""Non-invasive Tier-1 external extension for ``DeepRoboticsLab/rl_training``.

Strictly follows Tier-1 governance (``docs/CONVENTIONS.md``):
- NEVER modifies ``third_party/repos/rl_training`` source files directly.
- Pure-CPU kinematics, extrinsics, and command-profile helpers are always
  importable without Isaac Sim / Isaac Lab installed (for CPU unit tests and
  the lightweight MuJoCo backend).
- ``build_s10_campus_env_cfg()`` lazily imports Isaac Lab 2.3.2 & ``rl_training``
  and subclasses ``DeeproboticsS10RoughEnvCfg`` to attach:
    1. Built-in Week 2 rough/stairs terrains OR Week 3–4 ``SceneAsset``
       collision mesh + NuRec 3DGS USD stage;
    2. Four-direction pinhole cameras from ``configs/robots/lynx_s10.yaml``;
    3. Dual multi-line LiDARs on ``front_lidar_link`` & ``back_lidar_link``;
    4. IMU sensor on ``imu_link`` (preserved because ``merge_fixed_joints=False``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

# =============================================================================
# Verified S10 Kinematics & Policy Constants
# Cross-checked against:
#   - DeepRoboticsLab/rl_training/.../deeprobotics_s10/rough_env_cfg.py
#   - DeepRoboticsLab/rl_training/.../assets/deeprobotics.py
#   - DeepRoboticsLab/sdk_deploy/src/S10_sdk_deploy/run_policy/s10_policy_runner.hpp
#   - DeepRoboticsLab/deep_robotics_model/S10/{urdf/S10.urdf, mjcf/S10.xml}
# =============================================================================

POLICY_OBS_DIM = 57
POLICY_ACTION_DIM = 16
SIM_DT_SEC = 0.005  # 200 Hz Isaac Lab physics
POLICY_DECIMATION = 4  # 50 Hz RL policy rate
POLICY_DT_SEC = 0.02  # 50 Hz RL policy period (SIM_DT_SEC * POLICY_DECIMATION)

# Verified MuJoCo physics defaults:
# - MUJOCO_SIM_DT_SEC = 0.001 s matches DeepRoboticsLab/sdk_deploy mujoco_simulation_ros2.py (L42)
#   and avoids explicit-Euler wheel PD divergence (kd*dt/I_wheel = 0.40 << 2.0) and solref violation.
# - S10_WHEEL_ARMATURE = 0.0005 matches DeepRoboticsLab/rl_training DEEPROBOTICS_S10_CFG (L376).
MUJOCO_SIM_DT_SEC = 0.001  # 1000 Hz MuJoCo physics & PD loop
MUJOCO_POLICY_DECIMATION = 20  # 20 substeps per 50 Hz policy step
S10_WHEEL_ARMATURE = 0.0005  # kg*m^2 rotor reflected inertia on wheel joints
S10_NOMINAL_SPAWN_Z_M = 0.425  # measured steady-state standing base height (~0.422 m)
S10_DEFAULT_GROUND_FRICTION = 1.0
S10_DEFAULT_STAIR_FRICTION = 1.45  # climbs 8 cm & 10 cm vertical stairs with margin at dt=0.001 s

# Joint order inside S10.xml (MJCF) & sdk_deploy hardware interface
ROBOT_JOINT_ORDER: tuple[str, ...] = (
    "fl_hipx_joint",
    "fl_hipy_joint",
    "fl_knee_joint",
    "fl_wheel_joint",
    "fr_hipx_joint",
    "fr_hipy_joint",
    "fr_knee_joint",
    "fr_wheel_joint",
    "hl_hipx_joint",
    "hl_hipy_joint",
    "hl_knee_joint",
    "hl_wheel_joint",
    "hr_hipx_joint",
    "hr_hipy_joint",
    "hr_knee_joint",
    "hr_wheel_joint",
)

# Canonical policy & HDF5 telemetry joint order (12 leg joints + 4 wheel joints)
POLICY_JOINT_ORDER: tuple[str, ...] = (
    "fl_hipx_joint",
    "fl_hipy_joint",
    "fl_knee_joint",
    "fr_hipx_joint",
    "fr_hipy_joint",
    "fr_knee_joint",
    "hl_hipx_joint",
    "hl_hipy_joint",
    "hl_knee_joint",
    "hr_hipx_joint",
    "hr_hipy_joint",
    "hr_knee_joint",
    "fl_wheel_joint",
    "fr_wheel_joint",
    "hl_wheel_joint",
    "hr_wheel_joint",
)

WHEEL_BODY_NAMES: tuple[str, ...] = (
    "fl_wheel",
    "fr_wheel",
    "hl_wheel",
    "hr_wheel",
)

# Verified defaults from S10PolicyRunner (s10_policy_runner.hpp L95-99)
S10_DEFAULT_JOINT_POS_POLICY = np.array(
    [
        0.05, -0.35, 0.65,
        -0.05, -0.35, 0.65,
        0.05, 0.35, -0.65,
        -0.05, 0.35, -0.65,
        0.0, 0.0, 0.0, 0.0,
    ],
    dtype=np.float32,
)

S10_ACTION_SCALE_POLICY = np.array(
    [0.125, 0.25, 0.25] * 4 + [5.0] * 4,
    dtype=np.float32,
)

S10_PD_KP_POLICY = np.array([80.0] * 12 + [0.0] * 4, dtype=np.float32)
S10_PD_KD_POLICY = np.array([2.0] * 12 + [0.8] * 4, dtype=np.float32)

OBS_ANG_VEL_SCALE = 0.25
OBS_JOINT_VEL_SCALE = 0.05

# Permutation lookup arrays between MJCF/hardware order and policy/HDF5 order
ROBOT_TO_POLICY_IDX: tuple[int, ...] = tuple(
    ROBOT_JOINT_ORDER.index(name) for name in POLICY_JOINT_ORDER
)
POLICY_TO_ROBOT_IDX: tuple[int, ...] = tuple(
    POLICY_JOINT_ORDER.index(name) for name in ROBOT_JOINT_ORDER
)


# =============================================================================
# Pure-CPU Geometry & Config Helpers
# =============================================================================

def load_s10_sensor_config(robot_yaml: Path | str) -> dict[str, Any]:
    """Load Lynx S10 sensor extrinsics & joint order from ``configs/robots/lynx_s10.yaml``."""
    return yaml.safe_load(Path(robot_yaml).read_text(encoding="utf-8"))


def rpy_to_rotmat(rpy: tuple[float, float, float] | list[float]) -> np.ndarray:
    """Convert intrinsic XYZ (roll, pitch, yaw) radians to a 3x3 rotation matrix."""
    roll, pitch, yaw = float(rpy[0]), float(rpy[1]), float(rpy[2])
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)

    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rz @ ry @ rx


def rotmat_to_quat_wxyz(rot: np.ndarray) -> tuple[float, float, float, float]:
    """Convert a 3x3 proper rotation matrix to a unit quaternion ``(w, x, y, z)``."""
    r = np.asarray(rot, dtype=np.float64)
    trace = float(np.trace(r))
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = (r[2, 1] - r[1, 2]) / s
        y = (r[0, 2] - r[2, 0]) / s
        z = (r[1, 0] - r[0, 1]) / s
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = math.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2.0
        w = (r[2, 1] - r[1, 2]) / s
        x = 0.25 * s
        y = (r[0, 1] + r[1, 0]) / s
        z = (r[0, 2] + r[2, 0]) / s
    elif r[1, 1] > r[2, 2]:
        s = math.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2.0
        w = (r[0, 2] - r[2, 0]) / s
        x = (r[0, 1] + r[1, 0]) / s
        y = 0.25 * s
        z = (r[1, 2] + r[2, 1]) / s
    else:
        s = math.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2.0
        w = (r[1, 0] - r[0, 1]) / s
        x = (r[0, 2] + r[2, 0]) / s
        y = (r[1, 2] + r[2, 1]) / s
        z = 0.25 * s
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    return (w / norm, x / norm, y / norm, z / norm)


def rpy_to_quat_wxyz(rpy: tuple[float, float, float] | list[float]) -> tuple[float, float, float, float]:
    """Convert ``(roll, pitch, yaw)`` in radians to quaternion ``(w, x, y, z)``."""
    return rotmat_to_quat_wxyz(rpy_to_rotmat(rpy))


def mount_rpy_to_mujoco_cam_quat_wxyz(
    rpy: tuple[float, float, float] | list[float],
) -> tuple[float, float, float, float]:
    """Convert a robot-convention camera mount RPY (+X forward, +Y left, +Z up)
    to MuJoCo OpenGL camera quaternion (-Z forward, +X right, +Y up).
    """
    r_mount = rpy_to_rotmat(rpy)
    # Columns are OpenGL camera axes expressed in mount frame:
    #   cam_x (right) = -Y_mount, cam_y (up) = +Z_mount, cam_z (back) = -X_mount
    r_mount_to_gl = np.array(
        [
            [0.0, 0.0, -1.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        dtype=np.float64,
    )
    return rotmat_to_quat_wxyz(r_mount @ r_mount_to_gl)


def hfov_to_vfov_deg(hfov_deg: float, width: int, height: int) -> float:
    """Compute vertical FoV (degrees) from horizontal FoV and image resolution."""
    half_h = math.radians(hfov_deg) / 2.0
    half_v = math.atan(math.tan(half_h) * (float(height) / float(width)))
    return math.degrees(2.0 * half_v)


def hfov_to_pinhole_apertures(
    hfov_deg: float,
    width: int,
    height: int,
    focal_length_mm: float = 24.0,
) -> tuple[float, float]:
    """Compute ``(horizontal_aperture, vertical_aperture)`` in mm for Isaac Lab PinholeCameraCfg."""
    horiz = 2.0 * focal_length_mm * math.tan(math.radians(hfov_deg) / 2.0)
    vert = horiz * (float(height) / float(width))
    return (horiz, vert)


def build_s10_policy_obs(
    base_ang_vel_b: np.ndarray,
    projected_gravity_b: np.ndarray,
    velocity_cmd: np.ndarray,
    joint_pos_policy: np.ndarray,
    joint_vel_policy: np.ndarray,
    last_action_policy: np.ndarray,
    default_joint_pos_policy: np.ndarray | None = None,
) -> np.ndarray:
    """Assemble the exact 57-dim observation vector expected by official S10 ``policy.onnx``."""
    defaults = (
        S10_DEFAULT_JOINT_POS_POLICY
        if default_joint_pos_policy is None
        else np.asarray(default_joint_pos_policy, dtype=np.float32)
    )
    q_rel = np.asarray(joint_pos_policy, dtype=np.float32).copy()
    q_rel[12:16] = 0.0  # Official joint_pos_rel_without_wheel masks wheel angles to 0
    q_rel = q_rel - defaults

    obs = np.concatenate(
        [
            np.asarray(base_ang_vel_b, dtype=np.float32) * OBS_ANG_VEL_SCALE,
            np.asarray(projected_gravity_b, dtype=np.float32),
            np.asarray(velocity_cmd, dtype=np.float32),
            q_rel,
            np.asarray(joint_vel_policy, dtype=np.float32) * OBS_JOINT_VEL_SCALE,
            np.asarray(last_action_policy, dtype=np.float32),
        ],
        axis=0,
    ).astype(np.float32)
    if obs.shape != (POLICY_OBS_DIM,):
        raise ValueError(f"Expected 57-dim S10 obs, got shape {obs.shape}")
    return obs


@dataclass
class CommandSegment:
    """Piecewise-constant body velocity command segment ``(vx, vy, wz)``."""

    duration_s: float
    vx: float
    vy: float
    wz: float


DEFAULT_COMMAND_PROFILES: dict[str, list[CommandSegment]] = {
    "cruise_forward": [
        CommandSegment(0.4, 0.0, 0.0, 0.0),
        CommandSegment(5.6, 1.0, 0.0, 0.0),
    ],
    "stairs_climb": [
        CommandSegment(0.4, 0.0, 0.0, 0.0),
        CommandSegment(6.6, 1.2, 0.0, 0.0),
    ],
    "s_curve_avoid": [
        CommandSegment(0.4, 0.0, 0.0, 0.0),
        CommandSegment(2.0, 0.9, 0.0, 0.35),
        CommandSegment(2.0, 0.9, 0.0, -0.35),
        CommandSegment(1.6, 0.8, 0.0, 0.0),
    ],
    "lateral_and_spin": [
        CommandSegment(0.4, 0.0, 0.0, 0.0),
        CommandSegment(2.0, 0.6, 0.35, 0.0),
        CommandSegment(1.8, 0.0, 0.0, 0.7),
        CommandSegment(1.8, 0.8, -0.25, -0.2),
    ],
    "stop_and_go": [
        CommandSegment(0.4, 0.0, 0.0, 0.0),
        CommandSegment(2.2, 1.1, 0.0, 0.0),
        CommandSegment(1.0, 0.0, 0.0, 0.0),
        CommandSegment(2.4, 0.9, 0.0, 0.2),
    ],
    "courtyard_cruise_turn_stop": [
        CommandSegment(0.4, 0.0, 0.0, 0.0),
        CommandSegment(3.0, 0.85, 0.0, 0.0),
        CommandSegment(2.0, 0.65, 0.0, 0.30),
        CommandSegment(1.6, 0.0, 0.0, 0.0),
    ],
    "courtyard_forward_spin360_reverse": [
        CommandSegment(0.5, 0.0, 0.0, 0.0),
        CommandSegment(4.5, 0.85, 0.0, 0.0),
        CommandSegment(0.5, 0.0, 0.0, 0.0),
        CommandSegment(8.5, 0.0, 0.0, 0.80),
        CommandSegment(1.0, 0.0, 0.0, 0.0),
        CommandSegment(4.5, -0.65, 0.0, 0.0),
        CommandSegment(0.5, 0.0, 0.0, 0.0),
    ],
    "courtyard_arc_turn": [
        CommandSegment(0.4, 0.0, 0.0, 0.0),
        CommandSegment(2.6, 0.25, 0.0, 0.8),
        CommandSegment(2.6, 0.25, 0.0, -0.8),
        CommandSegment(0.4, 0.0, 0.0, 0.0),
    ],
}


def sample_command_at_time(profile_name: str, t_sec: float) -> np.ndarray:
    """Evaluate a named velocity command profile ``(vx, vy, wz)`` at time ``t_sec``."""
    segments = DEFAULT_COMMAND_PROFILES.get(profile_name, DEFAULT_COMMAND_PROFILES["cruise_forward"])
    elapsed = 0.0
    for seg in segments:
        elapsed += seg.duration_s
        if t_sec < elapsed:
            return np.array([seg.vx, seg.vy, seg.wz], dtype=np.float32)
    last = segments[-1]
    return np.array([last.vx, last.vy, last.wz], dtype=np.float32)


class CommandSlewLimiter:
    """Rate-limit body velocity commands ``(vx, vy, wz)`` to avoid discontinuous torque shocks."""

    def __init__(
        self,
        max_lin_accel_mps2: float = 2.5,
        max_ang_accel_radps2: float = 2.5,
    ) -> None:
        self.max_lin_accel = float(max(0.0, max_lin_accel_mps2))
        self.max_ang_accel = float(max(0.0, max_ang_accel_radps2))
        self._state = np.zeros(3, dtype=np.float32)
        self._initialized = False

    def reset(self, initial_cmd: np.ndarray | None = None) -> None:
        if initial_cmd is None:
            self._state = np.zeros(3, dtype=np.float32)
            self._initialized = False
        else:
            self._state = np.asarray(initial_cmd, dtype=np.float32).reshape(3).copy()
            self._initialized = True

    def step(self, target_cmd: np.ndarray, dt_s: float) -> np.ndarray:
        tgt = np.asarray(target_cmd, dtype=np.float32).reshape(3)
        dt = max(float(dt_s), 0.0)
        if not self._initialized:
            self._state = np.zeros(3, dtype=np.float32)
            self._initialized = True
        if dt <= 0.0:
            self._state = tgt.copy()
            return self._state.copy()

        out = self._state.copy()
        if self.max_lin_accel > 0.0:
            max_dv = self.max_lin_accel * dt
            for idx in (0, 1):
                delta = float(tgt[idx] - out[idx])
                out[idx] = float(out[idx] + np.clip(delta, -max_dv, max_dv))
        else:
            out[0] = tgt[0]
            out[1] = tgt[1]

        if self.max_ang_accel > 0.0:
            max_dw = self.max_ang_accel * dt
            delta_w = float(tgt[2] - out[2])
            out[2] = float(out[2] + np.clip(delta_w, -max_dw, max_dw))
        else:
            out[2] = tgt[2]

        self._state = out
        return out.copy()


class ThirdPersonCameraSmoother:
    """Track target XY while exponentially low-pass filtering camera Z to remove vertical jitter."""

    def __init__(
        self,
        offset_xyz: tuple[float, float, float] = (-2.0, -1.5, 1.15),
        z_tau_s: float = 0.25,
    ) -> None:
        self.offset = np.asarray(offset_xyz, dtype=np.float64).reshape(3)
        self.z_tau_s = float(max(0.0, z_tau_s))
        self._smooth_z: float | None = None

    def reset(self, target_z: float | None = None) -> None:
        self._smooth_z = None if target_z is None else float(target_z)

    def update(self, target_xyz: np.ndarray | tuple[float, float, float], dt_s: float) -> np.ndarray:
        tgt = np.asarray(target_xyz, dtype=np.float64).reshape(3)
        if self._smooth_z is None or self.z_tau_s <= 0.0 or dt_s <= 0.0:
            self._smooth_z = float(tgt[2])
        else:
            alpha = 1.0 - math.exp(-float(dt_s) / self.z_tau_s)
            self._smooth_z = self._smooth_z + alpha * (float(tgt[2]) - self._smooth_z)
        return np.array(
            [tgt[0] + self.offset[0], tgt[1] + self.offset[1], self._smooth_z + self.offset[2]],
            dtype=np.float64,
        )


def compute_heading_hold_wz(
    target_yaw: float,
    current_yaw: float,
    kp: float,
    deadband_deg: float = 2.0,
    max_wz: float = 0.8,
) -> float:
    """Proportional heading-hold angular velocity with a continuous deadband."""
    if kp <= 0.0:
        return 0.0
    yaw_err = math.atan2(math.sin(target_yaw - current_yaw), math.cos(target_yaw - current_yaw))
    deadband_rad = math.radians(max(0.0, float(deadband_deg)))
    if abs(yaw_err) <= deadband_rad:
        return 0.0
    eff_err = math.copysign(abs(yaw_err) - deadband_rad, yaw_err)
    return float(np.clip(kp * eff_err, -abs(max_wz), abs(max_wz)))


SUPPORTED_GAIT_MODES: tuple[str, ...] = ("basic", "stair")

# Real S10 Pro /GAIT hex codes verified against hardware deployment (s10-autonomy)
GAIT_MODE_CODES: dict[str, dict[str, str]] = {
    "basic": {"regular": "0x1001", "nav": "0x3002"},
    "stair": {"regular": "0x1003", "nav": "0x3003"},
}


@dataclass
class S10RolloutPlan:
    """Normalized parameters shared between Isaac Lab and MuJoCo rollout workers."""

    num_episodes: int = 4
    episode_duration_s: float = 5.0
    record_fps: float = 20.0
    render_wh: tuple[int, int] = (640, 480)
    enable_cameras: bool = True
    enable_lidars: bool = True
    lidar_channels: int = 16
    lidar_horizontal_rays: int = 90
    lidar_max_range_m: float = 25.0
    gait_mode: str = "basic"  # "basic" (<=10cm stairs) | "stair" (12-20cm stairs)
    policy_mode: str = "pretrained_onnx"  # "pretrained_onnx" | "rsl_rl_pt"
    policy_path: str | None = None
    stair_policy_path: str | None = None
    strict_gait_policy: bool = False
    command_profiles: list[str] = field(
        default_factory=lambda: ["stairs_climb", "s_curve_avoid", "lateral_and_spin", "stop_and_go"]
    )
    heading_hold_kp: float = 0.0  # >0 keeps straight heading on stairs/track tests
    heading_hold_deadband_deg: float = 2.0
    closed_loop_spin: bool = False
    spin_timeout_s: float = 15.0
    contact_diagnostics: bool = False
    mujoco_dt_sec: float = MUJOCO_SIM_DT_SEC
    wheel_armature: float = S10_WHEEL_ARMATURE
    settle_duration_s: float = 0.4
    cmd_max_lin_accel_mps2: float = 2.5
    cmd_max_ang_accel_radps2: float = 2.5
    terrain_friction: float | None = None
    camera_z_smooth_tau_s: float = 0.25
    export_fg_depth: bool = False  # Export robot-only RGB/depth & 5-cam OpenCV poses for compositing
    seed: int = 42

    def __post_init__(self) -> None:
        if not (math.isfinite(self.spin_timeout_s) and self.spin_timeout_s > 0.0):
            raise ValueError("spin_timeout_s must be positive and finite")
        if not (math.isfinite(self.mujoco_dt_sec) and 0.0 < self.mujoco_dt_sec <= POLICY_DT_SEC + 1e-12):
            raise ValueError(
                f"mujoco_dt_sec must be finite and in (0, {POLICY_DT_SEC}], got {self.mujoco_dt_sec}"
            )
        ratio = POLICY_DT_SEC / self.mujoco_dt_sec
        if abs(ratio - round(ratio)) > 1e-6 or round(ratio) < 1:
            raise ValueError(
                f"mujoco_dt_sec={self.mujoco_dt_sec} must evenly divide POLICY_DT_SEC={POLICY_DT_SEC}"
            )
        for field_name in (
            "wheel_armature",
            "settle_duration_s",
            "heading_hold_deadband_deg",
            "cmd_max_lin_accel_mps2",
            "cmd_max_ang_accel_radps2",
            "camera_z_smooth_tau_s",
        ):
            val = float(getattr(self, field_name))
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(f"{field_name} must be finite and >= 0, got {val}")
        if self.terrain_friction is not None:
            if not math.isfinite(self.terrain_friction) or self.terrain_friction <= 0.0:
                raise ValueError(
                    f"terrain_friction must be finite and > 0, got {self.terrain_friction}"
                )

    @property
    def mujoco_decimation(self) -> int:
        return max(1, int(round(POLICY_DT_SEC / self.mujoco_dt_sec)))

    @classmethod
    def from_params(cls, params: dict[str, Any]) -> S10RolloutPlan:
        gait_mode = str(params.get("gait_mode", "basic")).lower()
        if gait_mode not in SUPPORTED_GAIT_MODES:
            valid = ", ".join(SUPPORTED_GAIT_MODES)
            raise ValueError(f"Unsupported gait_mode '{gait_mode}'. Expected one of: [{valid}]")
        wh = params.get("render_wh", [640, 480])
        profiles = params.get(
            "command_profiles",
            ["stairs_climb", "s_curve_avoid", "lateral_and_spin", "stop_and_go"],
        )
        raw_friction = params.get("terrain_friction")
        return cls(
            num_episodes=int(params.get("num_episodes", 4)),
            episode_duration_s=float(params.get("episode_duration_s", 5.0)),
            record_fps=float(params.get("fps", 20.0)),
            render_wh=(int(wh[0]), int(wh[1])),
            enable_cameras=bool(params.get("enable_cameras", True)),
            enable_lidars=bool(params.get("enable_lidars", True)),
            lidar_channels=int(params.get("lidar_channels", 16)),
            lidar_horizontal_rays=int(params.get("lidar_horizontal_rays", 90)),
            lidar_max_range_m=float(params.get("lidar_max_range_m", 25.0)),
            gait_mode=gait_mode,
            policy_mode=str(params.get("policy", "pretrained_onnx")),
            policy_path=params.get("policy_path"),
            stair_policy_path=params.get("stair_policy_path"),
            strict_gait_policy=bool(params.get("strict_gait_policy", False)),
            command_profiles=[str(p) for p in profiles],
            heading_hold_kp=float(params.get("heading_hold_kp", 0.0)),
            heading_hold_deadband_deg=float(params.get("heading_hold_deadband_deg", 2.0)),
            closed_loop_spin=bool(params.get("closed_loop_spin", False)),
            spin_timeout_s=float(params.get("spin_timeout_s", 15.0)),
            contact_diagnostics=bool(params.get("contact_diagnostics", False)),
            mujoco_dt_sec=float(params.get("mujoco_dt_sec", MUJOCO_SIM_DT_SEC)),
            wheel_armature=float(params.get("wheel_armature", S10_WHEEL_ARMATURE)),
            settle_duration_s=float(params.get("settle_duration_s", 0.4)),
            cmd_max_lin_accel_mps2=float(params.get("cmd_max_lin_accel_mps2", 2.5)),
            cmd_max_ang_accel_radps2=float(params.get("cmd_max_ang_accel_radps2", 2.5)),
            terrain_friction=None if raw_friction is None else float(raw_friction),
            camera_z_smooth_tau_s=float(params.get("camera_z_smooth_tau_s", 0.25)),
            export_fg_depth=bool(params.get("export_fg_depth", False)),
            seed=int(params.get("seed", 42)),
        )


def resolve_gait_policy_path(
    plan: S10RolloutPlan,
    robot_cfg: dict[str, Any],
    weights_dir: Path,
    repo_root: Path,
) -> tuple[Path, str]:
    """Resolve locomotion policy checkpoint for ``plan.gait_mode`` (``basic`` | ``stair``).

    Returns ``(checkpoint_path, resolved_label)`` where ``resolved_label`` is one of
    ``"basic"``, ``"stair"``, or ``"basic_fallback"``.
    """
    if plan.gait_mode not in SUPPORTED_GAIT_MODES:
        valid = ", ".join(SUPPORTED_GAIT_MODES)
        raise ValueError(f"Unsupported gait_mode '{plan.gait_mode}'. Expected one of: [{valid}]")

    def _expand(raw: str | None) -> Path | None:
        if not raw:
            return None
        expanded = raw.replace("${WM_DATA_ROOT}", str(weights_dir.parent))
        p = Path(expanded).expanduser()
        if p.is_absolute():
            return p.resolve()
        cand = (repo_root / p).resolve()
        return cand if cand.exists() else p.resolve()

    gaits_cfg = robot_cfg.get("gaits", {})
    official_rel = robot_cfg.get("official_assets", {}).get(
        "pretrained_policy_onnx",
        "third_party/repos/sdk_deploy/src/S10_sdk_deploy/policy/policy.onnx",
    )

    basic_candidates = [
        _expand(plan.policy_path) if plan.gait_mode == "basic" else None,
        weights_dir / "s10_policy_basic.onnx",
        weights_dir / "s10_policy.onnx",
        _expand(gaits_cfg.get("basic", {}).get("policy_path")),
        (repo_root / official_rel).resolve(),
    ]

    if plan.gait_mode == "stair":
        stair_candidates = [
            _expand(plan.stair_policy_path),
            _expand(plan.policy_path),
            weights_dir / "s10_policy_stair.onnx",
            weights_dir / "s10_policy_stair.pt",
            _expand(gaits_cfg.get("stair", {}).get("policy_path")),
        ]
        for cand in stair_candidates:
            if cand is not None and cand.is_file():
                return cand, "stair"

        allow_fallback = (
            not plan.strict_gait_policy
            and bool(gaits_cfg.get("stair", {}).get("fallback_to_basic", True))
        )
        if not allow_fallback:
            tried = "\n  - ".join(str(c) for c in stair_candidates if c is not None)
            raise FileNotFoundError(
                "Dedicated stair-gait policy not found for gait_mode='stair' (strict_gait_policy=True).\n"
                f"Tried:\n  - {tried}\n"
                "Train a stair policy on 4090 via rl_training (Rough-Deeprobotics-S10-v0) "
                "and export to $WM_DATA_ROOT/00_weights/s10_policy_stair.onnx."
            )
        for cand in basic_candidates:
            if cand is not None and cand.is_file():
                return cand, "basic_fallback"

    for cand in basic_candidates:
        if cand is not None and cand.is_file():
            return cand, "basic"

    tried = "\n  - ".join(str(c) for c in basic_candidates if c is not None)
    raise FileNotFoundError(
        "Could not locate S10 locomotion policy. Tried:\n"
        f"  - {tried}\n"
        "Run: python scripts/setup_third_party.py sdk_deploy"
    )


# =============================================================================
# Isaac Lab 2.3.2 Tier-1 Non-Invasive Subclass Builder (Lazy GPU Import)
# =============================================================================

def build_s10_campus_env_cfg(
    robot_cfg_dict: dict[str, Any],
    scene_dir: Path | None,
    scene_graph: dict[str, Any],
    plan: S10RolloutPlan,
    num_envs: int = 1,
    device: str = "cuda:0",
) -> Any:
    """Construct a Tier-1 subclass of ``DeeproboticsS10RoughEnvCfg`` for Isaac Lab 2.3.2.

    Must be called AFTER ``isaaclab.app.AppLauncher`` has initialized Omniverse.
    """
    import isaaclab.sim as sim_utils
    from isaaclab.assets import AssetBaseCfg
    from isaaclab.sensors import CameraCfg, ImuCfg, RayCasterCfg, patterns
    from isaaclab.terrains import TerrainImporterCfg
    from isaaclab.utils import configclass
    from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.deeprobotics_s10.rough_env_cfg import (
        DeeproboticsS10RoughEnvCfg,
    )
    from rl_training.tasks.manager_based.locomotion.velocity.velocity_env_cfg import MySceneCfg

    width, height = plan.render_wh
    cam_mounts = robot_cfg_dict.get("cameras", {}).get("mounts", {})
    fixed_sensors = robot_cfg_dict.get("fixed_sensors", {})

    def _make_cam_cfg(cam_name: str, include_depth: bool) -> CameraCfg:
        mount = cam_mounts[cam_name]
        hfov = float(mount.get("target_hfov_deg", 100.0))
        h_ap, v_ap = hfov_to_pinhole_apertures(hfov, width=width, height=height, focal_length_mm=24.0)
        xyz = tuple(float(v) for v in mount["xyz"])
        quat = rpy_to_quat_wxyz(mount["rpy"])
        data_types = ["rgb", "distance_to_image_plane"] if include_depth else ["rgb"]
        return CameraCfg(
            prim_path=f"{{ENV_REGEX_NS}}/Robot/base_link/cam_{cam_name}",
            update_period=1.0 / max(plan.record_fps, 1.0),
            height=height,
            width=width,
            data_types=data_types,
            spawn=sim_utils.PinholeCameraCfg(
                focal_length=24.0,
                focus_distance=400.0,
                horizontal_aperture=h_ap,
                vertical_aperture=v_ap,
                clipping_range=(0.05, 50.0),
            ),
            offset=CameraCfg.OffsetCfg(pos=xyz, rot=quat, convention="world"),
        )

    def _make_lidar_cfg(link_name: str) -> RayCasterCfg:
        h_res = 180.0 / max(plan.lidar_horizontal_rays, 1)
        return RayCasterCfg(
            prim_path=f"{{ENV_REGEX_NS}}/Robot/{link_name}",
            offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 0.0)),
            ray_alignment="base",
            pattern_cfg=patterns.LidarPatternCfg(
                channels=plan.lidar_channels,
                vertical_fov_range=(-15.0, 15.0),
                horizontal_fov_range=(-90.0, 90.0),
                horizontal_res=h_res,
            ),
            max_distance=plan.lidar_max_range_m,
            drift_range=(0.0, 0.0),
            debug_vis=False,
            mesh_prim_paths=["/World/ground"],
            update_period=1.0 / max(plan.record_fps, 1.0),
        )

    @configclass
    class S10CampusSceneCfg(MySceneCfg):
        """Extended Isaac Lab scene with S10 quad-cameras, dual LiDARs, IMU, and optional NuRec 3DGS."""

        cam_front: CameraCfg | None = None
        cam_back: CameraCfg | None = None
        cam_left: CameraCfg | None = None
        cam_right: CameraCfg | None = None
        lidar_front: RayCasterCfg | None = None
        lidar_back: RayCasterCfg | None = None
        imu: ImuCfg | None = None
        visual_nurec_scene: AssetBaseCfg | None = None

    @configclass
    class DeeproboticsS10CampusEnvCfg(DeeproboticsS10RoughEnvCfg):
        scene: S10CampusSceneCfg = S10CampusSceneCfg(num_envs=num_envs, env_spacing=4.0)

        def __post_init__(self) -> None:
            super().__post_init__()
            self.disable_zero_weight_rewards()

            self.seed = plan.seed
            self.sim.device = device
            self.episode_length_s = max(plan.episode_duration_s + 2.0, 10.0)

            # Match official sdk_deploy policy.onnx hipx default (±0.05 rad)
            if plan.policy_mode == "pretrained_onnx":
                self.scene.robot.init_state.joint_pos["[f,h]l_hipx.*"] = 0.05
                self.scene.robot.init_state.joint_pos["[f,h]r_hipx.*"] = -0.05
                self.scene.robot.init_state.pos = (0.0, 0.0, 0.48)

            # Evaluation-clean MDP overrides (no observation noise or random pushes)
            self.observations.policy.enable_corruption = False
            for evt_attr in (
                "randomize_apply_external_force_torque",
                "randomize_push_robot",
                "randomize_actuator_gains",
                "randomize_rigid_body_mass",
                "randomize_rigid_body_mass_base",
                "randomize_rigid_body_inertia",
                "randomize_com_positions",
            ):
                if hasattr(self.events, evt_attr):
                    setattr(self.events, evt_attr, None)
            self.events.randomize_reset_base.params["pose_range"] = {
                "x": (0.0, 0.0),
                "y": (0.0, 0.0),
                "z": (0.0, 0.0),
                "roll": (0.0, 0.0),
                "pitch": (0.0, 0.0),
                "yaw": (0.0, 0.0),
            }
            self.events.randomize_reset_base.params["velocity_range"] = {
                "x": (0.0, 0.0),
                "y": (0.0, 0.0),
                "z": (0.0, 0.0),
                "roll": (0.0, 0.0),
                "pitch": (0.0, 0.0),
                "yaw": (0.0, 0.0),
            }
            self.curriculum.terrain_levels = None
            self.curriculum.command_levels = None

            # Configure terrain from SceneAsset (Week 3–4 reconstructed USD OR Week 2 built-in preset)
            collision_rel = str(scene_graph.get("collision_mesh_relpath", "")).strip()
            nurec_rel = str(scene_graph.get("visual_nurec_usd_relpath", "")).strip()
            preset = str(scene_graph.get("terrain_preset") or "isaac_rough_mixed")

            collision_usd = (
                (scene_dir / collision_rel).with_suffix(".usd")
                if scene_dir and collision_rel
                else None
            )
            if collision_usd and collision_usd.exists():
                self.scene.terrain = TerrainImporterCfg(
                    prim_path="/World/ground",
                    terrain_type="usd",
                    usd_path=str(collision_usd),
                    collision_group=-1,
                    physics_material=self.scene.terrain.physics_material,
                    debug_vis=False,
                )
                self.terminations.terrain_out_of_bounds = None
            elif preset == "isaac_flat":
                self.scene.terrain.terrain_type = "plane"
                self.scene.terrain.terrain_generator = None
                self.scene.height_scanner = None
                self.scene.height_scanner_base = None
                self.observations.critic.height_scan = None
                self.rewards.base_height_l2.params["sensor_cfg"] = None
                self.rewards.hipy_joint_pos_penalty.params["sensor_cfg"] = None
                self.rewards.knee_joint_pos_penalty.params["sensor_cfg"] = None
                self.terminations.terrain_out_of_bounds = None
            elif self.scene.terrain.terrain_generator is not None:
                tg = self.scene.terrain.terrain_generator
                tg.num_rows = 5
                tg.num_cols = 5
                tg.curriculum = False
                self.scene.terrain.max_init_terrain_level = None
                weights = scene_graph.get("extra", {}).get("sub_terrain_weights", {})
                for sub_name, weight in weights.items():
                    if sub_name in tg.sub_terrains:
                        tg.sub_terrains[sub_name].proportion = float(weight)
                step_range = scene_graph.get("extra", {}).get("step_height_range")
                if step_range and "pyramid_stairs" in tg.sub_terrains:
                    tg.sub_terrains["pyramid_stairs"].step_height_range = (
                        float(step_range[0]),
                        float(step_range[1]),
                    )

            # Optional Week 4 NuRec 3DGS visual stage overlay
            if scene_dir and nurec_rel and (scene_dir / nurec_rel).exists():
                self.scene.visual_nurec_scene = AssetBaseCfg(
                    prim_path="/World/visual_nurec",
                    spawn=sim_utils.UsdFileCfg(usd_path=str(scene_dir / nurec_rel)),
                )

            # Attach 4-direction cameras from configs/robots/lynx_s10.yaml
            if plan.enable_cameras:
                if "front" in cam_mounts:
                    self.scene.cam_front = _make_cam_cfg("front", include_depth=True)
                if "back" in cam_mounts:
                    self.scene.cam_back = _make_cam_cfg("back", include_depth=False)
                if "left" in cam_mounts:
                    self.scene.cam_left = _make_cam_cfg("left", include_depth=False)
                if "right" in cam_mounts:
                    self.scene.cam_right = _make_cam_cfg("right", include_depth=False)

            # Attach dual multi-line LiDARs on official S10.urdf fixed links
            if plan.enable_lidars:
                front_link = fixed_sensors.get("front_lidar", {}).get("link", "front_lidar_link")
                back_link = fixed_sensors.get("back_lidar", {}).get("link", "back_lidar_link")
                self.scene.lidar_front = _make_lidar_cfg(front_link)
                self.scene.lidar_back = _make_lidar_cfg(back_link)

            # Attach IMU on official S10.urdf imu_link
            imu_link = fixed_sensors.get("imu", {}).get("link", "imu_link")
            self.scene.imu = ImuCfg(
                prim_path=f"{{ENV_REGEX_NS}}/Robot/{imu_link}",
                update_period=self.sim.dt * self.decimation,
            )

    return DeeproboticsS10CampusEnvCfg()
