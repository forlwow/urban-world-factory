"""Pure-CPU unit tests for Week 2 S10 kinematics, sensor extrinsics, built-in scenes, and worker helpers."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from wf.core.artifacts import ArtifactKind, SceneGraphContract
from wf.core.registry import ExecutionContext, discover_all_ops
from wf.core.storage import DataRootManager
from wf.integrations.deeprobotics_s10.ext.s10_campus_cfg import (
    GAIT_MODE_CODES,
    POLICY_JOINT_ORDER,
    POLICY_OBS_DIM,
    POLICY_TO_ROBOT_IDX,
    ROBOT_JOINT_ORDER,
    ROBOT_TO_POLICY_IDX,
    S10_DEFAULT_JOINT_POS_POLICY,
    S10RolloutPlan,
    build_s10_policy_obs,
    hfov_to_pinhole_apertures,
    hfov_to_vfov_deg,
    load_s10_sensor_config,
    mount_rpy_to_mujoco_cam_quat_wxyz,
    resolve_gait_policy_path,
    rpy_to_quat_wxyz,
    rpy_to_rotmat,
    sample_command_at_time,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_s10_joint_order_permutations_are_exact_inverses() -> None:
    assert len(ROBOT_JOINT_ORDER) == 16
    assert len(POLICY_JOINT_ORDER) == 16

    permuted = tuple(ROBOT_JOINT_ORDER[i] for i in ROBOT_TO_POLICY_IDX)
    assert permuted == POLICY_JOINT_ORDER

    roundtrip = tuple(permuted[i] for i in POLICY_TO_ROBOT_IDX)
    assert roundtrip == ROBOT_JOINT_ORDER

    cfg = load_s10_sensor_config(REPO_ROOT / "configs/robots/lynx_s10.yaml")
    yaml_joints = tuple(cfg["joints"]["leg_joints"] + cfg["joints"]["wheel_joints"])
    assert yaml_joints == POLICY_JOINT_ORDER


def test_build_s10_policy_obs_matches_57d_contract_and_masks_wheels() -> None:
    ang_vel = np.array([0.4, -0.8, 1.2], dtype=np.float32)
    proj_g = np.array([0.0, 0.0, -1.0], dtype=np.float32)
    cmd = np.array([1.0, 0.0, 0.2], dtype=np.float32)
    jpos = S10_DEFAULT_JOINT_POS_POLICY.copy()
    jpos[12:16] = np.array([10.0, -20.0, 30.0, -40.0], dtype=np.float32)  # huge wheel angles
    jvel = np.ones(16, dtype=np.float32) * 20.0
    last_act = np.linspace(-1.0, 1.0, 16, dtype=np.float32)

    obs = build_s10_policy_obs(ang_vel, proj_g, cmd, jpos, jvel, last_act)
    assert obs.shape == (POLICY_OBS_DIM,)
    assert obs.dtype == np.float32
    np.testing.assert_allclose(obs[0:3], ang_vel * 0.25)
    np.testing.assert_allclose(obs[3:6], proj_g)
    np.testing.assert_allclose(obs[6:9], cmd)
    # Leg offsets zero because jpos == default; wheel offsets MUST be masked to 0
    np.testing.assert_allclose(obs[9:25], np.zeros(16, dtype=np.float32), atol=1e-6)
    np.testing.assert_allclose(obs[25:41], np.ones(16, dtype=np.float32))  # 20 * 0.05
    np.testing.assert_allclose(obs[41:57], last_act)


def _quat_to_rotmat(q: tuple[float, float, float, float]) -> np.ndarray:
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


@pytest.mark.parametrize(
    ("cam_name", "expected_look"),
    [
        ("front", np.array([1.0, 0.0, 0.0])),
        ("back", np.array([-1.0, 0.0, 0.0])),
        ("left", np.array([0.0, 1.0, 0.0])),
        ("right", np.array([0.0, -1.0, 0.0])),
    ],
)
def test_mujoco_camera_quaternions_point_along_expected_body_axes(
    cam_name: str, expected_look: np.ndarray
) -> None:
    cfg = load_s10_sensor_config(REPO_ROOT / "configs/robots/lynx_s10.yaml")
    rpy = cfg["cameras"]["mounts"][cam_name]["rpy"]
    quat = mount_rpy_to_mujoco_cam_quat_wxyz(rpy)
    assert math.isclose(sum(v * v for v in quat), 1.0, rel_tol=1e-6)

    rot = _quat_to_rotmat(quat)
    # MuJoCo cameras look along local -Z with image-up along +Y
    look_dir = rot @ np.array([0.0, 0.0, -1.0])
    up_dir = rot @ np.array([0.0, 1.0, 0.0])
    np.testing.assert_allclose(look_dir, expected_look, atol=1e-4)
    np.testing.assert_allclose(up_dir, np.array([0.0, 0.0, 1.0]), atol=1e-4)

    # Also verify standard world-convention quaternion round-trips rpy_to_rotmat
    np.testing.assert_allclose(_quat_to_rotmat(rpy_to_quat_wxyz(rpy)), rpy_to_rotmat(rpy), atol=1e-6)


def test_pinhole_fov_and_aperture_math() -> None:
    vfov = hfov_to_vfov_deg(100.0, width=640, height=480)
    assert 70.0 < vfov < 86.0
    h_ap, v_ap = hfov_to_pinhole_apertures(100.0, width=640, height=480, focal_length_mm=24.0)
    assert math.isclose(v_ap / h_ap, 480.0 / 640.0, rel_tol=1e-6)


def test_builtin_terrain_scene_op_emits_valid_scene_asset(tmp_path: Path) -> None:
    reg = discover_all_ops()
    op = reg.get("native.scene.builtin_terrain")
    mgr = DataRootManager(tmp_path / "wm_data")
    mgr.init_layout()
    run_dir = mgr.run_dir("test_builtin_scene")

    ctx = ExecutionContext(
        run_id="test_builtin_scene",
        step_id="scene",
        data_root=mgr,
        run_dir=run_dir,
        params={"scene_id": "w2_stairs", "terrain_preset": "isaac_stairs"},
        scene_config=str(REPO_ROOT / "configs/scenes/campus_stairs.yaml"),
    )
    outs = op.run({}, ctx)
    rec = outs[ArtifactKind.SCENE_ASSET]
    assert (rec.path / "artifact.json").exists()
    sg = SceneGraphContract.model_validate_json(
        (rec.path / "scene_graph.json").read_text(encoding="utf-8")
    )
    assert sg.scene_id == "w2_stairs"
    assert sg.terrain_preset == "isaac_stairs"
    assert sg.friction_priors["stairs"] == pytest.approx(0.82)

    bad_ctx = ExecutionContext(
        run_id="test_builtin_scene",
        step_id="bad_scene",
        data_root=mgr,
        run_dir=run_dir,
        params={"terrain_preset": "does_not_exist"},
    )
    with pytest.raises(ValueError, match="Unknown terrain_preset"):
        op.run({}, bad_ctx)


def test_rollout_plan_and_command_profiles() -> None:
    plan = S10RolloutPlan.from_params(
        {"num_episodes": 2, "render_wh": [320, 240], "fps": 10.0, "gait_mode": "stair"}
    )
    assert plan.num_episodes == 2
    assert plan.render_wh == (320, 240)
    assert plan.gait_mode == "stair"
    cmd0 = sample_command_at_time("stairs_climb", 0.1)
    cmd1 = sample_command_at_time("stairs_climb", 2.0)
    np.testing.assert_allclose(cmd0, [0.0, 0.0, 0.0])
    assert cmd1[0] > 1.0

    with pytest.raises(ValueError, match="Unsupported gait_mode"):
        S10RolloutPlan.from_params({"gait_mode": "fly"})


def test_lynx_s10_yaml_aligns_with_real_hardware_ros2_and_gaits() -> None:
    cfg = load_s10_sensor_config(REPO_ROOT / "configs/robots/lynx_s10.yaml")
    assert cfg["ros2"]["distro"] == "jazzy"
    assert cfg["ros2"]["topics"]["imu"] == "/IMU"
    assert cfg["ros2"]["topics"]["lidar_points"] == "/LIDAR/POINTS"
    assert cfg["ros2"]["topics"]["gait_cmd"] == "/GAIT"
    assert cfg["safety_envelope_m"]["length"] == pytest.approx(1.05)
    assert cfg["safety_envelope_m"]["width"] == pytest.approx(0.60)
    assert cfg["gaits"]["basic"]["nav_code"] == GAIT_MODE_CODES["basic"]["nav"]
    assert cfg["gaits"]["stair"]["nav_code"] == GAIT_MODE_CODES["stair"]["nav"]


def test_dual_gait_policy_resolution_and_fallback(tmp_path: Path) -> None:
    weights_dir = tmp_path / "00_weights"
    weights_dir.mkdir(parents=True)
    basic_onnx = weights_dir / "s10_policy.onnx"
    basic_onnx.write_bytes(b"fake_basic")

    cfg = load_s10_sensor_config(REPO_ROOT / "configs/robots/lynx_s10.yaml")

    # 1. Basic mode resolves basic policy
    plan_basic = S10RolloutPlan.from_params({"gait_mode": "basic"})
    p_basic, label_basic = resolve_gait_policy_path(plan_basic, cfg, weights_dir, tmp_path)
    assert p_basic == basic_onnx
    assert label_basic == "basic"

    # 2. Stair mode without stair weights falls back to basic when strict_gait_policy=False
    plan_stair_fb = S10RolloutPlan.from_params({"gait_mode": "stair", "strict_gait_policy": False})
    p_fb, label_fb = resolve_gait_policy_path(plan_stair_fb, cfg, weights_dir, tmp_path)
    assert p_fb == basic_onnx
    assert label_fb == "basic_fallback"

    # 3. Stair mode with strict_gait_policy=True raises FileNotFoundError when stair weights absent
    plan_stair_strict = S10RolloutPlan.from_params({"gait_mode": "stair", "strict_gait_policy": True})
    with pytest.raises(FileNotFoundError, match="Dedicated stair-gait policy not found"):
        resolve_gait_policy_path(plan_stair_strict, cfg, weights_dir, tmp_path)

    # 4. Dedicated stair weights resolve cleanly to 'stair'
    stair_onnx = weights_dir / "s10_policy_stair.onnx"
    stair_onnx.write_bytes(b"fake_stair")
    p_stair, label_stair = resolve_gait_policy_path(plan_stair_strict, cfg, weights_dir, tmp_path)
    assert p_stair == stair_onnx
    assert label_stair == "stair"
