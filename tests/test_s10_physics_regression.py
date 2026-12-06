"""CPU unit tests and live MuJoCo + ONNX physics regression tests for Lynx S10.

Pure-CPU tests always run (no MuJoCo or ONNX required, CI-safe).
Live MuJoCo + ONNX regression tests automatically run whenever ``mujoco``,
``onnxruntime``, official ``S10.xml``, and ``policy.onnx`` are present either
under ``third_party/repos/`` or via ``S10_MJCF_XML`` / ``S10_POLICY_ONNX``.
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import struct
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from wf.core.artifacts import ArtifactKind, ArtifactMeta, ArtifactRecord, SceneGraphContract
from wf.core.storage import DataRootManager, read_episode_meta, read_episode_telemetry
from wf.integrations.deeprobotics_s10.ext.s10_campus_cfg import (
    DEFAULT_COMMAND_PROFILES,
    MUJOCO_POLICY_DECIMATION,
    MUJOCO_SIM_DT_SEC,
    S10_DEFAULT_STAIR_FRICTION,
    S10_NOMINAL_SPAWN_Z_M,
    S10_WHEEL_ARMATURE,
    CommandSlewLimiter,
    S10RolloutPlan,
    ThirdPersonCameraSmoother,
    compute_heading_hold_wz,
    load_s10_sensor_config,
    sample_command_at_time,
)
from wf.native.physics_rules import verify_episode_physics
from wf.native.terrain_hfield import (
    DEFAULT_SPAWN_HEIGHT_OFFSET_M,
    build_hfield_and_boxes_from_cloud,
    rasterize_ground_heightfield,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_cobblestone_curb_cloud(seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    xs = np.linspace(-2.0, 6.0, 320)
    ys = np.linspace(-2.5, 2.5, 200)
    gx, gy = np.meshgrid(xs, ys)
    x = gx.ravel()
    y = gy.ravel()
    z = np.where(y >= 1.2, 0.08, 0.0) + rng.normal(0.0, 0.008, size=x.shape)
    pit_mask = rng.random(size=x.shape) < 0.015
    z[pit_mask] -= rng.uniform(0.018, 0.030, size=int(np.sum(pit_mask)))
    pillars = []
    for px, py in ((3.5, -1.8), (3.5, 1.8)):
        px_pts = rng.uniform(px - 0.15, px + 0.15, size=200)
        py_pts = rng.uniform(py - 0.15, py + 0.15, size=200)
        pz_pts = rng.uniform(0.35, 1.20, size=200)
        pillars.append(np.stack([px_pts, py_pts, pz_pts], axis=-1))
    return np.concatenate([np.stack([x, y, z], axis=-1), *pillars], axis=0).astype(np.float64)


# =============================================================================
# 1. Pure-CPU Unit Tests (Always Run in CI)
# =============================================================================


def test_terrain_hfield_reduces_cobblestone_noise_and_preserves_curb(tmp_path: Path) -> None:
    cloud = _make_cobblestone_curb_cloud(seed=7)

    raw_grid, raw_meta = rasterize_ground_heightfield(
        cloud, ground_percentile=0.0, median_size=1, smooth_passes=0
    )
    sm_grid, sm_meta = rasterize_ground_heightfield(
        cloud, ground_percentile=15.0, median_size=3, smooth_passes=1, edge_preserve_m=0.04
    )
    assert raw_grid.shape == sm_grid.shape

    y_coords = np.linspace(sm_meta["y_min"], sm_meta["y_max"], sm_meta["nrow"])
    flat_band = (y_coords >= -0.8) & (y_coords <= 0.8)
    curb_band = (y_coords >= 1.4) & (y_coords <= 2.2)

    raw_std = float(np.std(raw_grid[flat_band, :]))
    sm_std = float(np.std(sm_grid[flat_band, :]))
    assert sm_std < 0.5 * raw_std, f"Expected >50% roughness reduction, got {sm_std:.5f} vs {raw_std:.5f}"

    # Multipath negative pits (-18..-30 mm) should not survive into the smoothed driving corridor
    assert float(np.min(sm_grid[flat_band, :])) > float(np.min(raw_grid[flat_band, :])) + 0.010

    # 8 cm vertical curb must be preserved cleanly (>= 95%)
    step_height = float(np.median(sm_grid[curb_band, :]) - np.median(sm_grid[flat_band, :]))
    assert step_height / 0.08 >= 0.95

    # Full artifact emission check (16-bit PNG header + terrain_spec.json + obstacle boxes + spawn height)
    spec = build_hfield_and_boxes_from_cloud(cloud, tmp_path / "scene_out")
    png_path = tmp_path / "scene_out" / spec["hfield_file"]
    spec_path = tmp_path / "scene_out" / "terrain_spec.json"
    assert png_path.is_file()
    assert spec_path.is_file()

    png_bytes = png_path.read_bytes()
    assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n"
    width, height, bit_depth, color_type = struct.unpack(">IIBB", png_bytes[16:26])
    assert (height, width) == (spec["nrow"], spec["ncol"])
    assert bit_depth == 16 and color_type == 0
    assert spec["num_obstacle_boxes"] >= 2
    assert spec["spawn_xyz"][2] == pytest.approx(DEFAULT_SPAWN_HEIGHT_OFFSET_M, abs=0.02)
    assert json.loads(spec_path.read_text(encoding="utf-8"))["hfield_file"] == spec["hfield_file"]


def test_terrain_hfield_invalid_inputs_raise() -> None:
    with pytest.raises(ValueError, match="at least 4 finite"):
        rasterize_ground_heightfield(np.zeros((2, 3)))
    pts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0]])
    with pytest.raises(ValueError, match="ground_percentile"):
        rasterize_ground_heightfield(pts, ground_percentile=60.0)
    with pytest.raises(ValueError, match="odd"):
        rasterize_ground_heightfield(pts, median_size=2)


def test_command_slew_limiter_ramps_and_disables() -> None:
    limiter = CommandSlewLimiter(max_lin_accel_mps2=2.5, max_ang_accel_radps2=2.0)
    c1 = limiter.step(np.array([1.0, 0.0, 0.8], dtype=np.float32), dt_s=0.02)
    np.testing.assert_allclose(c1, [0.05, 0.0, 0.04], atol=1e-6)
    for _ in range(25):
        c_end = limiter.step(np.array([1.0, 0.0, 0.8], dtype=np.float32), dt_s=0.02)
    np.testing.assert_allclose(c_end, [1.0, 0.0, 0.8], atol=1e-6)

    limiter.reset()
    c_reset = limiter.step(np.array([-1.0, 0.5, -0.5], dtype=np.float32), dt_s=0.02)
    np.testing.assert_allclose(c_reset, [-0.05, 0.05, -0.04], atol=1e-6)

    passthrough = CommandSlewLimiter(max_lin_accel_mps2=0.0, max_ang_accel_radps2=0.0)
    c_direct = passthrough.step(np.array([1.2, -0.4, 0.9], dtype=np.float32), dt_s=0.02)
    np.testing.assert_allclose(c_direct, [1.2, -0.4, 0.9], atol=1e-6)


def test_third_person_camera_smoother_filters_z_and_tracks_xy() -> None:
    smoother = ThirdPersonCameraSmoother(offset_xyz=(-2.0, -1.5, 1.15), z_tau_s=0.25)
    smoother.reset(target_z=0.425)
    dt = 0.05  # 20 Hz
    raw_z = []
    cam_z = []
    for k in range(80):
        x = 0.05 * k
        y = -0.02 * k
        # 5 Hz vertical ripple (+/- 10 mm)
        z = 0.425 + 0.010 * math.sin(2.0 * math.pi * 5.0 * k * dt)
        pos = smoother.update((x, y, z), dt_s=dt)
        assert pos[0] == pytest.approx(x - 2.0, abs=1e-9)
        assert pos[1] == pytest.approx(y - 1.5, abs=1e-9)
        raw_z.append(z)
        cam_z.append(float(pos[2]))
    assert float(np.std(cam_z)) < 0.35 * float(np.std(raw_z))

    # tau_s == 0 passes through raw Z rigidly
    rigid = ThirdPersonCameraSmoother(offset_xyz=(-2.0, -1.5, 1.15), z_tau_s=0.0)
    p = rigid.update((1.0, 2.0, 0.6), dt_s=0.05)
    np.testing.assert_allclose(p, [-1.0, 0.5, 1.75])


def test_compute_heading_hold_wz_deadband_and_saturation() -> None:
    # Inside ±2 deg deadband -> strictly 0.0
    assert compute_heading_hold_wz(0.0, math.radians(1.5), kp=1.5, deadband_deg=2.0) == 0.0
    assert compute_heading_hold_wz(0.0, math.radians(-1.9), kp=1.5, deadband_deg=2.0) == 0.0
    # Outside deadband -> smooth sign-preserving correction
    wz_pos = compute_heading_hold_wz(0.0, math.radians(-5.0), kp=1.5, deadband_deg=2.0)
    assert wz_pos == pytest.approx(1.5 * math.radians(3.0), rel=1e-6)
    # Wraps across ±pi properly
    wz_wrap = compute_heading_hold_wz(math.pi - 0.02, -math.pi + 0.10, kp=1.0, deadband_deg=0.0)
    assert wz_wrap < 0.0
    # Clamps to max_wz
    assert compute_heading_hold_wz(0.0, -1.5, kp=5.0, deadband_deg=0.0, max_wz=0.8) == pytest.approx(0.8)


def test_s10_rollout_plan_physics_defaults_and_validation() -> None:
    plan = S10RolloutPlan.from_params({})
    assert plan.mujoco_dt_sec == pytest.approx(MUJOCO_SIM_DT_SEC)
    assert plan.mujoco_decimation == MUJOCO_POLICY_DECIMATION
    assert plan.wheel_armature == pytest.approx(S10_WHEEL_ARMATURE)
    assert plan.settle_duration_s == pytest.approx(0.4)
    assert plan.heading_hold_deadband_deg == pytest.approx(2.0)
    assert plan.terrain_friction is None
    assert S10_NOMINAL_SPAWN_Z_M == pytest.approx(0.425)
    assert "courtyard_arc_turn" in DEFAULT_COMMAND_PROFILES
    arc_cmd = sample_command_at_time("courtyard_arc_turn", 1.0)
    assert arc_cmd[0] > 0.0 and arc_cmd[2] > 0.5

    for bad_params in (
        {"mujoco_dt_sec": 0.0},
        {"mujoco_dt_sec": -0.001},
        {"mujoco_dt_sec": 0.003},  # does not evenly divide 0.02
        {"mujoco_dt_sec": 0.05},  # larger than policy dt
        {"wheel_armature": -1e-4},
        {"settle_duration_s": -0.1},
        {"terrain_friction": 0.0},
        {"terrain_friction": -1.0},
    ):
        with pytest.raises(ValueError):
            S10RolloutPlan.from_params(bad_params)


# =============================================================================
# 2. Live MuJoCo + ONNX Physics Regression Tests (Auto-Skipped Without Assets)
# =============================================================================


def _resolve_live_s10_assets() -> tuple[Path, Path] | None:
    if importlib.util.find_spec("mujoco") is None or importlib.util.find_spec("onnxruntime") is None:
        return None
    xml_candidates = [
        Path(os.environ["S10_MJCF_XML"]) if os.environ.get("S10_MJCF_XML") else None,
        REPO_ROOT / "third_party/repos/deep_robotics_model/S10/mjcf/S10.xml",
    ]
    pol_candidates = [
        Path(os.environ["S10_POLICY_ONNX"]) if os.environ.get("S10_POLICY_ONNX") else None,
        REPO_ROOT / "third_party/repos/sdk_deploy/src/S10_sdk_deploy/policy/policy.onnx",
    ]
    xml = next((p.resolve() for p in xml_candidates if p is not None and p.is_file()), None)
    pol = next((p.resolve() for p in pol_candidates if p is not None and p.is_file()), None)
    if xml is None or pol is None:
        return None
    return xml, pol


_LIVE_ASSETS = _resolve_live_s10_assets()
_SKIP_LIVE = pytest.mark.skipif(
    _LIVE_ASSETS is None,
    reason="Live MuJoCo+ONNX S10 assets unavailable (set S10_MJCF_XML & S10_POLICY_ONNX to enable).",
)


@pytest.fixture(scope="module")
def live_s10_env() -> dict[str, Any]:
    assert _LIVE_ASSETS is not None
    xml_path, policy_path = _LIVE_ASSETS
    os.environ["S10_MJCF_XML"] = str(xml_path)
    import onnxruntime as ort

    sess = ort.InferenceSession(str(policy_path), providers=["CPUExecutionProvider"])
    robot_cfg = load_s10_sensor_config(REPO_ROOT / "configs/robots/lynx_s10.yaml")
    return {
        "xml": xml_path,
        "policy": policy_path,
        "sess": sess,
        "in_name": sess.get_inputs()[0].name,
        "out_name": sess.get_outputs()[0].name,
        "robot_cfg": robot_cfg,
    }


def _run_live_scenario(env: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
    import sys

    scripts_dir = str(REPO_ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import bench_s10_physics

    return bench_s10_physics.run_scenario(
        robot_cfg=env["robot_cfg"],
        sess=env["sess"],
        in_name=env["in_name"],
        out_name=env["out_name"],
        dt_sec=MUJOCO_SIM_DT_SEC,
        wheel_armature=S10_WHEEL_ARMATURE,
        **kwargs,
    )


@_SKIP_LIVE
def test_live_mujoco_flat_cruise_zero_chatter(live_s10_env: dict[str, Any]) -> None:
    res = _run_live_scenario(
        live_s10_env,
        name="flat_cruise",
        scene_graph={"terrain_preset": "mujoco_flat", "extra": {}},
        scene_dir=None,
        cmd_fn=lambda _t: [1.0, 0.0, 0.0],
        duration_s=3.5,
        terrain_friction=1.0,
        heading_hold_kp=1.5,
    )
    assert res["wheel_sat_substeps"] == 0
    assert res["wheel_sign_flips"] == 0
    assert res["z_std_mm"] < 2.0
    assert res["max_abs_dz_mm"] < 3.0
    assert res["max_tilt_deg"] < 10.0
    assert res["x_disp_m"] > 2.5


@_SKIP_LIVE
def test_live_mujoco_smoothed_hfield_beats_raw_and_smooths_camera(
    live_s10_env: dict[str, Any], tmp_path: Path
) -> None:
    cloud = _make_cobblestone_curb_cloud(seed=42)
    raw_dir = tmp_path / "raw_scene"
    sm_dir = tmp_path / "smooth_scene"
    build_hfield_and_boxes_from_cloud(cloud, raw_dir, ground_percentile=0.0, median_size=1, smooth_passes=0)
    build_hfield_and_boxes_from_cloud(
        cloud, sm_dir, ground_percentile=15.0, median_size=3, smooth_passes=1, edge_preserve_m=0.04
    )

    r_raw = _run_live_scenario(
        live_s10_env,
        name="hfield_raw",
        scene_graph={"terrain_preset": "external_scene", "extra": {}},
        scene_dir=raw_dir,
        cmd_fn=lambda _t: [0.85, 0.0, 0.0],
        duration_s=3.5,
        terrain_friction=1.0,
        heading_hold_kp=1.5,
    )
    r_sm = _run_live_scenario(
        live_s10_env,
        name="hfield_smoothed",
        scene_graph={"terrain_preset": "external_scene", "extra": {}},
        scene_dir=sm_dir,
        cmd_fn=lambda _t: [0.85, 0.0, 0.0],
        duration_s=3.5,
        terrain_friction=1.0,
        heading_hold_kp=1.5,
    )
    assert r_sm["wheel_sat_substeps"] == 0
    assert r_sm["wheel_sign_flips"] == 0
    assert r_sm["z_std_mm"] < 3.5
    assert r_sm["pitch_p2p_deg"] < 3.0
    assert r_sm["z_std_mm"] < r_raw["z_std_mm"]
    assert r_sm["cam_z_std_mm"] < r_sm["z_std_mm"]


@_SKIP_LIVE
@pytest.mark.parametrize(("step_h_m", "min_max_z"), [(0.08, 0.70), (0.10, 0.78)])
def test_live_mujoco_stairs_climb_cleanly(
    live_s10_env: dict[str, Any], step_h_m: float, min_max_z: float
) -> None:
    res = _run_live_scenario(
        live_s10_env,
        name=f"stairs_{int(step_h_m * 100)}cm",
        scene_graph={
            "terrain_preset": "mujoco_stairs",
            "extra": {"step_height_m": step_h_m, "num_steps": 4, "step_tread_m": 0.36},
        },
        scene_dir=None,
        cmd_fn=lambda _t: [1.2, 0.0, 0.0],
        duration_s=5.0,
        terrain_friction=S10_DEFAULT_STAIR_FRICTION,
        heading_hold_kp=1.5,
    )
    assert res["max_z_m"] >= min_max_z
    assert res["x_end_m"] >= 2.5
    assert res["max_tilt_deg"] < 35.0
    assert res["wheel_sign_flips"] <= 10
    assert res["wheel_sat_substeps"] / max(1, res["total_substeps"]) < 0.05


@_SKIP_LIVE
@pytest.mark.parametrize(
    ("name", "cmd", "min_yaw_deg"),
    [
        ("spin_ccw", [0.0, 0.0, 0.8], 30.0),
        ("spin_cw", [0.0, 0.0, -0.8], 30.0),
        ("arc_turn", [0.25, 0.0, 0.8], 60.0),
    ],
)
def test_live_mujoco_spin_and_arc_turn_zero_chatter(
    live_s10_env: dict[str, Any], name: str, cmd: list[float], min_yaw_deg: float
) -> None:
    res = _run_live_scenario(
        live_s10_env,
        name=name,
        scene_graph={"terrain_preset": "mujoco_flat", "extra": {}},
        scene_dir=None,
        cmd_fn=lambda _t, c=cmd: c,
        duration_s=3.0,
        terrain_friction=1.0,
    )
    assert res["wheel_sat_substeps"] == 0
    assert res["wheel_sign_flips"] == 0
    assert res["max_wheel_vel_radps"] < 12.0
    assert res["max_tilt_deg"] < 15.0
    assert abs(res["yaw_disp_deg"]) >= min_yaw_deg


@_SKIP_LIVE
def test_live_mujoco_worker_end_to_end_external_scene_and_l4a_verify(
    live_s10_env: dict[str, Any], tmp_path: Path
) -> None:
    from wf.integrations.deeprobotics_s10.worker import _run_mujoco_rollout

    data_root = DataRootManager(tmp_path / "wm_data")
    data_root.init_layout()

    scene_dir = data_root.artifact_path(
        kind=ArtifactKind.SCENE_ASSET,
        name="synthetic_courtyard",
        op_name="test.external_scene",
        short_hash="hf001",
    )
    scene_dir.mkdir(parents=True, exist_ok=True)
    cloud = _make_cobblestone_curb_cloud(seed=99)
    build_hfield_and_boxes_from_cloud(cloud, scene_dir)

    sg = SceneGraphContract(
        scene_id="synthetic_courtyard",
        terrain_preset="external_scene",
        extra={"terrain_spec_relpath": "terrain_spec.json"},
    )
    (scene_dir / "scene_graph.json").write_text(sg.model_dump_json(indent=2), encoding="utf-8")
    scene_rec = ArtifactRecord(
        kind=ArtifactKind.SCENE_ASSET,
        artifact_id=scene_dir.name,
        path=scene_dir,
        meta=ArtifactMeta(
            artifact_id=scene_dir.name,
            kind=ArtifactKind.SCENE_ASSET,
            producer_op="test.external_scene",
            config_hash="hf001",
            git_commit="test",
            summary={"scene_id": "synthetic_courtyard", "terrain_preset": "external_scene"},
        ),
    )
    scene_rec.write_meta()

    resp_path = tmp_path / "worker_response.json"
    req = {
        "op_name": "deeprobotics_s10.mujoco_rollout",
        "data_root": str(data_root.root),
        "robot_config": str(REPO_ROOT / "configs/robots/lynx_s10.yaml"),
        "inputs": {ArtifactKind.SCENE_ASSET.value: str(scene_dir)},
        "response_path": str(resp_path),
        "config_hash": "phys01",
        "git_commit": "test",
        "params": {
            "num_episodes": 2,
            "episode_duration_s": 2.5,
            "fps": 10.0,
            "render_wh": [160, 120],
            "enable_cameras": False,
            "enable_lidars": True,
            "lidar_channels": 8,
            "lidar_horizontal_rays": 30,
            "policy_path": str(live_s10_env["policy"]),
            "heading_hold_kp": 1.5,
            "export_fg_depth": True,
            "command_profiles": ["cruise_forward", "courtyard_arc_turn"],
        },
    }
    _run_mujoco_rollout(req)

    assert resp_path.is_file()
    out_dir = Path(json.loads(resp_path.read_text(encoding="utf-8"))["outputs"][ArtifactKind.ROLLOUT_EPISODE.value])
    assert (out_dir / "artifact.json").is_file()

    for ep_id in ("ep_00000", "ep_00001"):
        ep_dir = out_dir / ep_id
        meta = read_episode_meta(ep_dir)
        tel = read_episode_telemetry(ep_dir)

        diag = meta.extra["physics_diagnostics"]
        assert diag["mujoco_dt_sec"] == pytest.approx(MUJOCO_SIM_DT_SEC)
        assert diag["mujoco_decimation"] == MUJOCO_POLICY_DECIMATION
        assert diag["wheel_armature"] == pytest.approx(S10_WHEEL_ARMATURE)
        assert diag["wheel_torque_sat_substeps"] == 0
        assert diag["wheel_torque_sign_flips"] == 0

        ts = tel["timestamps"]
        assert ts[0] == pytest.approx(0.02, abs=1e-4)
        assert np.all(np.diff(ts) > 0.0)
        assert "cameras/third_person_c2w" in tel
        assert tel["cameras/third_person_c2w"].shape == (len(ts), 4, 4)
        assert np.all(np.isfinite(tel["cameras/third_person_c2w"]))
        assert np.count_nonzero(tel["sensors/lidar_front"][..., 3] > 0.0) > 100

        qa = verify_episode_physics(ep_id, tel)
        assert qa.overall_passed, f"{ep_id} failed L4a physics verification: {qa.physics_violations}"
