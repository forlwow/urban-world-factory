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

    raw_grid, _raw_meta = rasterize_ground_heightfield(
        cloud, ground_percentile=0.0, median_size=1, smooth_passes=0
    )
    sm_grid, sm_meta = rasterize_ground_heightfield(
        cloud, ground_percentile=15.0, median_size=3, smooth_passes=1, edge_preserve_m=0.04
    )
    assert raw_grid.shape == sm_grid.shape

    y_coords = np.linspace(sm_meta["gy_min"], sm_meta["gy_max"], sm_meta["nrow"])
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
    assert spec["spawn_ground_observed"] is True
    assert spec["spawn_xyz"][0] == pytest.approx(0.0, abs=1e-4)
    assert spec["spawn_xyz"][1] == pytest.approx(0.0, abs=1e-4)
    assert spec["spawn_xyz"][2] == pytest.approx(DEFAULT_SPAWN_HEIGHT_OFFSET_M, abs=0.02)
    assert json.loads(spec_path.read_text(encoding="utf-8"))["hfield_file"] == spec["hfield_file"]


def test_terrain_hfield_handles_non_finite_points_without_broadcast_error(tmp_path: Path) -> None:
    """Regression test: NaN/Inf points must be cleaned once before rasterization & obstacle extraction."""
    pts = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
            [np.nan, 0.5, 0.0],
            [0.5, np.inf, 0.2],
            [0.8, 0.8, 0.6],
            [0.82, 0.81, 0.7],
            [0.81, 0.82, 0.8],
        ],
        dtype=np.float64,
    )
    spec = build_hfield_and_boxes_from_cloud(pts, tmp_path / "nan_scene")
    assert spec["spawn_ground_observed"] is True
    assert spec["num_obstacle_boxes"] >= 1


def test_terrain_hfield_offset_cloud_and_explicit_spawn_validation(tmp_path: Path) -> None:
    """Regression test: off-origin clouds must not hardcode (0, 0); explicit spawns are validated."""
    xs, ys = np.meshgrid(np.linspace(10.0, 10.4, 15), np.linspace(20.0, 20.4, 15))
    z_ground = 1.25
    pts = np.stack([xs.ravel(), ys.ravel(), np.full(xs.size, z_ground)], axis=-1)

    # 1. Auto-spawn must land INSIDE [10.0, 10.4] x [20.0, 20.4] on observed ground (NOT at 0, 0)
    spec_auto = build_hfield_and_boxes_from_cloud(pts, tmp_path / "offset_auto")
    sx, sy, sz = spec_auto["spawn_xyz"]
    assert 10.0 <= sx <= 10.4
    assert 20.0 <= sy <= 20.4
    assert sz == pytest.approx(z_ground + DEFAULT_SPAWN_HEIGHT_OFFSET_M, abs=0.02)
    assert spec_auto["spawn_ground_observed"] is True

    # 2. Explicit valid spawn inside observed area is preserved verbatim
    spec_explicit = build_hfield_and_boxes_from_cloud(
        pts, tmp_path / "offset_explicit", spawn_xy=(10.2, 20.2), spawn_yaw_rad=0.75
    )
    assert spec_explicit["spawn_xyz"][:2] == pytest.approx([10.2, 20.2], abs=1e-4)
    assert spec_explicit["spawn_yaw_rad"] == pytest.approx(0.75, abs=1e-6)

    # 3. Explicit spawn outside point-cloud bounds raises ValueError
    with pytest.raises(ValueError, match="outside terrain point-cloud bounds"):
        build_hfield_and_boxes_from_cloud(pts, tmp_path / "offset_oob", spawn_xy=(0.0, 0.0))

    # 4. Explicit spawn inside an unobserved void raises ValueError when require_observed_ground=True
    xs_ring, ys_ring = np.meshgrid(np.linspace(-2.0, 2.0, 60), np.linspace(-2.0, 2.0, 60))
    r2 = xs_ring**2 + ys_ring**2
    ring_mask = r2 >= 0.8**2  # 0.8 m radius hole centered at (0, 0)
    ring_pts = np.stack([xs_ring[ring_mask], ys_ring[ring_mask], np.zeros(int(np.sum(ring_mask)))], axis=-1)
    with pytest.raises(ValueError, match="no observed ground cells"):
        build_hfield_and_boxes_from_cloud(
            ring_pts, tmp_path / "hole_fail", spawn_xy=(0.0, 0.0), spawn_obs_radius_m=0.15
        )


def test_shared_mjcf_terrain_accepts_default_and_explicit_friction(tmp_path: Path) -> None:
    import xml.etree.ElementTree as ET

    from wf.integrations.deeprobotics_s10.mujoco_terrain import inject_external_hfield_and_boxes

    build_hfield_and_boxes_from_cloud(_make_cobblestone_curb_cloud(), tmp_path)

    for kwargs, expected in (({}, "1.000 0.01 0.01"),
                             ({"friction_str": "1.5 0.01 0.01"}, "1.5 0.01 0.01")):
        root = ET.fromstring("<mujoco><worldbody/></mujoco>")
        spawn_xyz, _ = inject_external_hfield_and_boxes(root, tmp_path, {}, **kwargs)
        ground = root.find("./worldbody/geom[@name='external_terrain_ground']")
        assert ground is not None and ground.get("friction") == expected
        assert len(spawn_xyz) == 3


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
        z = 0.425 + 0.010 * math.sin(2.0 * math.pi * 5.0 * k * dt)
        pos = smoother.update((x, y, z), dt_s=dt)
        assert pos[0] == pytest.approx(x - 2.0, abs=1e-9)
        assert pos[1] == pytest.approx(y - 1.5, abs=1e-9)
        raw_z.append(z)
        cam_z.append(float(pos[2]))
    assert float(np.std(cam_z)) < 0.35 * float(np.std(raw_z))

    rigid = ThirdPersonCameraSmoother(offset_xyz=(-2.0, -1.5, 1.15), z_tau_s=0.0)
    p = rigid.update((1.0, 2.0, 0.6), dt_s=0.05)
    np.testing.assert_allclose(p, [-1.0, 0.5, 1.75])


def test_compute_heading_hold_wz_deadband_and_saturation() -> None:
    assert compute_heading_hold_wz(0.0, math.radians(1.5), kp=1.5, deadband_deg=2.0) == 0.0
    assert compute_heading_hold_wz(0.0, math.radians(-1.9), kp=1.5, deadband_deg=2.0) == 0.0
    wz_pos = compute_heading_hold_wz(0.0, math.radians(-5.0), kp=1.5, deadband_deg=2.0)
    assert wz_pos == pytest.approx(1.5 * math.radians(3.0), rel=1e-6)
    wz_wrap = compute_heading_hold_wz(math.pi - 0.02, -math.pi + 0.10, kp=1.0, deadband_deg=0.0)
    assert wz_wrap < 0.0
    assert compute_heading_hold_wz(0.0, -1.5, kp=5.0, deadband_deg=0.0, max_wz=0.8) == pytest.approx(0.8)


def test_s10_rollout_plan_physics_defaults_and_validation() -> None:
    plan = S10RolloutPlan.from_params({})
    assert plan.mujoco_dt_sec == pytest.approx(MUJOCO_SIM_DT_SEC)
    assert plan.mujoco_decimation == MUJOCO_POLICY_DECIMATION
    assert plan.wheel_armature == pytest.approx(S10_WHEEL_ARMATURE)
    assert plan.settle_duration_s == pytest.approx(0.4)
    assert plan.heading_hold_deadband_deg == pytest.approx(2.0)
    assert plan.closed_loop_spin is False
    assert plan.contact_diagnostics is False
    assert plan.export_fg_depth is False
    assert plan.terrain_friction is None
    assert S10_NOMINAL_SPAWN_Z_M == pytest.approx(0.425)

    for pname in ("courtyard_arc_turn", "courtyard_cruise_turn_stop", "courtyard_forward_spin360_reverse"):
        assert pname in DEFAULT_COMMAND_PROFILES
    arc_cmd = sample_command_at_time("courtyard_arc_turn", 1.0)
    assert arc_cmd[0] > 0.0 and arc_cmd[2] > 0.5

    for bad_params in (
        {"mujoco_dt_sec": 0.0},
        {"mujoco_dt_sec": -0.001},
        {"mujoco_dt_sec": 0.003},
        {"mujoco_dt_sec": 0.05},
        {"wheel_armature": -1e-4},
        {"settle_duration_s": -0.1},
        {"spin_timeout_s": 0.0},
        {"spin_timeout_s": -5.0},
        {"terrain_friction": 0.0},
        {"terrain_friction": -1.0},
    ):
        with pytest.raises(ValueError):
            S10RolloutPlan.from_params(bad_params)


def test_spin_reverse_controller_full_turn_alignment_and_timeout() -> None:
    from wf.integrations.deeprobotics_s10.closed_loop import SpinPhase, SpinReverseController

    heading = math.radians(175.0)
    ctrl = SpinReverseController(heading, 15.0)
    yaw = heading
    prior_rate = 0.0
    had_reverse = False
    for i in range(1301):
        yaw += prior_rate * 0.02
        wrapped = (yaw + math.pi) % math.tau - math.pi
        vx, _, wz = ctrl.step(i * 0.02, wrapped, 0.6)
        prior_rate = 0.72 * float(wz)
        if vx < 0 and not had_reverse:
            assert abs(math.degrees(yaw - heading) - 360.0) <= 5.0
            assert ctrl.turn_yaw_rad >= math.radians(355.0)
            had_reverse = True
    assert had_reverse and ctrl.phase is SpinPhase.DONE

    stalled = SpinReverseController(0.0, 10.0)
    cmds = [stalled.step(i * 0.02, 0.0, 0.6) for i in range(1200)]
    assert all(float(c[0]) >= 0.0 for c in cmds)
    assert stalled.phase is SpinPhase.TIMEOUT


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

    dt_sec = kwargs.pop("dt_sec", MUJOCO_SIM_DT_SEC)
    wheel_armature = kwargs.pop("wheel_armature", S10_WHEEL_ARMATURE)
    return bench_s10_physics.run_scenario(
        robot_cfg=env["robot_cfg"],
        sess=env["sess"],
        in_name=env["in_name"],
        out_name=env["out_name"],
        dt_sec=dt_sec,
        wheel_armature=wheel_armature,
        **kwargs,
    )


@_SKIP_LIVE
def test_live_mujoco_dt_and_armature_controlled_ablation(live_s10_env: dict[str, Any]) -> None:
    """Controlled A/B with identical friction, spawn, and command: dt=1ms eliminates PD chatter."""
    common = dict(
        scene_graph={"terrain_preset": "mujoco_flat", "extra": {}},
        scene_dir=None,
        cmd_fn=lambda _t: [1.0, 0.0, 0.0],
        duration_s=3.5,
        terrain_friction=1.0,
        heading_hold_kp=1.5,
        settle_s=0.4,
    )
    r_old = _run_live_scenario(live_s10_env, name="dt5_arm0", dt_sec=0.005, wheel_armature=0.0, **common)
    r_dt1_arm0 = _run_live_scenario(live_s10_env, name="dt1_arm0", dt_sec=0.001, wheel_armature=0.0, **common)
    r_dt1_arm = _run_live_scenario(
        live_s10_env, name="dt1_arm5e4", dt_sec=0.001, wheel_armature=S10_WHEEL_ARMATURE, **common
    )

    assert r_old["wheel_sign_flips"] > 50
    assert r_dt1_arm0["wheel_sat_substeps"] == 0
    assert r_dt1_arm0["wheel_sign_flips"] == 0
    assert r_dt1_arm["wheel_sat_substeps"] == 0
    assert r_dt1_arm["wheel_sign_flips"] == 0
    assert r_dt1_arm["z_std_mm"] < 0.25 * r_old["z_std_mm"]
    assert r_dt1_arm["z_std_mm"] < 2.0
    assert r_dt1_arm["max_abs_dz_mm"] < 3.0
    assert r_dt1_arm["max_tilt_deg"] < 10.0
    assert r_dt1_arm["x_disp_m"] > 2.5


@_SKIP_LIVE
def test_live_mujoco_track_friction_override_applied_to_model(
    live_s10_env: dict[str, Any], tmp_path: Path
) -> None:
    """Regression test: mujoco_track must actually apply terrain_friction to static geoms."""
    from wf.integrations.deeprobotics_s10.worker import _load_mujoco_s10_model

    xml_src: Path = live_s10_env["xml"]
    track_dir = tmp_path / "track_mjcf"
    track_dir.mkdir()
    (track_dir / "S10.xml").symlink_to(xml_src)
    (track_dir / "meshes").symlink_to(xml_src.parent / "meshes")
    (track_dir / "S10_track.xml").write_text("<mujoco/>", encoding="utf-8")
    (track_dir / "track_overlay.xml").write_text(
        "<mujoco><worldbody>"
        '<geom name="track_curb" type="box" pos="4 0 0.05" size="0.5 1.0 0.05" friction="0.85 0.01 0.01" group="0"/>'
        "</worldbody></mujoco>",
        encoding="utf-8",
    )

    sg = {
        "terrain_preset": "mujoco_track",
        "extra": {"mjcf_relpath": str(track_dir / "S10_track.xml")},
    }
    model_def, _, _, _, mu_def = _load_mujoco_s10_model(
        sg, live_s10_env["robot_cfg"], (160, 120), terrain_friction=None
    )
    import mujoco

    curb_id = int(mujoco.mj_name2id(model_def, mujoco.mjtObj.mjOBJ_GEOM, "track_curb"))
    assert float(model_def.geom_friction[curb_id, 0]) == pytest.approx(0.85, abs=1e-3)
    assert mu_def == pytest.approx(1.0, abs=1e-3)  # S10.xml floor is first static geom (mu=1.0)

    model_ovr, _, _, _, mu_ovr = _load_mujoco_s10_model(
        sg, live_s10_env["robot_cfg"], (160, 120), terrain_friction=1.35
    )
    curb_id2 = int(mujoco.mj_name2id(model_ovr, mujoco.mjtObj.mjOBJ_GEOM, "track_curb"))
    floor_id2 = int(mujoco.mj_name2id(model_ovr, mujoco.mjtObj.mjOBJ_GEOM, "floor"))
    assert mu_ovr == pytest.approx(1.35, abs=1e-3)
    assert float(model_ovr.geom_friction[curb_id2, 0]) == pytest.approx(1.35, abs=1e-3)
    assert float(model_ovr.geom_friction[floor_id2, 0]) == pytest.approx(1.35, abs=1e-3)
    assert int(model_ovr.geom_priority[curb_id2]) == 1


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
def test_live_mujoco_worker_end_to_end_pr3_contract_cameras_and_closed_loop(
    live_s10_env: dict[str, Any], tmp_path: Path
) -> None:
    """End-to-end worker test covering PR #3 5-cam OpenCV poses, FG RGB/depth, ContactAudit & closed-loop spin."""
    from wf.integrations.deeprobotics_s10.worker import _run_mujoco_rollout

    data_root = DataRootManager(tmp_path / "wm_data")
    data_root.init_layout()
    run_dir = data_root.run_dir("test_pr3_contract")

    scene_dir = data_root.artifact_path(
        kind=ArtifactKind.SCENE_ASSET,
        name="synthetic_courtyard",
        op_name="test.external_scene",
        short_hash="hf002",
    )
    # Use PR #3 layout: physics/terrain_spec.json
    cloud = _make_cobblestone_curb_cloud(seed=99)
    build_hfield_and_boxes_from_cloud(cloud, scene_dir / "physics")

    sg = SceneGraphContract(
        scene_id="synthetic_courtyard",
        terrain_preset="external_scene",
        extra={"terrain_spec_relpath": "physics/terrain_spec.json"},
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
            config_hash="hf002",
            git_commit="test",
            summary={"scene_id": "synthetic_courtyard", "terrain_preset": "external_scene"},
        ),
    )
    scene_rec.write_meta()

    resp_path = tmp_path / "worker_response.json"
    req = {
        "op_name": "deeprobotics_s10.mujoco_rollout",
        "data_root": str(data_root.root),
        "run_dir": str(run_dir),
        "robot_config": str(REPO_ROOT / "configs/robots/lynx_s10.yaml"),
        "inputs": {ArtifactKind.SCENE_ASSET.value: str(scene_dir)},
        "response_path": str(resp_path),
        "config_hash": "phys02",
        "git_commit": "test",
        "params": {
            "num_episodes": 1,
            "episode_duration_s": 26.0,
            "fps": 5.0,
            "render_wh": [160, 120],
            "enable_cameras": True,
            "enable_lidars": True,
            "lidar_channels": 8,
            "lidar_horizontal_rays": 30,
            "policy_path": str(live_s10_env["policy"]),
            "heading_hold_kp": 1.5,
            "closed_loop_spin": True,
            "spin_timeout_s": 15.0,
            "contact_diagnostics": True,
            "export_fg_depth": True,
            "command_profiles": ["courtyard_forward_spin360_reverse"],
        },
    }
    _run_mujoco_rollout(req)

    assert resp_path.is_file()
    out_dir = Path(json.loads(resp_path.read_text(encoding="utf-8"))["outputs"][ArtifactKind.ROLLOUT_EPISODE.value])
    ep_dir = out_dir / "ep_00000"
    meta = read_episode_meta(ep_dir)
    tel = read_episode_telemetry(ep_dir)

    # 1. PR #5 physics stability invariants
    rollout_rec = ArtifactRecord.from_dir(out_dir)
    assert rollout_rec.meta.summary["physics_scene_asset_id"] == scene_rec.artifact_id
    diag = meta.extra["physics_diagnostics"]
    assert diag["mujoco_dt_sec"] == pytest.approx(MUJOCO_SIM_DT_SEC)
    assert diag["mujoco_decimation"] == MUJOCO_POLICY_DECIMATION
    assert diag["wheel_armature"] == pytest.approx(S10_WHEEL_ARMATURE)
    assert diag["wheel_torque_sat_substeps"] == 0
    assert diag["wheel_torque_sign_flips"] == 0

    ts = tel["timestamps"]
    assert ts[0] == pytest.approx(0.02, abs=1e-4)
    assert np.all(np.diff(ts) > 0.0)

    # 2. PR #3 5-camera OpenCV poses & intrinsics contract (required by gs2d/replay.py)
    expected_cams = ("third_person", "cam_front", "cam_back", "cam_left", "cam_right")
    intr = meta.extra["camera_intrinsics"]
    for cname in expected_cams:
        assert cname in intr
        assert intr[cname]["width"] == 160.0 and intr[cname]["height"] == 120.0
        key = f"cameras/{cname}_c2w"
        assert key in tel
        assert tel[key].shape == (len(ts), 4, 4)
        assert np.all(np.isfinite(tel[key]))

    # Verify OpenGL -> OpenCV conversion on frame 0 cam_front (+Z forward along +X, +Y down along -Z)
    r_front0 = tel["cameras/cam_front_c2w"][0, :3, :3]
    assert float(r_front0[0, 2]) > 0.90  # OpenCV +Z optical axis points along robot +X forward
    assert float(r_front0[2, 1]) < -0.90  # OpenCV +Y image-down axis points along world -Z down

    # 3. PR #3 robot-only foreground depth & videos (when offscreen GL renderer is available)
    assert meta.extra["export_fg_depth"] is True
    if meta.extra["cameras_rendered"]:
        assert "sensors/fg_depth_third_person" in tel
        fg_d = tel["sensors/fg_depth_third_person"]
        assert fg_d.shape == (len(ts), 120, 160)
        assert np.any(fg_d < 49.0) and np.any(fg_d >= 49.5)  # robot pixels + far background
        for vid in ("cam_front.mp4", "third_person.mp4", "third_person_fg.mp4"):
            assert (ep_dir / "videos" / vid).is_file()

    # 4. PR #3 ContactAudit telemetry & diagnostics JSON
    assert "robot/contact_counts" in tel
    assert "robot/base_ground_clearance_m" in tel
    assert float(np.mean(tel["robot/base_ground_clearance_valid"])) > 0.95
    assert (run_dir / "report" / "diagnostics" / "ep_00000_contacts.json").is_file()

    # 5. PR #3 Closed-loop 360-deg spin -> align -> reverse completion
    assert meta.extra["spin_completed"] is True
    assert meta.extra["spin_final_phase"] == "done"
    assert abs(float(meta.extra["reverse_entry_heading_error_deg"])) <= 5.0
    assert (run_dir / "report" / "diagnostics" / "ep_00000_motion.json").is_file()
    assert "robot/spin_phase" in tel and "robot/spin_accumulated_deg" in tel

    # 6. L4a hard physics verification
    qa = verify_episode_physics("ep_00000", tel)
    assert qa.overall_passed, f"Failed L4a physics verification: {qa.physics_violations}"
