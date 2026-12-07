"""Regression checks for the observed Keble v5 render and rollout failures."""

from __future__ import annotations

import json
import math
from contextlib import contextmanager
from pathlib import Path

import h5py
import numpy as np
import pytest

from wf.integrations.deeprobotics_s10.closed_loop import SpinPhase, SpinReverseController
from wf.integrations.deeprobotics_s10.contact_audit import CONTACT_CLASSES, ContactAudit
from wf.integrations.gs2d.coverage import _measure_views, _training_photo_visibility
from wf.integrations.gs2d.replay import (
    ONBOARD_CAMERAS,
    _audit_recorded_front_depth,
    _compare_background,
    physics_scene_for_replay,
    render_sync_photo_demos,
    validate_scene_alignment,
)
from wf.native.oxford_spires_ingest import CameraModel, FrameRecord
from wf.native.physics_rules import verify_episode_physics


def test_replay_uses_rollout_collision_asset_and_checks_metric_alignment(tmp_path: Path) -> None:
    physics, visual, rollout = (tmp_path / name for name in ("physics", "visual", "rollout"))
    for scene in (physics, visual):
        scene.mkdir()
        (scene / "scene_graph.json").write_text('{"scene_id": "keble"}', encoding="utf-8")
        (scene / "alignment.json").write_text(
            json.dumps({"T_local_world": np.eye(4).tolist()}), encoding="utf-8",
        )
    rollout.mkdir()
    source = {"inputs": {"scene_asset": str(visual), "rollout_episode": str(rollout)}}
    assert physics_scene_for_replay(source) == visual
    with pytest.raises(ValueError, match="provenance"):
        physics_scene_for_replay(source, require_provenance=True)

    (rollout / "artifact.json").write_text(
        '{"summary":{"physics_scene_asset_id":"physics"}}', encoding="utf-8",
    )
    assert physics_scene_for_replay(source) == physics
    validate_scene_alignment(physics, visual)

    incorrect = np.eye(4)
    incorrect[0, 3] = 2.0
    (visual / "alignment.json").write_text(
        json.dumps({"T_local_world": incorrect.tolist()}), encoding="utf-8",
    )
    with pytest.raises(ValueError, match="different metric alignment"):
        validate_scene_alignment(physics, visual)


def test_spin_waits_for_a_full_measured_turn_and_stable_heading() -> None:
    heading = math.radians(175)
    controller = SpinReverseController(heading, 15)
    yaw = heading
    prior_rate = 0.0
    had_reverse = False
    for i in range(1301):
        yaw += prior_rate * 0.02
        wrapped = (yaw + math.pi) % math.tau - math.pi
        vx, _, wz = controller.step(i * 0.02, wrapped, 0.6)
        prior_rate = 0.72 * float(wz)
        if vx < 0 and not had_reverse:
            assert abs(math.degrees(yaw - heading) - 360) <= 5
            assert controller.turn_yaw_rad >= math.radians(355)
            had_reverse = True
    assert had_reverse and controller.phase is SpinPhase.DONE

    stalled = SpinReverseController(0.0, 10.0)
    commands = [stalled.step(t * 0.02, 0.0, 0.6) for t in range(1200)]
    assert all(cmd[0] >= 0 for cmd in commands)
    assert stalled.phase is SpinPhase.TIMEOUT
    telemetry = {
        "timestamps": np.arange(2, dtype=float),
        "robot/base_pose": np.tile([0, 0, 0.4, 1, 0, 0, 0], (2, 1)),
    }
    report = verify_episode_physics("timeout", telemetry, motion_completed=False)
    assert not report.physics_passed
    assert report.physics_violations[-1]["rule"] == "command_profile_incomplete"


def test_soft_repair_only_changes_color_inside_supported_ground() -> None:
    shape = (9, 9)
    rgb = np.full((*shape, 3), 35, np.uint8)
    photo = np.full_like(rgb, 155)
    depth = np.full(shape, 0.66)
    alpha = np.full(shape, 0.55)
    ref = np.full(shape, 0.565)
    near = np.ones(shape, bool)
    near[:, 1] = False
    covered = np.ones(shape, bool)
    covered[4, 7] = False
    depth[4, 5] = 0.41
    median = depth + 0.10
    repaired, out_depth, out_alpha, metrics, replaced = _compare_background(
        {"depth": ref, "rgb": rgb}, near, rgb, depth, alpha, 0.10, (photo, covered),
        median_depth=median, soft_detail=True,
    )
    assert metrics["photo_ground_soft_detail_pixels"] > 0
    assert (repaired[4, 4] > rgb[4, 4]).all()
    assert np.array_equal(repaired[4, 5], rgb[4, 5])
    assert np.array_equal(repaired[4, 2], rgb[4, 2])
    assert np.array_equal(repaired[4, 6], rgb[4, 6])
    assert not replaced.any()
    assert np.array_equal(out_depth, depth)
    assert np.array_equal(out_alpha, alpha)


def _episode(tmp: Path, frames: int) -> Path:
    episode = tmp / "ep_00000"
    episode.mkdir()
    k = {"width": 40, "height": 30, "fx": 24, "fy": 24, "cx": 20, "cy": 15}
    (episode / "meta.json").write_text(json.dumps({
        "fps": 10,
        "extra": {"camera_intrinsics": {cam: k for cam in ONBOARD_CAMERAS}},
    }), encoding="utf-8")
    poses = np.repeat(np.eye(4, dtype=np.float32)[None], frames, axis=0)
    with h5py.File(episode / "telemetry.h5", "w") as h:
        h["timestamps"] = np.arange(frames) * 0.1
        for cam in ONBOARD_CAMERAS:
            h[f"cameras/{cam}_c2w"] = poses
        dep = np.full((frames, 3, 4), 1, np.float32)
        if frames >= 4:
            dep[2] = 4.3
        h["sensors/depth_front"] = dep
    return episode


def test_depth_audit_exports_neighbors_of_unselected_bad_frame(tmp_path: Path) -> None:
    episode = _episode(tmp_path, 5)
    for frame in range(5):
        np.savez(
            tmp_path / f"ep_00000_cam_front_{frame}.npz",
            depth=np.ones((3, 4)), ground=np.ones((3, 4), bool), rgb=np.zeros((3, 4, 3), np.uint8),
        )
    out = tmp_path / "audit"
    _audit_recorded_front_depth(
        [{"path": str(episode), "frames": list(range(5)), "keyframes": [0]}],
        tmp_path, out, 8, 0.02,
    )
    result = json.loads((out / "summary.json").read_text())["episodes"][0]
    assert result["abnormal_frames"] == [2]
    assert result["evidence_frames"] == [0, 1, 2, 3]
    with np.load(out / "ep_00000/cam_front_00002.npz") as evidence:
        assert np.allclose(evidence["recorded_depth_m"] - evidence["replay_tls_depth_m"], 3.3)
        assert evidence["valid_comparison"].all()


def test_coverage_counts_new_far_rays_and_respects_photo_holdout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _episode(tmp_path, 1)
    x, y = np.meshgrid(np.arange(-19, 20, 0.15), np.arange(-14, 15, 0.15))
    wide = np.column_stack((x.ravel(), y.ravel(), np.full(x.size, 24))).astype(np.float32)
    old = wide[:0]
    rows, samples = _measure_views(tmp_path, old, wide, [0], {"full": [0, 0, 1, 1]}, 35)
    assert len(rows) == 4
    assert all(r["old_tls_rays"] == 0 and r["wide_tls_rays_beyond_15m"] > 0 for r in rows)
    raw = tmp_path / "raw"
    (raw / "colmap").mkdir(parents=True)
    (raw / "colmap/view_split.json").write_text('{"holdout": ["held"]}', encoding="utf-8")
    cam = CameraModel(camera_id=1, model="PINHOLE", width=80, height=60, params=[48, 48, 40, 30])
    fixtures = [
        FrameRecord(1, 1, "held.png", np.eye(4), "train"),
        FrameRecord(2, 1, "used.png", np.eye(4), "train"),
    ]
    monkeypatch.setattr("wf.integrations.gs2d.coverage._load_colmap_text", lambda _: ({1: cam}, fixtures))
    counts, angles, training = _training_photo_visibility(raw, wide, samples, 35)
    assert training == 1
    assert counts.max() == 1 and (counts > 0).any()
    assert (angles == 0).all()


def test_contact_diagnostics_distinguish_wheel_floor_and_body_wall() -> None:
    mujoco = pytest.importorskip("mujoco")
    model = mujoco.MjModel.from_xml_string("""
      <mujoco><asset><hfield name="tls" nrow="2" ncol="2" size="2 2 .1 .1"/></asset><worldbody>
        <geom name="external_terrain_ground" type="hfield" hfield="tls"/>
        <geom name="wall" type="box" pos=".46 0 .55" size=".2 .3 .3"/>
        <body name="base" pos="0 0 .55">
          <freejoint/>
          <geom name="chassis" type="box" size=".3 .22 .12"/>
          <body name="wheel" pos="0 0 -.42">
            <geom name="tire" type="sphere" size=".16"/>
          </body>
        </body>
      </worldbody></mujoco>
    """)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    audit = ContactAudit(model, model.body("base").id, {model.body("wheel").id: 0})
    audit.observe(data)
    audit.record(data, 0)
    result = audit.telemetry()
    counts = result["robot/contact_counts"][0]
    assert counts[0] > 0 and counts[3] > 0
    assert any(event[0] == CONTACT_CLASSES[3] for event in audit.events[0]["pairs"])
    assert result["robot/base_ground_clearance_valid"][0]


def test_project_tls_depth_rejects_wall_see_through_leaks_and_preserves_open_far_wall() -> None:
    from wf.integrations.gs2d.tls_depth import project_tls_depth

    w, h = 40, 24
    fov = math.pi / 2
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    fx = w / (2 * math.tan(fov / 2))
    fy = h / (2 * math.tan(fov / 2))
    rays = np.stack([(u + 0.5 - w / 2) / fx, (v + 0.5 - h / 2) / fy, np.ones_like(u)], axis=-1)

    # Foreground 3 m wall on left half (u in 2..20) with a 3-px vertical slit at u in 10..12
    # where a 25 m interior back wall bleeds through; open far 25 m courtyard wall on right (u in 21..37).
    fg_mask = (v >= 2) & (v <= 21) & (u >= 2) & (u <= 20) & ~((u >= 10) & (u <= 12))
    bg_mask = (v >= 2) & (v <= 21) & (u >= 10) & (u <= 37)
    pts = np.concatenate([
        (rays[fg_mask] * 3.0).reshape(-1, 3),
        (rays[bg_mask] * 25.0).reshape(-1, 3),
    ]).astype(np.float32)

    audit = project_tls_depth(pts, np.eye(4), w, h, fov, fov, max_depth_m=40.0)
    assert np.all(audit[10, 10:13] == 25)
    depth = project_tls_depth(pts, np.eye(4), w, h, fov, fov, max_depth_m=40.0, filter_occluded=True)
    assert np.isfinite(depth[10, 6]) and depth[10, 6] == pytest.approx(3.0)
    # Interior 25 m wall bleeding through the 3-px crack inside the 3 m wall must be rejected.
    assert np.isnan(depth[10, 10:13]).all()
    # True one-sided silhouette and open far 25 m courtyard wall must be preserved.
    assert depth[10, 21] == pytest.approx(25.0)
    assert depth[10, 30] == pytest.approx(25.0)


def test_tls_depth_loss_bounds_far_outliers_if_torch_installed() -> None:
    torch = pytest.importorskip("torch")
    from wf.integrations.gs2d.tls_depth import split_depth_loss, tls_depth_loss

    pixels = torch.tensor([0])
    near_loss = tls_depth_loss(
        {"surf_depth": torch.tensor([1.0]), "rend_alpha": torch.tensor([1.0])},
        pixels,
        torch.tensor([1.5]),
    )
    far_outlier = tls_depth_loss(
        {"surf_depth": torch.tensor([3.0]), "rend_alpha": torch.tensor([1.0])},
        pixels,
        torch.tensor([30.0]), relative=True,
    )
    assert float(near_loss) == pytest.approx(0.65, abs=1e-4)
    assert float(far_outlier) < 3.0  # bounded relative loss instead of ~40 m linear blow-up

    for relative in (False, True):
        depth = torch.tensor([1.0, 3.0, 29.95], requires_grad=True)
        render = {"surf_depth": depth, "rend_alpha": torch.ones_like(depth)}
        samples = {
            "near": (pixels, torch.tensor([1.5])),
            "far": (torch.tensor([1, 2]), torch.tensor([30.0, 30.0])),
        }
        loss = split_depth_loss(render, samples, 1 / 3, relative)
        loss.backward()
        assert depth.grad[0].item() == pytest.approx(-1.5)
        if not relative:
            assert depth.grad[2].item() == pytest.approx(-0.5 / 6, abs=1e-5)


def test_wide_points_do_not_change_near_targets_and_audit_ranges() -> None:
    from wf.integrations.gs2d.tls_depth import summarize_depth_ranges, supervision_depth_maps

    w, h = 32, 24
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    fov = math.pi / 2
    rays = np.stack(((u + 0.5 - w / 2) / (w / 2), (v + 0.5 - h / 2) / (h / 2), np.ones_like(u)), -1)
    baseline = (rays[:, :10] * 5).reshape(-1, 3).astype(np.float32)
    wide = np.concatenate((baseline, (rays * 25).reshape(-1, 3), (rays[:, :10] * 3).reshape(-1, 3))).astype(np.float32)
    view = (np.eye(4), w, h, fov, fov)
    original, _ = supervision_depth_maps(baseline, baseline, *view, max_depth_m=15)
    for enabled in (True, False):
        near, far = supervision_depth_maps(
            baseline, wide, *view, max_depth_m=40, filter_far_occlusion=enabled,
        )
        np.testing.assert_array_equal(near, original)
        assert np.isnan(far[8, 5])
        assert far[8, 25] == 25
        counts = summarize_depth_ranges(far, far - 0.5, np.ones_like(far))
        assert counts["15-25m"]["tls_rays"] == 0
        assert counts["25-40m"]["early_2dgs_rays_gt_0p10m"] == np.isfinite(far).sum()


def test_sync_export_repairs_both_cameras_before_robot_compositing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import wf.integrations.gs2d.replay as replay

    imageio = pytest.importorskip("imageio.v2")
    episode = _episode(tmp_path, 1)
    (episode / "videos").mkdir()
    (episode / "videos/third_person_fg.mp4").touch()
    meta = json.loads((episode / "meta.json").read_text())
    meta["extra"]["camera_intrinsics"]["third_person"] = meta["extra"]["camera_intrinsics"]["cam_front"]
    (episode / "meta.json").write_text(json.dumps(meta))
    shape = (30, 40)
    ground_depth = np.full(shape, 0.633, np.float32)
    fg_depth = np.full(shape, 50, np.float32)
    fg_depth[14, 22] = 1.4  # visible before filling the hole, behind ground afterwards
    fg_depth[15, 23] = 0.47  # true visible robot pixel
    with h5py.File(episode / "telemetry.h5", "a") as h:
        h["cameras/third_person_c2w"] = np.eye(4)[None]
        h["sensors/fg_depth_third_person"] = fg_depth[None]
        del h["sensors/depth_front"]
        h["sensors/depth_front"] = ground_depth[None]

    scene = tmp_path / "scene"
    scene.mkdir()
    extra = {"terrain_spec_relpath": "terrain.json", "gs2d_model_relpath": "splat", "gs2d_iteration": 30000}
    (scene / "scene_graph.json").write_text(json.dumps({"extra": extra}))
    (scene / "terrain.json").write_text("{}")

    rgb = np.full((*shape, 3), 20, np.uint8)
    photo_rgb = np.full_like(rgb, 120)
    original_depth = np.full(shape, 0.684, np.float32)
    alpha = np.ones(shape, np.float32)
    original_depth[14, 22], alpha[14, 22] = 14.25, 0.129
    original_depth[13, 21] = 0.49  # distinct early opaque overlap
    covered = np.ones(shape, bool)
    covered[7, 8] = False
    ref_mask = np.ones(shape, bool)
    ref_mask[:, :4] = False
    for camera in replay.CAMERAS:
        np.savez(
            tmp_path / f"ep_00000_{camera}_0.npz", rgb=rgb, depth=ground_depth, ground=ref_mask,
        )

    class Foreground:
        def get_data(self, frame: int) -> np.ndarray:
            return np.full_like(rgb, 240)

        def close(self) -> None:
            pass

    output_frames = []

    @contextmanager
    def writer(path: str, **kwargs):
        class Writer:
            def append_data(self, frame):
                output_frames.append(frame.copy())
        yield Writer()
        Path(path).write_bytes(b"complete video")

    def prepare_reference(source, directory, times, video):
        assert video
        for file in tmp_path.glob("ep_00000_*.npz"):
            (directory / file.name).write_bytes(file.read_bytes())
        return [{"path": str(episode), "keyframes": [], "frames": [0]}]

    monkeypatch.setattr(imageio, "get_reader", lambda _: Foreground())
    monkeypatch.setattr(imageio, "get_writer", writer)
    monkeypatch.setattr(replay, "load_ground_height", lambda *_: lambda *_: 0.0)
    monkeypatch.setattr(replay, "_prepare_reference", prepare_reference)
    monkeypatch.setattr(replay, "_prepare_ground_texture", lambda *_: {"path": "atlas", "stats": {"covered": 1}})
    monkeypatch.setattr(replay.GroundTexture, "load", lambda *_: type("Atlas", (), {
        "project": lambda *_: (photo_rgb, covered),
    })())
    monkeypatch.setattr(replay, "_render_gs2d_views", lambda *_: ([rgb], [original_depth], [alpha]))
    demo = {
        "run_id": "test",
        "inputs": {"scene_asset": str(scene), "rollout_episode": str(tmp_path)},
        "params": {"ground_texture": True},
    }
    manifest = render_sync_photo_demos(demo, tmp_path / "demos")
    assert Path(manifest["videos"][0]).name == "ep_00000_gs2d_sync_demo.mp4"
    assert Path(manifest["videos"][0]).read_bytes() == b"complete video"
    third, front = np.split(output_frames[0], 2, axis=1)
    for rendered in (third, front):
        assert (rendered[14, 22] == 120).all()
        assert (rendered[16, 24] == 120).all()
        assert (rendered[13, 21] == 20).all()
        assert (rendered[7, 8] == 20).all()
        assert (rendered[20, 2] == 20).all()
    assert (third[15, 23] == 240).all()
    assert (front[15, 23] == 120).all()


def test_onboard_depth_training_leaves_out_the_turn_audit_poses(tmp_path: Path) -> None:
    from wf.integrations.gs2d.replay import ONBOARD_HOLDOUT_TIMES_S
    from wf.integrations.gs2d.tls_ab import _onboard_views

    episode = _episode(tmp_path, 260)
    meta = json.loads((episode / "meta.json").read_text())
    meta["scene_id"] = "keble"
    (episode / "meta.json").write_text(json.dumps(meta))
    views = _onboard_views(tmp_path, "keble")
    assert {v["camera"] for v in views} == set(ONBOARD_CAMERAS)
    held_out = [round(t * meta["fps"]) for t in ONBOARD_HOLDOUT_TIMES_S]
    assert all(abs(view["frame"] - held) > 2 for held in held_out for view in views)
    assert any(80 < view["frame"] < 150 for view in views)
