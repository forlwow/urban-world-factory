"""Verify the paired render geometry and the color-only atlas refinement."""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import pytest

from wf.core.artifacts import compute_short_hash
from wf.integrations.gs2d import ground_texture, replay, yaw_audit
from wf.integrations.gs2d.ground import GroundSurface
from wf.integrations.gs2d.ground_texture import GroundTexture, build_ground_texture
from wf.integrations.gs2d.replay import _compare_background
from wf.integrations.gs2d.rgb_supervision import rgb_edge_fraction, rgb_loss_region
from wf.integrations.gs2d.tls_ab import run_ab
from wf.native.oxford_spires_ingest import CameraModel, FrameRecord


def test_rgb_edge_mask_excludes_both_sides_from_photometric_inputs() -> None:
    target = np.zeros((3, 12, 100))
    render = target.copy()
    render[..., :10] = 1
    render[..., -10:] = 1
    rgb, reference = rgb_loss_region(render, target, rgb_edge_fraction("0.1"))
    assert rgb.shape == (3, 12, 80)
    np.testing.assert_array_equal(rgb, reference)
    assert render.sum() == 3 * 12 * 20
    full, full_ref = rgb_loss_region(render, target, rgb_edge_fraction(0))
    assert full is render and full_ref is target
    for invalid in (-0.1, 0.5, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="per side"):
            rgb_edge_fraction(invalid)


def test_rgb_edge_ab_records_setting_and_rejects_changed_resume(tmp_path: Path) -> None:
    candidate = tmp_path / "02_runs" / "side"
    candidate.mkdir(parents=True)
    raw = tmp_path / "capture"
    (raw / "colmap").mkdir(parents=True)
    (raw / "colmap/view_split.json").write_text('{"extra_images": ["extra"], "holdout": ["held"]}')
    ingest = {"id": "ingest", "op": "native.ingest.oxford_spires", "params": {}}
    recon = {"id": "recon", "op": "gs2d.reconstruct", "inputs_from": ["ingest"],
             "params": {"tls_depth_weight": 0.1, "collision_source": "tls_hfield"}}
    (candidate / "recipe_snapshot.yaml").write_text(json.dumps({
        "name": "side", "steps": [ingest, recon],
    }))
    (candidate / "manifest.json").write_text(json.dumps({"steps": {
        "ingest": {
            "op": ingest["op"], "status": "DONE", "outputs": {"raw_capture": str(raw)},
            "config_hash": compute_short_hash({"op": ingest["op"], "params": {}, "inputs": {}}),
        },
    }}))
    options = {"pcd": None, "margin_m": 15, "onboard_run": None, "prepare_only": True}
    out = run_ab(candidate, "masked", 0, **options, rgb_edge_mask_fraction=0.1)
    baseline = run_ab(candidate, "full_rgb", 0, **options, rgb_edge_mask_fraction=0)
    for report, fraction in ((out, 0.1), (baseline, 0)):
        recipe = json.loads((report / "visual_tls_recipe.json").read_text())
        assert recipe["steps"][1]["params"]["rgb_edge_mask_fraction"] == fraction
        inputs = json.loads((report / "inputs/visual_tls_experiment.json").read_text())
        assert inputs["rgb_edge_mask_fraction"] == fraction
    with pytest.raises(ValueError, match="new run ID"):
        run_ab(candidate, "masked", 0, **options, rgb_edge_mask_fraction=0.2)


def test_local_texture_uses_coarse_photo_mask_and_changes_only_color() -> None:
    texture = GroundTexture(np.full((11, 11, 3), 180, np.uint8),
                            np.ones((11, 11), dtype=bool), (0, 1, 0, 1))
    ref = np.full((1, 5), 0.5, np.float32)
    near = np.ones_like(ref, dtype=bool)
    pose = np.eye(4)
    pose[1, 3] = 0.5
    pose[0, 3] = -0.25
    k = {"fx": 2.0, "fy": 2.0, "cx": 0.5, "cy": 0.5}
    rgb = np.full((1, 5, 3), 30, np.uint8)
    base = (np.full_like(rgb, 80), np.array([[True, True, False, True, True]]))
    fine = texture.project(ref, near, pose, k, blend_over=base)
    assert fine[0][0, :, 0].tolist() == [80, 80, 80, 180, 180]
    np.testing.assert_array_equal(fine[1], base[1])
    assert (base[0] == 80).all()
    render = {"depth": ref, "rgb": rgb}
    raw = ref + 0.2
    alpha = np.ones_like(ref)
    coarse_repair = _compare_background(render, near, rgb, raw, alpha, 0.1, base)
    fine_repair = _compare_background(render, near, rgb, raw, alpha, 0.1, fine)
    for index in (1, 2, 4):
        np.testing.assert_array_equal(coarse_repair[index], fine_repair[index])
    assert not np.array_equal(coarse_repair[0], fine_repair[0])


def test_local_atlas_rejects_a_grid_that_would_silently_downsample(tmp_path: Path) -> None:
    surface = GroundSurface(np.zeros((2, 2)), (0, 30, 0, 30))
    with pytest.raises(ValueError, match="Local atlas needs"):
        build_ground_texture(tmp_path, surface, 0.01, bounds_xy=(0, 20, 0, 20))


def test_replay_bakes_one_centimeter_atlas_from_the_selected_track(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    image = pytest.importorskip("PIL.Image")
    scene = tmp_path / "scene"
    capture = tmp_path / "capture"
    episode = tmp_path / "episode"
    for directory in (scene, episode, capture / "colmap", capture / "tls", capture / "images"):
        directory.mkdir(parents=True)
    (scene / "scene_graph.json").write_text(json.dumps({"extra": {
        "collision_source": "tls_hfield", "raw_capture_dir": str(capture),
        "terrain_spec_relpath": "terrain.json",
    }}))
    (scene / "terrain.json").write_text("{}")
    surface = GroundSurface(np.zeros((2, 2)), (0, 2, 0, 2))
    monkeypatch.setattr(replay, "load_ground_surface", lambda *_: surface)
    (capture / "colmap/view_split.json").write_text('{"holdout": ["held"]}')
    camera = CameraModel(1, "PINHOLE", 80, 80, [48, 48, 40, 40])
    pose = np.diag([1., -1., -1., 1.])
    pose[:3, 3] = [1, 1, 2]
    frames = [FrameRecord(1, 1, "used.png", pose, "train"),
              FrameRecord(2, 1, "held.png", pose, "train")]
    monkeypatch.setattr(ground_texture, "_load_colmap_text", lambda _: ({1: camera}, frames))
    image.new("RGB", (80, 80), (123, 100, 80)).save(capture / "images/used.png")
    xs, ys = np.meshgrid(np.linspace(0, 2, 55), np.linspace(0, 2, 55))
    np.save(capture / "tls/cropped_local.npy", np.stack([xs, ys, np.zeros_like(xs)], -1).reshape(-1, 3))
    other = pose.copy()
    other[0, 3] = 0
    with h5py.File(episode / "telemetry.h5", "w") as h5:
        h5["cameras/cam_front_c2w"] = np.stack([other, pose])
    atlas = replay._prepare_ground_texture(
        scene, scene, tmp_path, episodes=[{"path": str(episode), "frames": [1]}],
        local_texel_m=0.01, local_padding_m=0.25,
    )
    stats = atlas["stats"]["local_atlas"]
    assert stats["bounds_xy_m"] == (0.75, 1.25, 0.75, 1.25)
    assert stats["training_photos"] == stats["photos_with_texture_samples"] == 1
    assert stats["texel_width_m"] == stats["texel_height_m"] == 0.01
    fine = GroundTexture.load(Path(atlas["local_path"]))
    assert fine.covered.all() and tuple(fine.rgb[25, 25]) == (123, 100, 80)


def test_yaw_report_renders_the_same_pose_and_fov_at_both_resolutions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("PIL")
    ep = tmp_path / "rollout/ep_00000"
    ep.mkdir(parents=True)
    (ep / "meta.json").write_text(json.dumps({
        "fps": 20, "extra": {"camera_intrinsics": {
            "cam_front": {"width": 640, "height": 480, "fx": 300, "fy": 310, "cx": 320, "cy": 240},
        }},
    }))
    pose = np.array([[0., 0., 1., 1.], [-1., 0., 0., 2.], [0., -1., 0., 3.], [0., 0., 0., 1.]])
    with h5py.File(ep / "telemetry.h5", "w") as h5:
        h5["cameras/cam_front_c2w"] = np.stack([pose, pose])
    (tmp_path / "scene_graph.json").write_text(json.dumps({
        "extra": {"gs2d_model_relpath": "model", "gs2d_iteration": 30000},
    }))
    np.save(tmp_path / "scan.npy", np.array([[2, 3, 3]], dtype=np.float32))
    calls = []

    def render(_, __, ___, poses, k):
        calls.append((k, np.stack(poses)))
        shape = (k["height"], k["width"])
        return (
            [np.full((*shape, 3), 64, np.uint8) for _ in poses],
            [np.full(shape, 2.0, np.float32) for _ in poses],
            [np.ones(shape, np.float32) for _ in poses],
        )

    def reference(_, __, width, height, *fov, **kwargs):
        assert (width, height) == (32, 24)
        return np.full((height, width), 2.0, dtype=np.float32)

    monkeypatch.setattr(yaw_audit, "_render_gs2d_views", render)
    monkeypatch.setattr(yaw_audit, "project_tls_depth", reference)
    out = tmp_path / "report"
    yaw_audit._audit({
        "rollout": str(ep.parent), "visual_scene": str(tmp_path), "max_depth_m": 40.0,
        "tls_points": str(tmp_path / "scan.npy"), "output": str(out),
        "times": [0.05], "yaw_deg": [30.0], "width": 64,
    })
    (lo, a), (hi, b) = calls
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(a[0, :3, 3], pose[:3, 3])
    np.testing.assert_allclose(a[0, :3, 2], [np.sqrt(3) / 2, 0.5, 0])
    assert {key: value * 2 for key, value in lo.items()} == hi
    row = json.loads((out / "summary.json").read_text())["views"][0]
    assert row["frame"] == 1
    assert row["low_common_depth_ranges"]["2-8m"]["p95_abs_m"] == 0
    view = out / row["view"]
    assert (view / "rgb_compare.png").exists()
    with np.load(view / "buffers.npz") as buf:
        assert buf["paired_valid"].all()
        assert buf["depth_low_m"].shape == (48, 64)
        assert buf["depth_high_m"].shape == (96, 128)
