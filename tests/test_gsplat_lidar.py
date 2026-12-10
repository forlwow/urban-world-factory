from __future__ import annotations

import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest

from wf.core.artifacts import ArtifactKind, ArtifactMeta, ArtifactRecord
from wf.core.storage import write_json
from wf.native.oxford_spires_ingest import (
    CameraModel,
    FrameRecord,
    _write_colmap_text,
    write_binary_pcd_xyz,
)
from wf.native.oxford_spires_lidar import (
    capture_frame_sources,
    prepare_capture,
    project_mobile_depth,
    timestamp_ns,
)
from wf.native.render_geometry import GroundSurface


def _capture_fixture(root: Path):
    cv2 = pytest.importorskip("cv2")
    capture = root / "capture"
    (capture / "images").mkdir(parents=True)
    nvs = root / "nvs"
    paths = ["cam0/1710257000.050000010.jpg", "cam0/1710257000.200000010.jpg"]
    original = []
    exported = []
    local = np.eye(4)
    local[0, 3] = -2
    scale = 2.0
    translation = [2, 0, 0]
    for index, path in enumerate(paths):
        pose = np.eye(4)
        pose[0, 3] = index * 0.1
        original.append(FrameRecord(index + 1, 1, path, pose))
        changed = pose.copy()
        changed[:3, 3] = changed[:3, 3] * scale + translation
        name = f"train_{index + 1:04d}.jpg"
        exported.append(FrameRecord(index + 1, 1, name, local @ changed))
        color = (0, 255, 0) if index == 0 else (0, 0, 255)
        assert cv2.imwrite(
            str(capture / "images" / name), np.full((32, 40, 3), color, dtype=np.uint8)
        )
    points_base = np.array(
        [[-0.4, 0, 3], [0.4, 0, 3], [0, 0.4, 2], [0, -0.4, 3], [0, 0, 2], [0, 0, 4]],
        dtype=np.float64,
    )
    # undist-clouds-image-synced.zip stores scans in the LiDAR frame (T_base_lidar = Rz(180 deg) + [0,0,0.124]).
    points_lidar = np.column_stack((-points_base[:, 0], -points_base[:, 1], points_base[:, 2] - 0.124))
    cameras = {1: CameraModel(1, "PINHOLE", 40, 32, [25, 25, 20, 16])}
    for path, frames in (
        (nvs / "colmap" / "sparse" / "0", original),
        (capture / "colmap" / "sparse" / "0", exported),
    ):
        _write_colmap_text(path, cameras, frames, points_base)
    write_json(capture / "colmap" / "view_split.json", {"holdout": ["train_0002"]})
    alignment = {
        "T_local_world": local.tolist(),
        "sim3_alignment": {
            "aligned_to_gt_tum": True,
            "sim3_scale": scale,
            "sim3_rotation": np.eye(3).tolist(),
            "sim3_translation": translation,
        },
    }
    write_json(capture / "alignment.json", alignment)
    gt_tum = root / "gt-tum.txt"
    gt_tum.write_text("1710257000.000000010 2 0 0 0 0 0 1\n1710257000.200000010 2.2 0 0 0 0 0 1\n")
    pcd = root / "one.pcd"
    write_binary_pcd_xyz(pcd, points_lidar)
    archive = root / "sync.zip"
    with ZipFile(archive, "w") as z:
        for name in ("cloud_1710257000_000000010.pcd", "cloud_1710257000_200000010.pcd"):
            z.write(pcd, arcname=f"undist-clouds-image-synced/{name}")
    return capture, nvs, archive, gt_tum, alignment, exported, paths


def test_legacy_frame_map_and_pinhole_mobile_preparation(tmp_path):
    capture, nvs, archive, gt_tum, alignment, frames, paths = _capture_fixture(tmp_path)
    expected = {frame.rel_path: path for frame, path in zip(frames, paths, strict=True)}
    assert capture_frame_sources(capture, nvs, frames, alignment) == expected
    output = tmp_path / "prepared"
    summary = prepare_capture(capture, output, nvs, archive, gt_tum)
    assert summary["cloud_frame"] == "lidar"
    assert summary["matched_train_frames"] == summary["holdout_frames"] == 1
    manifest = json.loads((output / "frames.json").read_text())
    assert manifest["cloud_frame"] == "lidar"
    assert [(entry["split"], entry["timestamp_ns"]) for entry in manifest["frames"]] == [
        ("train", 1710257000050000010),
        ("holdout", 1710257000200000010),
    ]
    row = manifest["frames"][0]
    assert row["scan_offset_ms"] == 50
    assert row["scan_timestamp_ns"] == 1710257000000000010
    assert summary["exact_scan_train_frames"] == 0
    with np.load(output / row["depth"]) as target:
        pixel = np.all(target["pixels"] == (20, 16), axis=1)
        assert target["depth_m"][pixel].tolist() == pytest.approx([2.0], abs=1e-4)
        # Verify 180-deg X/Y transform places base point (0, +0.4, 2) at v = 16 + 25*(0.4/2) = 21.
        off_axis = np.all(target["pixels"] == (20, 21), axis=1)
        assert target["depth_m"][off_axis].tolist() == pytest.approx([2.0], abs=1e-4)
    with np.load(output / "seeds.npz") as seeds:
        # The bright red holdout is excluded from initialization colors.
        assert np.all(seeds["rgb"][:, 1] > 200)
        assert np.all(seeds["rgb"][:, 0] < 10)


def test_pcd_timestamp_and_depth_use_integer_identity_and_nearest_return():
    assert timestamp_ns("cam0/1710257000.128107882.png") == timestamp_ns(
        "cloud_1710257000_128107882.pcd"
    )
    pixels, depth, indices = project_mobile_depth(
        np.array([[0, 0, 4], [0, 0, 2], [0, 0, -1], [0, 0, 25]]),
        np.eye(4),
        [12, 12, 10, 8],
        20,
        16,
        min_depth_m=0.5,
        max_depth_m=20.0,
    )
    assert pixels.tolist() == [[10, 8]]
    assert depth.tolist() == [2]
    assert indices.tolist() == [1]


def test_project_mobile_depth_filters_bracketed_background_bleed():
    # Two near foreground hits at u=8 and u=12 (z=2 m) bracket a leaked far hit at u=10 (z=12 m).
    # An unbracketed far opening at u=18 (z=12 m) must be preserved.
    pts = np.array(
        [
            [-2 * 2 / 12, 0.0, 2.0],  # u=8, v=8, z=2
            [2 * 2 / 12, 0.0, 2.0],  # u=12, v=8, z=2
            [0.0, 0.0, 12.0],  # u=10, v=8, z=12 (bracketed bleed)
            [8 * 12 / 12, 0.0, 12.0],  # u=18, v=8, z=12 (unbracketed opening)
        ]
    )
    pixels, depth, _ = project_mobile_depth(
        pts, np.eye(4), [12, 12, 10, 8], 20, 16, filter_occluded=True, occlusion_radius_px=4
    )
    assert pixels.tolist() == [[8, 8], [12, 8], [18, 8]]
    assert depth.tolist() == pytest.approx([2.0, 2.0, 12.0])


def test_cpu_recipe_and_resume(tmp_path, monkeypatch):
    from wf.integrations.gsplat.run import main

    capture, nvs, archive, gt_tum, _, _, _ = _capture_fixture(tmp_path)
    kind = ArtifactKind.RAW_CAPTURE
    ArtifactRecord(
        kind=kind,
        artifact_id=capture.name,
        path=capture,
        meta=ArtifactMeta(
            artifact_id=capture.name,
            kind=kind,
            producer_op="test",
            summary={"scene_id": "oxford_keble_04"},
        ),
    ).write_meta()
    source = tmp_path / "source"
    source.mkdir()
    nvs.rename(source / "nvs_keble_04")
    gt_tum.rename(source / "gt-tum.txt")
    (source / "mobile_lidar").mkdir()
    archive.rename(source / "mobile_lidar" / "undist-clouds-image-synced.zip")
    monkeypatch.setenv("WM_DATA_ROOT", str(tmp_path / "workspace"))
    command = [
        "gsplat.run",
        "--capture-dir",
        str(capture),
        "--source-dir",
        str(source),
        "--run-id",
        "gsplat_0001",
        "--prepare-only",
    ]
    monkeypatch.setattr("sys.argv", command)
    main()
    monkeypatch.setattr("sys.argv", [*command, "--resume"])
    main()
    manifest = json.loads((tmp_path / "workspace/02_runs/gsplat_0001/manifest.json").read_text())
    assert manifest["steps"]["prepare"]["resumed_from_cache"]
    assert Path(manifest["steps"]["prepare"]["outputs"][kind.value], "seeds.npz").is_file()


def test_streamed_raw_depth_and_robot_replay(tmp_path):
    imageio = pytest.importorskip("imageio.v2")
    pytest.importorskip("imageio_ffmpeg")
    h5py = pytest.importorskip("h5py")
    from wf.integrations.gsplat.replay import render_episode

    episode = tmp_path / "ep_00000"
    (episode / "videos").mkdir(parents=True)
    cameras = ("third_person", "cam_front")
    width, height = 32, 24
    k = dict(fx=20, fy=20, cx=16, cy=12, width=width, height=height)
    write_json(
        episode / "meta.json",
        {"fps": 16, "extra": {"camera_intrinsics": dict.fromkeys(cameras, k)}},
    )
    with h5py.File(episode / "telemetry.h5", "w") as source:
        source["timestamps"] = [0.0, 0.0625]
        for name in cameras:
            source[f"cameras/{name}_c2w"] = np.stack([np.eye(4)] * 2)
        z = np.full((2, height, width), 50.0)
        z[:, 12, 15:17] = [3.0, 5.0]
        source["sensors/fg_depth_third_person"] = z
    with imageio.get_writer(
        str(episode / "videos" / "third_person_fg.mp4"), fps=16, codec="libx264", macro_block_size=1
    ) as writer:
        writer.append_data(np.full((height, width, 3), 230, dtype=np.uint8))
        writer.append_data(np.full((height, width, 3), 230, dtype=np.uint8))

    def render_frame(c2w, intr, width, height):
        rgb = np.full((height, width, 3), 30, dtype=np.uint8)
        depth = np.full((height, width), 4.049, dtype=np.float32)
        alpha = np.ones_like(depth)
        alpha[12, 17] = 0.0
        return rgb, depth, alpha

    points = np.array([[-0.2, 0.0, 4.0], [0.0, 0.0, 4.0], [0.2, 0.0, 4.0]])
    ground = GroundSurface(np.full((2, 2), 4.0), (-2, 2, -2, 2))
    output = tmp_path / "replay"
    report = render_episode(episode, output, render_frame, cameras, points, ground, 0.02)
    assert report["frames"] == 2
    assert report["views"]["third_person"]["occlusion_disagreement"] == 0
    assert report["views"]["cam_front"]["abs_depth_p90_m"] == 0.05
    assert report["views"]["cam_front"]["near_ground_missing_fraction"] == pytest.approx(1 / 3)
    with h5py.File(output / "background_depth.h5", "r") as rendered:
        assert np.isnan(rendered["cam_front/depth_m"][0, 12, 17])
    assert (output / "sync_demo.mp4").stat().st_size > 0
