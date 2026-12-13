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
    interpolate_tum_pose,
    prepare_capture,
    project_mobile_depth,
    timestamp_ns,
)
from wf.native.render_geometry import GroundSurface, intersect_ground_surface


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
    points_lidar = np.column_stack(
        (-points_base[:, 0], -points_base[:, 1], points_base[:, 2] - 0.124)
    )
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

    def inspect_recipe(self, recipe, **kwargs):
        params = {step.id: step.params for step in recipe.steps}
        a, b = params["train_a"], params["train_b"]
        assert a["depth_weight"] == b["depth_weight"] == 0.02
        assert a["free_space_weight"] == b["free_space_weight"] == 0.04
        assert a["surface_weight"] == 0 and b["surface_weight"] == 0.02
        assert a["depth_floor"] == b["depth_floor"] == 0.005
        assert a["depth_stop_iter"] == b["depth_stop_iter"] == _expected
        raise StopIteration

    monkeypatch.setattr("wf.integrations.gsplat.run.DAGRunner.run", inspect_recipe)
    for _expected, flags in [(20, ["--smoke"]), (30000, [])]:
        monkeypatch.setattr("sys.argv", [*command[:-2], "test_surface", "--surface-ab", *flags])
        with pytest.raises(StopIteration):
            main()


def test_streamed_raw_depth_and_robot_replay(tmp_path, monkeypatch):
    imageio = pytest.importorskip("imageio.v2")
    pytest.importorskip("imageio_ffmpeg")
    h5py = pytest.importorskip("h5py")
    from wf.integrations.gs2d.ground_texture import GroundTexture
    from wf.integrations.gsplat.audit_ground import _audit_episode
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
    monkeypatch.setattr("wf.integrations.gsplat.surface_audit.AUDIT_FRAMES", (1,))

    def probe(*args):
        z = args[-1]
        return z * 0, z * 0 + 1, z

    report = render_episode(
        episode, output, render_frame, cameras, points, ground, 0.02, surface_probe=probe
    )
    assert len((output / "surface_0011/frames.jsonl").read_text().splitlines()) == 4
    for camera in cameras:
        assert (output / "surface_0011" / f"{camera}_000001.npz").is_file()
    assert report["frames"] == 2
    assert report["views"]["third_person"]["occlusion_disagreement"] == 0
    assert report["views"]["cam_front"]["abs_depth_p90_m"] == 0.05
    assert report["views"]["cam_front"]["near_ground_missing_fraction"] == pytest.approx(1 / 3)
    with h5py.File(output / "background_depth.h5", "r") as rendered:
        assert np.isnan(rendered["cam_front/depth_m"][0, 12, 17])
    assert (output / "sync_demo.mp4").stat().st_size > 0
    audit_dir = tmp_path / "ground_audit"
    tex = GroundTexture(
        np.zeros((2, 2, 3), dtype=np.uint8), np.ones((2, 2), bool), ground.bounds_xy
    )
    rows = _audit_episode(
        episode,
        output,
        audit_dir,
        [1],
        ground,
        tex,
        {},
        background="white",
        tls_points=points,
        compare=True,
    )
    assert rows[0]["frame"] == 1
    assert rows[0]["seconds"] == pytest.approx(0.0625)
    assert rows[0]["ground_hit"] == 400
    assert rows[0]["valid_signed_residual"] == 399  # One low-alpha pixel has no saved GS depth.
    selected = audit_dir / "frame_000001"
    assert not (audit_dir / "frame_000000").exists()
    assert imageio.imread(selected / "gray_background_preview.png").shape == (height, width, 3)
    assert (selected / "textured_tls_visibility.png").is_file()
    assert (selected / "textured_legacy_visibility.png").is_file()
    assert (selected / "textured_tls_gap1.png").is_file()
    assert (selected / "textured_tls_pixel_only.png").is_file()
    assert (selected / "textured_tls_world_only.png").is_file()
    assert (selected / "tls_ground_evidence.png").is_file()
    assert (selected / "tls_world_restored.png").is_file()
    assert (selected / "tls_far_return_restored.png").is_file()
    assert (selected / "tls_depth_residuals.npz").is_file()
    assert rows[0]["tls_extra_gap_restored"] == 0
    assert rows[0]["tls_world_restored_pixels"] == 0
    assert rows[0]["tls_far_return_restored_pixels"] == 0
    with pytest.raises(ValueError, match="frame indices"):
        _audit_episode(
            episode, output, tmp_path / "invalid", [2], ground, tex, {}, background="white"
        )


def test_interpolate_tum_pose_linear_and_slerp():
    stamps = np.array([10.0, 10.1], dtype=np.float64)
    positions = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=np.float64)
    r0 = np.eye(3)
    # +90 deg rotation around Z
    r1 = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    pos, rot, dt_ms = interpolate_tum_pose(stamps, positions, np.stack([r0, r1]), 10.05)
    assert pos.tolist() == pytest.approx([1.0, 0.0, 0.0])
    assert dt_ms == pytest.approx(50.0)
    c45 = np.cos(np.pi / 4)
    expected = np.array([[c45, -c45, 0.0], [c45, c45, 0.0], [0.0, 0.0, 1.0]])
    assert np.allclose(rot, expected, atol=1e-6)


def test_intersect_ground_surface_and_obstacle_safe_ground_texture():
    from wf.integrations.gs2d.ground_texture import GroundTexture
    from wf.integrations.gsplat.replay import _apply_ground_texture, _TLSReturns

    # Flat ground at z=0.0; camera at (0, 0, 1.0) looking forward (+X) with OpenCV axes:
    # +x_cam -> -Y_world, +y_cam -> -Z_world, +z_cam -> +X_world.
    ground = GroundSurface(np.zeros((5, 5), dtype=np.float64), (-5.0, 15.0, -5.0, 5.0))
    c2w = np.array(
        [
            [0.0, 0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0, 0.0],
            [0.0, -1.0, 0.0, 1.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    intr = dict(fx=20.0, fy=20.0, cx=16.0, cy=12.0, width=32, height=24)
    depth_m, hit = intersect_ground_surface(ground, c2w, intr, 32, 24, max_depth_m=10.0)
    # Upward rays (v < cy) must not hit ground; downward ray at (u=16, v=17) has dy=5.5/20 -> z_cam = 1 / (5.5/20)
    assert not np.any(hit[:12, :])
    assert hit[17, 16]
    assert depth_m[17, 16] == pytest.approx(20.0 / 5.5, abs=1e-3)

    # Bake uniform bright cobblestone color into GroundTexture; verify raised wall pixel is protected.
    tex = GroundTexture(
        rgb=np.full((8, 8, 3), [200, 180, 160], dtype=np.uint8),
        covered=np.ones((8, 8), dtype=bool),
        bounds_xy=(-5.0, 15.0, -5.0, 5.0),
    )
    gs_rgb = np.full((24, 32, 3), 40, dtype=np.uint8)
    gs_depth = np.full((24, 32), 6.0, dtype=np.float32)
    # Place a genuine vertical wall at (v=17, u=10) at distance 1.5 m -> world z = 1.0 - 1.5*(5.5/20) = 0.5875 m (>0.22 m!)
    gs_depth[17, 10] = 1.5
    gs_alpha = np.ones((24, 32), dtype=np.float32)
    masks = {}
    out_rgb, out_depth, _ = _apply_ground_texture(
        gs_rgb, gs_depth, gs_alpha, c2w, intr, ground, tex, diagnostics=masks
    )
    # Unobstructed ground pixel at (17, 16) receives photo texture & exact TLS ground depth.
    assert out_rgb[17, 16].tolist() == [200, 180, 160]
    assert out_depth[17, 16] == pytest.approx(20.0 / 5.5, abs=1e-3)
    # Raised obstacle pixel at (17, 10) keeps original 3DGS wall color & depth!
    assert out_rgb[17, 10].tolist() == [40, 40, 40]
    assert out_depth[17, 10] == pytest.approx(1.5)
    assert masks["ground_hit"][17, 10] and masks["atlas_covered"][17, 10]
    assert masks["foreground_protected"][17, 10]
    assert not masks["foreground_protected"][17, 16]

    # Three pixels share the same bad GS expected depth. Only the pixel with TLS
    # support on the ground is restored. A TLS curb must also override a late GS depth.
    gs_depth[17, 16:18] = 1.5
    returns = _TLSReturns(
        np.array([[10, 17], [16, 17], [20, 17]]),
        np.array([1.5, depth_m[17, 16], 2.8]),
        np.array([0.59, 0.0, 0.23]),
    )
    repaired, repaired_depth, _ = _apply_ground_texture(
        gs_rgb, gs_depth, gs_alpha, c2w, intr, ground, tex, tls_returns=returns, diagnostics=masks
    )
    assert masks["tls_ground_restored"][17, 16]
    assert repaired[17, 16].tolist() == [200, 180, 160]
    assert repaired_depth[17, 16] == pytest.approx(depth_m[17, 16])
    assert repaired[17, 17].tolist() == [40, 40, 40]  # No TLS signal.
    assert masks["tls_foreground_protected"][17, 20]
    assert repaired[17, 20].tolist() == [40, 40, 40]
    assert masks["foreground_protected"][17, 10]


def test_tls_ground_visibility_handles_sparse_samples_and_silhouettes():
    from wf.integrations.gsplat.replay import _tls_ground_visibility, _TLSReturns

    depth = np.full((5, 10), 3.0)
    depth[2, 6] = 4.0
    pixels = np.array([[1, 2], [3, 2], [5, 2], [7, 2], [8, 1]])
    ground, obstacle = _tls_ground_visibility(
        depth, _TLSReturns(pixels, np.array([3, 3, 3, 3, 2]), np.array([0, 0, 0, 0, 0.2]))
    )
    assert ground[2, 2]  # One missing pixel between adjacent consistent ground returns.
    assert not ground[2, 6]  # Heightfield discontinuity.
    assert not ground[2, 7]  # Ground immediately adjacent to a measured obstacle.
    assert obstacle[2, 7]
    assert not obstacle[:, 0].any()


def test_tls_gap_bridges_only_continuous_supported_road():
    from wf.integrations.gsplat.replay import _GroundEvidence, _tls_ground_visibility, _TLSReturns

    depth = np.full((22, 9), 3.0)
    depth[11, 3] = 4.0
    atlas = np.ones(depth.shape, dtype=bool)
    atlas[14, 3] = False
    measured = [(x, row, 3.0, 0) for row in range(2, 20, 3) for x in (1, 5)]
    measured.extend([
        (3, 5, 3.0, 0.1),  # Height conflict on the route between measurements.
        (3, 8, 4.0, 0),  # Depth conflict.
        (3, 16, 2.0, 0.2),  # Foreground guard crosses into row 17.
        (1, 20, 3.0, 0),
        (6, 20, 3.0, 0),  # Four missing pixels, exceeding the configured gap.
    ])
    points = np.array(measured)
    returns = _TLSReturns(points[:, :2].astype(int), points[:, 2], points[:, 3])
    evidence = {}
    one, _ = _tls_ground_visibility(depth, returns, max_gap_px=1, atlas_covered=atlas)
    three, guard = _tls_ground_visibility(
        depth, returns, max_gap_px=3, atlas_covered=atlas, diagnostics=evidence
    )
    assert not one[2, 2:5].any()
    assert three[2, 2:5].all()
    assert not three[[5, 8, 11, 14, 17, 20], 2:5].any()
    assert guard[17, 3]
    reason = evidence["tls_ground_evidence"]
    assert reason[2, 1] == _GroundEvidence.DIRECT_GROUND
    assert reason[2, 3] == _GroundEvidence.INTERPOLATED_GROUND
    assert reason[5, 3] == _GroundEvidence.HEIGHT_MISMATCH
    assert reason[8, 3] == _GroundEvidence.DEPTH_MISMATCH
    assert reason[11, 3] == _GroundEvidence.NO_RETURN
    assert reason[17, 3] == _GroundEvidence.FOREGROUND_GUARD


def test_world_ground_support_restores_sparse_ground_without_crossing_a_curb():
    from wf.integrations.gs2d.ground_texture import GroundTexture
    from wf.integrations.gsplat.replay import (
        _apply_ground_texture,
        _GroundEvidence,
        _tls_ground_visibility,
        _TLSReturns,
    )

    ground = GroundSurface(np.zeros((2, 2)), (-5, 5, 0, 12))
    pose = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0.45], [0, 0, 0, 1]])
    intr = dict(fx=100.0, fy=20.0, cx=40.0, cy=30.0)
    tex = GroundTexture(np.full((2, 2, 3), 200, np.uint8), np.ones((2, 2), bool), ground.bounds_xy)
    rgb = np.full((60, 80, 3), 40, np.uint8)
    gs_depth = np.full(rgb.shape[:2], 0.50)
    gs_alpha = np.ones_like(gs_depth)
    pixels = np.array([[32, 35], [44, 35]])
    depth = np.full(2, 0.45 * intr["fy"] / 5.5)
    xyz = np.column_stack(
        ((pixels[:, 0] + 0.5 - intr["cx"]) / intr["fx"] * depth, depth, np.zeros(2))
    )
    returns = _TLSReturns(pixels, depth, np.zeros(2), xyz)
    masks = {}
    inputs = (rgb, gs_depth, gs_alpha, pose, intr, ground, tex)
    repaired, repaired_depth, _ = _apply_ground_texture(
        *inputs, tls_returns=returns, diagnostics=masks
    )
    assert repaired[35, 38].tolist() == [200, 200, 200]
    assert repaired_depth[35, 38] == pytest.approx(depth[0])
    assert masks["tls_ground_evidence"][35, 38] == _GroundEvidence.WORLD_GROUND
    assert masks["foreground_protected"][35, 29]  # No measurements on both sides.
    assert masks["foreground_protected"][35, 36]  # The right return is more than 0.12 m away.
    pixel_only, _, _ = _apply_ground_texture(*inputs, tls_returns=returns, tls_world_support=False)
    assert pixel_only[35, 38].tolist() == [40, 40, 40]

    atlas = masks["atlas_covered"].copy()
    atlas[35, 35] = False
    blocked = np.zeros_like(atlas)
    blocked[35, 38] = True
    supported, _ = _tls_ground_visibility(
        masks["ground_depth_m"],
        returns,
        atlas_covered=atlas,
        world_geometry=(ground, pose, intr),
        blocked_by_gs=blocked,
    )
    assert not supported[35, 38]

    curb = _TLSReturns(
        np.vstack((pixels, [34, 35])),
        np.r_[depth, 0.7],
        np.array([0.0, 0.0, 0.2575]),
        np.vstack((xyz, [-0.0385, 0.7, 0.2575])),
    )
    repaired, _, _ = _apply_ground_texture(*inputs, tls_returns=curb, diagnostics=masks)
    assert masks["tls_foreground_protected"][35, 34]
    assert not masks["tls_foreground_protected"][35, 38]
    assert repaired[35, 38].tolist() == [40, 40, 40]  # The path, not the target, meets the guard.


def test_far_tls_return_does_not_block_independently_measured_near_ground():
    from wf.integrations.gs2d.ground_texture import GroundTexture
    from wf.integrations.gsplat.replay import (
        _apply_ground_texture,
        _GroundEvidence,
        _project_tls_returns,
    )

    # The camera sees a flat road before a drop. A return from the lower road
    # projects to a pixel whose ray already hit the higher road.
    pose = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0.45], [0, 0, 0, 1]])
    intr = dict(fx=100.0, fy=20.0, cx=40.0, cy=30.0)
    ground = GroundSurface(
        np.repeat(np.where(np.arange(61)[:, None] < 20, 0.0, -0.20), 2, axis=1),
        (-2, 2, 0, 6),
    )
    tex = GroundTexture(np.full((2, 2, 3), 200, np.uint8), np.ones((2, 2), bool), ground.bounds_xy)
    rgb = np.full((60, 80, 3), 40, np.uint8)
    gs_depth = np.full(rgb.shape[:2], 0.50)
    inputs = (rgb, gs_depth, np.ones_like(gs_depth), pose, intr, ground, tex)

    def tls_points(px, z):
        px, z = np.asarray(px), np.asarray(z)
        axial = (0.45 - z) * intr["fy"] / (px[:, 1] - intr["cy"])
        return np.column_stack(((px[:, 0] - intr["cx"]) / intr["fx"] * axial, axial, z))

    def run(points, diagnostics, **kwargs):
        returns = _project_tls_returns(
            points, pose, [intr[k] for k in ("fx", "fy", "cx", "cy")], 80, 60, ground
        )
        return _apply_ground_texture(
            *inputs, tls_returns=returns, diagnostics=diagnostics, **kwargs
        )

    points = tls_points([[39.1, 35.4], [40.1, 35.4], [41.1, 35.4]], [0, -0.20, 0])
    old, _, _ = run(points, {}, tls_recover_before_far_return=False)
    assert old[35, 40].tolist() == [40] * 3
    masks = {}
    repaired, depth, _ = run(points, masks)
    assert repaired[35, 40].tolist() == [200] * 3
    assert depth[35, 40] == pytest.approx(0.45 * 20 / 5.5)
    assert masks["tls_ground_evidence"][35, 40] == _GroundEvidence.GROUND_BEFORE_FAR_RETURN
    assert run(points[:2], {})[0][35, 40].tolist() == [40] * 3

    # An independently measured, nearer obstacle overrides the farther return
    # at the same pixel and still protects the adjacent ground.
    foreground = tls_points([[40.1, 35.4]], [0.25])
    guarded, depth, _ = run(np.vstack((points, foreground)), masks)
    assert guarded[35, 39:42].tolist() == [[40] * 3] * 3
    assert depth[35, 40] == 0.50
    assert masks["tls_foreground_protected"][35, 39:42].all()


def test_tls_depth_audit_separates_pixel_quantization_from_surface_mismatch(tmp_path):
    from wf.integrations.gs2d.ground_texture import GroundTexture
    from wf.integrations.gsplat.audit_ground import _write_tls_depth_audit
    from wf.integrations.gsplat.replay import _apply_ground_texture, _project_tls_returns

    ground = GroundSurface(np.zeros((2, 2)), (-5, 5, 0, 12))
    pose = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0.45], [0, 0, 0, 1]])
    intr = dict(fx=40.0, fy=40.0, cx=20.0, cy=16.12)
    tex = GroundTexture(np.full((2, 2, 3), 200, np.uint8), np.ones((2, 2), bool), ground.bounds_xy)
    image_xy = np.array([[13.2, 18.1], [20.2, 18.1], [27.2, 17.8]])
    z = np.array([0, 0.04, 0.045])
    axial = (0.45 - z) * intr["fy"] / (image_xy[:, 1] - intr["cy"])
    xyz = np.column_stack(((image_xy[:, 0] - intr["cx"]) / intr["fx"] * axial, axial, z))
    returns = _project_tls_returns(
        xyz, pose, [intr[k] for k in ("fx", "fy", "cx", "cy")], 40, 30, ground
    )
    rgb = np.full((30, 40, 3), 40, np.uint8)
    gs_depth = np.full(rgb.shape[:2], 1.5)
    masks = {}
    _apply_ground_texture(
        rgb,
        gs_depth,
        np.ones_like(gs_depth),
        pose,
        intr,
        ground,
        tex,
        tls_returns=returns,
        diagnostics=masks,
    )
    counts = _write_tls_depth_audit(tmp_path, returns, masks, ground, pose, intr, 10.0)
    assert counts == {
        "protected_depth_mismatch_subpixel_matches": 1,
        "protected_depth_mismatch_subpixel_still_mismatched": 1,
        "protected_depth_mismatch_subpixel_no_hit": 1,
    }
    with np.load(tmp_path / "tls_depth_residuals.npz") as data:
        np.testing.assert_allclose(data["projected_xy"], image_xy)
        assert data["subpixel_residual_m"][0] == pytest.approx(0.0)
        assert data["subpixel_residual_m"][1] == pytest.approx(-0.04 * 40 / (18.1 - 16.12))
        assert np.isnan(data["subpixel_residual_m"][2])


@pytest.mark.parametrize("slope", [0.025, 0.06])
def test_ground_ray_hits_grazing_slope(slope):
    ground = GroundSurface(np.array([[0.0, 0.0], [15 * slope, 15 * slope]]), (-1, 1, 0, 15))
    pose = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0.45], [0, 0, 0, 1]])
    intr = dict(fx=1.0, fy=1.0, cx=0.5, cy=0.46)
    depth, hit = intersect_ground_surface(ground, pose, intr, 1, 1)
    assert hit.item()
    assert depth.item() == pytest.approx(0.45 / (0.04 + slope), abs=1e-5)


def test_ground_ray_hits_nearest_triangle_from_outside_the_grid():
    # A horizontal camera ray enters the grid and crosses two hills. The nearest
    # intersection is on the upper triangle of the first cell.
    heights = np.array([[0, 1, 0, 1, 0], [0, 2, 0, 2, 0]], dtype=float)
    ground = GroundSurface(heights, (0, 4, 0, 1))
    pose = np.array([[0, 0, 1, -0.1], [-1, 0, 0, 0.75], [0, -1, 0, 1.2], [0, 0, 0, 1]])
    intr = dict(fx=1.0, fy=1.0, cx=0.5, cy=0.5)
    depth, hit = intersect_ground_surface(ground, pose, intr, 1, 1)
    assert hit.item()
    assert depth.item() == pytest.approx(0.1 + 1.2 / 2, abs=1e-5)
