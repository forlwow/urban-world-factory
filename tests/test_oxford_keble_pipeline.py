"""Pure-CPU unit & integration tests for the Oxford Spires Keble 04 W3-W4 pipeline."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from wf.core.artifacts import ArtifactKind
from wf.core.registry import ExecutionContext, discover_all_ops
from wf.core.runner import DAGRunner, Recipe
from wf.core.storage import DataRootManager
from wf.integrations.deeprobotics_s10.ext.s10_campus_cfg import (
    DEFAULT_COMMAND_PROFILES,
    S10RolloutPlan,
    sample_command_at_time,
)
from wf.integrations.gs2d.ground import GroundSurface, load_ground_height
from wf.integrations.gs2d.ground_texture import GroundTexture, build_ground_texture
from wf.integrations.gs2d.replay import _compare_background, _ground_texture_capture_dir
from wf.integrations.gs2d.tls_depth import project_tls_depth, summarize_render_depth
from wf.integrations.gs2d.view_ab import make_view_ab_recipe
from wf.integrations.gs2d.worker import (
    build_s10_low_altitude_audit_poses,
    compute_tls_vs_cloud_elevation_metrics,
    zbuffer_composite_frame,
)
from wf.native.oxford_spires_ingest import (
    CameraModel,
    FrameRecord,
    _load_colmap_text,
    _write_colmap_text,
    align_frames_to_gt_tum,
    compute_local_walkway_transform,
    estimate_sim3_umeyama,
    extract_timestamp_and_cam,
    read_pcd_xyz,
    read_tum_trajectory,
    select_walkway_frames,
    write_binary_pcd_xyz,
)
from wf.native.terrain_hfield import build_hfield_and_boxes_from_cloud, write_png_u16

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_synthetic_oxford_source(base_dir: Path) -> Path:
    """Create a tiny synthetic Oxford Spires Keble 04 dataset (transforms JSON + binary PCD)."""
    nvs_dir = base_dir / "nvs_keble_04"
    img_dir = nvs_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    # Synthetic courtyard walkway along +X in world frame, with slight slope + side walls at y=+-2.2m
    xs = np.linspace(-1.0, 9.0, 60)
    ys = np.linspace(-3.0, 3.0, 40)
    gx, gy = np.meshgrid(xs, ys)
    gz = 0.02 * np.clip(gx, 0.0, 8.0)  # gentle ~1.1 deg walkway grade
    ground = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])

    # Left & right courtyard stone walls (1.6 m tall)
    wx = np.linspace(0.0, 8.0, 50)
    wz = np.linspace(0.3, 1.8, 12)
    wxg, wzg = np.meshgrid(wx, wz)
    wall_l = np.column_stack([wxg.ravel(), np.full(wxg.size, 2.2), wzg.ravel()])
    wall_r = np.column_stack([wxg.ravel(), np.full(wxg.size, -2.2), wzg.ravel()])
    cloud = np.vstack([ground, wall_l, wall_r]).astype(np.float32)
    write_binary_pcd_xyz(base_dir / "gt_cloud_merged.pcd", cloud)

    # Create dummy images + Nerfstudio transforms_train.json & transforms_eval.json
    dummy_png = np.full((32, 48), 12000, dtype=np.uint16)
    train_frames = []
    eval_frames = []
    for idx in range(8):
        x_cam = float(idx)
        fname = f"images/frame_{idx:03d}.png"
        write_png_u16(nvs_dir / fname, dummy_png)
        c2w_gl = np.eye(4, dtype=np.float64)
        c2w_gl[:3, 3] = [x_cam, 0.0, 1.5 + 0.02 * x_cam]
        entry = {"file_path": fname, "transform_matrix": c2w_gl.tolist()}
        if idx % 4 == 3:
            eval_frames.append(entry)
        else:
            train_frames.append(entry)

    common_header = {
        "camera_model": "OPENCV_FISHEYE",
        "w": 48,
        "h": 32,
        "fl_x": 30.0,
        "fl_y": 30.0,
        "cx": 24.0,
        "cy": 16.0,
        "k1": -0.02,
        "k2": 0.005,
        "k3": 0.0,
        "k4": 0.0,
    }
    (nvs_dir / "transforms_train.json").write_text(
        json.dumps({**common_header, "frames": train_frames}, indent=2), encoding="utf-8"
    )
    (nvs_dir / "transforms_eval.json").write_text(
        json.dumps({**common_header, "frames": eval_frames}, indent=2), encoding="utf-8"
    )
    return base_dir


def test_pcd_roundtrip_and_sim3_alignment(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    pts = rng.uniform(-5.0, 5.0, size=(200, 3)).astype(np.float32)
    pcd_path = tmp_path / "sample.pcd"
    write_binary_pcd_xyz(pcd_path, pts)
    loaded = read_pcd_xyz(pcd_path)
    assert loaded.shape == pts.shape
    np.testing.assert_allclose(loaded, pts, atol=1e-5)

    # Known Sim(3) transform
    theta = math.radians(33.0)
    rot_gt = np.array(
        [[math.cos(theta), -math.sin(theta), 0.0], [math.sin(theta), math.cos(theta), 0.0], [0.0, 0.0, 1.0]]
    )
    scale_gt = 1.75
    trans_gt = np.array([2.5, -1.2, 0.8])
    dst = scale_gt * (pts.astype(np.float64) @ rot_gt.T) + trans_gt
    s_est, r_est, t_est = estimate_sim3_umeyama(pts, dst)
    assert abs(s_est - scale_gt) < 1e-6
    np.testing.assert_allclose(r_est, rot_gt, atol=1e-6)
    np.testing.assert_allclose(t_est, trans_gt, atol=1e-6)


def test_oxford_ingest_and_tls_scene_asset(tmp_path: Path) -> None:
    src_dir = _make_synthetic_oxford_source(tmp_path / "oxford_src")
    data_root = DataRootManager(tmp_path / "data_root")
    data_root.init_layout()
    reg = discover_all_ops()

    ingest_op = reg.get("native.ingest.oxford_spires")
    ctx = ExecutionContext(
        run_id="test_ox",
        step_id="ingest",
        data_root=data_root,
        run_dir=data_root.run_dir("test_ox"),
        params={"source_dir": str(src_dir), "scene_id": "keble_unit", "hfield_cell_m": 0.1},
        config_hash="ox000001",
    )
    out = ingest_op.run({}, ctx)
    raw_rec = out[ArtifactKind.RAW_CAPTURE]
    assert (raw_rec.path / "colmap" / "sparse" / "0" / "cameras.txt").exists()
    assert (raw_rec.path / "colmap" / "sparse" / "0" / "images.txt").exists()
    assert (raw_rec.path / "tls" / "terrain_tls_hfield.png").exists()
    terrain_spec = json.loads((raw_rec.path / "tls" / "terrain_spec.json").read_text())
    assert terrain_spec["spawn_xyz"][:2] == [0.0, 0.0]
    assert terrain_spec["spawn_ground_observed"]
    assert terrain_spec["ground_filter"] == {
        "cell_size_m": 0.1,
        "ground_percentile": 15.0,
        "median_size": 3,
        "smooth_passes": 1,
        "edge_preserve_m": 0.04,
    }
    assert terrain_spec["walkway_waypoints_xyz"]
    assert raw_rec.meta.summary["camera_model_out"] == "PINHOLE"
    assert raw_rec.meta.summary["num_train"] == 6
    assert raw_rec.meta.summary["num_eval"] == 2
    assert raw_rec.meta.summary["num_obstacle_boxes"] > 0
    _, frames = _load_colmap_text(raw_rec.path / "colmap" / "sparse" / "0")
    assert [f.image_id for f in frames] == list(range(1, 9))

    scene_op = reg.get("native.scene.tls_terrain")
    ctx2 = ExecutionContext(
        run_id="test_ox",
        step_id="scene_tls",
        data_root=data_root,
        run_dir=data_root.run_dir("test_ox"),
        params={"scene_id": "keble_unit"},
        config_hash="tls00001",
    )
    scene_out = scene_op.run({ArtifactKind.RAW_CAPTURE: raw_rec}, ctx2)
    scene_rec = scene_out[ArtifactKind.SCENE_ASSET]
    sg = json.loads((scene_rec.path / "scene_graph.json").read_text(encoding="utf-8"))
    assert sg["terrain_preset"] == "external_scene"
    assert (scene_rec.path / sg["extra"]["terrain_spec_relpath"]).exists()


def test_w3_recipes_dag_validation(tmp_path: Path) -> None:
    data_root = DataRootManager(tmp_path / "data_root")
    runner = DAGRunner(discover_all_ops(), data_root)
    for recipe_name in ("w3_oxford_keble_cpu_sim.yaml", "w3_oxford_keble_demo.yaml"):
        recipe = Recipe.from_yaml(REPO_ROOT / "recipes" / recipe_name)
        ordered = runner.validate(recipe)
        assert len(ordered) >= 4
        if recipe_name == "w3_oxford_keble_demo.yaml":
            deps = {step.id: step.inputs_from for step in recipe.steps}
            assert deps["scene_tls"] == ["ingest"]
            assert deps["sim_s10"] == ["scene_tls"]
            assert deps["composite_demo"] == ["recon_gs2d", "sim_s10"]


def test_w3_cpu_and_demo_ingest_share_metric_frame(tmp_path: Path) -> None:
    source = _make_synthetic_oxford_source(tmp_path / "oxford_src")
    data_root = DataRootManager(tmp_path / "data")
    ingest = discover_all_ops().get("native.ingest.oxford_spires")
    captures = []
    for recipe_name in ("w3_oxford_keble_cpu_sim", "w3_oxford_keble_demo"):
        recipe = Recipe.from_yaml(REPO_ROOT / "recipes" / f"{recipe_name}.yaml")
        step = next(step for step in recipe.steps if step.id == "ingest")
        params = {**step.params, "source_dir": str(source)}
        assert params["spawn_offset_m"] == 4.5
        assert params["roi_margin_m"] == 6.0
        ctx = ExecutionContext(
            run_id=recipe_name, step_id="ingest", data_root=data_root,
            run_dir=data_root.run_dir(recipe_name), params=params, config_hash=recipe_name,
        )
        captures.append(ingest.run({}, ctx)[ArtifactKind.RAW_CAPTURE].path)

    first, second = [
        json.loads((path / "alignment.json").read_text())["T_local_world"] for path in captures
    ]
    np.testing.assert_array_equal(first, second)
    first_terrain, second_terrain = [
        json.loads((path / "tls" / "terrain_spec.json").read_text()) for path in captures
    ]
    assert first_terrain == second_terrain


def test_side_view_ab_preserves_baseline_inputs_and_holdout(tmp_path: Path) -> None:
    source = _make_synthetic_oxford_source(tmp_path / "another_survey")
    manager = DataRootManager(tmp_path / "data")
    registry = discover_all_ops()
    baseline_params = {
        "source_dir": str(source),
        "scene_id": "another_scene",
        "use_full_courtyard_for_gs": True,
        "max_gs_frames": 4,
        "hfield_cell_m": 0.1,
    }
    config = {
        "name": "survey",
        "steps": [
            {"id": "capture", "op": "native.ingest.oxford_spires", "params": baseline_params},
            {"id": "model", "op": "gs2d.reconstruct", "inputs_from": ["capture"]},
        ],
    }
    run = manager.run_dir("baseline")
    (run / "recipe_snapshot.yaml").write_text(json.dumps(config), encoding="utf-8")
    op = registry.get("native.ingest.oxford_spires")
    baseline = op.run({}, ExecutionContext(
        run_id="baseline", step_id="capture", data_root=manager, run_dir=run,
        params=baseline_params, config_hash="viewbase",
    ))[ArtifactKind.RAW_CAPTURE].path
    (run / "manifest.json").write_text(json.dumps({
        "steps": {"capture": {
            "status": "DONE", "op": op.spec.name, "outputs": {"raw_capture": str(baseline)},
        }},
    }), encoding="utf-8")

    experiment = make_view_ab_recipe(run, extra_views=2, view_range_m=15.0)
    assert DAGRunner(registry, manager).validate(experiment) == ["capture", "model"]
    candidate = op.run({}, ExecutionContext(
        run_id="extra", step_id="capture", data_root=manager, run_dir=manager.run_dir("extra"),
        params=experiment.steps[0].params, config_hash="viewplus",
    ))[ArtifactKind.RAW_CAPTURE].path
    baseline_names = sorted(path.stem for path in (baseline / "images").iterdir())
    split = json.loads((candidate / "colmap/view_split.json").read_text(encoding="utf-8"))
    assert split["baseline"] == baseline_names
    assert split["holdout"] == baseline_names[::8]
    assert 0 < len(split["extra_images"]) <= 2
    for path in (baseline / "images").iterdir():
        assert (candidate / "images" / path.name).read_bytes() == path.read_bytes()
    for rel in ("colmap/sparse/0/points3D.txt", "tls/cropped_local.npy", "tls/terrain_spec.json"):
        assert (baseline / rel).read_bytes() == (candidate / rel).read_bytes()


def test_zbuffer_compositing_and_low_alt_audit_helpers() -> None:
    fg_rgb = np.full((16, 16, 3), [255, 0, 0], dtype=np.uint8)
    bg_rgb = np.full((16, 16, 3), [0, 0, 255], dtype=np.uint8)
    fg_depth = np.full((16, 16), 50.0, dtype=np.float32)  # empty background
    fg_depth[4:12, 4:12] = 2.0  # robot at 2.0 m
    bg_depth = np.full((16, 16), 5.0, dtype=np.float32)  # courtyard wall at 5.0 m
    bg_depth[4:12, 8:12] = 1.0  # closer pillar occluding right half of robot

    comp = zbuffer_composite_frame(fg_rgb, fg_depth, bg_rgb, bg_depth)
    # Visible left half of robot -> red; occluded right half -> blue; background -> blue
    assert tuple(comp[6, 5]) == (255, 0, 0)
    assert tuple(comp[6, 9]) == (0, 0, 255)
    assert tuple(comp[0, 0]) == (0, 0, 255)

    poses = build_s10_low_altitude_audit_poses([-1.0, 7.0, -2.5, 2.5], ground_z_m=0.10, camera_height_m=0.45, step_m=2.0)
    assert len(poses) >= 9
    for p in poses:
        c2w = np.asarray(p["c2w_opencv"])
        assert abs(c2w[2, 3] - 0.55) < 1e-6

    tls = np.array([[0.0, 0.0, 0.10], [0.5, 0.5, 0.20]])
    rec = np.array([[0.01, 0.01, 0.12], [0.51, 0.51, 0.17]])
    m = compute_tls_vs_cloud_elevation_metrics(tls, rec, cell_m=0.10)
    assert m["overlap_cells"] == 2.0
    assert abs(m["mae_m"] - 0.025) < 1e-4


def test_courtyard_profile_and_plan_export_fg_depth() -> None:
    assert "courtyard_cruise_turn_stop" in DEFAULT_COMMAND_PROFILES
    cmd_start = sample_command_at_time("courtyard_cruise_turn_stop", 0.1)
    cmd_cruise = sample_command_at_time("courtyard_cruise_turn_stop", 1.5)
    cmd_turn = sample_command_at_time("courtyard_cruise_turn_stop", 4.0)
    cmd_stop = sample_command_at_time("courtyard_cruise_turn_stop", 6.5)
    assert cmd_start[0] == 0.0
    assert cmd_cruise[0] > 0.5 and cmd_cruise[2] == 0.0
    assert cmd_turn[2] > 0.1
    assert cmd_stop[0] == 0.0 and cmd_stop[2] == 0.0

    plan = S10RolloutPlan.from_params({"export_fg_depth": True})
    assert plan.export_fg_depth is True


def test_project_tls_depth_preserves_measured_surfaces_and_unknown_rays() -> None:
    fov = math.pi / 2
    u, v = np.meshgrid(np.arange(2, 11), np.arange(2, 11))
    z = np.where(u < 7, 2.0, 5.0)
    rays = np.stack([(u + 0.5 - 8) / 8, (v + 0.5 - 8) / 8, np.ones_like(z)], axis=-1)
    depth_points = (rays * z[..., None]).reshape(-1, 3)
    # A background return sharing a pixel and an isolated hit outside the measured surface.
    depth_points = np.vstack([depth_points, depth_points[0] * 2, [1.625, 1.625, 2.0]])
    c2w = np.eye(4)
    c2w[:3, :3] = [[0, 0, 1], [1, 0, 0], [0, 1, 0]]
    c2w[:3, 3] = [10, 8, 4]
    world = depth_points @ c2w[:3, :3].T + c2w[:3, 3]
    depth = project_tls_depth(world.astype(np.float32), c2w, 16, 16, fov, fov)

    assert depth[2, 2] == depth[5, 6] == 2.0
    assert depth[5, 7] == 5.0
    assert np.isnan(depth[14, 14])
    assert np.isnan(depth[0, 0])


def test_tls_depth_audit_distinguishes_floaters_from_missing_surfaces() -> None:
    reference = np.array([[3.0, 2.0, np.nan, 4.0]])
    rendered = np.array([[0.24, 2.0, 0.21, 4.0]])
    alpha = np.array([[1.0, 0.95, 0.99, 0.1]])
    summary = summarize_render_depth(reference, rendered, alpha)
    assert summary["tls_rays"] == 3
    assert summary["missing_2dgs_rays"] == 1
    assert summary["early_2dgs_rays_gt_0p10m"] == 1
    assert summary["signed_median_m"] == pytest.approx(-1.38)


def test_audit_samples_tls_slope_with_legacy_zero_height_waypoints(tmp_path: Path) -> None:
    pytest.importorskip("imageio")
    write_png_u16(tmp_path / "ground.png", np.array([[0, 65535], [0, 65535]], dtype=np.uint16))
    sample = load_ground_height(tmp_path, {
        "hfield_file": "ground.png", "mujoco_size": [1.5, 1.0, 0.6, 0.1],
        "center_xy": [1.5, 0.0], "z_min_m": 0.2,
    })
    poses = build_s10_low_altitude_audit_poses(
        [0.0, 3.0, -1.0, 1.0],
        step_m=1.5,
        walkway_waypoints_xyz=[[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]],
        ground_height_at=sample,
    )[::3]
    np.testing.assert_allclose([p["ground_z_m"] for p in poses], [0.2, 0.5, 0.8])
    np.testing.assert_allclose([p["c2w_opencv"][2][3] for p in poses], [0.65, 0.95, 1.25])
    assert math.isnan(sample(3.5, 0.0))


def test_geometry_repair_replaces_color_and_depth_only_on_near_ground() -> None:
    tls = {
        "rgb": np.full((1, 5, 3), 87, dtype=np.uint8),
        "depth": np.array([[2.0, 2.0, 2.0, 10.0, 2.0]]),
        "ground": np.array([[True, True, False, True, True]]),
    }
    rgb = np.zeros_like(tls["rgb"])
    depth = np.array([[0.5, 2.03, 0.5, 0.5, 0.0]])
    alpha = np.array([[1.0, 1.0, 1.0, 1.0, 0.0]])
    near = tls["ground"] & (tls["depth"] <= 8.0)
    fixed_rgb, fixed_depth, fixed_alpha, counts, mask = _compare_background(
        tls, near, rgb, depth, alpha, 0.1
    )
    assert mask.tolist() == [[True, False, False, False, True]]
    np.testing.assert_array_equal(fixed_rgb[mask], tls["rgb"][mask])
    np.testing.assert_array_equal(fixed_rgb[~mask], rgb[~mask])
    np.testing.assert_allclose(fixed_depth, [[2.0, 2.03, 0.5, 0.5, 2.0]])
    np.testing.assert_allclose(fixed_alpha, [[1.0, 1.0, 1.0, 1.0, 1.0]])
    assert counts["gs_early_ground_pixels"] == 1
    assert counts["ground_replaced_pixels"] == 2


def test_ground_texture_uses_visible_training_photo_texels(tmp_path: Path) -> None:
    Image = pytest.importorskip("PIL.Image")
    camera = CameraModel(1, "PINHOLE", 64, 64, [40.0, 40.0, 31.0, 29.0])
    c2w = np.diag([1.0, -1.0, -1.0, 1.0])
    c2w[2, 3] = 2.0
    y, x = np.mgrid[-1.0:1.01:0.01, -1.0:1.01:0.01]
    floor = np.stack([x, y, np.zeros_like(x)], axis=-1).reshape(-1, 3)
    y, x = np.mgrid[-0.15:0.151:0.01, 0.18:0.421:0.01]
    occluder = np.stack([x, y, np.ones_like(x)], axis=-1).reshape(-1, 3)
    cloud = np.concatenate((floor, occluder)).astype(np.float32)
    (tmp_path / "tls").mkdir()
    np.save(tmp_path / "tls" / "cropped_local.npy", cloud)

    names = ["0000_holdout.png", "eval_0001.png", "train_0002.png"]
    frames = [FrameRecord(i, 1, name, c2w) for i, name in enumerate(names, start=1)]
    _write_colmap_text(tmp_path / "colmap/sparse/0", {1: camera}, frames, floor[:10])
    images = tmp_path / "images"
    images.mkdir()
    v, u = np.indices((camera.height, camera.width))
    photographed_rgb = np.stack([3 * u, 2 * v, np.full_like(u, 70)], axis=-1).astype(np.uint8)
    Image.fromarray(photographed_rgb).save(images / "train_0002.png")
    # Evaluation images are deliberately absent from the baker's input image directory.
    surface = GroundSurface(np.zeros((2, 2)), (-1.0, 1.0, -1.0, 1.0))
    texture, stats = build_ground_texture(tmp_path, surface, texel_size_m=0.10)
    assert stats["training_photos"] == stats["photos_with_texture_samples"] == 1

    path = tmp_path / "texture.npz"
    texture.save(path)
    texture = GroundTexture.load(path)
    rgb, visible = texture.project(
        np.full((1, 3), 2.0),
        np.ones((1, 3), dtype=bool),
        c2w,
        {"fx": 10 / 3, "fy": 10 / 3, "cx": 1.5, "cy": 0.5},
    )
    assert visible.tolist() == [[True, True, False]]
    np.testing.assert_array_equal(rgb[0, 1], photographed_rgb[29, 31])
    np.testing.assert_array_equal(rgb[0, 0], photographed_rgb[29, 19])


def test_textured_ground_tracks_holes_late_hits_and_aligned_detail() -> None:
    rgb = np.zeros((1, 6, 3), dtype=np.uint8)
    depth = np.array([[8.0, 2.5, 1.0, 2.01, 8.0, 8.0]])
    alpha = np.array([[0.08, 1.0, 1.0, 0.99, 0.08, 0.08]])
    ref_depth = np.full_like(depth, 2.0)
    near = np.array([[True, True, True, True, True, False]])
    photo = np.full_like(rgb, 100)
    covered = np.array([[True, True, True, True, False, True]])
    out_rgb, out_depth, out_alpha, counts, mask = _compare_background(
        {"depth": ref_depth}, near, rgb, depth, alpha, 0.10, (photo, covered)
    )

    assert mask.tolist() == [[True, True, False, False, False, False]]
    np.testing.assert_array_equal(out_depth, [[2.0, 2.0, 1.0, 2.01, 8.0, 8.0]])
    np.testing.assert_array_equal(out_alpha, [[1.0, 1.0, 1.0, 0.99, 0.08, 0.08]])
    np.testing.assert_array_equal(out_rgb[0, :, 0], [100, 100, 0, 65, 0, 0])
    assert counts["photo_ground_holes_filled"] == counts["photo_ground_late_hits_fixed"] == 1
    assert counts["photo_ground_detail_pixels"] == 1


def test_medium_alpha_ground_detail_requires_both_depths_and_photo_coverage() -> None:
    depth = np.array([[2.03, 2.03, 1.90, 2.03, 2.08, 2.03]])
    median = np.array([[2.01, 1.80, 2.01, 2.01, 2.01, np.nan]])
    tls = {"depth": np.full_like(depth, 2.0)}
    alpha = np.full_like(depth, 0.8)
    rgb = np.zeros((1, 6, 3), dtype=np.uint8)
    near = np.ones_like(depth, dtype=bool)
    photo = np.full_like(rgb, 100)
    covered = np.array([[True, True, True, False, True, True]])
    fixed, depth_out, alpha_out, metrics, repair_mask = _compare_background(
        tls, near, rgb, depth, alpha, 0.10, (photo, covered), median_depth=median,
    )
    np.testing.assert_array_equal(fixed[0, :, 0], [55, 0, 0, 0, 0, 0])
    np.testing.assert_array_equal(depth_out, depth)
    np.testing.assert_array_equal(alpha_out, alpha)
    assert not repair_mask.any()
    assert metrics["photo_ground_dual_depth_detail_pixels"] == 1


def test_default_data_root_layout_a(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("WM_DATA_ROOT", raising=False)
    mgr = DataRootManager()
    assert mgr.root == (REPO_ROOT.parent / "data").resolve()


def test_external_hfield_mujoco_smoke_if_installed(tmp_path: Path) -> None:
    """Live MuJoCo integration smoke on synthetic Oxford hfield + boxes (runs if mujoco+assets exist)."""
    mujoco = pytest.importorskip("mujoco")
    pytest.importorskip("onnxruntime")
    s10_xml = REPO_ROOT / "third_party/repos/deep_robotics_model/S10/mjcf/S10.xml"
    policy = REPO_ROOT / "third_party/repos/sdk_deploy/src/S10_sdk_deploy/policy/policy.onnx"
    if not (s10_xml.exists() and policy.exists()):
        pytest.skip("Official S10 MJCF/policy not checked out in third_party/repos/")

    from wf.integrations.deeprobotics_s10 import worker as s10_worker
    from wf.integrations.deeprobotics_s10.ext.s10_campus_cfg import load_s10_sensor_config

    src_dir = _make_synthetic_oxford_source(tmp_path / "oxford_src")
    data_root = DataRootManager(tmp_path / "data_root")
    data_root.init_layout()
    reg = discover_all_ops()

    raw_rec = reg.get("native.ingest.oxford_spires").run(
        {},
        ExecutionContext(
            run_id="mj_ox",
            step_id="ingest",
            data_root=data_root,
            run_dir=data_root.run_dir("mj_ox"),
            params={"source_dir": str(src_dir), "scene_id": "keble_mj"},
            config_hash="mjox0001",
        ),
    )[ArtifactKind.RAW_CAPTURE]
    scene_rec = reg.get("native.scene.tls_terrain").run(
        {ArtifactKind.RAW_CAPTURE: raw_rec},
        ExecutionContext(
            run_id="mj_ox",
            step_id="scene",
            data_root=data_root,
            run_dir=data_root.run_dir("mj_ox"),
            params={"scene_id": "keble_mj"},
            config_hash="mjox0002",
        ),
    )[ArtifactKind.SCENE_ASSET]

    sg = json.loads((scene_rec.path / "scene_graph.json").read_text(encoding="utf-8"))
    cfg = load_s10_sensor_config(REPO_ROOT / "configs/robots/lynx_s10.yaml")
    model, preset, spawn_xyz, spawn_yaw, _ = s10_worker._load_mujoco_s10_model(
        sg, cfg, (160, 120), scene_dir=scene_rec.path
    )
    assert preset == "external_scene"
    assert model.nhfield == 1
    assert spawn_xyz[2] > 0.3
    assert abs(spawn_yaw) < 1e-6

    # Step 20 physics ticks to confirm stable ground contact on the external hfield
    data = mujoco.MjData(model)
    data.qpos[0:3] = list(spawn_xyz)
    mujoco.mj_forward(model, data)
    for _ in range(20):
        mujoco.mj_step(model, data)
    assert np.isfinite(data.qpos).all()

    # Keep unused helper references checked
    t_lw, info = compute_local_walkway_transform(np.array([[0.0, 0.0, 1.5], [4.0, 0.0, 1.5]]), np.array([[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [0.0, 2.0, 0.0], [4.0, 2.0, 0.0]]))
    assert t_lw.shape == (4, 4) and "T_local_world" in info
    hf_spec = build_hfield_and_boxes_from_cloud(np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [2.0, 2.0, 0.1]]), tmp_path / "hf_unit")
    assert (tmp_path / "hf_unit" / hf_spec["hfield_file"]).exists()


def test_gt_tum_sim3_alignment_and_unaligned_guard(tmp_path: Path) -> None:
    """Verify unscaled/rotated COLMAP poses align to TLS meters via gt-tum.txt (Sim(3))."""
    ts0, cam0 = extract_timestamp_and_cam(
        "images_train_eval/alphasense_driver_ros_cam1_debayered_image_compressed/train_1710248123.492273234.jpg"
    )
    assert ts0 is not None and abs(ts0 - 1710248123.4922732) < 1e-4
    assert cam0 == "cam1"

    # Build a 25 m curved GT trajectory in TLS meters + write gt-tum.txt
    tum_lines = ["# timestamp tx ty tz qx qy qz qw"]
    t0 = 1710248100.0
    theta = math.radians(42.0)
    r_col_to_gt = np.array(
        [[math.cos(theta), -math.sin(theta), 0.0], [math.sin(theta), math.cos(theta), 0.0], [0.0, 0.0, 1.0]]
    )
    scale_col_to_gt = 12.5  # mimics raw COLMAP radius ~2.4 vs ~30 m courtyard
    t_col_to_gt = np.array([15.0, -8.0, 2.0])

    # Inverse Sim(3): gt -> raw COLMAP
    r_gt_to_col = r_col_to_gt.T
    frames_colmap: list[FrameRecord] = []
    gt_pts_check: list[np.ndarray] = []
    for i in range(25):
        ts = t0 + i * 0.2
        p_base = np.array([float(i), 0.15 * math.sin(i * 0.25), 1.5], dtype=np.float64)
        tum_lines.append(f"{ts:.9f} {p_base[0]:.6f} {p_base[1]:.6f} {p_base[2]:.6f} 0 0 0 1")
        # Construct raw COLMAP frame corresponding to cam0 at this timestamp
        c2w_gt = np.eye(4, dtype=np.float64)
        c2w_gt[:3, 3] = p_base
        c2w_col = np.eye(4, dtype=np.float64)
        c2w_col[:3, :3] = r_gt_to_col @ c2w_gt[:3, :3]
        c2w_col[:3, 3] = (r_gt_to_col @ (p_base - t_col_to_gt)) / scale_col_to_gt
        frames_colmap.append(
            FrameRecord(
                image_id=i + 1,
                camera_id=1,
                rel_path=f"alphasense_driver_ros_cam0_debayered_image_compressed/train_{ts:.9f}.jpg",
                c2w_opencv=c2w_col,
                split="train",
            )
        )
        gt_pts_check.append(p_base)

    tum_path = tmp_path / "gt-tum.txt"
    tum_path.write_text("\n".join(tum_lines) + "\n", encoding="utf-8")
    tum_ts, tum_pos, tum_rot = read_tum_trajectory(tum_path)
    assert len(tum_ts) == 25

    pts3d_col = np.array([[0.1, 0.2, 0.0], [0.5, -0.3, 0.1]], dtype=np.float64)
    aligned_frames, aligned_pts, sim3_info = align_frames_to_gt_tum(
        frames_colmap, tum_ts, tum_pos, tum_rot, points3d_xyz=pts3d_col
    )
    assert sim3_info["aligned_to_gt_tum"] is True
    assert abs(sim3_info["sim3_scale"] - scale_col_to_gt) < 1e-3
    assert sim3_info["sim3_rmse_m"] < 0.02
    assert aligned_pts is not None and aligned_pts.shape == (2, 3)

    # Verify projection invariance: camera-frame ray direction of points3D is unchanged
    p_cam_before = frames_colmap[5].c2w_opencv[:3, :3].T @ (pts3d_col[0] - frames_colmap[5].c2w_opencv[:3, 3])
    p_cam_after = aligned_frames[5].c2w_opencv[:3, :3].T @ (aligned_pts[0] - aligned_frames[5].c2w_opencv[:3, 3])
    np.testing.assert_allclose(p_cam_after / scale_col_to_gt, p_cam_before, atol=1e-3)

    # Verify unaligned ingest without gt-tum.txt fails loudly rather than writing corrupted points3D.txt
    src_dir = _make_synthetic_oxford_source(tmp_path / "unaligned_src")
    # Shift TLS cloud 500 m away so cameras & TLS do not overlap
    pts_far = read_pcd_xyz(src_dir / "gt_cloud_merged.pcd") + np.array([500.0, 500.0, 0.0], dtype=np.float32)
    write_binary_pcd_xyz(src_dir / "gt_cloud_merged.pcd", pts_far)
    data_root = DataRootManager(tmp_path / "unaligned_root")
    data_root.init_layout()
    ingest_op = discover_all_ops().get("native.ingest.oxford_spires")
    with pytest.raises(RuntimeError, match="does not overlap gt_cloud_merged.pcd"):
        ingest_op.run(
            {},
            ExecutionContext(
                run_id="unaligned_err",
                step_id="ingest",
                data_root=data_root,
                run_dir=data_root.run_dir("unaligned_err"),
                params={"source_dir": str(src_dir), "scene_id": "bad"},
                config_hash="bad00001",
            ),
        )


def test_contiguous_walkway_selector_and_alpha_zbuffer() -> None:
    """Verify 20m contiguous 3-cam walkway selection, alpha-gated Z-buffer, and centerline audit."""
    frames: list[FrameRecord] = []
    t0 = 1710248200.0
    fid = 1
    # 60 m trajectory (0..40 m straight along +X, then sharp 90-deg turn along +Y)
    for step in range(120):
        ts = t0 + step * 0.25
        s = step * 0.5
        x, y = (s, 0.0) if s <= 40.0 else (40.0, s - 40.0)
        for cam_i in range(3):
            c2w = np.eye(4, dtype=np.float64)
            c2w[:3, 3] = [x, y, 1.5]
            frames.append(
                FrameRecord(
                    image_id=fid,
                    camera_id=cam_i + 1,
                    rel_path=f"cam{cam_i}/train_{ts + cam_i * 0.001:.6f}.jpg",
                    c2w_opencv=c2w,
                    split="train",
                )
            )
            fid += 1

    # Shuffle frames to mimic arbitrary COLMAP images.bin order
    rng = np.random.default_rng(42)
    shuffled = [frames[i] for i in rng.permutation(len(frames))]
    selected, winfo = select_walkway_frames(shuffled, max_frames=90, walkway_length_m=20.0)
    assert len(selected) == 90
    assert winfo["strategy"] == "contiguous_walkway_auto_straightest"
    assert 18.0 <= winfo["selected_arc_m"] <= 22.0
    assert winfo["selected_chord_m"] >= 18.0  # picked straight section, not the 90-deg corner
    assert winfo["camera_counts"]["cam0"] == 30
    assert winfo["camera_counts"]["cam1"] == 30
    assert winfo["camera_counts"]["cam2"] == 30

    # Alpha-gated Z-buffer: low-alpha floater at 0.8 m must NOT occlude robot at 2.0 m
    fg_rgb = np.full((8, 8, 3), [255, 0, 0], dtype=np.uint8)
    bg_rgb = np.full((8, 8, 3), [0, 0, 255], dtype=np.uint8)
    fg_d = np.full((8, 8), 2.0, dtype=np.float32)
    bg_d = np.full((8, 8), 0.8, dtype=np.float32)
    bg_a = np.full((8, 8), 0.15, dtype=np.float32)  # translucent floater
    bg_a[:, 4:] = 0.95  # opaque wall on right half
    comp = zbuffer_composite_frame(fg_rgb, fg_d, bg_rgb, bg_d, bg_alpha=bg_a, min_bg_alpha=0.5)
    assert tuple(comp[4, 2]) == (255, 0, 0)  # robot visible through translucent floater
    assert tuple(comp[4, 6]) == (0, 0, 255)  # robot occluded behind opaque closer wall

    # Centerline-following low-alt audit poses
    wps = [[0.0, 0.0, 0.0], [3.0, 0.5, 0.05], [6.0, 1.5, 0.10]]
    poses = build_s10_low_altitude_audit_poses(
        [-2.0, 8.0, -2.0, 4.0],
        ground_z_m=0.0,
        camera_height_m=0.45,
        step_m=2.0,
        walkway_waypoints_xyz=wps,
    )
    assert len(poses) >= 9
    assert poses[0]["name"].startswith("audit_00_s0.0m_")
    c2w_last = np.asarray(poses[-1]["c2w_opencv"])
    assert c2w_last[1, 3] > 0.5  # followed the curved +Y centerline instead of staying on y=0


def test_spawn_offset_and_conda_auto_discovery(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify origin_offset_m insets spawn inside walkway & SubprocessIntegrationOperator auto-finds conda."""
    cam_pos = np.array([[float(i), 0.0, 1.5] for i in range(21)], dtype=np.float64)
    tls_pts = np.array(
        [[float(x), float(y), 0.0] for x in range(-2, 23, 2) for y in range(-3, 4, 2)],
        dtype=np.float64,
    )
    t_lw, info = compute_local_walkway_transform(cam_pos, tls_pts, origin_offset_m=4.5)
    assert abs(info["origin_world"][0] - 5.0) < 1e-6  # first waypoint >= 4.5 m is x=5.0
    cam_local = (cam_pos @ t_lw[:3, :3].T) + t_lw[:3, 3]
    assert cam_local[0, 0] < -4.0  # observed cameras exist well behind S10 & third_person (-2 m)
    assert cam_local[-1, 0] > 14.0  # long straight runway ahead of S10

    # Auto-discovery of isolated conda python without needing WF_ENV_CMD_GS2D export
    fake_conda = tmp_path / "miniconda3"
    fake_py = fake_conda / "envs" / "gs2d" / "bin" / "python"
    fake_py.parent.mkdir(parents=True, exist_ok=True)
    fake_py.write_text("#!/bin/sh\n", encoding="utf-8")
    monkeypatch.delenv("WF_ENV_CMD_GS2D", raising=False)
    monkeypatch.setenv("CONDA_PREFIX", str(fake_conda / "envs" / "world"))
    gs2d_op = discover_all_ops().get("gs2d.reconstruct")
    resolved = gs2d_op.resolve_python_executable("gs2d")
    assert resolved == [str(fake_py)]


def test_forward_spin360_reverse_profile_and_visual_texture_capture(tmp_path: Path) -> None:
    """Verify 20s forward -> 360 deg turn -> reverse profile & visual-run ground texture source."""
    profile_name = "courtyard_forward_spin360_reverse"
    assert profile_name in DEFAULT_COMMAND_PROFILES
    segments = DEFAULT_COMMAND_PROFILES[profile_name]
    total_duration = sum(seg.duration_s for seg in segments)
    assert total_duration == pytest.approx(20.0)
    total_yaw_rad = sum(seg.duration_s * seg.wz for seg in segments)
    assert total_yaw_rad >= 2.0 * math.pi  # full 360 deg commanded spin

    assert sample_command_at_time(profile_name, 0.2).tolist() == [0.0, 0.0, 0.0]
    fwd = sample_command_at_time(profile_name, 2.5)
    assert fwd[0] > 0.5 and fwd[2] == 0.0
    assert sample_command_at_time(profile_name, 5.2).tolist() == [0.0, 0.0, 0.0]
    spin = sample_command_at_time(profile_name, 9.5)
    assert spin[0] == 0.0 and spin[2] > 0.5
    assert sample_command_at_time(profile_name, 14.5).tolist() == [0.0, 0.0, 0.0]
    rev = sample_command_at_time(profile_name, 17.0)
    assert rev[0] < -0.4 and rev[2] == 0.0
    assert sample_command_at_time(profile_name, 19.8).tolist() == [0.0, 0.0, 0.0]

    # When --visual-run is provided, ground texture baking prefers visual_scene's raw_capture_dir.
    base_scene = tmp_path / "base_scene"
    visual_scene = tmp_path / "visual_scene"
    base_scene.mkdir()
    visual_scene.mkdir()
    (base_scene / "scene_graph.json").write_text(
        json.dumps({"extra": {"collision_source": "tls_hfield", "raw_capture_dir": "/tmp/base_cap"}}),
        encoding="utf-8",
    )
    (visual_scene / "scene_graph.json").write_text(
        json.dumps({"extra": {"collision_source": "tls_hfield", "raw_capture_dir": "/tmp/side_cap"}}),
        encoding="utf-8",
    )
    assert _ground_texture_capture_dir(base_scene, base_scene) == Path("/tmp/base_cap")
    assert _ground_texture_capture_dir(base_scene, visual_scene) == Path("/tmp/side_cap")

    # Falls back to base_scene if visual_scene lacks raw_capture_dir.
    (visual_scene / "scene_graph.json").write_text(
        json.dumps({"extra": {"collision_source": "tls_hfield"}}),
        encoding="utf-8",
    )
    assert _ground_texture_capture_dir(base_scene, visual_scene) == Path("/tmp/base_cap")

    # Rejects non-TLS scenes.
    (base_scene / "scene_graph.json").write_text(
        json.dumps({"extra": {"collision_source": "gs2d_tsdf", "raw_capture_dir": "/tmp/base_cap"}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="TLS scene"):
        _ground_texture_capture_dir(base_scene, visual_scene)
