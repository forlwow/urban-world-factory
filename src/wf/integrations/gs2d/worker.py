"""Isolated GPU worker for 2DGS reconstruction, low-altitude audit & depth-composited Demo.

Runs inside ``envs/gs2d`` on a single RTX 4090 (24 GB VRAM) via subprocess
invocation from ``wf.integrations.gs2d.op``. Pure-NumPy utility functions
(``zbuffer_composite_frame``, ``build_s10_low_altitude_audit_poses``,
``compute_tls_vs_cloud_elevation_metrics``) are directly importable for CPU tests.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

from wf.core.artifacts import (
    ArtifactKind,
    ArtifactMeta,
    ArtifactRecord,
    SceneGraphContract,
)
from wf.core.storage import DataRootManager, write_json
from wf.native.oxford_spires_ingest import build_hfield_and_boxes_from_cloud

REPO_ROOT = Path(__file__).resolve().parents[4]


# =============================================================================
# Pure-NumPy Geometry & Z-Buffer Compositing Helpers (CPU-testable)
# =============================================================================

def zbuffer_composite_frame(
    fg_rgb: np.ndarray,
    fg_depth: np.ndarray,
    bg_rgb: np.ndarray,
    bg_depth: np.ndarray | None = None,
    min_fg_depth_m: float = 0.05,
    max_fg_depth_m: float = 45.0,
    depth_bias_m: float = 0.02,
) -> np.ndarray:
    """Composite a MuJoCo robot-only foreground pass onto a 2DGS background using metric depth.

    Args:
        fg_rgb: ``[H, W, 3]`` uint8 robot-only RGB from MuJoCo (``geomgroup[2]``).
        fg_depth: ``[H, W]`` float metric depth of the robot pass (background >= 50 m).
        bg_rgb: ``[H, W, 3]`` uint8 2DGS rendered background RGB at the identical pose & K.
        bg_depth: Optional ``[H, W]`` float 2DGS rendered metric depth. If omitted,
            all valid robot foreground pixels occlude the background.
        min_fg_depth_m: Near clip for valid robot pixels.
        max_fg_depth_m: Far clip separating robot silhouette from empty MuJoCo background.
        depth_bias_m: Small tolerance so wheels touching the ground are never z-fought out.

    Returns:
        ``[H, W, 3]`` uint8 composited RGB frame.
    """
    fg_rgb = np.asarray(fg_rgb, dtype=np.uint8)
    bg_rgb = np.asarray(bg_rgb, dtype=np.uint8)
    fg_d = np.asarray(fg_depth, dtype=np.float32)

    valid_fg = np.isfinite(fg_d) & (fg_d > min_fg_depth_m) & (fg_d < max_fg_depth_m)
    if bg_depth is not None:
        bg_d = np.asarray(bg_depth, dtype=np.float32)
        bg_valid = np.isfinite(bg_d) & (bg_d > 0.05)
        fg_wins = valid_fg & ((~bg_valid) | (fg_d <= bg_d + depth_bias_m))
    else:
        fg_wins = valid_fg

    out = bg_rgb.copy()
    out[fg_wins] = fg_rgb[fg_wins]
    return out


def build_s10_low_altitude_audit_poses(
    bounds_xy: list[float],
    ground_z_m: float = 0.0,
    camera_height_m: float = 0.45,
    step_m: float = 1.0,
    max_length_m: float = 8.0,
) -> list[dict[str, Any]]:
    """Generate S10-height (0.45 m) OpenCV ``c2w`` audit poses along the local +X walkway.

    Used right after 2DGS training (before fixing the robot trajectory) to inspect
    ground / wall-corner artifact severity from the robot's true low viewpoint.
    """
    x_min, x_max, y_min, y_max = [float(v) for v in bounds_xy]
    x_start = max(0.0, x_min + 0.5)
    x_end = min(x_start + max_length_m, x_max - 0.5)
    y_mid = float(np.clip(0.0, y_min + 0.5, y_max - 0.5))
    z_cam = ground_z_m + camera_height_m

    # OpenCV camera frame (+X right, +Y down, +Z forward)
    def _look_yaw(yaw_rad: float, pitch_down_deg: float = 5.0) -> np.ndarray:
        cy, sy = math.cos(yaw_rad), math.sin(yaw_rad)
        # Forward in world (+Z_cam), right (+X_cam), down (+Y_cam)
        fwd0 = np.array([cy, sy, 0.0], dtype=np.float64)
        right = np.array([sy, -cy, 0.0], dtype=np.float64)
        p = math.radians(pitch_down_deg)
        fwd = math.cos(p) * fwd0 + math.sin(p) * np.array([0.0, 0.0, -1.0])
        down = np.cross(fwd, right)
        down = down / max(float(np.linalg.norm(down)), 1e-12)
        return np.column_stack([right, down, fwd])

    poses: list[dict[str, Any]] = []
    xs = np.arange(x_start, max(x_start + 0.1, x_end) + 1e-6, max(step_m, 0.25))
    for idx, x_val in enumerate(xs):
        for view_name, yaw_deg in (("front", 0.0), ("left_35", 35.0), ("right_35", -35.0)):
            c2w = np.eye(4, dtype=np.float64)
            c2w[:3, :3] = _look_yaw(math.radians(yaw_deg))
            c2w[:3, 3] = [float(x_val), y_mid, z_cam]
            poses.append(
                {
                    "name": f"audit_{idx:02d}_x{x_val:.1f}m_{view_name}",
                    "c2w_opencv": c2w.tolist(),
                }
            )
    return poses


def compute_tls_vs_cloud_elevation_metrics(
    tls_xyz: np.ndarray,
    recon_xyz: np.ndarray,
    cell_m: float = 0.10,
) -> dict[str, float]:
    """Compare ground elevation (10th-percentile z per XY cell) between TLS and 2DGS mesh."""
    tls = np.asarray(tls_xyz, dtype=np.float64)
    rec = np.asarray(recon_xyz, dtype=np.float64)
    if len(tls) == 0 or len(rec) == 0:
        return {"overlap_cells": 0.0, "mae_m": float("nan"), "p95_m": float("nan"), "rmse_m": float("nan")}

    def _cell_min_z(pts: np.ndarray) -> dict[tuple[int, int], float]:
        ix = np.floor(pts[:, 0] / cell_m).astype(np.int64)
        iy = np.floor(pts[:, 1] / cell_m).astype(np.int64)
        out: dict[tuple[int, int], float] = {}
        for cx, cy, z in zip(ix.tolist(), iy.tolist(), pts[:, 2].tolist(), strict=True):
            key = (cx, cy)
            if key not in out or z < out[key]:
                out[key] = z
        return out

    g_tls = _cell_min_z(tls)
    g_rec = _cell_min_z(rec)
    common = set(g_tls.keys()) & set(g_rec.keys())
    if not common:
        return {"overlap_cells": 0.0, "mae_m": float("nan"), "p95_m": float("nan"), "rmse_m": float("nan")}

    diffs = np.array([abs(g_tls[k] - g_rec[k]) for k in common], dtype=np.float64)
    return {
        "overlap_cells": float(len(common)),
        "mae_m": round(float(np.mean(diffs)), 4),
        "p95_m": round(float(np.percentile(diffs, 95)), 4),
        "rmse_m": round(float(np.sqrt(np.mean(diffs * diffs))), 4),
    }


# =============================================================================
# 2DGS GPU Rendering Helpers (invoked inside envs/gs2d on RTX 4090)
# =============================================================================

def _render_gs2d_views(
    gs2d_repo: Path,
    model_dir: Path,
    iteration: int,
    poses_c2w: list[np.ndarray],
    intrinsics: dict[str, float],
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Render RGB (uint8) + expected metric depth (float32) from a trained 2DGS model."""
    sys.path.insert(0, str(gs2d_repo))
    import torch
    from gaussian_renderer import render as gs2d_render
    from scene.cameras import MiniCam
    from scene.gaussian_model import GaussianModel

    class _PipeCfg:
        convert_SHs_python = False
        compute_cov3D_python = False
        depth_ratio = 0.0
        debug = False

    ply_path = model_dir / "point_cloud" / f"iteration_{iteration}" / "point_cloud.ply"
    if not ply_path.exists():
        raise FileNotFoundError(f"Trained 2DGS splat missing at {ply_path}")

    gaussians = GaussianModel(sh_degree=3)
    gaussians.load_ply(str(ply_path))
    bg = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32, device="cuda")
    pipe = _PipeCfg()

    w = int(round(intrinsics["width"]))
    h = int(round(intrinsics["height"]))
    fx = float(intrinsics["fx"])
    fy = float(intrinsics["fy"])
    fovx = 2.0 * math.atan(0.5 * w / max(fx, 1e-6))
    fovy = 2.0 * math.atan(0.5 * h / max(fy, 1e-6))
    znear, zfar = 0.05, 100.0

    def _proj_mat() -> torch.Tensor:
        th = math.tan(fovy * 0.5)
        tw = math.tan(fovx * 0.5)
        p = torch.zeros((4, 4), dtype=torch.float32, device="cuda")
        p[0, 0] = 1.0 / tw
        p[1, 1] = 1.0 / th
        p[2, 2] = zfar / (zfar - znear)
        p[2, 3] = -(zfar * znear) / (zfar - znear)
        p[3, 2] = 1.0
        return p

    proj = _proj_mat()
    rgbs: list[np.ndarray] = []
    depths: list[np.ndarray] = []
    with torch.no_grad():
        for c2w in poses_c2w:
            w2c = np.linalg.inv(np.asarray(c2w, dtype=np.float64))
            w2c_t = torch.tensor(w2c.T, dtype=torch.float32, device="cuda")
            full_proj = w2c_t @ proj.T
            cam = MiniCam(w, h, fovy, fovx, znear, zfar, w2c_t, full_proj)
            out = gs2d_render(cam, gaussians, pipe, bg)
            rgb = (out["render"].clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy() * 255.0).astype(np.uint8)
            depth_tensor = out.get("surf_depth", out.get("rend_dist"))
            if depth_tensor is not None:
                depth = depth_tensor.squeeze(0).detach().cpu().numpy().astype(np.float32)
            else:
                depth = np.full((h, w), 50.0, dtype=np.float32)
            rgbs.append(rgb)
            depths.append(depth)
    return rgbs, depths


def _run_gs2d_reconstruct(req: dict[str, Any]) -> None:
    """Execute ``gs2d.reconstruct`` on a single RTX 4090."""
    data_root = DataRootManager(req["data_root"])
    params = req.get("params", {})
    raw_dir = Path(req["inputs"][ArtifactKind.RAW_CAPTURE.value])
    raw_rec = ArtifactRecord.from_dir(raw_dir)
    scene_id = str(params.get("scene_id") or raw_rec.meta.summary.get("scene_id", "oxford_keble_04"))

    gs2d_repo = (REPO_ROOT / "third_party/repos/gs2d").resolve()
    if not (gs2d_repo / "train.py").exists():
        raise FileNotFoundError(
            f"2DGS repo missing at {gs2d_repo}. Run: bash envs/gs2d/setup_4090_env.sh"
        )

    out_dir = data_root.artifact_path(
        kind=ArtifactKind.SCENE_ASSET,
        name=scene_id,
        op_name=req["op_name"],
        short_hash=req.get("config_hash") or "gs2d01",
    )
    vis_dir = out_dir / "visual"
    phys_dir = out_dir / "physics"
    model_dir = vis_dir / "gs2d_model"
    vis_dir.mkdir(parents=True, exist_ok=True)
    phys_dir.mkdir(parents=True, exist_ok=True)

    iterations = int(params.get("iterations", 15000))
    resolution_scale = int(params.get("resolution_scale", 2))
    collision_source = str(params.get("collision_source", "tls_hfield"))  # "tls_hfield" | "gs2d_tsdf"

    # 1. Train 2DGS on the metric, undistorted pinhole COLMAP folder inside RawCapture
    splat_src = model_dir / "point_cloud" / f"iteration_{iterations}" / "point_cloud.ply"
    if splat_src.exists() and splat_src.stat().st_size > 0:
        print(f"[RESUME] Found existing 2DGS model at {splat_src}; skipping train.py")
    else:
        train_cmd = [
            sys.executable,
            str(gs2d_repo / "train.py"),
            "-s",
            str(raw_dir / "colmap"),
            "-i",
            str(raw_dir / "images"),
            "-m",
            str(model_dir),
            "-r",
            str(resolution_scale),
            "--iterations",
            str(iterations),
            "--eval",
            "--port",
            str(int(params.get("gui_port", 6099))),
        ]
        subprocess.run(train_cmd, check=True)

    # 2. Extract 2DGS TSDF mesh + render held-out evaluation views
    render_cmd = [
        sys.executable,
        str(gs2d_repo / "render.py"),
        "-m",
        str(model_dir),
        "--iteration",
        str(iterations),
        "--skip_train",
        "--mesh_res",
        str(int(params.get("mesh_res", 512))),
        "--depth_trunc",
        str(float(params.get("depth_trunc_m", 12.0))),
    ]
    subprocess.run(render_cmd, check=True)

    # Copy canonical splat.ply
    splat_src = model_dir / "point_cloud" / f"iteration_{iterations}" / "point_cloud.ply"
    if splat_src.exists():
        shutil.copy2(splat_src, vis_dir / "splat.ply")

    # 3. Copy TLS hfield baseline & compare against 2DGS extracted mesh vertices (if present)
    src_tls = raw_dir / "tls"
    tls_spec = json.loads((src_tls / "terrain_spec.json").read_text(encoding="utf-8"))
    shutil.copy2(src_tls / tls_spec["hfield_file"], phys_dir / tls_spec["hfield_file"])
    shutil.copy2(src_tls / "terrain_spec.json", phys_dir / "terrain_spec_tls.json")
    if (raw_dir / "alignment.json").exists():
        shutil.copy2(raw_dir / "alignment.json", out_dir / "alignment.json")

    geom_metrics: dict[str, Any] = {"collision_source_active": collision_source}
    fuse_ply = model_dir / "train" / f"ours_{iterations}" / "fuse_post.ply"
    if fuse_ply.exists():
        shutil.copy2(fuse_ply, phys_dir / "collision_2dgs.ply")
        try:
            from plyfile import PlyData

            ply = PlyData.read(str(fuse_ply))
            v = ply["vertex"]
            mesh_xyz = np.column_stack([v["x"], v["y"], v["z"]]).astype(np.float32)
            tls_xyz = np.load(src_tls / "cropped_local.npy")
            geom_metrics["tls_vs_2dgs_ground"] = compute_tls_vs_cloud_elevation_metrics(tls_xyz, mesh_xyz)
            gs2d_phys_dir = phys_dir / "gs2d_hfield"
            build_hfield_and_boxes_from_cloud(mesh_xyz, out_dir=gs2d_phys_dir)
        except Exception as exc:
            geom_metrics["gs2d_mesh_compare_error"] = str(exc)

    # Select active MuJoCo terrain_spec.json (TLS baseline vs 2DGS comparison)
    if collision_source == "gs2d_tsdf" and (phys_dir / "gs2d_hfield" / "terrain_spec.json").exists():
        active_spec_rel = "physics/gs2d_hfield/terrain_spec.json"
    else:
        shutil.copy2(phys_dir / "terrain_spec_tls.json", phys_dir / "terrain_spec.json")
        active_spec_rel = "physics/terrain_spec.json"

    # 4. Early S10 low-altitude (0.45 m) viewpoint audit BEFORE committing robot routes
    run_dir = Path(req["run_dir"])
    audit_dir = run_dir / "report" / "demos" / "low_alt_audit"
    audit_dir.mkdir(parents=True, exist_ok=True)
    audit_poses = build_s10_low_altitude_audit_poses(
        bounds_xy=tls_spec["bounds_xy"],
        ground_z_m=float(tls_spec["spawn_xyz"][2]) - 0.45,
        camera_height_m=float(params.get("audit_cam_height_m", 0.45)),
        step_m=float(params.get("audit_step_m", 1.5)),
    )
    audit_intr = {"width": 640.0, "height": 480.0, "fx": 360.0, "fy": 360.0, "cx": 320.0, "cy": 240.0}
    try:
        import imageio.v2 as imageio

        rgbs, _ = _render_gs2d_views(
            gs2d_repo,
            model_dir,
            iterations,
            [np.asarray(p["c2w_opencv"], dtype=np.float64) for p in audit_poses],
            audit_intr,
        )
        for p_info, rgb in zip(audit_poses, rgbs, strict=True):
            imageio.imwrite(audit_dir / f"{p_info['name']}.png", rgb)
        geom_metrics["low_alt_audit_images"] = len(rgbs)
    except Exception as exc:
        geom_metrics["low_alt_audit_error"] = str(exc)

    write_json(out_dir / "reconstruct_metrics.json", geom_metrics)

    bx0, bx1, by0, by1 = tls_spec["bounds_xy"]
    scene_graph = SceneGraphContract(
        scene_id=scene_id,
        bounds_xyz_min=[bx0, by0, float(tls_spec["z_min_m"]) - 0.5],
        bounds_xyz_max=[bx1, by1, float(tls_spec["z_max_m"]) + 4.0],
        visual_splat_relpath="visual/splat.ply",
        collision_mesh_relpath=f"physics/{tls_spec['hfield_file']}",
        terrain_preset="external_scene",
        extra={
            "collision_source": collision_source,
            "terrain_spec_relpath": active_spec_rel,
            "gs2d_model_relpath": "visual/gs2d_model",
            "gs2d_iteration": iterations,
            "raw_capture_dir": str(raw_dir),
        },
    )
    write_json(out_dir / "scene_graph.json", scene_graph.model_dump())

    rec = ArtifactRecord(
        kind=ArtifactKind.SCENE_ASSET,
        artifact_id=out_dir.name,
        path=out_dir,
        meta=ArtifactMeta(
            artifact_id=out_dir.name,
            kind=ArtifactKind.SCENE_ASSET,
            producer_op=req["op_name"],
            parent_artifacts=[raw_rec.artifact_id],
            config_hash=req.get("config_hash", ""),
            git_commit=req.get("git_commit", "unknown"),
            summary={
                "scene_id": scene_id,
                "iterations": iterations,
                "collision_source": collision_source,
                "low_alt_audit_dir": str(audit_dir),
                **{k: v for k, v in geom_metrics.items() if isinstance(v, (int, float, str))},
            },
        ),
    )
    rec.write_meta()
    write_json(Path(req["response_path"]), {"outputs": {ArtifactKind.SCENE_ASSET.value: str(out_dir)}})


def _run_gs2d_composite_demo(req: dict[str, Any]) -> None:
    """Execute ``gs2d.composite_demo``: render 2DGS backgrounds at S10 poses & Z-buffer composite."""
    import h5py
    import imageio.v2 as imageio

    data_root = DataRootManager(req["data_root"])
    scene_dir = Path(req["inputs"][ArtifactKind.SCENE_ASSET.value])
    ep_bundle_dir = Path(req["inputs"][ArtifactKind.ROLLOUT_EPISODE.value])
    scene_rec = ArtifactRecord.from_dir(scene_dir)
    ep_rec = ArtifactRecord.from_dir(ep_bundle_dir)
    scene_graph = json.loads((scene_dir / "scene_graph.json").read_text(encoding="utf-8"))

    gs2d_repo = (REPO_ROOT / "third_party/repos/gs2d").resolve()
    model_dir = scene_dir / str(scene_graph.get("extra", {}).get("gs2d_model_relpath", "visual/gs2d_model"))
    iteration = int(scene_graph.get("extra", {}).get("gs2d_iteration", 15000))

    run_dir = Path(req["run_dir"])
    demos_dir = run_dir / "report" / "demos"
    demos_dir.mkdir(parents=True, exist_ok=True)

    out_dir = data_root.artifact_path(
        kind=ArtifactKind.EVAL_RESULT,
        name=scene_graph.get("scene_id", "oxford_keble_04"),
        op_name=req["op_name"],
        short_hash=req.get("config_hash") or "comp01",
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    exported_videos: list[str] = []
    for ep_dir in sorted(p for p in ep_bundle_dir.iterdir() if p.is_dir() and (p / "telemetry.h5").exists()):
        meta = json.loads((ep_dir / "meta.json").read_text(encoding="utf-8"))
        fps = float(meta.get("fps", 10.0))
        intr_all = meta.get("extra", {}).get("camera_intrinsics", {})

        with h5py.File(ep_dir / "telemetry.h5", "r") as fh:
            tp_c2w = fh["cameras/third_person_c2w"][:]
            front_c2w = fh["cameras/cam_front_c2w"][:]
            fg_depth_tp = fh["sensors/fg_depth_third_person"][:]

        fg_reader = imageio.get_reader(str(ep_dir / "videos" / "third_person_fg.mp4"))
        fg_frames = [np.asarray(f, dtype=np.uint8) for f in fg_reader]
        fg_reader.close()

        bg_tp_rgbs, bg_tp_depths = _render_gs2d_views(
            gs2d_repo, model_dir, iteration, [m for m in tp_c2w], intr_all["third_person"]
        )
        bg_front_rgbs, _ = _render_gs2d_views(
            gs2d_repo, model_dir, iteration, [m for m in front_c2w], intr_all["cam_front"]
        )

        comp_tp: list[np.ndarray] = []
        side_by_side: list[np.ndarray] = []
        for fg_rgb, fg_d, bg_rgb, bg_d, front_rgb in zip(
            fg_frames, fg_depth_tp, bg_tp_rgbs, bg_tp_depths, bg_front_rgbs, strict=True
        ):
            merged = zbuffer_composite_frame(fg_rgb, fg_d, bg_rgb, bg_d)
            comp_tp.append(merged)
            side_by_side.append(np.concatenate([merged, front_rgb], axis=1))

        out_mp4 = demos_dir / f"{ep_dir.name}_gs2d_sync_demo.mp4"
        with imageio.get_writer(str(out_mp4), fps=fps, codec="libx264", quality=8, macro_block_size=1) as wr:
            for frame in side_by_side:
                wr.append_data(np.ascontiguousarray(frame))
        exported_videos.append(str(out_mp4))

    write_json(out_dir / "demo_manifest.json", {"videos": exported_videos})
    rec = ArtifactRecord(
        kind=ArtifactKind.EVAL_RESULT,
        artifact_id=out_dir.name,
        path=out_dir,
        meta=ArtifactMeta(
            artifact_id=out_dir.name,
            kind=ArtifactKind.EVAL_RESULT,
            producer_op=req["op_name"],
            parent_artifacts=[scene_rec.artifact_id, ep_rec.artifact_id],
            config_hash=req.get("config_hash", ""),
            git_commit=req.get("git_commit", "unknown"),
            summary={"num_demo_videos": len(exported_videos), "videos": exported_videos},
        ),
    )
    rec.write_meta()
    write_json(Path(req["response_path"]), {"outputs": {ArtifactKind.EVAL_RESULT.value: str(out_dir)}})


def main() -> None:
    parser = argparse.ArgumentParser(description="2DGS reconstruction & compositing GPU worker")
    parser.add_argument("--request", type=Path, required=True)
    args = parser.parse_args()

    req = json.loads(args.request.read_text(encoding="utf-8"))
    op_name = req["op_name"]
    if op_name == "gs2d.reconstruct":
        _run_gs2d_reconstruct(req)
    elif op_name == "gs2d.composite_demo":
        _run_gs2d_composite_demo(req)
    else:
        raise ValueError(f"Unsupported op_name for gs2d worker: {op_name}")


if __name__ == "__main__":
    main()
