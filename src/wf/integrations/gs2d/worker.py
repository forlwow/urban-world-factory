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
import os
import shutil
import subprocess
import sys
from collections.abc import Callable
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
from wf.integrations.gs2d.ground import load_ground_height
from wf.integrations.gs2d.rgb_supervision import rgb_edge_fraction
from wf.native.terrain_hfield import build_hfield_and_boxes_from_cloud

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
    bg_alpha: np.ndarray | None = None,
    min_bg_alpha: float = 0.5,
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
        bg_alpha: Optional ``[H, W]`` float 2DGS accumulated opacity in ``[0, 1]``. When
            provided, translucent floaters/sky (``alpha < min_bg_alpha``) cannot occlude the robot.
        min_bg_alpha: Minimum 2DGS background opacity required to occlude the foreground robot.

    Returns:
        ``[H, W, 3]`` uint8 composited RGB frame.
    """
    fg_rgb = np.asarray(fg_rgb, dtype=np.uint8)
    bg_rgb = np.asarray(bg_rgb, dtype=np.uint8)
    fg_wins = robot_visibility_mask(
        fg_depth, bg_depth, min_fg_depth_m, max_fg_depth_m, depth_bias_m, bg_alpha, min_bg_alpha
    )
    out = bg_rgb.copy()
    out[fg_wins] = fg_rgb[fg_wins]
    return out


def robot_visibility_mask(
    fg_depth: np.ndarray,
    bg_depth: np.ndarray | None = None,
    min_fg_depth_m: float = 0.05,
    max_fg_depth_m: float = 45.0,
    depth_bias_m: float = 0.02,
    bg_alpha: np.ndarray | None = None,
    min_bg_alpha: float = 0.5,
) -> np.ndarray:
    """Return the robot pixels selected by the compositor's depth rule."""
    fg_d = np.asarray(fg_depth, dtype=np.float32)

    valid_fg = np.isfinite(fg_d) & (fg_d > min_fg_depth_m) & (fg_d < max_fg_depth_m)
    if bg_depth is None:
        return valid_fg
    bg_d = np.asarray(bg_depth, dtype=np.float32)
    bg_valid = np.isfinite(bg_d) & (bg_d > 0.05)
    if bg_alpha is not None:
        bg_a = np.asarray(bg_alpha, dtype=np.float32)
        bg_valid &= np.isfinite(bg_a) & (bg_a >= min_bg_alpha)
    return valid_fg & ((~bg_valid) | (fg_d <= bg_d + depth_bias_m))


def build_s10_low_altitude_audit_poses(
    bounds_xy: list[float],
    ground_z_m: float = 0.0,
    camera_height_m: float = 0.45,
    step_m: float = 1.0,
    max_length_m: float = 8.0,
    walkway_waypoints_xyz: list[list[float]] | None = None,
    ground_height_at: Callable[[float, float], float] | None = None,
) -> list[dict[str, Any]]:
    """Generate S10-height (0.45 m) OpenCV ``c2w`` audit poses along the walkway centerline.

    Used right after 2DGS training (before fixing the robot trajectory) to inspect
    ground / wall-corner artifact severity from the robot's true low viewpoint.
    """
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
    if walkway_waypoints_xyz and len(walkway_waypoints_xyz) >= 2:
        wps = np.asarray(walkway_waypoints_xyz, dtype=np.float64)
        diffs = np.linalg.norm(np.diff(wps[:, :2], axis=0), axis=1)
        arc = np.concatenate([[0.0], np.cumsum(diffs)])
        total_len = min(float(arc[-1]), max_length_m)
        sample_s = np.arange(0.0, max(0.1, total_len) + 1e-6, max(step_m, 0.25))
        for idx, s_val in enumerate(sample_s):
            x_val = float(np.interp(s_val, arc, wps[:, 0]))
            y_val = float(np.interp(s_val, arc, wps[:, 1]))
            if ground_height_at is not None:
                z_g = ground_height_at(x_val, y_val)
            else:
                z_g = float(np.interp(s_val, arc, wps[:, 2])) if wps.shape[1] >= 3 else ground_z_m
            if not math.isfinite(z_g):
                continue
            s_next = min(float(arc[-1]), s_val + 0.5)
            s_prev = max(0.0, s_val - 0.5)
            dx = float(np.interp(s_next, arc, wps[:, 0]) - np.interp(s_prev, arc, wps[:, 0]))
            dy = float(np.interp(s_next, arc, wps[:, 1]) - np.interp(s_prev, arc, wps[:, 1]))
            base_yaw = math.atan2(dy, dx) if (dx * dx + dy * dy) > 1e-8 else 0.0
            for view_name, yaw_deg in (("front", 0.0), ("left_35", 35.0), ("right_35", -35.0)):
                c2w = np.eye(4, dtype=np.float64)
                c2w[:3, :3] = _look_yaw(base_yaw + math.radians(yaw_deg))
                c2w[:3, 3] = [x_val, y_val, z_g + camera_height_m]
                poses.append(
                    {
                        "name": f"audit_{idx:02d}_s{s_val:.1f}m_{view_name}",
                        "c2w_opencv": c2w.tolist(),
                        "ground_z_m": z_g,
                        "camera_clearance_m": camera_height_m,
                    }
                )
        return poses

    x_min, x_max, y_min, y_max = [float(v) for v in bounds_xy]
    x_start = max(0.0, x_min + 0.5)
    x_end = min(x_start + max_length_m, x_max - 0.5)
    y_mid = float(np.clip(0.0, y_min + 0.5, y_max - 0.5))
    xs = np.arange(x_start, max(x_start + 0.1, x_end) + 1e-6, max(step_m, 0.25))
    for idx, x_val in enumerate(xs):
        z_g = ground_height_at(float(x_val), y_mid) if ground_height_at is not None else ground_z_m
        if not math.isfinite(z_g):
            continue
        for view_name, yaw_deg in (("front", 0.0), ("left_35", 35.0), ("right_35", -35.0)):
            c2w = np.eye(4, dtype=np.float64)
            c2w[:3, :3] = _look_yaw(math.radians(yaw_deg))
            c2w[:3, 3] = [float(x_val), y_mid, z_g + camera_height_m]
            poses.append(
                {
                    "name": f"audit_{idx:02d}_x{x_val:.1f}m_{view_name}",
                    "c2w_opencv": c2w.tolist(),
                    "ground_z_m": z_g,
                    "camera_clearance_m": camera_height_m,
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

def make_gs2d_camera(
    camera_type: Any,
    c2w: np.ndarray,
    width: int,
    height: int,
    fx: float,
    fy: float,
) -> Any:
    """Build the upstream centered-pinhole camera from a metric OpenCV pose."""
    import torch

    fovx = 2.0 * math.atan(0.5 * width / fx)
    fovy = 2.0 * math.atan(0.5 * height / fy)
    znear, zfar = 0.05, 100.0
    projection = torch.tensor(
        [
            [2.0 * fx / width, 0.0, 0.0, 0.0],
            [0.0, 2.0 * fy / height, 0.0, 0.0],
            [0.0, 0.0, zfar / (zfar - znear), -(zfar * znear) / (zfar - znear)],
            [0.0, 0.0, 1.0, 0.0],
        ],
        dtype=torch.float32,
        device="cuda",
    )
    w2c = np.linalg.inv(np.asarray(c2w, dtype=np.float64))
    w2c_t = torch.tensor(w2c.T, dtype=torch.float32, device="cuda")
    return camera_type(width, height, fovy, fovx, znear, zfar, w2c_t, w2c_t @ projection.T)


def _render_gs2d_views(
    gs2d_repo: Path,
    model_dir: Path,
    iteration: int,
    poses_c2w: list[np.ndarray],
    intrinsics: dict[str, float],
    depth_ratio: float = 0.0,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """Render RGB, optical-axis depth in meters, and opacity from 2DGS."""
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
    pipe.depth_ratio = depth_ratio

    w, h = round(intrinsics["width"]), round(intrinsics["height"])
    fx, fy = intrinsics["fx"], intrinsics["fy"]
    rgbs: list[np.ndarray] = []
    depths: list[np.ndarray] = []
    alphas: list[np.ndarray] = []
    with torch.no_grad():
        for c2w in poses_c2w:
            cam = make_gs2d_camera(MiniCam, c2w, w, h, fx, fy)
            out = gs2d_render(cam, gaussians, pipe, bg)
            rgb = (out["render"].clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy() * 255.0).astype(np.uint8)
            if "surf_depth" not in out or "rend_alpha" not in out:
                raise RuntimeError("2DGS renderer must provide surf_depth and rend_alpha")
            depth = out["surf_depth"].squeeze(0).detach().cpu().numpy().astype(np.float32)
            alpha = out["rend_alpha"].squeeze(0).detach().cpu().numpy().astype(np.float32)
            rgbs.append(rgb)
            depths.append(depth)
            alphas.append(alpha)
    return rgbs, depths, alphas


def _export_test_view_checks(
    model_dir: Path,
    iteration: int,
    out_checks_dir: Path,
    max_pairs: int = 6,
) -> dict[str, Any]:
    """Compute held-out test PSNR and export side-by-side ``[GT | 2DGS Render]`` PNGs."""
    test_dir = model_dir / "test" / f"ours_{iteration}"
    gt_dir = test_dir / "gt"
    ren_dir = test_dir / "renders"
    if not (gt_dir.exists() and ren_dir.exists()):
        return {}
    try:
        import imageio.v2 as imageio
    except ImportError:
        return {}

    ren_files = sorted(ren_dir.glob("*.png"))
    psnrs: list[float] = []
    valid_pairs: list[tuple[Path, Path]] = []
    for rp in ren_files:
        gp = gt_dir / rp.name
        if not gp.exists():
            continue
        gt_img = np.asarray(imageio.imread(gp), dtype=np.float32) / 255.0
        ren_img = np.asarray(imageio.imread(rp), dtype=np.float32) / 255.0
        if gt_img.shape != ren_img.shape:
            continue
        mse = float(np.mean((gt_img - ren_img) ** 2))
        psnr = 20.0 * math.log10(1.0 / max(math.sqrt(mse), 1e-6))
        psnrs.append(psnr)
        valid_pairs.append((gp, rp))

    if not psnrs:
        return {}

    out_checks_dir.mkdir(parents=True, exist_ok=True)
    pick = np.linspace(0, len(valid_pairs) - 1, min(len(valid_pairs), max_pairs), dtype=np.int64)
    for out_i, p_idx in enumerate(pick.tolist()):
        gp, rp = valid_pairs[p_idx]
        gt_u8 = np.asarray(imageio.imread(gp), dtype=np.uint8)
        ren_u8 = np.asarray(imageio.imread(rp), dtype=np.uint8)
        side = np.concatenate([gt_u8, ren_u8], axis=1)
        imageio.imwrite(out_checks_dir / f"test_{out_i:02d}_gt_vs_render_{rp.stem}.png", side)

    return {
        "test_views_evaluated": len(psnrs),
        "test_psnr_mean_db": round(float(np.mean(psnrs)), 3),
        "test_psnr_median_db": round(float(np.median(psnrs)), 3),
    }


def write_low_altitude_audit(
    gs2d_repo: Path,
    model_dir: Path,
    iteration: int,
    terrain_spec_path: Path,
    output_dir: Path,
    camera_height_m: float = 0.45,
    step_m: float = 1.5,
    depth_report_path: Path | None = None,
) -> int:
    """Render route previews at a fixed height above the TLS terrain."""
    from imageio.v2 import imwrite

    spec = json.loads(terrain_spec_path.read_text(encoding="utf-8"))
    poses = build_s10_low_altitude_audit_poses(
        bounds_xy=spec["bounds_xy"],
        camera_height_m=camera_height_m,
        step_m=step_m,
        walkway_waypoints_xyz=spec.get("walkway_waypoints_xyz"),
        ground_height_at=load_ground_height(terrain_spec_path.parent, spec),
    )
    if not poses:
        raise ValueError("No route preview positions were on the TLS heightfield")
    intrinsics = {"width": 640.0, "height": 480.0, "fx": 360.0, "fy": 360.0, "cx": 320.0, "cy": 240.0}
    camera_poses = [np.asarray(p["c2w_opencv"]) for p in poses]
    rgbs, depths, alphas = _render_gs2d_views(gs2d_repo, model_dir, iteration, camera_poses, intrinsics)
    output_dir.mkdir(parents=True, exist_ok=True)
    for pose, rgb in zip(poses, rgbs, strict=True):
        imwrite(output_dir / f"{pose['name']}.png", rgb)
    write_json(output_dir / "poses.json", {"intrinsics": intrinsics, "poses": poses})
    if depth_report_path is not None:
        from wf.integrations.gs2d.tls_depth import (
            load_tls_points,
            project_tls_depth,
            summarize_render_depth,
        )

        points = load_tls_points(terrain_spec_path.parent / "cropped_local.npy")
        w, h = 320, 240
        fovx = 2 * math.atan(intrinsics["width"] / (2 * intrinsics["fx"]))
        fovy = 2 * math.atan(intrinsics["height"] / (2 * intrinsics["fy"]))
        views = []
        for pose, c2w, depth, alpha in zip(poses, camera_poses, depths, alphas, strict=True):
            reference = project_tls_depth(points, c2w, w, h, fovx, fovy)
            views.append({
                "view": pose["name"],
                **summarize_render_depth(reference, depth[1::2, 1::2], alpha[1::2, 1::2]),
            })
        write_json(depth_report_path, {"camera_height_m": camera_height_m, "views": views})
    return len(poses)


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
    if collision_source not in ("tls_hfield", "gs2d_tsdf"):
        raise ValueError(f"Unknown collision source: {collision_source}")
    tls_depth_weight = float(params.get("tls_depth_weight", 0.0))
    if not math.isfinite(tls_depth_weight) or tls_depth_weight < 0:
        raise ValueError("tls_depth_weight must be a finite, nonnegative number")
    rgb_mask_fraction = rgb_edge_fraction(params.get("rgb_edge_mask_fraction", 0.0))
    src_tls = raw_dir / "tls"
    split_path = raw_dir / "colmap" / "view_split.json"
    view_split = json.loads(split_path.read_text(encoding="utf-8")) if split_path.is_file() else None
    if view_split is not None and "view_split.json" not in (
        gs2d_repo / "scene" / "dataset_readers.py"
    ).read_text(encoding="utf-8"):
        raise RuntimeError("Fixed GS2D split support missing. Run: python scripts/setup_third_party.py gs2d")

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
        if params.get("lambda_dist") is not None:
            train_cmd.extend(["--lambda_dist", str(float(params["lambda_dist"]))])
        if params.get("lambda_normal") is not None:
            train_cmd.extend(["--lambda_normal", str(float(params["lambda_normal"]))])
        if params.get("data_device"):
            train_cmd.extend(["--data_device", str(params["data_device"])])
        if params.get("densify_until_iter") is not None:
            train_cmd.extend(["--densify_until_iter", str(int(params["densify_until_iter"]))])
        if params.get("percent_dense") is not None:
            train_cmd.extend(["--percent_dense", str(float(params["percent_dense"]))])
        if params.get("densify_grad_threshold") is not None:
            train_cmd.extend(["--densify_grad_threshold", str(float(params["densify_grad_threshold"]))])
        if params.get("opacity_reset_interval") is not None:
            train_cmd.extend(["--opacity_reset_interval", str(int(params["opacity_reset_interval"]))])
        train_env = os.environ.copy()
        train_env.pop("WF_GS2D_TLS_SUPERVISION", None)
        train_env.pop("WF_GS2D_RGB_EDGE_MASK_FRACTION", None)
        if rgb_mask_fraction:
            if "WF_GS2D_RGB_EDGE_MASK_FRACTION" not in (gs2d_repo / "train.py").read_text(encoding="utf-8"):
                raise RuntimeError("RGB edge mask hook missing. Run: python scripts/setup_third_party.py gs2d")
            train_env["WF_GS2D_RGB_EDGE_MASK_FRACTION"] = str(rgb_mask_fraction)
        if tls_depth_weight:
            if "WF_GS2D_TLS_SUPERVISION" not in (gs2d_repo / "train.py").read_text(encoding="utf-8"):
                raise RuntimeError("TLS training hook missing. Run: python scripts/setup_third_party.py gs2d")
            tls_config = vis_dir / "tls_depth_config.json"
            settings = {
                "terrain_spec": str(src_tls / "terrain_spec.json"),
                "depth_weight": tls_depth_weight,
                "virtual_every": int(params.get("tls_virtual_every", 4)),
            }
            for key in ("tls_visual_points", "tls_onboard_views"):
                if params.get(key):
                    path = Path(params[key]).resolve(strict=True)
                    if not path.is_file():
                        raise ValueError(f"{key} must refer to a file")
                    settings[key] = str(path)
            for key in (
                "tls_max_depth_m", "tls_far_weight", "tls_far_loss",
                "tls_far_occlusion_filter", "tls_shuffle_route_views",
            ):
                if key in params:
                    settings[key] = params[key]
            if view_split is not None and not params.get("tls_side_photo_depth", False):
                settings["photo_camera_names"] = sorted(
                    set(view_split["baseline"]) - set(view_split["holdout"])
                )
            write_json(tls_config, settings)
            train_env["WF_GS2D_TLS_SUPERVISION"] = str(tls_config)
        subprocess.run(train_cmd, check=True, env=train_env)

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
        str(float(params.get("depth_trunc_m", 15.0))),
    ]
    if params.get("mesh_voxel_size_m") is not None:
        render_cmd.extend(["--voxel_size", str(float(params["mesh_voxel_size_m"]))])
    if params.get("mesh_sdf_trunc_m") is not None:
        render_cmd.extend(["--sdf_trunc", str(float(params["mesh_sdf_trunc_m"]))])
    if params.get("mesh_depth_ratio") is not None:
        render_cmd.extend(["--depth_ratio", str(float(params["mesh_depth_ratio"]))])
    if params.get("mesh_unbounded"):
        render_cmd.append("--unbounded")
    subprocess.run(render_cmd, check=True)

    # Copy canonical splat.ply
    splat_src = model_dir / "point_cloud" / f"iteration_{iterations}" / "point_cloud.ply"
    if splat_src.exists():
        shutil.copy2(splat_src, vis_dir / "splat.ply")

    # 3. Copy TLS hfield baseline & compare against 2DGS extracted mesh vertices (if present)
    tls_spec = json.loads((src_tls / "terrain_spec.json").read_text(encoding="utf-8"))
    shutil.copy2(src_tls / tls_spec["hfield_file"], phys_dir / tls_spec["hfield_file"])
    shutil.copy2(src_tls / "terrain_spec.json", phys_dir / "terrain_spec_tls.json")
    if (raw_dir / "alignment.json").exists():
        shutil.copy2(raw_dir / "alignment.json", out_dir / "alignment.json")

    geom_metrics: dict[str, Any] = {
        "collision_source_active": collision_source,
        "tls_depth_weight": tls_depth_weight,
        "rgb_edge_mask_fraction": rgb_mask_fraction,
    }
    fuse_ply = model_dir / "train" / f"ours_{iterations}" / (
        "fuse_unbounded_post.ply" if params.get("mesh_unbounded") else "fuse_post.ply"
    )
    gs2d_spec = None
    if fuse_ply.exists():
        shutil.copy2(fuse_ply, phys_dir / "collision_2dgs.ply")
        try:
            from plyfile import PlyData

            ply = PlyData.read(str(fuse_ply))
            v = ply["vertex"]
            mesh_xyz = np.column_stack([v["x"], v["y"], v["z"]]).astype(np.float32)
            tls_xyz = np.load(src_tls / "cropped_local.npy")
            geom_metrics["gs2d_mesh_vertices"] = int(len(mesh_xyz))
            geom_metrics["tls_vs_2dgs_ground"] = compute_tls_vs_cloud_elevation_metrics(tls_xyz, mesh_xyz)
            gs2d_phys_dir = phys_dir / "gs2d_hfield"
            spawn_x, spawn_y, _ = tls_spec["spawn_xyz"]
            gs2d_spec = build_hfield_and_boxes_from_cloud(
                mesh_xyz, out_dir=gs2d_phys_dir, spawn_xy=(spawn_x, spawn_y),
            )
        except Exception as exc:
            geom_metrics["gs2d_mesh_compare_error"] = str(exc)

    # Select active MuJoCo terrain_spec.json (TLS baseline vs 2DGS comparison)
    if collision_source == "gs2d_tsdf":
        if gs2d_spec is None:
            raise RuntimeError("Requested GS2D TSDF collision terrain was not generated")
        active_spec = gs2d_spec
        active_spec_rel = "physics/gs2d_hfield/terrain_spec.json"
    else:
        shutil.copy2(phys_dir / "terrain_spec_tls.json", phys_dir / "terrain_spec.json")
        active_spec = tls_spec
        active_spec_rel = "physics/terrain_spec.json"

    # 4. Early S10 low-altitude (0.45 m) viewpoint audit + held-out test view PSNR + ingest diagnostics
    run_dir = Path(req["run_dir"])
    diag_report_dir = run_dir / "report" / "diagnostics"
    diag_report_dir.mkdir(parents=True, exist_ok=True)
    for src_diag in (
        raw_dir / "coverage_bev.png",
        raw_dir / "alignment.json",
        raw_dir / "diagnostics" / "tls_reprojection_check.png",
        split_path,
    ):
        if src_diag.exists():
            shutil.copy2(src_diag, diag_report_dir / src_diag.name)

    test_check_metrics = _export_test_view_checks(
        model_dir,
        iterations,
        run_dir / "report" / "demos" / "test_view_checks",
    )
    geom_metrics.update(test_check_metrics)

    audit_dir = run_dir / "report" / "demos" / "low_alt_audit"
    try:
        geom_metrics["low_alt_audit_images"] = write_low_altitude_audit(
            gs2d_repo, model_dir, iterations, src_tls / "terrain_spec.json", audit_dir,
            camera_height_m=float(params.get("audit_cam_height_m", 0.45)),
            step_m=float(params.get("audit_step_m", 1.5)),
            depth_report_path=diag_report_dir / "low_altitude_tls_depth.json" if tls_depth_weight else None,
        )
    except Exception as exc:
        geom_metrics["low_alt_audit_error"] = str(exc)

    write_json(out_dir / "reconstruct_metrics.json", geom_metrics)
    write_json(diag_report_dir / "reconstruct_metrics.json", geom_metrics)

    bx0, bx1, by0, by1 = active_spec["bounds_xy"]
    scene_graph = SceneGraphContract(
        scene_id=scene_id,
        bounds_xyz_min=[bx0, by0, float(active_spec["z_min_m"]) - 0.5],
        bounds_xyz_max=[bx1, by1, float(active_spec["z_max_m"]) + 4.0],
        visual_splat_relpath="visual/splat.ply",
        collision_mesh_relpath=str(Path(active_spec_rel).parent / active_spec["hfield_file"]),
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

    from wf.integrations.gs2d.replay import physics_scene_for_replay, validate_scene_alignment

    validate_scene_alignment(physics_scene_for_replay(req), scene_dir)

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

    if req.get("params", {}).get("ground_texture"):
        from wf.integrations.gs2d.replay import render_sync_photo_demos

        manifest = render_sync_photo_demos(req, demos_dir)
        exported_videos = manifest["videos"]
    else:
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

            bg_tp_rgbs, bg_tp_depths, bg_tp_alphas = _render_gs2d_views(
                gs2d_repo, model_dir, iteration, [m for m in tp_c2w], intr_all["third_person"]
            )
            bg_front_rgbs, _, _ = _render_gs2d_views(
                gs2d_repo, model_dir, iteration, [m for m in front_c2w], intr_all["cam_front"]
            )

            params = req.get("params", {})
            depth_bias_m = float(params.get("depth_bias_m", 0.25))
            comp_tp: list[np.ndarray] = []
            side_by_side: list[np.ndarray] = []
            for fg_rgb, fg_d, bg_rgb, bg_d, bg_a, front_rgb in zip(
                fg_frames, fg_depth_tp, bg_tp_rgbs, bg_tp_depths, bg_tp_alphas, bg_front_rgbs, strict=True
            ):
                merged = zbuffer_composite_frame(
                    fg_rgb, fg_d, bg_rgb, bg_d, depth_bias_m=depth_bias_m, bg_alpha=bg_a
                )
                comp_tp.append(merged)
                side_by_side.append(np.concatenate([merged, front_rgb], axis=1))

            out_mp4 = demos_dir / f"{ep_dir.name}_gs2d_sync_demo.mp4"
            with imageio.get_writer(str(out_mp4), fps=fps, codec="libx264", quality=8, macro_block_size=1) as wr:
                for frame in side_by_side:
                    wr.append_data(np.ascontiguousarray(frame))
            exported_videos.append(str(out_mp4))

        manifest = {"videos": exported_videos}
    write_json(out_dir / "demo_manifest.json", manifest)
    write_json(demos_dir / "gs2d_sync_demo_manifest.json", manifest)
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
