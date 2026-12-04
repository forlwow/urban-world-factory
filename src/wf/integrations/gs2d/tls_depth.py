"""Metric TLS supervision for 2DGS reconstruction and low-view evaluation."""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np


def load_tls_points(path: Path) -> np.ndarray:
    """Read the local walkway scan with a bounded projection cost per view."""
    points = np.load(path, mmap_mode="r")
    stride = max(1, math.ceil(len(points) / 1_000_000))
    points = np.asarray(points[::stride], dtype=np.float32)
    return points[np.isfinite(points).all(axis=1)]


def project_tls_depth(
    points: np.ndarray,
    c2w: np.ndarray,
    width: int,
    height: int,
    fovx: float,
    fovy: float,
    *,
    max_depth_m: float = 15.0,
) -> np.ndarray:
    """Return camera-Z of locally supported TLS hits, with NaN for unknown rays."""
    if not math.isfinite(max_depth_m) or max_depth_m <= 0.25:
        raise ValueError("TLS depth limit must exceed 0.25 m")
    rotation = c2w[:3, :3].astype(np.float32)
    p = (points - c2w[:3, 3].astype(np.float32)) @ rotation
    p = p[(p[:, 2] >= 0.25) & (p[:, 2] <= max_depth_m)]
    x_over_z, y_over_z = (p[:, :2] / p[:, 2:3]).T
    # Match the 2DGS rasterizer's pixel centers and focal lengths.
    fx = width / (2 * math.tan(fovx / 2))
    fy = height / (2 * math.tan(fovy / 2))
    u = np.floor(fx * x_over_z + width / 2).astype(np.int32)
    v = np.floor(fy * y_over_z + height / 2).astype(np.int32)
    inside = (u >= 0) & (u < width) & (v >= 0) & (v < height)
    z = np.full((height, width), np.inf, dtype=np.float32)
    np.minimum.at(z, (v[inside], u[inside]), p[inside, 2])

    # Require neighboring scan hits at similar depths. Do not fill holes or
    # supervise across silhouettes where one laser sample could be an outlier.
    z[~np.isfinite(z)] = np.nan
    pad = np.pad(z, 1, constant_values=np.nan)
    tolerance = 0.10 + 0.035 * z
    support = np.zeros_like(z, dtype=np.uint8)
    for dy, dx in ((0, 1), (1, 0), (1, 2), (2, 1)):
        support += np.abs(pad[dy : dy + height, dx : dx + width] - z) <= tolerance
    z[support < 2] = np.nan

    # Reject far background points bleeding through sparse gaps inside a closer
    # foreground wall/archway/window while preserving true one-sided silhouettes.
    radius = 4
    z_inf = np.where(np.isfinite(z), z, np.inf)
    pad_occ = np.pad(z_inf, radius, constant_values=np.inf)
    left_min = np.minimum.reduce(
        [pad_occ[radius : radius + height, radius - k : radius - k + width] for k in range(1, radius + 1)]
    )
    right_min = np.minimum.reduce(
        [pad_occ[radius : radius + height, radius + k : radius + k + width] for k in range(1, radius + 1)]
    )
    up_min = np.minimum.reduce(
        [pad_occ[radius - k : radius - k + height, radius : radius + width] for k in range(1, radius + 1)]
    )
    down_min = np.minimum.reduce(
        [pad_occ[radius + k : radius + k + height, radius : radius + width] for k in range(1, radius + 1)]
    )
    with np.errstate(invalid="ignore"):
        occ_limit = (z - 0.35) / 1.08
        bracketed = (
            ((left_min < occ_limit) & (right_min < occ_limit))
            | ((up_min < occ_limit) & (down_min < occ_limit))
        )
    z[bracketed] = np.nan
    return z


def summarize_render_depth(
    reference: np.ndarray, depth: np.ndarray, alpha: np.ndarray
) -> dict[str, Any]:
    """Measure raw visual depth errors on measured TLS rays before compositing."""
    known = np.isfinite(reference)
    valid = known & np.isfinite(depth) & (depth > 0.05) & (alpha >= 0.5)
    delta = depth[valid] - reference[valid]
    return {
        "tls_rays": int(known.sum()),
        "missing_2dgs_rays": int(known.sum() - valid.sum()),
        "early_2dgs_rays_gt_0p10m": int((delta < -0.10).sum()),
        "signed_median_m": round(float(np.median(delta)), 4) if delta.size else None,
        "p95_abs_m": round(float(np.percentile(np.abs(delta), 95)), 4) if delta.size else None,
    }


def tls_depth_loss(render: dict[str, Any], pixels: Any, target_m: Any) -> Any:
    """Align differentiable expected depth and penalize missing opacity on measured rays."""
    import torch.nn.functional as F

    depth = render["surf_depth"].flatten()[pixels]
    alpha = render["rend_alpha"].flatten()[pixels].clamp(0.0, 1.0)
    # Keep full metric sensitivity within 2 m for near-ground accuracy while normalizing
    # far-background errors (15-40 m) so sparse far outliers cannot punch holes in near walls.
    scale = (target_m / 2.0).clamp_min(1.0)
    metric = F.smooth_l1_loss(depth / scale, target_m / scale, beta=0.10, reduction="none")
    early = ((target_m - depth - 0.10) / scale).clamp(0.0, 1.0)
    return ((metric + 0.5 * early) * alpha.detach() + 0.3 * (1.0 - alpha)).mean()


class TLSDepthSupervision:
    """Train against measured depth in RGB views and along the low camera route."""

    def __init__(self, config_path: str, train_cameras: list[Any]) -> None:
        import torch
        from scene.cameras import MiniCam

        from wf.integrations.gs2d.ground import load_ground_height
        from wf.integrations.gs2d.worker import build_s10_low_altitude_audit_poses, make_gs2d_camera

        config = json.loads(Path(config_path).read_text(encoding="utf-8"))
        self.weight = float(config["depth_weight"])
        self.virtual_every = int(config["virtual_every"])
        if self.weight <= 0 or self.virtual_every <= 0:
            raise ValueError("Expected positive TLS depth weight and virtual camera interval")
        terrain_spec = Path(config["terrain_spec"])
        spec = json.loads(terrain_spec.read_text(encoding="utf-8"))
        visual_path = config.get("tls_visual_points")
        points = (
            np.asarray(np.load(visual_path), dtype=np.float32)
            if visual_path
            else load_tls_points(terrain_spec.parent / "cropped_local.npy")
        )
        if points.ndim != 2 or points.shape[1] != 3 or not len(points) or not np.isfinite(points).all():
            raise ValueError("Expected nonempty finite XYZ points for visual TLS supervision")
        max_depth = float(config.get("tls_max_depth_m", 15.0))
        centerline = spec.get("walkway_waypoints_xyz")
        ground_height_at = load_ground_height(terrain_spec.parent, spec)
        print(f"[TLS depth] Projecting {len(points):,} TLS points into training and low views", flush=True)

        def reference(cam: Any, c2w: np.ndarray) -> tuple[Any, Any] | None:
            # Depth maps at up to 480 px retain scan support and keep reference
            # memory separate from the RGB training resolution.
            w_full, h_full = cam.image_width, cam.image_height
            scale = min(1.0, 480 / max(w_full, h_full))
            w, h = max(1, round(scale * w_full)), max(1, round(scale * h_full))
            depth = project_tls_depth(points, c2w, w, h, cam.FoVx, cam.FoVy, max_depth_m=max_depth)
            y, x = np.nonzero(np.isfinite(depth))
            if x.size < 64:
                return None
            u = ((x + 0.5) * w_full / w).astype(np.int64)
            v = ((y + 0.5) * h_full / h).astype(np.int64)
            return (
                torch.as_tensor(v * w_full + u, device=cam.world_view_transform.device),
                torch.as_tensor(depth[y, x], device=cam.world_view_transform.device),
            )

        self.photo_refs = {}
        photo_camera_names = config.get("photo_camera_names")
        photo_camera_names = set(photo_camera_names) if photo_camera_names is not None else None
        # Hold the expected TLS photo-loss weight when the RGB pool grows.
        self.photo_weight = self.weight * (
            len(train_cameras) / len(photo_camera_names) if photo_camera_names else 1.0
        )
        for camera in train_cameras:
            if photo_camera_names is not None and camera.image_name not in photo_camera_names:
                continue
            c2w = camera.world_view_transform.T.inverse().detach().cpu().numpy()
            samples = reference(camera, c2w)
            if samples is not None:
                self.photo_refs[camera.image_name] = samples

        self.low_refs = []
        for clearance in (0.45, 1.55):
            poses = build_s10_low_altitude_audit_poses(
                bounds_xy=spec["bounds_xy"],
                camera_height_m=clearance,
                step_m=1.0,
                walkway_waypoints_xyz=centerline,
                ground_height_at=ground_height_at,
            )
            # Train from route-aligned viewpoints at both S10 and chase-camera height.
            for pose in poses:
                c2w = np.asarray(pose["c2w_opencv"])
                camera = make_gs2d_camera(MiniCam, c2w, 480, 360, 330.0, 330.0)
                samples = reference(camera, c2w)
                if samples is not None:
                    self.low_refs.append((camera, samples))
        views_path = config.get("tls_onboard_views")
        if views_path:
            views = json.loads(Path(views_path).read_text(encoding="utf-8"))["views"]
            before = len(self.low_refs)
            for view in views:
                c2w = np.asarray(view["c2w_opencv"])
                camera = make_gs2d_camera(
                    MiniCam, c2w, view["width"], view["height"], view["fx"], view["fy"]
                )
                samples = reference(camera, c2w)
                if samples is not None:
                    self.low_refs.append((camera, samples))
            enabled = len(self.low_refs) - before
            if not enabled:
                raise RuntimeError("No recorded S10 views have usable TLS depth samples")
            print(f"[TLS depth] {enabled}/{len(views)} recorded S10 views enabled", flush=True)
        if not self.photo_refs or not self.low_refs:
            raise RuntimeError("TLS supervision found no usable photo or low-view depth references")
        order = np.random.default_rng(0).permutation(len(self.low_refs))
        self.low_refs = [self.low_refs[int(i)] for i in order]
        print(
            f"[TLS depth] {len(self.photo_refs)}/{len(train_cameras)} RGB views, "
            f"{len(self.low_refs)} route views, "
            f"{sum(len(t) for _, t in self.photo_refs.values()):,} RGB and "
            f"{sum(len(t) for _, (_, t) in self.low_refs):,} route depth targets",
            flush=True,
        )

    def route_backward(
        self, iteration: int, render: Callable[..., dict[str, Any]], *args: Any
    ) -> Any:
        if iteration % self.virtual_every:
            return 0.0
        index = (iteration // self.virtual_every - 1) % len(self.low_refs)
        low_cam, samples = self.low_refs[index]
        loss = tls_depth_loss(render(low_cam, *args), *samples)
        # Free the low-resolution rasterizer graph before rendering the full RGB view.
        (self.weight * loss).backward()
        return loss.detach()

    def photo_penalty(self, camera: Any, output: dict[str, Any], iteration: int, route_loss: Any) -> Any:
        samples = self.photo_refs.get(camera.image_name)
        photo_loss = tls_depth_loss(output, *samples) if samples is not None else 0.0
        if iteration % (self.virtual_every * 250) == 0:
            print(f"[TLS depth] step={iteration} rgb={float(photo_loss):.4f} route={float(route_loss):.4f}", flush=True)
        return self.photo_weight * photo_loss
