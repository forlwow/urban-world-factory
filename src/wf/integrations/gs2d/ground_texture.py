"""Bake calibrated photographs onto the TLS ground in world coordinates."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from wf.integrations.gs2d.ground import GroundSurface
from wf.integrations.gs2d.tls_depth import load_tls_points
from wf.native.oxford_spires_ingest import CameraModel, _load_colmap_text

_VISIBILITY_BIN_PX = 4
_MAX_ATLAS_TEXELS = 2_000_000


def _bilinear(image: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    i = u.astype(np.intp)
    j = v.astype(np.intp)
    i_next = np.minimum(i + 1, image.shape[1] - 1)
    j_next = np.minimum(j + 1, image.shape[0] - 1)
    a, b = (u - i).astype(np.float32), (v - j).astype(np.float32)
    if image.ndim == 3:
        a, b = a[:, None], b[:, None]
    top = (1 - a) * image[j, i] + a * image[j, i_next]
    bottom = (1 - a) * image[j_next, i] + a * image[j_next, i_next]
    return (1 - b) * top + b * bottom


@dataclass(frozen=True)
class GroundTexture:
    """An RGB map of the collision heightfield with explicit photo coverage."""

    rgb: np.ndarray
    covered: np.ndarray
    bounds_xy: tuple[float, float, float, float]

    def save(self, path: Path) -> None:
        np.savez_compressed(path, rgb=self.rgb, covered=self.covered, bounds_xy=self.bounds_xy)

    @classmethod
    def load(cls, path: Path) -> GroundTexture:
        with np.load(path) as data:
            return cls(data["rgb"], data["covered"], tuple(data["bounds_xy"].tolist()))

    def project(
        self,
        depth_m: np.ndarray,
        ground_hit: np.ndarray,
        c2w: np.ndarray,
        intrinsics: dict[str, float],
        *,
        blend_over: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Sample ground color, optionally refining only an existing photo mask."""
        y, x = np.nonzero(ground_hit)
        z = depth_m[y, x]
        # MuJoCo samples a pixel at the center of its area.
        dx = (x + 0.5 - intrinsics["cx"]) / intrinsics["fx"]
        dy = (y + 0.5 - intrinsics["cy"]) / intrinsics["fy"]
        ray = np.column_stack([dx, dy, np.ones_like(dx)])
        xy = (ray @ c2w[:2, :3].T) * z[:, None] + c2w[:2, 3]
        x0, x1, y0, y1 = self.bounds_xy
        h, w = self.covered.shape
        u = (xy[:, 0] - x0) / (x1 - x0) * (w - 1)
        v = (xy[:, 1] - y0) / (y1 - y0) * (h - 1)
        inside = (u >= 0) & (v >= 0) & (u <= w - 1) & (v <= h - 1)
        y, x, u, v = (a[inside] for a in (y, x, u, v))

        # A partially covered interpolation cell can mix in unobserved texels.
        good = _bilinear(self.covered, u, v) >= 0.999
        if blend_over is not None:
            good &= blend_over[1][y, x]
        y, x, u, v = (a[good] for a in (y, x, u, v))
        sample = _bilinear(self.rgb, u, v)
        if blend_over is not None:
            base_rgb, covered = blend_over
            color = base_rgb.copy()
            # Feather the outer edge of the local atlas in world units.
            dx = np.minimum(u, w - 1 - u) * (x1 - x0) / (w - 1)
            dy = np.minimum(v, h - 1 - v) * (y1 - y0) / (h - 1)
            amount = np.minimum(np.minimum(dx, dy) / 0.15, 1.0)[:, None]
            color[y, x] = np.rint((1 - amount) * base_rgb[y, x] + amount * sample).astype(np.uint8)
            return color, covered
        color = np.zeros((*ground_hit.shape, 3), dtype=np.uint8)
        covered = np.zeros_like(ground_hit)
        color[y, x] = np.rint(sample).astype(np.uint8)
        covered[y, x] = True
        return color, covered


def _project_points(
    points: np.ndarray, camera: CameraModel, c2w: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Project world points into an undistorted source photograph."""
    camera_pts = (points - c2w[:3, 3]) @ c2w[:3, :3]
    z = camera_pts[:, 2]
    ids = np.flatnonzero((z > 0.05) & (z <= 20.0))
    fx, fy, cx, cy = camera.params[:4]
    u = fx * camera_pts[ids, 0] / z[ids] + cx
    v = fy * camera_pts[ids, 1] / z[ids] + cy
    inside = (u >= 0) & (u <= camera.width - 1) & (v >= 0) & (v <= camera.height - 1)
    ids = ids[inside]
    return ids, u[inside], v[inside], z[ids]


def _visibility_bins(u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return (v / _VISIBILITY_BIN_PX).astype(np.intp), (u / _VISIBILITY_BIN_PX).astype(np.intp)


def build_ground_texture(
    raw_capture: Path,
    surface: GroundSurface,
    texel_size_m: float = 0.02,
    *,
    bounds_xy: tuple[float, float, float, float] | None = None,
) -> tuple[GroundTexture, dict[str, int | float]]:
    """Choose a well-resolved, TLS-visible photograph for each ground texel."""
    from PIL import Image

    if not math.isfinite(texel_size_m) or texel_size_m <= 0:
        raise ValueError("Ground texture texels need a positive finite size")
    sx0, sx1, sy0, sy1 = surface.bounds_xy
    x0, x1, y0, y1 = bounds_xy if bounds_xy is not None else surface.bounds_xy
    if not (sx0 <= x0 < x1 <= sx1 and sy0 <= y0 < y1 <= sy1):
        raise ValueError("Local texture bounds must overlap and fit within the ground surface")
    width = math.ceil((x1 - x0) / texel_size_m) + 1
    height = math.ceil((y1 - y0) / texel_size_m) + 1
    if width * height > _MAX_ATLAS_TEXELS:
        if bounds_xy is not None:
            raise ValueError(
                f"Local atlas needs {width * height:,} texels; shorten the audit section "
                "or use a smaller padding or a larger --ground-local-texel-m"
            )
        scale = math.sqrt(width * height / _MAX_ATLAS_TEXELS)
        width, height = max(2, int(width / scale)), max(2, int(height / scale))
    calibrated = _load_colmap_text(raw_capture / "colmap" / "sparse" / "0")
    if calibrated is None:
        raise FileNotFoundError(f"Missing calibrated COLMAP text cameras in {raw_capture}")
    cameras, frames = calibrated
    # Match the pinned 2DGS COLMAP --eval split and exclude the dataset's eval images.
    ordered = sorted(frames, key=lambda f: Path(f.rel_path).name.split(".")[0])
    split_path = raw_capture / "colmap" / "view_split.json"
    holdout = (
        set(json.loads(split_path.read_text(encoding="utf-8"))["holdout"])
        if split_path.is_file()
        else {Path(f.rel_path).name.split(".")[0] for f in ordered[::8]}
    )
    training = [
        f for f in ordered if f.split == "train" and Path(f.rel_path).name.split(".")[0] not in holdout
    ]
    cloud = load_tls_points(raw_capture / "tls" / "cropped_local.npy")

    xx, yy = np.meshgrid(np.linspace(x0, x1, width), np.linspace(y0, y1, height))
    xy = np.stack((xx, yy), axis=-1).reshape(-1, 2)
    world = np.column_stack((xy, surface.height_at(xy))).astype(np.float32)
    colors = np.zeros((len(world), 3), dtype=np.uint8)
    best_score = np.zeros(len(world), dtype=np.float32)
    used_photos = 0

    for frame in training:
        camera = cameras[frame.camera_id]
        if camera.model != "PINHOLE":
            raise ValueError(f"Ground texture needs undistorted photographs: {frame.rel_path}")
        c2w = frame.c2w_opencv.astype(np.float32)
        ids, u, v, z = _project_points(world, camera, c2w)
        above_ground = c2w[2, 3] - world[ids, 2]
        distance_sq = np.sum((world[ids] - c2w[:3, 3]) ** 2, axis=1)
        fx, fy = camera.params[:2]
        # Favor close views with a steep enough angle to resolve ground detail.
        score = math.sqrt(fx * fy) * above_ground / distance_sq
        margin = np.minimum.reduce((u, v, camera.width - 1 - u, camera.height - 1 - v))
        score *= np.clip(margin / (0.05 * min(camera.width, camera.height)), 0.0, 1.0)
        better = (above_ground > 0.1) & (score > best_score[ids])
        if not better.any():
            continue
        ids, u, v, z, score = (a[better] for a in (ids, u, v, z, score))

        _, scan_u, scan_v, scan_z = _project_points(cloud, camera, c2w)
        nearest = np.full(
            (
                math.ceil(camera.height / _VISIBILITY_BIN_PX),
                math.ceil(camera.width / _VISIBILITY_BIN_PX),
            ),
            np.inf,
            dtype=np.float32,
        )
        np.minimum.at(nearest, _visibility_bins(scan_u, scan_v), scan_z)
        ray_depth = nearest[_visibility_bins(u, v)]
        visible = np.abs(ray_depth - z) <= 0.07 + 0.015 * z
        if not visible.any():
            continue
        ids, u, v, score = (a[visible] for a in (ids, u, v, score))

        with Image.open(raw_capture / "images" / frame.rel_path) as photo:
            if photo.size != (camera.width, camera.height):
                raise ValueError(f"Image size differs from calibration: {frame.rel_path}")
            image = np.asarray(photo.convert("RGB"))
        colors[ids] = np.rint(_bilinear(image, u, v)).astype(np.uint8)
        best_score[ids] = score
        used_photos += 1

    covered = best_score.reshape(height, width) > 0
    if not covered.any():
        raise RuntimeError(f"No TLS ground texels were visible in the training photos of {raw_capture}")
    texture = GroundTexture(colors.reshape(height, width, 3), covered, (x0, x1, y0, y1))
    return texture, {
        "training_photos": len(training),
        "photos_with_texture_samples": used_photos,
        "atlas_width": width,
        "atlas_height": height,
        "atlas_covered_fraction": float(covered.mean()),
        "texel_width_m": (x1 - x0) / (width - 1),
        "texel_height_m": (y1 - y0) / (height - 1),
    }
