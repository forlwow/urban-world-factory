"""Shared ground sampling and pixel selection for the Keble geometry replay."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class GroundSurface:
    heights_m: np.ndarray
    bounds_xy: tuple[float, float, float, float]

    def height_at(self, xy: np.ndarray) -> np.ndarray:
        """Sample the two MuJoCo triangles of each heightfield cell."""
        x0, x1, y0, y1 = self.bounds_xy
        rows, cols = self.heights_m.shape
        u = (xy[..., 0] - x0) / (x1 - x0) * (cols - 1)
        v = (xy[..., 1] - y0) / (y1 - y0) * (rows - 1)
        inside = (0 <= u) & (u <= cols - 1) & (0 <= v) & (v <= rows - 1)
        u, v = np.where(inside, u, 0.0), np.where(inside, v, 0.0)
        i = np.minimum(u.astype(np.intp), cols - 2)
        j = np.minimum(v.astype(np.intp), rows - 2)
        fx, fy = u - i, v - j
        grid = self.heights_m
        z00, z10, z01, z11 = grid[j, i], grid[j, i + 1], grid[j + 1, i], grid[j + 1, i + 1]
        lower = z00 + fx * (z10 - z00) + fy * (z11 - z10)
        upper = z00 + fy * (z01 - z00) + fx * (z11 - z01)
        return np.where(inside, np.where(fx >= fy, lower, upper), np.nan)


def load_ground_surface(spec_dir: Path, spec: dict[str, Any]) -> GroundSurface:
    """Read the same metric heightfield and XY extents used for MuJoCo contacts."""
    from imageio.v2 import imread

    png = np.asarray(imread(spec_dir / spec["hfield_file"]))
    if png.ndim != 2 or min(png.shape) < 2:
        raise ValueError("Expected a grayscale terrain heightfield of at least 2x2 pixels")
    x_radius, y_radius, elevation, _ = spec["mujoco_size"]
    x_center, y_center = spec["center_xy"]
    if min(x_radius, y_radius, elevation) <= 0:
        raise ValueError("Expected positive terrain extents and elevation")

    # MuJoCo reads PNG elevations as 8-bit and stores rows from -Y to +Y.
    grid = png[::-1].astype(np.float64)
    if png.dtype.itemsize > 1:
        grid = np.floor(grid / 256.0)
    grid -= grid.min()
    span = grid.max()
    if span > 0:
        grid *= elevation / span
    grid += spec["z_min_m"]
    return GroundSurface(
        grid, (x_center - x_radius, x_center + x_radius, y_center - y_radius, y_center + y_radius)
    )


def load_ground_height(spec_dir: Path, spec: dict[str, Any]) -> Callable[[float, float], float]:
    """Sample ground elevation at a world XY position."""
    surface = load_ground_surface(spec_dir, spec)
    return lambda x, y: float(surface.height_at(np.array([x, y])))


def near_ground_mask(depth: np.ndarray, ground: np.ndarray, limit_m: float) -> np.ndarray:
    """Select camera rays that physically hit the nearby terrain surface."""
    return ground & np.isfinite(depth) & (depth > 0.05) & (depth <= limit_m)


def ground_replacement_mask(
    near_ground: np.ndarray,
    reference_depth: np.ndarray,
    gs_depth: np.ndarray,
    gs_alpha: np.ndarray,
    tolerance_m: float,
) -> np.ndarray:
    """Select unreliable visual ground pixels where a TLS sample is available."""
    gs_valid = np.isfinite(gs_depth) & (gs_depth > 0.05) & (gs_alpha >= 0.5)
    with np.errstate(invalid="ignore"):
        residual = np.abs(gs_depth - reference_depth)
    return near_ground & (~gs_valid | (residual > tolerance_m))
