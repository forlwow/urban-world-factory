"""Shared ground sampling and pixel selection for the Keble geometry replay."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np


def load_ground_height(spec_dir: Path, spec: dict[str, Any]) -> Callable[[float, float], float]:
    """Sample the MuJoCo PNG heightfield in world XY, returning NaN outside its bounds."""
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
    rows, cols = grid.shape

    def height(x: float, y: float) -> float:
        u = (x - x_center + x_radius) / (2 * x_radius) * (cols - 1)
        v = (y - y_center + y_radius) / (2 * y_radius) * (rows - 1)
        if not (0 <= u <= cols - 1 and 0 <= v <= rows - 1):
            return float("nan")
        i, j = min(int(u), cols - 2), min(int(v), rows - 2)
        fx, fy = u - i, v - j
        z00, z10 = grid[j, i : i + 2]
        z01, z11 = grid[j + 1, i : i + 2]
        # Match the two triangles of the MuJoCo hfield cell.
        if fx >= fy:
            return float(z00 + fx * (z10 - z00) + fy * (z11 - z10))
        return float(z00 + fy * (z01 - z00) + fx * (z11 - z01))

    return height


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
