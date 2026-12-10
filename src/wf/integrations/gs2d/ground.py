"""Shared ground sampling and pixel selection for the Keble geometry replay."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from wf.native.render_geometry import GroundSurface as GroundSurface
from wf.native.render_geometry import load_ground_surface as load_ground_surface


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
