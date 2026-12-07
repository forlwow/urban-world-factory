"""Select the central RGB supervision region without changing camera geometry."""

from __future__ import annotations

import math
from typing import Any


def rgb_edge_fraction(value: float | str) -> float:
    fraction = float(value)
    if not math.isfinite(fraction) or not 0 <= fraction < 0.5:
        raise ValueError("RGB edge mask fraction must be in [0, 0.5) per side")
    return fraction


def rgb_loss_region(image: Any, target: Any, fraction: float) -> tuple[Any, Any]:
    """Crop matching CHW views for L1 and SSIM, keeping the original tensors for rendering."""
    width = image.shape[-1]
    margin = int(width * fraction)
    if margin == 0:
        return image, target
    return image[..., margin:width - margin], target[..., margin:width - margin]
