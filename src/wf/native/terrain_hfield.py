"""Generic pure-CPU point-cloud to MuJoCo ``hfield`` + piecewise ``box`` collision builder.

Designed to be sensor- and renderer-agnostic so both public TLS benchmarks
(e.g. Oxford Spires) and real Lynx S10 dual-LiDAR SLAM captures (for 3DGS + LiDAR)
share the exact same edge-preserving ground surface extraction and collision spec.
"""

from __future__ import annotations

import struct
import zlib
from pathlib import Path
from typing import Any

import numpy as np

from wf.core.storage import write_json

DEFAULT_SPAWN_HEIGHT_OFFSET_M = 0.425


def write_png_u16(path: Path, grid_u16: np.ndarray) -> None:
    """Write a 2D ``uint16`` grayscale PNG using only Python stdlib ``zlib`` + ``struct``."""
    arr = np.ascontiguousarray(grid_u16, dtype=">u2")
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array for 16-bit PNG, got shape {arr.shape}")
    height, width = arr.shape

    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    raw_rows = b"".join(b"\x00" + arr[r].tobytes() for r in range(height))
    ihdr = struct.pack(">IIBBBBB", width, height, 16, 0, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(raw_rows, level=6))
        + _chunk(b"IEND", b"")
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png)


def _median_filter_2d(grid: np.ndarray, kernel_size: int) -> np.ndarray:
    """Pure-NumPy 2D median filter with edge padding (preserves sharp curb/stair edges)."""
    if kernel_size <= 1:
        return grid.copy()
    if kernel_size % 2 == 0:
        raise ValueError(f"kernel_size must be odd, got {kernel_size}")
    pad_w = kernel_size // 2
    nrow, ncol = grid.shape
    padded = np.pad(grid, pad_w, mode="edge")
    windows = np.stack(
        [
            padded[r : r + nrow, c : c + ncol]
            for r in range(kernel_size)
            for c in range(kernel_size)
        ],
        axis=0,
    )
    return np.median(windows, axis=0)


def _edge_preserving_smooth_2d(
    grid: np.ndarray,
    *,
    edge_preserve_m: float = 0.04,
    passes: int = 1,
) -> np.ndarray:
    """Range-gated 3x3 smoothing that flattens scan roughness without rounding steps/curbs.

    Neighbors whose elevation differs from the center cell by more than
    ``edge_preserve_m`` are excluded from the local average, keeping vertical
    curbs and stair risers crisp while removing 5–20 mm LiDAR/cobblestone chatter.
    """
    if passes <= 0:
        return grid.copy()
    out = grid.astype(np.float64, copy=True)
    nrow, ncol = out.shape
    offsets = (
        (-1, -1, 1.0),
        (-1, 0, 2.0),
        (-1, 1, 1.0),
        (0, -1, 2.0),
        (0, 0, 4.0),
        (0, 1, 2.0),
        (1, -1, 1.0),
        (1, 0, 2.0),
        (1, 1, 1.0),
    )
    for _ in range(passes):
        padded = np.pad(out, 1, mode="edge")
        num = np.zeros_like(out)
        den = np.zeros_like(out)
        for dr, dc, weight in offsets:
            nb = padded[1 + dr : 1 + dr + nrow, 1 + dc : 1 + dc + ncol]
            if edge_preserve_m > 0.0:
                accept = np.abs(nb - out) <= edge_preserve_m
                w = np.where(accept, weight, 0.0)
            else:
                w = weight
            num += w * nb
            den += w
        out = num / np.maximum(den, 1e-12)
    return out


def rasterize_ground_heightfield(
    pts_local: np.ndarray,
    *,
    cell_size_m: float = 0.05,
    max_grid_dim: int = 512,
    ground_percentile: float = 15.0,
    median_size: int = 3,
    smooth_passes: int = 1,
    edge_preserve_m: float = 0.04,
    wall_cap_above_median_m: float = 0.60,
    hole_fill_iters: int = 12,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Project local metric XYZ points into an edge-preserving ground elevation grid.

    Returns ``(filled_grid [nrow, ncol], grid_meta)`` where ``grid[iy, ix]`` stores
    elevation in meters with ``iy = 0`` at ``y_min`` and ``ix = 0`` at ``x_min``.
    """
    pts = np.asarray(pts_local, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] < 3 or len(pts) < 4:
        raise ValueError("Need at least 4 finite XYZ points to build terrain heightfield")
    pts = pts[:, :3]
    finite = np.all(np.isfinite(pts), axis=1)
    pts = pts[finite]
    if len(pts) < 4:
        raise ValueError("Need at least 4 finite XYZ points to build terrain heightfield")

    if not (0.0 <= ground_percentile <= 50.0):
        raise ValueError(f"ground_percentile must be in [0, 50], got {ground_percentile}")

    x_min, y_min = float(pts[:, 0].min()), float(pts[:, 1].min())
    x_max, y_max = float(pts[:, 0].max()), float(pts[:, 1].max())
    span_x = max(x_max - x_min, 1.0)
    span_y = max(y_max - y_min, 1.0)

    ncol = int(np.clip(round(span_x / cell_size_m) + 1, 16, max_grid_dim))
    nrow = int(np.clip(round(span_y / cell_size_m) + 1, 16, max_grid_dim))

    ix = np.clip(((pts[:, 0] - x_min) / span_x * (ncol - 1)).astype(np.int32), 0, ncol - 1)
    iy = np.clip(((pts[:, 1] - y_min) / span_y * (nrow - 1)).astype(np.int32), 0, nrow - 1)
    flat_idx = iy * ncol + ix

    # Clip extreme negative multipath outliers below 1st percentile - 10 cm
    z_floor_clip = float(np.percentile(pts[:, 2], 1)) - 0.10
    valid_mask = pts[:, 2] >= z_floor_clip
    if not np.any(valid_mask):
        valid_mask = np.ones(len(pts), dtype=bool)
    f_valid = flat_idx[valid_mask]
    z_valid = pts[valid_mask, 2]

    # Sort primarily by cell index, secondarily by ascending elevation z.
    # Vectorized per-cell percentile selection avoids single-point minimum noise pits.
    order = np.lexsort((z_valid, f_valid))
    f_sorted = f_valid[order]
    z_sorted = z_valid[order]

    uniq_cells, start_idx, counts = np.unique(f_sorted, return_index=True, return_counts=True)
    if ground_percentile <= 0.0:
        offsets = np.zeros_like(counts)
    else:
        offsets = np.floor((ground_percentile / 100.0) * (counts - 1)).astype(np.int64)

    grid = np.full((nrow, ncol), np.nan, dtype=np.float64)
    grid.ravel()[uniq_cells] = z_sorted[start_idx + offsets]

    known = np.isfinite(grid)
    z_med = float(np.median(grid[known])) if np.any(known) else 0.0
    valid_ground_cell = known & (grid <= z_med + wall_cap_above_median_m)

    # Iterative neighbor-mean hole fill for unobserved or wall-only cells
    filled = np.where(valid_ground_cell, grid, z_med)
    for _ in range(max(0, hole_fill_iters)):
        padded = np.pad(filled, 1, mode="edge")
        nb_avg = 0.25 * (
            padded[:-2, 1:-1] + padded[2:, 1:-1] + padded[1:-1, :-2] + padded[1:-1, 2:]
        )
        filled = np.where(valid_ground_cell, grid, nb_avg)

    # Edge-preserving denoising: median removes isolated LiDAR pits, range-gated smooth flattens chatter
    if median_size > 1:
        filled = _median_filter_2d(filled, median_size)
    if smooth_passes > 0:
        filled = _edge_preserving_smooth_2d(
            filled,
            edge_preserve_m=edge_preserve_m,
            passes=smooth_passes,
        )

    meta = {
        "nrow": nrow,
        "ncol": ncol,
        "x_min": x_min,
        "x_max": x_max,
        "y_min": y_min,
        "y_max": y_max,
        "span_x": span_x,
        "span_y": span_y,
        "ix": ix,
        "iy": iy,
        "ground_filter": {
            "cell_size_m": float(cell_size_m),
            "ground_percentile": float(ground_percentile),
            "median_size": int(median_size),
            "smooth_passes": int(smooth_passes),
            "edge_preserve_m": float(edge_preserve_m),
        },
    }
    return filled, meta


def build_hfield_and_boxes_from_cloud(
    pts_local: np.ndarray,
    out_dir: Path,
    *,
    cell_size_m: float = 0.05,
    obstacle_min_h_m: float = 0.25,
    obstacle_max_h_m: float = 2.5,
    box_cell_m: float = 0.40,
    max_boxes: int = 120,
    ground_percentile: float = 15.0,
    median_size: int = 3,
    smooth_passes: int = 1,
    edge_preserve_m: float = 0.04,
    spawn_height_offset_m: float = DEFAULT_SPAWN_HEIGHT_OFFSET_M,
    hfield_filename: str = "terrain_tls_hfield.png",
) -> dict[str, Any]:
    """Convert a local-frame metric point cloud into a MuJoCo ``hfield`` PNG + obstacle boxes.

    Uses robust per-cell low-percentile elevation plus edge-preserving median/bilateral
    filtering so cobblestone/LiDAR noise pits do not induce wheel-unloading jitter while
    preserving crisp curbs and stair edges.
    """
    pts = np.asarray(pts_local, dtype=np.float64)[:, :3]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    filled, gmeta = rasterize_ground_heightfield(
        pts,
        cell_size_m=cell_size_m,
        ground_percentile=ground_percentile,
        median_size=median_size,
        smooth_passes=smooth_passes,
        edge_preserve_m=edge_preserve_m,
    )
    nrow, ncol = gmeta["nrow"], gmeta["ncol"]
    x_min, x_max = gmeta["x_min"], gmeta["x_max"]
    y_min, y_max = gmeta["y_min"], gmeta["y_max"]
    span_x, span_y = gmeta["span_x"], gmeta["span_y"]
    ix, iy = gmeta["ix"], gmeta["iy"]

    z_min = float(filled.min())
    z_max = float(filled.max())
    elev_span = max(z_max - z_min, 0.02)

    # MuJoCo PNG hfield row 0 is +Y (top of image), so flip vertically relative to iy (0 = y_min)
    norm = np.clip((filled - z_min) / elev_span, 0.0, 1.0)
    png_u16 = np.round(norm[::-1, :] * 65535.0).astype(np.uint16)
    hfield_path = out_dir / hfield_filename
    write_png_u16(hfield_path, png_u16)

    # Extract piecewise box obstacles for points strictly above local ground
    local_ground_z = filled[iy, ix]
    rel_h = pts[:, 2] - local_ground_z
    obst_mask = (rel_h >= obstacle_min_h_m) & (rel_h <= obstacle_max_h_m)
    boxes: list[dict[str, Any]] = []
    if np.any(obst_mask):
        op = pts[obst_mask]
        og = local_ground_z[obst_mask]
        bx_idx = np.floor((op[:, 0] - x_min) / box_cell_m).astype(np.int32)
        by_idx = np.floor((op[:, 1] - y_min) / box_cell_m).astype(np.int32)
        cells: dict[tuple[int, int], list[int]] = {}
        for i, (cx_i, cy_i) in enumerate(zip(bx_idx.tolist(), by_idx.tolist(), strict=True)):
            cells.setdefault((cx_i, cy_i), []).append(i)
        sorted_cells = sorted(cells.items(), key=lambda kv: len(kv[1]), reverse=True)[:max_boxes]
        for idx_b, ((cx_i, cy_i), pt_ids) in enumerate(sorted_cells):
            if len(pt_ids) < 3:
                continue
            sub = op[pt_ids]
            z0 = float(np.median(og[pt_ids]))
            z1 = float(np.percentile(sub[:, 2], 95))
            h_box = max(z1 - z0, 0.20)
            cx_m = x_min + (cx_i + 0.5) * box_cell_m
            cy_m = y_min + (cy_i + 0.5) * box_cell_m
            boxes.append(
                {
                    "name": f"tls_obst_{idx_b:03d}",
                    "pos": [round(cx_m, 4), round(cy_m, 4), round(z0 + 0.5 * h_box, 4)],
                    "size": [round(0.5 * box_cell_m, 4), round(0.5 * box_cell_m, 4), round(0.5 * h_box, 4)],
                    "point_count": len(pt_ids),
                }
            )

    cx_center = 0.5 * (x_min + x_max)
    cy_center = 0.5 * (y_min + y_max)
    ix0 = int(np.clip(round((0.0 - x_min) / span_x * (ncol - 1)), 0, ncol - 1))
    iy0 = int(np.clip(round((0.0 - y_min) / span_y * (nrow - 1)), 0, nrow - 1))
    spawn_ground_z = float(filled[iy0, ix0])

    spec: dict[str, Any] = {
        "hfield_file": hfield_path.name,
        "nrow": nrow,
        "ncol": ncol,
        "center_xy": [round(cx_center, 5), round(cy_center, 5)],
        "bounds_xy": [round(x_min, 5), round(x_max, 5), round(y_min, 5), round(y_max, 5)],
        "mujoco_size": [round(0.5 * span_x, 5), round(0.5 * span_y, 5), round(elev_span, 5), 0.15],
        "z_min_m": round(z_min, 5),
        "z_max_m": round(z_max, 5),
        "spawn_xyz": [0.0, 0.0, round(spawn_ground_z + spawn_height_offset_m, 4)],
        "spawn_yaw_rad": 0.0,
        "num_obstacle_boxes": len(boxes),
        "obstacle_boxes": boxes,
        "ground_filter": gmeta["ground_filter"],
    }
    write_json(out_dir / "terrain_spec.json", spec)
    return spec
