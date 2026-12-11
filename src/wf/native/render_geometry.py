"""CPU geometry shared by the 2DGS and 3DGS replay workers."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from wf.core.artifacts import ArtifactKind, ArtifactRecord
from wf.core.registry import BaseOperator, ExecutionContext, OperatorSpec, register_op


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def physics_scene_for_replay(source: dict[str, Any], *, require_provenance: bool = False) -> Path:
    """Resolve the collision asset recorded by MuJoCo, with legacy run support."""
    visual_scene = Path(source["inputs"]["scene_asset"])
    metadata_path = Path(source["inputs"]["rollout_episode"]) / "artifact.json"
    meta = _read_json(metadata_path) if metadata_path.is_file() else {}
    asset_id = meta.get("summary", {}).get("physics_scene_asset_id")
    if not asset_id:
        if require_provenance:
            raise ValueError("The rollout lacks recorded physics SceneAsset provenance")
        return visual_scene
    if Path(asset_id).name != asset_id or asset_id in (".", ".."):
        raise ValueError(f"Invalid physics scene artifact ID: {asset_id}")
    scene = visual_scene.parent / asset_id
    if not (scene / "scene_graph.json").is_file():
        raise FileNotFoundError(f"Missing rollout collision SceneAsset: {scene}")
    return scene


def validate_scene_alignment(physics_scene: Path, visual_scene: Path) -> None:
    if physics_scene == visual_scene:
        return
    base, other = (_read_json(path / "scene_graph.json") for path in (physics_scene, visual_scene))
    if base["scene_id"] != other["scene_id"]:
        raise ValueError("The visual reconstruction and rollout use different scene IDs")
    frames = [
        np.asarray(_read_json(path / "alignment.json")["T_local_world"])
        for path in (physics_scene, visual_scene)
    ]
    if any(frame.shape != (4, 4) for frame in frames) or not np.allclose(
        *frames, rtol=0, atol=1e-7
    ):
        raise ValueError("The visual reconstruction and rollout use different metric alignment")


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
    """Composite a MuJoCo robot-only foreground pass onto a rendered background using metric depth.

    Args:
        fg_rgb: ``[H, W, 3]`` uint8 robot-only RGB from MuJoCo (``geomgroup[2]``).
        fg_depth: ``[H, W]`` float metric depth of the robot pass (background >= 50 m).
        bg_rgb: ``[H, W, 3]`` uint8 rendered background RGB at the identical pose & K.
        bg_depth: Optional ``[H, W]`` float rendered metric depth. If omitted,
            all valid robot foreground pixels occlude the background.
        min_fg_depth_m: Near clip for valid robot pixels.
        max_fg_depth_m: Far clip separating robot silhouette from empty MuJoCo background.
        depth_bias_m: Small tolerance so wheels touching the ground are never z-fought out.
        bg_alpha: Optional ``[H, W]`` float rendered accumulated opacity in ``[0, 1]``. When
            provided, translucent floaters/sky (``alpha < min_bg_alpha``) cannot occlude the robot.
        min_bg_alpha: Minimum rendered background opacity required to occlude the foreground robot.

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


def intersect_ground_surface(
    ground: GroundSurface,
    c2w: np.ndarray,
    intrinsics: dict[str, float],
    width: int,
    height: int,
    *,
    min_depth_m: float = 0.1,
    max_depth_m: float = 10.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Find the first hit on the two triangles per heightfield cell in camera-Z meters."""
    u, v = np.meshgrid(np.arange(width) + 0.5, np.arange(height) + 0.5)
    depth = intersect_ground_rays(
        ground,
        c2w,
        intrinsics,
        np.column_stack((u.ravel(), v.ravel())),
        min_depth_m=min_depth_m,
        max_depth_m=max_depth_m,
    ).reshape(height, width)
    return depth, np.isfinite(depth)


def intersect_ground_rays(
    ground: GroundSurface,
    c2w: np.ndarray,
    intrinsics: dict[str, float],
    pixels_xy: np.ndarray,
    *,
    min_depth_m: float = 0.1,
    max_depth_m: float = 10.0,
) -> np.ndarray:
    """Intersect arbitrary image coordinates, including subpixel coordinates, with the heightfield."""
    rays = np.ones((len(pixels_xy), 3), dtype=np.float64)
    rays[:, :2] = (pixels_xy - [intrinsics["cx"], intrinsics["cy"]]) / [
        intrinsics["fx"],
        intrinsics["fy"],
    ]
    directions = rays @ c2w[:3, :3].T
    origin = c2w[:3, 3].astype(np.float64, copy=True)
    grid = ground.heights_m
    rows, cols = grid.shape
    x0, x1, y0, y1 = ground.bounds_xy
    scale = np.array([(cols - 1) / (x1 - x0), (rows - 1) / (y1 - y0)])
    origin[:2] = (origin[:2] - [x0, y0]) * scale
    directions[:, :2] *= scale

    # Clip to the heightfield bounds first. The Z slab skips rays that never reach the mesh.
    enter = np.full(len(directions), min_depth_m, dtype=np.float64)
    leave = np.full_like(enter, max_depth_m)
    for axis, (lower, upper) in enumerate(((0, cols - 1), (0, rows - 1), (grid.min(), grid.max()))):
        rate = directions[:, axis]
        stationary = np.abs(rate) < 1e-12
        first = np.divide(
            lower - origin[axis], rate, out=np.full_like(rate, -np.inf), where=~stationary
        )
        last = np.divide(
            upper - origin[axis], rate, out=np.full_like(rate, np.inf), where=~stationary
        )
        enter = np.maximum(enter, np.minimum(first, last))
        leave = np.minimum(leave, np.maximum(first, last))
        if not lower <= origin[axis] <= upper:
            leave[stationary] = -np.inf

    depth = np.full(len(directions), np.nan, dtype=np.float32)
    eps = 1e-9
    active = np.flatnonzero(enter <= leave + eps)
    cell_limit = np.array([cols - 2, rows - 2])
    while active.size:
        start = enter[active]
        direction = directions[active]
        xy_rate = direction[:, :2]
        cell_xy = origin[:2] + start[:, None] * xy_rate
        # A ray starting at a grid line enters the cell on its travel side.
        cell = np.clip(np.floor(cell_xy + eps * np.sign(xy_rate)).astype(np.intp), 0, cell_limit)
        x, y = cell.T
        boundary = cell + (xy_rate > 0)
        crossing = np.divide(
            boundary - origin[:2],
            xy_rate,
            out=np.full_like(xy_rate, np.inf),
            where=np.abs(xy_rate) >= 1e-12,
        ).min(axis=1)
        end = np.minimum(leave[active], crossing)

        z00, z10, z01, z11 = grid[y, x], grid[y, x + 1], grid[y + 1, x], grid[y + 1, x + 1]
        sx = np.column_stack((z10 - z00, z11 - z01))
        sy = np.column_stack((z11 - z10, z01 - z00))
        ox, oy = (origin[:2] - cell).T
        numerator = z00[:, None] + sx * ox[:, None] + sy * oy[:, None] - origin[2]
        denominator = direction[:, 2, None] - sx * xy_rate[:, 0, None] - sy * xy_rate[:, 1, None]
        roots = np.divide(
            numerator,
            denominator,
            out=np.full_like(numerator, np.inf),
            where=np.abs(denominator) >= 1e-12,
        )
        in_cell = (roots >= start[:, None] - eps) & (roots <= end[:, None] + eps)
        delta = (ox - oy)[:, None] + np.where(in_cell, roots, 0) * (xy_rate[:, 0] - xy_rate[:, 1])[
            :, None
        ]
        on_triangle = np.column_stack((delta[:, 0] >= -eps, delta[:, 1] <= eps))
        best = np.where(in_cell & on_triangle & (roots > min_depth_m), roots, np.inf).min(axis=1)
        hit = np.isfinite(best)
        depth[active[hit]] = best[hit]
        advance = ~hit & (crossing < leave[active] - eps)
        enter[active[advance]] = np.maximum(start[advance], crossing[advance]) + eps
        active = active[advance]

    return depth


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


def physics_scene_for_rollout(rollout: ArtifactRecord) -> Path:
    """Resolve the recorded collision asset relative to a local or archived rollout."""
    artifact_id = rollout.meta.summary.get("physics_scene_asset_id")
    if not artifact_id or Path(artifact_id).name != artifact_id or artifact_id in (".", ".."):
        raise ValueError("The rollout needs a valid recorded physics_scene_asset_id")
    for ancestor in rollout.path.parents:
        candidate = ancestor / "scenes" / artifact_id
        if (candidate / "scene_graph.json").is_file():
            return candidate
    raise FileNotFoundError(
        f"Missing recorded collision artifact {artifact_id} alongside {rollout.path}"
    )


@register_op
class LoadRecordedRolloutOp(BaseOperator):
    spec = OperatorSpec(
        name="native.load.rollout",
        stage="ingest",
        produces=[ArtifactKind.ROLLOUT_EPISODE],
        description="Reuse a recorded rollout artifact with its original camera and physics provenance.",
    )

    def run(self, inputs: dict[ArtifactKind, ArtifactRecord], ctx: ExecutionContext) -> dict:
        record = ArtifactRecord.from_dir(Path(ctx.params["path"]))
        if (
            record.kind != ArtifactKind.ROLLOUT_EPISODE
            or record.artifact_id != ctx.params["artifact_id"]
        ):
            raise ValueError("Expected the supplied rollout artifact and its original ID")
        return {record.kind: record}
