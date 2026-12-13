"""Render an existing S10 rollout and compare against independent TLS depth."""

from __future__ import annotations

import json
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path

import h5py
import imageio.v2 as imageio
import numpy as np

from wf.core.storage import write_json
from wf.native.oxford_spires_lidar import load_json, project_mobile_depth
from wf.native.render_geometry import (
    GroundSurface,
    intersect_ground_rays,
    intersect_ground_surface,
    load_ground_surface,
    robot_visibility_mask,
    zbuffer_composite_frame,
)

_CAMERAS = ("cam_front", "cam_back", "cam_left", "cam_right", "third_person")
_SPLAT_KEYS = ("means", "scales", "quats", "opacities", "sh0", "shN")
_TLS_GAP_CHOICES = (1, 3)
_WORLD_SUPPORT_RADIUS_M = 0.12
_WORLD_SUPPORT_MAX_SPAN_PX = 24
_NEAR_SURFACE_RADIUS_M = 0.05
_NEAR_SURFACE_HEIGHT_TOL_M = 0.03


@dataclass(frozen=True)
class _TLSReturns:
    pixels: np.ndarray
    depth_m: np.ndarray
    height_above_ground_m: np.ndarray
    world_xyz: np.ndarray | None = None


class _GroundEvidence(IntEnum):
    OUTSIDE_GROUND = 0
    NO_RETURN = 1
    HEIGHT_MISMATCH = 2
    DEPTH_MISMATCH = 3
    DIRECT_GROUND = 4
    INTERPOLATED_GROUND = 5
    FOREGROUND_GUARD = 6
    WORLD_GROUND = 7
    GROUND_BEFORE_FAR_RETURN = 8


def _project_tls_returns(tls_points, c2w, intr, width, height, ground) -> _TLSReturns:
    pixels, depth, indices = project_mobile_depth(tls_points, c2w, intr, width, height)
    xyz = tls_points[indices]
    return _TLSReturns(pixels, depth, xyz[:, 2] - ground.height_at(xyz[:, :2]), xyz)


def _tls_depth_tolerance(ground_depth: np.ndarray) -> np.ndarray:
    # Both pixel quantization and heightfield error grow at grazing angles.
    return 0.10 + 0.025 * ground_depth


def _tls_subpixel_ground(
    xyz: np.ndarray,
    ground: GroundSurface,
    c2w: np.ndarray,
    intrinsics: dict[str, float],
    ground_range_m: float,
) -> tuple[np.ndarray, np.ndarray]:
    camera = (xyz - c2w[:3, 3]) @ c2w[:3, :3]
    focal = [intrinsics["fx"], intrinsics["fy"]]
    principal = [intrinsics["cx"], intrinsics["cy"]]
    projected = camera[:, :2] / camera[:, 2, None] * focal + principal
    return projected, intersect_ground_rays(
        ground, c2w, intrinsics, projected, max_depth_m=ground_range_m
    )


def _fill_ground_gaps(direct, passable, ground_depth, tolerance, *, max_gap_px):
    """Bridge short gaps between two measured endpoints along each image axis."""
    result = np.zeros_like(direct)
    for seeds, allowed, depth, limits, filled in (
        (direct, passable, ground_depth, tolerance, result),
        (direct.T, passable.T, ground_depth.T, tolerance.T, result.T),
    ):
        edges = np.abs(np.diff(depth, axis=1)) <= np.minimum(limits[:, :-1], limits[:, 1:])
        width = seeds.shape[1]
        for gap in range(1, min(max_gap_px, width - 2) + 1):
            count = width - gap - 1
            bracketed = seeds[:, :count] & seeds[:, gap + 1 :]
            for offset in range(gap + 1):
                bracketed &= edges[:, offset : offset + count]
            for offset in range(1, gap + 1):
                bracketed &= allowed[:, offset : offset + count]
            for offset in range(1, gap + 1):
                filled[:, offset : offset + count] |= bracketed
    return result & ~direct


def _projected_paths_are_clear(start_px, end_px, passable, depth, tolerance):
    """Check every pixel along each segment for barriers and depth jumps."""
    offset = end_px - start_px
    span = np.max(np.abs(offset), axis=1)
    steps = np.arange(1 + span.max())
    fraction = np.minimum(steps / np.maximum(span[:, None], 1), 1)
    x, y = (
        np.rint(start_px[:, None] + fraction[..., None] * offset[:, None])
        .astype(np.intp)
        .transpose(2, 0, 1)
    )
    path_depth = depth[y, x]
    limits = tolerance[y, x]
    return passable[y, x].all(axis=1) & (
        np.abs(np.diff(path_depth, axis=1)) <= np.minimum(limits[:, :-1], limits[:, 1:])
    ).all(axis=1)


def _ground_paths_are_clear(start_px, end_px, start_xy, end_xy, ground, passable, depth, tolerance):
    clear = _projected_paths_are_clear(start_px, end_px, passable, depth, tolerance)
    # A curb can be shallow in camera Z but abrupt in world height. Reject paths
    # whose terrain does not follow the local grade between the two endpoints.
    fractions = np.linspace(0, 1, 7)
    xy = start_xy[:, None] + fractions[None, :, None] * (end_xy - start_xy)[:, None]
    z = ground.height_at(xy)
    grade = z[:, :1] + fractions * (z[:, -1:] - z[:, :1])
    run = np.linalg.norm(end_xy - start_xy, axis=1)
    return (
        clear & (np.abs(z - grade) <= 0.03).all(axis=1) & (np.abs(z[:, -1] - z[:, 0]) <= 0.5 * run)
    )


def _world_ground_support(
    ground, c2w, intrinsics, depth, tolerance, passable, candidates, seed_px, seed_xy
):
    """Restore unmeasured ground bracketed by nearby visible TLS samples in world XY."""
    from scipy.spatial import cKDTree

    result = np.zeros_like(candidates)
    yy, xx = np.nonzero(candidates)
    if not len(xx) or len(seed_xy) < 2:
        return result
    tree = cKDTree(seed_xy)
    fx, fy, cx, cy = (intrinsics[key] for key in ("fx", "fy", "cx", "cy"))
    neighbor_count = min(len(seed_xy), 24)
    for begin in range(0, len(xx), 4096):
        section = slice(begin, begin + 4096)
        x, y = xx[section], yy[section]
        px = np.column_stack((x, y))
        ray = np.column_stack(((x + 0.5 - cx) / fx, (y + 0.5 - cy) / fy, np.ones(len(x))))
        xy = (ray @ c2w[:2, :3].T) * depth[y, x, None] + c2w[:2, 3]
        distance, neighbor = tree.query(
            xy, k=neighbor_count, distance_upper_bound=_WORLD_SUPPORT_RADIUS_M
        )
        neighbor = np.minimum(neighbor, len(seed_xy) - 1)
        offset = seed_xy[neighbor] - xy[:, None]
        screen_span = np.max(np.abs(seed_px[neighbor] - px[:, None]), axis=2)
        close = (
            (distance > 1e-6) & np.isfinite(distance) & (screen_span <= _WORLD_SUPPORT_MAX_SPAN_PX)
        )
        clear_sides = []
        for axis, sign in ((0, -1), (0, 1), (1, -1), (1, 1)):
            side = close & (sign * offset[..., axis] > np.abs(offset[..., 1 - axis]))
            selected = np.flatnonzero(np.any(side, axis=1))
            clear = np.zeros(len(x), dtype=bool)
            if len(selected):
                nearest = neighbor[selected, np.argmax(side[selected], axis=1)]
                clear[selected] = _ground_paths_are_clear(
                    px[selected],
                    seed_px[nearest],
                    xy[selected],
                    seed_xy[nearest],
                    ground,
                    passable,
                    depth,
                    tolerance,
                )
            clear_sides.append(clear)
        left, right, down, up = clear_sides
        result[y, x] = (left & right) | (down & up)
    return result


def _near_ground_supported(hit_px, hit_xyz, seed_px, seed_xyz, passable, depth, tolerance):
    """Require two independent TLS points close to each first hit on a clear surface."""
    from scipy.spatial import cKDTree

    supported = np.zeros(len(hit_px), dtype=bool)
    if not len(hit_px) or len(seed_px) < 2:
        return supported
    tree = cKDTree(seed_xyz[:, :2])
    for begin in range(0, len(hit_px), 1024):
        section = slice(begin, begin + 1024)
        px, xyz = hit_px[section], hit_xyz[section]
        distance, neighbor = tree.query(
            xyz[:, :2], k=min(len(seed_px), 12), distance_upper_bound=_NEAR_SURFACE_RADIUS_M
        )
        neighbor = np.minimum(neighbor, len(seed_px) - 1)
        nearby_px = seed_px[neighbor]
        nearby_z = seed_xyz[neighbor, 2]
        spans = np.max(np.abs(nearby_px - px[:, None]), axis=2)
        matches = (
            np.isfinite(distance)
            & (np.abs(nearby_z - xyz[:, 2, None]) <= _NEAR_SURFACE_HEIGHT_TOL_M)
            & (spans <= _WORLD_SUPPORT_MAX_SPAN_PX)
        )
        hit, rank = np.nonzero(matches)
        if len(hit):
            clear = _projected_paths_are_clear(
                px[hit], nearby_px[hit, rank], passable, depth, tolerance
            )
            supported[section] = np.bincount(hit[clear], minlength=len(px)) >= 2
    return supported


def _ground_before_far_returns(
    ground,
    c2w,
    intrinsics,
    ground_range_m,
    returns,
    depth,
    tolerance,
    passable,
    protected,
    covered,
    blocked_by_gs,
    ground_return,
    seeds,
):
    """Check that a farther TLS return lies behind a separately observed near surface."""
    result = np.zeros_like(depth, dtype=bool)
    x, y = returns.pixels.T
    farther = (
        ground_return
        & covered[y, x]
        & ~protected[y, x]
        & (returns.depth_m > depth[y, x] + tolerance[y, x])
    )
    if not np.any(farther & blocked_by_gs[y, x]) or np.count_nonzero(seeds) < 2:
        return result
    pixel = returns.pixels[farther]
    x, y = pixel.T
    _, fractional_depth = _tls_subpixel_ground(
        returns.world_xyz[farther], ground, c2w, intrinsics, ground_range_m
    )
    center_depth = depth[y, x]
    valid = (
        returns.depth_m[farther] > fractional_depth + _tls_depth_tolerance(fractional_depth)
    ) & (np.abs(fractional_depth - center_depth) <= tolerance[y, x])
    # Farther returns on this visible surface are passable, but only direct
    # ground observations seed support. Foreground and atlas holes still stop a path.
    near_surface = passable.copy()
    near_surface[y[valid], x[valid]] = True
    target_px = pixel[valid & blocked_by_gs[y, x]]
    tx, ty = target_px.T
    fx, fy, cx, cy = (intrinsics[key] for key in ("fx", "fy", "cx", "cy"))
    rays = np.column_stack(((tx + 0.5 - cx) / fx, (ty + 0.5 - cy) / fy, np.ones(len(tx))))
    hit_xyz = (rays @ c2w[:3, :3].T) * depth[ty, tx, None] + c2w[:3, 3]
    supported = _near_ground_supported(
        target_px,
        hit_xyz,
        returns.pixels[seeds],
        returns.world_xyz[seeds],
        near_surface,
        depth,
        tolerance,
    )
    result[ty[supported], tx[supported]] = True
    return result


def _tls_ground_visibility(
    ground_depth: np.ndarray,
    returns: _TLSReturns,
    *,
    max_gap_px: int = 3,
    atlas_covered: np.ndarray | None = None,
    world_geometry: tuple[GroundSurface, np.ndarray, dict[str, float]] | None = None,
    blocked_by_gs: np.ndarray | None = None,
    ground_range_m: float = 10.0,
    recover_before_far_return: bool = True,
    diagnostics: dict[str, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Classify directly measured ground and nearby foreground at the texture boundary."""
    pixels, depth, height_above_ground = (
        returns.pixels,
        returns.depth_m,
        returns.height_above_ground_m,
    )
    x, y = pixels.T
    surface_depth = ground_depth[y, x]
    depth_tolerance = _tls_depth_tolerance(ground_depth)
    tolerance = depth_tolerance[y, x]
    height_matches = np.abs(height_above_ground) <= 0.05
    depth_matches = np.abs(depth - surface_depth) <= tolerance
    on_surface = height_matches & depth_matches
    in_front = (depth < surface_depth - tolerance) & (
        (height_above_ground > 0.05) | ~np.isfinite(height_above_ground)
    )
    measured = np.zeros(ground_depth.shape, dtype=bool)
    measured[y, x] = True
    direct = np.zeros_like(measured)
    direct[y[on_surface], x[on_surface]] = True
    foreground = np.zeros_like(measured)
    foreground[y[in_front], x[in_front]] = True

    # Keep a one-pixel guard at measured silhouettes, including diagonal neighbors.
    near_foreground = foreground.copy()
    near_foreground[:, 1:] |= foreground[:, :-1]
    near_foreground[:, :-1] |= foreground[:, 1:]
    protected = near_foreground.copy()
    protected[1:, :] |= near_foreground[:-1, :]
    protected[:-1, :] |= near_foreground[1:, :]
    valid = np.isfinite(ground_depth)
    passable = valid & (~measured | direct) & ~protected
    if atlas_covered is not None:
        passable &= atlas_covered
    # A conflicting observation or an atlas hole is a barrier. Filled pixels never seed a bridge.
    interpolated = _fill_ground_gaps(
        direct & passable, passable, ground_depth, depth_tolerance, max_gap_px=max_gap_px
    )
    interpolated &= ~measured
    world_supported = np.zeros_like(measured)
    before_far_return = np.zeros_like(measured)
    if world_geometry is not None and blocked_by_gs is not None and returns.world_xyz is not None:
        seed = on_surface & passable[y, x]
        world_supported = _world_ground_support(
            *world_geometry,
            ground_depth,
            depth_tolerance,
            passable,
            blocked_by_gs & passable & ~measured & ~interpolated,
            pixels[seed],
            returns.world_xyz[seed, :2],
        )
        if recover_before_far_return and atlas_covered is not None:
            before_far_return = _ground_before_far_returns(
                *world_geometry,
                ground_range_m,
                returns,
                ground_depth,
                depth_tolerance,
                passable,
                protected,
                atlas_covered,
                blocked_by_gs,
                height_matches,
                seed,
            )
    if diagnostics is not None:
        evidence = np.zeros(measured.shape, dtype=np.uint8)
        evidence[valid] = _GroundEvidence.NO_RETURN
        evidence[y[~height_matches], x[~height_matches]] = _GroundEvidence.HEIGHT_MISMATCH
        evidence[y[height_matches & ~depth_matches], x[height_matches & ~depth_matches]] = (
            _GroundEvidence.DEPTH_MISMATCH
        )
        evidence[direct] = _GroundEvidence.DIRECT_GROUND
        evidence[interpolated] = _GroundEvidence.INTERPOLATED_GROUND
        evidence[world_supported] = _GroundEvidence.WORLD_GROUND
        evidence[before_far_return] = _GroundEvidence.GROUND_BEFORE_FAR_RETURN
        evidence[protected] = _GroundEvidence.FOREGROUND_GUARD
        evidence[~valid] = _GroundEvidence.OUTSIDE_GROUND
        diagnostics["tls_ground_evidence"] = evidence
    supported = direct | interpolated | world_supported | before_far_return
    return supported & ~protected, protected


def _apply_ground_texture(
    rgb: np.ndarray,
    gs_depth: np.ndarray,
    gs_alpha: np.ndarray,
    c2w: np.ndarray,
    intrinsics: dict[str, float],
    ground: GroundSurface,
    texture,
    *,
    ground_range_m: float = 10.0,
    photo_weight: float = 1.0,
    tls_returns: _TLSReturns | None = None,
    tls_ground_max_gap_px: int = 3,
    tls_world_support: bool = True,
    tls_recover_before_far_return: bool = True,
    diagnostics: dict[str, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Blend calibrated photo ground texture onto unobstructed TLS ground pixels."""
    height, width = rgb.shape[:2]
    g_depth, g_hit = intersect_ground_surface(
        ground, c2w, intrinsics, width, height, max_depth_m=ground_range_m
    )
    if diagnostics is not None:
        diagnostics.update(
            ground_depth_m=g_depth,
            ground_hit=g_hit,
            atlas_covered=np.zeros_like(g_hit),
            foreground_protected=np.zeros_like(g_hit),
            tls_ground_restored=np.zeros_like(g_hit),
            tls_foreground_protected=np.zeros_like(g_hit),
        )
    if not np.any(g_hit):
        return rgb, gs_depth, gs_alpha
    photo_rgb, covered = texture.project(g_depth, g_hit, c2w, intrinsics)
    if diagnostics is not None:
        diagnostics["atlas_covered"] = covered
    if not np.any(covered):
        return rgb, gs_depth, gs_alpha

    # Do not paint ground texture over genuine vertical obstacles (walls/curbs/shrubs).
    y, x = np.nonzero(covered)
    gs_d = gs_depth[y, x]
    gs_a = gs_alpha[y, x]
    gd = g_depth[y, x]
    closer = (gs_a >= 0.5) & np.isfinite(gs_d) & (gs_d > 0.1) & (gs_d < gd - 0.15)
    keep = np.ones(len(y), dtype=bool)
    if np.any(closer):
        cy, cx, cd = y[closer], x[closer], gs_d[closer]
        dx = (cx + 0.5 - intrinsics["cx"]) / intrinsics["fx"]
        dy = (cy + 0.5 - intrinsics["cy"]) / intrinsics["fy"]
        ray = np.column_stack((dx, dy, np.ones_like(dx)))
        pts = (ray @ c2w[:3, :3].T) * cd[:, None] + c2w[:3, 3]
        h_above = pts[:, 2] - ground.height_at(pts[:, :2])
        is_obstacle = (~np.isfinite(h_above)) | (h_above > 0.22)
        keep[closer] = ~is_obstacle
    if tls_returns is not None:
        blocked_by_gs = np.zeros_like(covered)
        blocked_by_gs[y, x] = ~keep
        supported, protected = _tls_ground_visibility(
            g_depth,
            tls_returns,
            max_gap_px=tls_ground_max_gap_px,
            atlas_covered=covered,
            world_geometry=(ground, c2w, intrinsics) if tls_world_support else None,
            blocked_by_gs=blocked_by_gs,
            ground_range_m=ground_range_m,
            recover_before_far_return=tls_recover_before_far_return,
            diagnostics=diagnostics,
        )
        if diagnostics is not None:
            restored = ~keep & supported[y, x]
            diagnostics["tls_ground_restored"][y[restored], x[restored]] = True
            diagnostics["tls_foreground_protected"] = covered & protected
        keep = (keep | supported[y, x]) & ~protected[y, x]
    if diagnostics is not None:
        diagnostics["foreground_protected"][y[~keep], x[~keep]] = True

    if not np.any(keep):
        return rgb, gs_depth, gs_alpha
    y, x, gd = y[keep], x[keep], gd[keep]
    fade = np.clip((ground_range_m - gd) / 1.5, 0.0, 1.0)
    weight = (photo_weight * fade)[:, None]
    out_rgb = rgb.copy()
    out_rgb[y, x] = np.rint(
        (1.0 - weight) * rgb[y, x].astype(np.float32) + weight * photo_rgb[y, x].astype(np.float32)
    ).astype(np.uint8)
    out_depth = gs_depth.copy()
    out_alpha = gs_alpha.copy()
    strong = weight[:, 0] >= 0.5
    out_depth[y[strong], x[strong]] = gd[strong]
    out_alpha[y[strong], x[strong]] = np.maximum(out_alpha[y[strong], x[strong]], 0.99)
    return out_rgb, out_depth, out_alpha


def _resolve_photo_capture(scene: Path, tls_capture: Path) -> Path:
    """Prefer the calibrated pinhole RawCapture that trained the visual scene (e.g. side_ab 257 views)."""
    artifacts_raw = tls_capture.parent
    scene_meta = scene / "artifact.json"
    if scene_meta.is_file():
        for parent_id in load_json(scene_meta).get("parent_artifacts", []):
            prep = artifacts_raw / parent_id
            prep_meta = prep / "artifact.json"
            if prep_meta.is_file():
                for grand_id in load_json(prep_meta).get("parent_artifacts", []):
                    cand = artifacts_raw / grand_id
                    if (cand / "colmap" / "sparse" / "0").is_dir() and (
                        cand / "tls" / "cropped_local.npy"
                    ).is_file():
                        return cand
    return tls_capture


def _measure(depth, alpha, pixels, target, ground_hits, fg_depth, depth_bias_m):
    u, v = pixels.T
    predicted = depth[v, u]
    coverage = (alpha[v, u] >= 0.5) & np.isfinite(predicted) & (predicted > 0.05)
    near = (target >= 2) & (target <= 8)
    ground = ground_hits & (target <= 8)
    errors = np.abs(predicted[near & coverage] - target[near & coverage])
    stats = {
        "reference_2_8m": int(near.sum()),
        "covered_2_8m": int((near & coverage).sum()),
        "near_ground_rays": int(ground.sum()),
        "near_ground_missing": int((ground & ~coverage).sum()),
        "occlusion_reference_rays": 0,
        "occlusion_disagreement": 0,
    }
    if fg_depth is not None:
        fg = fg_depth[v, u]
        valid_fg = robot_visibility_mask(fg)
        vis = robot_visibility_mask(fg, predicted, depth_bias_m=depth_bias_m, bg_alpha=alpha[v, u])
        ref_vis = robot_visibility_mask(fg, target, depth_bias_m=depth_bias_m)
        stats["occlusion_reference_rays"] = int(valid_fg.sum())
        stats["occlusion_disagreement"] = int((valid_fg & (vis != ref_vis)).sum())
    return stats, errors


def _summary(totals, histogram):
    count = int(histogram.sum())
    index = int(np.searchsorted(np.cumsum(histogram), np.ceil(0.90 * count))) if count else 0
    return {
        **totals,
        "coverage_2_8m": totals["covered_2_8m"] / max(1, totals["reference_2_8m"]),
        "near_ground_missing_fraction": (
            totals["near_ground_missing"] / totals["near_ground_rays"]
            if totals["near_ground_rays"]
            else None
        ),
        "occlusion_disagreement_fraction": (
            totals["occlusion_disagreement"] / totals["occlusion_reference_rays"]
            if totals["occlusion_reference_rays"]
            else None
        ),
        "abs_depth_p90_m": round((index + 1) * 0.01, 3) if count else None,
        "abs_depth_p90_bin_m": 0.01,
    }


def render_episode(
    episode: Path,
    output: Path,
    render_frame: Callable,
    cameras: tuple[str, ...],
    tls_points: np.ndarray,
    ground: GroundSurface,
    depth_bias_m: float,
    *,
    audit_frame=None,
    surface_probe=None,
    ground_texture=None,
    ground_texture_stats: dict | None = None,
    ground_range_m: float = 10.0,
    ground_photo_weight: float = 1.0,
    tls_ground_max_gap_px: int = 3,
) -> dict:
    """Stream raw backgrounds, depth, and third-person composite (plus optional ground texture) to disk."""
    if tls_ground_max_gap_px not in _TLS_GAP_CHOICES:
        raise ValueError(f"tls_ground_max_gap_px must be one of {_TLS_GAP_CHOICES}")
    output.mkdir(parents=True, exist_ok=True)
    meta = load_json(episode / "meta.json")
    intrinsics = meta["extra"]["camera_intrinsics"]
    fps = meta["fps"]
    totals = {name: {} for name in cameras}
    histograms = {name: np.zeros(10_001, dtype=np.int64) for name in cameras}
    audits = {}
    paths = {name: output / f"{name}_background.mp4" for name in cameras}
    composite = output / "third_person_composited.mp4"
    side_by_side = output / "sync_demo.mp4"
    side_by_side_tex = output / "sync_demo_textured.mp4"
    with ExitStack() as stack:
        source = stack.enter_context(h5py.File(episode / "telemetry.h5", "r"))
        timestamps = source["timestamps"][:]
        if not len(timestamps):
            raise ValueError(f"No frames recorded in {episode}")
        if surface_probe is not None:
            from wf.integrations.gsplat.surface_audit import AUDIT_FRAMES, depth_groups

            surface_dir = output / "surface_0011"
            surface_dir.mkdir(exist_ok=True)
            surface_log = stack.enter_context((surface_dir / "frames.jsonl").open("w"))
        target = stack.enter_context(h5py.File(output / "background_depth.h5", "w"))
        target.attrs["depth_mode"] = "camera_z_m"
        target.attrs["invalid_depth"] = "nan (alpha < 0.5 or invalid projected depth)"
        target["timestamps"] = timestamps
        log = stack.enter_context((output / "frames.jsonl").open("w", encoding="utf-8"))
        video_args = dict(fps=fps, codec="libx264", quality=8, macro_block_size=1)
        writers = {
            name: stack.enter_context(imageio.get_writer(str(path), **video_args))
            for name, path in paths.items()
        }
        fg_depths, reader, merged_writer, sync_writer, sync_tex_writer = (
            None,
            None,
            None,
            None,
            None,
        )
        if "third_person" in cameras:
            fg_depths = source["sensors/fg_depth_third_person"]
            if len(fg_depths) != len(timestamps):
                raise ValueError(f"Foreground depth is out of sync in {episode}")
            reader = stack.enter_context(
                imageio.get_reader(str(episode / "videos" / "third_person_fg.mp4"))
            )
            merged_writer = stack.enter_context(imageio.get_writer(str(composite), **video_args))
            if "cam_front" in cameras:
                sync_writer = stack.enter_context(
                    imageio.get_writer(str(side_by_side), **video_args)
                )
                if ground_texture is not None:
                    sync_tex_writer = stack.enter_context(
                        imageio.get_writer(str(side_by_side_tex), **video_args)
                    )
        poses = {}
        for camera in cameras:
            poses[camera] = source[f"cameras/{camera}_c2w"]
            if len(poses[camera]) != len(timestamps):
                raise ValueError(f"Camera {camera} is out of sync in {episode}")
            k = intrinsics[camera]
            width, height = int(k["width"]), int(k["height"])
            group = target.create_group(camera)
            for key in ("depth_m", "alpha"):
                group.create_dataset(
                    key,
                    (len(timestamps), height, width),
                    dtype="f4",
                    chunks=(1, height, width),
                    compression="lzf",
                )
        for index, timestamp in enumerate(timestamps):
            merged_rgb, front_rgb = None, None
            merged_tex_rgb, front_tex_rgb = None, None
            for camera in cameras:
                k = intrinsics[camera]
                width, height = int(k["width"]), int(k["height"])
                intr = [k[name] for name in ("fx", "fy", "cx", "cy")]
                c2w = poses[camera][index]
                rgb, depth, alpha = render_frame(c2w, intr, width, height)
                valid = (alpha >= 0.5) & np.isfinite(depth) & (depth > 0.05)
                target[f"{camera}/depth_m"][index] = np.where(valid, depth, np.nan)
                target[f"{camera}/alpha"][index] = alpha
                writers[camera].append_data(np.ascontiguousarray(rgb))
                fg_depth = (
                    fg_depths[index] if camera == "third_person" and fg_depths is not None else None
                )
                # TLS references use the same camera matrix as the visual renderer (always raw 3DGS).
                tls_returns = _project_tls_returns(tls_points, c2w, intr, width, height, ground)
                if audit_frame is not None and camera == "cam_front":
                    audit = audit_frame(output, index, c2w, intr, rgb, tls_returns)
                    if audit is not None:
                        audits[str(index)] = audit
                pixels = tls_returns.pixels
                reference = tls_returns.depth_m
                height_above_ground = tls_returns.height_above_ground_m
                ground_hits = np.abs(height_above_ground) <= 0.15
                stats, errors = _measure(
                    depth, alpha, pixels, reference, ground_hits, fg_depth, depth_bias_m
                )
                for key, value in stats.items():
                    totals[camera][key] = totals[camera].get(key, 0) + value
                histograms[camera] += np.bincount(
                    np.minimum((errors / 0.01).astype(np.int64), 10_000), minlength=10_001
                )
                log.write(
                    json.dumps(
                        {
                            "frame": index,
                            "time_s": round(float(timestamp - timestamps[0]), 5),
                            "camera": camera,
                            **stats,
                            "abs_depth_p90_m": float(np.percentile(errors, 90))
                            if len(errors)
                            else None,
                        }
                    )
                    + "\n"
                )
                tex_rgb, tex_depth, tex_alpha = rgb, depth, alpha
                if ground_texture is not None and camera in ("third_person", "cam_front"):
                    tex_rgb, tex_depth, tex_alpha = _apply_ground_texture(
                        rgb,
                        depth,
                        alpha,
                        c2w,
                        k,
                        ground,
                        ground_texture,
                        ground_range_m=ground_range_m,
                        photo_weight=ground_photo_weight,
                        tls_returns=tls_returns,
                        tls_ground_max_gap_px=tls_ground_max_gap_px,
                    )
                if surface_probe is not None:
                    keep = (reference >= 0.5) & (reference < 15)
                    u, v = pixels[keep].T
                    z = reference[keep]
                    raw = depth[v, u], alpha[v, u]
                    textured = tex_depth[v, u], tex_alpha[v, u]
                    extra = None
                    if index in AUDIT_FRAMES and len(z):
                        extra = surface_probe(c2w, intr, width, height, u, v, z)
                        np.savez_compressed(
                            surface_dir / f"{camera}_{index:06d}.npz",
                            pixels=pixels[keep],
                            tls_z=z,
                            ground=ground_hits[keep],
                            expected_z=raw[0],
                            alpha=raw[1],
                            textured_z=textured[0],
                            textured_alpha=textured[1],
                            before=extra[0],
                            after=extra[1],
                            d50_upper_m=extra[2],
                        )
                    rows = depth_groups(z, ground_hits[keep], raw, textured, extra)
                    surface_log.write(
                        json.dumps(dict(frame=index, camera=camera, groups=rows)) + "\n"
                    )
                if fg_depth is not None:
                    fg_rgb = np.asarray(reader.get_next_data())
                    if fg_rgb.shape != rgb.shape or fg_depth.shape != depth.shape:
                        raise ValueError(
                            f"Foreground size differs from the recorded camera in {episode}"
                        )
                    merged_rgb = zbuffer_composite_frame(
                        fg_rgb,
                        fg_depth,
                        rgb,
                        depth,
                        depth_bias_m=depth_bias_m,
                        bg_alpha=alpha,
                    )
                    merged_writer.append_data(np.ascontiguousarray(merged_rgb))
                    if sync_tex_writer is not None:
                        merged_tex_rgb = zbuffer_composite_frame(
                            fg_rgb,
                            fg_depth,
                            tex_rgb,
                            tex_depth,
                            depth_bias_m=depth_bias_m,
                            bg_alpha=tex_alpha,
                        )
                elif camera == "cam_front":
                    front_rgb = rgb
                    front_tex_rgb = tex_rgb
            if sync_writer is not None:
                # The archived Keble rollout records identical dimensions for these cameras.
                sync_writer.append_data(
                    np.ascontiguousarray(np.concatenate((merged_rgb, front_rgb), axis=1))
                )
            if sync_tex_writer is not None:
                sync_tex_writer.append_data(
                    np.ascontiguousarray(np.concatenate((merged_tex_rgb, front_tex_rgb), axis=1))
                )
        if reader is not None and reader.count_frames() != len(timestamps):
            raise ValueError(f"Foreground video frame count differs from telemetry in {episode}")

    videos = [path.name for path in paths.values()]
    if "third_person" in cameras:
        videos.append(composite.name)
        if "cam_front" in cameras:
            videos.append(side_by_side.name)
            if ground_texture is not None:
                videos.append(side_by_side_tex.name)
    result = {
        "frames": len(timestamps),
        "fps": fps,
        "videos": videos,
        **({"prefix_alpha_by_frame": audits} if audits else {}),
        "views": {camera: _summary(totals[camera], histograms[camera]) for camera in cameras},
        **({"ground_texture": ground_texture_stats} if ground_texture_stats else {}),
    }
    write_json(output / "summary.json", result)
    return result


def _ground_assets(tls_scene: Path) -> tuple[Path, GroundSurface]:
    graph = load_json(tls_scene / "scene_graph.json")
    capture = Path(graph["extra"]["raw_capture_dir"])
    if not capture.is_dir():
        capture = tls_scene.parent.parent / "raw_captures" / capture.name
    terrain = tls_scene / graph["extra"]["terrain_spec_relpath"]
    return capture, load_ground_surface(terrain.parent, load_json(terrain))


def replay(scene: Path, rollout: Path, tls_scene: Path, output: Path, params: dict) -> dict:
    import torch

    from wf.integrations.gsplat.train import camera_matrix, composite_background, render

    cameras = tuple(params["cameras"])
    if (
        not cameras
        or len(set(cameras)) != len(cameras)
        or any(name not in _CAMERAS for name in cameras)
    ):
        raise ValueError(f"Camera list must contain distinct names from {_CAMERAS}")
    if not np.isfinite(params["depth_bias_m"]) or params["depth_bias_m"] < 0:
        raise ValueError("depth_bias_m must be finite and nonnegative")
    if not torch.cuda.is_available():
        raise RuntimeError("gsplat replay requires the isolated CUDA environment")
    torch.cuda.reset_peak_memory_stats()
    with np.load(scene / "visual" / "checkpoint.npz", allow_pickle=False) as model:
        splats = {
            name: torch.from_numpy(model[name]).to("cuda")
            for name in _SPLAT_KEYS
            if name in model.files
        }
        degree = int(model["sh_degree"].item())
        background = str(model["background"].item()) if "background" in model.files else "black"
        rasterize_mode = (
            str(model["rasterize_mode"].item()) if "rasterize_mode" in model.files else "classic"
        )
    capture, ground = _ground_assets(tls_scene)
    tls_points = np.load(capture / "tls" / "cropped_local.npy").astype(np.float32)

    ground_texture, ground_texture_stats = None, None
    ground_range_m = float(params.get("ground_range_m", 10.0))
    ground_photo_weight = float(params.get("ground_photo_weight", 1.0))
    tls_ground_max_gap_px = params.get("tls_ground_max_gap_px", 3)
    if params.get("ground_texture", False):
        from wf.integrations.gs2d.ground_texture import build_ground_texture

        photo_capture = _resolve_photo_capture(scene, capture)
        ground_texture, ground_texture_stats = build_ground_texture(
            photo_capture, ground, texel_size_m=float(params.get("ground_texel_m", 0.02))
        )
        ground_texture_stats["raw_capture_dir"] = str(photo_capture)
        ground_texture_stats["tls_ground_max_gap_px"] = tls_ground_max_gap_px

    @torch.no_grad()
    def render_frame(c2w, intr, width, height):
        pose = torch.as_tensor(c2w, dtype=torch.float32, device="cuda")
        matrix = torch.tensor(camera_matrix(intr), dtype=torch.float32, device="cuda")
        values, alphas, _ = render(
            splats, pose, matrix, width, height, degree, rasterize_mode=rasterize_mode
        )
        rgb_t = composite_background(values[0, ..., :3], alphas[0], background, eval_mode=True)
        rgb = (rgb_t.clamp(0, 1) * 255).round().byte().cpu().numpy()
        return rgb, values[0, ..., 3].cpu().numpy(), alphas[0, ..., 0].cpu().numpy()

    @torch.no_grad()
    def surface_probe(c2w, intr, width, height, u, v, z):
        from wf.integrations.gsplat.surface_audit import sample_intervals

        pose = torch.as_tensor(c2w, dtype=torch.float32, device="cuda")
        matrix = torch.tensor(camera_matrix(intr), dtype=torch.float32, device="cuda")
        x, y = (torch.as_tensor(arr, dtype=torch.long, device="cuda") for arr in (u, v))

        def prefix(cut):
            a = render(
                splats,
                pose,
                matrix,
                width,
                height,
                degree,
                rasterize_mode=rasterize_mode,
                far=cut,
                alpha_only=True,
            )[1]
            return a[0, y, x, 0].cpu().numpy()

        return sample_intervals(z, prefix)

    @torch.no_grad()
    def audit_frame(output, index, c2w, intr, rgb, returns):
        from wf.integrations.gsplat.free_space import audit_prefixes
        from wf.integrations.gsplat.surface_audit import AUDIT_FRAMES

        if index not in AUDIT_FRAMES:
            return None
        pose = torch.as_tensor(c2w, dtype=torch.float32, device="cuda")
        matrix = torch.tensor(camera_matrix(intr), dtype=torch.float32, device="cuda")
        height, width = rgb.shape[:2]

        def clipped(cut):
            opts = dict(rasterize_mode=rasterize_mode)
            args = (splats, pose, matrix, width, height, degree)
            early = render(*args, **opts, far=cut, alpha_only=True)[1]
            values, alpha, _ = render(*args, **opts, near=cut)
            late = composite_background(values[0, ..., :3], alpha[0], background, eval_mode=True)
            return early[0, ..., 0].cpu().numpy(), (
                late.clamp(0, 1) * 255
            ).round().byte().cpu().numpy()

        return audit_prefixes(
            output / "ground_audit_0009" / f"frame_{index:06d}",
            rgb,
            returns.pixels,
            returns.depth_m,
            clipped,
        )

    episodes = sorted(path for path in rollout.glob("ep_*") if (path / "telemetry.h5").is_file())
    if not episodes:
        raise ValueError(f"No recorded episodes in {rollout}")
    result = {
        episode.name: render_episode(
            episode,
            output / episode.name,
            render_frame,
            cameras,
            tls_points,
            ground,
            float(params["depth_bias_m"]),
            surface_probe=surface_probe if params.get("audit_surface") else None,
            audit_frame=audit_frame if params.get("audit_free_space") else None,
            ground_texture=ground_texture,
            ground_texture_stats=ground_texture_stats,
            ground_range_m=ground_range_m,
            ground_photo_weight=ground_photo_weight,
            tls_ground_max_gap_px=tls_ground_max_gap_px,
        )
        for episode in episodes
    }
    return {"episodes": result, "peak_reserved_bytes": int(torch.cuda.max_memory_reserved())}
