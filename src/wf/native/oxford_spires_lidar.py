"""Prepare Oxford's image-synchronized mobile scans for a metric pinhole capture."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any
from zipfile import ZipFile

import numpy as np

from wf.core.artifacts import ArtifactKind, ArtifactMeta, ArtifactRecord
from wf.core.registry import BaseOperator, ExecutionContext, OperatorSpec, register_op
from wf.core.storage import write_json
from wf.native.oxford_spires_ingest import (
    _OXFORD_T_BASE_LIDAR_TQ,
    FrameRecord,
    _discover_nvs_root_and_load,
    _load_colmap_text,
    _tq_xyzw_to_se3,
    extract_timestamp_and_cam,
    parse_pcd_xyz,
    read_tum_trajectory,
)

SYNC_ARCHIVE = "undist-clouds-image-synced.zip"
_TIMESTAMP = re.compile(r"(?<!\d)(\d{9,11})[._](\d{1,9})(?!\d)")
_T_BASE_LIDAR = _tq_xyzw_to_se3(_OXFORD_T_BASE_LIDAR_TQ)


def timestamp_ns(name: str) -> int:
    match = _TIMESTAMP.search(Path(name).stem)
    if match is None:
        raise ValueError(f"No Oxford timestamp in {name}")
    seconds, fraction = match.groups()
    return int(seconds) * 10**9 + int(fraction.ljust(9, "0"))


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def capture_frame_sources(
    capture: Path, nvs_dir: Path, frames: list[FrameRecord], alignment: dict
) -> dict[str, str]:
    """Recover older flat names by checking the original poses in the archived frame."""
    source_file = capture / "frame_sources.json"
    if source_file.is_file():
        sources = load_json(source_file)
        if set(sources) != {frame.rel_path for frame in frames}:
            raise ValueError(f"Frame identities do not cover the COLMAP export in {capture}")
        return sources

    discovered = _discover_nvs_root_and_load(nvs_dir)
    sim3 = alignment["sim3_alignment"]
    if discovered is None or not sim3.get("aligned_to_gt_tum"):
        raise ValueError(
            "Legacy capture needs the original NVS archive and its recorded metric Sim(3)"
        )
    _, _, originals, _ = discovered
    local = np.asarray(alignment["T_local_world"])
    rotation = np.asarray(sim3["sim3_rotation"])
    translation = np.asarray(sim3["sim3_translation"])
    scale = sim3["sim3_scale"]
    poses = np.stack([frame.c2w_opencv for frame in originals])
    poses[:, :3, 3] = scale * (poses[:, :3, 3] @ rotation.T) + translation
    poses[:, :3, :3] = rotation @ poses[:, :3, :3]
    poses = local @ poses
    cameras = np.array([frame.camera_id for frame in originals])
    sources = {}
    for frame in frames:
        positions = np.linalg.norm(poses[:, :3, 3] - frame.c2w_opencv[:3, 3], axis=1)
        rotations = np.max(np.abs(poses[:, :3, :3] - frame.c2w_opencv[:3, :3]), axis=(1, 2))
        indices = np.flatnonzero(
            (cameras == frame.camera_id) & (positions < 0.002) & (rotations < 2e-5)
        )
        matches = {originals[i].rel_path for i in indices}
        identities = {(timestamp_ns(name), extract_timestamp_and_cam(name)[1]) for name in matches}
        if len(identities) != 1:
            raise ValueError(
                f"Cannot uniquely identify {frame.rel_path} in the original NVS frames"
            )
        sources[frame.rel_path] = min(matches)
    return sources


def split_capture(capture: Path, filenames: set[str]) -> set[str]:
    fixed = capture / "colmap" / "view_split.json"
    if fixed.is_file():
        by_stem = {Path(name).stem: name for name in filenames}
        requested = load_json(fixed)["holdout"]
        unknown = {Path(name).stem for name in requested} - by_stem.keys()
        if unknown:
            raise ValueError(f"Fixed holdout refers to missing frames: {sorted(unknown)}")
        holdout = {by_stem[Path(name).stem] for name in requested}
    else:
        holdout = set(load_json(capture / "splits.json")["eval"])
    if not holdout < filenames or not holdout:
        raise ValueError(f"A nonempty fixed train/holdout split is required in {capture}")
    return holdout


def nearest_index(stamps: np.ndarray, stamp: int | float) -> int:
    index = int(np.searchsorted(stamps, stamp))
    return min(
        (i for i in (index - 1, index) if 0 <= i < len(stamps)),
        key=lambda i: abs(stamps[i] - stamp),
    )


def _so3_slerp(r0: np.ndarray, r1: np.ndarray, alpha: float) -> np.ndarray:
    """Geodesic interpolation between two 3x3 rotation matrices."""
    if alpha <= 0.0:
        return r0.copy()
    if alpha >= 1.0:
        return r1.copy()
    delta = r0.T @ r1
    cos_theta = float(np.clip((np.trace(delta) - 1.0) * 0.5, -1.0, 1.0))
    theta = math.acos(cos_theta)
    if theta < 1e-8:
        return r0.copy()
    if abs(math.pi - theta) < 1e-6:
        # Fallback for ~180 deg jumps (rare): pick nearer endpoint.
        return r0.copy() if alpha < 0.5 else r1.copy()
    axis = np.array(
        [delta[2, 1] - delta[1, 2], delta[0, 2] - delta[2, 0], delta[1, 0] - delta[0, 1]],
        dtype=np.float64,
    ) / (2.0 * math.sin(theta))
    k = np.array(
        [[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]],
        dtype=np.float64,
    )
    angle = alpha * theta
    r_step = np.eye(3) + math.sin(angle) * k + (1.0 - math.cos(angle)) * (k @ k)
    return r0 @ r_step


def interpolate_tum_pose(
    stamps: np.ndarray,
    positions: np.ndarray,
    rotations: np.ndarray,
    query_s: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Interpolate ``T_world_base`` at ``query_s`` and return ``(pos, rot, nearest_dt_ms)``."""
    idx = int(np.searchsorted(stamps, query_s))
    if idx <= 0:
        return positions[0].copy(), rotations[0].copy(), abs(float(query_s - stamps[0])) * 1000.0
    if idx >= len(stamps):
        return positions[-1].copy(), rotations[-1].copy(), abs(float(query_s - stamps[-1])) * 1000.0
    t0, t1 = float(stamps[idx - 1]), float(stamps[idx])
    nearest_ms = min(abs(query_s - t0), abs(query_s - t1)) * 1000.0
    span = t1 - t0
    if span <= 1e-12:
        return positions[idx - 1].copy(), rotations[idx - 1].copy(), nearest_ms
    alpha = (query_s - t0) / span
    pos = (1.0 - alpha) * positions[idx - 1] + alpha * positions[idx]
    rot = _so3_slerp(rotations[idx - 1], rotations[idx], alpha)
    return pos, rot, nearest_ms


def _filter_bracketed_occlusions(
    u: np.ndarray, v: np.ndarray, depth: np.ndarray, width: int, height: int, radius: int = 6
) -> np.ndarray:
    """Reject background points bleeding through gaps between nearer foreground hits."""
    if not len(depth) or radius <= 0:
        return np.ones(len(depth), dtype=bool)
    grid = np.full((height, width), np.inf, dtype=np.float32)
    grid[v, u] = depth
    pad = np.pad(grid, radius, constant_values=np.inf)
    left = np.minimum.reduce(
        [pad[radius : radius + height, radius - k : radius - k + width] for k in range(1, radius + 1)]
    )
    right = np.minimum.reduce(
        [pad[radius : radius + height, radius + k : radius + k + width] for k in range(1, radius + 1)]
    )
    up = np.minimum.reduce(
        [pad[radius - k : radius - k + height, radius : radius + width] for k in range(1, radius + 1)]
    )
    down = np.minimum.reduce(
        [pad[radius + k : radius + k + height, radius : radius + width] for k in range(1, radius + 1)]
    )
    limit = (depth - 0.35) / 1.15
    bracketed = (
        ((left[v, u] < limit) & (right[v, u] < limit))
        | ((up[v, u] < limit) & (down[v, u] < limit))
    )
    return ~bracketed


def project_mobile_depth(
    world: np.ndarray,
    c2w: np.ndarray,
    intr: list[float],
    width: int,
    height: int,
    *,
    min_depth_m: float = 0.25,
    max_depth_m: float | None = None,
    filter_occluded: bool = False,
    occlusion_radius_px: int = 6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return nearest observed axial depth and source point index per occupied pixel."""
    camera = (world - c2w[:3, 3]) @ c2w[:3, :3]
    in_range = camera[:, 2] > min_depth_m
    if max_depth_m is not None:
        in_range &= camera[:, 2] <= max_depth_m
    positive = np.flatnonzero(in_range)
    fx, fy, cx, cy = intr
    xyz = camera[positive]
    u = np.rint(fx * xyz[:, 0] / xyz[:, 2] + cx).astype(np.int64)
    v = np.rint(fy * xyz[:, 1] / xyz[:, 2] + cy).astype(np.int64)
    inside = (u >= 0) & (u < width) & (v >= 0) & (v < height)
    linear = v[inside] * width + u[inside]
    z = xyz[inside, 2]
    # Sort by pixel, then depth. Use only the nearest observed return.
    order = np.lexsort((z, linear))
    pixels, first = np.unique(linear[order], return_index=True)
    selected = order[first]
    px_u = (pixels % width).astype(np.int32)
    px_v = (pixels // width).astype(np.int32)
    depths = z[selected].astype(np.float32)
    indices = positive[inside][selected]
    if filter_occluded and len(depths):
        keep = _filter_bracketed_occlusions(px_u, px_v, depths, width, height, occlusion_radius_px)
        px_u, px_v, depths, indices = px_u[keep], px_v[keep], depths[keep], indices[keep]
    return np.column_stack((px_u, px_v)), depths, indices


def voxel_indices(points: np.ndarray, voxel_m: float) -> np.ndarray:
    _, indices = np.unique(np.floor(points / voxel_m).astype(np.int64), axis=0, return_index=True)
    return indices


def _overlay(frame: np.ndarray, pixels: np.ndarray, depths: np.ndarray, path: Path) -> None:
    import cv2

    layer = np.zeros(frame.shape[:2], dtype=np.uint8)
    hit = np.zeros(frame.shape[:2], dtype=np.uint8)
    u, v = pixels.T
    layer[v, u] = np.clip(depths * 255 / 20, 0, 255).astype(np.uint8)
    hit[v, u] = 255
    kernel = np.ones((3, 3), dtype=np.uint8)
    hit = cv2.dilate(hit, kernel).astype(bool)
    heat = cv2.applyColorMap(cv2.dilate(layer, kernel), cv2.COLORMAP_TURBO)
    frame[hit] = (0.45 * frame[hit] + 0.55 * heat[hit]).astype(np.uint8)
    if not cv2.imwrite(str(path), frame):
        raise OSError(f"Failed to write projection overlay {path}")


def prepare_capture(
    capture: Path,
    output: Path,
    nvs_dir: Path,
    cloud_zip: Path,
    gt_tum: Path,
    *,
    cloud_frame: str = "lidar",
    min_depth_m: float = 0.5,
    max_depth_m: float = 20.0,
    filter_occluded: bool = True,
    occlusion_radius_px: int = 6,
    voxel_m: float = 0.06,
    max_seed_points: int = 150_000,
    max_sync_ms: float = 60,
    max_pose_ms: float = 35,
    min_train_match: float = 0.8,
) -> dict[str, Any]:
    import cv2

    if cloud_frame not in ("lidar", "base"):
        raise ValueError(f"Unsupported Oxford cloud_frame '{cloud_frame}'; expected 'lidar' or 'base'")
    if (
        not all(
            math.isfinite(x) and x > 0
            for x in (voxel_m, max_sync_ms, max_pose_ms, min_depth_m, max_depth_m)
        )
        or min_depth_m >= max_depth_m
        or not 0 < min_train_match <= 1
        or max_seed_points < 4
        or occlusion_radius_px < 0
    ):
        raise ValueError(
            "Expected valid depth bounds, positive voxel/timing settings, enough seeds and match fraction in (0, 1]"
        )
    colmap = _load_colmap_text(capture / "colmap" / "sparse" / "0")
    if colmap is None:
        raise ValueError(f"Missing pinhole COLMAP text export in {capture}")
    cameras, frames = colmap
    alignment = load_json(capture / "alignment.json")
    local = np.asarray(alignment["T_local_world"])
    if (
        local.shape != (4, 4)
        or not np.isfinite(local).all()
        or not alignment["sim3_alignment"].get("aligned_to_gt_tum")
    ):
        raise ValueError("Capture requires a finite TLS-aligned metric frame")
    sources = capture_frame_sources(capture, nvs_dir, frames, alignment)
    holdout = split_capture(capture, set(sources))
    pose_stamps, positions, rotations = read_tum_trajectory(gt_tum)
    if not len(pose_stamps):
        raise ValueError(f"Missing Oxford base poses in {gt_tum}")
    depth_dir = output / "depth"
    diagnostics = output / "diagnostics"
    depth_dir.mkdir(parents=True, exist_ok=True)
    diagnostics.mkdir(parents=True, exist_ok=True)
    frame_entries = []
    seed_chunks = []
    overlays = {}
    by_camera: dict[str, dict[str, int]] = {}
    with ZipFile(cloud_zip) as archive:
        members = {
            timestamp_ns(name): name for name in archive.namelist() if name.lower().endswith(".pcd")
        }
        stamps = np.array(sorted(members), dtype=np.int64)
        if not len(stamps):
            raise ValueError(f"No timestamped PCD scans in {cloud_zip}")
        for frame in frames:
            name = frame.rel_path
            if Path(name).name != name:
                raise ValueError(f"Expected flat exported image name, got {name}")
            camera = cameras[frame.camera_id]
            if camera.model != "PINHOLE" or len(camera.params) != 4:
                raise ValueError(f"Expected pinhole intrinsics for {name}")
            image_path = capture / "images" / name
            if not image_path.is_file():
                raise FileNotFoundError(image_path)
            source = sources[name]
            camera_name = extract_timestamp_and_cam(source)[1]
            if camera_name is None:
                raise ValueError(f"No Oxford camera ID in {source}")
            stamp = timestamp_ns(source)
            scan_stamp = int(stamps[nearest_index(stamps, stamp)])
            scan_s = scan_stamp / 1e9
            pose_pos, pose_rot, pose_delta_ms = interpolate_tum_pose(
                pose_stamps, positions, rotations, scan_s
            )
            delta_ms = abs(stamp - scan_stamp) / 1e6
            train = name not in holdout
            counts = by_camera.setdefault(
                camera_name, {"train": 0, "train_matched": 0, "train_exact_scan": 0, "holdout": 0}
            )
            counts["train" if train else "holdout"] += 1
            entry = dict(
                name=name,
                source=source,
                camera=camera_name,
                timestamp_ns=stamp,
                width=camera.width,
                height=camera.height,
                intrinsics=camera.params,
                c2w=frame.c2w_opencv.tolist(),
                split="train" if train else "holdout",
                depth=None,
                scan_offset_ms=round(delta_ms, 4),
                pose_offset_ms=round(float(pose_delta_ms), 4),
                depth_pixels=0,
            )
            frame_entries.append(entry)
            if delta_ms > max_sync_ms or pose_delta_ms > max_pose_ms:
                continue

            member = members[scan_stamp]
            scan = parse_pcd_xyz(archive.read(member), member)
            base = (
                scan @ _T_BASE_LIDAR[:3, :3].T + _T_BASE_LIDAR[:3, 3]
                if cloud_frame == "lidar"
                else scan
            )
            tls_world = base @ pose_rot.T + pose_pos
            world = tls_world @ local[:3, :3].T + local[:3, 3]
            pixels, depths, indices = project_mobile_depth(
                world,
                frame.c2w_opencv,
                camera.params,
                camera.width,
                camera.height,
                min_depth_m=min_depth_m,
                max_depth_m=max_depth_m,
                filter_occluded=filter_occluded,
                occlusion_radius_px=occlusion_radius_px,
            )
            if not len(depths):
                continue
            depth_path = depth_dir / f"{Path(name).stem}.npz"
            np.savez_compressed(depth_path, pixels=pixels, depth_m=depths)
            entry.update(
                depth=depth_path.relative_to(output).as_posix(),
                depth_pixels=len(depths),
                scan_timestamp_ns=scan_stamp,
                scan_member=member,
                pose_timestamp_s=float(scan_s),
            )
            if train or camera_name not in overlays:
                rgb = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
                if rgb is None or rgb.shape[:2] != (camera.height, camera.width):
                    raise ValueError(f"Image size does not match stored intrinsics for {name}")
                if camera_name not in overlays:
                    overlay_path = diagnostics / f"{camera_name}_{Path(name).stem}.jpg"
                    _overlay(rgb.copy(), pixels, depths, overlay_path)
                    overlays[camera_name] = overlay_path.name
                if train:
                    xyz = world[indices].astype(np.float32)
                    keep = voxel_indices(xyz, voxel_m)
                    u, v = pixels[keep].T
                    seed_chunks.append(np.column_stack((xyz[keep], rgb[v, u, ::-1])))
                    counts["train_matched"] += 1
                    counts["train_exact_scan"] += int(stamp == scan_stamp)

    train_count = sum(counts["train"] for counts in by_camera.values())
    matched = sum(counts["train_matched"] for counts in by_camera.values())
    stats = dict(
        cloud_frame=cloud_frame,
        min_depth_m=min_depth_m,
        max_depth_m=max_depth_m,
        filter_occluded=filter_occluded,
        train_frames=train_count,
        holdout_frames=len(holdout),
        matched_train_frames=matched,
        exact_scan_train_frames=sum(counts["train_exact_scan"] for counts in by_camera.values()),
        by_camera=by_camera,
        overlays=overlays,
    )
    write_json(diagnostics / "projection_summary.json", stats)
    if (
        not matched
        or matched / train_count < min_train_match
        or any(counts["train"] and not counts["train_matched"] for counts in by_camera.values())
    ):
        raise ValueError(
            f"Insufficient mobile LiDAR matches. Check {diagnostics / 'projection_summary.json'}"
        )
    seeds = np.concatenate(seed_chunks)
    keep = voxel_indices(seeds[:, :3], voxel_m)
    if len(keep) > max_seed_points:
        keep = np.sort(np.random.default_rng(0).choice(keep, max_seed_points, replace=False))
    if len(keep) < 4:
        raise ValueError("Mobile LiDAR initialization has fewer than four distinct points")
    np.savez_compressed(
        output / "seeds.npz", xyz=seeds[keep, :3], rgb=seeds[keep, 3:].astype(np.uint8)
    )
    write_json(output / "alignment.json", alignment)
    write_json(
        output / "frames.json",
        {
            "image_root": str((capture / "images").resolve()),
            "depth_mode": "camera_z_m",
            "cloud_frame": cloud_frame,
            "frames": frame_entries,
        },
    )
    stats["seed_points"] = len(keep)
    write_json(diagnostics / "projection_summary.json", stats)
    return stats


@register_op
class OxfordMobileLidarOp(BaseOperator):
    spec = OperatorSpec(
        name="native.prepare.oxford_mobile_lidar",
        stage="ingest",
        produces=[ArtifactKind.RAW_CAPTURE],
        description="Match Oxford mobile LiDAR to an existing pinhole capture and export metric depth and seeds.",
    )

    def run(self, inputs: dict[ArtifactKind, ArtifactRecord], ctx: ExecutionContext) -> dict:
        parent = ArtifactRecord.from_dir(Path(ctx.params["capture"]))
        if parent.kind != ArtifactKind.RAW_CAPTURE:
            raise ValueError("Expected an Oxford RawCapture for mobile LiDAR preparation")
        scene_id = parent.meta.summary["scene_id"]
        output = ctx.data_root.artifact_path(
            ArtifactKind.RAW_CAPTURE, scene_id, self.spec.name, ctx.config_hash
        )
        output.mkdir(parents=True, exist_ok=True)
        # The metadata is the completion marker. A failed rebuild cannot publish a stale record.
        (output / "artifact.json").unlink(missing_ok=True)
        stats = prepare_capture(
            parent.path,
            output,
            Path(ctx.params["nvs"]),
            Path(ctx.params["cloud_zip"]),
            Path(ctx.params["gt_tum"]),
            **ctx.params.get("projection", {}),
        )
        record = ArtifactRecord(
            kind=ArtifactKind.RAW_CAPTURE,
            artifact_id=output.name,
            path=output,
            meta=ArtifactMeta(
                artifact_id=output.name,
                kind=ArtifactKind.RAW_CAPTURE,
                producer_op=self.spec.name,
                parent_artifacts=[parent.artifact_id],
                git_commit=ctx.git_commit,
                config_hash=ctx.config_hash,
                summary={
                    "scene_id": scene_id,
                    "mobile_lidar_archive": ctx.params["cloud_zip"],
                    **stats,
                },
            ),
        )
        record.write_meta()
        return {record.kind: record}
