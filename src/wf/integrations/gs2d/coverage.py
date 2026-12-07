"""Audit TLS and training photo coverage at recorded S10 views without loading 2DGS."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import h5py
import numpy as np

from wf.core.storage import write_json
from wf.integrations.gs2d.replay import ONBOARD_CAMERAS, _matched_visual_scene
from wf.integrations.gs2d.tls_ab import _wide_scan
from wf.integrations.gs2d.tls_depth import load_tls_points, project_tls_depth
from wf.native.oxford_spires_ingest import CameraModel, _load_colmap_text

DEFAULT_TIMES = (1.5, 4.68, 7.98, 11.52, 16.98)
DEFAULT_REGIONS = {
    "full": [0, 0, 1, 1],
    "upper": [0, 0, 1, 0.45],
    "middle": [0, 0.45, 1, 0.75],
    "lower": [0, 0.75, 1, 1],
}
PHOTO_BIN_PX = 4


def _photo_project(
    points: np.ndarray, cam: CameraModel, pose: np.ndarray, max_depth_m: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    coords = (points - pose[:3, 3]) @ pose[:3, :3]
    ids = np.flatnonzero((coords[:, 2] > 0.25) & (coords[:, 2] <= max_depth_m))
    depth = coords[ids, 2]
    fx, fy, cx, cy = cam.params[:4]
    x = fx * coords[ids, 0] / depth + cx
    y = fy * coords[ids, 1] / depth + cy
    valid = (x >= 0) & (x < cam.width) & (y >= 0) & (y < cam.height)
    return ids[valid], (y[valid] / PHOTO_BIN_PX).astype(np.intp), (
        x[valid] / PHOTO_BIN_PX
    ).astype(np.intp), depth[valid]


def _training_photo_visibility(
    raw: Path, wide: np.ndarray, samples: np.ndarray, max_depth_m: float,
) -> tuple[np.ndarray, np.ndarray, int]:
    calibrated = _load_colmap_text(raw / "colmap/sparse/0")
    if calibrated is None:
        raise ValueError(f"Could not read calibrated photos in {raw}")
    cameras, frames = calibrated
    split_path = raw / "colmap/view_split.json"
    ordered = sorted(frames, key=lambda f: Path(f.rel_path).name.split(".")[0])
    holdout = set(
        json.loads(split_path.read_text(encoding="utf-8"))["holdout"]
        if split_path.is_file()
        else (Path(f.rel_path).name.split(".")[0] for f in ordered[::8])
    )
    visible_counts = np.zeros(len(samples), np.int32)
    angle_bounds = np.repeat(np.full((1, 2), [np.inf, -np.inf]), len(samples), axis=0)
    # Use the first visible observation as the azimuth origin, so +/- pi is not a discontinuity.
    first_angle = np.zeros(len(samples))
    training = 0
    for frame in ordered:
        if frame.split != "train" or Path(frame.rel_path).name.split(".")[0] in holdout:
            continue
        cam = cameras[frame.camera_id]
        if cam.model != "PINHOLE":
            raise ValueError(f"Coverage audit requires rectified PINHOLE cameras, got {cam.model}")
        training += 1
        pose = frame.c2w_opencv.astype(np.float32)
        pixels, y, x, z = _photo_project(samples, cam, pose, max_depth_m)
        if not pixels.size:
            continue
        _, scan_y, scan_x, scan_z = _photo_project(wide, cam, pose, max_depth_m)
        nearest = np.full(
            (math.ceil(cam.height / PHOTO_BIN_PX), math.ceil(cam.width / PHOTO_BIN_PX)),
            np.inf, dtype=np.float32,
        )
        np.minimum.at(nearest, (scan_y, scan_x), scan_z)
        covered = np.abs(nearest[y, x] - z) <= 0.10 + 0.02 * z
        pixels = pixels[covered]
        offset = pose[:2, 3] - samples[pixels, :2]
        angles = np.arctan2(offset[:, 1], offset[:, 0])
        unseen = visible_counts[pixels] == 0
        first_angle[pixels[unseen]] = angles[unseen]
        relative = (angles - first_angle[pixels] + np.pi) % (2 * np.pi) - np.pi
        angle_bounds[pixels, 0] = np.minimum(angle_bounds[pixels, 0], relative)
        angle_bounds[pixels, 1] = np.maximum(angle_bounds[pixels, 1], relative)
        visible_counts[pixels] += 1
    spread = np.zeros(len(samples))
    seen = visible_counts > 0
    spread[seen] = np.rad2deg(angle_bounds[seen, 1] - angle_bounds[seen, 0])
    return visible_counts, spread, training


def _measure_views(rollout: Path, old: np.ndarray, wide: np.ndarray, times: list[float],
                   regions: dict[str, list[float]], max_depth_m: float) -> tuple[list[dict], np.ndarray]:
    rows = []
    sample_chunks = []
    for telemetry in sorted(rollout.glob("*/telemetry.h5")):
        meta = json.loads((telemetry.parent / "meta.json").read_text(encoding="utf-8"))
        fps = float(meta["fps"])
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("Coverage audit requires a positive finite recorded FPS")
        with h5py.File(telemetry, "r") as h5:
            count = len(h5["timestamps"])
            if count == 0:
                continue
            frames = sorted({min(round(t * fps), count - 1) for t in times})
            for camera in ONBOARD_CAMERAS:
                k = meta["extra"]["camera_intrinsics"][camera]
                w0, h0 = int(k["width"]), int(k["height"])
                fx0, fy0 = float(k["fx"]), float(k["fy"])
                if min(w0, h0, fx0, fy0) <= 0 or not np.isfinite([fx0, fy0]).all():
                    raise ValueError(f"Invalid focal lengths or dimensions for {camera}")
                if not np.allclose([k["cx"], k["cy"]], [w0 / 2, h0 / 2], rtol=0, atol=1e-4):
                    raise ValueError(f"{camera} must use centered pinhole intrinsics")
                w, h = max(1, w0 // 2), max(1, h0 // 2)
                fov = (2 * math.atan(w0 / (2 * fx0)), 2 * math.atan(h0 / (2 * fy0)))
                poses = h5[f"cameras/{camera}_c2w"][frames]
                for frame, pose in zip(frames, poses, strict=True):
                    original = project_tls_depth(old, pose, w, h, *fov)
                    uncapped_crop = project_tls_depth(old, pose, w, h, *fov, max_depth_m=max_depth_m)
                    after = project_tls_depth(wide, pose, w, h, *fov, max_depth_m=max_depth_m)
                    for name, box in regions.items():
                        x0, y0, x1, y1 = box
                        x0, x1 = int(x0 * w), math.ceil(x1 * w)
                        y0, y1 = int(y0 * h), math.ceil(y1 * h)
                        region = after[y0:y1, x0:x1]
                        known = np.isfinite(region)
                        orig_known = np.isfinite(original[y0:y1, x0:x1])
                        ys, xs = np.nonzero(known)
                        stride = max(1, math.ceil(len(ys) / 512))
                        ys, xs = ys[::stride], xs[::stride]
                        dep = region[ys, xs]
                        rays = np.column_stack((
                            (xs + x0 + 0.5 - w / 2) * (w0 / w) / fx0,
                            (ys + y0 + 0.5 - h / 2) * (h0 / h) / fy0,
                            np.ones_like(dep),
                        ))
                        world = (rays * dep[:, None]) @ pose[:3, :3].T + pose[:3, 3]
                        sample_chunks.append(world.astype(np.float32))
                        rows.append({
                            "episode": telemetry.parent.name, "frame": frame,
                            "video_time_s": frame / fps, "camera": camera, "region": name,
                            "pixels": int(region.size), "old_tls_rays": int(orig_known.sum()),
                            "crop_tls_rays_at_expanded_depth": int(
                                np.isfinite(uncapped_crop[y0:y1, x0:x1]).sum()
                            ),
                            "wide_tls_rays": int(known.sum()),
                            "new_tls_rays": int((known & ~orig_known).sum()),
                            "lost_tls_rays": int((orig_known & ~known).sum()),
                            "wide_tls_rays_beyond_15m": int((region > 15).sum()),
                            "photo_probe_rays": len(dep),
                        })
    if not rows:
        raise ValueError(f"No four-camera episode telemetry found in {rollout}")
    return rows, np.concatenate(sample_chunks)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Rollout run containing logs/composite_demo_request.json")
    parser.add_argument("--visual-run", required=True, type=Path, help="Existing side-photo reconstruction run")
    parser.add_argument("--tls-pcd", required=True, type=Path)
    parser.add_argument("--margin-m", type=float, default=30)
    parser.add_argument("--max-depth-m", type=float, default=40)
    parser.add_argument("--time", type=float, action="append", help="Repeatable recorded video time")
    parser.add_argument("--regions", type=Path, help="Named normalized [x0,y0,x1,y1] regions")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    times = args.time or list(DEFAULT_TIMES)
    if not math.isfinite(args.margin_m) or args.margin_m <= 0 or not math.isfinite(args.max_depth_m) or args.max_depth_m < 15:
        parser.error("Margin must be positive and visual depth range must be at least 15 m")
    if any(not math.isfinite(t) or t < 0 for t in times):
        parser.error("Times must be finite and nonnegative")
    regions = json.loads(args.regions.read_text(encoding="utf-8")) if args.regions else DEFAULT_REGIONS
    if not isinstance(regions, dict) or not regions:
        parser.error("Expected named regions")
    for name, box in regions.items():
        if (
            not isinstance(box, list) or len(box) != 4
            or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in box)
            or not (0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1)
        ):
            parser.error(f"Invalid normalized bounds for {name}")

    request = json.loads((args.run / "logs/composite_demo_request.json").read_text(encoding="utf-8"))
    scene = _matched_visual_scene(Path(request["inputs"]["scene_asset"]), args.visual_run)
    extra = json.loads((scene / "scene_graph.json").read_text(encoding="utf-8"))["extra"]
    raw = Path(extra["raw_capture_dir"])
    old = load_tls_points(raw / "tls/cropped_local.npy")
    wide = _wide_scan(raw, args.tls_pcd, args.margin_m, allow_empty=True)
    rows, samples = _measure_views(Path(request["inputs"]["rollout_episode"]), old, wide, times, regions, args.max_depth_m)
    counts, angles, photos = _training_photo_visibility(raw, wide, samples, args.max_depth_m)
    offset = 0
    for row in rows:
        n = row["photo_probe_rays"]
        vals = counts[offset : offset + n]
        spread = angles[offset : offset + n]
        row["rays_with_photo_support"] = int((vals > 0).sum())
        row["rays_with_two_photos"] = int((vals >= 2).sum())
        row["median_photo_views"] = float(np.median(vals)) if n else None
        row["median_photo_azimuth_span_deg"] = float(np.median(spread[vals >= 2])) if (vals >= 2).any() else None
        offset += n
    write_json(args.output, {
        "visual_scene": str(scene), "raw_capture": str(raw), "training_photos": photos,
        "old_tls_points": len(old), "visual_tls_points": len(wide),
        "max_depth_m": args.max_depth_m, "margin_m": args.margin_m,
        "regions": regions, "frames": rows,
    })
    print(f"Coverage audit: {args.output}")


if __name__ == "__main__":
    main()
