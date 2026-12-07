"""Compare and repair ground pixels using existing scene and rollout artifacts."""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import tempfile
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from wf.core.artifacts import ArtifactKind
from wf.core.storage import write_json
from wf.integrations.gs2d.ground import (
    ground_replacement_mask,
    load_ground_height,
    load_ground_surface,
    near_ground_mask,
)
from wf.integrations.gs2d.ground_texture import GroundTexture, build_ground_texture
from wf.integrations.gs2d.op import GS2DCompositeDemoOp
from wf.integrations.gs2d.tls_depth import (
    load_tls_points,
    project_tls_depth,
    summarize_depth_ranges,
    summarize_render_depth,
)
from wf.integrations.gs2d.view_ab import run_artifact
from wf.integrations.gs2d.worker import (
    REPO_ROOT,
    _render_gs2d_views,
    robot_visibility_mask,
    write_low_altitude_audit,
)

CAMERAS = ("third_person", "cam_front")
ONBOARD_CAMERAS = ("cam_front", "cam_back", "cam_left", "cam_right")
ONBOARD_HOLDOUT_TIMES_S = (1.5, 2.52, 4.68, 7.98, 8.52, 11.52, 14.52, 16.98, 18.48)


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def physics_scene_for_replay(source: dict[str, Any], *, require_provenance: bool = False) -> Path:
    """Resolve the collision asset recorded by MuJoCo, with legacy run support."""
    visual_scene = Path(source["inputs"]["scene_asset"])
    metadata_path = Path(source["inputs"]["rollout_episode"]) / "artifact.json"
    meta = _load_json(metadata_path) if metadata_path.is_file() else {}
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
    base, other = (
        _load_json(path / "scene_graph.json") for path in (physics_scene, visual_scene)
    )
    if base["scene_id"] != other["scene_id"]:
        raise ValueError("The visual reconstruction and rollout use different scene IDs")
    frames = [
        np.asarray(_load_json(path / "alignment.json")["T_local_world"])
        for path in (physics_scene, visual_scene)
    ]
    if any(frame.shape != (4, 4) for frame in frames) or not np.allclose(*frames, rtol=0, atol=1e-7):
        raise ValueError("The visual reconstruction and rollout use different metric alignment")


def _matched_visual_scene(base_scene: Path, visual_run: Path) -> Path:
    candidate = run_artifact(visual_run, "gs2d.reconstruct", ArtifactKind.SCENE_ASSET)
    validate_scene_alignment(base_scene, candidate)
    return candidate


def _ground_texture_capture_dir(scene: Path, visual_scene: Path) -> Path:
    extra = _load_json(scene / "scene_graph.json")["extra"]
    if extra.get("collision_source") != "tls_hfield":
        raise ValueError("Ground textures require a TLS scene linked to its raw capture")
    visual_extra = (
        extra
        if visual_scene == scene
        else _load_json(visual_scene / "scene_graph.json")["extra"]
    )
    capture = visual_extra.get("raw_capture_dir") or extra.get("raw_capture_dir")
    if not capture:
        raise ValueError("Ground textures require a TLS scene linked to its raw capture")
    return Path(capture)


def _prepare_reference(
    source: dict[str, Any],
    scratch: Path,
    times: list[float],
    video: bool,
    cameras: tuple[str, ...] = CAMERAS,
) -> list[dict[str, Any]]:
    from wf.integrations.deeprobotics_s10.terrain_replay import render_static_terrain

    scene = physics_scene_for_replay(source)
    bundle = Path(source["inputs"]["rollout_episode"])
    extra = _load_json(scene / "scene_graph.json")["extra"]
    if extra.get("collision_source") != "tls_hfield":
        raise ValueError("Geometry replay expects an episode using TLS collision geometry")

    episodes = []
    for path in sorted(bundle.glob("*/telemetry.h5")):
        episode = path.parent
        meta = _load_json(episode / "meta.json")
        fps = float(meta["fps"])
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError(f"Invalid video FPS for {episode.name}")
        with h5py.File(path, "r") as h5:
            count = len(h5["timestamps"])
            if count == 0:
                raise ValueError(f"No recorded samples in {path}")
            keyframes = sorted({min(round(t * fps), count - 1) for t in times})
            frames = list(range(count)) if video else keyframes
            intrinsics = meta["extra"]["camera_intrinsics"]
            missing = [
                cam for cam in cameras if cam not in intrinsics or f"cameras/{cam}_c2w" not in h5
            ]
            if missing:
                raise ValueError(
                    f"{episode.name} lacks saved intrinsics or poses for {', '.join(missing)}. "
                    "Record a MuJoCo rollout with export_fg_depth enabled."
                )
            for camera in cameras:
                poses = h5[f"cameras/{camera}_c2w"][frames]
                references = render_static_terrain(scene, extra, poses, intrinsics[camera])
                for frame, (rgb, depth, ground) in zip(frames, references, strict=True):
                    np.savez(
                        scratch / f"{episode.name}_{camera}_{frame}.npz",
                        rgb=rgb,
                        depth=depth,
                        ground=ground,
                    )
        episodes.append({"path": str(episode), "frames": frames, "keyframes": keyframes})
    if not episodes:
        raise FileNotFoundError(f"No episode telemetry under {bundle}")
    return episodes


def _recorded_depth_comparison(
    recorded: np.ndarray, reference: np.ndarray, near: np.ndarray,
) -> tuple[np.ndarray, float | None]:
    valid = near & np.isfinite(recorded) & (recorded > 0.05) & (recorded < 50.0)
    error = float(np.percentile(np.abs(recorded[valid] - reference[valid]), 95)) if valid.any() else None
    return valid, error


def _audit_recorded_front_depth(
    episodes: list[dict[str, Any]], references: Path, output: Path,
    ground_range_m: float, threshold_m: float,
) -> None:
    """Save measured depth disagreement and adjacent evidence on CPU."""
    output.mkdir()
    summaries = []
    for item in episodes:
        episode = Path(item["path"])
        meta = _load_json(episode / "meta.json")
        fps = float(meta["fps"])
        intrinsics = meta["extra"]["camera_intrinsics"]["cam_front"]
        out = output / episode.name
        out.mkdir()
        with h5py.File(episode / "telemetry.h5", "r") as h5:
            if "sensors/depth_front" not in h5:
                raise ValueError(f"{episode} has no recorded front depth")
            frames = item["frames"]
            rows: list[dict[str, Any]] = []
            abnormal = set()
            with (out / "frames.jsonl").open("w", encoding="utf-8") as log:
                for frame in frames:
                    with np.load(references / f"{episode.name}_cam_front_{frame}.npz") as ref:
                        depth, ground = ref["depth"], ref["ground"]
                    near = near_ground_mask(depth, ground, ground_range_m)
                    valid, error = _recorded_depth_comparison(h5["sensors/depth_front"][frame], depth, near)
                    if error is not None and error > threshold_m:
                        abnormal.add(frame)
                    row = {
                        "frame": frame, "video_time_s": frame / fps,
                        "sim_time_s": float(h5["timestamps"][frame]),
                        "near_ground_pixels": int(near.sum()), "compared_pixels": int(valid.sum()),
                        "p95_abs_error_m": error, "abnormal": frame in abnormal,
                    }
                    rows.append(row)
                    log.write(json.dumps(row) + "\n")

            selected = set(item["keyframes"]) | {
                i for frame in abnormal for i in range(frame - 1, frame + 2) if 0 <= i < len(frames)
            }
            for frame in sorted(selected):
                with np.load(references / f"{episode.name}_cam_front_{frame}.npz") as ref:
                    depth, ground = ref["depth"], ref["ground"]
                    rgb = ref["rgb"]
                recorded = h5["sensors/depth_front"][frame]
                near = near_ground_mask(depth, ground, ground_range_m)
                valid, _ = _recorded_depth_comparison(recorded, depth, near)
                np.savez_compressed(
                    out / f"cam_front_{frame:05d}.npz",
                    recorded_depth_m=recorded, replay_tls_depth_m=depth, replay_rgb=rgb,
                    replay_tls_ground=ground, replay_tls_other=np.isfinite(depth) & ~ground,
                    near_ground=near, valid_comparison=valid,
                    c2w_opencv=h5["cameras/cam_front_c2w"][frame],
                )
            summaries.append({
                "episode": episode.name, "frames": len(rows),
                "abnormal_frames": sorted(abnormal), "evidence_frames": sorted(selected),
                "max_p95_abs_error_m": max(
                    (r["p95_abs_error_m"] for r in rows if r["p95_abs_error_m"] is not None),
                    default=None,
                ),
                "camera_intrinsics": intrinsics,
            })
    write_json(output / "summary.json", {
        "ground_range_m": ground_range_m, "threshold_m": threshold_m, "episodes": summaries,
    })


def _continuous_ground(mask: np.ndarray, depth: np.ndarray) -> np.ndarray:
    stable = mask.copy()
    padded = np.pad(mask, 1, constant_values=False)
    padded_depth = np.pad(depth, 1, constant_values=np.nan)
    h, w = mask.shape
    for dy, dx in ((0, 1), (1, 0), (1, 2), (2, 1)):
        adjacent = np.s_[dy : dy + h, dx : dx + w]
        with np.errstate(invalid="ignore"):
            stable &= padded[adjacent] & (np.abs(padded_depth[adjacent] - depth) <= 0.03)
    return stable


def _compare_background(
    reference: dict[str, np.ndarray],
    near: np.ndarray,
    gs_rgb: np.ndarray,
    gs_depth: np.ndarray,
    gs_alpha: np.ndarray,
    tolerance_m: float,
    ground_photo: tuple[np.ndarray, np.ndarray] | None = None,
    *,
    median_depth: np.ndarray | None = None,
    detail_tolerance_m: float = 0.05,
    soft_detail: bool = False,
    photo_weight: float = 0.65,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any], np.ndarray]:
    """Repair nearby TLS ground rays and transfer photo detail on aligned ground."""
    ref_depth = reference["depth"]
    rgb = gs_rgb.copy()
    depth = gs_depth.copy()
    alpha = gs_alpha.copy()
    valid = near & np.isfinite(gs_depth) & (gs_depth > 0.05) & (gs_alpha >= 0.5)
    with np.errstate(invalid="ignore"):
        difference = gs_depth - ref_depth
    residual = difference[valid]
    early = valid & (difference < -tolerance_m)
    late = valid & (difference > tolerance_m)
    missing = near & ~valid
    photo_metrics: dict[str, int] = {}
    if ground_photo is None:
        replace = ground_replacement_mask(near, ref_depth, gs_depth, gs_alpha, tolerance_m)
        source_color = reference["rgb"]
    else:
        photo_rgb, photo_covered = ground_photo
        supported = near & photo_covered
        # Opaque 2DGS surfaces in front of the TLS ground can be real obstacles.
        replace = supported & (missing | late)
        aligned = supported & valid & ~early & ~late & (gs_alpha >= 0.95)
        rgb[aligned] = np.rint(0.35 * rgb[aligned] + 0.65 * photo_rgb[aligned]).astype(np.uint8)
        strong = np.zeros_like(aligned)
        if photo_weight > 0.65:
            # Keep the usual blend at obstacle silhouettes and atlas boundaries.
            interior = supported & np.isfinite(ref_depth) & (ref_depth <= 1.2)
            strong = (
                aligned & _continuous_ground(interior, ref_depth)
                & (difference >= -0.025) & (difference <= 0.075)
            )
            rgb[strong] = np.rint(
                (1 - photo_weight) * gs_rgb[strong] + photo_weight * photo_rgb[strong]
            ).astype(np.uint8)
        guided = np.zeros_like(aligned)
        if median_depth is not None:
            with np.errstate(invalid="ignore"):
                median_error = np.abs(median_depth - ref_depth)
            guided = (
                supported
                & valid
                & (gs_alpha < 0.95)
                & ~early
                & ~late
                & (np.abs(difference) <= detail_tolerance_m)
                & np.isfinite(median_depth)
                & (median_depth > 0.05)
                & (median_error <= detail_tolerance_m)
            )
            weight = (0.65 / 0.95 * gs_alpha[guided])[:, None]
            rgb[guided] = np.rint(
                (1 - weight) * rgb[guided] + weight * photo_rgb[guided]
            ).astype(np.uint8)
        soft = np.zeros_like(aligned)
        if soft_detail and median_depth is not None and tolerance_m > detail_tolerance_m:
            # Require a locally continuous measured ground patch clear of mask boundaries.
            stable = _continuous_ground(supported & np.isfinite(ref_depth) & (ref_depth <= 1.2), ref_depth)
            soft = (
                stable & valid & (gs_alpha < 0.95)
                & (difference > detail_tolerance_m) & (difference <= tolerance_m)
                & np.isfinite(median_depth) & (median_depth >= ref_depth)
            )
            mix = 0.65 * (difference[soft] - detail_tolerance_m) / (tolerance_m - detail_tolerance_m)
            weight = mix[:, None]
            rgb[soft] = np.rint(
                (1 - weight) * rgb[soft] + weight * photo_rgb[soft]
            ).astype(np.uint8)
        source_color = photo_rgb
        photo_metrics = {
            "photo_ground_covered_pixels": int(supported.sum()),
            "photo_ground_holes_filled": int((replace & missing).sum()),
            "photo_ground_late_hits_fixed": int((replace & late).sum()),
            "photo_ground_detail_pixels": int((aligned | guided | soft).sum()),
            "photo_ground_dual_depth_detail_pixels": int(guided.sum()),
            "photo_ground_soft_detail_pixels": int(soft.sum()),
            "photo_ground_strong_detail_pixels": int(strong.sum()),
        }
    rgb[replace], depth[replace], alpha[replace] = source_color[replace], ref_depth[replace], 1.0

    metrics = {
        "tls_near_ground_pixels": int(near.sum()),
        "gs_valid_ground_pixels": int(valid.sum()),
        "gs_early_ground_pixels": int(early.sum()),
        "gs_late_ground_pixels": int(late.sum()),
        "gs_missing_ground_pixels": int(missing.sum()),
        "ground_replaced_pixels": int(replace.sum()),
        **photo_metrics,
        "gs_minus_tls_depth_percentiles_m": np.percentile(residual, [10, 50, 90]).tolist()
        if residual.size
        else None,
    }
    return rgb, depth, alpha, metrics, replace


def _run_replay(payload: dict[str, Any]) -> None:
    from imageio.v2 import get_reader, get_writer, imwrite

    output = Path(payload["output"])
    output.mkdir()
    references = Path(payload["references"])
    scene_dir = physics_scene_for_replay(payload["source"])
    extra = _load_json(scene_dir / "scene_graph.json")["extra"]
    spec_path = scene_dir / extra["terrain_spec_relpath"]
    height_at = load_ground_height(spec_path.parent, _load_json(spec_path))
    visual_scene = Path(payload.get("visual_scene") or payload["source"]["inputs"]["scene_asset"])
    visual = extra if visual_scene == scene_dir else _load_json(visual_scene / "scene_graph.json")["extra"]
    model_dir = visual_scene / visual["gs2d_model_relpath"]
    iteration = int(visual["gs2d_iteration"])
    gs2d_repo = REPO_ROOT / "third_party/repos/gs2d"
    depth_bias = float(payload["source"]["params"].get("depth_bias_m", 0.25))
    photo_config = payload.get("ground_texture")
    texture = GroundTexture.load(Path(photo_config["path"])) if photo_config else None
    local_texture = (
        GroundTexture.load(Path(photo_config["local_path"]))
        if photo_config and photo_config.get("local_path")
        else None
    )
    cameras = tuple(payload.get("cameras", CAMERAS))
    four_views = cameras == ONBOARD_CAMERAS
    detail_tolerance = payload.get("ground_detail_tolerance_m")
    visual_tls_path = payload.get("audit_tls_points")
    visual_scan = np.asarray(np.load(visual_tls_path), dtype=np.float32) if visual_tls_path else None
    if visual_scan is not None and (
        visual_scan.ndim != 2 or visual_scan.shape[1] != 3 or not len(visual_scan)
        or not np.isfinite(visual_scan).all()
    ):
        raise ValueError("Expected nonempty finite XYZ points in the rollout's local frame")
    scan = None
    if four_views and extra.get("raw_capture_dir"):
        scan_path = Path(extra["raw_capture_dir"]) / "tls" / "cropped_local.npy"
        if scan_path.is_file():
            scan = load_tls_points(scan_path)

    preview_count = 0
    if not payload.get("demo_only"):
        preview_count = write_low_altitude_audit(
            gs2d_repo, model_dir, iteration, spec_path, output / "low_alt_audit"
        )
    rows = 0
    videos = []
    with (output / "frames.jsonl").open("w", encoding="utf-8") as log:
        for item in payload["episodes"]:
            episode = Path(item["path"])
            keyframes = set(item["keyframes"])
            frames = item["frames"]
            meta = _load_json(episode / "meta.json")
            fps = float(meta["fps"])
            intrinsics = meta["extra"]["camera_intrinsics"]
            ep_out = output / episode.name
            ep_out.mkdir()
            with ExitStack() as stack:
                h5 = stack.enter_context(h5py.File(episode / "telemetry.h5", "r"))
                foreground = None
                if "third_person" in cameras:
                    foreground = get_reader(str(episode / "videos/third_person_fg.mp4"))
                    stack.callback(foreground.close)
                movie = None
                if payload["video"]:
                    style = "textured" if texture is not None else "ground"
                    layout = "four_views" if four_views else "demo"
                    movie_path = ep_out / f"tls_{style}_{layout}.mp4"
                    video_options = {"codec": "libx264", "quality": 8} if texture is not None else {}
                    movie = stack.enter_context(
                        get_writer(str(movie_path), fps=fps, macro_block_size=1, **video_options)
                    )
                    videos.append(str(movie_path.relative_to(output)))

                for start in range(0, len(frames), 24):
                    batch = frames[start : start + 24]
                    poses = {cam: h5[f"cameras/{cam}_c2w"][batch] for cam in cameras}
                    rendered = {}
                    for cam in cameras:
                        buffers = _render_gs2d_views(
                            gs2d_repo, model_dir, iteration, poses[cam], intrinsics[cam]
                        )
                        rendered[cam] = list(zip(*buffers, strict=True))
                    samples = [
                        i for i, frame in enumerate(batch)
                        if detail_tolerance is not None or frame in keyframes
                    ]
                    median_depths = {}
                    if samples:
                        for cam in cameras:
                            _, median, _ = _render_gs2d_views(
                                gs2d_repo,
                                model_dir,
                                iteration,
                                poses[cam][samples],
                                intrinsics[cam],
                                depth_ratio=1.0,
                            )
                            median_depths[cam] = dict(zip(samples, median, strict=True))

                    for index, frame in enumerate(batch):
                        repaired_views = []
                        for cam in cameras:
                            stem = f"{episode.name}_{cam}_{frame}"
                            with np.load(references / f"{stem}.npz") as saved:
                                reference = {k: saved[k] for k in ("rgb", "depth", "ground")}
                            rgb, gs_depth, gs_alpha = rendered[cam][index]
                            near = near_ground_mask(
                                reference["depth"], reference["ground"], payload["ground_range_m"]
                            )
                            pose = poses[cam][index]
                            ground_photo = (
                                texture.project(reference["depth"], near, pose, intrinsics[cam])
                                if texture is not None
                                else None
                            )
                            refined_pixels = None
                            if local_texture is not None and ground_photo is not None:
                                refined = local_texture.project(
                                    reference["depth"], near, pose, intrinsics[cam],
                                    blend_over=ground_photo,
                                )
                                refined_pixels = int(np.any(refined[0] != ground_photo[0], axis=-1).sum())
                                ground_photo = refined
                            repaired, fixed_depth, fixed_alpha, counts, repair_mask = (
                                _compare_background(
                                    reference,
                                    near,
                                    rgb,
                                    gs_depth,
                                    gs_alpha,
                                    payload["tolerance_m"],
                                    ground_photo,
                                    median_depth=median_depths[cam][index]
                                    if detail_tolerance is not None
                                    else None,
                                    detail_tolerance_m=detail_tolerance or 0.05,
                                    soft_detail=bool(payload.get("ground_soft_detail", False)),
                                    photo_weight=float(payload.get("ground_photo_weight", 0.65)),
                                )
                            )
                            if refined_pixels is not None:
                                counts["local_photo_color_changed_pixels"] = refined_pixels
                            xyz = pose[:3, 3]
                            ground_z = height_at(float(xyz[0]), float(xyz[1]))
                            row = {
                                "episode": episode.name,
                                "camera": cam,
                                "frame": frame,
                                "video_time_s": frame / fps,
                                "sim_time_s": float(h5["timestamps"][frame]),
                                "camera_xyz_m": xyz.tolist(),
                                "tls_ground_z_m": ground_z if math.isfinite(ground_z) else None,
                                "tls_clearance_m": float(xyz[2] - ground_z)
                                if math.isfinite(ground_z)
                                else None,
                                **counts,
                            }
                            evidence = (
                                {
                                    "tls_depth_m": reference["depth"],
                                    "tls_ground_mask": reference["ground"],
                                    "gs_depth_m": gs_depth,
                                    "gs_alpha": gs_alpha,
                                    "repair_mask": repair_mask,
                                }
                                if frame in keyframes
                                else {}
                            )
                            baseline = rgb
                            if cam == "third_person" and foreground is not None:
                                fg_depth = h5["sensors/fg_depth_third_person"][frame]
                                fg_rgb = foreground.get_data(frame)
                                raw_visible = robot_visibility_mask(
                                    fg_depth, gs_depth, depth_bias_m=depth_bias, bg_alpha=gs_alpha
                                )
                                tls_visible = robot_visibility_mask(
                                    fg_depth, reference["depth"], depth_bias_m=depth_bias
                                )
                                fixed_visible = robot_visibility_mask(
                                    fg_depth,
                                    fixed_depth,
                                    depth_bias_m=depth_bias,
                                    bg_alpha=fixed_alpha,
                                )
                                if texture is None:
                                    # The TLS diagnostic uses physical road visibility on all near rays.
                                    fixed_visible[near] = robot_visibility_mask(
                                        fg_depth, reference["depth"]
                                    )[near]
                                false_occlusion = near & tls_visible & ~raw_visible
                                visible_on_ground = int((near & tls_visible).sum())
                                row["robot_tls_visible_pixels_on_ground"] = visible_on_ground
                                row["robot_false_occlusion_pixels_on_ground"] = int(
                                    false_occlusion.sum()
                                )
                                row["robot_false_occlusion_fraction"] = (
                                    float(false_occlusion.sum() / visible_on_ground)
                                    if visible_on_ground
                                    else None
                                )
                                row["robot_pixels_recovered"] = int(
                                    (false_occlusion & fixed_visible).sum()
                                )
                                if texture is not None:
                                    row["robot_false_occlusion_pixels_after_texture"] = int(
                                        (near & tls_visible & ~fixed_visible).sum()
                                    )
                                baseline = rgb.copy()
                                baseline[raw_visible] = fg_rgb[raw_visible]
                                repaired[fixed_visible] = fg_rgb[fixed_visible]
                                if evidence:
                                    evidence.update(
                                        robot_depth_m=fg_depth,
                                        robot_false_occlusion=false_occlusion,
                                    )
                            elif cam == "cam_front" and "sensors/depth_front" in h5:
                                recorded = h5["sensors/depth_front"][frame]
                                _, error = _recorded_depth_comparison(recorded, reference["depth"], near)
                                row["recorded_tls_depth_p95_abs_error_m"] = error
                                if evidence:
                                    evidence["recorded_front_depth_m"] = recorded

                            if evidence:
                                evidence.update(
                                    gs_median_depth_m=median_depths[cam][index],
                                    c2w_opencv=pose,
                                )
                                if scan is not None or visual_scan is not None:
                                    h, w = gs_depth.shape
                                    audit_w, audit_h = max(1, w // 2), max(1, h // 2)
                                    k = intrinsics[cam]
                                    fov = (2 * math.atan(w / (2 * k["fx"])), 2 * math.atan(h / (2 * k["fy"])))
                                    u = ((np.arange(audit_w) + 0.5) * w / audit_w).astype(int)
                                    v = ((np.arange(audit_h) + 0.5) * h / audit_h).astype(int)
                                    uv = np.ix_(v, u)
                                    for key, points, limit in (
                                        ("tls_scan_depth", scan, 15.0),
                                        ("wide_tls_scan_depth", visual_scan, payload.get("audit_max_depth_m", 40.0)),
                                    ):
                                        if points is None:
                                            continue
                                        ref = project_tls_depth(points, pose, audit_w, audit_h, *fov, max_depth_m=limit)
                                        row[key] = summarize_render_depth(ref, gs_depth[uv], gs_alpha[uv])
                                        row[key]["depth_ranges"] = summarize_depth_ranges(ref, gs_depth[uv], gs_alpha[uv])
                                        evidence[f"{key}_m"] = ref
                                if ground_photo is not None:
                                    evidence.update(
                                        photo_ground_mask=ground_photo[1],
                                        repaired_depth_m=fixed_depth,
                                        repaired_alpha=fixed_alpha,
                                    )
                                prefix = ep_out / f"{cam}_{frame:05d}"
                                np.savez_compressed(prefix.with_suffix(".npz"), **evidence)
                                imwrite(
                                    prefix.with_suffix(".png"),
                                    np.concatenate([baseline, reference["rgb"], repaired], axis=1),
                                )
                            log.write(json.dumps(row, allow_nan=False) + "\n")
                            rows += 1
                            repaired_views.append(repaired)
                        if movie is not None:
                            if four_views:
                                movie.append_data(np.concatenate([
                                    np.concatenate(repaired_views[:2], axis=1),
                                    np.concatenate(repaired_views[2:], axis=1),
                                ], axis=0))
                            else:
                                movie.append_data(np.concatenate(repaired_views, axis=1))

    write_json(
        output / "summary.json",
        {
            "source_run": payload["source"]["run_id"],
            "inputs": payload["source"]["inputs"],
            "source_git_commit": payload["source"].get("git_commit"),
            "visual_scene_asset": str(visual_scene),
            "physics_scene_asset": str(scene_dir),
            "processed_camera_frames": rows,
            "low_altitude_previews": preview_count,
            "ground_range_m": payload["ground_range_m"],
            "depth_tolerance_m": payload["tolerance_m"],
            "ground_detail_tolerance_m": detail_tolerance,
            "ground_soft_detail": bool(payload.get("ground_soft_detail", False)),
            "ground_photo_weight": float(payload.get("ground_photo_weight", 0.65)),
            "audit_tls_points": visual_tls_path,
            "audit_max_depth_m": payload.get("audit_max_depth_m") if visual_tls_path else None,
            "keyframe_png_columns": [
                "original",
                "static_tls_reference",
                "tls_photo_ground_repair" if texture is not None else "tls_ground_repair",
            ],
            **(
                {"ground_texture": photo_config["stats"], "low_altitude_preview_source": "raw_2dgs"}
                if photo_config
                else {}
            ),
            "cameras": list(cameras),
            "video_layout": [list(cameras[:2]), list(cameras[2:])] if four_views else [list(cameras)],
            **({"video_columns": list(cameras)} if not four_views else {}),
            "videos": videos,
        },
    )



def _prepare_ground_texture(
    scene: Path, visual_scene: Path, scratch: Path, *,
    episodes: list[dict[str, Any]] | None = None,
    local_texel_m: float | None = None,
    local_padding_m: float = 3.0,
) -> dict[str, Any]:
    extra = _load_json(scene / "scene_graph.json")["extra"]
    capture = _ground_texture_capture_dir(scene, visual_scene)
    spec_path = scene / extra["terrain_spec_relpath"]
    surface = load_ground_surface(spec_path.parent, _load_json(spec_path))
    texture, stats = build_ground_texture(capture, surface)
    path = scratch / "ground_texture.npz"
    texture.save(path)
    stats["raw_capture_dir"] = str(capture)
    print(f"Ground photo coverage: {stats['atlas_covered_fraction']:.1%} of atlas", flush=True)
    result = {"path": str(path), "stats": stats}
    if local_texel_m is not None:
        if not episodes:
            raise ValueError("Local ground texture requires recorded front camera poses")
        xy = []
        for episode in episodes:
            with h5py.File(Path(episode["path"]) / "telemetry.h5", "r") as h5:
                xy.append(h5["cameras/cam_front_c2w"][episode["frames"], :2, 3])
        centers = np.concatenate(xy)
        if not len(centers) or not np.isfinite(centers).all():
            raise ValueError("Local ground texture requires finite front camera centers")
        lo, hi = centers.min(axis=0) - local_padding_m, centers.max(axis=0) + local_padding_m
        x0, x1, y0, y1 = surface.bounds_xy
        bounds = (max(x0, float(lo[0])), min(x1, float(hi[0])),
                  max(y0, float(lo[1])), min(y1, float(hi[1])))
        fine, fine_stats = build_ground_texture(capture, surface, local_texel_m, bounds_xy=bounds)
        local_path = scratch / "local_ground_texture.npz"
        fine.save(local_path)
        result["local_path"] = str(local_path)
        stats["local_atlas"] = {
            **fine_stats, "bounds_xy_m": bounds, "requested_texel_m": local_texel_m,
            "route_padding_m": local_padding_m,
        }
        print(f"Local ground photo coverage: {fine_stats['atlas_covered_fraction']:.1%}", flush=True)
    return result


def publish_sync_demos(report: Path, demos_dir: Path) -> dict[str, Any]:
    """Publish already rendered, two-column textured videos to their canonical names."""
    summary = _load_json(report / "summary.json")
    if summary["cameras"] != list(CAMERAS) or not summary.get("ground_texture") or not summary["videos"]:
        raise ValueError("Expected completed third-person/front textured demos")
    demos_dir.mkdir(parents=True, exist_ok=True)
    videos = []
    with tempfile.TemporaryDirectory(prefix=".sync_demo_", dir=demos_dir) as stage:
        files = []
        for video in summary["videos"]:
            source = report / video
            dest = demos_dir / f"{source.parent.name}_gs2d_sync_demo.mp4"
            if not source.stat().st_size:
                raise ValueError(f"Empty demo: {source}")
            temporary = Path(stage) / dest.name
            shutil.copyfile(source, temporary)
            files.append((temporary, dest))
        for temporary, dest in files:
            temporary.replace(dest)
            videos.append(str(dest))
    return {**summary, "videos": videos}


def render_sync_photo_demos(source: dict[str, Any], demos_dir: Path) -> dict[str, Any]:
    """Render the standard report from saved poses using the replay ground compositor."""
    params = source.get("params", {})
    scene = physics_scene_for_replay(source)
    visual_run = params.get("visual_run")
    visual_scene = Path(source["inputs"]["scene_asset"])
    if visual_run:
        visual_scene = _matched_visual_scene(scene, Path(visual_run))
    else:
        validate_scene_alignment(scene, visual_scene)
    photo_weight = float(params.get("ground_photo_weight", 1.0))
    if not 0.65 <= photo_weight <= 1.0:
        raise ValueError("ground_photo_weight must be in [0.65, 1]")
    demos_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MUJOCO_GL", "egl")
    with tempfile.TemporaryDirectory(prefix=".geometry_replay_", dir=demos_dir) as temp:
        scratch = Path(temp)
        photo_config = _prepare_ground_texture(scene, visual_scene, scratch)
        episodes = _prepare_reference(source, scratch, [], True)
        report = scratch / "report"
        _run_replay({
            "source": source, "visual_scene": str(visual_scene), "references": str(scratch),
            "output": str(report), "episodes": episodes, "video": True,
            "ground_texture": photo_config, "ground_photo_weight": photo_weight,
            "ground_range_m": 8.0, "tolerance_m": 0.10, "demo_only": True,
        })
        return publish_sync_demos(report, demos_dir)

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "run", type=Path, help="Existing run directory or composite_demo_request.json"
    )
    parser.add_argument("--gpu", type=int, help="CUDA device index for the GS2D worker")
    parser.add_argument(
        "--four-views", action="store_true", help="Render onboard front, back, left and right views"
    )
    parser.add_argument(
        "--visual-run", type=Path, help="Use a reconstruction run in the same metric frame"
    )
    parser.add_argument(
        "--rollout-run", type=Path, help="Reuse a separate, newly recorded MuJoCo rollout"
    )
    parser.add_argument(
        "--time", type=float, action="append", help="Video time in seconds, repeatable"
    )
    parser.add_argument(
        "--video", action="store_true", help="Replay all frames and write a repaired demo"
    )
    parser.add_argument(
        "--ground-texture",
        action="store_true",
        help="Project calibrated training photos onto TLS ground and repair its visual coverage",
    )
    parser.add_argument(
        "--ground-detail-m",
        type=float,
        help="Blend medium-opacity ground where both 2DGS depths agree with TLS within this distance",
    )
    parser.add_argument(
        "--ground-soft-detail", action="store_true",
        help="Blend color in nearby, continuous TLS ground with moderately late 2DGS depth",
    )
    parser.add_argument(
        "--ground-local-texel-m", type=float,
        help="Bake a finer ground color overlay along the rendered part of the rollout",
    )
    parser.add_argument("--ground-local-padding-m", type=float, default=3.0,
                        help="Padding around rendered front camera centers in the local atlas")
    parser.add_argument(
        "--depth-audit-only", action="store_true",
        help="Audit all recorded front depth frames against MuJoCo replay without CUDA",
    )
    parser.add_argument("--depth-audit-threshold-m", type=float, default=0.02)
    parser.add_argument("--audit-tls-points", type=Path, help="Additional NPY visual TLS in rollout coordinates")
    parser.add_argument("--audit-max-depth-m", type=float, default=40.0)
    parser.add_argument("--output", type=Path, help="New report directory")
    parser.add_argument(
        "--ground-photo-weight", type=float, default=0.65,
        help="Photo color weight on confident, continuous and aligned near ground",
    )
    parser.add_argument(
        "--publish-sync-demo", action="store_true",
        help="Publish the two-column textured replay to the run's standard demo path",
    )
    parser.add_argument("--ground-range-m", type=float, default=8.0)
    parser.add_argument("--depth-tolerance-m", type=float, default=0.10)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        _run_replay(_load_json(args.run))
        return

    path = args.run.resolve()
    if path.is_dir():
        path = path / "logs/composite_demo_request.json"
    source = _load_json(path)
    if source.get("op_name") != "gs2d.composite_demo":
        parser.error("Expected a saved gs2d.composite_demo request")
    if args.rollout_run:
        rollout = run_artifact(
            args.rollout_run, "deeprobotics_s10.mujoco_rollout", ArtifactKind.ROLLOUT_EPISODE,
        )
        source["inputs"]["rollout_episode"] = str(rollout)
    scene = physics_scene_for_replay(source, require_provenance=args.rollout_run is not None)
    visual_scene = Path(source["inputs"]["scene_asset"])
    if args.visual_run:
        visual_scene = _matched_visual_scene(scene, args.visual_run)
    else:
        validate_scene_alignment(scene, visual_scene)
    default_times = ONBOARD_HOLDOUT_TIMES_S if args.four_views else (0.0, 1.3, 1.5, 1.7, 4.5, 4.7, 4.9)
    times = args.time or list(default_times)
    if not 0.65 <= args.ground_photo_weight <= 1.0 or (args.ground_photo_weight != 0.65 and not args.ground_texture):
        parser.error("--ground-photo-weight must be in [0.65, 1] and needs --ground-texture")
    if args.publish_sync_demo and (not args.ground_texture or not args.video or args.four_views or args.depth_audit_only):
        parser.error("--publish-sync-demo requires --ground-texture --video and the two-column layout")
    if any(not math.isfinite(t) or t < 0 for t in times):
        parser.error("--time must be a finite nonnegative video timestamp")
    if any(not math.isfinite(v) or v <= 0 for v in (args.ground_range_m, args.depth_tolerance_m)):
        parser.error("Ground range and depth tolerance must be positive and finite")
    if args.gpu is not None and args.gpu < 0:
        parser.error("--gpu must be nonnegative")
    if args.ground_soft_detail and (
        args.ground_detail_m is None or args.ground_detail_m >= args.depth_tolerance_m
    ):
        parser.error("--ground-soft-detail needs a detail tolerance strictly below the replacement tolerance")
    if args.ground_local_texel_m is not None and (
        not args.ground_texture or args.depth_audit_only
        or not all(math.isfinite(n) and n > 0 for n in (
            args.ground_local_texel_m, args.ground_local_padding_m,
        ))
    ):
        parser.error("The local atlas needs --ground-texture and positive finite texel size and padding")
    if not math.isfinite(args.audit_max_depth_m) or args.audit_max_depth_m <= 0.25:
        parser.error("Visual TLS audit range must exceed 0.25 m")
    if not math.isfinite(args.depth_audit_threshold_m) or args.depth_audit_threshold_m <= 0:
        parser.error("Depth audit threshold must be positive and finite")
    if args.ground_detail_m is not None and (
        not args.ground_texture
        or not math.isfinite(args.ground_detail_m)
        or not 0 < args.ground_detail_m <= args.depth_tolerance_m
    ):
        parser.error("--ground-detail-m requires --ground-texture and must be within the depth tolerance")

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    output = (
        args.output or path.parent.parent / "report/diagnostics" / f"geometry_replay_{stamp}"
    ).resolve()
    if output.exists():
        parser.error(f"Choose a new output directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MUJOCO_GL", "egl")
    with tempfile.TemporaryDirectory(prefix=".geometry_replay_", dir=output.parent) as scratch_dir:
        scratch = Path(scratch_dir)
        if args.depth_audit_only:
            episodes = _prepare_reference(source, scratch, times, True, ("cam_front",))
            report = scratch / "depth_audit"
            _audit_recorded_front_depth(
                episodes, scratch, report, args.ground_range_m, args.depth_audit_threshold_m,
            )
            report.rename(output)
            print(f"Recorded depth audit: {output}")
            return
        cameras = ONBOARD_CAMERAS if args.four_views else CAMERAS
        episodes = _prepare_reference(source, scratch, times, args.video, cameras)
        photo_config = (
            _prepare_ground_texture(
                scene, visual_scene, scratch, episodes=episodes,
                local_texel_m=args.ground_local_texel_m, local_padding_m=args.ground_local_padding_m,
            )
            if args.ground_texture
            else None
        )
        payload = scratch / "replay.json"
        write_json(
            payload,
            {
                "source": source,
                "visual_scene": str(visual_scene),
                "references": str(scratch),
                "output": str(scratch / "report"),
                "episodes": episodes,
                "video": args.video,
                "cameras": list(cameras),
                "ground_range_m": args.ground_range_m,
                "tolerance_m": args.depth_tolerance_m,
                "ground_texture": photo_config,
                "ground_detail_tolerance_m": args.ground_detail_m,
                "ground_soft_detail": args.ground_soft_detail,
                "ground_photo_weight": args.ground_photo_weight,
                "audit_tls_points": str(args.audit_tls_points.resolve(strict=True)) if args.audit_tls_points else None,
                "audit_max_depth_m": args.audit_max_depth_m,
            },
        )
        command = GS2DCompositeDemoOp().resolve_python_executable("gs2d")
        env = os.environ.copy()
        if len(command) == 1 and Path(command[0]).is_file():
            env["PATH"] = f"{Path(command[0]).parent}{os.pathsep}{env.get('PATH', '')}"
        if args.gpu is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
        subprocess.run(
            [*command, "-m", "wf.integrations.gs2d.replay", "--worker", str(payload)],
            env=env,
            check=True,
        )
        (scratch / "report").rename(output)
    if args.publish_sync_demo:
        demos_dir = Path(source["run_dir"]) / "report" / "demos"
        manifest = publish_sync_demos(output, demos_dir)
        write_json(demos_dir / "gs2d_sync_demo_manifest.json", manifest)
    print(f"Geometry replay report: {output}")


if __name__ == "__main__":
    main()
