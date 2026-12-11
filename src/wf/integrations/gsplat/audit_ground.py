"""Audit selected front-camera frames from an existing gsplat A/B replay on CPU."""

from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import imageio.v2 as imageio
import numpy as np

from wf.core.artifacts import ArtifactRecord
from wf.core.storage import write_json
from wf.integrations.gs2d.ground_texture import GroundTexture, build_ground_texture
from wf.integrations.gsplat.replay import (
    _TLS_GAP_CHOICES,
    _apply_ground_texture,
    _ground_assets,
    _GroundEvidence,
    _project_tls_returns,
    _resolve_photo_capture,
)
from wf.native.oxford_spires_lidar import load_json
from wf.native.render_geometry import (
    GroundSurface,
    physics_scene_for_rollout,
    validate_scene_alignment,
)

_MASK_COLORS = {
    "no_ground_hit": (0, 0, 0),
    "ground_hit_without_atlas": (230, 155, 35),
    "atlas_covered_unprotected": (40, 190, 110),
    "foreground_protected": (228, 55, 78),
}
_EVIDENCE_COLORS = {
    _GroundEvidence.OUTSIDE_GROUND: (0, 0, 0),
    _GroundEvidence.NO_RETURN: (100, 110, 125),
    _GroundEvidence.HEIGHT_MISMATCH: (240, 150, 40),
    _GroundEvidence.DEPTH_MISMATCH: (160, 90, 215),
    _GroundEvidence.DIRECT_GROUND: (40, 190, 110),
    _GroundEvidence.INTERPOLATED_GROUND: (50, 180, 225),
    _GroundEvidence.FOREGROUND_GUARD: (228, 55, 78),
}


def _artifact(run: Path, step: str, kind: str, subdir: str, manifest: dict) -> Path:
    entry = manifest["steps"][step]
    if entry["status"] != "DONE":
        raise ValueError(f"Run has no completed {step} step: {run}")
    recorded = Path(entry["outputs"][kind])
    local = run.parent.parent / "01_artifacts" / subdir / recorded.name
    return local if local.is_dir() else recorded


def _write_frame(
    output: Path,
    rgb: np.ndarray,
    depth: np.ndarray,
    alpha: np.ndarray,
    masks: dict[str, np.ndarray],
    *,
    white_background: bool,
) -> dict[str, int]:
    ground_depth = masks["ground_depth_m"]
    residual = depth - ground_depth
    valid = np.isfinite(residual)
    # Negative means the GS expected depth is in front of the collision surface.
    strength = np.rint(np.clip(np.abs(residual[valid]), 0, 1) * 255).astype(np.uint8)
    residual_rgb = np.zeros_like(rgb)
    residual_rgb[valid, 0] = np.where(residual[valid] < 0, strength, 0)
    residual_rgb[valid, 1] = 40
    residual_rgb[valid, 2] = np.where(residual[valid] > 0, strength, 0)
    mask_rgb = np.zeros_like(rgb)
    mask_rgb[masks["ground_hit"]] = _MASK_COLORS["ground_hit_without_atlas"]
    mask_rgb[masks["atlas_covered"]] = _MASK_COLORS["atlas_covered_unprotected"]
    mask_rgb[masks["foreground_protected"]] = _MASK_COLORS["foreground_protected"]

    output.mkdir()
    imageio.imwrite(output / "rgb.png", rgb)
    imageio.imwrite(output / "alpha.png", np.rint(np.clip(alpha, 0, 1) * 255).astype(np.uint8))
    imageio.imwrite(output / "ground_masks.png", mask_rgb)
    imageio.imwrite(output / "signed_depth_residual.png", residual_rgb)
    for name, image in (("ground_depth_mm", ground_depth), ("gs_depth_mm", depth)):
        mm = np.rint(np.clip(np.nan_to_num(image, nan=0.0), 0.0, 65.535) * 1000)
        imageio.imwrite(output / f"{name}.png", mm.astype(np.uint16))
    if white_background:
        # Undo half of the white fill in the decoded replay RGB. H.264 RGB is approximate.
        gray = np.clip(np.rint(rgb - 127.5 * (1 - alpha[..., None])), 0, 255).astype(np.uint8)
        imageio.imwrite(output / "gray_background_preview.png", gray)
    covered, protected, hit = (
        masks[key] for key in ("atlas_covered", "foreground_protected", "ground_hit")
    )
    counts = {
        "pixels": int(depth.size),
        "ground_hit": int(hit.sum()),
        "ground_hit_without_atlas": int((hit & ~covered).sum()),
        "atlas_covered": int(covered.sum()),
        "foreground_protected": int(protected.sum()),
        "tls_ground_restored": int(masks["tls_ground_restored"].sum()),
        "tls_foreground_protected": int(masks["tls_foreground_protected"].sum()),
        "ground_hit_without_saved_gs_depth": int((hit & ~valid).sum()),
        "valid_signed_residual": int(valid.sum()),
        "in_front_of_ground_by_0_15m": int((residual < -0.15).sum()),
    }
    evidence = masks.get("tls_ground_evidence")
    if evidence is not None:
        palette = np.array([_EVIDENCE_COLORS[reason] for reason in _GroundEvidence], dtype=np.uint8)
        imageio.imwrite(output / "tls_ground_evidence.png", palette[evidence])
        for reason in _GroundEvidence:
            if reason == _GroundEvidence.OUTSIDE_GROUND:
                continue
            matched = covered & (evidence == reason)
            counts[f"tls_evidence_{reason.name.lower()}"] = int(matched.sum())
            counts[f"protected_{reason.name.lower()}"] = int((protected & matched).sum())
    return counts


def _audit_episode(
    episode: Path,
    replay: Path,
    output: Path,
    frames: list[int],
    ground: GroundSurface,
    texture: GroundTexture,
    replay_params: dict,
    *,
    background: str | None,
    tls_points: np.ndarray | None = None,
    compare: bool = False,
    tls_ground_max_gap_px: int = 3,
) -> list[dict]:
    camera = "cam_front"
    intrinsics = load_json(episode / "meta.json")["extra"]["camera_intrinsics"][camera]
    shape = (int(intrinsics["height"]), int(intrinsics["width"]))
    intr = [intrinsics[key] for key in ("fx", "fy", "cx", "cy")]
    texture_params = {
        "ground_range_m": float(replay_params.get("ground_range_m", 10.0)),
        "photo_weight": float(replay_params.get("ground_photo_weight", 1.0)),
    }
    with (
        h5py.File(episode / "telemetry.h5", "r") as telemetry,
        h5py.File(replay / "background_depth.h5", "r") as saved,
        imageio.get_reader(str(replay / f"{camera}_background.mp4")) as video,
    ):
        stamps = telemetry["timestamps"][:]
        if saved.attrs.get("depth_mode") != "camera_z_m" or not np.array_equal(
            stamps, saved["timestamps"][:]
        ):
            raise ValueError(f"Saved axial depth does not match the rollout timestamps: {replay}")
        poses = telemetry[f"cameras/{camera}_c2w"]
        depths, alphas = saved[f"{camera}/depth_m"], saved[f"{camera}/alpha"]
        if (
            poses.shape != (len(stamps), 4, 4)
            or depths.shape != (len(stamps), *shape)
            or alphas.shape != depths.shape
            or frames[-1] >= len(stamps)
        ):
            raise ValueError(
                f"Invalid camera shapes or frame indices for {replay} ({len(stamps)} frames)"
            )
        output.mkdir()
        result = []
        for frame in frames:
            rgb, depth, alpha = video.get_data(frame), depths[frame], alphas[frame]
            if rgb.shape != (*shape, 3):
                raise ValueError(f"Saved video resolution does not match the camera: {replay}")
            c2w = poses[frame]
            returns = (
                _project_tls_returns(tls_points, c2w, intr, shape[1], shape[0], ground)
                if tls_points is not None
                else None
            )
            masks = {}
            inputs = (rgb, depth, alpha, c2w, intrinsics, ground, texture)
            repaired, _, _ = _apply_ground_texture(
                *inputs,
                tls_returns=returns,
                tls_ground_max_gap_px=tls_ground_max_gap_px,
                diagnostics=masks,
                **texture_params,
            )
            frame_dir = output / f"frame_{frame:06d}"
            counts = _write_frame(
                frame_dir,
                rgb,
                depth,
                alpha,
                masks,
                white_background=background in ("white", "random"),
            )
            if compare:
                legacy_masks = {}
                legacy, _, _ = _apply_ground_texture(
                    *inputs, diagnostics=legacy_masks, **texture_params
                )
                imageio.imwrite(frame_dir / "textured_legacy_visibility.png", legacy)
                imageio.imwrite(frame_dir / "textured_tls_visibility.png", repaired)
                changes = np.zeros_like(rgb)
                changes[masks["tls_ground_restored"]] = (40, 190, 110)
                changes[
                    masks["tls_foreground_protected"] & ~legacy_masks["foreground_protected"]
                ] = (228, 55, 78)
                imageio.imwrite(frame_dir / "tls_visibility_changes.png", changes)
                counts["legacy_foreground_protected"] = int(
                    legacy_masks["foreground_protected"].sum()
                )
                if returns is not None and tls_ground_max_gap_px > 1:
                    gap1_masks = {}
                    gap1, _, _ = _apply_ground_texture(
                        *inputs,
                        tls_returns=returns,
                        tls_ground_max_gap_px=1,
                        diagnostics=gap1_masks,
                        **texture_params,
                    )
                    gap1_protected = gap1_masks["foreground_protected"]
                    extra = gap1_protected & ~masks["foreground_protected"]
                    imageio.imwrite(frame_dir / "textured_tls_gap1.png", gap1)
                    imageio.imwrite(
                        frame_dir / "tls_gap_restored.png", extra.astype(np.uint8) * 255
                    )
                    counts["gap1_foreground_protected"] = int(gap1_protected.sum())
                    counts["tls_extra_gap_restored"] = int(extra.sum())
            result.append({"frame": frame, "seconds": float(stamps[frame] - stamps[0]), **counts})
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument(
        "--frames", required=True, nargs="+", type=int, help="Zero-based frame indices"
    )
    parser.add_argument(
        "--out", type=Path, help="New output directory (default: report/ground_audit)"
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Export legacy, selected TLS and one-pixel TLS gap comparisons",
    )
    parser.add_argument("--tls-ground-max-gap-px", type=int, choices=_TLS_GAP_CHOICES, default=3)
    args = parser.parse_args()
    frames = sorted(set(args.frames))
    if frames[0] < 0:
        parser.error("Frame indices must be nonnegative")
    run = args.run_dir.resolve()
    output = args.out or run / "report" / "ground_audit"

    try:
        manifest = load_json(run / "manifest.json")
        rollout_path = _artifact(run, "rollout", "rollout_episode", "episodes/sim_raw", manifest)
        tls_scene = physics_scene_for_rollout(ArtifactRecord.from_dir(rollout_path))
        capture, ground = _ground_assets(tls_scene)
        tls_points = np.load(capture / "tls" / "cropped_local.npy").astype(np.float32)
        episode = rollout_path / "ep_00000"
        groups = {}
        for suffix in ("a", "b"):
            replay = run / "report" / "demos" / f"replay_{suffix}" / episode.name
            for name in ("background_depth.h5", "cam_front_background.mp4"):
                if not (replay / name).is_file():
                    raise FileNotFoundError(f"Missing existing replay input: {replay / name}")
            scene = _artifact(run, f"train_{suffix}", "scene_asset", "scenes", manifest)
            validate_scene_alignment(tls_scene, scene)
            photo_capture = _resolve_photo_capture(scene, capture)
            params = load_json(run / "logs" / f"replay_{suffix}_request.json")["params"]
            if not params.get("ground_texture"):
                raise ValueError(f"Ground texture was disabled for replay_{suffix}")
            train_params = load_json(run / "logs" / f"train_{suffix}_request.json")["params"]
            groups[suffix] = (replay, photo_capture, params, train_params.get("background"))
        if output.exists():
            raise FileExistsError(f"Use a new audit output directory: {output}")
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".ground_audit_", dir=output.parent) as temp:
            stage = Path(temp) / "report"
            stage.mkdir()
            atlas_cache = {}
            results = {}
            for suffix, (replay, photo_capture, params, background) in groups.items():
                texel_size_m = float(params.get("ground_texel_m", 0.02))
                key = (photo_capture, texel_size_m)
                if key not in atlas_cache:
                    print(f"Baking ground texture from {photo_capture}", flush=True)
                    atlas_cache[key], _ = build_ground_texture(
                        photo_capture, ground, texel_size_m=texel_size_m
                    )
                results[suffix] = _audit_episode(
                    episode,
                    replay,
                    stage / f"replay_{suffix}",
                    frames,
                    ground,
                    atlas_cache[key],
                    params,
                    background=background,
                    tls_points=tls_points,
                    compare=args.compare,
                    tls_ground_max_gap_px=args.tls_ground_max_gap_px,
                )
            write_json(
                stage / "summary.json",
                {
                    "run_id": manifest["run_id"],
                    "camera": "cam_front",
                    "mask_colors_rgb": _MASK_COLORS,
                    "tls_ground_evidence_colors_rgb": {
                        reason.name.lower(): color for reason, color in _EVIDENCE_COLORS.items()
                    },
                    "tls_ground_max_gap_px": args.tls_ground_max_gap_px,
                    "depth_encoding": "millimeters; 0 means invalid; clipped to 65.535 m",
                    "residual": "GS expected depth minus TLS-derived ground depth; red negative, blue positive",
                    "gray_preview": "approximate gray compositing from decoded RGB and saved alpha",
                    "visibility_comparison": "All renders share exact ground geometry; TLS gap comparisons also share the same TLS projection"
                    if args.compare
                    else None,
                    "groups": results,
                },
            )
            stage.rename(output)
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        parser.error(str(exc))
    print(output / "summary.json")


if __name__ == "__main__":
    main()
