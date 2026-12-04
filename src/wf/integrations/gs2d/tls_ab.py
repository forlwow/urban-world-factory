"""Run a visual TLS supervision ablation from an existing side-photo candidate."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import h5py
import numpy as np

from wf.core.artifacts import ArtifactKind, compute_short_hash
from wf.core.runner import DAGRunner, Recipe, _current_git_info
from wf.core.storage import DataRootManager, write_json
from wf.integrations.gs2d.replay import (
    ONBOARD_CAMERAS,
    ONBOARD_HOLDOUT_TIMES_S,
    _matched_visual_scene,
)
from wf.integrations.gs2d.rgb_supervision import rgb_edge_fraction
from wf.integrations.gs2d.tls_depth import load_tls_points
from wf.integrations.gs2d.view_ab import run_artifact
from wf.native.oxford_spires_ingest import read_pcd_xyz


def _wide_scan(raw: Path, pcd: Path, margin_m: float, *, allow_empty: bool = False) -> np.ndarray:
    """Extend the original TLS crop in its existing metric frame."""
    align = json.loads((raw / "alignment.json").read_text(encoding="utf-8"))
    spec = json.loads((raw / "tls/terrain_spec.json").read_text(encoding="utf-8"))
    transform = np.asarray(align["T_local_world"], dtype=np.float64)
    if (
        transform.shape != (4, 4) or not np.isfinite(transform).all()
        or not np.allclose(transform[:3, :3].T @ transform[:3, :3], np.eye(3), atol=1e-6)
    ):
        raise ValueError("Expected the original finite T_local_world transform")
    base = load_tls_points(raw / "tls/cropped_local.npy")
    points = read_pcd_xyz(pcd)
    # The baseline points retain their original sampling budget. Extra points
    # outside the original local scan bounds have a separate bounded budget.
    original = np.load(raw / "tls/cropped_local.npy", mmap_mode="r")
    original_world = (original - transform[:3, 3]) @ transform[:3, :3]
    old_min, old_max = original_world.min(axis=0), original_world.max(axis=0)
    del original_world
    xmin, xmax, ymin, ymax = spec["bounds_xy"]
    lo = np.array([xmin - margin_m, ymin - margin_m, spec["z_min_m"] - 3.5])
    hi = np.array([xmax + margin_m, ymax + margin_m, spec["z_max_m"] + max(margin_m, 16.0)])
    added = []
    for offset in range(0, len(points), 250_000):
        world = points[offset : offset + 250_000]
        local = world @ transform[:3, :3].T + transform[:3, 3]
        in_region = ((lo <= local) & (local <= hi)).all(axis=1)
        outside_old = ((world < old_min - 1e-4) | (world > old_max + 1e-4)).any(axis=1)
        added.append(local[in_region & outside_old].astype(np.float32))
    extra = np.concatenate(added) if added else np.empty((0, 3), dtype=np.float32)
    if not len(extra) and not allow_empty:
        raise ValueError("Expanded TLS crop found no additional points in the original local frame")
    extra = extra[::max(1, math.ceil(len(extra) / 1_000_000))]
    print(f"Visual TLS points: {len(base):,} original + {len(extra):,} additional", flush=True)
    return np.concatenate([base, extra])


def _onboard_views(
    rollout: Path, scene_id: str, held_out_times: tuple[float, ...] = ONBOARD_HOLDOUT_TIMES_S,
) -> list[dict[str, Any]]:
    """Sample saved S10 poses, leaving out the windows used for acceptance."""
    views = []
    for telem in sorted(rollout.glob("*/telemetry.h5")):
        meta = json.loads((telem.parent / "meta.json").read_text(encoding="utf-8"))
        fps = float(meta["fps"])
        if meta["scene_id"] != scene_id or not math.isfinite(fps) or fps <= 0:
            raise ValueError(f"Scene ID or FPS mismatch for {telem.parent}")
        with h5py.File(telem, "r") as h5:
            count = len(h5["timestamps"])
            held_out = {min(round(t * fps), count - 1) for t in held_out_times}
            guard_frames = max(1, math.ceil(0.15 * fps))
            keep = [
                frame for frame in range(0, count, max(1, round(0.5 * fps)))
                if all(abs(frame - held) > guard_frames for held in held_out)
            ]
            for cam in ONBOARD_CAMERAS:
                k = meta["extra"]["camera_intrinsics"][cam]
                width, height = int(k["width"]), int(k["height"])
                fx, fy = float(k["fx"]), float(k["fy"])
                if (
                    min(width, height, fx, fy) <= 0
                    or not np.isfinite([fx, fy, k["cx"], k["cy"]]).all()
                    or not np.allclose([k["cx"], k["cy"]], [width / 2, height / 2], rtol=0, atol=1e-4)
                ):
                    raise ValueError(f"{cam} requires a valid centered-pinhole calibration")
                poses = h5[f"cameras/{cam}_c2w"][keep]
                if poses.shape != (len(keep), 4, 4) or not np.isfinite(poses).all():
                    raise ValueError(f"{cam} has invalid poses")
                scale = min(1.0, 480 / max(width, height))
                w, h = max(1, round(width * scale)), max(1, round(height * scale))
                for frame, pose in zip(keep, poses, strict=True):
                    views.append({
                        "episode": telem.parent.name,
                        "camera": cam,
                        "frame": frame,
                        "c2w_opencv": pose.tolist(),
                        "width": w,
                        "height": h,
                        "fx": fx * w / width,
                        "fy": fy * h / height,
                    })
    if not views:
        raise ValueError(f"No usable recorded onboard views under {rollout}")
    return views


def _file_signature(path: Path) -> dict[str, Any]:
    stat = path.stat()
    return {"path": str(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def run_ab(
    candidate: Path, run_id: str, gpu: int, *, pcd: Path | None, margin_m: float,
    onboard_run: Path | None, prepare_only: bool = False, max_depth_m: float = 15.0,
    side_photo_depth: bool = False, far_weight: float = 0.05, far_loss: str = "metric",
    filter_far_occlusion: bool = False, shuffle_route_views: bool = False,
    rgb_edge_mask_fraction: float | None = None,
) -> Path:
    if not math.isfinite(max_depth_m) or max_depth_m <= 0.25:
        raise ValueError("TLS depth limit must exceed 0.25 m")
    if not math.isfinite(far_weight) or far_weight < 0 or far_loss not in ("metric", "relative"):
        raise ValueError("Expected nonnegative finite TLS far weight and metric or relative far loss")
    if rgb_edge_mask_fraction is not None:
        rgb_edge_mask_fraction = rgb_edge_fraction(rgb_edge_mask_fraction)
    recipe = Recipe.from_yaml(candidate / "recipe_snapshot.yaml")
    [ingest, recon] = [step for step in recipe.steps if step.enabled]
    if (
        ingest.op != "native.ingest.oxford_spires"
        or recon.op != "gs2d.reconstruct"
        or recon.inputs_from != [ingest.id]
        or float(recon.params.get("tls_depth_weight", 0)) <= 0
        or recon.params.get("collision_source") != "tls_hfield"
    ):
        raise ValueError("Expected a side-photo run with TLS supervision and collision geometry")
    raw = run_artifact(candidate, ingest.op, ArtifactKind.RAW_CAPTURE)
    split = json.loads((raw / "colmap/view_split.json").read_text(encoding="utf-8"))
    if not split.get("extra_images") or not split.get("holdout"):
        raise ValueError("Expected a fixed side-photo training and holdout split")
    saved = json.loads((candidate / "manifest.json").read_text(encoding="utf-8"))
    ingest_step = saved["steps"][ingest.id]
    expected_hash = compute_short_hash({"op": ingest.op, "params": ingest.params, "inputs": {}})
    if ingest_step["status"] != "DONE" or ingest_step["config_hash"] != expected_hash:
        raise ValueError("Candidate ingest cache does not match its recipe snapshot")

    data_root = DataRootManager(candidate.parent.parent)
    target = data_root.run_dir(run_id)
    inputs = target / "inputs"
    inputs.mkdir(exist_ok=True)
    settings = {
        "tls_far_weight": far_weight, "tls_far_loss": far_loss,
        "tls_far_occlusion_filter": filter_far_occlusion, "tls_shuffle_route_views": shuffle_route_views,
    }
    provenance: dict[str, Any] = {
        "candidate": str(candidate), "raw_capture": str(raw), "max_depth_m": max_depth_m,
        "side_photo_depth": side_photo_depth, **settings,
    }
    recon.params.update(settings, tls_max_depth_m=max_depth_m)
    if rgb_edge_mask_fraction is not None:
        provenance["rgb_edge_mask_fraction"] = rgb_edge_mask_fraction
        recon.params["rgb_edge_mask_fraction"] = rgb_edge_mask_fraction
    if side_photo_depth:
        recon.params["tls_side_photo_depth"] = True
    if pcd is not None:
        provenance["wide_scan"] = {"source": _file_signature(pcd), "margin_m": margin_m}
    rollout = None
    if onboard_run is not None:
        source = json.loads(
            (onboard_run / "logs/composite_demo_request.json").read_text(encoding="utf-8")
        )
        _matched_visual_scene(Path(source["inputs"]["scene_asset"]), candidate)
        rollout = Path(source["inputs"]["rollout_episode"])
        provenance["onboard_holdout_times_s"] = list(ONBOARD_HOLDOUT_TIMES_S)
        provenance["onboard"] = [
            _file_signature(path)
            for path in sorted(rollout.glob("*/*"))
            if path.name in ("telemetry.h5", "meta.json")
        ]

    provenance_file = inputs / "visual_tls_experiment.json"
    if provenance_file.is_file():
        previous = json.loads(provenance_file.read_text(encoding="utf-8"))
        if previous != provenance:
            raise ValueError("Choose a new run ID for changed experiment inputs")
    elif (target / "manifest.json").exists():
        raise ValueError("Choose an unused run ID for the visual TLS experiment")

    if pcd is not None:
        wide = inputs / "visual_tls_points.npy"
        if not wide.is_file():
            points = _wide_scan(raw, pcd, margin_m)
            with NamedTemporaryFile(dir=inputs, suffix=".npy", delete=False) as temp:
                try:
                    np.save(temp, points)
                    temp.flush()
                    os.replace(temp.name, wide)
                finally:
                    Path(temp.name).unlink(missing_ok=True)
        recon.params["tls_visual_points"] = str(wide)
    if rollout is not None:
        view_file = inputs / "onboard_views.json"
        if not view_file.is_file():
            write_json(view_file, {
                "views": _onboard_views(rollout, recon.params["scene_id"]),
                "holdout_times_s": list(ONBOARD_HOLDOUT_TIMES_S),
            })
        recon.params["tls_onboard_views"] = str(view_file)
    if not provenance_file.is_file():
        write_json(provenance_file, provenance)

    recipe.name = f"{recipe.name}_visual_tls"
    recipe.description = "Change visual TLS supervision while reusing the fixed RGB and collision capture."
    manifest = target / "manifest.json"
    if not manifest.is_file():
        write_json(manifest, {
            "run_id": run_id, "recipe_name": recipe.name, "gpu_id": gpu,
            "git_commit": _current_git_info()["commit"], "steps": {ingest.id: ingest_step},
        })
    runner = DAGRunner(data_root=data_root)
    runner.validate(recipe)
    if prepare_only:
        # The prepared JSON is also a valid YAML recipe for wf run --resume.
        write_json(target / "visual_tls_recipe.json", recipe.model_dump())
        return target
    return runner.run(recipe, gpu_id=gpu, run_id=run_id, resume=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--wide-tls-pcd", type=Path, help="Original scan in the dataset's world frame")
    parser.add_argument("--margin-m", type=float, default=15.0)
    parser.add_argument("--max-depth-m", type=float, default=15.0)
    parser.add_argument("--include-side-photo-depth", action="store_true")
    parser.add_argument("--onboard-run", type=Path, help="Baseline run with saved four-view rollout")
    parser.add_argument("--far-weight", type=float, default=0.05)
    parser.add_argument("--far-loss", choices=("metric", "relative"), default="metric")
    parser.add_argument("--far-occlusion-filter", action="store_true")
    parser.add_argument("--shuffle-route-views", action="store_true")
    parser.add_argument(
        "--rgb-edge-mask-fraction", type=rgb_edge_fraction,
        help="Exclude this fraction of image width per side from training L1 and SSIM",
    )
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    candidate = args.candidate.resolve()
    if (
        candidate.parent.name != "02_runs"
        or Path(args.run_id).name != args.run_id
        or args.run_id in ("", ".", "..", candidate.name)
        or args.gpu < 0
        or not math.isfinite(args.margin_m)
        or args.margin_m <= 0
        or (
            args.wide_tls_pcd is None
            and args.onboard_run is None
            and not args.include_side_photo_depth
            and args.max_depth_m == 15.0
            and args.rgb_edge_mask_fraction is None
        )
    ):
        parser.error("Supply a distinct run ID, a valid GPU and margin, and at least one ablation option")
    path = run_ab(
        candidate, args.run_id, args.gpu,
        pcd=args.wide_tls_pcd.resolve() if args.wide_tls_pcd else None,
        margin_m=args.margin_m,
        onboard_run=args.onboard_run.resolve() if args.onboard_run else None,
        prepare_only=args.prepare_only,
        max_depth_m=args.max_depth_m,
        side_photo_depth=args.include_side_photo_depth,
        far_weight=args.far_weight, far_loss=args.far_loss,
        filter_far_occlusion=args.far_occlusion_filter, shuffle_route_views=args.shuffle_route_views,
        rgb_edge_mask_fraction=args.rgb_edge_mask_fraction,
    )
    print(f"Visual TLS experiment: {path}")


if __name__ == "__main__":
    main()
