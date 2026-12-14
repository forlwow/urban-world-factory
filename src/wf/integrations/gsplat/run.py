"""Bind existing Keble artifacts to the single-GPU gsplat A/B recipe."""

from __future__ import annotations

import argparse
import fcntl
import re
from pathlib import Path

import numpy as np

from wf.core.artifacts import ArtifactKind, ArtifactRecord
from wf.core.runner import DAGRunner, Recipe
from wf.core.storage import DataRootManager, write_json
from wf.native.oxford_spires_lidar import SYNC_ARCHIVE, load_json
from wf.native.render_geometry import physics_scene_for_rollout

_RECIPE = Path(__file__).resolve().parents[4] / "recipes" / "w3_oxford_keble_gsplat.yaml"


def _from_run(run: Path, kind: ArtifactKind, op: str) -> ArtifactRecord:
    manifest = load_json(run / "manifest.json")
    results = [
        Path(step["outputs"][kind.value])
        for step in manifest["steps"].values()
        if step["op"] == op and step["status"] == "DONE" and kind.value in step.get("outputs", {})
    ]
    if len(results) != 1:
        raise ValueError(f"Expected one finished {kind.value} from {op} in {run}")
    path = results[0]
    relative = {
        ArtifactKind.RAW_CAPTURE: "raw_captures",
        ArtifactKind.ROLLOUT_EPISODE: "episodes/sim_raw",
    }[kind]
    nearby = run.parent.parent / "01_artifacts" / relative / path.name
    return ArtifactRecord.from_dir(nearby if nearby.is_dir() else path.resolve())


def _file_signature(path: Path) -> dict:
    stat = path.stat()
    if not path.is_file():
        raise ValueError(f"Expected a source file at {path}")
    return {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def _validate_rollout(capture: ArtifactRecord, episode: ArtifactRecord) -> None:
    if episode.kind != ArtifactKind.ROLLOUT_EPISODE:
        raise ValueError("Replay requires a recorded RolloutEpisode artifact")
    tls = physics_scene_for_rollout(episode)
    graph = load_json(tls / "scene_graph.json")
    if graph["scene_id"] != capture.meta.summary["scene_id"]:
        raise ValueError("The rollout and the RGB/LiDAR data refer to different scenes")
    a, b = (
        np.asarray(load_json(path / "alignment.json")["T_local_world"])
        for path in (tls, capture.path)
    )
    if a.shape != (4, 4) or b.shape != (4, 4) or not np.allclose(a, b, atol=1e-7, rtol=0):
        raise ValueError("The rollout and the RGB/LiDAR data use different metric transforms")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    capture_group = parser.add_mutually_exclusive_group()
    capture_group.add_argument(
        "--capture-run", type=Path, help="Existing side_ab run with manifest.json"
    )
    capture_group.add_argument(
        "--capture-dir", type=Path, help="Existing pinhole RawCapture artifact directory"
    )
    rollout_group = parser.add_mutually_exclusive_group()
    rollout_group.add_argument(
        "--rollout-run", type=Path, help="Existing 26-second MuJoCo run directory"
    )
    rollout_group.add_argument(
        "--rollout-dir", type=Path, help="Recorded RolloutEpisode artifact directory"
    )
    parser.add_argument(
        "--source-dir", type=Path, help="Directory created by fetch_oxford_spires_keble04.py"
    )
    parser.add_argument(
        "--run-id", required=True, help="Distinct run folder name, e.g. gsplat_0001"
    )
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument(
        "--prepare-only", action="store_true", help="CPU input preparation and projection report"
    )
    parser.add_argument(
        "--smoke", action="store_true", help="20 steps at quarter resolution, skip LPIPS"
    )
    parser.add_argument(
        "--skip-lpips",
        action="store_true",
        help="Evaluate PSNR/SSIM without downloading LPIPS weights",
    )
    parser.add_argument(
        "--cameras", nargs="+", help="Replay cameras, e.g. cam_front cam_left third_person"
    )
    parser.add_argument(
        "--no-ground-texture",
        action="store_true",
        help="Skip optional photo-baked ground texture demo during replay",
    )
    parser.add_argument(
        "--resume", action="store_true", help="Reuse stages already completed for this run"
    )
    experiment = parser.add_mutually_exclusive_group()
    experiment.add_argument(
        "--surface-ab",
        action="store_true",
        help="0006 sustained disparity vs added surface opacity",
    )
    experiment.add_argument(
        "--free-space-ab",
        action="store_true",
        help="Use the old LiDAR B as A, add mobile free-space loss to B and audit both replays",
    )
    experiment.add_argument(
        "--ground-ab",
        action="store_true",
        help="0007 mobile plane seeds vs the same seeds with geometric regularization",
    )
    args = parser.parse_args()
    if args.ground_ab:
        args.surface_ab = True
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.run_id) or args.gpu < 0:
        parser.error("Supply a plain run folder name and a nonnegative GPU index")

    data_root = DataRootManager()
    recipe = Recipe.from_yaml(_RECIPE)
    steps = {step.id: step for step in recipe.steps}
    if args.free_space_ab or args.surface_ab:
        steps["train_a"].params.update(steps["train_b"].params)
        steps["train_b"].params["free_space_weight"] = 0.04
        for suffix in ("a", "b"):
            steps[f"replay_{suffix}"].params["audit_free_space"] = True
    if args.surface_ab:
        for suffix in ("a", "b"):
            steps[f"replay_{suffix}"].params["audit_surface"] = True
            params = steps[f"train_{suffix}"].params
            params.update(
                free_space_weight=0.04,
                depth_floor=0.005,
                depth_stop_iter=params["iterations"],
                expected_split=[257, 20],
                surface_weight=0.02 if suffix == "b" else 0.0,
                surface_min_alpha=0.5,
            )
    if args.ground_ab:
        for suffix in ("a", "b"):
            steps[f"train_{suffix}"].params.update(
                surface_weight=0.02,
                mobile_ground=True,
                ground_height_m=1.8,
                ground_weight=0.002 if suffix == "b" else 0.0,
            )
    try:
        existing_run = data_root.runs_dir / args.run_id
        if (existing_run / "manifest.json").exists():
            manifest = load_json(existing_run / "manifest.json")
            if manifest["recipe_name"] != recipe.name or not args.resume:
                raise ValueError(
                    f"Use a fresh run ID or --resume for an existing gsplat run: {existing_run}"
                )
        capture = (
            ArtifactRecord.from_dir(args.capture_dir.resolve())
            if args.capture_dir
            else _from_run(
                (args.capture_run or data_root.runs_dir / "W03_keble04_side_ab").resolve(),
                ArtifactKind.RAW_CAPTURE,
                "native.ingest.oxford_spires",
            )
        )
        source_dir = (
            args.source_dir
            or data_root.artifacts_dir / "raw_captures" / "oxford_spires_keble_04_source"
        ).resolve()
        mobile_dir = source_dir / "mobile_lidar"
        cloud_zip = mobile_dir / SYNC_ARCHIVE
        if not cloud_zip.is_file():
            nested = list(mobile_dir.rglob(SYNC_ARCHIVE))
            if len(nested) == 1:
                cloud_zip = nested[0]
        gt_tum = source_dir / "gt-tum.txt"
        steps["prepare"].params.update(
            capture=str(capture.path),
            nvs=str(source_dir / "nvs_keble_04"),
            run_id=args.run_id,
            cloud_zip=str(cloud_zip),
            gt_tum=str(gt_tum),
            source_signatures={path.name: _file_signature(path) for path in (cloud_zip, gt_tum)},
        )
        include = {"prepare"}
        if not args.prepare_only:
            include.update(("train_a", "train_b"))
            for name in ("train_a", "train_b"):
                params = steps[name].params
                params["run_id"] = args.run_id
                if args.smoke:
                    params.update(
                        iterations=20,
                        refine_stop_iter=15,
                        depth_start_iter=4,
                        depth_stop_iter=20 if args.surface_ab else 15,
                        resolution_scale=0.25,
                        lpips=False,
                    )
                if args.skip_lpips:
                    params["lpips"] = False
            rollout = None
            if args.rollout_dir:
                rollout = ArtifactRecord.from_dir(args.rollout_dir.resolve())
            if args.rollout_run:
                rollout = _from_run(
                    args.rollout_run.resolve(),
                    ArtifactKind.ROLLOUT_EPISODE,
                    "deeprobotics_s10.mujoco_rollout",
                )
            if rollout is not None:
                _validate_rollout(capture, rollout)
                steps["rollout"].params.update(
                    path=str(rollout.path), artifact_id=rollout.artifact_id
                )
                include.update(("rollout", "replay_a", "replay_b"))
                for name in ("replay_a", "replay_b"):
                    if args.cameras:
                        steps[name].params["cameras"] = args.cameras
                    if args.no_ground_texture:
                        steps[name].params["ground_texture"] = False
        recipe.steps = [step for step in recipe.steps if step.id in include]
    except (FileNotFoundError, ValueError, KeyError) as exc:
        parser.error(str(exc))

    runner = DAGRunner(data_root=data_root)
    lock_dir = data_root.run_dir(args.run_id)
    with (lock_dir / ".gsplat.lock").open("a") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f"Run already active: {lock_dir}")
        if (lock_dir / "manifest.json").exists() and not args.resume:
            parser.error(f"Existing run directory: {lock_dir}")
        out = runner.run(recipe, gpu_id=args.gpu, run_id=args.run_id, resume=args.resume)
    manifest = load_json(out / "manifest.json")
    prepared = Path(manifest["steps"]["prepare"]["outputs"][ArtifactKind.RAW_CAPTURE.value])
    print(f"Projection report: {prepared / 'diagnostics'}")
    if {"train_a", "train_b"} <= include:
        comparison = {}
        for suffix in ("a", "b"):
            scene = Path(
                manifest["steps"][f"train_{suffix}"]["outputs"][ArtifactKind.SCENE_ASSET.value]
            )
            comparison[suffix] = load_json(scene / "training_report.json")
            if f"replay_{suffix}" in include:
                result = Path(
                    manifest["steps"][f"replay_{suffix}"]["outputs"][ArtifactKind.EVAL_RESULT.value]
                )
                comparison[suffix]["replay"] = load_json(result / "replay_report.json")
        write_json(out / "report" / "ab_summary.json", comparison)
        print(f"A/B summary: {out / 'report' / 'ab_summary.json'}")
    print(f"Run directory: {out}")


if __name__ == "__main__":
    main()
