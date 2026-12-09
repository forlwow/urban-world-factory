"""Run one gsplat operation in its isolated CUDA environment."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np

from wf.core.artifacts import ArtifactKind, ArtifactMeta, ArtifactRecord, SceneGraphContract
from wf.core.storage import DataRootManager, write_json
from wf.native.oxford_spires_lidar import load_json
from wf.native.render_geometry import physics_scene_for_rollout, validate_scene_alignment


def _reconstruct(request: dict, output: Path, capture: ArtifactRecord) -> dict:
    from wf.integrations.gsplat.train import train

    visual = output / "visual"
    visual.mkdir(parents=True, exist_ok=True)
    params = request["params"]
    stats = train(capture.path, visual, params)
    with np.load(capture.path / "seeds.npz") as seed_data:
        xyz = seed_data["xyz"]
    graph = SceneGraphContract(
        scene_id=capture.meta.summary["scene_id"],
        bounds_xyz_min=xyz.min(axis=0).tolist(),
        bounds_xyz_max=xyz.max(axis=0).tolist(),
        collision_mesh_relpath="",
        visual_nurec_usd_relpath="",
        extra={
            "visual_backend": "gsplat",
            "capture_id": capture.artifact_id,
            "depth_mode": "camera_z_m",
        },
    )
    write_json(output / "scene_graph.json", graph.model_dump())
    shutil.copy2(capture.path / "alignment.json", output / "alignment.json")
    write_json(output / "training_report.json", {"params": params, **stats})
    return stats


def _replay(request: dict, output: Path, scene: ArtifactRecord, rollout: ArtifactRecord) -> dict:
    from wf.integrations.gsplat.replay import replay

    tls_scene = physics_scene_for_rollout(rollout)
    validate_scene_alignment(tls_scene, scene.path)
    demo_dir = Path(request["run_dir"]) / "report" / "demos" / request["step_id"]
    stats = replay(scene.path, rollout.path, tls_scene, demo_dir, request["params"])
    result = {
        "demo_dir": str(demo_dir),
        "tls_scene_id": tls_scene.name,
        "visual_scene_id": scene.artifact_id,
        **stats,
    }
    write_json(output / "replay_report.json", result)
    write_json(demo_dir / "replay_report.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", required=True, type=Path)
    req = load_json(parser.parse_args().request)
    inputs = {
        ArtifactKind(kind): ArtifactRecord.from_dir(Path(path))
        for kind, path in req["inputs"].items()
    }
    op = req["op_name"]
    if op == "gsplat.reconstruct":
        result_kind = ArtifactKind.SCENE_ASSET
        raw = inputs[ArtifactKind.RAW_CAPTURE]
        scene_id = raw.meta.summary["scene_id"]
    elif op == "gsplat.replay":
        result_kind = ArtifactKind.EVAL_RESULT
        scene = inputs[ArtifactKind.SCENE_ASSET]
        rollout = inputs[ArtifactKind.ROLLOUT_EPISODE]
        scene_id = load_json(scene.path / "scene_graph.json")["scene_id"]
    else:
        raise ValueError(f"Unsupported gsplat operation: {op}")

    output = DataRootManager(req["data_root"]).artifact_path(
        result_kind, scene_id, op, req["config_hash"]
    )
    output.mkdir(parents=True, exist_ok=True)
    response = Path(req["response_path"])
    response.unlink(missing_ok=True)
    (output / "artifact.json").unlink(missing_ok=True)
    if result_kind == ArtifactKind.SCENE_ASSET:
        stats = _reconstruct(req, output, raw)
    else:
        stats = _replay(req, output, scene, rollout)
    record = ArtifactRecord(
        kind=result_kind,
        artifact_id=output.name,
        path=output,
        meta=ArtifactMeta(
            artifact_id=output.name,
            kind=result_kind,
            producer_op=op,
            parent_artifacts=[record.artifact_id for record in inputs.values()],
            config_hash=req["config_hash"],
            git_commit=req["git_commit"],
            summary={"scene_id": scene_id, **stats},
        ),
    )
    record.write_meta()
    write_json(response, {"outputs": {result_kind.value: str(output)}})


if __name__ == "__main__":
    main()
