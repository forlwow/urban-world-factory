"""Pure-CPU SceneAsset generator for Week 2 built-in / procedural terrains.

Allows simulation backends (``deeprobotics_s10.isaac_rollout`` and
``deeprobotics_s10.mujoco_rollout``) to run standalone during Week 2 before
real campus 3DGS captures are reconstructed in Week 3–4, while keeping the
strict ``SceneAsset -> RolloutEpisode`` DAG contract intact.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from wf.core.artifacts import (
    ArtifactKind,
    ArtifactMeta,
    ArtifactRecord,
    SceneGraphContract,
)
from wf.core.registry import BaseOperator, ExecutionContext, OperatorSpec, register_op

SUPPORTED_TERRAIN_PRESETS: dict[str, dict[str, Any]] = {
    "isaac_rough_mixed": {
        "backend_hint": "isaac",
        "description": "Official Rough-Deeprobotics-S10-v0 mixed terrain (stairs, boxes, rough, slopes).",
        "sub_terrain_weights": {
            "pyramid_stairs": 0.20,
            "pyramid_stairs_inv": 0.10,
            "boxes": 0.15,
            "random_rough": 0.25,
            "hf_pyramid_slope": 0.15,
            "hf_pyramid_slope_inv": 0.15,
        },
    },
    "isaac_stairs": {
        "backend_hint": "isaac",
        "description": "Stair-focused Isaac Lab procedural micro-terrain (5-18cm step rise).",
        "sub_terrain_weights": {
            "pyramid_stairs": 0.60,
            "pyramid_stairs_inv": 0.20,
            "boxes": 0.10,
            "random_rough": 0.10,
            "hf_pyramid_slope": 0.0,
            "hf_pyramid_slope_inv": 0.0,
        },
        "step_height_range": [0.05, 0.18],
    },
    "isaac_flat": {
        "backend_hint": "isaac",
        "description": "Flat ground plane for clean sensor & baseline policy sanity checks.",
    },
    "mujoco_stairs": {
        "backend_hint": "mujoco",
        "description": "Procedural campus micro-terrain in MuJoCo (8-10cm stairs, 10deg ramp, curbs).",
        "step_height_m": 0.08,
        "num_steps": 4,
        "step_tread_m": 0.36,
        "ramp_slope_deg": 10.0,
    },
    "mujoco_track": {
        "backend_hint": "mujoco",
        "description": "Official DEEP Robotics S10_track.xml competition obstacle course (2,185 STL meshes).",
        "mjcf_relpath": "third_party/repos/sdk_deploy/src/S10_sdk_deploy/S10_description/s10_mjcf/mjcf/S10_track.xml",
    },
    "mujoco_flat": {
        "backend_hint": "mujoco",
        "description": "Flat MuJoCo courtyard with colored visual landmarks & curbs.",
    },
}


@register_op
class BuiltinTerrainSceneOp(BaseOperator):
    """Materializes a ``SceneAsset`` pointing to a built-in Isaac Lab or MuJoCo terrain preset."""

    spec = OperatorSpec(
        name="native.scene.builtin_terrain",
        stage="reconstruct",
        env_name="core_cpu",
        consumes=[],
        produces=[ArtifactKind.SCENE_ASSET],
        max_vram_gb=0.0,
        description="Emit a contract-compliant SceneAsset for Week 2 built-in / procedural terrains.",
    )

    def run(
        self,
        inputs: dict[ArtifactKind, ArtifactRecord],
        ctx: ExecutionContext,
    ) -> dict[ArtifactKind, ArtifactRecord]:
        preset = str(ctx.params.get("terrain_preset", "isaac_rough_mixed"))
        if preset not in SUPPORTED_TERRAIN_PRESETS:
            valid = ", ".join(sorted(SUPPORTED_TERRAIN_PRESETS))
            raise ValueError(f"Unknown terrain_preset '{preset}'. Supported: [{valid}]")

        scene_id = str(ctx.params.get("scene_id", f"builtin_{preset}"))
        preset_cfg = dict(SUPPORTED_TERRAIN_PRESETS[preset])

        # Optionally merge static bounds & friction priors from recipe's scene_config
        bounds_min = [-25.0, -25.0, -2.0]
        bounds_max = [25.0, 25.0, 15.0]
        friction_priors: dict[str, float] | None = None
        spawn_poses: list[dict[str, Any]] = []
        if ctx.scene_config:
            sc_path = Path(ctx.scene_config)
            if sc_path.exists():
                sc_data = yaml.safe_load(sc_path.read_text(encoding="utf-8")) or {}
                bounds_min = list(sc_data.get("bounds_xyz_min", bounds_min))
                bounds_max = list(sc_data.get("bounds_xyz_max", bounds_max))
                if isinstance(sc_data.get("friction_priors"), dict):
                    friction_priors = {
                        str(k): float(v) for k, v in sc_data["friction_priors"].items()
                    }
                spawn_poses = list(sc_data.get("spawn_poses", []))

        out_dir = ctx.data_root.artifact_path(
            kind=ArtifactKind.SCENE_ASSET,
            name=scene_id,
            op_name=self.spec.name,
            short_hash=ctx.config_hash or "terrain01",
        )
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "visual").mkdir(exist_ok=True)
        (out_dir / "physics").mkdir(exist_ok=True)
        (out_dir / "preview").mkdir(exist_ok=True)

        extra = {
            **preset_cfg,
            "spawn_poses": spawn_poses,
            "overrides": {
                k: v for k, v in ctx.params.items() if k not in {"scene_id", "terrain_preset"}
            },
        }
        sg_kwargs: dict[str, Any] = {
            "scene_id": scene_id,
            "bounds_xyz_min": bounds_min,
            "bounds_xyz_max": bounds_max,
            "visual_splat_relpath": "",
            "visual_nurec_usd_relpath": "",
            "collision_mesh_relpath": "",
            "terrain_preset": preset,
            "extra": extra,
        }
        if friction_priors is not None:
            sg_kwargs["friction_priors"] = friction_priors

        scene_graph = SceneGraphContract(**sg_kwargs)
        (out_dir / "scene_graph.json").write_text(
            scene_graph.model_dump_json(indent=2),
            encoding="utf-8",
        )

        rec = ArtifactRecord(
            kind=ArtifactKind.SCENE_ASSET,
            artifact_id=out_dir.name,
            path=out_dir,
            meta=ArtifactMeta(
                artifact_id=out_dir.name,
                kind=ArtifactKind.SCENE_ASSET,
                producer_op=self.spec.name,
                config_hash=ctx.config_hash,
                git_commit=ctx.git_commit,
                summary={
                    "scene_id": scene_id,
                    "terrain_preset": preset,
                    "backend_hint": preset_cfg.get("backend_hint", "any"),
                },
            ),
        )
        rec.write_meta()
        return {ArtifactKind.SCENE_ASSET: rec}
