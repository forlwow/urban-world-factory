"""Standardized data artifact contracts for the Urban World Factory.

Every operator (atomic or cross-layer integrated) communicates exclusively via
immutable on-disk artifacts described by these schemas. This decouples pipeline
stages from directory structure and allows free insertion, removal, A/B swapping,
and single-GPU process-isolated execution.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


class ArtifactKind(str, Enum):
    """The 5 canonical artifact types exchanged across pipeline steps."""

    RAW_CAPTURE = "raw_capture"
    SCENE_ASSET = "scene_asset"
    ROLLOUT_EPISODE = "rollout_episode"
    VERIFIED_DATASET = "verified_dataset"
    EVAL_RESULT = "eval_result"


def compute_short_hash(payload: dict[str, Any], length: int = 8) -> str:
    """Compute a deterministic short SHA-256 hex digest for cache & naming."""
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:length]


class ArtifactMeta(BaseModel):
    """Provenance metadata stored in every artifact's ``artifact.json``."""

    artifact_id: str
    kind: ArtifactKind
    producer_op: str
    created_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")
    )
    parent_artifacts: list[str] = Field(default_factory=list)
    config_hash: str = ""
    git_commit: str = "unknown"
    summary: dict[str, Any] = Field(default_factory=dict)


class ArtifactRecord(BaseModel):
    """Runtime handle pointing to a materialized artifact directory on disk."""

    kind: ArtifactKind
    artifact_id: str
    path: Path
    meta: ArtifactMeta

    def write_meta(self) -> Path:
        """Persist ``artifact.json`` inside the artifact directory."""
        self.path.mkdir(parents=True, exist_ok=True)
        meta_path = self.path / "artifact.json"
        meta_path.write_text(
            self.meta.model_dump_json(indent=2),
            encoding="utf-8",
        )
        return meta_path

    @classmethod
    def from_dir(cls, artifact_dir: Path) -> ArtifactRecord:
        """Load an ``ArtifactRecord`` from an existing artifact directory."""
        meta_path = artifact_dir / "artifact.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"Missing artifact.json in {artifact_dir}")
        meta = ArtifactMeta.model_validate_json(meta_path.read_text(encoding="utf-8"))
        return cls(
            kind=meta.kind,
            artifact_id=meta.artifact_id,
            path=artifact_dir,
            meta=meta,
        )


class SceneGraphContract(BaseModel):
    """Unified 4D scene graph stored in ``SceneAsset/scene_graph.json``."""

    scene_id: str
    world_frame: str = "world_enu"
    bounds_xyz_min: list[float] = Field(default_factory=lambda: [-25.0, -25.0, -2.0])
    bounds_xyz_max: list[float] = Field(default_factory=lambda: [25.0, 25.0, 15.0])
    visual_splat_relpath: str = "visual/splat.ply"
    visual_nurec_usd_relpath: str = "visual/scene_nurec.usd"
    collision_mesh_relpath: str = "physics/collision.obj"
    friction_priors: dict[str, float] = Field(
        default_factory=lambda: {
            "concrete": 0.85,
            "brick": 0.78,
            "stairs": 0.82,
            "grass": 0.55,
            "wet_tile": 0.35,
        }
    )
    dynamic_actors: list[dict[str, Any]] = Field(default_factory=list)
    terrain_preset: str | None = None
    extra: dict[str, Any] = Field(default_factory=dict)


class EpisodeMetaContract(BaseModel):
    """Metadata stored in each episode directory's ``meta.json``."""

    episode_id: str
    scene_id: str
    robot_model: str = "deeprobotics_lynx_s10"
    agent_id: str = "s10_0"
    num_steps: int
    fps: float = 20.0
    is_counterfactual: bool = False
    parent_episode_id: str | None = None
    intervention_type: str | None = None
    cameras: list[str] = Field(default_factory=lambda: ["front", "back", "left", "right"])
    lidars: list[str] = Field(default_factory=lambda: ["front", "back"])
    extra: dict[str, Any] = Field(default_factory=dict)


class EpisodeQAReport(BaseModel):
    """Sidecar verification report written to ``qa.json`` without mutating ``telemetry.h5``."""

    episode_id: str
    physics_passed: bool
    physics_violations: list[dict[str, Any]] = Field(default_factory=list)
    physics_metrics: dict[str, float] = Field(default_factory=dict)
    vlm_fvscore: float | None = None
    vlm_violations: list[dict[str, Any]] = Field(default_factory=list)
    wimle_weight: float = 1.0
    overall_passed: bool = True
