"""Storage layout manager for ``$WM_DATA_ROOT`` and standard episode HDF5 I/O.

Layout enforced outside Git:
    $WM_DATA_ROOT/
    ├── 00_weights/
    ├── 01_artifacts/{raw_captures,scenes,episodes,datasets,eval}/
    ├── 02_runs/<run_id>/
    └── 03_releases/<release_version>/
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from wf.core.artifacts import ArtifactKind, EpisodeMetaContract, EpisodeQAReport

KIND_TO_SUBDIR: dict[ArtifactKind, str] = {
    ArtifactKind.RAW_CAPTURE: "raw_captures",
    ArtifactKind.SCENE_ASSET: "scenes",
    ArtifactKind.ROLLOUT_EPISODE: "episodes",
    ArtifactKind.VERIFIED_DATASET: "datasets",
    ArtifactKind.EVAL_RESULT: "eval",
}


def default_data_root() -> Path:
    """Resolve default ``WM_DATA_ROOT`` to sibling ``../data`` next to the repo (Layout A).

    Layout A keeps the Git repository and all datasets/weights/outputs inside one
    portable parent workspace folder::

        <workspace>/
        ├── urban-world-factory/   # Git repo
        └── data/                  # default WM_DATA_ROOT (00_weights..03_releases)
    """
    env_root = os.environ.get("WM_DATA_ROOT")
    if env_root:
        return Path(env_root).expanduser().resolve()
    repo_root = Path(__file__).resolve().parents[3]
    return (repo_root.parent / "data").resolve()


class DataRootManager:
    """Manages the 4-zone output structure under ``$WM_DATA_ROOT``."""

    def __init__(self, root: Path | str | None = None) -> None:
        if root is not None:
            self.root = Path(root).expanduser().resolve()
        else:
            self.root = default_data_root()

    @property
    def weights_dir(self) -> Path:
        return self.root / "00_weights"

    @property
    def artifacts_dir(self) -> Path:
        return self.root / "01_artifacts"

    @property
    def runs_dir(self) -> Path:
        return self.root / "02_runs"

    @property
    def releases_dir(self) -> Path:
        return self.root / "03_releases"

    def init_layout(self) -> Path:
        """Create the canonical 4-zone output folder structure."""
        for base in [self.weights_dir, self.artifacts_dir, self.runs_dir, self.releases_dir]:
            base.mkdir(parents=True, exist_ok=True)
        for sub in KIND_TO_SUBDIR.values():
            (self.artifacts_dir / sub).mkdir(parents=True, exist_ok=True)
        for ep_sub in ["sim_raw", "fixed", "counterfactual"]:
            (self.artifacts_dir / "episodes" / ep_sub).mkdir(parents=True, exist_ok=True)
        return self.root

    def artifact_path(
        self,
        kind: ArtifactKind,
        name: str,
        op_name: str,
        short_hash: str,
        subbucket: str | None = None,
    ) -> Path:
        """Build a collision-free, human-readable artifact path."""
        safe_op = op_name.replace(".", "_")
        folder = f"{name}__{safe_op}__{short_hash}"
        base = self.artifacts_dir / KIND_TO_SUBDIR[kind]
        if subbucket:
            base = base / subbucket
        return base / folder

    def run_dir(self, run_id: str) -> Path:
        path = self.runs_dir / run_id
        for sub in ["config_snapshot", "logs", "report/charts", "report/demos", "report/rejected_cases"]:
            (path / sub).mkdir(parents=True, exist_ok=True)
        return path


def write_episode_dir(
    episode_dir: Path,
    meta: EpisodeMetaContract,
    telemetry: dict[str, np.ndarray],
    qa: EpisodeQAReport | None = None,
) -> Path:
    """Write a standardized episode bundle (``meta.json`` + ``telemetry.h5`` + optional ``qa.json``)."""
    episode_dir.mkdir(parents=True, exist_ok=True)
    (episode_dir / "videos").mkdir(exist_ok=True)

    (episode_dir / "meta.json").write_text(meta.model_dump_json(indent=2), encoding="utf-8")

    h5_path = episode_dir / "telemetry.h5"
    with h5py.File(h5_path, "w") as f:
        f.attrs["episode_id"] = meta.episode_id
        f.attrs["scene_id"] = meta.scene_id
        f.attrs["robot_model"] = meta.robot_model
        f.attrs["agent_id"] = meta.agent_id
        f.attrs["is_counterfactual"] = meta.is_counterfactual
        if meta.parent_episode_id:
            f.attrs["parent_episode_id"] = meta.parent_episode_id
        for key, arr in telemetry.items():
            f.create_dataset(key, data=np.asarray(arr), compression="gzip", compression_opts=4)

    if qa is not None:
        write_episode_qa(episode_dir, qa)

    return episode_dir


def read_episode_meta(episode_dir: Path) -> EpisodeMetaContract:
    """Read ``meta.json`` from an episode directory."""
    return EpisodeMetaContract.model_validate_json(
        (episode_dir / "meta.json").read_text(encoding="utf-8")
    )


def read_episode_telemetry(episode_dir: Path) -> dict[str, np.ndarray]:
    """Load all datasets from an episode's ``telemetry.h5`` into numpy arrays."""
    result: dict[str, np.ndarray] = {}
    with h5py.File(episode_dir / "telemetry.h5", "r") as f:
        def _visitor(name: str, obj: Any) -> None:
            if isinstance(obj, h5py.Dataset):
                result[name] = obj[()]

        f.visititems(_visitor)
    return result


def write_episode_qa(episode_dir: Path, qa: EpisodeQAReport) -> Path:
    """Write sidecar ``qa.json`` without touching ``telemetry.h5``."""
    qa_path = episode_dir / "qa.json"
    qa_path.write_text(qa.model_dump_json(indent=2), encoding="utf-8")
    return qa_path


def read_episode_qa(episode_dir: Path) -> EpisodeQAReport | None:
    """Read sidecar ``qa.json`` if present."""
    qa_path = episode_dir / "qa.json"
    if not qa_path.exists():
        return None
    return EpisodeQAReport.model_validate_json(qa_path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return path
