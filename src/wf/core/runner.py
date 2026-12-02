"""Single-GPU sequential DAG recipe validator and resumable runner."""

from __future__ import annotations

import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

from wf.core.artifacts import ArtifactKind, ArtifactRecord, compute_short_hash
from wf.core.registry import ExecutionContext, OperatorRegistry, discover_all_ops
from wf.core.storage import DataRootManager, write_json


class StepConfig(BaseModel):
    """Single step entry inside a YAML recipe."""

    id: str
    op: str
    enabled: bool = True
    inputs_from: list[str] = Field(default_factory=list)
    params: dict[str, Any] = Field(default_factory=dict)


class Recipe(BaseModel):
    """Declarative YAML workflow supporting free insert/delete/swap & cross-layer ops."""

    name: str
    description: str = ""
    robot_config: str | None = None
    scene_config: str | None = None
    steps: list[StepConfig] = Field(default_factory=list)

    @classmethod
    def from_yaml(cls, path: Path | str) -> Recipe:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        return cls.model_validate(raw)


def _current_git_info() -> dict[str, str]:
    info = {"commit": "unknown", "branch": "unknown", "dirty": "unknown"}
    try:
        info["commit"] = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
        info["branch"] = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"], text=True, stderr=subprocess.DEVNULL
        ).strip()
        info["dirty"] = "true" if status else "false"
    except Exception:
        pass
    return info


class DAGRunner:
    """Validates and executes recipes step-by-step on a single GPU with resume caching."""

    def __init__(
        self,
        registry: OperatorRegistry | None = None,
        data_root: DataRootManager | None = None,
    ) -> None:
        self.registry = registry or discover_all_ops()
        self.data_root = data_root or DataRootManager()

    def validate(self, recipe: Recipe) -> list[str]:
        """Validate that all enabled steps wire together cleanly by ArtifactKind.

        Returns a list of resolved execution step IDs; raises ``ValueError`` on
        missing operators, duplicate IDs, or unsatisfied input artifact kinds.
        """
        seen_ids: set[str] = set()
        available_kinds: set[ArtifactKind] = set()
        step_outputs: dict[str, set[ArtifactKind]] = {}
        ordered: list[str] = []

        for step in recipe.steps:
            if not step.enabled:
                continue
            if step.id in seen_ids:
                raise ValueError(f"Duplicate step id '{step.id}' in recipe '{recipe.name}'")
            seen_ids.add(step.id)

            spec = self.registry.get_spec(step.op)

            if step.inputs_from:
                scoped_kinds: set[ArtifactKind] = set()
                for upstream_id in step.inputs_from:
                    if upstream_id not in step_outputs:
                        raise ValueError(
                            f"Step '{step.id}' references unknown or disabled upstream '{upstream_id}'"
                        )
                    scoped_kinds |= step_outputs[upstream_id]
                missing = [k for k in spec.consumes if k not in scoped_kinds]
            else:
                missing = [k for k in spec.consumes if k not in available_kinds]

            if missing:
                raise ValueError(
                    f"Step '{step.id}' (op='{step.op}') requires missing artifact kinds "
                    f"{[m.value for m in missing]}. Available so far: "
                    f"{sorted(k.value for k in available_kinds)}"
                )

            produced = set(spec.produces)
            step_outputs[step.id] = produced
            available_kinds |= produced
            ordered.append(step.id)

        return ordered

    def run(
        self,
        recipe: Recipe,
        recipe_path: Path | None = None,
        gpu_id: int | None = None,
        resume: bool = False,
        run_id: str | None = None,
    ) -> Path:
        """Execute all enabled steps sequentially and persist ``manifest.json``."""
        self.validate(recipe)
        self.data_root.init_layout()

        if run_id is None:
            stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            run_id = f"{stamp}_{recipe.name}"

        run_dir = self.data_root.run_dir(run_id)
        git_info = _current_git_info()
        write_json(run_dir / "git_info.json", git_info)

        if recipe_path and recipe_path.exists():
            shutil.copy2(recipe_path, run_dir / "recipe_snapshot.yaml")
        else:
            (run_dir / "recipe_snapshot.yaml").write_text(
                yaml.safe_dump(recipe.model_dump(), sort_keys=False, allow_unicode=True),
                encoding="utf-8",
            )

        manifest_path = run_dir / "manifest.json"
        manifest: dict[str, Any] = {
            "run_id": run_id,
            "recipe_name": recipe.name,
            "gpu_id": gpu_id,
            "git_commit": git_info["commit"],
            "steps": {},
        }
        if resume and manifest_path.exists():
            import json

            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

        latest_by_kind: dict[ArtifactKind, ArtifactRecord] = {}
        outputs_by_step: dict[str, dict[ArtifactKind, ArtifactRecord]] = {}

        for step in recipe.steps:
            if not step.enabled:
                manifest["steps"][step.id] = {"status": "DISABLED", "op": step.op}
                write_json(manifest_path, manifest)
                continue

            op = self.registry.get(step.op)
            step_inputs: dict[ArtifactKind, ArtifactRecord] = {}
            if step.inputs_from:
                for up_id in step.inputs_from:
                    for k, rec in outputs_by_step[up_id].items():
                        if k in op.spec.consumes:
                            step_inputs[k] = rec
            else:
                for k in op.spec.consumes:
                    step_inputs[k] = latest_by_kind[k]

            cfg_hash = compute_short_hash(
                {
                    "op": step.op,
                    "params": step.params,
                    "inputs": {k.value: v.artifact_id for k, v in step_inputs.items()},
                }
            )

            prev = manifest["steps"].get(step.id, {})
            if (
                resume
                and prev.get("status") == "DONE"
                and prev.get("config_hash") == cfg_hash
                and prev.get("outputs")
                and all(Path(p).exists() for p in prev["outputs"].values())
            ):
                cached_outs = {
                    ArtifactKind(k): ArtifactRecord.from_dir(Path(p))
                    for k, p in prev["outputs"].items()
                }
                outputs_by_step[step.id] = cached_outs
                latest_by_kind.update(cached_outs)
                prev["resumed_from_cache"] = True
                write_json(manifest_path, manifest)
                continue

            ctx = ExecutionContext(
                run_id=run_id,
                step_id=step.id,
                data_root=self.data_root,
                run_dir=run_dir,
                params=step.params,
                gpu_id=gpu_id,
                git_commit=git_info["commit"],
                config_hash=cfg_hash,
                robot_config=recipe.robot_config,
                scene_config=recipe.scene_config,
            )

            t0 = time.perf_counter()
            step_outputs = op.run(step_inputs, ctx)
            elapsed = round(time.perf_counter() - t0, 3)

            outputs_by_step[step.id] = step_outputs
            latest_by_kind.update(step_outputs)

            manifest["steps"][step.id] = {
                "status": "DONE",
                "op": step.op,
                "env_name": op.spec.env_name,
                "config_hash": cfg_hash,
                "elapsed_sec": elapsed,
                "resumed_from_cache": False,
                "outputs": {k.value: str(v.path) for k, v in step_outputs.items()},
            }
            write_json(manifest_path, manifest)

        return run_dir
