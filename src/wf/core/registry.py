"""Plugin operator registry and process-isolated integration base class.

Design rules:
1. ``core`` and every ``integrations/<lib>/op.py`` MUST remain pure-CPU and NEVER
   import heavy third-party GPU libraries (Isaac Lab, gsplat, vLLM, etc.).
2. Heavy GPU operators subclass ``SubprocessIntegrationOperator`` and spawn their
   dedicated ``worker.py`` inside ``envs/<lib>/`` with explicit
   ``CUDA_VISIBLE_DEVICES`` so VRAM is 100% reclaimed when each step exits.
"""

from __future__ import annotations

import importlib
import json
import os
import pkgutil
import subprocess
import sys
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from wf.core.artifacts import ArtifactKind, ArtifactRecord
from wf.core.storage import DataRootManager


class OperatorSpec(BaseModel):
    """Declarative metadata for a registered pipeline operator."""

    name: str
    stage: str  # e.g. ingest, reconstruct, sim, enhance, verify, integrated
    env_name: str = "core_cpu"
    consumes: list[ArtifactKind] = Field(default_factory=list)
    produces: list[ArtifactKind] = Field(default_factory=list)
    max_vram_gb: float = 0.0
    is_integrated: bool = False
    description: str = ""


@dataclass
class ExecutionContext:
    """Runtime context passed to an operator during DAG step execution."""

    run_id: str
    step_id: str
    data_root: DataRootManager
    run_dir: Path
    params: dict[str, Any] = field(default_factory=dict)
    gpu_id: int | None = None
    git_commit: str = "unknown"
    config_hash: str = ""
    dry_run: bool = False
    robot_config: str | None = None
    scene_config: str | None = None


class BaseOperator(ABC):
    """Abstract base class for every atomic or cross-layer integrated operator."""

    spec: OperatorSpec

    @abstractmethod
    def run(
        self,
        inputs: dict[ArtifactKind, ArtifactRecord],
        ctx: ExecutionContext,
    ) -> dict[ArtifactKind, ArtifactRecord]:
        """Execute this operator and return materialized output artifacts."""


class SubprocessIntegrationOperator(BaseOperator):
    """CPU-safe launcher for third-party GPU integrations.

    Subclasses define ``spec`` and ``worker_module`` (e.g.
    ``wf.integrations.gs2d.worker``). At runtime, this spawns a clean subprocess
    in the integration's isolated Python/Conda/Docker environment so:
    - dependency conflicts never occur;
    - single-GPU VRAM (24GB RTX 4090) is 100% freed upon subprocess exit.
    """

    worker_module: str = ""
    _DEFAULT_CONDA_ENV_MAP: dict[str, str] = {
        "gs2d": "gs2d",
        "gsplat": "gsplat",
        "deeprobotics_s10": "isaac_s10",
        "pgsr": "pgsr",
        "nvidia_fixer": "fixer",
        "qwen_vl": "qwen_vl",
        "omnire": "omnire",
    }

    def resolve_python_executable(self, env_name: str) -> list[str]:
        """Resolve how to invoke Python for ``env_name``.

        Lookup order:
        1. ``WF_ENV_CMD_<ENV_NAME>`` (e.g. ``conda run -n gs2d python`` or
           ``docker run --rm --gpus ...``), split on spaces.
        2. Auto-discovered local conda env Python binary (e.g. ``miniconda3/envs/gs2d/bin/python``)
           so users do not have to manually ``export WF_ENV_CMD_*`` on every shell session.
        3. Fallback to current ``sys.executable`` (useful for CPU stub/test mode & MuJoCo in ``world``).
        """
        env_var = f"WF_ENV_CMD_{env_name.upper()}"
        override = os.environ.get(env_var, "").strip()
        if override:
            return override.split()

        conda_env = self._DEFAULT_CONDA_ENV_MAP.get(env_name)
        if conda_env:
            candidates: list[Path] = []
            conda_prefix = os.environ.get("CONDA_PREFIX", "").strip()
            if conda_prefix:
                p = Path(conda_prefix)
                base = p.parent.parent if p.parent.name == "envs" else p
                candidates.append(base / "envs" / conda_env / "bin" / "python")
            home = Path.home()
            for root in (
                home / "miniconda3",
                home / "anaconda3",
                home / "miniforge3",
                home / "mambaforge",
                Path("/opt/conda"),
            ):
                candidates.append(root / "envs" / conda_env / "bin" / "python")
            for py_bin in candidates:
                if py_bin.is_file():
                    return [str(py_bin)]

        return [sys.executable]

    def run(
        self,
        inputs: dict[ArtifactKind, ArtifactRecord],
        ctx: ExecutionContext,
    ) -> dict[ArtifactKind, ArtifactRecord]:
        if not self.worker_module:
            raise ValueError(f"Operator {self.spec.name} missing worker_module")

        payload_path = ctx.run_dir / "logs" / f"{ctx.step_id}_request.json"
        response_path = ctx.run_dir / "logs" / f"{ctx.step_id}_response.json"
        log_path = ctx.run_dir / "logs" / f"{ctx.step_id}.log"

        request = {
            "op_name": self.spec.name,
            "run_id": ctx.run_id,
            "step_id": ctx.step_id,
            "data_root": str(ctx.data_root.root),
            "run_dir": str(ctx.run_dir),
            "config_hash": ctx.config_hash,
            "git_commit": ctx.git_commit,
            "robot_config": ctx.robot_config,
            "scene_config": ctx.scene_config,
            "params": ctx.params,
            "inputs": {k.value: str(v.path) for k, v in inputs.items()},
            "response_path": str(response_path),
        }
        payload_path.write_text(json.dumps(request, indent=2, ensure_ascii=False), encoding="utf-8")

        py_cmd = self.resolve_python_executable(self.spec.env_name)
        cmd = [
            *py_cmd,
            "-m",
            self.worker_module,
            "--request",
            str(payload_path),
        ]
        env = os.environ.copy()
        if len(py_cmd) == 1 and Path(py_cmd[0]).is_file():
            env_bin = str(Path(py_cmd[0]).parent)
            env["PATH"] = f"{env_bin}{os.pathsep}{env.get('PATH', '')}"
        if ctx.gpu_id is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(ctx.gpu_id)

        proc = subprocess.run(
            cmd,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        log_path.write_text(
            f"CMD: {' '.join(cmd)}\n"
            f"EXIT: {proc.returncode}\n"
            f"--- STDOUT ---\n{proc.stdout}\n"
            f"--- STDERR ---\n{proc.stderr}\n",
            encoding="utf-8",
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"Worker failed for op={self.spec.name} (exit={proc.returncode}). "
                f"See log: {log_path}\n{proc.stderr[-800:]}"
            )

        if not response_path.exists():
            raise RuntimeError(f"Worker for {self.spec.name} did not write {response_path}")

        resp = json.loads(response_path.read_text(encoding="utf-8"))
        outputs: dict[ArtifactKind, ArtifactRecord] = {}
        for kind_str, out_dir in resp.get("outputs", {}).items():
            kind = ArtifactKind(kind_str)
            outputs[kind] = ArtifactRecord.from_dir(Path(out_dir))
        return outputs


class OperatorRegistry:
    """Central registry of all discovered operators."""

    def __init__(self) -> None:
        self._ops: dict[str, type[BaseOperator]] = {}

    def register(self, op_cls: type[BaseOperator]) -> type[BaseOperator]:
        name = op_cls.spec.name
        if name in self._ops and self._ops[name] is not op_cls:
            raise ValueError(f"Duplicate operator registration: {name}")
        self._ops[name] = op_cls
        return op_cls

    def get(self, name: str) -> BaseOperator:
        if name not in self._ops:
            available = ", ".join(sorted(self._ops))
            raise KeyError(f"Unknown operator '{name}'. Registered: [{available}]")
        return self._ops[name]()

    def get_spec(self, name: str) -> OperatorSpec:
        if name not in self._ops:
            raise KeyError(f"Unknown operator '{name}'")
        return self._ops[name].spec

    def list_specs(self) -> list[OperatorSpec]:
        return [self._ops[k].spec for k in sorted(self._ops)]


_GLOBAL_REGISTRY = OperatorRegistry()


def get_registry() -> OperatorRegistry:
    return _GLOBAL_REGISTRY


def register_op(op_cls: type[BaseOperator]) -> type[BaseOperator]:
    """Class decorator registering an operator in the global registry."""
    return _GLOBAL_REGISTRY.register(op_cls)


def discover_all_ops() -> OperatorRegistry:
    """Import all pure-CPU native ops and integration ``op.py`` shells.

    Crucially, ``worker.py`` modules inside ``wf.integrations.*`` are NEVER
    imported here, keeping discovery 100% safe on CPU-only machines.
    """
    import wf.integrations as integrations_pkg
    import wf.native as native_pkg

    for mod_info in pkgutil.walk_packages(native_pkg.__path__, prefix="wf.native."):
        if not mod_info.ispkg:
            importlib.import_module(mod_info.name)

    for mod_info in pkgutil.iter_modules(integrations_pkg.__path__):
        if mod_info.ispkg:
            op_module = f"wf.integrations.{mod_info.name}.op"
            try:
                importlib.import_module(op_module)
            except ModuleNotFoundError as exc:
                if exc.name != op_module:
                    raise
    return _GLOBAL_REGISTRY
