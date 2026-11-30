"""Pure-CPU operator shell for NVIDIA Fixer (~4.6GB VRAM single-step artifact repair)."""

from __future__ import annotations

from wf.core.artifacts import ArtifactKind
from wf.core.registry import OperatorSpec, SubprocessIntegrationOperator, register_op


@register_op
class NvidiaFixerRepairOp(SubprocessIntegrationOperator):
    """Endomorphic enhance step: RolloutEpisode -> RolloutEpisode (artifact-repaired)."""

    spec = OperatorSpec(
        name="nvidia_fixer.repair",
        stage="enhance",
        env_name="nvidia_fixer",
        consumes=[ArtifactKind.ROLLOUT_EPISODE],
        produces=[ArtifactKind.ROLLOUT_EPISODE],
        max_vram_gb=6.0,
        description="Single-step diffusion novel-view repair via nv-tlabs/Fixer (~4.6GB peak VRAM).",
    )
    worker_module = "wf.integrations.nvidia_fixer.worker"
