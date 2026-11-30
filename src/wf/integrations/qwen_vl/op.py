"""Pure-CPU operator shell for offline single-GPU Qwen2.5-VL-7B batch verification."""

from __future__ import annotations

from wf.core.artifacts import ArtifactKind
from wf.core.registry import OperatorSpec, SubprocessIntegrationOperator, register_op


@register_op
class QwenVLBatchVerifyOp(SubprocessIntegrationOperator):
    """L4b offline batch VLM + FVScore verifier (exits immediately to release VRAM)."""

    spec = OperatorSpec(
        name="qwen_vl.verify_batch",
        stage="verify",
        env_name="qwen_vl",
        consumes=[ArtifactKind.ROLLOUT_EPISODE],
        produces=[ArtifactKind.VERIFIED_DATASET],
        max_vram_gb=18.0,
        description="Offline single-GPU Qwen2.5-VL-7B + FVScore temporal verifier (no persistent server).",
    )
    worker_module = "wf.integrations.qwen_vl.worker"
