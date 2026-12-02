"""Pure-CPU operator shells for 2DGS reconstruction and depth-composited demo rendering."""

from __future__ import annotations

from wf.core.artifacts import ArtifactKind
from wf.core.registry import OperatorSpec, SubprocessIntegrationOperator, register_op


@register_op
class GS2DReconstructOp(SubprocessIntegrationOperator):
    """Reconstruct photorealistic 2DGS + TLS-aligned collision geometry & S10 low-altitude audit."""

    spec = OperatorSpec(
        name="gs2d.reconstruct",
        stage="reconstruct",
        env_name="gs2d",
        consumes=[ArtifactKind.RAW_CAPTURE],
        produces=[ArtifactKind.SCENE_ASSET],
        max_vram_gb=16.0,
        description="2DGS training, TLS metric alignment, S10 0.45m low-altitude audit & dual collision export.",
    )
    worker_module = "wf.integrations.gs2d.worker"


@register_op
class GS2DCompositeDemoOp(SubprocessIntegrationOperator):
    """Render 2DGS backgrounds at S10 camera poses and Z-buffer composite synchronized Demo videos."""

    spec = OperatorSpec(
        name="gs2d.composite_demo",
        stage="eval",
        env_name="gs2d",
        consumes=[ArtifactKind.SCENE_ASSET, ArtifactKind.ROLLOUT_EPISODE],
        produces=[ArtifactKind.EVAL_RESULT],
        max_vram_gb=12.0,
        description="Same-pose 2DGS rendering + Z-buffer robot/scene depth compositing into synchronized Demo MP4.",
    )
    worker_module = "wf.integrations.gs2d.worker"
