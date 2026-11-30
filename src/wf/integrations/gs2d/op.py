"""Pure-CPU operator shell for 2DGS geometry-anchored reconstruction."""

from __future__ import annotations

from wf.core.artifacts import ArtifactKind
from wf.core.registry import OperatorSpec, SubprocessIntegrationOperator, register_op


@register_op
class GS2DReconstructOp(SubprocessIntegrationOperator):
    """Reconstruct photorealistic 3DGS + crisp stair/curb collision mesh via 2DGS."""

    spec = OperatorSpec(
        name="gs2d.reconstruct",
        stage="reconstruct",
        env_name="gs2d",
        consumes=[ArtifactKind.RAW_CAPTURE],
        produces=[ArtifactKind.SCENE_ASSET],
        max_vram_gb=16.0,
        description="GLOMAP/SLAM poses + 2DGS planar-regularized splat & collision mesh extraction.",
    )
    worker_module = "wf.integrations.gs2d.worker"
