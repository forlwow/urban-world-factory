"""Pure-CPU operator shell for PGSR (same-stage A/B peer of ``gs2d.reconstruct``)."""

from __future__ import annotations

from wf.core.artifacts import ArtifactKind
from wf.core.registry import OperatorSpec, SubprocessIntegrationOperator, register_op


@register_op
class PGSRReconstructOp(SubprocessIntegrationOperator):
    """Alternative surface-accurate 3DGS mesh reconstructor for A/B benchmarking against 2DGS."""

    spec = OperatorSpec(
        name="pgsr.reconstruct",
        stage="reconstruct",
        env_name="pgsr",
        consumes=[ArtifactKind.RAW_CAPTURE],
        produces=[ArtifactKind.SCENE_ASSET],
        max_vram_gb=18.0,
        description="PGSR planar Gaussian reconstruction (A/B peer of gs2d.reconstruct).",
    )
    worker_module = "wf.integrations.pgsr.worker"
