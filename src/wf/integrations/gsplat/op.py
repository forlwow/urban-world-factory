"""CPU declarations for the isolated gsplat worker."""

from wf.core.artifacts import ArtifactKind
from wf.core.registry import OperatorSpec, SubprocessIntegrationOperator, register_op


@register_op
class GSplatReconstructOp(SubprocessIntegrationOperator):
    spec = OperatorSpec(
        name="gsplat.reconstruct",
        stage="reconstruct",
        env_name="gsplat",
        consumes=[ArtifactKind.RAW_CAPTURE],
        produces=[ArtifactKind.SCENE_ASSET],
        max_vram_gb=24.0,
        description="Train static 3D Gaussians with optional mobile LiDAR supervision.",
    )
    worker_module = "wf.integrations.gsplat.worker"


@register_op
class GSplatReplayOp(SubprocessIntegrationOperator):
    spec = OperatorSpec(
        name="gsplat.replay",
        stage="eval",
        env_name="gsplat",
        consumes=[ArtifactKind.SCENE_ASSET, ArtifactKind.ROLLOUT_EPISODE],
        produces=[ArtifactKind.EVAL_RESULT],
        max_vram_gb=24.0,
        description="Render metric RGB/depth and composite S10 foreground on an existing rollout.",
    )
    worker_module = "wf.integrations.gsplat.worker"
