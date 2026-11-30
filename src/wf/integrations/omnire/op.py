"""Pure-CPU operator shell for OmniRe (cross-layer integrated RawCapture -> Scene + Episode)."""

from __future__ import annotations

from wf.core.artifacts import ArtifactKind
from wf.core.registry import OperatorSpec, SubprocessIntegrationOperator, register_op


@register_op
class OmniReEndToEndOp(SubprocessIntegrationOperator):
    """Cross-layer integrated operator wrapping ziyc/drivestudio without splitting it apart.

    Produces BOTH ``SceneAsset`` and ``RolloutEpisode`` in one step so downstream
    ``nvidia_fixer``, ``pearl_cf``, and ``verify`` ops attach seamlessly.
    """

    spec = OperatorSpec(
        name="omnire.end_to_end",
        stage="integrated",
        env_name="omnire",
        consumes=[ArtifactKind.RAW_CAPTURE],
        produces=[ArtifactKind.SCENE_ASSET, ArtifactKind.ROLLOUT_EPISODE],
        max_vram_gb=20.0,
        is_integrated=True,
        description="Cross-layer OmniRe (DriveStudio) dynamic 4DGS reconstruction + novel-view rollout.",
    )
    worker_module = "wf.integrations.omnire.worker"
