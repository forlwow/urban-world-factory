"""Pure-CPU operator shells for DEEP Robotics Lynx S10 (Isaac Lab 2.3.2 & ROS2 ingest)."""

from __future__ import annotations

from wf.core.artifacts import ArtifactKind
from wf.core.registry import OperatorSpec, SubprocessIntegrationOperator, register_op


@register_op
class S10RosbagIngestOp(SubprocessIntegrationOperator):
    """Unpack Lynx S10 Pro ROS2 bag (4 wide-angle cams + 2 LiDARs + IMU) into RawCapture."""

    spec = OperatorSpec(
        name="deeprobotics_s10.rosbag_ingest",
        stage="ingest",
        env_name="deeprobotics_s10",
        consumes=[],
        produces=[ArtifactKind.RAW_CAPTURE],
        max_vram_gb=0.0,
        description="Unpack S10 Pro ROS2 MCAP/bag, undistort 4 wide cams, align dual LiDAR SLAM poses.",
    )
    worker_module = "wf.integrations.deeprobotics_s10.worker"


@register_op
class S10IsaacRolloutOp(SubprocessIntegrationOperator):
    """Run Lynx S10 inside Isaac Sim 5.1.0 + Isaac Lab 2.3.2 with NuRec 3DGS + collision Mesh."""

    spec = OperatorSpec(
        name="deeprobotics_s10.isaac_rollout",
        stage="sim",
        env_name="deeprobotics_s10",
        consumes=[ArtifactKind.SCENE_ASSET],
        produces=[ArtifactKind.ROLLOUT_EPISODE],
        max_vram_gb=16.0,
        description="Isaac Lab 2.3.2 Lynx S10 rollout with 4 cams + dual LiDARs -> RolloutEpisode.",
    )
    worker_module = "wf.integrations.deeprobotics_s10.worker"


@register_op
class S10MujocoRolloutOp(SubprocessIntegrationOperator):
    """Lightweight A/B simulation backend using official S10 MJCF + policy.onnx."""

    spec = OperatorSpec(
        name="deeprobotics_s10.mujoco_rollout",
        stage="sim",
        env_name="deeprobotics_s10_mujoco",
        consumes=[ArtifactKind.SCENE_ASSET],
        produces=[ArtifactKind.ROLLOUT_EPISODE],
        max_vram_gb=0.0,
        description="Lightweight MuJoCo + official S10 policy.onnx rollout (CPU/EGL capable, 4 cams + dual LiDAR).",
    )
    worker_module = "wf.integrations.deeprobotics_s10.worker"
