"""Synthetic Lynx S10 rollout generator for Week 1 CPU smoke testing & CI."""

from __future__ import annotations

import numpy as np

from wf.core.artifacts import (
    ArtifactKind,
    ArtifactMeta,
    ArtifactRecord,
    EpisodeMetaContract,
)
from wf.core.registry import BaseOperator, ExecutionContext, OperatorSpec, register_op
from wf.core.storage import write_episode_dir


def _build_synthetic_s10_telemetry(
    num_steps: int,
    fps: float,
    inject_fault: str | None = None,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    t = np.arange(num_steps, dtype=np.float64) / fps

    base_pose = np.zeros((num_steps, 7), dtype=np.float32)
    base_pose[:, 0] = 0.8 * t  # forward x (0.8 m/s)
    base_pose[:, 2] = 0.40  # nominal S10 standing height (0.40 m)
    base_pose[:, 3] = 1.0  # identity quaternion (w=1, x=0, y=0, z=0)

    base_vel = np.zeros((num_steps, 6), dtype=np.float32)
    base_vel[:, 0] = 0.8

    joint_pos = rng.normal(0.0, 0.05, size=(num_steps, 16)).astype(np.float32)
    joint_vel = rng.normal(0.0, 0.2, size=(num_steps, 16)).astype(np.float32)
    joint_torque = rng.normal(0.0, 1.5, size=(num_steps, 16)).astype(np.float32)

    wheel_contact = np.zeros((num_steps, 4, 3), dtype=np.float32)
    wheel_contact[:, :, 2] = 52.0  # ~21 kg * 9.81 / 4 per wheel

    imu = np.zeros((num_steps, 6), dtype=np.float32)
    imu[:, 2] = 9.81

    action_cmd = np.zeros((num_steps, 3), dtype=np.float32)
    action_cmd[:, 0] = 0.8

    # Exogenous pedestrian crossing in front of S10 (x=4.0m, y from -2.0m to +2.0m)
    dynamic_actors = np.zeros((num_steps, 1, 8), dtype=np.float32)
    dynamic_actors[:, 0, 0] = 1.0  # actor_id = 1
    dynamic_actors[:, 0, 1] = 4.0  # x
    dynamic_actors[:, 0, 2] = -2.0 + 0.6 * t  # y
    dynamic_actors[:, 0, 3] = 0.9  # z center

    depth_front = np.full((num_steps, 32, 48), 5.0, dtype=np.float16)

    if inject_fault == "capsize":
        # Rotate body roll by ~75 deg mid-episode (triggers tilt rule)
        half = np.deg2rad(75.0) / 2.0
        base_pose[num_steps // 2 :, 3] = float(np.cos(half))
        base_pose[num_steps // 2 :, 4] = float(np.sin(half))
    elif inject_fault == "penetration":
        # Base sinks below terrain plane z = 0 (triggers ground penetration rule)
        base_pose[num_steps // 3 :, 2] = -0.15
    elif inject_fault == "speed_spike":
        # Unrealistic teleportation spike (> 12 m/s)
        base_pose[num_steps // 2 :, 0] += 5.0
        base_vel[num_steps // 2, 0] = 18.0

    return {
        "timestamps": t,
        "robot/base_pose": base_pose,
        "robot/base_vel": base_vel,
        "robot/joint_pos": joint_pos,
        "robot/joint_vel": joint_vel,
        "robot/joint_torque": joint_torque,
        "robot/wheel_contact": wheel_contact,
        "robot/imu": imu,
        "robot/action_cmd": action_cmd,
        "sensors/depth_front": depth_front,
        "world/dynamic_actors": dynamic_actors,
    }


@register_op
class MockS10EpisodeOp(BaseOperator):
    """Generates a small batch of synthetic Lynx S10 episodes (clean + faulty)."""

    spec = OperatorSpec(
        name="native.mock_s10_episode",
        stage="sim",
        env_name="core_cpu",
        consumes=[],
        produces=[ArtifactKind.ROLLOUT_EPISODE],
        max_vram_gb=0.0,
        description="Pure-CPU synthetic Lynx S10 rollout generator for Week 1 smoke testing.",
    )

    def run(
        self,
        inputs: dict[ArtifactKind, ArtifactRecord],
        ctx: ExecutionContext,
    ) -> dict[ArtifactKind, ArtifactRecord]:
        scene_id = str(ctx.params.get("scene_id", "mock_campus_stairs"))
        num_clean = int(ctx.params.get("num_clean", 3))
        faults: list[str] = list(ctx.params.get("inject_faults", ["capsize", "penetration"]))
        num_steps = int(ctx.params.get("num_steps", 40))
        fps = float(ctx.params.get("fps", 20.0))

        out_dir = ctx.data_root.artifact_path(
            kind=ArtifactKind.ROLLOUT_EPISODE,
            name=scene_id,
            op_name=self.spec.name,
            short_hash=ctx.config_hash or "smoke001",
            subbucket="sim_raw",
        )
        out_dir.mkdir(parents=True, exist_ok=True)

        episode_ids: list[str] = []
        idx = 0
        for i in range(num_clean):
            ep_id = f"ep_{idx:05d}"
            meta = EpisodeMetaContract(
                episode_id=ep_id,
                scene_id=scene_id,
                num_steps=num_steps,
                fps=fps,
                extra={"synthetic_fault": None},
            )
            tel = _build_synthetic_s10_telemetry(num_steps, fps, inject_fault=None, seed=i)
            write_episode_dir(out_dir / ep_id, meta, tel)
            episode_ids.append(ep_id)
            idx += 1

        for fault in faults:
            ep_id = f"ep_{idx:05d}"
            meta = EpisodeMetaContract(
                episode_id=ep_id,
                scene_id=scene_id,
                num_steps=num_steps,
                fps=fps,
                extra={"synthetic_fault": fault},
            )
            tel = _build_synthetic_s10_telemetry(num_steps, fps, inject_fault=fault, seed=100 + idx)
            write_episode_dir(out_dir / ep_id, meta, tel)
            episode_ids.append(ep_id)
            idx += 1

        rec = ArtifactRecord(
            kind=ArtifactKind.ROLLOUT_EPISODE,
            artifact_id=out_dir.name,
            path=out_dir,
            meta=ArtifactMeta(
                artifact_id=out_dir.name,
                kind=ArtifactKind.ROLLOUT_EPISODE,
                producer_op=self.spec.name,
                config_hash=ctx.config_hash,
                git_commit=ctx.git_commit,
                summary={
                    "num_episodes": len(episode_ids),
                    "episode_ids": episode_ids,
                    "scene_id": scene_id,
                },
            ),
        )
        rec.write_meta()
        return {ArtifactKind.ROLLOUT_EPISODE: rec}
