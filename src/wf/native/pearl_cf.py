"""Pearl 3-step Causal Counterfactual Trajectory & Occlusion Mask Operator.

Implements the geometric core of Counterfactual DWM (Abduction -> Action -> Prediction):
1. Abduction: preserve exogenous dynamic actor trajectories strictly invariant
   in the world frame W.
2. Action: apply a counterfactual ego SE(3) perturbation (e.g. evasive turn or
   emergency brake) to the Lynx S10 trajectory only.
3. Prediction prep: compute approximate disocclusion masks from lateral/yaw
   displacement so downstream ``nvidia_fixer`` only inpaints unobservable holes.
"""

from __future__ import annotations

import shutil

import numpy as np

from wf.core.artifacts import (
    ArtifactKind,
    ArtifactMeta,
    ArtifactRecord,
    EpisodeMetaContract,
)
from wf.core.registry import BaseOperator, ExecutionContext, OperatorSpec, register_op
from wf.core.storage import read_episode_meta, read_episode_telemetry, write_episode_dir


def apply_pearl_intervention(
    telemetry: dict[str, np.ndarray],
    intervention: str = "evasive_left_turn",
    lateral_shift_m: float = 0.65,
    start_fraction: float = 0.3,
) -> tuple[dict[str, np.ndarray], float]:
    """Perturb ego S10 trajectory while keeping exogenous actors strictly locked.

    Returns the counterfactual telemetry dict and mean estimated disocclusion ratio.
    """
    cf = {k: np.array(v, copy=True) for k, v in telemetry.items()}
    base_pose = cf["robot/base_pose"]
    base_vel = cf["robot/base_vel"]
    num_steps = base_pose.shape[0]
    start_idx = max(1, int(num_steps * start_fraction))
    ramp = np.linspace(0.0, 1.0, num_steps - start_idx, dtype=np.float32)

    if intervention == "evasive_left_turn":
        base_pose[start_idx:, 1] += lateral_shift_m * ramp
        base_vel[start_idx:, 1] += lateral_shift_m / max(1.0, float(num_steps - start_idx))
    elif intervention == "emergency_brake":
        freeze_xy = base_pose[start_idx, :2].copy()
        base_pose[start_idx:, :2] = freeze_xy
        base_vel[start_idx:, :2] = 0.0
    elif intervention == "evasive_right_turn":
        base_pose[start_idx:, 1] -= lateral_shift_m * ramp
        base_vel[start_idx:, 1] -= lateral_shift_m / max(1.0, float(num_steps - start_idx))
    else:
        raise ValueError(f"Unsupported intervention type: {intervention}")

    # Strictly preserve exogenous dynamic actors (Pearl Abduction invariant)
    assert np.array_equal(cf["world/dynamic_actors"], telemetry["world/dynamic_actors"])

    # Compute per-step disocclusion mask proxy for downstream Fixer inpainting
    disp = np.linalg.norm(base_pose[:, :2] - telemetry["robot/base_pose"][:, :2], axis=-1)
    hole_ratio = np.clip(disp / 2.5, 0.0, 0.65).astype(np.float32)

    if "sensors/depth_front" in cf:
        t_len, h, w = cf["sensors/depth_front"].shape
        mask = np.zeros((t_len, h, w), dtype=np.uint8)
        for t_i in range(t_len):
            cols = int(round(float(hole_ratio[t_i]) * w))
            if cols > 0:
                if intervention == "evasive_right_turn":
                    mask[t_i, :, w - cols :] = 255
                else:
                    mask[t_i, :, :cols] = 255
        cf["sensors/cf_occlusion_mask_front"] = mask

    return cf, float(np.mean(hole_ratio))


@register_op
class PearlCounterfactualOp(BaseOperator):
    """Endomorphic enhance operator: RolloutEpisode -> RolloutEpisode (factual + CF)."""

    spec = OperatorSpec(
        name="native.augment.pearl_cf",
        stage="enhance",
        env_name="core_cpu",
        consumes=[ArtifactKind.ROLLOUT_EPISODE],
        produces=[ArtifactKind.ROLLOUT_EPISODE],
        max_vram_gb=0.0,
        description="Pearl 3-step counterfactual ego intervention with locked exogenous actors.",
    )

    def run(
        self,
        inputs: dict[ArtifactKind, ArtifactRecord],
        ctx: ExecutionContext,
    ) -> dict[ArtifactKind, ArtifactRecord]:
        src = inputs[ArtifactKind.ROLLOUT_EPISODE]
        interventions: list[str] = list(ctx.params.get("interventions", ["evasive_left_turn"]))
        lateral_shift_m = float(ctx.params.get("lateral_shift_m", 0.65))
        keep_factual = bool(ctx.params.get("keep_factual", True))

        out_dir = ctx.data_root.artifact_path(
            kind=ArtifactKind.ROLLOUT_EPISODE,
            name=src.meta.summary.get("scene_id", "scene"),
            op_name=self.spec.name,
            short_hash=ctx.config_hash or "cf0001",
            subbucket="counterfactual",
        )
        out_dir.mkdir(parents=True, exist_ok=True)

        ep_dirs = sorted(
            p for p in src.path.iterdir() if p.is_dir() and (p / "meta.json").exists()
        )
        produced_ids: list[str] = []
        mean_holes: list[float] = []

        for ep_dir in ep_dirs:
            meta = read_episode_meta(ep_dir)
            telemetry = read_episode_telemetry(ep_dir)

            if keep_factual:
                dst_factual = out_dir / meta.episode_id
                if dst_factual.exists():
                    shutil.rmtree(dst_factual)
                shutil.copytree(ep_dir, dst_factual)
                produced_ids.append(meta.episode_id)

            for interv in interventions:
                cf_tel, hole_ratio = apply_pearl_intervention(
                    telemetry,
                    intervention=interv,
                    lateral_shift_m=lateral_shift_m,
                )
                cf_id = f"{meta.episode_id}__cf_{interv}"
                cf_meta = EpisodeMetaContract(
                    episode_id=cf_id,
                    scene_id=meta.scene_id,
                    robot_model=meta.robot_model,
                    agent_id=meta.agent_id,
                    num_steps=meta.num_steps,
                    fps=meta.fps,
                    is_counterfactual=True,
                    parent_episode_id=meta.episode_id,
                    intervention_type=interv,
                    cameras=meta.cameras,
                    lidars=meta.lidars,
                    extra={**meta.extra, "mean_disocclusion_ratio": round(hole_ratio, 4)},
                )
                write_episode_dir(out_dir / cf_id, cf_meta, cf_tel)
                produced_ids.append(cf_id)
                mean_holes.append(hole_ratio)

        rec = ArtifactRecord(
            kind=ArtifactKind.ROLLOUT_EPISODE,
            artifact_id=out_dir.name,
            path=out_dir,
            meta=ArtifactMeta(
                artifact_id=out_dir.name,
                kind=ArtifactKind.ROLLOUT_EPISODE,
                producer_op=self.spec.name,
                parent_artifacts=[src.artifact_id],
                config_hash=ctx.config_hash,
                git_commit=ctx.git_commit,
                summary={
                    "scene_id": src.meta.summary.get("scene_id", "unknown"),
                    "num_episodes": len(produced_ids),
                    "num_counterfactual": len(mean_holes),
                    "mean_disocclusion_ratio": round(float(np.mean(mean_holes)), 4)
                    if mean_holes
                    else 0.0,
                },
            ),
        )
        rec.write_meta()
        return {ArtifactKind.ROLLOUT_EPISODE: rec}
