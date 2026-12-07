"""L4a Physical & Geometric Hard-Rule Verifier for Lynx S10 Episodes.

Checks deterministic kinematic & physical invariants on CPU without mutating
``telemetry.h5`` (results are written to sidecar ``qa.json`` + weekly report).
"""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np

from wf.core.artifacts import (
    ArtifactKind,
    ArtifactMeta,
    ArtifactRecord,
    EpisodeQAReport,
)
from wf.core.registry import BaseOperator, ExecutionContext, OperatorSpec, register_op
from wf.core.storage import (
    read_episode_meta,
    read_episode_telemetry,
    write_episode_qa,
    write_json,
)


def _quat_wxyz_to_tilt_deg(quats: np.ndarray) -> np.ndarray:
    """Compute body tilt angle from upright +Z axis in degrees for ``[T, 4]`` (w,x,y,z)."""
    w, x, y, z = quats[:, 0], quats[:, 1], quats[:, 2], quats[:, 3]
    norm = np.sqrt(w * w + x * x + y * y + z * z) + 1e-8
    w, x, y, z = w / norm, x / norm, y / norm, z / norm
    # z-component of rotated body +Z vector: R[2, 2] = 1 - 2*(x^2 + y^2)
    cos_tilt = np.clip(1.0 - 2.0 * (x * x + y * y), -1.0, 1.0)
    return np.rad2deg(np.arccos(cos_tilt))


def verify_episode_physics(
    episode_id: str,
    telemetry: dict[str, np.ndarray],
    max_tilt_deg: float = 45.0,
    min_base_z_m: float = 0.08,
    max_speed_mps: float = 8.5,
    *,
    motion_completed: bool | None = None,
    contact_classes: list[str] | None = None,
) -> EpisodeQAReport:
    """Run deterministic L4a physics hard rules on a single S10 episode."""
    violations: list[dict[str, Any]] = []

    # 1. NaN / Inf check across all numeric channels
    for key, arr in telemetry.items():
        if np.issubdtype(arr.dtype, np.floating) and not np.all(np.isfinite(arr)):
            violations.append({"rule": "finite_values", "channel": key, "detail": "NaN/Inf detected"})

    # 2. Timestamp monotonicity
    ts = telemetry["timestamps"]
    dt = np.diff(ts)
    if len(dt) > 0 and float(np.min(dt)) <= 0.0:
        violations.append(
            {"rule": "monotonic_timestamps", "min_dt": float(np.min(dt))}
        )

    # 3. Body capsize / excessive roll-pitch tilt
    base_pose = telemetry["robot/base_pose"]
    tilts = _quat_wxyz_to_tilt_deg(base_pose[:, 3:7])
    max_tilt = float(np.max(tilts))
    if max_tilt > max_tilt_deg:
        bad_frames = np.where(tilts > max_tilt_deg)[0]
        violations.append(
            {
                "rule": "capsize_tilt",
                "max_tilt_deg": round(max_tilt, 2),
                "threshold_deg": max_tilt_deg,
                "first_bad_frame": int(bad_frames[0]),
                "num_bad_frames": int(len(bad_frames)),
            }
        )

    # 4. Ground penetration (base height drops below physical chassis clearance)
    min_z = float(np.min(base_pose[:, 2]))
    if min_z < min_base_z_m:
        bad_frames = np.where(base_pose[:, 2] < min_base_z_m)[0]
        violations.append(
            {
                "rule": "ground_penetration",
                "min_base_z_m": round(min_z, 4),
                "threshold_m": min_base_z_m,
                "first_bad_frame": int(bad_frames[0]),
                "num_bad_frames": int(len(bad_frames)),
            }
        )

    # 5. Kinematic teleportation / speed envelope (Lynx S10 official max ~8 m/s)
    if len(dt) > 0 and float(np.min(dt)) > 0.0:
        step_disp = np.linalg.norm(np.diff(base_pose[:, :3], axis=0), axis=-1)
        implied_speed = step_disp / np.maximum(dt, 1e-6)
        max_implied_speed = float(np.max(implied_speed))
    else:
        max_implied_speed = 0.0

    if max_implied_speed > max_speed_mps:
        violations.append(
            {
                "rule": "kinematic_speed_spike",
                "max_speed_mps": round(max_implied_speed, 2),
                "threshold_mps": max_speed_mps,
            }
        )

    diagnostics: dict[str, float] = {}
    if motion_completed is not None:
        diagnostics["motion_completed"] = float(motion_completed)
        if not motion_completed:
            violations.append({"rule": "command_profile_incomplete"})
    if "robot/contact_counts" in telemetry and contact_classes is not None:
        for name, counts in zip(contact_classes, telemetry["robot/contact_counts"].T, strict=True):
            diagnostics[f"{name}_contact_frames"] = float(np.count_nonzero(counts))
    if "robot/base_ground_clearance_valid" in telemetry:
        valid = telemetry["robot/base_ground_clearance_valid"].astype(bool)
        clearances = telemetry["robot/base_ground_clearance_m"][valid]
        diagnostics["base_ground_clearance_coverage"] = float(valid.mean())
        if clearances.size:
            local_min = float(clearances.min())
            diagnostics["min_base_ground_clearance_m"] = round(local_min, 4)
            if local_min < min_base_z_m:
                violations.append({
                    "rule": "base_ground_clearance",
                    "min_clearance_m": round(local_min, 4),
                    "threshold_m": min_base_z_m,
                })

    passed = len(violations) == 0
    # Simple conservative initial weight before WIMLE calibration
    weight = 1.0 if passed else 0.0
    if passed and not math.isfinite(max_tilt):
        weight = 0.0

    return EpisodeQAReport(
        episode_id=episode_id,
        physics_passed=passed,
        physics_violations=violations,
        physics_metrics={
            "max_tilt_deg": round(max_tilt, 3),
            "min_base_z_m": round(min_z, 4),
            "max_implied_speed_mps": round(max_implied_speed, 3),
            **diagnostics,
        },
        wimle_weight=weight,
        overall_passed=passed,
    )


def _render_weekly_summary_md(
    run_id: str,
    scene_id: str,
    total: int,
    passed: int,
    rejected: int,
    reports: list[EpisodeQAReport],
) -> str:
    pass_rate = (100.0 * passed / total) if total else 0.0
    lines = [
        f"# 自动质检周报摘要 — `{run_id}`",
        "",
        f"- **场景 ID**：`{scene_id}`",
        f"- **候选轨迹总数**：{total}",
        f"- **物理硬规则通过**：{passed}（通过率 **{pass_rate:.1f}%**）",
        f"- **自动拦截废片**：{rejected}",
        "",
        "## 逐条轨迹核验明细",
        "",
        "| Episode ID | 物理核验 | 最大倾角 (°) | 最低机高 (m) | 最大速度 (m/s) | 拦截原因 |",
        "| :--- | :---: | :---: | :---: | :---: | :--- |",
    ]
    for r in reports:
        status = "PASS" if r.physics_passed else "REJECT"
        reasons = ", ".join(v["rule"] for v in r.physics_violations) or "-"
        m = r.physics_metrics
        lines.append(
            f"| `{r.episode_id}` | **{status}** | {m.get('max_tilt_deg', 0):.2f} | "
            f"{m.get('min_base_z_m', 0):.3f} | {m.get('max_implied_speed_mps', 0):.2f} | {reasons} |"
        )
    lines.append("")
    return "\n".join(lines)


@register_op
class PhysicsRulesVerifyOp(BaseOperator):
    """L4a deterministic physics rule verifier: RolloutEpisode -> VerifiedDataset."""

    spec = OperatorSpec(
        name="native.verify.physics_rules",
        stage="verify",
        env_name="core_cpu",
        consumes=[ArtifactKind.ROLLOUT_EPISODE],
        produces=[ArtifactKind.VERIFIED_DATASET],
        max_vram_gb=0.0,
        description="L4a deterministic physics hard-rule verification & weekly QA report generator.",
    )

    def run(
        self,
        inputs: dict[ArtifactKind, ArtifactRecord],
        ctx: ExecutionContext,
    ) -> dict[ArtifactKind, ArtifactRecord]:
        src = inputs[ArtifactKind.ROLLOUT_EPISODE]
        max_tilt_deg = float(ctx.params.get("max_tilt_deg", 45.0))
        min_base_z_m = float(ctx.params.get("min_base_z_m", 0.08))
        max_speed_mps = float(ctx.params.get("max_speed_mps", 8.5))

        ep_dirs = sorted(
            p for p in src.path.iterdir() if p.is_dir() and (p / "telemetry.h5").exists()
        )
        reports: list[EpisodeQAReport] = []
        index_rows: list[dict[str, Any]] = []

        for ep_dir in ep_dirs:
            meta = read_episode_meta(ep_dir)
            telemetry = read_episode_telemetry(ep_dir)
            qa = verify_episode_physics(
                episode_id=meta.episode_id,
                telemetry=telemetry,
                max_tilt_deg=max_tilt_deg,
                min_base_z_m=min_base_z_m,
                max_speed_mps=max_speed_mps,
                motion_completed=meta.extra.get("spin_completed"),
                contact_classes=meta.extra.get("contact_classes"),
            )
            write_episode_qa(ep_dir, qa)
            reports.append(qa)
            index_rows.append(
                {
                    "episode_id": meta.episode_id,
                    "episode_dir": str(ep_dir),
                    "is_counterfactual": meta.is_counterfactual,
                    "parent_episode_id": meta.parent_episode_id,
                    "overall_passed": qa.overall_passed,
                    "wimle_weight": qa.wimle_weight,
                    "violations": [v["rule"] for v in qa.physics_violations],
                }
            )

        passed_count = sum(1 for r in reports if r.overall_passed)
        rejected_count = len(reports) - passed_count
        scene_id = str(src.meta.summary.get("scene_id", "unknown"))

        out_dir = ctx.data_root.artifact_path(
            kind=ArtifactKind.VERIFIED_DATASET,
            name=scene_id,
            op_name=self.spec.name,
            short_hash=ctx.config_hash or "ver001",
        )
        out_dir.mkdir(parents=True, exist_ok=True)
        write_json(
            out_dir / "dataset_index.json",
            {
                "scene_id": scene_id,
                "source_artifact": src.artifact_id,
                "total_episodes": len(reports),
                "passed_episodes": passed_count,
                "rejected_episodes": rejected_count,
                "pass_rate": round(passed_count / len(reports), 4) if reports else 0.0,
                "episodes": index_rows,
            },
        )

        # Also write human-readable weekly report directly under 02_runs/<run>/report/
        summary_md = _render_weekly_summary_md(
            run_id=ctx.run_id,
            scene_id=scene_id,
            total=len(reports),
            passed=passed_count,
            rejected=rejected_count,
            reports=reports,
        )
        report_md_path = ctx.run_dir / "report" / "summary.md"
        report_md_path.write_text(summary_md, encoding="utf-8")
        (ctx.run_dir / "report" / "metrics.json").write_text(
            json.dumps(
                {
                    "run_id": ctx.run_id,
                    "scene_id": scene_id,
                    "total_episodes": len(reports),
                    "passed_episodes": passed_count,
                    "rejected_episodes": rejected_count,
                    "pass_rate": round(passed_count / len(reports), 4) if reports else 0.0,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        rec = ArtifactRecord(
            kind=ArtifactKind.VERIFIED_DATASET,
            artifact_id=out_dir.name,
            path=out_dir,
            meta=ArtifactMeta(
                artifact_id=out_dir.name,
                kind=ArtifactKind.VERIFIED_DATASET,
                producer_op=self.spec.name,
                parent_artifacts=[src.artifact_id],
                config_hash=ctx.config_hash,
                git_commit=ctx.git_commit,
                summary={
                    "scene_id": scene_id,
                    "total_episodes": len(reports),
                    "passed_episodes": passed_count,
                    "rejected_episodes": rejected_count,
                    "pass_rate": round(passed_count / len(reports), 4) if reports else 0.0,
                    "report_md": str(report_md_path),
                },
            ),
        )
        rec.write_meta()
        return {ArtifactKind.VERIFIED_DATASET: rec}
