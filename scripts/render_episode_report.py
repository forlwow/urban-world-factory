#!/usr/bin/env python3
"""Render PPT-ready weekly report visuals from any ``02_runs/<run_id>`` or episode artifact.

Produces directly under ``02_runs/<run_id>/report/``:
  - ``demos/<ep>_quad_cam.mp4``     : Synchronized 2x2 front/back/left/right camera mosaic video
  - ``charts/<ep>_telemetry.png``   : Base height, tilt angle, velocity tracking, torques, wheel contacts
  - ``charts/<ep>_multimodal.png``  : Mid-episode 4-cam + front depth + dual-LiDAR BEV dashboard

Requires optional visualization packages (``matplotlib``, ``imageio``, ``imageio-ffmpeg``)
available in ``envs/deeprobotics_s10`` or ``envs/deeprobotics_s10_mujoco``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from wf.core.storage import read_episode_meta, read_episode_qa, read_episode_telemetry
from wf.native.physics_rules import _quat_wxyz_to_tilt_deg


def _read_video_frames(video_path: Path) -> list[np.ndarray]:
    import imageio.v2 as imageio

    if not video_path.exists():
        return []
    reader = imageio.get_reader(str(video_path))
    try:
        return [np.asarray(frame, dtype=np.uint8) for frame in reader]
    finally:
        reader.close()


def render_quad_cam_mosaic(ep_dir: Path, out_mp4: Path, fps: float) -> bool:
    """Stitch ``videos/cam_{front,back,left,right}.mp4`` into a 2x2 synchronized mosaic MP4."""
    import imageio.v2 as imageio

    vdir = ep_dir / "videos"
    cams = ["front", "right", "back", "left"]
    streams = {c: _read_video_frames(vdir / f"cam_{c}.mp4") for c in cams}
    counts = [len(v) for v in streams.values()]
    if not counts or min(counts) == 0:
        return False

    n_frames = min(counts)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(
        str(out_mp4),
        fps=float(fps),
        codec="libx264",
        quality=7,
        macro_block_size=1,
    ) as writer:
        for i in range(n_frames):
            top = np.concatenate([streams["front"][i], streams["right"][i]], axis=1)
            bot = np.concatenate([streams["back"][i], streams["left"][i]], axis=1)
            mosaic = np.concatenate([top, bot], axis=0)
            writer.append_data(np.ascontiguousarray(mosaic, dtype=np.uint8))
    return True


def render_telemetry_chart(ep_dir: Path, out_png: Path) -> None:
    """Plot S10 kinematics, tilt vs threshold, joint torques, and 4-wheel contact forces."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    meta = read_episode_meta(ep_dir)
    tel = read_episode_telemetry(ep_dir)
    qa = read_episode_qa(ep_dir)

    t = tel["timestamps"]
    pose = tel["robot/base_pose"]
    vel = tel["robot/base_vel"]
    cmd = tel["robot/action_cmd"]
    tau = tel["robot/joint_torque"]
    wcon = tel["robot/wheel_contact"]
    tilt = _quat_wxyz_to_tilt_deg(pose[:, 3:7])

    fig, axes = plt.subplots(2, 2, figsize=(13, 8), dpi=140)
    status = "PASS" if (qa is None or qa.physics_passed) else "REJECT"
    fig.suptitle(
        f"Lynx S10 Telemetry — {meta.episode_id} ({meta.scene_id} | {meta.extra.get('command_profile', '-')}) [{status}]",
        fontsize=12,
        fontweight="bold",
    )

    # 1. Base Z height & XY displacement
    ax = axes[0, 0]
    xy_dist = np.linalg.norm(pose[:, :2] - pose[0, :2], axis=-1)
    ax.plot(t, pose[:, 2], color="#1f77b4", lw=2.0, label="Base Z (m)")
    ax.axhline(0.08, color="#d62728", ls="--", lw=1.0, label="Min Z guard (0.08m)")
    ax2 = ax.twinx()
    ax2.plot(t, xy_dist, color="#2ca02c", lw=1.5, ls="-.", label="XY Travel (m)")
    ax.set_title("Chassis Elevation & Travel")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Base Z (m)", color="#1f77b4")
    ax2.set_ylabel("XY Distance (m)", color="#2ca02c")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", fontsize=8)

    # 2. Body tilt & forward speed tracking
    ax = axes[0, 1]
    ax.plot(t, tilt, color="#ff7f0e", lw=2.0, label="Body Tilt (deg)")
    ax.axhline(45.0, color="#d62728", ls="--", lw=1.0, label="Capsize guard (45°)")
    ax2 = ax.twinx()
    ax2.plot(t, vel[:, 0], color="#1f77b4", lw=1.6, label="Actual vx (m/s)")
    ax2.plot(t, cmd[:, 0], color="#1f77b4", lw=1.2, ls=":", label="Cmd vx (m/s)")
    ax.set_title("Posture Stability & Velocity Tracking")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Tilt (deg)", color="#ff7f0e")
    ax2.set_ylabel("Forward vx (m/s)", color="#1f77b4")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", fontsize=8)
    ax2.legend(loc="upper right", fontsize=8)

    # 3. 16-Joint torque envelopes (12 legs vs 4 wheels)
    ax = axes[1, 0]
    leg_max = np.max(np.abs(tau[:, :12]), axis=1)
    leg_mean = np.mean(np.abs(tau[:, :12]), axis=1)
    wheel_max = np.max(np.abs(tau[:, 12:16]), axis=1)
    ax.plot(t, leg_max, color="#9467bd", lw=1.8, label="Leg Peak |tau| (Nm)")
    ax.plot(t, leg_mean, color="#9467bd", lw=1.1, ls="--", label="Leg Mean |tau| (Nm)")
    ax.plot(t, wheel_max, color="#17becf", lw=1.8, label="Wheel Peak |tau| (Nm)")
    ax.set_title("16-DoF Actuator Torque Envelope")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Torque (Nm)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # 4. 4-Wheel vertical contact force Fz
    ax = axes[1, 1]
    for i, label in enumerate(("FL wheel", "FR wheel", "HL wheel", "HR wheel")):
        ax.plot(t, wcon[:, i, 2], lw=1.4, label=label)
    ax.set_title("Four-Wheel Ground Contact Force (Fz)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Force Z (N)")
    ax.grid(True, alpha=0.3)
    ax.legend(ncol=2, fontsize=8)

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)


def render_multimodal_dashboard(ep_dir: Path, out_png: Path, frame_ratio: float = 0.55) -> None:
    """Plot mid-episode 4-view RGB + third-person + metric depth + dual-LiDAR BEV."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    meta = read_episode_meta(ep_dir)
    tel = read_episode_telemetry(ep_dir)
    t = tel["timestamps"]
    idx = min(max(int(len(t) * frame_ratio), 0), len(t) - 1)

    vdir = ep_dir / "videos"
    imgs: dict[str, np.ndarray | None] = {}
    for key in ("front", "right", "back", "left", "third_person"):
        fname = f"cam_{key}.mp4" if key != "third_person" else "third_person.mp4"
        frames = _read_video_frames(vdir / fname)
        imgs[key] = frames[min(idx, len(frames) - 1)] if frames else None

    fig, axes = plt.subplots(2, 4, figsize=(16, 7.6), dpi=140)
    fig.suptitle(
        f"Lynx S10 Multimodal Snapshot — {meta.episode_id} @ t={t[idx]:.2f}s "
        f"(z={tel['robot/base_pose'][idx, 2]:.2f}m, backend={meta.extra.get('sim_backend', '?')})",
        fontsize=12,
        fontweight="bold",
    )

    cam_panels = [
        (0, 0, "front", "Cam Front (Pinhole)"),
        (0, 1, "right", "Cam Right (Pinhole)"),
        (0, 2, "back", "Cam Back (Pinhole)"),
        (0, 3, "left", "Cam Left (Pinhole)"),
        (1, 0, "third_person", "Third-Person Tracking"),
    ]
    for r, c, key, title in cam_panels:
        ax = axes[r, c]
        if imgs[key] is not None:
            ax.imshow(imgs[key])
        else:
            ax.text(0.5, 0.5, "N/A", ha="center", va="center", fontsize=12)
        ax.set_title(title, fontsize=10)
        ax.axis("off")

    # Front metric depth
    ax_d = axes[1, 1]
    if "sensors/depth_front" in tel:
        d_img = tel["sensors/depth_front"][idx].astype(np.float32)
        im = ax_d.imshow(np.clip(d_img, 0.0, 12.0), cmap="turbo")
        fig.colorbar(im, ax=ax_d, fraction=0.046, pad=0.04, label="m")
    else:
        ax_d.text(0.5, 0.5, "No depth", ha="center", va="center")
    ax_d.set_title("Front Metric Depth (0–12m)", fontsize=10)
    ax_d.axis("off")

    # Dual LiDAR BEV in base_link coordinates
    ax_l = axes[1, 2]
    if "sensors/lidar_front" in tel and "sensors/lidar_back" in tel:
        lf = tel["sensors/lidar_front"][idx]
        lb = tel["sensors/lidar_back"][idx]
        mf = lf[:, 3] > 0
        mb = lb[:, 3] > 0
        if np.any(mf):
            # Front LiDAR is at (+0.22341, 0, 0), yaw=0
            ax_l.scatter(lf[mf, 0] + 0.223, lf[mf, 1], c=lf[mf, 2], s=2.5, cmap="viridis", label="Front LiDAR")
        if np.any(mb):
            # Back LiDAR is at (-0.22341, 0, 0), yaw=pi -> rotate XY by -1
            ax_l.scatter(-lb[mb, 0] - 0.223, -lb[mb, 1], c=lb[mb, 2], s=2.5, cmap="plasma", label="Back LiDAR")
        ax_l.plot(0, 0, "r^", markersize=7, label="S10 base")
        ax_l.set_xlim(-10, 10)
        ax_l.set_ylim(-10, 10)
        ax_l.set_aspect("equal")
        ax_l.grid(True, alpha=0.3)
        ax_l.set_xlabel("X forward (m)")
        ax_l.set_ylabel("Y left (m)")
        ax_l.legend(fontsize=7, loc="upper right")
    else:
        ax_l.text(0.5, 0.5, "No LiDAR", ha="center", va="center")
    ax_l.set_title("Dual Multi-Line LiDAR BEV", fontsize=10)

    # Top-down XY trajectory with Z elevation color
    ax_t = axes[1, 3]
    pose = tel["robot/base_pose"]
    sc = ax_t.scatter(pose[:, 0], pose[:, 1], c=pose[:, 2], cmap="coolwarm", s=12)
    ax_t.plot(pose[idx, 0], pose[idx, 1], "ko", markersize=7, label="Snapshot pos")
    fig.colorbar(sc, ax=ax_t, fraction=0.046, pad=0.04, label="Z (m)")
    ax_t.set_title("XY Trajectory (Color = Z Height)", fontsize=10)
    ax_t.set_xlabel("X (m)")
    ax_t.set_ylabel("Y (m)")
    ax_t.axis("equal")
    ax_t.grid(True, alpha=0.3)
    ax_t.legend(fontsize=7)

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)


def render_run_report(run_dir: Path, max_episodes: int = 3) -> list[Path]:
    """Generate weekly report charts and 2x2 quad-cam demos for a ``02_runs/<run_id>`` folder."""
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    ep_artifact_dir: Path | None = None
    for step_info in manifest.get("steps", {}).values():
        outputs = step_info.get("outputs", {})
        if "rollout_episode" in outputs:
            ep_artifact_dir = Path(outputs["rollout_episode"])
    if ep_artifact_dir is None or not ep_artifact_dir.exists():
        raise FileNotFoundError(f"No rollout_episode artifact found in {run_dir / 'manifest.json'}")

    ep_dirs = sorted(
        p for p in ep_artifact_dir.iterdir() if p.is_dir() and (p / "telemetry.h5").exists()
    )[:max_episodes]

    generated: list[Path] = []
    report_dir = run_dir / "report"
    for ep_dir in ep_dirs:
        meta = read_episode_meta(ep_dir)
        tel_png = report_dir / "charts" / f"{meta.episode_id}_telemetry.png"
        render_telemetry_chart(ep_dir, tel_png)
        generated.append(tel_png)

        mm_png = report_dir / "charts" / f"{meta.episode_id}_multimodal.png"
        render_multimodal_dashboard(ep_dir, mm_png)
        generated.append(mm_png)

        mosaic_mp4 = report_dir / "demos" / f"{meta.episode_id}_quad_cam.mp4"
        if render_quad_cam_mosaic(ep_dir, mosaic_mp4, fps=meta.fps):
            generated.append(mosaic_mp4)

    return generated


def main() -> None:
    parser = argparse.ArgumentParser(description="Render weekly report charts & quad-cam demos.")
    parser.add_argument("run_dir", type=Path, help="Path to $WM_DATA_ROOT/02_runs/<run_id>")
    parser.add_argument("--max-episodes", type=int, default=3)
    args = parser.parse_args()

    outputs = render_run_report(args.run_dir, max_episodes=args.max_episodes)
    print(f"Generated {len(outputs)} weekly report assets under {args.run_dir / 'report'}:")
    for p in outputs:
        print(f"  - {p}")


if __name__ == "__main__":
    main()
