#!/usr/bin/env python3
"""Offline multi-scenario MuJoCo physics stability benchmark for DEEP Robotics Lynx S10.

Exercises the exact worker helpers & ``wf.native.terrain_hfield`` pipeline across:
  1. ``flat_cruise``          — flat ground forward cruise
  2. ``noisy_hfield_raw``     — unfiltered min-Z point-cloud heightfield (baseline)
  3. ``noisy_hfield_smoothed``— edge-preserving smoothed heightfield + 8 cm curb check
  4. ``stairs_8cm``           — 4 x 8 cm procedural staircase
  5. ``stairs_10cm``          — 4 x 10 cm procedural staircase
  6. ``spin_ccw`` / ``spin_cw`` — in-place rotation stability
  7. ``arc_turn``             — small-radius forward arc turn

Usage:
    python scripts/bench_s10_physics.py \\
        --xml third_party/repos/deep_robotics_model/S10/mjcf/S10.xml \\
        --policy third_party/repos/sdk_deploy/src/S10_sdk_deploy/policy/policy.onnx
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from wf.integrations.deeprobotics_s10.ext.s10_campus_cfg import (  # noqa: E402
    MUJOCO_SIM_DT_SEC,
    POLICY_DT_SEC,
    POLICY_TO_ROBOT_IDX,
    ROBOT_TO_POLICY_IDX,
    S10_ACTION_SCALE_POLICY,
    S10_DEFAULT_GROUND_FRICTION,
    S10_DEFAULT_JOINT_POS_POLICY,
    S10_DEFAULT_STAIR_FRICTION,
    S10_PD_KD_POLICY,
    S10_PD_KP_POLICY,
    S10_WHEEL_ARMATURE,
    CommandSlewLimiter,
    ThirdPersonCameraSmoother,
    build_s10_policy_obs,
    compute_heading_hold_wz,
    load_s10_sensor_config,
)
from wf.integrations.deeprobotics_s10.worker import (  # noqa: E402
    _load_mujoco_s10_model,
    _quat_wxyz_to_rotmat_and_yaw,
)
from wf.native.terrain_hfield import (  # noqa: E402
    build_hfield_and_boxes_from_cloud,
    rasterize_ground_heightfield,
)


def make_synthetic_cobblestone_curb_cloud(seed: int = 42) -> np.ndarray:
    """Create a synthetic metric LiDAR cloud: noisy cobblestone courtyard + 8 cm curb at y >= 1.2 m."""
    rng = np.random.default_rng(seed)
    xs = np.linspace(-2.0, 6.0, 320)
    ys = np.linspace(-2.5, 2.5, 200)
    gx, gy = np.meshgrid(xs, ys)
    x = gx.ravel()
    y = gy.ravel()
    # Base courtyard elevation with 8 cm vertical curb along y >= 1.2 m
    z = np.where(y >= 1.2, 0.08, 0.0)
    # 8 mm cobblestone + TLS roughness
    z = z + rng.normal(0.0, 0.008, size=z.shape)
    # 1.5% negative multipath noise pits (-18 mm to -30 mm)
    pit_mask = rng.random(size=z.shape) < 0.015
    z[pit_mask] -= rng.uniform(0.018, 0.030, size=int(np.sum(pit_mask)))
    # Add two vertical roadside pillar obstacles outside the driving corridor
    pillars = []
    for px, py in ((3.5, -1.8), (3.5, 1.8)):
        px_pts = rng.uniform(px - 0.15, px + 0.15, size=200)
        py_pts = rng.uniform(py - 0.15, py + 0.15, size=200)
        pz_pts = rng.uniform(0.35, 1.20, size=200)
        pillars.append(np.stack([px_pts, py_pts, pz_pts], axis=-1))
    ground = np.stack([x, y, z], axis=-1)
    return np.concatenate([ground, *pillars], axis=0).astype(np.float64)


def _quat_tilt_and_pitch_deg(q: np.ndarray) -> tuple[float, float]:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    norm = math.sqrt(w * w + x * x + y * y + z * z) + 1e-12
    w, x, y, z = w / norm, x / norm, y / norm, z / norm
    cos_tilt = max(-1.0, min(1.0, 1.0 - 2.0 * (x * x + y * y)))
    tilt_deg = math.degrees(math.acos(cos_tilt))
    sinp = max(-1.0, min(1.0, 2.0 * (w * y - z * x)))
    pitch_deg = math.degrees(math.asin(sinp))
    return tilt_deg, pitch_deg


def run_scenario(
    *,
    name: str,
    scene_graph: dict[str, Any],
    scene_dir: Path | None,
    robot_cfg: dict[str, Any],
    sess: Any,
    in_name: str,
    out_name: str,
    cmd_fn: Any,
    duration_s: float,
    dt_sec: float,
    wheel_armature: float,
    terrain_friction: float | None,
    heading_hold_kp: float = 0.0,
    settle_s: float = 0.4,
    observer: Any = None,
) -> dict[str, Any]:
    """Execute one deterministic MuJoCo rollout scenario and compute stability diagnostics."""
    import mujoco

    model, _preset, spawn_xyz, spawn_yaw, resolved_mu = _load_mujoco_s10_model(
        scene_graph,
        robot_cfg,
        render_wh=(320, 240),
        scene_dir=scene_dir,
        terrain_friction=terrain_friction,
    )
    mj_dec = max(1, int(round(POLICY_DT_SEC / dt_sec)))
    model.opt.timestep = float(dt_sec)
    for w_jname in ("fl_wheel_joint", "fr_wheel_joint", "hl_wheel_joint", "hr_wheel_joint"):
        jid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, w_jname))
        if jid >= 0:
            model.dof_armature[int(model.jnt_dofadr[jid])] = float(wheel_armature)

    data = mujoco.MjData(model)
    base_body_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link"))
    tp_cam_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "third_person"))

    r2p = np.asarray(ROBOT_TO_POLICY_IDX, dtype=np.int64)
    p2r = np.asarray(POLICY_TO_ROBOT_IDX, dtype=np.int64)
    dof_default = S10_DEFAULT_JOINT_POS_POLICY[p2r]
    act_scale = S10_ACTION_SCALE_POLICY[p2r]
    kp = S10_PD_KP_POLICY[p2r]
    kd = S10_PD_KD_POLICY[p2r]
    ctrl_lo = model.actuator_ctrlrange[:, 0].astype(np.float32)
    ctrl_hi = model.actuator_ctrlrange[:, 1].astype(np.float32)
    wheel_idx = np.array([3, 7, 11, 15], dtype=np.int64)

    mujoco.mj_resetData(model, data)
    data.qpos[0:3] = list(spawn_xyz)
    data.qpos[3:7] = [math.cos(spawn_yaw / 2.0), 0.0, 0.0, math.sin(spawn_yaw / 2.0)]
    data.qpos[7:23] = dof_default
    mujoco.mj_forward(model, data)

    policy_hz = 1.0 / POLICY_DT_SEC
    settle_steps = int(round(settle_s * policy_hz))
    num_steps = int(round(duration_s * policy_hz))

    wheel_sat_substeps = 0
    wheel_sign_flips = 0
    total_substeps = 0
    max_wheel_vel = 0.0

    def _step(cmd_vec: np.ndarray, prev_act: np.ndarray, collect: bool, prev_wtau: np.ndarray | None):
        nonlocal wheel_sat_substeps, wheel_sign_flips, total_substeps, max_wheel_vel
        rot_w, _ = _quat_wxyz_to_rotmat_and_yaw(data.qpos[3:7])
        obs = build_s10_policy_obs(
            base_ang_vel_b=data.qvel[3:6].astype(np.float32),
            projected_gravity_b=rot_w.T @ np.array([0.0, 0.0, -1.0], dtype=np.float32),
            velocity_cmd=cmd_vec,
            joint_pos_policy=data.qpos[7:23].astype(np.float32)[r2p],
            joint_vel_policy=data.qvel[6:22].astype(np.float32)[r2p],
            last_action_policy=prev_act,
        )
        act_pol = sess.run([out_name], {in_name: obs[None, :]})[0][0].astype(np.float32)
        act_rob = act_pol[p2r] * act_scale + dof_default
        goal_pos = act_rob.copy()
        goal_vel = np.zeros(16, dtype=np.float32)
        for leg in range(4):
            goal_vel[leg * 4 + 3] = act_rob[leg * 4 + 3]
            goal_pos[leg * 4 + 3] = 0.0

        w_prev = prev_wtau
        for _ in range(mj_dec):
            q_cur = data.qpos[7:23].astype(np.float32)
            dq_cur = data.qvel[6:22].astype(np.float32)
            tau_raw = kp * (goal_pos - q_cur) + kd * (goal_vel - dq_cur)
            tau = np.clip(tau_raw, ctrl_lo, ctrl_hi).astype(np.float32)
            data.ctrl[:] = tau
            if collect:
                total_substeps += 1
                w_raw = tau_raw[wheel_idx]
                if np.any((w_raw <= ctrl_lo[wheel_idx] + 1e-3) | (w_raw >= ctrl_hi[wheel_idx] - 1e-3)):
                    wheel_sat_substeps += 1
                w_cur = tau[wheel_idx]
                if w_prev is not None:
                    flips = (w_prev * w_cur < 0.0) & (np.abs(w_prev) > 1.0) & (np.abs(w_cur) > 1.0)
                    wheel_sign_flips += int(np.sum(flips))
                w_prev = w_cur.copy()
                max_wheel_vel = max(max_wheel_vel, float(np.max(np.abs(dq_cur[wheel_idx]))))
            mujoco.mj_step(model, data)
            if collect and observer is not None:
                observer(model, data, cmd_vec)
        return act_pol, w_prev

    last_act = np.zeros(16, dtype=np.float32)
    zero_cmd = np.zeros(3, dtype=np.float32)
    for _ in range(settle_steps):
        last_act, _ = _step(zero_cmd, last_act, False, None)
    data.time = 0.0

    slew = CommandSlewLimiter(max_lin_accel_mps2=2.5, max_ang_accel_radps2=2.5)
    cam_smoother = ThirdPersonCameraSmoother(offset_xyz=(-2.0, -1.5, 1.15), z_tau_s=0.25)
    cam_smoother.reset(target_z=float(data.subtree_com[base_body_id, 2]))

    x0 = float(data.qpos[0])
    _, yaw_prev = _quat_wxyz_to_rotmat_and_yaw(data.qpos[3:7])
    yaw_unwrapped = 0.0
    zs: list[float] = []
    cam_zs: list[float] = []
    tilts: list[float] = []
    pitches: list[float] = []
    w_prev: np.ndarray | None = None

    for step_idx in range(num_steps):
        t_sec = step_idx * POLICY_DT_SEC
        tgt_cmd = np.asarray(cmd_fn(t_sec), dtype=np.float32).copy()
        if heading_hold_kp > 0.0 and abs(float(tgt_cmd[2])) < 1e-4:
            _, yaw_now = _quat_wxyz_to_rotmat_and_yaw(data.qpos[3:7])
            tgt_cmd[2] = compute_heading_hold_wz(spawn_yaw, yaw_now, heading_hold_kp, deadband_deg=2.0)
        cmd = slew.step(tgt_cmd, POLICY_DT_SEC)
        last_act, w_prev = _step(cmd, last_act, True, w_prev)

        zs.append(float(data.qpos[2]))
        if tp_cam_id >= 0:
            model.cam_pos[tp_cam_id] = cam_smoother.update(data.subtree_com[base_body_id], POLICY_DT_SEC)
            mujoco.mj_camlight(model, data)
            cam_zs.append(float(data.cam_xpos[tp_cam_id, 2]))
        tilt_d, pitch_d = _quat_tilt_and_pitch_deg(data.qpos[3:7])
        tilts.append(tilt_d)
        pitches.append(pitch_d)
        _, yaw_cur = _quat_wxyz_to_rotmat_and_yaw(data.qpos[3:7])
        dyaw = math.atan2(math.sin(yaw_cur - yaw_prev), math.cos(yaw_cur - yaw_prev))
        yaw_unwrapped += dyaw
        yaw_prev = yaw_cur

    z_arr = np.asarray(zs, dtype=np.float64)
    cam_z_arr = np.asarray(cam_zs, dtype=np.float64)
    # Steady-state window (skip first 0.5 s ramp-up for flat/hfield cruise metrics)
    ss_start = min(len(z_arr) - 1, int(round(0.5 * policy_hz)))
    z_ss = z_arr[ss_start:]
    p_ss = np.asarray(pitches[ss_start:], dtype=np.float64)
    dz_ss = np.diff(z_ss) if len(z_ss) > 1 else np.zeros(1)

    return {
        "scenario": name,
        "dt_sec": dt_sec,
        "wheel_armature": wheel_armature,
        "friction": resolved_mu,
        "wheel_sat_substeps": wheel_sat_substeps,
        "wheel_sign_flips": wheel_sign_flips,
        "total_substeps": total_substeps,
        "max_wheel_vel_radps": round(max_wheel_vel, 3),
        "z_std_mm": round(float(np.std(z_ss) * 1000.0), 3),
        "cam_z_std_mm": round(float(np.std(cam_z_arr[ss_start:]) * 1000.0), 3) if len(cam_z_arr) else 0.0,
        "max_abs_dz_mm": round(float(np.max(np.abs(dz_ss)) * 1000.0), 3),
        "pitch_p2p_deg": round(float(np.ptp(p_ss)), 3),
        "max_tilt_deg": round(float(np.max(tilts)), 3),
        "max_z_m": round(float(np.max(z_arr)), 4),
        "x_end_m": round(float(data.qpos[0]), 3),
        "x_disp_m": round(float(data.qpos[0] - x0), 3),
        "yaw_disp_deg": round(math.degrees(yaw_unwrapped), 2),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Lynx S10 MuJoCo physics stability benchmark")
    parser.add_argument(
        "--xml",
        type=Path,
        default=Path(
            os.environ.get(
                "S10_MJCF_XML",
                str(REPO_ROOT / "third_party/repos/deep_robotics_model/S10/mjcf/S10.xml"),
            )
        ),
    )
    parser.add_argument(
        "--policy",
        type=Path,
        default=Path(
            os.environ.get(
                "S10_POLICY_ONNX",
                str(REPO_ROOT / "third_party/repos/sdk_deploy/src/S10_sdk_deploy/policy/policy.onnx"),
            )
        ),
    )
    parser.add_argument("--dt", type=float, default=MUJOCO_SIM_DT_SEC)
    parser.add_argument("--wheel-armature", type=float, default=S10_WHEEL_ARMATURE)
    parser.add_argument("--stair-friction", type=float, default=S10_DEFAULT_STAIR_FRICTION)
    parser.add_argument("--ground-friction", type=float, default=S10_DEFAULT_GROUND_FRICTION)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    if not args.xml.is_file():
        print(f"[ERROR] S10.xml not found at {args.xml}", file=sys.stderr)
        return 2
    if not args.policy.is_file():
        print(f"[ERROR] policy.onnx not found at {args.policy}", file=sys.stderr)
        return 2

    os.environ["S10_MJCF_XML"] = str(args.xml.resolve())

    import onnxruntime as ort

    sess = ort.InferenceSession(str(args.policy.resolve()), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name
    robot_cfg = load_s10_sensor_config(REPO_ROOT / "configs/robots/lynx_s10.yaml")

    results: list[dict[str, Any]] = []
    gates: list[tuple[str, bool, str]] = []

    # 1. Flat cruise
    r_flat = run_scenario(
        name="flat_cruise",
        scene_graph={"terrain_preset": "mujoco_flat", "extra": {}},
        scene_dir=None,
        robot_cfg=robot_cfg,
        sess=sess,
        in_name=in_name,
        out_name=out_name,
        cmd_fn=lambda _t: [1.0, 0.0, 0.0],
        duration_s=3.5,
        dt_sec=args.dt,
        wheel_armature=args.wheel_armature,
        terrain_friction=args.ground_friction,
        heading_hold_kp=1.5,
    )
    results.append(r_flat)
    ok_flat = (
        r_flat["wheel_sat_substeps"] == 0
        and r_flat["wheel_sign_flips"] == 0
        and r_flat["z_std_mm"] < 2.0
        and r_flat["max_abs_dz_mm"] < 3.0
        and r_flat["max_tilt_deg"] < 10.0
        and r_flat["x_disp_m"] > 2.5
    )
    gates.append(("flat_cruise", ok_flat, "sat=0, flips=0, z_std<2mm, |dz|<3mm, tilt<10deg, x>2.5m"))

    # 2 & 3. Synthetic noisy cobblestone + 8 cm curb heightfield: raw vs edge-preserving smoothed
    cloud = make_synthetic_cobblestone_curb_cloud(seed=42)
    with tempfile.TemporaryDirectory(prefix="s10_bench_hf_") as tmp:
        tmp_path = Path(tmp)
        raw_dir = tmp_path / "raw_scene"
        sm_dir = tmp_path / "smooth_scene"

        build_hfield_and_boxes_from_cloud(
            cloud,
            raw_dir,
            ground_percentile=0.0,
            median_size=1,
            smooth_passes=0,
        )
        build_hfield_and_boxes_from_cloud(
            cloud,
            sm_dir,
            ground_percentile=15.0,
            median_size=3,
            smooth_passes=1,
            edge_preserve_m=0.04,
        )
        # Verify 8 cm vertical curb edge preservation directly on rasterized elevation grid
        sm_grid, gmeta = rasterize_ground_heightfield(
            cloud,
            ground_percentile=15.0,
            median_size=3,
            smooth_passes=1,
            edge_preserve_m=0.04,
        )
        y_coords = np.linspace(gmeta["y_min"], gmeta["y_max"], gmeta["nrow"])
        low_side = float(np.median(sm_grid[(y_coords >= -0.8) & (y_coords <= 0.8), :]))
        high_side = float(np.median(sm_grid[(y_coords >= 1.4) & (y_coords <= 2.2), :]))
        curb_preserve_ratio = (high_side - low_side) / 0.08

        r_hf_raw = run_scenario(
            name="noisy_hfield_raw",
            scene_graph={"terrain_preset": "external_scene", "extra": {}},
            scene_dir=raw_dir,
            robot_cfg=robot_cfg,
            sess=sess,
            in_name=in_name,
            out_name=out_name,
            cmd_fn=lambda _t: [0.85, 0.0, 0.0],
            duration_s=3.5,
            dt_sec=args.dt,
            wheel_armature=args.wheel_armature,
            terrain_friction=args.ground_friction,
            heading_hold_kp=1.5,
        )
        results.append(r_hf_raw)

        r_hf_sm = run_scenario(
            name="noisy_hfield_smoothed",
            scene_graph={"terrain_preset": "external_scene", "extra": {}},
            scene_dir=sm_dir,
            robot_cfg=robot_cfg,
            sess=sess,
            in_name=in_name,
            out_name=out_name,
            cmd_fn=lambda _t: [0.85, 0.0, 0.0],
            duration_s=3.5,
            dt_sec=args.dt,
            wheel_armature=args.wheel_armature,
            terrain_friction=args.ground_friction,
            heading_hold_kp=1.5,
        )
        r_hf_sm["curb_preserve_ratio"] = round(curb_preserve_ratio, 4)
        results.append(r_hf_sm)
        ok_hf = (
            r_hf_sm["wheel_sat_substeps"] == 0
            and r_hf_sm["wheel_sign_flips"] == 0
            and r_hf_sm["z_std_mm"] < 3.5
            and r_hf_sm["pitch_p2p_deg"] < 3.0
            and r_hf_sm["z_std_mm"] < r_hf_raw["z_std_mm"]
            and r_hf_sm["cam_z_std_mm"] < r_hf_sm["z_std_mm"]
            and curb_preserve_ratio >= 0.95
        )
        gates.append(
            (
                "noisy_hfield_smoothed",
                ok_hf,
                f"sat=0, flips=0, z_std<3.5mm & <raw({r_hf_raw['z_std_mm']}mm), "
                f"cam_z<base_z, curb={curb_preserve_ratio:.3f}>=0.95",
            )
        )

    # 4 & 5. Stairs 8 cm and 10 cm
    for step_h, min_z in ((0.08, 0.70), (0.10, 0.78)):
        sc_name = f"stairs_{int(round(step_h * 100))}cm"
        r_st = run_scenario(
            name=sc_name,
            scene_graph={
                "terrain_preset": "mujoco_stairs",
                "extra": {"step_height_m": step_h, "num_steps": 4, "step_tread_m": 0.36},
            },
            scene_dir=None,
            robot_cfg=robot_cfg,
            sess=sess,
            in_name=in_name,
            out_name=out_name,
            cmd_fn=lambda _t: [1.2, 0.0, 0.0],
            duration_s=5.0,
            dt_sec=args.dt,
            wheel_armature=args.wheel_armature,
            terrain_friction=args.stair_friction,
            heading_hold_kp=1.5,
        )
        results.append(r_st)
        sat_ratio = r_st["wheel_sat_substeps"] / max(1, r_st["total_substeps"])
        ok_st = (
            r_st["wheel_sign_flips"] <= 10
            and sat_ratio < 0.05
            and r_st["max_z_m"] >= min_z
            and r_st["max_tilt_deg"] < 35.0
            and r_st["x_end_m"] >= 2.5
        )
        gates.append(
            (
                sc_name,
                ok_st,
                f"flips<=10, sat<5%, max_z>={min_z}m, tilt<35deg, x_end>=2.5m",
            )
        )

    # 6. In-place spin CCW & CW
    for label, wz in (("spin_ccw", 0.8), ("spin_cw", -0.8)):
        r_sp = run_scenario(
            name=label,
            scene_graph={"terrain_preset": "mujoco_flat", "extra": {}},
            scene_dir=None,
            robot_cfg=robot_cfg,
            sess=sess,
            in_name=in_name,
            out_name=out_name,
            cmd_fn=lambda _t, w=wz: [0.0, 0.0, w],
            duration_s=3.0,
            dt_sec=args.dt,
            wheel_armature=args.wheel_armature,
            terrain_friction=args.ground_friction,
        )
        results.append(r_sp)
        ok_sp = (
            r_sp["wheel_sat_substeps"] == 0
            and r_sp["wheel_sign_flips"] == 0
            and r_sp["max_wheel_vel_radps"] < 12.0
            and r_sp["max_tilt_deg"] < 15.0
            and abs(r_sp["yaw_disp_deg"]) >= 30.0
        )
        gates.append((label, ok_sp, "sat=0, flips=0, max_wvel<12, tilt<15deg, |dyaw|>=30deg"))

    # 7. Small-radius arc turn
    r_arc = run_scenario(
        name="arc_turn",
        scene_graph={"terrain_preset": "mujoco_flat", "extra": {}},
        scene_dir=None,
        robot_cfg=robot_cfg,
        sess=sess,
        in_name=in_name,
        out_name=out_name,
        cmd_fn=lambda _t: [0.25, 0.0, 0.8],
        duration_s=3.0,
        dt_sec=args.dt,
        wheel_armature=args.wheel_armature,
        terrain_friction=args.ground_friction,
    )
    results.append(r_arc)
    ok_arc = (
        r_arc["wheel_sat_substeps"] == 0
        and r_arc["wheel_sign_flips"] == 0
        and r_arc["max_wheel_vel_radps"] < 12.0
        and r_arc["max_tilt_deg"] < 15.0
        and abs(r_arc["yaw_disp_deg"]) >= 60.0
    )
    gates.append(("arc_turn", ok_arc, "sat=0, flips=0, max_wvel<12, tilt<15deg, |dyaw|>=60deg"))

    # Print summary table
    header = (
        f"{'Scenario':<22} {'Sat':>5} {'Flips':>6} {'MaxWVel':>8} "
        f"{'Zstd(mm)':>9} {'CamZ(mm)':>9} {'|dZ|(mm)':>9} {'PitchP2P':>9} "
        f"{'MaxTilt':>8} {'MaxZ(m)':>8} {'Xend(m)':>8} {'dYaw':>7}"
    )
    print(header)
    print("-" * len(header))
    for r in results:
        print(
            f"{r['scenario']:<22} {r['wheel_sat_substeps']:>5d} {r['wheel_sign_flips']:>6d} "
            f"{r['max_wheel_vel_radps']:>8.2f} {r['z_std_mm']:>9.2f} {r['cam_z_std_mm']:>9.2f} "
            f"{r['max_abs_dz_mm']:>9.2f} {r['pitch_p2p_deg']:>9.2f} {r['max_tilt_deg']:>8.2f} "
            f"{r['max_z_m']:>8.3f} {r['x_end_m']:>8.2f} {r['yaw_disp_deg']:>7.1f}"
        )

    print("\nStability Gates:")
    all_passed = True
    for gname, passed, desc in gates:
        tag = "PASS" if passed else "FAIL"
        print(f"  [{tag}] {gname:<22} ({desc})")
        if not passed:
            all_passed = False

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(
                {
                    "config": {
                        "dt_sec": args.dt,
                        "wheel_armature": args.wheel_armature,
                        "stair_friction": args.stair_friction,
                        "ground_friction": args.ground_friction,
                    },
                    "all_passed": all_passed,
                    "results": results,
                    "gates": [{"name": n, "passed": ok, "rule": d} for n, ok, d in gates],
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
