"""Isolated worker for DEEP Robotics Lynx S10 (Isaac Lab 2.3.2 & MuJoCo backends).

Run only as a subprocess spawned by ``wf.integrations.deeprobotics_s10.op``.
Exits immediately after materializing the ``RolloutEpisode`` artifact so single-GPU
VRAM (RTX 4090 24GB) is 100% reclaimed between DAG steps.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np

from wf.core.artifacts import (
    ArtifactKind,
    ArtifactMeta,
    ArtifactRecord,
    EpisodeMetaContract,
)
from wf.core.storage import DataRootManager, write_episode_dir, write_json
from wf.integrations.deeprobotics_s10.closed_loop import (
    SPIN_PROFILE,
    SpinPhase,
    SpinReverseController,
)
from wf.integrations.deeprobotics_s10.contact_audit import CONTACT_CLASSES, ContactAudit
from wf.integrations.deeprobotics_s10.ext.s10_campus_cfg import (
    GAIT_MODE_CODES,
    POLICY_DT_SEC,
    POLICY_JOINT_ORDER,
    POLICY_TO_ROBOT_IDX,
    ROBOT_TO_POLICY_IDX,
    S10_ACTION_SCALE_POLICY,
    S10_DEFAULT_GROUND_FRICTION,
    S10_DEFAULT_JOINT_POS_POLICY,
    S10_DEFAULT_STAIR_FRICTION,
    S10_NOMINAL_SPAWN_Z_M,
    S10_PD_KD_POLICY,
    S10_PD_KP_POLICY,
    WHEEL_BODY_NAMES,
    CommandSlewLimiter,
    S10RolloutPlan,
    ThirdPersonCameraSmoother,
    build_s10_campus_env_cfg,
    build_s10_policy_obs,
    compute_heading_hold_wz,
    hfov_to_vfov_deg,
    load_s10_sensor_config,
    mount_rpy_to_mujoco_cam_quat_wxyz,
    resolve_gait_policy_path,
    rpy_to_rotmat,
    sample_command_at_time,
)

REPO_ROOT = Path(__file__).resolve().parents[4]


# =============================================================================
# Shared Utilities (Repo Paths, Policy Inference, Video Encoding, Math)
# =============================================================================

def _resolve_path(path_str: str | None, fallback_rel: str) -> Path:
    if path_str:
        p = Path(path_str).expanduser()
        if p.is_absolute() or p.exists():
            return p.resolve()
        candidate = (REPO_ROOT / p).resolve()
        if candidate.exists():
            return candidate
        return p.resolve()
    return (REPO_ROOT / fallback_rel).resolve()


def _resolve_gait_policy(
    plan: S10RolloutPlan,
    robot_cfg: dict[str, Any],
    data_root: DataRootManager,
) -> tuple[Path, str]:
    path, resolved_label = resolve_gait_policy_path(
        plan=plan,
        robot_cfg=robot_cfg,
        weights_dir=data_root.weights_dir,
        repo_root=REPO_ROOT,
    )
    if resolved_label == "basic_fallback":
        print(
            f"[WARN] gait_mode='stair' requested, but no dedicated stair checkpoint found; "
            f"falling back to basic policy ({path.name})."
        )
    return path, resolved_label


def _quat_wxyz_to_rotmat_and_yaw(q: np.ndarray) -> tuple[np.ndarray, float]:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    norm = math.sqrt(w * w + x * x + y * y + z * z) + 1e-12
    w, x, y, z = w / norm, x / norm, y / norm, z / norm
    rot = np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float32,
    )
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return rot, yaw


def _wrap_angle(rad: float) -> float:
    return math.atan2(math.sin(rad), math.cos(rad))


def _write_mp4(path: Path, frames: list[np.ndarray], fps: float) -> None:
    if not frames:
        return
    import imageio.v2 as imageio

    path.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(
        str(path),
        fps=float(fps),
        codec="libx264",
        quality=7,
        macro_block_size=1,
    ) as writer:
        for frame in frames:
            writer.append_data(np.ascontiguousarray(frame, dtype=np.uint8))


def _precompute_lidar_unit_rays(channels: int, horizontal_rays: int) -> np.ndarray:
    """Return ``[N, 3]`` local sensor-frame unit ray directions over ±90° H × ±15° V."""
    az = np.linspace(-math.pi / 2.0, math.pi / 2.0, horizontal_rays, endpoint=False)
    el = np.deg2rad(np.linspace(-15.0, 15.0, channels))
    az_g, el_g = np.meshgrid(az, el)
    dirs = np.stack(
        [
            np.cos(el_g) * np.cos(az_g),
            np.cos(el_g) * np.sin(az_g),
            np.sin(el_g),
        ],
        axis=-1,
    ).reshape(-1, 3)
    return dirs.astype(np.float64)


# =============================================================================
# Backend 1: MuJoCo + Official S10 MJCF + policy.onnx (CPU/EGL Ready)
# =============================================================================

def _inject_cameras_and_visual_globals(
    root: ET.Element,
    robot_cfg: dict[str, Any],
    render_wh: tuple[int, int],
) -> None:
    """Attach 4 onboard cameras + 1 worldbody tracking camera & offscreen framebuffer config."""
    width, height = render_wh
    visual = root.find("visual")
    if visual is None:
        visual = ET.SubElement(root, "visual")
    glob = visual.find("global")
    if glob is None:
        glob = ET.SubElement(visual, "global")
    glob.set("offwidth", str(width))
    glob.set("offheight", str(height))

    # Locate base_link body inside worldbody (handles both S10.xml and included files)
    wb = root.find("worldbody")
    if wb is None:
        return
    base_body = None
    for body in wb.iter("body"):
        if body.attrib.get("name") == "base_link":
            base_body = body
            break
    if base_body is None:
        return

    existing_base_cams = {c.attrib.get("name") for c in base_body.findall("camera")}
    existing_world_cams = {c.attrib.get("name") for c in wb.findall("camera")}
    cam_mounts = robot_cfg.get("cameras", {}).get("mounts", {})
    for cam_name in ("front", "back", "left", "right"):
        cname = f"cam_{cam_name}"
        if cam_name not in cam_mounts or cname in existing_base_cams:
            continue
        mount = cam_mounts[cam_name]
        xyz = mount["xyz"]
        quat = mount_rpy_to_mujoco_cam_quat_wxyz(mount["rpy"])
        fovy = hfov_to_vfov_deg(float(mount.get("target_hfov_deg", 100.0)), width, height)
        ET.SubElement(
            base_body,
            "camera",
            name=cname,
            pos=f"{xyz[0]:.5f} {xyz[1]:.5f} {xyz[2]:.5f}",
            quat=f"{quat[0]:.6f} {quat[1]:.6f} {quat[2]:.6f} {quat[3]:.6f}",
            fovy=f"{fovy:.3f}",
        )

    # Place third_person on worldbody (mode="fixed") so the rollout loop can track XY
    # while exponentially low-pass filtering Z without base_link roll/pitch coupling.
    if "third_person" not in existing_base_cams and "third_person" not in existing_world_cams:
        ET.SubElement(
            wb,
            "camera",
            name="third_person",
            mode="fixed",
            pos=f"-2.0 -1.5 {S10_NOMINAL_SPAWN_Z_M + 1.15:.4f}",
            xyaxes="0.600 -0.800 0.000 0.322 0.242 0.916",
            fovy="50.0",
        )


def _resolve_terrain_friction(preset: str, explicit_friction: float | None) -> float:
    if explicit_friction is not None:
        return float(explicit_friction)
    if preset == "mujoco_stairs":
        return S10_DEFAULT_STAIR_FRICTION
    return S10_DEFAULT_GROUND_FRICTION


def _inject_external_hfield_and_boxes(
    root: ET.Element,
    scene_dir: Path | None,
    extra: dict[str, Any],
    friction_str: str,
    *,
    force_priority: bool = False,
) -> tuple[tuple[float, float, float], float]:
    """Attach an external point-cloud ``hfield`` + obstacle ``box`` geoms from ``terrain_spec.json``."""
    if scene_dir is None:
        raise ValueError("terrain_preset='external_scene' requires a valid scene_dir.")
    spec_rel = extra.get("terrain_spec_relpath")
    if spec_rel:
        spec_path = (scene_dir / str(spec_rel)).resolve()
    else:
        cand_physics = (scene_dir / "physics/terrain_spec.json").resolve()
        cand_root = (scene_dir / "terrain_spec.json").resolve()
        spec_path = cand_physics if cand_physics.is_file() else cand_root
    if not spec_path.is_file():
        raise FileNotFoundError(
            f"External scene terrain_spec.json missing at {spec_path}. "
            "Build it with wf.native.terrain_hfield.build_hfield_and_boxes_from_cloud()."
        )
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    hfield_file = (spec_path.parent / str(spec["hfield_file"])).resolve()
    if not hfield_file.is_file():
        raise FileNotFoundError(f"External scene heightfield PNG missing at {hfield_file}")

    asset = root.find("asset")
    if asset is None:
        asset = ET.SubElement(root, "asset")
    mj_size = [float(v) for v in spec["mujoco_size"]]
    ET.SubElement(
        asset,
        "hfield",
        name="external_terrain_hf",
        file=str(hfield_file),
        size=f"{mj_size[0]:.5f} {mj_size[1]:.5f} {mj_size[2]:.5f} {mj_size[3]:.5f}",
    )

    wb = root.find("worldbody")
    if wb is None:
        raise ValueError("MJCF root missing <worldbody>")

    # Lower default flat plane below hfield so wheels contact only the real terrain
    z_min = float(spec["z_min_m"])
    for geom in list(wb.findall("geom")):
        if geom.attrib.get("name") == "floor" or geom.attrib.get("type") == "plane":
            geom.set("pos", f"0 0 {z_min - 2.0:.4f}")

    cx, cy = float(spec["center_xy"][0]), float(spec["center_xy"][1])
    hf_attrs: dict[str, str] = {
        "name": "external_terrain_ground",
        "type": "hfield",
        "hfield": "external_terrain_hf",
        "pos": f"{cx:.5f} {cy:.5f} {z_min:.5f}",
        "rgba": "0.54 0.52 0.48 1",
        "condim": "3",
        "friction": friction_str,
        "group": "0",
    }
    if force_priority:
        hf_attrs["priority"] = "1"
    ET.SubElement(wb, "geom", **hf_attrs)

    for idx_b, box in enumerate(spec.get("obstacle_boxes", [])):
        pos = box["pos"]
        size = box["size"]
        b_attrs: dict[str, str] = {
            "name": str(box.get("name", f"ext_obst_{idx_b:03d}")),
            "type": "box",
            "pos": f"{float(pos[0]):.4f} {float(pos[1]):.4f} {float(pos[2]):.4f}",
            "size": f"{float(size[0]):.4f} {float(size[1]):.4f} {float(size[2]):.4f}",
            "rgba": "0.62 0.58 0.54 1",
            "condim": "3",
            "friction": friction_str,
            "group": "0",
        }
        if force_priority:
            b_attrs["priority"] = "1"
        ET.SubElement(wb, "geom", **b_attrs)

    raw_spawn = spec.get("spawn_xyz", [0.0, 0.0, S10_NOMINAL_SPAWN_Z_M])
    spawn_xyz = (float(raw_spawn[0]), float(raw_spawn[1]), float(raw_spawn[2]))
    spawn_yaw = float(spec.get("spawn_yaw_rad", 0.0))
    return spawn_xyz, spawn_yaw


def _add_mujoco_procedural_terrain(
    wb: ET.Element,
    preset: str,
    extra: dict[str, Any],
    *,
    friction: float = S10_DEFAULT_GROUND_FRICTION,
    force_priority: bool = False,
) -> None:
    """Append procedural urban micro-terrain geoms (stairs, ramp, curb, landmarks) to worldbody."""
    overrides = extra.get("overrides", {})
    step_h = float(overrides.get("step_height_m", extra.get("step_height_m", 0.08)))
    num_steps = int(overrides.get("num_steps", extra.get("num_steps", 4)))
    tread = float(overrides.get("step_tread_m", extra.get("step_tread_m", 0.36)))
    slope_deg = float(overrides.get("ramp_slope_deg", extra.get("ramp_slope_deg", 10.0)))
    friction_str = f"{friction:.3f} 0.01 0.01"

    # Keep the floor plane consistent with the resolved terrain friction
    for geom in wb.findall("geom"):
        if geom.attrib.get("name") == "floor" or geom.attrib.get("type") == "plane":
            geom.set("friction", friction_str)
            if force_priority:
                geom.set("priority", "1")

    def _geom_attrs(base: dict[str, str]) -> dict[str, str]:
        if force_priority:
            base["priority"] = "1"
        return base

    # Add visual street-side reference pillars & curbs so all 4 cameras capture parallax
    landmarks = [
        ("landmark_fl", "2.5 2.4 0.75", "0.18 0.18 0.75", "0.85 0.35 0.25 1"),
        ("landmark_fr", "2.5 -2.4 0.75", "0.18 0.18 0.75", "0.25 0.65 0.85 1"),
        ("landmark_mid_l", "5.5 2.4 0.95", "0.22 0.22 0.95", "0.90 0.75 0.20 1"),
        ("landmark_mid_r", "5.5 -2.4 0.95", "0.22 0.22 0.95", "0.30 0.78 0.45 1"),
        ("landmark_back_l", "-2.2 2.2 0.60", "0.18 0.18 0.60", "0.70 0.40 0.80 1"),
        ("landmark_back_r", "-2.2 -2.2 0.60", "0.18 0.18 0.60", "0.40 0.75 0.75 1"),
    ]
    for name, pos, size, rgba in landmarks:
        ET.SubElement(
            wb, "geom", name=name, type="box", pos=pos, size=size, rgba=rgba,
            friction="1 0.01 0.01", group="0",
        )

    if preset == "mujoco_stairs":
        # Ascending campus staircase along +X
        x0 = 1.4
        for i in range(num_steps):
            h = (i + 1) * step_h
            cx = x0 + i * tread
            shade = 0.52 + 0.05 * (i % 2)
            ET.SubElement(
                wb,
                "geom",
                **_geom_attrs(
                    {
                        "name": f"campus_stair_{i:02d}",
                        "type": "box",
                        "pos": f"{cx:.4f} 0.0 {h / 2.0:.4f}",
                        "size": f"{tread / 2.0:.4f} 1.8 {h / 2.0:.4f}",
                        "rgba": f"{shade:.2f} {shade - 0.03:.2f} {shade - 0.06:.2f} 1",
                        "friction": friction_str,
                        "group": "0",
                    }
                ),
            )
        top_h = num_steps * step_h
        plat_x = x0 + num_steps * tread + 1.1
        ET.SubElement(
            wb,
            "geom",
            **_geom_attrs(
                {
                    "name": "campus_stair_platform",
                    "type": "box",
                    "pos": f"{plat_x:.4f} 0.0 {top_h / 2.0:.4f}",
                    "size": f"1.25 1.8 {top_h / 2.0:.4f}",
                    "rgba": "0.48 0.53 0.58 1",
                    "friction": friction_str,
                    "group": "0",
                }
            ),
        )
        # Parallel gentle ramp at y = -3.8m for multi-terrain exploration
        slope_rad = math.radians(slope_deg)
        ET.SubElement(
            wb,
            "geom",
            **_geom_attrs(
                {
                    "name": "campus_side_ramp",
                    "type": "box",
                    "pos": "3.0 -3.8 0.28",
                    "euler": f"0 {-slope_rad:.4f} 0",
                    "size": "1.8 1.2 0.05",
                    "rgba": "0.62 0.56 0.48 1",
                    "friction": friction_str,
                    "group": "0",
                }
            ),
        )
    elif preset == "mujoco_flat":
        ET.SubElement(
            wb,
            "geom",
            **_geom_attrs(
                {
                    "name": "plaza_curb_left",
                    "type": "box",
                    "pos": "2.2 1.8 0.04",
                    "size": "2.5 0.25 0.04",
                    "rgba": "0.58 0.55 0.50 1",
                    "friction": friction_str,
                    "group": "0",
                }
            ),
        )


def _resolve_s10_mjcf_xml(robot_cfg: dict[str, Any]) -> Path:
    """Resolve official ``S10.xml`` from repo third_party or ``S10_MJCF_XML`` env override."""
    env_override = os.environ.get("S10_MJCF_XML", "").strip()
    if env_override:
        cand = Path(env_override).expanduser().resolve()
        if cand.is_file():
            return cand
        raise FileNotFoundError(f"S10_MJCF_XML points to missing file: {cand}")

    mjcf_dir_rel = robot_cfg.get("official_assets", {}).get(
        "mjcf", "third_party/repos/deep_robotics_model/S10/mjcf/"
    )
    xml_path = (REPO_ROOT / mjcf_dir_rel / "S10.xml").resolve()
    if xml_path.is_file():
        return xml_path
    raise FileNotFoundError(
        f"Official S10.xml missing at {xml_path}. "
        "Run: python scripts/setup_third_party.py deep_robotics_model "
        "(or set S10_MJCF_XML=/path/to/S10.xml)."
    )


def _apply_friction_to_worldbody_geoms(
    wb: ET.Element,
    friction_str: str,
    *,
    force_priority: bool,
) -> int:
    """Apply friction to all static collidable geoms directly under ``<worldbody>``."""
    updated = 0
    for geom in wb.findall("geom"):
        # Skip visual-only geoms (contype=0 and conaffinity=0)
        if geom.attrib.get("contype") == "0" and geom.attrib.get("conaffinity") == "0":
            continue
        geom.set("friction", friction_str)
        if force_priority:
            geom.set("priority", "1")
        updated += 1
    return updated


def _load_mujoco_s10_model(
    scene_graph: dict[str, Any],
    robot_cfg: dict[str, Any],
    render_wh: tuple[int, int],
    *,
    scene_dir: Path | None = None,
    terrain_friction: float | None = None,
) -> tuple[Any, str, tuple[float, float, float], float, float]:
    """Build a MuJoCo ``MjModel`` for the selected terrain preset with cameras attached.

    Returns ``(model, preset, spawn_xyz, spawn_yaw, resolved_friction)``.
    """
    import mujoco

    preset = str(scene_graph.get("terrain_preset") or "mujoco_stairs")
    extra = scene_graph.get("extra", {})
    resolved_friction = _resolve_terrain_friction(preset, terrain_friction)
    force_priority = terrain_friction is not None

    if preset == "mujoco_track":
        track_rel = extra.get(
            "mjcf_relpath",
            "third_party/repos/sdk_deploy/src/S10_sdk_deploy/S10_description/s10_mjcf/mjcf/S10_track.xml",
        )
        track_xml = Path(track_rel).expanduser()
        if not track_xml.is_absolute():
            track_xml = (REPO_ROOT / track_rel).resolve()
        else:
            track_xml = track_xml.resolve()
        if not track_xml.exists():
            raise FileNotFoundError(
                f"Official S10_track.xml missing at {track_xml}. "
                "Run: python scripts/setup_third_party.py sdk_deploy"
            )
        # Parse S10.xml inside S10_description so we can attach cameras & include scene/track
        s10_xml = track_xml.parent / "S10.xml"
        tree = ET.parse(s10_xml)
        root = tree.getroot()
        for comp in root.findall("compiler"):
            if "meshdir" in comp.attrib:
                mesh_cand = (track_xml.parent.parent / "meshes").resolve()
                if not mesh_cand.is_dir():
                    mesh_cand = (track_xml.parent / "meshes").resolve()
                comp.attrib["meshdir"] = str(mesh_cand) + "/"
        _inject_cameras_and_visual_globals(root, robot_cfg, render_wh)

        # Merge scene.xml and track_overlay.xml assets + worldbody geoms cleanly
        for inc_name in ("scene.xml", "track_overlay.xml"):
            inc_path = track_xml.parent / inc_name
            if not inc_path.exists():
                continue
            inc_root = ET.parse(inc_path).getroot()
            dst_asset = root.find("asset")
            src_asset = inc_root.find("asset")
            if dst_asset is not None and src_asset is not None:
                for elem in src_asset:
                    if "file" in elem.attrib:
                        elem.attrib["file"] = str(
                            (inc_path.parent / elem.attrib["file"]).resolve()
                        )
                    dst_asset.append(elem)
            dst_wb = root.find("worldbody")
            src_wb = inc_root.find("worldbody")
            if dst_wb is not None and src_wb is not None:
                for elem in src_wb:
                    dst_wb.append(elem)

        dst_wb = root.find("worldbody")
        if terrain_friction is not None:
            if dst_wb is None:
                raise ValueError("mujoco_track XML missing <worldbody> for terrain_friction override")
            friction_str = f"{resolved_friction:.3f} 0.01 0.01"
            updated_count = _apply_friction_to_worldbody_geoms(
                dst_wb, friction_str, force_priority=True
            )
            if updated_count == 0:
                raise ValueError(
                    "terrain_friction override requested for mujoco_track, "
                    "but no static collidable worldbody geoms were found"
                )

        model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        static_gids = [
            gid
            for gid in range(model.ngeom)
            if int(model.geom_bodyid[gid]) == 0
            and (int(model.geom_contype[gid]) != 0 or int(model.geom_conaffinity[gid]) != 0)
        ]
        if terrain_friction is not None:
            if not static_gids or not all(
                math.isclose(float(model.geom_friction[gid, 0]), resolved_friction, abs_tol=1e-3)
                for gid in static_gids
            ):
                raise RuntimeError(
                    f"Failed to apply terrain_friction={resolved_friction} to mujoco_track model geoms"
                )
        elif static_gids:
            resolved_friction = float(model.geom_friction[static_gids[0], 0])

        return model, preset, (0.0, -2.5, S10_NOMINAL_SPAWN_Z_M), math.pi / 2.0, resolved_friction

    # Standard procedural or external_scene MuJoCo build using official S10.xml
    xml_path = _resolve_s10_mjcf_xml(robot_cfg)
    tree = ET.parse(xml_path)
    root = tree.getroot()
    mesh_dir = (xml_path.parent / "meshes").resolve()
    for comp in root.findall("compiler"):
        if "meshdir" in comp.attrib:
            comp.attrib["meshdir"] = str(mesh_dir) + "/"

    _inject_cameras_and_visual_globals(root, robot_cfg, render_wh)

    if preset == "external_scene":
        friction_str = f"{resolved_friction:.3f} 0.01 0.01"
        spawn_xyz, spawn_yaw = _inject_external_hfield_and_boxes(
            root,
            scene_dir=scene_dir,
            extra=extra,
            friction_str=friction_str,
            force_priority=force_priority,
        )
    else:
        wb = root.find("worldbody")
        if wb is not None:
            _add_mujoco_procedural_terrain(
                wb,
                preset,
                extra,
                friction=resolved_friction,
                force_priority=force_priority,
            )
        spawn_xyz = (0.0, 0.0, S10_NOMINAL_SPAWN_Z_M)
        spawn_yaw = 0.0

    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    return model, preset, spawn_xyz, spawn_yaw, resolved_friction


def _compute_mujoco_wheel_contacts(
    model: Any,
    data: Any,
    wheel_body_ids: dict[int, int],
) -> np.ndarray:
    """Aggregate 3D world-frame contact forces ``[4, 3]`` on S10's four wheel bodies."""
    import mujoco

    forces = np.zeros((4, 3), dtype=np.float32)
    wrench = np.zeros(6, dtype=np.float64)
    for idx in range(data.ncon):
        con = data.contact[idx]
        b1 = int(model.geom_bodyid[con.geom1])
        b2 = int(model.geom_bodyid[con.geom2])
        if b1 not in wheel_body_ids and b2 not in wheel_body_ids:
            continue
        mujoco.mj_contactForce(model, data, idx, wrench)
        # con.frame rows are [normal, tangent1, tangent2] in world coordinates
        frame = np.asarray(con.frame, dtype=np.float64).reshape(3, 3)
        f_world = frame.T @ wrench[:3]
        if b2 in wheel_body_ids:
            forces[wheel_body_ids[b2]] += f_world.astype(np.float32)
        if b1 in wheel_body_ids:
            forces[wheel_body_ids[b1]] -= f_world.astype(np.float32)
    return forces


def _sample_mujoco_lidar(
    model: Any,
    data: Any,
    base_pos_w: np.ndarray,
    base_rot_w: np.ndarray,
    sensor_xyz: list[float],
    sensor_rpy: list[float],
    local_dirs: np.ndarray,
    base_body_id: int,
    max_range: float,
) -> np.ndarray:
    """Raycast a multi-line LiDAR scan ``[N, 4]`` ``(x, y, z, intensity)`` in sensor frame."""
    import mujoco

    r_b_s = rpy_to_rotmat(sensor_rpy)
    origin_w = (base_pos_w.astype(np.float64) + base_rot_w.astype(np.float64) @ np.asarray(sensor_xyz, dtype=np.float64))
    r_w_s = base_rot_w.astype(np.float64) @ r_b_s
    dirs_w = (local_dirs @ r_w_s.T).astype(np.float64)

    nray = len(local_dirs)
    geomid = np.full(nray, -1, dtype=np.int32)
    dist = np.full(nray, -1.0, dtype=np.float64)
    # Only intersect static environment group 0 (skip robot collision group 1 & visual group 2)
    geomgroup = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)
    mujoco.mj_multiRay(
        model,
        data,
        origin_w,
        dirs_w.flatten(),
        geomgroup,
        True,
        base_body_id,
        geomid,
        dist,
        None,
        nray,
        float(max_range),
    )
    pts = np.zeros((nray, 4), dtype=np.float32)
    valid = (dist > 0.0) & (dist <= max_range)
    if np.any(valid):
        pts[valid, :3] = (local_dirs[valid] * dist[valid, None]).astype(np.float32)
        # Distance-attenuated synthetic intensity in (0, 1]
        pts[valid, 3] = np.clip(1.0 - dist[valid] / max_range, 0.05, 1.0).astype(np.float32)
    return pts


def _run_mujoco_rollout(req: dict[str, Any]) -> None:
    """Execute ``deeprobotics_s10.mujoco_rollout`` with official S10 MJCF + ``policy.onnx``."""
    if not os.environ.get("DISPLAY"):
        os.environ.setdefault("MUJOCO_GL", "egl")

    import mujoco
    import onnxruntime as ort

    data_root = DataRootManager(req["data_root"])
    params = req.get("params", {})
    plan = S10RolloutPlan.from_params(params)

    robot_yaml = _resolve_path(req.get("robot_config"), "configs/robots/lynx_s10.yaml")
    robot_cfg = load_s10_sensor_config(robot_yaml)

    scene_dir = Path(req["inputs"][ArtifactKind.SCENE_ASSET.value])
    scene_rec = ArtifactRecord.from_dir(scene_dir)
    scene_graph = json.loads((scene_dir / "scene_graph.json").read_text(encoding="utf-8"))
    scene_id = str(scene_graph.get("scene_id", scene_rec.artifact_id))

    onnx_path, resolved_gait = _resolve_gait_policy(plan, robot_cfg, data_root)
    if onnx_path.suffix != ".onnx":
        raise ValueError(
            f"MuJoCo rollout requires an ONNX policy, got '{onnx_path}'. "
            "Export with rl_training/scripts/tools/export_onnx_fast.py or set policy_path to .onnx."
        )
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name
    gait_nav_code = GAIT_MODE_CODES[plan.gait_mode]["nav"]

    model, preset, spawn_xyz, spawn_yaw, resolved_friction = _load_mujoco_s10_model(
        scene_graph,
        robot_cfg,
        plan.render_wh,
        scene_dir=scene_dir,
        terrain_friction=plan.terrain_friction,
    )
    mj_dt = float(plan.mujoco_dt_sec)
    mj_dec = plan.mujoco_decimation
    model.opt.timestep = mj_dt

    # Apply wheel rotor reflected inertia matching rl_training DEEPROBOTICS_S10_CFG (armature=0.0005)
    for w_jname in ("fl_wheel_joint", "fr_wheel_joint", "hl_wheel_joint", "hr_wheel_joint"):
        jid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, w_jname))
        if jid >= 0:
            model.dof_armature[int(model.jnt_dofadr[jid])] = float(plan.wheel_armature)

    data = mujoco.MjData(model)

    # Resolve sensor/body/camera IDs
    base_body_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link"))
    tp_cam_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "third_person"))
    wheel_body_ids = {
        int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)): i
        for i, name in enumerate(WHEEL_BODY_NAMES)
    }

    # Resolve IMU sensor slices from S10.xml (base_quat[4], accelerometer[3], gyro[3])
    accel_adr, gyro_adr = 4, 7
    for s_id in range(model.nsensor):
        stype = int(model.sensor_type[s_id])
        if stype == int(mujoco.mjtSensor.mjSENS_ACCELEROMETER):
            accel_adr = int(model.sensor_adr[s_id])
        elif stype == int(mujoco.mjtSensor.mjSENS_GYRO):
            gyro_adr = int(model.sensor_adr[s_id])

    # Precompute policy/robot order vectors & actuator limits
    r2p = np.asarray(ROBOT_TO_POLICY_IDX, dtype=np.int64)
    p2r = np.asarray(POLICY_TO_ROBOT_IDX, dtype=np.int64)
    dof_default_robot = S10_DEFAULT_JOINT_POS_POLICY[p2r]
    action_scale_robot = S10_ACTION_SCALE_POLICY[p2r]
    kp_robot = S10_PD_KP_POLICY[p2r]
    kd_robot = S10_PD_KD_POLICY[p2r]
    ctrl_lo = model.actuator_ctrlrange[:, 0].astype(np.float32)
    ctrl_hi = model.actuator_ctrlrange[:, 1].astype(np.float32)
    wheel_idx_arr = np.array([3, 7, 11, 15], dtype=np.int64)
    leg_idx_arr = np.array([0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14], dtype=np.int64)

    fixed_sensors = robot_cfg.get("fixed_sensors", {})
    front_lidar_xyz = list(fixed_sensors.get("front_lidar", {}).get("xyz", [0.22341, 0.0, -0.0001]))
    front_lidar_rpy = list(fixed_sensors.get("front_lidar", {}).get("rpy", [0.0, 0.0, 0.0]))
    back_lidar_xyz = list(fixed_sensors.get("back_lidar", {}).get("xyz", [-0.22341, 0.0, -0.0001]))
    back_lidar_rpy = list(fixed_sensors.get("back_lidar", {}).get("rpy", [0.0, 0.0, math.pi]))
    local_lidar_rays = _precompute_lidar_unit_rays(plan.lidar_channels, plan.lidar_horizontal_rays)

    # Offscreen renderer (gracefully degrade if GL unavailable)
    renderer = None
    scene_opt_tp = None
    scene_opt_ego = None
    scene_opt_fg = None
    if plan.enable_cameras:
        try:
            renderer = mujoco.Renderer(model, height=plan.render_wh[1], width=plan.render_wh[0])
            # Disable expensive shadowmap & planar reflection passes for fast headless EGL
            renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
            renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0

            scene_opt_tp = mujoco.MjvOption()
            scene_opt_tp.geomgroup[:] = 0
            scene_opt_tp.geomgroup[0] = 1  # terrain / floor / obstacles
            scene_opt_tp.geomgroup[2] = 1  # full S10 visual STL meshes & track waypoints

            scene_opt_ego = mujoco.MjvOption()
            scene_opt_ego.geomgroup[:] = 0
            scene_opt_ego.geomgroup[0] = 1  # terrain / obstacles / landmarks (skip self 350k-tri STL)

            scene_opt_fg = mujoco.MjvOption()
            scene_opt_fg.geomgroup[:] = 0
            scene_opt_fg.geomgroup[2] = 1  # robot-only foreground pass for 2DGS/3DGS Z-buffer compositing
        except Exception as exc:
            print(f"[WARN] Offscreen MuJoCo Renderer unavailable ({exc}); exporting telemetry only.")
            renderer = None

    # Precompute camera IDs & pinhole intrinsics for same-pose 2DGS/3DGS compositing
    cam_names = ("front", "back", "left", "right")
    tracked_cams = ("third_person", *(f"cam_{c}" for c in cam_names))
    cam_ids = {
        cname: int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cname))
        for cname in tracked_cams
    }
    w_px, h_px = plan.render_wh
    cam_intrinsics: dict[str, dict[str, float]] = {}
    for cname, cid in cam_ids.items():
        if cid >= 0:
            fovy_deg = float(model.cam_fovy[cid])
            fy = 0.5 * h_px / max(math.tan(math.radians(fovy_deg) * 0.5), 1e-6)
            cam_intrinsics[cname] = {
                "width": float(w_px),
                "height": float(h_px),
                "fx": round(fy, 4),
                "fy": round(fy, 4),
                "cx": round(0.5 * w_px, 4),
                "cy": round(0.5 * h_px, 4),
                "fovy_deg": round(fovy_deg, 4),
            }
    gl_to_cv = np.diag([1.0, -1.0, -1.0])

    policy_hz = 1.0 / POLICY_DT_SEC  # 50 Hz
    record_stride = max(1, int(round(policy_hz / max(plan.record_fps, 1.0))))
    actual_record_fps = policy_hz / record_stride
    record_dt_s = record_stride * POLICY_DT_SEC
    num_policy_steps = max(1, int(round(plan.episode_duration_s * policy_hz)))
    settle_steps = max(0, int(round(plan.settle_duration_s * policy_hz)))

    out_dir = data_root.artifact_path(
        kind=ArtifactKind.ROLLOUT_EPISODE,
        name=scene_id,
        op_name=req["op_name"],
        short_hash=req.get("config_hash") or "mj001",
        subbucket="sim_raw",
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    diag_report_dir = (
        Path(req["run_dir"]) / "report" / "diagnostics"
        if req.get("run_dir")
        else out_dir / "diagnostics"
    )

    episode_ids: list[str] = []
    try:
        for ep_idx in range(plan.num_episodes):
            profile = plan.command_profiles[ep_idx % len(plan.command_profiles)]
            ep_id = f"ep_{ep_idx:05d}"

            # Reset MuJoCo state
            mujoco.mj_resetData(model, data)
            # Slight lateral offset on multi-episode procedural scenes (never shift external scenes)
            lat_jitter = (
                0.0
                if preset in ("mujoco_track", "external_scene")
                else float((ep_idx % 3 - 1) * 0.25)
            )
            data.qpos[0:3] = [spawn_xyz[0], spawn_xyz[1] + lat_jitter, spawn_xyz[2]]
            data.qpos[3:7] = [math.cos(spawn_yaw / 2.0), 0.0, 0.0, math.sin(spawn_yaw / 2.0)]
            data.qpos[7:23] = dof_default_robot
            mujoco.mj_forward(model, data)

            diag: dict[str, Any] = {
                "mujoco_dt_sec": mj_dt,
                "mujoco_decimation": mj_dec,
                "wheel_armature": float(plan.wheel_armature),
                "terrain_friction": float(resolved_friction),
                "settle_steps": settle_steps,
                "total_substeps": 0,
                "wheel_torque_sat_substeps": 0,
                "leg_torque_sat_substeps": 0,
                "wheel_torque_sign_flips": 0,
                "max_abs_wheel_vel_radps": 0.0,
            }

            def _step_policy_once(
                cmd_vec: np.ndarray,
                prev_action: np.ndarray,
                *,
                diag_sink: dict[str, Any] | None,
                prev_wheel_tau: np.ndarray | None,
                audit: ContactAudit | None = None,
            ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
                rot_w, _ = _quat_wxyz_to_rotmat_and_yaw(data.qpos[3:7])
                base_omega_b = data.qvel[3:6].astype(np.float32)
                proj_g = rot_w.T @ np.array([0.0, 0.0, -1.0], dtype=np.float32)
                q_policy = data.qpos[7:23].astype(np.float32)[r2p]
                dq_policy = data.qvel[6:22].astype(np.float32)[r2p]

                obs = build_s10_policy_obs(
                    base_ang_vel_b=base_omega_b,
                    projected_gravity_b=proj_g,
                    velocity_cmd=cmd_vec,
                    joint_pos_policy=q_policy,
                    joint_vel_policy=dq_policy,
                    last_action_policy=prev_action,
                )
                act_policy = sess.run([out_name], {in_name: obs[None, :]})[0][0].astype(np.float32)

                act_robot = act_policy[p2r] * action_scale_robot + dof_default_robot
                goal_pos = act_robot.copy()
                goal_vel = np.zeros(16, dtype=np.float32)
                for leg in range(4):
                    goal_vel[leg * 4 + 3] = act_robot[leg * 4 + 3]
                    goal_pos[leg * 4 + 3] = 0.0

                tau_last = np.zeros(16, dtype=np.float32)
                w_tau_prev = prev_wheel_tau
                for _ in range(mj_dec):
                    q_cur = data.qpos[7:23].astype(np.float32)
                    dq_cur = data.qvel[6:22].astype(np.float32)
                    tau_raw = kp_robot * (goal_pos - q_cur) + kd_robot * (goal_vel - dq_cur)
                    tau = np.clip(tau_raw, ctrl_lo, ctrl_hi).astype(np.float32)
                    data.ctrl[:] = tau
                    tau_last = tau
                    if diag_sink is not None:
                        diag_sink["total_substeps"] += 1
                        w_raw = tau_raw[wheel_idx_arr]
                        l_raw = tau_raw[leg_idx_arr]
                        if np.any(
                            (w_raw <= ctrl_lo[wheel_idx_arr] + 1e-3)
                            | (w_raw >= ctrl_hi[wheel_idx_arr] - 1e-3)
                        ):
                            diag_sink["wheel_torque_sat_substeps"] += 1
                        if np.any(
                            (l_raw <= ctrl_lo[leg_idx_arr] + 1e-3)
                            | (l_raw >= ctrl_hi[leg_idx_arr] - 1e-3)
                        ):
                            diag_sink["leg_torque_sat_substeps"] += 1
                        w_tau_cur = tau[wheel_idx_arr]
                        if w_tau_prev is not None:
                            flips = (
                                (w_tau_prev * w_tau_cur < 0.0)
                                & (np.abs(w_tau_prev) > 1.0)
                                & (np.abs(w_tau_cur) > 1.0)
                            )
                            diag_sink["wheel_torque_sign_flips"] += int(np.sum(flips))
                        w_tau_prev = w_tau_cur.copy()
                        w_vmax = float(np.max(np.abs(dq_cur[wheel_idx_arr])))
                        if w_vmax > diag_sink["max_abs_wheel_vel_radps"]:
                            diag_sink["max_abs_wheel_vel_radps"] = w_vmax
                    mujoco.mj_step(model, data)
                    if audit is not None:
                        audit.observe(data)

                return act_policy, tau_last, w_tau_prev

            # Zero-command settling pre-roll removes frame-0 drop shock before recording starts
            last_action = np.zeros(16, dtype=np.float32)
            zero_cmd = np.zeros(3, dtype=np.float32)
            for _ in range(settle_steps):
                last_action, _, _ = _step_policy_once(
                    zero_cmd, last_action, diag_sink=None, prev_wheel_tau=None, audit=None
                )
            data.time = 0.0

            spin = (
                SpinReverseController(spawn_yaw, plan.spin_timeout_s)
                if plan.closed_loop_spin and profile == SPIN_PROFILE
                else None
            )
            contact_audit = (
                ContactAudit(model, base_body_id, wheel_body_ids)
                if plan.contact_diagnostics
                else None
            )
            spin_phases: list[int] = []
            spin_angles: list[float] = []

            slew_limiter = CommandSlewLimiter(
                max_lin_accel_mps2=plan.cmd_max_lin_accel_mps2,
                max_ang_accel_radps2=plan.cmd_max_ang_accel_radps2,
            )
            cam_smoother = ThirdPersonCameraSmoother(
                offset_xyz=(-2.0, -1.5, 1.15),
                z_tau_s=plan.camera_z_smooth_tau_s,
            )
            init_target_z = (
                float(data.subtree_com[base_body_id, 2])
                if base_body_id >= 0
                else float(data.qpos[2])
            )
            cam_smoother.reset(target_z=init_target_z)

            ts_list: list[float] = []
            base_pose_list: list[np.ndarray] = []
            base_vel_list: list[np.ndarray] = []
            jpos_list: list[np.ndarray] = []
            jvel_list: list[np.ndarray] = []
            jtau_list: list[np.ndarray] = []
            wcontact_list: list[np.ndarray] = []
            imu_list: list[np.ndarray] = []
            cmd_list: list[np.ndarray] = []
            depth_list: list[np.ndarray] = []
            fg_depth_tp_list: list[np.ndarray] = []
            lidar_f_list: list[np.ndarray] = []
            lidar_b_list: list[np.ndarray] = []
            cam_c2w_lists: dict[str, list[np.ndarray]] = {cname: [] for cname in tracked_cams}
            cam_frames: dict[str, list[np.ndarray]] = {
                c: [] for c in (*cam_names, "third_person", "third_person_fg")
            }

            prev_wheel_tau: np.ndarray | None = None
            for p_step in range(num_policy_steps):
                t_sec = p_step * POLICY_DT_SEC
                target_cmd = sample_command_at_time(profile, t_sec)
                _, yaw_now = _quat_wxyz_to_rotmat_and_yaw(data.qpos[3:7])
                if spin is not None:
                    target_cmd = spin.step(t_sec, yaw_now, plan.heading_hold_kp)
                elif plan.heading_hold_kp > 0.0 and abs(float(target_cmd[2])) < 1e-4:
                    target_cmd[2] = compute_heading_hold_wz(
                        target_yaw=spawn_yaw,
                        current_yaw=yaw_now,
                        kp=plan.heading_hold_kp,
                        deadband_deg=plan.heading_hold_deadband_deg,
                        max_wz=0.8,
                    )
                cmd = slew_limiter.step(target_cmd, POLICY_DT_SEC)

                last_action, last_tau_robot, prev_wheel_tau = _step_policy_once(
                    cmd,
                    last_action,
                    diag_sink=diag,
                    prev_wheel_tau=prev_wheel_tau,
                    audit=contact_audit,
                )

                if p_step % record_stride == 0:
                    rot_rec, _ = _quat_wxyz_to_rotmat_and_yaw(data.qpos[3:7])
                    if contact_audit is not None:
                        contact_audit.record(data, len(ts_list))
                    ts_list.append(float(data.time))
                    base_pose_list.append(data.qpos[0:7].astype(np.float32).copy())
                    lin_vel_b = (rot_rec.T @ data.qvel[0:3].astype(np.float32)).astype(np.float32)
                    ang_vel_b = data.qvel[3:6].astype(np.float32).copy()
                    base_vel_list.append(np.concatenate([lin_vel_b, ang_vel_b]))
                    jpos_list.append(data.qpos[7:23].astype(np.float32)[r2p])
                    jvel_list.append(data.qvel[6:22].astype(np.float32)[r2p])
                    jtau_list.append(last_tau_robot[r2p])
                    wcontact_list.append(_compute_mujoco_wheel_contacts(model, data, wheel_body_ids))
                    acc_b = data.sensordata[accel_adr : accel_adr + 3].astype(np.float32)
                    gyr_b = data.sensordata[gyro_adr : gyro_adr + 3].astype(np.float32)
                    imu_list.append(np.concatenate([acc_b, gyr_b]))
                    cmd_list.append(cmd.copy())
                    if spin is not None:
                        spin_phases.append(int(spin.phase))
                        spin_angles.append(float(math.degrees(spin.turn_yaw_rad)))

                    if tp_cam_id >= 0:
                        target_xyz = (
                            data.subtree_com[base_body_id]
                            if base_body_id >= 0
                            else data.qpos[0:3]
                        )
                        model.cam_pos[tp_cam_id] = cam_smoother.update(target_xyz, record_dt_s)
                    mujoco.mj_camlight(model, data)

                    if plan.export_fg_depth:
                        for cname, cid in cam_ids.items():
                            if cid < 0:
                                continue
                            c2w = np.eye(4, dtype=np.float32)
                            r_mj = data.cam_xmat[cid].reshape(3, 3)
                            c2w[:3, :3] = (r_mj @ gl_to_cv).astype(np.float32)
                            c2w[:3, 3] = data.cam_xpos[cid].astype(np.float32)
                            cam_c2w_lists[cname].append(c2w)

                    if plan.enable_lidars:
                        lidar_f_list.append(
                            _sample_mujoco_lidar(
                                model, data, data.qpos[0:3], rot_rec,
                                front_lidar_xyz, front_lidar_rpy,
                                local_lidar_rays, base_body_id, plan.lidar_max_range_m,
                            )
                        )
                        lidar_b_list.append(
                            _sample_mujoco_lidar(
                                model, data, data.qpos[0:3], rot_rec,
                                back_lidar_xyz, back_lidar_rpy,
                                local_lidar_rays, base_body_id, plan.lidar_max_range_m,
                            )
                        )

                    if renderer is not None:
                        for cname in cam_names:
                            renderer.update_scene(data, camera=f"cam_{cname}", scene_option=scene_opt_ego)
                            cam_frames[cname].append(renderer.render().copy())
                        renderer.update_scene(data, camera="third_person", scene_option=scene_opt_tp)
                        cam_frames["third_person"].append(renderer.render().copy())

                        renderer.enable_depth_rendering()
                        renderer.update_scene(data, camera="cam_front", scene_option=scene_opt_ego)
                        d_img = np.clip(renderer.render(), 0.0, 50.0).astype(np.float16)
                        renderer.disable_depth_rendering()
                        depth_list.append(d_img)

                        if plan.export_fg_depth and scene_opt_fg is not None:
                            renderer.update_scene(data, camera="third_person", scene_option=scene_opt_fg)
                            cam_frames["third_person_fg"].append(renderer.render().copy())
                            renderer.enable_depth_rendering()
                            renderer.update_scene(data, camera="third_person", scene_option=scene_opt_fg)
                            d_fg = np.clip(renderer.render(), 0.0, 50.0).astype(np.float16)
                            renderer.disable_depth_rendering()
                            fg_depth_tp_list.append(d_fg)

            if contact_audit is not None:
                contact_audit.record(data, None)
            num_recorded = len(ts_list)
            base_pose_arr = np.asarray(base_pose_list, dtype=np.float32)
            diag["base_z_std_m"] = round(float(np.std(base_pose_arr[:, 2])), 6) if num_recorded else 0.0
            diag["max_abs_wheel_vel_radps"] = round(float(diag["max_abs_wheel_vel_radps"]), 4)
            diag["wheel_torque_sat_ratio"] = round(
                diag["wheel_torque_sat_substeps"] / max(1, diag["total_substeps"]), 6
            )

            telemetry: dict[str, np.ndarray] = {
                "timestamps": np.asarray(ts_list, dtype=np.float64),
                "robot/base_pose": base_pose_arr,
                "robot/base_vel": np.asarray(base_vel_list, dtype=np.float32),
                "robot/joint_pos": np.asarray(jpos_list, dtype=np.float32),
                "robot/joint_vel": np.asarray(jvel_list, dtype=np.float32),
                "robot/joint_torque": np.asarray(jtau_list, dtype=np.float32),
                "robot/wheel_contact": np.asarray(wcontact_list, dtype=np.float32),
                "robot/imu": np.asarray(imu_list, dtype=np.float32),
                "robot/action_cmd": np.asarray(cmd_list, dtype=np.float32),
                "world/dynamic_actors": np.zeros((num_recorded, 0, 8), dtype=np.float32),
            }
            if contact_audit is not None:
                telemetry.update(contact_audit.telemetry())
            if spin is not None:
                telemetry["robot/spin_phase"] = np.asarray(spin_phases, dtype=np.uint8)
                telemetry["robot/spin_accumulated_deg"] = np.asarray(spin_angles, dtype=np.float32)
            if depth_list:
                telemetry["sensors/depth_front"] = np.asarray(depth_list, dtype=np.float16)
            if fg_depth_tp_list:
                telemetry["sensors/fg_depth_third_person"] = np.asarray(
                    fg_depth_tp_list, dtype=np.float16
                )
            if lidar_f_list:
                telemetry["sensors/lidar_front"] = np.asarray(lidar_f_list, dtype=np.float32)
                telemetry["sensors/lidar_back"] = np.asarray(lidar_b_list, dtype=np.float32)
            for cname, poses in cam_c2w_lists.items():
                if poses:
                    telemetry[f"cameras/{cname}_c2w"] = np.asarray(poses, dtype=np.float32)

            meta = EpisodeMetaContract(
                episode_id=ep_id,
                scene_id=scene_id,
                robot_model="deeprobotics_lynx_s10",
                num_steps=num_recorded,
                fps=actual_record_fps,
                extra={
                    "sim_backend": "mujoco",
                    "terrain_preset": preset,
                    "command_profile": profile,
                    "gait_mode": plan.gait_mode,
                    "gait_nav_code": gait_nav_code,
                    "resolved_gait_policy": resolved_gait,
                    "policy_onnx": str(onnx_path.name),
                    "cameras_rendered": renderer is not None,
                    "export_fg_depth": plan.export_fg_depth,
                    "camera_intrinsics": cam_intrinsics,
                    "render_wh": list(plan.render_wh),
                    "physics_diagnostics": diag,
                    **(
                        {"contact_classes": list(CONTACT_CLASSES)}
                        if contact_audit is not None
                        else {}
                    ),
                    **(
                        {
                            "spin_phases": {phase.name.lower(): int(phase) for phase in SpinPhase},
                            "spin_completed": spin.phase is SpinPhase.DONE,
                            "spin_final_phase": spin.phase.name.lower(),
                            "spin_measured_deg": (
                                math.degrees(spin.full_turn_measured_rad)
                                if spin.full_turn_measured_rad is not None
                                else None
                            ),
                            "reverse_entry_heading_error_deg": (
                                math.degrees(spin.reverse_entry_error_rad)
                                if spin.reverse_entry_error_rad is not None
                                else None
                            ),
                        }
                        if spin is not None
                        else {}
                    ),
                },
            )
            ep_dir = write_episode_dir(out_dir / ep_id, meta, telemetry)
            if contact_audit is not None:
                clearance_valid = telemetry["robot/base_ground_clearance_valid"]
                clearances = telemetry["robot/base_ground_clearance_m"][clearance_valid]
                write_json(
                    diag_report_dir / f"{ep_id}_contacts.json",
                    {
                        "classes": list(CONTACT_CLASSES),
                        "events": contact_audit.events,
                        "contact_frames": np.count_nonzero(
                            telemetry["robot/contact_counts"], axis=0
                        ).tolist(),
                        "base_ground_clearance_coverage": float(clearance_valid.mean()),
                        "min_base_ground_clearance_m": (
                            float(clearances.min()) if clearances.size else None
                        ),
                    },
                )
            if spin is not None:
                phase_transitions = [
                    {"time_s": t, "phase": SpinPhase(phase).name.lower(), "turn_deg": angle}
                    for i, (t, phase, angle) in enumerate(
                        zip(ts_list, spin_phases, spin_angles, strict=True)
                    )
                    if i == 0 or spin_phases[i - 1] != phase
                ]
                write_json(
                    diag_report_dir / f"{ep_id}_motion.json",
                    {
                        "completed": meta.extra["spin_completed"],
                        "final_phase": meta.extra["spin_final_phase"],
                        "measured_turn_deg": meta.extra["spin_measured_deg"],
                        "reverse_entry_heading_error_deg": meta.extra[
                            "reverse_entry_heading_error_deg"
                        ],
                        "phase_transitions": phase_transitions,
                    },
                )
            for cname, frames in cam_frames.items():
                if frames:
                    fname = f"cam_{cname}.mp4" if cname in cam_names else f"{cname}.mp4"
                    _write_mp4(ep_dir / "videos" / fname, frames, fps=actual_record_fps)
            episode_ids.append(ep_id)
    finally:
        if renderer is not None:
            renderer.close()

    rec = ArtifactRecord(
        kind=ArtifactKind.ROLLOUT_EPISODE,
        artifact_id=out_dir.name,
        path=out_dir,
        meta=ArtifactMeta(
            artifact_id=out_dir.name,
            kind=ArtifactKind.ROLLOUT_EPISODE,
            producer_op=req["op_name"],
            parent_artifacts=[scene_rec.artifact_id],
            config_hash=req.get("config_hash", ""),
            git_commit=req.get("git_commit", "unknown"),
            summary={
                "scene_id": scene_id,
                "sim_backend": "mujoco",
                "terrain_preset": preset,
                "mujoco_dt_sec": mj_dt,
                "wheel_armature": float(plan.wheel_armature),
                "terrain_friction": float(resolved_friction),
                "gait_mode": plan.gait_mode,
                "gait_nav_code": gait_nav_code,
                "resolved_gait_policy": resolved_gait,
                "num_episodes": len(episode_ids),
                "episode_ids": episode_ids,
                "cameras_rendered": renderer is not None,
            },
        ),
    )
    rec.write_meta()
    write_json(
        Path(req["response_path"]),
        {"outputs": {ArtifactKind.ROLLOUT_EPISODE.value: str(out_dir)}},
    )


# =============================================================================
# Backend 2: Isaac Sim 5.1.0 + Isaac Lab 2.3.2 (Single RTX 4090 Node)
# =============================================================================

def _run_isaac_rollout(req: dict[str, Any]) -> None:
    """Execute ``deeprobotics_s10.isaac_rollout`` on single RTX 4090 via Isaac Lab 2.3.2."""
    params = req.get("params", {})
    plan = S10RolloutPlan.from_params(params)
    if plan.closed_loop_spin or plan.contact_diagnostics:
        raise ValueError("Closed-loop courtyard spin and contact diagnostics require MuJoCo")

    try:
        from isaaclab.app import AppLauncher
    except ImportError as exc:
        raise RuntimeError(
            "Isaac Lab 2.3.2 / Isaac Sim 5.1.0 is not installed in the active Python environment.\n"
            "On a 4090 server, run `bash envs/deeprobotics_s10/setup_4090_env.sh` and set:\n"
            "  export WF_ENV_CMD_DEEPROBOTICS_S10='conda run --no-capture-output -n isaac_s10 python'\n"
            "For CPU-only testing without GPU, swap the recipe step to `deeprobotics_s10.mujoco_rollout`."
        ) from exc

    # Launch Omniverse BEFORE importing isaaclab.envs / rl_training / pxr
    app_launcher = AppLauncher(
        {
            "headless": True,
            "enable_cameras": plan.enable_cameras,
        }
    )
    simulation_app = app_launcher.app
    env = None
    try:
        import isaaclab.utils.math as math_utils
        import torch
        from isaaclab.envs import ManagerBasedRLEnv

        data_root = DataRootManager(req["data_root"])
        robot_yaml = _resolve_path(req.get("robot_config"), "configs/robots/lynx_s10.yaml")
        robot_cfg = load_s10_sensor_config(robot_yaml)

        scene_dir = Path(req["inputs"][ArtifactKind.SCENE_ASSET.value])
        scene_rec = ArtifactRecord.from_dir(scene_dir)
        scene_graph = json.loads((scene_dir / "scene_graph.json").read_text(encoding="utf-8"))
        scene_id = str(scene_graph.get("scene_id", scene_rec.artifact_id))

        device = str(params.get("device", "cuda:0"))
        env_cfg = build_s10_campus_env_cfg(
            robot_cfg_dict=robot_cfg,
            scene_dir=scene_dir,
            scene_graph=scene_graph,
            plan=plan,
            num_envs=1,
            device=device,
        )
        env = ManagerBasedRLEnv(cfg=env_cfg)

        # Load policy (routes basic vs stair gait checkpoint; supports .onnx or .pt)
        onnx_sess = None
        onnx_in_name = ""
        onnx_out_name = ""
        torch_policy = None
        gait_nav_code = GAIT_MODE_CODES[plan.gait_mode]["nav"]
        if plan.policy_mode == "pretrained_onnx":
            ckpt_path, resolved_gait = _resolve_gait_policy(plan, robot_cfg, data_root)
        else:
            ckpt_path = _resolve_path(plan.policy_path, "")
            if not ckpt_path.is_file():
                raise FileNotFoundError(f"RSL-RL policy checkpoint not found: {ckpt_path}")
            resolved_gait = plan.gait_mode

        if ckpt_path.suffix == ".onnx":
            import onnxruntime as ort

            onnx_sess = ort.InferenceSession(str(ckpt_path), providers=["CPUExecutionProvider"])
            onnx_in_name = onnx_sess.get_inputs()[0].name
            onnx_out_name = onnx_sess.get_outputs()[0].name
        else:
            torch_policy = torch.jit.load(str(ckpt_path), map_location=env.device)
            torch_policy.eval()
        policy_label = str(ckpt_path.name)

        robot = env.scene["robot"]
        joint_ids, _ = robot.find_joints(list(POLICY_JOINT_ORDER), preserve_order=True)
        contact_sensor = env.scene.sensors.get("contact_forces")
        wheel_body_ids: list[int] = []
        if contact_sensor is not None:
            wheel_body_ids, _ = contact_sensor.find_bodies(
                list(WHEEL_BODY_NAMES), preserve_order=True
            )

        step_dt = float(env.step_dt)
        policy_hz = 1.0 / step_dt
        record_stride = max(1, int(round(policy_hz / max(plan.record_fps, 1.0))))
        actual_record_fps = policy_hz / record_stride
        num_policy_steps = max(1, int(round(plan.episode_duration_s * policy_hz)))

        out_dir = data_root.artifact_path(
            kind=ArtifactKind.ROLLOUT_EPISODE,
            name=scene_id,
            op_name=req["op_name"],
            short_hash=req.get("config_hash") or "isaac01",
            subbucket="sim_raw",
        )
        out_dir.mkdir(parents=True, exist_ok=True)

        cam_names = ("front", "back", "left", "right")
        episode_ids: list[str] = []

        for ep_idx in range(plan.num_episodes):
            profile = plan.command_profiles[ep_idx % len(plan.command_profiles)]
            ep_id = f"ep_{ep_idx:05d}"

            obs_dict, _ = env.reset()
            cmd_term = env.command_manager.get_term("base_velocity")
            init_quat = robot.data.root_quat_w[0].detach().cpu().numpy()
            _, spawn_yaw = _quat_wxyz_to_rotmat_and_yaw(init_quat)

            ts_list: list[float] = []
            base_pose_list: list[np.ndarray] = []
            base_vel_list: list[np.ndarray] = []
            jpos_list: list[np.ndarray] = []
            jvel_list: list[np.ndarray] = []
            jtau_list: list[np.ndarray] = []
            wcontact_list: list[np.ndarray] = []
            imu_list: list[np.ndarray] = []
            cmd_list: list[np.ndarray] = []
            depth_list: list[np.ndarray] = []
            lidar_f_list: list[np.ndarray] = []
            lidar_b_list: list[np.ndarray] = []
            cam_frames: dict[str, list[np.ndarray]] = {c: [] for c in cam_names}
            slew_limiter = CommandSlewLimiter(
                max_lin_accel_mps2=plan.cmd_max_lin_accel_mps2,
                max_ang_accel_radps2=plan.cmd_max_ang_accel_radps2,
            )

            with torch.inference_mode():
                for p_step in range(num_policy_steps):
                    t_sec = p_step * step_dt
                    target_cmd_np = sample_command_at_time(profile, t_sec)
                    if plan.heading_hold_kp > 0.0 and abs(float(target_cmd_np[2])) < 1e-4:
                        q_now = robot.data.root_quat_w[0].detach().cpu().numpy()
                        _, yaw_now = _quat_wxyz_to_rotmat_and_yaw(q_now)
                        target_cmd_np[2] = compute_heading_hold_wz(
                            target_yaw=spawn_yaw,
                            current_yaw=yaw_now,
                            kp=plan.heading_hold_kp,
                            deadband_deg=plan.heading_hold_deadband_deg,
                            max_wz=0.8,
                        )
                    cmd_np = slew_limiter.step(target_cmd_np, step_dt)

                    # Inject deterministic velocity command into Isaac Lab command manager
                    cmd_tensor = torch.tensor(cmd_np, device=env.device, dtype=torch.float32)
                    cmd_term.command[:, :3] = cmd_tensor.unsqueeze(0)

                    # Recompute policy obs with updated velocity command slice [6:9]
                    obs_policy = obs_dict["policy"].clone()
                    obs_policy[:, 6:9] = cmd_tensor.unsqueeze(0)

                    if onnx_sess is not None:
                        act_np = onnx_sess.run(
                            [onnx_out_name],
                            {onnx_in_name: obs_policy.detach().cpu().numpy().astype(np.float32)},
                        )[0]
                        actions = torch.from_numpy(act_np).to(device=env.device, dtype=torch.float32)
                    else:
                        assert torch_policy is not None
                        actions = torch_policy(obs_policy)

                    obs_dict, _, _, _, _ = env.step(actions)

                    if p_step % record_stride == 0:
                        ts_list.append(float((p_step + 1) * step_dt))
                        pos_w = robot.data.root_pos_w[0].detach().cpu().numpy()
                        quat_w = robot.data.root_quat_w[0].detach().cpu().numpy()
                        base_pose_list.append(np.concatenate([pos_w, quat_w]).astype(np.float32))

                        lin_b = robot.data.root_lin_vel_b[0].detach().cpu().numpy()
                        ang_b = robot.data.root_ang_vel_b[0].detach().cpu().numpy()
                        base_vel_list.append(np.concatenate([lin_b, ang_b]).astype(np.float32))

                        jpos_list.append(robot.data.joint_pos[0, joint_ids].detach().cpu().numpy().astype(np.float32))
                        jvel_list.append(robot.data.joint_vel[0, joint_ids].detach().cpu().numpy().astype(np.float32))
                        jtau_list.append(robot.data.applied_torque[0, joint_ids].detach().cpu().numpy().astype(np.float32))

                        if contact_sensor is not None and len(wheel_body_ids) == 4:
                            wf = contact_sensor.data.net_forces_w[0, wheel_body_ids, :].detach().cpu().numpy()
                            wcontact_list.append(wf.astype(np.float32))
                        else:
                            wcontact_list.append(np.zeros((4, 3), dtype=np.float32))

                        imu_sensor = env.scene.sensors.get("imu")
                        if imu_sensor is not None:
                            acc = imu_sensor.data.lin_acc_b[0].detach().cpu().numpy()
                            gyr = imu_sensor.data.ang_vel_b[0].detach().cpu().numpy()
                            imu_list.append(np.concatenate([acc, gyr]).astype(np.float32))
                        else:
                            imu_list.append(np.concatenate([np.array([0.0, 0.0, 9.81]), ang_b]).astype(np.float32))

                        cmd_list.append(cmd_np.copy())

                        if plan.enable_cameras:
                            for cname in cam_names:
                                cam = env.scene.sensors.get(f"cam_{cname}")
                                if cam is None:
                                    continue
                                rgb = cam.data.output["rgb"][0, ..., :3].detach().cpu().numpy()
                                if rgb.dtype != np.uint8:
                                    rgb = np.clip(rgb * 255.0, 0, 255).astype(np.uint8)
                                cam_frames[cname].append(rgb)
                                if cname == "front" and "distance_to_image_plane" in cam.data.output:
                                    d = cam.data.output["distance_to_image_plane"][0].squeeze(-1).detach().cpu().numpy()
                                    d = np.nan_to_num(d, nan=50.0, posinf=50.0, neginf=0.0)
                                    depth_list.append(np.clip(d, 0.0, 50.0).astype(np.float16))

                        if plan.enable_lidars:
                            for lname, buf in (("lidar_front", lidar_f_list), ("lidar_back", lidar_b_list)):
                                lidar = env.scene.sensors.get(lname)
                                if lidar is None:
                                    continue
                                hits_w = lidar.data.ray_hits_w[0]  # [N, 3]
                                s_pos = lidar.data.pos_w[0].unsqueeze(0)  # [1, 3]
                                s_quat = lidar.data.quat_w[0].unsqueeze(0).expand(hits_w.shape[0], -1)
                                rel_local = math_utils.quat_apply_inverse(s_quat, hits_w - s_pos)
                                rel_np = rel_local.detach().cpu().numpy().astype(np.float32)
                                finite = np.all(np.isfinite(rel_np), axis=-1)
                                dists = np.linalg.norm(np.where(finite[:, None], rel_np, 0.0), axis=-1)
                                valid = finite & (dists > 0.05) & (dists <= plan.lidar_max_range_m)
                                pts = np.zeros((rel_np.shape[0], 4), dtype=np.float32)
                                pts[valid, :3] = rel_np[valid]
                                pts[valid, 3] = np.clip(1.0 - dists[valid] / plan.lidar_max_range_m, 0.05, 1.0)
                                buf.append(pts)

            num_recorded = len(ts_list)
            telemetry: dict[str, np.ndarray] = {
                "timestamps": np.asarray(ts_list, dtype=np.float64),
                "robot/base_pose": np.asarray(base_pose_list, dtype=np.float32),
                "robot/base_vel": np.asarray(base_vel_list, dtype=np.float32),
                "robot/joint_pos": np.asarray(jpos_list, dtype=np.float32),
                "robot/joint_vel": np.asarray(jvel_list, dtype=np.float32),
                "robot/joint_torque": np.asarray(jtau_list, dtype=np.float32),
                "robot/wheel_contact": np.asarray(wcontact_list, dtype=np.float32),
                "robot/imu": np.asarray(imu_list, dtype=np.float32),
                "robot/action_cmd": np.asarray(cmd_list, dtype=np.float32),
                "world/dynamic_actors": np.zeros((num_recorded, 0, 8), dtype=np.float32),
            }
            if depth_list:
                telemetry["sensors/depth_front"] = np.asarray(depth_list, dtype=np.float16)
            if lidar_f_list and lidar_b_list:
                telemetry["sensors/lidar_front"] = np.asarray(lidar_f_list, dtype=np.float32)
                telemetry["sensors/lidar_back"] = np.asarray(lidar_b_list, dtype=np.float32)

            meta = EpisodeMetaContract(
                episode_id=ep_id,
                scene_id=scene_id,
                robot_model="deeprobotics_lynx_s10",
                num_steps=num_recorded,
                fps=actual_record_fps,
                extra={
                    "sim_backend": "isaac_lab_2.3.2",
                    "terrain_preset": scene_graph.get("terrain_preset"),
                    "command_profile": profile,
                    "gait_mode": plan.gait_mode,
                    "gait_nav_code": gait_nav_code,
                    "resolved_gait_policy": resolved_gait,
                    "policy": policy_label,
                    "render_wh": list(plan.render_wh),
                },
            )
            ep_dir = write_episode_dir(out_dir / ep_id, meta, telemetry)
            for cname, frames in cam_frames.items():
                if frames:
                    _write_mp4(ep_dir / "videos" / f"cam_{cname}.mp4", frames, fps=actual_record_fps)
            episode_ids.append(ep_id)

        rec = ArtifactRecord(
            kind=ArtifactKind.ROLLOUT_EPISODE,
            artifact_id=out_dir.name,
            path=out_dir,
            meta=ArtifactMeta(
                artifact_id=out_dir.name,
                kind=ArtifactKind.ROLLOUT_EPISODE,
                producer_op=req["op_name"],
                parent_artifacts=[scene_rec.artifact_id],
                config_hash=req.get("config_hash", ""),
                git_commit=req.get("git_commit", "unknown"),
                summary={
                    "scene_id": scene_id,
                    "sim_backend": "isaac_lab_2.3.2",
                    "terrain_preset": scene_graph.get("terrain_preset"),
                    "gait_mode": plan.gait_mode,
                    "gait_nav_code": gait_nav_code,
                    "resolved_gait_policy": resolved_gait,
                    "num_episodes": len(episode_ids),
                    "episode_ids": episode_ids,
                },
            ),
        )
        rec.write_meta()
        write_json(
            Path(req["response_path"]),
            {"outputs": {ArtifactKind.ROLLOUT_EPISODE.value: str(out_dir)}},
        )
    finally:
        if env is not None:
            env.close()
        simulation_app.close()


# =============================================================================
# CLI Dispatch
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(description="DEEP Robotics Lynx S10 isolated worker")
    parser.add_argument("--request", type=Path, required=True)
    args = parser.parse_args()

    req = json.loads(args.request.read_text(encoding="utf-8"))
    op_name = req["op_name"]

    if op_name == "deeprobotics_s10.mujoco_rollout":
        _run_mujoco_rollout(req)
    elif op_name == "deeprobotics_s10.isaac_rollout":
        _run_isaac_rollout(req)
    elif op_name == "deeprobotics_s10.rosbag_ingest":
        raise NotImplementedError(
            "Operator 'deeprobotics_s10.rosbag_ingest' is scheduled for Week 3 "
            "once the first campus S10 ROS2 MCAP/bag capture is recorded."
        )
    else:
        raise ValueError(f"Unsupported op_name for deeprobotics_s10 worker: {op_name}")


if __name__ == "__main__":
    main()
