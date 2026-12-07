"""Shared MJCF terrain loading for simulation and static replay."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from wf.integrations.deeprobotics_s10.ext.s10_campus_cfg import (
    S10_DEFAULT_GROUND_FRICTION,
    S10_NOMINAL_SPAWN_Z_M,
)


def inject_external_hfield_and_boxes(
    root: ET.Element,
    scene_dir: Path | None,
    extra: dict[str, Any],
    friction_str: str | None = None,
    *,
    force_priority: bool = False,
) -> tuple[tuple[float, float, float], float]:
    """Attach an external point-cloud ``hfield`` + obstacle ``box`` geoms from ``terrain_spec.json``."""
    if friction_str is None:
        friction_str = f"{S10_DEFAULT_GROUND_FRICTION:.3f} 0.01 0.01"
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
