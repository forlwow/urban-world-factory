"""Render the static MuJoCo terrain at recorded OpenCV camera poses."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np

from wf.integrations.deeprobotics_s10.mujoco_terrain import inject_external_hfield_and_boxes


def render_static_terrain(
    scene_dir: Path,
    scene_extra: dict[str, Any],
    poses_c2w: np.ndarray,
    intrinsics: dict[str, float],
) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Yield RGB, metric camera-Z, and a heightfield-hit mask, without loading S10 or its policy."""
    import mujoco

    width, height = int(intrinsics["width"]), int(intrinsics["height"])
    fx, fy = intrinsics["fx"], intrinsics["fy"]
    if (
        min(width, height, fx, fy) <= 0
        or not math.isclose(fx, fy)
        or not math.isclose(intrinsics["cx"], width / 2)
        or not math.isclose(intrinsics["cy"], height / 2)
    ):
        raise ValueError("Terrain replay requires centered MuJoCo pinhole camera intrinsics")

    root = ET.Element("mujoco")
    ET.SubElement(
        ET.SubElement(root, "visual"), "global", offwidth=str(width), offheight=str(height)
    )
    world = ET.SubElement(root, "worldbody")
    fovy = math.degrees(2 * math.atan(height / (2 * fy)))
    ET.SubElement(world, "camera", name="replay", fovy=str(fovy))
    inject_external_hfield_and_boxes(root, scene_dir, scene_extra)
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    data = mujoco.MjData(model)
    model.vis.map.znear = 0.05 / model.stat.extent
    model.vis.map.zfar = 100.0 / model.stat.extent
    ground_id = model.geom("external_terrain_ground").id
    options = mujoco.MjvOption()
    options.geomgroup[:] = 0
    options.geomgroup[0] = 1
    cv_to_gl = np.diag([1.0, -1.0, -1.0])

    with mujoco.Renderer(model, height=height, width=width) as renderer:
        renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
        for pose in poses_c2w:
            model.cam_pos[0] = pose[:3, 3]
            rotation = np.ascontiguousarray(pose[:3, :3] @ cv_to_gl).ravel()
            mujoco.mju_mat2Quat(model.cam_quat[0], rotation)
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera="replay", scene_option=options)
            rgb = renderer.render()
            renderer.enable_depth_rendering()
            depth = renderer.render()
            renderer.disable_depth_rendering()
            renderer.enable_segmentation_rendering()
            segmentation = renderer.render()
            renderer.disable_segmentation_rendering()

            geom = segmentation[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)
            depth[~geom] = np.nan
            yield rgb, depth, geom & (segmentation[..., 0] == ground_id)
