"""Non-invasive external extension for ``DeepRoboticsLab/rl_training`` (Tier 1 rule).

Instead of mutating ``third_party/repos/rl_training`` directly, Week 2 subclasses
``DeeproboticsS10RoughEnvCfg`` here to attach:
1. Reconstructed ``SceneAsset`` collision mesh + NuRec 3DGS USD stage;
2. Four wide-angle camera mounts configured from ``configs/robots/lynx_s10.yaml``;
3. Dual multi-line LiDAR sensors on ``front_lidar_link`` and ``back_lidar_link``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_s10_sensor_config(robot_yaml: Path) -> dict[str, Any]:
    """Load Lynx S10 sensor extrinsics & joint order from ``configs/robots/lynx_s10.yaml``."""
    return yaml.safe_load(robot_yaml.read_text(encoding="utf-8"))
