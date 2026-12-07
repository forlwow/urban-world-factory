"""Summarize MuJoCo contacts across physics substeps for rollout QA."""

from __future__ import annotations

from typing import Any

import numpy as np

CONTACT_CLASSES = ("wheel_ground", "wheel_obstacle", "body_ground", "body_obstacle")


class ContactAudit:
    def __init__(self, model: Any, base_id: int, wheel_ids: dict[int, int]) -> None:
        import mujoco

        self.model = model
        self.base_id = base_id
        self.wheel_ids = wheel_ids
        self.robot_bodies = {base_id}
        for body in range(base_id + 1, model.nbody):
            if int(model.body_parentid[body]) in self.robot_bodies:
                self.robot_bodies.add(body)
        self.ground_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "external_terrain_ground")
        if self.ground_id < 0:
            raise ValueError("Contact diagnostics require the external terrain heightfield")
        self.wrench = np.zeros(6)
        self.count = np.zeros(4, dtype=np.int32)
        self.normal_force = np.zeros(4, dtype=np.float32)
        self.penetration = np.zeros(4, dtype=np.float32)
        self.pairs: set[tuple[int, int, int]] = set()
        self.events: list[dict[str, Any]] = []
        self.count_samples: list[np.ndarray] = []
        self.force_samples: list[np.ndarray] = []
        self.penetration_samples: list[np.ndarray] = []
        self.clearance_samples: list[float] = []
        self.clearance_valid: list[bool] = []

    def observe(self, data: Any) -> None:
        import mujoco

        for i in range(data.ncon):
            contact = data.contact[i]
            if contact.efc_address < 0:
                continue
            g1, g2 = int(contact.geom1), int(contact.geom2)
            b1, b2 = int(self.model.geom_bodyid[g1]), int(self.model.geom_bodyid[g2])
            if (b1 in self.robot_bodies) == (b2 in self.robot_bodies):
                continue
            if b2 in self.robot_bodies:
                g1, g2 = g2, g1
                b1 = b2
            category = (0 if b1 in self.wheel_ids else 2) + int(g2 != self.ground_id)
            mujoco.mj_contactForce(self.model, data, i, self.wrench)
            self.count[category] += 1
            self.normal_force[category] = max(float(self.normal_force[category]), float(self.wrench[0]))
            self.penetration[category] = max(float(self.penetration[category]), -float(contact.dist))
            if category:
                self.pairs.add((category, g1, g2))

    def record(self, data: Any, frame: int | None) -> None:
        import mujoco

        if frame is not None:
            clearance = mujoco.mj_rayHfield(
                self.model, data, self.ground_id, np.asarray(data.qpos[:3]), np.array([0.0, 0.0, -1.0]),
            )
            valid = clearance >= 0
            self.clearance_samples.append(float(clearance) if valid else 0.0)
            self.clearance_valid.append(bool(valid))
            self.count_samples.append(self.count.copy())
            self.force_samples.append(self.normal_force.copy())
            self.penetration_samples.append(self.penetration.copy())

        if self.pairs or (frame is None and self.count.any()):
            def geom_name(geom_id: int) -> str:
                return (
                    mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, geom_id)
                    or f"geom_{geom_id}"
                )
            self.events.append({
                "frame": frame, "time_s": float(data.time),
                "counts": self.count.tolist(), "peak_normal_force_n": self.normal_force.tolist(),
                "max_penetration_m": self.penetration.tolist(),
                "pairs": [
                    [CONTACT_CLASSES[k], geom_name(robot), geom_name(scene)]
                    for k, robot, scene in sorted(self.pairs)
                ],
            })
        self.count.fill(0)
        self.normal_force.fill(0)
        self.penetration.fill(0)
        self.pairs.clear()

    def telemetry(self) -> dict[str, np.ndarray]:
        return {
            "robot/contact_counts": np.asarray(self.count_samples, dtype=np.int32),
            "robot/contact_peak_normal_force_n": np.asarray(self.force_samples, dtype=np.float32),
            "robot/contact_max_penetration_m": np.asarray(self.penetration_samples, dtype=np.float32),
            "robot/base_ground_clearance_m": np.asarray(self.clearance_samples, dtype=np.float32),
            "robot/base_ground_clearance_valid": np.asarray(self.clearance_valid, dtype=np.bool_),
        }
