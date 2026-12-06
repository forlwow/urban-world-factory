"""Pose feedback for the MuJoCo courtyard spin and reverse profile."""

from __future__ import annotations

import math
from enum import IntEnum

import numpy as np

from wf.integrations.deeprobotics_s10.ext.s10_campus_cfg import (
    DEFAULT_COMMAND_PROFILES,
    sample_command_at_time,
)

SPIN_PROFILE = "courtyard_forward_spin360_reverse"


class SpinPhase(IntEnum):
    FORWARD = 0
    TURN = 1
    ALIGN = 2
    REVERSE = 3
    DONE = 4
    TIMEOUT = 5


def _wrap(angle: float) -> float:
    return (angle + math.pi) % math.tau - math.pi


class SpinReverseController:
    """Require a full measured turn and a settled heading before reversing."""

    def __init__(self, heading: float, turn_timeout_s: float) -> None:
        self.heading = heading
        self.turn_timeout_s = turn_timeout_s
        self.phase = SpinPhase.FORWARD
        self.turn_yaw_rad = 0.0
        self.last_yaw = heading
        self.last_t = 0.0
        self.stable_at: float | None = None
        self.reverse_at: float | None = None
        self.reverse_entry_error_rad: float | None = None
        self.full_turn_measured_rad: float | None = None
        segments = DEFAULT_COMMAND_PROFILES[SPIN_PROFILE]
        self.turn_at = sum(segment.duration_s for segment in segments[:3])
        self.turn_speed = segments[3].wz
        self.reverse_speed = segments[5].vx
        self.reverse_duration = segments[5].duration_s
        self.hold_s = 0.30
        self.heading_tolerance = math.radians(5.0)
        self.align_lead = math.radians(1.0)
        self.settled_speed = math.radians(10.0)
        self._align_dir = 0.0

    def step(self, t: float, yaw: float, heading_kp: float) -> np.ndarray:
        dt = t - self.last_t
        delta = _wrap(yaw - self.last_yaw)
        yaw_rate = delta / dt if dt > 0 else 0.0
        self.last_yaw, self.last_t = yaw, t
        cmd = np.zeros(3, dtype=np.float32)
        heading_error = _wrap(self.heading - yaw)
        if t < self.turn_at:
            cmd[:] = sample_command_at_time(SPIN_PROFILE, t)
            cmd[2] = np.clip(heading_kp * heading_error, -self.turn_speed, self.turn_speed)
            return cmd

        if self.phase is SpinPhase.FORWARD:
            self.phase = SpinPhase.TURN
        elif self.phase in (SpinPhase.TURN, SpinPhase.ALIGN):
            self.turn_yaw_rad += delta

        if self.phase in (SpinPhase.TURN, SpinPhase.ALIGN) and t - self.turn_at >= self.turn_timeout_s:
            self.phase = SpinPhase.TIMEOUT
        if self.phase is SpinPhase.TURN:
            remaining = math.tau - self.turn_yaw_rad
            if remaining <= self.heading_tolerance:
                self.full_turn_measured_rad = self.turn_yaw_rad
                self._align_dir = (
                    math.copysign(1.0, heading_error)
                    if abs(heading_error) > self.heading_tolerance
                    else 0.0
                )
                self.phase = SpinPhase.ALIGN
            else:
                cmd[2] = self.turn_speed if remaining > math.radians(15) else 0.55
                return cmd
        if self.phase is SpinPhase.ALIGN:
            if self._align_dir == 0.0 and abs(heading_error) > self.heading_tolerance:
                self._align_dir = math.copysign(1.0, heading_error)
            elif self._align_dir != 0.0 and heading_error * self._align_dir <= -self.align_lead:
                self._align_dir = 0.0
            if self._align_dir != 0.0:
                self.stable_at = None
                cmd[2] = math.copysign(0.55, self._align_dir)
                return cmd
            if abs(yaw_rate) > self.settled_speed:
                self.stable_at = None
                return cmd
            if self.stable_at is None:
                self.stable_at = t
            if t - self.stable_at < self.hold_s:
                return cmd
            self.reverse_at = t
            self.reverse_entry_error_rad = heading_error
            self.phase = SpinPhase.REVERSE
        if self.phase is SpinPhase.REVERSE:
            assert self.reverse_at is not None
            reverse_elapsed = t - self.reverse_at
            if reverse_elapsed >= self.reverse_duration:
                self.phase = SpinPhase.DONE
            else:
                # Ease into translation while the policy takes up the new gait.
                cmd[0] = self.reverse_speed * min(1.0, reverse_elapsed / 0.50)
                cmd[2] = np.clip(heading_kp * heading_error, -self.turn_speed, self.turn_speed)
        return cmd
