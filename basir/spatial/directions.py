"""How to get to a remembered object from where the phone is now.

The bearing is measured in the plane perpendicular to the world's up axis (gravity), between where the
phone points and where the object is: positive to the right. Height is along up, relative to the phone.

    d = directions(target_xyz, T_world_cam_now, up=(0, 0, 1))
    d.text  # "at 4 o'clock, to your right, about 3 steps away (2.3 m), lower than your phone"

Directions are said as a clock face (12 = straight ahead, 3 = right, 6 = behind, 9 = left) and as steps, which a
blind user can follow more easily than degrees (docs/46).

`text` is English; the Ask LLM gets the numbers too and says them in the question's language.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
import math
from typing import Any

import numpy as np

AHEAD_DEG = 20.0  # within this of straight ahead: "straight ahead"
BEHIND_DEG = 160.0
SAME_HEIGHT_M = 0.25
FLOOR_BELOW_M = 0.9  # this far below a hand-held phone is near the floor
MIN_HORIZONTAL = 0.2  # forward axis this close to vertical (phone pointing at the floor): use the image's up
POSE_MAX_AGE_S = 30.0  # an older "current" pose is not where the user is any more
STEP_M = 0.7  # one walking step, for "about 3 steps away"


@dataclass(frozen=True)
class CurrentPose:
    """Where a phone is now: its latest streamed pose, in the world of its session."""

    device: str
    session: str
    pose: np.ndarray  # T_world_cam, 4x4
    wall: float  # server receipt time
    up: tuple[float, ...]
    world: str  # directions only to objects seen in the same world


@dataclass(frozen=True)
class Direction:
    bearing_deg: float  # + right, - left, 0 ahead
    distance_m: float  # horizontal
    height_m: float  # + above the phone, - below
    text: str

    @property
    def clock(self) -> int:
        return clock_hour(self.bearing_deg)

    @property
    def steps(self) -> int:
        return steps(self.distance_m)

    def as_dict(self) -> dict[str, Any]:
        out = {k: round(v, 2) if isinstance(v, float) else v for k, v in asdict(self).items()}
        return out | {"clock": self.clock, "steps": self.steps}


def clock_hour(bearing: float) -> int:
    """The clock-face hour of a bearing (+ right): 0° -> 12, 90° -> 3, 180° -> 6, -90° -> 9."""
    hour = round(bearing / 30.0) % 12
    return 12 if hour == 0 else hour


def steps(distance: float) -> int:
    return max(1, round(distance / STEP_M))


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else v


def _flat(v: np.ndarray, up: np.ndarray) -> np.ndarray:
    return v - float(np.dot(v, up)) * up


def directions(target: Sequence[float] | np.ndarray, T_world_cam: np.ndarray, up: Sequence[float]) -> Direction:
    u = _unit(np.asarray(up, dtype=np.float64))
    pose = np.asarray(T_world_cam, dtype=np.float64)
    rotation, camera = pose[:3, :3], pose[:3, 3]
    forward = _flat(rotation[:, 2], u)  # OpenCV camera: +z forward
    if np.linalg.norm(forward) < MIN_HORIZONTAL:
        # Pointing at the floor, the top of the image (-y) points the way the user faces; at the ceiling, +y does.
        looking_down = float(np.dot(rotation[:, 2], u)) < 0
        forward = _flat(-rotation[:, 1] if looking_down else rotation[:, 1], u)
    forward = _unit(forward)
    right = np.cross(forward, u)
    offset = np.asarray(target, dtype=np.float64) - camera
    flat = _flat(offset, u)
    bearing = math.degrees(math.atan2(float(np.dot(flat, right)), float(np.dot(flat, forward))))
    distance = float(np.linalg.norm(flat))
    height = float(np.dot(offset, u))
    return Direction(bearing, distance, height, describe(bearing, distance, height))


def describe(bearing: float, distance: float, height: float) -> str:
    if distance < 0.4:
        where = "right next to you"
    elif abs(bearing) <= AHEAD_DEG:
        where = "straight ahead, at 12 o'clock"
    elif abs(bearing) >= BEHIND_DEG:
        where = "behind you, at 6 o'clock"
    else:
        side = "right" if bearing > 0 else "left"
        where = f"at {clock_hour(bearing)} o'clock, to your {side}"
    parts = [where]
    if distance >= 0.4:
        n = steps(distance)
        metres = f"{distance:.1f} m" if distance < 3 else f"{round(distance)} m"
        parts.append(f"about {n} step{'s' if n > 1 else ''} away ({metres})")
    if height <= -FLOOR_BELOW_M:
        parts.append("near the floor")
    elif height < -SAME_HEIGHT_M:
        parts.append("lower than your phone")
    elif height > SAME_HEIGHT_M:
        parts.append("higher than your phone")
    else:
        parts.append("at about the height of your phone")
    return ", ".join(parts)
