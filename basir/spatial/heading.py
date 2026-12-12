"""The exact direction to move, defined once (docs/39): the phone's arrow, its four coarse arrows, the voice and the
robot feed all come from one `Heading`.

Frame:
- `world_yaw_deg` is the direction to move, measured in the world's floor plane: the plane at right angles to `up`
  (`floor_axes(up)` gives its axes e1, e2). 0° = e1, +90° = e2, counter-clockwise seen from above.
- `relative_deg` is the same direction measured from where the camera faces (its +z, or the top of the image when
  it points at the floor), + = to the right (clockwise seen from above), wrapped to [-180, 180).
- Positions are world metres in the session's world (`world`); times are the ingest clock's seconds.

What it aims at: the pure-pursuit point `LOOKAHEAD_M` along the walked path (`lookahead_point`), or the object
itself when it is nearer than that, so the angle turns the user smoothly onto the path and never jumps at corners.

`uncertainty_deg`: how far off the angle may be, the sum of three parts:
- the recent camera checks' error (the box centre's ray against the pose's bearing; median of the last ones);
- gyroscope drift since the last camera pose (`GYRO_DRIFT_DEG_S` per second);
- the user's possible walk since the last camera pose, seen from the target: atan(walked / distance).
It is a guide for how much to trust the arrow; it never hides the arrow.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
import math
import statistics
from typing import Any, Literal

import numpy as np

from basir.spatial.directions import directions
from basir.spatial.navigation import floor_axes, lookahead_point
from basir.spatial.validate import wrap

PoseSource = Literal["camera", "gyro"]

LOOKAHEAD_M = 1.0
DEFAULT_ERROR_DEG = 5.0  # before any camera check
GYRO_DRIFT_DEG_S = 0.5  # phone gyroscope, integrated without the camera
WALK_M_S = 0.6  # slow indoor walking, when no step count is known
MAX_UNCERTAINTY_DEG = 90.0
CHECKS_KEPT = 9
FRAME = "world floor plane: yaw 0 = floor_axes(up)[0], +90 = floor_axes(up)[1]; relative + = right; degrees, metres"


@dataclass(frozen=True)
class Heading:
    world_yaw_deg: float
    relative_deg: float
    distance_m: float  # to the object, along the floor
    uncertainty_deg: float
    waypoint: list[float]  # the point the angle aims at (world xyz)
    source: PoseSource
    pose_age_s: float  # since the last camera pose
    t: float
    world: str
    seq: int | None = None  # the frame it was computed for (the phone matches its own yaw to it)
    path: list[list[float]] = field(default_factory=list)
    frame: str = FRAME

    def as_dict(self) -> dict[str, Any]:
        out = asdict(self)
        for k in ("world_yaw_deg", "relative_deg", "uncertainty_deg"):
            out[k] = round(out[k], 2)
        out["distance_m"] = round(out["distance_m"], 3)
        out["pose_age_s"] = round(out["pose_age_s"], 3)
        return out


def floor_yaw(direction: np.ndarray, up: Sequence[float]) -> float:
    """Yaw (degrees) of a world direction in the floor plane, as in the module docstring."""
    e1, e2, _ = floor_axes(up)
    return math.degrees(math.atan2(float(direction @ e2), float(direction @ e1)))


def aim_point(
    target: np.ndarray, here: np.ndarray, up: Sequence[float], path: list[np.ndarray] | None, ahead_m: float
) -> np.ndarray:
    """Where the arrow points: along the path `ahead_m`, or straight at the target when it is nearer than that."""
    u = np.asarray(up, np.float64)
    u = u / np.linalg.norm(u)
    flat = target - here
    flat = flat - (flat @ u) * u
    if path is None or len(path) < 2 or float(np.linalg.norm(flat)) <= ahead_m:
        return np.asarray(target, np.float64)
    return lookahead_point(path, here, u, ahead_m)


@dataclass
class Uncertainty:
    """Keeps what `uncertainty_deg` is made of, per guidance session."""

    checks: deque[float] = field(default_factory=lambda: deque(maxlen=CHECKS_KEPT))
    last_camera_t: float | None = None
    walked_m: float | None = None  # since the last camera pose, when the phone counts steps

    def camera_pose(self, t: float) -> None:
        self.last_camera_t = t
        self.walked_m = 0.0

    def checked(self, error_deg: float) -> None:
        self.checks.append(abs(error_deg))

    def degrees(self, t: float, distance_m: float) -> float:
        base = statistics.median(self.checks) if self.checks else DEFAULT_ERROR_DEG
        age = 0.0 if self.last_camera_t is None else max(0.0, t - self.last_camera_t)
        drift = GYRO_DRIFT_DEG_S * age
        walked = self.walked_m if self.walked_m else WALK_M_S * age
        walk = math.degrees(math.atan2(walked, max(distance_m, 0.3))) if age > 0 else 0.0
        return min(MAX_UNCERTAINTY_DEG, base + drift + walk)


def heading(
    target: Sequence[float] | np.ndarray,
    T_world_cam: np.ndarray,
    up: Sequence[float],
    *,
    t: float,
    world: str,
    source: PoseSource,
    uncertainty: Uncertainty,
    path: list[np.ndarray] | None = None,
    seq: int | None = None,
    ahead_m: float = LOOKAHEAD_M,
) -> Heading:
    pose = np.asarray(T_world_cam, np.float64)
    target_xyz = np.asarray(target, np.float64)
    here = pose[:3, 3]
    if source == "camera":
        uncertainty.camera_pose(t)
    aim = aim_point(target_xyz, here, up, path, ahead_m)
    rel = directions(aim, pose, up).bearing_deg
    to_object = directions(target_xyz, pose, up).distance_m
    move = aim - here
    age = 0.0 if uncertainty.last_camera_t is None else max(0.0, t - uncertainty.last_camera_t)
    return Heading(
        world_yaw_deg=wrap(floor_yaw(move, up)),
        relative_deg=wrap(rel),
        distance_m=to_object,
        uncertainty_deg=uncertainty.degrees(t, to_object),
        waypoint=[round(float(v), 3) for v in aim],
        source=source,
        pose_age_s=age,
        t=t,
        world=world,
        seq=seq,
        path=[[round(float(v), 3) for v in p] for p in path] if path is not None else [],
    )
