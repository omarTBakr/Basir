"""Is a direction right? Check it against the picture: where the object sits in the frame is its true bearing.

The pose gives a bearing to the remembered 3D point; the detector's box in the same frame gives the bearing the
camera actually sees, with no pose involved except the camera's own tilt. Their difference is the direction's
error, and the arrow each one picks says whether the user was sent the right way (docs/38).

    seen = pixel_bearing(box, K, T_world_cam, up)          # degrees, + right
    v = validate(target_xyz, box, K, T_world_cam, up)       # pose vs picture, arrow_ok
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any, Literal

import numpy as np

from basir.spatial.directions import directions

Action = Literal["forward", "left", "right", "back"]
FORWARD_DEG = 30.0  # |bearing| up to this: walk forward (basir.guidance.session uses the same edges)
BACK_DEG = 135.0  # beyond this: turn around


def action_for(bearing_deg: float) -> Action:
    """The one action a bearing calls for: forward, turn left, turn right, or turn around ("back")."""
    if abs(bearing_deg) <= FORWARD_DEG:
        return "forward"
    if abs(bearing_deg) > BACK_DEG:
        return "back"
    return "right" if bearing_deg > 0 else "left"


def box_ray(box: Sequence[float], K: np.ndarray, T_world_cam: np.ndarray) -> np.ndarray:
    """World direction (unit) of the ray through the box centre."""
    u, v = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    ray_cam = np.linalg.inv(np.asarray(K, np.float64)) @ np.array([u, v, 1.0])
    ray = np.asarray(T_world_cam, np.float64)[:3, :3] @ ray_cam
    return ray / np.linalg.norm(ray)


def pixel_bearing(box: Sequence[float], K: np.ndarray, T_world_cam: np.ndarray, up: Sequence[float]) -> float:
    """Bearing (degrees, + right) of the box centre as the camera sees it, in the floor plane."""
    pose = np.asarray(T_world_cam, np.float64)
    point = pose[:3, 3] + box_ray(box, K, pose)
    return directions(point, pose, up).bearing_deg


def wrap(deg: float) -> float:
    return (deg + 180.0) % 360.0 - 180.0


@dataclass(frozen=True)
class Validation:
    pose_bearing_deg: float  # from the pose and the remembered point: what guidance would say
    seen_bearing_deg: float  # from the picture: where it really is
    error_deg: float  # pose - seen, wrapped to [-180, 180)
    pose_action: Action
    seen_action: Action

    @property
    def arrow_ok(self) -> bool:
        return self.pose_action == self.seen_action

    @property
    def wrong_side(self) -> bool:
        """The worst mistake: left for right, or forward for turn around."""
        return {self.pose_action, self.seen_action} in ({"left", "right"}, {"forward", "back"})

    def as_dict(self) -> dict[str, Any]:
        out = {k: round(v, 1) if isinstance(v, float) else v for k, v in asdict(self).items()}
        return out | {"arrow_ok": self.arrow_ok, "wrong_side": self.wrong_side}


def validate(
    target_xyz: Sequence[float] | np.ndarray,
    box: Sequence[float],
    K: np.ndarray,
    T_world_cam: np.ndarray,
    up: Sequence[float],
) -> Validation:
    pose_b = directions(target_xyz, T_world_cam, up).bearing_deg
    seen_b = pixel_bearing(box, K, T_world_cam, up)
    return Validation(pose_b, seen_b, wrap(pose_b - seen_b), action_for(pose_b), action_for(seen_b))
