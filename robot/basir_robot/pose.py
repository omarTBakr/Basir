"""Where the robot's camera is: T_map_cam for each frame, from the robot's LiDAR map (docs/59).

The robot knows its pose far better than a phone does: slam_toolbox keeps the robot in the LiDAR map (ROS frame
`map`, z up, x forward), and the camera's place on the robot (mast height, pan/tilt angles) is fixed by the robot's
URDF. Basir wants the camera's pose in OpenCV camera axes (x right, y down, z forward); `ros_to_camera` turns a ROS
camera link (x forward, y left, z up) into those axes, and frames carry `up = [0, 0, 1]` because the map's up is z.

Sources:
- `NoPose`: colour-only, as a phone without AR (the server tracks the camera itself). The client runs like this on
  the laptop with the Lyra before the robot exists.
- `FixedPose`: a camera that does not move (a bench test of the robot's server path).
- `TfPose` (basir_robot.ros_pose): the ROS 2 transform map -> camera_link, from the robot or the Gazebo simulator.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

MAP_UP = [0.0, 0.0, 1.0]  # ROS REP 103: z up

# A ROS camera link (x forward, y left, z up) -> OpenCV camera axes (x right, y down, z forward)
ROS_LINK_FROM_OPTICAL = np.array(
    [
        [0.0, 0.0, 1.0, 0.0],
        [-1.0, 0.0, 0.0, 0.0],
        [0.0, -1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
)


@dataclass(frozen=True)
class Located:
    """A camera pose for one frame: T_world_cam (OpenCV axes), the world's name and up axis, and its age."""

    pose: np.ndarray
    world: str
    up: list[float]
    age_s: float = 0.0

    def row_major(self) -> list[float]:
        return [float(v) for v in self.pose.reshape(16)]


class PoseSource(Protocol):
    def locate(self, taken: float) -> Located | None:
        """The camera's pose at monotonic time `taken`, or None when it is unknown (lost, not started)."""
        ...

    def status(self) -> dict[str, object]: ...


def ros_to_camera(t_map_link: np.ndarray) -> np.ndarray:
    """T_map_link of a ROS camera link -> T_map_cam in OpenCV camera axes."""
    return np.asarray(t_map_link, dtype=np.float64) @ ROS_LINK_FROM_OPTICAL


def transform(x: float, y: float, z: float, qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    """A 4x4 from a translation and a unit quaternion (the shape of a ROS TransformStamped)."""
    n = np.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if n == 0:
        raise ValueError("zero quaternion")
    qx, qy, qz, qw = qx / n, qy / n, qz / n, qw / n
    m = np.eye(4)
    m[:3, :3] = [
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
        [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
        [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
    ]
    m[:3, 3] = [x, y, z]
    return m


def gravity_in_camera(pose: np.ndarray, up: list[float] = MAP_UP) -> list[float]:
    """The world's up in the camera's axes: what a phone's accelerometer reports, here from the map pose."""
    r = np.asarray(pose, dtype=np.float64)[:3, :3]
    g = r.T @ np.asarray(up, dtype=np.float64)
    return [float(v) for v in g / np.linalg.norm(g)]


class NoPose:
    """No pose: frames go colour-only and the server tracks the camera (the phone's path)."""

    def locate(self, taken: float) -> Located | None:
        return None

    def status(self) -> dict[str, object]:
        return {"source": "none"}


class FixedPose:
    """A camera standing still at `t_map_link` (a ROS camera link pose) in world `world`."""

    def __init__(self, t_map_link: np.ndarray, world: str = "robot-map") -> None:
        self.located = Located(ros_to_camera(t_map_link), world, MAP_UP)

    def locate(self, taken: float) -> Located | None:
        return self.located

    def status(self) -> dict[str, object]:
        return {"source": "fixed", "world": self.located.world}


def project_scan(
    ranges: np.ndarray,
    angle_min: float,
    angle_increment: float,
    t_cam_laser: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    width: int,
    height: int,
) -> np.ndarray:
    """A LiDAR scan projected into the camera image, for the depth-scale measurement (docs/61): N x 3 of (u, v, z), z
    the distance along the camera's forward axis. `t_cam_laser` maps laser_link points into camera_link (both ROS
    axes: x forward, y left, z up). Only points in front of the camera and inside the image are kept."""
    r = np.asarray(ranges, dtype=np.float64)
    a = angle_min + angle_increment * np.arange(len(r))
    ok = np.isfinite(r) & (r > 0.05)
    laser = np.stack([r[ok] * np.cos(a[ok]), r[ok] * np.sin(a[ok]), np.zeros(int(ok.sum()))], axis=-1)
    link = laser @ t_cam_laser[:3, :3].T + t_cam_laser[:3, 3]
    x_cv, y_cv, z_cv = -link[:, 1], -link[:, 2], link[:, 0]
    front = z_cv > 0.2
    u = fx * x_cv[front] / z_cv[front] + cx
    v = fy * y_cv[front] / z_cv[front] + cy
    z = z_cv[front]
    inside = (u >= 0) & (u < width) & (v >= 0) & (v < height)
    return np.stack([u[inside], v[inside], z[inside]], axis=-1)
