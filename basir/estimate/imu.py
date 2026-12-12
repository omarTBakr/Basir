"""How the phone turned while tracking was lost, from its own sensors (docs/32).

A colour-only phone's tracker starts a new segment when it loses its place, and the new segment's origin has to be
guessed. The guess used to assume the phone neither moved nor turned during the gap; on the 2026-12-10 realme walk the
same object then landed a median 3.2 m apart in two segments, and the bearings to it disagreed by 114 degrees. The
turn is what the phone measures well: its gyroscope (`rotation`, a quaternion of the device's screen axes in a
reference frame of its own) gives the rotation between the last tracked frame and the new one, and gravity alone at
least fixes the tilt.

    turn = camera_turn(q_last, q_now)        # camera_now in camera_last axes (3x3)
    R = level(R_guess, gravity_cam, up)      # R_guess turned so gravity matches the world's up
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

# device (screen) axes: x right, y up, z out of the screen -> OpenCV camera: x right, y down, z out of the back
DEVICE_TO_CAMERA = np.diag([1.0, -1.0, -1.0])


def quaternion_matrix(q: Sequence[float]) -> np.ndarray:
    """3x3 rotation of a unit quaternion [x, y, z, w]."""
    x, y, z, w = (float(v) for v in q)
    n = x * x + y * y + z * z + w * w
    if n < 1e-12:
        return np.eye(3)
    s = 2.0 / n
    return np.array(
        [
            [1 - s * (y * y + z * z), s * (x * y - z * w), s * (x * z + y * w)],
            [s * (x * y + z * w), 1 - s * (x * x + z * z), s * (y * z - x * w)],
            [s * (x * z - y * w), s * (y * z + x * w), 1 - s * (x * x + y * y)],
        ]
    )


def camera_turn(q_before: Sequence[float], q_after: Sequence[float]) -> np.ndarray:
    """The later camera's rotation in the earlier camera's axes (OpenCV), from two device quaternions."""
    before = quaternion_matrix(q_before) @ DEVICE_TO_CAMERA
    after = quaternion_matrix(q_after) @ DEVICE_TO_CAMERA
    return before.T @ after


def _align(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The smallest rotation taking unit vector `a` onto unit vector `b`."""
    v = np.cross(a, b)
    c = float(np.dot(a, b))
    if c < -0.999999:  # opposite: turn half way round any axis perpendicular to a
        axis = np.cross(a, [1.0, 0.0, 0.0])
        if np.linalg.norm(axis) < 1e-6:
            axis = np.cross(a, [0.0, 1.0, 0.0])
        axis /= np.linalg.norm(axis)
        return 2.0 * np.outer(axis, axis) - np.eye(3)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx / (1.0 + c)


def level(R_world_cam: np.ndarray, gravity_cam: Sequence[float], up_world: Sequence[float]) -> np.ndarray:
    """`R_world_cam` turned (about the smallest axis) so the camera's measured up points along the world's up:
    tilt and roll come from the accelerometer, the heading is kept."""
    g = np.asarray(gravity_cam, dtype=np.float64)
    u = np.asarray(up_world, dtype=np.float64)
    if np.linalg.norm(g) < 1e-9 or np.linalg.norm(u) < 1e-9:
        return R_world_cam
    g_world = R_world_cam @ (g / np.linalg.norm(g))
    return _align(g_world, u / np.linalg.norm(u)) @ R_world_cam
