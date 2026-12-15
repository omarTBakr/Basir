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


# docs/55: how far the phone moved while tracking was lost
SPEED_WINDOW_S = 1.0  # the walking speed at the drop: from the tracked positions of the last second
MAX_SPEED_M_S = 2.0  # faster than a walk is a tracking jump, not motion
FORGET_S = 1.0  # speed is forgotten over about a second, so the accelerometer's bias cannot build up
MAX_GAP_M = 1.0  # never guess further than this: a long gap's guess is a wall's width wrong anyway


class GapMotion:
    """How far the phone moved since its last tracked frame, for the next segment's anchor (docs/55).

    A new segment used to be anchored where the phone last had a pose: on the 2026-12-15 realme walk its merge then
    moved it 0.27 m, and earlier walks 0.33 to 1.04 m. The guess starts from the walking speed at the drop (the
    tracked positions of the last second) and follows the phone's acceleration (gravity removed, turned into the
    session's axes by the gyroscope), forgetting speed over FORGET_S: double-integrated phone accelerometers drift
    within seconds, so the guess is only for short gaps, and capped at MAX_GAP_M.

        motion.tracked(t, position)          # every tracked frame, session coordinates
        motion.lost(t, accel_session)        # every frame while lost (and the new segment's first), or None
        offset = motion.offset()             # metres to add to the last tracked position
    """

    def __init__(self) -> None:
        self._track: list[tuple[float, np.ndarray]] = []
        self._velocity: np.ndarray | None = None  # None until the first lost frame after a tracked one
        self._offset = np.zeros(3)
        self._t: float | None = None
        self.accelerometer = False  # the guess used the phone's acceleration, not only the speed at the drop

    def tracked(self, t: float, position: Sequence[float]) -> None:
        self._track = [(s, p) for s, p in self._track if t - s <= SPEED_WINDOW_S and s < t]
        self._track.append((t, np.asarray(position, dtype=np.float64)[:3].copy()))
        self._velocity, self._offset, self._t, self.accelerometer = None, np.zeros(3), t, False

    def speed_at_drop(self) -> np.ndarray:
        if len(self._track) < 2:
            return np.zeros(3)
        (t0, p0), (t1, p1) = self._track[0], self._track[-1]
        if t1 - t0 < 0.1:
            return np.zeros(3)
        v = (p1 - p0) / (t1 - t0)
        speed = float(np.linalg.norm(v))
        return v if speed <= MAX_SPEED_M_S else v * (MAX_SPEED_M_S / speed)

    def lost(self, t: float, accel: Sequence[float] | None) -> None:
        if self._t is None:
            return
        dt = t - self._t
        self._t = t
        if not 0.0 < dt < 5.0:  # a clock jump or a pause: no motion known
            return
        if self._velocity is None:
            self._velocity = self.speed_at_drop()
        if accel is not None:
            a = np.asarray(accel, dtype=np.float64)
            if np.all(np.isfinite(a)):
                self._velocity = self._velocity + a * dt
                self.accelerometer = True
        decay = float(np.exp(-dt / FORGET_S))
        self._offset = self._offset + self._velocity * FORGET_S * (1.0 - decay)
        self._velocity = self._velocity * decay

    def offset(self) -> np.ndarray:
        size = float(np.linalg.norm(self._offset))
        if not np.isfinite(size):
            return np.zeros(3)
        return self._offset if size <= MAX_GAP_M else self._offset * (MAX_GAP_M / size)
