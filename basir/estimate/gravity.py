"""The world's up axis for a colour-only session, from the phone's accelerometer (docs/32).

Without it the tracker's world is the first camera and "up" is assumed to be that camera's -y: right only if the
phone was held perfectly level when streaming started. Tilted 30 degrees, every bearing, distance and the floor map
would be tilted 30 degrees too. Each frame's gravity reading (up, in camera axes) is turned into the tracker's world
by the frame's pose; their mean is the world up. It is frozen, so later tracker drift cannot tilt it again, once the
mean of the last `settle` readings lies within `agree_deg` of the mean of the `settle` before them (a hand-held phone
jitters by several degrees per reading, but its mean settles), or after `freeze_after` readings in any case.
"""

from __future__ import annotations

import math

import numpy as np

MAX_OFF_DEG = 20.0  # a reading this far from the current mean is a jolt, not gravity


def _unit(v: np.ndarray) -> np.ndarray | None:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else None


def _angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    return math.degrees(math.acos(float(np.clip(np.dot(a, b), -1.0, 1.0))))


class GravityUp:
    """Collects gravity readings of one tracking segment; `up` is None until there is one."""

    def __init__(self, settle: int = 20, agree_deg: float = 4.0, freeze_after: int = 60) -> None:
        self.settle, self.agree_deg, self.freeze_after = settle, agree_deg, freeze_after
        self._readings: list[np.ndarray] = []
        self.frozen: tuple[float, float, float] | None = None

    def add(self, T_world_cam: np.ndarray, gravity_cam: list[float] | tuple[float, ...]) -> None:
        if self.frozen is not None:
            return
        g = _unit(np.asarray(gravity_cam, dtype=np.float64))
        if g is None:
            return
        world = np.asarray(T_world_cam, dtype=np.float64)[:3, :3] @ g
        mean = self._mean()
        if mean is not None and len(self._readings) >= 5 and _angle_deg(world, mean) > MAX_OFF_DEG:
            return
        self._readings.append(world)
        n = len(self._readings)
        settled = False
        if n >= 2 * self.settle:
            recent = _unit(np.sum(self._readings[-self.settle :], axis=0))
            before = _unit(np.sum(self._readings[-2 * self.settle : -self.settle], axis=0))
            settled = recent is not None and before is not None and _angle_deg(recent, before) <= self.agree_deg
        if settled or n >= self.freeze_after:
            mean = self._mean()
            if mean is not None:
                self.frozen = (float(mean[0]), float(mean[1]), float(mean[2]))

    def _mean(self) -> np.ndarray | None:
        return _unit(np.sum(self._readings, axis=0)) if self._readings else None

    @property
    def up(self) -> tuple[float, float, float] | None:
        if self.frozen is not None:
            return self.frozen
        mean = self._mean()
        return None if mean is None else (float(mean[0]), float(mean[1]), float(mean[2]))
