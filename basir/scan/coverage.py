"""Where to point next while scanning the room (docs/57): for a person with the phone now, for a robot later.

It must keep working when the live tracker is lost, so headings come from the phone's own sensors: the gyroscope's
orientation (`rotation`) gives where the camera looks, the accelerometer's gravity gives which way is up. The
tracker's position, when it has one, adds the places walked. From these:

- headings: 12 sectors of 30 degrees around the up axis, seen while the camera looks roughly level;
- the floor and the ceiling: seen when the camera points 35 degrees or more down / up;
- places: 0.5 m cells of the floor the camera stood over (tracked frames only);
- pace: turning faster than 60 deg/s or moving faster than 0.6 m/s smears the pictures.

`hint()` says the one thing to do next, most important first: slow down → turn back to where tracking was lost →
turn toward the nearest unseen heading → point at the floor → (the ceiling) → walk into the room → tap Done. Its
`turn_deg` is signed, positive = turn right (clockwise seen from above), so a robot can turn by it directly.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise
import math
from typing import Any

import numpy as np

from basir.estimate.imu import DEVICE_TO_CAMERA, quaternion_matrix

SECTORS = 12
SECTOR_DEG = 360 / SECTORS
LOOK_DOWN_DEG = 35.0  # pitch below -this: the floor; above +this: the ceiling
MAX_TURN_DEG_S = 60.0
MAX_SPEED_M_S = 0.6
PACE_WINDOW_S = 0.5
CELL_M = 0.5
LOST_AFTER_S = 1.0  # tracking lost this long before "turn back" is said (a blink is not worth a word)
COVERED = 0.9  # share of the coverage at which Done is suggested
FLOOR_SHARE = 0.2  # the floor's part of the coverage; the headings have the rest


@dataclass
class Look:
    t: float
    yaw: float  # degrees, counter-clockwise from the first frame's heading seen from above
    pitch: float  # degrees, + up


def _wrap(deg: float) -> float:
    return (deg + 180.0) % 360.0 - 180.0


class ScanCoverage:
    def __init__(self) -> None:
        self.up: np.ndarray | None = None  # gravity up in the phone's reference frame (smoothed)
        self.east: np.ndarray | None = None  # the first heading, horizontal: yaw 0
        self.looks: deque[Look] = deque(maxlen=64)
        self.positions: deque[tuple[float, np.ndarray]] = deque(maxlen=32)
        self.sectors = [False] * SECTORS
        self.floor = self.ceiling = False
        self.cells: set[tuple[int, int]] = set()
        self.last_tracked_yaw: float | None = None
        self.lost_since: float | None = None
        self.frames = 0
        self.last_t = 0.0  # the latest frame's time (phone clock): what a robot's hint request is answered at

    # ---- feeding --------------------------------------------------------------------------------------------------

    def look(self, t: float, rotation: Sequence[float] | None, gravity: Sequence[float] | None) -> Look | None:
        """A frame's sensors: `rotation` the device quaternion [x, y, z, w], `gravity` up in camera axes."""
        self.frames += 1
        self.last_t = t
        if rotation is None or gravity is None:
            return None
        cam = quaternion_matrix(rotation) @ DEVICE_TO_CAMERA  # camera axes in the phone's reference frame
        g = np.asarray(gravity, np.float64)
        if np.linalg.norm(g) < 1e-6:
            return None
        up_now = cam @ (g / np.linalg.norm(g))
        self.up = up_now if self.up is None else self.up * 0.9 + up_now * 0.1
        self.up /= np.linalg.norm(self.up)
        forward = cam[:, 2]
        pitch = math.degrees(math.asin(float(np.clip(forward @ self.up, -1, 1))))
        flat = forward - (forward @ self.up) * self.up
        if np.linalg.norm(flat) < 0.2:  # looking straight down or up: no heading
            yaw = self.looks[-1].yaw if self.looks else 0.0
        else:
            flat /= np.linalg.norm(flat)
            if self.east is None:
                self.east = flat
            east = self.east - (self.east @ self.up) * self.up
            east /= np.linalg.norm(east)
            yaw = math.degrees(math.atan2(float(np.cross(east, flat) @ self.up), float(east @ flat)))
        seen = Look(t, yaw, pitch)
        self.looks.append(seen)
        if pitch <= -LOOK_DOWN_DEG:
            self.floor = True
        elif pitch >= LOOK_DOWN_DEG:
            self.ceiling = True
        elif not self.too_fast(t):  # a blurred sweep does not count as seen
            self.sectors[int((yaw % 360) // SECTOR_DEG) % SECTORS] = True  # -1e-15 % 360 == 360.0
        return seen

    def tracked(
        self, t: float, position: Sequence[float] | np.ndarray | None, up: Sequence[float] | None = None
    ) -> None:
        """The live tracker's state at `t`: its camera position (world, metres) or None when lost."""
        if position is None:
            if self.lost_since is None:
                self.lost_since = t
            return
        self.lost_since = None
        if self.looks:
            self.last_tracked_yaw = self.looks[-1].yaw
        p = np.asarray(position, np.float64)
        self.positions.append((t, p))
        u = np.asarray(up if up is not None else (0.0, 1.0, 0.0), np.float64)
        u /= np.linalg.norm(u)
        a = np.cross(u, [1.0, 0.0, 0.0]) if abs(u[0]) < 0.9 else np.cross(u, [0.0, 0.0, 1.0])
        a /= np.linalg.norm(a)
        b = np.cross(u, a)
        self.cells.add((math.floor(p @ a / CELL_M), math.floor(p @ b / CELL_M)))

    # ---- reading --------------------------------------------------------------------------------------------------

    def turn_rate(self, now: float) -> float:
        recent = [s for s in self.looks if now - s.t <= PACE_WINDOW_S]
        if len(recent) < 2 or recent[-1].t - recent[0].t < 0.1:
            return 0.0
        turned = sum(abs(_wrap(b.yaw - a.yaw)) + abs(b.pitch - a.pitch) for a, b in pairwise(recent))
        return turned / (recent[-1].t - recent[0].t)

    def speed(self, now: float) -> float:
        recent = [(t, p) for t, p in self.positions if now - t <= PACE_WINDOW_S * 2]
        if len(recent) < 2 or recent[-1][0] - recent[0][0] < 0.2:
            return 0.0
        return float(np.linalg.norm(recent[-1][1] - recent[0][1]) / (recent[-1][0] - recent[0][0]))

    def too_fast(self, now: float) -> bool:
        return self.turn_rate(now) > MAX_TURN_DEG_S or self.speed(now) > MAX_SPEED_M_S

    def covered(self) -> float:
        return (1 - FLOOR_SHARE) * sum(self.sectors) / SECTORS + FLOOR_SHARE * self.floor

    def hint(self, now: float | None = None) -> dict[str, Any]:
        """{"type": "scan_hint", "key", "say", "turn_deg" (+ right, None = no turn), "covered" 0..1, "ready",
        "sectors" (12, counter-clockwise from the first heading), "yaw", "floor", "ceiling", "places"}: the one thing
        to do next."""
        now = self.last_t if now is None else now
        yaw = self.looks[-1].yaw if self.looks else None
        key, say, turn = "start", "Turn slowly on the spot, all the way round.", None
        if not self.looks:
            if self.frames > 30:
                key, say = "no_sensors", "Turn slowly all the way round (motion sensors are off: I cannot follow)."
        elif self.too_fast(now):
            key, say = "slow", "Slow down: move the camera slowly."
        elif (
            self.lost_since is not None and now - self.lost_since >= LOST_AFTER_S and self.last_tracked_yaw is not None
        ):
            key, say = "lost", "I lost my place: turn back slowly to where you were."
            turn = -_wrap(self.last_tracked_yaw - yaw) if yaw is not None else None
        elif not all(self.sectors) and yaw is not None:
            target = self._nearest_unseen(yaw)
            turn = round(-_wrap(target - yaw))
            key, say = "turn", f"Turn slowly to the {'right' if turn > 0 else 'left'}."
            if abs(turn) < SECTOR_DEG / 2:
                key, say = "hold", "Keep turning slowly."
        elif not self.floor:
            key, say = "floor", "Point the camera down at the floor for a moment."
        elif not self.ceiling:
            key, say = "ceiling", "Now point it up at the ceiling for a moment."
        elif len(self.cells) < 2 and self.positions:
            key, say = "walk", "Walk a few steps into the room and look around again."
        else:
            key, say = "done", "The room looks covered: tap Done."
        covered = self.covered()
        return {
            "type": "scan_hint",
            "key": key,
            "say": say,
            "turn_deg": None if turn is None else round(turn),
            "covered": round(covered, 2),
            "ready": covered >= COVERED,  # the phone lights Done up
            "sectors": list(self.sectors),
            "yaw": None if yaw is None else round(yaw),  # where the camera looks now, in the sectors' degrees
            "floor": self.floor,
            "ceiling": self.ceiling,
            "places": len(self.cells),
        }

    def _nearest_unseen(self, yaw: float) -> float:
        centres = [(i + 0.5) * SECTOR_DEG for i, seen in enumerate(self.sectors) if not seen]
        return min(centres, key=lambda c: abs(_wrap(c - yaw)))
