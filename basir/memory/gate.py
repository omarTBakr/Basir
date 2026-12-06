"""Which streamed frames become keyframe candidates, before any GPU work.

A frame is a candidate when enough time passed since the last one (colour only: no pose), or the
camera moved or turned enough (with a pose, via the live map's `KeyframeGate`), never more than
`max_per_s` per phone, and only if it is sharp. Sharpness is the variance of the Laplacian of a small
grey copy (motion blur flattens edges), but its scale depends on the scene's texture and the camera
(TUM fr1_room: median ~1700; a realme colour stream: ~400), so a frame is dropped when it scores below
`blur_ratio` times the median of that phone's recent measured frames, or below the absolute floor
`blur_min` (a frame of nothing). On fr1_room a ratio of 0.5 drops ~6 % of frames, the visibly smeared ones.
The worker then embeds the candidate, and
`Novelty` keeps it only if it differs enough from the phone's last stored keyframe.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np

from basir.spatial.live_map import KeyframeGate

SHARPNESS_WIDTH = 160  # px: blur is measured on a copy this wide (fast, and stable across sizes)
SHARPNESS_WINDOW = 15  # recent measured frames the relative blur check compares against
SHARPNESS_WARMUP = 5  # measured frames before the relative check starts


def sharpness(jpeg: bytes) -> float:
    """Variance of the Laplacian of a small grey copy of the JPEG; 0 for an undecodable frame."""
    grey = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_REDUCED_GRAYSCALE_4)
    if grey is None or grey.size == 0:
        return 0.0
    if grey.shape[1] > SHARPNESS_WIDTH:
        height = max(1, round(grey.shape[0] * SHARPNESS_WIDTH / grey.shape[1]))
        grey = cv2.resize(grey, (SHARPNESS_WIDTH, height), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(grey, cv2.CV_64F).var())


@dataclass
class CandidateGate:
    """Per-phone decision: is this frame worth embedding?"""

    interval_s: float = 1.0  # colour only: at most one candidate per this many seconds
    max_per_s: float = 2.0  # with a pose: the move/turn gate, capped at this rate
    blur_min: float = 60.0
    blur_ratio: float = 0.5
    move_m: float = 0.15
    turn_deg: float = 10.0
    last_wall: float | None = None
    blurred: int = 0  # rejected for blur, for the metrics
    _pose_gate: KeyframeGate | None = field(default=None, repr=False)
    _recent: deque[float] = field(default_factory=lambda: deque(maxlen=SHARPNESS_WINDOW), repr=False)

    def offer(self, jpeg: bytes, wall: float, pose: np.ndarray | None) -> bool:
        since = None if self.last_wall is None else wall - self.last_wall
        if since is not None and since < 1.0 / self.max_per_s:
            return False
        if pose is None:
            if since is not None and since < self.interval_s:
                return False
        else:
            if self._pose_gate is None:
                self._pose_gate = KeyframeGate(self.move_m, self.turn_deg)
            moved = self._pose_gate.last is None or _moved(self._pose_gate, pose)
            if not moved:
                return False
        if self._blurred(sharpness(jpeg)):
            self.blurred += 1
            return False
        if pose is not None and self._pose_gate is not None:
            self._pose_gate.accept(pose)
        self.last_wall = wall
        return True

    def _blurred(self, score: float) -> bool:
        relative = len(self._recent) >= SHARPNESS_WARMUP and score < self.blur_ratio * float(np.median(self._recent))
        self._recent.append(score)
        return score < self.blur_min or relative


def _moved(gate: KeyframeGate, pose: np.ndarray) -> bool:
    """Would `gate` accept `pose`, without committing it (the frame may still be blurred)?"""
    saved = gate.last
    accepted = gate.accept(pose)
    gate.last = saved
    return accepted


@dataclass
class Novelty:
    """Keep a keyframe only if its embedding differs from the phone's last stored one."""

    max_similarity: float = 0.92
    last: np.ndarray | None = None

    def keep(self, embedding: np.ndarray) -> bool:
        if self.last is not None and float(np.dot(self.last, embedding)) >= self.max_similarity:
            return False
        self.last = embedding
        return True
