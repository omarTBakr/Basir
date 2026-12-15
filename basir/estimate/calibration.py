"""One-time depth-scale calibration per colour-only phone (docs/32).

Depth Anything V2's metric depth is off by a camera-dependent factor (about 15 % too far on TUM's Kinect). The user
stands a known distance from a flat wall, aims the phone at it and taps Measure: the median estimated depth in the
centre of the next few frames against that distance gives the phone's scale, which every later estimated depth is
multiplied by. Scales live in `depth_scales.json` next to `devices.json`: `{device: {"scale", "distance_m", "at"}}`.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import threading
import time
from typing import Any

import numpy as np

CENTRE = 0.2  # the central 20 % of the picture's width and height
SCALE_RANGE = (0.5, 1.5)  # outside this the measurement was not of a wall at that distance
MAX_SPREAD = 0.12  # the kept frames' centre medians must agree within 12 % (hand-held, estimated depth)
TRIM = 2  # with 8 frames, the 2 highest and 2 lowest are left out (a blink, a hand in front)


def centre_median(depth_m: np.ndarray) -> float | None:
    """Median depth (metres) of the picture's centre, None without enough readings there."""
    h, w = depth_m.shape
    dh, dw = max(1, round(h * CENTRE / 2)), max(1, round(w * CENTRE / 2))
    patch = depth_m[h // 2 - dh : h // 2 + dh, w // 2 - dw : w // 2 + dw]
    valid = patch[np.isfinite(patch) & (patch > 0.1)]
    return float(np.median(valid)) if valid.size >= patch.size // 2 else None


def scale_from(medians: list[float], distance_m: float) -> tuple[float | None, str]:
    """(scale, "") or (None, why): the scale that turns the measured centre depth into `distance_m`."""
    if not medians:
        return None, "no depth in the middle of the picture"
    medians = sorted(medians)
    if len(medians) > 2 * TRIM + 2:
        medians = medians[TRIM:-TRIM]
    spread = (max(medians) - min(medians)) / float(np.median(medians))
    if spread > MAX_SPREAD:
        return None, "the phone moved while measuring"
    scale = distance_m / float(np.median(medians))
    if not SCALE_RANGE[0] <= scale <= SCALE_RANGE[1]:
        return None, f"the wall looked {float(np.median(medians)):.1f} m away, too far from {distance_m:.1f} m"
    return scale, ""


class DepthScales:
    """The per-phone scales, in a JSON file (atomic replace under a lock)."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()

    def _load(self) -> dict[str, dict[str, float]]:
        try:
            data = json.loads(self.path.read_text())
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def get(self, device: str) -> float | None:
        entry = self._load().get(device)
        scale = entry.get("scale") if isinstance(entry, dict) else None
        return float(scale) if isinstance(scale, int | float) else None

    def all(self) -> dict[str, dict[str, float]]:
        return self._load()

    def set(self, device: str, scale: float, distance_m: float) -> None:
        with self._lock:
            data = self._load()
            data[device] = {"scale": round(scale, 4), "distance_m": distance_m, "at": time.time()}
            self._write(data)

    def forget(self, device: str) -> bool:
        """Drop a phone's scale: it is asked to calibrate again on its next stream (docs/57)."""
        with self._lock:
            data = self._load()
            if data.pop(device, None) is None:
                return False
            self._write(data)
            return True

    def _write(self, data: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, name = tempfile.mkstemp(dir=self.path.parent, prefix=f".{self.path.name}.", suffix=".tmp")
        try:
            with os.fdopen(fd, "w") as f:
                json.dump(data, f, indent=2)
            os.replace(name, self.path)
        except BaseException:
            Path(name).unlink(missing_ok=True)
            raise
