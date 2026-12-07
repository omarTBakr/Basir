"""Phase 3 evaluation helpers: ground truth from hand-placed points, position and direction errors.

The labels (`eval/phase3/objects.yaml`) give, per object, pixels on a few frames; the ground-truth
position is the ground-truth depth at each pixel (5x5 median) back-projected with the ground-truth
pose, averaged over the points. PLAN's targets: median 3D error < 30 cm, directions within ±30° of the
true bearing in >= 80 % of cases.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from basir.core.geometry import backproject, transform_points
from basir.core.types import Frame
from basir.spatial.directions import directions

POSITION_TARGET_M = 0.30
BEARING_TARGET_DEG = 30.0
DIRECTIONS_TARGET = 0.80
MIN_DISTANCE_M = 0.5  # bearings to an object closer than this (horizontally) are not scored


@dataclass(frozen=True)
class LabelPoint:
    seq: str
    rgb: float  # the rgb/ file's timestamp
    uv: tuple[int, int]


@dataclass(frozen=True)
class Truth:
    phrase: str
    xyz: np.ndarray
    views_apart_m: float  # largest distance between the points' 3D positions: a label check
    points: list[LabelPoint]


def load_labels(path: Path) -> dict[str, Any]:
    cfg = yaml.safe_load(path.read_text())
    for obj in cfg["objects"]:
        obj["points"] = [
            LabelPoint(p["seq"], float(p["rgb"]), (int(p["uv"][0]), int(p["uv"][1]))) for p in obj["points"]
        ]
    return dict(cfg)


def frame_at(frames: Sequence[Frame], rgb: float, tolerance: float = 0.02) -> Frame:
    best = min(frames, key=lambda f: abs(f.timestamp - rgb))
    if abs(best.timestamp - rgb) > tolerance:
        raise ValueError(f"no frame at rgb timestamp {rgb}")
    return best


def point_xyz(frame: Frame, uv: tuple[int, int]) -> np.ndarray | None:
    if frame.depth is None or frame.pose is None:
        return None
    u, v = uv
    window = frame.depth[max(0, v - 2) : v + 3, max(0, u - 2) : u + 3]
    valid = window[window > 0]
    if valid.size == 0:
        return None
    z = float(np.median(valid))
    return transform_points(frame.pose.matrix, backproject(u, v, z, frame.intrinsics.K))


def ground_truth(cfg: Mapping[str, Any], frames: Mapping[str, Sequence[Frame]]) -> dict[str, Truth]:
    truths = {}
    for obj in cfg["objects"]:
        points = [point_xyz(frame_at(frames[p.seq], p.rgb), p.uv) for p in obj["points"]]
        found = np.array([p for p in points if p is not None])
        if len(found) == 0:
            raise ValueError(f"{obj['phrase']}: no label point has depth")
        apart = max((float(np.linalg.norm(a - b)) for a in found for b in found), default=0.0)
        truths[obj["phrase"]] = Truth(obj["phrase"], found.mean(axis=0), apart, obj["points"])
    return truths


def bearing_error(
    estimate: np.ndarray, truth: np.ndarray, T_world_cam: np.ndarray, up: Sequence[float]
) -> float | None:
    """Degrees between the bearings to the estimate and to the truth; None if the truth is too close."""
    true = directions(truth, T_world_cam, up)
    if true.distance_m < MIN_DISTANCE_M:
        return None
    guess = directions(estimate, T_world_cam, up)
    return abs((guess.bearing_deg - true.bearing_deg + 180.0) % 360.0 - 180.0)


def summarize(errors_m: Sequence[float | None], bearing_errors: Sequence[float]) -> dict[str, float]:
    """`errors_m`: one per object (None = not found or no position)."""
    placed = np.array([e for e in errors_m if e is not None], dtype=np.float64)
    bearings = np.array(bearing_errors, dtype=np.float64)
    n = len(errors_m)
    return {
        "objects": float(n),
        "placed_rate": len(placed) / n if n else 0.0,
        "position_median_m": float(np.median(placed)) if len(placed) else float("nan"),
        "position_p90_m": float(np.percentile(placed, 90)) if len(placed) else float("nan"),
        "within_30cm": float((placed < POSITION_TARGET_M).sum() / n) if n else 0.0,
        "directions_scored": float(len(bearings)),
        "directions_within_30deg": float((bearings <= BEARING_TARGET_DEG).mean()) if len(bearings) else 0.0,
        "bearing_median_deg": float(np.median(bearings)) if len(bearings) else float("nan"),
    }


def meets_targets(summary: Mapping[str, float]) -> bool:
    return summary["position_median_m"] < POSITION_TARGET_M and summary["directions_within_30deg"] >= DIRECTIONS_TARGET
