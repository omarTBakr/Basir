"""Do a session's tracking segments agree on where things are?

A colour-only phone loses tracking now and then; every new segment's origin is placed by a guess until the tracker
merges it back (docs/32). When the guess is off, the same object stored by two segments lands in two places, and a
direction from one segment to an object seen in another is wrong by that much. With no ground truth on a live walk,
this disagreement is the measurable symptom:

    pairs = disagreements(sightings, last_pose, up)
    summary(pairs)  # {"labels": 12, "median_m": 0.4, "within_1m": 0.83, "bearing_median_deg": 9.0, ...}

For each label and each segment that saw it, the segment's position (the mean of its sightings) is compared with the
nearest position of the same label from any other segment: nearest, because a room can hold two chairs.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np

from basir.spatial.directions import directions


@dataclass(frozen=True)
class Seen:
    label: str
    segment: str  # memory session
    xyz: tuple[float, float, float]  # in the session's world (corrections applied)


@dataclass(frozen=True)
class Disagreement:
    label: str
    segment: str
    other: str
    distance_m: float
    bearing_deg: float | None  # between the bearings to the two positions from `last_pose`; None if too close


def _positions(seen: Iterable[Seen]) -> dict[str, dict[str, np.ndarray]]:
    by: dict[str, dict[str, list[np.ndarray]]] = defaultdict(lambda: defaultdict(list))
    for s in seen:
        by[s.label][s.segment].append(np.asarray(s.xyz, dtype=np.float64))
    return {label: {seg: np.mean(pts, axis=0) for seg, pts in segs.items()} for label, segs in by.items()}


def disagreements(
    seen: Iterable[Seen], last_pose: np.ndarray | None = None, up: Sequence[float] = (0.0, -1.0, 0.0)
) -> list[Disagreement]:
    out = []
    for label, segs in sorted(_positions(seen).items()):
        if len(segs) < 2:
            continue
        for seg, xyz in sorted(segs.items()):
            other, near = min(
                ((o, p) for o, p in segs.items() if o != seg), key=lambda op: float(np.linalg.norm(op[1] - xyz))
            )
            bearing = None
            if last_pose is not None:
                a, b = directions(xyz, last_pose, up), directions(near, last_pose, up)
                if min(a.distance_m, b.distance_m) >= 0.5:
                    bearing = abs((a.bearing_deg - b.bearing_deg + 180.0) % 360.0 - 180.0)
            out.append(Disagreement(label, seg, other, float(np.linalg.norm(near - xyz)), bearing))
    return out


def summary(pairs: Sequence[Disagreement]) -> dict[str, float]:
    d = np.array([p.distance_m for p in pairs], dtype=np.float64)
    b = np.array([p.bearing_deg for p in pairs if p.bearing_deg is not None], dtype=np.float64)
    return {
        "labels": float(len({p.label for p in pairs})),
        "pairs": float(len(pairs)),
        "median_m": float(np.median(d)) if len(d) else float("nan"),
        "p90_m": float(np.percentile(d, 90)) if len(d) else float("nan"),
        "within_1m": float((d <= 1.0).mean()) if len(d) else float("nan"),
        "bearing_median_deg": float(np.median(b)) if len(b) else float("nan"),
        "bearing_within_30deg": float((b <= 30.0).mean()) if len(b) else float("nan"),
    }
