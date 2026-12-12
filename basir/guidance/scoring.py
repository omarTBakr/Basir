"""Scores for directions (docs/38), from a recorded walk's guidance events or from a session's stored sightings.

`score_events`: a recording's guide.jsonl (every event guidance sent): per question, how sure the directions were,
how often the arrow changed, whether and when the object was found, and the camera's checks (pose vs picture).

`cross_segment`: for a session recorded before guide.jsonl existed. Every stored sighting has a keyframe pose and a
box: the box gives the true bearing in that frame. Placing the object from the *other* tracking segments' sightings
and pointing at it from this keyframe's pose is what guidance would have done across a tracking drop; the picture
says whether that arrow was right. The same with the object placed from the same segment is the method's own noise
(a second chair, a loose box): directions across segments are only as bad as their excess over it.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
import itertools
from typing import Any

import numpy as np

from basir.spatial.validate import Validation, validate

GATE_MEDIAN_DEG = 5.0  # the exact heading's accuracy gate (docs/39): median and 95th percentile of the error
GATE_P95_DEG = 15.0


def _errors(checks: Sequence[dict[str, Any]]) -> dict[str, float]:
    errors = np.abs([float(c["error_deg"]) for c in checks])
    return {
        "error_median_deg": float(np.median(errors)),
        "error_p90_deg": float(np.percentile(errors, 90)),
        "error_p95_deg": float(np.percentile(errors, 95)),
    }


def gate(stats: dict[str, float]) -> bool | None:
    """True when the error meets the gate (median <= 5°, 95th percentile <= 15°); None without checks."""
    if not stats.get("checks"):
        return None
    return stats["error_median_deg"] <= GATE_MEDIAN_DEG and stats["error_p95_deg"] <= GATE_P95_DEG


def _summary(checks: Sequence[dict[str, Any]]) -> dict[str, float]:
    if not checks:
        return {"checks": 0.0}
    out = {
        "checks": float(len(checks)),
        **_errors(checks),
        "arrow_ok": float(np.mean([bool(c["arrow_ok"]) for c in checks])),
        "wrong_side": float(np.mean([bool(c["wrong_side"]) for c in checks])),
    }
    for source in ("camera", "gyro"):  # docs/39: a tracked pose and a gyroscope-bridged one, scored apart
        some = [c for c in checks if c.get("source", "camera") == source]
        out[f"{source}_checks"] = float(len(some))
        if some:
            out |= {f"{source}_{k}": v for k, v in _errors(some).items()}
    return out


def score_events(events: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Per question (a run of events with one phrase, between "done"s) and overall."""
    questions: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    for e in events:
        kind, phrase = e.get("type", ""), e.get("phrase")
        if current is None or (phrase and phrase != current["phrase"]):
            current = {"phrase": phrase, "start": e.get("wall"), "end": e.get("wall"), "events": []}
            questions.append(current)
        current["events"].append(e)
        current["end"] = e.get("wall", current["end"])
        if kind == "guide_done":
            current = None
    out = []
    for q in questions:
        ev = q["events"]
        guides = [e for e in ev if e.get("type") == "guide"]
        arrows = [e.get("arrow") for e in guides]
        changes = sum(1 for a, b in itertools.pairwise(arrows) if a != b)
        span = max(1e-6, float((q["end"] or 0) - (q["start"] or 0)))
        trust: dict[str, int] = defaultdict(int)
        for g in guides:
            trust[str(g.get("trust", "sure"))] += 1
        found = next((e for e in ev if e.get("type") == "guide_found"), None)
        checks = [e["check"] for e in ev if e.get("type") == "guide_check" and e.get("check")]
        done = next((e for e in ev if e.get("type") == "guide_done"), None)
        out.append(
            {
                "phrase": q["phrase"],
                "seconds": round(span, 1),
                "found": found is not None,
                "seconds_to_found": round(float(found["wall"]) - float(q["start"]), 1)
                if found is not None and found.get("wall") is not None and q["start"] is not None
                else None,
                "arrow_changes_per_min": round(changes / span * 60, 1),
                "trust": dict(trust),
                "reanchored": sum(1 for e in ev if e.get("type") == "guide_seen"),
                "why_stopped": done.get("why") if done else None,
                **_summary(checks),
            }
        )
    every = [e["check"] for q in questions for e in q["events"] if e.get("type") == "guide_check" and e.get("check")]
    return {"questions": out, "overall": _summary(every) | {"questions": float(len(out))}}


@dataclass(frozen=True)
class Seen:
    """One stored sighting with what is needed to check a direction from its keyframe."""

    label: str
    segment: str
    xyz: np.ndarray  # world
    box: Sequence[float]
    K: np.ndarray
    pose: np.ndarray  # T_world_cam, world


def cross_segment(seen: Sequence[Seen], up: Sequence[float], min_dist_m: float = 0.8) -> dict[str, Any]:
    """Pose-vs-picture checks with the object placed from other segments ("across") and from the same one ("same").
    Sightings closer than `min_dist_m` to the camera are skipped (any error looks huge up close)."""
    by_label: dict[str, list[Seen]] = defaultdict(list)
    for s in seen:
        by_label[s.label].append(s)
    across: list[dict[str, Any]] = []
    same: list[dict[str, Any]] = []
    for label, group in by_label.items():
        for s in group:
            for into, from_same in ((across, False), (same, True)):
                others = [o.xyz for o in group if (o.segment == s.segment) == from_same and o is not s]
                if not others:
                    continue
                target = np.median(np.asarray(others), axis=0)
                if float(np.linalg.norm(target - s.pose[:3, 3])) < min_dist_m:
                    continue
                v: Validation = validate(target, s.box, s.K, s.pose, up)
                into.append(v.as_dict() | {"label": label, "segment": s.segment})
    return {"across": _summary(across), "same": _summary(same), "rows": across}
