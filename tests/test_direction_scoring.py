"""basir.guidance.scoring: a recorded walk's guidance events and the stored-sightings check (docs/38)."""

from __future__ import annotations

import math

import numpy as np

from basir.guidance.scoring import Seen, cross_segment, score_events

K = np.array([[500.0, 0, 320], [0, 500.0, 240], [0, 0, 1]])
UP = (0.0, -1.0, 0.0)


def pose(yaw_deg: float, x: float = 0.0, z: float = 0.0) -> np.ndarray:
    a = math.radians(yaw_deg)
    T = np.eye(4)
    T[:3, :3] = [[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]]
    T[:3, 3] = (x, 0.0, z)
    return T


def check(error: float, ok: bool, wrong: bool = False) -> dict:
    return {"error_deg": error, "arrow_ok": ok, "wrong_side": wrong}


def test_events_are_scored_per_question() -> None:
    events = [
        {"type": "guide", "phrase": "lamp", "arrow": "scan", "trust": "rough", "wall": 0.0},
        {"type": "guide_check", "phrase": "lamp", "check": check(80, False, True), "wall": 2.0},
        {"type": "guide_seen", "phrase": "lamp", "wall": 2.5},
        {"type": "guide", "phrase": "lamp", "arrow": "forward", "trust": "sure", "wall": 3.0},
        {"type": "guide_check", "phrase": "lamp", "check": check(4, True), "wall": 5.0},
        {"type": "guide_found", "phrase": "lamp", "wall": 6.0},
        {"type": "guide_done", "phrase": "lamp", "why": "found", "wall": 12.0},
        {"type": "guide", "phrase": "bed", "arrow": "left", "trust": "sure", "wall": 20.0},
        {"type": "guide_done", "phrase": "bed", "why": "timeout", "wall": 50.0},
    ]
    scored = score_events(events)
    lamp, bed = scored["questions"]
    assert lamp["found"] and lamp["seconds_to_found"] == 6.0 and lamp["reanchored"] == 1
    assert lamp["trust"] == {"rough": 1, "sure": 1} and lamp["checks"] == 2 and lamp["wrong_side"] == 0.5
    assert lamp["arrow_changes_per_min"] == 5.0  # one change in 12 s
    assert not bed["found"] and bed["why_stopped"] == "timeout" and bed["checks"] == 0
    assert scored["overall"]["checks"] == 2 and scored["overall"]["arrow_ok"] == 0.5


def test_a_segment_turned_by_a_guess_shows_up_against_the_picture() -> None:
    # A lamp at (0, 0, 3). Segment s0 placed it right; segment s1's anchor was guessed 90 degrees off, so it put the
    # lamp at (3, 0, 0). From s0's keyframes, facing +z, the lamp is in the middle of the picture.
    centre = [300.0, 220.0, 340.0, 260.0]
    seen = [
        Seen("lamp", "s0", np.array([0.0, 0.0, 3.0]), centre, K, pose(0)),
        Seen("lamp", "s0", np.array([0.05, 0.0, 3.0]), centre, K, pose(0, x=0.05)),
        Seen("lamp", "s1", np.array([3.0, 0.0, 0.0]), centre, K, pose(90)),  # its own frame: faces +x, sees it
    ]
    scored = cross_segment(seen, UP)
    assert scored["same"]["checks"] == 2 and scored["same"]["error_median_deg"] < 2  # the method's own noise
    assert scored["across"]["arrow_ok"] < 1 and scored["across"]["error_median_deg"] > 45  # the guessed turn


def test_the_gate_scores_camera_and_gyro_checks_apart() -> None:
    from basir.guidance.scoring import _summary, gate

    def check(error: float, source: str) -> dict[str, object]:
        return {"error_deg": error, "arrow_ok": True, "wrong_side": False, "source": source}

    checks = [check(e, "camera") for e in (1, 2, 3, 4, 3, 2)] + [check(e, "gyro") for e in (6, 9)]
    s = _summary(checks)
    assert s["camera_checks"] == 6 and s["gyro_checks"] == 2
    assert s["camera_error_median_deg"] == 2.5 and s["gyro_error_median_deg"] == 7.5
    assert gate(s) is True
    assert gate(_summary([check(e, "camera") for e in (10, 12, 30)])) is False
    assert gate({"checks": 0.0}) is None
