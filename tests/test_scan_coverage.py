"""Scan guidance (docs/57): headings from the phone's gyroscope and gravity, one hint at a time."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from basir.scan.coverage import SECTORS, ScanCoverage

WORLD_UP = np.array([0.0, 0.0, 1.0])  # the phone's reference frame: z up (as Android's)


def sensors(yaw_deg: float, pitch_deg: float = 0.0) -> tuple[list[float], list[float]]:
    """(rotation quaternion [x, y, z, w], gravity up in camera axes) of a phone held upright, its camera looking
    `yaw_deg` counter-clockwise from +x seen from above and `pitch_deg` up."""
    yaw, pitch = np.radians(yaw_deg), np.radians(pitch_deg)
    forward = np.array([np.cos(pitch) * np.cos(yaw), np.cos(pitch) * np.sin(yaw), np.sin(pitch)])
    right = np.cross(forward, WORLD_UP)
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    device = np.stack([right, up, -forward], 1)  # device axes x right, y up, z out of the screen (toward the user)
    camera = device @ np.diag([1.0, -1.0, -1.0])
    return list(Rotation.from_matrix(device).as_quat()), list(camera.T @ WORLD_UP)


def sweep(c: ScanCoverage, start: float, end: float, t0: float = 0.0, deg_s: float = 30.0) -> float:
    t, yaw, step = t0, start, np.sign(end - start) * deg_s / 10
    while (end - yaw) * np.sign(step) > 0:
        c.look(t, *sensors(yaw))
        yaw += step
        t += 0.1
    return t


def test_a_slow_full_turn_sees_every_heading_then_the_floor_is_asked() -> None:
    c = ScanCoverage()
    assert c.hint(0.0)["key"] == "start"
    t = sweep(c, 0, 360)
    assert all(c.sectors) and c.hint(t)["key"] == "floor"
    c.look(t + 3.0, *sensors(0, -60))  # a few seconds apart: never a fast turn
    hint = c.hint(t + 3.0)
    assert c.floor and hint["key"] == "ceiling" and hint["ready"] and hint["covered"] == 1.0
    c.look(t + 6.0, *sensors(0, 60))
    c.tracked(t + 6.0, [0, 0, 0])
    assert c.hint(t + 6.0)["key"] == "walk"
    c.tracked(t + 10.0, [1.2, 0, 0])
    assert c.hint(t + 10.0)["key"] == "done"


def test_the_hint_turns_toward_the_nearest_unseen_heading() -> None:
    c = ScanCoverage()
    t = sweep(c, 0, 90)  # seen 0..90 degrees (counter-clockwise = to the left)
    hint = c.hint(t)
    assert hint["key"] in ("turn", "hold") and sum(hint["sectors"]) == 3
    assert hint["turn_deg"] is not None and abs(hint["turn_deg"]) <= 30
    c2 = ScanCoverage()
    t = sweep(c2, 0, 60)
    c2.look(t, *sensors(0))  # back at the start: the nearest unseen heading is to the right (clockwise)
    c2.look(t + 1.0, *sensors(0))
    hint = c2.hint(t + 1.0)
    assert hint["turn_deg"] > 0 and "right" in hint["say"]


def test_a_fast_turn_says_slow_down_and_counts_nothing() -> None:
    c = ScanCoverage()
    sweep(c, 0, 180, deg_s=200)
    assert c.hint(c.looks[-1].t)["key"] == "slow"
    assert sum(c.sectors) <= 1


def test_lost_tracking_says_turn_back_to_where_it_was() -> None:
    c = ScanCoverage()
    c.look(0.0, *sensors(0))
    c.tracked(0.0, [0, 0, 0])
    t = sweep(c, 0, 100, t0=0.1)
    c.tracked(t, None)
    hint = c.hint(t + 1.5)
    assert hint["key"] == "lost" and hint["turn_deg"] is not None and hint["turn_deg"] > 60  # back to the right


def test_without_motion_sensors_it_still_says_something() -> None:
    c = ScanCoverage()
    for i in range(40):
        c.look(i * 0.1, None, None)
    assert c.hint(4.0)["key"] == "no_sensors" and len(c.hint(4.0)["sectors"]) == SECTORS


def test_a_heading_a_hair_below_zero_lands_in_the_first_sector(monkeypatch: object) -> None:
    """-1e-15 % 360 == 360.0 in floating point: that once raised IndexError and dropped the phone's stream."""
    import math

    import basir.scan.coverage as coverage

    class Degrees:
        def __getattr__(self, name: str) -> object:
            return getattr(math, name)

        @staticmethod
        def degrees(x: float) -> float:
            return -1e-15 if abs(x) < 1e-9 else math.degrees(x)

    monkeypatch.setattr(coverage, "math", Degrees())  # type: ignore[attr-defined]
    c = ScanCoverage()
    c.look(0.0, *sensors(0))
    c.look(1.0, *sensors(0))
    assert c.sectors[0] and sum(c.sectors) == 1
