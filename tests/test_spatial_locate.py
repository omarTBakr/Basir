"""3D position from a mask + depth + pose, grouping, and directions (pure, synthetic data)."""

from __future__ import annotations

import numpy as np
import pytest

from basir.spatial.directions import clock_hour, directions, steps
from basir.spatial.locate3d import box_mask, mask_position

K = np.array([[500.0, 0, 320], [0, 500.0, 240], [0, 0, 1]])


def _pose(right: list[float], down: list[float], forward: list[float], at: list[float]) -> np.ndarray:
    """T_world_cam from the camera's x (right), y (down), z (forward) axes in the world."""
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = right, down, forward, at
    return T


Z_UP_FACING_X = _pose([0, -1, 0], [0, 0, -1], [1, 0, 0], [0, 0, 1.4])  # TUM-like world, phone at 1.4 m
Y_UP_FACING_MINUS_Z = _pose([1, 0, 0], [0, -1, 0], [0, 0, -1], [0, 1.4, 0])  # WebXR world


def test_a_box_at_a_known_depth_lands_at_the_right_world_point() -> None:
    depth = np.zeros((480, 640), np.float32)
    mask = np.zeros((480, 640), bool)
    mask[220:260, 300:340] = True  # around the image centre
    depth[mask] = 2.0
    position = mask_position(mask, depth, K, Z_UP_FACING_X)
    assert position is not None
    np.testing.assert_allclose(position.xyz, [2.0, 0.0, 1.4], atol=0.05)  # 2 m ahead along +x
    assert (
        position.depth_fraction == pytest.approx(1.0) and position.spread_m < 0.1
    )  # a 40 px patch at 2 m is 16 cm wide


def test_eroding_the_mask_ignores_the_background_at_its_edge() -> None:
    depth = np.full((480, 640), 5.0, np.float32)  # the wall behind
    mask = np.zeros((480, 640), bool)
    mask[200:280, 280:360] = True
    depth[203:277, 283:357] = 1.0  # the object; its outline (3 px) reads the wall
    position = mask_position(mask, depth, K, np.eye(4))
    assert position is not None and position.xyz[2] == pytest.approx(1.0, abs=0.01)


def test_no_depth_under_the_mask_gives_no_position() -> None:
    mask = np.zeros((480, 640), bool)
    mask[200:280, 280:360] = True
    assert mask_position(mask, np.zeros((480, 640), np.float32), K, np.eye(4)) is None
    assert mask_position(np.zeros((480, 640), bool), np.ones((480, 640), np.float32), K, np.eye(4)) is None


def test_a_mask_at_another_resolution_is_resized_to_the_depth() -> None:
    depth = np.full((240, 320), 3.0, np.float32)
    mask = np.zeros((480, 640), bool)
    mask[200:280, 280:360] = True
    position = mask_position(mask, depth, K / np.array([[2], [2], [1]]), np.eye(4))
    assert position is not None and position.xyz[2] == pytest.approx(3.0)


def test_the_box_fallback_is_its_central_half() -> None:
    mask = box_mask((100, 100), [20, 20, 60, 60])
    assert mask.sum() == 20 * 20 and mask[40, 40] and not mask[22, 22]


@pytest.mark.parametrize(
    ("target", "bearing", "words"),
    [
        (
            [3.0, 0.0, 1.4],
            0,
            "straight ahead, at 12 o'clock, about 4 steps away (3 m), at about the height of your phone",
        ),
        ([0.0, -2.0, 1.4], 90, "at 3 o'clock, to your right, about 3 steps away (2.0 m)"),
        ([0.0, 2.0, 1.4], -90, "at 9 o'clock, to your left"),
        ([-2.0, 0.0, 1.4], 180, "behind you"),
        ([1.0, -1.0, 0.9], 45, "lower than your phone"),
        ([1.0, 0.0, 0.2], 0, "near the floor"),
        ([1.0, 0.0, 2.0], 0, "higher than your phone"),
    ],
)
def test_directions_in_a_z_up_world(target: list[float], bearing: float, words: str) -> None:
    d = directions(target, Z_UP_FACING_X, up=(0, 0, 1))
    assert abs((d.bearing_deg - bearing + 180) % 360 - 180) < 1
    assert words in d.text


@pytest.mark.parametrize(
    ("bearing", "hour"), [(0, 12), (14, 12), (16, 1), (-15.1, 11), (45, 2), (150, 5), (180, 6), (-180, 6), (-90, 9)]
)
def test_bearings_become_clock_hours(bearing: float, hour: int) -> None:
    assert clock_hour(bearing) == hour


def test_distances_become_steps_and_the_page_gets_both() -> None:
    assert [steps(m) for m in (0.1, 0.7, 2.0, 3.5)] == [1, 1, 3, 5]
    d = directions([0.0, -2.0, 1.4], Z_UP_FACING_X, up=(0, 0, 1)).as_dict()
    assert d["clock"] == 3 and d["steps"] == 3 and d["bearing_deg"] == pytest.approx(90, abs=1)


def test_directions_in_a_y_up_world_and_next_to_you() -> None:
    d = directions([2.0, 1.4, 0.0], Y_UP_FACING_MINUS_Z, up=(0, 1, 0))
    assert round(d.bearing_deg) == 90 and d.distance_m == pytest.approx(2.0)
    assert directions([0.1, 1.0, -0.1], Y_UP_FACING_MINUS_Z, up=(0, 1, 0)).text.startswith("right next to you")


def test_a_phone_pointing_at_the_floor_still_knows_ahead() -> None:
    down = _pose([0, -1, 0], [-1, 0, 0], [0, 0, -1], [0, 0, 1.4])  # image top (-y) points to +x
    assert abs(directions([2.0, 0.0, 0.0], down, up=(0, 0, 1)).bearing_deg) < 1
