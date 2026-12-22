"""Frontier exploration for the robot's scan (robot/basir_robot/frontiers.py, docs/60)."""

from __future__ import annotations

import math

from basir_robot.frontiers import (
    Frontier,
    Grid,
    approach_pose,
    choose,
    explored_share,
    find_frontiers,
    frontier_mask,
)
import numpy as np


def _room() -> Grid:
    """A 4 x 4 m map at 5 cm: the left half seen (free, walls top and bottom), the right half unknown."""
    data = np.full((80, 80), -1, np.int8)
    data[5:75, 5:40] = 0
    data[5, 5:40] = 100
    data[74, 5:40] = 100
    data[5:75, 5] = 100
    return Grid(data, 0.05, 0.0, 0.0)


def test_frontier_is_the_seen_edge() -> None:
    grid = _room()
    mask = frontier_mask(grid, clearance_m=0.2)
    cols = np.unique(np.nonzero(mask)[1])
    assert cols.tolist() == [39]  # the last free column before the unknown
    rows = np.nonzero(mask[:, 39])[0]
    assert rows.min() >= 10 and rows.max() <= 69  # kept 0.2 m off the walls


def test_find_frontiers_one_cluster_in_the_middle() -> None:
    frontiers = find_frontiers(_room(), min_size_m=0.5)
    assert len(frontiers) == 1
    f = frontiers[0]
    assert f.size_m > 2.5
    assert abs(f.x - 1.975) < 0.06 and abs(f.y - 2.0) < 0.1


def test_small_frontiers_are_ignored() -> None:
    data = np.zeros((40, 40), np.int8)
    data[0, :] = data[-1, :] = data[:, 0] = data[:, -1] = 100
    data[20, 20] = -1  # one unknown cell inside a mapped room: not worth a trip
    assert find_frontiers(Grid(data, 0.05, 0, 0), min_size_m=0.5) == []


def test_choose_nearest_then_semantic_gain_wins() -> None:
    near, far = Frontier(1.0, 0.0, 1.0, 20), Frontier(4.0, 0.0, 1.0, 20)
    assert choose([near, far], 0.0, 0.0, 0.0) is near
    assert choose([near, far], 0.0, 0.0, 0.0, gains=[0.0, 5.0]) is far
    assert choose([near, far], 0.0, 0.0, 0.0, failed=[(1.1, 0.0)]) is far
    assert choose([], 0, 0, 0) is None


def test_choose_prefers_what_is_ahead() -> None:
    ahead, behind = Frontier(2.0, 0.0, 1.0, 20), Frontier(-1.9, 0.0, 1.0, 20)
    assert choose([ahead, behind], 0.0, 0.0, 0.0) is ahead


def test_explored_share_grows() -> None:
    half = explored_share(_room())
    data = _room().data.copy()
    data[5:75, 40:75] = 0
    data[5:75, 75] = 100
    assert explored_share(Grid(data, 0.05, 0, 0)) > half


def test_approach_pose_stops_short_and_faces_the_object() -> None:
    x, y, yaw = approach_pose(3.0, 0.0, 0.0, 0.0, standoff_m=0.6)
    assert (round(x, 6), y, yaw) == (2.4, 0.0, 0.0)
    x, y, yaw = approach_pose(0.0, 0.3, 0.0, 0.0)
    assert (x, y) == (0.0, 0.0) and math.isclose(yaw, math.pi / 2)
