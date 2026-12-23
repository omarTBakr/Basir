"""Frontier exploration for the robot's scan (robot/basir_robot/frontiers.py, docs/60)."""

from __future__ import annotations

import math

from basir_robot.frontiers import (
    Frontier,
    Grid,
    View,
    approach_pose,
    choose,
    explored_share,
    find_frontiers,
    frontier_mask,
    unvisited,
    view_gains,
    viewpoints,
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


def _known_room() -> Grid:
    """A 4 x 3 m room all seen (as after a scan), walls round it, a 1 m box of furniture in the middle."""
    data = np.full((60, 80), 0, np.int8)
    data[0, :] = data[-1, :] = 100
    data[:, 0] = data[:, -1] = 100
    data[20:40, 30:50] = 100
    return Grid(data, 0.05, 0.0, 0.0)


def test_viewpoints_cover_a_known_room_and_keep_off_walls() -> None:
    grid = _known_room()
    assert find_frontiers(grid) == []  # nothing left to explore: why the search needs viewpoints
    points = viewpoints(grid, spacing_m=1.0, clearance_m=0.35)
    assert len(points) >= 6
    for p in points:
        assert 0.35 <= p.x <= 4.0 - 0.35 and 0.35 <= p.y <= 3.0 - 0.35
        assert not (1.5 - 0.35 < p.x < 2.5 + 0.35 and 1.0 - 0.35 < p.y < 2.0 + 0.35)  # not on the furniture


def test_viewpoints_skip_unknown_space() -> None:
    data = np.full((60, 80), -1, np.int8)
    data[:, :20] = 0  # only the left metre seen
    points = viewpoints(Grid(data, 0.05, 0.0, 0.0), spacing_m=1.0, clearance_m=0.35)
    assert points and all(p.x < 1.0 - 0.3 for p in points)


def test_unvisited_drops_places_already_looked_from() -> None:
    points = [Frontier(0.0, 0.0, 0.0, 1), Frontier(2.0, 0.0, 0.0, 1)]
    assert unvisited(points, [(0.3, 0.2)]) == [points[1]]


def test_view_gains_favour_what_the_best_view_looked_at() -> None:
    ahead, behind = Frontier(3.0, 0.0, 0.0, 1), Frontier(-3.0, 0.0, 0.0, 1)
    views = [View(0.0, 0.0, 0.0, 0.12), View(0.0, 0.0, math.pi, 0.05)]  # looking +x scored higher
    gains = view_gains([ahead, behind], views)
    assert gains == [2.0, 0.0]
    assert choose([ahead, behind], 0.0, 0.0, math.pi, gains=gains) == ahead  # despite facing the other way


def test_view_gains_ignore_noise_and_far_points() -> None:
    p = Frontier(3.0, 0.0, 0.0, 1)
    assert view_gains([p], [View(0, 0, 0, 0.100), View(0, 0, math.pi, 0.105)]) == [0.0]  # spread under 0.02
    assert view_gains([Frontier(9.0, 0.0, 0.0, 1)], [View(0, 0, 0, 0.2), View(0, 0, math.pi, 0.0)]) == [0.0]
    assert view_gains([p], []) == [0.0]
