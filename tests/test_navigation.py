"""Floor map and path planning (basir/spatial/navigation.py, docs/32) on synthetic rooms."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from basir.spatial.navigation import (
    astar,
    build_grid,
    floor_height,
    nearest_free,
    next_step,
    plan_path,
    straighten,
)

UP = np.array([0.0, 0.0, 1.0])  # z up in these synthetic worlds


def wall(x0: float, y0: float, x1: float, y1: float) -> np.ndarray:
    s, z = np.meshgrid(np.linspace(0, 1, int(np.hypot(x1 - x0, y1 - y0) / 0.05) + 1), np.arange(0.0, 1.5, 0.1))
    s, z = s.ravel(), z.ravel()
    return np.stack([x0 + s * (x1 - x0), y0 + s * (y1 - y0), z], axis=1)


def room(inner_wall: bool = True) -> np.ndarray:
    """A walled 6 m x 4.6 m room, floor at z = 0, with a wall across x = 3 from y = 0 to 3 (a gap at y = 3..4.6)."""
    xs, ys = np.meshgrid(np.arange(0, 6, 0.05), np.arange(0, 4.6, 0.05))
    floor = np.stack([xs.ravel(), ys.ravel(), np.zeros(xs.size)], axis=1)
    parts = [floor, np.array([[1.0, 1.0, -0.4]])]  # one stray point below the floor
    parts += [wall(0, 0, 6, 0), wall(6, 0, 6, 4.6), wall(6, 4.6, 0, 4.6), wall(0, 4.6, 0, 0)]
    if inner_wall:
        parts.append(wall(3, 0, 3, 3))
    return np.concatenate(parts)


def camera_at(x: float, y: float, yaw_deg: float) -> np.ndarray:
    """World-from-camera for an upright phone at (x, y, 1.4) looking along yaw (0 = +x, 90 = +y)."""
    yaw = np.radians(yaw_deg)
    forward = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    down = -UP
    right = np.cross(down, forward)  # OpenCV: x right, y down, z forward
    t = np.eye(4)
    t[:3, :3] = np.stack([right, down, forward], axis=1)
    t[:3, 3] = [x, y, 1.4]
    return t


def test_the_floor_is_found_despite_a_stray_point() -> None:
    assert floor_height(room()[:, 2]) == pytest.approx(0.0, abs=0.03)


def test_the_wall_is_blocked_and_inflated() -> None:
    grid = build_grid(room(), UP)
    assert grid.blocked[grid.cell([3.0, 1.0, 0])]
    assert grid.blocked[grid.cell([3.2, 1.0, 0])]  # within the 0.3 m inflation
    assert not grid.blocked[grid.cell([4.0, 1.0, 0])]
    assert not grid.blocked[grid.cell([3.0, 3.8, 0])]  # the gap
    assert grid.seen[grid.cell([5.0, 2.0, 0])] and not grid.seen[grid.cell([-0.8, -0.8, 0])]  # outside
    assert set(np.unique(grid.to_json()["rows"])) <= {-1, 0, 1}


def test_the_path_goes_round_the_wall_through_the_gap() -> None:
    grid = build_grid(room(), UP)
    path = plan_path(grid, [1.0, 1.0, 1.4], [5.0, 1.0, 0.8])
    assert path is not None and len(path) >= 3  # not a straight line through the wall
    assert max(p[1] for p in path) > 3.0  # through the gap
    assert np.linalg.norm(path[-1][:2] - [5.0, 1.0]) < 0.2
    for a, b in itertools.pairwise(path):  # every leg is clear
        for s in np.linspace(0, 1, 20):
            assert not grid.blocked[grid.cell(a + s * (b - a))]


def test_without_the_wall_the_path_is_one_straight_leg() -> None:
    path = plan_path(build_grid(room(inner_wall=False), UP), [1.0, 1.0, 1.4], [5.0, 1.0, 0.8])
    assert path is not None and len(path) == 2


def test_a_target_on_furniture_is_reached_beside_it() -> None:
    grid = build_grid(room(), UP)
    goal = nearest_free(grid, grid.cell([3.0, 1.5, 0.8]))  # on the wall itself
    assert goal is not None and not grid.blocked[goal]
    assert astar(grid, grid.cell([3.0, 1.5, 0]), goal) is None  # starting inside an obstacle: no path


def test_straighten_keeps_the_ends() -> None:
    grid = build_grid(room(inner_wall=False), UP)
    cells = [(10, c) for c in range(10, 30)]
    assert straighten(grid, cells) == [(10, 10), (10, 29)]


def test_next_step_says_forward_then_turn_and_tracks_the_heading() -> None:
    grid = build_grid(room(), UP)
    path = plan_path(grid, [1.0, 1.0, 1.4], [5.0, 1.0, 0.8])
    assert path is not None
    first = path[1]
    yaw = np.degrees(np.arctan2(first[1] - 1.0, first[0] - 1.0))
    facing = next_step(path, camera_at(1.0, 1.0, yaw), UP)
    assert facing is not None and facing.turn == "straight" and abs(facing.heading_error_deg) < 5
    assert facing.next_turn in ("left", "right") and facing.text.startswith("go forward")
    assert facing.remaining_m > facing.distance_m
    away = next_step(path, camera_at(1.0, 1.0, yaw + 90), UP)  # first waypoint is now on the right
    assert away is not None and away.turn == "right" and away.heading_error_deg == pytest.approx(90, abs=5)
    assert next_step(path[:1], camera_at(1, 1, 0), UP) is None


def test_a_world_too_large_is_refused() -> None:
    with pytest.raises(ValueError):
        build_grid(np.array([[0, 0, 0], [100, 100, 0]] * 10, float), UP)
