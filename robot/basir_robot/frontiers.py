"""Where to drive next while scanning a room: frontiers in the LiDAR occupancy grid (docs/60).

A frontier is free space next to unknown space, the edge of what the LiDAR has seen. The scan drives to one, stops,
looks around with the camera, and picks the next, until no frontier worth the trip is left. Plain numpy, so it is
tested without ROS; the `basir_scan` ROS node feeds it slam_toolbox's map.

The grid follows nav_msgs/OccupancyGrid: row-major, -1 unknown, 0..100 occupied probability, origin = the world
position of cell (0, 0)'s corner, `resolution` metres per cell.

`choose()` ranks frontiers by travel cost (straight-line distance plus a turn penalty) divided by `1 + gain`, where
gain is an optional semantic score per frontier (VLFM-style search: how well the camera's view towards it matches the
thing being looked for). With no scores it is plain nearest-frontier exploration.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math

import numpy as np

FREE_MAX = 25  # occupancy below this is free (slam_toolbox writes 0 for free, 100 for occupied)
OCCUPIED_MIN = 65


@dataclass(frozen=True)
class Grid:
    data: np.ndarray  # int8/int16 (height, width)
    resolution: float
    origin_x: float
    origin_y: float

    def to_world(self, row: float, col: float) -> tuple[float, float]:
        return self.origin_x + (col + 0.5) * self.resolution, self.origin_y + (row + 0.5) * self.resolution

    def to_cell(self, x: float, y: float) -> tuple[int, int]:
        return int((y - self.origin_y) / self.resolution), int((x - self.origin_x) / self.resolution)


@dataclass(frozen=True)
class Frontier:
    x: float  # the goal: a reachable frontier cell near the cluster's middle, world metres
    y: float
    size_m: float  # the frontier's length in metres
    cells: int


def _dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    """Square dilation by `radius` cells (no scipy on the Pi)."""
    if radius <= 0:
        return mask.copy()
    h, w = mask.shape
    padded = np.pad(mask, radius)
    out = np.zeros_like(mask)
    for dr in range(2 * radius + 1):
        for dc in range(2 * radius + 1):
            out |= padded[dr : dr + h, dc : dc + w]
    return out


def frontier_mask(grid: Grid, clearance_m: float = 0.2) -> np.ndarray:
    """Free cells with an unknown 4-neighbour, at least `clearance_m` from any occupied cell."""
    data = grid.data.astype(np.int16)
    free = (data >= 0) & (data < FREE_MAX)
    unknown = data < 0
    near_unknown = np.zeros_like(unknown)
    near_unknown[1:, :] |= unknown[:-1, :]
    near_unknown[:-1, :] |= unknown[1:, :]
    near_unknown[:, 1:] |= unknown[:, :-1]
    near_unknown[:, :-1] |= unknown[:, 1:]
    blocked = _dilate(data >= OCCUPIED_MIN, math.ceil(clearance_m / grid.resolution))
    return free & near_unknown & ~blocked


def clusters(mask: np.ndarray) -> list[list[tuple[int, int]]]:
    """8-connected groups of True cells."""
    seen = np.zeros_like(mask, dtype=bool)
    groups: list[list[tuple[int, int]]] = []
    h, w = mask.shape
    for r0, c0 in zip(*np.nonzero(mask), strict=True):
        if seen[r0, c0]:
            continue
        group: list[tuple[int, int]] = []
        queue = deque([(int(r0), int(c0))])
        seen[r0, c0] = True
        while queue:
            r, c = queue.popleft()
            group.append((r, c))
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    rr, cc = r + dr, c + dc
                    if 0 <= rr < h and 0 <= cc < w and mask[rr, cc] and not seen[rr, cc]:
                        seen[rr, cc] = True
                        queue.append((rr, cc))
        groups.append(group)
    return groups


def find_frontiers(grid: Grid, min_size_m: float = 0.5, clearance_m: float = 0.2) -> list[Frontier]:
    """Frontier clusters at least `min_size_m` long, each with a goal cell on the frontier nearest its centroid."""
    found = []
    for group in clusters(frontier_mask(grid, clearance_m)):
        size = len(group) * grid.resolution
        if size < min_size_m:
            continue
        cells = np.asarray(group, dtype=np.float64)
        centre = cells.mean(axis=0)
        r, c = group[int(np.argmin(((cells - centre) ** 2).sum(axis=1)))]
        x, y = grid.to_world(r, c)
        found.append(Frontier(x, y, size, len(group)))
    return found


def _too_close(f: Frontier, places: list[tuple[float, float]], radius: float) -> bool:
    return any(math.hypot(f.x - px, f.y - py) < radius for px, py in places)


def choose(
    frontiers: list[Frontier],
    robot_x: float,
    robot_y: float,
    robot_yaw: float,
    gains: list[float] | None = None,
    failed: list[tuple[float, float]] | None = None,
    turn_cost_m: float = 0.3,
    failed_radius_m: float = 0.5,
) -> Frontier | None:
    """The frontier to drive to next, or None when there is none left (the scan is done).

    Cost = distance + `turn_cost_m` per radian of turning to face it, divided by (1 + gain). Frontiers within
    `failed_radius_m` of a goal Nav2 could not reach are skipped.
    """
    best, best_cost = None, math.inf
    for i, f in enumerate(frontiers):
        if failed and _too_close(f, failed, failed_radius_m):
            continue
        distance = math.hypot(f.x - robot_x, f.y - robot_y)
        heading = math.atan2(f.y - robot_y, f.x - robot_x)
        turn = abs(math.atan2(math.sin(heading - robot_yaw), math.cos(heading - robot_yaw)))
        cost = (distance + turn_cost_m * turn) / (1.0 + (gains[i] if gains else 0.0))
        if cost < best_cost:
            best, best_cost = f, cost
    return best


def explored_share(grid: Grid) -> float:
    """Known cells over known plus frontier-adjacent unknown cells: a rough "how much is mapped" for the screen."""
    data = grid.data
    known = int(np.count_nonzero(data >= 0))
    if known == 0:
        return 0.0
    unknown = data < 0
    edge = np.zeros_like(unknown)
    free = (data >= 0) & (data < FREE_MAX)
    edge[1:, :] |= free[:-1, :]
    edge[:-1, :] |= free[1:, :]
    edge[:, 1:] |= free[:, :-1]
    edge[:, :-1] |= free[:, 1:]
    open_edge = int(np.count_nonzero(unknown & edge))
    return known / (known + 10 * open_edge)


def approach_pose(
    object_x: float, object_y: float, robot_x: float, robot_y: float, standoff_m: float = 0.6
) -> tuple[float, float, float]:
    """A goal `standoff_m` short of an object on the line from the robot, facing the object (x, y, yaw)."""
    dx, dy = object_x - robot_x, object_y - robot_y
    distance = math.hypot(dx, dy)
    yaw = math.atan2(dy, dx)
    if distance <= standoff_m:
        return robot_x, robot_y, yaw
    k = (distance - standoff_m) / distance
    return robot_x + dx * k, robot_y + dy * k, yaw


def aim_at(
    object_xyz: tuple[float, float, float],
    robot: tuple[float, float, float],
    camera_height_m: float = 0.62,
    pan_limit: float = math.pi / 2,
    tilt_range: tuple[float, float] = (-0.6, 0.9),
) -> tuple[float, float]:
    """Pan and tilt (radians; a positive tilt looks down) that point the camera at an object from the robot's pose
    (x, y, yaw), the pan axis taken as the robot's centre."""
    ox, oy, oz = object_xyz
    x, y, yaw = robot
    bearing = math.atan2(oy - y, ox - x) - yaw
    bearing = math.atan2(math.sin(bearing), math.cos(bearing))
    tilt = math.atan2(camera_height_m - oz, max(0.1, math.hypot(ox - x, oy - y)))
    return max(-pan_limit, min(pan_limit, bearing)), max(tilt_range[0], min(tilt_range[1], tilt))
