"""Where to drive next while scanning a room: frontiers in the LiDAR occupancy grid (docs/60).

A frontier is free space next to unknown space, the edge of what the LiDAR has seen. The scan drives to one, stops,
looks around with the camera, and picks the next, until no frontier worth the trip is left. Plain numpy, so it is
tested without ROS; the `basir_scan` ROS node feeds it slam_toolbox's map.

The grid follows nav_msgs/OccupancyGrid: row-major, -1 unknown, 0..100 occupied probability, origin = the world
position of cell (0, 0)'s corner, `resolution` metres per cell.

`choose()` ranks frontiers by travel cost (straight-line distance plus a turn penalty) divided by `1 + gain`, where
gain is an optional semantic score per frontier (VLFM-style search: how well the camera's view towards it matches the
thing being looked for). With no scores it is plain nearest-frontier exploration.

The search (docs/61) uses the same `choose()`. After a scan the saved map is all known, so there are almost no
frontiers left: the search also visits `viewpoints()`, free spots spread over the known map, skipping the ones near
its earlier stops (`unvisited()`). `view_gains()` turns the laptop's SigLIP scores of the views taken at each stop
into gains, so spots the camera saw something like the thing towards come first.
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
    camera_height_m: float = 0.51,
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


def viewpoints(grid: Grid, spacing_m: float = 1.0, clearance_m: float = 0.35) -> list[Frontier]:
    """Free cells on a lattice `spacing_m` apart, at least `clearance_m` from anything occupied or unknown: places a
    search can stop and look from. Shaped as `Frontier` (size 0), so `choose()` takes them as they are."""
    data = grid.data.astype(np.int16)
    free = (data >= 0) & (data < FREE_MAX)
    radius = math.ceil(clearance_m / grid.resolution)
    blocked = _dilate((data >= OCCUPIED_MIN) | (data < 0), radius)
    open_ = free & ~blocked
    step = max(1, round(spacing_m / grid.resolution))
    found = []
    h, w = data.shape
    for r in range(step // 2, h, step):
        for c in range(step // 2, w, step):
            window = open_[max(0, r - step // 2) : r + step // 2 + 1, max(0, c - step // 2) : c + step // 2 + 1]
            if not window.any():
                continue
            if open_[r, c]:  # the lattice point itself, else the open cell nearest it in its square
                rr, cc = r, c
            else:
                cells = np.argwhere(window)
                rr0, cc0 = max(0, r - step // 2), max(0, c - step // 2)
                k = int(np.argmin(((cells - [r - rr0, c - cc0]) ** 2).sum(axis=1)))
                rr, cc = int(cells[k][0]) + rr0, int(cells[k][1]) + cc0
            x, y = grid.to_world(rr, cc)
            found.append(Frontier(x, y, 0.0, 1))
    return found


def unvisited(points: list[Frontier], visited: list[tuple[float, float]], radius_m: float = 0.9) -> list[Frontier]:
    """The points farther than `radius_m` from every place already looked from."""
    return [p for p in points if not _too_close(p, visited, radius_m)]


@dataclass(frozen=True)
class View:
    """One camera view taken during a search: where from, which way (map yaw) and how much it looked like the thing
    (the laptop's SigLIP 2 cosine between the picture and "a photo of a <thing>")."""

    x: float
    y: float
    bearing: float
    score: float


def view_gains(
    points: list[Frontier],
    views: list[View],
    half_fov: float = 0.5,
    weight: float = 2.0,
    min_range: float = 0.02,
    max_range_m: float = 6.0,
) -> list[float]:
    """Per point: `weight` x the best normalised score among the views looking towards it (its bearing from the
    view's position within `half_fov` of the view's, and within `max_range_m`).

    Scores are normalised over all the views of the search (0 for the least alike, 1 for the most). SigLIP cosines of
    unrelated views differ by about 0.01, so when the spread is under `min_range` every gain is 0: no view stood out.
    """
    if not views:
        return [0.0] * len(points)
    scores = np.array([v.score for v in views], dtype=np.float64)
    spread = float(scores.max() - scores.min())
    if spread < min_range:
        return [0.0] * len(points)
    norm = (scores - scores.min()) / spread
    gains = []
    for p in points:
        best = 0.0
        for v, n in zip(views, norm, strict=True):
            distance = math.hypot(p.x - v.x, p.y - v.y)
            if distance > max_range_m:
                continue
            if distance > 0.3:
                off = math.atan2(p.y - v.y, p.x - v.x) - v.bearing
                if abs(math.atan2(math.sin(off), math.cos(off))) > half_fov:
                    continue
            best = max(best, float(n))
        gains.append(weight * best)
    return gains


def triangulate(
    rays: list[tuple[float, float, float, float]], min_angle: float = 0.45, max_miss_m: float = 0.4
) -> tuple[float, float] | None:
    """Where bearing lines cross: each ray is (from x, from y, towards x, towards y), a camera position and the
    estimate it saw the thing at. Only the directions count, not the distances (monocular depth, the unreliable
    part). None when the lines are too near parallel (less than `min_angle` between the most different two: at 20
    degrees a Gazebo ball came out 0.43 m off, so 26), when
    the point is behind a camera, or when a line misses it by more than `max_miss_m`."""
    if len(rays) < 2:
        return None
    dirs, origins = [], []
    for fx, fy, tx, ty in rays:
        d = np.array([tx - fx, ty - fy], dtype=np.float64)
        n = float(np.linalg.norm(d))
        if n < 1e-6:
            continue
        dirs.append(d / n)
        origins.append(np.array([fx, fy], dtype=np.float64))
    if len(dirs) < 2:
        return None
    spread = max(math.acos(max(-1.0, min(1.0, float(a @ b)))) for i, a in enumerate(dirs) for b in dirs[i + 1 :])
    if min(spread, math.pi - spread) < min_angle:
        return None
    a_sum, b_sum = np.zeros((2, 2)), np.zeros(2)
    for o, d in zip(origins, dirs, strict=True):
        p = np.eye(2) - np.outer(d, d)  # the distance from a point to this line
        a_sum += p
        b_sum += p @ o
    point = np.linalg.solve(a_sum, b_sum)
    for o, d in zip(origins, dirs, strict=True):
        along = float((point - o) @ d)
        miss = float(np.linalg.norm(point - (o + along * d)))
        if along <= 0.1 or miss > max_miss_m:
            return None
    return float(point[0]), float(point[1])


def side_viewpoints(
    target: tuple[float, float], robot: tuple[float, float], radius_m: float = 1.2, turn: float = 0.9
) -> list[tuple[float, float, float]]:
    """Places to look at `target` from again, `radius_m` from it and `turn` radians round it either side of where
    the robot stands, facing it (x, y, yaw): a second bearing for `triangulate`."""
    away = math.atan2(robot[1] - target[1], robot[0] - target[0])
    places = []
    for side in (turn, -turn):
        a = away + side
        x, y = target[0] + radius_m * math.cos(a), target[1] + radius_m * math.sin(a)
        places.append((x, y, math.atan2(target[1] - y, target[0] - x)))
    return places


def height_at(
    seen_from: tuple[float, float, float], estimate: tuple[float, float, float], xy: tuple[float, float]
) -> float:
    """The height of the line from the camera through a monocular estimate, where it is above `xy`: the estimate's
    angle below or above level is right even when its distance is not."""
    run = math.hypot(estimate[0] - seen_from[0], estimate[1] - seen_from[1])
    if run < 1e-6:
        return estimate[2]
    slope = (estimate[2] - seen_from[2]) / run
    return seen_from[2] + slope * math.hypot(xy[0] - seen_from[0], xy[1] - seen_from[1])


def ray_hit(grid: Grid, x: float, y: float, bearing: float, max_m: float = 4.0) -> float | None:
    """How far along `bearing` from (x, y) the first occupied cell of the map is, or None within `max_m` (or when
    the ray leaves the map)."""
    step = grid.resolution / 2
    h, w = grid.data.shape
    c, s = math.cos(bearing), math.sin(bearing)
    d = step
    while d <= max_m:
        row, col = grid.to_cell(x + d * c, y + d * s)
        if not (0 <= row < h and 0 <= col < w):
            return None
        if grid.data[row, col] >= OCCUPIED_MIN:
            return d
        d += step
    return None


def ray_estimate(
    grid: Grid | None, ray: tuple[float, float, float], default_m: float = 2.0, max_m: float = 4.0, z: float = 0.3
) -> tuple[float, float, float]:
    """A first guess of where a thing seen along `ray` (x, y, bearing) is: just before what the map has in that
    direction (it can be no farther than a wall), else `default_m` away. Only where to stand for the next look
    depends on it: the bearing is exact, and two bearings place it (`triangulate`)."""
    x, y, bearing = ray
    hit = ray_hit(grid, x, y, bearing, max_m) if grid is not None else None
    d = max(0.3, hit - 0.2) if hit is not None else default_m
    return x + d * math.cos(bearing), y + d * math.sin(bearing), z


def nearest_on_ray(
    origin: tuple[float, float], through: tuple[float, ...], guess: tuple[float, ...], min_m: float = 0.3
) -> tuple[float, float]:
    """The point of the ray from `origin` through `through` nearest `guess` (at least `min_m` out). A second
    bearing from about the same place cannot place a thing (`triangulate` refuses near-parallel lines), but it
    should not move the distance guess either: in Gazebo the second look's map guess was the wall behind the ball,
    and the robot went there (2026-12-23)."""
    dx, dy = through[0] - origin[0], through[1] - origin[1]
    n = math.hypot(dx, dy)
    if n < 1e-9:
        return through[0], through[1]
    ux, uy = dx / n, dy / n
    t = max(min_m, (guess[0] - origin[0]) * ux + (guess[1] - origin[1]) * uy)
    return origin[0] + t * ux, origin[1] + t * uy
