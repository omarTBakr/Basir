"""A floor map of a world and a walkable path on it, for guidance around furniture (docs/32).

The world's points (the live map's voxels) are flattened onto the floor: the floor is the most common height among
the lowest points, obstacles are points 0.1-1.8 m above it, and obstacles grow by `inflate_m` (half a person's width)
so a path keeps clear of them. A* on that grid, 8-connected, from the phone's cell to the free cell nearest the
object (an object usually sits *on* an obstacle: a table, a shelf), then the path is cut to straight legs.
Cells never seen count as free but cost more, so a path prefers floor the camera has seen.

    grid = build_grid(points, up=(0, -1, 0))
    path = plan_path(grid, phone_xyz, object_xyz)        # world waypoints, or None
    step = next_step(path, T_world_cam, up)              # "go forward 2.0 m, then turn left"
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
import heapq
import math
from typing import Any

import numpy as np

from basir.spatial.directions import directions
from basir.spatial.validate import action_for

CELL_M = 0.05
OBSTACLE_BAND_M = (0.1, 1.8)  # above the floor: what a walking person bumps into
INFLATE_M = 0.3
UNSEEN_COST = 3.0  # an unseen cell costs this many seen ones
MAX_GRID_CELLS = 400 * 400  # 20 m x 20 m at 5 cm
ARRIVE_M = 0.4  # this close to a waypoint: it is reached, aim at the next
STRAIGHT_DEG = 25.0


@dataclass(frozen=True)
class FloorGrid:
    """Occupancy on the floor plane. Cell (row, col) covers origin + (col, row) * cell_m along (e1, e2)."""

    e1: np.ndarray  # unit floor axes (world), with up they form a right-handed basis
    e2: np.ndarray
    up: np.ndarray
    floor: float  # floor height along up
    origin: np.ndarray  # (2,) floor coordinates of cell (0, 0)'s corner
    cell_m: float
    blocked: np.ndarray  # bool rows x cols, obstacles grown by the inflation
    seen: np.ndarray  # bool rows x cols, floor or obstacle observed

    @property
    def shape(self) -> tuple[int, int]:
        rows, cols = self.blocked.shape
        return rows, cols

    def to_floor(self, xyz: Sequence[float] | np.ndarray) -> np.ndarray:
        p = np.asarray(xyz, np.float64)
        return np.array([p @ self.e1, p @ self.e2])

    def cell(self, xyz: Sequence[float] | np.ndarray) -> tuple[int, int]:
        u, v = (self.to_floor(xyz) - self.origin) / self.cell_m
        return math.floor(v), math.floor(u)

    def inside(self, cell: tuple[int, int]) -> bool:
        return 0 <= cell[0] < self.shape[0] and 0 <= cell[1] < self.shape[1]

    def point(self, cell: tuple[int, int]) -> np.ndarray:
        """World point at the centre of `cell`, on the floor."""
        u, v = self.origin + (np.array([cell[1], cell[0]]) + 0.5) * self.cell_m
        return u * self.e1 + v * self.e2 + self.floor * self.up

    def to_json(self) -> dict[str, Any]:
        """For the 3D map / mini-map: rows of blocked (1), free seen (0) and unseen (-1) cells."""
        grid = np.where(self.blocked, 1, np.where(self.seen, 0, -1)).astype(np.int8)
        return {
            "cell_m": self.cell_m,
            "origin": [round(float(v), 3) for v in self.origin],
            "e1": [round(float(v), 4) for v in self.e1],
            "e2": [round(float(v), 4) for v in self.e2],
            "up": [round(float(v), 4) for v in self.up],
            "floor": round(self.floor, 3),
            "rows": grid.tolist(),
        }


def floor_axes(up: Sequence[float]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    u = np.asarray(up, np.float64)
    u = u / np.linalg.norm(u)
    helper = np.array([1.0, 0, 0]) if abs(u[0]) < 0.9 else np.array([0, 0, 1.0])
    e1 = np.cross(helper, u)
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(u, e1), u


def floor_height(heights: np.ndarray, bin_m: float = 0.03) -> float:
    """The most common height among the lowest 30 % of points: the floor, robust to a few points below it."""
    low = np.sort(heights)[: max(10, len(heights) * 3 // 10)]
    bins = np.arange(low.min(), low.max() + 2 * bin_m, bin_m)
    counts, edges = np.histogram(low, bins=bins)
    i = int(np.argmax(counts))
    return float((edges[i] + edges[i + 1]) / 2)


def _dilate(mask: np.ndarray, radius_cells: int) -> np.ndarray:
    if radius_cells <= 0:
        return mask
    import cv2

    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius_cells + 1, 2 * radius_cells + 1))
    return cv2.dilate(mask.astype(np.uint8), k).astype(bool)


def build_grid(
    points: np.ndarray,
    up: Sequence[float],
    cell_m: float = CELL_M,
    band_m: tuple[float, float] = OBSTACLE_BAND_M,
    inflate_m: float = INFLATE_M,
    margin_m: float = 1.0,
    floor: float | None = None,
) -> FloorGrid:
    """Occupancy grid of N x 3 world points. `floor`: its height along up, when known (else estimated)."""
    pts = np.asarray(points, np.float64).reshape(-1, 3)
    if len(pts) < 10:
        raise ValueError("too few points for a floor map")
    e1, e2, u = floor_axes(up)
    heights = pts @ u
    floor_h = floor_height(heights) if floor is None else floor
    uv = np.stack([pts @ e1, pts @ e2], axis=1)
    origin = uv.min(axis=0) - margin_m
    size = np.ceil((uv.max(axis=0) + margin_m - origin) / cell_m).astype(int)
    if size[0] * size[1] > MAX_GRID_CELLS:
        raise ValueError(f"the world is too large for one floor map ({size[0]} x {size[1]} cells)")
    cols, rows = ((uv - origin) / cell_m).astype(int).T
    seen = np.zeros((size[1], size[0]), bool)
    seen[rows, cols] = True
    rel = heights - floor_h
    hit = (rel > band_m[0]) & (rel < band_m[1])
    obstacles = np.zeros_like(seen)
    obstacles[rows[hit], cols[hit]] = True
    blocked = _dilate(obstacles, round(inflate_m / cell_m))
    return FloorGrid(e1, e2, u, floor_h, origin, cell_m, blocked, seen)


def nearest_free(grid: FloorGrid, cell: tuple[int, int], max_cells: int = 40) -> tuple[int, int] | None:
    """The free cell nearest `cell` (itself when free), searching outwards up to `max_cells`."""
    rows, cols = grid.shape
    r0, c0 = cell
    for radius in range(max_cells + 1):
        best: tuple[float, tuple[int, int]] | None = None
        for r in range(r0 - radius, r0 + radius + 1):
            for c in range(c0 - radius, c0 + radius + 1):
                if max(abs(r - r0), abs(c - c0)) != radius or not (0 <= r < rows and 0 <= c < cols):
                    continue
                if not grid.blocked[r, c]:
                    d = math.hypot(r - r0, c - c0)
                    if best is None or d < best[0]:
                        best = (d, (r, c))
        if best is not None:
            return best[1]
    return None


_MOVES = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0)] + [
    (dr, dc, math.sqrt(2)) for dr in (-1, 1) for dc in (-1, 1)
]


def astar(grid: FloorGrid, start: tuple[int, int], goal: tuple[int, int]) -> list[tuple[int, int]] | None:
    """Cheapest 8-connected path of free cells; diagonal moves may not cut a blocked corner."""
    if grid.blocked[start] or grid.blocked[goal]:
        return None
    rows, cols = grid.shape
    blocked, seen = grid.blocked, grid.seen
    best = {start: 0.0}
    came: dict[tuple[int, int], tuple[int, int]] = {}
    frontier = [(math.dist(start, goal), 0.0, start)]
    while frontier:
        _, cost, cur = heapq.heappop(frontier)
        if cur == goal:
            path = [cur]
            while cur in came:
                cur = came[cur]
                path.append(cur)
            return path[::-1]
        if cost > best.get(cur, math.inf):
            continue
        r, c = cur
        for dr, dc, step in _MOVES:
            nr, nc = r + dr, c + dc
            if not (0 <= nr < rows and 0 <= nc < cols) or blocked[nr, nc]:
                continue
            if dr and dc and (blocked[r, nc] or blocked[nr, c]):
                continue
            new = cost + step * (1.0 if seen[nr, nc] else UNSEEN_COST)
            if new < best.get((nr, nc), math.inf):
                best[(nr, nc)] = new
                came[(nr, nc)] = cur
                heapq.heappush(frontier, (new + math.dist((nr, nc), goal), new, (nr, nc)))
    return None


def _clear_line(grid: FloorGrid, a: tuple[int, int], b: tuple[int, int]) -> bool:
    n = max(abs(b[0] - a[0]), abs(b[1] - a[1]), 1)
    for i in range(n + 1):
        r = round(a[0] + (b[0] - a[0]) * i / n)
        c = round(a[1] + (b[1] - a[1]) * i / n)
        if grid.blocked[r, c]:
            return False
    return True


def straighten(grid: FloorGrid, cells: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Keep only the turning points: from each kept cell, jump to the farthest cell still in a clear line."""
    if len(cells) <= 2:
        return list(cells)
    out = [cells[0]]
    i = 0
    while i < len(cells) - 1:
        j = len(cells) - 1
        while j > i + 1 and not _clear_line(grid, cells[i], cells[j]):
            j -= 1
        out.append(cells[j])
        i = j
    return out


def plan_path(
    grid: FloorGrid, start_xyz: Sequence[float] | np.ndarray, target_xyz: Sequence[float] | np.ndarray
) -> list[np.ndarray] | None:
    """World waypoints on the floor from the phone to beside the object (first = the phone's floor cell)."""
    start, goal = grid.cell(start_xyz), grid.cell(target_xyz)
    if not grid.inside(start) or not grid.inside(goal):
        return None
    s, g = nearest_free(grid, start, 10), nearest_free(grid, goal)
    if s is None or g is None:
        return None
    cells = astar(grid, s, g)
    if cells is None:
        return None
    return [grid.point(c) for c in straighten(grid, cells)]


@dataclass(frozen=True)
class NextStep:
    """What the phone shows and says now: the leg being walked and the turn after it."""

    waypoint: list[float]  # world point being walked to
    distance_m: float  # to that waypoint, along the floor
    heading_error_deg: float  # where the phone points vs the waypoint, positive = to the right
    turn: str  # "straight", "left", "right" or "back": what to do now to face the waypoint
    next_turn: str | None  # at the waypoint: "left" / "right" / None (the last leg)
    remaining_m: float  # along the whole rest of the path
    text: str

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _turn(angle_deg: float) -> str:
    """What to do now: the same edges as the phone's arrows (basir.spatial.validate.action_for), so the voice and
    the arrow never disagree."""
    action = action_for(angle_deg)
    return "straight" if action == "forward" else action


def _signed_turn(a: np.ndarray, b: np.ndarray, up: np.ndarray) -> float:
    """Degrees from direction a to direction b in the floor plane, positive = clockwise seen from above (right)."""
    a = a - (a @ up) * up
    b = b - (b @ up) * up
    angle = math.degrees(math.atan2(float(np.cross(a, b) @ up), float(a @ b)))
    return -angle


def nearest_on_path(path: list[np.ndarray], here: np.ndarray, up: np.ndarray) -> tuple[int, float, float]:
    """(leg index, share along it, floor distance) of the path point nearest `here`."""
    u = np.asarray(up, np.float64)

    def flat(v: np.ndarray) -> np.ndarray:
        return v - (v @ u) * u

    best, best_d = (0, 0.0), math.inf
    for i in range(len(path) - 1):
        a, b = flat(path[i]), flat(path[i + 1])
        ab = b - a
        n2 = float(ab @ ab)
        t = 0.0 if n2 < 1e-12 else float(np.clip((flat(here) - a) @ ab / n2, 0.0, 1.0))
        d = float(np.linalg.norm(a + t * ab - flat(here)))
        if d < best_d:
            best, best_d = (i, t), d
    return best[0], best[1], best_d


def lookahead_point(path: list[np.ndarray], here: np.ndarray, up: np.ndarray, ahead_m: float) -> np.ndarray:
    """The point `ahead_m` further along `path` than the path point nearest `here` (pure pursuit): aiming at it
    turns the user smoothly onto the path instead of at each corner in turn (docs/38)."""

    def flat(v: np.ndarray) -> np.ndarray:
        return v - (v @ up) * up

    i, t, _ = nearest_on_path(path, here, up)
    left = ahead_m
    point = path[i] + t * (path[i + 1] - path[i])
    while i < len(path) - 1:
        rest = float(np.linalg.norm(flat(path[i + 1] - point)))
        if rest >= left:
            return point + (path[i + 1] - point) * (left / rest if rest > 1e-9 else 0.0)
        left -= rest
        i += 1
        point = path[i]
    return path[-1]


def next_step(
    path: list[np.ndarray], T_world_cam: np.ndarray, up: Sequence[float], lookahead_m: float | None = None
) -> NextStep | None:
    """The next instruction for a phone at `T_world_cam` walking `path` (as from `plan_path`). With `lookahead_m`,
    the heading is to a point that far along the path rather than to the next waypoint."""
    if len(path) < 2:
        return None
    u = np.asarray(up, np.float64)
    u = u / np.linalg.norm(u)
    here = T_world_cam[:3, 3]

    def flat(v: np.ndarray) -> np.ndarray:
        return v - (v @ u) * u

    # the first waypoint not yet reached, skipping the start cell
    i = 1
    while i < len(path) - 1 and np.linalg.norm(flat(path[i] - here)) < ARRIVE_M:
        i += 1
    target = path[i]
    distance = float(np.linalg.norm(flat(target - here)))
    aim = target if lookahead_m is None else lookahead_point(path, here, u, lookahead_m)
    heading = directions(aim, T_world_cam, (float(u[0]), float(u[1]), float(u[2]))).bearing_deg
    turn = _turn(heading)
    after: str | None = None
    if i + 1 < len(path):
        after_angle = _signed_turn(target - path[i - 1], path[i + 1] - target, u)
        after = None if abs(after_angle) <= STRAIGHT_DEG else ("right" if after_angle > 0 else "left")
    remaining = distance + sum(float(np.linalg.norm(flat(path[j + 1] - path[j]))) for j in range(i, len(path) - 1))
    if turn == "straight":
        text = f"go forward {distance:.1f} m" + (f", then turn {after}" if after else "")
    elif turn == "back":
        text = "turn around"
    else:
        text = f"turn {turn}, then go forward {distance:.1f} m"
    return NextStep(
        [round(float(v), 3) for v in target],
        round(distance, 2),
        round(heading, 1),
        turn,
        after,
        round(remaining, 2),
        text,
    )
