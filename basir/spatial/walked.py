"""The shortest way to an object along floor the user has really walked (docs/38).

Every position the phone has been at is floor a person stood on, so the phone's own trail is the most reliable map
there is: no depth guess can put a wall across it. The trail becomes a graph:

  - a node every `STEP_M` of the walk (the camera's position, flattened onto the floor plane);
  - an edge between consecutive nodes of one unbroken run (walked: certainly passable);
  - a shortcut between two nodes up to `SHORTCUT_M` apart, only where the floor grid (basir.spatial.navigation)
    sees a clear straight line; without a grid, only between nodes `REVISIT_M` apart (the same spot walked twice).

The goal is where the camera stood when it saw the object (the sighting's keyframe) or, without that, the trail
nodes near the object; the last leg goes straight to the object. Dijkstra from the phone gives the shortest walked
path; `None` when the phone or the goal is not near the trail (guidance then falls back to the grid's A* path).

    trail = Trail(); trail.add(world, session, camera_xyz)        # every posed frame
    path = plan_walked(trail, here_xyz, target_xyz, up, seen_from=camera_xyz_at_sighting, grid=grid)
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
import heapq
import itertools
import math

import numpy as np
from scipy.spatial import cKDTree  # type: ignore[import-untyped]

from basir.spatial.navigation import FloorGrid, floor_axes

STEP_M = 0.25  # one trail node per this much walking
BREAK_M = 1.0  # a jump bigger than this between two poses is a tracking jump, not a step: the run is broken
JOIN_M = 1.5  # the phone and the goal join the trail within this
SHORTCUT_M = 2.0  # shortcut edges up to this long, where the grid sees a clear line
REVISIT_M = 0.5  # without a grid, only nodes this close are joined across runs
SIMPLIFY_M = 0.15  # the walked path is simplified within this (it stays on the walked floor)
MAX_NODES = 2000  # the oldest trail is dropped past this (500 m of walking)


@dataclass
class Trail:
    """Where one phone has been in its current world: a point every `step_m`, split into unbroken runs."""

    step_m: float = STEP_M
    max_nodes: int = MAX_NODES
    world: str | None = None
    points: list[np.ndarray] = field(default_factory=list)
    sessions: list[str] = field(default_factory=list)
    runs: list[int] = field(default_factory=list)  # run id of each point
    _run: int = 0

    def add(self, world: str, session: str, xyz: Sequence[float] | np.ndarray) -> None:
        p = np.asarray(xyz, np.float64).reshape(3)
        if not np.all(np.isfinite(p)):
            return
        if world != self.world:
            self.world, self.points, self.sessions, self.runs, self._run = world, [], [], [], 0
        if self.points:
            gap = float(np.linalg.norm(p - self.points[-1]))
            if gap < self.step_m and session == self.sessions[-1]:
                return
            if gap > BREAK_M or session != self.sessions[-1]:
                self._run += 1  # a tracking jump or a new segment: not a walked step
        self.points.append(p)
        self.sessions.append(session)
        self.runs.append(self._run)
        if len(self.points) > self.max_nodes:
            del self.points[0], self.sessions[0], self.runs[0]

    def correct(self, session: str, transform: np.ndarray) -> None:
        """A segment's positions were corrected (a tracker merge): move its trail points the same way."""
        T = np.asarray(transform, np.float64)
        for i, s in enumerate(self.sessions):
            if s == session:
                self.points[i] = T[:3, :3] @ self.points[i] + T[:3, 3]

    def __len__(self) -> int:
        return len(self.points)


def _clear(grid: FloorGrid, a: np.ndarray, b: np.ndarray, skip_m: float) -> bool:
    """The straight floor line a-b crosses no blocked cell, ignoring `skip_m` at each end (the trail itself may lie
    in an obstacle's inflated margin)."""
    fa, fb = grid.to_floor(a), grid.to_floor(b)
    length = float(np.linalg.norm(fb - fa))
    n = max(2, math.ceil(length / grid.cell_m))
    rows, cols = grid.shape
    for i in range(n + 1):
        along = length * i / n
        if along < skip_m or length - along < skip_m:
            continue
        u, v = (fa + (fb - fa) * i / n - grid.origin) / grid.cell_m
        r, c = math.floor(v), math.floor(u)
        if 0 <= r < rows and 0 <= c < cols and grid.blocked[r, c]:
            return False
    return True


def _simplify(points: list[np.ndarray], tol: float) -> list[np.ndarray]:
    """Douglas-Peucker in the floor plane: fewer, straighter legs that stay within `tol` of the walked line."""
    if len(points) <= 2:
        return points
    a, b = points[0], points[-1]
    ab = b - a
    n = float(np.linalg.norm(ab))
    if n < 1e-9:
        d = [float(np.linalg.norm(p - a)) for p in points[1:-1]]
    else:
        d = [float(np.linalg.norm(np.cross(ab, p - a))) / n for p in points[1:-1]]
    i = int(np.argmax(d)) + 1
    if d[i - 1] <= tol:
        return [a, b]
    return _simplify(points[: i + 1], tol)[:-1] + _simplify(points[i:], tol)


def plan_walked(
    trail: Trail,
    here: Sequence[float] | np.ndarray,
    target: Sequence[float] | np.ndarray,
    up: Sequence[float],
    seen_from: Sequence[float] | np.ndarray | None = None,
    grid: FloorGrid | None = None,
) -> list[np.ndarray] | None:
    """Floor-plane waypoints [here, …, target] along the walked trail, shortest first; None off the trail."""
    if len(trail) < 2:
        return None
    e1, e2, u = floor_axes(up)
    to2 = np.stack([e1, e2])  # 2 x 3: world -> floor coordinates

    pts = np.asarray(trail.points)
    flat = pts @ to2.T
    here3, target3 = np.asarray(here, np.float64), np.asarray(target, np.float64)
    here2, target2 = to2 @ here3, to2 @ target3
    goal2 = to2 @ np.asarray(seen_from, np.float64) if seen_from is not None else target2
    tree = cKDTree(flat)

    n = len(pts)
    edges: list[list[tuple[int, float]]] = [[] for _ in range(n + 2)]
    START, GOAL = n, n + 1

    def link(i: int, j: int, w: float) -> None:
        edges[i].append((j, w))
        edges[j].append((i, w))

    for i in range(n - 1):
        if trail.runs[i] == trail.runs[i + 1]:
            link(i, i + 1, float(np.linalg.norm(flat[i + 1] - flat[i])))
    reach = SHORTCUT_M if grid is not None else REVISIT_M
    skip = 0.35
    for i, j in tree.query_pairs(reach):
        if abs(i - j) == 1 and trail.runs[i] == trail.runs[j]:
            continue
        if grid is None or _clear(grid, pts[i], pts[j], skip):
            link(i, j, float(np.linalg.norm(flat[j] - flat[i])))

    def joins(p2: np.ndarray, p3: np.ndarray) -> list[tuple[int, float]]:
        out = []
        for i in tree.query_ball_point(p2, JOIN_M):
            if grid is None or _clear(grid, p3, pts[i], skip):
                out.append((i, float(np.linalg.norm(flat[i] - p2))))
        return out

    for i, w in joins(here2, here3):
        link(START, i, w)
    goal_near = joins(goal2, target3 if seen_from is None else np.asarray(seen_from, np.float64))
    if not edges[START] or not goal_near:
        return None
    for i, _w in goal_near:
        link(i, GOAL, float(np.linalg.norm(target2 - flat[i])))  # the last leg: straight to the object

    dist = {START: 0.0}
    prev: dict[int, int] = {}
    heap = [(0.0, START)]
    while heap:
        d, i = heapq.heappop(heap)
        if i == GOAL:
            break
        if d > dist.get(i, math.inf):
            continue
        for j, w in edges[i]:
            nd = d + w
            if nd < dist.get(j, math.inf):
                dist[j], prev[j] = nd, i
                heapq.heappush(heap, (nd, j))
    if GOAL not in dist:
        return None
    chain = [GOAL]
    while chain[-1] != START:
        chain.append(prev[chain[-1]])
    chain.reverse()

    height = float(here3 @ u)  # waypoints at the phone's height: only the floor-plane part matters
    out: list[np.ndarray] = []
    for k in chain:
        p2 = here2 if k == START else target2 if k == GOAL else flat[k]
        out.append(p2[0] * e1 + p2[1] * e2 + height * u)
    out[-1] = target3
    middle = _simplify(out[:-1], SIMPLIFY_M)
    if grid is not None:
        middle = _shortcut(grid, middle, skip)
    return [*middle, target3]


def _shortcut(grid: FloorGrid, points: list[np.ndarray], skip: float) -> list[np.ndarray]:
    """Drop waypoints the grid sees a clear straight line past (string-pulling)."""
    out = [points[0]]
    i = 0
    while i < len(points) - 1:
        j = len(points) - 1
        while j > i + 1 and not _clear(grid, points[i], points[j], skip):
            j -= 1
        out.append(points[j])
        i = j
    return out


def path_length(path: list[np.ndarray], up: Sequence[float]) -> float:
    _, _, u = floor_axes(up)
    return float(sum(np.linalg.norm((b - a) - ((b - a) @ u) * u) for a, b in itertools.pairwise(path)))
