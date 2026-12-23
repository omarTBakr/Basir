"""Frames that know where they were taken but not how far things are: the robot's (docs/59).

The robot sends its camera with the pose from its LiDAR map (slam_toolbox), so the laptop does not track it the way
it tracks a colour-only phone (basir.api.estimate): there is no ORB/PnP tracker, no tracking segments and no drops.
It still needs depth. A `PosedDepthEstimator` per connection takes the newest posed frame at most `hz` times a second,
asks the GPU worker for metric depth (caller `ESTIMATE`), multiplies it by the device's depth scale and hands the
frame on with that depth to `sink`, the same fan-out as a phone's frame: live map, keyframe memory, sightings.

Frames between two estimates still carry a pose; the receive loop passes those on as pose only (`pose_source =
"track"`: current pose, trail, guidance), as it does for a colour-only phone's frames without depth (docs/55).

Low obstacles (docs/61): the robot's LiDAR sees one plane at 0.32 m, so a coffee table or a shoe is invisible to it.
While driving the robot tilts its camera down. For each estimated frame, `low_obstacles` keeps the depth points
between 4 and 30 cm above the floor (robot-map z = 0 is the floor), at most 2 a second. The newest set waits in
`take_obstacles` for the receive loop to send back as `{"type": "obstacles", ...}`. The robot publishes them to
Nav2's costmaps.

The depth scale is the device's saved one (`DepthScales`, as a phone's calibration), 1.0 until it is measured. The
robot measures it from its LiDAR (`basir.api.posed.lidar_scale`) and saves it once.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import replace
import logging
import math
import time
from typing import Any

import numpy as np

from basir.api.estimate import ESTIMATE_SECONDS, DepthFn, Sink
from basir.api.framebus import QueuedFrame
from basir.core.priority import ESTIMATE, WORKER_CALLER

logger = logging.getLogger("basir.api.posed")


def needs_depth(frame: QueuedFrame) -> bool:
    """True for a frame with a pose of its own and no depth (the robot's camera)."""
    return frame.depth is None and frame.header.pose is not None and not frame.header.estimated


def pose_only(frame: QueuedFrame) -> QueuedFrame:
    """A posed frame without depth, passed on for its pose only (docs/55: not mapped or remembered)."""
    return replace(frame, header=replace(frame.header, pose_source="track"))


def scaled_depth(raw: bytes, header: dict[str, float], scale: float) -> bytes:
    """uint16 depth with every value multiplied by `scale` (0 stays 0, nothing wraps past 65535)."""
    if scale == 1.0:
        return raw
    w, h = int(header["width"]), int(header["height"])
    depth = np.frombuffer(raw, "<u2").reshape(h, w).astype(np.float32) * scale
    return np.clip(np.rint(depth), 0, 65535).astype("<u2").tobytes()


# metres above the floor: under the LiDAR plane, over floor noise. 8 cm, not 5: over a 7-minute Gazebo search the
# camera cells more than 25 cm from anything real had a median height of 8 cm; from 8 cm half of them go, while 81 %
# of the coffee table's stay (2026-12-23).
OBSTACLE_MIN_Z, OBSTACLE_MAX_Z = 0.08, 0.30
# metres along the floor from the camera. The depth's error grows with distance: on a Gazebo scan's 255 tilted
# frames, the share of obstacle points more than 25 cm from any real wall or furniture was 9 % at 2 m, 1.5 % at
# 1.5 m. 1.5 m is over 4 s of warning at the robot's 0.35 m/s.
OBSTACLE_MAX_RANGE = 1.5
OBSTACLE_VOXEL = 0.05
OBSTACLE_STRIDE = 2  # every 2nd depth pixel (a 256 x 144 depth map -> 128 x 72 samples)
OBSTACLE_MIN_HITS = 3  # samples in a floor cell before it counts, so one noisy pixel does not block a path
OBSTACLES_EVERY_S = 0.5


def floor_plane(points: np.ndarray, camera_height: float, iterations: int = 120) -> tuple[np.ndarray, float, int]:
    """RANSAC: the floor among `points` (N x 3, camera at the origin, world-aligned axes, z up): (normal with z > 0,
    the camera's distance to it, inlier count). Only near-horizontal planes well below the camera count."""
    below = points[points[:, 2] < -0.4 * camera_height]
    best: tuple[np.ndarray, float, int] = (np.array([0.0, 0.0, 1.0]), 0.0, 0)
    if len(below) < 50:
        return best
    rng = np.random.default_rng(0)
    reach = np.linalg.norm(below, axis=1)
    for _ in range(iterations):
        a, b, c = below[rng.choice(len(below), 3, replace=False)]
        n = np.cross(b - a, c - a)
        size = np.linalg.norm(n)
        if size < 1e-9:
            continue
        n = n / size
        if n[2] < 0:
            n = -n
        if n[2] < 0.94:  # within 20 degrees of level
            continue
        d = -float(n @ a)
        inliers = int((np.abs(below @ n + d) < 0.015 + 0.02 * reach).sum())
        if inliers > best[2]:
            best = (n, d, inliers)
    return best


def low_obstacles(
    depth_m: np.ndarray,
    intrinsics: dict[str, float],
    pose: list[float] | np.ndarray,
    stride: int = OBSTACLE_STRIDE,
    info: dict[str, float] | None = None,
) -> np.ndarray:
    """World points (N x 3) of things standing on the floor below the LiDAR plane: one per 5 cm floor cell with
    enough samples, at the cell's centre and the highest sample's height (Nav2 marks the cell either way).

    `pose` is the camera-to-world transform (16 numbers, OpenCV camera axes) in a z-up world whose z = 0 is the floor
    (the robot's map); `intrinsics` belong to the colour image and are scaled to the depth map's size.

    Heights are measured from **the floor this frame's depth shows**, not from z = 0. The floor is fitted (RANSAC),
    and its distance from the camera, against the camera's known height, rescales this frame's depth. In the Gazebo
    home, a monocular depth's floor 10-20 % off in scale or a few degrees off level rose into the 4-30 cm band
    everywhere: 13,805 obstacle points in 15 s while driving over an empty floor (2026-12-22). A frame with no clear
    floor (under a third of the low points on one plane, or a scale more than 40 % off) gives nothing.
    """
    h, w = depth_m.shape
    sx, sy = w / float(intrinsics["width"]), h / float(intrinsics["height"])
    fx, fy = float(intrinsics["fx"]) * sx, float(intrinsics["fy"]) * sy
    cx, cy = float(intrinsics["cx"]) * sx, float(intrinsics["cy"]) * sy
    v, u = np.mgrid[stride // 2 : h : stride, stride // 2 : w : stride]
    z = depth_m[v, u]
    ok = np.isfinite(z) & (z > 0.1) & (z < 2 * OBSTACLE_MAX_RANGE)
    u, v, z = u[ok].astype(np.float64), v[ok].astype(np.float64), z[ok].astype(np.float64)
    cam = np.stack([(u - cx) / fx * z, (v - cy) / fy * z, z], axis=-1)
    T = np.asarray(pose, dtype=np.float64).reshape(4, 4)
    camera_height = float(T[2, 3])
    aligned = cam @ T[:3, :3].T  # world axes, camera at the origin
    normal, distance, inliers = floor_plane(aligned, camera_height)
    candidates = int((aligned[:, 2] < -0.4 * camera_height).sum())
    scale = camera_height / distance if distance > 0 else 0.0
    if info is not None:
        info.update({"floor_share": inliers / max(1, candidates), "scale": scale})
    if candidates < 50 or inliers < candidates / 3 or not 0.6 < scale < 1.4:
        return np.zeros((0, 3))
    aligned *= scale
    height = (aligned @ normal + distance * scale) / normal[2]  # vertical height above the fitted floor
    near = np.hypot(aligned[:, 0], aligned[:, 1]) < OBSTACLE_MAX_RANGE
    pick = near & (height >= OBSTACLE_MIN_Z) & (height <= OBSTACLE_MAX_Z)
    if not pick.any():
        return np.zeros((0, 3))
    low = aligned[pick] + T[:3, 3]
    low[:, 2] = height[pick]
    cells, index, counts = np.unique(
        np.floor(low[:, :2] / OBSTACLE_VOXEL).astype(np.int64), axis=0, return_inverse=True, return_counts=True
    )
    top = np.full(len(cells), -np.inf)
    np.maximum.at(top, index.reshape(-1), low[:, 2])
    keep = counts >= OBSTACLE_MIN_HITS
    return np.column_stack([(cells[keep] + 0.5) * OBSTACLE_VOXEL, top[keep]])


def lidar_scale(
    depth_m: np.ndarray, columns: np.ndarray, row: int, ranges_m: np.ndarray, band: int = 2
) -> float | None:
    """The depth scale that makes the estimated depth agree with the LiDAR where its scan plane crosses the image.

    `columns[i]` is the image column where LiDAR ray i lands and `row` the image row of the scan plane (both from the
    robot's camera/LiDAR extrinsics); `ranges_m[i]` is that ray's range projected onto the camera's forward axis.
    The estimated depth is read as the median of a `band`-pixel strip around the row. Returns the median ratio
    LiDAR/estimate over the rays where both are valid, or None with fewer than 20 of them or a spread over 25 %.
    """
    h, w = depth_m.shape
    top, bottom = max(0, row - band), min(h, row + band + 1)
    if top >= bottom:
        return None
    strip = depth_m[top:bottom]
    ratios = []
    for column, measured in zip(columns, ranges_m, strict=True):
        c = round(float(column))
        if not (0 <= c < w) or not (0.2 < measured < 8.0):
            continue
        values = strip[:, c]
        values = values[np.isfinite(values) & (values > 0)]
        if values.size:
            ratios.append(measured / float(np.median(values)))
    if len(ratios) < 20:
        return None
    found = np.asarray(ratios)
    median = float(np.median(found))
    spread = float(np.subtract(*np.percentile(found, [75, 25]))) / median
    return median if math.isfinite(median) and spread <= 0.25 else None


def lidar_scale_points(
    depth_m: np.ndarray, points: np.ndarray, image_size: tuple[int, int], window: int = 1
) -> float | None:
    """Like `lidar_scale`, for LiDAR points the robot has already projected into its image: `points` is N x 3 of
    (u, v, z) with u, v in the colour image's pixels (`image_size` = width, height) and z the point's distance along
    the camera's forward axis. The LiDAR plane sits under the camera, so its points fall on a curve in the image, not
    a row. Returns the median LiDAR/estimate ratio, or None with fewer than 20 usable points or a spread over 25 %."""
    h, w = depth_m.shape
    sx, sy = w / float(image_size[0]), h / float(image_size[1])
    ratios = []
    for u, v, z in np.asarray(points, dtype=np.float64).reshape(-1, 3):
        c, r = round(u * sx), round(v * sy)
        if not (window <= c < w - window and window <= r < h - window) or not (0.2 < z < 8.0):
            continue
        patch = depth_m[r - window : r + window + 1, c - window : c + window + 1]
        values = patch[np.isfinite(patch) & (patch > 0)]
        if values.size:
            ratios.append(z / float(np.median(values)))
    if len(ratios) < 20:
        return None
    found = np.asarray(ratios)
    median = float(np.median(found))
    spread = float(np.subtract(*np.percentile(found, [75, 25]))) / median
    return median if math.isfinite(median) and spread <= 0.25 else None


class PosedDepthEstimator:
    """Depth for one posed connection: newest frame wins, at most `hz` per second, never blocking the receive loop."""

    def __init__(
        self,
        device: str,
        session: str,
        depth_fn: DepthFn,
        sink: Sink,
        hz: float = 4.0,
        depth_width: int = 256,
        depth_scale: float = 1.0,
        session_of: Callable[[str | None], str] | None = None,
    ) -> None:
        self.device, self.session = device, session
        self.depth_fn, self.sink = depth_fn, sink
        self.period = 1.0 / hz if hz > 0 else 0.0
        self.depth_width = depth_width
        self.depth_scale = depth_scale
        self.session_of = session_of or (lambda world: session)
        self._latest: QueuedFrame | None = None
        self._ready = asyncio.Event()
        self.offered = self.estimated = self.skipped = self.failed = 0
        self.last_error = ""
        self._obstacles: dict[str, Any] | None = None
        self._replies: list[dict[str, Any]] = []
        self._lidar: tuple[np.ndarray, tuple[int, int], float] | None = None  # points, image size, asked at
        self.on_scale: Callable[[float], None] | None = None  # saves a measured scale (DepthScales)
        self._obstacles_at = 0.0
        self.obstacle_sets = 0

    def offer(self, frame: QueuedFrame) -> None:
        if self._latest is not None:
            self.skipped += 1
        self._latest = frame
        self._ready.set()
        self.offered += 1

    def status(self) -> dict[str, Any]:
        return {
            "kind": "posed",
            "offered": self.offered,
            "estimated": self.estimated,
            "skipped": self.skipped,
            "failed": self.failed,
            "depth_scale": self.depth_scale,
            "obstacle_sets": self.obstacle_sets,
            "last_error": self.last_error,
        }

    async def run(self) -> None:
        WORKER_CALLER.set(ESTIMATE)
        while True:
            await self._ready.wait()
            self._ready.clear()
            frame, self._latest = self._latest, None
            if frame is None:
                continue
            started = time.monotonic()
            try:
                await self.process(frame)
            except asyncio.CancelledError:
                raise
            except Exception as e:  # one bad frame or a worker hiccup must not end the robot's stream
                self.failed += 1
                self.last_error = repr(e)
                logger.warning("Depth for posed frame of %s failed: %r", self.device, e)
            await asyncio.sleep(max(0.0, self.period - (time.monotonic() - started)))

    def take_replies(self) -> list[dict[str, Any]]:
        """Messages for the robot not yet sent: the newest obstacle set and any depth-scale result. The receive loop
        sends them on the robot's socket."""
        out, self._replies = self._replies, []
        if self._obstacles is not None:
            out.append(self._obstacles)
            self._obstacles = None
        return out

    def measure_lidar(self, points: np.ndarray, image_size: tuple[int, int]) -> None:
        """Measure the depth scale on the next estimated frame against these projected LiDAR points (the robot sends
        them while standing still with the camera level, so that frame shows the same view)."""
        self._lidar = (np.asarray(points, dtype=np.float64).reshape(-1, 3), image_size, time.monotonic())

    def _check_lidar(self, raw: bytes, depth_header: dict[str, float]) -> None:
        if self._lidar is None:
            return
        points, size, _ = self._lidar
        self._lidar = None
        w, h = int(depth_header["width"]), int(depth_header["height"])
        depth_m = np.frombuffer(raw, "<u2").reshape(h, w).astype(np.float32) * float(depth_header["scale"])
        ratio = lidar_scale_points(depth_m, points, size)
        was = self.depth_scale
        if ratio is None:
            self._replies.append(
                {"type": "lidar_scale", "ok": False, "scale": was, "why": "too few LiDAR points agree with the depth"}
            )
            return
        self.depth_scale = round(was * ratio, 4)
        if self.on_scale is not None:
            self.on_scale(self.depth_scale)
        self._replies.append({"type": "lidar_scale", "ok": True, "scale": self.depth_scale, "was": was, "why": ""})
        logger.info("LiDAR depth scale of %s: %.3f (was %.3f)", self.device, self.depth_scale, was)

    def _find_obstacles(self, frame: QueuedFrame, raw: bytes, depth_header: dict[str, float]) -> None:
        h = frame.header
        up = h.up or [0.0, 0.0, 1.0]
        if h.pose is None or h.intrinsics is None or [round(float(x), 3) for x in up] != [0.0, 0.0, 1.0]:
            return  # only a z-up map with the floor at 0 (the robot's) says what 'above the floor' means
        now = time.monotonic()
        if now - self._obstacles_at < OBSTACLES_EVERY_S:
            return
        self._obstacles_at = now
        w, ht = int(depth_header["width"]), int(depth_header["height"])
        depth_m = np.frombuffer(raw, "<u2").reshape(ht, w).astype(np.float32) * float(depth_header["scale"])
        points = low_obstacles(depth_m, h.intrinsics, h.pose)
        cam = np.asarray(h.pose, dtype=np.float64).reshape(4, 4)[:3, 3]
        self._obstacles = {
            "type": "obstacles",
            "stamp": h.timestamp,
            "world": h.world,
            "camera": [round(float(c), 3) for c in cam],  # where the view was taken from (clearing, later)
            "points": np.round(points, 3).tolist(),
        }
        self.obstacle_sets += 1

    async def process(self, frame: QueuedFrame) -> QueuedFrame:
        t0 = time.perf_counter()
        raw, header = await self.depth_fn(frame.jpeg, self.depth_width)
        ESTIMATE_SECONDS.labels("depth").observe(time.perf_counter() - t0)
        raw = scaled_depth(raw, header, self.depth_scale)
        if self._lidar is not None:
            was = self.depth_scale
            self._check_lidar(raw, header)
            if self.depth_scale != was:  # this frame already carries the measured scale
                raw = scaled_depth(raw, header, self.depth_scale / was)
        done = replace(
            frame,
            header=replace(frame.header, depth=header, jpeg_bytes=len(frame.jpeg), estimated=True),
            depth=raw,
        )
        self.estimated += 1
        self._find_obstacles(done, raw, header)
        world = frame.header.world
        session = self.session_of(world)
        self.sink(done, world or session, session)
        return done


def robot_goal(
    sightings: list[Any], device: str, map_world: str | None, home_world: str
) -> tuple[list[float], Any] | None:
    """Where the robot should drive for the best sighting it can reach, in its map's frame, and that sighting.

    - First a sighting in the home room built from this robot's scan (session `scan_<device>_...`,
      basir.rebuild.home). That room is the robot's map turned +Y up (basir.rebuild.walk.POSED_TO_ROOM), so it is
      turned back. Its objects are merged over several views, with single views dropped. In the Gazebo home the
      room's "trash can" (the green bottle) was 0.2 m from the truth, while the live sighting the locator ranked
      first was 1.7 m away (2026-12-22).
    - Then a sighting in the robot's own map (`map_world`, robot-map), used as it is.
    - Anything else (a phone's world) is not in the robot's frame: None.
    """
    from basir.rebuild.walk import POSED_TO_ROOM

    back = np.linalg.inv(POSED_TO_ROOM)
    placed = [s for s in sightings if getattr(s, "position", None) is not None]
    for s in placed:
        if getattr(s, "world", None) == home_world and str(getattr(s, "session", "")).startswith(f"scan_{device}_"):
            p = back @ np.array([*s.position[:3], 1.0])
            return [float(v) for v in p[:3]], s
    for s in placed:
        if map_world is not None and getattr(s, "world", None) == map_world:
            return [float(v) for v in s.position], s
    return None
