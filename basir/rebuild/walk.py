"""Rebuild one recorded walk's map with a multi-view model (docs/54).

    frames (the ones the phone's tracker posed) -> overlapping chunks through the model -> one frame (join_chunks)
    -> metres (the phone's depth, or Depth Anything V2 with the phone's calibrated scale) -> upright (gravity)
    -> fused like the live map (2 cm voxels, depth edges dropped) -> scored (free-space violations)

`rebuild_recording` takes the model as a callable so tests run it with a fake; `VggtModel` is the real one.

A recording whose every frame came with its own pose and no depth (the robot's, posed on its LiDAR map, docs/61) is
built by `rebuild_posed` instead, with no multi-view model.
- Those poses are already metric and consistent, about 10 cm in the Gazebo home. VGGT was not: on the simulated
  home's plain walls its chunks joined with scales 0.45-1.34 and its camera path was 2.3 m (RMS) off the robot's,
  so the free-space check failed at 82 %.
- The robot's depth (Depth Anything V2 times the LiDAR-measured scale) is fused at the robot's poses.
- The map is turned from z-up to +Y up without moving it: room = (x, z, -y) of the robot's map. That keeps the two
  worlds one fixed turn apart for the robot's go-to (`POSED_TO_ROOM`).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
import json
import logging
from pathlib import Path
import time
from typing import Any

import cv2
import numpy as np

from basir.core.geometry import depth_to_points, transform_points
from basir.core.types import Frame
from basir.rebuild.geometry import (
    MIN_DEPTH_M,
    ChunkJoiner,
    ChunkResult,
    chunk_starts,
    free_space_violations,
    gravity_rotation,
    metric_scale,
    room_frame,
    umeyama,
    unproject,
)
from basir.spatial.live_map import VoxelMap

logger = logging.getLogger("basir.rebuild.walk")

VOXEL_M = 0.02
FAR_M = 3.5  # like the live map's estimated-depth range
EDGE_RELATIVE = 0.04  # like mapping.EDGE_RELATIVE
COLUMNS = 160  # pixels fused per row, like mapping.TARGET_COLUMNS
DROP_UNSURE = 0.3  # the least confident share of each depth map is not fused
CHECK_EVERY = 5  # every 5th frame checks the map for violations

Model = Callable[[list[np.ndarray], list[int]], ChunkResult]


@dataclass
class Estimated:
    """What the phone's tracker said about one frame (estimated.txt)."""

    pose: np.ndarray
    segment: str
    up: np.ndarray  # up in the camera's own axes (x right, y down, z forward): gravity measured by the phone


@dataclass
class SegmentOffset:
    name: str
    frames: int
    rms_m: float  # how far the live positions were from the rebuilt ones, after the best rigid fit


@dataclass
class RebuildReport:
    recording: str
    frames: int
    chunk: int
    overlap: int
    seconds: float
    metres_per_unit: float
    join_scale_min: float
    join_scale_max: float
    gravity_spread_deg: float | None
    points: int
    violations: float
    peak_gib: float = 0.0
    segments: list[SegmentOffset] = field(default_factory=list)
    triangles: int = 0  # docs/57: the solid room's mesh (0 = none)
    # docs/57: an upright room. Chunks whose gravity was not trusted (joined with a free tilt), the floor's leftover
    # tilt after gravity, and the turn that put the walls on the axes (None = no floor / no walls seen)
    unlevelled_chunks: int = 0
    floor_tilt_deg: float | None = None
    wall_yaw_deg: float | None = None
    timings: dict[str, float] = field(default_factory=dict)  # seconds per part of the build


@dataclass
class Rebuilt:
    report: RebuildReport
    timestamps: list[float]
    poses: list[np.ndarray]  # world-from-camera, metres, +Y up
    xyz: np.ndarray
    rgb: np.ndarray
    # per frame, for the home scan (docs/57): metric depth at the model's size (0 = dropped as unsure), float16, and
    # the intrinsics for that size
    depths: list[np.ndarray] = field(default_factory=list)
    intrinsics: list[np.ndarray] = field(default_factory=list)
    mesh: Any = None  # docs/57: the solid room (open3d TriangleMesh), None when not made


def read_gravity(root: Path) -> dict[float, np.ndarray]:
    """timestamp -> the phone's measured up in camera axes (imu.txt's gravity columns; empty if absent or zero)."""
    path = root / "imu.txt"
    out: dict[float, np.ndarray] = {}
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        if line.startswith("#") or not line.strip():
            continue
        v = line.split()
        g = np.array([float(x) for x in v[1:4]])
        if np.linalg.norm(g) > 1e-6:
            out[float(v[0])] = g / np.linalg.norm(g)
    return out


def read_world_up(root: Path) -> np.ndarray | None:
    """The world up estimated.txt recorded (its last three columns) for at least 95 % of its frames, else None. A
    frame before the robot's first pose carries the phone default (0 -1 0); it has no pose to rebuild anyway."""
    path = root / "estimated.txt"
    if not path.exists():
        return None
    ups = Counter(
        tuple(round(float(x), 3) for x in line.split()[-3:])
        for line in path.read_text().splitlines()
        if line.strip() and not line.startswith("#")
    )
    if not ups:
        return None
    up, count = ups.most_common(1)[0]
    return np.array(up) if count >= 0.95 * sum(ups.values()) else None


def read_estimated(root: Path) -> dict[float, Estimated]:
    """timestamp -> the tracker's pose, segment and camera-frame up (estimated.txt; empty if the file is absent).

    estimated.txt's last three columns are the up of the tracker's *world* (docs/38), not the camera's: they match
    the camera's only until the world changes (a session that joined the +Y-up home world writes 0 1 0 for every
    frame). The camera's own up is the phone's gravity in imu.txt; without it, the world's up turned into the
    camera by the tracker's pose."""
    path = root / "estimated.txt"
    out: dict[float, Estimated] = {}
    if not path.exists():
        return out
    gravity = read_gravity(root)
    for line in path.read_text().splitlines():
        if line.startswith("#") or not line.strip():
            continue
        v = line.split()
        t = float(v[0])
        pose = np.array([float(x) for x in v[2:18]]).reshape(4, 4)
        world_up = np.array([float(x) for x in v[-3:]])
        up = gravity.get(t)
        if up is None:
            up = pose[:3, :3].T @ world_up
        out[t] = Estimated(pose, v[1], up)
    return out
    for line in path.read_text().splitlines():
        if line.startswith("#") or not line.strip():
            continue
        v = line.split()
        pose = np.array([float(x) for x in v[2:18]]).reshape(4, 4)
        out[float(v[0])] = Estimated(pose, v[1], np.array([float(x) for x in v[-3:]]))
    return out


def edges_dropped(depth: np.ndarray, relative: float = EDGE_RELATIVE) -> np.ndarray:
    """Depth with pixels on a depth edge set to 0 (they smear between near and far: mapping.smooth_surfaces)."""
    d = np.pad(depth, 1, mode="edge")
    centre = d[1:-1, 1:-1]
    keep = centre > 0
    for n in (d[:-2, 1:-1], d[2:, 1:-1], d[1:-1, :-2], d[1:-1, 2:]):
        keep &= (n > 0) & (np.abs(n - centre) <= relative * centre)
    return np.where(keep, depth, 0.0)


def fuse(
    depths: list[np.ndarray], intrinsics: list[np.ndarray], poses: list[np.ndarray], rgbs: list[np.ndarray]
) -> tuple[np.ndarray, np.ndarray]:
    """One cloud from posed depth maps, 2 cm voxels, every hit shown (the depth is already filtered)."""
    vmap = VoxelMap(VOXEL_M, 5_000_000, 1)
    for depth, k, pose, rgb in zip(depths, intrinsics, poses, rgbs, strict=True):
        d = edges_dropped(depth)
        stride = max(1, round(d.shape[1] / COLUMNS))
        points, rows, cols = depth_to_points(d, k, stride, 0.2, FAR_M)
        colour = cv2.resize(rgb, (d.shape[1], d.shape[0]), interpolation=cv2.INTER_AREA)[rows, cols]
        vmap.insert(transform_points(pose, points), colour)
    return vmap.points()


PREVIEW_VOXEL_M = 0.05
PREVIEW_MAX_POINTS = 400_000
PREVIEW_EVERY_S = 10.0  # the Console reloads the preview when it changes: not more often than this
PREVIEW_STRIDE = 6  # one depth pixel in this many per row and column


class BuildPreview:
    """The room as far as it is built (docs/57): each newly placed frame's confident depth as points in model units,
    turned into metres and upright with what is known so far (the final fit can still shift it a little).

    Points are kept one per 5 cm cell as they come (cells measured with the first metres-per-unit estimate), so
    each chunk costs the same however much of the room is built; `cloud` only scales and turns them."""

    def __init__(
        self,
        joiner: ChunkJoiner,
        rgbs: list[np.ndarray],
        reference: list[np.ndarray],
        ups: list[np.ndarray] | None,
    ) -> None:
        self.joiner, self.rgbs, self.reference, self.ups = joiner, rgbs, reference, ups
        self.xyz: list[np.ndarray] = []
        self.rgb: list[np.ndarray] = []
        self.ratios: list[float] = []
        self.placed: list[int] = []
        self.cells: set[tuple[int, int, int]] = set()
        self.cell: float | None = None  # model units per 5 cm cell, fixed by the first depth ratio
        self.waiting: list[tuple[np.ndarray, np.ndarray]] = []  # points placed before any ratio was known

    def add(self, frames: list[int]) -> None:
        j = self.joiner
        for i in frames:
            depth, conf, k, pose = j.depths[i], j.confidence[i], j.intrinsics[i], j.poses[i]
            assert depth is not None and conf is not None and k is not None and pose is not None
            ref = cv2.resize(self.reference[i], (depth.shape[1], depth.shape[0]), interpolation=cv2.INTER_NEAREST)
            ok = (ref > MIN_DEPTH_M) & (ref < FAR_M) & (depth > 0)
            if ok.sum() > 100:
                self.ratios.append(float(np.median(ref[ok] / depth[ok])))
            mask = (conf >= np.quantile(conf, DROP_UNSURE)) & (depth > 0)
            grid = np.zeros_like(mask)
            grid[::PREVIEW_STRIDE, ::PREVIEW_STRIDE] = True
            mask &= grid
            colour = cv2.resize(self.rgbs[i], (depth.shape[1], depth.shape[0]), interpolation=cv2.INTER_AREA)
            self.waiting.append((unproject(depth, k, pose, mask).astype(np.float32), colour[mask]))
            self.placed.append(i)
        if self.cell is None and self.ratios:
            self.cell = PREVIEW_VOXEL_M / self.ratios[0]
        if self.cell is not None:
            for xyz, rgb in self.waiting:
                self._keep(xyz, rgb)
            self.waiting = []

    def _keep(self, xyz: np.ndarray, rgb: np.ndarray) -> None:
        """Only the points in cells not seen yet."""
        assert self.cell is not None
        keys, first = np.unique(np.floor(xyz / self.cell).astype(np.int64), axis=0, return_index=True)
        new = [n for n, key in enumerate(map(tuple, keys.tolist())) if key not in self.cells]
        self.cells.update(tuple(keys[n]) for n in new)
        self.xyz.append(xyz[first[new]])
        self.rgb.append(rgb[first[new]])

    def cloud(self) -> tuple[np.ndarray, np.ndarray]:
        """(xyz metres +Y up, rgb uint8), one point per ~5 cm cell; empty before any frame has depth to compare."""
        if not self.xyz or not self.ratios:
            return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.uint8)
        xyz, rgb = np.concatenate(self.xyz), np.concatenate(self.rgb)
        if len(xyz) > PREVIEW_MAX_POINTS:
            keep = np.random.default_rng(0).choice(len(xyz), PREVIEW_MAX_POINTS, replace=False)
            xyz, rgb = xyz[keep], rgb[keep]
        xyz = xyz * float(np.median(self.ratios))
        if self.ups is not None:
            poses = [self.joiner.poses[i] for i in self.placed]
            turn, _ = gravity_rotation(poses, [self.ups[i] for i in self.placed])  # type: ignore[arg-type]
            xyz = xyz @ turn.T
        return xyz.astype(np.float32), rgb.astype(np.uint8)


def thinned(xyz: np.ndarray, rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """One point per 5 cm cell, at most PREVIEW_MAX_POINTS: light enough to send to the browser every few seconds."""
    _, first = np.unique(np.floor(xyz / PREVIEW_VOXEL_M).astype(np.int64), axis=0, return_index=True)
    if len(first) > PREVIEW_MAX_POINTS:
        first = np.random.default_rng(0).choice(first, PREVIEW_MAX_POINTS, replace=False)
    return xyz[first].astype(np.float32), rgb[first].astype(np.uint8)


def segment_offsets(
    timestamps: list[float], poses: list[np.ndarray], estimated: dict[float, Estimated]
) -> list[SegmentOffset]:
    """Per tracking segment: how far its live camera positions were from the rebuilt ones (best rigid fit)."""
    by_segment: dict[str, list[int]] = {}
    for i, t in enumerate(timestamps):
        if t in estimated:
            by_segment.setdefault(estimated[t].segment, []).append(i)
    out = []
    for name, idx in by_segment.items():
        if len(idx) < 3:
            continue
        live = np.stack([estimated[timestamps[i]].pose[:3, 3] for i in idx])
        rebuilt = np.stack([poses[i][:3, 3] for i in idx])
        if np.ptp(live, axis=0).max() < 1e-6:
            continue
        scale, r, shift = umeyama(live, rebuilt)  # the live map's own scale error is part of the fit, not the offset
        moved = scale * live @ r.T + shift
        out.append(SegmentOffset(name, len(idx), round(float(np.sqrt(((moved - rebuilt) ** 2).sum(1).mean())), 3)))
    return out


def reference_depths(
    frames: list[Frame], root: Path, settings: Any, progress: Callable[[str, int, int], None] | None = None
) -> list[np.ndarray]:
    """Metric depth of each frame: the phone's own when it has a depth sensor, else Depth Anything V2 (cached under
    outputs/depth_cache/) times the phone's calibrated depth scale."""
    if all(f.depth is not None for f in frames):
        return [f.depth for f in frames]  # type: ignore[misc]
    from basir.estimate.calibration import DepthScales
    from basir.estimate.offline import cached_depths, device_of

    device = device_of(root)
    scales = DepthScales(settings.devices_file.with_name("depth_scales.json"))
    scale = (scales.get(device) if device else None) or 1.0
    tick = (lambda done, total: progress("depth", done, total)) if progress is not None else None
    depths = cached_depths(frames, settings.outputs_dir / "depth_cache" / f"{root.name}.npz", progress=tick)
    return [d * scale for d in depths]


def rebuild_frames(
    name: str,
    frames: list[Frame],
    reference: list[np.ndarray],
    model: Model,
    estimated: dict[float, Estimated] | None = None,
    chunk: int = 24,
    overlap: int = 8,
    progress: Callable[[str, int, int], None] | None = None,
    make_mesh: bool = True,
    preview: Callable[[np.ndarray, np.ndarray], None] | None = None,
) -> Rebuilt:
    """The walk's frames through the model in chunks, joined, in metres, upright, fused and scored; `progress`
    (stage, done, total) after each chunk, `preview` (xyz, rgb) of the room so far every few seconds (docs/57)."""
    step = progress or (lambda stage, done, total: None)
    estimated = estimated or {}
    started = time.monotonic()
    rgbs = [f.rgb for f in frames]
    all_ups = [estimated[f.timestamp].up for f in frames if f.timestamp in estimated]
    ups = all_ups if len(all_ups) == len(frames) else None
    joiner = ChunkJoiner(len(frames), ups)  # with gravity: every chunk upright, joined by a turn about the vertical
    shown = BuildPreview(joiner, rgbs, reference, ups)
    timings = {"model": 0.0, "join": 0.0, "preview": 0.0}
    last_preview = time.monotonic()
    starts = chunk_starts(len(frames), chunk, overlap)
    step("vggt", 0, len(starts))
    for n, s in enumerate(starts):
        idx = list(range(s, min(len(frames), s + chunk)))
        t0 = time.monotonic()
        result = model([rgbs[i] for i in idx], idx)
        t1 = time.monotonic()
        placed = joiner.add(result)
        t2 = time.monotonic()
        if preview is not None:
            shown.add(placed)
            if time.monotonic() - last_preview >= PREVIEW_EVERY_S or n == len(starts) - 1:
                preview(*shown.cloud())
                last_preview = time.monotonic()
        t3 = time.monotonic()
        timings["model"] += t1 - t0
        timings["join"] += t2 - t1
        timings["preview"] += t3 - t2
        logger.info(
            "Chunk %d/%d: frames %d-%d (model %.1f s, join %.1f s, preview %.1f s)",
            *(n + 1, len(starts), idx[0], idx[-1], t1 - t0, t2 - t1, t3 - t2),
        )
        step("vggt", n + 1, len(starts))
    t_fuse = time.monotonic()
    step("fuse", 0, 1)
    joined = joiner.joined()
    sized = [
        cv2.resize(ref, (d.shape[1], d.shape[0]), interpolation=cv2.INTER_NEAREST)
        for ref, d in zip(reference, joined.depths, strict=True)
    ]
    metres = metric_scale(joined.depths, sized, FAR_M)
    turn, spread = np.eye(3), None
    if ups is not None:
        turn, spread = gravity_rotation(joined.poses, ups)
    upright = np.eye(4)
    upright[:3, :3] = turn
    poses, depths = [], []
    for pose, depth, conf in zip(joined.poses, joined.depths, joined.confidence, strict=True):
        p = pose.copy()
        p[:3, 3] *= metres
        poses.append(upright @ p)
        depths.append(np.where(conf >= np.quantile(conf, DROP_UNSURE), depth * metres, 0.0).astype(np.float32))
    xyz, rgb = fuse(depths, joined.intrinsics, poses, rgbs)
    room, level = room_frame(xyz) if len(xyz) else (np.eye(4), {"floor_tilt_deg": None, "wall_yaw_deg": None})
    poses = [room @ p for p in poses]  # on its floor (y = 0), walls on the axes: cloud, mesh and objects alike
    xyz = (xyz @ room[:3, :3].T + room[:3, 3]).astype(np.float32)
    logger.info("Room levelled: %s", level)
    timings["fuse"] = time.monotonic() - t_fuse
    if preview is not None and len(xyz):
        preview(*thinned(xyz, rgb))  # the finished cloud replaces the rough one while the solid room is made
    mesh = None
    if make_mesh:  # docs/57: the solid room, straight from the posed depth maps (TSDF)
        from basir.rebuild.mesh import tsdf_mesh

        step("mesh", 0, len(depths))
        t_mesh = time.monotonic()
        mesh = tsdf_mesh(depths, joined.intrinsics, poses, rgbs, lambda done, total: step("mesh", done, total))
        timings["mesh"] = time.monotonic() - t_mesh
    checks = [(d, k, p) for d, k, p in zip(depths, joined.intrinsics, poses, strict=True)][::CHECK_EVERY]
    timestamps = [f.timestamp for f in frames]
    report = RebuildReport(
        recording=name,
        frames=len(frames),
        chunk=chunk,
        overlap=overlap,
        seconds=round(time.monotonic() - started, 1),
        metres_per_unit=round(metres, 4),
        join_scale_min=round(min(joined.join_scales[1:], default=1.0), 3),
        join_scale_max=round(max(joined.join_scales[1:], default=1.0), 3),
        gravity_spread_deg=None if spread is None else round(spread, 2),
        points=len(xyz),
        violations=round(free_space_violations(xyz, checks), 4),
        segments=segment_offsets(timestamps, poses, estimated),
        unlevelled_chunks=joiner.unlevelled,
        floor_tilt_deg=level["floor_tilt_deg"],
        wall_yaw_deg=level["wall_yaw_deg"],
        timings={k: round(v, 1) for k, v in timings.items()},
    )
    if mesh is not None:
        report.triangles = len(mesh.triangles)
    half = [d.astype(np.float16) for d in depths]
    return Rebuilt(report, timestamps, poses, xyz, rgb, half, list(joined.intrinsics), mesh)


POSED_TO_ROOM = np.array([[1.0, 0, 0, 0], [0, 0, 1.0, 0], [0, -1.0, 0, 0], [0, 0, 0, 1.0]])  # z-up map -> +Y up room


def is_posed(root: Path) -> bool:
    """True for a recording where (nearly) every frame brought its own pose and none brought depth (session.json):
    the robot's, posed by its LiDAR map. A frame or two before the first pose is normal (2240 of 2241 in a Gazebo
    scan); those are left out because only frames in estimated.txt are rebuilt."""
    try:
        data = json.loads((root / "session.json").read_text())
    except (OSError, ValueError):
        return False
    frames = int(data.get("frames") or 0)
    posed = int(data.get("pose_frames") or 0)
    return frames > 0 and posed >= 0.95 * frames and not data.get("depth_frames")


LEVEL_MAX_PITCH = 0.2  # sine of the camera's pitch: within about 11 degrees of level
MIN_LEVEL_FRAMES = 20


def level_frames(frames: list[Frame], estimated: dict[float, Estimated], up: np.ndarray) -> list[Frame]:
    """The robot's frames with the camera about level: its look-around views at each stop (docs/61).

    While driving the robot tilts the camera down for low obstacles. Those views are mostly floor, and a monocular
    depth's floor is slightly curved, so they clutter the room. On a Gazebo scan the free-space check gave 38 % with
    the 255 tilted frames and 10 % with the 16 level ones. All frames are kept when fewer than MIN_LEVEL_FRAMES are
    level (an older recording, or a robot that never looked around)."""
    level = [f for f in frames if abs(float(estimated[f.timestamp].pose[:3, 2] @ up)) < LEVEL_MAX_PITCH]
    return level if len(level) >= MIN_LEVEL_FRAMES else frames


def rebuild_posed(
    name: str,
    frames: list[Frame],
    reference: list[np.ndarray],
    poses_by_time: dict[float, np.ndarray],
    up: np.ndarray,
    progress: Callable[[str, int, int], None] | None = None,
    make_mesh: bool = True,
    preview: Callable[[np.ndarray, np.ndarray], None] | None = None,
) -> Rebuilt:
    """Fuse each frame's metric depth at its own pose (no multi-view model); `up` is the poses' world up."""
    step = progress or (lambda stage, done, total: None)
    started = time.monotonic()
    turn = np.eye(4)
    if np.allclose(up, [0, 0, 1], atol=1e-3):
        turn = POSED_TO_ROOM
    elif not np.allclose(up, [0, 1, 0], atol=1e-3):
        raise ValueError(f"posed frames with an unexpected world up {up.tolist()}")
    rgbs = [f.rgb for f in frames]
    poses = [turn @ poses_by_time[f.timestamp] for f in frames]
    intrinsics = []
    for f, depth in zip(frames, reference, strict=True):
        k = f.intrinsics.K.copy()
        k[0] *= depth.shape[1] / f.rgb.shape[1]
        k[1] *= depth.shape[0] / f.rgb.shape[0]
        intrinsics.append(k)
    depths = [np.where((d > MIN_DEPTH_M) & (d < FAR_M), d, 0.0).astype(np.float32) for d in reference]
    step("fuse", 0, 1)
    t_fuse = time.monotonic()
    xyz, rgb = fuse(depths, intrinsics, poses, rgbs)
    timings = {"fuse": time.monotonic() - t_fuse}
    if preview is not None and len(xyz):
        preview(*thinned(xyz, rgb))
    mesh = None
    if make_mesh:
        from basir.rebuild.mesh import tsdf_mesh

        step("mesh", 0, len(depths))
        t_mesh = time.monotonic()
        mesh = tsdf_mesh(depths, intrinsics, poses, rgbs, lambda done, total: step("mesh", done, total))
        timings["mesh"] = time.monotonic() - t_mesh
    checks = list(zip(depths, intrinsics, poses, strict=True))[::CHECK_EVERY]
    report = RebuildReport(
        recording=name,
        frames=len(frames),
        chunk=0,
        overlap=0,
        seconds=round(time.monotonic() - started, 1),
        metres_per_unit=1.0,
        join_scale_min=1.0,
        join_scale_max=1.0,
        gravity_spread_deg=0.0,
        points=len(xyz),
        violations=round(free_space_violations(xyz, checks), 4),
        timings={k: round(v, 1) for k, v in timings.items()},
    )
    if mesh is not None:
        report.triangles = len(mesh.triangles)
    half = [d.astype(np.float16) for d in depths]
    timestamps = [f.timestamp for f in frames]
    return Rebuilt(report, timestamps, poses, xyz, rgb, half, intrinsics, mesh)


KEEP_TURN_DEG, KEEP_MOVE_M = 4.0, 0.08  # docs/57: a frame is new enough once the phone turned or moved this much


def sharpness(rgb: np.ndarray) -> float:
    """Variance of the Laplacian on a quarter-size grey copy: higher = sharper (less motion blur)."""
    grey = cv2.cvtColor(cv2.resize(rgb, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(grey, cv2.CV_64F).var())


def select_frames(frames: list[Frame], estimated: dict[float, Estimated]) -> list[Frame]:
    """The frames worth rebuilding (docs/57): at ~7 fps neighbours repeat each other, so a frame is taken once the
    tracker says the phone turned KEEP_TURN_DEG or moved KEEP_MOVE_M since the last one taken (or its tracking
    segment changed), and from each such run the sharpest frame stands for it. About a third of a walk's frames."""
    if len(frames) < 3 or not all(f.timestamp in estimated for f in frames):
        return frames
    kept = [frames[0]]
    run: list[Frame] = []
    for f in frames[1:]:
        last, now = estimated[kept[-1].timestamp], estimated[f.timestamp]
        turn = last.pose[:3, :3].T @ now.pose[:3, :3]
        degrees = np.degrees(np.arccos(np.clip((np.trace(turn) - 1) / 2, -1, 1)))
        moved = np.linalg.norm(now.pose[:3, 3] - last.pose[:3, 3])
        run.append(f)
        if degrees >= KEEP_TURN_DEG or moved >= KEEP_MOVE_M or now.segment != last.segment:
            kept.append(max(run, key=lambda r: sharpness(r.rgb)) if now.segment == last.segment else f)
            run = []
    if kept[-1] is not frames[-1]:
        kept.append(frames[-1])
    return kept


def rebuild_recording(
    root: Path,
    model: Model,
    settings: Any,
    chunk: int = 24,
    overlap: int = 8,
    progress: Callable[[str, int, int], None] | None = None,
    preview: Callable[[np.ndarray, np.ndarray], None] | None = None,
) -> Rebuilt:
    """A datasets/phone_* recording: the frames its tracker posed (all frames if it has no estimate)."""
    from basir.estimate.offline import load_frames

    estimated = read_estimated(root)
    frames = load_frames(root, 0)
    posed_up = read_world_up(root) if is_posed(root) and estimated else None
    if estimated:
        frames = [f for f in frames if f.timestamp in estimated]
        recorded = len(frames)
        if posed_up is not None:
            frames = level_frames(frames, estimated, posed_up)  # before thinning, so tilted ones don't crowd them out
        frames = select_frames(frames, estimated)
        logger.info(
            "%s: %d of %d frames kept (one per %g degrees or %g m)",
            root.name,
            len(frames),
            recorded,
            KEEP_TURN_DEG,
            KEEP_MOVE_M,
        )
    if len(frames) < 2:
        raise ValueError(f"{root.name} has fewer than 2 frames to rebuild")
    reference = reference_depths(frames, root, settings, progress)
    if posed_up is not None:
        logger.info("%s: posed frames, fused at their own poses (no multi-view model)", root.name)
        poses = {t: e.pose for t, e in estimated.items()}
        return rebuild_posed(root.name, frames, reference, poses, posed_up, progress, preview=preview)
    return rebuild_frames(root.name, frames, reference, model, estimated, chunk, overlap, progress, preview=preview)


def write_outputs(rebuilt: Rebuilt, folder: Path) -> dict[str, Path]:
    """cloud.ply (metres, +Y up), poses.txt (t + T_world_cam row-major per frame) and report.json."""
    import open3d as o3d

    folder.mkdir(parents=True, exist_ok=True)
    ply, poses, report = folder / "cloud.ply", folder / "poses.txt", folder / "report.json"
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(rebuilt.xyz.astype(np.float64)))
    cloud.colors = o3d.utility.Vector3dVector(rebuilt.rgb.astype(np.float64) / 255)
    o3d.io.write_point_cloud(ply, cloud)
    lines = ["# rebuilt: t T_world_cam(16, row-major), metres, +Y up"]
    lines += [
        f"{t:.6f} " + " ".join(f"{v:.6f}" for v in p.reshape(-1))
        for t, p in zip(rebuilt.timestamps, rebuilt.poses, strict=True)
    ]
    poses.write_text("\n".join(lines) + "\n")
    report.write_text(json.dumps(asdict(rebuilt.report), indent=2))
    files = {"ply": ply, "poses": poses, "report": report}
    if rebuilt.mesh is not None and len(rebuilt.mesh.triangles):  # docs/57: the solid room next to the cloud
        files["mesh"] = folder / "mesh.ply"
        o3d.io.write_triangle_mesh(files["mesh"], rebuilt.mesh, write_ascii=False, compressed=False)
    return files
