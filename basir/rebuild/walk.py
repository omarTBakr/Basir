"""Rebuild one recorded walk's map with a multi-view model (docs/54).

    frames (the ones the phone's tracker posed) -> overlapping chunks through the model -> one frame (join_chunks)
    -> metres (the phone's depth, or Depth Anything V2 with the phone's calibrated scale) -> upright (gravity)
    -> fused like the live map (2 cm voxels, depth edges dropped) -> scored (free-space violations)

`rebuild_recording` takes the model as a callable so tests run it with a fake; `VggtModel` is the real one.
"""

from __future__ import annotations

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
    ChunkResult,
    chunk_starts,
    free_space_violations,
    gravity_rotation,
    join_chunks,
    metric_scale,
    umeyama,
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
    up: np.ndarray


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


def read_estimated(root: Path) -> dict[float, Estimated]:
    """timestamp -> the tracker's pose, segment and camera-frame up (estimated.txt; empty if the file is absent)."""
    path = root / "estimated.txt"
    out: dict[float, Estimated] = {}
    if not path.exists():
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
) -> Rebuilt:
    """The walk's frames through the model in chunks, joined, in metres, upright, fused and scored; `progress`
    (stage, done, total) after each chunk (docs/57)."""
    step = progress or (lambda stage, done, total: None)
    estimated = estimated or {}
    started = time.monotonic()
    rgbs = [f.rgb for f in frames]
    chunks = []
    starts = chunk_starts(len(frames), chunk, overlap)
    step("vggt", 0, len(starts))
    for n, s in enumerate(starts):
        idx = list(range(s, min(len(frames), s + chunk)))
        chunks.append(model([rgbs[i] for i in idx], idx))
        logger.info("Chunk %d/%d: frames %d-%d", n + 1, len(starts), idx[0], idx[-1])
        step("vggt", n + 1, len(starts))
    step("fuse", 0, 1)
    joined = join_chunks(len(frames), chunks)
    sized = [
        cv2.resize(ref, (d.shape[1], d.shape[0]), interpolation=cv2.INTER_NEAREST)
        for ref, d in zip(reference, joined.depths, strict=True)
    ]
    metres = metric_scale(joined.depths, sized, FAR_M)
    turn, spread = np.eye(3), None
    ups = [estimated[f.timestamp].up for f in frames if f.timestamp in estimated]
    if len(ups) == len(frames):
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
    mesh = None
    if make_mesh:  # docs/57: the solid room, straight from the posed depth maps (TSDF)
        from basir.rebuild.mesh import tsdf_mesh

        step("mesh", 0, len(depths))
        mesh = tsdf_mesh(depths, joined.intrinsics, poses, rgbs, lambda done, total: step("mesh", done, total))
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
    )
    if mesh is not None:
        report.triangles = len(mesh.triangles)
    half = [d.astype(np.float16) for d in depths]
    return Rebuilt(report, timestamps, poses, xyz, rgb, half, list(joined.intrinsics), mesh)


def rebuild_recording(
    root: Path,
    model: Model,
    settings: Any,
    chunk: int = 24,
    overlap: int = 8,
    progress: Callable[[str, int, int], None] | None = None,
) -> Rebuilt:
    """A datasets/phone_* recording: the frames its tracker posed (all frames if it has no estimate)."""
    from basir.estimate.offline import load_frames

    estimated = read_estimated(root)
    frames = load_frames(root, 0)
    if estimated:
        frames = [f for f in frames if f.timestamp in estimated]
    if len(frames) < 2:
        raise ValueError(f"{root.name} has fewer than 2 frames to rebuild")
    reference = reference_depths(frames, root, settings, progress)
    return rebuild_frames(root.name, frames, reference, model, estimated, chunk, overlap, progress)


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
