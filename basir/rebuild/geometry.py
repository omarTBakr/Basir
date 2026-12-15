"""Pure geometry of the after-walk map rebuild (docs/54): no GPU, no model.

- `chunk_starts`: overlapping chunks of a walk (a multi-view model sees one chunk at a time).
- `umeyama`: the similarity (scale, rotation, shift) that best maps one point set onto another.
- `join_chunks`: chunk results (camera poses + depth, each chunk in its own frame and scale) into one frame, each
  chunk aligned on the depth points of the frames it shares with the walk so far.
- `metric_scale`: model units -> metres, the median depth ratio against a metric reference.
- `gravity_rotation`: the rotation that stands the map upright (+Y up) from each frame's gravity reading.
- `free_space_violations`: the clutter score: the share of points floating in space another view saw as empty.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

MIN_DEPTH_M = 0.2
VIOLATION_RELATIVE, VIOLATION_MARGIN_M = 0.1, 0.05  # in front of the measured depth by more than 10 % + 5 cm
JOIN_EVERY_PX = 7  # one depth pixel in this many is used to align chunks
JOIN_CONFIDENT = 0.5  # only pixels above the median confidence in both chunks


def chunk_starts(n: int, chunk: int, overlap: int) -> list[int]:
    """First frame of each chunk: every chunk shares `overlap` frames with the previous one, the last ends at n."""
    if chunk <= overlap or chunk < 2:
        raise ValueError("a chunk needs more frames than it shares")
    if n <= chunk:
        return [0]
    step = chunk - overlap
    starts = list(range(0, n - chunk + 1, step))
    if starts[-1] + chunk < n:
        starts.append(n - chunk)
    return starts


def umeyama(src: np.ndarray, dst: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """(s, R, t) with dst ~= s R src + t, least squares over N x 3 point pairs."""
    if len(src) < 3:
        raise ValueError("need at least 3 point pairs")
    ms, md = src.mean(0), dst.mean(0)
    a, b = src - ms, dst - md
    u, d, vt = np.linalg.svd(b.T @ a / len(src))
    flip = np.eye(3)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        flip[2, 2] = -1
    rotation = u @ flip @ vt
    variance = float(a.var(0).sum())
    scale = float(np.trace(np.diag(d) @ flip) / variance) if variance > 0 else 1.0
    return scale, rotation, md - scale * rotation @ ms


def unproject(depth: np.ndarray, k: np.ndarray, pose: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """World points of the pixels in `mask` (camera looks along +z, x right, y down; pose = world-from-camera)."""
    v, u = np.nonzero(mask)
    z = depth[v, u]
    cam = np.stack([(u - k[0, 2]) * z / k[0, 0], (v - k[1, 2]) * z / k[1, 1], z], 1)
    return cam @ pose[:3, :3].T + pose[:3, 3]


@dataclass
class ChunkResult:
    """One chunk from the model, in the chunk's own frame and units."""

    frames: list[int]  # indices into the walk
    poses: list[np.ndarray]  # world-from-camera 4x4
    depths: list[np.ndarray]  # H x W
    confidence: list[np.ndarray]  # H x W, higher = surer
    intrinsics: list[np.ndarray]  # 3 x 3, for the depth map's size


@dataclass
class Joined:
    """The whole walk in one frame (the first chunk's), in model units."""

    poses: list[np.ndarray]
    depths: list[np.ndarray]
    confidence: list[np.ndarray]
    intrinsics: list[np.ndarray]
    join_scales: list[float]  # each chunk's scale against the walk so far (1 = no drift)


class ChunkJoiner:
    """Chain the chunks as they come out of the model (docs/57: the room can be shown while it is built): each later
    chunk is moved (similarity) onto the depth points of the frames it shares with the walk so far."""

    def __init__(self, n: int) -> None:
        self.n = n
        self.poses: list[np.ndarray | None] = [None] * n
        self.depths: list[np.ndarray | None] = [None] * n
        self.confidence: list[np.ndarray | None] = [None] * n
        self.intrinsics: list[np.ndarray | None] = [None] * n
        self.scales: list[float] = []

    def add(self, chunk: ChunkResult) -> list[int]:
        """Place the chunk; returns the frames it placed for the first time."""
        poses, depths, confidence, intrinsics = self.poses, self.depths, self.confidence, self.intrinsics
        shared = [j for j, i in enumerate(chunk.frames) if poses[i] is not None]
        scale, rotation, shift = 1.0, np.eye(3), np.zeros(3)
        if shared:
            src, dst = [], []
            for j in shared:
                i = chunk.frames[j]
                before_c, now_c = confidence[i], chunk.confidence[j]
                assert before_c is not None and depths[i] is not None and intrinsics[i] is not None
                mask = (now_c >= np.quantile(now_c, JOIN_CONFIDENT)) & (
                    before_c >= np.quantile(before_c, JOIN_CONFIDENT)
                )
                mask &= np.indices(mask.shape).sum(0) % JOIN_EVERY_PX == 0
                mask &= (chunk.depths[j] > 0) & (depths[i] > 0)  # type: ignore[operator]
                src.append(unproject(chunk.depths[j], chunk.intrinsics[j], chunk.poses[j], mask))
                dst.append(unproject(depths[i], intrinsics[i], poses[i], mask))  # type: ignore[arg-type]
            scale, rotation, shift = umeyama(np.concatenate(src), np.concatenate(dst))
        self.scales.append(scale)
        placed = []
        for j, i in enumerate(chunk.frames):
            if poses[i] is not None:
                continue
            pose = np.eye(4)
            pose[:3, :3] = rotation @ chunk.poses[j][:3, :3]
            pose[:3, 3] = scale * rotation @ chunk.poses[j][:3, 3] + shift
            poses[i], depths[i] = pose, chunk.depths[j] * scale
            confidence[i], intrinsics[i] = chunk.confidence[j], chunk.intrinsics[j]
            placed.append(i)
        return placed

    def joined(self) -> Joined:
        missing = [i for i, p in enumerate(self.poses) if p is None]
        if missing:
            raise ValueError(f"frames {missing[:5]} are in no chunk")
        return Joined(self.poses, self.depths, self.confidence, self.intrinsics, self.scales)  # type: ignore[arg-type]


def join_chunks(n: int, chunks: Sequence[ChunkResult]) -> Joined:
    """Chain the chunks: each later chunk is moved (similarity) onto the depth points of the frames it shares."""
    joiner = ChunkJoiner(n)
    for chunk in chunks:
        joiner.add(chunk)
    return joiner.joined()


def metric_scale(depths: Sequence[np.ndarray], reference: Sequence[np.ndarray], far_m: float = 3.5) -> float:
    """Metres per model unit: the median over frames of the median ratio reference / model depth.

    `reference` is metric depth of the same frames at the same size (the phone's own depth, or Depth Anything V2
    with the phone's calibrated scale); pixels outside MIN_DEPTH_M..far_m are left out."""
    ratios = []
    for d, ref in zip(depths, reference, strict=True):
        ok = (ref > MIN_DEPTH_M) & (ref < far_m) & (d > 0)
        if ok.sum() > 100:
            ratios.append(float(np.median(ref[ok] / d[ok])))
    if not ratios:
        raise ValueError("no frame has depth to compare")
    return float(np.median(ratios))


def gravity_rotation(poses: Sequence[np.ndarray], ups: Sequence[np.ndarray]) -> tuple[np.ndarray, float]:
    """(R, spread): R turns the map so the mean up (each frame's camera-frame up, turned into the world) is +Y;
    spread is the median angle in degrees between each frame's up and that mean (0 = no tilt drift)."""
    world = np.stack([p[:3, :3] @ (u / np.linalg.norm(u)) for p, u in zip(poses, ups, strict=True)])
    mean = world.mean(0)
    mean /= np.linalg.norm(mean)
    spread = float(np.degrees(np.median(np.arccos(np.clip(world @ mean, -1, 1)))))
    target = np.array([0.0, 1.0, 0.0])
    axis = np.cross(mean, target)
    s, c = float(np.linalg.norm(axis)), float(mean @ target)
    if s < 1e-9:
        return (np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])), spread
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]]) / s
    return np.eye(3) + s * k + (1 - c) * (k @ k), spread  # Rodrigues


def free_space_violations(xyz: np.ndarray, checks: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray]]) -> float:
    """Share of points some checking view (depth, K, world-from-camera pose) saw as empty space: the point projects
    into it more than 10 % + 5 cm in front of the depth measured there. 0 = no floating copies."""
    if not len(xyz):
        return 0.0
    bad = np.zeros(len(xyz), bool)
    for depth, k, pose in checks:
        inverse = np.linalg.inv(pose)
        cam = xyz.astype(np.float64) @ inverse[:3, :3].T + inverse[:3, 3]
        z = cam[:, 2]
        ok = z > MIN_DEPTH_M
        u = np.full(len(z), -1)
        v = np.full(len(z), -1)
        u[ok] = np.round(k[0, 0] * cam[ok, 0] / z[ok] + k[0, 2]).astype(int)
        v[ok] = np.round(k[1, 1] * cam[ok, 1] / z[ok] + k[1, 2]).astype(int)
        inside = ok & (u >= 0) & (u < depth.shape[1]) & (v >= 0) & (v < depth.shape[0])
        measured = np.zeros(len(z))
        measured[inside] = depth[v[inside], u[inside]]
        bad |= inside & (measured > 0) & (z < measured * (1 - VIOLATION_RELATIVE) - VIOLATION_MARGIN_M)
    return float(bad.mean())
