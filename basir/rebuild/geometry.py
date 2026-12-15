"""Pure geometry of the after-walk map rebuild (docs/54): no GPU, no model.

- `chunk_starts`: overlapping chunks of a walk (a multi-view model sees one chunk at a time).
- `umeyama`: the similarity (scale, rotation, shift) that best maps one point set onto another.
- `join_chunks`: chunk results (camera poses + depth, each chunk in its own frame and scale) into one frame, each
  chunk aligned on the depth points of the frames it shares with the walk so far.
- With the phone's gravity (docs/57): each chunk is first stood upright on its own frames' gravity, then joined by
  scale, shift and a turn about the vertical only (`umeyama_yaw`), so tilt can never drift from chunk to chunk.
- `metric_scale`: model units -> metres, the median depth ratio against a metric reference.
- `gravity_rotation`: the rotation that stands the map upright (+Y up) from each frame's gravity reading.
- `level_on_floor` / `square_to_walls`: the finished room on its floor (y = 0) with its walls on the X and Z axes.
- `free_space_violations`: the clutter score: the share of points floating in space another view saw as empty.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

MIN_DEPTH_M = 0.2
VIOLATION_RELATIVE, VIOLATION_MARGIN_M = 0.1, 0.05  # in front of the measured depth by more than 10 % + 5 cm
JOIN_EVERY_PX = 7  # one depth pixel in this many is used to align chunks
JOIN_CONFIDENT = 0.5  # only pixels above the median confidence in both chunks
LEVEL_MAX_SPREAD_DEG = 10.0  # a chunk's frames agreeing on up within this: its gravity is trusted
JOIN_KEEP = 2.5  # robust join: refit on the point pairs within this many times the median residual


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


def umeyama_yaw(src: np.ndarray, dst: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """(s, R, t) with dst ~= s R src + t where R only turns about +Y: both point sets are already upright."""
    if len(src) < 3:
        raise ValueError("need at least 3 point pairs")
    ms, md = src.mean(0), dst.mean(0)
    a, b = src - ms, dst - md
    angle = np.arctan2((a[:, 2] * b[:, 0] - a[:, 0] * b[:, 2]).sum(), (a[:, 0] * b[:, 0] + a[:, 2] * b[:, 2]).sum())
    c, s_ = np.cos(angle), np.sin(angle)
    rotation = np.array([[c, 0.0, s_], [0.0, 1.0, 0.0], [-s_, 0.0, c]])
    turned = a @ rotation.T
    variance = float((a**2).sum())
    scale = float((turned * b).sum() / variance) if variance > 0 else 1.0
    return scale, rotation, md - scale * rotation @ ms


def robust_fit(
    src: np.ndarray, dst: np.ndarray, fit: Callable[[np.ndarray, np.ndarray], tuple[float, np.ndarray, np.ndarray]]
) -> tuple[float, np.ndarray, np.ndarray]:
    """Fit, drop the pairs far off the fit (wrong depth at an edge, a moving thing), fit again on the rest."""
    scale, rotation, shift = fit(src, dst)
    residual = np.linalg.norm(scale * src @ rotation.T + shift - dst, axis=1)
    keep = residual <= JOIN_KEEP * max(float(np.median(residual)), 1e-9)
    if keep.sum() >= max(3, len(src) // 2):
        scale, rotation, shift = fit(src[keep], dst[keep])
    return scale, rotation, shift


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
    chunk is moved (similarity) onto the depth points of the frames it shares with the walk so far.

    With `ups` (each walk frame's up in camera axes, from the phone's gravity) every chunk is first stood upright on
    its own frames, and the join may only turn it about the vertical: the walk is upright (+Y) from the first chunk
    and its tilt cannot drift. A chunk whose frames disagree on up by more than LEVEL_MAX_SPREAD_DEG keeps the full
    join (its gravity is not trusted) and is counted in `unlevelled`."""

    def __init__(self, n: int, ups: Sequence[np.ndarray] | None = None) -> None:
        self.n = n
        self.ups = ups
        self.unlevelled = 0
        self.poses: list[np.ndarray | None] = [None] * n
        self.depths: list[np.ndarray | None] = [None] * n
        self.confidence: list[np.ndarray | None] = [None] * n
        self.intrinsics: list[np.ndarray | None] = [None] * n
        self.scales: list[float] = []

    def add(self, chunk: ChunkResult) -> list[int]:
        """Place the chunk; returns the frames it placed for the first time."""
        poses, depths, confidence, intrinsics = self.poses, self.depths, self.confidence, self.intrinsics
        fit: Callable[[np.ndarray, np.ndarray], tuple[float, np.ndarray, np.ndarray]] = umeyama
        if self.ups is not None:
            level, spread = gravity_rotation(chunk.poses, [self.ups[i] for i in chunk.frames])
            if spread <= LEVEL_MAX_SPREAD_DEG:
                upright = []
                for pose in chunk.poses:
                    p = pose.copy()
                    p[:3, :3] = level @ pose[:3, :3]
                    p[:3, 3] = level @ pose[:3, 3]
                    upright.append(p)
                chunk = ChunkResult(chunk.frames, upright, chunk.depths, chunk.confidence, chunk.intrinsics)
                fit = umeyama_yaw
            else:
                self.unlevelled += 1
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
            scale, rotation, shift = robust_fit(np.concatenate(src), np.concatenate(dst), fit)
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


def join_chunks(n: int, chunks: Sequence[ChunkResult], ups: Sequence[np.ndarray] | None = None) -> Joined:
    """Chain the chunks: each later chunk is moved (similarity) onto the depth points of the frames it shares."""
    joiner = ChunkJoiner(n, ups)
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


# ---- the finished room on its floor, squared to its walls (docs/57) ------------------------------------------------
FLOOR_VOXEL_M = 0.05  # the room thinned to one point per 5 cm cell for the fits
FLOOR_LOW = 0.3  # the floor is looked for in the lowest 30 % of the room's heights
FLOOR_MAX_TILT_DEG = 15.0  # a plane tilted more than this from gravity's level is not the floor
FLOOR_INLIER_M = 0.03
FLOOR_MIN_SHARE = 0.05  # of the low points: fewer on the plane = no floor seen
FLOOR_MIN_WIDTH_M = 0.5  # the floor spreads both ways; a slice of a wall's foot is a thin line
FLOOR_MAX_BELOW = 0.05  # nearly nothing of the room is under its floor (a slice through a wall's foot has half)
WALL_NORMAL_MAX_Y = 0.2  # a point whose normal is this close to level is on a wall
NORMAL_NEIGHBOURS = 12


def _thin(xyz: np.ndarray, voxel: float = FLOOR_VOXEL_M, most: int = 200_000) -> np.ndarray:
    _, first = np.unique(np.floor(xyz / voxel).astype(np.int64), axis=0, return_index=True)
    if len(first) > most:
        first = np.random.default_rng(0).choice(first, most, replace=False)
    return xyz[first].astype(np.float64)


def _turn_onto_y(normal: np.ndarray) -> np.ndarray:
    """The smallest rotation taking the unit vector `normal` onto +Y."""
    target = np.array([0.0, 1.0, 0.0])
    axis = np.cross(normal, target)
    s, c = float(np.linalg.norm(axis)), float(normal @ target)
    if s < 1e-9:
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]]) / s
    return np.eye(3) + s * k + (1 - c) * (k @ k)


def level_on_floor(xyz: np.ndarray, iterations: int = 300) -> tuple[np.ndarray, float, float] | None:
    """(R, floor height after R, tilt in degrees) that lays the room's floor flat at its own height; None when no
    floor is seen. `xyz` is already roughly upright (+Y up, from gravity); the floor is the biggest plane among the
    lowest points whose normal is within FLOOR_MAX_TILT_DEG of +Y (RANSAC, then a least-squares fit)."""
    points = _thin(xyz)
    if len(points) < 100:
        return None
    low = points[points[:, 1] <= np.quantile(points[:, 1], FLOOR_LOW)]
    rng = np.random.default_rng(0)
    best: np.ndarray | None = None
    cos_max = np.cos(np.radians(FLOOR_MAX_TILT_DEG))
    for _ in range(iterations):
        a, b, c = low[rng.choice(len(low), 3, replace=False)]
        normal = np.cross(b - a, c - a)
        if np.linalg.norm(normal) < 1e-9:
            continue
        normal /= np.linalg.norm(normal)
        if normal[1] < 0:
            normal = -normal
        if normal[1] < cos_max:
            continue
        inliers = np.abs((low - a) @ normal) < FLOOR_INLIER_M
        if best is None or inliers.sum() > best.sum():
            best = inliers
    if best is None or best.sum() < FLOOR_MIN_SHARE * len(low):
        return None
    on = low[best]
    centre = on.mean(0)
    spread, axes = np.linalg.svd(on - centre, full_matrices=False)[1:]
    if spread[1] / np.sqrt(len(on)) * 4 < FLOOR_MIN_WIDTH_M:  # +-2 standard deviations across its narrow way
        return None
    normal = axes[2]
    if normal[1] < 0:
        normal = -normal
    tilt = float(np.degrees(np.arccos(np.clip(normal[1], -1, 1))))
    if tilt > FLOOR_MAX_TILT_DEG or ((points - centre) @ normal < -0.05).mean() > FLOOR_MAX_BELOW:
        return None
    rotation = _turn_onto_y(normal)
    return rotation, float((rotation @ centre)[1]), tilt


def normals(points: np.ndarray, k: int = NORMAL_NEIGHBOURS) -> np.ndarray:
    """Unit normals (unsigned) from each point's k nearest neighbours: the direction they spread least in."""
    from scipy.spatial import cKDTree  # type: ignore[import-untyped]

    _, idx = cKDTree(points).query(points, k=min(k, len(points)))
    near = points[idx] - points[idx].mean(1, keepdims=True)
    cov = np.einsum("nki,nkj->nij", near, near)
    return np.linalg.eigh(cov)[1][:, :, 0]  # the eigenvector of the smallest eigenvalue


def square_to_walls(xyz: np.ndarray) -> tuple[np.ndarray, float] | None:
    """(R about +Y, degrees) that puts the room's walls on the X and Z axes: the most common wall direction (normals
    near level, folded into 0-90 degrees) is turned onto X. None when no walls are seen."""
    points = _thin(xyz)
    if len(points) < 100:
        return None
    n = normals(points)
    wall = n[np.abs(n[:, 1]) < WALL_NORMAL_MAX_Y]
    if len(wall) < 50:
        return None
    heading = np.degrees(np.arctan2(wall[:, 2], wall[:, 0])) % 90.0
    counts = np.bincount(np.floor(heading).astype(int) % 90, minlength=90).astype(float)
    smooth = sum(np.roll(counts, d) for d in (-2, -1, 0, 1, 2))  # 5-degree window, round the 0/90 seam
    peak = int(np.argmax(smooth))
    near = (heading - peak + 45) % 90 - 45  # each wall heading relative to the peak, -45..45
    use = np.abs(near) <= 3
    degrees = float(peak + np.mean(near[use])) % 90.0  # refined on the wall headings near the peak
    if degrees > 45:
        degrees -= 90  # the smaller turn
    # turn by +degrees about +Y: a normal at heading h (atan2(z, x)) goes to h - degrees, the peak onto 0
    a = np.radians(degrees)
    rotation = np.array([[np.cos(a), 0.0, np.sin(a)], [0.0, 1.0, 0.0], [-np.sin(a), 0.0, np.cos(a)]])
    return rotation, degrees


def room_frame(xyz: np.ndarray) -> tuple[np.ndarray, dict[str, float | None]]:
    """The 4x4 that stands the (gravity-upright) room on its floor at y = 0, walls on the axes; and what it did."""
    transform = np.eye(4)
    info: dict[str, float | None] = {"floor_tilt_deg": None, "wall_yaw_deg": None}
    floor = level_on_floor(xyz)
    if floor is not None:
        rotation, height, tilt = floor
        transform[:3, :3] = rotation
        transform[1, 3] = -height
        info["floor_tilt_deg"] = round(tilt, 2)
    moved = xyz @ transform[:3, :3].T + transform[:3, 3]
    walls = square_to_walls(moved)
    if walls is not None:
        turn = np.eye(4)
        turn[:3, :3] = walls[0]
        transform = turn @ transform
        info["wall_yaw_deg"] = round(walls[1], 2)
    return transform, info
