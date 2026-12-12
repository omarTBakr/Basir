"""Incremental map for a moving phone: a keyframe gate and a voxel map that reports what is new.

    gate, vmap = KeyframeGate(0.05, 5.0), VoxelMap(voxel=0.02, max_points=2_000_000)
    if gate.accept(pose):
        new = vmap.insert(points_world, colours)   # indices of voxels created by this keyframe
        xyz, rgb = vmap.points(new)                # send these to the viewer

Pure numpy; the server wraps it in `basir.api.mapping`.
"""

from __future__ import annotations

import math

import numpy as np

_BITS = 21  # per axis: +-2^20 voxels, about +-21 km at 2 cm
_OFFSET = 1 << (_BITS - 1)
_MASK = (1 << _BITS) - 1


class KeyframeGate:
    """Accept a pose when the camera moved at least `min_move_m` or turned `min_turn_deg` since the last one."""

    def __init__(self, min_move_m: float, min_turn_deg: float) -> None:
        self.min_move_m = min_move_m
        self.min_turn_rad = math.radians(min_turn_deg)
        self.last: np.ndarray | None = None

    def accept(self, pose: np.ndarray) -> bool:
        """`pose` is T_world_cam (4x4); the first pose is always accepted."""
        if self.last is not None:
            moved = float(np.linalg.norm(pose[:3, 3] - self.last[:3, 3]))
            relative = self.last[:3, :3].T @ pose[:3, :3]
            turned = math.acos(max(-1.0, min(1.0, (float(np.trace(relative)) - 1) / 2)))
            if moved < self.min_move_m and turned < self.min_turn_rad:
                return False
        self.last = pose.copy()
        return True

    def reset(self) -> None:
        self.last = None


class VoxelMap:
    """Points averaged per voxel. A voxel is *shown* once `min_obs` keyframes have seen it, so a one-frame outlier
    (a flying pixel, a bad depth guess) never reaches the map; `insert` returns the voxels shown by that insert."""

    def __init__(self, voxel: float, max_points: int, min_obs: int = 1) -> None:
        self.voxel = voxel
        self.max_points = max_points
        self.min_obs = max(1, min_obs)
        self._seen = np.zeros(1024, np.int64)  # keyframes that saw each voxel
        self._index: dict[int, int] = {}
        self._size = 0
        self._xyz = np.zeros((1024, 3), np.float64)  # running sums, grown by doubling
        self._rgb = np.zeros((1024, 3), np.float64)
        self._count = np.zeros(1024, np.int64)

    def __len__(self) -> int:
        return self._size

    def _reserve(self, size: int) -> None:
        if size <= len(self._count):
            return
        capacity = max(size, 2 * len(self._count))
        for name in ("_xyz", "_rgb", "_count", "_seen"):
            old = getattr(self, name)
            new = np.zeros((capacity, *old.shape[1:]), old.dtype)
            new[: self._size] = old[: self._size]
            setattr(self, name, new)

    def insert(self, points: np.ndarray, colours: np.ndarray) -> np.ndarray:
        """Add one keyframe's world points (N x 3) with uint8 colours (N x 3); return the indices of the voxels that
        became shown (reached `min_obs` keyframes) with it.

        Non-finite points (NaN/Inf from a bad pose or depth) are dropped: cast to int64 they would
        become arbitrary voxel keys.
        """
        finite = np.isfinite(points).all(axis=1)
        if not finite.all():
            points, colours = points[finite], colours[finite]
        if len(points) == 0:
            return np.zeros(0, np.int64)
        cells = np.floor(points / self.voxel).astype(np.int64) + _OFFSET
        keys = (cells[:, 0] & _MASK) << (2 * _BITS) | (cells[:, 1] & _MASK) << _BITS | (cells[:, 2] & _MASK)
        unique, inverse = np.unique(keys, return_inverse=True)
        sums = np.zeros((len(unique), 3))
        np.add.at(sums, inverse, points)
        rgb = np.zeros((len(unique), 3))
        np.add.at(rgb, inverse, colours.astype(np.float64))
        counts = np.bincount(inverse, minlength=len(unique))

        slots = np.fromiter((self._index.get(int(k), -1) for k in unique), np.int64, len(unique))
        known = slots >= 0
        self._xyz[slots[known]] += sums[known]
        self._rgb[slots[known]] += rgb[known]
        self._count[slots[known]] += counts[known]
        self._seen[slots[known]] += 1
        reached = slots[known][self._seen[slots[known]] == self.min_obs]

        fresh = np.flatnonzero(~known)[: max(0, self.max_points - self._size)]
        start, end = self._size, self._size + len(fresh)
        self._reserve(end)
        for offset, i in enumerate(fresh):
            self._index[int(unique[i])] = start + offset
        self._xyz[start:end] = sums[fresh]
        self._rgb[start:end] = rgb[fresh]
        self._count[start:end] = counts[fresh]
        self._seen[start:end] = 1
        self._size = end
        if self.min_obs == 1:
            return np.concatenate([reached, np.arange(start, end)]) if len(reached) else np.arange(start, end)
        return reached

    def absorb(self, other: VoxelMap, transform: np.ndarray) -> np.ndarray:
        """Fold every voxel of `other` (sums, counts and keyframe counts) in, moved by the 4x4 `transform` into this
        map's frame; return the indices of the voxels shown since. A tracking segment that merged back into an
        earlier one (docs/09) keeps all it mapped, unshown voxels included."""
        n = other._size
        if n == 0:
            return np.zeros(0, np.int64)
        rot, shift = transform[:3, :3], transform[:3, 3]
        count = other._count[:n].astype(np.float64)
        sums = other._xyz[:n] @ rot.T + count[:, None] * shift  # sum of (R p + t) over each voxel's points
        means = sums / count[:, None]
        cells = np.floor(means / self.voxel).astype(np.int64) + _OFFSET
        keys = (cells[:, 0] & _MASK) << (2 * _BITS) | (cells[:, 1] & _MASK) << _BITS | (cells[:, 2] & _MASK)
        unique, inverse = np.unique(keys, return_inverse=True)
        add_xyz, add_rgb = np.zeros((len(unique), 3)), np.zeros((len(unique), 3))
        np.add.at(add_xyz, inverse, sums)
        np.add.at(add_rgb, inverse, other._rgb[:n])
        add_count = np.bincount(inverse, weights=count, minlength=len(unique)).astype(np.int64)
        add_seen = np.zeros(len(unique), np.int64)
        np.maximum.at(add_seen, inverse, other._seen[:n])

        slots = np.fromiter((self._index.get(int(k), -1) for k in unique), np.int64, len(unique))
        known = slots >= 0
        ks = slots[known]
        was = self._seen[ks] >= self.min_obs
        self._xyz[ks] += add_xyz[known]
        self._rgb[ks] += add_rgb[known]
        self._count[ks] += add_count[known]
        self._seen[ks] += add_seen[known]
        reached = ks[~was & (self._seen[ks] >= self.min_obs)]

        fresh = np.flatnonzero(~known)[: max(0, self.max_points - self._size)]
        start, end = self._size, self._size + len(fresh)
        self._reserve(end)
        for offset, i in enumerate(fresh):
            self._index[int(unique[i])] = start + offset
        self._xyz[start:end] = add_xyz[fresh]
        self._rgb[start:end] = add_rgb[fresh]
        self._count[start:end] = add_count[fresh]
        self._seen[start:end] = add_seen[fresh]
        self._size = end
        new_shown = start + np.flatnonzero(add_seen[fresh] >= self.min_obs)
        return np.concatenate([reached, new_shown])

    def shown_count(self) -> int:
        return int(np.count_nonzero(self._seen[: self._size] >= self.min_obs))

    def shown(self) -> np.ndarray:
        """Indices of the voxels seen by at least `min_obs` keyframes."""
        return np.flatnonzero(self._seen[: self._size] >= self.min_obs)

    def points(self, indices: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Mean position (float32) and colour (uint8) of the given voxels (every shown voxel when None)."""
        sel = self.shown() if indices is None else indices
        n = self._count[sel][:, None]
        return (self._xyz[sel] / n).astype(np.float32), np.clip(self._rgb[sel] / n, 0, 255).astype(np.uint8)
