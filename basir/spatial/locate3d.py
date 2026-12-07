"""Where a found object is in the room: its mask + the keyframe's depth + its pose → one 3D point.

    position = mask_position(mask, depth_m, K, T_world_cam)     # median of the mask's back-projected pixels

The mask is eroded first: SAM 2's outline follows the object's silhouette, and the depth just inside it often
belongs to whatever is behind. The median keeps a few stray pixels from moving the point. Pure numpy and OpenCV.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np

from basir.core.geometry import depth_to_points, transform_points

ERODE_PX = 3
MIN_PIXELS = 30
MIN_DEPTH_M, MAX_DEPTH_M = 0.1, 8.0


@dataclass(frozen=True)
class ObjectPosition:
    xyz: np.ndarray  # world (or home) frame, metres
    spread_m: float  # median distance of the pixels' points from `xyz`
    depth_fraction: float  # share of the (eroded) mask that had a depth reading
    pixels: int

    def as_list(self) -> list[float]:
        return [round(float(v), 3) for v in self.xyz]


def box_mask(shape: tuple[int, int], box: Sequence[float]) -> np.ndarray:
    """The central half of a box, for when there is no SAM mask."""
    x0, y0, x1, y1 = box
    cx, cy, w, h = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2, (y1 - y0) / 2
    mask = np.zeros(shape, bool)
    r0, r1 = max(0, round(cy - h / 2)), min(shape[0], round(cy + h / 2))
    c0, c1 = max(0, round(cx - w / 2)), min(shape[1], round(cx + w / 2))
    mask[r0:r1, c0:c1] = True
    return mask


def mask_position(
    mask: np.ndarray, depth_m: np.ndarray, K: np.ndarray, T_world_cam: np.ndarray, erode_px: int = ERODE_PX
) -> ObjectPosition | None:
    """The object's 3D point, or None when too few of its pixels have depth."""
    if mask.shape != depth_m.shape:  # nearest-neighbour: never blend depths across an edge
        mask = cv2.resize(mask.astype(np.uint8), depth_m.shape[::-1], interpolation=cv2.INTER_NEAREST) > 0
    mask = mask.astype(bool)
    if erode_px > 0:
        eroded = cv2.erode(mask.astype(np.uint8), np.ones((2 * erode_px + 1,) * 2, np.uint8)) > 0
        if eroded.sum() >= MIN_PIXELS:  # a thin object would vanish: keep the mask as it is then
            mask = eroded
    total = int(mask.sum())
    if total == 0:
        return None
    masked = np.where(mask, depth_m, 0).astype(np.float32)
    points, _, _ = depth_to_points(masked, K, min_depth=MIN_DEPTH_M, max_depth=MAX_DEPTH_M)
    if len(points) < MIN_PIXELS:
        return None
    world = transform_points(T_world_cam, points)
    centre = np.median(world, axis=0)
    spread = float(np.median(np.linalg.norm(world - centre, axis=1)))
    return ObjectPosition(centre, spread, len(points) / total, len(points))
