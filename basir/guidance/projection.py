"""Where a remembered 3D point falls in the current frame, and whether the camera can actually see it there.

    view = view_of(target_xyz, T_world_cam, K, width, height, depth_m)

`in_view`: in front of the camera and inside the image (with a margin). `occluded`: the frame's depth at that
pixel is clearly nearer than the point (something is in the way); None when the frame has no depth there.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from basir.core.geometry import invert_transform, project, transform_points

MARGIN = 0.02  # share of the image size kept clear at each edge
OCCLUSION_M = 0.3  # measured depth this much nearer than the point = something in front of it


@dataclass(frozen=True)
class View:
    u: float
    v: float
    z: float  # metres in front of the camera (<= 0: behind)
    in_view: bool
    occluded: bool | None  # None: no depth reading at the pixel

    @property
    def visible(self) -> bool:
        """In view and confirmed unobstructed by depth."""
        return self.in_view and self.occluded is False


def scale_intrinsics(K: np.ndarray, from_size: tuple[int, int], to_size: tuple[int, int]) -> np.ndarray:
    """K for an image resized from (width, height) `from_size` to `to_size`."""
    sx, sy = to_size[0] / from_size[0], to_size[1] / from_size[1]
    scaled = np.asarray(K, dtype=np.float64).copy()
    scaled[0, :] *= sx
    scaled[1, :] *= sy
    return scaled


def depth_at(depth_m: np.ndarray, u: float, v: float, size: tuple[int, int], window: int = 2) -> float | None:
    """Median valid depth around colour pixel (u, v); `size` is the colour image's (width, height)."""
    dh, dw = depth_m.shape
    du, dv = round(u * dw / size[0]), round(v * dh / size[1])
    if not (0 <= du < dw and 0 <= dv < dh):
        return None  # outside the image: no reading (and no negative slicing)
    patch = depth_m[max(0, dv - window) : dv + window + 1, max(0, du - window) : du + window + 1]
    valid = patch[np.isfinite(patch) & (patch > 0)]
    return float(np.median(valid)) if valid.size else None


def view_of(
    target: Sequence[float] | np.ndarray,
    T_world_cam: np.ndarray,
    K: np.ndarray,
    width: int,
    height: int,
    depth_m: np.ndarray | None = None,
    margin: float = MARGIN,
    occlusion_m: float = OCCLUSION_M,
) -> View:
    point = transform_points(invert_transform(np.asarray(T_world_cam, dtype=np.float64)), np.asarray(target))
    u, v, z = (float(x) for x in project(point, np.asarray(K, dtype=np.float64)))
    inside = z > 0 and margin * width <= u <= (1 - margin) * width and margin * height <= v <= (1 - margin) * height
    occluded: bool | None = None
    if inside and depth_m is not None:
        measured = depth_at(depth_m, u, v, (width, height))
        if measured is not None:
            occluded = measured < z - occlusion_m
    return View(u, v, z, bool(inside), occluded)
