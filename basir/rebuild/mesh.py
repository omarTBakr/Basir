"""The rebuilt room as a solid surface (docs/57): a coloured triangle mesh straight from the posed depth maps.

No point cloud in between: every frame's metric depth (VGGT, unsure pixels already dropped) is integrated into a
truncated signed distance volume (TSDF, Open3D's VoxelBlockGrid: 2 cm cells, 8 cm truncation, colour), and
marching cubes pulls out the surface. A TSDF keeps what a cloud loses: the space between the camera and a surface is
known to be empty, so a wall seen from many frames becomes one surface instead of a thick smear. Small floating
pieces are dropped and the mesh is decimated so the browser can show it.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
import logging
import time
from typing import Any

import cv2
import numpy as np

from basir.rebuild.walk import edges_dropped

logger = logging.getLogger("basir.rebuild.mesh")

VOXEL_M = 0.02
TRUNCATION_M = 0.08
FAR_M = 4.0  # depth beyond this is too unsure to carve with
MAX_TRIANGLES = 400_000  # what a phone-sized browser still turns smoothly
MIN_PIECE = 0.01  # connected pieces under this share of the triangles are floating noise
MIN_WEIGHT = 1.0  # a surface needs this many frames behind it (a thing seen once is often a depth slip)
BLOCKS = 50_000  # initial 16^3-voxel blocks (grows as needed)
MIN_PIXELS = 50  # a frame with less usable depth than this adds nothing (Open3D refuses a frame touching no block)


def tsdf_mesh(
    depths: Sequence[np.ndarray],
    intrinsics: Sequence[np.ndarray],
    poses: Sequence[np.ndarray],
    rgbs: Sequence[np.ndarray],
    progress: Callable[[int, int], None] | None = None,
    voxel_m: float = VOXEL_M,
    max_triangles: int = MAX_TRIANGLES,
) -> Any:
    """An `open3d.geometry.TriangleMesh` (vertex colours, normals) of the frames: depth in metres (0 = none) at the
    intrinsics' size, poses world-from-camera (OpenCV axes), colour images of any size."""
    import importlib

    # Any: open3d's stubs miss the tensor API's numpy overloads
    o3d: Any = importlib.import_module("open3d")
    o3c: Any = importlib.import_module("open3d.core")

    started = time.monotonic()
    # Open3D's tensor voxel block grid: the legacy ScalableTSDFVolume integrates nothing in the 0.20 wheel
    grid = o3d.t.geometry.VoxelBlockGrid(
        attr_names=("tsdf", "weight", "color"),
        attr_dtypes=(o3c.float32, o3c.float32, o3c.float32),
        attr_channels=((1), (1), (3)),
        voxel_size=voxel_m,
        block_resolution=16,
        block_count=BLOCKS,
        device=o3c.Device("CPU:0"),
    )
    trunc = max(TRUNCATION_M, 4 * voxel_m)
    n = len(depths)
    for i, (depth, k, pose, rgb) in enumerate(zip(depths, intrinsics, poses, rgbs, strict=True)):
        if progress is not None and i and i % 10 == 0:
            progress(i, n)
        d = edges_dropped(np.nan_to_num(np.asarray(depth, np.float32)))
        h, w = d.shape
        if np.count_nonzero((d > 0) & (d < FAR_M)) < MIN_PIXELS:
            continue
        colour = cv2.resize(np.ascontiguousarray(rgb), (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        depth_image = o3d.t.geometry.Image(o3c.Tensor(np.ascontiguousarray(d)))
        colour_image = o3d.t.geometry.Image(o3c.Tensor(np.ascontiguousarray(colour)))
        camera = o3c.Tensor(np.asarray(k, np.float64)[:3, :3])
        extrinsic = o3c.Tensor(np.linalg.inv(np.asarray(pose, np.float64)))  # camera-from-world
        blocks = grid.compute_unique_block_coordinates(
            depth_image, camera, extrinsic, 1.0, FAR_M, trunc_voxel_multiplier=trunc / voxel_m
        )
        grid.integrate(
            blocks,
            depth_image,
            colour_image,
            camera,
            camera,
            extrinsic,
            1.0,
            FAR_M,
            trunc_voxel_multiplier=trunc / voxel_m,
        )
    if progress is not None:
        progress(n, n)
    mesh = grid.extract_triangle_mesh(weight_threshold=MIN_WEIGHT).to_legacy()
    raw = len(mesh.triangles)
    if raw:
        clusters, counts, _ = mesh.cluster_connected_triangles()
        sizes = np.asarray(counts)
        small = sizes[np.asarray(clusters)] < MIN_PIECE * raw
        mesh.remove_triangles_by_mask(small.tolist())
        mesh.remove_unreferenced_vertices()
        if len(mesh.triangles) > max_triangles:
            mesh = mesh.simplify_quadric_decimation(max_triangles)
        mesh.compute_vertex_normals()
    logger.info(
        "Solid room: %d frames → %d triangles (%d before cleaning) in %.1f s",
        n,
        len(mesh.triangles),
        raw,
        time.monotonic() - started,
    )
    return mesh
