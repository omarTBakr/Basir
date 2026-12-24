"""The solid room (docs/57): posed depth maps → TSDF → a coloured triangle mesh."""

from __future__ import annotations

import numpy as np
import pytest

from basir.rebuild.mesh import tsdf_mesh

W, H, F = 96, 72, 60.0


def _box_depth(pose: np.ndarray, half: float = 1.5) -> np.ndarray:
    """Depth seen from `pose` inside an axis-aligned cube room of side 2*half centred at the origin."""
    u, v = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    rays = np.stack([(u - W / 2) / F, (v - H / 2) / F, np.ones_like(u)], -1)  # camera axes, z = 1
    world = rays @ pose[:3, :3].T
    origin = pose[:3, 3]
    with np.errstate(divide="ignore"):
        t = np.min(np.where(world != 0, (np.sign(world) * half - origin) / world, np.inf), axis=-1)
    return t.astype(np.float32)  # depth along z = t, since the ray's z component is 1


def _yaw(deg: float) -> np.ndarray:
    a = np.radians(deg)
    pose = np.eye(4)
    pose[:3, :3] = [[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]]
    return pose


def test_a_box_room_seen_all_around_becomes_one_solid_surface() -> None:
    poses = [_yaw(d) for d in range(0, 360, 20)]
    k = np.array([[F, 0, W / 2], [0, F, H / 2], [0, 0, 1]])
    depths = [_box_depth(p) for p in poses]
    rgbs = [np.full((H * 2, W * 2, 3), 150, np.uint8) for _ in poses]  # colour at another size: resized
    seen: list[tuple[int, int]] = []
    mesh = tsdf_mesh(depths, [k] * len(poses), poses, rgbs, lambda d, n: seen.append((d, n)), voxel_m=0.05)
    vertices = np.asarray(mesh.vertices)
    assert len(mesh.triangles) > 500 and seen[-1] == (len(poses), len(poses))
    # the walls lie 1.5 m from the centre along x and z
    assert np.abs(vertices[:, 0]).max() == pytest.approx(1.5, abs=0.1)
    assert np.abs(vertices[:, 2]).max() == pytest.approx(1.5, abs=0.1)
    assert np.asarray(mesh.vertex_colors).mean() == pytest.approx(150 / 255, abs=0.05)
    assert mesh.has_vertex_normals()


def test_a_floating_speck_is_dropped_and_a_big_mesh_is_decimated() -> None:
    poses = [_yaw(d) for d in range(0, 360, 30)]
    k = np.array([[F, 0, W / 2], [0, F, H / 2], [0, 0, 1]])
    depths = [_box_depth(p) for p in poses]
    speck = depths[0].copy() * 0
    speck[30:33, 40:43] = 0.6  # a few pixels of a thing in mid-air, seen once
    depths.append(speck)
    poses.append(_yaw(0))
    rgbs = [np.zeros((H, W, 3), np.uint8)] * len(poses)
    mesh = tsdf_mesh(depths, [k] * len(poses), poses, rgbs, voxel_m=0.05, max_triangles=800)
    vertices = np.asarray(mesh.vertices)
    assert len(mesh.triangles) <= 800
    assert not np.any(np.linalg.norm(vertices - [0, 0, 0.6], axis=1) < 0.2)  # no speck left near the centre
