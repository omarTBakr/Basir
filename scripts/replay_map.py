"""Rebuild a colour-only phone recording's live map offline and score its clutter (docs/53).

The map is fused like the Console's live map (`basir.api.mapping`): the poses the phone's tracker produced
(`estimated.txt`), the estimated depth of each keyframe (Depth Anything V2, cached under outputs/depth_cache/: the
first run needs ~0.5 GB of GPU), 2 cm voxels. It is fused once per filter setting, and each map is scored by:

- points: voxels shown;
- violations: the share of shown points that float in space another keyframe saw as empty. Every 5th keyframe
  checks the map: a point projected into it more than 10 % (+5 cm) in front of the depth it measured there is
  clutter (a smeared copy of a wall, a flying pixel, a mis-posed keyframe's surface);
- seen twice: the share of shown points whose 5 cm cell was seen by at least 2 keyframes.

Writes one .ply per setting and a top-down picture of each next to the JSON summary.

    uv run python scripts/replay_map.py datasets/phone_phone-uomc_20261214-214701 [--out reports/replay_map]
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from basir.api.mapping import MIN_DEPTH_M, smooth_surfaces
from basir.core.geometry import depth_to_points, transform_points
from basir.estimate.calibration import DepthScales
from basir.estimate.offline import cached_depths, device_of, load_frames
from basir.ingest.datasets.prepare import dataset_dir
from basir.spatial.live_map import KeyframeGate, VoxelMap
from utilities.config import get_settings

COLUMNS = 160  # like mapping.TARGET_COLUMNS
CHECK_EVERY = 5


@dataclass(frozen=True)
class Setting:
    name: str
    edge: float  # smooth_surfaces' relative threshold
    far_m: float
    min_obs: int  # keyframes per 2 cm voxel
    support_m: float = 0.0  # > 0: a voxel is kept only if its cell of this size was seen by >= 2 keyframes


SETTINGS = [
    Setting("live today", 0.04, 3.5, 1),
    Setting("tighter edges, 3 m", 0.02, 3.0, 1),
    Setting("tighter + 5 cm seen twice", 0.02, 3.0, 1, 0.05),
    Setting("tighter + 8 cm seen twice", 0.02, 3.0, 1, 0.08),
    Setting("2 cm seen twice", 0.04, 3.5, 2),
]


def read_poses(root: Path) -> dict[float, tuple[np.ndarray, np.ndarray, str]]:
    """timestamp -> (T_world_cam, K at the colour size, segment) from estimated.txt."""
    out = {}
    for line in (root / "estimated.txt").read_text().splitlines():
        if line.startswith("#") or not line.strip():
            continue
        v = line.split()
        t, segment = float(v[0]), v[1]
        pose = np.array([float(x) for x in v[2:18]]).reshape(4, 4)
        fx, fy, cx, cy, w, h = (float(x) for x in v[18:24])
        out[t] = (pose, np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]]) / np.array([[w], [h], [1]]) * 1, segment)
    return out


def scaled_k(k_norm: np.ndarray, w: int, h: int) -> np.ndarray:
    k = k_norm.copy()
    k[0] *= w
    k[1] *= h
    k[2] = [0, 0, 1]
    return k


def fuse(setting: Setting, keyframes: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]) -> tuple:
    vmap = VoxelMap(0.02, 3_000_000, setting.min_obs)
    support: dict[int, int] = {}
    for depth, k, pose, rgb in keyframes:
        d = np.where(smooth_surfaces(depth, setting.edge), depth, 0.0)
        stride = max(1, round(d.shape[1] / COLUMNS))
        pts, rows, cols = depth_to_points(d, k, stride, MIN_DEPTH_M, setting.far_m)
        sy, sx = rgb.shape[0] / d.shape[0], rgb.shape[1] / d.shape[1]
        colours = rgb[
            np.clip(((rows + 0.5) * sy).astype(int), 0, rgb.shape[0] - 1),
            np.clip(((cols + 0.5) * sx).astype(int), 0, rgb.shape[1] - 1),
        ]
        world = transform_points(pose, pts)
        vmap.insert(world, colours)
        if setting.support_m:
            for cell in np.unique(np.floor(world / setting.support_m).astype(np.int64), axis=0):
                key = hash(cell.tobytes())
                support[key] = support.get(key, 0) + 1
    xyz, rgb = vmap.points()
    if setting.support_m and len(xyz):
        cells = np.floor(xyz / setting.support_m).astype(np.int64)
        keep = np.fromiter((support.get(hash(c.tobytes()), 0) >= 2 for c in cells), bool, len(cells))
        xyz, rgb = xyz[keep], rgb[keep]
    return xyz, rgb


def violations(xyz: np.ndarray, checks: list[tuple[np.ndarray, np.ndarray, np.ndarray]]) -> float:
    """Share of points that some checking keyframe saw as empty space (in front of its depth)."""
    if not len(xyz):
        return 0.0
    bad = np.zeros(len(xyz), bool)
    for depth, k, pose in checks:
        cam = transform_points(np.linalg.inv(pose), xyz.astype(np.float64))
        z = cam[:, 2]
        ok = z > MIN_DEPTH_M
        u = np.full(len(z), -1)
        v = np.full(len(z), -1)
        u[ok] = np.round(k[0, 0] * cam[ok, 0] / z[ok] + k[0, 2]).astype(int)
        v[ok] = np.round(k[1, 1] * cam[ok, 1] / z[ok] + k[1, 2]).astype(int)
        inside = ok & (u >= 0) & (u < depth.shape[1]) & (v >= 0) & (v < depth.shape[0])
        measured = np.zeros(len(z))
        measured[inside] = depth[v[inside], u[inside]]
        bad |= inside & (measured > 0) & (z < measured * 0.9 - 0.05)
    return float(bad.mean())


def seen_twice(xyz: np.ndarray, keyframes: list, cell: float = 0.05) -> float:
    if not len(xyz):
        return 0.0
    counts: dict[bytes, int] = {}
    for depth, k, pose, _ in keyframes:
        stride = max(1, round(depth.shape[1] / COLUMNS))
        pts, _, _ = depth_to_points(depth, k, stride, MIN_DEPTH_M, 3.5)
        for c in np.unique(np.floor(transform_points(pose, pts) / cell).astype(np.int64), axis=0):
            counts[c.tobytes()] = counts.get(c.tobytes(), 0) + 1
    cells = np.floor(xyz / cell).astype(np.int64)
    return float(np.mean([counts.get(c.tobytes(), 0) >= 2 for c in cells]))


def top_down(xyz: np.ndarray, rgb: np.ndarray, up: np.ndarray, size: int = 700) -> np.ndarray:
    """The cloud seen from above (along -up), coloured, 1 px per point."""
    image = np.full((size, size, 3), 20, np.uint8)
    if not len(xyz):
        return image
    a = np.cross(up, [1.0, 0, 0] if abs(up[0]) < 0.9 else [0, 0, 1.0])
    a /= np.linalg.norm(a)
    b = np.cross(up, a)
    order = np.argsort(xyz @ up)  # lowest first, so the top is drawn last
    p = np.stack([xyz @ a, xyz @ b], 1)[order]
    lo, hi = np.percentile(p, 1, axis=0), np.percentile(p, 99, axis=0)
    span = float(max(hi - lo)) or 1.0
    px = ((p - lo) / span * (size - 20) + 10).astype(int)
    keep = (px >= 0).all(1) & (px < size).all(1)
    image[px[keep, 1], px[keep, 0]] = rgb[order][keep][:, ::-1]
    return image


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("recording")
    p.add_argument("--out", type=Path, default=Path("reports/replay_map"))
    args = p.parse_args(argv)
    root = dataset_dir(args.recording)
    settings = get_settings()
    frames = load_frames(root, 0)
    poses = read_poses(root)
    frames = [f for f in frames if f.timestamp in poses]
    device = device_of(root)
    scale = (DepthScales(settings.devices_file.with_name("depth_scales.json")).get(device) if device else None) or 1.0
    depths = cached_depths(frames, settings.outputs_dir / "depth_cache" / f"{root.name}.npz")
    gate = KeyframeGate(0.05, 5.0)
    keyframes = []
    for f, d in zip(frames, depths, strict=True):
        pose, k_norm, _ = poses[f.timestamp]
        if not gate.accept(pose):
            continue
        h, w = d.shape
        keyframes.append((d * scale, scaled_k(k_norm, w, h), pose, f.rgb))
    up_lines = [
        line.split()[-3:] for line in (root / "estimated.txt").read_text().splitlines() if not line.startswith("#")
    ]
    up = -np.mean(np.array(up_lines, float), axis=0)  # the phone's gravity points down
    up /= np.linalg.norm(up)
    checks = [(d, k, pose) for d, k, pose, _ in keyframes[::CHECK_EVERY]]
    args.out.mkdir(parents=True, exist_ok=True)
    results = []
    import open3d as o3d

    for s in SETTINGS:
        xyz, rgb = fuse(s, keyframes)
        row = asdict(s) | {
            "points": len(xyz),
            "violations": round(violations(xyz, checks), 4),
            "seen_twice": round(seen_twice(xyz, keyframes), 4),
        }
        results.append(row)
        slug = s.name.replace(" ", "_").replace(",", "").replace("+", "and")
        cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(xyz.astype(np.float64)))
        cloud.colors = o3d.utility.Vector3dVector(rgb.astype(np.float64) / 255)
        o3d.io.write_point_cloud(args.out / f"{slug}.ply", cloud)
        cv2.imwrite(str(args.out / f"{slug}.png"), top_down(xyz, rgb, up))
        print(json.dumps(row))
    summary = {"recording": root.name, "keyframes": len(keyframes), "depth_scale": scale, "settings": results}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
