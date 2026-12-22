"""The room build from frames that bring their own poses (the robot's, docs/61): no multi-view model."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from basir.core.types import CameraIntrinsics, Frame
from basir.rebuild.walk import POSED_TO_ROOM, is_posed, read_world_up, rebuild_posed

W, H = 64, 48
K = CameraIntrinsics(50.0, 50.0, 32.0, 24.0, W, H)


def cam_pose(x: float, y: float, yaw: float) -> np.ndarray:
    """OpenCV camera axes in a z-up map, level, 0.6 m up, looking along `yaw`."""
    forward = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    right = np.array([math.sin(yaw), -math.cos(yaw), 0.0])
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = right, [0, 0, -1], forward, [x, y, 0.6]
    return T


def wall_depth(T: np.ndarray, wall_x: float = 2.0) -> np.ndarray:
    v, u = np.mgrid[0:H, 0:W]
    rays = np.stack([(u - K.cx) / K.fx, (v - K.cy) / K.fy, np.ones((H, W))], -1) @ T[:3, :3].T
    t = (wall_x - T[0, 3]) / rays[..., 0]
    return np.where(t > 0, t, 0).astype(np.float32)


def test_known_poses_fuse_without_violations_and_turn_to_y_up() -> None:
    poses = [cam_pose(0.0, 0.0, 0.0), cam_pose(0.5, 0.3, 0.2), cam_pose(0.2, -0.4, -0.25)]
    frames = [Frame(i, float(i), np.full((H, W, 3), 120, np.uint8), K) for i in range(3)]
    depths = [wall_depth(T) for T in poses]
    built = rebuild_posed(
        "r", frames, depths, {float(i): T for i, T in enumerate(poses)}, np.array([0, 0, 1.0]), make_mesh=False
    )
    assert built.report.points > 100
    assert built.report.violations < 0.02
    # the wall at map x = 2 stays at room x = 2; map z (up) is room y
    assert np.allclose(np.median(built.xyz[:, 0]), 2.0, atol=0.03)
    assert np.allclose(built.poses[0], POSED_TO_ROOM @ poses[0])
    assert built.poses[0][1, 3] == 0.6


def test_a_wrong_pose_shows_as_violations() -> None:
    poses = [cam_pose(0.0, 0.0, 0.0), cam_pose(0.0, 0.0, 0.0)]
    frames = [Frame(i, float(i), np.full((H, W, 3), 120, np.uint8), K) for i in range(2)]
    depths = [wall_depth(poses[0]), wall_depth(poses[0], wall_x=1.2)]  # the second view saw a nearer wall
    built = rebuild_posed("r", frames, depths, {0.0: poses[0], 1.0: poses[1]}, np.array([0, 0, 1.0]), make_mesh=False)
    assert built.report.violations > 0.3


def test_is_posed_and_world_up(tmp_path: Path) -> None:
    (tmp_path / "session.json").write_text(json.dumps({"frames": 10, "pose_frames": 10, "depth_frames": 0}))
    (tmp_path / "estimated.txt").write_text("# header\n" + "1.0 seg " + " ".join(["0"] * 22) + " 0 0 1\n")
    assert is_posed(tmp_path)
    assert read_world_up(tmp_path).tolist() == [0, 0, 1]
    line = "1.0 seg " + " ".join(["0"] * 22)
    lines = [line + " 0 -1 0"] + [line + " 0 0 1"] * 40  # one frame before the first pose
    (tmp_path / "estimated.txt").write_text("\n".join(lines) + "\n")
    assert read_world_up(tmp_path).tolist() == [0, 0, 1]
    (tmp_path / "session.json").write_text(json.dumps({"frames": 10, "pose_frames": 10, "depth_frames": 10}))
    assert not is_posed(tmp_path)  # an ARCore phone with depth: the usual path
    (tmp_path / "session.json").write_text(json.dumps({"frames": 2241, "pose_frames": 2240, "depth_frames": 0}))
    assert is_posed(tmp_path)  # the first frame came before the first pose
    (tmp_path / "session.json").write_text(json.dumps({"frames": 100, "pose_frames": 50, "depth_frames": 0}))
    assert not is_posed(tmp_path)


def test_level_frames_keeps_the_look_around_views() -> None:
    from basir.rebuild.walk import Estimated, level_frames

    def pose(pitch: float) -> np.ndarray:
        # camera forward (OpenCV z) along +x tipped down by `pitch`, world z up
        c, s = np.cos(pitch), np.sin(pitch)
        T = np.eye(4)
        T[:3, :3] = np.column_stack([[0, -1, 0], [-s, 0, -c], [c, 0, -s]])
        return T

    up = np.array([0.0, 0.0, 1.0])
    intr = CameraIntrinsics(fx=100, fy=100, cx=8, cy=8, width=16, height=16)
    frames = [Frame(id=i, timestamp=float(i), rgb=np.zeros((16, 16, 3), np.uint8), intrinsics=intr) for i in range(60)]
    est = {f.timestamp: Estimated(pose(0.0 if i % 2 else 0.45), "s", up) for i, f in enumerate(frames)}
    kept = level_frames(frames, est, up)
    assert len(kept) == 30 and all(int(f.timestamp) % 2 for f in kept)
    few = {f.timestamp: Estimated(pose(0.0 if i < 5 else 0.45), "s", up) for i, f in enumerate(frames)}
    assert len(level_frames(frames, few, up)) == 60  # too few level views: keep everything
