"""Relocalisation into the home world (basir/spatial/relocalise.py, docs/32) on a synthetic textured wall."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from basir.core.types import CameraIntrinsics
from basir.spatial.relocalise import Fix, SessionAligner, StoredView, agree, locate_in_view

W, H = 320, 240
K = CameraIntrinsics(fx=250.0, fy=250.0, cx=W / 2, cy=H / 2, width=W, height=H)


def wall_view(dx_px: float, seed: int = 3) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = cv2.resize(rng.integers(0, 255, (70, 95, 3), np.uint8), (W + 60, H + 60), interpolation=cv2.INTER_NEAREST)
    m = np.float32([[1, 0, -30 - dx_px], [0, 1, -30]])
    return cv2.warpAffine(base, m, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def pose(x: float) -> np.ndarray:
    t = np.eye(4)
    t[0, 3] = x
    return t


def test_a_new_view_is_placed_in_the_home_world() -> None:
    home_pose = pose(1.0)  # the stored camera sits 1 m along x in the home world, wall 2 m in front
    view = StoredView(wall_view(0), np.full((H // 4, W // 4), 2.0, np.float32), K, home_pose, "kf-1")
    fix = locate_in_view(wall_view(12.5), K, view)  # 12.5 px at fx 250, 2 m: 10 cm further right
    assert fix is not None and fix.inliers >= 30 and fix.keyframe_id == "kf-1"
    assert fix.T_home_cam[0, 3] == pytest.approx(1.1, abs=0.02)
    assert abs(fix.T_home_cam[1, 3]) < 0.02 and abs(fix.T_home_cam[2, 3]) < 0.05


def test_an_unrelated_view_does_not_match() -> None:
    view = StoredView(wall_view(0, seed=3), np.full((H, W), 2.0, np.float32), K, np.eye(4), "kf-1")
    assert locate_in_view(wall_view(0, seed=99), K, view) is None


def test_the_session_joins_once_two_keyframes_agree() -> None:
    aligner = SessionAligner()
    true = pose(2.0)  # T_home_session
    cam_a, cam_b = pose(0.0), pose(0.5)
    assert aligner.add(Fix(true @ cam_a, 50, "a"), cam_a) is None
    assert aligner.add(Fix(true @ cam_a, 50, "a"), cam_a) is None  # the same keyframe twice does not confirm
    assert aligner.add(Fix(pose(5.0) @ cam_b, 50, "x"), cam_b) is None  # a wrong match disagrees
    accepted = aligner.add(Fix(true @ cam_b @ pose(0.05), 50, "b"), cam_b)
    assert accepted is not None and agree(accepted, true)
