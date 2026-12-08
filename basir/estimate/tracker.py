"""Camera pose from colour + estimated depth: ORB features against the last keyframe, PnP on its depth (docs/32).

Each frame's ORB features are matched to the current keyframe's, whose estimated depth lifts them to 3D; PnP + RANSAC
gives the pose (~7 ms on the CPU). The keyframe moves on after 15 cm or 10 degrees, or when few matches remain.
On TUM this kept 0.18-0.24 m ATE with Depth Anything V2 Base depth, where Open3D's photometric RGB-D odometry drifted
to 0.5-0.7 m even on the sensor's own depth, so that one was dropped.

A failed alignment, or a jump no hand-held phone makes between two frames, counts as lost: after `lost_after` of
those in a row the tracker starts a new *segment* with its own origin (positions from two segments cannot be compared
until relocalisation joins them). Poses are world-from-camera, OpenCV camera axes (x right, y down, z forward), the
world being the segment's first camera.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from basir.core.types import CameraIntrinsics

UP_IN_FIRST_CAMERA = (0.0, -1.0, 0.0)  # the phone is held upright when streaming starts: up = -y of its camera


@dataclass(frozen=True)
class Track:
    """The tracker's answer for one frame."""

    pose: np.ndarray | None  # 4x4 world-from-camera in the segment's world; None while lost
    segment: int  # 0 for the first, +1 after every reset
    keyframe: bool  # this frame became the new keyframe
    lost: bool  # the alignment failed (the pose is None or a new segment just started)


def rotation_deg(t: np.ndarray) -> float:
    return math.degrees(math.acos(float(np.clip((np.trace(t[:3, :3]) - 1) / 2, -1.0, 1.0))))


class FeatureTracker:
    """ORB features matched to the last keyframe, pose by PnP + RANSAC on the keyframe's (estimated) depth.

    Depth errors only bend the scale a little here, where photometric RGB-D odometry diverges on them (docs/32).
    `depth_m` may be smaller than `rgb` (same aspect): keypoints read it at scaled coordinates.
    """

    def __init__(
        self,
        intrinsics: CameraIntrinsics,
        kf_move_m: float = 0.15,
        kf_turn_deg: float = 10.0,
        min_inliers: int = 25,
        kf_min_inliers: int = 120,
        max_step_m: float = 0.5,
        max_step_deg: float = 45.0,
        lost_after: int = 3,
        features: int = 1500,
        depth_range_m: tuple[float, float] = (0.1, 8.0),
    ) -> None:
        import cv2

        self._cv2 = cv2
        self.intrinsics = intrinsics
        self.kf_move_m, self.kf_turn_deg = kf_move_m, kf_turn_deg
        self.min_inliers, self.kf_min_inliers = min_inliers, kf_min_inliers
        self.max_step_m, self.max_step_deg = max_step_m, max_step_deg
        self.lost_after = lost_after
        self.depth_range_m = depth_range_m
        self._orb = cv2.ORB_create(features)  # type: ignore[attr-defined]  # missing from the cv2 stubs
        self._matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.segment = 0
        self.frames = 0
        self.failures = 0
        self.last_inliers = 0
        self._kf: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None  # 3D points (kf camera), descriptors, pose
        self._last_pose = np.eye(4)

    def _features(self, rgb: np.ndarray) -> tuple[list[object], np.ndarray | None]:
        gray = self._cv2.cvtColor(rgb, self._cv2.COLOR_RGB2GRAY)
        keypoints, descriptors = self._orb.detectAndCompute(gray, None)
        return list(keypoints), descriptors

    def _keyframe(
        self, keypoints: list[object], descriptors: np.ndarray, depth_m: np.ndarray, pose: np.ndarray
    ) -> bool:
        k = self.intrinsics
        uv = np.array([p.pt for p in keypoints], np.float64)  # type: ignore[attr-defined]
        sx, sy = depth_m.shape[1] / k.width, depth_m.shape[0] / k.height
        cols = np.clip((uv[:, 0] * sx).astype(int), 0, depth_m.shape[1] - 1)
        rows = np.clip((uv[:, 1] * sy).astype(int), 0, depth_m.shape[0] - 1)
        z = depth_m[rows, cols].astype(np.float64)
        ok = (z > self.depth_range_m[0]) & (z < self.depth_range_m[1])
        if ok.sum() < self.min_inliers:
            return False
        x = (uv[ok, 0] - k.cx) / k.fx * z[ok]
        y = (uv[ok, 1] - k.cy) / k.fy * z[ok]
        self._kf = (np.stack([x, y, z[ok]], axis=1), descriptors[ok], pose)
        return True

    def _start(self, keypoints: list[object], descriptors: np.ndarray | None, depth_m: np.ndarray) -> Track:
        if descriptors is None or not self._keyframe(keypoints, descriptors, depth_m, np.eye(4)):
            self._kf = None
            return Track(None, self.segment, keyframe=False, lost=True)
        self._last_pose = np.eye(4)
        self.failures = 0
        return Track(np.eye(4), self.segment, keyframe=True, lost=self.frames > 1)

    def _fail(self, keypoints: list[object], descriptors: np.ndarray | None, depth_m: np.ndarray) -> Track:
        self.failures += 1
        if self.failures >= self.lost_after:
            self.segment += 1
            return self._start(keypoints, descriptors, depth_m)
        return Track(None, self.segment, keyframe=False, lost=True)

    def track(self, rgb: np.ndarray, depth_m: np.ndarray) -> Track:
        cv2 = self._cv2
        k = self.intrinsics
        if rgb.shape[:2] != (k.height, k.width):
            raise ValueError("colour must match the tracker's intrinsics size")
        self.frames += 1
        keypoints, descriptors = self._features(rgb)
        if self._kf is None:
            return self._start(keypoints, descriptors, depth_m)
        points, kf_desc, kf_pose = self._kf
        if descriptors is None or len(keypoints) < self.min_inliers:
            return self._fail(keypoints, descriptors, depth_m)
        pairs = self._matcher.knnMatch(kf_desc, descriptors, k=2)
        good = [m[0] for m in pairs if len(m) == 2 and m[0].distance < 0.75 * m[1].distance]
        if len(good) < self.min_inliers:
            return self._fail(keypoints, descriptors, depth_m)
        obj = points[[m.queryIdx for m in good]]
        img = np.array([keypoints[m.trainIdx].pt for m in good], np.float64)  # type: ignore[attr-defined]
        ok, rvec, tvec, inliers = cv2.solvePnPRansac(
            obj, img, k.K, None, iterationsCount=200, reprojectionError=3.0, confidence=0.999, flags=cv2.SOLVEPNP_EPNP
        )
        if not ok or inliers is None or len(inliers) < self.min_inliers:
            return self._fail(keypoints, descriptors, depth_m)
        idx = inliers[:, 0]
        rvec, tvec = cv2.solvePnPRefineLM(obj[idx], img[idx], k.K, None, rvec, tvec)
        cam_from_kf = np.eye(4)
        cam_from_kf[:3, :3] = cv2.Rodrigues(rvec)[0]
        cam_from_kf[:3, 3] = tvec[:, 0]
        kf_from_cam = np.linalg.inv(cam_from_kf)
        pose = kf_pose @ kf_from_cam
        step = np.linalg.inv(self._last_pose) @ pose
        if np.linalg.norm(step[:3, 3]) > self.max_step_m or rotation_deg(step) > self.max_step_deg:
            return self._fail(keypoints, descriptors, depth_m)
        self.failures = 0
        self.last_inliers = len(idx)
        self._last_pose = pose
        moved = np.linalg.norm(kf_from_cam[:3, 3]) > self.kf_move_m or rotation_deg(kf_from_cam) > self.kf_turn_deg
        if (moved or len(idx) < self.kf_min_inliers) and self._keyframe(keypoints, descriptors, depth_m, pose):
            return Track(pose, self.segment, keyframe=True, lost=False)
        return Track(pose, self.segment, keyframe=False, lost=False)
