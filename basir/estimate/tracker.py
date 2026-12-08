"""Camera pose from colour + estimated depth: RGB-D odometry against the last keyframe (docs/32).

Each frame is aligned to the current keyframe with Open3D's hybrid (photometric + geometric) RGB-D odometry on the
CPU; the keyframe moves on after 15 cm or 10 degrees. A failed alignment, or a jump no hand-held phone makes between
two frames, counts as lost: after `lost_after` of those in a row the tracker starts a new *segment* with its own
origin (positions from two segments cannot be compared until relocalisation joins them). Poses are world-from-camera,
OpenCV camera axes (x right, y down, z forward), the world being the segment's first camera.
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


class OdometryTracker:
    """Frame-to-keyframe RGB-D odometry for one phone."""

    def __init__(
        self,
        intrinsics: CameraIntrinsics,
        kf_move_m: float = 0.15,
        kf_turn_deg: float = 10.0,
        max_step_m: float = 0.5,
        max_step_deg: float = 45.0,
        lost_after: int = 3,
        depth_max_m: float = 6.0,
    ) -> None:
        import open3d as o3d

        self._o3d = o3d
        self.intrinsics = intrinsics
        self.kf_move_m, self.kf_turn_deg = kf_move_m, kf_turn_deg
        self.max_step_m, self.max_step_deg = max_step_m, max_step_deg
        self.lost_after = lost_after
        self.depth_max_m = depth_max_m
        self._k = o3d.camera.PinholeCameraIntrinsic(
            intrinsics.width, intrinsics.height, intrinsics.fx, intrinsics.fy, intrinsics.cx, intrinsics.cy
        )
        self._option = o3d.pipelines.odometry.OdometryOption(depth_max=depth_max_m, depth_diff_max=0.07)
        self._jacobian = o3d.pipelines.odometry.RGBDOdometryJacobianFromHybridTerm()
        self.segment = 0
        self.frames = 0
        self.failures = 0  # in a row
        self._kf_image: object | None = None
        self._kf_pose = np.eye(4)
        self._last_rel = np.eye(4)  # keyframe-from-previous-frame: the initial guess for the next one
        self._last_pose: np.ndarray | None = None

    def _rgbd(self, rgb: np.ndarray, depth_m: np.ndarray) -> object:
        o3d = self._o3d
        return o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.geometry.Image(np.ascontiguousarray(rgb)),
            o3d.geometry.Image(np.ascontiguousarray(depth_m.astype(np.float32))),
            depth_scale=1.0,
            depth_trunc=self.depth_max_m,
            convert_rgb_to_intensity=True,
        )

    def _start(self, image: object) -> Track:
        self._kf_image, self._kf_pose, self._last_rel = image, np.eye(4), np.eye(4)
        self._last_pose = np.eye(4)
        self.failures = 0
        return Track(np.eye(4), self.segment, keyframe=True, lost=self.frames > 1)

    def track(self, rgb: np.ndarray, depth_m: np.ndarray) -> Track:
        """Pose of this frame. `rgb` and `depth_m` must have the tracker's intrinsics size."""
        if rgb.shape[:2] != depth_m.shape or depth_m.shape != (self.intrinsics.height, self.intrinsics.width):
            raise ValueError("colour and depth must match the tracker's intrinsics size")
        self.frames += 1
        image = self._rgbd(rgb, depth_m)
        if self._kf_image is None:
            return self._start(image)
        ok, t_kf_cur, _ = self._o3d.pipelines.odometry.compute_rgbd_odometry(
            image, self._kf_image, self._k, self._last_rel, self._jacobian, self._option
        )
        if ok:
            step = np.linalg.inv(self._last_rel) @ t_kf_cur  # previous-from-current
            ok = np.linalg.norm(step[:3, 3]) <= self.max_step_m and rotation_deg(step) <= self.max_step_deg
        if not ok:
            self.failures += 1
            if self.failures >= self.lost_after:
                self.segment += 1
                return self._start(image)
            return Track(None, self.segment, keyframe=False, lost=True)
        self.failures = 0
        pose = self._kf_pose @ t_kf_cur
        self._last_pose = pose
        if np.linalg.norm(t_kf_cur[:3, 3]) > self.kf_move_m or rotation_deg(t_kf_cur) > self.kf_turn_deg:
            self._kf_image, self._kf_pose, self._last_rel = image, pose, np.eye(4)
            return Track(pose, self.segment, keyframe=True, lost=False)
        self._last_rel = t_kf_cur
        return Track(pose, self.segment, keyframe=False, lost=False)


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
        self._orb = cv2.ORB_create(features)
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
