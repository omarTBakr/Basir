"""Camera pose from colour + estimated depth: ORB features against the last keyframe, PnP on its depth (docs/32).

Each frame's ORB features are matched to the current keyframe's, whose estimated depth lifts them to 3D; PnP + RANSAC
gives the pose (~7 ms on the CPU). The keyframe moves on after 15 cm or 10 degrees, or when few matches remain.
On TUM this kept 0.18-0.24 m ATE with Depth Anything V2 Base depth, where Open3D's photometric RGB-D odometry drifted
to 0.5-0.7 m even on the sensor's own depth, so that one was dropped.

Two things keep a long walk in one frame of reference (docs/32, "Loop closure"):

- *Loop closure*: every new keyframe is also matched against the segment's older keyframes near it. When an old one
  agrees (PnP with >= `loop_min_inliers`), the pose snaps to it: the drift built up since then is dropped.
- *Re-joining*: while lost, each frame is matched against the segment's stored keyframes near the last pose, so
  walking back into a seen place continues the same segment instead of starting a new one.
- *Merging*: after a new segment did start, its keyframes are matched against the earlier segment's keyframes
  (nearest the place tracking was lost first). Once two of them agree on the same transform (20 cm, 5 degrees), the
  new segment is moved into the earlier one's frame and tracking carries on there under the earlier segment number.

A failed alignment, or a jump no hand-held phone makes between two frames, counts as lost: after `lost_after` of
those in a row with no re-join, the tracker starts a new *segment* with its own origin (positions from two segments
cannot be compared until relocalisation joins them). Poses are world-from-camera, OpenCV camera axes (x right,
y down, z forward), the world being the segment's first camera.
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


@dataclass
class _Keyframe:
    points: np.ndarray  # Nx3, in the keyframe's camera
    descriptors: np.ndarray
    pose: np.ndarray  # world-from-camera
    index: int  # order of creation in the segment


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
        loop_closure: bool = True,
        loop_snap: bool = True,
        loop_min_inliers: int = 45,
        loop_radius_m: float = 3.0,
        loop_skip: int = 5,
        loop_candidates: int = 8,
        loop_max_jump_m: float = 1.5,
        keep_keyframes: int = 400,
    ) -> None:
        import cv2

        self._cv2 = cv2
        self.intrinsics = intrinsics
        self.kf_move_m, self.kf_turn_deg = kf_move_m, kf_turn_deg
        self.min_inliers, self.kf_min_inliers = min_inliers, kf_min_inliers
        self.max_step_m, self.max_step_deg = max_step_m, max_step_deg
        self.lost_after = lost_after
        self.depth_range_m = depth_range_m
        self.loop_closure, self.loop_snap = loop_closure, loop_snap
        self.loop_min_inliers, self.loop_radius_m = loop_min_inliers, loop_radius_m
        self.loop_skip, self.loop_candidates, self.loop_max_jump_m = loop_skip, loop_candidates, loop_max_jump_m
        self.keep_keyframes = keep_keyframes
        self.closures = self.rejoins = self.merges = 0
        self._map: list[_Keyframe] = []  # the segment's keyframes, oldest first
        self._base: list[_Keyframe] = []  # the earlier segment's keyframes, while a newer one has not merged yet
        self._base_segment = 0
        self._lost_at = np.eye(4)  # the last pose in the earlier segment's frame
        self._guesses: list[tuple[np.ndarray, int]] = []  # (T_base_segment, new keyframe index)
        self._orb = cv2.ORB_create(features)  # type: ignore[attr-defined]  # missing from the cv2 stubs
        self._matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.segment = 0
        self.frames = 0
        self.failures = 0
        self.last_inliers = 0
        self.why_lost = ""  # the last failed frame's reason, for the log
        self._kf: _Keyframe | None = None
        self._last_pose = np.eye(4)

    def _features(self, rgb: np.ndarray) -> tuple[list[object], np.ndarray | None]:
        gray = self._cv2.cvtColor(rgb, self._cv2.COLOR_RGB2GRAY)
        keypoints, descriptors = self._orb.detectAndCompute(gray, None)
        return list(keypoints), descriptors

    def _lift(
        self, keypoints: list[object], descriptors: np.ndarray, depth_m: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """Keypoints with a usable depth, as 3D points in this camera, and their descriptors."""
        k = self.intrinsics
        uv = np.array([p.pt for p in keypoints], np.float64)  # type: ignore[attr-defined]
        sx, sy = depth_m.shape[1] / k.width, depth_m.shape[0] / k.height
        cols = np.clip((uv[:, 0] * sx).astype(int), 0, depth_m.shape[1] - 1)
        rows = np.clip((uv[:, 1] * sy).astype(int), 0, depth_m.shape[0] - 1)
        z = depth_m[rows, cols].astype(np.float64)
        ok = (z > self.depth_range_m[0]) & (z < self.depth_range_m[1])
        if ok.sum() < self.min_inliers:
            return None
        x = (uv[ok, 0] - k.cx) / k.fx * z[ok]
        y = (uv[ok, 1] - k.cy) / k.fy * z[ok]
        return np.stack([x, y, z[ok]], axis=1), descriptors[ok]

    def _keyframe(
        self, keypoints: list[object], descriptors: np.ndarray, depth_m: np.ndarray, pose: np.ndarray
    ) -> bool:
        lifted = self._lift(keypoints, descriptors, depth_m)
        if lifted is None:
            return False
        index = self._map[-1].index + 1 if self._map else 0
        self._kf = _Keyframe(lifted[0], lifted[1], pose, index)
        self._map.append(self._kf)
        if len(self._map) > self.keep_keyframes:  # keep the first ones (the origin) and the most recent
            del self._map[self.keep_keyframes // 4]
        return True

    def _align(
        self, kf: _Keyframe, keypoints: list[object], descriptors: np.ndarray, min_inliers: int
    ) -> tuple[np.ndarray, int] | None:
        """This camera's world pose by PnP against keyframe `kf`, with the inlier count; None if it does not hold."""
        cv2 = self._cv2
        k = self.intrinsics
        pairs = self._matcher.knnMatch(kf.descriptors, descriptors, k=2)
        good = [m[0] for m in pairs if len(m) == 2 and m[0].distance < 0.75 * m[1].distance]
        if len(good) < min_inliers:
            self.why_lost = f"{len(good)} feature matches"
            return None
        obj = kf.points[[m.queryIdx for m in good]]
        img = np.array([keypoints[m.trainIdx].pt for m in good], np.float64)  # type: ignore[attr-defined]
        ok, rvec, tvec, inliers = cv2.solvePnPRansac(
            obj, img, k.K, None, iterationsCount=200, reprojectionError=3.0, confidence=0.999, flags=cv2.SOLVEPNP_EPNP
        )
        if not ok or inliers is None or len(inliers) < min_inliers:
            self.why_lost = f"pose check: {0 if inliers is None else len(inliers)} inliers"
            return None
        idx = inliers[:, 0]
        rvec, tvec = cv2.solvePnPRefineLM(obj[idx], img[idx], k.K, None, rvec, tvec)
        cam_from_kf = np.eye(4)
        cam_from_kf[:3, :3] = cv2.Rodrigues(rvec)[0]
        cam_from_kf[:3, 3] = tvec[:, 0]
        return kf.pose @ np.linalg.inv(cam_from_kf), len(idx)

    def _near(self, pose: np.ndarray, skip_recent: int) -> list[_Keyframe]:
        """Older keyframes of the segment closest to `pose`, within `loop_radius_m`."""
        if not self._map:
            return []
        newest = self._map[-1].index
        old = [kf for kf in self._map if newest - kf.index >= skip_recent]
        dist = [float(np.linalg.norm(kf.pose[:3, 3] - pose[:3, 3])) for kf in old]
        order = np.argsort(dist)
        return [old[i] for i in order[: self.loop_candidates] if dist[i] <= self.loop_radius_m]

    def _close_loop(self, keypoints: list[object], descriptors: np.ndarray, pose: np.ndarray) -> np.ndarray | None:
        """The drift-free pose from an older keyframe this view matches, or None."""
        best: tuple[np.ndarray, int] | None = None
        for kf in self._near(pose, self.loop_skip):
            found = self._align(kf, keypoints, descriptors, self.loop_min_inliers)
            if found is not None and (best is None or found[1] > best[1]):
                best = found
        if best is None:
            return None
        jump = np.linalg.inv(pose) @ best[0]
        if np.linalg.norm(jump[:3, 3]) > self.loop_max_jump_m or rotation_deg(jump) > self.max_step_deg:
            return None
        return best[0]

    def _try_merge(self, keypoints: list[object], descriptors: np.ndarray, pose: np.ndarray, index: int) -> None:
        """Match a new segment's keyframe against the earlier segment; merge once two guesses agree."""
        if not self._base:
            return
        dist = [float(np.linalg.norm(kf.pose[:3, 3] - self._lost_at[:3, 3])) for kf in self._base]
        near = [self._base[i] for i in np.argsort(dist)[: self.loop_candidates]]
        spread = self._base[index % len(self._base) :: max(1, len(self._base) // self.loop_candidates)]
        best: tuple[np.ndarray, int] | None = None
        for kf in {id(k): k for k in [*near, *spread[: self.loop_candidates]]}.values():
            found = self._align(kf, keypoints, descriptors, self.loop_min_inliers)
            if found is not None and (best is None or found[1] > best[1]):
                best = found
        if best is None:
            return
        guess = best[0] @ np.linalg.inv(pose)  # base-from-segment
        for other, i in self._guesses:
            d = np.linalg.inv(other) @ guess
            if i != index and np.linalg.norm(d[:3, 3]) <= 0.2 and rotation_deg(d) <= 5.0:
                for kf in self._map:
                    kf.pose = guess @ kf.pose
                self._map = [*self._base, *self._map][-self.keep_keyframes :]
                for n, kf in enumerate(self._map):
                    kf.index = n
                self._last_pose = guess @ self._last_pose
                self.segment, self._base, self._guesses = self._base_segment, [], []
                self.merges += 1
                return
        self._guesses = [*self._guesses, (guess, index)][-8:]

    def _rejoin(self, keypoints: list[object], descriptors: np.ndarray | None) -> np.ndarray | None:
        """While lost: this frame's pose from a stored keyframe near the last pose, or None."""
        if descriptors is None or len(keypoints) < self.loop_min_inliers:
            return None
        best: tuple[np.ndarray, int] | None = None
        for kf in self._near(self._last_pose, 0):
            found = self._align(kf, keypoints, descriptors, self.loop_min_inliers)
            if found is not None and (best is None or found[1] > best[1]):
                best = found
        return None if best is None else best[0]

    def _start(self, keypoints: list[object], descriptors: np.ndarray | None, depth_m: np.ndarray) -> Track:
        if self.loop_closure and self._map and not self._base:  # keep the earlier segment to merge back into
            self._base, self._base_segment, self._lost_at = self._map, self.segment - 1, self._last_pose
            self._guesses = []
        self._map = []
        if descriptors is None or not self._keyframe(keypoints, descriptors, depth_m, np.eye(4)):
            self._kf = None
            return Track(None, self.segment, keyframe=False, lost=True)
        self._last_pose = np.eye(4)
        self.failures = 0
        return Track(np.eye(4), self.segment, keyframe=True, lost=self.frames > 1)

    def _fail(self, keypoints: list[object], descriptors: np.ndarray | None, depth_m: np.ndarray) -> Track:
        if self.loop_closure and self._map:
            pose = self._rejoin(keypoints, descriptors)
            if pose is not None and descriptors is not None and self._keyframe(keypoints, descriptors, depth_m, pose):
                self.rejoins += 1
                self.failures = 0
                self._last_pose = pose
                return Track(pose, self.segment, keyframe=True, lost=False)
        self.failures += 1
        if self.failures >= self.lost_after:
            self.segment += 1
            return self._start(keypoints, descriptors, depth_m)
        return Track(None, self.segment, keyframe=False, lost=True)

    def restart(self) -> None:
        """Start a new segment on the next frame and never merge back (the depth scale changed: old keyframes'
        3D points no longer match the new depth)."""
        self.segment += 1
        self._kf = None
        self._map, self._base, self._guesses = [], [], []
        self.failures = 0
        self.why_lost = "calibrated: new depth scale"

    def track(self, rgb: np.ndarray, depth_m: np.ndarray) -> Track:
        k = self.intrinsics
        if rgb.shape[:2] != (k.height, k.width):
            raise ValueError("colour must match the tracker's intrinsics size")
        self.frames += 1
        keypoints, descriptors = self._features(rgb)
        if self._kf is None:
            return self._start(keypoints, descriptors, depth_m)
        if descriptors is None or len(keypoints) < self.min_inliers:
            self.why_lost = f"{len(keypoints)} features (blur, dark or a plain wall)"
            return self._fail(keypoints, descriptors, depth_m)
        kf = self._kf
        found = self._align(kf, keypoints, descriptors, self.min_inliers)
        if found is None:
            return self._fail(keypoints, descriptors, depth_m)
        pose, inliers = found
        step = np.linalg.inv(self._last_pose) @ pose
        if np.linalg.norm(step[:3, 3]) > self.max_step_m or rotation_deg(step) > self.max_step_deg:
            self.why_lost = f"jump of {np.linalg.norm(step[:3, 3]):.2f} m / {rotation_deg(step):.0f} deg"
            return self._fail(keypoints, descriptors, depth_m)
        self.failures = 0
        self.last_inliers = inliers
        self._last_pose = pose
        kf_from_cam = np.linalg.inv(kf.pose) @ pose
        moved = np.linalg.norm(kf_from_cam[:3, 3]) > self.kf_move_m or rotation_deg(kf_from_cam) > self.kf_turn_deg
        if moved or inliers < self.kf_min_inliers:
            if self.loop_closure and self.loop_snap:
                closed = self._close_loop(keypoints, descriptors, pose)
                if closed is not None:
                    self.closures += 1
                    pose = closed
            if self._keyframe(keypoints, descriptors, depth_m, pose):
                self._last_pose = pose
                if self._base:
                    assert self._kf is not None
                    self._try_merge(keypoints, descriptors, pose, self._kf.index)
                    pose = self._last_pose  # in the earlier segment's frame once merged
                return Track(pose, self.segment, keyframe=True, lost=False)
        return Track(pose, self.segment, keyframe=False, lost=False)
