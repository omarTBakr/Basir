"""Put a new phone session back into the saved home map (docs/32).

A colour-only phone's tracker starts every session at a new origin. To make old object positions valid again, the
session's keyframes are matched against the home world's stored keyframes (found by image embedding):

1. ORB features of the new keyframe are matched to a stored keyframe; the stored keyframe's depth lifts its matched
   features to 3D, and its pose takes them into the home world.
2. PnP + RANSAC (>= `min_inliers` inliers) gives the new camera's pose in the home world, T_home_cam.
3. With the new keyframe's own pose in its session, T_session_cam, that is one guess of the session-to-home
   transform T_home_session = T_home_cam @ inv(T_session_cam).
4. `SessionAligner` accepts the transform once two guesses from different keyframes agree within 20 cm and 5 degrees;
   until then the session stays its own world.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from basir.core.types import CameraIntrinsics
from basir.estimate.tracker import rotation_deg

MIN_INLIERS = 30
AGREE_M = 0.20
AGREE_DEG = 5.0


@dataclass(frozen=True)
class StoredView:
    """A home-world keyframe: colour, its depth (metres, any size with the same aspect), intrinsics, pose."""

    rgb: np.ndarray
    depth_m: np.ndarray
    intrinsics: CameraIntrinsics
    T_home_cam: np.ndarray
    keyframe_id: str = ""


@dataclass(frozen=True)
class Fix:
    """One relocalisation: where the new camera is in the home world."""

    T_home_cam: np.ndarray
    inliers: int
    keyframe_id: str


_orb = cv2.ORB_create(2000)  # type: ignore[attr-defined]  # missing from the cv2 stubs
_matcher = cv2.BFMatcher(cv2.NORM_HAMMING)


def _features(rgb: np.ndarray) -> tuple[list[cv2.KeyPoint], np.ndarray | None]:
    keypoints, descriptors = _orb.detectAndCompute(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), None)
    return list(keypoints), descriptors


def locate_in_view(
    rgb: np.ndarray, intrinsics: CameraIntrinsics, view: StoredView, min_inliers: int = MIN_INLIERS
) -> Fix | None:
    """The new camera's pose in the home world from one stored view, or None when they do not match well enough."""
    kq, dq = _features(rgb)
    kr, dr = _features(view.rgb)
    if dq is None or dr is None or len(kq) < min_inliers or len(kr) < min_inliers:
        return None
    pairs = _matcher.knnMatch(dr, dq, k=2)
    good = [m[0] for m in pairs if len(m) == 2 and m[0].distance < 0.75 * m[1].distance]
    if len(good) < min_inliers:
        return None
    k = view.intrinsics
    uv = np.array([kr[m.queryIdx].pt for m in good], np.float64)
    sx, sy = view.depth_m.shape[1] / k.width, view.depth_m.shape[0] / k.height
    cols = np.clip((uv[:, 0] * sx).astype(int), 0, view.depth_m.shape[1] - 1)
    rows = np.clip((uv[:, 1] * sy).astype(int), 0, view.depth_m.shape[0] - 1)
    z = view.depth_m[rows, cols].astype(np.float64)
    ok = (z > 0.1) & (z < 8.0)
    if ok.sum() < min_inliers:
        return None
    cam = np.stack([(uv[ok, 0] - k.cx) / k.fx * z[ok], (uv[ok, 1] - k.cy) / k.fy * z[ok], z[ok]], axis=1)
    home = cam @ view.T_home_cam[:3, :3].T + view.T_home_cam[:3, 3]
    img = np.array([kq[m.trainIdx].pt for m, keep in zip(good, ok, strict=True) if keep], np.float64)
    found, rvec, tvec, inliers = cv2.solvePnPRansac(
        home, img, intrinsics.K, None, iterationsCount=300, reprojectionError=3.0, confidence=0.999
    )
    if not found or inliers is None or len(inliers) < min_inliers:
        return None
    idx = inliers[:, 0]
    rvec, tvec = cv2.solvePnPRefineLM(home[idx], img[idx], intrinsics.K, None, rvec, tvec)
    cam_from_home = np.eye(4)
    cam_from_home[:3, :3] = cv2.Rodrigues(rvec)[0]
    cam_from_home[:3, 3] = tvec[:, 0]
    return Fix(np.linalg.inv(cam_from_home), len(idx), view.keyframe_id)


def agree(a: np.ndarray, b: np.ndarray, metres: float = AGREE_M, degrees: float = AGREE_DEG) -> bool:
    d = np.linalg.inv(a) @ b
    return float(np.linalg.norm(d[:3, 3])) <= metres and rotation_deg(d) <= degrees


@dataclass
class SessionAligner:
    """Collects session-to-home guesses until two from different keyframes agree."""

    guesses: list[tuple[np.ndarray, str]] = field(default_factory=list)  # (T_home_session, keyframe_id)
    T_home_session: np.ndarray | None = None
    keep: int = 8

    def add(self, fix: Fix, T_session_cam: np.ndarray) -> np.ndarray | None:
        """A new fix for a keyframe with pose `T_session_cam`; returns the accepted transform once confirmed."""
        if self.T_home_session is not None:
            return self.T_home_session
        guess = fix.T_home_cam @ np.linalg.inv(T_session_cam)
        for other, kf in self.guesses:
            if kf != fix.keyframe_id and agree(other, guess):
                self.T_home_session = guess
                return guess
        self.guesses = [*self.guesses, (guess, fix.keyframe_id)][-self.keep :]
        return None
