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
- *Merging*: after a new segment did start, its keyframes are matched against the earlier segments' keyframes
  (the last four lost ones, each nearest the place it was lost). Once two of them agree on the same transform
  (20 cm, 5 degrees), the new segment is moved into the earlier one's frame and tracking carries on there under the
  earlier segment number; the frame that merged reports it (`Track.merged`) so the live map can fold its points in.

Each frame is matched against the current keyframe, the previous tracked frame (a fast turn leaves little overlap
with a keyframe 10 degrees back) and the two keyframes nearest the pose a constant-velocity model predicts; the best
PnP wins. A frame far less sharp than the recent ones (motion blur, Laplacian variance) is skipped: no pose, not a
failure. A failed alignment, or a jump no hand-held phone makes between two frames, counts as lost: once no frame
has had a pose for `lost_after_s` seconds and re-joining failed, the tracker starts a new *segment* with its own
origin (positions from two segments cannot be compared until a merge or relocalisation joins them). Poses are
world-from-camera, OpenCV camera axes (x right, y down, z forward), the world being the segment's first camera.

*Resuming* (docs/43): the user flipped to the front camera and back. That gap is a pause, not a loss. `resume(turn)`
restarts the loss clock at the next frame and takes the gyroscope's turn over the gap as the expected pose. The jump
check is made from that expected pose, not from the pose before the gap: a few frames' walk, but only one frame's turn
(the gyroscope measured it; without one, any turn). Re-joining the stored
keyframes near the last place keeps the same segment, so coordinates stay valid across the flip; only `lost_after_s`
of failures after the return start a new one (chained by the gyroscope like any drop).
"""

from __future__ import annotations

from collections.abc import Callable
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
    blurred: bool = False  # skipped as motion-blurred: no pose, but not a failure either
    merged: tuple[int, np.ndarray] | None = None  # (segment folded in, T_now_from_that_segment) on a merge


@dataclass
class _Keyframe:
    points: np.ndarray  # Nx3, in the keyframe's camera
    descriptors: np.ndarray
    pose: np.ndarray  # world-from-camera
    index: int  # order of creation in the segment


def rotation_deg(t: np.ndarray) -> float:
    return math.degrees(math.acos(float(np.clip((np.trace(t[:3, :3]) - 1) / 2, -1.0, 1.0))))


DepthSource = Callable[[str], "np.ndarray | None"]
"""This frame's depth, asked only when needed (docs/55): `need` is "start", "rejoin" or "keyframe" (the frame's
points are kept: give it; None makes a due keyframe wait a frame) or "remember" (the previous-frame candidate: only if
already at hand). Locating a frame needs no depth of its own: PnP uses its keyframe's."""


class DepthBudget:
    """Which frames get depth when tracking runs faster than depth can be estimated (docs/55).

    Starting, re-joining a segment and every new keyframe always get it: on TUM fr1/room putting a due keyframe off
    by even one frame split the walk (1 segment uncapped, 2 at 8 a second, 3 at 4). Other frames are located against
    their keyframe without depth, except that when nothing asked for `every_s` the next frame gets it anyway, so the
    live map and memory still see a phone that stands still. Times are seconds on any one clock."""

    def __init__(self, every_s: float = 1.0) -> None:
        self.every_s = every_s
        self.last = -math.inf

    def periodic(self, t: float) -> bool:
        return t - self.last >= self.every_s

    @staticmethod
    def allows(need: str) -> bool:
        return need in ("start", "rejoin", "keyframe", "weak")

    def used(self, t: float) -> None:
        self.last = t


class FeatureTracker:
    """ORB features matched to the last keyframe, pose by PnP + RANSAC on the keyframe's (estimated) depth.

    Depth errors only bend the scale a little here, where photometric RGB-D odometry diverges on them (docs/32).
    `depth_m` may be smaller than `rgb` (same aspect): keypoints read it at scaled coordinates. It may also be a
    `DepthSource`, so a frame that only needs locating never waits for depth (docs/55).
    """

    def __init__(
        self,
        intrinsics: CameraIntrinsics,
        kf_move_m: float = 0.15,
        kf_turn_deg: float = 10.0,
        min_inliers: int = 25,
        kf_min_inliers: int = 120,
        kf_quality: int = 40,
        max_step_m: float = 0.5,
        max_step_deg: float = 45.0,
        lost_after_s: float = 3.0,
        period_s: float = 0.25,
        features: int = 2000,
        fast_threshold: int = 12,
        ratio: float = 0.75,
        blur_ratio: float = 0.0,  # 0 = off: on the realme walk and TUM it skipped more good frames than bad
        reproj_px: float = 5.0,
        depth_range_m: tuple[float, float] = (0.1, 8.0),
        loop_closure: bool = True,
        loop_snap: bool = True,
        loop_min_inliers: int = 30,
        loop_radius_m: float = 3.0,
        loop_skip: int = 5,
        loop_candidates: int = 8,
        loop_max_jump_m: float = 1.5,
        keep_keyframes: int = 400,
        max_align_m: float = 4.0,
        max_gap_steps: float = 4.0,
    ) -> None:
        import cv2

        self._cv2 = cv2
        self.intrinsics = intrinsics
        self.kf_move_m, self.kf_turn_deg = kf_move_m, kf_turn_deg
        self.min_inliers, self.kf_min_inliers, self.kf_quality = min_inliers, kf_min_inliers, kf_quality
        self.max_step_m, self.max_step_deg = max_step_m, max_step_deg
        self.lost_after_s, self.period_s = lost_after_s, period_s
        self.ratio, self.blur_ratio, self.reproj_px = ratio, blur_ratio, reproj_px
        self.depth_range_m = depth_range_m
        self.loop_closure, self.loop_snap = loop_closure, loop_snap
        self.loop_min_inliers, self.loop_radius_m = loop_min_inliers, loop_radius_m
        self.loop_skip, self.loop_candidates, self.loop_max_jump_m = loop_skip, loop_candidates, loop_max_jump_m
        self.keep_keyframes = keep_keyframes
        # a PnP pose this far from the keyframe it was matched to is degenerate (2026-12-09: 10^14 m on 40 inliers
        # clustered in one corner), and a long gap must not license an unbounded jump
        self.max_align_m, self.max_gap_steps = max_align_m, max_gap_steps
        self.closures = self.rejoins = self.merges = self.resumes = 0
        self._map: list[_Keyframe] = []  # the segment's keyframes, oldest first
        # earlier segments not merged yet, newest last: (segment, keyframes, last pose there)
        self._bases: list[tuple[int, list[_Keyframe], np.ndarray]] = []
        self._guesses: list[tuple[int, np.ndarray, int]] = []  # (base segment, T_base_segment, new keyframe index)
        self._orb = cv2.ORB_create(features, fastThreshold=fast_threshold)  # type: ignore[attr-defined]
        self._matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.segment = 0
        self._segments = 0  # the highest segment number used: a new one never reuses a merged one's number
        self.frames = 0
        self.failures = 0
        self.last_inliers = 0
        self.why_lost = ""  # the last failed frame's reason, for the log
        self._kf: _Keyframe | None = None
        self._prev: _Keyframe | None = None  # the last tracked frame, lifted: matched too, for fast turns
        self._last_pose = np.eye(4)
        self._velocity = np.eye(4)  # last frame-to-frame motion, for the predicted pose
        self._now = 0.0
        self._last_ok = 0.0  # time of the last frame with a pose
        self._sharpness: list[float] = []  # recent sharp frames' Laplacian variance
        self._merged: tuple[int, np.ndarray] | None = None  # set on the frame a merge happened
        self._resume: np.ndarray | None = None  # set by resume(): the gap's turn, applied at the next frame
        self._prior: np.ndarray | None = None  # after a pause: where the camera should be (last pose, turned)
        self._resume_deg = 180.0  # after a pause: the turn allowed away from `_prior`
        self._depth: DepthSource = lambda need: None  # this frame's depth, asked for by need
        self.depth_waits = 0  # keyframes put off because depth was rationed

    def _features(self, gray: np.ndarray) -> tuple[list[object], np.ndarray | None]:
        keypoints, descriptors = self._orb.detectAndCompute(gray, None)
        return list(keypoints), descriptors

    def _blurred(self, gray: np.ndarray) -> bool:
        """A frame far less sharp than the recent ones (a fast turn smears it): skip it, it would only fail."""
        cv2 = self._cv2
        small = cv2.resize(gray, (gray.shape[1] // 2, gray.shape[0] // 2), interpolation=cv2.INTER_AREA)
        sharp = float(cv2.Laplacian(small, cv2.CV_32F).var())
        recent = self._sharpness
        blurred = len(recent) >= 5 and 1.0 < sharp < self.blur_ratio * float(np.median(recent))  # 0: dark or blank
        if not blurred:
            self._sharpness = [*recent, sharp][-15:]
        return blurred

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

    def _remember(
        self, keypoints: list[object], descriptors: np.ndarray, pose: np.ndarray, need: str = "remember"
    ) -> None:
        """Keep this tracked frame to match the next one against (not a keyframe: not stored in the map). Without
        depth at hand the older remembered frame stays (its pose is still right, just further back)."""
        depth_m = self._depth(need)
        if depth_m is None:
            return
        lifted = self._lift(keypoints, descriptors, depth_m)
        self._prev = None if lifted is None else _Keyframe(lifted[0], lifted[1], pose, -1)

    def _keyframe(
        self, keypoints: list[object], descriptors: np.ndarray, pose: np.ndarray, need: str = "keyframe"
    ) -> bool:
        depth_m = self._depth(need)
        if depth_m is None:
            return False
        lifted = self._lift(keypoints, descriptors, depth_m)
        if lifted is None:
            return False
        index = self._map[-1].index + 1 if self._map else 0
        self._kf = _Keyframe(lifted[0], lifted[1], pose, index)
        self._prev = self._kf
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
        good = [m[0] for m in pairs if len(m) == 2 and m[0].distance < self.ratio * m[1].distance]
        if len(good) < min_inliers:
            self.why_lost = f"{len(good)} feature matches"
            return None
        obj = kf.points[[m.queryIdx for m in good]]
        img = np.array([keypoints[m.trainIdx].pt for m in good], np.float64)  # type: ignore[attr-defined]
        ok, rvec, tvec, inliers = cv2.solvePnPRansac(
            obj,
            img,
            k.K,
            None,
            iterationsCount=200,
            reprojectionError=self.reproj_px,
            confidence=0.999,
            flags=cv2.SOLVEPNP_EPNP,
        )
        if not ok or inliers is None or len(inliers) < min_inliers:
            self.why_lost = f"pose check: {0 if inliers is None else len(inliers)} inliers"
            return None
        idx = inliers[:, 0]
        rvec, tvec = cv2.solvePnPRefineLM(obj[idx], img[idx], k.K, None, rvec, tvec)
        cam_from_kf = np.eye(4)
        cam_from_kf[:3, :3] = cv2.Rodrigues(rvec)[0]
        cam_from_kf[:3, 3] = tvec[:, 0]
        if not np.all(np.isfinite(cam_from_kf)) or np.linalg.norm(cam_from_kf[:3, 3]) > self.max_align_m:
            self.why_lost = f"pose check: {np.linalg.norm(cam_from_kf[:3, 3]):.3g} m from the keyframe"
            return None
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

    def _best(
        self, keyframes: list[_Keyframe], keypoints: list[object], descriptors: np.ndarray, min_inliers: int
    ) -> tuple[np.ndarray, int] | None:
        """The pose from whichever of `keyframes` aligns with the most inliers, or None."""
        best: tuple[np.ndarray, int] | None = None
        why = ""
        for kf in {id(k): k for k in keyframes}.values():
            found = self._align(kf, keypoints, descriptors, min_inliers)
            if found is None:
                why = why or self.why_lost
            elif best is None or found[1] > best[1]:
                best = found
        if best is None and why:
            self.why_lost = why  # the first candidate's (the current keyframe's) reason
        return best

    def _try_merge(self, keypoints: list[object], descriptors: np.ndarray, pose: np.ndarray, index: int) -> None:
        """Match a new segment's keyframe against the earlier segments; merge once two guesses agree."""
        why = self.why_lost
        for segment, base, lost_at in reversed(self._bases):
            dist = [float(np.linalg.norm(kf.pose[:3, 3] - lost_at[:3, 3])) for kf in base]
            near = [base[i] for i in np.argsort(dist)[: self.loop_candidates]]
            spread = base[index % len(base) :: max(1, len(base) // self.loop_candidates)]
            best = self._best([*near, *spread[: self.loop_candidates]], keypoints, descriptors, self.loop_min_inliers)
            if best is None:
                continue
            guess = best[0] @ np.linalg.inv(pose)  # base-from-segment
            for seg, other, i in self._guesses:
                d = np.linalg.inv(other) @ guess
                if seg == segment and i != index and np.linalg.norm(d[:3, 3]) <= 0.2 and rotation_deg(d) <= 5.0:
                    self._merge(segment, base, guess)
                    self.why_lost = why
                    return
            self._guesses = [*self._guesses, (segment, guess, index)][-12:]
        self.why_lost = why

    def _merge(self, segment: int, base: list[_Keyframe], guess: np.ndarray) -> None:
        """Move the current segment into earlier segment `segment`'s frame and carry on there."""
        for kf in self._map:
            kf.pose = guess @ kf.pose
        if self._prev is not None and all(self._prev is not kf for kf in self._map):
            self._prev.pose = guess @ self._prev.pose
        self._map = [*base, *self._map][-self.keep_keyframes :]
        for n, kf in enumerate(self._map):
            kf.index = n
        self._last_pose = guess @ self._last_pose
        self._merged = (self.segment, guess)
        self.segment = segment
        self._bases = [b for b in self._bases if b[0] != segment]
        self._guesses = [g for g in self._guesses if g[0] != segment]
        self.merges += 1

    def _rejoin(self, keypoints: list[object], descriptors: np.ndarray | None) -> np.ndarray | None:
        """While lost: this frame's pose from a stored keyframe near the last pose, or None."""
        if descriptors is None or len(keypoints) < self.loop_min_inliers:
            return None
        why = self.why_lost
        best = self._best(self._near(self._last_pose, 0), keypoints, descriptors, self.loop_min_inliers)
        self.why_lost = why
        if best is None:
            return None
        jump = np.linalg.inv(self._last_pose) @ best[0]
        if np.linalg.norm(jump[:3, 3]) > self.loop_max_jump_m:
            return None  # re-joining is to the place the phone was lost, not across the room
        return best[0]

    def _start(self, keypoints: list[object], descriptors: np.ndarray | None, lost: int | None = None) -> Track:
        if self.loop_closure and self._map and lost is not None:  # keep the lost segment to merge back into
            self._bases = [*self._bases, (lost, self._map, self._last_pose)][-4:]
        self._map, self._prev = [], None
        self._velocity = np.eye(4)
        if descriptors is None or not self._keyframe(keypoints, descriptors, np.eye(4), "start"):
            self._kf = None
            return Track(None, self.segment, keyframe=False, lost=True)
        self._last_pose = np.eye(4)
        self._last_ok = self._now
        self.failures = 0
        return Track(np.eye(4), self.segment, keyframe=True, lost=self.frames > 1)

    def _fail(self, keypoints: list[object], descriptors: np.ndarray | None) -> Track:
        if self.loop_closure and self._map:
            pose = self._rejoin(keypoints, descriptors)
            if pose is not None and descriptors is not None and self._keyframe(keypoints, descriptors, pose, "rejoin"):
                self.rejoins += 1
                self._last_pose, self._last_ok, self._velocity = pose, self._now, np.eye(4)
                self._prior = None
                return Track(pose, self.segment, keyframe=True, lost=False)
        self.failures += 1
        if self._now - self._last_ok >= self.lost_after_s:
            lost = self.segment
            self._prior = None
            self._segments += 1
            self.segment = self._segments
            return self._start(keypoints, descriptors, lost)
        return Track(None, self.segment, keyframe=False, lost=True)

    def restart(self) -> None:
        """Start a new segment on the next frame and never merge back (the depth scale changed: old keyframes'
        3D points no longer match the new depth)."""
        self._segments += 1
        self.segment = self._segments
        self._kf, self._prev = None, None
        self._map, self._bases, self._guesses = [], [], []
        self.failures = 0
        self.why_lost = "calibrated: new depth scale"

    def resume(self, turn: np.ndarray | None = None) -> None:
        """The camera was away (docs/43) and comes back with the next frame, turned by `turn` (3x3, the later camera
        in the earlier one's axes, from the gyroscope) when known."""
        self._resume = np.asarray(turn, dtype=np.float64) if turn is not None else np.eye(3)
        self._resume_deg = self.max_step_deg if turn is not None else 180.0
        self.resumes += 1

    def track(self, rgb: np.ndarray, depth_m: np.ndarray | DepthSource, t: float | None = None) -> Track:
        """Align one frame. `t` (seconds) times the loss rule; without it frames are `period_s` apart.

        `depth_m`: the frame's depth, or a `DepthSource` asked only when this frame starts or re-joins a segment or
        becomes a keyframe (docs/55)."""
        if callable(depth_m):
            self._depth = depth_m
        else:
            fixed = depth_m
            self._depth = lambda need: fixed
        k = self.intrinsics
        if rgb.shape[:2] != (k.height, k.width):
            raise ValueError("colour must match the tracker's intrinsics size")
        self.frames += 1
        self._now = t if t is not None else self.frames * self.period_s
        self._merged = None
        if self._resume is not None:  # back from a pause: the loss clock starts now, from the turned pose
            self._last_ok = self._now
            self._prior = self._last_pose.copy()
            self._prior[:3, :3] = self._prior[:3, :3] @ self._resume
            self._velocity = np.eye(4)
            self._resume = None
        gray = self._cv2.cvtColor(rgb, self._cv2.COLOR_RGB2GRAY)
        if self._kf is not None and self._blurred(gray):
            self.why_lost = "motion blur"
            return Track(None, self.segment, keyframe=False, lost=False, blurred=True)
        keypoints, descriptors = self._features(gray)
        if self._kf is None:
            return self._start(keypoints, descriptors)
        if descriptors is None or len(keypoints) < self.min_inliers:
            self.why_lost = f"{len(keypoints)} features (blur, dark or a plain wall)"
            return self._fail(keypoints, descriptors)
        kf = self._kf
        predicted = self._prior if self._prior is not None else self._last_pose @ self._velocity
        candidates = [kf] + ([self._prev] if self._prev is not None and self._prev is not kf else [])
        candidates += [c for c in self._near(predicted, 0)[:2] if c is not kf]
        found = self._best(candidates, keypoints, descriptors, self.min_inliers)
        if found is None:
            return self._fail(keypoints, descriptors)
        pose, inliers = found
        # frames since the last pose (blur skips), capped: a 6 s gap would otherwise allow a 12 m jump
        gap = min(self.max_gap_steps, max(1.0, (self._now - self._last_ok) / self.period_s))
        max_m, max_deg = self.max_step_m * gap, self.max_step_deg * gap
        if self._prior is not None:  # after a pause: judged against the gyroscope's turn
            max_m, max_deg = self.max_step_m * self.max_gap_steps, self._resume_deg
        step = np.linalg.inv(self._prior if self._prior is not None else self._last_pose) @ pose
        if np.linalg.norm(step[:3, 3]) > max_m or rotation_deg(step) > max_deg:
            self.why_lost = f"jump of {np.linalg.norm(step[:3, 3]):.2f} m / {rotation_deg(step):.0f} deg"
            return self._fail(keypoints, descriptors)
        self.failures = 0
        self.last_inliers = inliers
        self._velocity = step if gap <= 1.5 and self._prior is None else np.eye(4)
        self._prior = None
        self._last_pose, self._last_ok = pose, self._now
        kf_from_cam = np.linalg.inv(kf.pose) @ pose
        moved = np.linalg.norm(kf_from_cam[:3, 3]) > self.kf_move_m or rotation_deg(kf_from_cam) > self.kf_turn_deg
        due = (moved or inliers < self.kf_min_inliers) and inliers >= self.kf_quality
        if due and self._depth("keyframe") is None:  # depth is rationed: try again on the next frame
            self.depth_waits += 1
            due = False
        if due:
            if self.loop_closure and self.loop_snap:
                closed = self._close_loop(keypoints, descriptors, pose)
                if closed is not None:
                    self.closures += 1
                    pose = closed
            if self._keyframe(keypoints, descriptors, pose):
                self._last_pose = pose
                if self._bases:
                    assert self._kf is not None
                    self._try_merge(keypoints, descriptors, pose, self._kf.index)
                    pose = self._last_pose  # in the earlier segment's frame once merged
                return Track(pose, self.segment, keyframe=True, lost=False, merged=self._merged)
        # weak tracking (a fast turn) leans on the previous frame next time: worth its depth then (docs/55)
        self._remember(keypoints, descriptors, pose, "weak" if inliers < self.kf_min_inliers else "remember")
        return Track(pose, self.segment, keyframe=False, lost=False)
