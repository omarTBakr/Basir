"""docs/55: every frame tracked, depth only for the frames the tracker keeps."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from typing import Any

import cv2
import numpy as np
import pytest

from basir.api.estimate import ColourOnlyEstimator
from basir.api.framebus import QueuedFrame
from basir.api.protocol import FrameHeader
from basir.core.types import CameraIntrinsics, Frame
from basir.estimate.depth import encode_depth, small_size
from basir.estimate.offline import replay
from basir.estimate.tracker import DepthBudget, FeatureTracker, Track


def wide_wall(w: int = 320, h: int = 240, span: int = 1000) -> tuple[CameraIntrinsics, Any, np.ndarray]:
    """A long textured wall 0.5 m away; view(dx) is the camera moved dx px (dx * 0.002 m) to the right."""
    k = CameraIntrinsics(fx=250.0, fy=250.0, cx=w / 2, cy=h / 2, width=w, height=h)
    rng = np.random.default_rng(11)
    base = cv2.resize(
        rng.integers(0, 255, (h // 4 + 10, (w + span) // 4, 3), np.uint8),
        (w + span, h + 40),
        interpolation=cv2.INTER_NEAREST,
    )

    def view(dx: float) -> np.ndarray:
        m = np.float32([[1, 0, -dx], [0, 1, -20]])
        return cv2.warpAffine(base, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

    return k, view, np.full((h // 4, w // 4), 0.5, np.float32)


def test_the_budget_gives_depth_to_kept_frames_and_once_a_second() -> None:
    budget = DepthBudget(every_s=1.0)
    assert budget.periodic(0.0)
    budget.used(0.0)
    assert not budget.periodic(0.5) and budget.periodic(1.0)
    assert all(DepthBudget.allows(n) for n in ("start", "rejoin", "keyframe"))
    assert not DepthBudget.allows("remember")


def test_the_tracker_asks_for_depth_only_to_start_and_for_keyframes() -> None:
    k, view, depth = wide_wall()
    tracker = FeatureTracker(k)
    asked: list[tuple[int, str]] = []
    for i, dx in enumerate(range(0, 301, 10)):

        def source(need: str, i: int = i) -> np.ndarray:
            asked.append((i, need))
            return depth

        track = tracker.track(view(dx), source, i * 0.1)
        assert track.pose is not None and track.pose[0, 3] == pytest.approx(dx * 0.002, abs=0.03)
    needs = {n for _, n in asked}
    assert asked[0] == (0, "start") and needs <= {"start", "keyframe", "remember"}
    kept = {i for i, n in asked if n == "keyframe"}
    assert 0 < len(kept) < 30  # most frames were located without asking for depth to keep


def test_without_depth_a_due_keyframe_waits_and_tracking_carries_on() -> None:
    k, view, depth = wide_wall()
    tracker = FeatureTracker(k)
    tracker.track(view(0), depth, 0.0)

    def none(need: str) -> np.ndarray | None:
        return None

    for i, dx in enumerate(range(10, 121, 10), start=1):
        track = tracker.track(view(dx), none, i * 0.1)
        assert track.pose is not None and not track.keyframe
    assert tracker.depth_waits > 0
    assert tracker.track(view(130), depth, 1.3).keyframe  # depth back: the waiting keyframe is taken


class AskingTracker:
    """Asks for depth on the frames listed in `keep` (as a keyframe), locates every frame."""

    def __init__(self, k: CameraIntrinsics, keep: set[int]) -> None:
        self.intrinsics, self.keep, self.segment, self.n = k, keep, 0, 0
        self.given: list[tuple[int, bool]] = []

    def track(self, rgb: np.ndarray, depth: Any, t: float | None = None) -> Track:
        n, self.n = self.n, self.n + 1
        if callable(depth):
            got = depth("keyframe") if n in self.keep else depth("remember")
            self.given.append((n, got is not None))
        else:
            self.given.append((n, True))
        pose = np.eye(4)
        pose[0, 3] = 0.1 * n
        return Track(pose, 0, n in self.keep, False)


async def fake_depth(jpeg: bytes, width: int) -> tuple[bytes, dict[str, float]]:
    rgb = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    w, h = small_size(rgb.shape[1], rgb.shape[0], width)
    return encode_depth(np.full((h, w), 1.5, np.float32))


def jpeg_frame(seq: int) -> QueuedFrame:
    rng = np.random.default_rng(seq)
    rgb = cv2.resize(rng.integers(0, 255, (30, 40, 3), np.uint8), (160, 120))
    _ok, buf = cv2.imencode(".jpg", rgb)
    return QueuedFrame("cam-a", FrameHeader(seq=seq, timestamp=float(seq)), buf.tobytes(), 0.0)


def test_the_estimator_estimates_depth_only_for_kept_frames() -> None:
    got: list[QueuedFrame] = []
    trackers: list[AskingTracker] = []

    def factory(k: CameraIntrinsics) -> AskingTracker:
        trackers.append(AskingTracker(k, keep={0, 3}))
        return trackers[-1]

    est = ColourOnlyEstimator(
        "cam-a",
        "sess",
        fake_depth,
        lambda f, _w, _s: got.append(f),
        hz=10.0,
        depth_width=64,
        tracker_factory=factory,
        ration_depth=True,
    )

    async def run() -> None:
        for seq in range(5):
            await est.process(jpeg_frame(seq))

    asyncio.run(run())
    assert len(got) == 5 and all(f.header.pose is not None for f in got)
    with_depth = [f.header.seq for f in got if f.depth is not None]
    assert with_depth == [0, 3]  # the first (the tracker's start) and the one it kept; not 1, 2, 4
    assert [f.header.pose_source for f in got] == ["camera", "track", "track", "camera", "track"]
    assert est.tracked_only == 3 and est.keyframe_depth == 1
    assert trackers[0].given == [(0, True), (1, False), (2, False), (3, True), (4, False)]


def test_a_tracked_only_frame_moves_the_pose_but_not_the_map_or_memory() -> None:
    from basir.api.ingest import IngestState, _fan_out

    class Calls:
        def __init__(self) -> None:
            self.n = 0

        def submit(self, *a: Any, **k: Any) -> None:
            self.n += 1

        def offer(self, *a: Any, **k: Any) -> None:
            self.n += 1

    maps, memory = Calls(), Calls()
    state = IngestState(None, None, "cpu", None, None, None, None)  # type: ignore[arg-type]
    state.maps, state.memory = maps, memory  # type: ignore[assignment]
    pose = [float(v) for v in np.eye(4).flatten()]
    header = FrameHeader(seq=1, timestamp=1.0, pose=pose, estimated=True, world="sess")
    frame = QueuedFrame("cam-a", replace(header, pose_source="track"), b"jpeg", 0.0)
    _fan_out(state, frame, "sess", "sess")
    assert maps.n == 0 and memory.n == 0
    assert state.poses["cam-a"].session == "sess" and "cam-a" in state.trails
    _fan_out(state, QueuedFrame("cam-a", header, b"jpeg", 0.0), "sess", "sess")
    assert maps.n == 1 and memory.n == 1


def test_replay_rationing_counts_the_frames_that_had_depth() -> None:
    k, view, depth = wide_wall()
    frames = [Frame(id=i, timestamp=i * 0.1, rgb=view(10 * i), intrinsics=k) for i in range(30)]
    every = replay("wall", frames, [depth] * 30, 10.0, intrinsics=k)
    rationed = replay("wall", frames, [depth] * 30, 10.0, intrinsics=k, ration_depth=True)
    assert every.tracked == rationed.tracked == 30 and every.depth_frames == 30
    assert rationed.keyframes <= rationed.depth_frames < 30
