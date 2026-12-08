"""Colour-only phones (docs/32): depth encoding, the odometry tracker, the per-phone estimator and its ingest hook."""

from __future__ import annotations

import asyncio
from dataclasses import replace
import json

import cv2
from fastapi.testclient import TestClient
import numpy as np
import pytest

from basir.api.estimate import (
    ColourOnlyEstimator,
    colour_intrinsics,
    guess_intrinsics,
    needs_estimate,
    segment_world,
)
from basir.api.framebus import QueuedFrame
from basir.api.protocol import FrameHeader, encode_frame
from basir.api.rgbd import decode_depth
from basir.core.types import CameraIntrinsics
from basir.estimate.depth import encode_depth, small_size
from basir.estimate.tracker import FeatureTracker, OdometryTracker, Track

W, H = 128, 96


def texture(seed: int = 0, w: int = W + 40, h: int = H + 40) -> np.ndarray:
    """A smooth random texture with enough gradients for photometric odometry."""
    rng = np.random.default_rng(seed)
    noise = rng.integers(0, 255, (h // 4, w // 4, 3), np.uint8)
    return cv2.GaussianBlur(cv2.resize(noise, (w, h), interpolation=cv2.INTER_CUBIC), (5, 5), 0)


def jpeg(rgb: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    assert ok
    return buf.tobytes()


def frame(seq: int, image: np.ndarray, **header: object) -> QueuedFrame:
    return QueuedFrame("cam-a", FrameHeader(seq=seq, timestamp=float(seq), **header), jpeg(image), 0.0)  # type: ignore[arg-type]


# --- helpers ---------------------------------------------------------------------------


def test_guessed_intrinsics_follow_the_field_of_view() -> None:
    k = guess_intrinsics(640, 480, 90.0)
    assert k.fx == pytest.approx(320.0) and (k.cx, k.cy) == (320, 240)


def test_phone_intrinsics_are_scaled_to_the_jpeg() -> None:
    k = colour_intrinsics({"fx": 500, "fy": 500, "cx": 320, "cy": 240, "width": 640, "height": 480}, 320, 240, 65)
    assert (k.fx, k.width) == (250, 320) and k.cx == pytest.approx(160, abs=0.5)
    assert colour_intrinsics(None, 320, 240, 65).fx == pytest.approx(guess_intrinsics(320, 240, 65).fx)


def test_segments_get_their_own_world() -> None:
    assert segment_world("sess", 0) == "sess" and segment_world("sess", 2) == "sess.s2"


def test_only_frames_without_depth_and_pose_need_an_estimate() -> None:
    image = texture()
    assert needs_estimate(frame(0, image))
    assert not needs_estimate(frame(0, image, pose=np.eye(4).flatten().tolist()))


def test_encoded_depth_decodes_unchanged() -> None:
    depth = np.array([[0.5, 2.25], [0.0, np.nan]], np.float32)
    raw, header = encode_depth(depth)
    back = decode_depth(raw, FrameHeader(seq=0, timestamp=0.0, depth=header))
    assert back[0, 0] == pytest.approx(0.5) and back[0, 1] == pytest.approx(2.25)
    assert back[1, 0] == 0 and back[1, 1] == 0  # missing and non-finite become "no reading"
    assert small_size(640, 480, 256) == (256, 192) and small_size(100, 50, 256) == (100, 50)


# --- tracker ---------------------------------------------------------------------------


def shifted_view(base: np.ndarray, dx_px: float) -> np.ndarray:
    """The crop a camera sees after moving right by dx_px / fx * depth (a fronto-parallel plane)."""
    m = np.float32([[1, 0, -20 - dx_px], [0, 1, -20]])
    return cv2.warpAffine(base, m, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def test_the_tracker_follows_a_sideways_move() -> None:
    k = CameraIntrinsics(fx=100.0, fy=100.0, cx=W / 2, cy=H / 2, width=W, height=H)
    tracker = OdometryTracker(k)
    base, depth = texture(1), np.full((H, W), 2.0, np.float32)
    first = tracker.track(shifted_view(base, 0), depth)
    assert first.pose is not None and np.allclose(first.pose, np.eye(4)) and not first.lost
    second = tracker.track(shifted_view(base, 2.5), depth)  # 2.5 px at fx 100 and 2 m = 5 cm to the right
    assert second.pose is not None and not second.lost
    assert second.pose[0, 3] == pytest.approx(0.05, abs=0.015)
    assert abs(second.pose[1, 3]) < 0.015 and abs(second.pose[2, 3]) < 0.03


def test_the_tracker_starts_a_new_segment_after_losing_track() -> None:
    k = CameraIntrinsics(fx=100.0, fy=100.0, cx=W / 2, cy=H / 2, width=W, height=H)
    tracker = OdometryTracker(k, lost_after=2)
    base, depth = texture(2), np.full((H, W), 2.0, np.float32)
    tracker.track(shifted_view(base, 0), depth)
    no_depth = np.zeros((H, W), np.float32)  # nothing to align with
    assert tracker.track(shifted_view(base, 1), no_depth) == Track(None, 0, keyframe=False, lost=True)
    restarted = tracker.track(shifted_view(base, 1), no_depth)
    assert restarted.segment == 1 and restarted.lost and restarted.pose is not None
    with pytest.raises(ValueError):
        tracker.track(np.zeros((10, 10, 3), np.uint8), np.zeros((10, 10), np.float32))


def test_the_feature_tracker_follows_a_sideways_move_with_small_depth() -> None:
    w, h = 320, 240
    k = CameraIntrinsics(fx=250.0, fy=250.0, cx=w / 2, cy=h / 2, width=w, height=h)
    tracker = FeatureTracker(k)
    rng = np.random.default_rng(7)
    base = cv2.resize(rng.integers(0, 255, (60, 85, 3), np.uint8), (w + 40, h + 40), interpolation=cv2.INTER_NEAREST)
    depth = np.full((h // 4, w // 4), 2.0, np.float32)  # a quarter of the colour size, as the server sends

    def view(dx: float) -> np.ndarray:
        m = np.float32([[1, 0, -20 - dx], [0, 1, -20]])
        return cv2.warpAffine(base, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

    assert tracker.track(view(0), depth).pose is not None
    moved = tracker.track(view(5.0), depth)  # 5 px at fx 250 and 2 m = 4 cm to the right
    assert moved.pose is not None and not moved.lost and tracker.last_inliers >= 25
    assert moved.pose[0, 3] == pytest.approx(0.04, abs=0.01) and abs(moved.pose[2, 3]) < 0.03
    blank = tracker.track(np.zeros((h, w, 3), np.uint8), depth)  # no features: lost, same segment
    assert blank.pose is None and blank.lost and blank.segment == 0


# --- estimator -------------------------------------------------------------------------


class FakeTracker:
    def __init__(self, k: CameraIntrinsics, answers: list[Track]) -> None:
        self.k, self.answers, self.segment = k, answers, 0
        self.seen: list[tuple[int, int]] = []

    def track(self, rgb: np.ndarray, depth_m: np.ndarray) -> Track:
        assert rgb.shape[:2] == depth_m.shape == (self.k.height, self.k.width)
        self.seen.append(depth_m.shape)
        answer = self.answers.pop(0)
        self.segment = answer.segment
        return answer


async def fake_depth(jpeg_bytes: bytes, width: int) -> tuple[bytes, dict[str, float]]:
    rgb = cv2.imdecode(np.frombuffer(jpeg_bytes, np.uint8), cv2.IMREAD_COLOR)
    w, h = small_size(rgb.shape[1], rgb.shape[0], width)
    return encode_depth(np.full((h, w), 1.5, np.float32))


def make_estimator(answers: list[Track], sink: list[tuple[QueuedFrame, str]]) -> ColourOnlyEstimator:
    trackers: list[FakeTracker] = []

    def factory(k: CameraIntrinsics) -> FakeTracker:
        trackers.append(FakeTracker(k, answers))
        return trackers[-1]

    return ColourOnlyEstimator(
        "cam-a", "sess", fake_depth, lambda f, w: sink.append((f, w)), depth_width=64, tracker_factory=factory
    )


def test_an_estimated_frame_carries_depth_pose_and_intrinsics() -> None:
    got: list[tuple[QueuedFrame, str]] = []
    pose = np.eye(4)
    pose[0, 3] = 0.3
    est = make_estimator([Track(np.eye(4), 0, True, False), Track(pose, 0, False, False)], got)
    image = texture(3, 160, 120)
    asyncio.run(est.process(frame(0, image)))
    done = asyncio.run(est.process(frame(1, image)))
    assert done is not None and len(got) == 2
    header = done.header
    assert header.estimated and header.world == "sess" and got[1][1] == "sess"
    assert header.pose is not None and header.pose[3] == pytest.approx(0.3)
    assert header.depth == {"width": 64.0, "height": 48.0, "scale": 0.001}
    assert header.intrinsics is not None and header.intrinsics["width"] == 160  # the colour image's size
    assert header.up == [0.0, -1.0, 0.0] and header.jpeg_bytes == len(done.jpeg)
    assert decode_depth(done.depth, header)[0, 0] == pytest.approx(1.5)  # type: ignore[arg-type]


def test_lost_frames_are_held_back_and_a_new_segment_is_a_new_world() -> None:
    got: list[tuple[QueuedFrame, str]] = []
    est = make_estimator(
        [Track(np.eye(4), 0, True, False), Track(None, 0, False, True), Track(np.eye(4), 1, True, True)], got
    )
    image = texture(4, 160, 120)
    asyncio.run(est.process(frame(0, image)))
    assert asyncio.run(est.process(frame(1, image))) is None
    asyncio.run(est.process(frame(2, image)))
    assert [w for _, w in got] == ["sess", "sess.s1"]
    assert est.stats()["lost"] == 2 and est.stats()["segment"] == 1


def test_the_estimator_takes_only_the_latest_frame() -> None:
    got: list[tuple[QueuedFrame, str]] = []
    est = make_estimator([Track(np.eye(4), 0, True, False)] * 5, got)
    est.period = 0.0
    image = texture(5, 160, 120)

    async def scenario() -> None:
        task = asyncio.create_task(est.run())
        for seq in range(3):
            est.offer(frame(seq, image))
        while not got:
            await asyncio.sleep(0.01)
        task.cancel()

    asyncio.run(scenario())
    assert [f.header.seq for f, _ in got] == [2] and est.skipped == 2


# --- ingest ----------------------------------------------------------------------------


def test_colour_only_frames_go_through_the_estimator(client: TestClient) -> None:
    state = client.app.state.ingest  # type: ignore[attr-defined]
    made: list[ColourOnlyEstimator] = []

    class Immediate(ColourOnlyEstimator):
        def offer(self, f: QueuedFrame) -> None:  # complete at once with a fixed pose
            done = replace(f, header=replace(f.header, pose=np.eye(4).flatten().tolist(), estimated=True))
            self.sink(done, "sess-est")

    def factory(device: str, session: str, sink):  # type: ignore[no-untyped-def]
        made.append(Immediate(device, session, fake_depth, sink))
        return made[-1]

    state.estimate = factory
    try:
        with client.websocket_connect("/ws/stream/colour-a") as ws:
            ws.send_bytes(encode_frame(FrameHeader(seq=0, timestamp=1.0), jpeg(texture(6, 64, 48))))
            assert json.loads(ws.receive_text())["seq"] == 0  # live inference still sees the raw frame
            assert "colour-a" in state.estimators
            pose = state.current_pose("colour-a")
            assert pose is not None and pose.world == "sess-est"
        assert len(made) == 1
    finally:
        state.estimate = None
