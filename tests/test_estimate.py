"""Colour-only phones (docs/32): depth encoding, the feature tracker, the per-phone estimator and its ingest hook."""

from __future__ import annotations

import asyncio
from typing import Any

import cv2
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
from basir.api.protocol import FrameHeader
from basir.api.rgbd import decode_depth
from basir.core.types import CameraIntrinsics
from basir.estimate.depth import encode_depth, small_size
from basir.estimate.tracker import FeatureTracker, Track

W, H = 128, 96


def texture(seed: int = 0, w: int = W + 40, h: int = H + 40) -> np.ndarray:
    """A smooth random texture (the estimator tests decode it from a JPEG)."""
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


def test_a_portrait_frame_spreads_the_field_of_view_over_its_long_side() -> None:
    """The realme sends 640x853 portrait frames: 65 degrees across 640 px made the focal length 1.3x too short."""
    portrait, landscape = guess_intrinsics(640, 853, 65.0), guess_intrinsics(853, 640, 65.0)
    assert portrait.fx == pytest.approx(landscape.fx) and portrait.fx == pytest.approx(
        853 / 2 / np.tan(np.radians(32.5))
    )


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

LOST_FRAMES = 13  # FeatureTracker starts a new segment after 3 s without a pose; frames are 0.25 s apart


def shifted_view(base: np.ndarray, dx_px: float) -> np.ndarray:
    """The crop a camera sees after moving right by dx_px / fx * depth (a fronto-parallel plane)."""
    m = np.float32([[1, 0, -20 - dx_px], [0, 1, -20]])
    return cv2.warpAffine(base, m, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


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


def wide_wall(w: int = 320, h: int = 240, span: int = 1000) -> tuple[CameraIntrinsics, object, np.ndarray]:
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


def test_walking_back_after_losing_track_rejoins_the_same_segment() -> None:
    k, view, depth = wide_wall()
    tracker = FeatureTracker(k)
    for dx in range(0, 501, 20):
        assert tracker.track(view(dx), depth).pose is not None
    assert tracker.track(np.zeros((k.height, k.width, 3), np.uint8), depth).lost
    back = tracker.track(view(0), depth)  # no overlap with the current keyframe: only the stored map knows it
    assert back.pose is not None and back.segment == 0 and not back.lost and tracker.rejoins == 1
    assert back.pose[0, 3] == pytest.approx(0.0, abs=0.03)


def test_a_new_segment_merges_back_once_two_keyframes_agree() -> None:
    k, view, depth = wide_wall()
    tracker = FeatureTracker(k)
    for dx in range(0, 301, 20):
        tracker.track(view(dx), depth)
    blank = np.zeros((k.height, k.width, 3), np.uint8)
    for _ in range(LOST_FRAMES):  # no pose for 3 s at 4 Hz
        tracker.track(blank, depth)
    restart = tracker.track(view(700), depth)  # far from anything seen: a new origin
    assert restart.segment == 1 and restart.pose is not None and np.allclose(restart.pose, np.eye(4))
    last = restart
    merged = []
    for dx in range(680, 199, -20):  # walk back over the first segment's wall
        last = tracker.track(view(dx), depth)
        if last.merged is not None:
            merged.append(last.merged)
    assert tracker.merges == 1 and last.segment == 0 and last.pose is not None
    assert last.pose[0, 3] == pytest.approx(200 * 0.002, abs=0.03)
    assert merged and merged[0][0] == 1  # the frame that merged says which segment and by what transform
    # segment 1's origin (dx 700) lies at x = 1.4 m in segment 0's frame
    assert merged[0][1][0, 3] == pytest.approx(700 * 0.002, abs=0.05)
    for _ in range(LOST_FRAMES):
        tracker.track(blank, depth)
    again = tracker.track(view(900), depth)
    assert again.segment == 2  # a new number: "1" was merged and may still have a map of its own


def test_a_short_loss_keeps_the_segment_and_a_long_one_starts_a_new_one() -> None:
    """Tracking is lost by time (3 s without a pose), not after three bad frames: a plain wall for a second or two
    no longer splits the walk."""
    k, view, depth = wide_wall()
    tracker = FeatureTracker(k, loop_closure=False)
    t = 0.0
    for dx in range(0, 101, 20):
        tracker.track(view(dx), depth, t)
        t += 0.25
    blank = np.zeros((k.height, k.width, 3), np.uint8)
    for _ in range(8):  # 2 s of nothing
        assert tracker.track(blank, depth, t).segment == 0
        t += 0.25
    back = tracker.track(view(100), depth, t)
    assert back.pose is not None and back.segment == 0 and not back.lost
    for _ in range(13):  # 3.25 s of nothing
        last = tracker.track(blank, depth, t)
        t += 0.25
    assert last.segment == 1


def test_a_fast_turn_tracks_against_the_previous_frame() -> None:
    """Each frame is also matched against the last tracked frame, not only the keyframe further back."""
    k, view, depth = wide_wall()
    tracker = FeatureTracker(k, loop_closure=False, kf_move_m=10.0, kf_turn_deg=90.0, kf_min_inliers=0)
    poses = [tracker.track(view(dx), depth) for dx in range(0, 361, 40)]  # never a new keyframe after the first
    assert all(p.pose is not None and not p.lost for p in poses)  # 360 px from the keyframe: no overlap left
    assert poses[-1].pose is not None and poses[-1].pose[0, 3] == pytest.approx(360 * 0.002, abs=0.03)


def test_without_loop_closure_a_loss_starts_a_segment_for_good() -> None:
    k, view, depth = wide_wall()
    tracker = FeatureTracker(k, loop_closure=False)
    for dx in range(0, 301, 20):
        tracker.track(view(dx), depth)
    for _ in range(LOST_FRAMES):  # no pose for 3 s at 4 Hz
        tracker.track(np.zeros((k.height, k.width, 3), np.uint8), depth)
    last = tracker.track(view(700), depth)
    for dx in range(680, 199, -20):
        last = tracker.track(view(dx), depth)
    assert last.segment == 1 and tracker.merges == 0


# --- estimator -------------------------------------------------------------------------


class FakeTracker:
    def __init__(self, k: CameraIntrinsics, answers: list[Track]) -> None:
        self.k, self.answers, self.segment = k, answers, 0
        self.intrinsics = k
        self.seen: list[tuple[int, int]] = []

    def track(self, rgb: np.ndarray, depth_m: np.ndarray, t: float | None = None) -> Track:
        assert rgb.shape[:2] == (self.k.height, self.k.width)  # full colour; depth at its own (smaller) size
        self.seen.append(depth_m.shape)
        answer = self.answers.pop(0)
        self.segment = answer.segment
        return answer

    def restart(self) -> None:
        self.restarted = True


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
        "cam-a", "sess", fake_depth, lambda f, w, _s: sink.append((f, w)), depth_width=64, tracker_factory=factory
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


def moved(x: float) -> np.ndarray:
    pose = np.eye(4)
    pose[0, 3] = x
    return pose


def test_without_chaining_lost_frames_are_held_back_and_a_new_segment_is_a_new_world() -> None:
    got: list[tuple[QueuedFrame, str]] = []
    est = make_estimator(
        [Track(np.eye(4), 0, True, False), Track(None, 0, False, True), Track(np.eye(4), 1, True, True)], got
    )
    est.chain = False
    image = texture(4, 160, 120)
    asyncio.run(est.process(frame(0, image)))
    assert asyncio.run(est.process(frame(1, image))) is None
    asyncio.run(est.process(frame(2, image)))
    assert [w for _, w in got] == ["sess", "sess.s1"]
    assert est.stats()["lost"] == 2 and est.stats()["segment"] == 1


def test_a_new_segment_continues_from_the_last_pose_in_the_session_s_world() -> None:
    """Tracking lost at x = 2 m: the new segment's origin is placed there, so its poses stay comparable."""
    sent: list[tuple[QueuedFrame, str, str]] = []
    answers = [
        Track(np.eye(4), 0, True, False),
        Track(moved(2.0), 0, False, False),
        Track(None, 0, False, True),
        Track(np.eye(4), 1, True, True),  # the tracker restarts at its own origin
        Track(moved(0.5), 1, False, False),
    ]
    trackers: list[FakeTracker] = []

    def factory(k: CameraIntrinsics) -> FakeTracker:
        trackers.append(FakeTracker(k, answers))
        return trackers[-1]

    est = ColourOnlyEstimator(
        "cam-a", "sess", fake_depth, lambda f, w, m: sent.append((f, w, m)), depth_width=64, tracker_factory=factory
    )
    image = texture(4, 160, 120)
    for i in range(5):
        asyncio.run(est.process(frame(i, image)))
    assert [(w, m) for _, w, m in sent] == [("sess", "sess")] * 2 + [("sess", "sess.s1")] * 2
    xs = [f.header.pose[3] for f, _, _ in sent]  # type: ignore[index]
    assert xs == pytest.approx([0.0, 2.0, 2.0, 2.5])  # no jump back to 0 at the restart
    assert est.stats()["chained"] == [1]


def test_a_merge_replaces_the_guessed_anchor_and_corrects_what_the_segment_stored() -> None:
    corrections: list[tuple[str, str, np.ndarray]] = []
    sent: list[QueuedFrame] = []
    really = moved(2.4)  # where segment 1's origin really is in segment 0 (the phone moved 0.4 m while lost)
    answers = [
        Track(np.eye(4), 0, True, False),
        Track(moved(2.0), 0, False, False),
        Track(np.eye(4), 1, True, True),
        Track(really @ moved(0.3), 0, True, False, merged=(1, really)),  # merged: now in segment 0's frame
    ]
    est = ColourOnlyEstimator(
        "cam-a",
        "sess",
        fake_depth,
        lambda f, w, m: sent.append(f),
        depth_width=64,
        tracker_factory=lambda k: FakeTracker(k, answers),
    )
    est.on_correct = lambda session, world, c, up: corrections.append((session, world, c))
    image = texture(4, 160, 120)
    for i in range(4):
        asyncio.run(est.process(frame(i, image)))
    assert [(s, w) for s, w, _ in corrections] == [("sess.s1", "sess")]
    assert corrections[0][2][0, 3] == pytest.approx(0.4)  # guessed 2.0 m, measured 2.4 m
    # docs/55: the gap guess (2 m/s at the drop, 1 s, capped at 1 m: 3.0 m) is only measured: 0.6 m off, held 0.4 m
    assert est.stats()["anchor_errors"] == [(pytest.approx(0.6), pytest.approx(0.4))]
    assert sent[-1].header.pose[3] == pytest.approx(2.7)  # type: ignore[index]
    assert est.stats()["chained"] == []  # merged into an exact segment: exact too


def test_after_joining_home_poses_go_out_in_home_coordinates() -> None:
    from basir.memory.relocaliser import Joined

    got: list[tuple[QueuedFrame, str, str]] = []
    shift = np.eye(4)
    shift[0, 3] = 3.0
    asked: list[str] = []

    async def relocalise(device, session, jpeg_bytes, k, pose, up):  # type: ignore[no-untyped-def]
        asked.append(session)
        return Joined("home", shift, (0.0, 0.0, 1.0))

    trackers: list[FakeTracker] = []

    def factory(k: CameraIntrinsics) -> FakeTracker:
        trackers.append(FakeTracker(k, [Track(np.eye(4), 0, True, False)] * 3))
        return trackers[-1]

    est = ColourOnlyEstimator(
        "cam-a",
        "sess",
        fake_depth,
        lambda f, w, s: got.append((f, w, s)),
        depth_width=64,
        tracker_factory=factory,
        relocalise=relocalise,
    )
    image = texture(8, 160, 120)

    async def scenario() -> None:
        await est.process(frame(0, image))  # own world; relocalisation starts in the background
        await asyncio.sleep(0.01)
        await est.process(frame(1, image))

    asyncio.run(scenario())
    assert asked == ["sess"] and est.stats()["joined"] == ["sess"]
    assert [(w, s) for _, w, s in got] == [("sess", "sess"), ("home", "sess.h")]
    second = got[1][0].header
    assert second.pose is not None and second.pose[3] == pytest.approx(3.0) and second.up == [0.0, 0.0, 1.0]


class RelocStore:
    def __init__(self, home_up: tuple[float, float, float] | None) -> None:
        self.home_up = home_up
        self.joins: list[tuple[str, str, Any]] = []

    async def world_up(self, world: str) -> tuple[float, float, float] | None:
        return self.home_up

    async def join_world(self, session: str, device: str, world: str, up: Any, transform: np.ndarray) -> None:
        self.joins.append((session, world, transform))

    async def nearest_views(self, embedding: np.ndarray, world: str, k: int) -> list[Any]:
        return []


class RelocPerception:
    async def embed_images(self, jpegs: list[bytes]) -> np.ndarray:
        return np.ones((len(jpegs), 4), np.float32)


def test_the_first_session_claims_home_and_others_wait_for_a_match() -> None:
    from basir.memory.relocaliser import Relocaliser

    k = CameraIntrinsics(fx=100.0, fy=100.0, cx=80, cy=60, width=160, height=120)
    jpeg_bytes = jpeg(texture(9, 160, 120))
    empty = RelocStore(None)
    joined = asyncio.run(
        Relocaliser(empty, RelocPerception(), "home").offer("cam", "s1", jpeg_bytes, k, np.eye(4), (0, -1, 0))
    )
    assert joined is not None and joined.world == "home" and empty.joins[0][:2] == ("s1", "home")
    busy = RelocStore((0.0, -1.0, 0.0))
    reloc = Relocaliser(busy, RelocPerception(), "home", every_s=2.0)
    assert asyncio.run(reloc.offer("cam", "s2", jpeg_bytes, k, np.eye(4), (0, -1, 0), now=10.0)) is None
    assert busy.joins == []  # no stored views to match yet: stays its own world
    assert reloc.sessions["s2"].last_try == 10.0


# --- gravity and calibration (docs/32) --------------------------------------------------------


def _tilted(deg: float) -> np.ndarray:
    """A camera pitched down by `deg` about its x axis (world = the first camera)."""
    a = np.radians(deg)
    t = np.eye(4)
    t[:3, :3] = [[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]]
    return t


def test_world_up_comes_from_gravity_not_from_a_level_start() -> None:
    from basir.estimate.gravity import GravityUp

    # the phone started pitched 30 degrees down: true up, in that first camera's axes, is not -y
    true_up = _tilted(30)[:3, :3].T @ np.array([0.0, -1.0, 0.0])
    g = GravityUp(settle=3)
    for deg in (0, 5, -5, 10, 0, 2):
        pose = _tilted(deg)
        g.add(pose, list(pose[:3, :3].T @ true_up))  # what the accelerometer reports in each camera
    assert g.frozen is not None and np.degrees(np.arccos(np.dot(g.frozen, true_up))) < 0.5
    before = g.frozen
    g.add(np.eye(4), [1.0, 0.0, 0.0])  # once settled, later readings (drift, a jolt) cannot tilt it
    assert g.frozen == before


def test_a_jolt_far_from_gravity_is_ignored() -> None:
    from basir.estimate.gravity import GravityUp

    g = GravityUp(settle=50)
    for _ in range(6):
        g.add(np.eye(4), [0.0, -1.0, 0.0])
    g.add(np.eye(4), [1.0, 0.0, 0.0])
    assert g.up is not None and g.up[1] == pytest.approx(-1.0)


def test_the_estimator_sends_the_gravity_up() -> None:
    got: list[tuple[QueuedFrame, str]] = []
    est = make_estimator([Track(np.eye(4), 0, True, False)], got)
    done = asyncio.run(est.process(frame(0, texture(6, 160, 120), gravity=[0.0, -0.8, 0.6])))
    assert done is not None and done.header.up == pytest.approx([0.0, -0.8, 0.6])


def test_calibration_finds_the_scale_and_applies_it_to_later_depth() -> None:
    from basir.estimate.calibration import scale_from

    got: list[tuple[QueuedFrame, str]] = []
    saved: list[tuple[str, float, float]] = []
    est = make_estimator([Track(np.eye(4), 0, True, False)] * 12, got)
    est.on_calibrated = lambda d, s, m: saved.append((d, s, m))
    image = texture(7, 160, 120)

    async def scenario() -> tuple[float | None, str]:
        measuring = asyncio.create_task(est.calibrate(1.2))  # the wall is 1.2 m away; the estimate says 1.5 m
        await asyncio.sleep(0)
        for i in range(8):
            await est.process(frame(i, image))
        return await measuring

    scale, why = asyncio.run(scenario())
    assert why == "" and scale == pytest.approx(0.8) and saved == [("cam-a", pytest.approx(0.8), 1.2)]
    done = asyncio.run(est.process(frame(9, image)))
    assert done is not None and decode_depth(done.depth, done.header)[10, 10] == pytest.approx(1.2, abs=0.002)  # type: ignore[arg-type]
    assert scale_from([1.5, 1.5], 4.0)[0] is None  # 2.7x: not a wall at that distance
    assert scale_from([1.0, 1.3], 1.0)[1] == "the phone moved while measuring"
    # 8 frames: the 2 highest and lowest are left out (a hand passing), the rest agree within 12 %
    assert scale_from([0.4, 1.0, 1.02, 1.05, 0.98, 1.01, 1.03, 3.0], 1.0)[0] == pytest.approx(1 / 1.015, rel=0.02)


def test_an_uncalibrated_phone_is_tracked_but_nothing_is_kept_until_it_measures() -> None:
    """docs/57: calibration is required once per phone; until then its frames are not passed on."""
    got: list[tuple[QueuedFrame, str]] = []
    est = make_estimator([Track(np.eye(4), 0, True, False)] * 14, got)
    est.calibrated = False
    image = texture(7, 160, 120)

    async def scenario() -> tuple[float | None, str]:
        assert await est.process(frame(0, image)) is not None and got == [] and est.held == 1
        measuring = asyncio.create_task(est.calibrate(1.2))
        await asyncio.sleep(0)
        for i in range(1, 9):
            await est.process(frame(i, image))
        return await measuring

    scale, _ = asyncio.run(scenario())
    assert scale is not None and est.calibrated and est.stats()["calibrated"]
    kept = len(got)
    asyncio.run(est.process(frame(20, image)))
    assert len(got) == kept + 1  # measured: kept from now on


def test_depth_scales_are_kept_per_phone(tmp_path) -> None:  # type: ignore[no-untyped-def]
    from basir.estimate.calibration import DepthScales

    scales = DepthScales(tmp_path / "depth_scales.json")
    assert scales.get("realme") is None
    scales.set("realme", 0.86, 2.0)
    assert DepthScales(tmp_path / "depth_scales.json").get("realme") == pytest.approx(0.86)
    assert scales.forget("realme") and scales.get("realme") is None and not scales.forget("realme")  # docs/57


def test_a_hand_held_phone_s_jittery_gravity_still_settles() -> None:
    from basir.estimate.gravity import GravityUp

    rng = np.random.default_rng(1)
    true_up = np.array([0.0, -0.8, -0.6])
    g = GravityUp()
    for _ in range(45):  # every reading about 6 degrees off: the old "20 in a row within 5 degrees" never froze
        v = true_up + rng.normal(0, np.radians(6), 3)
        g.add(np.eye(4), list(v / np.linalg.norm(v)))
    assert g.frozen is not None
    assert np.degrees(np.arccos(np.dot(g.frozen, true_up))) < 3.0
    late = GravityUp(freeze_after=10)
    for _ in range(10):
        v = true_up + rng.normal(0, np.radians(3), 3)
        late.add(np.eye(4), list(v / np.linalg.norm(v)))
    assert late.frozen is not None  # frozen after `freeze_after` readings in any case


def test_a_new_depth_scale_restarts_tracking_without_merging_back() -> None:
    k, view, depth = wide_wall()
    tracker = FeatureTracker(k)
    for dx in range(0, 301, 20):
        tracker.track(view(dx), depth)
    tracker.restart()  # calibrated: earlier keyframes hold points at the old scale
    first = tracker.track(view(300), depth * 0.8)
    assert first.segment == 1 and first.pose is not None and np.allclose(first.pose, np.eye(4))
    last = first
    for dx in range(280, 0, -20):  # back over the old wall: it must not merge into the old-scale segment
        last = tracker.track(view(dx), depth * 0.8)
    assert last.segment == 1 and tracker.merges == 0


def test_offline_replay_reports_tracking_of_a_recording(tmp_path: Any) -> None:
    from basir.core.types import Frame
    from basir.estimate.offline import at_rate, cached_depths, replay

    assert at_rate([0.0, 0.1, 0.2, 0.26, 0.5, 0.52, 0.8], 4.0) == [0, 3, 5, 6]  # at least 0.25 s apart
    k, view, _ = wide_wall()
    frames = [Frame(id=i, timestamp=i * 0.25, rgb=view(i * 20), intrinsics=k) for i in range(12)]
    calls = []

    def model(rgb: np.ndarray, width: int) -> np.ndarray:
        calls.append(width)
        return np.full((rgb.shape[0] * width // rgb.shape[1], width), 0.5, np.float32)

    cache = tmp_path / "seq.npz"
    depths = cached_depths(frames, cache, model)
    assert len(calls) == 12 and len(cached_depths(frames, cache, model)) == 12 and len(calls) == 12  # cached
    report = replay("seq", frames, depths, 4.0, intrinsics=k)
    assert report.tracked == 12 and report.segments == 1 and report.longest_track == 12
    assert report.summary()["tracked_share"] == 1.0
    report.write_csv(tmp_path / "out.csv")
    assert len((tmp_path / "out.csv").read_text().splitlines()) == 13


def chained(answers: list[Track], sent: list[QueuedFrame]) -> ColourOnlyEstimator:
    return ColourOnlyEstimator(
        "cam-a",
        "sess",
        fake_depth,
        lambda f, w, m: sent.append(f),
        depth_width=64,
        tracker_factory=lambda k: FakeTracker(k, answers),
    )


def test_the_gyroscope_turns_a_new_segment_s_anchor_by_how_far_the_phone_turned() -> None:
    """Lost, the user turns 90 degrees to the right; the new segment's camera must face that way in the session."""
    import math

    sent: list[QueuedFrame] = []
    est = chained([Track(np.eye(4), 0, True, False), Track(np.eye(4), 1, True, True)], sent)
    level = [0.0, 0.0, 0.0, 1.0]
    right = [0.0, math.sin(math.radians(-45)), 0.0, math.cos(math.radians(-45))]  # -90 deg about the screen's y
    image = texture(4, 160, 120)
    asyncio.run(est.process(frame(0, image, rotation=level)))
    asyncio.run(est.process(frame(1, image, rotation=right)))
    pose = np.asarray(sent[-1].header.pose).reshape(4, 4)
    assert pose[:3, 2] == pytest.approx([1.0, 0.0, 0.0], abs=1e-6)  # forward is the old right
    assert est.stats()["turns"]["gyroscope"] == 1


def test_without_a_gyroscope_gravity_levels_the_guessed_anchor() -> None:
    """The phone tilted 30 degrees down while lost: gravity in the new frame tilts the anchor to match."""
    import math

    sent: list[QueuedFrame] = []
    est = chained([Track(np.eye(4), 0, True, False), Track(np.eye(4), 1, True, True)], sent)
    image = texture(4, 160, 120)
    asyncio.run(est.process(frame(0, image, gravity=[0.0, -1.0, 0.0])))  # held level: up is -y in the camera
    est.ups["sess"].frozen = (0.0, -1.0, 0.0)
    a = math.radians(30)
    asyncio.run(est.process(frame(1, image, gravity=[0.0, -math.cos(a), -math.sin(a)])))
    pose = np.asarray(sent[-1].header.pose).reshape(4, 4)
    measured_up = pose[:3, :3] @ np.array([0.0, -math.cos(a), -math.sin(a)])
    assert measured_up == pytest.approx([0.0, -1.0, 0.0], abs=1e-6)
    assert est.stats()["turns"]["gravity"] == 1


def test_segments_are_anchored_to_each_other_only_through_a_merge() -> None:
    sent: list[QueuedFrame] = []
    really = moved(2.4)
    est = chained(
        [
            Track(np.eye(4), 0, True, False),
            Track(moved(2.0), 0, False, False),
            Track(np.eye(4), 1, True, True),
            Track(np.eye(4), 2, True, True),
            Track(really, 0, True, False, merged=(1, really)),
        ],
        sent,
    )
    image = texture(4, 160, 120)
    for i in range(4):
        asyncio.run(est.process(frame(i, image)))
    assert est.anchored("sess.s1", "sess.s1") and not est.anchored("sess", "sess.s1")
    assert not est.anchored("sess.s1", "sess.s2") and est.anchored("other", "sess.s2")  # not this session's: no say
    asyncio.run(est.process(frame(4, image)))
    assert est.anchored("sess", "sess.s1") and not est.anchored("sess", "sess.s2")


def test_a_merge_that_would_move_a_segment_across_the_house_is_not_applied_to_what_it_stored() -> None:
    corrections: list[Any] = []
    sent: list[QueuedFrame] = []
    far = moved(1e13)  # 2026-12-10: a diverged pose "corrected by 58132269690240 m"
    est = chained(
        [
            Track(np.eye(4), 0, True, False),
            Track(np.eye(4), 1, True, True),
            Track(far, 0, True, False, merged=(1, far)),
        ],
        sent,
    )
    est.on_correct = lambda *a: corrections.append(a)
    image = texture(4, 160, 120)
    for i in range(3):
        asyncio.run(est.process(frame(i, image)))
    assert corrections == []


def test_lost_tracking_is_timed_and_told_to_the_map() -> None:
    told: list[dict[str, Any]] = []
    sent: list[QueuedFrame] = []
    est = chained([Track(np.eye(4), 0, True, False), Track(None, 0, False, True), Track(None, 0, False, True)], sent)
    est.on_tracking = told.append
    image = texture(4, 160, 120)
    asyncio.run(est.process(frame(0, image)))
    assert est.lost_since is None
    asyncio.run(est.process(frame(1, image)))
    asyncio.run(est.process(frame(2, image)))
    assert est.lost_since is not None
    assert [t["lost"] for t in told] == [False, True]  # told on a change only


def test_a_tracking_drop_is_bridged_by_the_gyroscope_for_guidance_only() -> None:
    """docs/39: lost frames still get a pose (the last one, turned by the gyroscope) so the arrow never stops."""
    import math

    sent: list[QueuedFrame] = []
    est = chained([Track(moved(2.0), 0, True, False), Track(None, 0, False, True)], sent)
    level = [0.0, 0.0, 0.0, 1.0]
    right = [0.0, math.sin(math.radians(-45)), 0.0, math.cos(math.radians(-45))]
    image = texture(4, 160, 120)
    asyncio.run(est.process(frame(0, image, rotation=level)))
    bridged = asyncio.run(est.process(frame(1, image, rotation=right)))
    assert bridged is not None and bridged.header.pose_source == "gyro" and bridged.depth is None
    pose = np.asarray(bridged.header.pose).reshape(4, 4)
    assert pose[:3, 2] == pytest.approx([1.0, 0.0, 0.0], abs=1e-6)  # turned with the phone
    assert pose[:3, 3] == pytest.approx([2.0, 0.0, 0.0])  # position held
    assert est.stats()["bridged"] == 1


def test_no_bridge_without_a_gyroscope() -> None:
    sent: list[QueuedFrame] = []
    est = chained([Track(np.eye(4), 0, True, False), Track(None, 0, False, True)], sent)
    image = texture(4, 160, 120)
    asyncio.run(est.process(frame(0, image)))
    assert asyncio.run(est.process(frame(1, image))) is None
