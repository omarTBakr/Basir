"""The flip button (docs/43): the front camera streams instead of the back one, faces only; the back camera's space
stays valid across the flip (the tracker pauses, the pose turns with the gyroscope, the back camera resumes)."""

from __future__ import annotations

import asyncio
import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from basir.api.framebus import QueuedFrame
from basir.api.ingest import FRONT_FROM_BACK, _front_frame
from basir.api.protocol import FrameHeader
from basir.estimate.tracker import FeatureTracker, Track
from basir.people.faces import Face
from basir.people.service import FACE_WIDTH_M, position
from tests.test_estimate import FakeTracker, chained, frame, jpeg, moved, texture, wide_wall

LEVEL = [0.0, 0.0, 0.0, 1.0]
RIGHT = [0.0, math.sin(math.radians(-45)), 0.0, math.cos(math.radians(-45))]  # -90 deg about the screen's y


# --- the tracker -----------------------------------------------------------------------------------------------


def test_a_long_flip_is_a_pause_not_a_loss() -> None:
    """Ten seconds on the front camera, then a blurry first back frame: without `resume` that is 3 s without a pose,
    a new segment at once; with it the loss clock starts again and the next good frame continues segment 0."""
    k, view, depth = wide_wall()
    blank = np.zeros((k.height, k.width, 3), np.uint8)

    def walk(tracker: FeatureTracker) -> float:
        t = 0.0
        for dx in range(0, 201, 20):
            assert tracker.track(view(dx), depth, t).pose is not None
            t += 0.25
        return t + 10.0  # the front camera's turn

    plain = FeatureTracker(k)
    assert plain.track(blank, depth, walk(plain)).segment == 1

    paused = FeatureTracker(k)
    t = walk(paused)
    paused.resume(np.eye(3))
    first = paused.track(blank, depth, t)
    assert first.segment == 0 and first.pose is None
    back = paused.track(view(200), depth, t + 0.25)
    assert back.pose is not None and back.segment == 0 and not back.lost
    assert back.pose[0, 3] == pytest.approx(200 * 0.002, abs=0.03)  # the same space: x where it was
    assert paused.resumes == 1


def test_after_a_flip_the_jump_check_starts_from_the_gyroscope_s_turn() -> None:
    """A step judged from the turned pose: a frame that agrees with the gyroscope passes, a pose far from it does
    not (here the gyroscope says 90 degrees, the picture says no turn)."""
    k, view, depth = wide_wall()
    tracker = FeatureTracker(k, loop_closure=False)
    t = 0.0
    for dx in range(0, 101, 20):
        tracker.track(view(dx), depth, t)
        t += 0.25
    turn = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])  # 90 deg about y
    tracker.resume(turn)
    back = tracker.track(view(100), depth, t + 5.0)
    assert back.pose is None and "jump" in tracker.why_lost  # 90 deg from where the gyroscope put it
    tracker.resume(np.eye(3))
    again = tracker.track(view(100), depth, t + 5.5)
    assert again.pose is not None and again.segment == 0


# --- the estimator ---------------------------------------------------------------------------------------------


class ResumingTracker(FakeTracker):
    def __init__(self, k: Any, answers: list[Track]) -> None:
        super().__init__(k, answers)
        self.turns: list[Any] = []

    def resume(self, turn: Any = None) -> None:
        self.turns.append(turn)


def test_on_the_front_camera_the_pose_turns_with_the_gyroscope_and_the_back_camera_resumes_from_it() -> None:
    sent: list[QueuedFrame] = []
    est = chained([Track(moved(2.0), 0, True, False), Track(moved(2.0), 0, False, False)], sent)
    est.tracker_factory = lambda k: ResumingTracker(k, [Track(moved(2.0), 0, True, False)])
    image = texture(4, 160, 120)
    asyncio.run(est.process(frame(0, image, rotation=LEVEL)))
    assert est.pose_now(RIGHT) is not None  # also before a pause; ingest asks only while paused
    est.offer(frame(1, image, rotation=LEVEL))  # sent before the flip, not estimated yet
    est.pause()
    est.pause()  # twice: one pause
    assert est.paused and est.stats()["pauses"] == 1
    got = est.pose_now(RIGHT)
    assert got is not None
    pose, world, session, up = got
    assert pose[:3, 2] == pytest.approx([1.0, 0.0, 0.0], abs=1e-6)  # turned with the phone
    assert pose[:3, 3] == pytest.approx([2.0, 0.0, 0.0])  # position held
    assert (world, session, up) == ("sess", "sess", (0.0, -1.0, 0.0))
    assert est._latest is None  # a back frame from before the flip is dropped
    tracker = est.tracker
    tracker.answers.append(Track(moved(2.0), 0, False, False))
    asyncio.run(est.process(frame(2, image, rotation=RIGHT)))
    assert not est.paused and len(tracker.turns) == 1
    assert tracker.turns[0] @ np.array([0.0, 0.0, 1.0]) == pytest.approx([1.0, 0.0, 0.0], abs=1e-6)


def test_no_pose_on_the_front_camera_before_any_back_pose() -> None:
    est = chained([], [])
    est.pause()
    assert est.pose_now(LEVEL) is None


# --- ingest ----------------------------------------------------------------------------------------------------


def _state(estimator: Any = None, current: Any = None) -> Any:
    return SimpleNamespace(
        estimators={"p1": estimator} if estimator is not None else {},
        poses={},
        current_pose=lambda device: current,
    )


def _front(rotation: list[float] | None = LEVEL) -> QueuedFrame:
    header = FrameHeader(seq=1, timestamp=1.0, camera="front", rotation=rotation)
    return QueuedFrame("p1", header, jpeg(texture(5, 160, 120)), 0.0, None, 100.0)


def test_a_front_frame_faces_the_other_way_from_the_back_camera_s_pose() -> None:
    sent: list[QueuedFrame] = []
    est = chained([Track(moved(2.0), 0, True, False)], sent)
    asyncio.run(est.process(frame(0, texture(4, 160, 120), rotation=LEVEL)))
    est.pause()
    state = _state(est)
    done = _front_frame(state, "p1", _front(RIGHT))
    pose = np.asarray(done.header.pose).reshape(4, 4)
    assert pose[:3, 2] == pytest.approx([-1.0, 0.0, 0.0], abs=1e-6)  # the back camera faces +x: the selfie -x
    assert pose[:3, 3] == pytest.approx([2.0, 0.0, 0.0])
    assert done.header.world == "sess" and done.header.pose_source == "gyro" and done.header.camera == "front"
    assert done.header.intrinsics is not None and done.header.intrinsics["width"] == 160
    current = state.poses["p1"]  # directions asked meanwhile turn with the phone
    assert current.world == "sess" and current.pose[:3, 2] == pytest.approx([1.0, 0.0, 0.0], abs=1e-6)


def test_with_both_cameras_the_front_frame_takes_the_current_pose() -> None:
    back = SimpleNamespace(pose=moved(1.0), world="w", session="w", up=(0.0, 1.0, 0.0))
    done = _front_frame(_state(current=back), "p1", _front())
    assert np.asarray(done.header.pose).reshape(4, 4) == pytest.approx(moved(1.0) @ FRONT_FROM_BACK)
    assert done.header.world == "w" and done.header.up == [0.0, 1.0, 0.0]


def test_without_any_pose_the_front_frame_goes_on_unchanged() -> None:
    plain = _front()
    assert _front_frame(_state(), "p1", plain) is plain


def test_the_flip_pauses_the_estimator(client: Any) -> None:
    app = client.app
    paused: list[bool] = []
    app.state.ingest.estimators["p9"] = SimpleNamespace(pause=lambda: paused.append(True), paused=True)
    try:
        with client.websocket_connect("/ws/stream/p9") as ws:
            ws.send_text(json.dumps({"type": "camera", "facing": "front"}))
            assert json.loads(ws.receive_text()) == {"type": "camera", "facing": "front"}
            ws.send_text(json.dumps({"type": "camera", "facing": "back"}))
            assert json.loads(ws.receive_text()) == {"type": "camera", "facing": "back"}
        assert paused == [True]
    finally:
        app.state.ingest.estimators.pop("p9", None)


# --- people ----------------------------------------------------------------------------------------------------


def test_a_face_on_the_front_camera_is_placed_by_its_size() -> None:
    """No depth on the selfie camera: a 160 px wide face with fx 500 is 0.5 m away, behind the phone."""
    header = FrameHeader(
        seq=1,
        timestamp=1.0,
        camera="front",
        pose=[float(v) for v in (moved(2.0) @ FRONT_FROM_BACK).flatten()],
        intrinsics={"fx": 500.0, "fy": 500.0, "cx": 320.0, "cy": 240.0, "width": 640, "height": 480},
    )
    face = Face((240.0, 160.0, 400.0, 320.0), 0.9, (), np.zeros(512, np.float32))
    xyz = position(SimpleNamespace(header=header, depth=None), face)
    assert xyz == pytest.approx([2.0, 0.0, -500 * FACE_WIDTH_M / 160])  # the back camera looks along +z
    tiny = Face((300.0, 200.0, 305.0, 205.0), 0.9, (), np.zeros(512, np.float32))
    assert position(SimpleNamespace(header=header, depth=None), tiny) is None
    no_pose = FrameHeader(seq=1, timestamp=1.0, camera="front")
    assert position(SimpleNamespace(header=no_pose, depth=None), face) is None


# --- the phone page's flip (2026-12-14: black, paused picture after the flip) ------------------------------------


def test_the_screen_s_video_gets_its_stream_once_and_plays_by_itself() -> None:
    root = Path(__file__).parents[1] / "basir" / "api" / "phone"
    script, page = (root / "phone.js").read_text(), (root / "index.html").read_text()
    # setting srcObject again reloads the element, which then stays paused and black: only showStream sets it, guarded
    screen = [line for line in script.splitlines() if ".srcObject =" in line and "front.video" not in line]
    assert screen == ["    if (video.srcObject !== s) video.srcObject = s;"]
    assert '<video id="video" autoplay playsinline muted' in page
    flip = script[script.index("async function flip()") : script.index('$("overlay-flip").addEventListener')]
    assert "openFacing(" in flip and "showStream(" in flip and "finally" in flip
    assert "NotReadableError" in script and "CAMERA_TRIES" in script  # the other camera is retried, not given up


def test_a_one_camera_phone_never_switches_by_itself() -> None:
    """2026-12-14: the automatic front look every 8 s made the realme's picture switch back and forth."""
    script = (Path(__file__).parents[1] / "basir" / "api" / "phone" / "phone.js").read_text()
    assert "FRONT_EVERY_MS" not in script and "alternate" not in script
    assert not [line for line in script.splitlines() if "setInterval" in line and "peek(" in line]
    strings = (Path(__file__).parents[1] / "basir" / "api" / "phone" / "strings.js").read_text()
    assert 'front.mode = "flip"' in script and '"front-flip":' in strings
    peek = script[script.index("async function peek(") : script.index("async function enrolOwner(")]
    assert peek.count("look: true") == 2  # the laptop does not greet on a look
    enrol = script[script.index("async function enrolOwner(") : script.index("function onOwner(")]
    assert 'front.mode === "flip") await peek(ENROL_MS, true)' in enrol  # only when the user asks


def test_a_look_is_not_logged_or_greeted_as_a_flip(client: Any) -> None:
    app = client.app
    flips: list[tuple[str, str, bool]] = []
    people = app.state.ingest.people
    app.state.ingest.people = SimpleNamespace(
        flipped=lambda device, facing, look=False: flips.append((device, facing, look)), offer=lambda *a, **k: False
    )
    try:
        with client.websocket_connect("/ws/stream/p8") as ws:
            ws.send_text(json.dumps({"type": "camera", "facing": "front", "look": True}))
            assert json.loads(ws.receive_text()) == {"type": "camera", "facing": "front"}
            ws.send_text(json.dumps({"type": "camera", "facing": "back"}))
            ws.receive_text()
        assert flips == [("p8", "front", True), ("p8", "back", False)]
    finally:
        app.state.ingest.people = people
