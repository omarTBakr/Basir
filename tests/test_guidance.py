"""Phase 4 guidance: projection, re-acquire decisions, tracking, the session state machine and the manager.

Synthetic scene: a 640x480 camera (f = 500 px) at the origin looking down +z (OpenCV axes, up = -y), a flat wall
of depth 2 m, the object at (0, 0, 2) in the middle of the image.
"""

from __future__ import annotations

import asyncio
from typing import Any

import cv2
import numpy as np
import pytest

from basir.api.framebus import QueuedFrame
from basir.api.protocol import FrameHeader
from basir.ask.tools import FindResult, Sighting
from basir.guidance.ask import AskGuide
from basir.guidance.manager import GuidanceManager, GuidanceOptions, live_frame
from basir.guidance.projection import depth_at, scale_intrinsics, view_of
from basir.guidance.reacquire import LiveFrame, Reacquirer, Target, Tracker, mask_polygon
from basir.guidance.session import ARROW_HOLD_S, SEARCH_S, GuidanceSession, bucket, choose_arrow, line, targets_from
from basir.spatial.directions import CurrentPose

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


W, H = 640, 480
K = np.array([[500.0, 0, 320], [0, 500.0, 240], [0, 0, 1]])
UP = (0.0, -1.0, 0.0)
OBJECT = np.array([0.0, 0.0, 2.0])
CENTRE_BOX = [280.0, 200.0, 360.0, 280.0]  # around pixel (320, 240)


def pose(yaw_deg: float = 0.0, at: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> np.ndarray:
    """Camera turned `yaw_deg` to the right (about the up axis)."""
    a = np.radians(yaw_deg)
    T = np.eye(4)
    T[:3, :3] = [[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]]
    T[:3, 3] = at
    return T


def frame(T: np.ndarray | None = None, depth: float | None = 2.0, seq: int = 0, world: str = "w") -> LiveFrame:
    d = None if depth is None else np.full((H, W), depth, np.float32)
    return LiveFrame("phone-a", seq, 0.0, b"jpeg", pose() if T is None else T, K, W, H, d, UP, world)


def target(xyz: np.ndarray = OBJECT, world: str = "w", seen: str = "") -> Target:
    return Target("mug", xyz, world, "kf", seen)


def png_of(box: list[float]) -> bytes:
    mask = np.zeros((H, W), np.uint8)
    x0, y0, x1, y1 = (round(v) for v in box)
    mask[y0:y1, x0:x1] = 255
    return cv2.imencode(".png", mask)[1].tobytes()


class FakePerception:
    """Detections are given per call; a mask is the box itself."""

    def __init__(self, boxes: list[list[dict[str, Any]]] | None = None, mask: bool = True) -> None:
        self.boxes = boxes or []
        self.mask = mask
        self.detect_calls = self.segment_calls = 0
        self.segmented: list[list[float]] = []

    async def detect(self, jpegs: list[bytes], phrase: str) -> list[list[dict[str, Any]]]:
        self.detect_calls += 1
        found = self.boxes.pop(0) if self.boxes else []
        return [found for _ in jpegs]

    async def segment(self, jpeg: bytes, box: list[float]) -> bytes:
        self.segment_calls += 1
        self.segmented.append(box)
        return png_of(box) if self.mask else png_of([0, 0, 0, 0])


def det(box: list[float], score: float = 0.6) -> dict[str, Any]:
    return {"box": box, "score": score, "label": "mug"}


# --- projection -------------------------------------------------------------------------------


def test_a_point_ahead_projects_to_the_centre_and_is_visible() -> None:
    view = view_of(OBJECT, pose(), K, W, H, np.full((H, W), 2.0))
    assert (view.u, view.v, view.z) == pytest.approx((320, 240, 2.0))
    assert view.in_view and view.occluded is False and view.visible


def test_behind_the_camera_and_off_the_edge_are_out_of_view() -> None:
    assert not view_of([0, 0, -2], pose(), K, W, H).in_view
    assert not view_of([1.25, 0, 2], pose(), K, W, H).in_view  # u = 632: inside the image, inside the 5 % margin
    assert view_of([1.0, 0, 2], pose(), K, W, H).in_view  # u = 570


def test_something_nearer_in_front_means_occluded_and_no_depth_means_unknown() -> None:
    assert view_of(OBJECT, pose(), K, W, H, np.full((H, W), 1.0)).occluded is True
    assert view_of(OBJECT, pose(), K, W, H, np.full((H, W), 1.9)).occluded is False  # within 0.3 m
    assert view_of(OBJECT, pose(), K, W, H, np.zeros((H, W))).occluded is None  # no readings
    assert view_of(OBJECT, pose(), K, W, H).occluded is None


def test_depth_is_read_at_its_own_resolution() -> None:
    depth = np.zeros((240, 320), np.float32)
    depth[120, 160] = 3.0
    assert depth_at(depth, 320, 240, (W, H), window=0) == 3.0
    assert scale_intrinsics(K, (W, H), (320, 240))[0, 0] == 250


# --- re-acquire ---------------------------------------------------------------------------------


async def test_the_object_at_its_spot_is_found_with_a_mask_and_a_3d_point() -> None:
    perception = FakePerception([[det([20, 20, 80, 80], 0.9), det(CENTRE_BOX)]])
    check = await Reacquirer(perception).check(frame(), target())
    assert check.kind == "found"
    assert check.box == CENTRE_BOX  # the box nearest the projected point, though it scored lower
    assert check.position is not None and np.linalg.norm(check.position - OBJECT) < 0.1
    assert check.mask is not None and check.mask[240, 320]


async def test_the_same_kind_of_object_elsewhere_is_not_found() -> None:
    far = [20.0, 20.0, 100.0, 100.0]  # ~1 m left of and above the remembered spot
    check = await Reacquirer(FakePerception([[det(far)]])).check(frame(), target())
    assert check.kind == "missing"
    assert check.extra["nearest_m"] > 0.5


async def test_nothing_detected_at_a_visible_spot_is_missing() -> None:
    perception = FakePerception([[]])
    check = await Reacquirer(perception).check(frame(), target())
    assert check.kind == "missing" and perception.segment_calls == 0


async def test_out_of_view_occluded_or_no_depth_cannot_decide() -> None:
    perception = FakePerception()
    reacquirer = Reacquirer(perception)
    assert (await reacquirer.check(frame(pose(180)), target())).kind == "unknown"
    assert (await reacquirer.check(frame(depth=1.0), target())).kind == "unknown"
    assert perception.detect_calls == 0  # nothing to look at: no model call
    assert (await reacquirer.check(frame(depth=None), target())).kind == "unknown"  # looked, but cannot place it


async def test_weak_detections_are_ignored() -> None:
    check = await Reacquirer(FakePerception([[det(CENTRE_BOX, 0.2)]])).check(frame(), target())
    assert check.kind == "missing"


# --- tracking -----------------------------------------------------------------------------------


async def test_the_tracker_moves_the_box_with_the_camera() -> None:
    perception = FakePerception()
    found = await Reacquirer(FakePerception([[det(CENTRE_BOX)]])).check(frame(), target())
    tracker = Tracker(perception)
    tracker.start(found)
    turned = pose(10)  # turning right moves the object left in the image
    check = await tracker.step(frame(turned), target())
    assert check.kind == "tracked"
    moved = perception.segmented[-1]
    expected_u = view_of(OBJECT, turned, K, W, H).u
    assert (moved[0] + moved[2]) / 2 == pytest.approx(expected_u, abs=1.0)
    assert expected_u < 320


async def test_the_tracker_reports_lost_when_out_of_view_or_no_mask() -> None:
    found = await Reacquirer(FakePerception([[det(CENTRE_BOX)]])).check(frame(), target())
    tracker = Tracker(FakePerception(mask=False))
    tracker.start(found)
    assert (await tracker.step(frame(), target())).kind == "lost"
    assert (await tracker.step(frame(pose(180)), target())).kind == "lost"


def test_mask_polygon_is_small_and_outlines_the_mask() -> None:
    mask = np.zeros((H, W), bool)
    cv2.circle(mask.view(np.uint8), (320, 240), 60, 1, -1)
    polygon = mask_polygon(mask, max_points=16)
    assert 4 <= len(polygon) <= 16
    xs = [p[0] for p in polygon]
    assert min(xs) == pytest.approx(260, abs=3) and max(xs) == pytest.approx(380, abs=3)
    assert mask_polygon(np.zeros((H, W), bool)) == []


# --- the session ----------------------------------------------------------------------------------


def session(perception: FakePerception, targets: list[Target] | None = None, **kw: Any) -> GuidanceSession:
    options = {"check_every_s": 0.5, "speak_every_s": 4.0, "track_s": 10.0, "timeout_s": 120.0, "now": 0.0}
    options |= {"confirm_checks": 1} | kw  # confirmation has its own test
    return GuidanceSession("mug", targets or [target()], Reacquirer(perception), Tracker(perception), **options)


def kinds(events: list[dict[str, Any]]) -> list[str]:
    return [e["type"] for e in events]


async def test_guiding_then_found_then_tracking_then_done() -> None:
    perception = FakePerception([[], [det(CENTRE_BOX)]])
    s = session(perception)
    first = await s.step(frame(pose(90)), 0.0)  # object on the left: guide + spoken hint, out of view: no check
    assert kinds(first) == ["guide", "guide_say"]
    assert first[0]["state"] == "guiding" and first[0]["bearing_deg"] == pytest.approx(-90, abs=1)
    assert first[1]["say"] == "Turn left, about 2.0 metres."
    assert perception.detect_calls == 0
    await s.step(frame(), 0.6)  # in view, nothing detected yet: missing 1
    found = await s.step(frame(), 1.2)
    assert "guide_found" in kinds(found)
    event = next(e for e in found if e["type"] == "guide_found")
    assert event["say"] == "Found it." and event["size"] == [W, H] and event["polygon"]
    assert s.state == "tracking"
    tracked = await s.step(frame(), 1.8)
    assert "guide_track" in kinds(tracked)
    assert perception.detect_calls == 3  # tracking looks again (here it misses, so the moved box carried it)
    end = await s.step(frame(), 11.3)
    assert kinds(end)[-1] == "guide_done" and end[-1]["why"] == "found" and s.done
    assert s.stats.found_at == 1.2


async def test_out_of_view_three_times_goes_back_to_guiding() -> None:
    perception = FakePerception([[det(CENTRE_BOX)]])
    s = session(perception)
    await s.step(frame(), 0.0)
    assert s.state == "tracking"
    perception.mask = False
    events: list[dict[str, Any]] = []
    for i in range(1, 4):
        events += await s.step(frame(), i * 0.6)
    assert "guide_out_of_view" in kinds(events) and s.state == "guiding"


async def test_missing_three_times_moves_to_the_next_place_then_gives_up() -> None:
    other = target(np.array([0.5, 0.0, 2.0]), seen="10 minutes ago")
    s = session(FakePerception(), [target(), other])
    events: list[dict[str, Any]] = []
    for i in range(3):
        events += await s.step(frame(), i * 2.0)  # three misses over 4 s (MISSING_S)
    assert kinds(events).count("guide_moved") == 1 and "guide_next" in kinds(events)
    nxt = next(e for e in events if e["type"] == "guide_next")
    assert nxt["say"] == "I also saw it 10 minutes ago. Let's try there."
    assert s.target is other and not s.done
    for i in range(3, 6):
        events += await s.step(frame(), i * 2.0)
    # The last place is missing too: look around (whole-frame scans) before giving up (docs/38).
    assert events[-1]["type"] == "guide_moved" and "look around" in events[-1]["say"] and not s.done
    assert s.stats.moved == 2
    looking = await s.step(frame(), 11.0)
    shown = [e for e in looking if e["type"] == "guide"]
    assert shown and shown[0]["arrow"] in ("forward", "left", "right", "back") and "heading" in shown[0]  # never hidden
    events += await s.step(frame(), 10.0 + SEARCH_S + 1)
    assert kinds(events)[-1] == "guide_done" and events[-1]["why"] == "gone"


async def test_looking_around_finds_it_and_the_arrows_come_back() -> None:
    s = session(FakePerception([[]] * 3 + [[det(CENTRE_BOX, 0.7)]] * 10))
    events: list[dict[str, Any]] = []
    for i in range(3):
        events += await s.step(frame(), i * 2.0)  # missing x 3 over 4 s: the only place, so look around
    assert not s.done
    for i in range(3, 8):
        events += await s.step(frame(), 4.0 + (i - 2) * 0.6)
    assert "guide_seen" in kinds(events) and not s.done


async def test_three_quick_misses_are_not_enough_to_say_it_moved() -> None:
    # The 2026-12-10 replay: a lamp in plain view was declared moved after three misses in 1.5 s.
    s = session(FakePerception())
    for i in range(5):
        await s.step(frame(), i * 0.6)
    assert s.stats.moved == 0 and not s.done


async def test_the_object_elsewhere_in_the_frame_is_a_sighting_not_a_move() -> None:
    # The detector finds the mug, but 1 m from where the pose put it: the pose is off, the mug did not move.
    far = [440.0, 200.0, 520.0, 280.0]
    s = session(FakePerception([[det(far, 0.7)]] * 10))
    events: list[dict[str, Any]] = []
    for i in range(10):
        events += await s.step(frame(), i * 2.0)
    assert s.stats.moved == 0 and "guide_moved" not in kinds(events)
    assert "guide_check" in kinds(events)


async def test_frames_out_of_view_never_count_as_missing() -> None:
    s = session(FakePerception())
    for i in range(10):
        await s.step(frame(pose(180)), i * 0.6)
    assert s.state == "guiding" and s.stats.moved == 0


async def test_another_world_is_ignored_and_the_timeout_stops_guidance() -> None:
    s = session(FakePerception(), timeout_s=5.0)
    assert await s.step(frame(world="other"), 0.0) == []
    end = await s.step(frame(pose(180)), 6.0)
    assert kinds(end) == ["guide_done"] and end[0]["why"] == "timeout" and "say" in end[0]


async def test_guide_events_are_throttled_and_hints_rate_limited() -> None:
    s = session(FakePerception(), check_every_s=100.0)
    events = await s.step(frame(pose(90)), 0.0)
    assert kinds(events) == ["guide", "guide_say"]
    again = await s.step(frame(pose(92)), 0.5)  # the exact heading goes out every GUIDE_MIN_S, but no new hint
    assert kinds(again) == ["guide"] and again[0]["heading"]["relative_deg"] != events[0]["heading"]["relative_deg"]
    assert await s.step(frame(pose(93)), 0.55) == []  # within GUIDE_MIN_S, same arrow: nothing new
    turned = await s.step(frame(pose(150)), 0.8)
    assert kinds(turned) == ["guide"]  # the bucket is still "left": no new hint
    behind = await s.step(frame(pose(-180)), 1.1)
    assert kinds(behind) == ["guide"]  # "behind", but a hint was spoken 1 s ago
    later = await s.step(frame(pose(-178)), 5.0)
    assert "guide_say" in kinds(later)


def test_the_lit_arrow_follows_the_bearing() -> None:
    assert [choose_arrow(b) for b in (0, 25, -29, 40, -90, 134, 150, -170)] == [
        "forward",
        "forward",
        "forward",
        "right",
        "left",
        "right",
        "back",
        "back",
    ]


def test_a_lit_arrow_stays_lit_near_its_edge() -> None:
    assert choose_arrow(35, "forward") == "forward"  # 5 degrees past the edge: no flicker
    assert choose_arrow(45, "forward") == "right"
    assert choose_arrow(25, "right") == "right"
    assert choose_arrow(15, "right") == "forward"
    assert choose_arrow(140, "right") == "right" and choose_arrow(150, "right") == "back"
    assert choose_arrow(130, "back") == "back" and choose_arrow(120, "back") == "right"


async def test_every_guide_event_names_its_arrow_and_a_new_arrow_holds_before_it_shows() -> None:
    s = session(FakePerception([]))
    first = await s.step(frame(pose(90)), 0.0)  # the object is 90 degrees to the left
    assert first[0]["arrow"] == "left"
    same = await s.step(frame(pose(85)), 0.3)  # 5 degrees: the same coarse arrow, a new exact heading
    assert (
        same[0]["arrow"] == "left" and abs(same[0]["heading"]["relative_deg"] - first[0]["heading"]["relative_deg"]) > 4
    )
    turned = await s.step(frame(pose(0)), 0.6)  # facing it now: forward at once (stopping late overshoots)
    assert turned[0]["arrow"] == "forward"
    away = await s.step(frame(pose(-90)), 0.9)  # now it is to the right: one frame is not enough (docs/38)
    assert away[0]["arrow"] == "forward" and away[0]["heading"]["relative_deg"] > 80  # the exact angle is never held
    held = await s.step(frame(pose(-90)), 0.91 + ARROW_HOLD_S)
    assert held[0]["type"] == "guide" and held[0]["arrow"] == "right"


async def test_a_one_frame_wobble_never_swaps_sides_or_leaves_forward() -> None:
    for start, swings, kept in ((90, [90, -90, 90, -90, 90], "left"), (0, [0, 90, 0, -90, 0], "forward")):
        s = session(FakePerception([]))
        await s.step(frame(pose(start)), 0.0)
        shown = []
        for i, yaw in enumerate(swings):  # tracking noise: one-frame swings
            shown += [e["arrow"] for e in await s.step(frame(pose(yaw)), 0.3 * (i + 1)) if e["type"] == "guide"]
        assert set(shown) <= {kept}


def test_lines_follow_the_language() -> None:
    assert line("found", "ar") == "وجدته."
    assert line("right", "ar", d="2.0").startswith("استدر إلى يمينك")
    assert line("found", "fr") == "Found it."
    assert bucket(0, 0.3) == "near" and bucket(5, 2) == "ahead" and bucket(-60, 2) == "left"
    assert bucket(170, 2) == "behind"


def test_targets_are_the_sightings_placed_in_the_device_world() -> None:
    sightings = [
        Sighting(1, "a", "k1", 0.9, position=[0, 0, 2], world="w"),
        Sighting(1, "a", "k2", 0.8),
        Sighting(1, "a", "k3", 0.7, position=[1, 0, 2], world="elsewhere"),
        Sighting(1, "a", "k4", 0.6, position=[2, 0, 2], world="w", seen="an hour ago"),
    ]
    got = targets_from(sightings, "mug", "w")
    assert [t.keyframe_id for t in got] == ["k1", "k4"] and got[1].seen == "an hour ago"


# --- the manager ----------------------------------------------------------------------------------


def queued(seq: int, yaw: float = 0.0) -> QueuedFrame:
    depth = np.full((H, W), 2000, "<u2").tobytes()
    header = FrameHeader(
        seq=seq,
        timestamp=float(seq),
        pose=pose(yaw).reshape(-1).tolist(),
        intrinsics={"fx": 500.0, "fy": 500.0, "cx": 320.0, "cy": 240.0, "width": W, "height": H},
        depth={"width": W, "height": H, "scale": 0.001},
        up=list(UP),
    )
    return QueuedFrame("phone-a", header, b"jpeg", 0.0, depth)


def test_live_frame_decodes_pose_intrinsics_and_depth() -> None:
    live = live_frame(queued(3), "w")
    assert live is not None and live.seq == 3 and live.world == "w"
    assert live.depth is not None and live.depth[0, 0] == pytest.approx(2.0)
    assert live.K[0, 2] == 320 and live.up == UP
    bare = QueuedFrame("phone-a", FrameHeader(seq=1, timestamp=0.0), b"jpeg", 0.0)
    assert live_frame(bare, "w") is None


async def test_the_manager_guides_on_submitted_frames_and_finds() -> None:
    perception = FakePerception([[det(CENTRE_BOX)], [det(CENTRE_BOX)]])  # two checks confirm it
    manager = GuidanceManager(perception, GuidanceOptions(check_hz=100))
    sent: list[dict[str, Any]] = []
    said: list[str] = []

    async def sink(event: dict[str, Any]) -> None:
        sent.append(event)

    manager.start("phone-a", "mug", [target()], sink, lambda text, lang: said.append(text))
    manager.submit(queued(1), "w")
    await asyncio.sleep(0.05)
    manager.submit(queued(2), "w")
    for _ in range(100):
        await asyncio.sleep(0.01)
        if any(e["type"] == "guide_found" for e in sent):
            break
    assert "guide" in kinds(sent) and "guide_found" in kinds(sent)
    assert "Found it." in said
    view = manager.view("phone-a")
    assert view is not None and "guide" in view and "mask" in view
    manager.submit(queued(3, yaw=0.0), "other-device-world")  # never blocks, whatever arrives
    manager.stop("phone-a", "new question")
    await asyncio.sleep(0.01)
    assert sent[-1] == {"type": "guide_done", "phrase": "mug", "why": "new question"}
    assert manager.view("phone-a") is None


async def test_submit_without_guidance_is_a_no_op_and_newest_frame_wins() -> None:
    manager = GuidanceManager(FakePerception())
    manager.submit(queued(1), "w")  # nobody guided: nothing happens
    assert manager.active == {}

    async def sink(event: dict[str, Any]) -> None:
        pass

    manager.start("phone-a", "mug", [target()], sink)
    for seq in range(5):
        manager.submit(queued(seq), "w")
    assert manager.active["phone-a"].frame is not None and manager.active["phone-a"].frame[0].header.seq == 4
    await manager.close()
    assert manager.active == {}


async def test_guided_phones_share_the_check_budget() -> None:
    manager = GuidanceManager(FakePerception(), GuidanceOptions(check_hz=2, total_check_hz=4))

    async def sink(event: dict[str, Any]) -> None:
        pass

    for name in ("a", "b"):
        manager.start(name, "mug", [target()], sink)
    assert {a.session.check_every_s for a in manager.active.values()} == {0.5}  # within the budget: full rate
    for name in ("c", "d"):
        manager.start(name, "mug", [target()], sink)
    assert {a.session.check_every_s for a in manager.active.values()} == {1.0}  # four share 4 Hz
    manager.stop("d", "done")
    manager.stop("c", "done")
    assert {a.session.check_every_s for a in manager.active.values()} == {0.5}
    await manager.close()


class FakeAskSession:
    def __init__(self, device: str | None = None) -> None:
        self.device = device
        self.turn_lang = "ar"
        self.events: list[dict[str, Any]] = []
        self.lines: list[str] = []

    async def send(self, event: dict[str, Any]) -> None:
        self.events.append(event)

    def say(self, text: str, lang: str | None = None) -> None:
        self.lines.append(text)


class Poses:
    def __init__(self, current: CurrentPose | None) -> None:
        self.current = current

    def current_pose(self, device: str | None = None) -> CurrentPose | None:
        return self.current


async def test_a_found_answer_starts_guidance_on_the_asking_phone_in_its_world() -> None:
    manager = GuidanceManager(FakePerception())
    current = CurrentPose("phone-a", "s1", pose(), 0.0, UP, "w")
    guide = AskGuide(manager, Poses(current))
    asker = FakeAskSession()  # the Console Ask tab: the phone that moved last
    result = FindResult(
        "كوب", "found", "", [Sighting(1, "phone-a", "k1", 0.9, position=[0, 0, 2], world="w")], phrase_en="mug"
    )
    guide.found(result, asker)
    assert "phone-a" in manager.active
    assert manager.active["phone-a"].session.target.phrase == "mug"  # the detector looks for the English phrase
    assert manager.active["phone-a"].session.lang == "ar"
    guide.stop(asker, "new question")
    assert manager.active == {}
    guide.found(FindResult("x", "found", "", [Sighting(1, "a", "k", 0.9, position=[0, 0, 2], world="b")]), asker)
    assert manager.active == {}  # seen in another world: no guidance
    AskGuide(manager, Poses(None)).found(result, asker)
    assert manager.active == {}  # no posed phone
    scanning = Poses(current)
    scanning.scanning = lambda device: True  # type: ignore[attr-defined]
    AskGuide(manager, scanning).found(result, asker)
    assert manager.active == {}  # docs/57: no guidance while the room is scanned
    await manager.close()


async def test_found_re_anchors_the_target_on_the_live_point() -> None:
    off = target(np.array([0.2, 0.0, 2.0]))  # the memory's estimate, 20 cm off
    s = session(FakePerception([[det(CENTRE_BOX)]]), [off])
    await s.step(frame(), 0.0)
    assert s.state == "tracking"
    assert np.linalg.norm(s.target.xyz - OBJECT) < 0.1  # now guided to where it was really seen


async def test_found_needs_two_agreeing_checks() -> None:
    perception = FakePerception([[det(CENTRE_BOX)], [], [det(CENTRE_BOX)], [det(CENTRE_BOX)]])
    s = session(perception, confirm_checks=2)
    assert "guide_found" not in kinds(await s.step(frame(), 0.0))  # one sighting: not yet
    await s.step(frame(), 0.6)  # missing in between: start over
    assert "guide_found" not in kinds(await s.step(frame(), 1.2))
    assert "guide_found" in kinds(await s.step(frame(), 1.8))  # two in a row, in the same place
    assert s.state == "tracking"


def test_depth_outside_the_image_is_no_reading() -> None:
    assert depth_at(np.full((H, W), 2.0), -20, 240, (W, H)) is None
    assert view_of([-1.4, 0, 2], pose(), K, W, H, np.full((H, W), 2.0), margin=-0.25).occluded is None


async def test_tracking_keeps_looking_just_past_the_edge() -> None:
    perception = FakePerception([[], [det([0.0, 200.0, 60.0, 280.0])]])
    found = await Reacquirer(FakePerception([[det(CENTRE_BOX)]])).check(frame(), target())
    tracker = Tracker(perception)
    tracker.start(found)
    turned = pose(42)  # the anchor projects ~130 px left of the image; the object's right part still shows
    assert not view_of(OBJECT, turned, K, W, H).in_view
    check = await tracker.step(frame(turned), target())
    assert check.kind != "lost" or perception.detect_calls == 1  # it looked instead of giving up
    assert perception.detect_calls == 1


@pytest.mark.anyio
async def test_a_floor_path_replaces_straight_directions_and_replans() -> None:
    far = np.array([0.0, 0.0, 4.0])  # 4 m ahead, behind a wall: the path goes right, then forward, then left
    path = [np.array([0.0, 1.4, 0.0]), np.array([1.0, 1.4, 1.0]), np.array([1.0, 1.4, 3.0]), np.array([0.0, 1.4, 4.0])]
    calls: list[float] = []

    def route(T: np.ndarray, tgt: Target, up: tuple[float, float, float]) -> list[np.ndarray]:
        calls.append(float(T[0, 3]))
        return path

    s = session(FakePerception([]), [target(far)], route=route)
    first = await s.step(frame(pose(0), depth=None), 0.0)
    guide_event = next(e for e in first if e["type"] == "guide")
    assert guide_event["step"]["turn"] == "right" and len(guide_event["path"]) == 4
    assert guide_event["text"].startswith("turn right") and guide_event["camera"] == [0.0, 0.0, 0.0]
    said = next(e for e in first if e["type"] == "guide_say")
    assert said["say"] == "Turn right."
    await s.step(frame(pose(0), depth=None), 1.0)
    assert len(calls) == 1  # re-planned at most every 2 s
    s.replan()
    await s.step(frame(pose(0), depth=None), 1.1)
    assert len(calls) == 2
    s.route = lambda T, tgt, up: None  # no map: plain directions again
    s.replan()
    plain = await s.step(frame(pose(0), depth=None), 1.2)
    assert "step" not in next(e for e in plain if e["type"] == "guide")


async def test_the_voice_says_what_the_lit_arrow_shows() -> None:
    # The 2026-12-10 replay: the held arrow still showed forward while the voice said "Turn left".
    s = session(FakePerception([]))
    s.speak_every_s = 0.0
    await s.step(frame(pose(0)), 0.0)  # straight ahead: forward
    events = await s.step(frame(pose(40)), 0.3)  # 40 degrees left, the arrow is held on forward for now
    said = [e["say"] for e in events if e.get("say")]
    assert s.arrow == "forward" and not any("left" in x for x in said)
