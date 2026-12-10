"""Fixes from the 2026-12-10 realme walk: tracking drops, sensors across a gap, rough or no directions (docs/32)."""

from __future__ import annotations

import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import pytest

from basir.api.protocol import FrameHeader, ProtocolError, decode_frame, encode_frame
from basir.ask.tools import names_no_object, run_tool
from basir.estimate.imu import camera_turn, level, quaternion_matrix
from basir.memory.locator import ROUGH, MemoryLocator
from basir.spatial.consistency import Seen, disagreements, summary
from tests.test_remembered import SightingStore, here, seen

JPEG = b"\xff\xd8\xff\xe0fake"


def test_a_frame_may_carry_the_gyroscope_s_rotation_normalised() -> None:
    message = encode_frame(FrameHeader(seq=1, timestamp=1.0, rotation=[0.0, 0.0, 0.0, 2.0]), JPEG)
    header, _, _ = decode_frame(message)
    assert header.rotation == [0.0, 0.0, 0.0, 1.0]
    for bad in ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]):
        with pytest.raises(ProtocolError):
            decode_frame(encode_frame(FrameHeader(seq=1, timestamp=1.0, rotation=bad), JPEG))


def test_a_quaternion_turn_is_seen_from_the_camera() -> None:
    a = math.radians(-90)
    q = [0.0, math.sin(a / 2), 0.0, math.cos(a / 2)]  # the screen turned about its own y (up) axis
    assert np.allclose(quaternion_matrix([0, 0, 0, 1]), np.eye(3))
    turn = camera_turn([0, 0, 0, 1], q)
    assert np.allclose(turn @ [0, 0, 1], [1, 0, 0])  # the camera now looks where its right was
    assert np.allclose(camera_turn(q, q), np.eye(3))  # no turn: the reference frame never matters


def test_levelling_points_measured_gravity_along_the_world_s_up() -> None:
    tilt = math.radians(25)
    gravity = [0.0, -math.cos(tilt), math.sin(tilt)]
    R = level(np.eye(3), gravity, [0.0, -1.0, 0.0])
    assert np.allclose(R @ gravity, [0.0, -1.0, 0.0])
    assert np.allclose(level(np.eye(3), [0.0, -1.0, 0.0], [0.0, -1.0, 0.0]), np.eye(3))


class Anchoring:
    """A pose source like IngestState: the phone's pose, its tracking state and which segments are anchored."""

    def __init__(self, pose: Any, exact: set[tuple[str, str]], lost: bool = False) -> None:
        self.pose, self.exact, self.lost = pose, exact, lost

    def current_pose(self, device: str | None = None) -> Any:
        return None if self.lost else self.pose

    def anchored(self, device: str, a: str, b: str) -> bool:
        return a == b or (a, b) in self.exact or (b, a) in self.exact

    def tracking_lost(self, device: str) -> bool:
        return self.lost


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.mark.anyio
async def test_a_direction_across_a_guessed_drop_is_given_but_said_to_be_rough(tmp_path: Path) -> None:
    from tests.test_memory import FakePerception

    store = SightingStore(
        tmp_path,
        [seen("keys", (0.0, 0.0, 2.0), "phone_p_1", 30, 1), seen("lamp", (2.0, 0.0, 0.0), "phone_p_1", 30, 2)],
    )
    store.seen = [r.__class__(**{**r.__dict__, "session": "phone_p_1.s2"}) for r in store.seen[:1]] + store.seen[1:]
    poses = Anchoring(here(), exact=set())
    locator = MemoryLocator(store, FakePerception({}), poses=poses, nouns=["keys", "lamp"], remember_s=3600)
    keys = await locator.find("keys", phrase_en="keys", from_device="phone")
    top = keys.sightings[0]
    assert top.direction is not None and top.rough and ROUGH in (top.directions or "")
    lamp = (await locator.find("lamp", phrase_en="lamp", from_device="phone")).sightings[0]
    assert lamp.direction is not None and not lamp.rough  # seen in the segment the phone is in now
    poses.exact = {("phone_p_1.s2", "phone_p_1")}  # merged: measured
    assert not (await locator.find("keys", phrase_en="keys", from_device="phone")).sightings[0].rough


@pytest.mark.anyio
async def test_a_phone_that_lost_tracking_is_told_so_instead_of_a_stale_direction(tmp_path: Path) -> None:
    from tests.test_memory import FakePerception

    store = SightingStore(tmp_path, [seen("keys", (0.0, 0.0, 2.0), "phone_p_1", 30)])
    locator = MemoryLocator(
        store, FakePerception({}), poses=Anchoring(here(), set(), lost=True), nouns=["keys"], remember_s=3600
    )
    result = await locator.find("keys", phrase_en="keys", from_device="phone")
    assert "lost track of where the user is" in result.message
    assert all(s.direction is None for s in result.sightings)


def test_the_current_pose_expires_soon_after_a_colour_only_phone_loses_tracking() -> None:
    from basir.api.ingest import LOST_POSE_S, IngestState

    state = IngestState.__new__(IngestState)
    state.poses = {"phone": here()}
    state.estimators = {}
    assert state.current_pose("phone") is not None

    class Lost:
        lost_since = time.time() - LOST_POSE_S - 0.1

        def anchored(self, a: str, b: str) -> bool:
            return False

    state.estimators = {"phone": Lost()}  # type: ignore[dict-item]
    assert state.current_pose("phone") is None and state.tracking_lost("phone")
    assert not state.anchored("phone", "a", "b") and state.anchored("other", "a", "b")


def test_a_phrase_of_only_movement_words_names_no_object() -> None:
    assert names_no_object("get-to") and names_no_object("the way there") and names_no_object("Go")
    assert not names_no_object("lamp") and not names_no_object("get the remote")


@pytest.mark.anyio
async def test_find_object_refuses_get_to_without_searching() -> None:
    class Never:
        async def find(self, *a: Any, **k: Any) -> Any:
            raise AssertionError("searched")

    result = await run_tool("find_object", {"phrase": "get-to", "phrase_en": "get-to"}, Never())  # type: ignore[arg-type]
    assert result.status == "error" and "not an object" in result.message


def test_the_tracker_refuses_a_degenerate_pose_and_a_rejoin_across_the_room() -> None:
    from basir.core.types import CameraIntrinsics
    from basir.estimate.tracker import FeatureTracker

    tracker = FeatureTracker(CameraIntrinsics(500.0, 500.0, 160.0, 120.0, 320, 240))
    far = np.eye(4)
    far[0, 3] = 2.5e14  # 2026-12-09 replay: a rejoin to 10^14 m on 40 inliers
    tracker._map = [object()]  # type: ignore[list-item]
    tracker._near = lambda pose, skip: [object()]  # type: ignore[method-assign]
    tracker._best = lambda *a: (far, 40)  # type: ignore[method-assign]
    assert tracker._rejoin([object()] * 50, np.zeros((50, 32), np.uint8)) is None
    near = np.eye(4)
    near[0, 3] = 0.3
    tracker._best = lambda *a: (near, 40)  # type: ignore[method-assign]
    assert tracker._rejoin([object()] * 50, np.zeros((50, 32), np.uint8)) is not None
    assert tracker.max_gap_steps == 4.0 and tracker.max_align_m == 4.0


def test_segments_that_disagree_about_an_object_are_measured() -> None:
    seen_ = [
        Seen("bed", "s", (0.0, 0.0, 2.0)),
        Seen("bed", "s.s7", (0.0, 0.0, 5.5)),  # the 2026-12-10 walk: 3.5 m apart
        Seen("lamp", "s", (1.0, 0.0, 1.0)),
        Seen("lamp", "s.s3", (1.1, 0.0, 1.0)),
        Seen("cup", "s", (0.0, 0.0, 1.0)),  # one segment only: nothing to compare
    ]
    pairs = disagreements(seen_, np.eye(4), (0.0, -1.0, 0.0))
    assert {p.label for p in pairs} == {"bed", "lamp"} and len(pairs) == 4
    result = summary(pairs)
    assert result["labels"] == 2 and result["within_1m"] == 0.5
    assert result["median_m"] == pytest.approx((0.1 + 3.5) / 2)
