"""Objects remembered while exploring (docs/33): sightings answer "where is my X" before any search."""

from __future__ import annotations

import asyncio
from pathlib import Path
import time
from typing import Any

import numpy as np
import pytest

from basir.memory.locator import MemoryLocator, matching_labels
from basir.memory.sightings import GuidanceOutcomes
from basir.memory.store import Remembered, session_root
from basir.spatial.directions import CurrentPose
from tests.test_memory import FakePerception, FakeStore, Poses

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def test_a_phrase_names_the_catalogue_labels_it_contains() -> None:
    nouns = ["keys", "remote control", "cup", "glasses"]
    assert matching_labels("my car keys", nouns) == ["keys"]
    assert matching_labels("the remote control", nouns) == ["remote control"]
    assert matching_labels("cups", nouns) == ["cup"] and matching_labels("my glasses", nouns) == ["glasses"]
    assert matching_labels("the remote", nouns) == [] and matching_labels("a lamp", nouns) == []


class SightingStore(FakeStore):
    def __init__(self, root: Path, seen: list[Remembered]) -> None:
        super().__init__(root, [])
        self.seen = seen
        self.asked: list[tuple[list[str], str | None]] = []
        self.searched = False

    async def count(self) -> int:
        return 1

    async def remembered(
        self,
        labels: list[str],
        root: str | None = None,
        since: float | None = None,
        limit: int = 50,
        source: str | None = None,
    ) -> list[Remembered]:
        self.asked.append((list(labels), root))
        return [
            r
            for r in self.seen
            if r.label in labels
            and (root is None or session_root(r.session) == root)
            and (since is None or r.t_wall >= since)
            and (source is None or r.source == source)
        ]

    async def nearest(self, *args: Any, **kwargs: Any) -> list[Any]:
        self.searched = True
        return []


def seen(label: str, xyz: tuple[float, float, float], world: str, ago: float, sid: int = 1) -> Remembered:
    return Remembered(
        sid, label, world, xyz, 0.8, time.time() - ago, "phone", world, None, (1.0, 2.0, 3.0, 4.0), "explore"
    )


def here(world: str = "phone_p_1", session: str | None = None) -> CurrentPose:
    return CurrentPose("phone", session or world, np.eye(4), time.time(), (0.0, -1.0, 0.0), world)  # along +z


async def test_a_question_answers_from_where_the_object_was_last_seen(tmp_path: Path) -> None:
    store = SightingStore(
        tmp_path,
        [
            seen("keys", (0.0, 0.0, 2.0), "phone_p_1", 60, 1),  # 2 m straight ahead, a minute ago
            seen("keys", (0.05, 0.0, 2.0), "phone_p_1", 300, 2),  # the same place, older: one place
            seen("keys", (3.0, 0.0, 0.0), "phone_p_1", 600, 3),  # somewhere else, older
            seen("keys", (0.0, 0.0, 1.0), "phone_other", 30, 4),  # another phone session: never compared
        ],
    )
    locator = MemoryLocator(
        store, FakePerception({}), poses=Poses(here()), separate_sessions=True, nouns=["keys"], remember_s=3600
    )
    result = await locator.find("مفاتيحي", phrase_en="my keys", from_device="phone")
    assert result.status == "found" and not store.searched and "Remembered" in result.message
    assert [s.position for s in result.sightings] == [[0.0, 0.0, 2.0], [3.0, 0.0, 0.0]]
    first = result.sightings[0]
    assert first.direction is not None and abs(first.direction["bearing_deg"]) < 5
    assert first.direction["distance_m"] == pytest.approx(2.0, abs=0.05) and first.seen == "1 minute ago"
    assert result.phrase_en == "keys" and store.asked[0] == (["keys", "my keys"], "phone_p_1")


async def test_no_fresh_sighting_in_this_world_falls_back_to_the_search(tmp_path: Path) -> None:
    old = SightingStore(tmp_path, [seen("keys", (0.0, 0.0, 2.0), "phone_p_1", 7200)])
    locator = MemoryLocator(old, FakePerception({}), poses=Poses(here()), nouns=["keys"], remember_s=3600)
    assert (await locator.find("keys", phrase_en="keys", from_device="phone")).status == "not_found" and old.searched
    other = SightingStore(tmp_path, [seen("keys", (0.0, 0.0, 2.0), "phone_p_1.s1", 10)])  # a segment not joined
    locator = MemoryLocator(other, FakePerception({}), poses=Poses(here()), nouns=["keys"], remember_s=3600)
    told = await locator.find("keys", phrase_en="keys", from_device="phone")
    assert other.searched and told.status == "found" and "in this session" in told.message
    assert "lost track" in told.message and told.sightings[0].direction is None  # in words, never pointed to
    off = SightingStore(tmp_path, [seen("keys", (0.0, 0.0, 2.0), "phone_p_1", 10)])
    locator = MemoryLocator(off, FakePerception({}), poses=Poses(here()), nouns=["keys"])  # remember_s 0: off
    await locator.find("keys", phrase_en="keys", from_device="phone")
    assert off.asked == [] and off.searched


class OutcomeStore:
    def __init__(self, seen: list[Remembered]) -> None:
        self.seen, self.added, self.stale = seen, [], []

    async def session_transform(self, session: str) -> np.ndarray | None:
        t = np.eye(4)
        t[0, 3] = 1.0  # the session joined its world 1 m along x
        return t

    async def add_sighting(self, *args: Any, **kwargs: Any) -> None:
        self.added.append((args, kwargs))

    async def remembered(self, labels: list[str], root: str | None = None, **_: Any) -> list[Remembered]:
        return [r for r in self.seen if r.label in labels]

    async def mark_stale(self, ids: list[int]) -> None:
        self.stale += list(ids)


def test_guidance_keeps_a_found_object_and_forgets_an_empty_place() -> None:
    store = OutcomeStore(
        [seen("keys", (0.0, 0.0, 2.0), "phone_p_1", 60, 7), seen("keys", (4.0, 0, 0), "phone_p_1", 9, 8)]
    )
    outcomes = GuidanceOutcomes(store, Poses(here()), ["keys"])

    async def scenario() -> None:
        outcomes("phone", "my keys", "found", [2.0, 0.0, 1.0], "phone_p_1")
        outcomes("phone", "my keys", "moved", [0.1, 0.0, 2.0], "phone_p_1")
        await asyncio.sleep(0.05)

    asyncio.run(scenario())
    (session, device, label, xyz, _score, _), kwargs = store.added[0]
    assert (session, device, label, kwargs["source"]) == ("phone_p_1", "phone", "keys", "guidance")
    assert xyz == pytest.approx([1.0, 0.0, 1.0])  # back into the session's own coordinates
    assert store.stale == [7]  # only the sighting at the empty place


async def test_an_object_from_an_earlier_session_is_told_in_words_without_directions(tmp_path: Path) -> None:
    """Each session has its own map: an older sighting is mentioned, never pointed to (the user's choice)."""
    store = SightingStore(tmp_path, [seen("keys", (0.0, 0.0, 2.0), "phone_p_0", 7200)])
    locator = MemoryLocator(
        store, FakePerception({}), poses=Poses(here()), separate_sessions=True, nouns=["keys"], remember_s=3600
    )
    result = await locator.find("keys", phrase_en="my keys", from_device="phone")
    assert store.searched  # this session was searched first
    assert result.status == "found" and "earlier session" in result.message and result.phrase_en == "keys"
    only = result.sightings[0]
    assert only.position is None and only.world is None and only.direction is None and only.seen == "2 hours ago"
    from basir.guidance.ask import targets_from

    assert targets_from(result.sightings, "keys", "phone_p_1") == []  # guidance does not start
    other_phone = SightingStore(tmp_path, [seen("keys", (0.0, 0.0, 2.0), "phone_p_0", 60)])
    other_phone.seen = [r.__class__(**{**r.__dict__, "device": "other"}) for r in other_phone.seen]
    locator.store = other_phone
    assert (await locator.find("keys", phrase_en="keys", from_device="phone")).status == "not_found"


class PlacingStore(SightingStore):
    """Keyframes with depth, so the search places the object; records what it remembers."""

    def __init__(self, root: Path, keyframes: list[Any]) -> None:
        FakeStore.__init__(self, root, keyframes)
        self.seen, self.asked, self.searched, self.added = [], [], False, []

    async def count(self) -> int:
        return len(self.keyframes)

    async def nearest(self, *args: Any, **kwargs: Any) -> list[Any]:
        return await FakeStore.nearest(self, *args, **kwargs)

    async def add_sighting(self, *args: Any) -> None:
        self.added.append(args)


async def test_the_search_stores_where_it_found_the_object_in_session_coordinates(tmp_path: Path) -> None:
    from tests.test_memory import _posed

    store = PlacingStore(tmp_path, [_posed("a", time.time() - 60, session="phone_p_1")])
    store.depths = {"a": 2.0}
    shift = np.eye(4)
    shift[1, 3] = 5.0
    store.worlds, store.transforms = {"phone_p_1": "home"}, {"phone_p_1": shift}
    locator = MemoryLocator(store, FakePerception({0: 0.9}), nouns=["keys"], remember_s=3600)
    result = await locator.find("my car keys", phrase_en="my car keys")
    position = result.sightings[0].position
    assert result.status == "found" and position is not None and len(store.added) == 1
    session, device, label, xyz, _score, _, keyframe, _box, source = store.added[0]
    assert (session, device, label, keyframe, source) == ("phone_p_1", "sim", "keys", "a", "search")
    assert np.allclose(np.add(xyz, [0.0, 5.0, 0.0]), position, atol=0.01)  # stored before t_world_session


async def test_a_search_hit_in_another_world_says_why_there_is_no_direction(tmp_path: Path) -> None:
    from tests.test_memory import _posed

    store = PlacingStore(tmp_path, [_posed("a", time.time() - 60, session="phone_p_1.s2")])
    store.depths = {"a": 2.0}
    store.worlds = {"phone_p_1.s2": "phone_p_1.s2"}  # a tracking segment never joined to the phone's world
    locator = MemoryLocator(store, FakePerception({0: 0.9}), poses=Poses(here()), nouns=["keys"], remember_s=3600)
    result = await locator.find("keys", phrase_en="keys", from_device="phone")
    top = result.sightings[0]
    assert result.status == "found" and top.position is not None and top.direction is None
    assert "lost track of its position" in result.message


async def test_the_room_scan_s_objects_answer_in_any_session_and_never_age_out(tmp_path: Path) -> None:
    """docs/57: a scan sighting belongs to the scan session, not the phone's, and is days old; it still answers once
    the phone has joined the home world, and a newer sighting of this session comes first."""
    scan = Remembered(
        7,
        "keys",
        "home",
        (0.0, 0.0, 3.0),
        0.8,
        time.time() - 5 * 86400,
        "phone",
        "scan_phone_1",
        None,
        (1, 2, 3, 4),
        "scan",
    )
    store = SightingStore(tmp_path, [scan])
    locator = MemoryLocator(
        store,
        FakePerception({}),
        poses=Poses(here("home", "phone_p_1")),
        separate_sessions=True,
        nouns=["keys"],
        remember_s=3600,
        home_scan=True,
    )
    result = await locator.find("keys", phrase_en="keys", from_device="phone")
    assert result.status == "found" and not store.searched
    assert result.sightings[0].position == [0.0, 0.0, 3.0] and result.sightings[0].direction is not None
    live = seen("keys", (1.5, 0.0, 0.0), "home", 30, 8)
    live = Remembered(
        *[getattr(live, f) for f in ("id", "label", "world", "xyz", "score", "t_wall", "device")],
        "phone_p_1",
        None,
        (1, 2, 3, 4),
        "explore",
    )
    both = SightingStore(tmp_path, [live, scan])
    locator.store = both
    first = (await locator.find("keys", phrase_en="keys", from_device="phone")).sightings[0]
    assert first.position == [1.5, 0.0, 0.0]  # seen again live: the new place comes first
    alone = SightingStore(tmp_path, [scan])
    off = MemoryLocator(
        alone,
        FakePerception({}),
        poses=Poses(here("home", "phone_p_1")),
        separate_sessions=True,
        nouns=["keys"],
        remember_s=3600,
    )
    await off.find("keys", phrase_en="keys", from_device="phone")
    assert alone.searched  # HOME_FROM_SCAN off: not answered from the scan, the keyframes are searched
