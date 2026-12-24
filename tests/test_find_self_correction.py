"""Find answers that check themselves (docs/52): remembered places are picture-checked, a bad mask is not drawn,
taught names are found, "that's not it" forgets a place, and follow-ups search instead of "I haven't checked"."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Any

import cv2
import numpy as np
import pytest

from basir.ask import AskSession
from basir.ask.llm import Finished, TextDelta, ToolCall
from basir.ask.session import didnt_look, names_known
from basir.ask.tools import FindResult, Sighting, follows_up, says_wrong_object
from basir.memory.locator import MemoryLocator, bare_label, same_thing
from basir.memory.models import mask_overlay
from basir.memory.store import Keyframe, Remembered
from basir.query.rerank import Verdict
from basir.spatial.locate3d import mask_ok
from tests.test_ask import ScriptedLLM
from tests.test_memory import FakePerception, Poses
from tests.test_remembered import SightingStore, here

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


# --- words ---------------------------------------------------------------------------------------


def test_my_bed_is_the_bed() -> None:
    assert bare_label("My Bed") == "bed" and bare_label("the") == "the"
    assert same_thing("bed", "my bed") and same_thing("wallet", "red wallet") and same_thing("beds", "bed")
    assert not same_thing("bed", "bedside lamp") and not same_thing("mug", "my bed")


def test_corrections_follow_ups_and_answers_that_did_not_look() -> None:
    assert says_wrong_object("No, that's not it") and says_wrong_object("wrong one") and says_wrong_object("مش هو")
    assert not says_wrong_object("where is my mug?") and not says_wrong_object("this is my bed")
    assert follows_up("how far is it?") and follows_up("is it on my left") and follows_up("كام خطوة؟")
    assert not follows_up("what time is it") and not follows_up("hello")
    assert didnt_look("I haven't checked where the bed is.") and didnt_look("لم أبحث عنه بعد")
    assert not didnt_look("Your bed is at 2 o'clock, about three steps away.")
    assert names_known("Is the bed near the door?", ["bed", "door"]) and not names_known("A bed.", ["bed"])
    assert names_known("where are the chairs?", ["chair"]) and not names_known("is it raining?", ["bed"])


# --- the mask check ------------------------------------------------------------------------------


def _mask(*rects: tuple[int, int, int, int]) -> np.ndarray:
    m = np.zeros((100, 100), bool)
    for x0, y0, x1, y1 in rects:
        m[y0:y1, x0:x1] = True
    return m


def test_a_mask_must_be_one_object_inside_its_box() -> None:
    box = [10.0, 10.0, 60.0, 60.0]
    assert mask_ok(_mask((15, 15, 55, 55)), box)  # a solid object in the box
    assert not mask_ok(_mask((10, 10, 13, 60)), box)  # a sliver: the box missed the object
    assert not mask_ok(_mask((10, 10, 30, 30), (40, 40, 60, 60)), box)  # two separate bits
    assert not mask_ok(_mask((0, 0, 100, 100)), box)  # the whole background
    assert not mask_ok(_mask((15, 15, 55, 55)), [70.0, 70.0, 70.0, 90.0])  # an empty box


def test_the_picture_draws_only_the_box_when_the_mask_is_not_one_object() -> None:
    image = np.full((100, 100, 3), 128, np.uint8)
    jpeg = cv2.imencode(".jpg", image)[1].tobytes()
    scattered = (_mask((10, 10, 20, 20), (45, 45, 60, 60)) * 255).astype(np.uint8)
    solid = (_mask((15, 15, 55, 55)) * 255).astype(np.uint8)
    box = [10.0, 10.0, 60.0, 60.0]

    def tint(png: np.ndarray) -> float:
        out = cv2.imdecode(np.frombuffer(mask_overlay(jpeg, box, cv2.imencode(".png", png)[1].tobytes()), np.uint8), 1)
        return float(out[30:40, 30:40, 0].mean())  # the blue channel inside the box

    assert tint(solid) > 180 and tint(scattered) < 150


# --- remembered places, checked ------------------------------------------------------------------


class Judge:
    top = 4
    margin = float("inf")

    def __init__(self, *verdicts: Verdict) -> None:
        self.verdicts = list(verdicts)
        self.seen: list[tuple[int, str]] = []

    async def choose(self, crops: list[np.ndarray], description: str) -> Verdict:
        self.seen.append((len(crops), description))
        return self.verdicts.pop(0) if self.verdicts else Verdict("timeout")


@dataclass
class Taught:
    label: str


class CheckedStore(SightingStore):
    """Remembered sightings with keyframe pictures, taught objects, and stale marks."""

    def __init__(self, root: Path, seen: list[Remembered], taught: list[str] | None = None) -> None:
        super().__init__(root, seen)
        self.root_dir = root
        self.taught = taught or []
        self.stale: list[int] = []
        self.frames: dict[str, Keyframe] = {}
        for r in seen:
            if r.keyframe_id:
                kf = Keyframe(r.keyframe_id, "phone", r.session, r.t_wall, f"{r.keyframe_id}.png", 320, 240)
                cv2.imwrite(str(root / kf.jpeg_path), np.full((240, 320, 3), 90, np.uint8))
                self.frames[kf.id] = kf

    async def get(self, keyframe_id: str) -> Keyframe | None:
        return self.frames.get(keyframe_id)

    def path(self, keyframe: Keyframe) -> Path:
        return self.root_dir / keyframe.jpeg_path

    async def taught_objects(self, root: str) -> list[Taught]:
        return [Taught(t) for t in self.taught]

    async def mark_stale(self, ids: list[int]) -> None:
        self.stale += list(ids)
        self.seen = [r for r in self.seen if r.id not in ids]


def seen(label: str, xyz: tuple[float, float, float], ago: float, sid: int, kf: str | None = None) -> Remembered:
    world = "phone_p_1"
    return Remembered(sid, label, world, xyz, 0.8, time.time() - ago, "phone", world, kf, (10, 10, 80, 80), "explore")


def _locator(store: Any, judge: Any = None, nouns: list[str] | None = None) -> MemoryLocator:
    return MemoryLocator(
        store,
        FakePerception({}),
        poses=Poses(here()),
        separate_sessions=True,
        nouns=nouns or ["bed", "mug"],
        remember_s=3600,
        reranker=judge,
    )


async def test_a_remembered_place_is_checked_and_the_pick_goes_first(tmp_path: Path) -> None:
    store = CheckedStore(tmp_path, [seen("mug", (0, 0, 2), 10, 1, "k1"), seen("mug", (3, 0, 0), 60, 2, "k2")])
    judge = Judge(Verdict("pick", 1, why="a white mug"))
    result = await _locator(store, judge).find("mug", phrase_en="mug", from_device="phone")
    assert judge.seen == [(2, "mug")] and result.checked == "confirmed" and result.why == "a white mug"
    assert result.sightings[0].position == [3.0, 0.0, 0.0] and not store.searched


async def test_remembered_places_the_check_rejects_are_forgotten_and_searched_afresh(tmp_path: Path) -> None:
    store = CheckedStore(tmp_path, [seen("mug", (0, 0, 2), 10, 1, "k1"), seen("mug", (3, 0, 0), 60, 2, "k2")])
    result = await _locator(store, Judge(Verdict("none"))).find("mug", phrase_en="mug", from_device="phone")
    assert store.stale == [1, 2] and store.searched and result.status == "not_found"


async def test_a_check_that_fails_keeps_the_remembered_answer(tmp_path: Path) -> None:
    store = CheckedStore(tmp_path, [seen("mug", (0, 0, 2), 10, 1, "k1")])
    result = await _locator(store, Judge(Verdict("timeout"))).find("mug", phrase_en="mug", from_device="phone")
    assert result.status == "found" and result.checked == "" and store.stale == []


async def test_a_taught_object_is_found_by_its_noun_and_comes_first(tmp_path: Path) -> None:
    store = CheckedStore(
        tmp_path, [seen("bed", (0, 0, 2), 5, 1), seen("my bed", (3, 0, 0), 60, 2)], taught=["my bed", "lamp"]
    )
    result = await _locator(store).find("bed", phrase_en="bed", from_device="phone")
    assert store.asked[0][0][0] == "my bed" and result.sightings[0].position == [3.0, 0.0, 0.0]
    assert result.phrase_en == "my bed"


async def test_a_rejected_place_is_not_offered_again(tmp_path: Path) -> None:
    store = CheckedStore(tmp_path, [seen("mug", (0, 0, 2), 10, 1), seen("mug", (3, 0, 0), 60, 2)])
    locator = _locator(store)
    first = await locator.find("mug", phrase_en="mug", from_device="phone")
    await locator.reject("mug", first.sightings[0])
    assert store.stale == [1]
    again = await locator.find("mug", phrase_en="mug", from_device="phone")
    assert [s.position for s in again.sightings] == [[3.0, 0.0, 0.0]]


# --- the session: corrections, follow-ups and the guard -----------------------------------------


class Places:
    """A locator with a list of places: each find returns the first not rejected."""

    def __init__(self, *xs: float) -> None:
        self.nouns = ["bed", "mug"]
        self.places = list(xs)
        self.finds: list[str] = []
        self.rejected: list[float] = []

    async def find(self, phrase: str, since_minutes: Any = None, phrase_en: Any = None, from_device: Any = None):  # type: ignore[no-untyped-def]
        self.finds.append(phrase_en or phrase)
        left = [x for x in self.places if x not in self.rejected]
        if not left:
            return FindResult(phrase, "not_found", "Not seen anywhere else.")
        s = Sighting(5.0, "phone", f"k{left[0]}", 0.8, seen="just now", box=[1, 1, 9, 9], position=[left[0], 0, 0])
        return FindResult(phrase, "found", "Seen just now.", [s], phrase_en=phrase_en or phrase)

    async def reject(self, phrase_en: str, sighting: Sighting) -> None:
        assert sighting.position is not None
        self.rejected.append(sighting.position[0])


async def _ask(session: AskSession, text: str) -> None:
    await session.ask(text)
    await session.wait()


def _session(llm: Any, locator: Any) -> AskSession:
    async def send(event: Any) -> None:
        pass

    return AskSession(llm, locator, send, device="phone")


async def test_thats_not_it_forgets_the_place_and_gives_the_next(tmp_path: Path) -> None:
    locator = Places(1.0, 2.0)
    llm = ScriptedLLM(
        [ToolCall("c1", "find_object", '{"phrase": "mug"}'), Finished("tool_calls")],
        [TextDelta("It is ahead."), Finished("stop")],
        [ToolCall("c2", "wrong_object", "{}"), Finished("tool_calls")],
        [TextDelta("Sorry, the next one is to your right."), Finished("stop")],
    )
    session = _session(llm, locator)
    await _ask(session, "Where is my mug?")
    await _ask(session, "No, that's not it")
    assert locator.rejected == [1.0] and locator.finds == ["mug", "mug"]
    tools = [t["function"]["name"] for t in llm.calls[2][1]]
    assert tools[0] == "wrong_object" and llm.choices[2] == "required"  # forced, and named first for Claude
    result = llm.calls[3][0][-1]["content"]
    assert "wrong object and is forgotten" in result and '"found"' in result
    assert session.last_find is not None and session.last_find[0].sightings[0].position == [2.0, 0, 0]


async def test_a_follow_up_searches_again_with_the_last_search_in_the_prompt(tmp_path: Path) -> None:
    locator = Places(1.0)
    llm = ScriptedLLM(
        [ToolCall("c1", "find_object", '{"phrase": "bed"}'), Finished("tool_calls")],
        [TextDelta("It is ahead."), Finished("stop")],
        [ToolCall("c2", "find_object", '{"phrase": "bed"}'), Finished("tool_calls")],
        [TextDelta("About three steps."), Finished("stop")],
    )
    session = _session(llm, locator)
    await _ask(session, "Where is my bed?")
    await _ask(session, "How far is it?")
    assert llm.choices[2] == "required" and locator.finds == ["bed", "bed"]
    system = llm.calls[2][0][0]["content"]
    assert "Last search" in system and "bed: found" in system and "seen just now" in system
    assert "wrong_object" in [t["function"]["name"] for t in llm.calls[2][1]]


async def test_a_question_naming_a_known_object_searches() -> None:
    llm = ScriptedLLM(
        [ToolCall("c1", "find_object", '{"phrase": "bed"}'), Finished("tool_calls")],
        [TextDelta("Yes."), Finished("stop")],
    )
    await _ask(_session(llm, Places(1.0)), "Is the bed near the door?")
    assert llm.choices[0] == "required"


async def test_an_answer_that_says_it_did_not_look_gets_a_search() -> None:
    locator = Places(1.0)
    llm = ScriptedLLM(
        [TextDelta("I haven't checked where that is."), Finished("stop")],
        [ToolCall("c1", "find_object", '{"phrase": "remote"}'), Finished("tool_calls")],
        [TextDelta("It is ahead of you."), Finished("stop")],
    )
    session = _session(llm, locator)
    await _ask(session, "Could you tell me about the remote?")
    assert llm.choices == ["auto", "required", "auto"] and locator.finds == ["remote"]
    assert "call find_object now" in llm.calls[1][0][-1]["content"]


async def test_the_guard_runs_once_and_never_without_a_find_tool() -> None:
    llm = ScriptedLLM(
        [TextDelta("I haven't checked."), Finished("stop")],
        [TextDelta("I still haven't checked."), Finished("stop")],
    )
    await _ask(_session(llm, Places()), "Tell me about the remote")
    assert llm.choices == ["auto", "required"]  # one retry; the second answer stands


async def test_wrong_object_without_a_recent_find_is_an_error() -> None:
    session = _session(ScriptedLLM(), Places(1.0))
    result = await session._wrong_object()
    assert result.status == "error"
