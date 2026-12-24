"""The review log (docs/51): every Ask turn kept on the laptop, with the picture shown, until deleted."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

from basir.api import review as review_api
from basir.ask import AskSession
from basir.ask.llm import Finished, TextDelta, ToolCall
from basir.ask.review import ReviewLog, fan_out, tool_record
from basir.ask.tools import FindResult, Sighting
from tests.test_ask import ScriptedLLM

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@dataclass
class Face:
    box: list[float]


class FoundLocator:
    async def find(self, phrase: str, since_minutes: Any = None, phrase_en: Any = None, from_device: Any = None):  # type: ignore[no-untyped-def]
        sighting = Sighting(3.0, "phone-a", "kf-1", 0.8, seen="just now", det_score=0.7, box=[1, 2, 30, 40])
        return FindResult(phrase=phrase, status="found", message="Seen just now.", sightings=[sighting])


def _log(tmp_path: Path, **kwargs: Any) -> ReviewLog:
    return ReviewLog(tmp_path / "review", root_of=lambda device: "phone_phone-a_20261214-214223", **kwargs)


async def _turn(log: ReviewLog, llm: Any, question: str = "Where is my mug?", locator: Any = None) -> AskSession:
    async def send(event: Any) -> None:
        pass

    session = AskSession(
        llm, locator or FoundLocator(), send, trace=log.recorder("phone-a", "phone-a"), device="phone-a"
    )
    await session.ask(question)
    await session.wait()
    await log.drain()
    return session


async def test_a_turn_is_kept_under_its_phone_session_with_the_tool_result_and_answer(tmp_path: Path) -> None:
    log = _log(tmp_path)
    llm = ScriptedLLM(
        [ToolCall("c1", "find_object", '{"phrase": "mug"}'), Finished("tool_calls")],
        [TextDelta("Your mug is ahead of you."), Finished("stop")],
    )
    await _turn(log, llm)
    turns = log.turns("phone_phone-a_20261214-214223")
    assert len(turns) == 1
    turn = turns[0]
    assert turn["question"] == "Where is my mug?" and turn["lang"] == "en" and turn["device"] == "phone-a"
    assert turn["answer"] == "Your mug is ahead of you."
    assert turn["tools"][0]["name"] == "find_object" and turn["tools"][0]["status"] == "found"
    assert turn["tools"][0]["sightings"][0]["keyframe_id"] == "kf-1"
    assert any(p.startswith("ask-system") for p in turn["prompts"])
    assert turn["latency_s"] >= 0 and turn["pictures"] == []  # no picture source: nothing saved


async def test_a_turn_without_a_search_is_counted_as_a_problem(tmp_path: Path) -> None:
    log = _log(tmp_path)
    await _turn(log, ScriptedLLM([TextDelta("I haven't checked."), Finished("stop")]), "Is it far?")
    [session] = log.sessions()
    assert session["turns"] == 1 and session["problems"] == 1 and session["last_question"] == "Is it far?"


async def test_the_picture_shown_is_saved_with_faces_blurred(tmp_path: Path) -> None:
    asked: list[tuple[str, str, str]] = []

    async def picture(k: str, b: str, p: str) -> bytes:
        asked.append((k, b, p))
        return b"jpeg-with-a-face"

    async def faces(jpeg: bytes) -> list[Face]:
        return [Face([0, 0, 5, 5])]

    log = _log(tmp_path, picture=picture, find_faces=faces, blur=lambda jpeg, boxes: b"blurred:" + jpeg)
    llm = ScriptedLLM(
        [ToolCall("c1", "find_object", '{"phrase": "mug"}'), Finished("tool_calls")],
        [TextDelta("Ahead."), Finished("stop")],
    )
    await _turn(log, llm)
    [turn] = log.turns("phone_phone-a_20261214-214223")
    assert asked == [("kf-1", "1.0,2.0,30.0,40.0", "mug")]  # the same key as the phone's signed picture
    [name] = turn["pictures"]
    path = log.picture_path("phone_phone-a_20261214-214223", name)
    assert path is not None and path.read_bytes() == b"blurred:jpeg-with-a-face"


async def test_a_picture_that_fails_leaves_the_turn_line(tmp_path: Path) -> None:
    async def picture(k: str, b: str, p: str) -> bytes:
        raise RuntimeError("keyframe deleted")

    async def faces(jpeg: bytes) -> list[Face]:
        return []

    log = _log(tmp_path, picture=picture, find_faces=faces, blur=lambda j, b: j)
    llm = ScriptedLLM(
        [ToolCall("c1", "find_object", '{"phrase": "mug"}'), Finished("tool_calls")],
        [TextDelta("Ahead."), Finished("stop")],
    )
    await _turn(log, llm)
    [turn] = log.turns("phone_phone-a_20261214-214223")
    assert log.picture_path("phone_phone-a_20261214-214223", turn["pictures"][0]) is None


def test_events_before_a_turn_and_broken_events_are_ignored(tmp_path: Path) -> None:
    log = _log(tmp_path)
    record = log.recorder("phone-a", "phone-a")
    record("tool", name="find_object", arguments="{}", result={"status": "found"})  # no turn yet
    record("turn_start", text="hi", lang="en")
    record("tool", name="find_object", arguments="{}", result="not a dict")
    record("turn_end", answer="hello")
    [turn] = log.turns("phone_phone-a_20261214-214223")
    assert turn["tools"] == [{"name": "find_object", "arguments": "{}", "status": None}]


def test_a_typed_question_without_a_phone_session_gets_a_dated_folder(tmp_path: Path) -> None:
    log = ReviewLog(tmp_path / "review")
    assert log.session_name(None, "api").startswith("api_")
    assert "/" not in log.session_name("phone/../x", "phone")


def test_delete_and_names_that_leave_the_folder(tmp_path: Path) -> None:
    log = _log(tmp_path)
    record = log.recorder("phone-a", "phone-a")
    record("turn_start", text="hi", lang="en")
    record("turn_end", answer="hello")
    assert log.turns("..") == [] and log.picture_path("phone_phone-a_20261214-214223", "../turns.jsonl") is None
    assert not log.delete("../review") and not log.delete("nope")
    assert log.delete_all() == 1 and log.sessions() == []


def test_tool_record_keeps_the_places_not_the_whole_result() -> None:
    record = tool_record(
        "find_object",
        '{"phrase": "mug"}',
        {"status": "found", "phrase": "mug", "sightings": [{"keyframe_id": "k", "box": [1], "secret": 1}]},
    )
    assert record["sightings"] == [{"keyframe_id": "k", "box": [1]}] and record["phrase"] == "mug"


def test_fan_out_calls_every_trace() -> None:
    seen: list[str] = []
    assert fan_out(None, None) is None
    one = fan_out(lambda kind, **d: seen.append("a" + kind), None)
    assert one is not None
    both = fan_out(lambda kind, **d: seen.append("a" + kind), lambda kind, **d: seen.append("b" + kind))
    assert both is not None
    both("x")
    assert seen == ["ax", "bx"]


def test_console_routes_list_show_and_delete(tmp_path: Path) -> None:
    log = _log(tmp_path)
    record = log.recorder("phone-a", "phone-a")
    record("turn_start", text="Where is the bed?", lang="en")
    record("turn_end", answer="Ahead.")
    app = FastAPI()
    app.include_router(review_api.router)
    app.state.review = log
    client = TestClient(app)
    listed = client.get("/api/review").json()
    assert listed["on"] and listed["sessions"][0]["session"] == "phone_phone-a_20261214-214223"
    turns = client.get("/api/review/phone_phone-a_20261214-214223").json()["turns"]
    assert turns[0]["question"] == "Where is the bed?"
    assert client.get("/review/phone_phone-a_20261214-214223/x.jpg").status_code == 404
    assert client.post("/api/review/phone_phone-a_20261214-214223/delete").json() == {"deleted": 1}
    assert client.get("/api/review/phone_phone-a_20261214-214223").status_code == 404
    app.state.review = None
    assert client.get("/api/review").json() == {"on": False, "sessions": []}
    assert client.post("/api/review/delete-all").status_code == 404


def test_the_lines_are_json_one_per_turn(tmp_path: Path) -> None:
    log = _log(tmp_path)
    record = log.recorder("phone-a", "phone-a")
    for q in ("one", "two"):
        record("turn_start", text=q, lang="en")
        record("turn_error", detail="llm: down")
    lines = (tmp_path / "review" / "phone_phone-a_20261214-214223" / "turns.jsonl").read_text().splitlines()
    assert [json.loads(line)["error"] for line in lines] == ["llm: down", "llm: down"]
