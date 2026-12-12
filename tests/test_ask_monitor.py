"""The Conversations monitor: what a turn records, audio trimming, and its Console routes."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
import io
import json
from typing import Any
import wave

from fastapi.testclient import TestClient
import pytest

from basir.api.ingest import create_ingest_app
from basir.ask import AskSession, NoMemoryYet
from basir.ask.llm import Finished, TextDelta, ToolCall
from basir.ask.monitor import AUDIO_TURNS, AskMonitor
from tests.test_ask import FakeSpeaker, ScriptedLLM
from tests.test_ask_api import PHONE_WS, _use_llm

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def _tool_then_answer() -> ScriptedLLM:
    return ScriptedLLM(
        [ToolCall("c1", "find_object", '{"phrase": "water bottle"}'), Finished("tool_calls")],
        [TextDelta("I have not seen your water bottle yet. "), TextDelta("Walk around."), Finished("stop")],
    )


async def _send(event: Any) -> None:
    pass


async def test_a_turn_records_everything_the_monitor_shows() -> None:
    monitor = AskMonitor()
    conversation = monitor.open("realme-14", "phone", "192.168.1.20")
    session = AskSession(_tool_then_answer(), NoMemoryYet(), _send, speaker=FakeSpeaker(), trace=conversation.record)

    conversation.audio_in(b"\x01\x00" * 1600)  # 0.1 s of microphone
    conversation.released()

    class Transcript:
        async def events(self) -> Any:
            yield {"type": "final", "text": "Where is my water bottle?", "lang": "en"}

    await session.listen(Transcript())
    await session.wait()

    turn = conversation.detail()["turn_list"][0]
    assert (turn["question"], turn["lang"], turn["source"], turn["status"]) == (
        "Where is my water bottle?",
        "en",
        "voice",
        "done",
    )
    assert turn["question_audio_s"] == 0.1 and turn["stt_s"] is not None
    assert [r["tools"] for r in turn["llm_rounds"]] == [["find_object"], ["find_object"]]
    assert turn["llm_rounds"][1]["messages"][-1]["role"] == "tool"  # the second request carried the result
    assert turn["tools"] == [
        {
            "name": "find_object",
            "arguments": '{"phrase": "water bottle"}',
            "result": {
                "phrase": "water bottle",
                "status": "no_memory",
                "message": turn["tools"][0]["result"]["message"],
                "sightings": [],
                "phrase_en": "",
                "described": "",
                "checked": "",
                "why": "",
            },
        }
    ]
    assert turn["answer"] == "I have not seen your water bottle yet. Walk around."
    # "Let me look." is heard while the tool runs; it is not part of the answer.
    assert [s["text"] for s in turn["spoken"]] == [
        "Let me look.",
        "I have not seen your water bottle yet.",
        "Walk around.",
    ]
    assert all(s["has_audio"] and s["voice"] == "piper-en-lessac" for s in turn["spoken"])
    assert None not in (turn["first_token_s"], turn["first_audio_s"], turn["answer_audio_s"], turn["total_s"])
    assert turn["answer_audio_s"] >= turn["first_audio_s"]
    assert conversation.turn(turn["id"]).spoken[0].pcm == bytearray(b"\x01\x00\x02\x00")


async def test_errors_and_interruptions_are_recorded() -> None:
    monitor = AskMonitor()
    conversation = monitor.open("console", "console")

    class Down:
        async def stream(self, messages: Any, tools: Any = None, tool_choice: str = "auto") -> Any:
            from basir.ask import LLMError

            raise LLMError("llm not reachable")
            yield  # pragma: no cover

    session = AskSession(Down(), NoMemoryYet(), _send, trace=conversation.record)
    await session.ask("hello")
    await session.wait()
    turn = conversation.detail()["turn_list"][0]
    assert turn["status"] == "error" and "not reachable" in turn["error"]

    slow = ScriptedLLM([TextDelta("word ") for _ in range(100)] + [Finished("stop")], delay=0.01)
    session = AskSession(slow, NoMemoryYet(), _send, trace=conversation.record)
    await session.ask("where is my bag")
    await asyncio.sleep(0.05)
    await session.interrupt()
    assert conversation.current.status == "interrupted"
    assert any(e["kind"] == "interrupted" for e in conversation.log)


async def test_only_the_newest_turns_keep_their_audio() -> None:
    monitor = AskMonitor()
    conversation = monitor.open("realme-14", "phone")
    for i in range(AUDIO_TURNS + 3):
        conversation.audio_in(b"\x00\x00" * 160)
        conversation.record("turn_start", text=f"q{i}", lang="en", source="voice")
    kept = [t for t in conversation.turns if t.question_pcm]
    assert len(kept) == AUDIO_TURNS and kept[-1].question == f"q{AUDIO_TURNS + 2}"


async def test_subscribers_get_live_events() -> None:
    monitor = AskMonitor()
    queue = monitor.subscribe()
    conversation = monitor.open("console", "console")
    conversation.record("turn_start", text="hi", lang="en")
    conversation.record("delta", text="Hel")
    kinds = [queue.get_nowait()["type"] for _ in range(queue.qsize())]
    assert kinds == ["log", "conversation", "turn", "conversation", "delta"]
    monitor.unsubscribe(queue)


# --- routes --------------------------------------------------------------------------------


def test_conversations_tab_renders(client: TestClient) -> None:
    page = client.get("/conversations")
    assert page.status_code == 200 and "/ws/ask/monitor" in page.text


def test_typed_question_shows_up_in_the_monitor(client: TestClient) -> None:
    _use_llm(client, [TextDelta("Not seen yet."), Finished("stop")])
    client.post("/api/ask", json={"text": "where are my keys"})
    listed = client.get("/api/ask/conversations").json()["conversations"]
    assert listed[0]["client"] == "api" and listed[0]["last_question"] == "where are my keys"
    assert not listed[0]["open"]
    detail = client.get(f"/api/ask/conversations/{listed[0]['id']}").json()
    assert detail["turn_list"][0]["answer"] == "Not seen yet."
    assert client.get("/api/ask/conversations/9999").status_code == 404


def test_audio_comes_back_as_wav(client: TestClient) -> None:
    monitor: AskMonitor = client.app.state.ask.monitor  # type: ignore[attr-defined]
    conversation = monitor.open("realme-14", "phone")
    conversation.audio_in(b"\x01\x00" * 16000)
    conversation.record("turn_start", text="q", lang="en", source="voice")
    conversation.record("sentence", text="Hello.", voice="piper-en-lessac", sample_rate=22050)
    conversation.record("audio_out", pcm=b"\x02\x00" * 100)
    url = f"/api/ask/conversations/{conversation.id}/turns/1"
    question = client.get(f"{url}/question.wav")
    assert question.headers["content-type"] == "audio/wav"
    with wave.open(io.BytesIO(question.content)) as w:
        assert (w.getframerate(), w.getnframes()) == (16000, 16000)
    with wave.open(io.BytesIO(client.get(f"{url}/answer/0.wav").content)) as w:
        assert (w.getframerate(), w.getnframes()) == (22050, 100)
    assert client.get(f"{url}/answer/5.wav").status_code == 404


def test_monitor_socket_sends_a_snapshot_then_live_turns(client: TestClient) -> None:
    _use_llm(client, [TextDelta("Nothing yet."), Finished("stop")])
    with client.websocket_connect("/ws/ask/monitor") as monitor:
        assert json.loads(monitor.receive_text())["type"] == "snapshot"
        with client.websocket_connect("/ws/ask") as ask:
            ask.receive_text()  # ready
            ask.send_text(json.dumps({"type": "ask", "text": "where is my bag"}))
            seen: list[dict[str, Any]] = []
            while not any(e["type"] == "turn" and e["turn"]["status"] == "done" for e in seen):
                seen.append(json.loads(monitor.receive_text()))
    conv = next(e["conversation"] for e in seen if e["type"] == "conversation")
    assert conv["client"] == "console" and conv["speech"] is False
    assert "".join(e["text"] for e in seen if e["type"] == "delta") == "Nothing yet."


def test_monitor_socket_refuses_other_sites(client: TestClient) -> None:
    from starlette.websockets import WebSocketDisconnect

    with (
        pytest.raises(WebSocketDisconnect),
        client.websocket_connect("/ws/ask/monitor", headers={"Origin": "https://evil.example"}) as ws,
    ):
        ws.receive_text()


def test_services_status_reports_down_services(client: TestClient) -> None:
    body = client.get("/api/ask/services").json()
    assert "error" in body["llm"]["health"] and "error" in body["speech"]["health"]


@pytest.fixture
def phones(client: TestClient) -> Iterator[TestClient]:
    with TestClient(create_ingest_app(client.app), base_url="http://192.168.1.20:18001") as phone:  # type: ignore[arg-type]
        yield phone


def test_the_monitor_is_not_on_the_phone_listener(phones: TestClient) -> None:
    for path in ("/conversations", "/api/ask/conversations", "/api/ask/services"):
        assert phones.get(path).status_code == 404, path
    assert PHONE_WS  # the phone socket path /ws/ask/monitor would need a device token like any device id
