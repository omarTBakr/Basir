"""Ask routes: the tab, `POST /api/ask`, the Console and phone WebSockets and their security."""

from __future__ import annotations

from collections.abc import Iterator
import json
from typing import Any

from fastapi.testclient import TestClient
import pytest
from starlette.websockets import WebSocketDisconnect

from basir.api.ask import AskServices
from basir.api.ingest import create_ingest_app
from basir.api.tabs import tab
from basir.ask import NoMemoryYet, SpeechClient
from basir.ask.llm import Finished, TextDelta, ToolCall
from tests.test_ask import ScriptedLLM

PHONE_WS = "ws://192.168.1.20:18001"


def _use_llm(client: TestClient, *rounds: list[Any]) -> ScriptedLLM:
    """Swap the app's LLM for a scripted one; the speech service stays unreachable (tests' settings)."""
    llm = ScriptedLLM(*rounds)
    settings = client.app.state.settings  # type: ignore[attr-defined]
    client.app.state.ask = AskServices(llm, SpeechClient(settings.speech_url), NoMemoryYet(), settings)  # type: ignore[arg-type,attr-defined]
    return llm


@pytest.fixture
def phones(client: TestClient) -> Iterator[TestClient]:
    with TestClient(create_ingest_app(client.app), base_url="http://192.168.1.20:18001") as phone:  # type: ignore[arg-type]
        yield phone


def test_ask_is_a_built_tab(client: TestClient) -> None:
    ask = tab("ask")
    assert ask is not None and ask.enabled and ask.group == "Operate"
    page = client.get("/ask")
    assert page.status_code == 200
    assert "Hold to talk" in page.text and "/static/ask/voice.js" in page.text


def test_typed_question_gets_the_answer_and_the_tool_calls(client: TestClient) -> None:
    _use_llm(
        client,
        [ToolCall("c1", "find_object", '{"phrase": "water bottle"}'), Finished("tool_calls")],
        [TextDelta("I have not seen it yet."), Finished("stop")],
    )
    response = client.post("/api/ask", json={"text": "Where is my water bottle?"})
    assert response.status_code == 200
    assert response.json() == {
        "answer": "I have not seen it yet.",
        "lang": "en",
        "tools": [{"name": "find_object", "phrase": "water bottle", "status": "no_memory"}],
        "sightings": [],
    }


def test_typed_arabic_question_is_answered_in_arabic(client: TestClient) -> None:
    llm = _use_llm(client, [TextDelta("لم أرَ المفاتيح بعد."), Finished("stop")])
    body = client.post("/api/ask", json={"text": "وين مفاتيحي؟"}).json()
    assert body["lang"] == "ar" and body["answer"] == "لم أرَ المفاتيح بعد."
    assert llm.calls[0][0][-1]["content"].endswith("أجب باللغة العربية.")


def test_typed_question_with_the_llm_down_is_503(client: TestClient) -> None:
    # The app's own LLM client points at an unreachable port in tests.
    response = client.post("/api/ask", json={"text": "hello"})
    assert response.status_code == 503 and "llm" in response.json()["detail"]


@pytest.mark.parametrize("body", [{"text": ""}, {"text": "x" * 501}, {"text": "hi", "lang": "fr"}, {}])
def test_typed_question_is_validated(client: TestClient, body: dict[str, Any]) -> None:
    assert client.post("/api/ask", json=body).status_code == 422


def _until(ws: Any, kind: str, limit: int = 50) -> list[dict[str, Any]]:
    seen = []
    for _ in range(limit):
        message = ws.receive()
        if message.get("text"):
            event = json.loads(message["text"])
            seen.append(event)
            if event["type"] == kind:
                return seen
    raise AssertionError(f"no {kind!r} in {seen}")


def test_console_socket_answers_typed_questions_without_speech(client: TestClient) -> None:
    _use_llm(client, [TextDelta("Nothing remembered yet."), Finished("stop")])
    with client.websocket_connect("/ws/ask") as ws:
        ready = json.loads(ws.receive_text())
        assert ready == {"type": "ready", "speech": False}  # the speech service is down in tests
        ws.send_text(json.dumps({"type": "ask", "text": "where is my bag?"}))
        events = _until(ws, "turn_end")
    assert [e["type"] for e in events] == ["user", "delta", "done", "turn_end"]
    assert events[2]["text"] == "Nothing remembered yet."


def test_console_socket_refuses_other_sites(client: TestClient) -> None:
    with (
        pytest.raises(WebSocketDisconnect),
        client.websocket_connect("/ws/ask", headers={"Origin": "https://evil.example"}) as ws,
    ):
        ws.receive_text()


def test_phone_socket_needs_the_device_token(client: TestClient, phones: TestClient) -> None:
    with pytest.raises(WebSocketDisconnect) as refused, phones.websocket_connect(f"{PHONE_WS}/ws/ask/realme-14") as ws:
        ws.send_text(json.dumps({"type": "auth", "token": "bsr_wrong"}))
        ws.receive_text()
    assert refused.value.code == 1008


def test_phone_socket_refuses_a_token_in_the_url(phones: TestClient) -> None:
    with (
        pytest.raises(WebSocketDisconnect) as refused,
        phones.websocket_connect(f"{PHONE_WS}/ws/ask/realme-14?token=bsr_x") as ws,
    ):
        ws.receive_text()
    assert refused.value.code == 1008


def test_phone_socket_refuses_a_bad_device_id(phones: TestClient) -> None:
    with pytest.raises(WebSocketDisconnect) as refused, phones.websocket_connect(f"{PHONE_WS}/ws/ask/bad id!") as ws:
        ws.receive_text()
    assert refused.value.code == 1008


def test_paired_phone_can_ask(client: TestClient, phones: TestClient) -> None:
    _use_llm(client, [TextDelta("Not seen yet."), Finished("stop")])
    token = client.app.state.ingest.tokens.create("realme-14")  # type: ignore[attr-defined]
    with phones.websocket_connect(f"{PHONE_WS}/ws/ask/realme-14") as ws:
        ws.send_text(json.dumps({"type": "auth", "token": token}))
        assert json.loads(ws.receive_text())["type"] == "ready"
        ws.send_text(json.dumps({"type": "ask", "text": "where are my keys"}))
        events = _until(ws, "done")
    assert events[-1]["text"] == "Not seen yet."


def test_phone_listener_serves_the_shared_voice_module(phones: TestClient) -> None:
    for path in ("/static/ask/voice.js", "/static/ask/worklet.js", "/phone/ask.js", "/phone/phone.js"):
        response = phones.get(path)
        assert response.status_code == 200, path
        assert response.headers["cache-control"] == "no-cache", path  # never a stale script
    assert 'id="talk"' in phones.get("/").text


def test_status_bar_lists_llm_and_speech(client: TestClient) -> None:
    text = client.get("/partials/status").text
    assert "LLM" in text and "Speech" in text
