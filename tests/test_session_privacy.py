"""What is left of a phone session once it ends (docs/48): the Console monitor, Langfuse traces, recordings."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import pytest

from basir.ask.monitor import AskMonitor
from basir.people.recording_blur import DONE, blur_recording
import utilities.tracing as tracing

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def _turn(conversation: Any, question: str) -> None:
    conversation.audio_in(b"\x01\x00" * 160)
    conversation.record("turn_start", text=question, lang="en", source="voice", t0=0.0)
    conversation.record("langfuse_trace", id=f"trace-{question}")


def test_a_session_end_forgets_the_phones_conversations_and_returns_their_traces() -> None:
    monitor = AskMonitor()
    old = monitor.open("phone-a", "phone")
    _turn(old, "where are my keys")
    old.close()
    now = monitor.open("phone-a", "phone")  # End session while connected: stays open, emptied
    _turn(now, "who is here")
    other = monitor.open("phone-b", "phone")
    _turn(other, "where is the bag")

    assert sorted(monitor.forget("phone-a")) == ["trace-where are my keys", "trace-who is here"]
    assert [c.client for c in monitor.conversations] == ["phone-a", "phone-b"]
    assert not now.turns and not now.log and now.audio_bytes_in == 0 and now.closed_at is None
    assert len(other.turns) == 1 and monitor.trace_ids == {"phone-b": ["trace-where is the bag"]}
    assert monitor.forget("phone-a") == []


def test_traces_are_deleted_from_langfuse_best_effort(monkeypatch: pytest.MonkeyPatch) -> None:
    deleted: list[list[str]] = []
    fake = SimpleNamespace(
        flush=lambda: None,
        api=SimpleNamespace(trace=SimpleNamespace(delete_multiple=lambda trace_ids: deleted.append(list(trace_ids)))),
    )
    monkeypatch.setattr(tracing, "get_tracer", lambda: fake)
    assert tracing.delete_traces(["t1", "t2"]) == 2 and deleted == [["t1", "t2"]]

    def down(trace_ids: list[str]) -> None:
        raise ConnectionError("langfuse is down")

    fake.api.trace.delete_multiple = down
    assert tracing.delete_traces(["t3"]) == 0  # logged, never raised
    monkeypatch.setattr(tracing, "get_tracer", lambda: None)
    assert tracing.delete_traces(["t4"]) == 0 and tracing.current_trace_id() is None


async def test_a_stopped_recording_has_its_faces_blurred_once(tmp_path: Path) -> None:
    rgb = tmp_path / "rgb"
    rgb.mkdir()
    rng = np.random.default_rng(0)
    picture = rng.integers(0, 255, (120, 160, 3), dtype=np.uint8)
    for name in ("1.000000.jpg", "2.000000.jpg"):
        (rgb / name).write_bytes(cv2.imencode(".jpg", picture)[1].tobytes())
    before = (rgb / "1.000000.jpg").read_bytes()
    asked: list[int] = []

    async def faces(jpeg: bytes) -> list[Any]:
        asked.append(len(jpeg))
        return [SimpleNamespace(box=(40.0, 30.0, 100.0, 90.0))] if len(asked) == 1 else []

    assert await blur_recording(tmp_path, faces) == (2, 1)
    assert (rgb / "1.000000.jpg").read_bytes() != before
    assert (tmp_path / DONE).read_text().split() == ["1.000000.jpg", "2.000000.jpg"]
    (rgb / "3.000000.jpg").write_bytes(before)  # the recording resumed after a reconnect
    assert await blur_recording(tmp_path, faces) == (1, 0) and len(asked) == 3
