"""The Ask services for real: the llm and speech containers of `scripts/stack.sh up --voice`.

    uv run pytest -m network tests/test_ask_live.py

Each test skips when its service is not running, so `-m network` still passes on a stack
started without --voice.
"""

from __future__ import annotations

import asyncio
import re
from typing import Any

import pytest

from basir.ask import LLMClient, NoMemoryYet, SpeechClient
from basir.ask.language import answer_language
from basir.ask.session import AskSession
from utilities.config import Settings

pytestmark = [pytest.mark.network, pytest.mark.anyio]


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
def settings(monkeypatch: pytest.MonkeyPatch) -> Settings:
    # The real env/.env, not the isolated test settings (this is about the running stack).
    monkeypatch.delenv("ENV_FILE", raising=False)
    return Settings()


@pytest.fixture
async def llm(settings: Settings) -> LLMClient:
    client = LLMClient(settings.llm_url, settings.llm_model, timeout_s=120)
    if not await client.health():
        pytest.skip(f"no LLM at {settings.llm_url} (scripts/stack.sh up --voice)")
    return client


@pytest.fixture
async def speech(settings: Settings) -> SpeechClient:
    client = SpeechClient(settings.speech_url, timeout_s=120)
    for _ in range(60):  # models may still be loading right after `up`
        status = (await client.health()).get("status")
        if status == "ready":
            return client
        if status in ("down", "error"):
            break
        await asyncio.sleep(5)
    pytest.skip(f"speech service at {settings.speech_url} is not ready (scripts/stack.sh up --voice)")


async def _ask(llm: LLMClient, question: str) -> list[dict[str, Any]]:
    sent: list[dict[str, Any]] = []

    async def send(event: Any) -> None:
        if isinstance(event, dict):
            sent.append(event)

    session = AskSession(llm, NoMemoryYet(), send)
    await session.ask(question)
    await asyncio.wait_for(session.wait(), 120)
    return sent


@pytest.mark.parametrize(("question", "lang"), [("Where is my water bottle?", "en"), ("وين زجاجة المية؟", "ar")])
async def test_gemma_calls_find_object_and_answers_in_the_question_language(
    llm: LLMClient, question: str, lang: str
) -> None:
    events = await _ask(llm, question)
    assert not [e for e in events if e["type"] == "error"], events
    tools = [e for e in events if e["type"] == "tool"]
    assert tools and tools[0]["status"] == "no_memory", events
    answer = next(e for e in events if e["type"] == "done")["text"]
    assert answer and answer_language(answer) == lang, answer


# Direction phrasings: before 2026-12-10 none of these forced the search, and Gemma answered
# "I do not have directions for the lamp" without calling the tool.
@pytest.mark.parametrize(
    "question",
    [
        "Can you give me directions for my lamp?",
        "How do I get to the door?",
        "Take me to the chair.",
        "كيف أروح للباب؟",
        "ودّيني عند الكرسي",
        "الريموت منين؟",
    ],
)
async def test_gemma_searches_when_asked_the_way(llm: LLMClient, question: str) -> None:
    events = await _ask(llm, question)
    tools = [e for e in events if e["type"] == "tool"]
    assert tools and tools[0]["name"] == "find_object", events


@pytest.mark.parametrize(
    ("text", "lang", "words"),
    [
        ("The water bottle is on the kitchen table.", "en", {"water", "bottle", "kitchen", "table"}),
        ("زجاجة الماء على طاولة المطبخ.", "ar", {"زجاجة", "الماء", "طاولة", "المطبخ"}),
    ],
)
async def test_speech_round_trip(speech: SpeechClient, text: str, lang: str, words: set[str]) -> None:
    """Speak a sentence, play it into /stt at 16 kHz, and get the same words back in the same language."""
    async with speech.speak(text, lang=lang) as audio:
        pcm = b"".join([chunk async for chunk in audio.chunks])
        rate = audio.sample_rate
    assert len(pcm) > rate  # at least half a second of audio
    samples = _resample_pcm16(pcm, rate, 16000)
    async with speech.transcribe(lang) as transcript:
        for start in range(0, len(samples), 3200):  # 100 ms frames, as a browser sends them
            await transcript.send_audio(samples[start : start + 3200])
        await transcript.send_audio(b"\x00\x00" * 16000)  # a second of silence ends the utterance
        await transcript.end()
        final = None
        async for event in transcript.events():
            if event.get("type") == "final":
                final = event
                break
    assert final is not None and final.get("lang") == lang, final
    heard = set(re.findall(r"\w+", final["text"].lower()))
    assert len(words & heard) >= len(words) - 1, (final["text"], words)


def _resample_pcm16(pcm: bytes, rate_in: int, rate_out: int) -> bytes:
    import numpy as np

    x = np.frombuffer(pcm, dtype="<i2").astype(np.float32)
    t = np.arange(0, len(x) * rate_out / rate_in) * rate_in / rate_out
    return np.interp(t, np.arange(len(x)), x).astype("<i2").tobytes()
