"""The Ask package: language, sentences, the find_object tool, the LLM client and the session."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
import json
from typing import Any

import httpx
import pytest

from basir.ask import AskSession, LLMClient, LLMError, NoMemoryYet
from basir.ask.language import answer_language, pick_lang, script_lang, with_answer_line
from basir.ask.llm import Finished, TextDelta, ToolCall
from basir.ask.prompts import system_prompt
from basir.ask.sentences import SentenceBuffer
from basir.ask.session import FOLLOW_UP, LOOKING, NO_LLM
from basir.ask.speech import SpokenAudio
from basir.ask.tools import FindResult, Sighting, asks_location, asks_where, run_tool

pytestmark = pytest.mark.anyio  # async tests run on AnyIO's pytest plugin (installed with anyio)


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


# --- language --------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "lang"),
    [
        ("Where is my water bottle?", "en"),
        ("وين زجاجة المية؟", "ar"),
        ("فين الـ charger بتاعي؟", "ar"),  # mostly Arabic letters
        ("Où sont mes clés ?", None),  # French: not one of the two
        ("", None),
        ("123?", None),
    ],
)
def test_answer_language(text: str, lang: str | None) -> None:
    assert answer_language(text) == lang


def test_script_lang_picks_the_voice_by_letters() -> None:
    assert script_lang("It is on the desk.") == "en"
    assert script_lang("إنها على المكتب.") == "ar"
    assert script_lang("12:30") == "en"  # no Arabic letters: the English voice reads digits


def test_pick_lang_prefers_the_hint_then_the_script_then_the_default() -> None:
    assert pick_lang("where are my keys", "ar") == "ar"  # the user pinned Arabic, or Whisper heard it
    assert pick_lang("وين مفاتيحي", None) == "ar"
    assert pick_lang("¿Dónde?", None, default="ar") == "ar"
    assert pick_lang("¿Dónde?", "fr") == "en"  # an unknown hint is ignored


def test_answer_line_closes_the_question() -> None:
    assert with_answer_line("وين مفاتيحي؟", "ar").endswith("أجب باللغة العربية.")
    assert with_answer_line("Where are my keys?", "en").endswith("Answer in English.")


def test_system_prompts_exist_for_both_languages() -> None:
    assert "find_object" in system_prompt("en") and "find_object" in system_prompt("ar")
    assert system_prompt("fr") == system_prompt("en")


# --- sentences -------------------------------------------------------------------------------


def test_sentence_buffer_releases_whole_sentences() -> None:
    buffer = SentenceBuffer()
    assert buffer.feed("I have not seen your water ") == []
    assert buffer.feed("bottle yet. Walk around with ") == ["I have not seen your water bottle yet."]
    assert buffer.feed("the phone streaming") == []
    assert buffer.flush() == "Walk around with the phone streaming"
    assert buffer.flush() == ""


def test_sentence_buffer_splits_arabic_and_keeps_short_ones_together() -> None:
    buffer = SentenceBuffer()
    assert buffer.feed("نعم. لم أرَ زجاجة الماء بعد؟ ") == ["نعم. لم أرَ زجاجة الماء بعد؟"]
    assert buffer.feed("Version 3.5 is out. ") == []  # "3.5" is not a sentence end, and the rest is short


# --- the tool --------------------------------------------------------------------------------


async def test_no_memory_yet_says_so() -> None:
    result = await run_tool("find_object", '{"phrase": "water bottle"}', NoMemoryYet())
    assert (result.phrase, result.status, result.sightings) == ("water bottle", "no_memory", [])


async def test_bad_tool_calls_become_readable_answers() -> None:
    locator = NoMemoryYet()
    assert (await run_tool("delete_everything", "{}", locator)).status == "error"
    assert (await run_tool("find_object", "{not json", locator)).status == "error"
    assert (await run_tool("find_object", '{"phrase": "  "}', locator)).status == "error"


async def test_tool_passes_a_positive_time_window_only() -> None:
    seen: list[tuple[str, float | None, str | None]] = []

    class Spy:
        async def find(
            self,
            phrase: str,
            since_minutes: float | None = None,
            phrase_en: str | None = None,
            from_device: str | None = None,
        ) -> FindResult:
            seen.append((phrase, since_minutes, phrase_en))
            return FindResult(phrase, "found", "ok", [Sighting(42.0, "realme-14", "kf-1", 0.9)])

    await run_tool("find_object", {"phrase": "مفاتيح", "phrase_en": "keys", "since_minutes": 30}, Spy())
    await run_tool("find_object", {"phrase": "keys", "since_minutes": -5}, Spy())
    assert seen == [("مفاتيح", 30.0, "keys"), ("keys", None, None)]


def test_find_result_json_keeps_arabic_readable() -> None:
    payload = json.loads(FindResult("مفاتيح", "no_memory", "x").to_json())
    assert payload["phrase"] == "مفاتيح" and "مفاتيح" in FindResult("مفاتيح", "no_memory", "x").to_json()


def test_the_model_reads_when_and_where_not_ids_or_boxes() -> None:
    sighting = Sighting(130.0, "realme-14", "kf-1", 0.9, seen="2 minutes ago", det_score=0.6, box=[1.0, 2.0, 3.0, 4.0])
    payload = json.loads(FindResult("keys", "found", "ok", [sighting]).to_json())
    assert payload["sightings"] == [
        {"seen": "2 minutes ago", "seen_seconds_ago": 130.0, "device": "realme-14", "score": 0.9}
    ]


def test_find_object_asks_for_the_english_name_too() -> None:
    from basir.ask.tools import FIND_OBJECT

    assert FIND_OBJECT["function"]["parameters"]["required"] == ["phrase", "phrase_en"]


@pytest.mark.parametrize(
    ("seconds", "text"),
    [
        (3, "just now"),
        (45, "45 seconds ago"),
        (60, "1 minute ago"),
        (200, "3 minutes ago"),
        (7300, "2 hours ago"),
        (90000, "1 day ago"),
    ],
)
def test_ages_read_naturally(seconds: float, text: str) -> None:
    from basir.ask.tools import describe_age

    assert describe_age(seconds) == text


async def test_a_found_object_sends_a_sighting_with_its_image() -> None:
    class Found:
        async def find(
            self,
            phrase: str,
            since_minutes: float | None = None,
            phrase_en: str | None = None,
            from_device: str | None = None,
        ) -> FindResult:
            return FindResult(
                phrase,
                "found",
                "ok",
                [Sighting(130.0, "realme-14", "kf-1", 0.9, seen="2 minutes ago", box=[1, 2, 3, 4])],
                phrase_en=phrase_en or "",
            )

    llm = ScriptedLLM(
        [ToolCall("c1", "find_object", '{"phrase": "keys", "phrase_en": "keys"}'), Finished("tool_calls")],
        [TextDelta("On the desk."), Finished("stop")],
    )
    sent: list[Any] = []

    async def send(event: Any) -> None:
        sent.append(event)

    session = AskSession(
        llm, Found(), send, sighting_url=lambda s, phrase: f"/memory/sighting.jpg?k={s.keyframe_id}&p={phrase}"
    )
    await session.ask("where are my keys")
    await session.wait()
    sighting = next(e for e in sent if isinstance(e, dict) and e["type"] == "sighting")
    assert sighting == {
        "type": "sighting",
        "phrase": "keys",
        "phrase_en": "keys",  # the robot screen's "take me there" asks for this (docs/61)
        "seen": "2 minutes ago",
        "seen_s_ago": 130.0,
        "device": "realme-14",
        "keyframe_id": "kf-1",
        "image": "/memory/sighting.jpg?k=kf-1&p=keys&c=1",  # docs/56: the object zoomed in
        "image_full": "/memory/sighting.jpg?k=kf-1&p=keys",
    }


# --- the LLM client --------------------------------------------------------------------------


def _sse(*chunks: dict[str, Any]) -> bytes:
    lines = [f"data: {json.dumps(c)}\n\n" for c in chunks] + ["data: [DONE]\n\n"]
    return "".join(lines).encode()


def _delta(**delta: Any) -> dict[str, Any]:
    return {"choices": [{"index": 0, "delta": delta, "finish_reason": None}]}


def _client(handler: Any) -> LLMClient:
    return LLMClient("http://llm.test", transport=httpx.MockTransport(handler))


async def _events(client: LLMClient, tools: list[dict[str, Any]] | None = None) -> list[Any]:
    return [e async for e in client.stream([{"role": "user", "content": "hi"}], tools)]


async def test_llm_streams_text_and_turns_thinking_off() -> None:
    bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        body = _sse(_delta(role="assistant"), _delta(content="Not "), _delta(content="yet."))
        return httpx.Response(200, content=body, headers={"content-type": "text/event-stream"})

    events = await _events(_client(handler))
    assert events == [TextDelta("Not "), TextDelta("yet."), Finished("stop")]
    assert bodies[0]["chat_template_kwargs"] == {"enable_thinking": False} and bodies[0]["stream"] is True
    assert "tools" not in bodies[0]


async def test_llm_assembles_a_tool_call_streamed_in_pieces() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert json.loads(request.content)["tools"][0]["function"]["name"] == "find_object"
        call = {"index": 0, "id": "call_1", "type": "function", "function": {"name": "find_object", "arguments": ""}}
        body = _sse(
            _delta(tool_calls=[call]),
            _delta(tool_calls=[{"index": 0, "function": {"arguments": '{"phrase": "wat'}}]),
            _delta(tool_calls=[{"index": 0, "function": {"arguments": 'er bottle"}'}}]),
            {"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]},
        )
        return httpx.Response(200, content=body)

    events = await _events(_client(handler), tools=[{"type": "function", "function": {"name": "find_object"}}])
    assert events == [ToolCall("call_1", "find_object", '{"phrase": "water bottle"}'), Finished("tool_calls")]


async def test_llm_errors_are_llm_errors() -> None:
    with pytest.raises(LLMError, match="503"):
        await _events(_client(lambda r: httpx.Response(503, text="Loading model")))

    def down(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    with pytest.raises(LLMError, match="not reachable"):
        await _events(_client(down))
    assert not await _client(down).health()


# --- the session -----------------------------------------------------------------------------


class ScriptedLLM:
    """Plays back one scripted list of events per call, and records the messages it was sent."""

    def __init__(self, *rounds: list[Any], delay: float = 0.0) -> None:
        self.rounds = list(rounds)
        self.calls: list[tuple[list[dict[str, Any]], Any]] = []
        self.choices: list[str] = []
        self.delay = delay

    async def stream(
        self, messages: list[dict[str, Any]], tools: Any = None, tool_choice: str = "auto"
    ) -> AsyncIterator[Any]:
        self.calls.append(([dict(m) for m in messages], tools))
        self.choices.append(tool_choice)
        for event in self.rounds.pop(0) if self.rounds else [Finished("stop")]:
            if self.delay:
                await asyncio.sleep(self.delay)
            yield event


class FakeSpeaker:
    def __init__(self) -> None:
        self.spoken: list[tuple[str, str | None]] = []

    @asynccontextmanager
    async def speak(self, text: str, voice: str | None = None, lang: str | None = None, speed: float = 1.0):  # type: ignore[no-untyped-def]
        self.spoken.append((text, lang))

        async def chunks() -> AsyncIterator[bytes]:
            yield b"\x01\x00\x02"  # an odd byte count: the last byte waits for the next chunk
            yield b"\x00"

        yield SpokenAudio(22050, voice or "piper-en-lessac", chunks())


def _session(llm: Any, speaker: Any = None, **kwargs: Any) -> tuple[AskSession, list[Any]]:
    sent: list[Any] = []

    async def send(event: Any) -> None:
        sent.append(event)

    return AskSession(llm, NoMemoryYet(), send, speaker=speaker, **kwargs), sent


def _types(sent: list[Any]) -> list[str]:
    return ["<pcm>" if isinstance(e, bytes) else e["type"] for e in sent]


async def test_a_turn_calls_the_tool_then_answers_and_speaks() -> None:
    llm = ScriptedLLM(
        [ToolCall("c1", "find_object", '{"phrase": "water bottle"}'), Finished("tool_calls")],
        [
            TextDelta("I have not seen your water bottle yet. "),
            TextDelta("Walk around with the phone."),
            Finished("stop"),
        ],
    )
    speaker = FakeSpeaker()
    session, sent = _session(llm, speaker)
    await session.ask("Where is my water bottle?")
    await session.wait()

    types = _types(sent)
    # The text is done before the last sentence has been spoken; turn_end waits for the voice.
    assert types[:4] == ["user", "searching", "tool", "delta"] and types[-1] == "turn_end"
    assert sent[1] == {"type": "searching", "name": "find_object", "phrase": "water bottle"}
    # "Let me look." is spoken while the search runs: 3 sentences heard, 2 in the answer text.
    assert types.count("audio") == 3 and types.count("done") == 1
    assert sent[2] == {"type": "tool", "name": "find_object", "phrase": "water bottle", "status": "no_memory"}
    assert [b for b in sent if isinstance(b, bytes)] == [b"\x01\x00", b"\x02\x00"] * 3  # whole samples only
    assert speaker.spoken[0] == ("Let me look.", "en") and [lang for _, lang in speaker.spoken] == ["en"] * 3
    done = next(m for m in sent if isinstance(m, dict) and m.get("type") == "done")
    assert "Let me look" not in done["text"]
    # The second call saw the tool's answer, and offered the tool again.
    messages, tools = llm.calls[1]
    assert messages[-1]["role"] == "tool" and json.loads(messages[-1]["content"])["status"] == "no_memory"
    assert messages[-2]["tool_calls"][0]["function"]["name"] == "find_object" and tools


async def test_an_arabic_question_gets_the_arabic_prompt_and_answer_line() -> None:
    llm = ScriptedLLM([TextDelta("لم أرَ زجاجة الماء بعد."), Finished("stop")])
    session, sent = _session(llm)
    await session.ask("وين زجاجة المية؟")
    await session.wait()
    messages, _ = llm.calls[0]
    assert messages[0]["content"] == system_prompt("ar")
    assert messages[-1]["content"].endswith("أجب باللغة العربية.")
    assert sent[-2] == {"type": "done", "text": "لم أرَ زجاجة الماء بعد.", "lang": "ar"}
    assert "<pcm>" not in _types(sent)  # no speaker: text only


async def test_tool_rounds_are_capped() -> None:
    loop = [ToolCall("c", "find_object", '{"phrase": "keys"}'), Finished("tool_calls")]
    llm = ScriptedLLM(loop, loop, [TextDelta("Nothing yet."), Finished("stop")])
    session, sent = _session(llm)
    await session.ask("where are my keys")
    await session.wait()
    assert [tools is not None for _, tools in llm.calls] == [True, True, False]  # the last call gets no tools
    assert sent[-2]["text"] == "Nothing yet."


def _slow_answer(text: str = "I have not seen your bag yet please walk around ") -> ScriptedLLM:
    return ScriptedLLM([TextDelta(w + " ") for w in text.split() * 20] + [Finished("stop")], delay=0.01)


def _transcript(*steps: dict[str, Any] | float) -> Any:
    """A fake transcript: events, with numbers meaning "wait this long"."""

    class Transcript:
        async def events(self) -> AsyncIterator[dict[str, Any]]:
            for step in steps:
                if isinstance(step, float):
                    await asyncio.sleep(step)
                else:
                    yield step

    return Transcript()


async def test_talking_over_an_answer_with_new_words_interrupts_it() -> None:
    session, sent = _session(_slow_answer())
    await session.listen(
        _transcript(
            {"type": "final", "text": "where is my bag", "lang": "en"},
            0.1,
            {"type": "speech_start"},
            {"type": "partial", "text": "what time is it"},
        )
    )
    assert "interrupted" in _types(sent) and "done" not in _types(sent)
    assert not session.busy
    assert session.history == []  # an interrupted answer is not remembered


async def test_a_noise_alone_does_not_interrupt() -> None:
    session, sent = _session(ScriptedLLM([TextDelta("Not yet."), Finished("stop")], delay=0.05))
    await session.listen(
        _transcript({"type": "final", "text": "where is my bag", "lang": "en"}, 0.02, {"type": "speech_start"})
    )
    await session.wait()
    assert "interrupted" not in _types(sent) and "done" in _types(sent)


async def test_the_answers_own_echo_is_ignored() -> None:
    session, sent = _session(_slow_answer())
    await session.listen(
        _transcript(
            {"type": "final", "text": "where is my bag", "lang": "en"},
            0.15,
            {"type": "partial", "text": "I have not seen"},  # the phone hearing its own speaker
            {"type": "final", "text": "I have not seen your bag yet.", "lang": "en"},
        )
    )
    assert "interrupted" not in _types(sent)
    assert {"type": "echo", "text": "I have not seen your bag yet."} in sent
    assert [e["text"] for e in sent if isinstance(e, dict) and e["type"] == "user"] == ["where is my bag"]
    await session.close()


async def test_a_new_question_replaces_the_answer() -> None:
    llm = _slow_answer()
    llm.rounds.append([TextDelta("It is ten."), Finished("stop")])
    session, sent = _session(llm)
    await session.listen(
        _transcript(
            {"type": "final", "text": "where is my bag", "lang": "en"},
            0.1,
            {"type": "final", "text": "what time is it", "lang": "en"},
        )
    )
    await session.wait()
    users = [e["text"] for e in sent if isinstance(e, dict) and e["type"] == "user"]
    assert users == ["where is my bag", "what time is it"] and "interrupted" in _types(sent)
    assert sent[-2] == {"type": "done", "text": "It is ten.", "lang": "en"}


async def test_talking_while_the_last_answer_still_plays_stops_the_audio() -> None:
    session, sent = _session(ScriptedLLM([TextDelta("I have not seen your bag."), Finished("stop")]))
    await session.ask("where is my bag")
    await session.wait()  # all sent; the phone may still be playing it
    await session.listen(
        _transcript(
            {"type": "partial", "text": "never mind thanks"}, {"type": "partial", "text": "never mind thanks a lot"}
        )
    )
    assert [e for e in sent if isinstance(e, dict) and e["type"] == "stop_audio"] == [{"type": "stop_audio"}]  # once


def test_words_ignore_case_punctuation_and_arabic_diacritics() -> None:
    from basir.ask.session import words

    assert words("Where's my BAG?") == ["where", "s", "my", "bag"]
    assert words("لَمْ أرَ المفاتيحَ.") == ["لم", "أر", "المفاتيح"]


async def test_history_lets_a_follow_up_make_sense() -> None:
    llm = ScriptedLLM([TextDelta("Not seen yet."), Finished("stop")], [TextDelta("Those neither."), Finished("stop")])
    session, _ = _session(llm)
    await session.ask("where is my bottle")
    await session.wait()
    await session.ask("and my keys?")
    await session.wait()
    roles = [m["role"] for m in llm.calls[1][0]]
    assert roles == ["system", "user", "assistant", "user"]


async def test_llm_down_is_reported_and_the_session_survives() -> None:
    class Down:
        async def stream(self, messages: Any, tools: Any = None, tool_choice: str = "auto") -> AsyncIterator[Any]:
            raise LLMError("not reachable")
            yield  # pragma: no cover

    speaker = FakeSpeaker()
    session, sent = _session(Down(), speaker)
    await session.ask("hello")
    await session.wait()
    error = next(m for m in sent if m["type"] == "error")
    assert "llm" in error["detail"]
    # docs/47: the user hears why there is no answer, in their language, instead of silence.
    done = next(m for m in sent if m["type"] == "done")
    assert (
        done["text"] == NO_LLM["en"]
        and [t for t, _ in speaker.spoken] == [NO_LLM["en"]]
        and sent[-1]["type"] == "turn_end"
    )
    await session.ask("وين المفاتيح؟")
    await session.wait()
    assert speaker.spoken[-1][0] == NO_LLM["ar"]


async def test_config_pins_the_language_and_mutes() -> None:
    llm = ScriptedLLM([TextDelta("Answer in Arabic please."), Finished("stop")])
    speaker = FakeSpeaker()
    session, sent = _session(llm, speaker)
    session.configure({"lang": "ar", "muted": True})
    await session.ask("where are my keys?")
    await session.wait()
    assert llm.calls[0][0][0]["content"] == system_prompt("ar")
    assert speaker.spoken == [] and "<pcm>" not in _types(sent)


async def test_a_text_only_session_does_not_queue_the_looking_phrase() -> None:
    llm = ScriptedLLM(
        [ToolCall("c1", "find_object", '{"phrase": "keys"}'), Finished("tool_calls")],
        [TextDelta("I have not seen your keys."), Finished("stop")],
    )
    session, sent = _session(llm)  # no speaker
    await session.ask("Where are my keys?")
    await session.wait()
    assert "searching" in _types(sent) and "audio" not in _types(sent)
    assert session.history[-1]["content"] == "I have not seen your keys."


async def test_an_arabic_search_says_the_arabic_looking_phrase() -> None:
    llm = ScriptedLLM(
        [ToolCall("c1", "find_object", '{"phrase": "مفاتيح", "phrase_en": "keys"}'), Finished("tool_calls")],
        [TextDelta("لم أرَ مفاتيحك بعد."), Finished("stop")],
    )
    speaker = FakeSpeaker()
    session, _ = _session(llm, speaker)
    await session.ask("وين مفاتيحي؟")
    await session.wait()
    assert speaker.spoken[0] == (LOOKING["ar"], "ar")


@pytest.mark.parametrize(
    ("text", "where"),
    [
        ("Where is my water bottle?", True),
        ("where's the remote", True),
        ("Have you seen my keys?", True),
        ("وين الكرسي؟", True),
        ("فين الماوس؟", True),
        ("أين المفاتيح؟", True),
        ("شفت الريموت؟", True),
        ("Thank you!", False),
        ("What time is it?", False),
        ("شكراً", False),
    ],
)
def test_where_questions_are_recognised(text: str, where: bool) -> None:
    assert asks_where(text) is where


async def test_a_where_question_must_call_the_tool_and_small_talk_need_not() -> None:
    llm = ScriptedLLM(
        [ToolCall("c1", "find_object", '{"phrase": "الكرسي", "phrase_en": "chair"}'), Finished("tool_calls")],
        [TextDelta("لم أرَ الكرسي بعد."), Finished("stop")],
        [TextDelta("You are welcome."), Finished("stop")],
    )
    session, _ = _session(llm)
    await session.ask("وين الكرسي؟")
    await session.wait()
    await session.ask("Thank you!")
    await session.wait()
    assert llm.choices == ["required", "auto", "auto"]  # only the first round of a where-question


# Direction phrasings that matched nothing before 2026-12-10, so the model answered without searching.
@pytest.mark.parametrize(
    "text",
    [
        "Can you give me directions for my lamp?",
        "how do I get to the door",
        "which way is the bed",
        "Take me to the chair",
        "guide me to the lamp",
        "How can I get back to the sofa?",
        "Show me the way to the kitchen",
        "can you find my keys",
        "help me find my phone",
        "Is there a chair around here?",
        "lead me to the bed",
        "what's the path to the desk",
        "how do I get there?",
        "كيف أروح للباب",
        "ودّيني عند الكرسي",
        "الباب منين",
        "خدني للسرير",
        "دلني على المفاتيح",
        "ازاي اوصل للمكتب",
        "تلاقي الريموت؟",
        "لفين الشنطة",
        "الطريق للمطبخ",
    ],
)
def test_asking_the_way_counts_as_locating(text: str) -> None:
    assert asks_location(text)


@pytest.mark.parametrize(
    "text",
    ["how are you", "Can you hear me?", "tell me a joke", "is there anything else", "كيف حالك", "I want to sleep"],
)
def test_small_talk_is_not_locating(text: str) -> None:
    assert not asks_location(text)


async def test_asking_for_directions_must_search_again() -> None:
    llm = ScriptedLLM(
        [ToolCall("c1", "find_object", '{"phrase": "lamp", "phrase_en": "lamp"}'), Finished("tool_calls")],
        [TextDelta("It is two metres to your right."), Finished("stop")],
    )
    session, _ = _session(llm)
    await session.ask("Can you give me directions for my lamp?")
    await session.wait()
    assert llm.choices[0] == "required"


async def test_a_follow_up_that_names_no_object_means_the_last_one() -> None:
    llm = ScriptedLLM(
        [ToolCall("c1", "find_object", '{"phrase": "mug", "phrase_en": "mug"}'), Finished("tool_calls")],
        [TextDelta("Seen 5 seconds ago."), Finished("stop")],
        [ToolCall("c2", "find_object", '{"phrase": "mug", "phrase_en": "mug"}'), Finished("tool_calls")],
        [TextDelta("Two metres ahead."), Finished("stop")],
    )
    sent: list[Any] = []

    async def send(event: Any) -> None:
        sent.append(event)

    session = AskSession(llm, FoundLocator(), send)
    first = "Where is my mug?"
    await session.ask(first)
    await session.wait()
    assert FOLLOW_UP["en"].split("{")[0] not in llm.calls[0][0][-1]["content"]  # nothing searched before
    await session.ask("how do I get there?")
    await session.wait()
    question = llm.calls[2][0][-1]["content"]
    assert "how do I get there?" in question and "the mug from before" in question
    assert llm.choices[2] == "required"
    assert session.history[-2]["content"] == "how do I get there?"  # the hint is not kept in the history


# --- guidance hooks (Phase 4) -------------------------------------------------------------------


class FoundLocator:
    async def find(self, phrase: str, since_minutes: Any = None, phrase_en: Any = None, from_device: Any = None) -> Any:
        sighting = Sighting(5, "phone-a", "k1", 0.9, seen="5 seconds ago", position=[0, 0, 2], world="w")
        return FindResult(phrase, "found", "Seen.", [sighting], phrase_en="mug")


class RecordingGuide:
    def __init__(self) -> None:
        self.calls: list[tuple[str, Any]] = []

    def found(self, result: FindResult, session: AskSession) -> None:
        self.calls.append(("found", result.phrase_en))

    def stop(self, session: AskSession, why: str) -> None:
        self.calls.append(("stop", why))


async def test_a_found_answer_starts_guidance_and_a_new_question_stops_it() -> None:
    llm = ScriptedLLM(
        [ToolCall("c1", "find_object", '{"phrase": "mug"}'), Finished("tool_calls")],
        [TextDelta("It is ahead of you."), Finished("stop")],
        [TextDelta("Hello."), Finished("stop")],
    )
    guide = RecordingGuide()
    session, _ = _session(llm, guide=guide)
    session.locator = FoundLocator()
    await session.ask("where is my mug?")
    await session.wait()
    assert guide.calls == [("stop", "new question"), ("found", "mug")]
    await session.ask("hello")
    await session.wait()
    assert guide.calls[-1] == ("stop", "new question")
    await session.close()
    assert guide.calls[-1] == ("stop", "asker gone")
    result = await FoundLocator().find("mug")
    assert "phrase_en" not in json.loads(result.to_json())  # the model never reads it


async def test_say_speaks_a_line_after_the_answer_and_it_counts_as_an_echo() -> None:
    speaker = FakeSpeaker()
    session, sent = _session(_slow_answer("It is on the desk"), speaker)
    await session.ask("where is my bag?")
    session.say("Turn left, about 2.0 metres.", "en")  # while the answer is still being written
    await session.wait()
    for _ in range(50):
        await asyncio.sleep(0.01)
        if speaker.spoken[-1][0].startswith("Turn left"):
            break
    assert speaker.spoken[-1] == ("Turn left, about 2.0 metres.", "en")  # after every answer sentence
    assert session.is_echo("turn left about two metres") or session.is_echo("Turn left, about 2.0 metres.")
    muted, sent_muted = _session(ScriptedLLM())
    muted.say("Found it.")
    await asyncio.sleep(0.01)
    assert sent_muted == []  # text-only sessions get the event text, not a voice
    assert "<pcm>" in _types(sent)


class NoPictureLocator:
    async def find(self, phrase: str, since_minutes: Any = None, phrase_en: Any = None, from_device: Any = None) -> Any:
        sighting = Sighting(5, "phone-a", "", 0.9, seen="5 seconds ago")  # an object sighting, no keyframe
        return FindResult(phrase, "found", "Seen.", [sighting], phrase_en="lamp")


async def test_a_sighting_without_a_keyframe_gets_no_picture_link() -> None:
    llm = ScriptedLLM(
        [ToolCall("c1", "find_object", '{"phrase": "lamp", "phrase_en": "lamp"}'), Finished("tool_calls")],
        [TextDelta("Near the desk."), Finished("stop")],
    )
    sent: list[Any] = []

    async def send(event: Any) -> None:
        sent.append(event)

    session = AskSession(llm, NoPictureLocator(), send, sighting_url=lambda s, phrase: "/memory/sighting.jpg?k=")
    await session.ask("where is the lamp")
    await session.wait()
    sighting = next(e for e in sent if isinstance(e, dict) and e["type"] == "sighting")
    assert "image" not in sighting  # 2026-12-14: an empty keyframe id gave a link that failed with a 500
