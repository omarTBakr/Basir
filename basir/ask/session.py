"""One Ask conversation: questions in (spoken or typed), answers streamed back as text and speech.

Ported from notebookllm-minus's `VoiceSession`, with Basir's own answer path: the LLM with the
`find_object` tool instead of a notebook's RAG.

What the client receives, in order, for one turn (JSON objects; audio as binary PCM):

    {"type": "user", "text", "lang"}                    the question (a final transcript or typed)
    {"type": "tool", "name", "phrase", "status"}        each find_object call and its outcome
    {"type": "delta", "text"}                           the answer as it is written
    {"type": "audio", "sample_rate", "text"} + bytes…   each spoken sentence, then its PCM
    {"type": "done", "text", "lang"}                    the whole answer
    {"type": "turn_end"}                                the last sentence has been sent

and, between turns, the transcript's `speech_start` / `partial` / `discarded` / `error` events.

Barge-in: the microphone stays open while an answer is spoken, so the user can talk over it.
`speech_start` alone does not interrupt (the phone's own speaker can trigger the voice detector);
the client only lowers the answer's volume. The turn is cancelled when Whisper's transcript has
real words that are not the answer being spoken: a partial of at least `BARGE_IN_WORDS` new words,
or a final utterance (which then becomes the next question). A transcript that mostly repeats the
answer is the speaker's echo: it is dropped and reported as `{"type": "echo", "text"}`.
An `interrupt` message cancels a turn at once. Either way the client gets `{"type": "interrupted"}`
and drops the audio it holds.

`trace(kind, **data)`, when given, receives everything the Console's Conversations monitor
shows (`basir.ask.monitor.Conversation.record`): the turn, each LLM request's messages, tool
arguments and results, timings, each spoken sentence and its audio.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import suppress
from dataclasses import asdict, replace
import json
import logging
import re
import time
from typing import Any, Protocol

from basir.api.metrics import ASK_ANSWER_AUDIO, ASK_FIRST_AUDIO, ASK_FIRST_TOKEN, ASK_QUESTIONS, ASK_TOOL_CALLS
from basir.ask.language import LANGS, pick_lang, script_lang, with_answer_line
from basir.ask.llm import ChatLLM, Finished, LLMError, TextDelta, ToolCall
from basir.ask.prompts import served_prompt
from basir.ask.sentences import SentenceBuffer
from basir.ask.speech import SpeechUnavailable, SpokenAudio
from basir.ask.tools import (
    PEOPLE_TOOL_NAMES,
    PEOPLE_TOOLS,
    TEACH_TOOL_NAMES,
    TEACH_TOOLS,
    TOOLS,
    WRONG_OBJECT,
    FindResult,
    Locator,
    People,
    Sighting,
    Teach,
    asks_location,
    asks_object,
    asks_people,
    asks_self,
    follows_up,
    names_self,
    run_people_tool,
    run_teach_tool,
    run_tool,
    says_wrong_object,
)
from basir.prompts import PROMPTS, fill, served
from utilities.tracing import Prompt, current_trace_id, generation, observe

logger = logging.getLogger("basir.ask")

Send = Callable[[dict[str, Any] | bytes], Awaitable[None]]
Trace = Callable[..., None]


def _prompt_parts(lang: str) -> dict[str, Prompt]:
    """Every Ask prompt part in `lang`, as served (Langfuse's production version, cached; else the code's)."""
    parts = {name: served(name, lang) for name in PROMPTS if name != "picture-check"}
    parts["ask-system"] = served_prompt(lang)
    return parts


async def _owner_profile(people: Any, device: str | None) -> tuple[bool, str | None] | None:
    """(the owner's face is learnt, their name), or None for a People without owners (tests' fakes)."""
    profile = getattr(people, "owner_profile", None)
    if device is None or profile is None:
        return None
    try:
        known, name = await profile(device)
    except Exception:  # the store is down: answer without it
        logger.debug("Owner profile of %s unavailable", device, exc_info=True)
        return None
    return bool(known), name


def _name_pending(people: Any, device: str) -> bool:
    check = getattr(people, "name_pending", None)
    return bool(check(device)) if check is not None else False


def _no_trace(kind: str, **data: Any) -> None:
    pass


FOLLOW_WINDOW_S = 180.0  # docs/52: a follow-up or "that's not it" refers to a search at most this old
# docs/52: an answer that says it did not look, from a round that called no tool (2026-12-14: "I haven't checked
# where the bed is"): the turn gets one more round, with the search required.
_DIDNT_LOOK = re.compile(
    r"\b(have ?n[o']t (checked|looked|searched|seen)|have not (checked|looked|searched)|did ?n[o']t (check|look|search)"
    r"|can ?n[o']?t see|cannot see|don'?t know where|not sure where|no information (about|on) where"
    r"|don'?t have (any )?(information|directions|location))\b"
    r"|لم أبحث|ما بحثت|مابحثتش|ما دورت|لم أر|ما شفت|ما شفتش|مش شايف|لا أعرف أين|معرفش فين|ما أعرف وين|ما بعرف وين",
    re.IGNORECASE,
)
GUARD_NOTE = "(Do not answer that you have not checked: call find_object now and answer from what it returns.)"


def didnt_look(text: str) -> bool:
    """True when an answer says Basir has not looked for, or cannot see, the thing asked about."""
    return bool(_DIDNT_LOOK.search(text or ""))


def names_known(text: str, nouns: list[str]) -> bool:
    """True when a question names one of the catalogue's objects ("is the bed near the door?")."""
    words = set(re.findall(r"[a-z]+", (text or "").lower()))
    words |= {w[:-1] for w in words if w.endswith("s")}
    return "?" in (text or "") and any(n and all(w in words for w in n.split()) for n in nouns)


MAX_TOOL_ROUNDS = 2  # find_object, then the answer; a model that keeps calling tools is cut off
# Spoken while the memory search runs (~1.5 s), so the user hears Basir about a second after asking.
LOOKING = {"en": "Let me look.", "ar": "لحظة، أبحث."}
# docs/47: said out loud when no LLM answers (the cloud and the local fallback both failed), so a blind user is not
# left in silence.
NO_LLM = {
    "en": "Sorry, I can't answer right now: I can't reach the internet or my local model.",
    "ar": "آسف، لا أستطيع الإجابة الآن: لا أصل إلى الإنترنت ولا إلى نموذجي المحلي.",
}
# Added to a locating question once an object was searched for, so "how do I get there?" or «ودّيني هناك»
# searches for the object of the earlier answer instead of a movement word ("get-to", 2026-12-10 walk).
FOLLOW_UP = {
    "en": "(If this question names no object, it means the {obj} from before.)",
    "ar": "(إذا لم يذكر هذا السؤال شيئاً، فالمقصود: {obj} من السؤال السابق.)",
}


def _summary(result: FindResult) -> str:
    """The last search in a few English words, for the "Last search" line (docs/52)."""
    parts = [f"{result.phrase_en or result.phrase}: {result.status}"]
    top = result.sightings[0] if result.sightings else None
    if top is not None:
        parts.append(f"seen {top.seen}" if top.seen else "")
        parts.append(top.directions or "")
    if result.checked:
        parts.append(f"checked {result.checked}")
    if len(result.sightings) > 1:
        parts.append(f"{len(result.sightings) - 1} other place(s)")
    return "; ".join(p for p in parts if p)


class Filler(str):
    """A spoken-only sentence: not part of the answer text, the history or the answer-audio timing."""


def _phrase(arguments: str, key: str = "phrase") -> str:
    try:
        value = json.loads(arguments or "{}").get(key, "")
    except (ValueError, AttributeError):
        return ""
    return value if isinstance(value, str) else ""


HISTORY_TURNS = 4  # earlier question/answer pairs kept, so "and my keys?" makes sense
BARGE_IN_WORDS = 2  # new words in a partial transcript that interrupt an answer
ECHO_OVERLAP = 0.6  # a transcript whose words are mostly in the answer is the speaker's echo
ECHO_WINDOW_S = 20.0  # the phone may still be playing an answer this long after it was all sent
WORD = re.compile(r"\w+", re.UNICODE)


def words(text: str) -> list[str]:
    """Lower-case words, Arabic or Latin, without punctuation or Arabic diacritics."""
    return WORD.findall(re.sub(r"[\u064B-\u0652\u0640]", "", text.lower()))


class Speaker(Protocol):
    """What the session needs from the speech service: speak one sentence."""

    def speak(
        self, text: str, voice: str | None = None, lang: str | None = None, speed: float = 1.0
    ) -> Any: ...  # an async context manager yielding `SpokenAudio`


class TranscriptEvents(Protocol):
    def events(self) -> AsyncIterator[dict[str, Any]]: ...


class Guide(Protocol):
    """What the session tells live guidance (the Console's `basir.guidance` wiring)."""

    def found(self, result: FindResult, session: AskSession) -> None: ...

    def stop(self, session: AskSession, why: str) -> None: ...


class AskSession:
    def __init__(
        self,
        llm: ChatLLM,
        locator: Locator,
        send: Send,
        speaker: Speaker | None = None,
        lang: str | None = None,
        voices: dict[str, str] | None = None,
        default_lang: str = "en",
        mode: str = "voice",
        trace: Trace | None = None,
        sighting_url: Callable[[Sighting, str], str] | None = None,
        device: str | None = None,
        on_sighting: Callable[[Sighting, str], None] | None = None,
        guide: Guide | None = None,
        people: People | None = None,
        teach: Teach | None = None,
    ) -> None:
        self.llm = llm
        self.people = people if device is not None else None  # docs/41: only a phone's session knows faces
        self.teach = teach if device is not None else None  # docs/42: objects Basir is not sure about
        self.guide = guide  # live guidance to what was found (basir.guidance)
        self.device = device  # the asking phone: directions are given from its current pose
        self.on_sighting = on_sighting  # e.g. put a marker in the 3D map
        self.sighting_url = sighting_url  # signs the image URL sent with a "sighting" event
        self.locator = locator
        self.send = send
        self.speaker = speaker
        self.lang = lang if lang in LANGS else None  # None: follow each question's language
        self.voices = {k: v for k, v in (voices or {}).items() if k in LANGS and v}
        self.default_lang = default_lang if default_lang in LANGS else "en"
        self.mode = mode  # "voice" or "text", for metrics
        self.muted = speaker is None
        self.history: list[dict[str, Any]] = []
        self.trace: Trace = trace or _no_trace
        self.answer_so_far = ""  # of the latest turn: what an echo would repeat
        self.last_object = ""  # English name of the latest object searched for (FOLLOW_UP)
        self.last_find: tuple[FindResult, float] | None = None  # docs/52: the latest found answer, and when
        self._turn_ended: float | None = None  # perf_counter when the latest turn's audio was all sent
        self._turn: asyncio.Task[None] | None = None
        self.turn_lang = self.default_lang
        self._lines: set[asyncio.Task[None]] = set()  # guidance lines being spoken
        self._say_lock = asyncio.Lock()

    # --- settings from the client ----------------------------------------------------------

    def configure(self, message: dict[str, Any]) -> None:
        """A `config` message: any of `lang` ("auto", "ar", "en") and `muted`."""
        if "lang" in message:
            self.lang = message["lang"] if message["lang"] in LANGS else None
        if "muted" in message:
            self.muted = bool(message["muted"]) or self.speaker is None
        self.trace("config", lang=self.lang, muted=self.muted)

    # --- turns -----------------------------------------------------------------------------

    @property
    def busy(self) -> bool:
        return self._turn is not None and not self._turn.done()

    async def interrupt(self) -> None:
        """Stop the turn in progress, if any."""
        if self._turn is None or self._turn.done():
            return
        self._turn.cancel()
        with suppress(asyncio.CancelledError):
            await self._turn
        self._turn = None
        self.trace("interrupted")
        await self.send({"type": "interrupted"})

    async def ask(
        self, text: str, lang_hint: str | None = None, started: float | None = None, source: str = "typed"
    ) -> None:
        """Start a turn for *text* (`source` "voice" or "typed"); a turn already running is interrupted first."""
        await self.interrupt()
        if self.guide is not None:
            self.guide.stop(self, "new question")
        lang = pick_lang(text, self.lang or lang_hint, self.default_lang)
        self.turn_lang = lang
        started = started or time.perf_counter()
        self.trace("turn_start", text=text, lang=lang, source=source, t0=started)
        self.answer_so_far = ""
        self._turn = asyncio.create_task(self._run_turn(text, lang, started))

    async def wait(self) -> None:
        if self._turn is not None:
            with suppress(asyncio.CancelledError):
                await self._turn

    async def close(self) -> None:
        if self.guide is not None:
            self.guide.stop(self, "asker gone")
        for task in list(self._lines):
            task.cancel()
        if self.busy and self._turn is not None:
            self._turn.cancel()
            with suppress(asyncio.CancelledError):
                await self._turn

    @observe(name="ask.turn")
    async def _run_turn(self, text: str, lang: str, started: float) -> None:
        ASK_QUESTIONS.labels(lang, self.mode).inc()
        if (trace_id := current_trace_id()) is not None:  # docs/48: deleted when the phone's session ends
            self.trace("langfuse_trace", id=trace_id)
        await self.send({"type": "user", "text": text, "lang": lang})
        sentences: asyncio.Queue[str | None] = asyncio.Queue()
        speaker = asyncio.create_task(self._speak(sentences, started))
        answer = ""
        try:
            answer = await self._answer(text, lang, sentences, started)
            sentences.put_nowait(None)
            await self.send({"type": "done", "text": answer, "lang": lang})
            await speaker
            self._turn_ended = time.perf_counter()
            self.trace("turn_end", answer=answer)
            await self.send({"type": "turn_end"})
            self._remember(text, answer)
        except asyncio.CancelledError:
            raise
        except LLMError as e:
            logger.warning("Ask turn failed: %s", e)
            self.trace("turn_error", detail=f"llm: {e}")
            await self.send({"type": "error", "detail": "The language model is not answering. Is the llm service up?"})
            sorry = NO_LLM.get(lang, NO_LLM["en"])  # say why the answer stopped, not silence
            sentences.put_nowait(sorry)
            sentences.put_nowait(None)
            await self.send({"type": "done", "text": sorry, "lang": lang})
            await speaker
            await self.send({"type": "turn_end"})
        except Exception:  # one failed turn must not end the conversation
            logger.exception("Ask turn failed")
            self.trace("turn_error", detail="internal error (see the server log)")
            await self.send({"type": "error", "detail": "Internal server error"})
        finally:
            if not speaker.done():
                speaker.cancel()
                with suppress(asyncio.CancelledError):
                    await speaker

    async def _answer(self, text: str, lang: str, sentences: asyncio.Queue[str | None], started: float) -> str:
        """Run the LLM (and its tool calls) and feed finished sentences to the speaker; return the answer."""
        where = asks_location(text)
        recent = self.last_find is not None and time.time() - self.last_find[1] <= FOLLOW_WINDOW_S
        correcting = recent and says_wrong_object(text)  # docs/52: "no, that's not it"
        if not where and not correcting and not asks_people(text) and not asks_object(text):
            # docs/52: "how far is it?" after a find, or a question naming a known object, searches too
            where = (recent and follows_up(text)) or names_known(text, list(getattr(self.locator, "nouns", None) or []))
        question = text
        if where and self.last_object:
            question = f"{text}\n{FOLLOW_UP.get(lang, FOLLOW_UP['en']).format(obj=self.last_object)}"
        people = self.people
        pending = people is not None and self.device is not None and people.pending(self.device)
        about_people = people is not None and (asks_people(text) or pending)
        # docs/45: "call me Omar" answers like the name question; "who am I?" is answered from the prompt, no tool
        name_pending = (
            people is not None and self.device is not None and (_name_pending(people, self.device) or names_self(text))
        )
        about_people = (about_people and not asks_self(text)) or name_pending
        teach = self.teach
        object_pending = teach is not None and self.device is not None and teach.pending(self.device)
        about_object = teach is not None and (asks_object(text) or object_pending)
        # Every part of the prompt is a versioned Langfuse prompt (docs/45), served (cached) or the code's text.
        parts = await asyncio.to_thread(_prompt_parts, lang)
        if pending:  # Basir just asked who the person in view is: a bare name is the answer
            question = f"{question}\n{parts['hint-person-pending'].text}"
        if name_pending:  # Basir just asked the owner what to call them
            question = f"{question}\n{parts['hint-name-pending'].text}"
        if object_pending:  # Basir just asked what the object in view is
            question = f"{question}\n{parts['hint-object-pending'].text}"
        prompt = parts["ask-system"]
        system = prompt.text
        owner = None
        if people is not None:
            system += "\n" + parts["ask-people"].text
            owner = await _owner_profile(people, self.device)
            if owner is not None and owner[0]:  # the owner's face is learnt: Basir knows who is using the phone
                if owner[1]:
                    system += "\n" + fill(parts["ask-owner-known"], name=owner[1])
                else:
                    system += "\n" + parts["ask-owner-unknown"].text
        if teach is not None:
            system += "\n" + parts["ask-teach"].text
        if recent and self.last_find is not None:  # docs/52: what the last search found, for follow-ups
            found, at = self.last_find
            system += "\n" + fill(
                parts["hint-last-search"], age=f"{round(time.time() - at)} seconds", summary=_summary(found)
            )
        used = ["ask-system"]  # every part this turn used, with its version, in the trace
        used += ["ask-people"] if people is not None else []
        if people is not None and owner is not None and owner[0]:
            used += ["ask-owner-known" if owner[1] else "ask-owner-unknown"]
        used += ["ask-teach"] if teach is not None else []
        used += ["hint-last-search"] if recent else []
        used += [
            h
            for h, on in (
                ("hint-person-pending", pending),
                ("hint-name-pending", name_pending),
                ("hint-object-pending", object_pending),
            )
            if on
        ]
        all_tools = TOOLS + (PEOPLE_TOOLS if people is not None else []) + (TEACH_TOOLS if teach is not None else [])
        if recent:  # docs/52: a find to correct; first when the user corrects it (a forced call names the first tool)
            all_tools = [WRONG_OBJECT, *all_tools] if correcting else [*all_tools, WRONG_OBJECT]
        guarded = False  # docs/52: one extra round when an answer says it did not look
        force_next = False
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system},
            *self.history,
            {"role": "user", "content": with_answer_line(question, lang)},
        ]
        buffer = SentenceBuffer()
        answer = ""
        first_token = True
        looking = self.speaking and where  # a where-question will search: say so before the LLM even starts
        if looking:
            sentences.put_nowait(Filler(LOOKING.get(lang, LOOKING["en"])))
        for round_ in range(MAX_TOOL_ROUNDS + 1):
            calls: list[ToolCall] = []
            tools = all_tools if round_ < MAX_TOOL_ROUNDS else None
            self.trace(
                "llm_request",
                round=round_,
                prompt=prompt.label,
                prompts=[parts[n].label for n in used],
                tools=[str(t["function"]["name"]) for t in tools or []],
                messages=[dict(m) for m in messages],
            )
            # A locating question (where, seen, directions, take me to) must search: Gemma otherwise
            # sometimes only says it will, or answers from the history.
            locating = where or about_people or about_object or correcting
            choice = "required" if tools and ((round_ == 0 and locating) or force_next) else "auto"
            force_next = False
            said = len(answer)
            with generation(
                f"ask.llm.{round_}",
                model=getattr(self.llm, "model", "llm"),
                prompt=prompt,
                input=[dict(m) for m in messages],
                params={"tool_choice": choice},
            ) as recorded:
                async for event in self.llm.stream(messages, tools, choice):
                    if isinstance(event, TextDelta):
                        if first_token:
                            ASK_FIRST_TOKEN.observe(time.perf_counter() - started)
                            self.trace("first_token")
                            first_token = False
                        answer += event.text
                        self.answer_so_far = answer
                        self.trace("delta", text=event.text)
                        await self.send({"type": "delta", "text": event.text})
                        for sentence in buffer.feed(event.text):
                            sentences.put_nowait(sentence)
                    elif isinstance(event, ToolCall):
                        calls.append(event)
                    elif isinstance(event, Finished) and event.reason == "length":
                        logger.info("Ask answer hit the token cap")
                if recorded is not None:
                    tool_calls = [{"name": c.name, "arguments": c.arguments} for c in calls]
                    output: dict[str, Any] = {"text": answer[said:], "tool_calls": tool_calls}
                    if hasattr(self.llm, "answered_by"):  # docs/47: Claude, or the local fallback
                        output["answered_by"] = self.llm.answered_by
                    recorded.update(output=output)
            self.trace(  # docs/51: the review log keeps which model answered each round
                "llm_done",
                round=round_,
                tool_choice=choice,
                tool_calls=[c.name for c in calls],
                answered_by=getattr(self.llm, "answered_by", None) or getattr(self.llm, "model", None),
            )
            finds = any(t["function"]["name"] == "find_object" for t in tools or [])
            if not calls and not guarded and finds and round_ < MAX_TOOL_ROUNDS - 1 and didnt_look(answer[said:]):
                guarded = force_next = True  # docs/52: search now instead of "I haven't checked"
                logger.info("Ask answer said it had not looked; searching (round %d)", round_)
                self.trace("guard", text=answer[said:])
                messages.append({"role": "assistant", "content": answer[said:] or None})
                messages.append({"role": "user", "content": GUARD_NOTE})
                continue
            if not calls:
                break
            messages.append(
                {
                    "role": "assistant",
                    "content": answer or None,
                    "tool_calls": [
                        {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.arguments}}
                        for c in calls
                    ],
                }
            )
            searches = any(c.name in ("find_object", "find_person", "who_is_here", "what_is_this") for c in calls)
            if self.speaking and searches and not looking and not answer.strip():  # a search not announced yet
                sentences.put_nowait(Filler(LOOKING.get(lang, LOOKING["en"])))
                looking = True
            phrase = _phrase(calls[0].arguments)
            await self.send({"type": "searching", "name": calls[0].name, "phrase": phrase})
            for call in calls:
                result: FindResult | Any
                if call.name in PEOPLE_TOOL_NAMES and people is not None and self.device is not None:
                    result = await run_people_tool(call.name, call.arguments, people, self.device)
                elif call.name in TEACH_TOOL_NAMES and teach is not None and self.device is not None:
                    result = await run_teach_tool(call.name, call.arguments, teach, self.device)
                elif call.name == "wrong_object":
                    result = await self._wrong_object()
                else:
                    result = await run_tool(call.name, call.arguments, self.locator, from_device=self.device)
                ASK_TOOL_CALLS.labels(call.name, result.status).inc()
                self.trace("tool", name=call.name, arguments=call.arguments, result=asdict(result))
                await self.send({"type": "tool", "name": call.name, "phrase": result.phrase, "status": result.status})
                if call.name == "find_object" and result.status in ("found", "not_found"):
                    self.last_object = result.phrase_en or _phrase(call.arguments, "phrase_en") or self.last_object
                if isinstance(result, FindResult) and call.name in ("find_object", "wrong_object"):
                    self.last_find = (result, time.time()) if result.status == "found" else None
                if (
                    isinstance(result, FindResult)
                    and call.name in ("find_object", "wrong_object")
                    and result.status == "found"
                    and result.sightings
                ):
                    await self._show_sighting(result)
                messages.append({"role": "tool", "tool_call_id": call.id, "content": result.to_json()})
        if rest := buffer.flush():
            sentences.put_nowait(rest)
        return answer.strip()

    async def _wrong_object(self) -> FindResult:
        """docs/52: the user said the object just found is not the one: forget that place and search again."""
        if self.last_find is None:
            return FindResult("", "error", "There was no recent search to correct. Ask what they are looking for.")
        last = self.last_find[0]
        shown = last.sightings[0] if last.sightings else None
        reject = getattr(self.locator, "reject", None)
        if reject is not None and shown is not None:
            await reject(last.phrase_en or last.phrase, shown)
        arguments = json.dumps({"phrase": last.phrase, "phrase_en": last.phrase_en or last.phrase})
        result = await run_tool("find_object", arguments, self.locator, from_device=self.device)
        note = "The place found before was the wrong object and is forgotten."
        if result.status != "found":
            note += " No other place was found."
        return replace(result, message=f"{note} {result.message}")

    async def _show_sighting(self, result: FindResult) -> None:
        """Tell the page where the object was seen, with the keyframe image (box + mask) to show."""
        best = result.sightings[0]
        event: dict[str, Any] = {
            "type": "sighting",
            "phrase": result.phrase,
            "phrase_en": result.phrase_en,  # what the robot's "take me there" asks for (docs/61)
            "seen": best.seen,
            "seen_s_ago": best.seen_seconds_ago,
            "device": best.device,
            "keyframe_id": best.keyframe_id,
        }
        if best.position is not None:
            event["position"] = best.position
        if best.directions:
            event["directions"], event["direction"] = best.directions, best.direction
        if self.sighting_url is not None and best.keyframe_id:  # an object sighting may have no keyframe picture
            full = self.sighting_url(best, result.phrase)
            # docs/56: the phone shows the object zoomed in; the whole keyframe is a tap away
            event["image"], event["image_full"] = f"{full}&c=1", full
        if self.on_sighting is not None:
            try:
                self.on_sighting(best, result.phrase)
            except Exception as e:  # a map marker must never break an answer
                logger.warning("Showing the sighting failed: %s", e)
        await self.send(event)
        if self.guide is not None:
            try:
                self.guide.found(result, self)
            except Exception as e:  # guidance must never break an answer
                logger.warning("Starting guidance failed: %s", e)

    # --- lines spoken outside a turn (guidance) ----------------------------------------------

    def say(self, text: str, lang: str | None = None) -> None:
        """Speak one line outside a turn (after the answer, if one is still being spoken); text-only: nothing."""
        if not self.speaking:
            return
        task = asyncio.get_running_loop().create_task(self._say(text, lang or self.turn_lang))
        self._lines.add(task)
        task.add_done_callback(self._lines.discard)

    async def _say(self, text: str, lang: str) -> None:
        async with self._say_lock:
            await self.wait()
            if not self.speaking or self.speaker is None:
                return
            spoken = script_lang(text)
            try:
                async with self.speaker.speak(text, voice=self.voices.get(spoken), lang=spoken) as audio:
                    await self._send_audio(audio, text, filler=True)
            except asyncio.CancelledError:
                raise
            except Exception as e:
                logger.info("Speaking a guidance line failed: %s", e)
                return
            # The phone's microphone hears this line: treat it like an answer so it is not taken as a question.
            self.answer_so_far = text
            self._turn_ended = time.perf_counter()

    async def _speak(self, sentences: asyncio.Queue[str | None], started: float) -> None:
        """Speak each sentence in order while the answer goes on being written."""
        failed = False
        first = True
        first_answer = True
        while (sentence := await sentences.get()) is not None:
            if self.muted or failed or self.speaker is None or not sentence.strip():
                continue
            # The voice follows each sentence's script: tiny-voca (Arabic) cannot say Latin script.
            spoken = script_lang(sentence)
            try:
                asked = time.perf_counter()
                async with self.speaker.speak(sentence, voice=self.voices.get(spoken), lang=spoken) as audio:
                    await self._send_audio(audio, sentence, asked, filler=isinstance(sentence, Filler))
                if first:
                    ASK_FIRST_AUDIO.observe(time.perf_counter() - started)
                    first = False
                if first_answer and not isinstance(sentence, Filler):
                    ASK_ANSWER_AUDIO.observe(time.perf_counter() - started)
                    first_answer = False
            except asyncio.CancelledError:
                raise
            except SpeechUnavailable as e:  # the service went away: one line, not a traceback
                logger.warning("%s", e)
                self.trace("speech_error", detail=str(e))
                failed = True
                await self.send({"type": "speech_error", "detail": "The answer could not be spoken."})
            except Exception:  # the text still arrives; only the voice is lost
                logger.exception("Speaking a sentence failed")
                self.trace("speech_error", detail="speaking a sentence failed (see the server log)")
                failed = True
                await self.send({"type": "speech_error", "detail": "The answer could not be spoken."})

    @property
    def speaking(self) -> bool:
        return self.speaker is not None and not self.muted

    async def _send_audio(
        self, audio: SpokenAudio, sentence: str, asked: float | None = None, filler: bool = False
    ) -> None:
        self.trace(
            "sentence", text=sentence, voice=audio.voice, sample_rate=audio.sample_rate, asked=asked, filler=filler
        )
        await self.send({"type": "audio", "sample_rate": audio.sample_rate, "text": sentence})
        odd = b""
        async for chunk in audio.chunks:
            # HTTP chunks need not end on a sample boundary: keep any odd byte for the next.
            chunk = odd + chunk
            cut = len(chunk) - len(chunk) % 2
            odd = chunk[cut:]
            if cut:
                self.trace("audio_out", pcm=chunk[:cut])
                await self.send(chunk[:cut])
        self.trace("sentence_done")

    def _remember(self, question: str, answer: str) -> None:
        if not answer:
            return
        self.history += [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]
        self.history = self.history[-2 * HISTORY_TURNS :]

    # --- the transcript --------------------------------------------------------------------

    @property
    def answering(self) -> bool:
        """A turn runs, or its audio may still be playing on the phone."""
        recent = self._turn_ended is not None and time.perf_counter() - self._turn_ended < ECHO_WINDOW_S
        return self.busy or recent

    def is_echo(self, text: str) -> bool:
        """Is *text* (heard while answering) mostly the answer itself, played back by the speaker?"""
        heard = words(text)
        if not heard or not self.answer_so_far or not self.answering:
            return False
        said = set(words(self.answer_so_far))
        return sum(w in said for w in heard) / len(heard) >= ECHO_OVERLAP

    def _new_words(self, text: str) -> int:
        said = set(words(self.answer_so_far))
        return sum(w not in said for w in words(text))

    async def listen(self, transcript: TranscriptEvents) -> None:
        """Relay the transcript's events, turn each final utterance into a turn, and barge in on real speech."""
        async for event in transcript.events():
            kind = event.get("type")
            if kind == "speech_start":
                self.trace("speech_start")
                await self.send(event)  # the client lowers the answer's volume; words decide below
            elif kind == "partial":
                text = event.get("text", "")
                self.trace("partial", text=text)
                await self.send({"type": "partial", "text": text, "lang": event.get("lang")})
                if self.answering and not self.is_echo(text) and self._new_words(text) >= BARGE_IN_WORDS:
                    self.trace("barge_in", text=text)
                    if self.busy:
                        await self.interrupt()
                    else:  # the answer was all sent but may still be playing: tell the phone to stop it
                        await self.send({"type": "stop_audio"})
                    self._turn_ended = None  # stopped: the rest of this utterance is the user, not an echo
            elif kind == "final":
                text = (event.get("text") or "").strip()
                if not text:
                    continue
                if self.is_echo(text):
                    self.trace("echo", text=text)
                    await self.send({"type": "echo", "text": text})
                    continue
                await self.ask(text, event.get("lang"), source="voice")  # interrupts a running turn first
            elif kind in ("discarded", "error"):
                self.trace("discarded" if kind == "discarded" else "transcript_error", **event)
                await self.send(event)
