"""A live record of every Ask conversation, for the Console's Conversations tab.

Each conversation (a phone's hold-to-ask socket, the Console's Ask tab, or one `POST /api/ask`)
gets a `Conversation`. `AskSession` reports into it through `Conversation.record(kind, **data)`;
the routes add the microphone audio. Per turn it keeps:

    the question, its language and source (voice or typed), the question's audio (16 kHz PCM)
    the exact messages sent to the LLM in each round, and which tools were offered
    each tool call: name, raw arguments, the full result
    the answer as it is written, each spoken sentence with its voice and audio
    timings: speech-to-text, first token, first audio, total; the status and any error

Everything stays in memory: the last `MAX_CONVERSATIONS` conversations with their last `MAX_TURNS`
turns, and audio only on the newest `AUDIO_TURNS` turns. Subscribers (the monitor WebSocket) get
every change as a small JSON event.
"""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
import io
import itertools
import logging
import time
from typing import Any
import wave

MAX_CONVERSATIONS = 50
MAX_TURNS = 30
MAX_LOG = 300
MAX_QUESTION_AUDIO_S = 30
AUDIO_TURNS = 20
INPUT_RATE = 16000  # the microphone stream: 16 kHz mono 16-bit
SUBSCRIBER_QUEUE = 2000

logger = logging.getLogger("basir.ask.monitor")


def wav_bytes(pcm: bytes, sample_rate: int) -> bytes:
    """Mono 16-bit PCM as a WAV file."""
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm)
    return out.getvalue()


def _round(value: float | None) -> float | None:
    return None if value is None else round(value, 3)


@dataclass
class Spoken:
    """One spoken sentence of an answer."""

    text: str
    voice: str
    sample_rate: int
    started: float  # perf_counter when it was sent to the speech service
    tts_s: float | None = None  # sent → its last audio chunk received
    first_chunk_s: float | None = None  # sent → its first audio chunk (what the listener waits for)
    pcm: bytearray = field(default_factory=bytearray)
    dropped: bool = False  # its audio was freed (an older turn)

    def summary(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "voice": self.voice,
            "sample_rate": self.sample_rate,
            "audio_s": _round(len(self.pcm) / 2 / self.sample_rate) if self.sample_rate else None,
            "tts_s": _round(self.tts_s),
            "first_chunk_s": _round(self.first_chunk_s),
            "has_audio": bool(self.pcm) and not self.dropped,
        }


@dataclass
class Turn:
    id: int
    question: str
    lang: str
    source: str  # "voice" or "typed"
    started_at: float  # wall clock
    t0: float  # perf_counter: the timings below count from here
    stt_s: float | None = None  # button released → final transcript
    first_token_s: float | None = None
    first_audio_s: float | None = None  # anything heard, the "let me look" phrase included
    answer_audio_s: float | None = None  # the first sentence of the answer itself
    total_s: float | None = None
    status: str = "running"  # running | done | interrupted | error
    error: str | None = None
    answer: str = ""
    llm_rounds: list[dict[str, Any]] = field(default_factory=list)
    tools: list[dict[str, Any]] = field(default_factory=list)
    spoken: list[Spoken] = field(default_factory=list)
    question_pcm: bytes = b""

    def summary(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "question": self.question,
            "lang": self.lang,
            "source": self.source,
            "started_at": self.started_at,
            "stt_s": _round(self.stt_s),
            "first_token_s": _round(self.first_token_s),
            "first_audio_s": _round(self.first_audio_s),
            "answer_audio_s": _round(self.answer_audio_s),
            "total_s": _round(self.total_s),
            "status": self.status,
            "error": self.error,
            "answer": self.answer,
            "llm_rounds": self.llm_rounds,
            "tools": self.tools,
            "spoken": [s.summary() for s in self.spoken],
            "question_audio_s": _round(len(self.question_pcm) / 2 / INPUT_RATE) if self.question_pcm else None,
        }

    def drop_audio(self) -> None:
        self.question_pcm = b""
        for s in self.spoken:
            s.pcm = bytearray()
            s.dropped = True


class Conversation:
    """One client's Ask connection, as the monitor sees it."""

    def __init__(self, monitor: AskMonitor, id: int, client: str, mode: str, peer: str | None) -> None:
        self.monitor = monitor
        self.id = id
        self.client = client  # a phone's device id, "console" or "api"
        self.mode = mode  # phone | console | text
        self.peer = peer
        self.opened_at = time.time()
        self.closed_at: float | None = None
        self.speech = False
        self.lang = "auto"
        self.muted = False
        self.turns: deque[Turn] = deque(maxlen=MAX_TURNS)
        self.log: deque[dict[str, Any]] = deque(maxlen=MAX_LOG)
        self.audio_bytes_in = 0
        self._audio = bytearray()  # the microphone since the last utterance began
        self._released: float | None = None
        self._turn_ids = itertools.count(1)
        self.on_turn_finished: Callable[[Turn], None] | None = None  # e.g. into the phone's recording (docs/40)

    @property
    def current(self) -> Turn | None:
        return self.turns[-1] if self.turns else None

    def summary(self) -> dict[str, Any]:
        last = self.current
        return {
            "id": self.id,
            "client": self.client,
            "mode": self.mode,
            "peer": self.peer,
            "opened_at": self.opened_at,
            "closed_at": self.closed_at,
            "open": self.closed_at is None,
            "speech": self.speech,
            "lang": self.lang,
            "muted": self.muted,
            "turns": len(self.turns),
            "audio_in_s": _round(self.audio_bytes_in / 2 / INPUT_RATE),
            "last_question": last.question if last else None,
            "last_status": last.status if last else None,
        }

    def detail(self) -> dict[str, Any]:
        return {**self.summary(), "turn_list": [t.summary() for t in self.turns], "log": list(self.log)}

    def turn(self, turn_id: int) -> Turn | None:
        return next((t for t in self.turns if t.id == turn_id), None)

    # --- what the routes report -------------------------------------------------------------

    def audio_in(self, pcm: bytes) -> None:
        self.audio_bytes_in += len(pcm)
        self._audio += pcm
        excess = len(self._audio) - MAX_QUESTION_AUDIO_S * INPUT_RATE * 2
        if excess > 0:
            del self._audio[:excess]

    def released(self) -> None:
        """The talk button was released: speech-to-text is timed from here."""
        self._released = time.perf_counter()
        self._note("released", "talk button released")

    def forget(self) -> None:
        """Empty this conversation: its turns, their audio, its log (docs/48)."""
        self.turns.clear()
        self.log.clear()
        self._audio = bytearray()
        self.audio_bytes_in = 0
        self._changed()

    def close(self) -> None:
        self.closed_at = time.time()
        self._note("closed", "connection closed")
        self._changed()

    # --- what AskSession reports ------------------------------------------------------------

    def record(self, kind: str, **data: Any) -> None:
        """One event from the session (see `AskSession`'s trace calls)."""
        try:
            self._record(kind, data)
        except Exception:  # monitoring must never break a conversation
            logger.exception("Monitor could not record %s", kind)

    def _record(self, kind: str, data: dict[str, Any]) -> None:
        turn = self.current
        now = time.perf_counter()
        if kind == "speech_start":
            self._audio = bytearray()
            self._note(kind, "speech started")
        elif kind == "partial":
            self.monitor.publish({"type": "partial", "cid": self.id, "text": data.get("text", "")})
        elif kind == "barge_in":
            self._note(kind, f"talked over the answer: {data.get('text', '')}")
        elif kind == "echo":
            self._note(kind, f"ignored the answer's own echo: {data.get('text', '')}", level="warning")
        elif kind in ("discarded", "transcript_error"):
            self._note(kind, str(data.get("detail") or data.get("reason") or kind), level="warning")
        elif kind == "langfuse_trace":  # docs/48: deleted with the phone's session
            self.monitor.trace_ids.setdefault(self.client, []).append(str(data["id"]))
        elif kind == "config":
            self.lang = data.get("lang") or "auto"
            self.muted = bool(data.get("muted"))
            self._note(kind, f"language {self.lang}, voice {'off' if self.muted else 'on'}")
            self._changed()
        elif kind == "turn_start":
            t0 = data.get("t0") or now
            turn = Turn(
                id=next(self._turn_ids),
                question=data["text"],
                lang=data["lang"],
                source=data.get("source", "typed"),
                started_at=time.time(),
                t0=t0,
            )
            if turn.source == "voice":
                turn.question_pcm = bytes(self._audio)
                if self._released is not None:
                    turn.stt_s = max(0.0, t0 - self._released)
            self._audio = bytearray()
            self._released = None
            self.turns.append(turn)
            self.monitor.trim_audio()
            self._turn_changed(turn)
            self._changed()
        elif turn is None:
            return
        elif kind == "llm_request":
            turn.llm_rounds.append(
                {"round": data.get("round", 0), "tools": data.get("tools", []), "messages": data["messages"]}
            )
            self._turn_changed(turn)
        elif kind == "first_token":
            turn.first_token_s = now - turn.t0
            self._turn_changed(turn)
        elif kind == "delta":
            turn.answer += data.get("text", "")
            self.monitor.publish({"type": "delta", "cid": self.id, "tid": turn.id, "text": data.get("text", "")})
        elif kind == "tool":
            turn.tools.append({k: data.get(k) for k in ("name", "arguments", "result")})
            self._turn_changed(turn)
        elif kind == "sentence":
            asked = data.get("asked") or now
            spoken = Spoken(data.get("text", ""), data.get("voice", ""), int(data.get("sample_rate", 0)), asked)
            spoken.first_chunk_s = now - asked
            turn.spoken.append(spoken)
            if turn.first_audio_s is None:
                turn.first_audio_s = now - turn.t0
            if turn.answer_audio_s is None and not data.get("filler"):
                turn.answer_audio_s = now - turn.t0
            self._turn_changed(turn)
        elif kind == "audio_out":
            if turn.spoken:
                turn.spoken[-1].pcm += data.get("pcm", b"")
        elif kind == "sentence_done":
            if turn.spoken:
                turn.spoken[-1].tts_s = now - turn.spoken[-1].started
                self._turn_changed(turn)
        elif kind == "turn_end":
            turn.answer = data.get("answer", turn.answer)
            turn.total_s = now - turn.t0
            turn.status = "done"
            self._turn_changed(turn)
            self._changed()
            self._finished(turn)
        elif kind == "interrupted":
            turn.status = "interrupted"
            turn.total_s = now - turn.t0
            self._note(kind, "answer interrupted")
            self._turn_changed(turn)
            self._changed()
            self._finished(turn)
        elif kind == "turn_error":
            turn.status = "error"
            turn.error = str(data.get("detail", "error"))
            turn.total_s = now - turn.t0
            self._note(kind, turn.error, level="error")
            self._turn_changed(turn)
            self._changed()
            self._finished(turn)
        elif kind == "speech_error":
            self._note(kind, str(data.get("detail", "")), level="warning")

    # --- publishing ------------------------------------------------------------------------

    def _finished(self, turn: Turn) -> None:
        if self.on_turn_finished is not None:
            try:
                self.on_turn_finished(turn)
            except Exception:  # a recording problem must never break a conversation
                logger.exception("Could not hand on a finished turn")

    def _note(self, kind: str, message: str, level: str = "info") -> None:
        entry = {"at": time.time(), "kind": kind, "level": level, "message": message}
        self.log.append(entry)
        self.monitor.publish({"type": "log", "cid": self.id, "entry": entry})

    def _changed(self) -> None:
        self.monitor.publish({"type": "conversation", "conversation": self.summary()})

    def _turn_changed(self, turn: Turn) -> None:
        self.monitor.publish({"type": "turn", "cid": self.id, "turn": turn.summary()})


class AskMonitor:
    """Every recent conversation, plus the Ask code's server log; one per Console."""

    def __init__(self) -> None:
        self.conversations: deque[Conversation] = deque(maxlen=MAX_CONVERSATIONS)
        self.log: deque[dict[str, Any]] = deque(maxlen=MAX_LOG)
        self._subscribers: set[asyncio.Queue[dict[str, Any]]] = set()
        self._ids = itertools.count(1)
        self.trace_ids: dict[str, list[str]] = {}  # client -> its turns' Langfuse trace ids (docs/48)

    def forget(self, client: str) -> list[str]:
        """A phone's session ended (docs/48): drop its conversations, questions, answers and audio from the monitor.

        An open conversation (End session while connected) stays open, emptied. Returns the Langfuse trace ids of
        the forgotten turns, for the caller to delete."""
        kept: deque[Conversation] = deque(maxlen=MAX_CONVERSATIONS)
        for conversation in self.conversations:
            if conversation.client != client:
                kept.append(conversation)
            elif conversation.closed_at is None:
                conversation.forget()
                kept.append(conversation)
        self.conversations = kept
        self.publish(self.snapshot())
        return self.trace_ids.pop(client, [])

    def open(self, client: str, mode: str, peer: str | None = None) -> Conversation:
        conversation = Conversation(self, next(self._ids), client, mode, peer)
        self.conversations.append(conversation)
        conversation._note("opened", f"{mode} connection from {peer or 'unknown'}")
        conversation._changed()
        return conversation

    def get(self, conversation_id: int) -> Conversation | None:
        return next((c for c in self.conversations if c.id == conversation_id), None)

    def snapshot(self) -> dict[str, Any]:
        return {
            "type": "snapshot",
            "conversations": [c.summary() for c in reversed(self.conversations)],
            "log": list(self.log),
        }

    def trim_audio(self) -> None:
        """Keep audio on the newest `AUDIO_TURNS` turns only."""
        turns = sorted((t for c in self.conversations for t in c.turns), key=lambda t: t.started_at, reverse=True)
        for turn in turns[AUDIO_TURNS:]:
            turn.drop_audio()

    def server_log(self, record: logging.LogRecord, message: str) -> None:
        entry = {"at": record.created, "level": record.levelname.lower(), "logger": record.name, "message": message}
        self.log.append(entry)
        self.publish({"type": "server_log", "entry": entry})

    # --- subscribers -----------------------------------------------------------------------

    def subscribe(self) -> asyncio.Queue[dict[str, Any]]:
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(SUBSCRIBER_QUEUE)
        self._subscribers.add(queue)
        return queue

    def unsubscribe(self, queue: asyncio.Queue[dict[str, Any]]) -> None:
        self._subscribers.discard(queue)

    def publish(self, event: dict[str, Any]) -> None:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return  # not on the event loop (a log line from another thread): kept, not pushed
        for queue in list(self._subscribers):
            try:
                queue.put_nowait(event)
            except asyncio.QueueFull:  # a stalled viewer: tell it to reload rather than block the server
                self._subscribers.discard(queue)
                while not queue.empty():
                    queue.get_nowait()
                queue.put_nowait({"type": "overflow"})


class MonitorLogHandler(logging.Handler):
    """Sends the Ask loggers' records to the current Console's monitor."""

    def __init__(self) -> None:
        super().__init__(logging.INFO)
        self.monitor: AskMonitor | None = None

    def emit(self, record: logging.LogRecord) -> None:
        if self.monitor is None or record.name == logger.name:
            return
        try:
            self.monitor.server_log(record, record.getMessage())
        except Exception:
            self.handleError(record)


LOG_HANDLER = MonitorLogHandler()
ASK_LOGGERS = ("basir.ask", "basir.api.ask")


def attach_log_handler(monitor: AskMonitor) -> None:
    """Point the Ask loggers at *monitor* (the handler is added once per process)."""
    LOG_HANDLER.monitor = monitor
    for name in ASK_LOGGERS:
        log = logging.getLogger(name)
        if LOG_HANDLER not in log.handlers:
            log.addHandler(LOG_HANDLER)
        if log.level == logging.NOTSET or log.level > logging.INFO:
            log.setLevel(logging.INFO)
