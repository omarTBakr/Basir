"""Ask routes: the Console's Ask tab, a typed-question API and the voice WebSockets.

    GET  /ask                       the Ask tab (Console, loopback)
    POST /api/ask {text, lang?}     a typed question; the whole answer as JSON (no audio)
    WS   /ws/ask                    voice and typed questions from the Console page
    WS   /ws/ask/{device_id}        the same from a paired phone, on the phone listener (token first)

The Conversations monitor (Console only, loopback):

    GET  /conversations                                  the tab
    GET  /api/ask/conversations[/{cid}]                  every recent conversation / one with its turns
    GET  /api/ask/conversations/{cid}/turns/{tid}/question.wav, .../answer/{n}.wav
    GET  /api/ask/services                               the llm and speech services' own status
    WS   /ws/ask/monitor                                 a snapshot, then every change live

Both WebSockets speak one protocol. Client → server: binary 16 kHz mono 16-bit PCM from the
microphone, and JSON `{"type": "ask", "text"}`, `{"type": "end"}` (released the talk button:
decode now), `{"type": "interrupt"}`, `{"type": "config", "lang", "muted"}`. Server → client:
the events in `basir.ask.session` plus `{"type": "ready", "speech": bool}` once connected.

The microphone stream is relayed to the speech service only while the session has one; typed
questions work even when the speech service is down.
"""

from __future__ import annotations

import asyncio
from contextlib import AsyncExitStack, suppress
from dataclasses import dataclass, field
import json
import logging
from typing import Any

from fastapi import APIRouter, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, Response
import httpx
from pydantic import BaseModel, Field
from starlette.websockets import WebSocketState

from basir.api.ingest import POLICY_VIOLATION, TRY_AGAIN_LATER, _authenticate, _state
from basir.api.middleware import get_request_id
from basir.api.protocol import valid_device_id
from basir.api.ui import templates
from basir.ask import (
    AskSession,
    ChatLLM,
    Locator,
    NoMemoryYet,
    SpeechClient,
    SpeechUnavailable,
    make_llm,
    uses_local_llm,
)
from basir.ask.monitor import AskMonitor, Conversation, Turn, attach_log_handler, wav_bytes
from basir.ask.review import ReviewLog, fan_out
from basir.ask.speech import Transcript
from utilities.config import Settings

logger = logging.getLogger("basir.api.ask")

MAX_QUESTION_CHARS = 500
TEXT_TURN_TIMEOUT_S = 90.0

router = APIRouter()
phone_router = APIRouter()


@dataclass
class AskServices:
    """What every Ask session shares; one per Console (`app.state.ask`)."""

    llm: ChatLLM
    speech: SpeechClient
    locator: Locator
    settings: Settings
    monitor: AskMonitor = field(default_factory=AskMonitor)
    sighting_url: Any = None  # (Sighting, phrase) -> signed image URL (basir.api.memory.SightingLinks.url)
    on_sighting: Any = None  # (Sighting, phrase) -> None: the Console puts a marker in the 3D maps
    guide: Any = None  # basir.guidance.ask.AskGuide: live guidance after a found answer
    phones: dict[str, AskSession] = field(default_factory=dict)  # open phone Ask sockets, by device (Guide tab)
    people: Any = None  # basir.people.service.PeopleService (docs/41), when people are on
    teach: Any = None  # basir.teach.service.TeachService (docs/42): objects Basir is not sure about
    review: ReviewLog | None = None  # docs/51: every turn kept on the laptop (REVIEW_LOG)

    def __post_init__(self) -> None:
        attach_log_handler(self.monitor)  # the newest Console's monitor gets the Ask log lines

    @classmethod
    def from_settings(cls, settings: Settings, locator: Locator | None = None, sighting_url: Any = None) -> AskServices:
        return cls(
            llm=make_llm(settings),
            speech=SpeechClient(settings.speech_url),
            locator=locator or NoMemoryYet(),
            settings=settings,
            sighting_url=sighting_url,
        )

    def session(
        self,
        send: Any,
        mode: str,
        speak: bool = True,
        conversation: Conversation | None = None,
        device: str | None = None,
    ) -> AskSession:
        s = self.settings
        return AskSession(
            self.llm,
            self.locator,
            send,
            speaker=self.speech if speak else None,
            lang=None if s.ask_lang == "auto" else s.ask_lang,
            voices={"ar": s.voice_ar, "en": s.voice_en},
            default_lang=s.ask_default_lang,
            mode=mode,
            trace=fan_out(
                conversation.record if conversation else None,
                self.review.recorder(device, conversation.client if conversation else mode) if self.review else None,
            ),
            sighting_url=self.sighting_url,
            device=device,
            on_sighting=self.on_sighting,
            guide=self.guide,
            people=self.people,
            teach=self.teach,
        )


class Question(BaseModel):
    text: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)
    lang: str | None = Field(default=None, pattern="^(auto|ar|en)$")


def _services(app: Any) -> AskServices:
    owner = getattr(app.state, "console", app)
    return owner.state.ask


@router.get("/ask", include_in_schema=False)
def ask_page(request: Request) -> HTMLResponse:
    settings = request.app.state.settings
    return templates.TemplateResponse(
        request, "ask.html", {"page": "ask", "title": "Ask", "ask_lang": settings.ask_lang}
    )


@router.post("/api/ask")
async def ask_text(request: Request, question: Question) -> dict[str, Any]:
    """Answer a typed question without speaking it: `{"answer", "lang", "tools", "sightings"}`."""
    events: list[dict[str, Any]] = []

    async def collect(event: dict[str, Any] | bytes) -> None:
        if isinstance(event, dict):
            events.append(event)

    services = _services(request.app)
    conversation = services.monitor.open("api", "text", request.client.host if request.client else None)
    session = services.session(collect, mode="text", speak=False, conversation=conversation)
    try:
        if question.lang in ("ar", "en"):
            session.configure({"lang": question.lang})
        await session.ask(question.text.strip())
        try:
            await asyncio.wait_for(session.wait(), TEXT_TURN_TIMEOUT_S)
        except TimeoutError as e:
            await session.close()
            conversation.record("turn_error", detail="timed out")
            raise HTTPException(504, "the language model took too long") from e
    finally:
        conversation.close()
    if error := next((e for e in events if e["type"] == "error"), None):
        raise HTTPException(503, error["detail"])
    done = next((e for e in events if e["type"] == "done"), {"text": "", "lang": None})
    tools = [{k: e[k] for k in ("name", "phrase", "status")} for e in events if e["type"] == "tool"]
    sightings = [{k: v for k, v in e.items() if k != "type"} for e in events if e["type"] == "sighting"]
    return {"answer": done["text"], "lang": done["lang"], "tools": tools, "sightings": sightings}


@router.websocket("/ws/ask")
async def ask_console(websocket: WebSocket) -> None:
    """The Console's Ask tab (loopback; `OriginGuard` refuses other sites' pages)."""
    await websocket.accept()
    await _converse(websocket, mode="console", client="console")


@phone_router.websocket("/ws/ask/{device_id}")
async def ask_phone(websocket: WebSocket, device_id: str) -> None:
    """A paired phone's hold-to-talk button: the device token comes first, as on `/ws/stream`."""
    if not valid_device_id(device_id):
        await websocket.close(POLICY_VIOLATION, "invalid device id")
        return
    state = _state(websocket)
    if state is None:
        await websocket.close(TRY_AGAIN_LATER, "server is starting")
        return
    if getattr(websocket.app.state, "require_token", False) and not await _authenticate(websocket, state, device_id):
        return
    if websocket.client_state is WebSocketState.CONNECTING:
        await websocket.accept()
    logger.info("Phone %s opened Ask (request %s)", device_id, get_request_id())
    await _converse(websocket, mode="phone", client=device_id)


async def _converse(websocket: WebSocket, mode: str, client: str) -> None:
    services = _services(websocket.app)
    conversation = services.monitor.open(client, mode, websocket.client.host if websocket.client else None)
    send_lock = asyncio.Lock()

    async def send(event: dict[str, Any] | bytes) -> None:
        async with send_lock:  # the turn, the speaker and the transcript relay all send
            if isinstance(event, bytes):
                await websocket.send_bytes(event)
            else:
                await websocket.send_text(json.dumps(event, ensure_ascii=False))

    session = services.session(send, mode=mode, conversation=conversation, device=client if mode == "phone" else None)
    if mode == "phone":
        services.phones[client] = session
        if (ingest := _state(websocket)) is not None:  # every question asked while recording goes into it (docs/40)
            conversation.on_turn_finished = lambda turn: ingest.record_question(client, question_record(turn))
    try:
        await _run_conversation(websocket, services, session, conversation, send)
    finally:
        conversation.close()
        if services.phones.get(client) is session:
            del services.phones[client]


def question_record(turn: Turn) -> dict[str, Any]:
    """One finished Ask turn as a line of a recording's questions.jsonl (docs/40): what was heard, what the tool was
    asked and found (the best sighting's place and direction only, not its picture), and the answer."""
    tools = []
    for tool in turn.tools:
        raw = tool.get("result")
        result: dict[str, Any] = raw if isinstance(raw, dict) else {}
        found: dict[str, Any] = {k: v for k, v in result.items() if v is None or isinstance(v, str | int | float)}
        sightings = result.get("sightings") or []
        if sightings and isinstance(sightings[0], dict):
            best = sightings[0]
            found["best"] = {
                k: v for k, v in best.items() if k not in ("image", "mask", "polygon", "url", "picture", "jpeg")
            }
        tools.append({"name": tool.get("name"), "arguments": tool.get("arguments"), "result": found})
    return {
        "turn": turn.id,
        "started_at": turn.started_at,
        "question": turn.question,
        "lang": turn.lang,
        "source": turn.source,
        "status": turn.status,
        "error": turn.error,
        "answer": turn.answer,
        "total_s": turn.total_s,
        "answer_audio_s": turn.answer_audio_s,
        "tools": tools,
    }


async def _run_conversation(
    websocket: WebSocket, services: AskServices, session: AskSession, conversation: Conversation, send: Any
) -> None:
    async with AsyncExitStack() as stack:
        transcript: Transcript | None = None
        listener: asyncio.Task[None] | None = None
        try:
            transcript = await stack.enter_async_context(services.speech.transcribe(session.lang))
            listener = asyncio.create_task(session.listen(transcript))
        except SpeechUnavailable as e:
            logger.info("Ask without voice: %s", e)
            session.speaker = None  # no transcripts means no voice either: answers come as text only
            session.muted = True
        conversation.speech = transcript is not None
        conversation.muted = session.muted
        with suppress(WebSocketDisconnect, RuntimeError):
            await send({"type": "ready", "speech": transcript is not None})
            await _receive(websocket, session, transcript, conversation)
        await session.close()
        if listener is not None:
            listener.cancel()
            with suppress(asyncio.CancelledError):
                await listener


async def _receive(
    websocket: WebSocket, session: AskSession, transcript: Transcript | None, conversation: Conversation
) -> None:
    while True:
        message = await websocket.receive()
        if message["type"] == "websocket.disconnect":
            return
        if (audio := message.get("bytes")) is not None:
            if transcript is not None:
                conversation.audio_in(audio)
                await transcript.send_audio(audio)
            continue
        try:
            body = json.loads(message.get("text") or "")
        except ValueError:
            continue
        if not isinstance(body, dict):
            continue
        kind = body.get("type")
        if kind == "ask":
            text = str(body.get("text") or "").strip()[:MAX_QUESTION_CHARS]
            if text:
                await session.ask(text)
        elif kind == "end" and transcript is not None:
            conversation.released()
            await transcript.end()
        elif kind == "interrupt":
            await session.interrupt()
        elif kind in ("guide_replan", "guide_stop"):  # the phone's guidance view buttons (docs/32)
            guide, device = getattr(session, "guide", None), getattr(session, "device", None)
            if guide is not None and device is not None:
                if kind == "guide_replan":
                    guide.manager.replan(device)
                else:
                    guide.manager.stop(device, "stopped on the phone")
        elif kind == "config":
            session.configure(body)
            if transcript is not None and "lang" in body:
                await transcript.set_lang(session.lang)


# --- the Conversations monitor (Console only) --------------------------------------------------


@router.get("/conversations", include_in_schema=False)
def conversations_page(request: Request) -> HTMLResponse:
    return templates.TemplateResponse(
        request, "conversations.html", {"page": "conversations", "title": "Conversations"}
    )


@router.get("/api/ask/conversations")
def list_conversations(request: Request) -> dict[str, Any]:
    return _services(request.app).monitor.snapshot()


def _conversation(request: Request, cid: int) -> Conversation:
    conversation = _services(request.app).monitor.get(cid)
    if conversation is None:
        raise HTTPException(404, "no such conversation (only the most recent are kept)")
    return conversation


@router.get("/api/ask/conversations/{cid}")
def conversation_detail(request: Request, cid: int) -> dict[str, Any]:
    return _conversation(request, cid).detail()


@router.get("/api/ask/conversations/{cid}/turns/{tid}/question.wav", include_in_schema=False)
def question_audio(request: Request, cid: int, tid: int) -> Response:
    """What the microphone sent for this turn's question, as the speech service heard it."""
    turn = _conversation(request, cid).turn(tid)
    if turn is None or not turn.question_pcm:
        raise HTTPException(404, "no audio for this turn")
    return Response(wav_bytes(turn.question_pcm, 16000), media_type="audio/wav")


@router.get("/api/ask/conversations/{cid}/turns/{tid}/answer/{n}.wav", include_in_schema=False)
def answer_audio(request: Request, cid: int, tid: int, n: int) -> Response:
    """The n-th spoken sentence of this turn's answer."""
    turn = _conversation(request, cid).turn(tid)
    if turn is None or not 0 <= n < len(turn.spoken) or not turn.spoken[n].pcm:
        raise HTTPException(404, "no audio for this sentence")
    spoken = turn.spoken[n]
    return Response(wav_bytes(bytes(spoken.pcm), spoken.sample_rate), media_type="audio/wav")


async def _get_json(client: httpx.AsyncClient, url: str) -> Any:
    try:
        response = await client.get(url)
        response.raise_for_status()
        return response.json()
    except (httpx.HTTPError, ValueError) as e:
        return {"error": f"{type(e).__name__}: {e}"[:300]}


@router.get("/api/ask/services")
async def services_status(request: Request) -> dict[str, Any]:
    """The llm and speech services' own view: model, context, busy slots; Whisper's device, voices."""
    settings = _services(request.app).settings
    llm, speech = settings.llm_url.rstrip("/"), settings.speech_url.rstrip("/")
    if not uses_local_llm(settings):  # docs/58: the chat and the picture check run on Claude
        async with httpx.AsyncClient(timeout=3.0) as client:
            speech_health = await _get_json(client, f"{speech}/health")
        return {
            "llm": {"provider": "anthropic", "model": settings.anthropic_model},
            "speech": {"url": speech, "health": speech_health},
        }
    async with httpx.AsyncClient(timeout=3.0) as client:
        health, props, slots, speech_health = await asyncio.gather(
            _get_json(client, f"{llm}/health"),
            _get_json(client, f"{llm}/props"),
            _get_json(client, f"{llm}/slots"),
            _get_json(client, f"{speech}/health"),
        )
    if isinstance(props, dict) and "error" not in props:
        props = {k: props.get(k) for k in ("model_alias", "model_path", "total_slots", "build_info")} | {
            "n_ctx": (props.get("default_generation_settings") or {}).get("n_ctx")
        }
    if isinstance(slots, list):
        slots = [{"id": s.get("id"), "busy": bool(s.get("is_processing")), "n_ctx": s.get("n_ctx")} for s in slots]
    return {
        "llm": {"url": llm, "model": settings.llm_model, "health": health, "props": props, "slots": slots},
        "speech": {"url": speech, "health": speech_health},
    }


@router.websocket("/ws/ask/monitor")
async def monitor_socket(websocket: WebSocket) -> None:
    """Every conversation change, live: a snapshot first, then events (see basir.ask.monitor)."""
    await websocket.accept()
    monitor = _services(websocket.app).monitor
    queue = monitor.subscribe()
    try:
        await websocket.send_text(json.dumps(monitor.snapshot(), ensure_ascii=False))
        closed = asyncio.create_task(_until_closed(websocket))
        while not closed.done():
            getter = asyncio.create_task(queue.get())
            done, _ = await asyncio.wait({getter, closed}, return_when=asyncio.FIRST_COMPLETED)
            if getter not in done:
                getter.cancel()
                break
            event = getter.result()
            await websocket.send_text(json.dumps(event, ensure_ascii=False))
            if event.get("type") == "overflow":
                break
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        monitor.unsubscribe(queue)


async def _until_closed(websocket: WebSocket) -> None:
    with suppress(WebSocketDisconnect, RuntimeError):
        while (await websocket.receive())["type"] != "websocket.disconnect":
            pass
