"""Client for the speech service (speech/): live transcripts over a WebSocket, spoken sentences over HTTP.

Ported from notebookllm-minus's `LocalSpeechProvider`. Nothing said or heard leaves the laptop.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
import json
from typing import Any

import httpx

from basir.ask.language import LANGS

MODELS_LOADING = 1013  # the service accepted the socket but its models are still loading


class SpeechUnavailable(RuntimeError):
    """The speech service is down or still loading its models."""


@dataclass
class SpokenAudio:
    sample_rate: int
    voice: str
    chunks: AsyncIterator[bytes]  # raw 16-bit mono PCM


class Transcript:
    """The service's /stt WebSocket: binary PCM up, JSON events down.

    The service closes the socket after `end` (hold to talk: the button was released). With `reopen`, the next audio
    opens a new socket and `events` goes on with it, so one Ask connection serves any number of presses."""

    def __init__(self, socket: Any, reopen: Callable[[str | None], Awaitable[Any]] | None = None) -> None:
        self._socket = socket
        self._reopen = reopen
        self._lang: str | None = None
        self._fresh = asyncio.Event()  # a new socket replaced a closed one
        self._done = False

    def _closed(self) -> bool:
        return getattr(self._socket, "close_code", None) is not None

    async def _ensure(self) -> None:
        if self._closed() and self._reopen is not None and not self._done:
            self._socket = await self._reopen(self._lang)
            self._fresh.set()

    async def send_audio(self, pcm: bytes) -> None:
        from websockets.exceptions import ConnectionClosed

        await self._ensure()
        try:
            await self._socket.send(pcm)
        except ConnectionClosed:
            if self._reopen is None:
                raise
            await self._ensure()  # closed between the check and the send: once more on a new socket
            await self._socket.send(pcm)

    async def set_lang(self, lang: str | None) -> None:
        from websockets.exceptions import ConnectionClosed

        self._lang = lang if lang in LANGS else None
        with suppress(ConnectionClosed):  # a new socket is opened with it
            await self._socket.send(json.dumps({"type": "lang", "lang": lang if lang in LANGS else "auto"}))

    async def end(self) -> None:
        """No more audio for now: decode what was said so far (the service then closes the socket)."""
        from websockets.exceptions import ConnectionClosed

        with suppress(ConnectionClosed):
            await self._socket.send(json.dumps({"type": "end"}))

    async def events(self) -> AsyncIterator[dict[str, Any]]:
        from websockets.exceptions import ConnectionClosed

        while True:
            socket = self._socket
            try:
                async for message in socket:
                    if isinstance(message, str):
                        yield json.loads(message)
            except ConnectionClosed:
                pass
            if getattr(socket, "close_code", None) == MODELS_LOADING:
                yield {"type": "error", "detail": "The speech service is still loading."}
                return
            if self._reopen is None or self._done:
                return
            if self._socket is socket:  # wait for the next press to open a new socket
                self._fresh.clear()
                await self._fresh.wait()

    async def close(self) -> None:
        self._done = True
        self._fresh.set()
        with suppress(Exception):
            await self._socket.close()


class SpeechClient:
    def __init__(self, base_url: str, timeout_s: float = 30.0, transport: httpx.AsyncBaseTransport | None = None):
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s
        self._transport = transport

    def _client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(base_url=self.base_url, transport=self._transport, timeout=self.timeout_s)

    async def health(self) -> dict[str, Any]:
        """`{"status": "ready" | "loading" | "error", ...}`; `{"status": "down"}` when it does not answer."""
        try:
            async with self._client() as client:
                response = await client.get("/health", timeout=3.0)
                response.raise_for_status()
                return dict(response.json())
        except (httpx.HTTPError, ValueError):
            return {"status": "down"}

    @asynccontextmanager
    async def speak(
        self, text: str, voice: str | None = None, lang: str | None = None, speed: float = 1.0
    ) -> AsyncIterator[SpokenAudio]:
        body = {"text": text, "voice": voice, "lang": lang, "speed": speed}
        try:
            async with self._client() as client, client.stream("POST", "/tts", json=body) as response:
                if response.is_error:
                    await response.aread()
                    response.raise_for_status()
                yield SpokenAudio(
                    sample_rate=int(response.headers["x-sample-rate"]),
                    voice=response.headers.get("x-voice", voice or ""),
                    chunks=response.aiter_bytes(),
                )
        except httpx.HTTPError as e:
            raise SpeechUnavailable(f"The speech service could not speak: {e}") from e

    @asynccontextmanager
    async def transcribe(self, lang: str | None = None) -> AsyncIterator[Transcript]:
        from websockets.asyncio.client import connect
        from websockets.exceptions import InvalidHandshake

        async def opened(language: str | None) -> Any:
            return await connect(self.transcript_url(language), open_timeout=self.timeout_s, max_size=2**20)

        try:
            socket = await opened(lang)
        except (OSError, TimeoutError, InvalidHandshake) as e:
            raise SpeechUnavailable(f"The speech service is not accepting transcripts: {e}") from e
        transcript = Transcript(socket, reopen=opened)
        transcript._lang = lang if lang in LANGS else None
        try:
            yield transcript
        finally:
            await transcript.close()

    def transcript_url(self, lang: str | None = None) -> str:
        ws = "wss" + self.base_url[5:] if self.base_url.startswith("https") else "ws" + self.base_url[4:]
        return f"{ws}/stt?lang={lang if lang in LANGS else 'auto'}"
