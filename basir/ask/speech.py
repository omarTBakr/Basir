"""Client for the speech service (speech/): live transcripts over a WebSocket, spoken sentences over HTTP.

Ported from notebookllm-minus's `LocalSpeechProvider`. Nothing said or heard leaves the laptop.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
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
    """The service's /stt WebSocket: binary PCM up, JSON events down."""

    def __init__(self, socket: Any) -> None:
        self._socket = socket

    async def send_audio(self, pcm: bytes) -> None:
        await self._socket.send(pcm)

    async def set_lang(self, lang: str | None) -> None:
        await self._socket.send(json.dumps({"type": "lang", "lang": lang if lang in LANGS else "auto"}))

    async def end(self) -> None:
        """No more audio for now: decode what was said so far."""
        await self._socket.send(json.dumps({"type": "end"}))

    async def events(self) -> AsyncIterator[dict[str, Any]]:
        from websockets.exceptions import ConnectionClosed

        try:
            async for message in self._socket:
                if isinstance(message, str):
                    yield json.loads(message)
        except ConnectionClosed:
            pass
        if getattr(self._socket, "close_code", None) == MODELS_LOADING:
            yield {"type": "error", "detail": "The speech service is still loading."}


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

        try:
            socket = await connect(self.transcript_url(lang), open_timeout=self.timeout_s, max_size=2**20)
        except (OSError, TimeoutError, InvalidHandshake) as e:
            raise SpeechUnavailable(f"The speech service is not accepting transcripts: {e}") from e
        async with socket:
            yield Transcript(socket)

    def transcript_url(self, lang: str | None = None) -> str:
        ws = "wss" + self.base_url[5:] if self.base_url.startswith("https") else "ws" + self.base_url[4:]
        return f"{ws}/stt?lang={lang if lang in LANGS else 'auto'}"
