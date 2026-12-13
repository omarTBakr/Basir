"""Hold to talk sends `end`, and the speech service then closes its socket: the next press must open a new one, not
end the Ask connection (seen on the realme, 2026-12-13)."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest
from websockets.exceptions import ConnectionClosedOK
from websockets.frames import Close

from basir.ask.speech import Transcript

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


class FakeSocket:
    """The speech service's /stt socket: closes itself after "end", once it has sent the final."""

    def __init__(self, lang: str | None) -> None:
        self.lang = lang
        self.sent: list[Any] = []
        self.close_code: int | None = None
        self._out: asyncio.Queue[str | None] = asyncio.Queue()

    async def send(self, message: Any) -> None:
        if self.close_code is not None:
            raise ConnectionClosedOK(Close(1000, ""), Close(1000, ""), True)
        self.sent.append(message)
        if isinstance(message, str) and json.loads(message)["type"] == "end":
            await self._out.put(json.dumps({"type": "final", "text": f"heard {len(self.sent) - 1} chunks"}))
            await self._out.put(None)

    def __aiter__(self) -> Any:
        return self

    async def __anext__(self) -> str:
        message = await self._out.get()
        if message is None:
            self.close_code = 1000
            raise StopAsyncIteration
        return message

    async def close(self) -> None:
        self.close_code = 1000
        await self._out.put(None)


async def test_each_press_gets_a_new_socket_and_the_events_go_on() -> None:
    sockets: list[FakeSocket] = []

    async def reopen(lang: str | None) -> FakeSocket:
        sockets.append(FakeSocket(lang))
        return sockets[-1]

    transcript = Transcript(await reopen(None), reopen=reopen)
    heard: list[str] = []

    async def listen() -> None:
        async for event in transcript.events():
            heard.append(event["text"])

    listener = asyncio.create_task(listen())
    await transcript.send_audio(b"\x00\x01")
    await transcript.end()
    await asyncio.sleep(0.01)
    assert sockets[0].close_code == 1000
    await transcript.set_lang("ar")  # between presses: kept for the next socket
    await transcript.send_audio(b"\x00\x02")  # the second press
    await transcript.send_audio(b"\x00\x03")
    await transcript.end()
    await asyncio.sleep(0.01)
    assert len(sockets) == 2 and sockets[1].lang == "ar"
    assert heard == ["heard 1 chunks", "heard 2 chunks"]
    await transcript.close()
    await asyncio.wait_for(listener, 1)


async def test_without_reopen_a_closed_socket_still_fails_loudly() -> None:
    socket = FakeSocket(None)
    transcript = Transcript(socket)
    await transcript.end()
    socket.close_code = 1000
    with pytest.raises(ConnectionClosedOK):
        await transcript.send_audio(b"\x00")
    assert [e["type"] async for e in transcript.events()] == ["final"]  # what came before the close, then the end
