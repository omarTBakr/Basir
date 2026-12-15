"""Routes for the keyframe memory.

Shared with the phone listener (phone_router):
- `GET /memory/sighting.jpg?k&b&p&e&s[&c=1]`: the keyframe where an object was found, with its SAM 2 mask
  and box drawn; `c=1` zooms in on the object (the box plus 40 % around it, docs/56). The URL is signed
  (HMAC, expires after `SIGHTING_TTL_S`) by the Ask session, so a phone can show it without a token in
  the URL and nobody can enumerate keyframes. Signing the URL starts rendering the mask in the background
  (SAM 2 loads on its first use, ~10 s), so the image is usually ready by the time the phone fetches it,
  while the answer is being spoken.

Console only (router):
- `GET /api/memory`: status, keyframe count and recent sessions.
- `GET /memory/keyframes/{id}.jpg`: a keyframe (Devices tab thumbnails).
- `POST /api/memory/sessions/{session}/delete`: remove a session's keyframes and files.
"""

from __future__ import annotations

import asyncio
from collections import OrderedDict
from collections.abc import Awaitable, Callable
import hashlib
import hmac
import logging
import secrets
import time
from typing import Any
from urllib.parse import urlencode

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response

from basir.ask.tools import Sighting
from basir.core.priority import QUESTION, WORKER_CALLER
from basir.memory.models import mask_overlay, zoom_crop

logger = logging.getLogger("basir.api.memory")

router = APIRouter()
phone_router = APIRouter()

SIGHTING_TTL_S = 24 * 3600
MASK_CACHE = 64


class SightingLinks:
    """Signs and checks sighting image URLs; renders each overlay once, starting when it is signed."""

    def __init__(
        self,
        secret: bytes | None = None,
        renderer: Callable[[str, str, str], Awaitable[bytes]] | None = None,
    ) -> None:
        self.secret = secret or secrets.token_bytes(32)  # per process: links die with a restart
        self.renderer = renderer  # (keyframe id, box, phrase) -> JPEG with the mask drawn
        self._cache: OrderedDict[str, bytes] = OrderedDict()
        self._pending: dict[str, asyncio.Task[bytes]] = {}

    def _sign(self, keyframe_id: str, box: str, phrase: str, expires: int) -> str:
        message = f"{keyframe_id}|{box}|{phrase}|{expires}".encode()
        return hmac.new(self.secret, message, hashlib.sha256).hexdigest()[:32]

    def url(self, sighting: Sighting, phrase: str) -> str:
        expires = int(time.time() + SIGHTING_TTL_S)
        box = ",".join(f"{v:.1f}" for v in sighting.box)
        query = {"k": sighting.keyframe_id, "b": box, "p": phrase, "e": expires}
        self.prefetch(sighting.keyframe_id, box, phrase)
        return "/memory/sighting.jpg?" + urlencode(
            query | {"s": self._sign(sighting.keyframe_id, box, phrase, expires)}
        )

    def verify(self, k: str, b: str, p: str, e: int, s: str) -> bool:
        return e >= time.time() and hmac.compare_digest(self._sign(k, b, p, e), s)

    def prefetch(self, k: str, b: str, p: str) -> None:
        """Start rendering in the background, if there is a renderer and an event loop."""
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return
        if self.renderer is not None and self.cached(f"{k}|{b}|{p}") is None:
            self._task(k, b, p).add_done_callback(_ignore_failure)

    async def image(self, k: str, b: str, p: str) -> bytes:
        """The overlay: cached, being rendered (awaited), or rendered now."""
        if (jpeg := self.cached(f"{k}|{b}|{p}")) is not None:
            return jpeg
        return await self._task(k, b, p)

    def _task(self, k: str, b: str, p: str) -> asyncio.Task[bytes]:
        key = f"{k}|{b}|{p}"
        if key not in self._pending:
            if self.renderer is None:
                raise RuntimeError("no renderer")
            self._pending[key] = asyncio.create_task(self._render(key, k, b, p))
        return self._pending[key]

    async def _render(self, key: str, k: str, b: str, p: str) -> bytes:
        assert self.renderer is not None
        WORKER_CALLER.set(QUESTION)  # this task's own context: the picture the user is waiting for
        try:
            jpeg = await self.renderer(k, b, p)
            self.keep(key, jpeg)
            return jpeg
        finally:
            self._pending.pop(key, None)

    def cached(self, key: str) -> bytes | None:
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        return None

    def keep(self, key: str, jpeg: bytes) -> None:
        self._cache[key] = jpeg
        while len(self._cache) > MASK_CACHE:
            self._cache.popitem(last=False)


def _ignore_failure(task: asyncio.Task[bytes]) -> None:
    if not task.cancelled():
        task.exception()  # a failed prefetch is retried, and reported, when the image is fetched


async def render_sighting(app: Any, k: str, b: str, p: str) -> bytes:
    """The keyframe with the object's SAM 2 mask and box drawn (just the box if SAM fails)."""
    memory = getattr(app.state, "memory", None)
    if memory is None:
        raise HTTPException(503, "the keyframe memory is off")
    keyframe = await memory.store.get(k)
    if keyframe is None:
        raise HTTPException(404, "this keyframe was deleted")
    original = memory.store.path(keyframe).read_bytes()
    box = [float(v) for v in b.split(",")] if b else None
    mask = None
    if box:
        try:
            mask = await memory.perception.segment(original, box)
        except Exception as err:
            logger.warning("SAM 2 mask for keyframe %s failed: %s", k, err)
    return mask_overlay(original, box, mask, p)


def _console(request: Request) -> Any:
    return getattr(request.app.state, "console", request.app)


@phone_router.get("/memory/sighting.jpg", include_in_schema=False)
async def sighting_image(request: Request, k: str, b: str, p: str, e: int, s: str, c: int = 0) -> Response:
    app = _console(request)
    links: SightingLinks = app.state.sighting_links
    if not links.verify(k, b, p, e, s):
        raise HTTPException(403, "this link is not valid or has expired")
    if not k:  # a sighting without a keyframe (links made before 2026-12-14): nothing to draw on
        raise HTTPException(404, "this sighting has no picture")
    if links.renderer is None:
        raise HTTPException(503, "the keyframe memory is off")
    jpeg = await links.image(k, b, p)
    if c:  # the zoomed view: the same signed picture, only less of it (docs/56)
        try:
            box = [float(v) for v in b.split(",")]
        except ValueError as err:
            raise HTTPException(400, "bad box") from err
        if len(box) == 4:
            jpeg = await asyncio.to_thread(zoom_crop, jpeg, box)
    return Response(jpeg, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=86400"})


@router.get("/api/memory")
async def memory_status(request: Request) -> JSONResponse:
    memory = getattr(request.app.state, "memory", None)
    if memory is None:
        return JSONResponse({"on": False, "reason": getattr(request.app.state, "memory_off_reason", "")})
    return JSONResponse(
        {
            "on": True,
            "keyframes": await memory.store.count(),
            "sessions": await memory.store.sessions(),
            **memory.status(),
        }
    )


@router.get("/memory/keyframes/{keyframe_id}.jpg", include_in_schema=False)
async def keyframe_image(request: Request, keyframe_id: str) -> Response:
    memory = getattr(request.app.state, "memory", None)
    if memory is None:
        raise HTTPException(503, "the keyframe memory is off")
    try:
        keyframe = await memory.store.get(keyframe_id)
    except Exception as err:  # not a uuid
        raise HTTPException(404, "no such keyframe") from err
    if keyframe is None:
        raise HTTPException(404, "no such keyframe")
    return Response(memory.store.path(keyframe).read_bytes(), media_type="image/jpeg")


@router.post("/api/memory/sessions/{session}/delete")
async def delete_session(request: Request, session: str) -> HTMLResponse:
    memory = getattr(request.app.state, "memory", None)
    if memory is None:
        raise HTTPException(503, "the keyframe memory is off")
    removed = await memory.store.delete_session(session)
    logger.info("Deleted %d keyframes of session %s", removed, session)
    return await memory_partial(request)


@router.get("/partials/memory", include_in_schema=False)
async def memory_partial(request: Request) -> HTMLResponse:
    from basir.api.ui import templates

    memory = getattr(request.app.state, "memory", None)
    context: dict[str, Any] = {"on": memory is not None, "reason": getattr(request.app.state, "memory_off_reason", "")}
    if memory is not None:
        try:
            context |= {
                "keyframes": await memory.store.count(),
                "sessions": await memory.store.sessions(),
                **memory.status(),
            }
        except Exception as err:
            context |= {"on": False, "reason": f"its database is unreachable ({type(err).__name__})"}
    context["now"] = time.time()
    return templates.TemplateResponse(request, "partials/memory.html", context)
