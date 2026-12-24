"""The Objects tab: the background object catalogue (docs/33).

GET  /objects                     the tab (cards refresh every 5 s)
GET  /partials/objects            the cards: thumbnail, label, world, last seen, sightings, Guide me
GET  /api/objects?world=&label=   the same as JSON
GET  /objects/{id}/thumb.jpg      an object's mask thumbnail
POST /api/objects/clear           forget the catalogue and scan every keyframe again (not of ended sessions)
DELETE /api/objects/{id}          remove one object, its thumbnail and its sightings (docs/41)
POST /api/home_scan/forget        forget the scanned room: its keyframes, sightings and objects (docs/57)
"""

from __future__ import annotations

import time
from typing import Any
import uuid

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, Response

from basir.memory.store_sessions import SCAN_PREFIX

router = APIRouter()


def _store(request: Request) -> Any:
    memory = getattr(request.app.state, "memory", None)
    if memory is None:
        raise HTTPException(503, "the keyframe memory is off")
    return memory.store


def _filter(value: str | None) -> str | None:
    value = (value or "").strip()
    return value or None


@router.get("/objects", include_in_schema=False)
def objects_page(request: Request, label: str | None = None) -> HTMLResponse:
    from basir.api.ui import templates

    return templates.TemplateResponse(
        request, "objects.html", {"page": "objects", "title": "Objects", "label": _filter(label) or ""}
    )


async def _listing(request: Request, world: str | None, label: str | None) -> dict[str, Any]:
    memory = getattr(request.app.state, "memory", None)
    catalogue = getattr(request.app.state, "catalogue", None)
    if memory is None:
        return {"on": False, "reason": getattr(request.app.state, "memory_off_reason", ""), "objects": []}
    store = memory.store
    try:
        objects = await store.objects(world=_filter(world), label=_filter(label))
        pending = await store.uncatalogued_count()
        home = request.app.state.settings.home_world
        sessions = getattr(store, "world_sessions", None)
        scans = await sessions(home, SCAN_PREFIX) if home and sessions is not None else []
    except Exception as err:
        return {"on": False, "reason": f"its database is unreachable ({type(err).__name__})", "objects": []}
    return {
        "on": True,
        "catalogue": catalogue.status() if catalogue is not None else None,
        "pending": pending,
        "objects": [o.as_dict() for o in objects],
        "worlds": sorted({o.world for o in objects}),
        "home_scan": scans[-1] if scans else None,  # docs/57
        "home_world": home,
    }


@router.get("/api/objects")
async def objects_api(request: Request, world: str | None = None, label: str | None = None) -> JSONResponse:
    return JSONResponse(await _listing(request, world, label))


@router.get("/partials/objects", include_in_schema=False)
async def objects_partial(request: Request, world: str | None = None, label: str | None = None) -> HTMLResponse:
    from basir.api.ui import templates

    context = await _listing(request, world, label)
    context["now"] = time.time()
    return templates.TemplateResponse(request, "partials/objects.html", context)


@router.get("/objects/{object_id}/thumb.jpg", include_in_schema=False)
async def object_thumb(request: Request, object_id: str) -> Response:
    store = _store(request)
    try:
        uuid.UUID(object_id)
    except ValueError as err:
        raise HTTPException(404, "no such object") from err
    obj = await store.get_object(object_id)
    if obj is None or obj.thumb_path is None:
        raise HTTPException(404, "no thumbnail")
    return Response((store.keyframe_dir / obj.thumb_path).read_bytes(), media_type="image/jpeg")


@router.post("/api/objects/clear")
async def objects_clear(request: Request) -> JSONResponse:
    removed = await _store(request).clear_objects()
    return JSONResponse({"removed": removed})


@router.post("/api/home_scan/forget", response_class=PlainTextResponse)
async def home_scan_forget(request: Request) -> str:
    """Forget the scanned room (docs/57): live sessions stop joining it until the room is scanned again."""
    store = _store(request)
    home = request.app.state.settings.home_world
    scans = await store.world_sessions(home, SCAN_PREFIX) if home else []
    for session in scans:
        await store.delete_session(session)
    objects = await store.clear_world_objects(home) if scans else 0
    detached = await store.detach_world(home, SCAN_PREFIX) if scans else []
    return f"forgot the room scan: {len(scans)} scan(s), {objects} objects; {len(detached)} sessions back on their own"


@router.delete("/api/objects/{object_id}")
async def object_remove(request: Request, object_id: str) -> Response:
    """Remove one object (it comes back only if the camera sees it again)."""
    try:
        uuid.UUID(object_id)
    except ValueError as err:
        raise HTTPException(404, "no such object") from err
    obj = await _store(request).delete_object(object_id, request.app.state.settings.catalogue_merge_m)
    if obj is None:
        raise HTTPException(404, "no such object")
    if (teach := getattr(request.app.state, "teach", None)) is not None:
        teach.removed(obj.id)  # docs/42: a taught object is not recognised any more
    if request.headers.get("hx-request"):
        return HTMLResponse("")  # the card goes
    return JSONResponse({"removed": obj.id, "label": obj.label})
