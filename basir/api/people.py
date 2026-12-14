"""The People tab: who was introduced in each phone session, and Remove / Edit (docs/41).

GET    /people                    the tab (cards refresh every 5 s)
GET    /partials/people           the cards: face, name, relation, notes, last seen, session
GET    /api/people?session=       the same as JSON
GET    /people/{id}/thumb.jpg     a person's face thumbnail
POST   /api/people/{id}           edit: form fields name, relation, notes (returns the card)
DELETE /api/people/{id}           forget them: their row, face embeddings and thumbnail
GET    /partials/people/live      faces in view now on every connected phone (refreshes every 2 s, 2026-12-14)
GET    /people/live/{device}/{camera}/{index}.jpg  one of those faces, cropped from its frame
POST   /api/people/live/{device}/introduce  name a face in view: form fields name, relation, box ("x0,y0,x1,y1")
GET    /owners/{device}/thumb.jpg  the phone owner's face (docs/42)
DELETE /api/owners/{device}       forget the phone owner's face (Basir learns it again from the front camera)

People live only as long as their phone session; when it ends they are erased with it. A phone owner's face (docs/42)
is kept across sessions, so Basir never asks about the person holding the phone.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any
import uuid

from fastapi import APIRouter, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response

router = APIRouter()

MAX_FIELD = {"name": 60, "relation": 60, "notes": 500}


def _store(request: Request) -> Any:
    memory = getattr(request.app.state, "memory", None)
    if memory is None:
        raise HTTPException(503, "the keyframe memory is off")
    return memory.store


def _id(value: str) -> str:
    try:
        return str(uuid.UUID(value))
    except ValueError as err:
        raise HTTPException(404, "no such person") from err


@router.get("/people", include_in_schema=False)
def people_page(request: Request) -> HTMLResponse:
    from basir.api.ui import templates

    return templates.TemplateResponse(request, "people.html", {"page": "people", "title": "People"})


async def _listing(request: Request, session: str | None) -> dict[str, Any]:
    memory = getattr(request.app.state, "memory", None)
    if memory is None:
        return {"on": False, "reason": getattr(request.app.state, "memory_off_reason", ""), "people": []}
    if getattr(request.app.state, "people", None) is None:
        reason = "the face model is not installed (docs/41)" if request.app.state.settings.people else "PEOPLE=false"
        return {"on": False, "reason": reason, "people": []}
    try:
        people = await memory.store.people(session=(session or "").strip() or None)
    except Exception as err:
        return {"on": False, "reason": f"its database is unreachable ({type(err).__name__})", "people": []}
    owners = await memory.store.owners() if hasattr(memory.store, "owners") else []
    return {
        "on": True,
        "owners": owners,
        "people": [p.as_dict() for p in people],
        "sessions": sorted({p.session for p in people}),
        "grace_s": request.app.state.settings.session_end_grace_s,
    }


@router.get("/api/people")
async def people_api(request: Request, session: str | None = None) -> JSONResponse:
    return JSONResponse(await _listing(request, session))


@router.get("/partials/people", include_in_schema=False)
async def people_partial(request: Request, session: str | None = None) -> HTMLResponse:
    from basir.api.ui import templates

    context = await _listing(request, session)
    context["now"] = time.time()
    return templates.TemplateResponse(request, "partials/people.html", context)


@router.get("/people/{person_id}/thumb.jpg", include_in_schema=False)
async def person_thumb(request: Request, person_id: str) -> Response:
    store = _store(request)
    person = await store.get_person(_id(person_id))
    if person is None or person.thumb_path is None:
        raise HTTPException(404, "no thumbnail")
    path = store.keyframe_dir / person.thumb_path
    if not path.is_file():
        raise HTTPException(404, "no thumbnail")
    return Response(path.read_bytes(), media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@router.post("/api/people/{person_id}")
async def person_edit(
    request: Request, person_id: str, name: str = Form(...), relation: str = Form(""), notes: str = Form("")
) -> Response:
    store = _store(request)
    values = {
        k: " ".join(v.split())[: MAX_FIELD[k]] for k, v in (("name", name), ("relation", relation), ("notes", notes))
    }
    if not values["name"]:
        raise HTTPException(400, "a person needs a name")
    person = await store.update_person(_id(person_id), **values)
    if person is None:
        raise HTTPException(404, "no such person")
    if (service := getattr(request.app.state, "people", None)) is not None:
        await service.edited(person)
    if request.headers.get("hx-request"):
        from basir.api.ui import templates

        return templates.TemplateResponse(
            request, "partials/person_card.html", {"p": person.as_dict(), "now": time.time()}
        )
    return JSONResponse(person.as_dict())


@router.delete("/api/people/{person_id}")
async def person_remove(request: Request, person_id: str) -> Response:
    pid = _id(person_id)
    service = getattr(request.app.state, "people", None)
    person = await service.forget_person(pid) if service is not None else await _store(request).delete_person(pid)
    if person is None:
        raise HTTPException(404, "no such person")
    if request.headers.get("hx-request"):
        return HTMLResponse("")  # the card goes
    return JSONResponse({"removed": person.id, "name": person.name})


async def _live(request: Request) -> dict[str, Any]:
    """Every connected phone: which camera streams, the faces in view now, the owner's face learnt or not."""
    service = getattr(request.app.state, "people", None)
    ingest = getattr(request.app.state, "ingest", None)
    if service is None or ingest is None:
        return {"on": False, "phones": []}
    now = time.time()
    phones = []
    for device in sorted(ingest.devices.sessions):
        live = service.live(device, now)
        live["owner"] = await service.owner_known(device)
        live["checked_ago"] = None if live["checked"] is None else now - live["checked"]
        phones.append(live)
    return {"on": True, "phones": phones, "stamp": int(now)}


@router.get("/partials/people/live", include_in_schema=False)
async def people_live_partial(request: Request) -> HTMLResponse:
    from basir.api.ui import templates

    return templates.TemplateResponse(request, "partials/people_live.html", await _live(request))


@router.get("/people/live/{device}/{camera}/{index}.jpg", include_in_schema=False)
async def people_live_crop(request: Request, device: str, camera: str, index: int) -> Response:
    service = getattr(request.app.state, "people", None)
    if service is None or camera not in ("back", "front"):
        raise HTTPException(404, "no such face")
    jpeg = await asyncio.to_thread(service.live_crop, _device(device), camera, index)
    if jpeg is None:
        raise HTTPException(404, "no such face")
    return Response(jpeg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@router.post("/api/people/live/{device}/introduce")
async def people_live_introduce(
    request: Request, device: str, name: str = Form(...), relation: str = Form(""), box: str = Form("")
) -> Response:
    """Name a face in view on a phone (the Console's Name this face); the phone treats it like "this is …"."""
    service = getattr(request.app.state, "people", None)
    if service is None:
        raise HTTPException(503, "people are off")
    name, relation = " ".join(name.split())[: MAX_FIELD["name"]], " ".join(relation.split())[: MAX_FIELD["relation"]]
    if not name:
        raise HTTPException(400, "a person needs a name")
    try:
        chosen = [float(v) for v in box.split(",")] if box.strip() else None
    except ValueError as err:
        raise HTTPException(400, "box: four numbers x0,y0,x1,y1") from err
    if chosen is not None and len(chosen) != 4:
        raise HTTPException(400, "box: four numbers x0,y0,x1,y1")
    answer = await service.introduce(_device(device), name, relation, box=chosen)
    if request.headers.get("hx-request"):
        from basir.api.ui import templates

        context = await _live(request) | {"message": answer.message.split(" Now ask")[0], "status": answer.status}
        return templates.TemplateResponse(request, "partials/people_live.html", context)
    return JSONResponse({"status": answer.status, "message": answer.message})


@router.get("/owners/{device}/thumb.jpg", include_in_schema=False)
async def owner_thumb(request: Request, device: str) -> Response:
    store = _store(request)
    owner = next((o for o in await store.owners() if o["device"] == _device(device)), None)
    if owner is None or not owner["thumb_path"]:
        raise HTTPException(404, "no thumbnail")
    path = store.keyframe_dir / owner["thumb_path"]
    if not path.is_file():
        raise HTTPException(404, "no thumbnail")
    return Response(path.read_bytes(), media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@router.delete("/api/owners/{device}")
async def owner_remove(request: Request, device: str) -> Response:
    device = _device(device)
    service = getattr(request.app.state, "people", None)
    removed = await service.forget_owner(device) if service is not None else await _store(request).delete_owner(device)
    if not removed:
        raise HTTPException(404, "no owner's face is kept for this phone")
    if request.headers.get("hx-request"):
        return HTMLResponse("")
    return JSONResponse({"removed": device})


def _device(value: str) -> str:
    from basir.api.protocol import valid_device_id

    if not valid_device_id(value):
        raise HTTPException(404, "no such phone")
    return value
