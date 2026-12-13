"""The People tab: who was introduced in each phone session, and Remove / Edit (docs/41).

GET    /people                    the tab (cards refresh every 5 s)
GET    /partials/people           the cards: face, name, relation, notes, last seen, session
GET    /api/people?session=       the same as JSON
GET    /people/{id}/thumb.jpg     a person's face thumbnail
POST   /api/people/{id}           edit: form fields name, relation, notes (returns the card)
DELETE /api/people/{id}           forget them: their row, face embeddings and thumbnail

People live only as long as their phone session; when it ends they are erased with it.
"""

from __future__ import annotations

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
    return {
        "on": True,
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
