"""The Guide me tab, and the floor-path planner guidance uses (docs/32, docs/33).

    GET  /guide?object=<id>           the tab: pick a connected phone and an object, start / stop, watch it
    GET  /partials/guide              the connected phones and their guidance right now
    GET  /api/guide/{device}          one phone's guidance as JSON (the tab's top-down map reads it)
    POST /api/guide                   {"device", "object_id"} or {"device", "phrase"}: start guiding that phone
    POST /api/guide/stop              {"device"}
    POST /api/guide/replan            {"device"}

The guided phone hears and sees the guidance on its Ask socket when one is open (its page shows the guidance
view); otherwise the Console still shows it. Targets come from the object catalogue: an object id, or a typed
label (the most recently seen object of that label in the phone's world).
"""

from __future__ import annotations

import time
from typing import Any
import uuid

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
import numpy as np
from pydantic import BaseModel, Field

from basir.api.protocol import DEVICE_ID
from basir.guidance.reacquire import Target
from basir.guidance.session import Route
from basir.spatial.navigation import FloorGrid, build_grid, plan_path
from basir.spatial.walked import Trail, plan_walked

router = APIRouter()

GRID_KEEP_S = 2.0  # a phone's floor grid is rebuilt from its live map at most this often
MIN_MAP_POINTS = 500


class LiveMapRoutes:
    """Floor paths for each phone (docs/38): along the floor it has walked first (basir.spatial.walked, the grid
    only adds clear shortcuts), else A* on its live map's floor grid; the grid cached for `GRID_KEEP_S`."""

    def __init__(self, maps: Any, trails: dict[str, Trail] | None = None) -> None:
        self.maps = maps
        self.trails = trails if trails is not None else {}
        self._grids: dict[str, tuple[float, FloorGrid]] = {}

    def grid(self, device: str, up: tuple[float, float, float]) -> FloorGrid | None:
        cached = self._grids.get(device)
        now = time.monotonic()
        if cached is not None and now - cached[0] < GRID_KEEP_S:
            return cached[1]
        session = self.maps.sessions.get(device)
        if session is None or len(session.vmap) < MIN_MAP_POINTS:
            return None
        points, _ = session.vmap.points()
        grid = build_grid(points, up)
        self._grids[device] = (now, grid)
        return grid

    def route_for(self, device: str) -> Route:
        def route(pose: np.ndarray, target: Target, up: tuple[float, float, float]) -> list[np.ndarray] | None:
            try:
                grid = self.grid(device, up)
            except ValueError:  # too few points, too large a world: walked path without shortcuts
                grid = None
            trail = self.trails.get(device)
            if trail is not None and trail.world == target.world:
                walked = plan_walked(trail, pose[:3, 3], target.xyz, up, target.seen_from, grid)
                if walked is not None:
                    return walked
            return None if grid is None else plan_path(grid, pose[:3, 3], target.xyz)

        return route


class GuideStart(BaseModel):
    device: str = Field(pattern=DEVICE_ID.pattern)
    object_id: str | None = None
    phrase: str | None = Field(default=None, max_length=80)


class GuideDevice(BaseModel):
    device: str = Field(pattern=DEVICE_ID.pattern)


def _guidance(request: Request) -> Any:
    ingest = getattr(request.app.state, "ingest", None)
    if ingest is None or ingest.guidance is None:
        raise HTTPException(503, "guidance is off (it needs the keyframe memory and GUIDANCE=true)")
    return ingest


async def _target(request: Request, body: GuideStart, world: str) -> Target:
    memory = getattr(request.app.state, "memory", None)
    if memory is None:
        raise HTTPException(503, "the keyframe memory is off")
    store = memory.store
    if body.object_id:
        try:
            uuid.UUID(body.object_id)
        except ValueError as err:
            raise HTTPException(404, "no such object") from err
        obj = await store.get_object(body.object_id)
        if obj is None:
            raise HTTPException(404, "no such object")
    elif body.phrase and body.phrase.strip():
        found = [o for o in await store.objects(world=world, label=body.phrase.strip().lower()) if o.xyz is not None]
        if not found:
            raise HTTPException(404, f"no {body.phrase.strip()!r} in the catalogue for this phone's world")
        obj = found[0]
    else:
        raise HTTPException(422, "give object_id or phrase")
    if obj.xyz is None:
        raise HTTPException(409, "this object has no position (its keyframe had no depth or pose)")
    if obj.world != world:
        raise HTTPException(409, f"the phone is in world {world!r}, the object in {obj.world!r}")
    seen = f"{round((time.time() - obj.last_seen) / 60)} minutes ago"
    return Target(obj.label, np.asarray(obj.xyz, dtype=np.float64), obj.world, obj.keyframe_id or "", seen)


async def _quiet(event: dict[str, Any]) -> None:
    """The sink when the phone has no Ask socket open: the Console's view still shows the guidance."""


@router.post("/api/guide")
async def guide_start(request: Request, body: GuideStart) -> JSONResponse:
    ingest = _guidance(request)
    pose = ingest.current_pose(body.device)
    if pose is None:
        raise HTTPException(409, "that phone is not streaming with a pose right now")
    target = await _target(request, body, pose.world)
    phone = request.app.state.ask.phones.get(body.device)
    sink, say, lang = (phone.send, phone.say, phone.turn_lang) if phone is not None else (_quiet, None, "en")
    ingest.guidance.start(body.device, target.phrase, [target], sink, say, lang)
    return JSONResponse(
        {"started": True, "label": target.phrase, "world": target.world, "phone_hears": phone is not None}
    )


@router.post("/api/guide/stop")
async def guide_stop(request: Request, body: GuideDevice) -> JSONResponse:
    _guidance(request).guidance.stop(body.device, "stopped from the Console")
    return JSONResponse({"stopped": True})


@router.post("/api/guide/replan")
async def guide_replan(request: Request, body: GuideDevice) -> JSONResponse:
    return JSONResponse({"replanned": _guidance(request).guidance.replan(body.device)})


def _phones(request: Request) -> list[dict[str, Any]]:
    ingest = getattr(request.app.state, "ingest", None)
    if ingest is None:
        return []
    out = []
    for device in sorted(ingest.devices.sessions):
        pose = ingest.current_pose(device)
        view = ingest.guidance.view(device) if ingest.guidance is not None else None
        out.append(
            {
                "device": device,
                "world": pose.world if pose is not None else None,
                "estimated": device in ingest.estimators,
                "guide": (view or {}).get("guide"),
            }
        )
    return out


@router.get("/api/guide/{device}")
async def guide_view(request: Request, device: str) -> JSONResponse:
    ingest = getattr(request.app.state, "ingest", None)
    view = ingest.guidance.view(device) if ingest is not None and ingest.guidance is not None else None
    return JSONResponse({"device": device, "active": view is not None, "view": view})


@router.get("/guide", include_in_schema=False)
async def guide_page(request: Request, object: str | None = None) -> HTMLResponse:
    from basir.api.ui import templates

    memory = getattr(request.app.state, "memory", None)
    objects: list[dict[str, Any]] = []
    if memory is not None:
        try:
            objects = [o.as_dict() for o in await memory.store.objects(limit=300) if o.xyz is not None]
        except Exception:  # the page still works for typed labels
            objects = []
    context = {
        "page": "guide",
        "title": "Guide me",
        "objects": objects,
        "chosen": object or "",
        "phones": _phones(request),
    }
    return templates.TemplateResponse(request, "guide.html", context)


@router.get("/partials/guide", include_in_schema=False)
async def guide_partial(request: Request) -> HTMLResponse:
    from basir.api.ui import templates

    return templates.TemplateResponse(request, "partials/guide.html", {"phones": _phones(request)})
