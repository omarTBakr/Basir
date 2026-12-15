"""Console routes for the review log (docs/51): the kept Ask turns of every session, and deleting them.

Console only (loopback): the phone listener never mounts this router.
- `GET /api/review`: the kept sessions, newest first.
- `GET /api/review/{session}`: that session's turns.
- `GET /review/{session}/{name}.jpg`: a picture a turn showed (faces blurred).
- `POST /api/review/{session}/delete`, `POST /api/review/delete-all`.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse

from basir.ask.review import ReviewLog

router = APIRouter()


def _log(request: Request) -> ReviewLog:
    review = getattr(request.app.state, "review", None)
    if review is None:
        raise HTTPException(404, "the review log is off (REVIEW_LOG)")
    return review


@router.get("/api/review")
def review_sessions(request: Request) -> dict[str, Any]:
    review = getattr(request.app.state, "review", None)
    return {"on": review is not None, "sessions": review.sessions() if review is not None else []}


@router.get("/api/review/{session}")
def review_turns(request: Request, session: str) -> dict[str, Any]:
    turns = _log(request).turns(session)
    if not turns:
        raise HTTPException(404, "no such session in the review log")
    return {"session": session, "turns": turns}


@router.get("/review/{session}/{name}", include_in_schema=False)
def review_picture(request: Request, session: str, name: str) -> FileResponse:
    path = _log(request).picture_path(session, name)
    if path is None:
        raise HTTPException(404, "no such picture")
    return FileResponse(path, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=3600"})


@router.post("/api/review/delete-all")
def review_delete_all(request: Request) -> JSONResponse:
    return JSONResponse({"deleted": _log(request).delete_all()})


@router.post("/api/review/{session}/delete")
def review_delete(request: Request, session: str) -> JSONResponse:
    if not _log(request).delete(session):
        raise HTTPException(404, "no such session in the review log")
    return JSONResponse({"deleted": 1})
