"""Every Ask turn kept on the laptop for review (docs/51).

The session end erases a phone's conversations in the Console and its Langfuse traces (docs/48), which left nothing
to check when an answer went wrong. With `REVIEW_LOG` on (the default, the user's choice of 2026-12-14), each turn is
also appended to `<data_dir>/review/<session>/turns.jsonl`: the question, the prompt versions, every tool call with
its result, the answer, which model answered and how long it took. The picture the phone was shown (the keyframe with
the object's mask) is saved next to it as `<turn>_<n>.jpg`, with faces blurred. Nothing here leaves the laptop, and
the files stay until they are deleted from the Conversations tab.

`ReviewLog.recorder(device, client)` returns a trace callback that takes the same events as the Console monitor
(`AskSession.trace`); `AskServices.session` hands every session both.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
import json
import logging
from pathlib import Path
import re
import shutil
import threading
import time
from typing import Any

logger = logging.getLogger(__name__)

TURNS = "turns.jsonl"
NAME = re.compile(r"^[\w.-]{1,160}$")  # session folders and picture names: no path separators
PICTURES_PER_TURN = 3
MAX_TEXT = 4000

Picture = Callable[[str, str, str], Awaitable[bytes]]  # (keyframe id, "x0,y0,x1,y1", phrase) -> JPEG
FindFaces = Callable[[bytes], Awaitable[list[Any]]]  # basir.memory.service.WorkerPerception.faces
Trace = Callable[..., None]


def _clip(value: Any, limit: int = MAX_TEXT) -> Any:
    if isinstance(value, str):
        return value if len(value) <= limit else value[:limit] + "…"
    return value


def _sightings(result: dict[str, Any]) -> list[dict[str, Any]]:
    keep = (
        "keyframe_id",
        "box",
        "det_score",
        "score",
        "seen",
        "directions",
        "position",
        "world",
        "session",
        "check",
    )
    return [{k: s.get(k) for k in keep if k in s} for s in result.get("sightings") or [] if isinstance(s, dict)]


def tool_record(name: str, arguments: Any, result: dict[str, Any]) -> dict[str, Any]:
    """What the log keeps of one tool call: its arguments, status, message and the places found."""
    record: dict[str, Any] = {"name": name, "arguments": _clip(arguments), "status": result.get("status")}
    for key in ("message", "phrase", "phrase_en", "described", "checked", "why"):
        if result.get(key):
            record[key] = _clip(result[key])
    sightings = _sightings(result)
    if sightings:
        record["sightings"] = sightings
    return record


class ReviewLog:
    """The turns of every session, one folder per session under `folder`."""

    def __init__(
        self,
        folder: Path,
        root_of: Callable[[str], str | None] | None = None,
        picture: Picture | None = None,
        find_faces: FindFaces | None = None,
        blur: Callable[[bytes, list[Any]], bytes] | None = None,
    ) -> None:
        self.folder = folder
        self.root_of = root_of or (lambda device: None)  # SessionLifetime.base: the phone session's name
        self.picture = picture
        self.find_faces = find_faces
        self.blur = blur
        self._lock = threading.Lock()
        self._tasks: set[asyncio.Task[None]] = set()

    # --- writing ---------------------------------------------------------------------------

    def session_name(self, device: str | None, client: str) -> str:
        """The folder of a turn: the phone's session, else the client and today's date."""
        root = self.root_of(device) if device else None
        name = root or f"{device or client}_{time.strftime('%Y%m%d')}"
        name = re.sub(r"[^\w.-]", "_", name)[:160]
        return name or "unknown"

    def recorder(self, device: str | None, client: str) -> Trace:
        """A trace callback for one Ask session: never raises into the conversation."""
        state: dict[str, Any] = {}

        def record(kind: str, **data: Any) -> None:
            try:
                self._record(state, device, client, kind, data)
            except Exception:
                logger.exception("Review log could not record %s", kind)

        return record

    def _record(self, state: dict[str, Any], device: str | None, client: str, kind: str, data: dict[str, Any]) -> None:
        if kind == "turn_start":
            state.clear()
            state.update(
                id=f"{time.time():.3f}".replace(".", ""),
                t=time.time(),
                t0=data.get("t0") or time.perf_counter(),
                session=self.session_name(device, client),
                device=device,
                client=client,
                question=_clip(data.get("text", "")),
                lang=data.get("lang"),
                source=data.get("source", "typed"),
                prompts=[],
                tools=[],
                answered_by=[],
            )
            return
        if not state:
            return
        if kind == "llm_request":
            for label in data.get("prompts") or []:
                if label not in state["prompts"]:
                    state["prompts"].append(label)
        elif kind == "llm_done":
            if data.get("answered_by"):
                state["answered_by"].append(data["answered_by"])
        elif kind == "tool":
            raw = data.get("result")
            result: dict[str, Any] = raw if isinstance(raw, dict) else {}
            state["tools"].append(tool_record(str(data.get("name")), data.get("arguments"), result))
        elif kind == "interrupted":
            state["interrupted"] = True
        elif kind in ("turn_end", "turn_error"):
            turn = {k: v for k, v in state.items() if k != "t0"}
            turn["latency_s"] = round(time.perf_counter() - state["t0"], 2)
            if kind == "turn_end":
                turn["answer"] = _clip(data.get("answer", ""))
            else:
                turn["error"] = _clip(str(data.get("detail", "")))
            state.clear()
            turn["pictures"] = self._schedule_pictures(turn)
            self._append(turn)

    def _append(self, turn: dict[str, Any]) -> None:
        folder = self.folder / turn["session"]
        line = json.dumps(turn, ensure_ascii=False, default=str)
        with self._lock:
            folder.mkdir(parents=True, exist_ok=True)
            with (folder / TURNS).open("a", encoding="utf-8") as f:
                f.write(line + "\n")

    def _schedule_pictures(self, turn: dict[str, Any]) -> list[str]:
        """Start saving the pictures shown for this turn's finds; returns their file names."""
        if self.picture is None:
            return []
        wanted: list[tuple[str, str, str, str]] = []
        for tool in turn["tools"]:
            phrase = str(tool.get("phrase") or "")  # the phone's picture is keyed on result.phrase: reuse it
            for s in tool.get("sightings") or []:
                if s.get("keyframe_id") and len(wanted) < PICTURES_PER_TURN:
                    box = ",".join(f"{float(v):.1f}" for v in s.get("box") or [])
                    wanted.append((f"{turn['id']}_{len(wanted) + 1}.jpg", str(s["keyframe_id"]), box, phrase))
        if not wanted:
            return []
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return []
        folder = self.folder / turn["session"]
        task = loop.create_task(self._save_pictures(folder, wanted))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return [w[0] for w in wanted]

    async def _save_pictures(self, folder: Path, wanted: list[tuple[str, str, str, str]]) -> None:
        assert self.picture is not None
        for name, keyframe, box, phrase in wanted:
            try:
                jpeg = await self.picture(keyframe, box, phrase)
                if self.find_faces is not None and self.blur is not None:
                    faces = await self.find_faces(jpeg)
                    if faces:
                        jpeg = await asyncio.to_thread(self.blur, jpeg, [f.box for f in faces])
                await asyncio.to_thread(self._write, folder / name, jpeg)
            except Exception as e:  # a deleted keyframe, the worker busy: the turn line is still there
                logger.warning("Review picture %s not saved: %r", name, e)

    def _write(self, path: Path, data: bytes) -> None:
        with self._lock:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)

    async def drain(self) -> None:
        """Wait for the pictures being saved (tests, shutdown)."""
        if self._tasks:
            await asyncio.gather(*list(self._tasks), return_exceptions=True)

    # --- reading and deleting (the Conversations tab) -----------------------------------------

    def _folder(self, session: str) -> Path | None:
        if not NAME.match(session) or session in (".", ".."):
            return None
        path = self.folder / session
        return path if path.is_dir() else None

    def sessions(self) -> list[dict[str, Any]]:
        """Every kept session, newest first: name, device, turns, first and last time, last question."""
        out: list[dict[str, Any]] = []
        if not self.folder.is_dir():
            return out
        for path in self.folder.iterdir():
            turns = self.turns(path.name) if path.is_dir() else []
            if not turns:
                continue
            out.append(
                {
                    "session": path.name,
                    "device": turns[-1].get("device") or turns[-1].get("client"),
                    "turns": len(turns),
                    "first": turns[0].get("t"),
                    "last": turns[-1].get("t"),
                    "last_question": turns[-1].get("question"),
                    "problems": sum(1 for t in turns if t.get("error") or not t.get("tools")),
                }
            )
        return sorted(out, key=lambda s: s["last"] or 0, reverse=True)

    def turns(self, session: str) -> list[dict[str, Any]]:
        folder = self._folder(session)
        if folder is None or not (folder / TURNS).is_file():
            return []
        out = []
        for line in (folder / TURNS).read_text(encoding="utf-8").splitlines():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return out

    def picture_path(self, session: str, name: str) -> Path | None:
        folder = self._folder(session)
        if folder is None or not NAME.match(name) or not name.endswith(".jpg"):
            return None
        path = folder / name
        return path if path.is_file() else None

    def delete(self, session: str) -> bool:
        folder = self._folder(session)
        if folder is None:
            return False
        with self._lock:
            shutil.rmtree(folder, ignore_errors=True)
        logger.info("Review log of session %s deleted", session)
        return True

    def delete_all(self) -> int:
        names = [s["session"] for s in self.sessions()]
        return sum(self.delete(n) for n in names)


def fan_out(*traces: Trace | None) -> Trace | None:
    """One trace callback that calls each of `traces` (None ones skipped)."""
    live = [t for t in traces if t is not None]
    if not live:
        return None
    if len(live) == 1:
        return live[0]

    def record(kind: str, **data: Any) -> None:
        for t in live:
            t(kind, **data)

    return record
