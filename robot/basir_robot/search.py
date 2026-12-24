"""The robot program's half of the search (docs/61): pictures of a stop's views to the laptop, its answer to ROS.

The scan node drives the search. At each stop it looks round and says so on /basir/scan_state, one `looking`
message per settled view (with where it stands and which way the camera looks) and `looked` when done. This relay
keeps the camera's next picture after each view message, sends the stop's pictures to the laptop as one
`search_look` control message, and hands the laptop's answer (a SigLIP score per view, or where it saw the thing) to
the scan node on /basir/search_hint.

Starting a search also goes through here: the laptop is asked with `locate` first. Something Basir already
remembers is gone to straight away (the scan node still looks at it again from nearer to make sure where it is);
the search drives around only when it does not.
"""

from __future__ import annotations

import asyncio
import base64
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
import logging
import time
from typing import Any

from basir_robot.camera import Camera

logger = logging.getLogger("basir_robot.search")

MAX_VIEWS = 8  # the laptop refuses more in one message
FRAME_WAIT_S = 1.0  # how long a view waits for a picture taken after its message


@dataclass(frozen=True)
class TakenView:
    x: float
    y: float
    bearing: float
    jpeg: bytes


class SearchRelay:
    def __init__(
        self,
        camera: Camera,
        ros: Any,
        send: Callable[[dict[str, Any]], Awaitable[bool]],
        loop: asyncio.AbstractEventLoop | None = None,
        hfov_deg: Callable[[], float] | None = None,
    ) -> None:
        self.camera, self.ros, self.send, self.loop = camera, ros, send, loop
        self.hfov_deg = hfov_deg  # the camera's horizontal field of view, so the laptop turns a box into a bearing
        self.pending: str | None = None  # the search waiting for its `located` answer
        self.label: str | None = None  # the search running
        self.views: list[TakenView] = []
        self.first_view_at: float | None = None  # monotonic time of the stop's first view

    # ---- starting ----
    async def start(self, q: str) -> bool:
        """Ask the laptop whether it already knows where it is; `located` goes on from there."""
        self.pending = q.strip()
        return await self.send({"type": "locate", "q": self.pending, "sure": True})  # a doubtful find: search

    def located(self, reply: dict[str, Any]) -> str | None:
        """The answer to a `locate`: drive to it when found (also for "Take me there"), else start the search when one
        asked. Returns why a search could not start, or None."""
        q = str(reply.get("q") or "").strip()
        searching = self.pending is not None and self.pending == q
        found = bool(reply.get("found") and reply.get("position"))
        if not searching:
            if found:  # "Take me there"
                self.ros.goto(reply["position"], str(reply.get("label") or q))
            return None
        self.pending = None
        # remembered: the search only makes sure where (a remembered place's distance can be far off)
        target = [float(v) for v in reply["position"][:3]] if found else None
        seen_from = reply.get("from") if found else None
        if not self.ros.search(q, target, seen_from):
            return "The robot's navigation is still starting. Try again in a few seconds."
        self.label, self.views = q, []
        return None

    # ---- the stops ----
    def on_state(self, state: dict[str, Any]) -> None:
        """/basir/scan_state, on the ROS thread: the work moves to the program's event loop."""
        if state.get("search") is None:
            return
        kind = state.get("state")
        if kind == "looking" and "view" in state:
            work: Awaitable[Any] = self.view(state, time.monotonic())
        elif kind == "looked":
            work = self.looked(str(state["search"]))
        elif kind in ("found", "not_found", "stopped"):
            self.label, self.views = None, []
            return
        else:
            return
        if self.loop is not None:
            asyncio.run_coroutine_threadsafe(work, self.loop)  # type: ignore[arg-type]

    async def view(self, state: dict[str, Any], said_at: float) -> None:
        """Keep the first picture taken after the view's message (the servos had settled before it)."""
        deadline = said_at + FRAME_WAIT_S
        while True:
            shot = self.camera.latest()
            if shot is not None and shot.taken >= said_at:
                break
            if time.monotonic() > deadline:
                return
            await asyncio.sleep(0.03)
        try:
            taken = TakenView(float(state["x"]), float(state["y"]), float(state["bearing"]), shot.jpeg)
        except (KeyError, TypeError, ValueError):
            return
        if not self.views:
            self.first_view_at = said_at
        self.views = [*self.views, taken][-MAX_VIEWS:]

    async def looked(self, label: str) -> bool:
        """The stop's pictures to the laptop, once its views are in."""
        await asyncio.sleep(0.1)  # a last view still waiting on its picture
        views, self.views = self.views, []
        first, self.first_view_at = self.first_view_at, None
        message = {
            "type": "search_look",
            "q": label,
            # the laptop counts only what it saw since this stop began, not a place remembered from before
            "since_s": round(time.monotonic() - first + 3.0, 1) if first is not None else 30.0,
            **({"hfov_deg": round(float(self.hfov_deg()), 2)} if self.hfov_deg is not None else {}),
            "views": [
                {"x": v.x, "y": v.y, "bearing": v.bearing, "jpeg": base64.b64encode(v.jpeg).decode("ascii")}
                for v in views
            ],
        }
        if not await self.send(message):
            self.ros.search_hint({"scores": [], "found": None})  # no laptop: the search goes on by distance alone
            return False
        return True

    def answered(self, reply: dict[str, Any]) -> None:
        """The laptop's `search_look` reply, to the scan node."""
        found = None
        if reply.get("found") and reply.get("position"):
            x, y, z = (float(v) for v in reply["position"][:3])
            found = {"x": x, "y": y, "z": z, "label": str(reply.get("label") or reply.get("q") or "")}
            if reply.get("from"):
                found["from"] = [float(v) for v in reply["from"][:3]]
        elif reply.get("found") and reply.get("ray"):  # seen in this stop's pictures: a bearing, the map gives the rest
            x, y, bearing = (float(v) for v in reply["ray"][:3])
            found = {"ray": [x, y, bearing], "label": str(reply.get("label") or reply.get("q") or "")}
        self.ros.search_hint({"scores": reply.get("scores") or [], "found": found})
