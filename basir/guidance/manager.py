"""Runs one `GuidanceSession` per device next to ingest, never in its way.

    manager.start(device, phrase, targets, sink, say, lang)   # after a "where is …?" answer
    manager.submit(frame, world)                                # every posed frame (ingest); O(1), never blocks
    manager.stop(device, why)                                   # a new question, the asker left, …

Each active device has a newest-frame slot and one task: it turns the newest frame into a `LiveFrame` (depth
decoded off the event loop), steps the session and hands the events to `sink` (the asking socket) and their
spoken lines to `say`. `view(device)` is what the Console's Live tab draws over the frame.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from contextlib import suppress
from dataclasses import dataclass, field
import logging
import time
from typing import Any

import numpy as np

from basir.api.framebus import QueuedFrame
from basir.api.rgbd import decode_depth
from basir.core.geometry import WEBXR_UP
from basir.core.priority import GUIDANCE, WORKER_CALLER
from basir.guidance.looks import LOOKS_UNSURE, SameObjectCheck
from basir.guidance.reacquire import LOOKS_MIN, LiveFrame, Looks, Perception, Picture, Reacquirer, Target, Tracker
from basir.guidance.session import GuidanceSession, Route, Trust
from basir.spatial.heading import Heading

logger = logging.getLogger(__name__)

Sink = Callable[[dict[str, Any]], Awaitable[None]]
Say = Callable[[str, str], None]
NO_FRAMES_S = 15.0  # stop when the phone stopped sending posed frames this long ago
VIEW_KEEP_S = 1.0  # the Live tab keeps showing the last mask this long (masks come at 2 Hz)


@dataclass
class GuidanceOptions:
    check_hz: float = 2.0
    timeout_s: float = 120.0
    found_m: float = 0.5
    missing_checks: int = 3
    speak_every_s: float = 4.0
    track_s: float = 10.0
    det_min: float = 0.35
    confirm_checks: int = 2
    total_check_hz: float = 4.0  # all guided phones together; past it each one's checks slow down (docs/31)
    looks_min: float = LOOKS_MIN  # docs/56: a box this much like the stored picture is the object
    looks_unsure: float = LOOKS_UNSURE  # docs/58: from here up to looks_min, Claude is asked (when there is one)

    @classmethod
    def from_settings(cls, settings: Any) -> GuidanceOptions:
        return cls(
            check_hz=settings.guidance_check_hz,
            timeout_s=settings.guidance_timeout_s,
            found_m=settings.guidance_found_m,
            missing_checks=settings.guidance_missing_checks,
            speak_every_s=settings.guidance_speak_every_s,
            track_s=settings.guidance_track_s,
            det_min=settings.locate_det_min,
            total_check_hz=settings.guidance_total_check_hz,
            looks_min=settings.guidance_looks_min,
            looks_unsure=settings.guidance_looks_unsure,
        )


@dataclass
class _Active:
    session: GuidanceSession
    sink: Sink
    say: Say | None
    task: asyncio.Task[None] | None = None
    frame: tuple[QueuedFrame, str, str] | None = None  # (frame, world, memory session of its pose)
    wake: asyncio.Event = field(default_factory=asyncio.Event)
    last_frame: float = field(default_factory=time.time)
    shown: dict[str, Any] = field(default_factory=dict)  # newest guide / mask event, for the Live tab


def live_frame(frame: QueuedFrame, world: str, session: str = "") -> LiveFrame | None:
    """What guidance needs from a received frame; None without a pose or intrinsics."""
    header = frame.header
    if header.pose is None or header.intrinsics is None:
        return None
    k = header.intrinsics
    K = np.array([[k["fx"], 0.0, k["cx"]], [0.0, k["fy"], k["cy"]], [0.0, 0.0, 1.0]])
    depth = decode_depth(frame.depth, header) if frame.depth is not None and header.depth is not None else None
    return LiveFrame(
        frame.device,
        header.seq,
        frame.received_wall,
        frame.jpeg,
        np.asarray(header.pose, dtype=np.float64).reshape(4, 4),
        K,
        int(k["width"]),
        int(k["height"]),
        depth,
        tuple(header.up or WEBXR_UP),  # type: ignore[arg-type]
        world,
        session,
        header.pose_source,
    )


class GuidanceManager:
    def __init__(
        self,
        perception: Perception,
        options: GuidanceOptions | None = None,
        route_for: Callable[[str], Route | None] | None = None,
        trust_for: Callable[[str], Trust | None] | None = None,
        looks: Looks | None = None,
        picture: Picture | None = None,
        same: SameObjectCheck | None = None,
    ) -> None:
        self.perception = perception
        self.looks = looks  # docs/56: a target's stored picture, embedded (None: the 3D check only)
        self.picture, self.same = picture, same  # docs/58: the stored picture and Claude, for unsure looks
        self.options = options or GuidanceOptions()
        self.active: dict[str, _Active] = {}
        self.route_for = route_for  # device -> floor-path planner on its map (docs/32), or plain directions
        self.trust_for = trust_for  # device -> how sure its pose is relative to a sighting (docs/38), or always sure
        # (device, event): every event sent, e.g. into the device's recording for scripts/eval_directions.py
        self.on_event: Callable[[str, dict[str, Any]], None] | None = None
        # (device, phrase, kind "found" or "moved", world xyz, world): remember where the object is, or is no more
        self.on_outcome: Callable[[str, str, str, list[float], str], None] | None = None
        # docs/39: the newest exact heading per device, and the queues of everyone streaming it (a robot later)
        self.headings: dict[str, Heading] = {}
        self.listeners: dict[str, set[asyncio.Queue[Heading]]] = {}

    def start(
        self, device: str, phrase: str, targets: list[Target], sink: Sink, say: Say | None = None, lang: str = "en"
    ) -> GuidanceSession:
        self.stop(device, "new question")
        o = self.options
        session = GuidanceSession(
            phrase,
            targets,
            Reacquirer(
                self.perception,
                o.found_m,
                o.det_min,
                looks=self.looks,
                looks_min=o.looks_min,
                picture=self.picture,
                same=self.same,
                looks_unsure=o.looks_unsure,
            ),
            Tracker(self.perception),
            lang=lang,
            check_every_s=1 / o.check_hz,
            missing_checks=o.missing_checks,
            speak_every_s=o.speak_every_s,
            track_s=o.track_s,
            timeout_s=o.timeout_s,
            confirm_checks=o.confirm_checks,
            route=self.route_for(device) if self.route_for is not None else None,
            trust=self.trust_for(device) if self.trust_for is not None else None,
        )
        session.on_validation = _validation_metrics
        session.on_heading = lambda h: self._heading(device, h)
        active = _Active(session, sink, say)
        active.task = asyncio.create_task(self._run(device, active))
        self.active[device] = active
        self._share()
        logger.info("Guiding %s to %r (%d places)", device, phrase, len(targets))
        return session

    def _heading(self, device: str, h: Heading) -> None:
        self.headings[device] = h
        for queue in self.listeners.get(device, ()):
            if queue.full():  # a slow listener gets the newest, not a backlog
                queue.get_nowait()
            queue.put_nowait(h)

    def listen(self, device: str) -> asyncio.Queue[Heading]:
        """A queue of `device`'s headings as they are computed (the newest two at most); `unlisten` when done."""
        queue: asyncio.Queue[Heading] = asyncio.Queue(maxsize=2)
        self.listeners.setdefault(device, set()).add(queue)
        return queue

    def unlisten(self, device: str, queue: asyncio.Queue[Heading]) -> None:
        self.listeners.get(device, set()).discard(queue)

    def heading(self, device: str) -> Heading | None:
        """The newest heading while `device` is being guided."""
        return self.headings.get(device) if device in self.active else None

    def _share(self) -> None:
        """Split the guidance check budget: each phone checks at check_hz until together they would pass total_check_hz.

        A check is ~0.1 s of GPU; four phones at 2 Hz kept the GPU busy and pushed answers past 2 s (docs/31).
        """
        o = self.options
        hz = min(o.check_hz, o.total_check_hz / max(1, len(self.active)))
        for a in self.active.values():
            a.session.check_every_s = 1 / hz

    def submit(self, frame: QueuedFrame, world: str, session: str = "") -> None:
        active = self.active.get(frame.device)
        if active is not None:
            active.frame = (frame, world, session)
            active.wake.set()

    def stop(self, device: str, why: str) -> None:
        active = self.active.pop(device, None)
        if active is None:
            return
        self._share()
        if active.task is not None and not active.task.done():
            active.task.cancel()
        if not active.session.done:
            event = active.session.stop(why)
            asyncio.get_running_loop().create_task(self._send(active, event))

    def replan(self, device: str) -> bool:
        """The phone's "Re-plan" / "I'm lost": plan the path again and say the next step now."""
        active = self.active.get(device)
        if active is None:
            return False
        active.session.replan()
        active.wake.set()
        return True

    def stop_sink(self, sink: Sink, why: str) -> None:
        """Stop whatever guidance reports to `sink` (its asking socket closed or asked something else)."""
        for device, active in list(self.active.items()):
            if active.sink == sink:
                self.stop(device, why)

    def view(self, device: str) -> dict[str, Any] | None:
        active = self.active.get(device)
        if active is None:
            return None
        now = time.time()
        return {k: v for k, (at, v) in active.shown.items() if k == "guide" or now - at <= VIEW_KEEP_S}

    async def close(self) -> None:
        for device in list(self.active):
            self.stop(device, "shutting down")

    async def _run(self, device: str, active: _Active) -> None:
        WORKER_CALLER.set(GUIDANCE)  # this task's own context: after questions, before keyframes
        session = active.session
        last_seq: int | None = None
        try:
            while not session.done:
                with suppress(TimeoutError):
                    await asyncio.wait_for(active.wake.wait(), 1.0)
                active.wake.clear()
                now = time.time()
                if active.frame is None or active.frame[0].header.seq == last_seq:
                    if now - active.last_frame > NO_FRAMES_S:
                        await self._send(active, session.stop("no frames"))
                    elif now - session.stats.started > session.timeout_s:
                        events = await session.step(_never_frame(session), now)  # emits the timeout
                        for event in events:
                            await self._send(active, event)
                    continue
                queued, world, memory_session = active.frame
                last_seq, active.last_frame = queued.header.seq, now
                frame = await asyncio.to_thread(live_frame, queued, world, memory_session)
                if frame is None:
                    continue
                checked = len(session.stats.checks)
                for event in await session.step(frame, now):
                    await self._send(active, event)
                    self._record(device, event, frame)
                    self._outcome(device, session, event, world)
                _observe(session, checked)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Guidance for %s failed", device)
            with suppress(Exception):
                await active.sink(session.stop("error"))
        finally:
            if self.active.get(device) is active:
                del self.active[device]
                self._share()
            ended = (
                getattr(session, "why", None) or "replaced"
            )  # timeout, gone, arrived, stopped, ...; else a new search
            asked = getattr(getattr(session, "reacquirer", None), "asked", [])  # docs/58: Claude's same-object answers
            logger.info(
                "Guidance for %s to %r ended after %.0f s (%s)%s",
                device,
                session.phrase,
                time.time() - session.stats.started,
                ended,
                f"; Claude asked {len(asked)}, said yes {sum(1 for a in asked if a)}" if asked else "",
            )

    def _record(self, device: str, event: dict[str, Any], frame: LiveFrame) -> None:
        if self.on_event is None:
            return
        try:
            self.on_event(device, event | {"wall": frame.wall, "seq": frame.seq, "session": frame.session})
        except Exception:  # recording is a bonus
            logger.exception("Recording a guidance event for %s failed", device)

    def _outcome(self, device: str, session: GuidanceSession, event: dict[str, Any], world: str) -> None:
        kind = {"guide_found": "found", "guide_moved": "moved"}.get(event["type"])
        if kind is None or self.on_outcome is None or event.get("position") is None:
            return
        try:
            self.on_outcome(device, session.phrase, kind, list(event["position"]), world)
        except Exception:  # remembering is a bonus: guidance carries on
            logger.exception("Remembering the guidance outcome for %s failed", device)

    async def _send(self, active: _Active, event: dict[str, Any]) -> None:
        kind = event["type"]
        if kind == "guide":
            active.shown["guide"] = (time.time(), event)
        elif kind in ("guide_found", "guide_track"):
            active.shown["mask"] = (time.time(), event)
        try:
            await active.sink(event)
        except Exception as e:  # the asker went away: guidance stops with it
            logger.info("Guidance event not delivered (%s); stopping", e)
            active.session.stop("asker gone")
            return
        if (text := event.get("say")) and active.say is not None:
            active.say(text, event.get("lang", "en"))
        _count(kind)


def _never_frame(session: GuidanceSession) -> LiveFrame:
    """A placeholder frame in the target's world, only to let a frameless session reach its timeout."""
    eye = np.eye(4)
    return LiveFrame("", -1, 0.0, b"", eye, np.eye(3), 1, 1, None, (0.0, 1.0, 0.0), session.target.world)


def _observe(session: GuidanceSession, before: int) -> None:
    """Metrics for the checks the last step ran (and the time to the first "Found it")."""
    try:
        from basir.api.metrics import GUIDANCE_CHECK_SECONDS, GUIDANCE_TIME_TO_FOUND
    except Exception:  # metrics are optional here (tests, scripts)
        return
    new = session.stats.checks[before:]
    for kind, seconds in new:
        GUIDANCE_CHECK_SECONDS.labels(kind).observe(seconds)
    first_found = len(session.stats.founds) == 1 and any(kind == "found" for kind, _ in new)
    if first_found and session.stats.found_at is not None:
        GUIDANCE_TIME_TO_FOUND.observe(session.stats.found_at - session.stats.started)


def _validation_metrics(v: dict[str, Any]) -> None:
    """Direction error and arrow agreement of one check that saw the object (docs/38)."""
    try:
        from basir.api.metrics import DIRECTION_ARROWS, DIRECTION_ERROR
    except Exception:  # metrics are optional here (tests, scripts)
        return
    DIRECTION_ERROR.labels(v["trust"]).observe(abs(float(v["error_deg"])))
    DIRECTION_ARROWS.labels("wrong_side" if v["wrong_side"] else "right" if v["arrow_ok"] else "off").inc()


def _count(kind: str) -> None:
    try:
        from basir.api.metrics import GUIDANCE_EVENTS

        GUIDANCE_EVENTS.labels(kind).inc()
    except Exception:  # metrics are optional here (tests, scripts)
        pass
