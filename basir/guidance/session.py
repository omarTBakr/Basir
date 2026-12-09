"""One device's guidance to one object: live directions, "Found it", then the mask kept on it.

    guiding ──found──▶ tracking ──(track_s)──▶ done
       ▲                  │
       └──────lost────────┘
    guiding ──missing x N──▶ moved ──▶ next target (guiding) | done

`step(frame, now)` is called with each live frame (the manager passes the newest one; the evaluation passes every
frame in replay time) and returns the events to send. Directions cost nothing and are throttled; a perception check
(re-acquire or track) runs at most every `check_every_s`. Spoken lines are fixed templates in the asker's language,
so they are instant and need no LLM.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
import time
from typing import Any, Literal

import numpy as np

from basir.guidance.reacquire import Check, LiveFrame, Reacquirer, Target, Tracker, mask_polygon
from basir.spatial.directions import AHEAD_DEG, BEHIND_DEG, directions
from basir.spatial.navigation import NextStep, next_step

# (T_world_cam, target, up) -> floor waypoints from the phone to beside the target, or None (no map / no path)
Route = Callable[[np.ndarray, Target, tuple[float, float, float]], list[np.ndarray] | None]

State = Literal["guiding", "tracking", "done"]
NEAR_M = 0.6
GUIDE_MIN_S = 0.25  # at most 4 guide events a second
GUIDE_BEARING_DEG = 10.0  # ... and only when the bearing or the distance moved this much
GUIDE_DISTANCE_M = 0.3
CONFIRM_M = 0.25  # two found checks this close together confirm "Found it"
REPLAN_S = 2.0  # the floor path is planned again at most this often
DIRECT_M = 1.5  # this close to the object, or with a straight path, plain directions replace the path

LINES = {
    "found": {"en": "Found it.", "ar": "وجدته."},
    "found_here": {"en": "Found it, right in front of you.", "ar": "وجدته، أمامك مباشرة."},
    "moved": {"en": "It's not where I last saw it. It may have moved.", "ar": "ليس حيث رأيته آخر مرة، ربما نُقل."},
    "next": {"en": "I also saw it {seen}. Let's try there.", "ar": "رأيته أيضًا {seen}. لنجرّب هناك."},
    "gone": {"en": "I can't see it where I saw it.", "ar": "لا أراه حيث رأيته."},
    "lost": {"en": "I lost it. Turn back a little.", "ar": "فقدته. ارجع قليلًا."},
    "timeout": {"en": "I'll stop guiding now.", "ar": "سأتوقف عن الإرشاد الآن."},
}
WHERE = {
    "near": {"en": "It's right next to you.", "ar": "إنه بجانبك تمامًا."},
    "ahead": {"en": "It's ahead of you, about {d} metres.", "ar": "إنه أمامك، على بعد {d} متر تقريبًا."},
    "left": {"en": "Turn left, about {d} metres.", "ar": "استدر إلى يسارك، على بعد {d} متر تقريبًا."},
    "right": {"en": "Turn right, about {d} metres.", "ar": "استدر إلى يمينك، على بعد {d} متر تقريبًا."},
    "behind": {"en": "It's behind you, about {d} metres.", "ar": "إنه خلفك، على بعد {d} متر تقريبًا."},
    # following a floor path around furniture (docs/32)
    "path_ahead": {"en": "Go forward about {d} metres.", "ar": "تقدّم حوالي {d} متر."},
    "path_ahead_left": {
        "en": "Go forward about {d} metres, then turn left.",
        "ar": "تقدّم حوالي {d} متر، ثم استدر يسارًا.",
    },
    "path_ahead_right": {
        "en": "Go forward about {d} metres, then turn right.",
        "ar": "تقدّم حوالي {d} متر، ثم استدر يمينًا.",
    },
    "path_left": {"en": "Turn left.", "ar": "استدر يسارًا."},
    "path_right": {"en": "Turn right.", "ar": "استدر يمينًا."},
    "path_back": {"en": "Turn around.", "ar": "استدر للخلف."},
}


Arrow = Literal["forward", "left", "right", "back"]
ARROW_FORWARD_DEG = 30.0  # |bearing| up to this: walk forward
ARROW_BACK_DEG = 135.0  # beyond this: turn back; in between: left or right
ARROW_HYSTERESIS_DEG = 10.0  # a lit arrow stays lit until the bearing is this far past its edge


def choose_arrow(bearing: float, last: Arrow | None = None) -> Arrow:
    """Which of the phone's four arrows to light (+ bearing = right), sticky by `ARROW_HYSTERESIS_DEG`."""

    def plain(b: float, forward: float, back: float) -> Arrow:
        if abs(b) <= forward:
            return "forward"
        if abs(b) > back:
            return "back"
        return "right" if b > 0 else "left"

    if last is not None:
        h = ARROW_HYSTERESIS_DEG
        widened = {
            "forward": (ARROW_FORWARD_DEG + h, ARROW_BACK_DEG),
            "back": (ARROW_FORWARD_DEG, ARROW_BACK_DEG - h),
            "left": (ARROW_FORWARD_DEG - h, ARROW_BACK_DEG + h),
            "right": (ARROW_FORWARD_DEG - h, ARROW_BACK_DEG + h),
        }[last]
        if plain(bearing, *widened) == last:
            return last
    return plain(bearing, ARROW_FORWARD_DEG, ARROW_BACK_DEG)


def path_key(step: NextStep) -> str:
    """The spoken line for a path step."""
    if step.turn == "straight":
        return f"path_ahead_{step.next_turn}" if step.next_turn else "path_ahead"
    return f"path_{step.turn}"


def bucket(bearing: float, distance: float) -> str:
    if distance < NEAR_M:
        return "near"
    if abs(bearing) <= AHEAD_DEG:
        return "ahead"
    if abs(bearing) >= BEHIND_DEG:
        return "behind"
    return "right" if bearing > 0 else "left"


def line(key: str, lang: str, **values: Any) -> str:
    table = LINES.get(key) or WHERE[key]
    return table.get(lang, table["en"]).format(**values)


@dataclass
class Stats:
    started: float
    checks: list[tuple[str, float]] = field(default_factory=list)  # (kind, seconds)
    found_at: float | None = None
    founds: list[Check] = field(default_factory=list)
    moved: int = 0


class GuidanceSession:
    def __init__(
        self,
        phrase: str,
        targets: list[Target],
        reacquirer: Reacquirer,
        tracker: Tracker,
        lang: str = "en",
        check_every_s: float = 0.5,
        missing_checks: int = 3,
        lost_checks: int = 3,
        speak_every_s: float = 4.0,
        track_s: float = 10.0,
        timeout_s: float = 120.0,
        now: float | None = None,
        confirm_checks: int = 2,
        route: Route | None = None,
    ) -> None:
        if not targets:
            raise ValueError("guidance needs at least one target")
        self.phrase = phrase
        self.targets = list(targets)
        self.index = 0
        self.reacquirer, self.tracker = reacquirer, tracker
        self.lang = lang
        self.check_every_s, self.speak_every_s = check_every_s, speak_every_s
        self.missing_checks, self.lost_checks = missing_checks, lost_checks
        self.track_s, self.timeout_s = track_s, timeout_s
        start = time.time() if now is None else now
        self.stats = Stats(start)
        self.state: State = "guiding"
        self.why = ""
        self._missing = self._lost = 0
        self._last_check = -1e9
        self._found_since = 0.0
        self.confirm_checks = confirm_checks
        self._pending: Check | None = None
        self._streak = 0
        self.last_check: Check | None = None  # the newest perception check (the evaluation reads its mask)
        self._last_guide: tuple[float, float, float] | None = None  # (time, bearing, distance)
        self._last_spoken = -1e9
        self._bucket: str | None = None
        self.arrow: Arrow | None = None  # the arrow lit on the phone
        self.route = route
        self.path: list[np.ndarray] | None = None
        self._planned = -1e9
        self._planned_for = -1  # target index the path leads to

    @property
    def target(self) -> Target:
        return self.targets[self.index]

    @property
    def done(self) -> bool:
        return self.state == "done"

    def check_now(self) -> None:
        """Run a perception check on the next step, whatever the schedule (evaluation frames)."""
        self._last_check = -1e18

    def stop(self, why: str) -> dict[str, Any]:
        self.state, self.why = "done", why
        return {"type": "guide_done", "phrase": self.phrase, "why": why}

    async def step(self, frame: LiveFrame, now: float | None = None) -> list[dict[str, Any]]:
        now = time.time() if now is None else now
        if self.done:
            return []
        if frame.world != self.target.world:
            return []  # positions only mean something within the target's world
        if now - self.stats.started > self.timeout_s:
            return [self._said(self.stop("timeout"), "timeout", now)]
        events = self._guide(frame, now)
        if now - self._last_check >= self.check_every_s:
            self._last_check = now
            events += await self._check(frame, now)
        return events

    # --- directions ---------------------------------------------------------------------------

    def _step(self, frame: LiveFrame, now: float, distance: float) -> NextStep | None:
        """The floor-path step to walk now, or None for plain directions (no route, no path, close or in line)."""
        if self.route is None or self.state != "guiding":
            return None
        if now - self._planned >= REPLAN_S or self._planned_for != self.index:
            self._planned, self._planned_for = now, self.index
            try:
                self.path = self.route(frame.pose, self.target, frame.up)
            except Exception:  # no floor map yet, or a degenerate one: plain directions
                self.path = None
        if self.path is None or len(self.path) <= 2 or distance < DIRECT_M:
            return None
        return next_step(self.path, frame.pose, frame.up)

    def replan(self) -> None:
        """Plan the path again on the next frame (the phone's "Re-plan" / "I'm lost")."""
        self._planned = -1e9
        self._last_guide = None
        self._bucket = None
        self.arrow = None
        self._last_spoken = -1e9

    def _guide(self, frame: LiveFrame, now: float) -> list[dict[str, Any]]:
        d = directions(self.target.xyz, frame.pose, frame.up)
        step = self._step(frame, now, d.distance_m)
        events: list[dict[str, Any]] = []
        last = self._last_guide
        arrow = choose_arrow(step.heading_error_deg if step is not None else d.bearing_deg, self.arrow)
        if last is None or (
            now - last[0] >= GUIDE_MIN_S
            and (
                arrow != self.arrow
                or abs(d.bearing_deg - last[1]) >= GUIDE_BEARING_DEG
                or abs(d.distance_m - last[2]) >= GUIDE_DISTANCE_M
            )
        ):
            self._last_guide = (now, d.bearing_deg, d.distance_m)
            self.arrow = arrow
            event = {
                "type": "guide",
                "phrase": self.phrase,
                "state": self.state,
                "arrow": arrow,
                "text": d.text,
                "position": [round(float(v), 3) for v in self.target.xyz],
                "world": self.target.world,
                "camera": [round(float(v), 3) for v in frame.pose[:3, 3]],
                "up": [float(v) for v in frame.up],
                **d.as_dict(),
            }
            if step is not None and self.path is not None:
                event["text"] = step.text
                event["step"] = step.as_dict()
                event["path"] = [[round(float(v), 3) for v in p] for p in self.path]
            events.append(event)
        if step is not None:
            where = path_key(step)
            if self.state == "guiding" and where != self._bucket and now - self._last_spoken >= self.speak_every_s:
                self._bucket = where
                event = {"type": "guide_say", "phrase": self.phrase}
                events.append(self._said(event, where, now, d=_metres(step.distance_m)))
            return events
        where = bucket(d.bearing_deg, d.distance_m)
        if self.state == "guiding" and where != self._bucket and now - self._last_spoken >= self.speak_every_s:
            self._bucket = where
            event = {"type": "guide_say", "phrase": self.phrase}
            events.append(self._said(event, where, now, d=_metres(d.distance_m)))
        return events

    # --- perception checks --------------------------------------------------------------------

    async def _check(self, frame: LiveFrame, now: float) -> list[dict[str, Any]]:
        started = time.perf_counter()
        if self.state == "tracking":
            check = await self.tracker.step(frame, self.target)
        else:
            check = await self.reacquirer.check(frame, self.target)
        check.seconds = time.perf_counter() - started
        self.last_check = check
        if check.kind != "unknown":
            self.stats.checks.append((check.kind, check.seconds))
        if self.state == "tracking":
            return self._tracked(check, frame, now)
        return self._reacquired(check, frame, now)

    def _reacquired(self, check: Check, frame: LiveFrame, now: float) -> list[dict[str, Any]]:
        if check.kind == "found" and not self._confirmed(check):
            self.check_now()  # one sighting is not enough: check again on the very next frame
            return []
        if check.kind == "found":
            self.state, self._missing, self._lost, self._pending = "tracking", 0, 0, None
            self.tracker.start(check)
            self.stats.founds.append(check)
            if check.position is not None:  # the live 3D point is better than the memory's estimate: guide to it
                t = self.target
                self.targets[self.index] = Target(t.phrase, np.asarray(check.position), t.world, t.keyframe_id, t.seen)
            if self.stats.found_at is None:
                self.stats.found_at = now
            self._found_since = now
            key = "found_here" if check.view.z < NEAR_M * 2 else "found"
            return [self._said(self._mask_event("guide_found", check, frame), key, now, force=True)]
        if check.kind != "missing":
            return []
        self._pending = None
        self._missing += 1
        if self._missing < self.missing_checks:
            return []
        return self._next_target(now)

    def _confirmed(self, check: Check) -> bool:
        """`confirm_checks` found checks in a row, each within `CONFIRM_M` of the previous one."""
        if self.confirm_checks <= 1:
            return True
        pending = self._pending
        agrees = (
            pending is not None
            and pending.position is not None
            and check.position is not None
            and float(np.linalg.norm(pending.position - check.position)) <= CONFIRM_M
        )
        self._streak = self._streak + 1 if agrees else 1
        self._pending = check
        return self._streak >= self.confirm_checks

    def _tracked(self, check: Check, frame: LiveFrame, now: float) -> list[dict[str, Any]]:
        events: list[dict[str, Any]] = []
        if check.kind == "tracked":
            self._lost = 0
            events.append(self._mask_event("guide_track", check, frame))
        else:
            self._lost += 1
            if self._lost >= self.lost_checks:
                self.state, self._bucket = "guiding", None
                events.append(self._said({"type": "guide_lost", "phrase": self.phrase}, "lost", now, force=True))
        if self.state == "tracking" and now - self._found_since >= self.track_s:
            events.append(self.stop("found"))
        return events

    def _next_target(self, now: float) -> list[dict[str, Any]]:
        self.stats.moved += 1
        event: dict[str, Any] = {
            "type": "guide_moved",
            "phrase": self.phrase,
            "position": [float(v) for v in self.target.xyz],  # where it was expected (a stale sighting now)
        }
        events = [self._said(event, "moved", now, force=True)]
        self._missing = 0
        if self.index + 1 >= len(self.targets):
            events.append(self._said(self.stop("gone"), "gone", now, force=True))
            return events
        self.index += 1
        self._bucket, self._last_guide = None, None
        nxt = {"type": "guide_next", "phrase": self.phrase, "position": [float(v) for v in self.target.xyz]}
        events.append(self._said(nxt, "next", now, force=True, seen=self.target.seen or "earlier"))
        return events

    # --- event helpers ------------------------------------------------------------------------

    def _said(self, event: dict[str, Any], key: str, now: float, force: bool = False, **values: Any) -> dict[str, Any]:
        """Attach a spoken line (`say`), unless one was spoken too recently and this one can wait."""
        if force or now - self._last_spoken >= self.speak_every_s:
            event["say"], event["lang"] = line(key, self.lang, **values), self.lang
            self._last_spoken = now
        return event

    def _mask_event(self, kind: str, check: Check, frame: LiveFrame) -> dict[str, Any]:
        event: dict[str, Any] = {
            "type": kind,
            "phrase": self.phrase,
            "device": frame.device,
            "seq": frame.seq,
            "size": [frame.width, frame.height],
            "box": [round(v, 1) for v in check.box] if check.box else None,
            "polygon": mask_polygon(check.mask) if check.mask is not None else [],
        }
        if check.position is not None:
            event["position"] = [round(float(v), 3) for v in check.position]
        return event


def _metres(distance: float) -> str:
    return f"{distance:.1f}" if distance < 3 else str(round(distance))


def targets_from(sightings: list[Any], phrase_en: str, world: str) -> list[Target]:
    """Guidance targets from a `FindResult`'s sightings: those with a position in `world`, best first."""
    return [
        Target(phrase_en, np.asarray(s.position, dtype=np.float64), world, s.keyframe_id, s.seen)
        for s in sightings
        if s.position is not None and s.world == world
    ]
