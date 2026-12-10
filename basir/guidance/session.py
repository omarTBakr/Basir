"""One device's guidance to one object: live directions, "Found it", then the mask kept on it.

    guiding ──found──▶ tracking ──(track_s)──▶ done
       ▲                  │
       └──────lost────────┘
    guiding ──missing x N──▶ moved ──▶ next target (guiding) | done

How sure a direction is (`trust`, docs/38) decides what the phone shows while guiding:
  sure   the pose is measured relative to the sighting: one of the four arrows, along the floor path;
  rough  a guessed anchor (a tracking drop) lies between them, so left/right may be swapped: no arrow, "turn slowly
         on the spot"; the detector looks at the whole frame and, once it sees the object twice in the same place,
         the target is re-anchored in the current pose and the arrows come back;
  lost   no current pose: "stop", no arrow.
Every check that sees the object compares the pose's bearing with the picture's (basir.spatial.validate): the
direction's error, logged and sent with the event; a large error re-anchors the target too.

`step(frame, now)` is called with each live frame (the manager passes the newest one; the evaluation passes every
frame in replay time) and returns the events to send. Directions cost nothing and are throttled; a perception check
(re-acquire or track) runs at most every `check_every_s`. Spoken lines are fixed templates in the asker's language,
so they are instant and need no LLM.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
import time
from typing import Any, Literal

import numpy as np

from basir.guidance.reacquire import Check, LiveFrame, Reacquirer, Target, Tracker, box_point, mask_polygon
from basir.memory.gate import sharpness
from basir.spatial.directions import AHEAD_DEG, BEHIND_DEG, directions
from basir.spatial.navigation import NextStep, nearest_on_path, next_step
from basir.spatial.validate import validate
from basir.spatial.walked import path_length

# (T_world_cam, target, up) -> floor waypoints from the phone to beside the target, or None (no map / no path)
Route = Callable[[np.ndarray, Target, tuple[float, float, float]], list[np.ndarray] | None]
TrustLevel = Literal["sure", "rough", "lost"]
# (target, frame) -> how far the frame's pose can be trusted relative to the target's sighting
Trust = Callable[[Target, LiveFrame], TrustLevel]

State = Literal["guiding", "tracking", "done"]
NEAR_M = 0.6
GUIDE_MIN_S = 0.25  # at most 4 guide events a second
GUIDE_BEARING_DEG = 10.0  # ... and only when the bearing or the distance moved this much
GUIDE_DISTANCE_M = 0.3
CONFIRM_M = 0.25  # two found checks this close together confirm "Found it"
REPLAN_S = 2.0  # the floor path is planned again at most this often
DIRECT_M = 1.5  # this close to the object, or with a straight path, plain directions replace the path
LOOKAHEAD_M = 1.0  # the arrow aims at the path this far ahead (pure pursuit), not at the next corner
ARROW_HOLD_S = 0.5  # a new arrow must be called for this long before it replaces the lit one
KEEP_PATH = 0.85  # a re-planned path replaces the current one only if this much shorter ...
OFF_PATH_M = 1.0  # ... or once the phone is this far off the current one
SCAN_SCORE = 0.45  # a whole-frame detection this confident counts as seeing the object
SCAN_AGREE_M = 0.5  # two whole-frame sightings this close together re-anchor the target
REANCHOR_DEG = 35.0  # a sure direction this far from what the picture shows is re-anchored too
SCAN_EVERY = 4  # while sure and the target is out of view, every this many checks looks at the whole frame
SEARCH_S = 20.0  # after the last place is missing, look around (whole-frame scans) this long before giving up
MISSING_S = 4.0  # "it may have moved" needs its missing checks spread over at least this long
BLUR_SHARE = 0.5  # a frame less sharp than this share of the recent median counts as no look at all
SHARP_KEEP = 20

LINES = {
    "found": {"en": "Found it.", "ar": "وجدته."},
    "found_here": {"en": "Found it, right in front of you.", "ar": "وجدته، أمامك مباشرة."},
    "moved": {"en": "It's not where I last saw it. It may have moved.", "ar": "ليس حيث رأيته آخر مرة، ربما نُقل."},
    "next": {"en": "I also saw it {seen}. Let's try there.", "ar": "رأيته أيضًا {seen}. لنجرّب هناك."},
    "gone": {"en": "I can't see it where I saw it.", "ar": "لا أراه حيث رأيته."},
    "lost": {"en": "I lost it. Turn back a little.", "ar": "فقدته. ارجع قليلًا."},
    "timeout": {"en": "I'll stop guiding now.", "ar": "سأتوقف عن الإرشاد الآن."},
    "scan": {
        "en": "I'm not sure which way it is. Turn slowly on the spot and I'll tell you when I see it.",
        "ar": "لست متأكدًا من الاتجاه. استدر ببطء في مكانك وسأخبرك عندما أراه.",
    },
    "stop": {
        "en": "Stop for a moment, I lost my place. Move the phone slowly.",
        "ar": "توقف لحظة، فقدت موقعي. حرّك الهاتف ببطء.",
    },
    "seen_it": {"en": "There it is.", "ar": "أراه الآن."},
    "look_around": {
        "en": "It's not where I last saw it. Turn slowly on the spot and I'll look around.",
        "ar": "ليس حيث رأيته آخر مرة. استدر ببطء في مكانك وسأبحث عنه.",
    },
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
Shown = Literal["forward", "left", "right", "back", "scan", "stop"]  # what the phone shows: an arrow or a state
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


def path_key(step: NextStep, arrow: Arrow | None = None) -> str:
    """The spoken line for a path step; with `arrow`, the line says what the lit arrow shows (docs/38: on the
    2026-12-10 replay the voice said "turn left" while the held arrow still showed forward)."""
    turn = {"forward": "straight"}.get(arrow, arrow) if arrow is not None else step.turn
    if turn == "straight":
        return f"path_ahead_{step.next_turn}" if step.next_turn else "path_ahead"
    return f"path_{turn}"


def bucket(bearing: float, distance: float, arrow: Arrow | None = None) -> str:
    """The spoken line for plain directions; with `arrow`, the one the phone shows, so voice and arrow agree."""
    if distance < NEAR_M:
        return "near"
    if arrow is not None:
        return {"forward": "ahead", "back": "behind"}.get(arrow, arrow)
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
    validations: list[dict[str, Any]] = field(default_factory=list)  # pose vs picture, each check that saw it
    trust: dict[str, int] = field(default_factory=dict)  # guide steps per trust level
    reanchored: int = 0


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
        trust: Trust | None = None,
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
        self._planned_for_path = -1
        self.trust = trust
        self.trusted: TrustLevel = "sure"
        self.shown: Shown | None = None  # what the phone shows now (an arrow, "scan" or "stop")
        self._candidate: tuple[Arrow, float] | None = None  # an arrow waiting out ARROW_HOLD_S
        self._seen: Check | None = None  # the last whole-frame sighting, waiting for a second one
        self._out_of_view = 0
        self._missing_since = 0.0
        self._search_until: float | None = None  # looking around after the last place was missing
        self._sharpness: list[float] = []
        self.on_validation: Callable[[dict[str, Any]], None] | None = None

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
        if self._search_until is not None and now > self._search_until and self.state == "guiding":
            return [self._said(self.stop("gone"), "gone", now, force=True)]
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
                new = self.route(frame.pose, self.target, frame.up)
            except Exception:  # no floor map yet, or a degenerate one: plain directions
                new = None
            self.path = self._keep_or_switch(new, frame)
        if self.path is None or len(self.path) <= 2 or distance < DIRECT_M:
            return None
        return next_step(self.path, frame.pose, frame.up, lookahead_m=LOOKAHEAD_M)

    def _keep_or_switch(self, new: list[np.ndarray] | None, frame: LiveFrame) -> list[np.ndarray] | None:
        """Keep the path being walked unless the new one is clearly shorter or the phone has left it: a path that
        swings from one side of the room to the other every re-plan swings the arrows with it."""
        old = self.path
        if old is None or new is None or len(old) < 2 or self._planned_for_path != self.index:
            self._planned_for_path = self.index
            return new
        here = frame.pose[:3, 3]
        up = np.asarray(frame.up, np.float64)
        up = up / np.linalg.norm(up)
        i, t, off = nearest_on_path(old, here, up)
        if off > OFF_PATH_M:
            return new
        point = old[i] + t * (old[i + 1] - old[i])
        rest = path_length([here, point, *old[i + 1 :]], frame.up)
        return new if path_length(new, frame.up) < KEEP_PATH * rest else old

    def replan(self) -> None:
        """Plan the path again on the next frame (the phone's "Re-plan" / "I'm lost")."""
        self._planned = -1e9
        self._last_guide = None
        self._bucket = None
        self.arrow = None
        self.shown = None
        self._candidate = None
        self.path = None
        self._last_spoken = -1e9

    def _held(self, wanted: Arrow, now: float) -> Arrow:
        """The arrow to light: `wanted` once it has been called for `ARROW_HOLD_S`. At once for the first arrow, and
        for "forward" while turning towards it (the user is doing what was asked: stopping late overshoots); the hold
        is for leaving "forward" and for swapping sides, where a one-frame wobble would mislead."""
        if self.arrow is None or wanted == self.arrow or (wanted == "forward" and self.arrow in ("left", "right")):
            self._candidate = None
            return wanted
        if self._candidate is None or self._candidate[0] != wanted:
            self._candidate = (wanted, now)
        return wanted if now - self._candidate[1] >= ARROW_HOLD_S else self.arrow

    def _unsure(self, frame: LiveFrame, now: float, level: TrustLevel) -> list[dict[str, Any]]:
        """No arrow while the direction cannot be trusted: "turn slowly on the spot" (rough) or "stop" (lost)."""
        shown: Shown = "scan" if level == "rough" else "stop"
        events: list[dict[str, Any]] = []
        if shown != self.shown or self._last_guide is None or now - self._last_guide[0] >= 1.0:
            self._last_guide = (now, 0.0, 0.0)
            self.shown, self.arrow, self._candidate = shown, None, None
            events.append(
                {
                    "type": "guide",
                    "phrase": self.phrase,
                    "state": self.state,
                    "arrow": shown,
                    "trust": level,
                    "text": line(shown, "en"),
                    "position": [round(float(v), 3) for v in self.target.xyz],
                    "world": self.target.world,
                    "camera": [round(float(v), 3) for v in frame.pose[:3, 3]],
                    "up": [float(v) for v in frame.up],
                }
            )
        if shown != self._bucket and now - self._last_spoken >= min(self.speak_every_s, 2.0):
            self._bucket = shown
            events.append(self._said({"type": "guide_say", "phrase": self.phrase}, shown, now, force=True))
        return events

    def _guide(self, frame: LiveFrame, now: float) -> list[dict[str, Any]]:
        level = self.trust(self.target, frame) if self.trust is not None else "sure"
        if self._search_until is not None and level == "sure":
            level = "rough"  # looking around: no arrow to a place where it was not, scan the whole frame
        self.trusted = level
        self.stats.trust[level] = self.stats.trust.get(level, 0) + 1
        if level != "sure" and self.state == "guiding":
            return self._unsure(frame, now, level)
        d = directions(self.target.xyz, frame.pose, frame.up)
        step = self._step(frame, now, d.distance_m)
        events: list[dict[str, Any]] = []
        last = self._last_guide
        wanted = choose_arrow(step.heading_error_deg if step is not None else d.bearing_deg, self.arrow)
        arrow = self._held(wanted, now)
        if last is None or (
            now - last[0] >= GUIDE_MIN_S
            and (
                arrow != self.shown
                or abs(d.bearing_deg - last[1]) >= GUIDE_BEARING_DEG
                or abs(d.distance_m - last[2]) >= GUIDE_DISTANCE_M
            )
        ):
            self._last_guide = (now, d.bearing_deg, d.distance_m)
            self.arrow = self.shown = arrow
            event = {
                "type": "guide",
                "phrase": self.phrase,
                "state": self.state,
                "arrow": arrow,
                "trust": level,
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
            where = path_key(step, self.arrow)
            if self.state == "guiding" and where != self._bucket and now - self._last_spoken >= self.speak_every_s:
                self._bucket = where
                event = {"type": "guide_say", "phrase": self.phrase}
                events.append(self._said(event, where, now, d=_metres(step.distance_m)))
            return events
        where = bucket(d.bearing_deg, d.distance_m, self.arrow)
        if self.state == "guiding" and where != self._bucket and now - self._last_spoken >= self.speak_every_s:
            self._bucket = where
            event = {"type": "guide_say", "phrase": self.phrase}
            events.append(self._said(event, where, now, d=_metres(d.distance_m)))
        return events

    # --- perception checks --------------------------------------------------------------------

    async def _check(self, frame: LiveFrame, now: float) -> list[dict[str, Any]]:
        started = time.perf_counter()
        target = self.target
        if self.state == "tracking":
            check = await self.tracker.step(frame, target)
        elif self.trusted == "lost":
            return []  # no pose: nothing to check against
        elif self.trusted == "rough":
            check = await self.reacquirer.scan(frame, target, SCAN_SCORE)  # its projected spot may be wrong
        else:
            check = await self.reacquirer.check(frame, target)
            if check.kind == "unknown" and not check.view.in_view:
                self._out_of_view += 1
                if self._out_of_view % SCAN_EVERY == 0:  # out of view by the pose: is it really?
                    check = await self.reacquirer.scan(frame, target, SCAN_SCORE)
        check.seconds = time.perf_counter() - started
        self.last_check = check
        if check.kind != "unknown":
            self.stats.checks.append((check.kind, check.seconds))
        if check.kind == "missing" and (best := check.extra.get("best")) is not None and best["score"] >= SCAN_SCORE:
            # The object is in the frame, just not where the pose put it: the pose may be off, it is not "moved".
            box = [float(v) for v in best["box"]]
            check = Check("seen", check.view, box, None, box_point(frame, box), float(best["score"]), check.seconds)
        validation = self._validate(check, frame, target)
        events = [{"type": "guide_check", "phrase": self.phrase, "check": validation}] if validation else []
        if self.state == "tracking":
            return events + self._tracked(check, frame, now)
        if check.kind == "seen":
            return events + self._scanned(check, frame, now, validation)
        return events + self._reacquired(check, frame, now)

    def _validate(self, check: Check, frame: LiveFrame, target: Target) -> dict[str, Any] | None:
        """Pose vs picture for a check that saw the object (basir.spatial.validate)."""
        if check.box is None or check.kind not in ("found", "tracked", "seen"):
            return None
        v = validate(target.xyz, check.box, frame.K, frame.pose, frame.up).as_dict()
        v |= {"kind": check.kind, "trust": self.trusted, "wall": frame.wall, "seq": frame.seq}
        self.stats.validations.append(v)
        if self.on_validation is not None:
            self.on_validation(v)
        return v

    def _scanned(
        self, check: Check, frame: LiveFrame, now: float, validation: dict[str, Any] | None
    ) -> list[dict[str, Any]]:
        """A whole-frame sighting. Two in a row at the same spot re-anchor the target in the current pose, when the
        direction was rough or the picture disagrees with it; the arrows then follow the picture."""
        previous, self._seen = self._seen, check
        if check.position is None:
            return []
        agree = (
            previous is not None
            and previous.position is not None
            and float(np.linalg.norm(previous.position - check.position)) <= SCAN_AGREE_M
        )
        if not agree:
            self.check_now()
            return []
        disagrees = validation is not None and abs(float(validation["error_deg"])) > REANCHOR_DEG
        if self.trusted == "sure" and not disagrees:
            return []
        t = self.target
        # Seen from here: the walked path's goal is where the camera stands now (the 2026-12-10 replay planned an
        # 8.5 m detour to a lamp 2.2 m straight ahead while seen_from was cleared).
        here = np.asarray(frame.pose[:3, 3], dtype=np.float64)
        self.targets[self.index] = replace(t, xyz=np.asarray(check.position), session=frame.session, seen_from=here)
        self.stats.reanchored += 1
        self._search_until = None
        self._seen, self._missing, self._bucket, self._last_guide, self.path = None, 0, None, None, None
        self._planned = -1e9
        event = {
            "type": "guide_seen",
            "phrase": self.phrase,
            "position": [round(float(v), 3) for v in check.position],
            "check": validation,
        }
        return [self._said(event, "seen_it", now, force=True)]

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
                live = np.asarray(check.position)
                here = np.asarray(frame.pose[:3, 3], dtype=np.float64)
                self.targets[self.index] = replace(t, xyz=live, session=frame.session or t.session, seen_from=here)
            if self.stats.found_at is None:
                self.stats.found_at = now
            self._found_since = now
            key = "found_here" if check.view.z < NEAR_M * 2 else "found"
            return [self._said(self._mask_event("guide_found", check, frame), key, now, force=True)]
        if check.kind != "missing":
            return []
        self._pending = None
        if self._blurred(frame):
            return []  # a smeared frame cannot say the object is not there
        if self._missing == 0:
            self._missing_since = now
        self._missing += 1
        if self._missing < self.missing_checks or now - self._missing_since < MISSING_S:
            return []
        return self._next_target(now)

    def _blurred(self, frame: LiveFrame) -> bool:
        """Much less sharp than this guidance's recent checked frames (the 2026-12-10 replay: a lamp in plain view
        was declared moved after three misses on blurred, dark frames in 1.5 s)."""
        sharp = sharpness(frame.jpeg)
        recent = self._sharpness[-SHARP_KEEP:]
        self._sharpness.append(sharp)
        return len(recent) >= 3 and sharp < BLUR_SHARE * float(np.median(recent))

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
            # The last place: look around before giving up (docs/38). A weak detector on dim, smeared frames missed
            # a lamp in plain view for 4 s on the 2026-12-10 replay; the whole-frame scan finds it from anywhere.
            self._search_until = now + SEARCH_S
            self._bucket, self._last_guide, self.shown = None, None, None
            event["say"], event["lang"] = line("look_around", self.lang), self.lang
            self._last_spoken = now
            return [event]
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
        Target(
            phrase_en,
            np.asarray(s.position, dtype=np.float64),
            world,
            s.keyframe_id,
            s.seen,
            getattr(s, "session", "") or "",
            np.asarray(s.seen_from, dtype=np.float64) if getattr(s, "seen_from", None) is not None else None,
        )
        for s in sightings
        if s.position is not None and s.world == world
    ]
