"""From a phrase to where the object was last seen (PLAN.md §7 "Locate"), for the `find_object` tool.

    text embedding (SigLIP 2, Arabic or English)
      → top-k keyframes by cosine (pgvector), optionally only the last N minutes
      → Grounding DINO with the English phrase on those keyframes (batched; cached per keyframe+phrase)
      → keep keyframes whose best box reaches `det_min`
      → score = 0.4·similarity (scaled over the k, over at least 0.05) + 0.4·box score + 0.2·recency
      → Phase 3, for the best few with depth and a pose: SAM 2 mask + depth + pose → a 3D point
      → winner + up to two others in a different place (or, without positions, far apart in time)
      → directions from the asking phone's current pose, when it is in the same world as the sighting

Nothing passing `det_min` → "not_found": never the best wrong frame.

Phase 5 (docs/30), only when the question describes the object ("the red mug next to the laptop"):
every distinct box of a keyframe is a candidate (two mugs in one frame both compete); the keyframe search also
uses the described text; attribute, near and place scores (`basir.memory.describe`) are added; then the local
Gemma looks at the top distinct crops and picks the described one, or says none matches (`basir.query.rerank`).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import logging
import math
import time
from typing import Any, Protocol

import cv2
import numpy as np

from basir.ask.tools import Description, FindResult, Sighting, describe_age
from basir.core.priority import QUESTION, WORKER_CALLER
from basir.memory import describe as dsc
from basir.memory.store import Keyframe, SessionFrame, session_root
from basir.spatial.directions import CurrentPose, directions
from basir.spatial.locate3d import box_mask, mask_ok, mask_position

logger = logging.getLogger("basir.memory.locator")

W_SIMILARITY, W_DETECTION, W_RECENCY = 0.4, 0.4, 0.2
# a search hit in a world the phone is not in now (a tracking segment never joined to the current one)
LOST_TRACK = (
    "The phone lost track of its position since this picture, so it cannot be pointed to from here. Tell the user to"
    " look around with the phone: once the camera has seen it again, you can give directions to it."
)
# the direction to it crosses a tracking drop whose anchor was guessed (docs/32): said, not hidden (user, 2026-12-10)
ROUGH = "rough: the phone lost track of its position after seeing it, so this may be off"
# the asking phone's own tracking is lost: its last pose faces the way the user did before turning
LOST_HERE = (
    "The phone has lost track of where the user is right now, so no direction can be given. Tell the user to move"
    " the phone slowly around the room, then ask again."
)
RECENCY_TAU_S = 3600.0  # recency = exp(-age / tau): an hour-old sighting counts ~0.37
OLDER_APART_S = 120.0  # older sightings shown only if this far apart in time from the ones kept
MIN_SIMILARITY_RANGE = 0.05  # SigLIP cosines of the top keyframes differ by ~0.01: do not blow that up
MAX_PLACED = 5  # 3D positions for this many of the best candidates (from the box; a SAM 2 mask for the best)
SAME_PLACE_M = 0.5  # sightings this close (in one world) are the same object
MAX_DESCRIBED = 12  # Phase 5: attribute, near and place scores for this many of the best candidates
PLACED_DESCRIBED = 8  # Phase 5: positions before the picture check, so its crops are distinct objects


class Perception(Protocol):
    detector_name: str

    async def embed_text(self, texts: list[str]) -> np.ndarray: ...

    async def embed_images(self, jpegs: list[bytes]) -> np.ndarray: ...

    async def detect(self, jpegs: list[bytes], phrase: str) -> list[list[dict[str, Any]]]: ...

    async def segment(self, jpeg: bytes, box: list[float]) -> bytes: ...


class PoseSource(Protocol):
    def current_pose(self, device: str | None = None) -> CurrentPose | None: ...


def rough_direction(poses: Any, current: CurrentPose, sighting_session: str) -> bool:
    """True when the phone's pose and the sighting are only related through a guessed anchor (a tracking drop that
    has not merged back); a pose source without `anchored` (an AR phone's, a replay's) is always exact."""
    anchored = getattr(poses, "anchored", None)
    return anchored is not None and not anchored(current.device, sighting_session, current.session)


def with_rough(sighting: Sighting) -> Sighting:
    return replace(sighting, rough=True, directions=f"{sighting.directions} ({ROUGH})")


class KeyframeStore(Protocol):
    async def count(self) -> int: ...

    async def nearest(
        self, text_embedding: np.ndarray, k: int, since: float | None = None, session: str | None = None
    ) -> list[Keyframe]: ...

    async def latest_session(self, device: str) -> str | None: ...

    async def similarities(self, keyframe_ids: list[str], text_embedding: np.ndarray) -> dict[str, float]: ...

    async def cached_boxes(
        self, keyframe_ids: list[str], phrase: str, model: str
    ) -> dict[str, list[dict[str, Any]]]: ...

    async def cache_boxes(self, keyframe_id: str, phrase: str, model: str, boxes: list[dict[str, Any]]) -> None: ...

    def path(self, keyframe: Keyframe) -> Any: ...

    async def session_frame(self, session: str) -> SessionFrame: ...

    async def session_transform(self, session: str) -> np.ndarray | None: ...

    async def depth(self, keyframe: Keyframe) -> np.ndarray | None: ...


@dataclass
class Candidate:
    keyframe: Keyframe
    box: list[float]
    det_score: float
    score: float = 0.0
    position: np.ndarray | None = None  # metres, in `world`
    world: str | None = None
    camera: np.ndarray | None = None  # the keyframe's camera position, in `world`
    parts: dict[str, float] = field(default_factory=dict)  # Phase 5 score parts, for the trace


@dataclass
class LocateTimings:
    retrieve_s: float = 0.0
    detect_s: float = 0.0
    cached: int = 0
    detected: int = 0
    place_s: float = 0.0
    placed: int = 0
    masked: int = 0
    stages: int = 0  # detection stages run (0 = everything cached)
    describe_s: float = 0.0  # Phase 5 attribute / near / place scoring
    rerank_s: float = 0.0  # Phase 5 picture check
    extra: dict[str, Any] = field(default_factory=dict)


def prior(keyframe: Keyframe, similarities: dict[str, float], now: float) -> float:
    """The part of a candidate's score known before detection: similarity and recency."""
    values = list(similarities.values())
    low, high = (min(values), max(values)) if values else (0.0, 0.0)
    sim = similarities.get(keyframe.id, low)
    sim_norm = (sim - low) / max(high - low, MIN_SIMILARITY_RANGE)
    recency = math.exp(-max(0.0, now - keyframe.t_wall) / RECENCY_TAU_S)
    return W_SIMILARITY * sim_norm + W_RECENCY * recency


def rank(candidates: list[Candidate], similarities: dict[str, float], now: float) -> list[Candidate]:
    """Score and sort, best first. `similarities` maps keyframe id → cosine to the text."""
    for c in candidates:
        c.score = prior(c.keyframe, similarities, now) + W_DETECTION * c.det_score
    return sorted(candidates, key=lambda c: c.score, reverse=True)


def pick(ranked: list[Candidate], extra: int = 2) -> list[Candidate]:
    """The winner, then up to `extra` other sightings, each far apart in time from those kept."""
    kept: list[Candidate] = []
    for c in ranked:
        if all(abs(c.keyframe.t_wall - k.keyframe.t_wall) >= OLDER_APART_S for k in kept):
            kept.append(c)
        if len(kept) > extra:
            break
    return kept


def choose(ranked: list[Candidate], extra: int = 2) -> list[Candidate]:
    """The winner, then up to `extra` sightings of the object somewhere else.

    With positions, "somewhere else" means more than `SAME_PLACE_M` from every kept one in the same
    world (a sighting in another world is always another place: the two cannot be compared). Without
    a position for the winner, fall back to `pick` (far apart in time).
    """
    if not ranked or ranked[0].position is None:
        return pick(ranked, extra)
    kept: list[Candidate] = []
    for c in ranked:
        if c.position is None:
            continue
        if any(
            k.world == c.world and float(np.linalg.norm(c.position - k.position)) <= SAME_PLACE_M
            for k in kept
            if k.position is not None
        ):
            continue
        kept.append(c)
        if len(kept) > extra:
            break
    return kept


def _singular(word: str) -> str:
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith(("ches", "shes", "sses", "xes")):
        return word[:-2]
    if word.endswith("s") and not word.endswith("ss") and len(word) > 3:
        return word[:-1]
    return word


def matching_labels(phrase: str, nouns: list[str]) -> list[str]:
    """Catalogue labels the phrase names: every word of the label is in the phrase ("my car keys" -> "keys")."""
    words = {_singular(w) for w in phrase.lower().replace("-", " ").split()}
    return [n for n in nouns if n and all(_singular(w) in words for w in n.split())]


# Words that do not change which object is meant: "my bed" is the bed (docs/52; the 2026-12-14 session taught
# "my bed" and then "where is the bed?" never searched its sightings).
FILLER_WORDS = frozenset({"my", "the", "a", "an", "our", "your", "his", "her", "their", "this", "that", "these"})


def bare_label(text: str) -> str:
    """The object's words without possessives and articles ("My Bed" -> "bed"); the text itself if nothing is left."""
    words = [w for w in text.lower().replace("-", " ").split() if w not in FILLER_WORDS]
    return " ".join(words) or " ".join(text.lower().split())


def same_thing(phrase: str, label: str) -> bool:
    """True when one names the other: every word of the shorter is in the longer ("bed" and "my bed",
    "wallet" and "red wallet"), singular and plural alike."""
    a = {_singular(w) for w in bare_label(phrase).split()}
    b = {_singular(w) for w in bare_label(label).split()}
    return bool(a) and bool(b) and (a <= b or b <= a)


class MemoryLocator:
    """`Locator` over the keyframe memory."""

    def __init__(
        self,
        store: KeyframeStore,
        perception: Perception,
        top_k: int = 20,
        det_min: float = 0.35,
        poses: PoseSource | None = None,
        first_k: int = 0,
        confident: float = 0.5,
        reranker: Any = None,
        separate_sessions: bool = False,
        nouns: list[str] | None = None,
        remember_s: float = 0.0,
        home_scan: bool = False,
    ) -> None:
        self.store = store
        self.nouns = nouns or []  # the catalogue's labels: what a sighting can be remembered as
        self.remember_s = remember_s  # answer from a sighting this recent before searching (0 = never)
        self.home_scan = home_scan  # docs/57: also the room scan's objects, whatever their age
        self.perception = perception
        self.top_k = top_k
        self.det_min = det_min
        self.first_k = first_k  # 0 = detect all top_k at once
        self.confident = confident
        self.poses = poses
        self.reranker = reranker  # basir.query.rerank.Reranker, or None (no picture check)
        # a phone's question searches only its own session (SEPARATE_SESSIONS); the Console's searches every session
        self.separate_sessions = separate_sessions
        self.last_timings = LocateTimings()
        # docs/52: places the user said were the wrong object ("that's not it"), by bare label: (world, xyz, keyframe)
        self.rejected: dict[str, list[tuple[str | None, tuple[float, ...] | None, str]]] = {}

    async def find(
        self,
        phrase: str,
        since_minutes: float | None = None,
        phrase_en: str | None = None,
        from_device: str | None = None,
        describe: Description | None = None,
    ) -> FindResult:
        token = WORKER_CALLER.set(QUESTION)  # the GPU worker serves a question before guidance and keyframes
        try:
            result = await self._find(phrase, since_minutes, phrase_en, from_device, describe)
            if from_device is None:
                return result
            is_lost = getattr(self.poses, "tracking_lost", None)
            lost = is_lost is not None and bool(is_lost(from_device))
            if result.status == "not_found" and self.remember_s > 0:
                current = self.poses.current_pose(from_device) if self.poses is not None else None
                english = (phrase_en or phrase).strip().lower()
                session = session_root(current.session) if current is not None else await self.scope(from_device)
                # lost: this session's own sightings cannot be pointed to either, so they are told in words too
                world = current.world if current is not None else ("" if lost else None)
                earlier = await self._earlier(phrase, english, from_device, session, world) if session else None
                result = earlier or result
            top = result.sightings[0] if result.status == "found" and result.sightings else None
            if lost and (top is None or top.direction is None):
                return replace(result, message=f"{result.message} {LOST_HERE}")
            if result.status == "not_found":
                return result
            if top is not None and top.direction is None and top.world is not None and self.poses is not None:
                current = self.poses.current_pose(from_device)  # read only when the answer cannot point
                if current is not None and top.world != current.world:
                    result = replace(result, message=f"{result.message} {LOST_TRACK}")
            return result
        finally:
            WORKER_CALLER.reset(token)

    async def scope(self, device: str | None) -> str | None:
        """The session a question from `device` may search: its current one, else its latest; None = every session."""
        if not self.separate_sessions or device is None:
            return None
        current = self.poses.current_pose(device) if self.poses is not None else None
        if current is not None:
            return session_root(current.session)
        latest = await self.store.latest_session(device)
        return latest if latest is not None else f"{device}:none"  # a phone with no session sees nothing

    async def _find(
        self,
        phrase: str,
        since_minutes: float | None,
        phrase_en: str | None,
        from_device: str | None,
        describe: Description | None,
    ) -> FindResult:
        timings = LocateTimings()
        self.last_timings = timings
        if await self.store.count() == 0:
            return FindResult(
                phrase=phrase,
                status="no_memory",
                message="Nothing has been remembered yet: no keyframes are stored. Stream with the phone first.",
            )
        scope = await self.scope(from_device)
        english = (phrase_en or phrase).strip().lower()
        now = time.time()
        since = now - since_minutes * 60 if since_minutes else None

        describe = describe or Description()
        if self.remember_s > 0 and not (describe.attributes or describe.near):
            remembered = await self._remembered(phrase, english, scope, from_device, now, since)
            if remembered is not None:
                return remembered
        described = describe.text(english) if describe else ""
        start = time.perf_counter()
        object_text = describe.text(english) if describe.attributes or describe.near else ""
        text = await self.perception.embed_text([phrase, object_text] if object_text else [phrase])
        only = {"session": scope} if scope is not None else {}
        nearest = await self.store.nearest(text[0], self.top_k, since, **only)
        if object_text:  # frames that match the description, without pushing out frames of the noun
            known = {kf.id for kf in nearest}
            extra = [kf for kf in await self.store.nearest(text[1], self.top_k, since, **only) if kf.id not in known]
            nearest += extra[: self.top_k // 2]
        timings.retrieve_s = time.perf_counter() - start
        if not nearest:
            message = (
                f"No keyframes in the last {since_minutes:g} minutes."
                if since_minutes
                else "Nothing has been remembered in this session yet: walk around with the camera on first."
            )
            return FindResult(phrase=phrase, status="not_found", message=message)

        start = time.perf_counter()
        boxes = await self._boxes(nearest, english, timings, now)
        timings.detect_s = time.perf_counter() - start

        candidates = []
        for kf in nearest:
            if describe:  # every distinct box: the red mug may be the second-best mug in its frame
                for b in dsc.distinct_boxes(boxes.get(kf.id, []), self.det_min):
                    candidates.append(Candidate(kf, [float(v) for v in b["box"]], float(b["score"])))
                continue
            found = [b for b in boxes.get(kf.id, []) if b["score"] >= self.det_min]
            if found:
                best = max(found, key=lambda b: b["score"])
                candidates.append(Candidate(kf, [float(v) for v in best["box"]], float(best["score"])))
        if not candidates:
            return FindResult(
                phrase=phrase,
                status="not_found",
                message=f"Looked through the {len(nearest)} most likely keyframes and did not see a {english}.",
            )
        ranked = rank(candidates, {kf.id: kf.similarity for kf in nearest}, now)
        checked, why = "", ""
        if describe:
            start = time.perf_counter()
            ranked = await self._describe(ranked, describe, english, timings)
            timings.describe_s = time.perf_counter() - start
        start = time.perf_counter()
        await self._place(ranked[: PLACED_DESCRIBED if describe else MAX_PLACED], timings)
        timings.place_s = time.perf_counter() - start
        ranked = [c for c in ranked if not self._is_rejected(english, c.world, c.position, c.keyframe.id)]
        if not ranked:
            return FindResult(
                phrase=phrase,
                status="not_found",
                message=f"The only {english} found was the one the user said was wrong.",
            )
        if self.reranker is not None and (describe.attributes or describe.near):
            ranked, checked, why = await self._check(ranked, described, timings)
        if self.reranker is not None and not checked:  # docs/52: every answer is checked before it is said
            ranked, checked, why = await self._confirm(ranked, described or english, timings)
        current = self.poses.current_pose(from_device) if self.poses is not None else None
        chosen = choose(ranked)
        await self._store_found(chosen[0], english)
        sightings = [self._sighting(c, now, current) for c in chosen]
        if current is not None:
            sightings = [
                with_rough(s)
                if s.direction is not None and rough_direction(self.poses, current, c.keyframe.session)
                else s
                for s, c in zip(sightings, chosen, strict=True)
            ]
        _observe(timings)
        logger.info(
            "find %r: retrieve %.2f s, detect %.2f s (%d frames in %d stages, %d cached), place %.2f s (%d placed)%s",
            english,
            timings.retrieve_s,
            timings.detect_s,
            timings.detected,
            timings.stages,
            timings.cached,
            timings.place_s,
            timings.placed,
            f", describe {timings.describe_s:.2f} s, check {timings.extra.get('rerank', '-')} "
            f"{timings.rerank_s:.2f} s (gap {timings.extra.get('gap')})"
            if describe
            else "",
        )
        message = f"Seen {sightings[0].seen} on {sightings[0].device}."
        if checked == "unsure":
            message = (
                f"The picture check could not confirm that this is a {english}: say where it probably is, but that"
                f" you are not sure. {message}"
            )
        if checked == "no_match":
            message = (
                f"Saw a {english}, but none of the ones seen looked like a {described}."
                f" The closest one is shown. {message}"
            )
        return FindResult(
            phrase=phrase,
            status="found",
            message=message,
            sightings=sightings,
            phrase_en=english,
            described=described,
            checked=checked,
            why=why,
        )

    async def _remembered(
        self, phrase: str, english: str, scope: str | None, device: str | None, now: float, since: float | None
    ) -> FindResult | None:
        """The answer from where the object was last seen while exploring, in the phone's current world; None to
        search the keyframes instead (no such sighting, no current pose, or the store keeps no sightings)."""
        fetch = getattr(self.store, "remembered", None)
        current = self.poses.current_pose(device) if self.poses is not None else None  # None: the latest phone
        if fetch is None or current is None:
            return None
        taught = await self._taught_labels(english, session_root(current.session))  # "my bed" for "bed" (docs/52)
        labels = list(dict.fromkeys([*taught, *matching_labels(english, self.nouns), english]))  # + guidance's own
        oldest = now - self.remember_s if since is None else max(since, now - self.remember_s)
        try:
            seen = [
                r
                for r in await fetch(labels, scope, oldest)
                if r.world == current.world and not self._is_rejected(english, r.world, r.xyz, r.keyframe_id)
            ]
            # docs/57: the scanned room's objects belong to no phone session and never age out; after this session's
            # own (newer) sightings, so a place seen again live wins
            if self.home_scan:
                known = {r.id for r in seen}
                scanned = await fetch(labels, None, None, source="scan")
                seen += [
                    r
                    for r in scanned
                    if r.world == current.world
                    and r.id not in known
                    and not self._is_rejected(english, r.world, r.xyz, r.keyframe_id)
                ]
        except Exception as e:  # no sightings table yet, a database hiccup: search as before
            logger.warning("Reading remembered sightings failed: %r", e)
            return None
        seen.sort(key=lambda r: r.label not in taught)  # the user's own object first, newest first within
        places: list[Any] = []
        for r in seen:  # newest first: the latest sighting of each place, up to three places
            if all(float(np.linalg.norm(np.subtract(r.xyz, p.xyz))) > SAME_PLACE_M for p in places):
                places.append(r)
            if len(places) == 3:
                break
        if not places:
            return None
        checked, why = "", ""
        verdict, looked = await self._verify_remembered(places, english)
        if verdict is not None and verdict.outcome == "none":  # docs/52: none of them is the object: search afresh
            await self._mark_stale([r.id for r in looked])
            logger.info("find %r: the picture check rejected %d remembered place(s); searching", english, len(looked))
            return None
        if verdict is not None and verdict.outcome == "pick" and verdict.pick is not None:
            picked = looked[verdict.pick]
            places = [picked, *[r for r in places if r is not picked]]
            checked, why = "confirmed", verdict.why
        sightings = []
        for r in places:
            d = directions(np.asarray(r.xyz), current.pose, current.up)
            sightings.append(
                Sighting(
                    seen_seconds_ago=round(now - r.t_wall, 1),
                    device=r.device,
                    keyframe_id=r.keyframe_id or "",
                    score=round(r.score, 3),
                    seen=describe_age(now - r.t_wall),
                    det_score=round(r.score, 3),
                    box=[round(v, 1) for v in r.box],
                    directions=d.text,
                    position=[round(v, 3) for v in r.xyz],
                    world=r.world,
                    direction=d.as_dict(),
                    session=r.session,
                    seen_from=list(r.camera) if getattr(r, "camera", None) is not None else None,
                )
            )
            if rough_direction(self.poses, current, r.session):
                sightings[-1] = with_rough(sightings[-1])
        logger.info(
            "find %r: remembered %d place(s), last seen %s%s",
            english,
            len(places),
            sightings[0].seen,
            f", picture check {verdict.outcome}" if verdict is not None else "",
        )
        return FindResult(
            phrase=phrase,
            status="found",
            message=f"Remembered from walking around: seen {sightings[0].seen} on {sightings[0].device}.",
            sightings=sightings,
            phrase_en=places[0].label,
            checked=checked,
            why=why,
        )

    async def _earlier(
        self, phrase: str, english: str, device: str, session: str, world: str | None = None
    ) -> FindResult | None:
        """Not seen where the phone can point: the newest sighting from one of this phone's earlier sessions, or from
        this session but in another world (a tracking segment never joined to the current one), told in words. Its
        coordinates are not comparable, so no direction and no guidance (the user's choice, 2026-12-09)."""
        fetch = getattr(self.store, "remembered", None)
        if fetch is None:
            return None
        labels = list(dict.fromkeys([*matching_labels(english, self.nouns), english]))
        now = time.time()
        try:
            seen = await fetch(labels, None, None, 200)
        except Exception as e:
            logger.warning("Reading earlier sightings failed: %r", e)
            return None
        earlier = next(
            (
                r
                for r in seen
                if r.device == device
                and (session_root(r.session) != session or (world is not None and r.world != world))
            ),
            None,
        )
        if earlier is None:
            return None
        this_session = session_root(earlier.session) == session
        age = describe_age(now - earlier.t_wall)
        sighting = Sighting(
            seen_seconds_ago=round(now - earlier.t_wall, 1),
            device=earlier.device,
            keyframe_id=earlier.keyframe_id or "",
            score=round(earlier.score, 3),
            seen=age,
            det_score=round(earlier.score, 3),
            box=[round(v, 1) for v in earlier.box],
        )  # no position, world or direction: guidance cannot start from it
        where = "in this session" if this_session else "in an earlier session"
        logger.info("find %r: last seen %s %s (%s)", english, age, where, earlier.session)
        why = (
            "but the phone lost track of its position since then, so it cannot be pointed to from here"
            if this_session
            else "so it cannot be pointed to from here (each session has its own map)"
        )
        return FindResult(
            phrase=phrase,
            status="found",
            message=(
                f"Last seen {age}, {where}, {why}. Tell the user to look around with the phone: once the camera"
                f" has seen the {earlier.label} again, you can give directions and the arrows will lead the way."
            ),
            sightings=[sighting],
            phrase_en=earlier.label,
        )

    async def _describe(
        self, ranked: list[Candidate], describe: Description, noun: str, timings: LocateTimings
    ) -> list[Candidate]:
        """Add attribute, near and place scores to the best `MAX_DESCRIBED` candidates and sort again."""
        pool, rest = ranked[:MAX_DESCRIBED], ranked[MAX_DESCRIBED:]
        if describe.attributes:
            images: dict[str, np.ndarray] = {}
            crops = []
            for c in pool:
                if c.keyframe.id not in images:
                    images[c.keyframe.id] = self._image(c.keyframe)
                crops.append(dsc.jpeg(dsc.crop(images[c.keyframe.id], c.box)))
            embedded = await self.perception.embed_images(crops)
            obj = " ".join([*describe.attributes, noun])
            texts = await self.perception.embed_text([f"a photo of a {obj}", f"a photo of a {noun}"])
            for c, v in zip(pool, dsc.attribute_scores(embedded, texts[0], texts[1]), strict=True):
                c.parts["attribute"] = round(float(v), 3)
                c.score += dsc.W_ATTRIBUTE * float(v)
        if describe.near:
            frames = list({c.keyframe.id: c.keyframe for c in pool}.values())
            near = await self._boxes(frames, describe.near, timings)
            for c in pool:
                others = [b["box"] for b in near.get(c.keyframe.id, []) if b["score"] >= self.det_min]
                v = dsc.near_score(c.box, others)
                c.parts["near"] = round(v, 3)
                c.score += dsc.W_NEAR * v
        if describe.place:
            text = await self.perception.embed_text([f"a photo of a {describe.place}"])
            sims = await self.store.similarities(list({c.keyframe.id for c in pool}), text[0])
            values = dsc.spread([sims.get(c.keyframe.id, 0.0) for c in pool], dsc.MIN_PLACE_RANGE)
            for c, v in zip(pool, values, strict=True):
                c.parts["place"] = round(float(v), 3)
                c.score += dsc.W_PLACE * float(v)
        return sorted(pool, key=lambda c: c.score, reverse=True) + rest

    async def _check(
        self, ranked: list[Candidate], described: str, timings: LocateTimings
    ) -> tuple[list[Candidate], str, str]:
        """The picture check over the best distinct candidates: the pick goes first; "no_match" if none fits."""
        pool = distinct(ranked, self.reranker.top)
        gap = pool[0].score - pool[1].score if len(pool) > 1 else None
        timings.extra["gap"] = None if gap is None else round(gap, 3)
        if gap is None or gap >= self.reranker.margin:  # one object, or the scores are already sure
            timings.extra["rerank"] = "skipped"
            _count_rerank("skipped", None)
            return ranked, "", ""
        margin = dsc.CONTEXT_MARGIN if " next to " in described else dsc.CROP_MARGIN
        images: dict[str, np.ndarray] = {}
        crops = []
        for c in pool:
            if c.keyframe.id not in images:
                images[c.keyframe.id] = self._image(c.keyframe)
            crops.append(dsc.crop(images[c.keyframe.id], c.box, margin))
        verdict = await self.reranker.choose(crops, described)
        timings.rerank_s = verdict.seconds
        timings.extra["rerank"] = verdict.outcome
        _count_rerank(verdict.outcome, verdict.seconds)
        logger.info(
            "picture check %r over %d crops: %s %s (%s)",
            described,
            len(pool),
            verdict.outcome,
            verdict.pick,
            verdict.why,
        )
        if verdict.outcome == "none":
            return ranked, "no_match", verdict.why
        if verdict.outcome != "pick" or verdict.pick is None:
            return ranked, "", ""
        chosen = pool[verdict.pick]
        if chosen is not ranked[0]:
            chosen.score = ranked[0].score + 1e-3
            ranked = [chosen, *[c for c in ranked if c is not chosen]]
            await self._place([chosen], timings)  # its SAM 2 mask, for the position and the picture
        return ranked, "match", verdict.why

    async def _confirm(
        self, ranked: list[Candidate], what: str, timings: LocateTimings
    ) -> tuple[list[Candidate], str, str]:
        """docs/52: the picture check on the best distinct candidates of a search nothing checked yet.

        "confirmed" (its pick goes first), "unsure" (none of the crops shows it: the answer says so), or "" (the
        check timed out or failed: the scored order stands)."""
        assert self.reranker is not None
        pool = distinct(ranked, self.reranker.top)
        images: dict[str, np.ndarray] = {}
        crops = []
        for c in pool:
            if c.keyframe.id not in images:
                images[c.keyframe.id] = self._image(c.keyframe)
            crops.append(dsc.crop(images[c.keyframe.id], c.box, dsc.CROP_MARGIN))
        verdict = await self.reranker.choose(crops, what)
        timings.rerank_s += verdict.seconds
        timings.extra["confirm"] = verdict.outcome
        _count_rerank(f"confirm_{verdict.outcome}", verdict.seconds)
        logger.info(
            "picture check %r over %d crops: %s %s (%s)", what, len(pool), verdict.outcome, verdict.pick, verdict.why
        )
        if verdict.outcome == "none":
            return ranked, "unsure", verdict.why
        if verdict.outcome != "pick" or verdict.pick is None or not 0 <= verdict.pick < len(pool):
            return ranked, "", ""
        chosen = pool[verdict.pick]
        if chosen is not ranked[0]:
            chosen.score = ranked[0].score + 1e-3
            ranked = [chosen, *[c for c in ranked if c is not chosen]]
            await self._place([chosen], timings)  # its SAM 2 mask, for the position and the picture
        return ranked, "confirmed", verdict.why

    async def _verify_remembered(self, places: list[Any], english: str) -> tuple[Any, list[Any]]:
        """docs/52: the picture check on remembered places that have a keyframe: (verdict or None, places looked at).

        Sightings of the background scan were never checked, and most answers of the 2026-12-14 session came from
        them."""
        get = getattr(self.store, "get", None)
        if self.reranker is None or get is None:
            return None, []
        looked, crops = [], []
        for r in places[: self.reranker.top]:
            if not r.keyframe_id or not r.box:
                continue
            try:
                kf = await get(r.keyframe_id)
                if kf is None:
                    continue
                crops.append(dsc.crop(self._image(kf), [float(v) for v in r.box], dsc.CROP_MARGIN))
                looked.append(r)
            except Exception as e:  # a deleted picture: that place stays unchecked
                logger.warning("Remembered sighting %s has no picture to check: %r", r.id, e)
        if not crops:
            return None, []
        verdict = await self.reranker.choose(crops, english)
        _count_rerank(f"remembered_{verdict.outcome}", verdict.seconds)
        logger.info(
            "picture check %r over %d remembered place(s): %s %s (%s)",
            english,
            len(crops),
            verdict.outcome,
            verdict.pick,
            verdict.why,
        )
        if verdict.outcome not in ("pick", "none"):
            return None, []
        if verdict.outcome == "pick" and (verdict.pick is None or not 0 <= verdict.pick < len(looked)):
            return None, []
        return verdict, looked

    async def _taught_labels(self, english: str, root: str | None) -> list[str]:
        """Labels of objects this phone session taught that name the same thing as `english`."""
        taught = getattr(self.store, "taught_objects", None)
        if taught is None or not root:
            return []
        try:
            return [o.label for o in await taught(root) if same_thing(english, o.label)]
        except Exception as e:
            logger.warning("Reading taught objects failed: %r", e)
            return []

    async def _mark_stale(self, ids: list[int]) -> None:
        mark = getattr(self.store, "mark_stale", None)
        if mark is None or not ids:
            return
        try:
            await mark(ids)
        except Exception as e:
            logger.warning("Marking sightings stale failed: %r", e)

    def _is_rejected(self, english: str, world: str | None, xyz: Any, keyframe_id: str | None) -> bool:
        for w, p, k in self.rejected.get(bare_label(english), []):
            if keyframe_id and k and keyframe_id == k:
                return True
            if world is None or w != world or p is None or xyz is None:
                continue
            if float(np.linalg.norm(np.subtract(xyz, p))) <= SAME_PLACE_M:
                return True
        return False

    async def reject(self, phrase_en: str, sighting: Sighting) -> None:
        """docs/52: the user said this sighting is not the object. It is not offered again, and the stored sightings
        at that place are marked stale."""
        english = phrase_en.strip().lower()
        position = tuple(float(v) for v in sighting.position) if sighting.position else None
        entries = self.rejected.setdefault(bare_label(english), [])
        entries.append((sighting.world, position, sighting.keyframe_id))
        del entries[:-20]
        fetch = getattr(self.store, "remembered", None)
        if fetch is None:
            return
        labels = list(dict.fromkeys([*matching_labels(english, self.nouns), english, bare_label(english)]))
        try:
            rows = await fetch(labels, None, None)
        except Exception as e:
            logger.warning("Reading sightings to reject failed: %r", e)
            return
        ids = [r.id for r in rows if self._is_rejected(english, r.world, r.xyz, r.keyframe_id)]
        await self._mark_stale(ids)
        logger.info("find %r: the user rejected a sighting; %d stored sighting(s) marked stale", english, len(ids))

    async def _place(self, candidates: list[Candidate], timings: LocateTimings) -> None:
        """A 3D position for each candidate whose keyframe has depth, a pose and intrinsics.

        Only the best candidate gets a SAM 2 mask (~0.1 s each); the others are placed from the central
        half of their box, which is enough to tell whether two sightings are the same place (0.5 m).
        The best one's mask is cached, so its sighting picture reuses it.
        """
        frames: dict[str, SessionFrame] = {}
        transforms: dict[str, np.ndarray | None] = {}
        for i, c in enumerate(candidates):
            kf = c.keyframe
            K, pose = kf.K, kf.pose_matrix
            if K is None or pose is None or not kf.depth_path:
                continue
            depth = await self.store.depth(kf)
            if depth is None:
                continue
            mask = None
            if i == 0:
                try:
                    png = await self.perception.segment(self.store.path(kf).read_bytes(), c.box)
                    decoded = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_GRAYSCALE)
                    mask = decoded > 0 if decoded is not None else None
                    timings.masked += 1
                    if mask is not None and mask.any() and not mask_ok(mask, c.box):  # docs/52: not one object
                        c.parts["mask"] = 0.0
                        mask = None
                except Exception as e:
                    logger.warning("SAM 2 mask for keyframe %s failed, using the box: %s", kf.id, e)
            if mask is None or not mask.any():
                mask = box_mask((kf.height, kf.width), c.box)
            if kf.session not in frames:
                frames[kf.session] = await self.store.session_frame(kf.session)
                transforms[kf.session] = await self.store.session_transform(kf.session)
            if (transform := transforms[kf.session]) is not None:
                pose = transform @ pose  # a relocalised session: its own poses, mapped into its world (docs/32)
            position = mask_position(mask, depth, K, pose)
            if position is None:
                continue
            c.position, c.world = position.xyz, frames[kf.session].world
            c.camera = np.asarray(pose, dtype=np.float64)[:3, 3]
            timings.placed += 1

    async def _store_found(self, c: Candidate, english: str) -> None:
        """Keep where the search found it, as a sighting in its session's own coordinates (docs/33), so the next
        question answers from it with directions."""
        add = getattr(self.store, "add_sighting", None)
        if add is None or c.position is None or c.det_score < self.det_min:
            return
        kf = c.keyframe
        local = np.asarray(c.position, dtype=np.float64)
        try:
            transform = await self.store.session_transform(kf.session)
            if transform is not None:  # stored in session coordinates; read back through t_world_session
                inv = np.linalg.inv(transform)
                local = inv[:3, :3] @ local + inv[:3, 3]
            label = (matching_labels(english, self.nouns) or [english])[0]
            await add(kf.session, kf.device, label, local.tolist(), c.det_score, kf.t_wall, kf.id, c.box, "search")
        except Exception as e:  # remembering is a bonus: the answer still goes out
            logger.warning("Storing the found %s failed: %r", english, e)

    @staticmethod
    def _sighting(c: Candidate, now: float, current: CurrentPose | None) -> Sighting:
        sighting = Sighting(
            seen_seconds_ago=round(now - c.keyframe.t_wall, 1),
            seen=describe_age(now - c.keyframe.t_wall),
            device=c.keyframe.device,
            keyframe_id=c.keyframe.id,
            score=round(c.score, 3),
            det_score=round(c.det_score, 3),
            box=[round(v, 1) for v in c.box],
            session=c.keyframe.session,
        )
        if c.position is None:
            return sighting
        sighting = replace(sighting, position=[round(float(v), 3) for v in c.position], world=c.world)
        if c.camera is not None:
            sighting = replace(sighting, seen_from=[round(float(v), 3) for v in c.camera])
        if current is not None and current.world == c.world:
            d = directions(c.position, current.pose, current.up)
            sighting = replace(sighting, directions=d.text, direction=d.as_dict())
        return sighting

    async def _boxes(
        self, keyframes: list[Keyframe], phrase: str, timings: LocateTimings, now: float | None = None
    ) -> dict[str, list[dict[str, Any]]]:
        """Detections per keyframe: cached ones, then the missing ones in up to two stages.

        With `first_k`, the `first_k` missing frames with the best prior (similarity + recency) are detected
        first; the rest only if no frame so far has a detection of at least `confident`. Frames that were
        not detected are absent from the result (and not cached).
        """
        model = self.perception.detector_name
        cached = await self.store.cached_boxes([kf.id for kf in keyframes], phrase, model)
        missing = [kf for kf in keyframes if kf.id not in cached]
        timings.cached = len(cached)
        _count_cache(len(cached), len(missing))
        if not missing:
            return cached
        stages = [missing]
        if 0 < self.first_k < len(missing):
            similarities = {kf.id: kf.similarity for kf in keyframes}
            when = time.time() if now is None else now
            ordered = sorted(missing, key=lambda kf: prior(kf, similarities, when), reverse=True)
            stages = [ordered[: self.first_k], ordered[self.first_k :]]
        for i, stage in enumerate(stages):
            if i > 0 and self._confident(cached):
                break
            results = await self.perception.detect([self.store.path(kf).read_bytes() for kf in stage], phrase)
            for kf, found in zip(stage, results, strict=True):
                cached[kf.id] = found
                await self.store.cache_boxes(kf.id, phrase, model, found)
            timings.detected += len(stage)
            timings.stages += 1
        return cached

    def _image(self, keyframe: Keyframe) -> np.ndarray:
        image = cv2.imread(str(self.store.path(keyframe)))
        if image is None:
            raise FileNotFoundError(f"keyframe picture {keyframe.id} is missing")
        return image

    def _confident(self, boxes: dict[str, list[dict[str, Any]]]) -> bool:
        return any(b["score"] >= self.confident for found in boxes.values() for b in found)


def distinct(ranked: list[Candidate], n: int) -> list[Candidate]:
    """Up to `n` of the best candidates that are different objects.

    Different means: not the same box of one keyframe (IoU > 0.5) and, with positions in one world, more than
    `SAME_PLACE_M` apart. Two keyframes of one object without positions both stay (either is a right answer).
    """
    kept: list[Candidate] = []
    for c in ranked:
        if not any(_same_object(c, k) for k in kept):
            kept.append(c)
        if len(kept) >= n:
            break
    return kept


def _same_object(a: Candidate, b: Candidate) -> bool:
    if a.keyframe.id == b.keyframe.id and dsc.iou(a.box, b.box) > dsc.SAME_BOX_IOU:
        return True
    return (
        a.position is not None
        and b.position is not None
        and a.world == b.world
        and float(np.linalg.norm(a.position - b.position)) <= SAME_PLACE_M
    )


def _count_cache(hits: int, misses: int) -> None:
    from basir.api.metrics import DETECTION_CACHE

    DETECTION_CACHE.labels("hit").inc(hits)
    DETECTION_CACHE.labels("miss").inc(misses)


def _count_rerank(outcome: str, seconds: float | None) -> None:
    from basir.api.metrics import QUERY_RERANK_SECONDS, QUERY_RERANK_TOTAL

    QUERY_RERANK_TOTAL.labels(outcome).inc()
    if seconds is not None:
        QUERY_RERANK_SECONDS.observe(seconds)


def _observe(timings: LocateTimings) -> None:
    from basir.api.metrics import LOCATE_SECONDS

    LOCATE_SECONDS.labels("retrieve").observe(timings.retrieve_s)
    LOCATE_SECONDS.labels("detect").observe(timings.detect_s)
    LOCATE_SECONDS.labels("place").observe(timings.place_s)
    if timings.describe_s:
        LOCATE_SECONDS.labels("describe").observe(timings.describe_s)
