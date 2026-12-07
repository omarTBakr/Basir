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
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import logging
import math
import time
from typing import Any, Protocol

import cv2
import numpy as np

from basir.ask.tools import FindResult, Sighting, describe_age
from basir.memory.store import Keyframe, SessionFrame
from basir.spatial.directions import CurrentPose, directions
from basir.spatial.locate3d import box_mask, mask_position

logger = logging.getLogger("basir.memory.locator")

W_SIMILARITY, W_DETECTION, W_RECENCY = 0.4, 0.4, 0.2
RECENCY_TAU_S = 3600.0  # recency = exp(-age / tau): an hour-old sighting counts ~0.37
OLDER_APART_S = 120.0  # older sightings shown only if this far apart in time from the ones kept
MIN_SIMILARITY_RANGE = 0.05  # SigLIP cosines of the top keyframes differ by ~0.01: do not blow that up
MAX_PLACED = 5  # 3D positions for this many of the best candidates (from the box; a SAM 2 mask for the best)
SAME_PLACE_M = 0.5  # sightings this close (in one world) are the same object


class Perception(Protocol):
    detector_name: str

    async def embed_text(self, texts: list[str]) -> np.ndarray: ...

    async def detect(self, jpegs: list[bytes], phrase: str) -> list[list[dict[str, Any]]]: ...

    async def segment(self, jpeg: bytes, box: list[float]) -> bytes: ...


class PoseSource(Protocol):
    def current_pose(self, device: str | None = None) -> CurrentPose | None: ...


class KeyframeStore(Protocol):
    async def count(self) -> int: ...

    async def nearest(self, text_embedding: np.ndarray, k: int, since: float | None = None) -> list[Keyframe]: ...

    async def cached_boxes(
        self, keyframe_ids: list[str], phrase: str, model: str
    ) -> dict[str, list[dict[str, Any]]]: ...

    async def cache_boxes(self, keyframe_id: str, phrase: str, model: str, boxes: list[dict[str, Any]]) -> None: ...

    def path(self, keyframe: Keyframe) -> Any: ...

    async def session_frame(self, session: str) -> SessionFrame: ...

    async def depth(self, keyframe: Keyframe) -> np.ndarray | None: ...


@dataclass
class Candidate:
    keyframe: Keyframe
    box: list[float]
    det_score: float
    score: float = 0.0
    position: np.ndarray | None = None  # metres, in `world`
    world: str | None = None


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
    ) -> None:
        self.store = store
        self.perception = perception
        self.top_k = top_k
        self.det_min = det_min
        self.first_k = first_k  # 0 = detect all top_k at once
        self.confident = confident
        self.poses = poses
        self.last_timings = LocateTimings()

    async def find(
        self,
        phrase: str,
        since_minutes: float | None = None,
        phrase_en: str | None = None,
        from_device: str | None = None,
    ) -> FindResult:
        timings = LocateTimings()
        self.last_timings = timings
        if await self.store.count() == 0:
            return FindResult(
                phrase=phrase,
                status="no_memory",
                message="Nothing has been remembered yet: no keyframes are stored. Stream with the phone first.",
            )
        english = (phrase_en or phrase).strip().lower()
        now = time.time()
        since = now - since_minutes * 60 if since_minutes else None

        start = time.perf_counter()
        text = await self.perception.embed_text([phrase])
        nearest = await self.store.nearest(text[0], self.top_k, since)
        timings.retrieve_s = time.perf_counter() - start
        if not nearest:
            return FindResult(
                phrase=phrase, status="not_found", message=f"No keyframes in the last {since_minutes:g} minutes."
            )

        start = time.perf_counter()
        boxes = await self._boxes(nearest, english, timings, now)
        timings.detect_s = time.perf_counter() - start

        candidates = []
        for kf in nearest:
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
        start = time.perf_counter()
        await self._place(ranked[:MAX_PLACED], timings)
        timings.place_s = time.perf_counter() - start
        current = self.poses.current_pose(from_device) if self.poses is not None else None
        sightings = [self._sighting(c, now, current) for c in choose(ranked)]
        _observe(timings)
        logger.info(
            "find %r: retrieve %.2f s, detect %.2f s (%d frames in %d stages, %d cached), place %.2f s (%d placed)",
            english,
            timings.retrieve_s,
            timings.detect_s,
            timings.detected,
            timings.stages,
            timings.cached,
            timings.place_s,
            timings.placed,
        )
        return FindResult(
            phrase=phrase,
            status="found",
            message=f"Seen {sightings[0].seen} on {sightings[0].device}.",
            sightings=sightings,
            phrase_en=english,
        )

    async def _place(self, candidates: list[Candidate], timings: LocateTimings) -> None:
        """A 3D position for each candidate whose keyframe has depth, a pose and intrinsics.

        Only the best candidate gets a SAM 2 mask (~0.1 s each); the others are placed from the central
        half of their box, which is enough to tell whether two sightings are the same place (0.5 m).
        The best one's mask is cached, so its sighting picture reuses it.
        """
        frames: dict[str, SessionFrame] = {}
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
                except Exception as e:
                    logger.warning("SAM 2 mask for keyframe %s failed, using the box: %s", kf.id, e)
            if mask is None or not mask.any():
                mask = box_mask((kf.height, kf.width), c.box)
            position = mask_position(mask, depth, K, pose)
            if position is None:
                continue
            if kf.session not in frames:
                frames[kf.session] = await self.store.session_frame(kf.session)
            c.position, c.world = position.xyz, frames[kf.session].world
            timings.placed += 1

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
        )
        if c.position is None:
            return sighting
        sighting = replace(sighting, position=[round(float(v), 3) for v in c.position], world=c.world)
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

    def _confident(self, boxes: dict[str, list[dict[str, Any]]]) -> bool:
        return any(b["score"] >= self.confident for found in boxes.values() for b in found)


def _observe(timings: LocateTimings) -> None:
    from basir.api.metrics import LOCATE_SECONDS

    LOCATE_SECONDS.labels("retrieve").observe(timings.retrieve_s)
    LOCATE_SECONDS.labels("detect").observe(timings.detect_s)
    LOCATE_SECONDS.labels("place").observe(timings.place_s)
