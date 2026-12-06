"""From a phrase to where the object was last seen (PLAN.md §7 "Locate"), for the `find_object` tool.

    text embedding (SigLIP 2, Arabic or English)
      → top-k keyframes by cosine (pgvector), optionally only the last N minutes
      → Grounding DINO with the English phrase on those keyframes (batched; cached per keyframe+phrase)
      → keep keyframes whose best box reaches `det_min`
      → score = 0.4·similarity (scaled over the k, over at least 0.05) + 0.4·box score + 0.2·recency
      → winner (+ up to two older sightings far apart in time); SAM 2 masks the winner's box

Nothing passing `det_min` → "not_found": never the best wrong frame.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
import math
import time
from typing import Any, Protocol

import numpy as np

from basir.ask.tools import FindResult, Sighting, describe_age
from basir.memory.store import Keyframe

logger = logging.getLogger("basir.memory.locator")

W_SIMILARITY, W_DETECTION, W_RECENCY = 0.4, 0.4, 0.2
RECENCY_TAU_S = 3600.0  # recency = exp(-age / tau): an hour-old sighting counts ~0.37
OLDER_APART_S = 120.0  # older sightings shown only if this far apart in time from the ones kept
MIN_SIMILARITY_RANGE = 0.05  # SigLIP cosines of the top keyframes differ by ~0.01: do not blow that up


class Perception(Protocol):
    detector_name: str

    async def embed_text(self, texts: list[str]) -> np.ndarray: ...

    async def detect(self, jpegs: list[bytes], phrase: str) -> list[list[dict[str, Any]]]: ...


class KeyframeStore(Protocol):
    async def count(self) -> int: ...

    async def nearest(self, text_embedding: np.ndarray, k: int, since: float | None = None) -> list[Keyframe]: ...

    async def cached_boxes(
        self, keyframe_ids: list[str], phrase: str, model: str
    ) -> dict[str, list[dict[str, Any]]]: ...

    async def cache_boxes(self, keyframe_id: str, phrase: str, model: str, boxes: list[dict[str, Any]]) -> None: ...

    def path(self, keyframe: Keyframe) -> Any: ...


@dataclass
class Candidate:
    keyframe: Keyframe
    box: list[float]
    det_score: float
    score: float = 0.0


@dataclass
class LocateTimings:
    retrieve_s: float = 0.0
    detect_s: float = 0.0
    cached: int = 0
    detected: int = 0
    extra: dict[str, Any] = field(default_factory=dict)


def rank(candidates: list[Candidate], similarities: dict[str, float], now: float) -> list[Candidate]:
    """Score and sort, best first. `similarities` maps keyframe id → cosine to the text."""
    values = list(similarities.values())
    low, high = (min(values), max(values)) if values else (0.0, 0.0)
    for c in candidates:
        sim = similarities.get(c.keyframe.id, low)
        sim_norm = (sim - low) / max(high - low, MIN_SIMILARITY_RANGE)
        recency = math.exp(-max(0.0, now - c.keyframe.t_wall) / RECENCY_TAU_S)
        c.score = W_SIMILARITY * sim_norm + W_DETECTION * c.det_score + W_RECENCY * recency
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


class MemoryLocator:
    """`Locator` over the keyframe memory."""

    def __init__(self, store: KeyframeStore, perception: Perception, top_k: int = 20, det_min: float = 0.35) -> None:
        self.store = store
        self.perception = perception
        self.top_k = top_k
        self.det_min = det_min
        self.last_timings = LocateTimings()

    async def find(self, phrase: str, since_minutes: float | None = None, phrase_en: str | None = None) -> FindResult:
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
        boxes = await self._boxes(nearest, english, timings)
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
        kept = pick(rank(candidates, {kf.id: kf.similarity for kf in nearest}, now))
        sightings = [
            Sighting(
                seen_seconds_ago=round(now - c.keyframe.t_wall, 1),
                seen=describe_age(now - c.keyframe.t_wall),
                device=c.keyframe.device,
                keyframe_id=c.keyframe.id,
                score=round(c.score, 3),
                det_score=round(c.det_score, 3),
                box=[round(v, 1) for v in c.box],
            )
            for c in kept
        ]
        return FindResult(
            phrase=phrase,
            status="found",
            message=f"Seen {sightings[0].seen} on {sightings[0].device}.",
            sightings=sightings,
        )

    async def _boxes(
        self, keyframes: list[Keyframe], phrase: str, timings: LocateTimings
    ) -> dict[str, list[dict[str, Any]]]:
        model = self.perception.detector_name
        cached = await self.store.cached_boxes([kf.id for kf in keyframes], phrase, model)
        missing = [kf for kf in keyframes if kf.id not in cached]
        timings.cached, timings.detected = len(cached), len(missing)
        if missing:
            jpegs = [self.store.path(kf).read_bytes() for kf in missing]
            results = await self.perception.detect(jpegs, phrase)
            for kf, found in zip(missing, results, strict=True):
                cached[kf.id] = found
                await self.store.cache_boxes(kf.id, phrase, model, found)
        return cached
