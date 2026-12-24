"""The object catalogue: what is in the home, found in the background while the GPU is idle (docs/33).

Every stored keyframe is scanned once for a household noun list (`catalogue_nouns.yaml`, in one OWLv2
pass). Each box gets a 3D point (the keyframe's depth, pose and its session's world transform), and boxes are
merged into objects: the same label in the same world within `merge_m` is one object, whose sightings count, last
seen time and best view (highest score) are updated. A box from a keyframe without depth or pose is merged by label
and world only (one unplaced object per label and world). The best view gets a SAM 2 mask thumbnail.

The scan asks the GPU worker as `IDLE` (behind questions, guidance, estimation, live frames and keyframes) and only
after the worker has been quiet for `idle_s`, so it never slows an answer.

*Remembered while exploring*: a phone that streams keeps the worker busy, so the idle scan would wait until it
stops. While keyframes are arriving, one fresh keyframe is scanned every `explore_s` seconds as `KEYFRAME` (newest
first), and every placed box is also kept as a sighting (`object_sightings`, in the session's own coordinates), so
"where is my X" can answer from where X was last seen, compared with where the phone is now.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Sequence
from contextlib import suppress
from dataclasses import dataclass, replace
import logging
from pathlib import Path
import time
from typing import Any
import uuid

import cv2
import numpy as np
from prometheus_client import Counter, Gauge
import yaml

from basir.core.priority import IDLE, KEYFRAME, WORKER_CALLER
from basir.memory.store import CatalogueObject, Keyframe
from basir.spatial.locate3d import box_mask, mask_position

logger = logging.getLogger("basir.memory.catalogue")

NOUNS_FILE = Path(__file__).with_name("catalogue_nouns.yaml")
THUMB_SIDE = 160
EXPLORING_S = 20.0  # a keyframe this recent means a phone is walking around now

CATALOGUE_KEYFRAMES = Counter("basir_catalogue_keyframes_total", "Keyframes the object catalogue has scanned")
CATALOGUE_OBJECTS = Gauge("basir_catalogue_objects", "Objects in the catalogue (last count)")


def load_nouns(path: Path = NOUNS_FILE) -> list[str]:
    nouns = yaml.safe_load(path.read_text())["nouns"]
    return [str(n).strip().lower() for n in nouns if str(n).strip()]


def chunks(items: Sequence[str], size: int) -> list[list[str]]:
    return [list(items[i : i + size]) for i in range(0, len(items), size)]


@dataclass(frozen=True)
class Seen:
    """One box of one keyframe, placed (or not)."""

    label: str
    score: float
    box: tuple[float, ...]
    keyframe_id: str
    t_wall: float
    world: str  # the keyframe session's world
    xyz: tuple[float, ...] | None  # None without depth or pose


def merge(objects: list[CatalogueObject], seen: Seen, merge_m: float) -> CatalogueObject:
    """The object `seen` belongs to, updated (or a new one). `objects` are the candidates with seen's label.

    With a position: the nearest object of the same world within `merge_m`. Without: the unplaced one of that world.
    """
    match: CatalogueObject | None = None
    if seen.xyz is not None:
        best = merge_m
        for obj in objects:
            if obj.world == seen.world and obj.xyz is not None:
                d = float(np.linalg.norm(np.subtract(obj.xyz, seen.xyz)))
                if d <= best:
                    match, best = obj, d
    else:
        match = next((o for o in objects if o.xyz is None and o.world == seen.world), None)
    if match is None:
        return CatalogueObject(
            str(uuid.uuid4()),
            seen.world,
            seen.label,
            seen.xyz,
            seen.t_wall,
            seen.t_wall,
            1,
            seen.keyframe_id,
            seen.box,
            seen.score,
        )
    xyz = match.xyz
    if seen.xyz is not None and match.xyz is not None:  # running mean of the position
        n = match.sightings
        xyz = tuple((np.asarray(match.xyz) * n + np.asarray(seen.xyz)) / (n + 1))
    better = seen.score > match.score
    return replace(
        match,
        xyz=xyz,
        last_seen=max(match.last_seen, seen.t_wall),
        first_seen=min(match.first_seen, seen.t_wall),
        sightings=match.sightings + 1,
        keyframe_id=seen.keyframe_id if better else match.keyframe_id,
        box=seen.box if better else match.box,
        score=max(seen.score, match.score),
        thumb_path=None if better else match.thumb_path,  # a better view needs a new thumbnail
    )


def thumbnail(jpeg: bytes, box: Sequence[float], mask_png: bytes | None, side: int = THUMB_SIDE) -> bytes:
    """A square crop around the box, the mask's outside dimmed, as JPEG."""
    bgr = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("keyframe is not a JPEG")
    h, w = bgr.shape[:2]
    if mask_png is not None:
        mask = cv2.imdecode(np.frombuffer(mask_png, np.uint8), cv2.IMREAD_GRAYSCALE)
        if mask is not None and mask.shape == (h, w):
            dim = (bgr * 0.35).astype(np.uint8)
            bgr = np.where(mask[..., None] > 0, bgr, dim)
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    half = max(x1 - x0, y1 - y0) * 0.65 + 8
    a, b = int(max(0, cx - half)), int(max(0, cy - half))
    c, d = int(min(w, cx + half)), int(min(h, cy + half))
    crop = cv2.resize(bgr[b:d, a:c], (side, side), interpolation=cv2.INTER_AREA)
    ok, out = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise ValueError("could not encode the thumbnail")
    return out.tobytes()


class Catalogue:
    """The background scan. `start()` once; `stop()` at shutdown."""

    def __init__(
        self,
        store: Any,
        perception: Any,
        nouns: list[str],
        *,
        chunk: int = 128,
        min_score: float = 0.25,
        merge_m: float = 0.5,
        idle_s: float = 0.5,
        idle_for: Callable[[], float] | None = None,
        poll_s: float = 2.0,
        explore_s: float = 0.0,
        source: str = "explore",
    ) -> None:
        self.store, self.perception = store, perception
        self.nouns, self.chunk = nouns, chunk
        self.min_score, self.merge_m, self.idle_s = min_score, merge_m, idle_s
        self.idle_for = idle_for or (lambda: float("inf"))
        self.poll_s = poll_s
        self.explore_s = explore_s  # 0 = no scanning while the worker is busy
        self._explored = 0.0
        self.scanned = 0
        self.last_error: str | None = None
        self._task: asyncio.Task[None] | None = None
        self._frames: dict[str, Any] = {}  # session -> (world, T_world_session)
        self.source = source  # what its sightings are marked as: "explore", or "scan" for the home scan (docs/57)

    def start(self) -> None:
        self._task = asyncio.create_task(self._run())

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            with suppress(asyncio.CancelledError):
                await self._task

    async def _run(self) -> None:
        WORKER_CALLER.set(IDLE)
        while True:
            try:
                if self.idle_for() < self.idle_s:
                    if not await self._explore():
                        await asyncio.sleep(self.idle_s)
                    continue
                batch = await self.store.uncatalogued(1)
                if not batch:
                    await asyncio.sleep(self.poll_s)
                    continue
                await self.scan(batch[0])
            except asyncio.CancelledError:
                raise
            except Exception as e:  # the database or the worker hiccupped: try again later
                self.last_error = repr(e)
                logger.warning("Catalogue scan failed: %r", e)
                await asyncio.sleep(self.poll_s)

    async def _explore(self) -> bool:
        """While a phone streams: scan its newest keyframe, at most every `explore_s`; True if one was scanned."""
        if self.explore_s <= 0 or time.monotonic() - self._explored < self.explore_s:
            return False
        self._explored = time.monotonic()
        batch = await self.store.uncatalogued(1, newest=True)
        if not batch or time.time() - batch[0].t_wall > EXPLORING_S:
            return False
        token = WORKER_CALLER.set(KEYFRAME)  # alongside the keyframes being stored, still behind live frames
        try:
            await self.scan(batch[0])
        finally:
            WORKER_CALLER.reset(token)
        return True

    async def _frame(self, session: str) -> tuple[str, np.ndarray | None]:
        if session not in self._frames:
            frame = await self.store.session_frame(session)
            self._frames[session] = (frame.world, await self.store.session_transform(session))
        world, transform = self._frames[session]
        return world, transform

    async def scan(self, kf: Keyframe) -> list[CatalogueObject]:
        """Detect, place and merge one keyframe; returns the objects it touched."""
        jpeg = self.store.path(kf).read_bytes()
        boxes: list[dict[str, Any]] = []
        for nouns in chunks(self.nouns, self.chunk):
            boxes += [b for b in await self.perception.detect_nouns(jpeg, nouns) if b["score"] >= self.min_score]
        boxes = _distinct(boxes)
        touched: list[CatalogueObject] = []
        if boxes:
            depth = await self.store.depth(kf)
            world, transform = await self._frame(kf.session)
            for b in boxes:
                xyz = None
                K, pose = kf.K, kf.pose_matrix
                if depth is not None and K is not None and pose is not None:
                    position = mask_position(box_mask((kf.height, kf.width), b["box"]), depth, K, pose)
                    if position is not None:
                        local = np.asarray(position.xyz, dtype=np.float64)  # in the session's own coordinates
                        await self._remember(kf, b, local)
                        if transform is not None:
                            local = transform[:3, :3] @ local + transform[:3, 3]
                        xyz = tuple(float(v) for v in local)
                seen = Seen(
                    b["label"],
                    float(b["score"]),
                    tuple(b["box"]),
                    kf.id,
                    kf.t_wall,
                    world,
                    xyz,
                )
                candidates = await self.store.objects(world=world, label=seen.label, limit=500)
                obj = merge(candidates, seen, self.merge_m)
                if obj.thumb_path is None and obj.keyframe_id == kf.id:
                    obj = await self._thumb(obj, kf, jpeg)
                await self.store.save_object(obj)
                touched.append(obj)
        await self.store.mark_catalogued(kf.id)
        self.scanned += 1
        CATALOGUE_KEYFRAMES.inc()
        return touched

    async def _remember(self, kf: Keyframe, box: dict[str, Any], xyz: np.ndarray) -> None:
        add = getattr(self.store, "add_sighting", None)
        if add is None:
            return
        try:
            label, score = box["label"], float(box["score"])
            await add(kf.session, kf.device, label, xyz.tolist(), score, kf.t_wall, kf.id, box["box"], self.source)
        except Exception as e:  # the catalogue itself still works without the history
            logger.warning("Keeping a sighting of %s failed: %r", box["label"], e)

    async def _thumb(self, obj: CatalogueObject, kf: Keyframe, jpeg: bytes) -> CatalogueObject:
        try:
            mask = await self.perception.segment(jpeg, list(obj.box))
        except Exception as e:  # a thumbnail without the mask is still useful
            logger.warning("Catalogue mask for %s failed: %r", obj.label, e)
            mask = None
        rel = f"objects/{obj.id}.jpg"
        path = self.store.keyframe_dir / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(thumbnail(jpeg, obj.box, mask))
        return replace(obj, thumb_path=rel)

    def status(self) -> dict[str, Any]:
        return {"scanned": self.scanned, "nouns": len(self.nouns), "last_error": self.last_error, "at": time.time()}


def _distinct(boxes: list[dict[str, Any]], iou_max: float = 0.7) -> list[dict[str, Any]]:
    """Best box per (label, place): the same label boxed twice over one spot keeps the higher score."""
    kept: list[dict[str, Any]] = []
    for b in sorted(boxes, key=lambda d: -d["score"]):
        if all(k["label"] != b["label"] or _iou(k["box"], b["box"]) < iou_max for k in kept):
            kept.append(b)
    return kept


def _iou(a: Sequence[float], b: Sequence[float]) -> float:
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0
