"""The keyframe memory as a running service: streamed frames in, keyframes stored, questions answered.

    ingest (every frame) → offer(): CandidateGate per phone (rate, move/turn, blur), never blocks
      → bounded queue → embedder task: SigLIP 2 image embeddings in the GPU worker, batched
      → Novelty per phone (cosine to its last stored keyframe) → MemoryStore.insert (row + JPEG)

`WorkerPerception` gives the locator the worker's text embedding, detection and segmentation.
If the database cannot be reached at start, the memory stays off and `find_object` says why.
"""

from __future__ import annotations

import asyncio
from collections import OrderedDict
import dataclasses
from dataclasses import dataclass, field
import hashlib
import logging
from typing import Any

import cv2
import numpy as np
from prometheus_client import Counter, Gauge

from basir.memory.gate import CandidateGate, Novelty
from basir.memory.models import DETECTOR_NAME
from basir.memory.store import MemoryStore, NewKeyframe

logger = logging.getLogger("basir.memory")

QUEUE_SIZE = 32
MASK_CACHE = 64
EMBED_BATCH = 8

CANDIDATES = Counter(
    "basir_keyframes_candidates_total", "Frames offered to the memory that passed the gate", ["device"]
)
STORED = Counter("basir_keyframes_stored_total", "Keyframe candidates, by outcome", ["outcome"])
KEYFRAMES = Gauge("basir_keyframes", "Keyframes in the memory")


class WorkerPerception:
    """The locator's `Perception`, answered by the GPU worker process."""

    detector_name = DETECTOR_NAME

    def __init__(self, backend: Any) -> None:
        self.backend = backend
        self._masks: OrderedDict[tuple[bytes, tuple[float, ...]], bytes] = OrderedDict()

    async def embed_images(self, jpegs: list[bytes]) -> np.ndarray:
        return np.asarray(await self.backend.request("embed_images", jpegs), dtype=np.float32)

    async def embed_text(self, texts: list[str]) -> np.ndarray:
        return np.asarray(await self.backend.request("embed_text", texts), dtype=np.float32)

    async def detect_nouns(self, jpeg: bytes, nouns: list[str]) -> list[dict[str, Any]]:
        return list(await self.backend.request("detect_nouns", (jpeg, nouns)))

    async def look(self, jpeg: bytes, nouns: list[str]) -> list[dict[str, Any]]:
        """Everything OWLv2 boxes in one frame, with objectness and its best noun (docs/42)."""
        return list(await self.backend.request("look", (jpeg, nouns)))

    async def faces(self, jpeg: bytes) -> list[Any]:
        """Faces in one frame (docs/41), best first: `basir.people.faces.Face`."""
        from basir.people.faces import Face

        return [Face.from_wire(f) for f in await self.backend.request("faces", jpeg)]

    async def estimate_depth(self, jpeg: bytes, width: int) -> tuple[bytes, dict[str, float]]:
        raw, header = await self.backend.request("estimate_depth", (jpeg, width))
        return bytes(raw), dict(header)

    async def detect(self, jpegs: list[bytes], phrase: str) -> list[list[dict[str, Any]]]:
        return list(await self.backend.request("detect", (jpegs, phrase)))

    async def segment(self, jpeg: bytes, box: list[float], points: list[list[float]] | None = None) -> bytes:
        """SAM 2 mask PNG; the last `MASK_CACHE` are kept, so the locator's 3D step and the picture share one.

        `points`: optional positive clicks [[x, y], ...] inside the box (evaluation ground truth)."""
        if points:
            return bytes(await self.backend.request("segment", (jpeg, box, points)))
        key = (hashlib.blake2b(jpeg, digest_size=16).digest(), tuple(round(v, 1) for v in box))
        if (png := self._masks.get(key)) is not None:
            self._masks.move_to_end(key)
            return png
        png = bytes(await self.backend.request("segment", (jpeg, box)))
        self._masks[key] = png
        while len(self._masks) > MASK_CACHE:
            self._masks.popitem(last=False)
        return png


@dataclass
class Candidate:
    device: str
    session: str
    wall: float
    t_sensor: float | None
    jpeg: bytes
    pose: list[float] | None
    intrinsics: dict[str, float] | None
    depth: bytes | None
    depth_meta: dict[str, float] | None
    up: list[float] | None = None
    world: str | None = None


@dataclass
class _Phone:
    gate: CandidateGate
    novelty: Novelty
    stored: int = 0


@dataclass
class KeyframeMemory:
    store: MemoryStore
    perception: WorkerPerception
    interval_s: float = 1.0
    max_per_s: float = 2.0
    blur_min: float = 60.0
    novelty_max: float = 0.92
    blur_faces: bool = False  # docs/41: faces blurred in the stored keyframe pictures
    phones: dict[str, _Phone] = field(default_factory=dict)
    queue: asyncio.Queue[Candidate] = field(default_factory=lambda: asyncio.Queue(QUEUE_SIZE))
    dropped: int = 0
    errors: int = 0
    blur_errors: int = 0
    _task: asyncio.Task[None] | None = None

    def start(self) -> None:
        self._task = asyncio.create_task(self._run(), name="keyframe-memory")

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
            self._task = None

    def offer(
        self,
        device: str,
        session: str,
        jpeg: bytes,
        wall: float,
        t_sensor: float | None = None,
        pose: list[float] | None = None,
        intrinsics: dict[str, float] | None = None,
        depth: bytes | None = None,
        depth_meta: dict[str, float] | None = None,
        up: list[float] | None = None,
        world: str | None = None,
    ) -> bool:
        """Called for every received frame; True when it was queued as a keyframe candidate."""
        phone = self.phones.get(device)
        if phone is None:
            phone = self.phones[device] = _Phone(
                CandidateGate(self.interval_s, self.max_per_s, self.blur_min), Novelty(self.novelty_max)
            )
        matrix = np.asarray(pose, dtype=np.float64).reshape(4, 4) if pose else None
        if not phone.gate.offer(jpeg, wall, matrix):
            return False
        try:
            self.queue.put_nowait(
                Candidate(device, session, wall, t_sensor, jpeg, pose, intrinsics, depth, depth_meta, up, world)
            )
        except asyncio.QueueFull:
            self.dropped += 1
            STORED.labels("dropped").inc()
            return False
        CANDIDATES.labels(device).inc()
        return True

    async def _run(self) -> None:
        while True:
            batch = [await self.queue.get()]
            while len(batch) < EMBED_BATCH and not self.queue.empty():
                batch.append(self.queue.get_nowait())
            if self.blur_faces:
                batch = [await self._blurred(c) for c in batch]
            try:
                embeddings = await self.perception.embed_images([c.jpeg for c in batch])
            except Exception as e:
                self.errors += 1
                STORED.labels("error").inc()
                if self.errors in (1, 10, 100):
                    logger.warning(
                        "Embedding %d keyframe candidates failed (%d so far): %s", len(batch), self.errors, e
                    )
                continue
            for candidate, embedding in zip(batch, embeddings, strict=True):
                await self._keep(candidate, embedding)

    async def _blurred(self, c: Candidate) -> Candidate:
        """The candidate with its faces blurred; unchanged when the face model fails (logged once in ten)."""
        from basir.people.faces import blur_faces

        try:
            faces = await self.perception.faces(c.jpeg)
        except Exception as e:
            self.blur_errors += 1
            if self.blur_errors in (1, 10, 100):
                logger.warning("Blurring faces failed (%d so far): %s", self.blur_errors, e)
            return c
        if not faces:
            return c
        jpeg = await asyncio.to_thread(blur_faces, c.jpeg, [f.box for f in faces])
        return dataclasses.replace(c, jpeg=jpeg)

    async def _keep(self, c: Candidate, embedding: np.ndarray) -> None:
        phone = self.phones[c.device]
        if not phone.novelty.keep(embedding):
            STORED.labels("similar").inc()
            return
        width, height = _size(c)
        try:
            await self.store.insert(
                NewKeyframe(
                    device=c.device,
                    session=c.session,
                    t_wall=c.wall,
                    t_sensor=c.t_sensor,
                    jpeg=c.jpeg,
                    width=width,
                    height=height,
                    embedding=embedding,
                    pose=c.pose,
                    intrinsics=c.intrinsics,
                    depth_png=_depth_png(c, (width, height)),
                    up=c.up,
                    world=c.world,
                )
            )
        except Exception as e:
            self.errors += 1
            STORED.labels("error").inc()
            logger.warning("Storing a keyframe from %s failed: %s", c.device, e)
            return
        phone.stored += 1
        STORED.labels("stored").inc()
        KEYFRAMES.inc()

    def status(self) -> dict[str, Any]:
        return {
            "phones": {d: {"stored": p.stored, "blurred": p.gate.blurred} for d, p in self.phones.items()},
            "queued": self.queue.qsize(),
            "dropped": self.dropped,
            "errors": self.errors,
        }


def _size(c: Candidate) -> tuple[int, int]:
    if c.intrinsics and c.intrinsics.get("width") and c.intrinsics.get("height"):
        return int(c.intrinsics["width"]), int(c.intrinsics["height"])
    image = cv2.imdecode(np.frombuffer(c.jpeg, np.uint8), cv2.IMREAD_REDUCED_GRAYSCALE_2)
    if image is None:
        return 0, 0
    return image.shape[1] * 2, image.shape[0] * 2


def _depth_png(c: Candidate, size: tuple[int, int]) -> bytes | None:
    if c.depth is None or c.depth_meta is None or not all(size):
        return None
    from basir.ingest.recorder import depth_png

    ok, png = cv2.imencode(".png", depth_png(c.depth, c.depth_meta, size))
    return png.tobytes() if ok else None


def faces_on(settings: Any) -> bool:
    """People are on and the face model's files are in FACE_MODEL_DIR (docs/41)."""
    from basir.people.faces import model_ready

    return bool(getattr(settings, "people", False)) and model_ready(settings.face_model_dir)


def perception_options(settings: Any) -> dict[str, Any]:
    """The GPU worker's options for the perception models, from Settings."""
    return {
        "idle_unload_s": settings.memory_idle_unload_s,
        "warm": settings.memory_warm,
        "compile_detector": settings.detector_compile,
        "face_dir": str(settings.face_model_dir) if faces_on(settings) else None,
    }


async def open_memory(settings: Any, backend: Any) -> tuple[KeyframeMemory | None, str]:
    """Open the store and start the service; (None, why) if it cannot run."""
    from basir.memory.store import memory_dsn

    if not getattr(backend, "perception", False):
        return None, "the GPU worker runs without the perception models (PERCEPTION_MODEL=stub)"
    store = MemoryStore(memory_dsn(settings), settings.keyframe_path)
    try:
        await store.open()
        count = await store.count()
    except Exception as e:
        logger.warning("Keyframe memory is off: cannot open its database (%s)", e)
        return None, f"its database cannot be reached ({type(e).__name__})"
    KEYFRAMES.set(count)
    memory = KeyframeMemory(
        store,
        WorkerPerception(backend),
        interval_s=settings.keyframe_interval_s,
        blur_min=settings.keyframe_blur_min,
        novelty_max=settings.keyframe_novelty_max,
        blur_faces=faces_on(settings) and settings.blur_faces,
    )
    memory.start()
    logger.info(
        "Keyframe memory on: %d keyframes in %s, files in %s", count, store.dsn.rsplit("@", 1)[-1], store.keyframe_dir
    )
    return memory, ""
