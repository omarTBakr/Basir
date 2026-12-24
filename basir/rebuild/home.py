"""The home scan (docs/57): a rebuilt walk becomes the home room, kept across sessions.

After the map rebuild (basir.rebuild.walk) of a walk recorded as a scan, its frames are thinned to one every
`STEP_M` or `STEP_DEG` along the rebuilt path and stored as keyframes of a new memory session `scan_<device>_<time>`
in the home world (`HOME_WORLD`), each with its rebuilt pose, the rebuilt metric depth, the intrinsics and its
SigLIP 2 embedding: what relocalisation (basir.memory.relocaliser) matches a live phone's frames against.

Then the object catalogue's own scan (basir.memory.catalogue: OWLv2 over the catalogue nouns, each box placed in 3D
by the rebuilt depth) runs on every home keyframe, its sightings marked `source = 'scan'`. A thing seen in only one
home keyframe is dropped: one-frame detections are where false ones are. The previous scan's sessions (keyframes and
sightings) and the home world's catalogue objects are removed once the new scan is stored.

This runs in the rebuild's own process while the GPU worker is stopped, so it loads the perception models itself.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
import logging
import time
from typing import Any

import cv2
import numpy as np

from basir.core.types import Frame
from basir.memory.store_sessions import SCAN_PREFIX
from basir.rebuild.walk import Rebuilt
from basir.spatial.live_map import KeyframeGate

logger = logging.getLogger("basir.rebuild.home")

STEP_M, STEP_DEG = 0.3, 15.0  # one home keyframe per this much movement along the rebuilt path
SAME_OBJECT_M = 0.3  # sightings of one label this close are the same thing
MIN_VIEWS = 2  # a thing must be seen from this many home keyframes to be kept
SCAN_UP = (0.0, 1.0, 0.0)  # the rebuilt walk stands on +Y


@dataclass
class HomeReport:
    session: str
    keyframes: int
    sightings: int
    dropped_single_view: int
    objects: int
    replaced: list[str]
    detached: list[str]
    seconds: float


def home_frames(poses: Sequence[np.ndarray], step_m: float = STEP_M, step_deg: float = STEP_DEG) -> list[int]:
    """Indices of the frames kept as home keyframes: the first, then one per `step_m` moved or `step_deg` turned."""
    gate = KeyframeGate(step_m, step_deg)
    return [i for i, pose in enumerate(poses) if gate.accept(np.asarray(pose))]


def single_views(
    sightings: Sequence[tuple[int, str, tuple[float, float, float]]],
    same_m: float = SAME_OBJECT_M,
    min_views: int = MIN_VIEWS,
) -> list[int]:
    """Ids of sightings whose thing (same label, within `same_m` of each other, chained) was seen fewer than
    `min_views` times."""
    drop: list[int] = []
    by_label: dict[str, list[tuple[int, np.ndarray]]] = {}
    for sid, label, xyz in sightings:
        by_label.setdefault(label, []).append((sid, np.asarray(xyz, dtype=np.float64)))
    for items in by_label.values():
        group = list(range(len(items)))  # union-find over "close enough"

        def root(i: int, group: list[int] = group) -> int:
            while group[i] != i:
                group[i] = group[group[i]]
                i = group[i]
            return i

        for a in range(len(items)):
            for b in range(a + 1, len(items)):
                if float(np.linalg.norm(items[a][1] - items[b][1])) <= same_m:
                    group[root(a)] = root(b)
        sizes: dict[int, int] = {}
        for i in range(len(items)):
            sizes[root(i)] = sizes.get(root(i), 0) + 1
        drop += [items[i][0] for i in range(len(items)) if sizes[root(i)] < min_views]
    return drop


def keyframe_files(rgb: np.ndarray, depth: np.ndarray, k: np.ndarray) -> tuple[bytes, bytes, dict[str, float]]:
    """The frame as a JPEG, its depth resized to the frame's size as 16-bit millimetres (PNG), and the intrinsics
    scaled from the depth's size to the frame's."""
    h, w = rgb.shape[:2]
    ok, jpeg = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise ValueError("could not encode a home keyframe")
    sized = cv2.resize(np.asarray(depth, np.float32), (w, h), interpolation=cv2.INTER_NEAREST)
    mm = np.clip(np.nan_to_num(sized) * 1000.0, 0, 65535).astype(np.uint16)
    ok, png = cv2.imencode(".png", mm)
    if not ok:
        raise ValueError("could not encode a home depth map")
    sx, sy = w / depth.shape[1], h / depth.shape[0]
    intrinsics = {
        "fx": float(k[0, 0] * sx),
        "fy": float(k[1, 1] * sy),
        "cx": float(k[0, 2] * sx),
        "cy": float(k[1, 2] * sy),
        "width": float(w),
        "height": float(h),
    }
    return jpeg.tobytes(), png.tobytes(), intrinsics


class LocalPerception:
    """The perception model in this process (the worker is stopped), with the worker client's async methods."""

    def __init__(self, model: Any) -> None:
        self.model = model

    async def embed_images(self, jpegs: list[bytes]) -> np.ndarray:
        return np.asarray(await asyncio.to_thread(self.model.embed_images, jpegs), dtype=np.float32)

    async def detect_nouns(self, jpeg: bytes, nouns: list[str]) -> list[dict[str, Any]]:
        return list(await asyncio.to_thread(self.model.detect_nouns, jpeg, nouns))

    async def segment(self, jpeg: bytes, box: list[float]) -> bytes:
        return bytes(await asyncio.to_thread(self.model.segment, jpeg, box))


async def store_home(
    rebuilt: Rebuilt,
    frames: Sequence[Frame],
    store: Any,
    perception: Any,
    nouns: list[str],
    device: str,
    world: str,
    started: float | None = None,
    progress: Callable[[str, int, int], None] | None = None,
    **catalogue_options: Any,
) -> HomeReport:
    """The rebuilt walk as the new home room: keyframes, then the objects in them, then the old scan removed."""
    from basir.memory.catalogue import Catalogue
    from basir.memory.store import NewKeyframe

    t0 = time.monotonic()
    started = started or time.time()
    session = f"{SCAN_PREFIX}{device}_{time.strftime('%Y%m%d-%H%M%S', time.localtime(started))}"
    old = [s for s in await store.world_sessions(world, SCAN_PREFIX) if s != session]
    step = progress or (lambda stage, done, total: None)
    kept = home_frames(rebuilt.poses)
    inserted = []
    for n, i in enumerate(kept):
        step("keyframes", n, len(kept))
        jpeg, depth_png, intrinsics = await asyncio.to_thread(
            keyframe_files, frames[i].rgb, np.asarray(rebuilt.depths[i], np.float32), rebuilt.intrinsics[i]
        )
        embedding = (await perception.embed_images([jpeg]))[0]
        kf = await store.insert(
            NewKeyframe(
                device=device,
                session=session,
                t_wall=started + n * 1e-3,  # distinct file names; the order of the walk
                t_sensor=float(rebuilt.timestamps[i]),
                jpeg=jpeg,
                width=int(frames[i].rgb.shape[1]),
                height=int(frames[i].rgb.shape[0]),
                embedding=embedding,
                pose=[float(v) for v in np.asarray(rebuilt.poses[i]).flatten()],
                intrinsics=intrinsics,
                depth_png=depth_png,
                up=list(SCAN_UP),
                world=world,
            )
        )
        inserted.append(kf)
    logger.info("Home scan %s: %d of %d frames stored as keyframes", session, len(inserted), len(rebuilt.poses))
    detached = await store.detach_world(world, SCAN_PREFIX)  # their transforms were to the old room's origin
    await store.clear_world_objects(world)  # the catalogue of the old room: this scan's objects replace it
    catalogue = Catalogue(store, perception, nouns, source="scan", **catalogue_options)  # chunk, min_score, merge_m
    objects: set[str] = set()
    for n, kf in enumerate(inserted):
        step("objects", n, len(inserted))
        objects |= {o.id for o in await catalogue.scan(kf)}
    step("objects", len(inserted), len(inserted))
    sightings = await store.session_sightings(session)
    drop = single_views(sightings)
    await store.delete_sightings(drop)
    # the catalogue's own objects: one seen from a single home keyframe is dropped too (taught ones never are)
    found = [o for o in await store.objects(world=world, limit=100_000) if o.id in objects]
    once = [o.id for o in found if o.sightings < MIN_VIEWS and o.taught_session is None]
    await store.delete_objects(once)
    objects -= set(once)
    for previous in old:
        await store.delete_session(previous)
    report = HomeReport(
        session=session,
        keyframes=len(inserted),
        sightings=len(sightings) - len(drop),
        dropped_single_view=len(drop),
        objects=len(objects),
        replaced=old,
        detached=detached,
        seconds=round(time.monotonic() - t0, 1),
    )
    logger.info("Home scan stored: %s", asdict(report))
    return report
