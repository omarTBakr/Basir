"""Feed a recorded sequence into the keyframe memory exactly like a live stream would.

Used by `scripts/remember.py` and `scripts/eval_spatial.py`. Every frame goes through the same gate,
embedding and novelty check as the phone ingest. TUM sequences carry depth, intrinsics and their
ground-truth pose in the "tum-freiburgN" world (up = +z), so their keyframes get 3D positions.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
import time

import cv2

from basir.core.geometry import TUM_UP
from basir.core.types import Frame
from basir.ingest.sources.tum import TUMDatasetSource, tum_world
from basir.memory.service import KeyframeMemory, WorkerPerception
from basir.memory.store import MemoryStore, memory_dsn
from basir.spatial.directions import CurrentPose
from utilities.config import Settings

WIRE_DEPTH_SCALE = 0.001  # metres per unit, as the phone sends it


@dataclass
class Fed:
    session: str
    frames: list[Frame]
    offered: int
    stored: int
    blurred: int
    world: str
    last_pose: CurrentPose | None  # where the "user" stood at the end, for directions
    wall_offset: float = 0.0  # a keyframe's t_wall minus its frame's timestamp (evaluations map back with it)


class FixedPose:
    """The locator's `PoseSource` for a replay: "where the user is" is one fixed pose."""

    def __init__(self, pose: CurrentPose | None) -> None:
        self.pose = pose

    def current_pose(self, device: str | None = None) -> CurrentPose | None:
        return self.pose


def wire_depth(frame: Frame) -> tuple[bytes, dict[str, float]] | tuple[None, None]:
    """TUM depth (float metres) as the phone sends it: uint16 millimetres + its size and scale."""
    if frame.depth is None:
        return None, None
    mm = (frame.depth / WIRE_DEPTH_SCALE).round().clip(0, 65535).astype("<u2")
    return mm.tobytes(), {"width": mm.shape[1], "height": mm.shape[0], "scale": WIRE_DEPTH_SCALE}


def frame_pose(root: Path, frame: Frame, device: str = "replay", session: str = "query") -> CurrentPose:
    if frame.pose is None:
        raise ValueError(f"frame {frame.id} of {root.name} has no pose")
    return CurrentPose(device, session, frame.pose.matrix, time.time(), TUM_UP, tum_world(root))


async def feed(memory: KeyframeMemory, root: Path, device: str, ago_s: float = 0.0, stride: int = 1) -> Fed:
    """Offer every frame of `root`, spread so its last frame was seen `ago_s` ago; wait until stored."""
    frames = list(TUMDatasetSource(root, stride=stride, require_pose=False))
    if not frames:
        raise ValueError(f"No frames in {root}")
    session = f"phone_{device}_{time.strftime('%Y%m%d-%H%M%S')}"
    world = tum_world(root)
    t_end = frames[-1].timestamp
    wall_end = time.time() - ago_s
    before = memory.phones.get(device)
    stored0 = before.stored if before else 0
    blurred0 = before.gate.blurred if before else 0
    offered = 0
    for frame in frames:
        ok, jpeg = cv2.imencode(".jpg", cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ok:
            continue
        posed = frame.pose is not None
        k = frame.intrinsics
        depth, depth_meta = wire_depth(frame) if posed else (None, None)
        while memory.queue.full():
            await asyncio.sleep(0.02)
        offered += memory.offer(
            device,
            session,
            jpeg.tobytes(),
            wall_end - (t_end - frame.timestamp),
            frame.timestamp,
            frame.pose.matrix.reshape(-1).tolist() if frame.pose is not None else None,
            {"fx": k.fx, "fy": k.fy, "cx": k.cx, "cy": k.cy, "width": k.width, "height": k.height},
            depth,
            depth_meta,
            list(TUM_UP) if posed else None,
            world if posed else None,
        )
    while not memory.queue.empty():
        await asyncio.sleep(0.1)
    await asyncio.sleep(1.0)  # the last batch
    phone = memory.phones[device]
    last = frames[-1]
    return Fed(
        session,
        frames,
        offered,
        phone.stored - stored0,
        phone.gate.blurred - blurred0,
        world,
        frame_pose(root, last, device, session) if last.pose is not None else None,
        wall_end - t_end,
    )


@asynccontextmanager
async def replay_memory(
    settings: Settings, dsn: str | None = None, keyframe_dir: Path | None = None
) -> AsyncIterator[KeyframeMemory]:
    """A running keyframe memory with its own GPU worker (stop the Console first: same GPU)."""
    from basir.api.worker import ProcessBackend
    from basir.memory.service import perception_options

    backend = ProcessBackend(
        settings.device,
        max(600.0, settings.worker_startup_timeout_s),
        perception=True,
        perception_options=perception_options(settings),
    )
    await asyncio.to_thread(backend.start)
    store = MemoryStore(dsn or memory_dsn(settings), keyframe_dir or settings.keyframe_path)
    memory: KeyframeMemory | None = None
    try:
        await store.open()
        memory = KeyframeMemory(
            store,
            WorkerPerception(backend),
            interval_s=settings.keyframe_interval_s,
            blur_min=settings.keyframe_blur_min,
            novelty_max=settings.keyframe_novelty_max,
        )
        memory.start()
        yield memory
    finally:
        if memory is not None:
            await memory.stop()
        await store.close()
        await asyncio.to_thread(backend.stop)
