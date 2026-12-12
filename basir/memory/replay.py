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
import numpy as np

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


@dataclass
class ColourOnlyFed:
    """A sequence fed as a colour-only phone would be: estimated depth and pose (docs/32)."""

    fed: Fed
    tracked: float  # share of frames the tracker kept in its first segment
    ate_m: float  # camera positions vs the ground truth, after the anchor / relocalisation (no scale fit)
    joined_after_s: float | None  # relocalised: seconds of the sequence until two keyframes agreed
    join_error_m: float | None  # relocalised: median position error of the joined trajectory vs the truth
    join_error_deg: float | None
    depth_scale: float = 1.0  # the calibration applied to every estimated depth


async def feed_colour_only(
    memory: KeyframeMemory,
    root: Path,
    device: str,
    *,
    stride: int = 4,
    hfov_deg: float = 65.0,
    depth_width: int = 256,
    relocaliser: object | None = None,
    depth_scale: float | None = 1.0,
) -> ColourOnlyFed:
    """Feed `root` with its depth and pose hidden: the laptop's estimates replace them.

    Without `relocaliser` the sequence is anchored to the TUM world by its first frame's true pose (one rigid
    transform, as a home origin would be: the evaluation needs ground-truth coordinates). With one (a
    `basir.memory.relocaliser.Relocaliser` for the TUM world), the sequence must find its own way in: its frames are
    tracked first, offered to the relocaliser in sequence time until it joins, then all are stored in home
    coordinates under `<session>.h`."""
    import numpy as np

    from basir.api.estimate import guess_intrinsics
    from basir.estimate.depth import encode_depth
    from basir.estimate.tracker import UP_IN_FIRST_CAMERA, FeatureTracker, rotation_deg

    frames = [f for f in TUMDatasetSource(root, stride=stride, require_pose=False) if f.pose is not None]
    if not frames:
        raise ValueError(f"No posed frames in {root}")
    h, w = frames[0].rgb.shape[:2]
    k = guess_intrinsics(w, h, hfov_deg)
    kd = {"fx": k.fx, "fy": k.fy, "cx": k.cx, "cy": k.cy, "width": k.width, "height": k.height}
    tracker = FeatureTracker(k)
    session = f"colour_{device}_{time.strftime('%Y%m%d-%H%M%S')}"
    world = tum_world(root)
    kept: list[tuple[Frame, bytes, bytes, dict[str, float], np.ndarray]] = []
    truth: list[np.ndarray] = []  # each kept frame's true pose, for the scoring only
    for frame in frames:
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ok:
            continue
        jpeg = buf.tobytes()
        raw, meta = await memory.perception.estimate_depth(jpeg, depth_width)
        depth_m = np.frombuffer(raw, "<u2").reshape(int(meta["height"]), int(meta["width"])) * meta["scale"]
        if depth_scale is None:  # calibrate as the phone's Settings would: the sensor's centre depth is "the wall"
            depth_scale = calibration_scale(frame, depth_m)
        if depth_scale != 1.0:
            depth_m = depth_m * depth_scale
            raw, meta = encode_depth(depth_m.astype(np.float32))
        track = tracker.track(frame.rgb, depth_m.astype(np.float32), frame.timestamp)
        if track.pose is None or track.segment != 0 or frame.pose is None:
            continue
        kept.append((frame, jpeg, raw, meta, track.pose))
        truth.append(frame.pose.matrix)
    if len(kept) < 3:
        raise ValueError(f"the tracker kept only {len(kept)} frames of {root.name}")

    joined_after_s = join_error_m = join_error_deg = None
    if relocaliser is None:
        anchor = truth[0] @ np.linalg.inv(kept[0][4])
        store_session = session
    else:
        anchor = None
        t0 = kept[0][0].timestamp
        for frame, jpeg, _raw, _meta, pose in kept:
            joined = await relocaliser.offer(  # type: ignore[attr-defined]
                device, session, jpeg, k, pose, UP_IN_FIRST_CAMERA, now=frame.timestamp
            )
            if joined is not None:
                anchor, joined_after_s = joined.T_world_session, frame.timestamp - t0
                break
        if anchor is None:
            raise ValueError(f"{root.name} never relocalised into {world}")
        store_session = f"{session}.h"
        poses = [p for *_, p in kept]
        errs = [np.linalg.norm((anchor @ p)[:3, 3] - t[:3, 3]) for p, t in zip(poses, truth, strict=True)]
        rots = [rotation_deg(np.linalg.inv(t) @ anchor @ p) for p, t in zip(poses, truth, strict=True)]
        join_error_m, join_error_deg = float(np.median(errs)), float(np.median(rots))
    world_poses = [anchor @ p for *_, p in kept]
    sq = [np.sum((wp[:3, 3] - t[:3, 3]) ** 2) for wp, t in zip(world_poses, truth, strict=True)]
    ate = float(np.sqrt(np.mean(sq)))
    before = memory.phones.get(device)
    stored0 = before.stored if before else 0
    blurred0 = before.gate.blurred if before else 0
    t_end = kept[-1][0].timestamp
    wall_end = time.time()
    offered = 0
    for (frame, jpeg, raw, meta, _pose), wp in zip(kept, world_poses, strict=True):
        while memory.queue.full():
            await asyncio.sleep(0.02)
        offered += memory.offer(
            device,
            store_session,
            jpeg,
            wall_end - (t_end - frame.timestamp),
            frame.timestamp,
            wp.reshape(-1).tolist(),
            kd,
            raw,
            meta,
            list(TUM_UP),
            world,
        )
    while not memory.queue.empty():
        await asyncio.sleep(0.1)
    await asyncio.sleep(1.0)
    phone = memory.phones[device]
    last = kept[-1][0]
    fed = Fed(
        store_session,
        [f for f, *_ in kept],
        offered,
        phone.stored - stored0,
        phone.gate.blurred - blurred0,
        world,
        frame_pose(root, last, device, store_session),
        wall_end - t_end,
    )
    return ColourOnlyFed(
        fed, len(kept) / len(frames), ate, joined_after_s, join_error_m, join_error_deg, depth_scale or 1.0
    )


def calibration_scale(frame: Frame, estimated_m: np.ndarray) -> float:
    """The one-time calibration on a TUM frame: the sensor's centre depth stands in for the measured wall distance."""
    from basir.estimate.calibration import centre_median

    if frame.depth is None:
        return 1.0
    true, guess = centre_median(frame.depth.astype(np.float32)), centre_median(estimated_m.astype(np.float32))
    return true / guess if true and guess else 1.0
