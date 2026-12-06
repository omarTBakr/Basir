#!/usr/bin/env python3
"""Feed a recorded sequence into Basir's keyframe memory, exactly like a live stream would.

Every frame goes through the same gate (rate, move/turn, blur), the GPU worker's SigLIP 2
embedding and the novelty check, and the kept keyframes land in the `basir` database and
KEYFRAME_DIR. Frames are spread over the last minutes (as if just streamed) unless --ago says
otherwise, so "seen N minutes ago" stays meaningful. Then ask the Console or the phone.

    python scripts/remember.py fr1/room                        # a TUM preset
    python scripts/remember.py datasets/phone_realme-14_...    # a phone recording (colour only works)
    python scripts/remember.py fr1/room --ask "computer monitor" --ask "chair"   # and query it

Stop the Console first if it is running: both load the models on the same GPU.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2

from basir.api.worker import ProcessBackend
from basir.ingest.datasets.prepare import dataset_dir
from basir.ingest.sources.tum import TUMDatasetSource
from basir.memory.locator import MemoryLocator
from basir.memory.service import KeyframeMemory, WorkerPerception
from basir.memory.store import MemoryStore, memory_dsn
from utilities.config import get_settings

logger = logging.getLogger("remember")


async def remember(root: Path, device: str, ago_s: float, questions: list[str], stride: int) -> int:
    settings = get_settings()
    source = TUMDatasetSource(root, stride=stride, require_pose=False)
    frames = list(source)
    if not frames:
        logger.error("No frames in %s", root)
        return 1
    backend = ProcessBackend(settings.device, max(600.0, settings.worker_startup_timeout_s), perception=True)
    await asyncio.to_thread(backend.start)
    store = MemoryStore(memory_dsn(settings), settings.keyframe_path)
    await store.open()
    perception = WorkerPerception(backend)
    memory = KeyframeMemory(
        store,
        perception,
        interval_s=settings.keyframe_interval_s,
        blur_min=settings.keyframe_blur_min,
        novelty_max=settings.keyframe_novelty_max,
    )
    memory.start()
    try:
        session = f"phone_{device}_{time.strftime('%Y%m%d-%H%M%S')}"
        t0, t_end = frames[0].timestamp, frames[-1].timestamp
        wall_end = time.time() - ago_s
        offered = 0
        for frame in frames:
            ok, jpeg = cv2.imencode(".jpg", cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
            if not ok:
                continue
            wall = wall_end - (t_end - frame.timestamp)
            pose = frame.pose.matrix.reshape(-1).tolist() if frame.pose is not None else None
            while memory.queue.full():
                await asyncio.sleep(0.02)
            offered += memory.offer(device, session, jpeg.tobytes(), wall, frame.timestamp, pose)
        while not memory.queue.empty():
            await asyncio.sleep(0.1)
        await asyncio.sleep(1.0)  # the last batch
        status = memory.status()["phones"].get(device, {})
        print(
            f"{root.name}: {len(frames)} frames over {t_end - t0:.0f} s → {offered} candidates → "
            f"{status.get('stored', 0)} keyframes stored ({status.get('blurred', 0)} blurred) in session {session}"
        )
        locator = MemoryLocator(store, perception, settings.locate_top_k, settings.locate_det_min)
        for q in questions:
            start = time.perf_counter()
            result = await locator.find(q, phrase_en=q)
            took = time.perf_counter() - start
            t = locator.last_timings
            where = (
                f"{result.sightings[0].seen}, score {result.sightings[0].det_score}"
                if result.sightings
                else result.message
            )
            steps = f"retrieve {t.retrieve_s:.2f} s, detect {t.detect_s:.2f} s, {t.cached} cached"
            print(f"  {q!r}: {result.status} ({where}) in {took:.2f} s [{steps}]")
    finally:
        await memory.stop()
        await store.close()
        await asyncio.to_thread(backend.stop)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", help="Preset key (e.g. fr1/room) or dataset folder.")
    parser.add_argument("--device", default="replay", help="Device name stored with the keyframes.")
    parser.add_argument("--ago", type=float, default=0.0, help="The last frame was seen this many seconds ago.")
    parser.add_argument("--stride", type=int, default=1, help="Use every Nth frame.")
    parser.add_argument("--ask", action="append", default=[], help="Then look for this object (English); repeatable.")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
    try:
        root = dataset_dir(args.dataset)
    except (FileNotFoundError, ValueError) as e:
        logger.error("%s", e)
        return 1
    return asyncio.run(remember(root, args.device, args.ago, args.ask, args.stride))


if __name__ == "__main__":
    raise SystemExit(main())
