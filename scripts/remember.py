#!/usr/bin/env python3
"""Feed a recorded sequence into Basir's keyframe memory, exactly like a live stream would.

Every frame goes through the same gate (rate, move/turn, blur), the GPU worker's SigLIP 2
embedding and the novelty check, and the kept keyframes land in the `basir` database and
KEYFRAME_DIR. Frames are spread over the last minutes (as if just streamed) unless --ago says
otherwise, so "seen N minutes ago" stays meaningful. Then ask the Console or the phone.

    python scripts/remember.py fr1/room                        # a TUM preset
    python scripts/remember.py datasets/phone_realme-14_...    # a phone recording (colour only works)
    python scripts/remember.py fr1/room --ask "computer monitor" --ask "chair"   # and query it
    python scripts/remember.py fr1/room --ask "teddy bear" --from fr1/desk:300   # with directions from a pose

TUM sequences are stored with their depth, intrinsics and ground-truth pose in the "tum-freiburgN"
world (up = +z), so answers carry a 3D position. Directions are given from the last frame's pose, or
from frame N of another sequence of the same room with --from.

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

from basir.ingest.datasets.prepare import dataset_dir
from basir.ingest.sources.tum import TUMDatasetSource
from basir.memory.locator import MemoryLocator
from basir.memory.replay import FixedPose, feed, frame_pose, replay_memory
from basir.spatial.directions import CurrentPose
from utilities.config import get_settings

logger = logging.getLogger("remember")


def pose_of(spec: str) -> CurrentPose:
    """`fr1/desk:300` → the ground-truth pose of that sequence's frame 300."""
    name, _, index = spec.rpartition(":")
    root = dataset_dir(name)
    frames = list(TUMDatasetSource(root, max_frames=int(index) + 1))
    return frame_pose(root, frames[-1])


async def remember(
    root: Path, device: str, ago_s: float, questions: list[str], stride: int, ask_from: str | None = None
) -> int:
    settings = get_settings()
    async with replay_memory(settings) as memory:
        fed = await feed(memory, root, device, ago_s, stride)
        span = fed.frames[-1].timestamp - fed.frames[0].timestamp
        print(
            f"{root.name}: {len(fed.frames)} frames over {span:.0f} s → {fed.offered} candidates → "
            f"{fed.stored} keyframes stored ({fed.blurred} blurred) in session {fed.session}"
        )
        here = pose_of(ask_from) if ask_from else fed.last_pose
        locator = MemoryLocator(
            memory.store,
            memory.perception,
            settings.locate_top_k,
            settings.locate_det_min,
            poses=FixedPose(here),
            first_k=settings.locate_first_k,
            confident=settings.locate_confident,
        )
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
            steps = f"retrieve {t.retrieve_s:.2f} s, detect {t.detect_s:.2f} s, 3D {t.place_s:.2f} s, {t.cached} cached"
            print(f"  {q!r}: {result.status} ({where}) in {took:.2f} s [{steps}]")
            for s in result.sightings:
                if s.position is not None:
                    print(f"      at {s.position} ({s.seen}): {s.directions or 'no directions (another world)'}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", help="Preset key (e.g. fr1/room) or dataset folder.")
    parser.add_argument("--device", default="replay", help="Device name stored with the keyframes.")
    parser.add_argument("--ago", type=float, default=0.0, help="The last frame was seen this many seconds ago.")
    parser.add_argument("--stride", type=int, default=1, help="Use every Nth frame.")
    parser.add_argument("--ask", action="append", default=[], help="Then look for this object (English); repeatable.")
    parser.add_argument("--from", dest="ask_from", help="Ask from this pose: <dataset>:<frame index>.")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
    try:
        root = dataset_dir(args.dataset)
    except (FileNotFoundError, ValueError) as e:
        logger.error("%s", e)
        return 1
    return asyncio.run(remember(root, args.device, args.ago, args.ask, args.stride, args.ask_from))


if __name__ == "__main__":
    raise SystemExit(main())
