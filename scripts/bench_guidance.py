#!/usr/bin/env python3
"""Phase 4 budget: what one guidance check costs on the GPU, and which tracker to use.

    python scripts/bench_guidance.py              # re-acquire + geometry tracker + SAM 2 video, on fr1_desk

On fr1_desk frames where the laptop (eval/phase3/objects.yaml) is in view:
- a re-acquire check (Grounding DINO on the frame, SAM 2 on the nearest box, depth -> 3D point);
- a geometry-tracker step (the box moved with the projected point, SAM 2 only);
- SAM 2 *video* streaming (`Sam2VideoModel`) on the same frames: time per frame and extra VRAM.
The trackers are compared every `--stride` frames (15 = what 2 checks a second see at 30 fps).
Stop the Console first (same GPU).
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import sys
import time
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np

from basir.guidance.projection import view_of
from basir.guidance.reacquire import Reacquirer, Target, Tracker, decode_mask
from basir.guidance.replay import InProcessPerception, live_from_frame
from basir.ingest.datasets.prepare import dataset_dir
from basir.ingest.sources.tum import TUMDatasetSource
from basir.memory.models import SAM, PerceptionModel, decode_rgb
from basir.spatial.evaluate import frame_at, load_labels, point_xyz

LABELS = Path(__file__).resolve().parent.parent / "eval" / "phase3" / "objects.yaml"
SEQ, PHRASE = "fr1/desk", "laptop"


def iou(a: np.ndarray, b: np.ndarray) -> float:
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 0.0


def gb(torch: Any) -> float:
    return float(torch.cuda.memory_allocated() / 1e9)


async def main_async(args: argparse.Namespace) -> dict[str, Any]:
    cfg = load_labels(LABELS)
    frames = list(TUMDatasetSource(dataset_dir(SEQ), require_pose=False))
    obj = next(o for o in cfg["objects"] if o["phrase"] == PHRASE)
    point = next(p for p in obj["points"] if p.seq == SEQ)
    xyz = point_xyz(frame_at(frames, point.rgb), point.uv)
    assert xyz is not None
    target = Target(PHRASE, xyz, cfg["world"])
    live = [f for f in (live_from_frame(fr, "bench", cfg["world"]) for fr in frames) if f is not None]
    visible = [f for f in live if view_of(xyz, f.pose, f.K, f.width, f.height, f.depth).visible]
    print(f"{len(visible)} of {len(live)} frames see the {PHRASE}")
    results: dict[str, Any] = {"visible_frames": len(visible)}

    model = PerceptionModel("cuda", idle_unload_s=0)
    torch = model.torch
    model.warm()
    perception = InProcessPerception(model)
    reacquirer, tracker = Reacquirer(perception), Tracker(perception)

    checks = visible[:: max(1, len(visible) // args.checks)][: args.checks]
    times, kinds = [], []
    for f in checks:
        torch.cuda.synchronize()
        start = time.perf_counter()
        check = await reacquirer.check(f, target)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - start)
        kinds.append(check.kind)
    results["reacquire_ms_p50"] = float(np.median(times) * 1000)
    results["reacquire_ms_p95"] = float(np.percentile(times, 95) * 1000)
    results["reacquire_found"] = f"{kinds.count('found')}/{len(kinds)}"
    print(f"re-acquire: {results['reacquire_ms_p50']:.0f} ms p50, found {results['reacquire_found']}")

    # A run of consecutive visible frames, every `stride`, starting where re-acquire finds it.
    start_i = next(i for i, f in enumerate(live) if f in visible)
    first = None
    for i in range(start_i, len(live)):
        check = await reacquirer.check(live[i], target)
        if check.kind == "found":
            first = (i, check)
            break
    assert first is not None, "re-acquire never found the laptop"
    i0, found = first
    run = live[i0 + args.stride : i0 + args.stride * (args.steps + 1) : args.stride]
    tracker.start(found)
    geo_times, geo_masks = [], []
    for f in run:
        torch.cuda.synchronize()
        t = time.perf_counter()
        step = await tracker.step(f, target)
        torch.cuda.synchronize()
        geo_times.append(time.perf_counter() - t)
        geo_masks.append(step.mask)
    results["geometry_ms_p50"] = float(np.median(geo_times) * 1000)
    results["geometry_tracked"] = f"{sum(m is not None for m in geo_masks)}/{len(run)}"
    print(f"geometry tracker: {results['geometry_ms_p50']:.0f} ms p50, tracked {results['geometry_tracked']}")

    # SAM 2 video, streaming: the same first box, then the same frames (if it fits next to the stack at all).
    vid_masks: list[np.ndarray | None] = [None] * len(run)
    try:
        from transformers import Sam2VideoModel, Sam2VideoProcessor

        before = gb(torch)
        torch.cuda.reset_peak_memory_stats()
        name, revision = SAM
        processor = Sam2VideoProcessor.from_pretrained(name, revision=revision)
        video = Sam2VideoModel.from_pretrained(name, revision=revision).to("cuda").eval()  # type: ignore[arg-type]
        results["sam2_video_load_gb"] = gb(torch) - before
        session = processor.init_video_session(inference_device="cuda", dtype=torch.float32)
        vid_times: list[float] = []
        vid_masks = []
        with torch.inference_mode():
            for n, f in enumerate([live[i0], *run]):
                image = decode_rgb(f.jpeg)
                torch.cuda.synchronize()
                t = time.perf_counter()
                inputs = processor(images=image, device="cuda", return_tensors="pt")
                if n == 0:
                    processor.add_inputs_to_inference_session(
                        inference_session=session,
                        frame_idx=0,
                        obj_ids=1,
                        input_boxes=[[found.box or []]],
                        original_size=inputs.original_sizes[0],
                    )
                out = video(inference_session=session, frame=inputs.pixel_values[0])
                masks = processor.post_process_masks([out.pred_masks], original_sizes=inputs.original_sizes)[0]
                torch.cuda.synchronize()
                if n > 0:
                    vid_times.append(time.perf_counter() - t)
                    mask = np.asarray(masks.cpu()).reshape(-1, f.height, f.width)[0] > 0
                    vid_masks.append(mask if mask.any() else None)
        results["sam2_video_ms_p50"] = float(np.median(vid_times) * 1000)
        results["sam2_video_extra_peak_gb"] = float(torch.cuda.max_memory_allocated() / 1e9) - before
        results["sam2_video_tracked"] = f"{sum(m is not None for m in vid_masks)}/{len(run)}"
        agree = [iou(a, b) for a, b in zip(geo_masks, vid_masks, strict=True) if a is not None and b is not None]
        results["trackers_mask_iou_median"] = float(np.median(agree)) if agree else None
        print(
            f"SAM 2 video: {results['sam2_video_ms_p50']:.0f} ms p50, "
            f"+{results['sam2_video_extra_peak_gb']:.2f} GB peak, "
            f"tracked {results['sam2_video_tracked']}"
        )
    except torch.OutOfMemoryError as e:
        results["sam2_video"] = f"out of GPU memory next to the running stack ({str(e)[:80]})"
        print(f"SAM 2 video: {results['sam2_video']}")
        vid_masks = [None] * len(run)
        torch.cuda.empty_cache()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for n, (f, a, b) in enumerate(zip(run, geo_masks, vid_masks, strict=True)):
        if n % 3:
            continue
        bgr = cv2.cvtColor(decode_rgb(f.jpeg), cv2.COLOR_RGB2BGR)
        for mask, colour in ((a, (0, 200, 0)), (b, (200, 0, 200))):
            if mask is not None:
                contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(bgr, contours, -1, colour, 2)
        cv2.imwrite(str(out / f"track_{n:02d}.jpg"), bgr)
    results["peak_gb_total"] = float(torch.cuda.max_memory_allocated() / 1e9)
    _ = decode_mask
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checks", type=int, default=20)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--stride", type=int, default=15)
    parser.add_argument("--out", default="reports/bench_guidance")
    args = parser.parse_args(argv)
    results = asyncio.run(main_async(args))
    print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in results.items()}, indent=2))
    Path(args.out, "results.json").write_text(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
