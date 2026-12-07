#!/usr/bin/env python3
"""Time the question-time perception models on real keyframes: load, detect per frame, mask, peak VRAM.

    python scripts/bench_perception.py                 # eager baseline
    python scripts/bench_perception.py --compile       # also torch.compile modes, checked against eager

Stop the Console first (same GPU). Boxes from a compiled detector must match eager ones (IoU > 0.9,
score difference < 0.02) before a speed-up counts.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
import json
from pathlib import Path
import random
import sys
import time
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from basir.memory.models import PerceptionModel
from utilities.config import get_settings

PHRASES = ("chair", "water bottle", "keyboard")
IOU_MIN, SCORE_TOLERANCE = 0.9, 0.02


def iou(a: list[float], b: list[float]) -> float:
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def same_boxes(ref: list[list[dict[str, Any]]], got: list[list[dict[str, Any]]], min_score: float = 0.35) -> bool:
    for r, g in zip(ref, got, strict=True):
        r = [b for b in r if b["score"] >= min_score]
        g = [b for b in g if b["score"] >= min_score - SCORE_TOLERANCE]
        for box in r:
            if not any(
                iou(box["box"], o["box"]) > IOU_MIN and abs(box["score"] - o["score"]) < SCORE_TOLERANCE for o in g
            ):
                return False
    return True


def timed(fn: Callable[[], Any], torch: Any) -> tuple[Any, float]:
    torch.cuda.synchronize()
    start = time.perf_counter()
    out = fn()
    torch.cuda.synchronize()
    return out, time.perf_counter() - start


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--frames", type=int, default=20)
    parser.add_argument("--compile", action="store_true", help="Also try torch.compile on the detector.")
    args = parser.parse_args(argv)
    settings = get_settings()
    files = sorted(settings.keyframe_path.glob("**/*.jpg"))
    if len(files) < args.frames:
        print(f"Need {args.frames} keyframes in {settings.keyframe_path}, found {len(files)}")
        return 1
    random.seed(0)
    jpegs = [f.read_bytes() for f in random.sample(files, args.frames)]
    results: dict[str, Any] = {}

    start = time.perf_counter()
    model = PerceptionModel("cuda", idle_unload_s=0)
    torch = model.torch
    results["load_siglip_s"] = time.perf_counter() - start
    _, results["warm_s"] = timed(model.warm, torch)
    print(f"load SigLIP {results['load_siglip_s']:.1f} s, warm (DINO + SAM + first calls) {results['warm_s']:.1f} s")

    def detect_all() -> list[list[list[dict[str, Any]]]]:
        return [model.detect(jpegs, p) for p in PHRASES]

    reference, took = timed(detect_all, torch)
    results["eager_ms_per_frame"] = took / (len(jpegs) * len(PHRASES)) * 1000
    print(f"eager: {results['eager_ms_per_frame']:.1f} ms per frame")
    box = [100.0, 100.0, 300.0, 300.0]
    _, took = timed(lambda: [model.segment(j, box) for j in jpegs[:5]], torch)
    results["mask_ms"] = took / 5 * 1000
    print(f"SAM 2 mask: {results['mask_ms']:.0f} ms each")
    results["peak_gb"] = torch.cuda.max_memory_allocated() / 1e9

    if args.compile:
        processor, eager = model._dino
        for mode in ("default", "max-autotune-no-cudagraphs"):
            compiled = torch.compile(eager, mode=mode, dynamic=False)
            model._dino = (processor, compiled)
            try:
                _, compile_s = timed(lambda: model.detect(jpegs[:2], PHRASES[0]), torch)  # compiles
                _, again = timed(lambda: model.detect(jpegs[:2], PHRASES[1]), torch)  # new text length?
                got, took = timed(detect_all, torch)
            except Exception as e:
                print(f"compile {mode}: failed: {type(e).__name__}: {str(e)[:200]}")
                results[f"compile_{mode}"] = {"error": f"{type(e).__name__}: {e}"[:300]}
                continue
            finally:
                model._dino = (processor, eager)
            ms = took / (len(jpegs) * len(PHRASES)) * 1000
            match = all(same_boxes(r, g) for r, g in zip(reference, got, strict=True))
            results[f"compile_{mode}"] = {
                "compile_s": compile_s,
                "recompile_check_s": again,
                "ms_per_frame": ms,
                "speedup": results["eager_ms_per_frame"] / ms,
                "boxes_match": match,
            }
            print(
                f"compile {mode}: first call {compile_s:.0f} s, next phrase {again:.1f} s, "
                f"{ms:.1f} ms per frame ({results['eager_ms_per_frame'] / ms:.2f}x), boxes match: {match}"
            )
        results["peak_gb"] = torch.cuda.max_memory_allocated() / 1e9
    print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in results.items()}, indent=2))
    print(f"(scores: mean of {len(PHRASES)} phrases x {len(jpegs)} frames; peak {results['peak_gb']:.2f} GB)")
    _ = np  # numpy is imported for the models' decode path
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
