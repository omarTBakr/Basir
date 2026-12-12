#!/usr/bin/env python3
"""Phase 3 evaluation on TUM: are remembered objects placed within 30 cm, and do directions point right?

    python scripts/eval_spatial.py                 # remember fr1_room + fr1_desk, ask for every labelled object
    python scripts/eval_spatial.py --labels-only   # just the ground truth and an overlay per label (no GPU)
    python scripts/eval_spatial.py --colour-only   # depth and pose hidden: estimated as for a colour-only phone

With --colour-only (docs/32) the first sequence is fed with Depth Anything V2 depth, the ORB/PnP tracker's poses and
a 65 degree field-of-view guess, anchored to the TUM world by its first frame's true pose (a home origin); the second
must relocalise into the first one's keyframes on its own, and the transform it finds is scored against the truth.

1. Ground truth from `eval/phase3/objects.yaml` (hand-placed points; see basir/spatial/evaluate.py).
2. Both sequences are fed through the real keyframe path (gate, SigLIP 2, novelty, pgvector) into a
   throwaway database `basir_eval` and `<KEYFRAME_DIR>/../keyframes_eval`, as two sessions of the
   same "tum-freiburg1" world.
3. Each object is asked for once (cold) and again (cached); the best sighting's 3D position is
   compared with the truth, and the bearing to it with the true bearing from 10 ground-truth poses
   of each sequence ("where the user stands").
4. Metrics, the labels, per-object overlays and results.json go to MLflow experiment `phase3-spatial`.

Stop the Console first: this loads the models on the same GPU.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
from pathlib import Path
import sys
import tempfile
import time
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np

from basir.core.geometry import TUM_UP
from basir.core.types import Frame
from basir.ingest.datasets.prepare import dataset_dir
from basir.ingest.sources.tum import TUMDatasetSource
from basir.memory.locator import MemoryLocator
from basir.memory.models import mask_overlay
from basir.memory.relocaliser import Relocaliser
from basir.memory.replay import FixedPose, feed, feed_colour_only, replay_memory
from basir.memory.store import memory_dsn
from basir.spatial.evaluate import Truth, bearing_error, frame_at, ground_truth, load_labels, meets_targets, summarize
from utilities.config import get_settings
from utilities.experiment import log_artifact, log_metrics, log_params, set_tags, start_run

logger = logging.getLogger("eval_spatial")

LABELS = Path(__file__).resolve().parent.parent / "eval" / "phase3" / "objects.yaml"
EXPERIMENT = "phase3-spatial"
QUERY_POSES_PER_SEQUENCE = 10
EVAL_DB = "basir_eval"


def label_overlays(truths: dict[str, Truth], frames: dict[str, list[Frame]], out: Path) -> list[Path]:
    paths = []
    for truth in truths.values():
        tiles = []
        for p in truth.points:
            frame = frame_at(frames[p.seq], p.rgb)
            bgr = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2BGR)
            cv2.circle(bgr, p.uv, 9, (0, 0, 255), 2)
            cv2.drawMarker(bgr, p.uv, (0, 255, 255), cv2.MARKER_CROSS, 14, 1)
            cv2.putText(
                bgr, f"{truth.phrase} | {p.seq} {p.rgb:.2f}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2
            )
            tiles.append(bgr)
        path = out / f"label_{truth.phrase.replace(' ', '_')}.jpg"
        cv2.imwrite(str(path), np.hstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 85])
        paths.append(path)
    return paths


def query_poses(frames: dict[str, list[Frame]]) -> list[np.ndarray]:
    poses = []
    for seq_frames in frames.values():
        posed = [f for f in seq_frames if f.pose is not None]
        for i in np.linspace(0, len(posed) - 1, QUERY_POSES_PER_SEQUENCE).astype(int):
            poses.append(posed[i].pose.matrix)
    return poses


def eval_dsn(settings: Any) -> str:
    from psycopg.conninfo import make_conninfo

    return make_conninfo(memory_dsn(settings), dbname=EVAL_DB)


async def run(
    out: Path, labels_only: bool, first_k_arg: int = 0, colour_only: bool = False, calibrate: bool = False
) -> int:
    settings = get_settings()
    cfg = load_labels(LABELS)
    roots = {seq: dataset_dir(seq) for seq in cfg["sequences"]}
    frames = {seq: list(TUMDatasetSource(root, require_pose=False)) for seq, root in roots.items()}
    truths = ground_truth(cfg, frames)
    for t in truths.values():
        print(f"  truth {t.phrase:16s} {np.round(t.xyz, 2)} (label views {t.views_apart_m:.2f} m apart)")
    overlays = label_overlays(truths, frames, out)
    if labels_only:
        print(f"Label overlays in {out}")
        return 0

    prefix = ("colour-only-calibrated" if calibrate else "colour-only") if colour_only else "phase3"
    scale: float | None = None if calibrate else 1.0  # calibrated once on the first sequence, reused (same phone)
    extra: dict[str, float] = {}
    with start_run(EXPERIMENT, run_name=f"{prefix}-{time.strftime('%Y%m%d-%H%M%S')}"):
        set_tags({"phase": "3", "world": cfg["world"], "colour_only": str(colour_only).lower()})
        keyframe_dir = settings.keyframe_path.parent / "keyframes_eval"
        async with replay_memory(settings, eval_dsn(settings), keyframe_dir) as memory:
            for session in await memory.store.sessions(limit=1000):  # a fresh memory every run
                await memory.store.delete_session(session["session"])
            fed = {}
            for i, (seq, root) in enumerate(roots.items()):
                if colour_only:
                    relocaliser = Relocaliser(memory.store, memory.perception, cfg["world"]) if i else None
                    c = await feed_colour_only(
                        memory, root, device=seq.replace("/", "-"), relocaliser=relocaliser, depth_scale=scale
                    )
                    scale = c.depth_scale
                    fed[seq] = c.fed
                    tag = seq.replace("/", "_")
                    extra |= {f"{tag}_tracked": c.tracked, f"{tag}_ate_m": c.ate_m, "depth_scale": c.depth_scale}
                    if c.join_error_m is not None:
                        extra |= {
                            f"{tag}_joined_after_s": float(c.joined_after_s or 0.0),
                            f"{tag}_join_error_m": c.join_error_m,
                            f"{tag}_join_error_deg": float(c.join_error_deg or 0.0),
                        }
                    print(f"{seq}: colour-only {json.dumps({k: round(v, 3) for k, v in extra.items() if tag in k})}")
                else:
                    fed[seq] = await feed(memory, root, device=seq.replace("/", "-"))
                print(
                    f"{seq}: {fed[seq].offered} candidates → {fed[seq].stored} keyframes ({fed[seq].blurred} blurred)"
                )
            poses = query_poses(frames)
            passes: dict[str, dict[str, Any]] = {}
            for name, first_k in (("full", 0), ("staged", first_k_arg)):
                if name == "staged" and first_k_arg <= 0:
                    continue
                await memory.store.clear_detections()  # time detection from scratch in each pass
                locator = MemoryLocator(
                    memory.store,
                    memory.perception,
                    settings.locate_top_k,
                    settings.locate_det_min,
                    poses=FixedPose(None),
                    first_k=first_k,
                    confident=settings.locate_confident,
                )
                print(f"pass {name} (first_k={first_k}):")
                passes[name] = await _ask_all(locator, truths, poses, memory, out, overlays=name == "full")
        full = passes["full"]
        summary = summarize(full["errors"], full["bearings"])
        summary |= {
            "latency_cold_p50_s": float(np.median(full["cold"])),
            "latency_cold_max_s": float(np.max(full["cold"])),
            "latency_cached_p50_s": float(np.median(full["cached"])),
            "detect_p50_s": float(np.median(full["detect"])),
            "place_p50_s": float(np.median(full["place"])),
            "keyframes": float(sum(f.stored for f in fed.values())),
        } | extra
        if staged := passes.get("staged"):
            same = [_same_place(a, b) for a, b in zip(full["rows"], staged["rows"], strict=True)]
            staged_summary = summarize(staged["errors"], staged["bearings"])
            summary |= {
                "staged_first_k": float(first_k_arg),
                "staged_same_winner": float(np.mean(same)),
                "staged_position_median_m": staged_summary["position_median_m"],
                "staged_directions_within_30deg": staged_summary["directions_within_30deg"],
                "staged_latency_cold_p50_s": float(np.median(staged["cold"])),
                "staged_detect_p50_s": float(np.median(staged["detect"])),
                "staged_two_stage_rate": float(np.mean([r["stages"] == 2 for r in staged["rows"]])),
            }
            for a, b, ok in zip(full["rows"], staged["rows"], same, strict=True):
                a["staged"] = {k: b[k] for k in ("estimate", "error_m", "keyframe", "stages", "cold_s")} | {"same": ok}
        passed = meets_targets(summary)
        log_params(
            {
                "objects": len(truths),
                "query_poses": len(poses),
                "top_k": settings.locate_top_k,
                "first_k": first_k_arg,
                "colour_only": colour_only,
            }
        )
        log_metrics(summary)
        set_tags({"targets_met": str(passed).lower()})
        (out / "results.json").write_text(json.dumps({"summary": summary, "objects": full["rows"]}, indent=2))
        for path in [out / "results.json", LABELS, *overlays, *sorted(out.glob("sighting_*.jpg"))]:
            log_artifact(path)
    print(json.dumps(summary, indent=2))
    print("targets met" if passed else "targets NOT met")
    return 0 if passed else 2


def _same_place(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """Both passes chose the same keyframe, or winners within 0.5 m of each other."""
    if a["keyframe"] == b["keyframe"]:
        return True
    if a["estimate"] is None or b["estimate"] is None:
        return False
    return float(np.linalg.norm(np.asarray(a["estimate"]) - np.asarray(b["estimate"]))) <= 0.5


async def _ask_all(
    locator: MemoryLocator, truths: dict[str, Truth], poses: list[np.ndarray], memory: Any, out: Path, overlays: bool
) -> dict[str, Any]:
    """Ask for every object (cold, then again with its detections cached) and score the answers."""
    rows: list[dict[str, Any]] = []
    errors: list[float | None] = []
    bearings: list[float] = []
    cold: list[float] = []
    cached: list[float] = []
    detect: list[float] = []
    place: list[float] = []
    for truth in truths.values():
        start = time.perf_counter()
        result = await locator.find(truth.phrase, phrase_en=truth.phrase)
        cold.append(time.perf_counter() - start)
        t = locator.last_timings
        detect.append(t.detect_s)
        place.append(t.place_s)
        start = time.perf_counter()
        await locator.find(truth.phrase, phrase_en=truth.phrase)
        cached.append(time.perf_counter() - start)
        best = result.sightings[0] if result.sightings else None
        error = None
        object_bearings: list[float] = []
        if best is not None and best.position is not None:
            estimate = np.asarray(best.position)
            error = float(np.linalg.norm(estimate - truth.xyz))
            for pose in poses:
                if (b := bearing_error(estimate, truth.xyz, pose, TUM_UP)) is not None:
                    object_bearings.append(b)
            bearings += object_bearings
            if overlays:
                await _sighting_overlay(memory, best, truth.phrase, out)
        errors.append(error)
        rows.append(
            {
                "phrase": truth.phrase,
                "status": result.status,
                "truth": [round(float(v), 3) for v in truth.xyz],
                "estimate": best.position if best else None,
                "keyframe": best.keyframe_id if best else None,
                "error_m": None if error is None else round(error, 3),
                "det_score": best.det_score if best else None,
                "directions_within_30deg": float(np.mean(np.array(object_bearings) <= 30)) if object_bearings else None,
                "cold_s": round(cold[-1], 2),
                "detect_s": round(t.detect_s, 2),
                "place_s": round(t.place_s, 2),
                "stages": t.stages,
            }
        )
        print(
            f"  {truth.phrase:16s} {result.status:9s} error {'-' if error is None else f'{error * 100:.0f} cm'}  "
            f"in {cold[-1]:.2f} s (detect {t.detect_s:.2f} s in {t.stages} stage(s), place {t.place_s:.2f} s)"
        )
    return {
        "rows": rows,
        "errors": errors,
        "bearings": bearings,
        "cold": cold,
        "cached": cached,
        "detect": detect,
        "place": place,
    }


async def _sighting_overlay(memory: Any, sighting: Any, phrase: str, out: Path) -> None:
    keyframe = await memory.store.get(sighting.keyframe_id)
    if keyframe is None:
        return
    jpeg = memory.store.path(keyframe).read_bytes()
    try:
        mask = await memory.perception.segment(jpeg, sighting.box)
    except Exception:
        mask = None
    image = mask_overlay(jpeg, sighting.box, mask, phrase)
    (out / f"sighting_{phrase.replace(' ', '_')}.jpg").write_bytes(image)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--labels-only", action="store_true", help="Ground truth and label overlays only.")
    parser.add_argument(
        "--first-k", type=int, default=8, help="Also run with two-stage detection, this many first (0 = skip)."
    )
    parser.add_argument("--out", type=Path, help="Folder for the overlays and results.json (default: a temp dir).")
    parser.add_argument("--colour-only", action="store_true", help="Hide depth and pose: estimate them (docs/32).")
    parser.add_argument(
        "--calibrate", action="store_true", help="With the colour-only option: the one-time depth-scale calibration."
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
    out = args.out or Path(tempfile.mkdtemp(prefix="basir-phase3-"))
    out.mkdir(parents=True, exist_ok=True)
    return asyncio.run(run(out, args.labels_only, args.first_k, args.colour_only, args.calibrate))


if __name__ == "__main__":
    raise SystemExit(main())
