#!/usr/bin/env python3
"""Phase 4 evaluation: guide to each labelled object through a TUM replay; is it found, masked and kept?

    python scripts/eval_guidance.py --labels-only      # ground-truth masks only: check gt_*.jpg by eye
    python scripts/eval_guidance.py                     # the full run, logged to MLflow "phase4-guidance"
    python scripts/eval_guidance.py --reuse-memory      # keep the eval memory from the last run (no re-feed)

1. Memory: fr1_room and fr1_desk fed into a throwaway keyframe memory (database `basir_eval`), as in Phase 3.
   Each object of eval/phase3/objects.yaml is asked for; the targets are the locator's 3D estimates.
2. For each object and each sequence in which it comes into view (ground-truth position, pose and depth), the
   sequence is replayed frame by frame (replay time; a check every 0.5 s) through a `GuidanceSession`.
3. Ground-truth masks (eval/phase4/masks.yaml: hand-placed box + label click, SAM 2): on those frames a check is
   forced and its mask is compared (IoU; no mask = 0).
4. "Moved": the same replay with the target shifted 1.5 m to where nothing of the kind is; it must never be
   "found" and must say "it may have moved" once that spot has been seen.

Targets: median IoU > 0.7, found within 3 s of coming into view for >= 80 %, no false "found", moved 100 %.
Stop the Console first (same GPU).
"""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import dataclass, field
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
import yaml

from basir.core.types import Frame
from basir.guidance.projection import view_of
from basir.guidance.reacquire import Reacquirer, Target, Tracker, decode_mask
from basir.guidance.replay import live_from_frame
from basir.guidance.session import GuidanceSession, targets_from
from basir.ingest.datasets.prepare import dataset_dir
from basir.ingest.sources.tum import TUMDatasetSource
from basir.memory.locator import MemoryLocator
from basir.memory.replay import FixedPose, feed, replay_memory
from basir.memory.store import memory_dsn
from basir.spatial.evaluate import Truth, frame_at, ground_truth, load_labels
from utilities.config import get_settings
from utilities.experiment import log_artifact, log_metrics, log_params, set_tags, start_run

logger = logging.getLogger("eval_guidance")

ROOT = Path(__file__).resolve().parent.parent
LABELS = ROOT / "eval" / "phase3" / "objects.yaml"
MASKS = ROOT / "eval" / "phase4" / "masks.yaml"
EXPERIMENT = "phase4-guidance"
EVAL_DB = "basir_eval"
CHECK_EVERY_S = 0.5
FOUND_WITHIN_S = 3.0
FALSE_FOUND_M = 0.5
MOVED_BY_M = 1.5
MIN_VISIBLE_CHECKS = 3  # a run counts only if the object is in view for at least this many checks
TARGETS = {"iou_median": 0.7, "found_rate": 0.8, "false_found": 0, "moved_rate": 1.0}


@dataclass
class GtFrame:
    phrase: str
    seq: str
    rgb: float
    box: list[float]
    points: list[list[float]]
    mask: np.ndarray | None = None
    frame_id: int = -1


@dataclass
class Run:
    phrase: str
    seq: str
    moved: bool = False
    visible_checks: int = 0
    first_visible_t: float | None = None
    found_t: float | None = None
    false_found: int = 0
    found_error_m: float | None = None
    covered: list[bool] = field(default_factory=list)
    ious: list[float] = field(default_factory=list)
    said_moved: bool = False
    target_visible_checks: int = 0  # moved test: checks that saw the (empty) target spot
    checks: list[tuple[str, float]] = field(default_factory=list)
    events: dict[str, int] = field(default_factory=dict)

    def row(self) -> dict[str, Any]:
        found_in = None
        if self.found_t is not None and self.first_visible_t is not None:
            found_in = max(0.0, self.found_t - self.first_visible_t)
        return {
            "phrase": self.phrase,
            "seq": self.seq,
            "moved_test": self.moved,
            "visible_checks": self.visible_checks,
            "found_in_s": found_in,
            "found_error_m": self.found_error_m,
            "false_found": self.false_found,
            "tracking_coverage": float(np.mean(self.covered)) if self.covered else None,
            "ious": self.ious,
            "said_moved": self.said_moved,
            "target_visible_checks": self.target_visible_checks,
            "events": self.events,
        }


def eval_dsn(settings: Any) -> str:
    from psycopg.conninfo import make_conninfo

    return make_conninfo(memory_dsn(settings), dbname=EVAL_DB)


def iou(a: np.ndarray, b: np.ndarray) -> float:
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 0.0


def jpeg_of(frame: Frame) -> bytes:
    ok, jpeg = cv2.imencode(".jpg", cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
    assert ok
    return jpeg.tobytes()


def overlay(frame: Frame, masks: list[tuple[np.ndarray | None, tuple[int, int, int]]], path: Path, text: str) -> None:
    bgr = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2BGR)
    for mask, colour in masks:
        if mask is None:
            continue
        tint = bgr.copy()
        tint[mask] = colour
        bgr = cv2.addWeighted(bgr, 0.6, tint, 0.4, 0)
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(bgr, contours, -1, colour, 2)
    cv2.putText(bgr, text, (10, 465), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    cv2.imwrite(str(path), bgr)


async def gt_masks(perception: Any, frames: dict[str, list[Frame]], out: Path) -> list[GtFrame]:
    raw = yaml.safe_load(MASKS.read_text())["frames"]
    gts = []
    for i, item in enumerate(raw):
        gt = GtFrame(item["phrase"], item["seq"], float(item["rgb"]), item["box"], item["points"])
        frame = frame_at(frames[gt.seq], gt.rgb)
        gt.frame_id = frame.id
        png = await perception.segment(jpeg_of(frame), [float(v) for v in gt.box], gt.points)
        gt.mask = decode_mask(png, (frame.rgb.shape[1], frame.rgb.shape[0]))
        name = f"gt_{i:02d}_{gt.phrase.replace(' ', '_')}.jpg"
        x0, y0, x1, y1 = (round(v) for v in gt.box)
        overlay(frame, [(gt.mask, (0, 200, 0))], out / name, f"{gt.phrase} {gt.seq}")
        bgr = cv2.imread(str(out / name))
        assert bgr is not None
        cv2.rectangle(bgr, (x0, y0), (x1, y1), (255, 200, 0), 1)
        for u, v in gt.points:
            cv2.circle(bgr, (int(u), int(v)), 5, (0, 0, 255), 2)
        cv2.imwrite(str(out / name), bgr)
        gts.append(gt)
    return gts


async def moved_target(
    truth: np.ndarray, frames: list[Frame], world: str, phrase: str, perception: Any
) -> tuple[Target, dict[str, Any]]:
    """The truth shifted 1.5 m horizontally to a spot this replay sees often and where nothing of the kind is.

    The office has a second laptop, several bottles and books: a spot holding another one is not a "moved" test,
    so spots where the detector + depth find the phrase within 0.6 m (on up to 6 frames that see it) are skipped.
    """
    options = []
    for angle in np.radians([0, 90, 180, 270, 45, 135, 225, 315]):
        xyz = truth + MOVED_BY_M * np.array([np.cos(angle), np.sin(angle), 0.0])  # TUM: z is up
        seeing = []
        for f in frames[::15]:
            if f.pose is None or f.depth is None:
                continue
            k = f.intrinsics
            if view_of(xyz, f.pose.matrix, k.K, k.width, k.height, f.depth).visible:
                seeing.append(f)
        options.append((len(seeing), xyz, seeing))
    options.sort(key=lambda o: -o[0])
    probe = Reacquirer(perception, found_m=0.6)
    for rank, (count, xyz, seeing) in enumerate(options):
        target = Target(phrase, xyz, world)
        sample = seeing[:: max(1, len(seeing) // 6)][:6]
        occupied = False
        for f in sample:
            live = live_from_frame(f, "eval", world)
            if live is not None and (await probe.check(live, target)).kind == "found":
                occupied = True
                break
        if not occupied:
            return target, {"seen_checks": count, "skipped_occupied": rank}
    count, xyz, _ = options[0]
    return Target(phrase, xyz, world), {"seen_checks": count, "skipped_occupied": len(options)}


async def replay(
    run: Run, frames: list[Frame], targets: list[Target], truth: np.ndarray, gts: list[GtFrame], perception: Any
) -> Run:
    settings = get_settings()
    world = targets[0].world
    t0 = frames[0].timestamp
    session = GuidanceSession(
        run.phrase,
        targets,
        Reacquirer(perception, settings.guidance_found_m, settings.locate_det_min),
        Tracker(perception),
        check_every_s=CHECK_EVERY_S,
        missing_checks=settings.guidance_missing_checks,
        track_s=1e9,  # keep tracking through the whole replay
        timeout_s=1e9,
        now=t0,
    )
    gt_by_id = {g.frame_id: g for g in gts}
    for f in frames:
        live = live_from_frame(f, "eval", world)
        if live is None:
            continue
        gt = gt_by_id.get(f.id)
        if gt is not None:
            session.check_now()
        before = session.last_check
        events = await session.step(live, f.timestamp)
        for e in events:
            run.events[e["type"]] = run.events.get(e["type"], 0) + 1
            run.said_moved |= e["type"] == "guide_moved"
            if e["type"] == "guide_found" and e.get("position") is not None:  # what the user is told
                error = float(np.linalg.norm(np.asarray(e["position"]) - truth))
                if error > FALSE_FOUND_M:
                    run.false_found += 1
                elif run.found_t is None:
                    run.found_t, run.found_error_m = f.timestamp, error
        check = session.last_check
        if check is None or check is before:
            continue
        k = f.intrinsics
        visible = view_of(truth, live.pose, k.K, k.width, k.height, f.depth).visible
        if visible:
            run.visible_checks += 1
            if run.first_visible_t is None:
                run.first_visible_t = f.timestamp
        # A mask the user sees: a tracked one, or a found one that was confirmed (guide_found sent).
        has_mask = check.kind == "tracked" or (check.kind == "found" and session.state == "tracking")
        if run.moved and view_of(targets[0].xyz, live.pose, k.K, k.width, k.height, f.depth).visible:
            run.target_visible_checks += 1
        if visible and run.found_t is not None and f.timestamp > run.found_t:
            run.covered.append(has_mask)
        if gt is not None and gt.mask is not None:
            mask = check.mask if has_mask else None
            run.ious.append(iou(mask, gt.mask) if mask is not None else 0.0)
            if not run.moved:
                out = Path(OUT_DIR)
                overlay(
                    f,
                    [(gt.mask, (0, 200, 0)), (mask, (200, 0, 200))],
                    out / f"iou_{run.phrase.replace(' ', '_')}_{f.id}.jpg",
                    f"{run.phrase}: IoU {run.ious[-1]:.2f} ({check.kind})",
                )
        if check.kind != "unknown":
            run.checks.append((check.kind, check.seconds))
    return run


OUT_DIR = "."


def summarize(runs: list[Run]) -> dict[str, float]:
    normal = [r for r in runs if not r.moved and r.visible_checks >= MIN_VISIBLE_CHECKS]
    # A moved run counts only if the empty spot was seen on enough checks to say so (3 by default).
    moved = [r for r in runs if r.moved and r.target_visible_checks >= get_settings().guidance_missing_checks]
    ious = [v for r in runs if not r.moved for v in r.ious]
    found_in = [r.row()["found_in_s"] for r in normal]
    coverage = [c for r in normal for c in r.covered]
    seconds = {kind: [s for r in runs for k, s in r.checks if k == kind] for kind in ("found", "missing", "tracked")}
    all_s = [s for r in runs for _, s in r.checks]
    return {
        "runs": float(len(normal)),
        "found_rate": float(np.mean([f is not None and f <= FOUND_WITHIN_S for f in found_in])) if normal else 0.0,
        "found_ever_rate": float(np.mean([f is not None for f in found_in])) if normal else 0.0,
        "time_to_found_p50_s": float(np.median([f for f in found_in if f is not None])) if any(found_in) else -1.0,
        "false_found": float(sum(r.false_found for r in runs)),
        "iou_median": float(np.median(ious)) if ious else 0.0,
        "iou_frames": float(len(ious)),
        "tracking_coverage": float(np.mean(coverage)) if coverage else 0.0,
        "moved_runs": float(len(moved)),
        "moved_runs_spot_seen_too_little": float(sum(r.moved for r in runs) - len(moved)),
        "moved_false_found": float(sum(r.false_found for r in runs if r.moved)),
        "moved_rate": float(np.mean([r.said_moved and r.false_found == 0 for r in moved])) if moved else 0.0,
        "check_p50_s": float(np.median(all_s)) if all_s else 0.0,
        "check_p95_s": float(np.percentile(all_s, 95)) if all_s else 0.0,
        **{f"check_{k}_p50_s": float(np.median(v)) for k, v in seconds.items() if v},
    }


def meets(summary: dict[str, float]) -> bool:
    return (
        summary["iou_median"] > TARGETS["iou_median"]
        and summary["found_rate"] >= TARGETS["found_rate"]
        and summary["false_found"] <= TARGETS["false_found"]
        and summary["moved_rate"] >= TARGETS["moved_rate"]
    )


async def run(out: Path, labels_only: bool, reuse_memory: bool, only: list[str]) -> int:
    global OUT_DIR
    OUT_DIR = str(out)
    settings = get_settings()
    cfg = load_labels(LABELS)
    roots = {seq: dataset_dir(seq) for seq in cfg["sequences"]}
    frames = {seq: list(TUMDatasetSource(root, require_pose=False)) for seq, root in roots.items()}
    truths: dict[str, Truth] = ground_truth(cfg, frames)
    keyframe_dir = settings.keyframe_path.parent / "keyframes_eval"
    async with replay_memory(settings, eval_dsn(settings), keyframe_dir) as memory:
        gts = await gt_masks(memory.perception, frames, out)
        print(f"{len(gts)} ground-truth masks in {out} (gt_*.jpg)")
        if labels_only:
            return 0
        with start_run(EXPERIMENT, run_name=f"phase4-{time.strftime('%Y%m%d-%H%M%S')}"):
            set_tags({"phase": "4", "world": cfg["world"]})
            if not (reuse_memory and await memory.store.count() > 0):
                for s in await memory.store.sessions(limit=1000):
                    await memory.store.delete_session(s["session"])
                for seq, root in roots.items():
                    fed = await feed(memory, root, device=seq.replace("/", "-"))
                    print(f"{seq}: {fed.stored} keyframes")
            locator = MemoryLocator(
                memory.store,
                memory.perception,
                settings.locate_top_k,
                settings.locate_det_min,
                poses=FixedPose(None),
                first_k=settings.locate_first_k,
                confident=settings.locate_confident,
            )
            runs: list[Run] = []
            for phrase, truth in truths.items():
                if only and phrase not in only:
                    continue
                result = await locator.find(phrase, phrase_en=phrase)
                targets = targets_from(result.sightings, phrase, cfg["world"])
                if not targets:
                    print(f"{phrase}: not found in memory ({result.message}); skipped")
                    continue
                print(f"{phrase}: target {np.round(targets[0].xyz, 2)}, truth {np.round(truth.xyz, 2)}")
                for seq, seq_frames in frames.items():
                    obj_gts = [g for g in gts if g.phrase == phrase and g.seq == seq]
                    r = await replay(Run(phrase, seq), seq_frames, targets, truth.xyz, obj_gts, memory.perception)
                    if r.visible_checks < MIN_VISIBLE_CHECKS and not r.ious:
                        continue
                    runs.append(r)
                    moved, how = await moved_target(truth.xyz, seq_frames, cfg["world"], phrase, memory.perception)
                    m = await replay(
                        Run(phrase, seq, moved=True), seq_frames, [moved], truth.xyz, [], memory.perception
                    )
                    runs.append(m)
                    row = r.row()
                    print(
                        f"  {seq}: in view {r.visible_checks} checks, found in {row['found_in_s']} s "
                        f"(error {row['found_error_m']}), coverage {row['tracking_coverage']}, IoU {r.ious}, "
                        f"false {r.false_found}; moved test {how}: said moved {m.said_moved}, false {m.false_found}"
                    )
            summary = summarize(runs)
            passed = meets(summary)
            log_params({"objects": len(truths), "check_every_s": CHECK_EVERY_S, "found_m": settings.guidance_found_m})
            log_metrics(summary)
            set_tags({"targets_met": str(passed).lower()})
            (out / "results.json").write_text(
                json.dumps({"summary": summary, "runs": [r.row() for r in runs]}, indent=2)
            )
            for path in [out / "results.json", MASKS, *sorted(out.glob("gt_*.jpg")), *sorted(out.glob("iou_*.jpg"))]:
                log_artifact(path)
    print(json.dumps(summary, indent=2))
    print("targets met" if passed else "targets NOT met")
    return 0 if passed else 2


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--labels-only", action="store_true", help="Ground-truth masks and their overlays only.")
    parser.add_argument("--reuse-memory", action="store_true", help="Keep the eval memory from the last run.")
    parser.add_argument("--only", nargs="*", default=[], help="Only these objects (debugging).")
    parser.add_argument("--out", type=Path, help="Folder for overlays and results.json (default: a temp dir).")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
    out = args.out or Path(tempfile.mkdtemp(prefix="basir-phase4-"))
    out.mkdir(parents=True, exist_ok=True)
    return asyncio.run(run(out, args.labels_only, args.reuse_memory, args.only))


if __name__ == "__main__":
    raise SystemExit(main())
