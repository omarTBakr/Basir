#!/usr/bin/env python3
"""Compare object detectors for Basir's two jobs (docs/37): scanning every keyframe for the 80 nouns, and finding one
phrase for a question.

    uv run --group bench python scripts/bench_detectors.py frames     # pick the frames to label
    uv run --group bench python scripts/bench_detectors.py draft      # draft boxes: every candidate, pooled
    uv run --group bench python scripts/bench_detectors.py sheet      # overlays to check the labels by eye
    uv run --group bench python scripts/bench_detectors.py run        # time and score every model
    uv run --group bench python scripts/bench_detectors.py report     # table, curves, MLflow

Stop the Console before `draft` and `run` (one 8 GB GPU). Labels: eval/detectors/boxes.yaml. Results:
reports/bench_detectors/.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
import time
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np
import yaml

from basir.bench.scoring import Box, LabelledFrame, LabelSet, iou, load_labels, pick_frames, save_labels, score
from basir.memory.catalogue import load_nouns
from utilities.config import get_settings

ROOT = Path(__file__).resolve().parent.parent
LABELS = ROOT / "eval" / "detectors" / "boxes.yaml"  # the checked labels
DRAFT = LABELS.with_name("boxes_draft.yaml")  # the pooled draft they were corrected from
OUT = ROOT / "reports" / "bench_detectors"
SEQUENCES = {  # folder under datasets/ -> frames to label
    "rgbd_dataset_freiburg1_desk": 30,
    "rgbd_dataset_freiburg1_room": 30,
    "phone_phone-uomc_20261209-062853": 40,
}
# Labelled: every visible instance is boxed. Absent: in none of these scenes, so any box is a false alarm.
WORDS = [
    "book", "laptop", "keyboard", "monitor", "mouse", "chair", "cup", "telephone", "plant", "teddy bear", "bottle",
    "cereal box", "game controller", "letter tray", "door", "bed", "pillow", "blanket", "cabinet", "trash can",
    "jacket", "lamp", "window", "fan", "shelf",
]  # fmt: skip
ABSENT = ["bicycle", "umbrella", "oven", "toothbrush", "sofa", "piano", "guitar", "horse", "surfboard", "microwave"]
# False-alarm budgets: the scan asks all nouns once per frame; a question asks one word, so its budget is per question
BUDGET = {"scan": 0.5, "question": 0.02}
HEADER = (
    "# Hand-checked boxes for the detector benchmark (docs/37). Every visible instance of each word in `words` is\n"
    "# boxed in every frame; the words in `absent` appear in none of the frames. Paths are under datasets/.\n"
    "# Drafted from all candidates pooled (scripts/bench_detectors.py draft), then checked frame by frame by eye.\n"
)


def datasets_dir() -> Path:
    return get_settings().datasets_dir


def frame_paths(folder: Path) -> list[Path]:
    lines = [ln.split() for ln in (folder / "rgb.txt").read_text().splitlines() if ln and not ln.startswith("#")]
    return [folder / parts[1] for parts in lines if len(parts) >= 2]


def cmd_frames(_: argparse.Namespace) -> None:
    root = datasets_dir()
    frames = []
    for name, n in SEQUENCES.items():
        for path in pick_frames(frame_paths(root / name), n):
            frames.append(LabelledFrame(f"{name}/{path.stem}", path))
    if DRAFT.exists():
        sys.exit(f"{DRAFT} exists: delete it to pick new frames")
    save_labels(DRAFT, LabelSet(WORDS, ABSENT, frames), root, HEADER)
    print(f"{len(frames)} frames -> {DRAFT}")


def read_rgb(path: Path) -> np.ndarray:
    bgr = cv2.imread(str(path))
    if bgr is None:
        raise FileNotFoundError(path)
    return np.ascontiguousarray(bgr[:, :, ::-1])


# --- drafting ----------------------------------------------------------------------------------------
DRAFT_MODELS = ["grounding-dino-base", "mm-grounding-dino-tiny", "llmdet-tiny", "owlv2-base", "yoloe-11m"]
DRAFT_MIN = {"grounding-dino-base": 0.35, "mm-grounding-dino-tiny": 0.35, "llmdet-tiny": 0.35, "owlv2-base": 0.2}


def cmd_draft(args: argparse.Namespace) -> None:
    """Pool confident boxes from several models; a box two of them agree on (IoU >= 0.5) is drafted."""
    from basir.bench.detectors import Detector, spec

    root = datasets_dir()
    labels = load_labels(DRAFT, root)
    votes: dict[str, list[tuple[str, Box]]] = defaultdict(list)
    for name in args.models or DRAFT_MODELS:
        det = Detector(spec(name))
        for f in labels.frames:
            rgb = read_rgb(f.path)
            for b in det.detect(rgb, labels.words):
                if b.score >= DRAFT_MIN.get(name, 0.3):
                    votes[f.key].append((name, b))
        det.close()
        print(f"drafted with {name}")
    for f in labels.frames:
        pooled: list[tuple[Box, set[str]]] = []
        for name, b in sorted(votes[f.key], key=lambda v: -v[1].score):
            for p, who in pooled:
                if p.label == b.label and iou(p.xyxy, b.xyxy) >= 0.5:
                    who.add(name)
                    break
            else:
                pooled.append((b, {name}))
        f.boxes = [Box(p.label, p.xyxy) for p, who in pooled if len(who) >= args.agree]
    save_labels(DRAFT, labels, root, HEADER)
    print(f"{sum(len(f.boxes) for f in labels.frames)} draft boxes -> {DRAFT}")


# --- checking by eye ---------------------------------------------------------------------------------
COLOURS = [(230, 25, 75), (60, 180, 75), (255, 225, 25), (0, 130, 200), (245, 130, 48), (145, 30, 180)]


def overlay(f: LabelledFrame, width: int = 640, number: int | None = None) -> np.ndarray:
    img = read_rgb(f.path).copy()
    scale = width / img.shape[1]
    img = cv2.resize(img, (width, round(img.shape[0] * scale)))
    for i, b in enumerate(f.boxes):
        c = COLOURS[i % len(COLOURS)]
        x0, y0, x1, y1 = (round(v * scale) for v in b.xyxy)
        cv2.rectangle(img, (x0, y0), (x1, y1), c, 2)
        cv2.putText(img, f"{i}:{b.label}", (x0 + 3, max(14, y0 + 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3)
        cv2.putText(img, f"{i}:{b.label}", (x0 + 3, max(14, y0 + 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, c, 1)
    tag = (f"#{number} " if number is not None else "") + f.key.split("/", 1)[0][-12:] + " " + f.path.stem
    cv2.putText(img, tag, (5, img.shape[0] - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)  # fmt: skip
    return img


def cmd_sheet(args: argparse.Namespace) -> None:
    labels = load_labels(DRAFT if args.draft else LABELS, datasets_dir())
    out = OUT / ("labels_draft" if args.draft else "labels")
    out.mkdir(parents=True, exist_ok=True)
    frames = [(n, f) for n, f in enumerate(labels.frames) if not args.only or any(s in f.key for s in args.only)]
    per = args.per_sheet
    for n, i in enumerate(range(0, len(frames), per)):
        tiles = [overlay(f, args.width, number) for number, f in frames[i : i + per]]
        h = max(t.shape[0] for t in tiles)
        tiles = [cv2.copyMakeBorder(t, 0, h - t.shape[0], 0, 4, cv2.BORDER_CONSTANT, value=(40, 40, 40)) for t in tiles]
        while len(tiles) < per:
            tiles.append(np.zeros_like(tiles[0]))
        cols = args.cols
        rows = [np.hstack(tiles[r : r + cols]) for r in range(0, per, cols)]
        cv2.imwrite(str(out / f"sheet_{n:02d}.jpg"), np.vstack(rows)[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(f"{n + 1} sheets -> {out}")


CORRECTIONS = ROOT / "eval" / "detectors" / "corrections.yaml"


def cmd_fix(_: argparse.Namespace) -> None:
    """Apply the by-eye corrections to the draft: per frame number, `drop` box numbers, `relabel` {number: word},
    `add` [[word, x0, y0, x1, y1]] (pixels of the full frame). Box numbers are the draft's, as on the sheets."""
    root = datasets_dir()
    labels = load_labels(DRAFT, root)
    fixes = yaml.safe_load(CORRECTIONS.read_text()) or {}
    for number, fix in fixes.items():
        f = labels.frames[int(number)]
        relabel = {int(k): str(v) for k, v in (fix.get("relabel") or {}).items()}
        drop = {int(i) for i in fix.get("drop") or []}
        boxes = [Box(relabel.get(i, b.label), b.xyxy) for i, b in enumerate(f.boxes) if i not in drop]
        boxes += [Box(str(a[0]), (float(a[1]), float(a[2]), float(a[3]), float(a[4]))) for a in fix.get("add") or []]
        unknown = {b.label for b in boxes} - set(labels.words)
        if unknown:
            sys.exit(f"frame {number}: not a labelled word: {unknown}")
        f.boxes = boxes
    save_labels(LABELS, labels, root, HEADER)
    print(f"{len(fixes)} frames corrected, {sum(len(f.boxes) for f in labels.frames)} boxes -> {LABELS}")


# --- the benchmark -----------------------------------------------------------------------------------
def cmd_run(args: argparse.Namespace) -> None:
    import torch

    from basir.bench.detectors import SPECS, Detector

    labels = load_labels(LABELS, datasets_dir())
    nouns = load_nouns()
    question_words = labels.words + labels.absent
    images = {f.key: read_rgb(f.path) for f in labels.frames}
    OUT.mkdir(parents=True, exist_ok=True)
    for s in SPECS:
        if args.models and s.name not in args.models:
            continue
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        try:
            det = Detector(s)
        except Exception as e:  # a model that will not load is reported, not fatal
            print(f"{s.name}: failed to load: {e!r}")
            (OUT / f"{s.name}.json").write_text(json.dumps({"model": s.name, "error": repr(e)}))
            continue
        warm = next(iter(images.values()))
        det.detect(warm, nouns if s.scan else ["chair"])
        result: dict[str, Any] = {"model": s.name, "licence": s.licence, "load_s": det.load_s, "scores": s.scores}
        if s.scan:  # all 80 nouns at once, as the catalogue asks; the 10 absent words are added to the list
            preds, times = {}, []
            for key, rgb in images.items():
                t0 = time.perf_counter()
                preds[key] = det.detect(rgb, list(dict.fromkeys(nouns + labels.absent)))
                torch.cuda.synchronize()
                times.append(time.perf_counter() - t0)
            result["scan"] = {"ms": 1000 * float(np.median(times)), "preds": _dump(preds)}
        if s.question:  # one phrase per call, every labelled and absent word on every frame
            preds = defaultdict(list)
            times = []
            for key, rgb in images.items():
                for word in question_words:
                    t0 = time.perf_counter()
                    preds[key] += det.detect(rgb, [word])
                    torch.cuda.synchronize()
                    times.append(time.perf_counter() - t0)
            result["question"] = {"ms": 1000 * float(np.median(times)), "preds": _dump(preds)}
        result["vram_mb"] = (torch.cuda.max_memory_allocated() - base) / 2**20
        det.close()
        (OUT / f"{s.name}.json").write_text(json.dumps(result))
        print(f"{s.name}: load {det.load_s:.1f} s, peak {result['vram_mb']:.0f} MB, "
              f"scan {result.get('scan', {}).get('ms', float('nan')):.0f} ms, "
              f"question {result.get('question', {}).get('ms', float('nan')):.0f} ms")  # fmt: skip


def _dump(preds: dict[str, list[Box]]) -> dict[str, list[list[Any]]]:
    return {k: [[b.label, [round(v, 1) for v in b.xyxy], round(b.score, 4)] for b in v] for k, v in preds.items()}


def _load(preds: dict[str, list[list[Any]]]) -> dict[str, list[Box]]:
    return {k: [Box(lab, tuple(xyxy), sc) for lab, xyxy, sc in v] for k, v in preds.items()}


def subset(labels: LabelSet, part: str) -> LabelSet:
    keep = [f for f in labels.frames if (f.key.startswith("phone_") == (part == "phone"))]
    return LabelSet(labels.words, labels.absent, keep)


def summarise(labels: LabelSet, preds: dict[str, list[Box]], scores: bool, job: str) -> dict[str, Any]:
    """AP50 (no cut-off), the best F1, and recall within the job's false-alarm budget, for all frames, TUM, phone.

    False alarms are counted per frame for the scan and per question asked (frame x word) for the question job."""
    asked = len(labels.words) + len(labels.absent) if job == "question" else 1
    out: dict[str, Any] = {}
    for part, ls in [("all", labels), ("tum", subset(labels, "tum")), ("phone", subset(labels, "phone"))]:
        sc = score(ls, preds)
        sc.frames *= asked  # the unit false alarms are counted in
        recall, cut = sc.recall_at_alarms(BUDGET[job]) if scores else (sc.at(0.0)[0], 0.0)
        out[part] = {
            "ap50": round(sc.ap50(), 3) if scores else None,
            "f1": round(sc.best_f1()[0], 3),
            "recall_in_budget": round(recall, 3),
            "cut": round(cut, 3),
            "absent_alarms_at_cut": sum(1 for a in sc.absent_alarms if a >= cut),
            "positives": sc.positives,
        }
    whole = score(labels, preds)
    whole.frames *= asked
    out["curve"] = whole.curve()
    return out


def cmd_report(args: argparse.Namespace) -> None:
    labels = load_labels(LABELS, datasets_dir())
    rows = []
    for path in sorted(OUT.glob("*.json")):
        if path.name == "summary.json":
            continue
        r = json.loads(path.read_text())
        if "error" in r:
            rows.append({"model": r["model"], "error": r["error"]})
            continue
        row: dict[str, Any] = {k: r[k] for k in ("model", "licence", "load_s", "vram_mb")}
        for job in ("scan", "question"):
            if job in r:
                row[job] = {"ms": round(r[job]["ms"], 1)} | summarise(labels, _load(r[job]["preds"]), r["scores"], job)
        rows.append(row)
    (OUT / "summary.json").write_text(json.dumps(rows, indent=1))
    lines = []
    for job, unit in (("scan", "frame"), ("question", "question")):
        lines += [
            f"\n### {job} job (false-alarm budget {BUDGET[job]} per {unit})\n",
            "| Model | ms / frame | AP50 (all · TUM · phone) | Best F1 | Recall in budget | Absent-word alarms "
            "| Peak VRAM MB | Licence |",
            "|---|---|---|---|---|---|---|---|",
        ]
        ranked = sorted((r for r in rows if job in r), key=lambda r: -(r[job]["all"]["ap50"] or 0))
        for row in ranked:
            j = row[job]
            ap = (
                f"**{j['all']['ap50']:.2f}** · {j['tum']['ap50']:.2f} · {j['phone']['ap50']:.2f}"
                if j["all"]["ap50"] is not None
                else "no scores"
            )
            lines.append(
                f"| {row['model']} | {j['ms']:.0f} | {ap} | {j['all']['f1']:.2f} | {j['all']['recall_in_budget']:.0%} "
                f"| {j['all']['absent_alarms_at_cut']} | {row['vram_mb']:.0f} | {row['licence']} |"
            )
    lines += [f"| {r['model']} failed to load: {r['error'][:100]} |" for r in rows if "error" in r]
    (OUT / "results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    _plot(rows)
    if args.mlflow:
        _log(rows)


def _plot(rows: list[dict[str, Any]]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for job in ("scan", "question"):
        fig, ax = plt.subplots(figsize=(7, 5))
        for row in rows:
            if job in row and row[job]["curve"]:
                c = np.asarray(row[job]["curve"])
                ax.plot(c[:, 2], c[:, 1], label=row["model"])
        ax.axvline(BUDGET[job], color="grey", ls=":")
        unit = "frame" if job == "scan" else "question"
        ax.set(xscale="symlog", xlabel=f"false alarms per {unit}", ylabel="recall", title=f"{job} job", ylim=(0, 1))
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(OUT / f"curve_{job}.png", dpi=120)
        plt.close(fig)


def _log(rows: list[dict[str, Any]]) -> None:
    from utilities.experiment import log_artifact, log_metrics, log_params, start_run

    with start_run("bench-detectors", run_name=time.strftime("detectors-%Y%m%d-%H%M%S")):
        log_params({"labels": str(LABELS.relative_to(ROOT))} | {f"budget_{k}": v for k, v in BUDGET.items()})
        for row in rows:
            for job in ("scan", "question"):
                if job in row:
                    p = f"{row['model']}.{job}"
                    a = row[job]["all"]
                    log_metrics({f"{p}.ms": row[job]["ms"], f"{p}.recall": a["recall_in_budget"], f"{p}.f1": a["f1"]})
                    if a["ap50"] is not None:
                        log_metrics({f"{p}.ap50": a["ap50"]})
        for path in [OUT / "results.md", OUT / "summary.json", *OUT.glob("curve_*.png"), LABELS]:
            log_artifact(path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("frames")
    p = sub.add_parser("draft")
    p.add_argument("--models", nargs="*")
    p.add_argument("--agree", type=int, default=2, help="Draft a box this many models agree on.")
    p = sub.add_parser("sheet")
    p.add_argument("--only", nargs="*", help="Frames whose key contains one of these.")
    p.add_argument("--per-sheet", type=int, default=4)
    p.add_argument("--draft", action="store_true", help="Sheets of the draft instead of the checked labels.")
    p.add_argument("--cols", type=int, default=2)
    p.add_argument("--width", type=int, default=640)
    sub.add_parser("fix")
    p = sub.add_parser("run")
    p.add_argument("--models", nargs="*")
    p = sub.add_parser("report")
    p.add_argument("--mlflow", action="store_true")
    args = parser.parse_args(argv)
    {
        "frames": cmd_frames,
        "draft": cmd_draft,
        "fix": cmd_fix,
        "sheet": cmd_sheet,
        "run": cmd_run,
        "report": cmd_report,
    }[args.cmd](args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
