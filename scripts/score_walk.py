#!/usr/bin/env python3
"""Score a guided test walk (docs/40): did each step find what the script expected?

    uv run python scripts/score_walk.py --latest phone-uomc [--mlflow]
    uv run python scripts/score_walk.py datasets/phone_phone-uomc_20261212-101500 [--walk room_walk]

Reads the recording's marks.jsonl, questions.jsonl and guide.jsonl and the walk script named in its session.json
(or --walk). Writes reports/walks/<recording>/report.md, scored.json and labels.yaml (what each ask step found, with
`correct: null` for you to fill in by eye). Needs no database and no GPU.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import yaml

from basir.guidance.walk_score import draft_labels, report_markdown, score_walk
from basir.ingest.walks import find_walk
from utilities.config import get_settings

EXPERIMENT = "walks"


def latest_walk(datasets: Path, device: str) -> Path | None:
    """The device's newest recording that has marks (a guided walk)."""
    for folder in sorted(datasets.glob(f"phone_{device}_*"), reverse=True):
        marks = folder / "marks.jsonl"
        if marks.is_file() and marks.stat().st_size > 0:
            return folder
    return None


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("recording", nargs="?", type=Path, help="a datasets/phone_* folder")
    p.add_argument("--latest", metavar="DEVICE", help="the device's newest guided walk instead")
    p.add_argument("--walk", help="the walk script (default: the one named in session.json)")
    p.add_argument("--out", type=Path, help="report folder (default reports/walks/<recording>)")
    p.add_argument("--mlflow", action="store_true", help=f"log to MLflow experiment {EXPERIMENT}")
    args = p.parse_args(argv)
    settings = get_settings()
    root = args.recording or (latest_walk(settings.datasets_dir, args.latest) if args.latest else None)
    if root is None:
        p.error("give a recording folder or --latest DEVICE (with a guided walk recorded)")
    if not root.is_dir():
        p.error(f"no such recording: {root}")
    name = args.walk
    if name is None and (root / "session.json").is_file():
        name = json.loads((root / "session.json").read_text()).get("walk")
    walk = find_walk(name) if name else None
    if name and walk is None:
        p.error(f"no walk script eval/walks/{name}.yaml")
    if walk is None:
        print("No walk script named: scoring the heading only. Pass --walk NAME to score the steps.")

    scored = score_walk(root, walk)
    out = args.out or settings.project_root / "reports" / "walks" / root.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "scored.json").write_text(json.dumps(scored, indent=2, default=float, ensure_ascii=False))
    (out / "report.md").write_text(report_markdown(scored), encoding="utf-8")
    labels = draft_labels(scored)
    (out / "labels.yaml").write_text(yaml.safe_dump(labels, allow_unicode=True, sort_keys=False), encoding="utf-8")
    print(report_markdown(scored))
    print(f"Wrote {out}/report.md, scored.json and labels.yaml")

    if args.mlflow:
        from utilities.experiment import log_metrics, log_params, start_run

        o = scored["overall"]
        metrics = {k: o[k] for k in ("reached", "ask_found", "follow_found", "questions") if o.get(k) is not None}
        if o.get("ask_found_rate") is not None:
            metrics["ask_found_rate"] = o["ask_found_rate"]
        metrics |= {f"heading_{k}": v for k, v in o["heading"].items()}
        if o["heading_gate"] is not None:
            metrics["heading_gate_pass"] = float(o["heading_gate"])
        with start_run(EXPERIMENT, run_name=root.name):
            log_params({"recording": str(root), "walk": scored["walk"] or ""})
            log_metrics({k: float(v) for k, v in metrics.items() if math.isfinite(float(v))})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
