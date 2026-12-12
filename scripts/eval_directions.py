#!/usr/bin/env python3
"""Were the directions right? Score a walk against what the camera saw (docs/38).

Two sources, the first one that exists is used:

1. The recording's guide.jsonl (walks recorded from 2026-12-10 evening on): every guidance event the phone got.
   Per question: how sure the directions were (sure / rough / lost), arrow changes per minute, found or not and
   when, and every camera check: the pose's bearing against the bearing of the detector's box in the same frame.
2. The session's stored sightings in the memory database (any colour-only session): from each sighting's keyframe,
   point at the object as placed by the *other* tracking segments and compare with where the box is in that frame;
   the same with the object placed by the same segment is the method's own noise.

    uv run python scripts/eval_directions.py --latest phone-uomc [--mlflow] [--show]
    uv run python scripts/eval_directions.py phone_phone-uomc_20261210-190640
    uv run python scripts/eval_directions.py --recording datasets/phone_phone-uomc_20261210-190958

Needs only Postgres (the Console may keep running).
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import psycopg

from basir.guidance.scoring import GATE_MEDIAN_DEG, GATE_P95_DEG, Seen, cross_segment, gate, score_events
from basir.memory.store import memory_dsn
from utilities.config import get_settings

EXPERIMENT = "directions"


def _matrix(values: object) -> np.ndarray:
    return np.asarray(values, dtype=np.float64).reshape(4, 4) if values is not None else np.eye(4)


async def latest(dsn: str, device: str) -> str | None:
    async with await psycopg.AsyncConnection.connect(dsn) as conn:
        row = await (
            await conn.execute(
                "SELECT session FROM memory_sessions WHERE device = %s AND session NOT LIKE '%%.%%'"
                " ORDER BY created DESC LIMIT 1",
                (device,),
            )
        ).fetchone()
    return row[0] if row else None


async def load(dsn: str, session: str, min_score: float) -> tuple[list[Seen], list[float]]:
    pattern = f"{session}.%"
    async with await psycopg.AsyncConnection.connect(dsn) as conn:
        fix = {
            s: _matrix(t)
            for s, t in await (
                await conn.execute(
                    "SELECT session, t_world_session FROM memory_sessions WHERE session = %s OR session LIKE %s",
                    (session, pattern),
                )
            ).fetchall()
        }
        rows = await (
            await conn.execute(
                "SELECT s.session, s.label, s.xyz, s.box, k.pose, k.intrinsics FROM object_sightings s"
                " JOIN keyframes k ON k.id = s.keyframe_id"
                " WHERE (s.session = %s OR s.session LIKE %s) AND s.score >= %s AND s.box IS NOT NULL"
                " AND k.pose IS NOT NULL AND k.intrinsics IS NOT NULL",
                (session, pattern, min_score),
            )
        ).fetchall()
        up_row = await (
            await conn.execute("SELECT world_up FROM memory_sessions WHERE session = %s", (session,))
        ).fetchone()
    seen = []
    for seg, label, xyz, box, pose, intrinsics in rows:
        T = fix.get(seg, np.eye(4))
        k = intrinsics if isinstance(intrinsics, dict) else json.loads(intrinsics)
        K = np.array([[k["fx"], 0.0, k["cx"]], [0.0, k["fy"], k["cy"]], [0.0, 0.0, 1.0]])
        p = T @ np.r_[np.asarray(xyz, dtype=np.float64), 1.0]
        seen.append(Seen(label, seg, p[:3], [float(v) for v in box], K, T @ _matrix(pose)))
    up = list(up_row[0]) if up_row is not None and up_row[0] is not None else [0.0, -1.0, 0.0]
    return seen, up


def recording_of(datasets: Path, session: str) -> Path | None:
    """The datasets/ folder recorded during `session` (a recording starts within a minute or so of it)."""
    root = datasets
    stamp = session.rsplit("_", 1)[-1]  # 20261210-190640
    device = session.split("_")[1] if session.count("_") >= 2 else ""
    best = None
    for folder in sorted(root.glob(f"phone_{device}_*")):
        if folder.name.rsplit("_", 1)[-1][:11] == stamp[:11] and (folder / "guide.jsonl").is_file():
            best = folder
    return best


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("session", nargs="?", help="the phone memory session (its root, without .sN)")
    p.add_argument("--latest", metavar="DEVICE", help="the device's newest session instead")
    p.add_argument("--recording", type=Path, help="a datasets/phone_* folder with guide.jsonl")
    p.add_argument("--min-score", type=float, default=0.3)
    p.add_argument("--show", action="store_true", help="print every check that pointed the wrong way")
    p.add_argument("--mlflow", action="store_true", help=f"log to MLflow experiment {EXPERIMENT}")
    args = p.parse_args(argv)
    settings = get_settings()
    dsn = memory_dsn(settings)
    session = args.session or (asyncio.run(latest(dsn, args.latest)) if args.latest else None)
    recording = args.recording or (recording_of(settings.datasets_dir, session) if session else None)
    if recording is None and not session:
        p.error("give a session, --latest DEVICE or --recording FOLDER")

    result: dict[str, object] = {"session": session}
    metrics: dict[str, float] = {}
    guide = recording / "guide.jsonl" if recording is not None else None
    if guide is not None and guide.is_file() and guide.stat().st_size > 0:
        events = [json.loads(line) for line in guide.read_text(encoding="utf-8").splitlines() if line.strip()]
        scored = score_events(events)
        result |= {"recording": str(recording), "guide_events": scored}
        metrics |= {f"walk_{k}": v for k, v in scored["overall"].items()}
        passed = gate(scored["overall"])
        if passed is not None:
            o = scored["overall"]
            metrics["walk_gate_pass"] = float(passed)
            print(
                f"exact heading: median {o['error_median_deg']:.1f}° (gate {GATE_MEDIAN_DEG:.0f}°),"
                f" 95% {o['error_p95_deg']:.1f}° (gate {GATE_P95_DEG:.0f}°) over {int(o['checks'])} camera checks"
                f" ({int(o.get('gyro_checks', 0))} on gyroscope poses): {'PASS' if passed else 'FAIL'}"
            )
        for q in scored["questions"]:
            print(
                f"{str(q['phrase'])[:20]:20s} {q['seconds']:6.1f} s  found={q['found']!s:5s}"
                f" arrows/min={q['arrow_changes_per_min']:5.1f} trust={q['trust']} checks={int(q['checks'])}"
                + (f" arrow_ok={q['arrow_ok']:.0%} wrong_side={q['wrong_side']:.0%}" if q["checks"] else "")
            )
    if session:
        seen, up = asyncio.run(load(dsn, session, args.min_score))
        crossed = cross_segment(seen, up)
        rows = crossed.pop("rows")
        result |= {"sightings": len(seen), "segments": len({s.segment for s in seen}), "from_memory": crossed}
        metrics |= {f"across_{k}": v for k, v in crossed["across"].items()}
        metrics |= {f"same_{k}": v for k, v in crossed["same"].items()}
        if args.show:
            for r in sorted(rows, key=lambda r: -abs(r["error_deg"])):
                if r["wrong_side"] or not r["arrow_ok"]:
                    print(
                        f"{r['label'][:18]:18s} {r['segment'].rsplit('.', 1)[-1]:>4s}  pose {r['pose_action']:7s}"
                        f" picture {r['seen_action']:7s} error {r['error_deg']:6.0f}°"
                    )
    print(json.dumps(result, indent=2, default=float))
    if args.mlflow:
        from utilities.experiment import log_metrics, log_params, start_run

        with start_run(EXPERIMENT, run_name=session or str(recording)):
            log_params({"session": session or "", "recording": str(recording or ""), "min_score": args.min_score})
            log_metrics({k: float(v) for k, v in metrics.items() if np.isfinite(v)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
