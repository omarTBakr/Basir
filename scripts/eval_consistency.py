#!/usr/bin/env python3
"""How far apart do a phone session's tracking segments put the same object? (docs/32)

Reads one session's sightings from the memory database (corrections applied, as answers see them), compares every
label's position between segments (basir/spatial/consistency.py) and the bearing difference from the session's last
keyframe pose: the error a direction across a tracking drop carries.

    uv run python scripts/eval_consistency.py phone_phone-uomc_20261210-090927 [--min-score 0.3] [--mlflow]
    uv run python scripts/eval_consistency.py --latest phone-uomc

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

from basir.memory.store import memory_dsn
from basir.spatial.consistency import Seen, disagreements, summary
from utilities.config import get_settings

EXPERIMENT = "colour-only-consistency"


def _matrix(values: object) -> np.ndarray:
    return np.asarray(values, dtype=np.float64).reshape(4, 4) if values is not None else np.eye(4)


async def load(dsn: str, session: str, min_score: float) -> tuple[list[Seen], np.ndarray | None, list[float]]:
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
                "SELECT session, label, xyz FROM object_sightings"
                " WHERE (session = %s OR session LIKE %s) AND score >= %s",
                (session, pattern, min_score),
            )
        ).fetchall()
        last = await (
            await conn.execute(
                "SELECT session, pose FROM keyframes WHERE (session = %s OR session LIKE %s) AND pose IS NOT NULL"
                " ORDER BY t_wall DESC LIMIT 1",
                (session, pattern),
            )
        ).fetchone()
        up_row = await (
            await conn.execute("SELECT world_up FROM memory_sessions WHERE session = %s", (session,))
        ).fetchone()
    seen = []
    for seg, label, xyz in rows:
        p = fix.get(seg, np.eye(4)) @ np.r_[np.asarray(xyz, dtype=np.float64), 1.0]
        seen.append(Seen(label, seg, (float(p[0]), float(p[1]), float(p[2]))))
    pose = fix.get(last[0], np.eye(4)) @ _matrix(last[1]) if last is not None else None
    up = list(up_row[0]) if up_row is not None and up_row[0] is not None else [0.0, -1.0, 0.0]
    return seen, pose, up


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


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("session", nargs="?", help="the phone session (its root, without .sN)")
    p.add_argument("--latest", metavar="DEVICE", help="the device's newest session instead")
    p.add_argument("--min-score", type=float, default=0.3)
    p.add_argument("--show", action="store_true", help="print every disagreement")
    p.add_argument("--mlflow", action="store_true", help=f"log to MLflow experiment {EXPERIMENT}")
    args = p.parse_args(argv)
    dsn = memory_dsn(get_settings())
    session = args.session or (asyncio.run(latest(dsn, args.latest)) if args.latest else None)
    if not session:
        p.error("give a session or --latest DEVICE")
    seen, pose, up = asyncio.run(load(dsn, session, args.min_score))
    pairs = disagreements(seen, pose, up)
    result = summary(pairs) | {"segments": float(len({s.segment for s in seen})), "sightings": float(len(seen))}
    if args.show:
        for d in sorted(pairs, key=lambda d: -d.distance_m):
            bearing = f"{d.bearing_deg:5.0f}°" if d.bearing_deg is not None else "    -"
            print(
                f"{d.label:18s} {d.segment.rsplit('.', 1)[-1]:>4s} vs {d.other.rsplit('.', 1)[-1]:>4s}"
                f" {d.distance_m:5.2f} m {bearing}"
            )
    print(json.dumps({"session": session, **result}, indent=2))
    if args.mlflow:
        from utilities.experiment import log_metrics, log_params, start_run

        with start_run(EXPERIMENT, run_name=session):
            log_params({"session": session, "min_score": args.min_score})
            log_metrics({k: v for k, v in result.items() if np.isfinite(v)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
