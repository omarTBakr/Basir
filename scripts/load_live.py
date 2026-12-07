"""Phase 6: the live pipeline under load. N phones stream while questions keep coming (docs/31).

For each phone count, N simulated phones stream TUM fr1 sequences (depth + pose, like ARCore) to the running Console
while a question is asked every few seconds through ``POST /api/ask``. The mix:

- plain where-questions;
- described ones (the Phase 5 picture check);
- small talk.

A found answer also starts Phase 4 guidance on the phone that moved last, so guidance checks run too.

Reported per phone count:
- answer time p50/p95 per question kind;
- keyframes stored per second;
- frames dropped;
- GPU worker wait and run per caller (``basir_worker_*``, before/after deltas);
- detection cache hit rate;
- GPU memory.

Results go to reports/load_live/results.json and MLflow ``phase6-live``.

Usage (the Console must be running):
    python scripts/load_live.py [--phones 1,2,3] [--duration 60] [--fps 15] [--ask-every 4] [--label before]
"""

from __future__ import annotations

import argparse
import asyncio
from collections import defaultdict
from dataclasses import dataclass
import json
import logging
from pathlib import Path
import re
import statistics
import subprocess
import sys
import time
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import httpx

from basir.api.phone_simulator import PhoneStats, RecordedFrame, record, run_phone
from basir.ingest.datasets.prepare import dataset_dir
from basir.ingest.sources.tum import TUMDatasetSource, tum_world
from utilities.experiment import log_artifact, log_metrics, log_params, set_tags, start_run

ROOT = Path(__file__).resolve().parent.parent
EXPERIMENT = "phase6-live"
QUESTIONS = [
    ("plain", "where is the laptop?"),
    ("plain", "where is the teddy bear?"),
    ("described", "where is the white book?"),
    ("chat", "what can you do?"),
    ("plain", "where is the plant?"),
    ("described", "where is the wooden chair?"),
    ("plain", "where is the keyboard?"),
    ("plain", "where is the monitor?"),
]
BUDGET = {"plain_p50_s": 2.0, "plain_p95_s": 3.0, "keyframes_per_s": 2.0}
_SAMPLE = re.compile(r"^(basir_\w+?)(_sum|_count|_total)?\{([^}]*)\} ([0-9.eE+-]+)$")

logger = logging.getLogger("load_live")


@dataclass
class Answer:
    kind: str
    question: str
    seconds: float
    ok: bool


def percentile(values: list[float], q: float) -> float:
    """The q-th percentile (0..100) by linear interpolation; 0 for no values."""
    if not values:
        return 0.0
    ordered = sorted(values)
    pos = (len(ordered) - 1) * q / 100
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def parse_metrics(text: str) -> dict[tuple[str, str], float]:
    """Prometheus text → {(name + suffix, labels): value} for basir_* sums, counts and counters."""
    out: dict[tuple[str, str], float] = {}
    for line in text.splitlines():
        match = _SAMPLE.match(line)
        if match and match.group(2):
            out[(match.group(1) + match.group(2), match.group(3))] = float(match.group(4))
    return out


def worker_deltas(before: dict, after: dict) -> dict[str, dict[str, float]]:
    """Per caller: requests, mean wait and mean run (ms) between two metric snapshots."""
    rows: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for (name, labels), value in after.items():
        if not name.startswith(("basir_worker_wait_seconds", "basir_worker_run_seconds")):
            continue
        caller = re.search(r'caller="(\w+)"', labels)
        if not caller:
            continue
        delta = value - before.get((name, labels), 0.0)
        part = "wait" if "wait" in name else "run"
        rows[caller.group(1)][f"{part}{'_n' if name.endswith('_count') else '_s'}"] += delta
    return {
        caller: {
            "requests": r["wait_n"],
            "wait_ms": 1000 * r["wait_s"] / r["wait_n"] if r["wait_n"] else 0.0,
            "run_ms": 1000 * r["run_s"] / r["run_n"] if r["run_n"] else 0.0,
        }
        for caller, r in rows.items()
    }


def counter_delta(before: dict, after: dict, name: str, label: str) -> float:
    key = next((k for k in after if k[0] == name and label in k[1]), None)
    return after[key] - before.get(key, 0.0) if key else 0.0


def gpu_used_mb() -> float:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        ).stdout
        return float(out.split()[0])
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return 0.0


async def ask_loop(client: httpx.AsyncClient, every: float, duration: float, answers: list[Answer]) -> None:
    await asyncio.sleep(min(5.0, duration / 4))  # let the streams start
    start, i = time.perf_counter(), 0
    while time.perf_counter() - start < duration - 3:
        kind, question = QUESTIONS[i % len(QUESTIONS)]
        t0 = time.perf_counter()
        try:
            r = await client.post("/api/ask", json={"text": question}, timeout=60)
            ok = r.status_code == 200
        except httpx.HTTPError:
            ok = False
        answers.append(Answer(kind, question, time.perf_counter() - t0, ok))
        i += 1
        await asyncio.sleep(max(0.0, every - (time.perf_counter() - t0)))


async def one_run(
    http: str, ws: str, phones: int, streams: list[list[RecordedFrame]], fps: float, duration: float, every: float
) -> dict[str, Any]:
    async with httpx.AsyncClient(base_url=http) as client:
        before = parse_metrics((await client.get("/metrics")).text)
        kf_before = (await client.get("/api/memory")).json().get("keyframes", 0)
        answers: list[Answer] = []
        gpu_peak = [gpu_used_mb()]

        async def watch_gpu() -> None:
            while True:
                await asyncio.sleep(2)
                gpu_peak.append(gpu_used_mb())

        watcher = asyncio.create_task(watch_gpu())
        start = time.perf_counter()
        results = await asyncio.gather(
            *(
                run_phone(ws, f"load-{i + 1}", streams[i % len(streams)], fps, duration, delay=i / max(fps, 1) / phones)
                for i in range(phones)
            ),
            ask_loop(client, every, duration, answers),
        )
        elapsed = time.perf_counter() - start
        watcher.cancel()
        await asyncio.sleep(2)  # the last keyframes
        kf_after = (await client.get("/api/memory")).json().get("keyframes", 0)
        after = parse_metrics((await client.get("/metrics")).text)
    stats = [s for s in results[:phones] if isinstance(s, PhoneStats)]
    hits = counter_delta(before, after, "basir_detection_cache_total", 'result="hit"')
    misses = counter_delta(before, after, "basir_detection_cache_total", 'result="miss"')
    summary: dict[str, Any] = {
        "phones": phones,
        "seconds": round(elapsed, 1),
        "keyframes_per_s": round((kf_after - kf_before) / elapsed, 2),
        "frames_sent": sum(s.sent for s in stats),
        "frames_dropped": sum(s.dropped for s in stats),
        "server_latency_p50_ms": round(statistics.median([v for s in stats for v in s.server_ms] or [0.0]), 1),
        "detection_cache_hit_rate": round(hits / (hits + misses), 3) if hits + misses else None,
        "gpu_peak_mb": max(gpu_peak),
        "answers_failed": sum(not a.ok for a in answers),
        "worker": worker_deltas(before, after),
    }
    for kind in sorted({a.kind for a in answers}):
        times = [a.seconds for a in answers if a.kind == kind and a.ok]
        summary[f"{kind}_n"] = len(times)
        summary[f"{kind}_p50_s"] = round(percentile(times, 50), 2)
        summary[f"{kind}_p95_s"] = round(percentile(times, 95), 2)
    summary["meets_budget"] = bool(
        summary.get("plain_p50_s", 99) < BUDGET["plain_p50_s"]
        and summary.get("plain_p95_s", 99) <= BUDGET["plain_p95_s"]
    )
    summary["answers"] = [a.__dict__ for a in answers]
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--phones", default="1,2,3")
    parser.add_argument("--duration", type=float, default=60.0)
    parser.add_argument("--fps", type=float, default=15.0)
    parser.add_argument("--ask-every", type=float, default=4.0)
    parser.add_argument("--datasets", default="fr1/room,fr1/desk")
    parser.add_argument("--label", default="run", help="a name for this run (before, after, …)")
    parser.add_argument("--http", default="http://127.0.0.1:18000")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s [%(levelname)s] %(message)s")
    streams = []
    for name in args.datasets.split(","):
        root = dataset_dir(name)
        streams.append(record(TUMDatasetSource(root, require_pose=False), max_frames=600, world=tum_world(root)))
    ws = args.http.replace("http", "ws", 1)
    runs = []
    with start_run(EXPERIMENT, run_name=f"phase6-{args.label}-{time.strftime('%Y%m%d-%H%M%S')}"):
        set_tags({"phase": "6", "label": args.label})
        log_params({"duration_s": args.duration, "fps": args.fps, "ask_every_s": args.ask_every})
        for n in (int(v) for v in args.phones.split(",")):
            summary = asyncio.run(one_run(args.http, ws, n, streams, args.fps, args.duration, args.ask_every))
            runs.append(summary)
            shown = {k: v for k, v in summary.items() if k not in ("answers", "worker")}
            print(json.dumps(shown))
            for caller, row in summary["worker"].items():
                print(
                    f"  worker {caller}: {row['requests']:.0f} requests, "
                    f"wait {row['wait_ms']:.0f} ms, run {row['run_ms']:.0f} ms"
                )
            log_metrics(
                {
                    f"n{n}_{k}": float(v)
                    for k, v in shown.items()
                    if isinstance(v, int | float) and not isinstance(v, bool)
                }
            )
        out = ROOT / "reports" / "load_live"
        out.mkdir(parents=True, exist_ok=True)
        path = out / f"results_{args.label}.json"
        path.write_text(json.dumps(runs, indent=2))
        log_artifact(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
