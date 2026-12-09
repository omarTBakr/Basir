"""Phase 5 evaluation: does "the black laptop" / "the book next to the keyboard" find the right one?

A query set (eval/phase5/*.yaml) names sequences, object instances and queries. Each instance is a list of boxes
on dataset frames ("<rgb timestamp>#<box index>", indices into the set's generated *_boxes.yaml). The memory is the
replay of the set's sequences into the throwaway database; a query is right when its winning sighting's box
overlaps (IoU >= 0.5) a box of the target instance on that keyframe's frame.

Passes, on the same memory:

- ``baseline``: the Phase 3 locator, noun only (what Basir did before Phase 5);
- ``hybrid``: the expected description, scored, no picture check;
- ``full``: the expected description with the picture check (the local Gemma);
- ``e2e``: Gemma parses the question itself (Ask system prompt, find_object required), then ``full``. This is the
  gate: right on >= 80 % of the queries.

Labelling a new set: ``--label`` replays the memory, detects each of the set's nouns on every keyframe, writes
<set>_boxes.yaml next to the set and a contact sheet per noun (reports/eval_query/<set>/sheet_<noun>_<n>.jpg) with
every box numbered; fill the set's ``instances`` from the sheets and check them by eye.

Stop the Console first (same GPU); the llm container must run (picture check and parsing).

Usage:
    python scripts/eval_query.py eval/phase5/tum_queries.yaml --label
    python scripts/eval_query.py eval/phase5/tum_queries.yaml [--reuse-memory] [--passes baseline,hybrid,full,e2e]
"""

from __future__ import annotations

import argparse
import asyncio
import bisect
from dataclasses import dataclass
import json
import logging
from pathlib import Path
import statistics
import sys
import time
from typing import Any
import zlib

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np
import yaml

from basir.ask.llm import LLMClient, ToolCall
from basir.ask.prompts import system_prompt
from basir.ask.tools import TOOLS, Description, FindResult, run_tool, split_name
from basir.ingest.datasets.prepare import dataset_dir
from basir.ingest.sources.tum import TUMDatasetSource
from basir.memory import describe as dsc
from basir.memory.locator import LocateTimings, MemoryLocator
from basir.memory.replay import FixedPose, feed, replay_memory
from basir.memory.store import Keyframe, memory_dsn
from basir.query.rerank import reranker_from
from utilities.config import get_settings
from utilities.experiment import log_artifact, log_metrics, log_params, set_tags, start_run

ROOT = Path(__file__).resolve().parent.parent
EXPERIMENT = "phase5-querying"
EVAL_DB = "basir_eval"
RIGHT_IOU = 0.5
TARGET = 0.8  # PLAN: attribute queries right on >= 80 %
PASSES = ("baseline", "hybrid", "full", "e2e")
THUMB_W = 320

logger = logging.getLogger("eval_query")


def eval_dsn(settings: Any) -> str:
    from psycopg.conninfo import make_conninfo

    return make_conninfo(memory_dsn(settings), dbname=EVAL_DB)


def sequence_root(name: str) -> Path:
    path = Path(name)
    if not path.is_absolute():
        path = ROOT / name
    return path if path.is_dir() else dataset_dir(name)


@dataclass
class Outcome:
    query: str
    type: str
    lang: str
    pass_name: str
    verdict: str  # right, distractor, other, unlabelled, not_found, error
    seconds: float
    checked: str = ""
    rerank: str = ""
    parsed: dict[str, Any] | None = None
    parse_ok: bool | None = None
    gap: float | None = None


class Labels:
    """Instances as boxes on dataset frames, and the frame a keyframe came from."""

    def __init__(self, cfg: dict[str, Any], boxes: dict[str, dict[str, list[list[float]]]]) -> None:
        self.instances: dict[str, list[tuple[str, list[float]]]] = {}
        for name, inst in (cfg.get("instances") or {}).items():
            noun_boxes = boxes.get(inst["noun"], {})
            refs = []
            for ref in inst["boxes"]:
                ts, index = str(ref).split("#")
                refs.append((ts, noun_boxes[ts][int(index)]))
            self.instances[name] = refs
        self.frames: dict[str, list[float]] = {}  # session → sorted frame timestamps
        self.offsets: dict[str, float] = {}

    def frame_of(self, kf: Keyframe) -> str:
        times = self.frames[kf.session]
        t = kf.t_wall - self.offsets[kf.session]
        i = bisect.bisect_left(times, t)
        best = min((j for j in (i - 1, i) if 0 <= j < len(times)), key=lambda j: abs(times[j] - t))
        return f"{times[best]:.6f}"

    def judge(self, kf: Keyframe, box: list[float], target: str, distractor: str | None) -> str:
        ts = self.frame_of(kf)
        if any(t == ts and dsc.iou(b, box) >= RIGHT_IOU for t, b in self.instances.get(target, [])):
            return "right"
        if distractor and any(t == ts and dsc.iou(b, box) >= RIGHT_IOU for t, b in self.instances.get(distractor, [])):
            return "distractor"
        labelled = any(t == ts and dsc.iou(b, box) >= RIGHT_IOU for refs in self.instances.values() for t, b in refs)
        return "other" if labelled else "unlabelled"


async def build_memory(memory: Any, cfg: dict[str, Any], out: Path, reuse: bool, labels: Labels) -> None:
    meta_path = out / "memory.json"
    if reuse and meta_path.exists() and await memory.store.count() > 0:
        meta = json.loads(meta_path.read_text())
    else:
        for s in await memory.store.sessions(limit=1000):
            await memory.store.delete_session(s["session"])
        meta = {}
        for seq in cfg["sequences"]:
            fed = await feed(memory, sequence_root(seq), device=Path(seq).name.replace("/", "-")[-24:])
            meta[fed.session] = {"sequence": seq, "offset": fed.wall_offset}
            print(f"{seq}: {fed.stored} keyframes")
        meta_path.write_text(json.dumps(meta, indent=2))
    for session, m in meta.items():
        labels.offsets[session] = m["offset"]
        labels.frames[session] = sorted(
            f.timestamp for f in TUMDatasetSource(sequence_root(m["sequence"]), require_pose=False)
        )


async def all_keyframes(memory: Any) -> list[Keyframe]:
    text = await memory.perception.embed_text(["a photo"])
    return await memory.store.nearest(text[0], 100_000)


async def label(memory: Any, cfg: dict[str, Any], labels: Labels, boxes_path: Path, out: Path, det_min: float) -> None:
    locator = MemoryLocator(memory.store, memory.perception, det_min=det_min)
    keyframes = sorted(await all_keyframes(memory), key=lambda kf: (kf.session, kf.t_wall))
    found: dict[str, dict[str, list[list[float]]]] = {}
    for noun in cfg["nouns"]:
        boxes = await locator._boxes(keyframes, noun, LocateTimings())
        found[noun] = {}
        tiles = []
        for kf in keyframes:
            kept = dsc.distinct_boxes(boxes.get(kf.id, []), det_min)
            if not kept:
                continue
            ts = labels.frame_of(kf)
            found[noun][ts] = [[round(v, 1) for v in b["box"]] for b in kept]
            image = cv2.imread(str(memory.store.path(kf)))
            assert image is not None, kf.id
            for i, b in enumerate(kept):
                x0, y0, x1, y1 = (int(v) for v in b["box"])
                cv2.rectangle(image, (x0, y0), (x1, y1), (0, 255, 255), 2)
                cv2.putText(image, str(i), (x0 + 4, y0 + 26), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 4)
                cv2.putText(image, str(i), (x0 + 4, y0 + 26), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
            image = cv2.resize(image, (THUMB_W, round(image.shape[0] * THUMB_W / image.shape[1])))
            cv2.rectangle(image, (0, 0), (THUMB_W, 22), (0, 0, 0), -1)
            cv2.putText(image, ts, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            tiles.append(image)
        for n in range(0, len(tiles), 12):
            page = tiles[n : n + 12]
            page += [np.zeros_like(tiles[0])] * (-len(page) % 4)
            rows = [np.hstack(page[r : r + 4]) for r in range(0, len(page), 4)]
            cv2.imwrite(str(out / f"sheet_{noun.replace(' ', '_')}_{n // 12}.jpg"), np.vstack(rows))
        print(f"{noun}: {sum(len(v) for v in found[noun].values())} boxes on {len(found[noun])} keyframes")
    boxes_path.write_text(
        "# Generated by scripts/eval_query.py --label: detected boxes per noun and dataset frame (det_min "
        f"{det_min}).\n# Instances in the query set refer to them as '<timestamp>#<index>'.\n"
        + yaml.safe_dump(found, default_flow_style=None, sort_keys=True, width=200)
    )


async def parse(llm: LLMClient, question: str, lang: str) -> dict[str, Any] | None:
    messages = [{"role": "system", "content": system_prompt(lang)}, {"role": "user", "content": question}]
    async for event in llm.stream(messages, TOOLS, tool_choice="required"):
        if isinstance(event, ToolCall) and event.name == "find_object":
            try:
                return dict(json.loads(event.arguments))
            except ValueError:
                return None
    return None


def parse_matches(parsed: dict[str, Any] | None, q: dict[str, Any]) -> bool:
    """The tool call as run_tool reads it (attribute words moved out of the name) against the expected one."""
    if not parsed:
        return False
    noun, words, near = split_name(str(parsed.get("phrase_en") or ""))
    given = parsed.get("attributes") or []
    phrase = str(parsed.get("phrase") or "")
    if not (words or near or given or parsed.get("near")) and phrase.isascii():
        _, words, near = split_name(phrase)
    got = Description.from_args(
        {
            **parsed,
            "attributes": [*(given if isinstance(given, list) else [given]), *words],
            "near": parsed.get("near") or near,
        }
    )
    want = Description.from_args(q)
    noun_ok = noun in {q["phrase_en"], *q.get("phrase_en_also", [])}

    def word_set(d: Description) -> set[str]:
        return {w for a in d.attributes for w in a.split()}

    return noun_ok and word_set(got) == word_set(want) and got.near == want.near and got.place == want.place


def draw_miss(
    folder: Path,
    pass_name: str,
    q: dict[str, Any],
    kf: Keyframe,
    box: list[float],
    verdict: str,
    labels: Labels,
    memory: Any,
) -> None:
    """The keyframe of a wrong answer: the answer's box in red, the target's labelled boxes on that frame in green."""
    image = cv2.imread(str(memory.store.path(kf)))
    if image is None:
        return
    ts = labels.frame_of(kf)
    for t, b in labels.instances.get(q["target"], []):
        if t == ts:
            cv2.rectangle(image, *_corners(b), (60, 200, 60), 2)
    cv2.rectangle(image, *_corners(box), (40, 40, 230), 2)
    cv2.putText(image, f"{pass_name}: {verdict}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    folder.mkdir(parents=True, exist_ok=True)
    name = "".join(c if c.isascii() and c.isalnum() else "_" for c in q["q"]).strip("_")
    name = f"{name[:40]}_{zlib.crc32(q['q'].encode()):08x}"  # Arabic queries have no ASCII letters
    cv2.imwrite(str(folder / f"{pass_name}_{name}.jpg"), image)


def _corners(b: list[float]) -> tuple[tuple[int, int], tuple[int, int]]:
    return (round(b[0]), round(b[1])), (round(b[2]), round(b[3]))


async def ask(
    pass_name: str,
    q: dict[str, Any],
    memory: Any,
    labels: Labels,
    settings: Any,
    llm: LLMClient,
    misses: Path | None = None,
) -> tuple[Outcome, FindResult | None, LocateTimings]:
    reranker = reranker_from(settings) if pass_name in ("full", "e2e") else None
    locator = MemoryLocator(
        memory.store,
        memory.perception,
        settings.locate_top_k,
        settings.locate_det_min,
        poses=FixedPose(None),
        first_k=settings.locate_first_k,
        confident=settings.locate_confident,
        reranker=reranker,
    )
    parsed, parse_ok = None, None
    start = time.perf_counter()
    if pass_name == "e2e":
        parsed = await parse(llm, q["q"], q.get("lang", "en"))
        parse_ok = parse_matches(parsed, q)
        start = time.perf_counter()  # locate time only; parsing is part of the answer's LLM round
        result = (
            await run_tool("find_object", parsed, locator)
            if parsed
            else FindResult(q["phrase"], "error", "no tool call")
        )
    elif pass_name == "baseline":
        result = await locator.find(q["phrase"], phrase_en=q["phrase_en"])
    else:
        result = await locator.find(q["phrase"], phrase_en=q["phrase_en"], describe=Description.from_args(q))
    seconds = time.perf_counter() - start
    timings = locator.last_timings
    verdict = result.status if result.status != "found" else ""
    if result.status == "found":
        kf = await memory.store.get(result.sightings[0].keyframe_id)
        verdict = labels.judge(kf, result.sightings[0].box, q["target"], q.get("distractor"))
        if misses is not None and verdict != "right":
            draw_miss(misses, pass_name, q, kf, result.sightings[0].box, verdict, labels, memory)
    outcome = Outcome(
        q["q"],
        q["type"],
        q.get("lang", "en"),
        pass_name,
        verdict,
        round(seconds, 3),
        result.checked,
        str(timings.extra.get("rerank", "")),
        parsed,
        parse_ok,
        timings.extra.get("gap"),
    )
    return outcome, result, timings


def summarize(outcomes: list[Outcome]) -> dict[str, float]:
    summary: dict[str, float] = {}
    for p in PASSES:
        mine = [o for o in outcomes if o.pass_name == p]
        if not mine:
            continue
        summary[f"{p}_accuracy"] = sum(o.verdict == "right" for o in mine) / len(mine)
        summary[f"{p}_distractor"] = sum(o.verdict == "distractor" for o in mine)
        summary[f"{p}_unlabelled"] = sum(o.verdict == "unlabelled" for o in mine)
        summary[f"{p}_locate_p50_s"] = statistics.median(o.seconds for o in mine)
        for t in sorted({o.type for o in mine}):
            typed = [o for o in mine if o.type == t]
            summary[f"{p}_{t}_accuracy"] = sum(o.verdict == "right" for o in typed) / len(typed)
        if p in ("full", "e2e"):
            checked = [o for o in mine if o.rerank and o.rerank != "skipped"]
            summary[f"{p}_rerank_rate"] = len(checked) / len(mine)
        if p == "e2e":
            summary["parse_accuracy"] = sum(bool(o.parse_ok) for o in mine) / len(mine)
    return summary


async def run(args: argparse.Namespace) -> int:
    settings = get_settings()
    set_path = Path(args.queries).resolve()
    cfg = yaml.safe_load(set_path.read_text())
    boxes_path = set_path.with_name(set_path.stem + "_boxes.yaml")
    out = ROOT / "reports" / "eval_query" / set_path.stem
    out.mkdir(parents=True, exist_ok=True)
    boxes = yaml.safe_load(boxes_path.read_text()) if boxes_path.exists() and not args.label else {}
    labels = Labels(cfg if not args.label else {}, boxes or {})
    keyframe_dir = settings.keyframe_path.parent / "keyframes_eval"
    async with replay_memory(settings, eval_dsn(settings), keyframe_dir) as memory:
        await build_memory(memory, cfg, out, args.reuse_memory, labels)
        if args.label:
            await label(memory, cfg, labels, boxes_path, out, settings.locate_det_min)
            print(f"boxes in {boxes_path}, sheets in {out}")
            return 0
        llm = LLMClient(settings.llm_url, settings.llm_model, 200, 30.0, temperature=0.0)
        passes = [p for p in args.passes.split(",") if p]
        queries = [q for q in cfg["queries"] if not args.only or args.only in q["q"]]
        outcomes: list[Outcome] = []
        with start_run(EXPERIMENT, run_name=f"phase5-{set_path.stem}-{time.strftime('%Y%m%d-%H%M%S')}"):
            set_tags({"phase": "5", "set": set_path.stem})
            for q in queries:
                line = []
                for p in passes:
                    o, _, _ = await ask(p, q, memory, labels, settings, llm, out / "misses")
                    outcomes.append(o)
                    line.append(f"{p} {o.verdict}{' (' + o.rerank + ')' if o.rerank else ''}")
                    if p == "full":
                        line.append(f"gap {o.gap}")
                    if p == "e2e":
                        line.append(f"parsed {'ok' if o.parse_ok else o.parsed}")
                print(f"{q['q']}: " + ", ".join(line))
            summary = summarize(outcomes)
            passed = summary.get("e2e_accuracy", summary.get("full_accuracy", 0.0)) >= TARGET
            log_params({"queries": len(queries), "passes": ",".join(passes), "rerank_top": settings.query_rerank_top})
            log_metrics(summary)
            set_tags({"targets_met": str(passed).lower()})
            results = out / "results.json"
            results.write_text(json.dumps({"summary": summary, "outcomes": [o.__dict__ for o in outcomes]}, indent=2))
            for path in (results, set_path, boxes_path):
                log_artifact(path)
    print(json.dumps(summary, indent=2))
    print("target met" if passed else "target NOT met")
    return 0 if passed else 2


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("queries", help="the query set, e.g. eval/phase5/tum_queries.yaml")
    parser.add_argument("--label", action="store_true", help="write the boxes file and contact sheets, then stop")
    parser.add_argument("--reuse-memory", action="store_true", help="keep the memory of the last run")
    parser.add_argument("--passes", default=",".join(PASSES))
    parser.add_argument("--only", default="", help="only queries containing this text")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    return asyncio.run(run(args))


if __name__ == "__main__":
    raise SystemExit(main())
