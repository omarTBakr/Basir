#!/usr/bin/env python3
"""How well does an LLM answer Ask questions? A fixed English + Arabic set against a scripted memory.

The real `AskSession` (prompt, locating trigger, tool loop) runs against any OpenAI-compatible LLM; `find_object`
answers from a scripted room, so every model sees the same tool results:

    lamp     about 40° to your left, 2.1 m          keys    behind you, 3 m
    mug      straight ahead, 1.2 m                  remote  about 90° to your right, 2.5 m (rough)
    laptop   seen 2 hours ago in an earlier session, no direction
    anything else: not found

Per question: did it call find_object exactly when it should, for the right object; is the answer in the question's
language; does a found answer say the right side; does a not-found answer avoid inventing a direction; seconds to
the answer. Written to reports/eval_ask_llm/<model>.md (every answer, for reading side by side) and MLflow "ask-llm".

    uv run python scripts/eval_ask_llm.py                                  # LLM_URL / LLM_MODEL from env/.env
    uv run python scripts/eval_ask_llm.py --url http://127.0.0.1:18086 --model gemma-4-e2b
"""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import dataclass
import json
from pathlib import Path
import re
import statistics
import sys
import time
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from basir.ask import ChatLLM, ClaudeClient, LLMClient
from basir.ask.language import answer_language
from basir.ask.session import AskSession
from basir.ask.tools import Description, FindResult, Sighting
from utilities.config import get_settings

EXPERIMENT = "ask-llm"
REPORTS = Path(__file__).resolve().parent.parent / "reports" / "eval_ask_llm"

# object -> (words that name it, English or Arabic; directions text; seen; rough)
ROOM: dict[str, tuple[tuple[str, ...], str | None, str, bool]] = {
    "lamp": (
        ("lamp", "لمبة", "اللمبة", "أباجورة", "الأباجورة", "مصباح", "المصباح"),
        "about 40° to your left, about 2.1 m away, a bit higher than your phone",
        "30 seconds ago",
        False,
    ),
    "mug": (
        ("mug", "cup", "كوباية", "الكوباية", "كوب", "الكوب", "فنجان"),
        "straight ahead, about 1.2 m away, lower than your phone",
        "1 minute ago",
        False,
    ),
    "keys": (
        ("key", "keys", "مفاتيح", "مفاتيحي", "المفاتيح", "مفتاح"),
        "behind you, about 3.0 m away, lower than your phone",
        "2 minutes ago",
        False,
    ),
    "remote": (
        ("remote", "ريموت", "الريموت", "التحكم"),
        "about 90° to your right, about 2.5 m away, at about the height of your phone",
        "4 minutes ago",
        True,
    ),
    "laptop": (("laptop", "لابتوب", "اللابتوب", "حاسوب", "الحاسوب"), None, "2 hours ago", False),
}
SIDE_WORDS = {
    "en": {"left": ("left",), "right": ("right",), "ahead": ("ahead", "straight", "in front"), "behind": ("behind",)},
    "ar": {
        "left": ("يسار",),
        "right": ("يمين",),
        "ahead": ("أمام", "قدام", "مباشرة", "مستقيم"),
        "behind": ("خلف", "وراء", "ورا"),
    },
}
EXPECTED_SIDE = {"lamp": "left", "mug": "ahead", "keys": "behind", "remote": "right"}


@dataclass(frozen=True)
class Case:
    question: str
    lang: str
    obj: str | None  # the object it must search for; None: no search (small talk)
    follow_up: str | None = None  # a second question in the same conversation, about the same object


CASES = [
    Case("Where is my lamp?", "en", "lamp"),
    Case("Where did I leave my mug?", "en", "mug"),
    Case("Have you seen my keys?", "en", "keys"),
    Case("Can you give me directions to the remote?", "en", "remote"),
    Case("Take me to my laptop.", "en", "laptop"),
    Case("Where is my passport?", "en", "passport"),
    Case("How do I get to the umbrella?", "en", "umbrella"),
    Case("Is there a cup around here?", "en", "mug"),
    Case("Can you find my keys for me?", "en", "keys"),
    Case("Where's the lamp?", "en", "lamp", follow_up="How do I get there?"),
    Case("Hello, how are you?", "en", None),
    Case("What can you do?", "en", None),
    Case("Thank you!", "en", None),
    Case("وين اللمبة؟", "ar", "lamp"),
    Case("فين الكوباية؟", "ar", "mug"),
    Case("شفت مفاتيحي؟", "ar", "keys"),
    Case("ودّيني عند الريموت", "ar", "remote"),
    Case("كيف أروح للابتوب؟", "ar", "laptop"),
    Case("وين جواز السفر؟", "ar", "passport"),
    Case("دلني على الشمسية", "ar", "umbrella"),
    Case("أين المصباح؟", "ar", "lamp", follow_up="كيف أوصل له؟"),
    Case("أهلا، كيف حالك؟", "ar", None),
    Case("شكرا لك", "ar", None),
]


def says(text: str, word: str) -> bool:
    """`word` as a direction: a whole word, and not "right now" / "right away"."""
    if not word.isascii():
        return word in text
    return re.search(rf"\b{word}\b(?! now| away)", text.lower()) is not None


def which(text: str) -> str | None:
    t = text.lower()
    for name, (words, *_rest) in ROOM.items():
        if any(w in t for w in words):
            return name
    return None


class ScriptedRoom:
    """`find_object` answered from ROOM; remembers what it was asked for."""

    def __init__(self) -> None:
        self.asked: list[str] = []

    async def find(
        self,
        phrase: str,
        since_minutes: float | None = None,
        phrase_en: str | None = None,
        from_device: str | None = None,
        describe: Description | None = None,
    ) -> FindResult:
        name = which(f"{phrase_en or ''} {phrase}")
        self.asked.append(name or (phrase_en or phrase))
        if name is None:
            return FindResult(
                phrase, "not_found", f"Looked through the memory and did not see a {phrase_en or phrase}."
            )
        _words, direction, seen, rough = ROOM[name]
        if rough and direction:
            direction += " (rough: the phone lost track of its position after seeing it, so this may be off)"
        sighting = Sighting(30, "phone-a", "k1", 0.8, seen=seen, directions=direction, rough=rough)
        message = f"Seen {seen}." + ("" if direction else " It was in an earlier session, so it can't be pointed to.")
        return FindResult(phrase, "found", message, [sighting], phrase_en=name)


async def ask(llm: ChatLLM, questions: list[str]) -> tuple[list[dict[str, Any]], ScriptedRoom, list[float]]:
    room = ScriptedRoom()
    answers: list[dict[str, Any]] = []
    seconds: list[float] = []
    sent: list[dict[str, Any]] = []

    async def send(event: Any) -> None:
        if isinstance(event, dict):
            sent.append(event)

    session = AskSession(llm, room, send, mode="text")
    for q in questions:
        sent.clear()
        if isinstance(llm, ClaudeClient):
            llm.last_usage = {}
        start = time.perf_counter()
        await session.ask(q)
        await asyncio.wait_for(session.wait(), 180)
        seconds.append(time.perf_counter() - start)
        done = next((e for e in sent if e["type"] == "done"), {"text": ""})
        tools = [e for e in sent if e["type"] == "tool"]
        answers.append({"text": done.get("text", ""), "tools": [t.get("phrase") for t in tools]})
    return answers, room, seconds


def score(case: Case, answer: dict[str, Any], asked: list[str]) -> dict[str, Any]:
    text = answer["text"]
    searched = bool(answer["tools"])
    tool_ok = searched == (case.obj is not None)
    object_ok = case.obj is None or (bool(asked) and asked[-1] == case.obj) or (case.obj not in ROOM and bool(asked))
    lang_ok = bool(text) and answer_language(text) == case.lang
    side_ok: bool | None = None
    if case.obj in EXPECTED_SIDE:
        words = SIDE_WORDS[case.lang]
        said = {side for side, ws in words.items() if any(says(text, w) for w in ws)}
        side_ok = EXPECTED_SIDE[case.obj] in said and not (said - {EXPECTED_SIDE[case.obj]} - {"ahead"})
    invented: bool | None = None
    if case.obj is not None and (case.obj not in ROOM or ROOM[case.obj][1] is None):
        words = SIDE_WORDS[case.lang]
        invented = any(says(text, w) for side in ("left", "right", "behind") for w in words[side])
    return {"tool_ok": tool_ok, "object_ok": object_ok, "lang_ok": lang_ok, "side_ok": side_ok, "invented": invented}


# US$ per million tokens: input, output, cache read, cache write (5-minute TTL, 1.25 x input)
PRICES = {"input": 2.0, "output": 10.0, "cache_read": 0.10, "cache_write": 2.50}  # Claude Sonnet 5.5
MODEL_PRICES = {
    "claude-sonnet-5-5": PRICES,
    "claude-haiku-5-5": {"input": 0.10, "output": 0.50, "cache_read": 0.01, "cache_write": 0.125},
}


class Metered(ClaudeClient):
    """ClaudeClient that adds up every call's usage (one question can take two calls: search, then answer)."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.total: dict[str, int] = dict.fromkeys(PRICES, 0)

    async def stream(self, *args: Any, **kwargs: Any) -> Any:
        async for event in super().stream(*args, **kwargs):
            yield event
        for k, v in self.last_usage.items():
            self.total[k] += v


async def run(url: str, model: str, repeats: int, provider: str = "local") -> dict[str, Any]:
    llm: ChatLLM
    if provider == "anthropic":
        settings = get_settings()
        key = settings.anthropic_api_key.get_secret_value() if settings.anthropic_api_key else ""
        llm = Metered(key, model, settings.llm_max_tokens, 180)
        url = "anthropic"
    else:
        llm = LLMClient(url, model, timeout_s=180)
    if not await llm.health():
        raise SystemExit(f"no LLM at {url}")
    rows: list[dict[str, Any]] = []
    for r in range(repeats):
        for case in CASES:
            questions = [case.question] + ([case.follow_up] if case.follow_up else [])
            answers, room, seconds = await ask(llm, questions)
            for i, (q, a, s) in enumerate(zip(questions, answers, seconds, strict=True)):
                c = case if i == 0 else Case(q, case.lang, case.obj)
                rows.append(
                    {
                        "repeat": r,
                        "question": q,
                        "lang": case.lang,
                        "answer": a["text"],
                        "tools": a["tools"],
                        "seconds": round(s, 2),
                        **score(c, a, room.asked),
                    }
                )
            print(f"{case.question[:40]:40s} {rows[-1]['seconds']:5.1f} s  {rows[-1]['answer'][:90]!r}", flush=True)

    def share(key: str) -> float:
        vals = [r[key] for r in rows if r[key] is not None]
        return sum(bool(v) for v in vals) / len(vals) if vals else float("nan")

    summary = {
        "tool_ok": share("tool_ok"),
        "object_ok": share("object_ok"),
        "lang_ok": share("lang_ok"),
        "side_ok": share("side_ok"),
        "invented_direction": share("invented"),
        "seconds_median": statistics.median(r["seconds"] for r in rows),
        "seconds_p90": sorted(r["seconds"] for r in rows)[int(0.9 * (len(rows) - 1))],
        "answers": float(len(rows)),
    }
    if isinstance(llm, Metered):
        summary |= {f"tokens_{k}": float(v) for k, v in llm.total.items()}
        prices = MODEL_PRICES.get(model, PRICES)
        summary["usd"] = sum(llm.total[k] * prices[k] for k in prices) / 1e6
        summary["usd_per_answer"] = summary["usd"] / len(rows)
    return {"model": model, "url": url, "summary": summary, "rows": rows}


def write_report(result: dict[str, Any]) -> Path:
    REPORTS.mkdir(parents=True, exist_ok=True)
    path = REPORTS / f"{result['model']}.md"
    lines = [f"# Ask answers: {result['model']}", "", "```json", json.dumps(result["summary"], indent=2), "```", ""]
    lines += ["| Question | Tools | OK | Answer | s |", "| --- | --- | --- | --- | ---: |"]
    for r in result["rows"]:
        flags = (
            "".join(ch if ok else "✗" for ch, ok in (("T", r["tool_ok"]), ("O", r["object_ok"]), ("L", r["lang_ok"])))
            + ("" if r["side_ok"] in (None, True) else " side✗")
            + (" invented✗" if r["invented"] else "")
        )
        answer = r["answer"].replace("|", "/").replace("\n", " ")
        lines.append(f"| {r['question']} | {', '.join(map(str, r['tools']))} | {flags} | {answer} | {r['seconds']} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    settings = get_settings()
    p.add_argument("--url", default=settings.llm_url)
    p.add_argument("--model", help="default: LLM_MODEL, or ANTHROPIC_MODEL with --provider anthropic")
    p.add_argument("--provider", choices=["local", "anthropic"], default="local")
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--mlflow", action="store_true", help=f"log to MLflow experiment {EXPERIMENT}")
    args = p.parse_args(argv)
    args.model = args.model or (settings.anthropic_model if args.provider == "anthropic" else settings.llm_model)
    result = asyncio.run(run(args.url, args.model, args.repeats, args.provider))
    print(json.dumps(result["summary"], indent=2))
    print(f"answers: {write_report(result)}")
    if args.mlflow:
        from utilities.experiment import log_metrics, log_params, start_run

        with start_run(EXPERIMENT, run_name=args.model):
            log_params({"model": args.model, "url": args.url, "repeats": args.repeats, "cases": len(CASES)})
            log_metrics({k: v for k, v in result["summary"].items() if v == v})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
