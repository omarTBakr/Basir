"""Score a recorded guided test walk (docs/40) against its script.

A recording made with a guided walk holds marks.jsonl (one line per step the phone moved to), questions.jsonl
(every Ask question while recording) and guide.jsonl (every guidance event). Each step's window runs from its mark to
the next one; questions and guidance events fall into the step whose window holds their wall-clock time.

- ``ask`` step: was a question asked, was the step's object found, how long the answer took, was it rough.
- ``follow`` step: the guidance events of the window through `score_events`: found or not, seconds to found, and the
  exact-heading error against the camera.
- Overall: the share of ask steps found, follow steps found, and the heading gate over every camera check.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from basir.guidance.scoring import gate, score_events
from basir.ingest.walks import Walk, WalkStep


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except ValueError:  # a line cut short by a crash: skip it
            continue
        if isinstance(item, dict):
            out.append(item)
    return out


def _same_object(expected: str, looked_for: str) -> bool:
    a, b = expected.lower().strip(), looked_for.lower().strip()
    return bool(a and b) and (a in b or b in a)


def _lookups(question: dict[str, Any]) -> list[dict[str, Any]]:
    """The find_object calls of one question: what was looked for and what came back."""
    out = []
    for tool in question.get("tools") or []:
        if tool.get("name") != "find_object":
            continue
        result = tool.get("result") or {}
        out.append(
            {
                "phrase": str(result.get("phrase") or ""),
                "phrase_en": str(result.get("phrase_en") or ""),
                "status": result.get("status"),
                "best": result.get("best") or {},
            }
        )
    return out


def _windows(marks: list[dict[str, Any]]) -> dict[str, tuple[float, float]]:
    """step id -> (start, end) wall clock; a step reached twice keeps its last visit."""
    steps = sorted((m for m in marks if m.get("kind") not in ("start", "end")), key=lambda m: float(m["t_wall"]))
    ends = [float(m["t_wall"]) for m in sorted(marks, key=lambda m: float(m["t_wall"]))]
    out = {}
    for m in steps:
        start = float(m["t_wall"])
        later = [t for t in ends if t > start]
        out[str(m["step"])] = (start, min(later) if later else float("inf"))
    return out


def _within(items: list[dict[str, Any]], key: str, window: tuple[float, float]) -> list[dict[str, Any]]:
    return [i for i in items if isinstance(i.get(key), int | float) and window[0] <= float(i[key]) < window[1]]


def _score_ask(step: WalkStep, questions: list[dict[str, Any]]) -> dict[str, Any]:
    object_ = step.object or ""
    looked = [lk for q in questions for lk in _lookups(q)]
    right = [lk for lk in looked if _same_object(object_, lk["phrase_en"]) or _same_object(object_, lk["phrase"])]
    found = [lk for lk in right if lk["status"] == "found"]
    best = found[0]["best"] if found else {}
    answered = [q for q in questions if isinstance(q.get("total_s"), int | float)]
    return {
        "asked": len(questions),
        "heard": [q.get("question") for q in questions],
        "looked_for": [lk["phrase_en"] or lk["phrase"] for lk in looked],
        "right_object": bool(right),
        "found": bool(found),
        "answer_s": round(float(answered[-1]["total_s"]), 2) if answered else None,
        "rough": bool(best.get("rough")) if found else None,
        "directions": best.get("directions") if found else None,
        "position": best.get("position") if found else None,
    }


def _score_follow(step: WalkStep, questions: list[dict[str, Any]], events: list[dict[str, Any]]) -> dict[str, Any]:
    scored = score_events(events)
    mine = [q for q in scored["questions"] if q["phrase"] and _same_object(step.object or "", str(q["phrase"]))]
    chosen = mine or scored["questions"]
    return {
        "asked": len(questions),
        "guided": bool(chosen),
        "found": any(q["found"] for q in chosen),
        "seconds_to_found": next((q["seconds_to_found"] for q in chosen if q["found"]), None),
        "heading": scored["overall"],
    }


def score_walk(root: Path, walk: Walk | None) -> dict[str, Any]:
    """Score the recording folder `root` against `walk` (None: score what was marked, without expectations)."""
    marks = read_jsonl(root / "marks.jsonl")
    questions = read_jsonl(root / "questions.jsonl")
    events = read_jsonl(root / "guide.jsonl")
    windows = _windows(marks)
    steps = walk.steps if walk is not None else []
    rows = []
    for step in steps:
        row: dict[str, Any] = {"step": step.id, "kind": step.kind, "object": step.object}
        window = windows.get(step.id)
        if window is None:
            rows.append(row | {"reached": False})
            continue
        row |= {"reached": True, "seconds": None if window[1] == float("inf") else round(window[1] - window[0], 1)}
        mine = _within(questions, "started_at", window)
        if step.kind == "ask":
            row |= _score_ask(step, mine)
        elif step.kind == "follow":
            row |= _score_follow(step, mine, _within(events, "wall", window))
        rows.append(row)
    asks = [r for r in rows if r["kind"] == "ask" and r["reached"]]
    follows = [r for r in rows if r["kind"] == "follow" and r["reached"]]
    heading = score_events(events)["overall"]
    overall: dict[str, Any] = {
        "steps": len(steps),
        "reached": sum(1 for r in rows if r["reached"]),
        "ask_steps": len(asks),
        "ask_found": sum(1 for r in asks if r.get("found")),
        "ask_found_rate": round(sum(1 for r in asks if r.get("found")) / len(asks), 3) if asks else None,
        "follow_steps": len(follows),
        "follow_found": sum(1 for r in follows if r.get("found")),
        "questions": len(questions),
        "heading": heading,
        "heading_gate": gate(heading),
    }
    return {"recording": str(root), "walk": walk.name if walk else None, "steps": rows, "overall": overall}


def draft_labels(scored: dict[str, Any]) -> list[dict[str, Any]]:
    """What each ask step found, for the user to confirm by eye (`correct: null` until they do)."""
    return [
        {
            "step": r["step"],
            "object": r["object"],
            "heard": r.get("heard"),
            "looked_for": r.get("looked_for"),
            "found": r.get("found"),
            "directions": r.get("directions"),
            "correct": None,
        }
        for r in scored["steps"]
        if r["kind"] == "ask" and r["reached"]
    ]


def report_markdown(scored: dict[str, Any]) -> str:
    o = scored["overall"]
    lines = [
        f"# Guided walk: {scored['walk'] or 'unknown'}",
        "",
        f"Recording: `{scored['recording']}`",
        "",
        f"- Steps reached: {o['reached']} / {o['steps']}",
        f"- Ask steps found: {o['ask_found']} / {o['ask_steps']}",
        f"- Follow steps found: {o['follow_found']} / {o['follow_steps']}",
        f"- Questions asked while recording: {o['questions']}",
    ]
    h = o["heading"]
    if h.get("checks"):
        verdict = {True: "PASS", False: "FAIL", None: "no checks"}[o["heading_gate"]]
        lines.append(
            f"- Exact heading: median {h['error_median_deg']:.1f}°, 95 % {h['error_p95_deg']:.1f}°"
            f" over {int(h['checks'])} camera checks: **{verdict}**"
        )
    else:
        lines.append("- Exact heading: no camera checks in this recording")
    lines += ["", "| step | kind | object | reached | found | answer s | notes |", "|---|---|---|---|---|---|---|"]
    for r in scored["steps"]:
        notes = ""
        if r["kind"] == "ask" and r["reached"]:
            notes = f"heard {r['heard']!r}; looked for {r['looked_for']!r}" + (" (rough)" if r.get("rough") else "")
        elif r["kind"] == "follow" and r["reached"]:
            notes = f"to found {r.get('seconds_to_found')} s" if r.get("found") else "not found"
        found = "" if r.get("found") is None else ("yes" if r["found"] else "no")
        lines.append(
            f"| {r['step']} | {r['kind']} | {r['object'] or ''} | {'yes' if r['reached'] else 'no'} | {found}"
            f" | {r.get('answer_s') or ''} | {notes} |"
        )
    return "\n".join(lines) + "\n"
