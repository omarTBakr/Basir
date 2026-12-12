"""Guided test walks (docs/40): scripts the phone talks the user through while it records.

A walk is a YAML file in ``eval/walks/<name>.yaml``::

    title_en: Room walk
    title_ar: جولة في الغرفة
    steps:
      - id: pan
        kind: pan                 # calibrate | pan | walk | turn | ask | follow
        say_en: Turn slowly all the way round.
        say_ar: استدر ببطء دورة كاملة.
        min_s: 20                 # pan / walk / turn: move on by itself after this long
      - id: ask_bottle
        kind: ask
        object: water bottle      # what the step is about; scored against the answer
        say_en: Ask where your water bottle is.
        say_ar: اسأل أين زجاجة الماء.
        question_en: Where is my water bottle?
        question_ar: وين زجاجة المية؟

The phone gets the scripts over its authenticated stream socket (``{"type": "walks"}``), shows and speaks each step,
and sends ``{"type": "mark", ...}`` when it moves to one; the recorder writes those to ``marks.jsonl`` and every Ask
question to ``questions.jsonl``, so ``scripts/score_walk.py`` can score the recording against the script.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import re
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator
import yaml

from utilities.config import PROJECT_ROOT

WALKS_DIR = PROJECT_ROOT / "eval" / "walks"
WALK_NAME = re.compile(r"^[a-z0-9_-]{1,64}$")
STEP_KINDS = ("calibrate", "pan", "walk", "turn", "ask", "follow")
MARK_TEXT_MAX = 200  # characters kept from any text field of a mark


class WalkStep(BaseModel):
    id: str = Field(pattern=r"^[a-z0-9_-]{1,64}$")
    kind: Literal["calibrate", "pan", "walk", "turn", "ask", "follow"]
    say_en: str = Field(min_length=1, max_length=MARK_TEXT_MAX)
    say_ar: str = Field(min_length=1, max_length=MARK_TEXT_MAX)
    object: str | None = Field(default=None, max_length=80)
    question_en: str | None = Field(default=None, max_length=MARK_TEXT_MAX)
    question_ar: str | None = Field(default=None, max_length=MARK_TEXT_MAX)
    min_s: float | None = Field(default=None, gt=0, le=600)

    @model_validator(mode="after")
    def _object_where_needed(self) -> WalkStep:
        if self.kind in ("ask", "follow") and not self.object:
            raise ValueError(f"step {self.id!r}: an {self.kind} step needs an object")
        if self.kind == "ask" and not (self.question_en and self.question_ar):
            raise ValueError(f"step {self.id!r}: an ask step needs question_en and question_ar")
        return self


class Walk(BaseModel):
    name: str = Field(pattern=WALK_NAME.pattern)
    title_en: str
    title_ar: str
    steps: list[WalkStep] = Field(min_length=1, max_length=50)

    @model_validator(mode="after")
    def _unique_ids(self) -> Walk:
        ids = [s.id for s in self.steps]
        if len(ids) != len(set(ids)):
            raise ValueError(f"walk {self.name!r}: step ids must be unique")
        return self


def load_walk(path: Path) -> Walk:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: a walk is a mapping")
    return Walk(name=path.stem, **data)


@lru_cache(maxsize=4)
def _load_all(directory: str, stamp: tuple[tuple[str, float], ...]) -> tuple[Walk, ...]:
    return tuple(load_walk(Path(directory) / name) for name, _ in stamp)


def load_walks(directory: Path = WALKS_DIR) -> list[Walk]:
    """Every walk in `directory`, by name; reloaded when a file changes."""
    if not directory.is_dir():
        return []
    paths = sorted(p for p in directory.glob("*.yaml") if WALK_NAME.match(p.stem))
    stamp = tuple((p.name, p.stat().st_mtime) for p in paths)
    return list(_load_all(str(directory), stamp))


def find_walk(name: str, directory: Path = WALKS_DIR) -> Walk | None:
    return next((w for w in load_walks(directory) if w.name == name), None)


def clean_mark(body: dict[str, Any]) -> dict[str, Any] | None:
    """The fields of a phone's `mark` message worth keeping, or None when it is not a valid mark."""
    step, kind = body.get("step"), body.get("kind")
    if not isinstance(step, str) or not re.fullmatch(r"[a-z0-9_-]{1,64}", step):
        return None
    if kind not in (*STEP_KINDS, "start", "end"):
        return None
    out: dict[str, Any] = {"step": step, "kind": kind}
    for key in ("walk", "object", "question", "event"):
        if isinstance(body.get(key), str):
            out[key] = body[key][:MARK_TEXT_MAX]
    for key in ("index", "timestamp"):
        value = body.get(key)
        if isinstance(value, int | float) and not isinstance(value, bool):
            out[key] = value
    return out
