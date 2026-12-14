"""Every LLM prompt is in one registry and versioned in Langfuse (basir/prompts.py, docs/45)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import string
from types import SimpleNamespace
from typing import Any

import pytest

import basir.prompts as prompts
from basir.prompts import PROMPTS, code_text, fill, langfuse_name, served
from utilities.tracing import Prompt, get_tracer


@pytest.fixture(autouse=True)
def no_langfuse(clean_env: pytest.MonkeyPatch):
    get_tracer.cache_clear()
    yield clean_env
    get_tracer.cache_clear()


def _fields(text: str) -> set[str]:
    return {f for _, f, _, _ in string.Formatter().parse(text) if f}


def test_every_prompt_is_served_from_the_code_without_langfuse() -> None:
    for name, texts in PROMPTS.items():
        assert "en" in texts, name
        for lang, text in texts.items():
            served_prompt = served(name, lang)
            assert served_prompt.source == "code" and served_prompt.text == text
            assert served_prompt.name == langfuse_name(name, lang)
        assert served(name, "fr").text == texts["en"]  # an unknown language falls back to English
        assert len({frozenset(_fields(t)) for t in texts.values()}) == 1, f"{name}: placeholders differ by language"


def test_the_system_prompt_keeps_its_langfuse_names_and_history() -> None:
    assert langfuse_name("ask-system", "en") == "ask-system-en" and langfuse_name("ask-system", "ar") == "ask-system-ar"
    assert _fields(code_text("ask-owner-known", "ar")) == {"name"}
    assert _fields(code_text("picture-check", "en")) == {"n", "description"}


def test_a_langfuse_version_is_served_and_a_broken_one_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    served_texts = {"ask-owner-known-en": "Call the user {name}, always."}

    def fake_get_prompt(name: str, fallback: str) -> Prompt:
        text = served_texts.get(name)
        return Prompt(name, text, "langfuse", 4) if text else Prompt(name, fallback, "code")

    monkeypatch.setattr(prompts, "get_prompt", fake_get_prompt)
    prompt = served("ask-owner-known", "en")
    assert prompt.label == "ask-owner-known-en v4" and fill(prompt, name="Omar") == "Call the user Omar, always."
    served_texts["ask-owner-known-en"] = "Call the user {nickname}."  # someone broke the placeholder in the UI
    assert "Omar" in fill(served("ask-owner-known", "en"), name="Omar")  # the code's text answers instead


def _script() -> Any:
    path = Path(__file__).resolve().parent.parent / "scripts" / "langfuse_prompts.py"
    spec = importlib.util.spec_from_file_location("langfuse_prompts", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FakeLangfuse:
    def __init__(self, production: dict[str, str]) -> None:
        self.production = production
        self.created: list[dict[str, Any]] = []

    def get_prompt(self, name: str, **_: Any) -> Any:
        if name not in self.production:
            raise LookupError(name)
        return SimpleNamespace(prompt=self.production[name], version=1)

    def create_prompt(self, **kwargs: Any) -> Any:
        self.created.append(kwargs)
        return SimpleNamespace(version=2)


def test_the_push_script_pushes_only_changed_prompts(capsys: pytest.CaptureFixture[str]) -> None:
    script = _script()
    everything = {langfuse_name(n, lang): t for n, texts in PROMPTS.items() for lang, t in texts.items()}
    same = dict(everything)
    same["ask-teach-ar"] = "an older text"  # changed in the code since it was pushed
    del same["picture-check-en"]  # never pushed
    tracer = FakeLangfuse(same)
    assert script.push(tracer, dry_run=True) == 0 and tracer.created == []
    assert script.push(tracer, dry_run=False) == 0
    assert sorted(c["name"] for c in tracer.created) == ["ask-teach-ar", "picture-check-en"]
    created = {c["name"]: c for c in tracer.created}
    assert created["picture-check-en"]["prompt"] == PROMPTS["picture-check"]["en"]
    assert (
        "production" in created["ask-teach-ar"]["labels"]
        and "basir/prompts.py at" in created["ask-teach-ar"]["commit_message"]
    )
    assert len(everything) == sum(len(t) for t in PROMPTS.values())


def test_spoken_answers_never_send_a_blind_user_to_the_screen() -> None:
    """docs/46: the answer is spoken; the only mention of the screen is the rule not to mention it."""
    for lang, banned, rule in (
        ("en", ("is on the screen", "screen shows", "arrows on the screen"), "never mention the screen"),
        ("ar", ("على الشاشة", "شاشة المستخدم", "الأسهم على"), "لا تذكر أبداً الشاشة"),
    ):
        text = code_text("ask-system", lang)
        assert rule in text and not [b for b in banned if b in text], lang
        assert ("clock" if lang == "en" else "عقارب الساعة") in text
