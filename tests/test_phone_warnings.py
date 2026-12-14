"""The phone says and vibrates its problems, not only shows them (basir/api/phone/phone.js, docs/47)."""

from __future__ import annotations

from pathlib import Path
import re

PHONE = Path(__file__).resolve().parents[1] / "basir" / "api" / "phone"
JS = (PHONE / "phone.js").read_text(encoding="utf-8")
STRINGS = (PHONE / "strings.js").read_text(encoding="utf-8")
WARNINGS = ("say-lost", "say-back", "say-battery", "say-hot", "say-gave-up")


def test_every_warning_is_worded_in_english_and_arabic_and_has_its_own_vibration() -> None:
    for key in WARNINGS:
        # once in each language (strings.js), once in BUZZ (phone.js)
        assert len(re.findall(rf'"{key}":', STRINGS)) == 2 and len(re.findall(rf'"{key}":', JS)) == 1, key
    buzz = re.search(r"const BUZZ = \{(.*?)\};", JS, re.S)
    assert buzz is not None
    patterns = re.findall(r"\[([\d, ]+)\]", buzz.group(1))
    assert len(patterns) == len(WARNINGS) and len(set(patterns)) == len(WARNINGS), "each warning feels different"


def test_the_warnings_are_raised_where_the_problems_are_seen() -> None:
    reconnect = JS[JS.index("function reconnect()") : JS.index("// Lower the frame rate")]
    assert 'warnAloud("say-lost")' in reconnect and 'warnAloud("say-gave-up")' in reconnect
    assert 'warnAloud("say-back")' in reconnect
    health = JS[JS.index("function showHealth()") :][:1200]
    assert 'warnAloud("say-battery"' in health and 'warnAloud("say-hot")' in health


def test_a_warning_waits_for_basir_to_finish_speaking_and_respects_mute() -> None:
    assert '"basir-ask-state"' in (PHONE / "ask.js").read_text(encoding="utf-8")
    assert "pendingSay = text" in JS and 'store.get("basir-ask-muted") === "1"' in JS
