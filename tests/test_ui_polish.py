"""The shared design tokens and the accessibility hooks of both UIs (docs/50)."""

from __future__ import annotations

from pathlib import Path
import re

import httpx

from tests.conftest import LanServer

API = Path(__file__).resolve().parents[1] / "basir" / "api"
TOKENS = (API / "static" / "tokens.css").read_text(encoding="utf-8")
STYLE = (API / "static" / "style.css").read_text(encoding="utf-8")
PHONE_HTML = (API / "phone" / "index.html").read_text(encoding="utf-8")
PHONE_JS = (API / "phone" / "phone.js").read_text(encoding="utf-8")
STRINGS = (API / "phone" / "strings.js").read_text(encoding="utf-8")
BASE = (API / "templates" / "base.html").read_text(encoding="utf-8")


def test_one_set_of_tokens_for_both_uis() -> None:
    for token in (
        "--bg",
        "--surface",
        "--text",
        "--muted",
        "--accent",
        "--on-accent",
        "--focus",
        "--space-4",
        "--radius-lg",
        "--tap",
    ):
        assert f"{token}:" in TOKENS
    assert ':root[data-theme="dark"]' in TOKENS
    assert BASE.index("tokens.css") < BASE.index("style.css")  # tokens first, then the Console's rules
    assert '<link rel="stylesheet" href="/static/tokens.css">' in PHONE_HTML and 'data-theme="dark"' in PHONE_HTML
    for sheet in (STYLE, PHONE_HTML):
        assert "prefers-reduced-motion" in sheet and ":focus-visible" in sheet


def test_no_external_fonts_or_new_cdns() -> None:
    for sheet in (TOKENS, STYLE, PHONE_HTML):
        assert "@import" not in sheet and "fonts.googleapis" not in sheet and "https://" not in sheet


def test_the_phone_listener_serves_only_the_shared_assets(lan_server: LanServer) -> None:
    phone = httpx.Client(base_url=lan_server.phone_url, verify=False)
    assert phone.get("/static/tokens.css").status_code == 200
    assert phone.get("/static/basir-logo-dark.svg").status_code == 200
    for other in ("/static/style.css", "/static/live.js", "/static/..%2Fapp.py"):
        assert phone.get(other).status_code == 404
    assert phone.get("/static/ask/voice.js").status_code == 200  # the Ask client is still served


def test_phone_labels_follow_the_language() -> None:
    assert "[data-i18n-label]" in PHONE_JS and "[data-i18n-alt]" in PHONE_JS
    for key in set(re.findall(r'data-i18n-(?:label|alt)="([^"]+)"', PHONE_HTML)):
        assert STRINGS.count(f'"{key}":') + STRINGS.count(f" {key}:") >= 2, key  # English and Arabic


def test_the_bottom_bar_keeps_its_ids_and_words() -> None:
    for button, key in (("overlay-settings", "settings"), ("overlay-people", "people"), ("overlay-stop", "stop")):
        tag = re.search(rf'<button[^>]*id="{button}".*?</button>', PHONE_HTML, re.S)
        assert tag and f'data-i18n="{key}"' in tag.group(0) and 'aria-hidden="true"' in tag.group(0)
