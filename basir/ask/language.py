"""Arabic or English: which one a text is in, and the line that makes the model answer in it.

Ported from notebookllm-minus (`answer_language.py`, `voice/sentences.py`). There, after ten
English turns gemma3:4b answered an Arabic question in English four times out of four, with
either language's system prompt. A line naming the language placed right before the answer
fixed it (0 of 4); the same line in the system prompt did not. So `with_answer_line` puts it
at the end of the user's message, the last thing the model reads.
"""

from __future__ import annotations

import re

LANGS = ("ar", "en")

_ARABIC = re.compile(r"[؀-ۿݐ-ݿࢠ-ࣿ]")
_LATIN = re.compile(r"[A-Za-z]")
_ACCENTED = re.compile(r"[À-ɏ]")

ANSWER_LINE = {
    "ar": "أجب باللغة العربية.",
    "en": "Answer in English.",
}


def answer_language(text: str) -> str | None:
    """`"ar"` or `"en"` when *text* is plainly one of them, else None (other Latin languages, empty)."""
    arabic, latin = len(_ARABIC.findall(text or "")), len(_LATIN.findall(text or ""))
    if arabic and arabic >= latin:
        return "ar"
    if latin and not _ACCENTED.search(text):
        return "en"
    return None


def script_lang(text: str) -> str:
    """`"ar"` or `"en"` for a sentence about to be spoken, by the script most of its letters use.

    Picks the voice: tiny-voca (Arabic) cannot read Latin script at all.
    """
    return "ar" if _ARABIC.search(text) and len(_ARABIC.findall(text)) >= len(_LATIN.findall(text)) else "en"


def pick_lang(text: str, hint: str | None, default: str = "en") -> str:
    """The turn's language: an explicit or detected *hint* (Whisper's), else the text's script, else *default*."""
    if hint in LANGS:
        return hint
    return answer_language(text) or (default if default in LANGS else "en")


def with_answer_line(question: str, lang: str) -> str:
    """*question* followed by the line naming the answer's language."""
    return f"{question}\n\n{ANSWER_LINE.get(lang, ANSWER_LINE['en'])}"
