"""System prompts for the Ask LLM: kept here for the imports that use them; the texts live in `basir.prompts`,
the registry of every prompt Basir sends to an LLM, each versioned in Langfuse (docs/06, docs/45).
"""

from __future__ import annotations

from basir.prompts import (
    NAME_PENDING_HINT,
    OBJECT_PENDING_HINT,
    OWNER_KNOWN_PROMPT,
    OWNER_UNKNOWN_PROMPT,
    PENDING_HINT,
    PEOPLE_PROMPT,
    PROMPTS,
    SYSTEM,
    TEACH_PROMPT,
    served,
)
from utilities.tracing import Prompt

PROMPT_NAMES = {"en": "ask-system-en", "ar": "ask-system-ar"}

__all__ = [
    "NAME_PENDING_HINT",
    "OBJECT_PENDING_HINT",
    "OWNER_KNOWN_PROMPT",
    "OWNER_UNKNOWN_PROMPT",
    "PENDING_HINT",
    "PEOPLE_PROMPT",
    "PROMPTS",
    "PROMPT_NAMES",
    "SYSTEM",
    "TEACH_PROMPT",
    "served_prompt",
    "system_prompt",
]


def system_prompt(lang: str) -> str:
    """The code's text (what `scripts/langfuse_prompts.py` pushes)."""
    return SYSTEM.get(lang, SYSTEM["en"])


def served_prompt(lang: str) -> Prompt:
    """The system prompt a turn uses: Langfuse's production version, else the code's text."""
    return served("ask-system", lang if lang in SYSTEM else "en")
