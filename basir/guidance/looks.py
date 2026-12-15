"""Is the box in the live frame the user's object, or only something like it? (docs/58)

Guidance compares each live box with the object's stored picture (SigLIP 2, `basir.guidance.reacquire`). On the
phone's own frames one object seen from two views scores 0.79-0.97 (p5-p95), another object up to 0.84 and another of
the same kind up to 0.93 (`scripts/eval_looks.py`): no fixed cut tells "this mouse" from "a mouse". So:

- at `LOOKS_MIN` or above the box is the object, as before;
- in the unsure band (`LOOKS_UNSURE` up to `LOOKS_MIN`) Claude is shown the stored picture and the live box side by
  side and asked whether it is the same object (`SameObject`), at most once per `ASK_EVERY_S` per guidance;
- below the band it is not.

`SameObject.same` never raises: no answer (a timeout, no network, an unreadable reply) counts as "not sure", and the
box is not taken.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import re
import time
from typing import Any, Protocol

import anthropic

from basir.ask.claude import thinking_off
from basir.prompts import fill, served

logger = logging.getLogger("basir.guidance.looks")

LOOKS_UNSURE = 0.72  # SigLIP 2 cosine from which Claude is asked (the live mouse of 2026-12-15 scored 0.72-0.85)
ASK_EVERY_S = 2.0  # at most one same-object question per guidance this often
ASK_TIMEOUT_S = 3.0

_JSON = re.compile(r"\{.*?\}", re.DOTALL)


class SameObjectCheck(Protocol):
    async def same(self, stored: bytes, live: bytes, phrase: str) -> bool | None: ...


def parse_same(text: str) -> bool | None:
    """The reply's `same` as a bool; None for a missing or unreadable answer."""
    match = _JSON.search(text or "")
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    same = data.get("same") if isinstance(data, dict) else None
    return same if isinstance(same, bool) else None


def _image(jpeg: bytes) -> dict[str, Any]:
    return {
        "type": "image",
        "source": {"type": "base64", "media_type": "image/jpeg", "data": base64.b64encode(jpeg).decode()},
    }


class SameObject:
    """Claude, shown the stored picture then the live box: the same individual object?"""

    def __init__(
        self, api_key: str, model: str = "claude-haiku-5-5", timeout_s: float = ASK_TIMEOUT_S, client: Any = None
    ) -> None:
        self.model = model
        self.timeout_s = timeout_s
        self._client = client or anthropic.AsyncAnthropic(api_key=api_key, timeout=timeout_s, max_retries=0)

    def message(self, stored: bytes, live: bytes, phrase: str, prompt: Any) -> dict[str, Any]:
        return {
            "model": self.model,
            "max_tokens": 64,
            "thinking": thinking_off(self.model),
            "messages": [
                {
                    "role": "user",
                    "content": [_image(stored), _image(live), {"type": "text", "text": fill(prompt, phrase=phrase)}],
                }
            ],
        }

    async def same(self, stored: bytes, live: bytes, phrase: str) -> bool | None:
        started = time.perf_counter()
        try:
            prompt = await asyncio.to_thread(served, "same-object")
            reply = await asyncio.wait_for(
                self._client.messages.create(**self.message(stored, live, phrase, prompt)), self.timeout_s
            )
            text = "".join(getattr(b, "text", "") for b in reply.content)
        except TimeoutError:
            logger.info("same-object check %r: timeout", phrase)
            return None
        except Exception as e:
            logger.warning("same-object check %r failed: %s", phrase, e)
            return None
        verdict = parse_same(text)
        logger.info("same-object check %r: %s in %.2f s", phrase, verdict, time.perf_counter() - started)
        return verdict


def same_object_from(settings: Any) -> SameObject | None:
    """Claude's same-object check when the chat runs on Claude and it is on; None otherwise."""
    if settings.llm_provider != "anthropic" or not settings.guidance_ask_same:
        return None
    key = settings.anthropic_api_key.get_secret_value() if settings.anthropic_api_key else ""
    return SameObject(key, settings.anthropic_model) if key else None
