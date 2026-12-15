"""The picture check: a vision model looks at the top candidate crops and picks the one asked for.

Docs/30: the crops go as one image, side by side and numbered. Docs/58: with `llm_provider=anthropic` the check runs
on Claude (`ClaudeReranker`) and the local Gemma is no longer needed; `Reranker` keeps the llama.cpp path for
`llm_provider=local`.
"""

from __future__ import annotations

import asyncio
import base64
from dataclasses import dataclass
import json
import logging
import math
import re
import time
from typing import Any

import anthropic
import cv2
import httpx
import numpy as np

from basir.ask.claude import thinking_off
from basir.prompts import fill, served
from utilities.tracing import Prompt

logger = logging.getLogger("basir.query.rerank")

LABEL_H = 28  # the strip above each tile with its number


def montage(crops: list[np.ndarray], side: int = 224) -> np.ndarray:
    """The crops on one row, each centred on a `side` x `side` tile under its number (1, 2, …)."""
    tiles = []
    for i, c in enumerate(crops, start=1):
        tile = np.full((side + LABEL_H, side, 3), 255, np.uint8)
        h, w = c.shape[:2]
        scale = min(side / h, side / w)
        c = cv2.resize(c, (max(1, round(w * scale)), max(1, round(h * scale))))
        h, w = c.shape[:2]
        y, x = LABEL_H + (side - h) // 2, (side - w) // 2
        tile[y : y + h, x : x + w] = c
        cv2.putText(tile, str(i), (side // 2 - 8, LABEL_H - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
        tiles.append(tile)
        tiles.append(np.full((side + LABEL_H, 6, 3), 255, np.uint8))
    return np.hstack(tiles[:-1]) if tiles else np.zeros((side, side, 3), np.uint8)


_JSON = re.compile(r"\{.*?\}", re.DOTALL)


def parse_pick(text: str, count: int) -> tuple[int | None, str]:
    """The model's pick (1-based, within 1..count) and reason; (None, reason) for none, bad or out-of-range picks."""
    match = _JSON.search(text or "")
    if not match:
        return None, ""
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None, ""
    if not isinstance(data, dict):
        return None, ""
    why = str(data.get("why") or "")[:200]
    pick = data.get("pick")
    if isinstance(pick, str) and pick.strip().isdigit():
        pick = int(pick)
    if isinstance(pick, bool) or not isinstance(pick, int) or not 1 <= pick <= count:
        return None, why
    return pick, why


@dataclass
class Verdict:
    outcome: str  # "pick", "none", "timeout" or "error"
    pick: int | None = None  # 0-based index into the crops
    why: str = ""
    seconds: float = 0.0


class Reranker:
    """Asks the local Gemma (llama.cpp, OpenAI-compatible, vision projector loaded) to pick a crop."""

    name = "gemma"

    def __init__(
        self,
        base_url: str,
        model: str,
        top: int = 4,
        side: int = 160,
        timeout_s: float = 1.5,
        transport: httpx.AsyncBaseTransport | None = None,
        margin: float = math.inf,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.top = top
        self.side = side
        self.timeout_s = timeout_s
        self._transport = transport
        self.margin = margin  # check only when the best two distinct candidates score closer than this

    def montage_jpeg(self, crops: list[np.ndarray]) -> bytes:
        ok, image = cv2.imencode(".jpg", montage(crops, self.side), [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ok:
            raise ValueError("could not encode the montage")
        return image.tobytes()

    def request_body(self, crops: list[np.ndarray], description: str, prompt: Prompt | None = None) -> dict:
        url = "data:image/jpeg;base64," + base64.b64encode(self.montage_jpeg(crops)).decode()
        return {
            "model": self.model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": url}},
                        {
                            "type": "text",
                            "text": fill(prompt or served("picture-check"), n=len(crops), description=description),
                        },
                    ],
                }
            ],
            "max_tokens": 48,
            "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": False},
        }

    async def warm(self, timeout_s: float = 60.0) -> Verdict:
        """One tiny check at start-up, so the first real one does not pay the projector's first run."""
        cold, self.timeout_s = self.timeout_s, timeout_s
        try:
            verdict = await self.choose([np.zeros((32, 32, 3), np.uint8)] * 2, "black square")
        finally:
            self.timeout_s = cold
        logger.info("picture check warm in %.2f s (%s)", verdict.seconds, verdict.outcome)
        return verdict

    async def ask(self, crops: list[np.ndarray], description: str, prompt: Prompt) -> str:
        """The model's raw answer for these crops."""
        body = self.request_body(crops, description, prompt)
        async with httpx.AsyncClient(
            base_url=self.base_url, transport=self._transport, timeout=self.timeout_s
        ) as client:
            response = await client.post("/v1/chat/completions", json=body)
            response.raise_for_status()
            return response.json()["choices"][0]["message"].get("content") or ""

    async def choose(self, crops: list[np.ndarray], description: str) -> Verdict:
        """Which crop is the described object; never raises (a failure keeps the hybrid ranking)."""
        start = time.perf_counter()
        try:
            prompt = await asyncio.to_thread(served, "picture-check")  # Langfuse's version (cached), or the code's
            text = await asyncio.wait_for(self.ask(crops[: self.top], description, prompt), self.timeout_s)
        except (TimeoutError, httpx.TimeoutException):
            return Verdict("timeout", seconds=time.perf_counter() - start)
        except Exception as e:
            logger.warning("picture check failed: %s", e)
            return Verdict("error", seconds=time.perf_counter() - start)
        pick, why = parse_pick(text, min(len(crops), self.top))
        seconds = time.perf_counter() - start
        if pick is None:
            return Verdict("none", why=why, seconds=seconds)
        return Verdict("pick", pick=pick - 1, why=why, seconds=seconds)


class ClaudeReranker(Reranker):
    """The same check on Claude (docs/58): the numbered montage as an image block, the same prompt and answer."""

    name = "claude"

    def __init__(
        self,
        api_key: str,
        model: str = "claude-haiku-5-5",
        top: int = 4,
        side: int = 160,
        timeout_s: float = 4.0,
        margin: float = math.inf,
        client: Any = None,
    ) -> None:
        super().__init__("", model, top=top, side=side, timeout_s=timeout_s, margin=margin)
        self._client = client or anthropic.AsyncAnthropic(api_key=api_key, timeout=timeout_s, max_retries=0)

    async def warm(self, timeout_s: float = 60.0) -> Verdict:
        """Nothing to warm: no projector, no local model."""
        return Verdict("none")

    def message(self, crops: list[np.ndarray], description: str, prompt: Prompt) -> dict[str, Any]:
        image = base64.b64encode(self.montage_jpeg(crops)).decode()
        return {
            "model": self.model,
            "max_tokens": 64,
            "thinking": thinking_off(self.model),
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": image}},
                        {"type": "text", "text": fill(prompt, n=len(crops), description=description)},
                    ],
                }
            ],
        }

    async def ask(self, crops: list[np.ndarray], description: str, prompt: Prompt) -> str:
        response = await self._client.messages.create(**self.message(crops, description, prompt))
        return "".join(getattr(b, "text", "") for b in response.content)


def reranker_from(settings: Any) -> Reranker | None:
    """The picture check from the settings, or None when it is off (docs/58: on Claude with `anthropic`)."""
    if not settings.query_rerank:
        return None
    if settings.llm_provider == "anthropic":
        key = settings.anthropic_api_key.get_secret_value() if settings.anthropic_api_key else ""
        return ClaudeReranker(
            key,
            settings.anthropic_model,
            top=settings.query_rerank_top,
            side=settings.query_rerank_side,
            timeout_s=settings.query_rerank_cloud_timeout_s,
            margin=settings.query_rerank_margin,
        )
    return Reranker(
        settings.llm_url,
        settings.llm_model,
        top=settings.query_rerank_top,
        side=settings.query_rerank_side,
        timeout_s=settings.query_rerank_timeout_s,
        margin=settings.query_rerank_margin,
    )
