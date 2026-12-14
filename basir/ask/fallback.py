"""Answer even when the cloud does not: Claude first, the local Gemma when Claude fails (docs/47).

`FallbackClient` has the `ChatLLM` surface. A round goes to the primary (Claude). If it raises `LLMError` before it has
sent anything (no connection, a timeout, a 5xx, an exhausted key), the same round goes to the fallback (the local
Gemma that already serves the picture check), so the user still gets an answer. A round that failed half-way is not
repeated: the user has already heard part of it. When both fail, the `LLMError` reaches `AskSession`, which says
`NO_LLM` out loud.

`answered_by` is the model of the last round, for the trace and the log.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
import logging
from typing import Any

from basir.ask.llm import ChatLLM, LLMError, StreamEvent

logger = logging.getLogger(__name__)


class FallbackClient:
    def __init__(self, primary: ChatLLM, fallback: ChatLLM) -> None:
        self.primary = primary
        self.fallback = fallback
        self.model = primary.model
        self.answered_by = primary.model

    async def health(self) -> bool:
        return await self.primary.health() or await self.fallback.health()

    async def stream(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None, tool_choice: str = "auto"
    ) -> AsyncIterator[StreamEvent]:
        sent = False
        try:
            async for event in self.primary.stream(messages, tools, tool_choice):
                sent = True
                yield event
            self.answered_by = self.primary.model
            return
        except LLMError as e:
            if sent:
                raise
            logger.warning("%s failed (%s); answering with %s", self.primary.model, e, self.fallback.model)
        self.answered_by = self.fallback.model
        async for event in self.fallback.stream(messages, tools, tool_choice):
            yield event
