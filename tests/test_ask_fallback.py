"""When Claude fails, the local model answers (basir/ask/fallback.py, docs/47)."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

import pytest

from basir.ask import ClaudeClient, FallbackClient, LLMClient, make_llm
from basir.ask.llm import Finished, LLMError, StreamEvent, TextDelta
from utilities.config import Settings

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


class Model:
    def __init__(self, model: str, events: list[StreamEvent], fail_after: int | None = None) -> None:
        self.model = model
        self.events = events
        self.fail_after = fail_after
        self.calls = 0

    async def health(self) -> bool:
        return self.fail_after is None

    async def stream(
        self, messages: list[dict[str, Any]], tools: Any = None, tool_choice: str = "auto"
    ) -> AsyncIterator[StreamEvent]:
        self.calls += 1
        for i, event in enumerate(self.events):
            if self.fail_after == i:
                raise LLMError("Anthropic API not reachable: timed out")
            yield event
        if self.fail_after is not None and self.fail_after >= len(self.events):
            raise LLMError("Anthropic API not reachable: timed out")


async def _collect(llm: FallbackClient) -> list[StreamEvent]:
    return [e async for e in llm.stream([{"role": "user", "content": "where is my bottle?"}])]


async def test_the_cloud_answers_when_it_can() -> None:
    claude = Model("claude-haiku-5-5", [TextDelta("On the desk."), Finished("stop")])
    local = Model("gemma-4-e4b", [TextDelta("local"), Finished("stop")])
    llm = FallbackClient(claude, local)
    assert await _collect(llm) == [TextDelta("On the desk."), Finished("stop")]
    assert local.calls == 0 and llm.answered_by == "claude-haiku-5-5"


async def test_the_local_model_answers_when_the_cloud_fails_first() -> None:
    claude = Model("claude-haiku-5-5", [TextDelta("x")], fail_after=0)
    local = Model("gemma-4-e4b", [TextDelta("On the desk."), Finished("stop")])
    llm = FallbackClient(claude, local)
    assert await _collect(llm) == [TextDelta("On the desk."), Finished("stop")]
    assert llm.answered_by == "gemma-4-e4b" and await llm.health()


async def test_a_round_that_failed_half_way_is_not_said_twice() -> None:
    claude = Model("claude-haiku-5-5", [TextDelta("On the ")], fail_after=1)
    local = Model("gemma-4-e4b", [TextDelta("On the desk."), Finished("stop")])
    with pytest.raises(LLMError):
        await _collect(FallbackClient(claude, local))
    assert local.calls == 0


async def test_both_down_reaches_the_session_as_an_llm_error() -> None:
    claude = Model("claude-haiku-5-5", [], fail_after=0)
    local = Model("gemma-4-e4b", [], fail_after=0)
    with pytest.raises(LLMError):
        await _collect(FallbackClient(claude, local))


def test_make_llm_puts_the_local_model_behind_claude_only_when_asked(clean_env: pytest.MonkeyPatch) -> None:
    llm = make_llm(Settings(_env_file=None, llm_provider="anthropic", llm_fallback_local=True))
    assert isinstance(llm, FallbackClient)
    assert isinstance(llm.primary, ClaudeClient) and isinstance(llm.fallback, LLMClient)
    assert llm.fallback.timeout_s == 60.0
    alone = make_llm(Settings(_env_file=None, llm_provider="anthropic"))  # docs/58: no local model by default
    assert isinstance(alone, ClaudeClient)
