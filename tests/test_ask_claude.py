"""ClaudeClient offline: message conversion, forced search, streaming and errors against a fake SDK client."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import anthropic
from anthropic.types.beta import (
    BetaRawContentBlockDeltaEvent,
    BetaTextBlock,
    BetaTextDelta,
    BetaThinkingBlock,
    BetaToolUseBlock,
)
import httpx2 as httpx
import pytest

from basir.ask import ClaudeClient, LLMClient, make_llm
from basir.ask.claude import FORCE_TOOL, to_claude_tools
from basir.ask.llm import Finished, LLMError, TextDelta, ToolCall
from basir.ask.tools import TOOLS
from utilities.config import Settings

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def _final(content: list[Any], stop: str) -> SimpleNamespace:
    usage = SimpleNamespace(input_tokens=10, output_tokens=5, cache_read_input_tokens=7, cache_creation_input_tokens=0)
    return SimpleNamespace(content=content, stop_reason=stop, stop_details=None, usage=usage)


class FakeStream:
    def __init__(self, deltas: list[str], final: Any) -> None:
        self.events = [
            BetaRawContentBlockDeltaEvent(
                type="content_block_delta", index=0, delta=BetaTextDelta(type="text_delta", text=t)
            )
            for t in deltas
        ]
        self.final = final

    async def __aenter__(self) -> FakeStream:
        return self

    async def __aexit__(self, *exc: Any) -> None:
        return None

    def __aiter__(self) -> Any:
        async def gen() -> Any:
            for e in self.events:
                yield e

        return gen()

    async def get_final_message(self) -> Any:
        return self.final


class FakeClient:
    def __init__(self, *streams: Any) -> None:
        self.streams = list(streams)
        self.bodies: list[dict[str, Any]] = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(stream=self._stream))

    def _stream(self, **body: Any) -> Any:
        self.bodies.append(body)
        item = self.streams.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def test_tools_become_messages_api_tools_with_one_cache_breakpoint() -> None:
    tools = to_claude_tools(TOOLS)
    assert tools[0]["name"] == "find_object"
    assert tools[0]["input_schema"]["required"] == ["phrase", "phrase_en"]
    assert tools[-1]["cache_control"] == {"type": "ephemeral"}


def test_required_becomes_auto_plus_a_system_line() -> None:
    client = ClaudeClient("k", "claude-sonnet-5-5", client=FakeClient())
    body = client.request(
        [{"role": "system", "content": "S"}, {"role": "user", "content": "Where is the lamp?"}], TOOLS, "required"
    )
    assert body["tool_choice"] == {"type": "auto"}
    assert body["messages"][-1] == {"role": "system", "content": FORCE_TOOL.format(name="find_object")}
    assert body["system"][0]["text"] == "S" and body["system"][0]["cache_control"]
    assert body["thinking"] == {"type": "between_tools"}
    assert "temperature" not in body
    assert body["fallbacks"] == "default"


async def test_a_tool_turn_streams_then_replays_its_exact_blocks() -> None:
    thinking = BetaThinkingBlock(type="thinking", thinking="", signature="sig")
    call = BetaToolUseBlock(type="tool_use", id="t1", name="find_object", input={"phrase": "lamp", "phrase_en": "lamp"})
    fake = FakeClient(
        FakeStream(["Looking."], _final([thinking, BetaTextBlock(type="text", text="Looking."), call], "tool_use")),
        FakeStream(["It is ", "left."], _final([BetaTextBlock(type="text", text="It is left.")], "end_turn")),
    )
    client = ClaudeClient("k", client=fake)
    messages: list[dict[str, Any]] = [{"role": "user", "content": "Where is the lamp?"}]
    events = [e async for e in client.stream(messages, TOOLS)]
    assert events[0] == TextDelta("Looking.")
    assert events[1] == ToolCall("t1", "find_object", '{"phrase": "lamp", "phrase_en": "lamp"}')
    assert events[-1] == Finished("tool_calls")
    assert client.last_usage["cache_read"] == 7

    messages += [
        {
            "role": "assistant",
            "content": "Looking.",
            "tool_calls": [{"id": "t1", "type": "function", "function": {"name": "find_object", "arguments": "{}"}}],
        },
        {"role": "tool", "tool_call_id": "t1", "content": '{"status": "found"}'},
    ]
    events = [e async for e in client.stream(messages, TOOLS)]
    assert [e for e in events if isinstance(e, TextDelta)] == [TextDelta("It is "), TextDelta("left.")]
    assert events[-1] == Finished("stop")
    sent = fake.bodies[1]["messages"]
    assert sent[1]["role"] == "assistant" and sent[1]["content"][0]["type"] == "thinking"  # replayed unchanged
    assert sent[1]["content"][0]["signature"] == "sig"
    assert sent[2] == {
        "role": "user",
        "content": [{"type": "tool_result", "tool_use_id": "t1", "content": '{"status": "found"}'}],
    }


def test_tool_results_in_a_row_share_one_user_message() -> None:
    client = ClaudeClient("k", client=FakeClient())
    _, out = client.convert(
        [
            {"role": "user", "content": "q"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "a",
                        "type": "function",
                        "function": {"name": "find_object", "arguments": '{"phrase": "x"}'},
                    },
                    {
                        "id": "b",
                        "type": "function",
                        "function": {"name": "find_object", "arguments": '{"phrase": "y"}'},
                    },
                ],
            },
            {"role": "tool", "tool_call_id": "a", "content": "1"},
            {"role": "tool", "tool_call_id": "b", "content": "2"},
        ]
    )
    assert [b["type"] for b in out[1]["content"]] == ["tool_use", "tool_use"]  # rebuilt: not one of its own turns
    assert [b["tool_use_id"] for b in out[2]["content"]] == ["a", "b"]


async def test_api_errors_become_llm_errors() -> None:
    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    error = anthropic.BadRequestError(
        "credit balance is too low", response=httpx.Response(400, request=request), body=None
    )
    client = ClaudeClient("k", client=FakeClient(error))
    with pytest.raises(LLMError, match="400"):
        [e async for e in client.stream([{"role": "user", "content": "hi"}])]


async def test_health_needs_only_a_key() -> None:
    assert await ClaudeClient("k", client=FakeClient()).health()
    assert not await ClaudeClient("", client=FakeClient()).health()


def test_make_llm_follows_the_provider() -> None:
    settings = Settings(llm_provider="local")  # env/.env may pick anthropic
    assert isinstance(make_llm(settings), LLMClient)
    claude = settings.model_copy(update={"llm_provider": "anthropic"})
    llm = make_llm(claude.model_copy(update={"llm_fallback_local": False}))
    assert isinstance(llm, ClaudeClient) and llm.model == claude.anthropic_model


def test_claude_defaults_to_haiku_and_gives_up_sooner_than_the_local_model(clean_env: pytest.MonkeyPatch) -> None:
    """docs/46: the cheaper model by default, and a slow cloud does not leave the user waiting a minute."""
    settings = Settings(_env_file=None, llm_provider="anthropic", llm_fallback_local=False)
    assert settings.anthropic_model == "claude-haiku-5-5"
    llm = make_llm(settings)
    assert isinstance(llm, ClaudeClient) and llm.model == "claude-haiku-5-5"
    assert llm._client.timeout == 15.0 and llm._client.max_retries == 1
    assert settings.llm_timeout_s == 60.0  # the local picture check keeps its own


async def test_a_forced_rounds_preamble_is_dropped_when_the_tool_call_follows() -> None:
    call = BetaToolUseBlock(type="tool_use", id="t1", name="find_object", input={"phrase": "lamp", "phrase_en": "lamp"})
    preamble = "I'll check where the lamp was last seen."
    fake = FakeClient(FakeStream([preamble], _final([BetaTextBlock(type="text", text=preamble), call], "tool_use")))
    client = ClaudeClient("k", client=fake)
    events = [e async for e in client.stream([{"role": "user", "content": "Where is the lamp?"}], TOOLS, "required")]
    assert events == [ToolCall("t1", "find_object", '{"phrase": "lamp", "phrase_en": "lamp"}'), Finished("tool_calls")]
    assert client._turns["t1"][0]["text"] == preamble  # still replayed to Claude unchanged


async def test_a_forced_round_without_a_tool_call_still_answers() -> None:
    final = _final([BetaTextBlock(type="text", text="Hello there.")], "end_turn")
    client = ClaudeClient("k", client=FakeClient(FakeStream(["Hello ", "there."], final)))
    events = [e async for e in client.stream([{"role": "user", "content": "Where is it?"}], TOOLS, "required")]
    assert events == [TextDelta("Hello there."), Finished("stop")]


def test_haiku_turns_thinking_off_its_own_way_and_has_no_fallback() -> None:
    messages = [{"role": "user", "content": "hi"}]
    haiku = ClaudeClient("k", "claude-haiku-5-5", client=FakeClient()).request(messages, TOOLS)
    assert haiku["thinking"] == {"type": "disabled"}
    assert "fallbacks" not in haiku and "betas" not in haiku
    sonnet = ClaudeClient("k", "claude-sonnet-5-5", client=FakeClient()).request(messages, TOOLS)
    assert sonnet["thinking"] == {"type": "between_tools"} and sonnet["fallbacks"] == "default"
