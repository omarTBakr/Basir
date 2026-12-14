"""Client for the Ask LLM on Claude (the Anthropic API), with the same surface as `LLMClient`.

`AskSession` builds OpenAI-shaped messages for llama.cpp; `ClaudeClient` turns them into a Messages API request
and the streamed answer back into the same `TextDelta`, `ToolCall` and `Finished`, so the session does not know
which LLM answered. Text goes out (the conversation, the system prompts with the names Basir knows, and tool
results); pictures, faces, audio and positions never do: the picture check stays on the local Gemma (docs/24,
"What goes to the cloud").

- Thinking off, at effort `low` (the same latency choice as Gemma's `enable_thinking: false`): Claude Sonnet 5.5
  takes `between_tools` (its way of saying off), Claude Haiku 5.5 takes `disabled` and refuses `between_tools`.
- Forced search: `tool_choice` "required" is refused by Sonnet 5.5, so it becomes `auto` plus a system line that
  names `find_object` (the locating trigger, `basir.ask.session`). Claude often writes a line before the call
  ("I'll check where the lamp was last seen."), which ran into the answer with no space and was spoken on top of
  the session's own "looking" filler; on a forced round the text is held back and dropped if a tool call follows.
- The assistant turn that called a tool is sent back as the exact content blocks Claude returned (thinking blocks
  must come back unchanged), remembered by tool-call id.
- Caching: the system prompt and the tool list are one stable prefix with a cache breakpoint.
- Refusals: the server-side fallback (`fallbacks="default"`) re-runs a declined request on another model; Haiku has
  no server-side fallback, so it goes without.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
import json
import logging
from typing import Any

import anthropic
from anthropic.types.beta import BetaRawContentBlockDeltaEvent, BetaTextDelta, BetaToolUseBlock

from basir.ask.llm import Finished, LLMError, StreamEvent, TextDelta, ToolCall

logger = logging.getLogger("basir.ask.claude")

FALLBACK_BETA = "server-side-fallback-2026-07-01"
FORCE_TOOL = (
    "Before you answer this question, call the {name} tool straight away, without writing anything first."
    " Do not answer from memory."
)
_REASONS = {"end_turn": "stop", "stop_sequence": "stop", "max_tokens": "length", "tool_use": "tool_calls"}
_KEEP_TURNS = 64  # assistant turns remembered for replay (one conversation needs a handful)


def thinking_off(model: str) -> dict[str, str]:
    """The `thinking` setting that turns thinking off on *model*."""
    return {"type": "disabled"} if model.startswith("claude-haiku") else {"type": "between_tools"}


def has_fallback(model: str) -> bool:
    """Whether *model* takes the server-side refusal fallback (Haiku does not)."""
    return not model.startswith("claude-haiku")


def to_claude_tools(tools: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    """OpenAI function tools → Messages API tools; the last one carries the cache breakpoint."""
    out: list[dict[str, Any]] = []
    for tool in tools or []:
        fn = tool.get("function", tool)
        schema = {**fn.get("parameters", {"type": "object", "properties": {}})}
        out.append({"name": fn["name"], "description": fn.get("description", ""), "input_schema": schema})
    if out:
        out[-1]["cache_control"] = {"type": "ephemeral"}
    return out


class ClaudeClient:
    def __init__(
        self,
        api_key: str,
        model: str = "claude-haiku-5-5",
        max_tokens: int = 400,
        timeout_s: float = 15.0,
        effort: str = "low",
        client: Any = None,
        max_retries: int = 1,
    ) -> None:
        self.model = model
        self.max_tokens = max_tokens
        self.effort = effort
        self._has_key = bool(api_key)
        self._client = client or anthropic.AsyncAnthropic(api_key=api_key, timeout=timeout_s, max_retries=max_retries)
        self._turns: dict[str, list[Any]] = {}  # first tool-call id → that assistant turn's content blocks
        self.last_usage: dict[str, int] = {}

    async def health(self) -> bool:
        """True when a key is set (no paid call)."""
        return self._has_key

    def convert(
        self, messages: list[dict[str, Any]], force_tool: str | None = None
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """(system blocks, messages) for the Messages API."""
        system_text = [m["content"] for m in messages if m["role"] == "system" and m.get("content")]
        system: list[dict[str, Any]] = [{"type": "text", "text": "\n\n".join(system_text)}] if system_text else []
        if system:
            system[-1]["cache_control"] = {"type": "ephemeral"}
        out: list[dict[str, Any]] = []
        for m in messages:
            role = m["role"]
            if role == "system":
                continue
            if role == "tool":
                block = {"type": "tool_result", "tool_use_id": m["tool_call_id"], "content": m.get("content") or ""}
                if out and out[-1]["role"] == "user" and isinstance(out[-1]["content"], list):
                    out[-1]["content"].append(block)
                else:
                    out.append({"role": "user", "content": [block]})
            elif role == "assistant" and m.get("tool_calls"):
                first = m["tool_calls"][0]["id"]
                content = self._turns.get(first)
                if content is None:  # not ours (an earlier provider): rebuild text + tool_use blocks
                    content = ([{"type": "text", "text": m["content"]}] if m.get("content") else []) + [
                        {
                            "type": "tool_use",
                            "id": c["id"],
                            "name": c["function"]["name"],
                            "input": json.loads(c["function"].get("arguments") or "{}"),
                        }
                        for c in m["tool_calls"]
                    ]
                out.append({"role": "assistant", "content": content})
            else:
                out.append({"role": role, "content": m.get("content") or ""})
        if force_tool and out and out[-1]["role"] == "user":
            out.append({"role": "system", "content": FORCE_TOOL.format(name=force_tool)})
        return system, out

    def request(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None, tool_choice: str = "auto"
    ) -> dict[str, Any]:
        claude_tools = to_claude_tools(tools)
        force = claude_tools[0]["name"] if tool_choice == "required" and claude_tools else None
        system, msgs = self.convert(messages, force)
        body: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": msgs,
            "thinking": thinking_off(self.model),
            "output_config": {"effort": self.effort},
        }
        if has_fallback(self.model):
            body |= {"betas": [FALLBACK_BETA], "fallbacks": "default"}
        if system:
            body["system"] = system
        if claude_tools:
            body["tools"] = claude_tools
            body["tool_choice"] = {"type": "auto"}
        return body

    async def stream(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None, tool_choice: str = "auto"
    ) -> AsyncIterator[StreamEvent]:
        """The answer, as `TextDelta`s, then any `ToolCall`s, then one `Finished`."""
        forced = tool_choice == "required" and bool(tools)
        held: list[str] = []  # a forced round's text: a preamble to drop if the tool call follows
        try:
            async with self._client.beta.messages.stream(**self.request(messages, tools, tool_choice)) as stream:
                async for event in stream:
                    if isinstance(event, BetaRawContentBlockDeltaEvent) and isinstance(event.delta, BetaTextDelta):
                        if forced:
                            held.append(event.delta.text)
                        else:
                            yield TextDelta(event.delta.text)
                final = await stream.get_final_message()
        except anthropic.APIConnectionError as e:
            raise LLMError(f"Anthropic API not reachable: {e}") from e
        except anthropic.APIStatusError as e:
            raise LLMError(f"Anthropic API answered {e.status_code}: {e.message}"[:300]) from e
        usage = final.usage
        self.last_usage = {
            "input": usage.input_tokens or 0,
            "output": usage.output_tokens or 0,
            "cache_read": usage.cache_read_input_tokens or 0,
            "cache_write": usage.cache_creation_input_tokens or 0,
        }
        if final.stop_reason == "refusal":
            logger.warning("Claude declined the question (%s)", getattr(final.stop_details, "category", None))
            yield Finished("stop")
            return
        calls = [b for b in final.content if isinstance(b, BetaToolUseBlock)]
        if held and not calls:  # it answered without searching after all: the text is the answer
            yield TextDelta("".join(held))
        if calls:
            self._turns[calls[0].id] = [b.model_dump(exclude_none=True) for b in final.content]
            while len(self._turns) > _KEEP_TURNS:
                self._turns.pop(next(iter(self._turns)))
        for b in calls:
            yield ToolCall(b.id, b.name, json.dumps(b.input, ensure_ascii=False))
        yield Finished("tool_calls" if calls else _REASONS.get(final.stop_reason or "", "stop"))
