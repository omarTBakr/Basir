"""Client for the Ask LLM: llama.cpp's OpenAI-compatible `/v1/chat/completions`, streamed.

`stream()` yields the answer as it is written (`TextDelta`) and, when the model decides to call
a tool, one `ToolCall` per call once its streamed pieces are complete. Thinking is turned off
(`enable_thinking: false` for Gemma 4's template): a spoken answer waits for every hidden
token, and notebookllm-minus measured thinking costing ten times the latency of a short reply.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass
import json
import logging
from typing import Any, Protocol

import httpx

logger = logging.getLogger("basir.ask.llm")


class LLMError(RuntimeError):
    """The LLM server is down, refused the request, or sent something that is not an answer."""


@dataclass(frozen=True)
class TextDelta:
    text: str


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: str  # JSON text, as the model wrote it


@dataclass(frozen=True)
class Finished:
    reason: str  # "stop", "length" or "tool_calls"


StreamEvent = TextDelta | ToolCall | Finished


class ChatLLM(Protocol):
    """What `AskSession` needs from an LLM: `LLMClient` (llama.cpp) or `basir.ask.claude.ClaudeClient`."""

    model: str

    async def health(self) -> bool: ...

    def stream(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None, tool_choice: str = "auto"
    ) -> AsyncIterator[StreamEvent]: ...


class LLMClient:
    def __init__(
        self,
        base_url: str,
        model: str = "gemma-4-e4b",
        max_tokens: int = 400,
        timeout_s: float = 60.0,
        temperature: float = 0.3,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.max_tokens = max_tokens
        self.timeout_s = timeout_s
        self.temperature = temperature
        self._transport = transport

    def _client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(base_url=self.base_url, transport=self._transport, timeout=self.timeout_s)

    async def health(self) -> bool:
        """True when the server is up and its model is loaded (llama.cpp answers 503 while loading)."""
        try:
            async with self._client() as client:
                response = await client.get("/health", timeout=3.0)
        except httpx.HTTPError:
            return False
        return response.status_code == 200

    def request_body(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None, tool_choice: str = "auto"
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if tools:
            body["tools"] = tools
            body["tool_choice"] = tool_choice
        return body

    async def stream(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None, tool_choice: str = "auto"
    ) -> AsyncIterator[StreamEvent]:
        """The answer, as `TextDelta`s, then any `ToolCall`s, then one `Finished`.

        `tool_choice` "required" makes the model call a tool instead of answering in text.
        """
        calls: dict[int, dict[str, str]] = {}
        reason = "stop"
        try:
            async with (
                self._client() as client,
                client.stream(
                    "POST", "/v1/chat/completions", json=self.request_body(messages, tools, tool_choice)
                ) as response,
            ):
                if response.is_error:
                    detail = (await response.aread()).decode(errors="replace")[:300]
                    raise LLMError(f"LLM answered {response.status_code}: {detail}")
                async for line in response.aiter_lines():
                    chunk = _sse_data(line)
                    if chunk is None:
                        continue
                    if chunk == "[DONE]":
                        break
                    for choice in _choices(chunk):
                        delta = choice.get("delta") or {}
                        if text := delta.get("content"):
                            yield TextDelta(text)
                        for part in delta.get("tool_calls") or []:
                            _merge_tool_call(calls, part)
                        if choice.get("finish_reason"):
                            reason = choice["finish_reason"]
        except httpx.HTTPError as e:
            raise LLMError(f"LLM server not reachable at {self.base_url}: {e}") from e
        for index in sorted(calls):
            call = calls[index]
            if call["name"]:
                yield ToolCall(call["id"] or f"call_{index}", call["name"], call["arguments"] or "{}")
        yield Finished("tool_calls" if calls else reason)


def _sse_data(line: str) -> str | None:
    line = line.strip()
    if not line.startswith("data:"):
        return None
    return line[5:].strip() or None


def _choices(data: str) -> list[dict[str, Any]]:
    try:
        payload = json.loads(data)
    except ValueError as e:
        raise LLMError(f"LLM sent a chunk that is not JSON: {data[:120]!r}") from e
    if "error" in payload:
        raise LLMError(f"LLM error: {payload['error']}")
    return payload.get("choices") or []


def _merge_tool_call(calls: dict[int, dict[str, str]], part: dict[str, Any]) -> None:
    """Tool calls arrive in pieces (id and name first, then the arguments a few characters at a time)."""
    call = calls.setdefault(int(part.get("index", 0)), {"id": "", "name": "", "arguments": ""})
    call["id"] = part.get("id") or call["id"]
    function = part.get("function") or {}
    call["name"] += function.get("name") or ""
    call["arguments"] += function.get("arguments") or ""
