"""Ask: questions by voice or text, in Arabic or English, answered by an LLM and spoken back.

    speech (Whisper)  →  AskSession  →  LLM (llama.cpp, Gemma 4) ⇄ find_object tool  →  speech (TTS)

`AskSession` owns one conversation: it turns each final transcript (or typed question) into a
turn, streams the answer's text to the client, and sends every finished sentence to the speech
service while the next is still being written. Talking over an answer interrupts it.

The `find_object` tool is the only way the LLM learns where things are. It is answered by the
Phase 1 keyframe memory (`basir.memory.locator`: pgvector + Grounding DINO + SAM 2), or by
`NoMemoryYet` when the memory is off (no database, or the stub perception model in tests).

The voice loop, sentence buffer and answer-language line are ported from notebookllm-minus
(docs/24-ask-voice.md says what came from where).
"""

from typing import Any

from basir.ask.claude import ClaudeClient
from basir.ask.fallback import FallbackClient
from basir.ask.language import LANGS, answer_language, script_lang
from basir.ask.llm import ChatLLM, LLMClient, LLMError
from basir.ask.session import AskSession
from basir.ask.speech import SpeechClient, SpeechUnavailable
from basir.ask.tools import FindResult, Locator, NoMemoryYet

__all__ = [
    "LANGS",
    "AskSession",
    "ChatLLM",
    "ClaudeClient",
    "FallbackClient",
    "FindResult",
    "LLMClient",
    "LLMError",
    "Locator",
    "NoMemoryYet",
    "SpeechClient",
    "SpeechUnavailable",
    "answer_language",
    "make_llm",
    "script_lang",
    "uses_local_llm",
]


def uses_local_llm(settings: Any) -> bool:
    """Whether the llama.cpp server is needed: the local provider, or Claude with the local fallback (docs/58)."""
    return settings.llm_provider != "anthropic" or bool(settings.llm_fallback_local)


def make_llm(settings: Any, **overrides: Any) -> ChatLLM:
    """The Ask LLM `settings.llm_provider` names: Claude (anthropic) or the local llama.cpp server.

    `overrides`: max_tokens, timeout_s (both) and temperature (llama.cpp only; the Claude client never sends it).
    Claude gets its own, shorter timeout and fewer retries: a slow cloud should not leave a blind user waiting.
    """
    max_tokens = overrides.get("max_tokens", settings.llm_max_tokens)
    if settings.llm_provider == "anthropic":
        key = settings.anthropic_api_key.get_secret_value() if settings.anthropic_api_key else ""
        timeout = overrides.get("timeout_s", settings.anthropic_timeout_s)
        claude = ClaudeClient(
            key, settings.anthropic_model, max_tokens, timeout, max_retries=settings.anthropic_max_retries
        )
        if not settings.llm_fallback_local:
            return claude
        # docs/47: when the cloud fails, the local Gemma (already up for the picture check) answers instead.
        local = LLMClient(settings.llm_url, settings.llm_model, max_tokens, settings.llm_timeout_s)
        return FallbackClient(claude, local)
    timeout_s = overrides.get("timeout_s", settings.llm_timeout_s)
    extra = {"temperature": overrides["temperature"]} if "temperature" in overrides else {}
    return LLMClient(settings.llm_url, settings.llm_model, max_tokens, timeout_s, **extra)
