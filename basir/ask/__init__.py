"""Ask: questions by voice or text, in Arabic or English, answered by an LLM and spoken back.

    speech (Whisper)  →  AskSession  →  LLM (llama.cpp, Gemma 4) ⇄ find_object tool  →  speech (TTS)

`AskSession` owns one conversation: it turns each final transcript (or typed question) into a
turn, streams the answer's text to the client, and sends every finished sentence to the speech
service while the next is still being written. Talking over an answer interrupts it.

The `find_object` tool is the only way the LLM learns where things are. Until the Phase 1
locator (pgvector + Grounding DINO + SAM 2) exists it is answered by `NoMemoryYet`.

The voice loop, sentence buffer and answer-language line are ported from notebookllm-minus
(docs/24-ask-voice.md says what came from where).
"""

from basir.ask.language import LANGS, answer_language, script_lang
from basir.ask.llm import LLMClient, LLMError
from basir.ask.session import AskSession
from basir.ask.speech import SpeechClient, SpeechUnavailable
from basir.ask.tools import FindResult, Locator, NoMemoryYet

__all__ = [
    "LANGS",
    "AskSession",
    "FindResult",
    "LLMClient",
    "LLMError",
    "Locator",
    "NoMemoryYet",
    "SpeechClient",
    "SpeechUnavailable",
    "answer_language",
    "script_lang",
]
