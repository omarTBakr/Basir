"""Runtime tracing with Langfuse: what happened inside one request or query.

Code decorates its steps with `@observe`. When the Langfuse keys are not set it is a
no-op and nothing leaves the machine, so the same code runs with or without tracing.

    @observe(name="query.retrieve")
    def retrieve(text): ...

Input/output capture is off by default: Basir functions often receive frames and
images, which must not be uploaded. Turn it on per function with `capture=True`.

Prompts: `get_prompt(name, fallback)` serves a text prompt from Langfuse (label `production`,
cached for PROMPT_CACHE_S) and falls back to the text in the code when Langfuse is off, down, or
has no such prompt; `generation(...)` records one LLM call linked to the prompt version it used.
`scripts/langfuse_prompts.py` pushes the code's prompts as new versions (docs/06).
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from functools import lru_cache
import logging
from typing import Any, TypeVar, cast

from utilities.config import get_settings

logger = logging.getLogger("basir.tracing")

F = TypeVar("F", bound=Callable[..., Any])

PROMPT_LABEL = "production"
PROMPT_CACHE_S = 60  # an edit promoted in Langfuse reaches the Console within a minute
PROMPT_FETCH_TIMEOUT_S = 2


@dataclass(frozen=True)
class Prompt:
    """A prompt as served: its text, where it came from, and the Langfuse version (0 for the code's)."""

    name: str
    text: str
    source: str  # "langfuse" or "code"
    version: int = 0
    client: Any = None  # the Langfuse prompt object, to link generations to it

    @property
    def label(self) -> str:
        return f"{self.name} v{self.version}" if self.source == "langfuse" else f"{self.name} (code)"


@lru_cache(maxsize=1)
def get_tracer() -> Any | None:
    """The Langfuse client, or None when tracing is not configured or fails to start."""
    settings = get_settings()
    if not settings.langfuse_enabled:
        return None
    try:
        from langfuse import Langfuse

        return Langfuse(
            public_key=settings.langfuse_public_key,
            secret_key=settings.langfuse_secret_key,
            base_url=settings.langfuse_base_url or None,
            environment=settings.app_env,
        )
    except Exception as e:  # tracing must never break the app
        logger.warning("Langfuse tracing disabled: %s", e)
        return None


def observe(name: str | None = None, *, as_type: str | None = None, capture: bool = False) -> Callable[[F], F]:
    """Trace a function as a Langfuse observation; a plain pass-through when tracing is off."""

    def decorator(func: F) -> F:
        if get_tracer() is None:
            return func
        from langfuse import observe as langfuse_observe

        # as_type is checked by Langfuse at runtime; its Literal type is not re-exported, hence the cast.
        decorate = langfuse_observe(
            name=name, as_type=cast(Any, as_type), capture_input=capture, capture_output=capture
        )
        return decorate(func)

    return decorator


def current_trace_id() -> str | None:
    """The Langfuse trace the running observation belongs to (None when tracing is off)."""
    tracer = get_tracer()
    if tracer is None:
        return None
    try:
        return cast(str | None, tracer.get_current_trace_id())
    except Exception:
        return None


def delete_traces(trace_ids: list[str]) -> int:
    """Delete these traces from Langfuse (docs/48); best effort. Returns how many were asked to be deleted."""
    tracer = get_tracer()
    if tracer is None or not trace_ids:
        return 0
    try:
        tracer.flush()  # a trace still in the send queue would arrive after its delete
        tracer.api.trace.delete_multiple(trace_ids=trace_ids)
    except Exception as e:
        logger.warning("Deleting %d Langfuse traces failed: %s", len(trace_ids), e)
        return 0
    return len(trace_ids)


def flush() -> None:
    """Send pending traces; call before a short-lived script exits."""
    tracer = get_tracer()
    if tracer is not None:
        try:
            tracer.flush()
        except Exception as e:
            logger.warning("Langfuse flush failed: %s", e)


def get_prompt(name: str, fallback: str) -> Prompt:
    """Text prompt `name` from Langfuse (label production), else `fallback` from the code."""
    tracer = get_tracer()
    if tracer is None:
        return Prompt(name, fallback, "code")
    try:
        client = tracer.get_prompt(
            name,
            label=PROMPT_LABEL,
            type="text",
            cache_ttl_seconds=PROMPT_CACHE_S,
            max_retries=0,
            fetch_timeout_seconds=PROMPT_FETCH_TIMEOUT_S,
        )
    except Exception as e:  # Langfuse down or no such prompt: the code's text still answers
        logger.debug("Prompt %s from the code: %s", name, e)
        return Prompt(name, fallback, "code")
    text = getattr(client, "prompt", None)
    if not isinstance(text, str) or not text.strip():
        return Prompt(name, fallback, "code")
    if getattr(client, "is_fallback", False):
        return Prompt(name, text, "code")
    return Prompt(name, text, "langfuse", int(getattr(client, "version", 0) or 0), client)


@contextmanager
def generation(
    name: str, *, model: str, prompt: Prompt | None = None, input: Any = None, params: dict[str, Any] | None = None
) -> Iterator[Any]:
    """Record one LLM call (inside the current trace) linked to its prompt version; None when tracing is off.

    Yields the Langfuse generation (call `.update(output=...)` on it) or None.
    """
    tracer = get_tracer()
    if tracer is None:
        with nullcontext():
            yield None
        return
    try:
        manager = tracer.start_as_current_observation(
            name=name,
            as_type="generation",
            model=model,
            input=input,
            model_parameters=params,
            prompt=prompt.client if prompt is not None else None,
            metadata={"prompt": prompt.label} if prompt is not None else None,
        )
        observation = manager.__enter__()
    except Exception as e:  # tracing must never break the call
        logger.warning("Langfuse generation not recorded: %s", e)
        yield None
        return
    try:
        yield observation
    finally:
        try:
            manager.__exit__(None, None, None)
        except Exception as e:
            logger.warning("Langfuse generation not closed: %s", e)
