"""Tests for utilities/tracing.py (Langfuse, no-op without keys)."""

from __future__ import annotations

import socket

import pytest

import utilities.tracing as tracing
from utilities.tracing import flush, get_tracer, observe


@pytest.fixture(autouse=True)
def reset_tracer(clean_env: pytest.MonkeyPatch):
    get_tracer.cache_clear()
    yield clean_env
    get_tracer.cache_clear()


def test_without_keys_everything_is_a_noop(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_network(*_args, **_kwargs):
        raise AssertionError("tracing must not touch the network without keys")

    monkeypatch.setattr(socket, "create_connection", no_network)

    def add(a: int, b: int) -> int:
        return a + b

    traced = observe(name="add")(add)
    assert traced is add  # literally the same function
    assert traced(2, 3) == 5
    flush()
    assert get_tracer() is None


def test_with_keys_functions_are_wrapped(reset_tracer: pytest.MonkeyPatch) -> None:
    reset_tracer.setenv("BASIR_LANGFUSE_PUBLIC_KEY", "pk-lf-test")
    reset_tracer.setenv("BASIR_LANGFUSE_SECRET_KEY", "sk-lf-test")
    reset_tracer.setenv("BASIR_LANGFUSE_BASE_URL", "http://127.0.0.1:9")  # nothing listens here
    reset_tracer.setenv("LANGFUSE_TRACING_ENABLED", "false")  # build the client, export nothing

    assert get_tracer() is not None

    def add(a: int, b: int) -> int:
        return a + b

    traced = observe(name="add")(add)
    assert traced is not add
    assert traced(2, 3) == 5


def test_tracer_start_failure_disables_tracing(
    reset_tracer: pytest.MonkeyPatch, monkeypatch: pytest.MonkeyPatch
) -> None:
    reset_tracer.setenv("BASIR_LANGFUSE_PUBLIC_KEY", "pk")
    reset_tracer.setenv("BASIR_LANGFUSE_SECRET_KEY", "sk")

    import langfuse

    def broken(*_args, **_kwargs):
        raise RuntimeError("cannot start")

    monkeypatch.setattr(langfuse, "Langfuse", broken)
    assert get_tracer() is None
    assert observe()(len) is len


@pytest.mark.network
def test_live_langfuse_auth() -> None:
    """Runs only with -m network and real keys in env/.env."""
    from utilities.config import Settings

    if not Settings().langfuse_enabled:
        pytest.skip("no Langfuse keys configured")
    tracing.get_tracer.cache_clear()
    assert get_tracer().auth_check()


# --- versioned prompts (docs/06) ---------------------------------------------------------------


class FakePrompt:
    def __init__(self, text: str, version: int, is_fallback: bool = False) -> None:
        self.prompt, self.version, self.is_fallback = text, version, is_fallback


class FakeTracer:
    def __init__(self, prompt: FakePrompt | Exception) -> None:
        self.prompt = prompt
        self.asked: list[tuple[str, dict]] = []
        self.generations: list[dict] = []

    def get_prompt(self, name: str, **kwargs):
        self.asked.append((name, kwargs))
        if isinstance(self.prompt, Exception):
            raise self.prompt
        return self.prompt

    def start_as_current_observation(self, **kwargs):
        from contextlib import contextmanager

        tracer = self

        class Generation:
            def update(self, **out) -> None:
                kwargs.update(out)

        @contextmanager
        def manager():
            yield Generation()
            tracer.generations.append(kwargs)

        return manager()


def _with(monkeypatch: pytest.MonkeyPatch, tracer: object) -> None:
    monkeypatch.setattr(tracing, "get_tracer", lambda: tracer)


def test_without_langfuse_the_code_prompt_serves() -> None:
    prompt = tracing.get_prompt("ask-system-en", "code text")
    assert (prompt.text, prompt.source, prompt.label) == ("code text", "code", "ask-system-en (code)")


def test_the_production_version_serves_when_langfuse_has_it(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeTracer(FakePrompt("edited in langfuse", 3))
    _with(monkeypatch, fake)
    prompt = tracing.get_prompt("ask-system-en", "code text")
    assert (prompt.text, prompt.source, prompt.version, prompt.label) == (
        "edited in langfuse",
        "langfuse",
        3,
        "ask-system-en v3",
    )
    assert fake.asked[0][1]["label"] == "production" and fake.asked[0][1]["cache_ttl_seconds"] == 60


@pytest.mark.parametrize("answer", [RuntimeError("down"), FakePrompt("", 2), FakePrompt("sdk fallback", 0, True)])
def test_langfuse_down_or_empty_falls_back_to_the_code(monkeypatch: pytest.MonkeyPatch, answer: object) -> None:
    _with(monkeypatch, FakeTracer(answer))  # type: ignore[arg-type]
    assert tracing.get_prompt("ask-system-ar", "code text").source == "code"


def test_a_generation_names_its_prompt_version(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeTracer(FakePrompt("p", 4))
    _with(monkeypatch, fake)
    prompt = tracing.get_prompt("ask-system-en", "code")
    with tracing.generation("ask.llm.0", model="gemma", prompt=prompt, input=[{"role": "user"}]) as g:
        g.update(output={"text": "hi"})
    (recorded,) = fake.generations
    assert recorded["as_type"] == "generation" and recorded["prompt"].version == 4
    assert recorded["metadata"] == {"prompt": "ask-system-en v4"} and recorded["output"] == {"text": "hi"}


def test_without_langfuse_a_generation_is_nothing() -> None:
    with tracing.generation("ask.llm.0", model="gemma") as g:
        assert g is None
