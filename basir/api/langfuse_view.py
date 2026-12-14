"""The Langfuse section of the Dashboards page: whether it is up, and the versions of every prompt (basir/prompts.py).

Read over Langfuse's public REST API with the project keys (basic auth), never from the browser, so
the keys stay on the server. Everything is optional: with no keys or Langfuse down the page says so.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field

import httpx

from basir.prompts import PROMPTS, langfuse_name
from utilities.config import Settings
from utilities.tracing import PROMPT_LABEL

TIMEOUT_S = 2.0
LOCAL_LANGFUSE = "http://127.0.0.1:13001"  # scripts/stack.sh up --langfuse


@dataclass(frozen=True)
class PromptRow:
    name: str
    versions: int = 0
    labels: list[str] = field(default_factory=list)
    serving: int | None = None  # the production version, None when the prompt is not in Langfuse
    same_as_code: bool = False
    updated: str = ""


@dataclass(frozen=True)
class LangfuseSnapshot:
    url: str
    enabled: bool
    up: bool
    detail: str
    prompts: list[PromptRow] = field(default_factory=list)


def langfuse_url(settings: Settings) -> str:
    return (settings.langfuse_base_url or LOCAL_LANGFUSE).rstrip("/")


async def _prompt(client: httpx.AsyncClient, base: str, code: str, name: str) -> PromptRow:
    listed = await client.get(f"{base}/api/public/v2/prompts", params={"name": name})
    items = listed.json().get("data", []) if listed.is_success else []
    if not items:
        return PromptRow(name)
    item = items[0]
    served = await client.get(f"{base}/api/public/v2/prompts/{name}", params={"label": PROMPT_LABEL})
    body = served.json() if served.is_success else {}
    return PromptRow(
        name,
        versions=len(item.get("versions", [])),
        labels=list(item.get("labels", [])),
        serving=body.get("version"),
        same_as_code=body.get("prompt") == code,
        updated=str(item.get("lastUpdatedAt", ""))[:16].replace("T", " "),
    )


async def snapshot(settings: Settings, transport: httpx.AsyncBaseTransport | None = None) -> LangfuseSnapshot:
    base = langfuse_url(settings)
    if not settings.langfuse_enabled:
        return LangfuseSnapshot(base, False, False, "no keys in env/.env (scripts/stack.sh up --langfuse)")
    auth = (settings.langfuse_public_key or "", settings.langfuse_secret_key or "")
    try:
        async with httpx.AsyncClient(timeout=TIMEOUT_S, auth=auth, transport=transport) as client:
            health = await client.get(f"{base}/api/public/health")
            if not health.is_success:
                return LangfuseSnapshot(base, True, False, f"HTTP {health.status_code}")
            rows = await asyncio.gather(
                *(
                    _prompt(client, base, text, langfuse_name(name, lang))
                    for name, texts in PROMPTS.items()
                    for lang, text in texts.items()
                )
            )
    except (httpx.HTTPError, ValueError) as e:
        return LangfuseSnapshot(base, True, False, f"not reachable ({type(e).__name__})")
    return LangfuseSnapshot(base, True, True, "HTTP 200", list(rows))
