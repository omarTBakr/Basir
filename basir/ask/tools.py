"""The tools the Ask LLM may call. One for now: `find_object`.

The LLM never sees memory directly; it asks a `Locator`. Until Phase 1 builds the real one
(top-k keyframes from pgvector → Grounding DINO → SAM 2 mask; PLAN.md §7 "Locate") the
answer comes from `NoMemoryYet`, so the whole voice loop can be built and tested now and the
locator plugs in later without touching the session.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import logging
from typing import Any, Protocol

logger = logging.getLogger("basir.ask.tools")

FIND_OBJECT = {
    "type": "function",
    "function": {
        "name": "find_object",
        "description": (
            "Look up where an object was last seen by the phone camera. "
            "Returns the most recent sightings, newest first, or that nothing is remembered yet."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "phrase": {
                    "type": "string",
                    "description": "The object in a few words, as the user named it: 'water bottle', 'مفاتيح'.",
                },
                "since_minutes": {
                    "type": "number",
                    "description": "Only sightings from the last N minutes, when the user gave a time.",
                },
            },
            "required": ["phrase"],
        },
    },
}

TOOLS = [FIND_OBJECT]


@dataclass(frozen=True)
class Sighting:
    """One place the object was seen (Phase 1 fills these from a `basir.query` Sighting)."""

    seen_seconds_ago: float
    device: str
    keyframe_id: str
    score: float
    directions: str | None = None  # Phase 3: "turn right ~120°, about 2.3 m"


@dataclass(frozen=True)
class FindResult:
    """What `find_object` hands back to the LLM, as JSON."""

    phrase: str
    status: str  # "found", "not_found" or "no_memory"
    message: str
    sightings: list[Sighting] = field(default_factory=list)

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)


class Locator(Protocol):
    """Where an object was seen. Phase 1's pgvector locator implements this."""

    async def find(self, phrase: str, since_minutes: float | None = None) -> FindResult: ...


class NoMemoryYet:
    """The locator until Phase 1: there are no keyframes in memory yet."""

    async def find(self, phrase: str, since_minutes: float | None = None) -> FindResult:
        return FindResult(
            phrase=phrase,
            status="no_memory",
            message="Nothing has been remembered yet: the keyframe memory is not built (Phase 1).",
        )


async def run_tool(name: str, arguments: str | dict[str, Any], locator: Locator) -> FindResult:
    """Run the tool the model asked for; a bad call becomes an answer the model can read, not an exception."""
    if name != "find_object":
        return FindResult(phrase="", status="error", message=f"Unknown tool {name!r}.")
    try:
        args = json.loads(arguments) if isinstance(arguments, str) else dict(arguments)
    except (TypeError, ValueError):
        return FindResult(phrase="", status="error", message="The tool arguments were not valid JSON.")
    phrase = str(args.get("phrase") or "").strip()
    if not phrase:
        return FindResult(phrase="", status="error", message="No object was named.")
    since = args.get("since_minutes")
    since = float(since) if isinstance(since, int | float) and since > 0 else None
    result = await locator.find(phrase[:120], since)
    logger.info("find_object(%r, since=%s) -> %s", phrase, since, result.status)
    return result
