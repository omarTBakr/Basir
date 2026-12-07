"""The tools the Ask LLM may call. One for now: `find_object`.

The LLM never sees memory directly; it asks a `Locator`: `basir.memory.locator.MemoryLocator`
(top-k keyframes from pgvector → Grounding DINO → SAM 2 mask; PLAN.md §7 "Locate"), or
`NoMemoryYet` when the memory is off or its database is unreachable.

Grounding DINO reads English only, so the tool asks the model for the object's English name too
(`phrase_en`); the SigLIP 2 search uses the phrase as the user said it (it reads Arabic).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import logging
import re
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
                "phrase_en": {
                    "type": "string",
                    "description": "The same object's name in English, in a few words: 'water bottle', 'keys'.",
                },
                "since_minutes": {
                    "type": "number",
                    "description": "Only sightings from the last N minutes, when the user gave a time.",
                },
            },
            "required": ["phrase", "phrase_en"],
        },
    },
}

TOOLS = [FIND_OBJECT]

# "Where is …?" / "have you seen …?" in English and Arabic (MSA, Egyptian, Levantine, Gulf). For these
# the first LLM round must call find_object: Gemma 4 E4B otherwise answered «وين الكرسي؟» with
# "I'll look for the chair now" (or asked for the English name) instead of calling it, in about half of
# Arabic questions (2026-12-07, 12 of 24); with the call required, 24 of 24 searched.
_WHERE = re.compile(
    r"\b(where('s| is| are| did| was| were)?|have you seen|did you see|seen my|find my|look for|locate)\b"
    r"|(^|\s)(وين|فين|أين|اين|وينه|وينها|فينه|فينها|شفت|شفتي|شايف|رأيت|لقيت"
    r"|دور|دوّر|دوري|ابحث|أبحث|ابحثي)(\s|$|[؟?])",
    re.IGNORECASE,
)


def asks_where(text: str) -> bool:
    """True when the question asks where something is or whether it was seen."""
    return bool(_WHERE.search(text or ""))


def describe_age(seconds: float) -> str:
    """'just now', '40 seconds ago', '3 minutes ago', '2 hours ago', '3 days ago'."""
    s = max(0.0, seconds)
    if s < 10:
        return "just now"
    for unit, size in (("day", 86400), ("hour", 3600), ("minute", 60), ("second", 1)):
        if s >= size:
            n = int(s // size)
            return f"{n} {unit}{'s' if n != 1 else ''} ago"
    return "just now"


@dataclass(frozen=True)
class Sighting:
    """One keyframe where the object was found (by `basir.memory.locator.MemoryLocator`)."""

    seen_seconds_ago: float
    device: str
    keyframe_id: str
    score: float
    seen: str = ""  # describe_age(seen_seconds_ago), so the model can say it as is
    det_score: float = 0.0
    box: list[float] = field(default_factory=list)  # x0, y0, x1, y1 in keyframe pixels
    directions: str | None = None  # Phase 3: "about 120° to your right, about 2.3 m away, ..."
    position: list[float] | None = None  # metres, in `world`
    world: str | None = None
    direction: dict[str, Any] | None = None  # bearing_deg, distance_m, height_m (for the page and the map)


# What the model reads of a sighting (ids and boxes are for the page, not for the answer).
LLM_SIGHTING_FIELDS = ("seen", "seen_seconds_ago", "device", "score", "directions")


@dataclass(frozen=True)
class FindResult:
    """What `find_object` hands back to the LLM, as JSON."""

    phrase: str
    status: str  # "found", "not_found" or "no_memory"
    message: str
    sightings: list[Sighting] = field(default_factory=list)
    phrase_en: str = ""  # what the detector looked for (guidance looks for the same)

    def to_json(self) -> str:
        """For the model: the sightings without keyframe ids and boxes."""
        data = asdict(self)
        data.pop("phrase_en")
        data["sightings"] = [{k: s[k] for k in LLM_SIGHTING_FIELDS if s.get(k) is not None} for s in data["sightings"]]
        return json.dumps(data, ensure_ascii=False)


class Locator(Protocol):
    """Where an object was seen."""

    async def find(
        self,
        phrase: str,
        since_minutes: float | None = None,
        phrase_en: str | None = None,
        from_device: str | None = None,
    ) -> FindResult: ...


class NoMemoryYet:
    """The locator until Phase 1: there are no keyframes in memory yet."""

    def __init__(self, reason: str = "the keyframe memory is off") -> None:
        self.reason = reason

    async def find(
        self,
        phrase: str,
        since_minutes: float | None = None,
        phrase_en: str | None = None,
        from_device: str | None = None,
    ) -> FindResult:
        return FindResult(
            phrase=phrase, status="no_memory", message=f"Nothing can be remembered right now: {self.reason}."
        )


async def run_tool(
    name: str, arguments: str | dict[str, Any], locator: Locator, from_device: str | None = None
) -> FindResult:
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
    phrase_en = str(args.get("phrase_en") or "").strip()[:120] or None
    result = await locator.find(phrase[:120], since, phrase_en, from_device=from_device)
    logger.info("find_object(%r, en=%r, since=%s) -> %s", phrase, phrase_en, since, result.status)
    return result
