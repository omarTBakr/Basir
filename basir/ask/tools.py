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
                    "description": (
                        "The same object's name in English, only the thing itself, without colour, size or place:"
                        " 'water bottle', 'keys'; 'the small red mug next to the lamp' -> 'mug'."
                    ),
                },
                "since_minutes": {
                    "type": "number",
                    "description": "Only sightings from the last N minutes, when the user gave a time.",
                },
                "attributes": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": (
                        "In English, what tells this one apart, only when the user said it: colour, size, material,"
                        " pattern. 'the small red mug' -> ['small', 'red']; 'الشاحن الأسود' -> ['black']."
                    ),
                },
                "near": {
                    "type": "string",
                    "description": (
                        "In English, the object it is next to or on, only when the user said one:"
                        " 'the book next to the lamp' -> 'lamp'; 'المفاتيح جنب اللابتوب' -> 'laptop'."
                    ),
                },
                "place": {
                    "type": "string",
                    "description": (
                        "In English, the room or surface, only when the user said one: 'in the kitchen' -> 'kitchen';"
                        " 'على السرير' -> 'bed'."
                    ),
                },
            },
            "required": ["phrase", "phrase_en"],
        },
    },
}

TOOLS = [FIND_OBJECT]


def _tool(name: str, description: str, properties: dict[str, Any], required: list[str]) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required},
        },
    }


_NAME = {"type": "string", "description": "The person's name as the user said it: 'Ahmed', 'أحمد'."}
_RELATION_ARG = {
    "type": "string",
    "description": "Who they are to the user, in the user's words: 'brother', 'my doctor', 'أخويا'.",
}
_NOTES = {"type": "string", "description": "Anything else the user asked to remember about them."}

# docs/41: people the user introduces, remembered by face for this phone session only.
PEOPLE_TOOLS = [
    _tool(
        "introduce_person",
        "Remember the person whose face is in front of the camera now, by name, for this session. Call it when the"
        " user introduces someone ('this is Ahmed, my brother') or answers who the person is after you asked.",
        {"name": _NAME, "relation": _RELATION_ARG, "notes": _NOTES},
        ["name"],
    ),
    _tool(
        "update_person",
        "Add or change what is remembered about someone already introduced: their relation, notes or name.",
        {"name": _NAME, "relation": _RELATION_ARG, "notes": _NOTES, "new_name": {"type": "string"}},
        ["name"],
    ),
    _tool("who_is_here", "Who is in front of the camera now (people introduced in this session).", {}, []),
    _tool(
        "find_person",
        "When and where someone introduced in this session was last seen, with directions when known.",
        {"name": _NAME},
        ["name"],
    ),
    _tool(
        "forget_person", "Forget someone introduced in this session: their name and face.", {"name": _NAME}, ["name"]
    ),
    _tool(
        "skip_person",
        "The user does not want to say who the person is (after you asked): do not ask about them again.",
        {},
        [],
    ),
    _tool(
        "remember_my_name",
        "Remember what to call the user (the phone's owner), kept across sessions. Call it when the user tells you"
        " their name ('my name is Omar', 'call me Omar', 'اسمي عمر') or answers when you asked what to call them.",
        {"name": {"type": "string", "description": "What the user wants to be called, as they said it."}},
        ["name"],
    ),
]
PEOPLE_TOOL_NAMES = frozenset(str(t["function"]["name"]) for t in PEOPLE_TOOLS)

# Questions about people that must call a tool: who is here, introductions.
_PEOPLE_AR = (
    "مين|مين ده|مين دي|من هذا|من هذه|من هو|من هي|ده اسمه|دي اسمها|اسمه|اسمها|هذا هو|هذه هي|افتكر|انسى|انسي"
    "|اسمي|ناديني|أنا اسمي|انا اسمي"  # docs/45: the user's own name
)
_PEOPLE = re.compile(
    r"\b(who('s| is| are)? (this|that|here|there|in front|around|with me)|who do you see|do you (know|recogni[sz]e)"
    r"|this is \w+|meet \w+|(his|her|my) name is|call me \w+|remember (him|her|this person)|forget \w+)\b"
    rf"|(^|\s)({_PEOPLE_AR})(\s|$|[؟?،,.])",
    re.IGNORECASE,
)


def asks_people(text: str) -> bool:
    """True when the question is about who is in view, or introduces / forgets someone."""
    return bool(_PEOPLE.search(text or ""))


# docs/45: the user asking who they are (answered from the prompt, no tool) or giving their own name.
_SELF = re.compile(
    r"\b(who am i|do you know (me|who i am)|what('s| is) my name|what do you call me)\b"
    r"|(^|\s)(أنا مين|انا مين|مين أنا|مين انا|من أنا|من انا|تعرفني|اسمي ايه|اسمي إيه|ما اسمي)(\s|$|[؟?،,.])",
    re.IGNORECASE,
)
_MY_NAME = re.compile(
    r"\b(my name is|call me|i am called|i'm called)\b|(^|\s)(اسمي|ناديني|أنا اسمي|انا اسمي)(\s)",
    re.IGNORECASE,
)


def asks_self(text: str) -> bool:
    """True for "who am I?" and the like: the prompt knows the answer, no tool is needed."""
    return bool(_SELF.search(text or ""))


def names_self(text: str) -> bool:
    """True when the user gives their own name ("call me Omar", "اسمي عمر")."""
    return bool(_MY_NAME.search(text or "")) and not asks_self(text)


class People(Protocol):
    """What the people tools call (basir.people.service.PeopleService)."""

    async def introduce(self, device: str, name: str, relation: str = "", notes: str = "") -> Any: ...
    async def update(
        self, device: str, name: str, relation: str | None = None, notes: str | None = None, new_name: str | None = None
    ) -> Any: ...
    async def who_is_here(self, device: str) -> Any: ...
    async def find(self, device: str, name: str) -> Any: ...
    async def forget(self, device: str, name: str) -> Any: ...
    async def skip(self, device: str) -> Any: ...
    async def set_owner_name(self, device: str, name: str) -> Any: ...
    def pending(self, device: str) -> bool: ...


@dataclass(frozen=True)
class PersonResult:
    """What a people tool hands back to the LLM, as JSON (status, message, the people it is about)."""

    phrase: str  # the name, as find_object's phrase (the page shows it)
    status: str
    message: str
    people: list[dict[str, Any]] = field(default_factory=list)
    sightings: list[Sighting] = field(default_factory=list)  # always empty: the session treats results alike
    phrase_en: str = ""

    def to_json(self) -> str:
        return json.dumps({"status": self.status, "message": self.message, "people": self.people}, ensure_ascii=False)


def _text(args: dict[str, Any], key: str, limit: int = 200) -> str:
    value = args.get(key)
    return " ".join(str(value).split())[:limit] if isinstance(value, str | int | float) else ""


async def run_people_tool(name: str, arguments: str | dict[str, Any], people: People, device: str) -> PersonResult:
    """Run one of PEOPLE_TOOLS for `device`; a bad call becomes an answer the model can read."""
    try:
        args = json.loads(arguments) if isinstance(arguments, str) else dict(arguments)
    except (TypeError, ValueError):
        return PersonResult("", "error", "The tool arguments were not valid JSON.")
    if not isinstance(args, dict):
        args = {}
    who = _text(args, "name", 60)
    if name in ("introduce_person", "update_person", "find_person", "forget_person", "remember_my_name") and not who:
        return PersonResult("", "error", "No name was given. Ask the user for the name.")
    if name == "introduce_person":
        answer = await people.introduce(device, who, _text(args, "relation", 60), _text(args, "notes"))
    elif name == "update_person":
        answer = await people.update(
            device,
            who,
            _text(args, "relation", 60) or None,
            _text(args, "notes") or None,
            _text(args, "new_name", 60) or None,
        )
    elif name == "who_is_here":
        answer = await people.who_is_here(device)
    elif name == "find_person":
        answer = await people.find(device, who)
    elif name == "forget_person":
        answer = await people.forget(device, who)
    elif name == "skip_person":
        answer = await people.skip(device)
    elif name == "remember_my_name":
        answer = await people.set_owner_name(device, who)
    else:
        return PersonResult(who, "error", f"Unknown tool {name!r}.")
    logger.info("%s(%r) -> %s", name, who, answer.status)
    return PersonResult(who, answer.status, answer.message, list(answer.people))


# docs/42: objects Basir is not sure about; what the user calls them is remembered for this phone session.
TEACH_TOOLS = [
    _tool(
        "name_object",
        "Remember what the object in front of the camera is, by the user's name for it, for this session. Call it"
        " when the user answers your question about an object, or says what a thing is ('this is my blood pressure"
        " monitor'). Not for people: use introduce_person for them.",
        {
            "name": {"type": "string", "description": "The object's name in the user's words: 'جهاز الضغط'."},
            "name_en": {"type": "string", "description": "The same name in English: 'blood pressure monitor'."},
        },
        ["name"],
    ),
    _tool(
        "what_is_this",
        "What the object in the middle of the camera view is ('what is this?', 'ايه ده؟'). If it is not sure, it"
        " says so: then ask the user what it is.",
        {},
        [],
    ),
    _tool(
        "skip_object",
        "The user does not know or does not want to say what the object is (after you asked): do not ask again.",
        {},
        [],
    ),
]
TEACH_TOOL_NAMES = frozenset(str(t["function"]["name"]) for t in TEACH_TOOLS)

# docs/52: "no, that's not it" after a find. Offered only when there was a find to correct.
WRONG_OBJECT = _tool(
    "wrong_object",
    "The user says the object you just found or showed is not the right one (for example: that's not it, wrong one,"
    " مش هو، غلط). It forgets that place and searches again for the next most likely one. Call it instead of"
    " find_object when the user corrects you.",
    {},
    [],
)

_WRONG_AR = "مش هو|مش هي|مش ده|مش دي|مش هذا|مش هذه|مو هو|مو هي|مش كده|ليس هو|ليست هي|ليس هذا|غلط|خطأ|غلطان|غلطانة"
_WRONG = re.compile(
    r"\b(not it|not that( one)?|wrong (one|thing|object|place)|that'?s wrong|it'?s wrong|that'?s not (it|my|the|a)"
    r"|that is not (it|my|the|a)|it'?s not (it|my|the|that)|not the right (one|thing|object)|no,? that'?s not)\b"
    rf"|(^|\s)({_WRONG_AR})(\s|$|[؟?،,.!])",
    re.IGNORECASE,
)


def says_wrong_object(text: str) -> bool:
    """True when the user says the object just shown is not the one they meant."""
    return bool(_WRONG.search(text or ""))


# docs/52: a question about the object of the last search ("how far is it?", "is it on my left?", «بعيد؟»). On the
# 2026-12-14 session these matched no locating words, so the model answered from the history ("I haven't checked").
_FOLLOW_AR = (
    "بعيد|بعيده|بعيدة|قريب|قريبه|قريبة|يمين|يميني|شمال|شمالي|يسار|يساري|ورا|وراي|قدام|قدامي|خطوة|خطوات|متر|"
    "المسافة|مسافة|هناك|هنا|تاني|مرة تانية|لسه|كمان|فوق|تحت"
)
_FOLLOW = re.compile(
    r"\b(how far|far|close|near(by)?|left|right|behind|in front|ahead|steps?|met(er|re)s?|which (one|way|side)"
    r"|the other (one)?|again|still there|over there|higher|lower)\b"
    rf"|(^|\s)({_FOLLOW_AR})(\s|$|[؟?،,.])",
    re.IGNORECASE,
)


def follows_up(text: str) -> bool:
    """True for a question that only makes sense about the object of the last search."""
    return bool(_FOLLOW.search(text or ""))


_OBJECT_AR = "ايه ده|إيه ده|ايه دي|إيه دي|ما هذا|ما هذه|شو هاد|ايش هذا|وش هذا|ده اسمه|دي اسمها"
_OBJECT = re.compile(
    r"\b(what('s| is) (this|that|in front of me)|what am i (holding|looking at)|this is (my|a|an|the) \w+"
    r"|it'?s (my|a|an|the) \w+)\b"
    rf"|(^|\s)({_OBJECT_AR})(\s|$|[؟?،,.])",
    re.IGNORECASE,
)


def asks_object(text: str) -> bool:
    """True for "what is this?" and for telling Basir what a thing is."""
    return bool(_OBJECT.search(text or ""))


class Teach(Protocol):
    """What the object tools call (basir.teach.service.TeachService)."""

    async def name_object(self, device: str, name: str, name_en: str = "") -> Any: ...
    async def what_is_this(self, device: str) -> Any: ...
    async def skip(self, device: str) -> Any: ...
    def pending(self, device: str) -> bool: ...


async def run_teach_tool(name: str, arguments: str | dict[str, Any], teach: Teach, device: str) -> PersonResult:
    """Run one of TEACH_TOOLS for `device` (its result reads like a people tool's)."""
    try:
        args = json.loads(arguments) if isinstance(arguments, str) else dict(arguments)
    except (TypeError, ValueError):
        return PersonResult("", "error", "The tool arguments were not valid JSON.")
    if not isinstance(args, dict):
        args = {}
    what = _text(args, "name", 60)
    if name == "name_object":
        if not what:
            return PersonResult("", "error", "No name was given. Ask the user what the object is.")
        answer = await teach.name_object(device, what, _text(args, "name_en", 60))
    elif name == "what_is_this":
        answer = await teach.what_is_this(device)
    elif name == "skip_object":
        answer = await teach.skip(device)
    else:
        return PersonResult(what, "error", f"Unknown tool {name!r}.")
    logger.info("%s(%r) -> %s", name, what, answer.status)
    return PersonResult(what, answer.status, answer.message, list(answer.objects))


# Questions that ask to locate something or be led to it, in English and Arabic (MSA, Egyptian, Levantine,
# Gulf): "where is …?", "have you seen …?", and also directions, the way, "take me to …", "can you find …".
# For these the first LLM round must call find_object: Gemma 4 E4B otherwise answered «وين الكرسي؟» with
# "I'll look for the chair now" (or asked for the English name) instead of calling it, in about half of
# Arabic questions (2026-12-07, 12 of 24); with the call required, 24 of 24 searched. On the 2026-12-10 walk
# "Can you give me directions for my lamp?" matched nothing, so the call was optional and Gemma answered
# "I do not have directions for the lamp" from the history without searching.
_LOCATE_EN = (
    r"where('s| is| are| did| was| were)?|have you seen|did you see|seen my|find my|look for|locate"
    r"|directions?|which way|the way( back)? to|path to|route to|navigate|lead the way"
    r"|how (do|can|could|would|should) (i|we) (get|go|reach|walk|find)|how to (get|go|reach|find)"
    r"|(take|lead|guide|bring|walk|get|point|show|direct) (me|us)"
    r"|(can|could|would|will) you (find|spot|see|show)|help me find"
    r"|(is|are) there (an?|any) [\w\s]{1,30}(here|around|nearby|in (the|this) room)"
)
_LOCATE_AR = (
    r"وين|فين|أين|اين|وينه|وينها|فينه|فينها|شفت|شفتي|شايف|رأيت|لقيت|دور|دوّر|دوري|ابحث|أبحث|ابحثي"
    r"|منين|مكان|مكانه|مكانها|طريق|الطريق|اتجاه|الاتجاه|أروح|اروح|نروح|أوصل|اوصل|نوصل|أوصله|اوصله|أوصلها"
    r"|ودّيني|وديني|ودني|خذني|خدني|دلّني|دلني|دليني|وصّلني|وصلني|وجهني|وجّهني|تلاقي|تلاقيه|تلاقيها|لاقي|لاقيلي"
)
_WHERE = re.compile(
    rf"\b({_LOCATE_EN})\b|(^|\s)(ل?({_LOCATE_AR}))(\s|$|[؟?،,.])",  # ل: «لفين», «لوين»
    re.IGNORECASE,
)


def asks_location(text: str) -> bool:
    """True when the question asks where something is, whether it was seen, or the way to it."""
    return bool(_WHERE.search(text or ""))


asks_where = asks_location  # the older name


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
    rough: bool = False  # the direction crosses a tracking drop whose anchor was guessed: it may be off (docs/32)
    session: str = ""  # the memory session (tracking segment) that saw it: guidance asks if the pose relates to it
    seen_from: list[float] | None = None  # where the camera stood when it saw it, in `world` (the walked path's goal)


# What the model reads of a sighting (ids and boxes are for the page, not for the answer).
LLM_SIGHTING_FIELDS = ("seen", "seen_seconds_ago", "device", "score", "directions")


# Words that ask how rather than name what: Gemma once called find_object("get-to") for "how do I get to it?" and
# guidance set off towards "get-to" (2026-12-10 walk). A phrase made only of these names no object.
NOT_OBJECT_WORDS = frozenset(
    {
        *("get", "go", "to", "find", "where", "how", "it", "this", "that", "there", "here", "the", "a", "an"),
        *("way", "reach", "walk", "take", "me", "show", "guide", "direction", "directions", "back", "again"),
        *("thing", "something", "object", "one", "please", "my", "is", "are", "of"),
    }
)


def names_no_object(phrase: str) -> bool:
    """True when `phrase` (English) is only question or movement words: "get-to", "the way there"."""
    words = [w for w in re.split(r"[\s\-_.,!?]+", phrase.lower()) if w]
    return bool(words) and all(w in NOT_OBJECT_WORDS for w in words)


# Words that describe rather than name, for when the model leaves them in phrase_en ("wooden chair").
ATTRIBUTE_WORDS = frozenset(
    {
        *("white", "black", "red", "blue", "green", "yellow", "orange", "purple", "pink", "brown", "grey", "gray"),
        *("silver", "golden", "gold", "beige", "light", "dark", "bright", "pale"),
        *("wooden", "wood", "metal", "metallic", "glass", "plastic", "leather", "paper", "cardboard", "fabric"),
        *("big", "small", "large", "little", "tiny", "tall", "short", "long", "thick", "thin", "round", "square"),
        *("old", "new", "open", "closed", "empty", "full"),
    }
)
_RELATION = re.compile(
    r"^(?P<noun>.+?)\s+(?:next to|near|beside|by|under|on top of|on|behind|in front of)\s+"
    r"(?:the\s+|a\s+|an\s+)?(?P<near>.+)$"
)


def split_name(name: str) -> tuple[str, list[str], str]:
    """'small red mug next to the lamp' -> ('mug', ['small', 'red'], 'lamp')."""
    name = " ".join(name.lower().split())
    near = ""
    match = _RELATION.match(name)
    if match:
        name, near = match.group("noun"), match.group("near")
    words = name.split()
    attributes = []
    while len(words) > 1 and words[0] in ATTRIBUTE_WORDS:
        attributes.append(words.pop(0))
    return " ".join(words), attributes, near


@dataclass(frozen=True)
class Description:
    """Phase 5: what tells the asked-for object apart from others of its kind (all English, from the tool call)."""

    attributes: tuple[str, ...] = ()
    near: str = ""
    place: str = ""

    def __bool__(self) -> bool:
        return bool(self.attributes or self.near or self.place)

    def text(self, noun: str) -> str:
        """'small red mug next to the laptop' (place is left out: it describes the room, not the object)."""
        words = " ".join([*self.attributes, noun])
        return f"{words} next to the {self.near}" if self.near else words

    @staticmethod
    def from_args(args: dict[str, Any]) -> Description:
        raw = args.get("attributes") or []
        if isinstance(raw, str):
            raw = [w for w in re.split(r"[,\s]+", raw) if w]
        attributes = tuple(
            dict.fromkeys(str(a).strip().lower()[:30] for a in raw if isinstance(a, str | int) and str(a).strip())
        )[:4]
        return Description(
            attributes=attributes,
            near=str(args.get("near") or "").strip().lower()[:60],
            place=str(args.get("place") or "").strip().lower()[:60],
        )


@dataclass(frozen=True)
class FindResult:
    """What `find_object` hands back to the LLM, as JSON."""

    phrase: str
    status: str  # "found", "not_found" or "no_memory"
    message: str
    sightings: list[Sighting] = field(default_factory=list)
    phrase_en: str = ""  # what the detector looked for (guidance looks for the same)
    described: str = ""  # Phase 5: "red mug next to the laptop", when the question described it
    checked: str = ""  # Phase 5 picture check: "match", "no_match" or "" (not run)
    why: str = ""  # the picture check's reason, a few English words

    def to_json(self) -> str:
        """For the model: the sightings without keyframe ids and boxes."""
        data = asdict(self)
        data.pop("phrase_en")
        for key in ("described", "checked", "why"):
            if not data[key]:
                data.pop(key)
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

    # A locator that understands descriptions (Phase 5) also takes `describe: Description` as a keyword; it is
    # passed only when the question described the object, so simpler locators need not accept it.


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
        describe: Description | None = None,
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
    if names_no_object(phrase_en or phrase) and (phrase_en or phrase.isascii()):
        logger.info("find_object(%r, en=%r): no object named", phrase, phrase_en)
        return FindResult(
            phrase=phrase,
            status="error",
            message=(
                f"{phrase_en or phrase!r} is not an object. If the user means the object from the last answer, call"
                " find_object again with that object's name; otherwise ask which object they mean."
            ),
        )
    if phrase_en:  # Gemma often leaves the description in the name: "wooden chair", "book next to the lamp"
        noun, words, near = split_name(phrase_en)
        if not (words or near or args.get("attributes") or args.get("near")) and phrase.isascii():
            _, words, near = split_name(phrase)  # or only in the user's own (English) words: "thick book"
        if words or near:
            given = args.get("attributes") or []
            args = {**args, "attributes": [*(given if isinstance(given, list) else [given]), *words]}
            args["near"] = args.get("near") or near
            phrase_en = noun
    describe = Description.from_args(args)
    extra: dict[str, Any] = {"describe": describe} if describe else {}
    result = await locator.find(phrase[:120], since, phrase_en, from_device=from_device, **extra)
    logger.info("find_object(%r, en=%r, since=%s, %s) -> %s", phrase, phrase_en, since, describe, result.status)
    return result
