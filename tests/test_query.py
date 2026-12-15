"""Phase 5 smart querying: descriptions in the tool call, scoring and the picture check (docs/30)."""

from __future__ import annotations

import asyncio
import base64
import json
from pathlib import Path
import time
from typing import Any

import cv2
import httpx
import numpy as np
import pytest

from basir.ask.tools import FIND_OBJECT, Description, FindResult, run_tool
from basir.memory import describe as dsc
from basir.memory.locator import Candidate, MemoryLocator, distinct
from basir.memory.store import Keyframe, SessionFrame
from basir.query.rerank import ClaudeReranker, Reranker, Verdict, montage, parse_pick, reranker_from
from utilities.config import Settings

pytestmark = pytest.mark.anyio

RED, BLUE = (0, 0, 255), (255, 0, 0)  # BGR
LEFT, RIGHT = [20.0, 60.0, 100.0, 180.0], [200.0, 60.0, 280.0, 180.0]
NEAR_RIGHT = [285.0, 60.0, 315.0, 180.0]


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def _frame(left: tuple[int, int, int], right: tuple[int, int, int]) -> bytes:
    image = np.full((240, 320, 3), 128, np.uint8)
    for box, colour in ((LEFT, left), (RIGHT, right)):
        x0, y0, x1, y1 = (int(v) for v in box)
        image[y0:y1, x0:x1] = colour
    return cv2.imencode(".png", image)[1].tobytes()


def _kf(kid: str, t_wall: float, similarity: float = 0.1) -> Keyframe:
    return Keyframe(kid, "realme-14", "s1", t_wall, f"s1/{kid}.png", 320, 240, similarity=similarity)


class Store:
    def __init__(self, root: Path, frames: dict[str, bytes], place: dict[str, float] | None = None) -> None:
        now = time.time()
        self.root = root
        self.keyframes = [_kf(k, now - 60 - i, 0.15 - 0.01 * i) for i, k in enumerate(frames)]
        self.place = place or {}
        self.cache: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
        self.nearest_calls = 0
        for kf in self.keyframes:
            (root / kf.jpeg_path).parent.mkdir(parents=True, exist_ok=True)
            (root / kf.jpeg_path).write_bytes(frames[kf.id])

    async def count(self) -> int:
        return len(self.keyframes)

    async def nearest(self, text_embedding: np.ndarray, k: int, since: float | None = None) -> list[Keyframe]:
        self.nearest_calls += 1
        return self.keyframes[:k]

    async def similarities(self, keyframe_ids: list[str], text_embedding: np.ndarray) -> dict[str, float]:
        return {k: self.place.get(k, 0.0) for k in keyframe_ids}

    async def cached_boxes(self, keyframe_ids: list[str], phrase: str, model: str) -> dict[str, list[dict[str, Any]]]:
        return {k: self.cache[(k, phrase, model)] for k in keyframe_ids if (k, phrase, model) in self.cache}

    async def cache_boxes(self, keyframe_id: str, phrase: str, model: str, boxes: list[dict[str, Any]]) -> None:
        self.cache[(keyframe_id, phrase, model)] = boxes

    def path(self, keyframe: Keyframe) -> Path:
        return self.root / keyframe.jpeg_path

    async def session_frame(self, session: str) -> SessionFrame:
        return SessionFrame(session, (0.0, 0.0, 1.0))

    async def session_transform(self, session: str) -> np.ndarray | None:
        return None

    async def depth(self, keyframe: Keyframe) -> np.ndarray | None:
        return None


class Perception:
    """Images embed by their main colour; texts by the colour word they contain."""

    detector_name = "fake-dino"

    def __init__(self, boxes: dict[str, list[dict[str, Any]]]) -> None:
        self.boxes = boxes  # phrase → boxes found in every frame
        self.texts: list[str] = []
        self.phrases: list[str] = []

    @staticmethod
    def _unit(i: int) -> np.ndarray:
        v = np.zeros(3, np.float32)
        v[i] = 1.0
        return v

    async def embed_text(self, texts: list[str]) -> np.ndarray:
        self.texts += texts
        return np.stack([self._unit(0 if "red" in t else 1 if "blue" in t else 2) for t in texts])

    async def embed_images(self, jpegs: list[bytes]) -> np.ndarray:
        out = []
        for j in jpegs:
            b, _, r = cv2.imdecode(np.frombuffer(j, np.uint8), cv2.IMREAD_COLOR).reshape(-1, 3).mean(0)
            out.append(self._unit(0 if r > b else 1))
        return np.stack(out)

    async def detect(self, jpegs: list[bytes], phrase: str) -> list[list[dict[str, Any]]]:
        self.phrases.append(phrase)
        return [list(self.boxes.get(phrase, [])) for _ in jpegs]

    async def segment(self, jpeg: bytes, box: list[float]) -> bytes:
        return b""


class Judge:
    top = 4
    margin = float("inf")

    def __init__(self, verdict: Verdict) -> None:
        self.verdict = verdict
        self.seen: list[tuple[int, str]] = []

    async def choose(self, crops: list[np.ndarray], description: str) -> Verdict:
        self.seen.append((len(crops), description))
        return self.verdict


MUGS = {"mug": [{"box": RIGHT, "score": 0.7}, {"box": LEFT, "score": 0.6}]}  # the blue (right) one is surer


# --- the tool call ---------------------------------------------------------------------------


def test_the_schema_offers_attributes_near_and_place_but_requires_only_the_names() -> None:
    params = FIND_OBJECT["function"]["parameters"]  # type: ignore[index]
    assert {"attributes", "near", "place"} <= set(params["properties"])
    assert params["required"] == ["phrase", "phrase_en"]


def test_description_from_tool_arguments() -> None:
    d = Description.from_args({"attributes": ["Red", "small", "red", ""], "near": " Laptop ", "place": "Kitchen"})
    assert d == Description(("red", "small"), "laptop", "kitchen")
    assert d.text("mug") == "red small mug next to the laptop"
    assert Description.from_args({"attributes": "black, big"}).attributes == ("black", "big")
    assert not Description.from_args({"attributes": [], "near": ""})


async def test_run_tool_passes_a_description_only_when_there_is_one() -> None:
    calls: list[dict[str, Any]] = []

    class Plain:
        async def find(self, phrase: str, since: Any = None, phrase_en: Any = None, from_device: Any = None) -> Any:
            calls.append({"phrase": phrase})
            return FindResult(phrase, "not_found", "")

    class Described:
        async def find(self, phrase: str, since: Any = None, phrase_en: Any = None, **kwargs: Any) -> Any:
            calls.append(kwargs)
            return FindResult(phrase, "not_found", "")

    await run_tool("find_object", {"phrase": "mug", "phrase_en": "mug"}, Plain())  # type: ignore[arg-type]
    args = {"phrase": "الكوباية", "phrase_en": "mug", "attributes": ["red"], "near": "laptop"}
    await run_tool("find_object", json.dumps(args), Described())  # type: ignore[arg-type]
    assert calls[0] == {"phrase": "mug"}
    assert calls[1]["describe"] == Description(("red",), "laptop", "")


def test_the_model_reads_the_check_only_when_it_ran() -> None:
    assert "checked" not in json.loads(FindResult("mug", "found", "").to_json())
    data = json.loads(FindResult("mug", "found", "", described="red mug", checked="match", why="red").to_json())
    assert (data["described"], data["checked"], data["why"]) == ("red mug", "match", "red")


# --- pure scoring ----------------------------------------------------------------------------


def test_distinct_boxes_keeps_separate_objects_and_drops_duplicates() -> None:
    boxes = [
        {"box": LEFT, "score": 0.8},
        {"box": [22.0, 62.0, 102.0, 182.0], "score": 0.7},  # the same mug again
        {"box": RIGHT, "score": 0.5},
        {"box": NEAR_RIGHT, "score": 0.2},  # below det_min
    ]
    assert [b["box"] for b in dsc.distinct_boxes(boxes, 0.35)] == [LEFT, RIGHT]


def test_attribute_score_rewards_the_attribute_not_the_noun() -> None:
    crops = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    scores = dsc.attribute_scores(crops, described=np.array([1.0, 0.0, 0.0]), plain=np.array([0.0, 0.0, 1.0]))
    assert scores[0] == pytest.approx(1.0) and scores[1] == pytest.approx(0.0)
    # near-equal crops stay near-equal: noise is not blown up to 0 vs 1
    close = dsc.attribute_scores(np.array([[0.5, 0.5, 0.0], [0.501, 0.499, 0.0]]), np.eye(3)[0], np.eye(3)[2])
    assert abs(close[1] - close[0]) < 0.1


def test_near_score_falls_off_with_distance_and_ignores_itself() -> None:
    assert dsc.near_score(RIGHT, [NEAR_RIGHT]) > dsc.near_score(LEFT, [NEAR_RIGHT]) > 0
    assert dsc.near_score(LEFT, []) == 0.0
    assert dsc.near_score(LEFT, [LEFT]) == 0.0


def test_crop_adds_a_margin_and_stays_inside_the_image() -> None:
    image = np.zeros((240, 320, 3), np.uint8)
    assert dsc.crop(image, LEFT).shape[:2] == (156, 104)
    assert dsc.crop(image, [300.0, 200.0, 320.0, 240.0], margin=1.0).shape[:2] == (80, 40)


def test_distinct_candidates_by_box_and_by_place() -> None:
    a, b = _kf("a", 0.0), _kf("b", 0.0)
    same_box = [Candidate(a, LEFT, 0.8), Candidate(a, [21.0, 61.0, 101.0, 181.0], 0.7), Candidate(a, RIGHT, 0.6)]
    assert [c.box for c in distinct(same_box, 4)] == [LEFT, RIGHT]
    here = Candidate(a, LEFT, 0.8, position=np.zeros(3), world="w")
    close = Candidate(b, LEFT, 0.7, position=np.array([0.2, 0.0, 0.0]), world="w")
    far = Candidate(b, RIGHT, 0.6, position=np.array([2.0, 0.0, 0.0]), world="w")
    assert distinct([here, close, far], 4) == [here, far]


# --- the locator -----------------------------------------------------------------------------


async def test_a_plain_question_keeps_the_phase_3_path_and_is_checked(tmp_path: Path) -> None:
    """docs/52: a plain "where is the mug?" keeps one box per frame, and the picture check confirms it."""
    store = Store(tmp_path, {"f": _frame(RED, BLUE)})
    perception = Perception(MUGS)
    judge = Judge(Verdict("pick", 0))
    result = await MemoryLocator(store, perception, reranker=judge).find("mug", phrase_en="mug")
    assert result.sightings[0].box == RIGHT and len(result.sightings) == 1
    assert judge.seen == [(1, "mug")] and result.checked == "confirmed" and perception.texts == ["mug"]


async def test_a_plain_answer_the_check_rejects_is_said_as_unsure(tmp_path: Path) -> None:
    store = Store(tmp_path, {"f": _frame(RED, BLUE)})
    result = await MemoryLocator(store, Perception(MUGS), reranker=Judge(Verdict("none"))).find("mug", phrase_en="mug")
    assert result.status == "found" and result.checked == "unsure" and "not sure" in result.message


async def test_a_pick_out_of_range_keeps_the_scored_order(tmp_path: Path) -> None:
    store = Store(tmp_path, {"f": _frame(RED, BLUE)})
    judge = Judge(Verdict("pick", 3))
    result = await MemoryLocator(store, Perception(MUGS), reranker=judge).find("mug", phrase_en="mug")
    assert result.sightings[0].box == RIGHT and result.checked == ""


async def test_a_colour_picks_the_second_box_of_a_frame(tmp_path: Path) -> None:
    store = Store(tmp_path, {"f": _frame(RED, BLUE)})
    result = await MemoryLocator(store, Perception(MUGS)).find("mug", phrase_en="mug", describe=Description(("red",)))
    assert result.sightings[0].box == LEFT and result.described == "red mug"


async def test_near_prefers_the_one_next_to_the_other_object(tmp_path: Path) -> None:
    boxes = {
        "mug": [{"box": LEFT, "score": 0.7}, {"box": RIGHT, "score": 0.6}],
        "lamp": [{"box": NEAR_RIGHT, "score": 0.6}],
    }
    store = Store(tmp_path, {"f": _frame(RED, RED)})
    perception = Perception(boxes)
    result = await MemoryLocator(store, perception).find("mug", phrase_en="mug", describe=Description(near="lamp"))
    assert result.sightings[0].box == RIGHT and "lamp" in perception.phrases


async def test_place_prefers_frames_that_look_like_the_room(tmp_path: Path) -> None:
    boxes = {"mug": [{"box": LEFT, "score": 0.6}]}
    store = Store(tmp_path, {"desk": _frame(RED, BLUE), "kitchen": _frame(RED, BLUE)}, {"kitchen": 0.2, "desk": 0.05})
    result = await MemoryLocator(store, Perception(boxes)).find(
        "mug", phrase_en="mug", describe=Description(place="kitchen")
    )
    assert result.sightings[0].keyframe_id == "kitchen"


async def test_the_picture_check_overrides_the_scores(tmp_path: Path) -> None:
    store = Store(tmp_path, {"f": _frame(RED, BLUE)})
    judge = Judge(Verdict("pick", 1, "the blue one"))  # 0-based: the second crop
    result = await MemoryLocator(store, Perception(MUGS), reranker=judge).find(
        "mug", phrase_en="mug", describe=Description(("red",))
    )
    assert judge.seen == [(2, "red mug")]
    assert result.sightings[0].box == RIGHT and (result.checked, result.why) == ("match", "the blue one")


async def test_no_match_says_so_and_keeps_the_closest(tmp_path: Path) -> None:
    store = Store(tmp_path, {"f": _frame(RED, BLUE)})
    result = await MemoryLocator(store, Perception(MUGS), reranker=Judge(Verdict("none"))).find(
        "mug", phrase_en="mug", describe=Description(("green",))
    )
    assert result.status == "found" and result.checked == "no_match"
    assert "none of the ones seen looked like a green mug" in result.message


async def test_a_failed_check_keeps_the_scored_order(tmp_path: Path) -> None:
    store = Store(tmp_path, {"f": _frame(RED, BLUE)})
    result = await MemoryLocator(store, Perception(MUGS), reranker=Judge(Verdict("timeout"))).find(
        "mug", phrase_en="mug", describe=Description(("red",))
    )
    assert result.sightings[0].box == LEFT and result.checked == ""


async def test_one_described_candidate_is_still_confirmed(tmp_path: Path) -> None:
    """The close-call check skips a lone candidate; docs/52 then still confirms it before it is said."""
    store = Store(tmp_path, {"f": _frame(RED, BLUE)})
    judge = Judge(Verdict("pick", 0))
    one = {"mug": [{"box": LEFT, "score": 0.7}]}
    result = await MemoryLocator(store, Perception(one), reranker=judge).find(
        "mug", phrase_en="mug", describe=Description(("red",))
    )
    assert judge.seen == [(1, "red mug")] and result.checked == "confirmed"


# --- the picture check client ----------------------------------------------------------------


def test_parse_pick() -> None:
    assert parse_pick('{"pick": 2, "why": "red"}', 4) == (2, "red")
    assert parse_pick('Sure! ```json\n{"pick": "3", "why": "x"}\n```', 4) == (3, "x")
    assert parse_pick('{"pick": null, "why": "none is red"}', 4) == (None, "none is red")
    assert parse_pick('{"pick": 9}', 4)[0] is None
    assert parse_pick('{"pick": true}', 4)[0] is None
    assert parse_pick("the second one", 4) == (None, "")


def test_montage_numbers_the_crops_side_by_side() -> None:
    crops = [np.zeros((50, 100, 3), np.uint8), np.zeros((200, 40, 3), np.uint8)]
    assert montage(crops, 160).shape == (160 + 28, 160 * 2 + 6, 3)


def _reranker(handler: Any, timeout_s: float = 1.5) -> Reranker:
    return Reranker("http://llm", "gemma", timeout_s=timeout_s, transport=httpx.MockTransport(handler))


async def test_reranker_sends_one_image_with_thinking_off_and_reads_the_pick() -> None:
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"pick": 2, "why": "black"}'}}]})

    crops = [np.zeros((40, 40, 3), np.uint8)] * 3
    verdict = await _reranker(handler).choose(crops, "black charger")
    assert (verdict.outcome, verdict.pick, verdict.why) == ("pick", 1, "black")
    content = seen["messages"][0]["content"]
    assert [c["type"] for c in content] == ["image_url", "text"] and "black charger" in content[1]["text"]
    assert seen["chat_template_kwargs"] == {"enable_thinking": False}


async def test_reranker_timeout_and_errors_never_raise() -> None:
    async def slow(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(1)
        return httpx.Response(200, json={})

    crops = [np.zeros((40, 40, 3), np.uint8)] * 2
    assert (await _reranker(slow, timeout_s=0.05).choose(crops, "mug")).outcome == "timeout"
    broken = await _reranker(lambda r: httpx.Response(500)).choose(crops, "mug")
    assert broken.outcome == "error"
    none = await _reranker(
        lambda r: httpx.Response(200, json={"choices": [{"message": {"content": '{"pick": null}'}}]})
    ).choose(crops, "mug")
    assert none.outcome == "none"


class _FakeMessages:
    """`client.messages.create` of the Anthropic SDK: records the request, answers `reply` (or raises it)."""

    def __init__(self, reply: Any, delay: float = 0.0) -> None:
        self.reply, self.delay, self.seen = reply, delay, {}

    async def create(self, **body: Any) -> Any:
        self.seen.update(body)
        await asyncio.sleep(self.delay)
        if isinstance(self.reply, Exception):
            raise self.reply
        return type("Message", (), {"content": [type("Block", (), {"text": self.reply})()]})()


def _claude(reply: Any, delay: float = 0.0, timeout_s: float = 1.0) -> tuple[ClaudeReranker, _FakeMessages]:
    messages = _FakeMessages(reply, delay)
    client = type("Client", (), {"messages": messages})()
    return ClaudeReranker("key", "claude-haiku-5-5", timeout_s=timeout_s, client=client), messages


async def test_the_claude_check_sends_the_montage_as_an_image_and_reads_the_same_answer() -> None:
    reranker, messages = _claude('{"pick": 2, "why": "black"}')
    verdict = await reranker.choose([np.zeros((40, 40, 3), np.uint8)] * 3, "black charger")
    assert (verdict.outcome, verdict.pick, verdict.why) == ("pick", 1, "black")
    image, text = messages.seen["messages"][0]["content"]
    assert image["type"] == "image" and image["source"]["media_type"] == "image/jpeg"
    assert cv2.imdecode(np.frombuffer(base64.b64decode(image["source"]["data"]), np.uint8), 1) is not None
    assert text["type"] == "text" and "black charger" in text["text"] and "3 numbered" in text["text"]
    assert messages.seen["thinking"] == {"type": "disabled"} and messages.seen["model"] == "claude-haiku-5-5"
    assert (await reranker.warm()).outcome == "none"  # nothing local to warm


async def test_the_claude_check_never_raises() -> None:
    crops = [np.zeros((40, 40, 3), np.uint8)] * 2
    slow, _ = _claude('{"pick": 1}', delay=1.0, timeout_s=0.05)
    assert (await slow.choose(crops, "mug")).outcome == "timeout"
    broken, _ = _claude(RuntimeError("no network"))
    assert (await broken.choose(crops, "mug")).outcome == "error"
    none, _ = _claude('{"pick": null, "why": "no mug"}')
    assert (await none.choose(crops, "mug")).outcome == "none"


def test_the_picture_check_follows_the_provider(clean_env: pytest.MonkeyPatch) -> None:
    claude = reranker_from(Settings(_env_file=None, llm_provider="anthropic", anthropic_api_key="k"))
    assert isinstance(claude, ClaudeReranker) and claude.timeout_s == 4.0
    local = reranker_from(Settings(_env_file=None, llm_provider="local"))
    assert type(local) is Reranker and local.timeout_s == 1.5


def test_split_name_moves_description_words_out_of_the_name() -> None:
    from basir.ask.tools import split_name

    assert split_name("Wooden chair") == ("chair", ["wooden"], "")
    assert split_name("small red mug next to the lamp") == ("mug", ["small", "red"], "lamp")
    assert split_name("water bottle") == ("water bottle", [], "")
    assert split_name("red") == ("red", [], "")  # a lone word stays the name


async def test_run_tool_reads_a_description_left_in_the_english_name() -> None:
    seen: dict[str, Any] = {}

    class Described:
        async def find(self, phrase: str, since: Any = None, phrase_en: Any = None, **kwargs: Any) -> Any:
            seen.update(phrase_en=phrase_en, **kwargs)
            return FindResult(phrase, "not_found", "")

    await run_tool("find_object", {"phrase": "الكرسي الخشب", "phrase_en": "wooden chair"}, Described())  # type: ignore[arg-type]
    assert (seen["phrase_en"], seen["describe"]) == ("chair", Description(("wooden",)))


async def test_run_tool_reads_an_english_description_left_only_in_the_phrase() -> None:
    seen: dict[str, Any] = {}

    class Described:
        async def find(self, phrase: str, since: Any = None, phrase_en: Any = None, **kwargs: Any) -> Any:
            seen.update(phrase_en=phrase_en, **kwargs)
            return FindResult(phrase, "not_found", "")

    await run_tool("find_object", {"phrase": "thick book", "phrase_en": "book"}, Described())  # type: ignore[arg-type]
    assert (seen["phrase_en"], seen["describe"]) == ("book", Description(("thick",)))
    seen.clear()
    await run_tool("find_object", {"phrase": "الكتاب", "phrase_en": "book"}, Described())  # type: ignore[arg-type]
    assert "describe" not in seen


async def test_warm_uses_a_long_timeout_once_and_keeps_the_short_one() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"pick": 1}'}}]})

    reranker = _reranker(handler, timeout_s=0.5)
    assert (await reranker.warm()).outcome == "pick" and reranker.timeout_s == 0.5
