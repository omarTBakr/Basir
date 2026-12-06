"""The keyframe memory without GPU models: the gate, ranking, the locator, links, overlay, the service."""

from __future__ import annotations

import asyncio
from pathlib import Path
import time
from typing import Any

import cv2
import numpy as np
import pytest

from basir.api.memory import SightingLinks
from basir.api.worker import _perceive
from basir.ask.tools import Sighting
from basir.memory.gate import CandidateGate, Novelty, sharpness
from basir.memory.locator import Candidate, MemoryLocator, pick, rank
from basir.memory.models import mask_overlay
from basir.memory.service import KeyframeMemory
from basir.memory.store import Keyframe, NewKeyframe, memory_dsn
from utilities.config import Settings

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def _jpeg(sharp: bool = True, value: int = 0) -> bytes:
    image = np.zeros((240, 320, 3), np.uint8)
    image[::2, :] = 255  # stripes: lots of edges
    image[:, ::40] = value
    if not sharp:
        image = cv2.GaussianBlur(image, (31, 31), 12)
    return cv2.imencode(".jpg", image)[1].tobytes()


# --- the gate ---------------------------------------------------------------------------------


def test_blurred_frames_have_low_sharpness() -> None:
    assert sharpness(_jpeg(True)) > 10 * max(1.0, sharpness(_jpeg(False)))
    assert sharpness(b"not a jpeg") == 0.0


def test_colour_only_frames_pass_once_per_interval_and_only_when_sharp() -> None:
    gate = CandidateGate(interval_s=1.0, blur_min=50)
    sharp = _jpeg(True)
    assert gate.offer(sharp, 100.0, None)
    assert not gate.offer(sharp, 100.5, None)  # too soon
    assert not gate.offer(_jpeg(False), 101.2, None) and gate.blurred == 1
    assert gate.offer(sharp, 101.3, None)


def test_a_frame_much_softer_than_the_recent_ones_is_dropped_even_above_the_floor() -> None:
    gate = CandidateGate(interval_s=1.0, blur_min=0)  # no absolute floor: only the relative check
    for i in range(5):
        assert gate.offer(_jpeg(True), 100.0 + i, None)
    assert not gate.offer(_jpeg(False), 106.0, None) and gate.blurred == 1
    assert gate.offer(_jpeg(True), 107.0, None)


def test_with_a_pose_the_camera_must_move_or_turn() -> None:
    gate = CandidateGate(max_per_s=10, blur_min=0, move_m=0.15)
    pose = np.eye(4)
    assert gate.offer(_jpeg(), 0.0, pose)
    assert not gate.offer(_jpeg(), 1.0, pose)  # did not move
    moved = pose.copy()
    moved[0, 3] = 0.2
    assert gate.offer(_jpeg(), 2.0, moved)


def test_a_blurred_frame_does_not_move_the_pose_gate() -> None:
    gate = CandidateGate(max_per_s=10, blur_min=50, move_m=0.15)
    assert gate.offer(_jpeg(), 0.0, np.eye(4))
    moved = np.eye(4)
    moved[0, 3] = 0.2
    assert not gate.offer(_jpeg(False), 1.0, moved)
    assert gate.offer(_jpeg(), 2.0, moved)  # the sharp frame at the same place still counts as new


def test_novelty_drops_near_duplicates() -> None:
    novelty = Novelty(0.92)
    a = np.array([1.0, 0.0])
    assert novelty.keep(a)
    assert not novelty.keep(np.array([0.99, 0.141]) / np.linalg.norm([0.99, 0.141]))
    assert novelty.keep(np.array([0.0, 1.0]))


# --- ranking ----------------------------------------------------------------------------------


def _kf(kid: str, t_wall: float, similarity: float = 0.1, device: str = "realme-14") -> Keyframe:
    return Keyframe(kid, device, "s1", t_wall, f"s1/{kid}.jpg", 320, 240, similarity=similarity)


def test_rank_prefers_a_confident_recent_sighting() -> None:
    now = 10_000.0
    old_sure = Candidate(_kf("old", now - 7200, 0.12), [0, 0, 1, 1], 0.8)
    new_sure = Candidate(_kf("new", now - 60, 0.11), [0, 0, 1, 1], 0.8)
    new_unsure = Candidate(_kf("weak", now - 30, 0.12), [0, 0, 1, 1], 0.36)
    ranked = rank([old_sure, new_sure, new_unsure], {"old": 0.12, "new": 0.11, "weak": 0.12}, now)
    assert ranked[0].keyframe.id == "new"


def test_pick_keeps_older_sightings_only_when_far_apart_in_time() -> None:
    cands = [Candidate(_kf(str(i), t), [0, 0, 1, 1], 0.5) for i, t in enumerate([1000, 1010, 1300, 1310, 2000])]
    assert [c.keyframe.id for c in pick(cands)] == ["0", "2", "4"]


# --- the locator with fakes -------------------------------------------------------------------


class FakeStore:
    def __init__(self, root: Path, keyframes: list[Keyframe]) -> None:
        self.root = root
        self.keyframes = keyframes
        self.cache: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
        for kf in keyframes:
            (root / kf.jpeg_path).parent.mkdir(parents=True, exist_ok=True)
            (root / kf.jpeg_path).write_bytes(_jpeg())

    async def count(self) -> int:
        return len(self.keyframes)

    async def nearest(self, text_embedding: np.ndarray, k: int, since: float | None = None) -> list[Keyframe]:
        found = [kf for kf in self.keyframes if since is None or kf.t_wall >= since]
        return sorted(found, key=lambda kf: kf.similarity, reverse=True)[:k]

    async def cached_boxes(self, keyframe_ids: list[str], phrase: str, model: str) -> dict[str, list[dict[str, Any]]]:
        return {k: self.cache[(k, phrase, model)] for k in keyframe_ids if (k, phrase, model) in self.cache}

    async def cache_boxes(self, keyframe_id: str, phrase: str, model: str, boxes: list[dict[str, Any]]) -> None:
        self.cache[(keyframe_id, phrase, model)] = boxes

    def path(self, keyframe: Keyframe) -> Path:
        return self.root / keyframe.jpeg_path


class FakePerception:
    detector_name = "fake-dino"

    def __init__(self, scores: dict[int, float]) -> None:
        self.scores = scores  # call order index → box score
        self.detect_calls = 0
        self.phrases: list[str] = []

    async def embed_text(self, texts: list[str]) -> np.ndarray:
        return np.ones((len(texts), 4), np.float32) / 2

    async def detect(self, jpegs: list[bytes], phrase: str) -> list[list[dict[str, Any]]]:
        self.detect_calls += 1
        self.phrases.append(phrase)
        return [
            [{"box": [10.0, 10.0, 50.0, 60.0], "score": self.scores[i]}] if i in self.scores else []
            for i in range(len(jpegs))
        ]


async def test_an_empty_memory_says_nothing_is_remembered(tmp_path: Path) -> None:
    result = await MemoryLocator(FakeStore(tmp_path, []), FakePerception({})).find("keys")
    assert result.status == "no_memory"


async def test_found_returns_when_and_where_and_uses_the_english_name(tmp_path: Path) -> None:
    now = time.time()
    store = FakeStore(tmp_path, [_kf("a", now - 300, 0.15), _kf("b", now - 40, 0.12), _kf("c", now - 20, 0.10)])
    perception = FakePerception({1: 0.7})  # only "b" (second most similar) has the object
    result = await MemoryLocator(store, perception).find("مفاتيح", phrase_en="Keys")
    assert result.status == "found" and perception.phrases == ["keys"]
    best = result.sightings[0]
    assert (best.keyframe_id, best.device, best.box) == ("b", "realme-14", [10.0, 10.0, 50.0, 60.0])
    assert best.seen == "40 seconds ago" or best.seen == "41 seconds ago"


async def test_nothing_above_the_threshold_is_not_found_never_a_wrong_frame(tmp_path: Path) -> None:
    store = FakeStore(tmp_path, [_kf("a", time.time(), 0.2)])
    result = await MemoryLocator(store, FakePerception({0: 0.2}), det_min=0.35).find("keys", phrase_en="keys")
    assert result.status == "not_found" and result.sightings == []


async def test_asking_again_uses_the_detection_cache(tmp_path: Path) -> None:
    store = FakeStore(tmp_path, [_kf("a", time.time(), 0.2), _kf("b", time.time(), 0.1)])
    perception = FakePerception({0: 0.9})
    locator = MemoryLocator(store, perception)
    first = await locator.find("keys", phrase_en="keys")
    second = await locator.find("keys", phrase_en="keys")
    assert first.sightings[0].keyframe_id == second.sightings[0].keyframe_id == "a"
    assert perception.detect_calls == 1 and locator.last_timings.cached == 2


async def test_a_time_window_limits_the_search(tmp_path: Path) -> None:
    now = time.time()
    store = FakeStore(tmp_path, [_kf("old", now - 3600, 0.3)])
    result = await MemoryLocator(store, FakePerception({0: 0.9})).find("keys", since_minutes=10, phrase_en="keys")
    assert result.status == "not_found"


# --- links and overlay ------------------------------------------------------------------------


def test_sighting_links_are_signed_and_expire() -> None:
    links = SightingLinks(b"k" * 32)
    url = links.url(Sighting(1.0, "realme-14", "kf-1", 0.9, box=[1.0, 2.0, 3.0, 4.0]), "keys")
    query = dict(part.split("=", 1) for part in url.split("?", 1)[1].split("&"))
    k, b, p, e, s = query["k"], query["b"].replace("%2C", ","), query["p"], int(query["e"]), query["s"]
    assert links.verify(k, b, p, e, s)
    assert not links.verify("kf-2", b, p, e, s)  # another keyframe
    assert not links.verify(k, b, p, int(time.time()) - 1, links._sign(k, b, p, int(time.time()) - 1))  # expired
    assert not SightingLinks(b"x" * 32).verify(k, b, p, e, s)  # another Console


def test_signing_a_sighting_starts_its_render_once() -> None:
    calls: list[tuple[str, str, str]] = []

    async def render(k: str, b: str, p: str) -> bytes:
        calls.append((k, b, p))
        await asyncio.sleep(0.01)
        return b"jpeg"

    async def scenario() -> None:
        links = SightingLinks(b"k" * 32, renderer=render)
        links.url(Sighting(1.0, "realme-14", "kf-1", 0.9, box=[1.0, 2.0, 3.0, 4.0]), "keys")
        assert calls == [] and len(links._pending) == 1  # started, runs on the next loop turn
        assert await links.image("kf-1", "1.0,2.0,3.0,4.0", "keys") == b"jpeg"  # joins the render
        assert await links.image("kf-1", "1.0,2.0,3.0,4.0", "keys") == b"jpeg"  # cached
        assert len(calls) == 1 and links._pending == {}

    asyncio.run(scenario())


def test_the_overlay_keeps_the_size_and_tints_the_mask() -> None:
    jpeg = cv2.imencode(".jpg", np.full((60, 80, 3), 100, np.uint8))[1].tobytes()
    mask = np.zeros((60, 80), np.uint8)
    mask[10:30, 10:40] = 255
    out = cv2.imdecode(
        np.frombuffer(mask_overlay(jpeg, [10, 10, 40, 30], cv2.imencode(".png", mask)[1].tobytes(), "keys"), np.uint8),
        1,
    )
    assert out.shape == (60, 80, 3)
    assert abs(int(out[20, 25, 0]) - 100) > 40 and abs(int(out[50, 70, 0]) - 100) < 10  # inside tinted, outside not
    assert mask_overlay(jpeg, None, None, "مفاتيح")  # no box, Arabic label: still an image


# --- the worker's request dispatch ------------------------------------------------------------


def test_worker_requests_go_to_the_right_model_call() -> None:
    class Memory:
        def __init__(self) -> None:
            self.memory = {"siglip_gb": 0.4}

        def embed_images(self, jpegs: list[bytes]) -> str:
            return f"images:{len(jpegs)}"

        def embed_text(self, texts: list[str]) -> str:
            return f"text:{texts[0]}"

        def detect(self, jpegs: list[bytes], phrase: str) -> str:
            return f"detect:{len(jpegs)}:{phrase}"

        def segment(self, jpeg: bytes, box: list[float]) -> str:
            return f"segment:{box}"

    m = Memory()
    assert _perceive(m, "embed_images", [b"", b""]) == "images:2"
    assert _perceive(m, "embed_text", ["keys"]) == "text:keys"
    assert _perceive(m, "detect", ([b""], "keys")) == "detect:1:keys"
    assert _perceive(m, "segment", (b"", [1, 2, 3, 4])) == "segment:[1, 2, 3, 4]"
    assert _perceive(m, "memory", None) == {"siglip_gb": 0.4}
    with pytest.raises(ValueError):
        _perceive(m, "rm -rf", None)


# --- the service ------------------------------------------------------------------------------


class RecordingStore:
    def __init__(self) -> None:
        self.inserted: list[NewKeyframe] = []

    async def insert(self, frame: NewKeyframe) -> None:
        self.inserted.append(frame)


class ImageEmbedder:
    def __init__(self) -> None:
        self.calls = 0

    async def embed_images(self, jpegs: list[bytes]) -> np.ndarray:
        self.calls += 1
        # the same view gives the same embedding; a different view an orthogonal one
        return np.array([[1.0, 0.0] if j == jpegs[0] else [0.0, 1.0] for j in jpegs], np.float32)


async def test_the_service_stores_sharp_distinct_frames_only() -> None:
    store, embedder = RecordingStore(), ImageEmbedder()
    memory = KeyframeMemory(store, embedder, interval_s=1.0, blur_min=50)  # type: ignore[arg-type]
    memory.start()
    try:
        view = _jpeg(True, 0)
        assert memory.offer("p1", "s1", view, 100.0)
        assert not memory.offer("p1", "s1", view, 100.2)  # too soon
        assert not memory.offer("p1", "s1", _jpeg(False), 101.5)  # blurred
        assert memory.offer("p1", "s1", view, 102.0)  # same view again: embedded, then dropped as similar
        for _ in range(50):
            if memory.queue.empty() and embedder.calls >= 1:
                await asyncio.sleep(0.05)
                break
            await asyncio.sleep(0.02)
    finally:
        await memory.stop()
    assert len(store.inserted) == 1
    kept = store.inserted[0]
    assert (kept.device, kept.session, kept.width, kept.height, kept.pose) == ("p1", "s1", 320, 240, None)
    assert memory.status()["phones"]["p1"] == {"stored": 1, "blurred": 1}


def test_the_dsn_comes_from_the_stack_env(tmp_path: Path) -> None:
    env = tmp_path / "stack.env"
    env.write_text("POSTGRES_USER=basir\nPOSTGRES_PASSWORD=s3cret\nPOSTGRES_PORT=15433\n")
    settings = Settings(_env_file=tmp_path / "none.env")
    assert memory_dsn(settings, env) == "postgresql://basir:s3cret@127.0.0.1:15433/basir"
    assert (
        memory_dsn(Settings(_env_file=tmp_path / "none.env", memory_db_url="postgresql://x/y"), env)
        == "postgresql://x/y"
    )
