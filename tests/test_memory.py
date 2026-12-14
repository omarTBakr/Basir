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
from basir.memory.service import KeyframeMemory, WorkerPerception
from basir.memory.store import Keyframe, NewKeyframe, SessionFrame, memory_dsn, session_root
from basir.spatial.directions import CurrentPose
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
        self.depths: dict[str, float] = {}  # keyframe id → constant depth (m)
        self.worlds: dict[str, str] = {}  # session → world
        self.transforms: dict[str, np.ndarray] = {}  # session → T_world_session (relocalised sessions)
        for kf in keyframes:
            (root / kf.jpeg_path).parent.mkdir(parents=True, exist_ok=True)
            (root / kf.jpeg_path).write_bytes(_jpeg())

    async def count(self) -> int:
        return len(self.keyframes)

    async def nearest(
        self, text_embedding: np.ndarray, k: int, since: float | None = None, session: str | None = None
    ) -> list[Keyframe]:
        found = [kf for kf in self.keyframes if since is None or kf.t_wall >= since]
        if session is not None:
            found = [kf for kf in found if session_root(kf.session) == session]
        return sorted(found, key=lambda kf: kf.similarity, reverse=True)[:k]

    async def latest_session(self, device: str) -> str | None:
        mine = [kf for kf in self.keyframes if kf.device == device]
        return session_root(max(mine, key=lambda kf: kf.t_wall).session) if mine else None

    async def cached_boxes(self, keyframe_ids: list[str], phrase: str, model: str) -> dict[str, list[dict[str, Any]]]:
        return {k: self.cache[(k, phrase, model)] for k in keyframe_ids if (k, phrase, model) in self.cache}

    async def cache_boxes(self, keyframe_id: str, phrase: str, model: str, boxes: list[dict[str, Any]]) -> None:
        self.cache[(keyframe_id, phrase, model)] = boxes

    def path(self, keyframe: Keyframe) -> Path:
        return self.root / keyframe.jpeg_path

    async def session_frame(self, session: str) -> SessionFrame:
        return SessionFrame(self.worlds.get(session, session), (0.0, 0.0, 1.0))

    async def session_transform(self, session: str) -> np.ndarray | None:
        return self.transforms.get(session)

    async def depth(self, keyframe: Keyframe) -> np.ndarray | None:
        d = self.depths.get(keyframe.id)
        return None if d is None else np.full((keyframe.height, keyframe.width), d, np.float32)


class FakePerception:
    detector_name = "fake-dino"

    def __init__(self, scores: dict[int, float]) -> None:
        self.scores = scores  # call order index → box score
        self.detect_calls = 0
        self.phrases: list[str] = []

    async def embed_text(self, texts: list[str]) -> np.ndarray:
        return np.ones((len(texts), 4), np.float32) / 2

    async def segment(self, jpeg: bytes, box: list[float]) -> bytes:
        self.segment_calls = getattr(self, "segment_calls", 0) + 1
        mask = np.zeros((480, 640), np.uint8)
        x0, y0, x1, y1 = (round(v) for v in box)
        mask[y0:y1, x0:x1] = 255
        return cv2.imencode(".png", mask)[1].tobytes()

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


# --- Phase 3: positions, places, directions ----------------------------------------------------

INTRINSICS = {"fx": 500.0, "fy": 500.0, "cx": 320.0, "cy": 240.0, "width": 640, "height": 480}
FACING_X = [0, 0, 1, 0, -1, 0, 0, 0, 0, -1, 0, 1.4, 0, 0, 0, 1]  # z-up world, camera looks along +x at 1.4 m


def _posed(kid: str, t_wall: float, session: str = "s1", similarity: float = 0.1, device: str = "sim") -> Keyframe:
    return Keyframe(
        kid,
        device,
        session,
        t_wall,
        f"{session}/{kid}.jpg",
        640,
        480,
        [float(v) for v in FACING_X],
        f"{session}/{kid}.png",
        similarity,
        INTRINSICS,
    )


class Poses:
    def __init__(self, pose: CurrentPose | None) -> None:
        self.pose = pose
        self.asked: list[str | None] = []

    def current_pose(self, device: str | None = None) -> CurrentPose | None:
        self.asked.append(device)
        return self.pose


async def test_sightings_in_the_same_place_are_one_object_and_another_place_is_kept(tmp_path: Path) -> None:
    now = time.time()
    keyframes = [_posed("a", now - 60, similarity=0.3), _posed("b", now - 900, similarity=0.2), _posed("c", now - 1800)]
    store = FakeStore(tmp_path, keyframes)
    store.depths = {"a": 2.0, "b": 2.1, "c": 4.0}  # a and b: the same spot; c: 2 m further
    result = await MemoryLocator(store, FakePerception({0: 0.9, 1: 0.8, 2: 0.7})).find("keys", phrase_en="keys")
    assert [s.keyframe_id for s in result.sightings] == ["a", "c"]
    assert result.sightings[0].position is not None and result.sightings[0].position[0] == pytest.approx(2.0, abs=0.05)
    assert result.sightings[0].directions is None  # nobody's current pose: where, but no way there


async def test_a_relocalised_session_is_placed_through_its_transform(tmp_path: Path) -> None:
    store = FakeStore(tmp_path, [_posed("a", time.time() - 60, session="late")])
    store.depths = {"a": 2.0}
    shift = np.eye(4)
    shift[1, 3] = 5.0
    own = (await MemoryLocator(store, FakePerception({0: 0.9})).find("keys", phrase_en="keys")).sightings[0].position
    store.worlds, store.transforms = {"late": "home"}, {"late": shift}
    result = await MemoryLocator(store, FakePerception({0: 0.9})).find("keys", phrase_en="keys")
    position = result.sightings[0].position
    assert own is not None and position is not None and result.sightings[0].world == "home"
    assert np.allclose(np.subtract(position, own), [0.0, 5.0, 0.0], atol=0.01)


async def test_directions_come_from_the_asking_phone_in_the_same_world(tmp_path: Path) -> None:
    now = time.time()
    store = FakeStore(tmp_path, [_posed("a", now - 60, session="room")])
    store.depths, store.worlds = {"a": 2.0}, {"room": "tum-freiburg1"}
    behind = np.array(FACING_X, dtype=np.float64).reshape(4, 4) @ np.diag([-1.0, 1.0, -1.0, 1.0])  # turned around
    here = CurrentPose("sim", "desk", behind, now, (0.0, 0.0, 1.0), "tum-freiburg1")
    poses = Poses(here)
    found = await MemoryLocator(store, FakePerception({0: 0.9}), poses=poses).find(
        "keys", phrase_en="keys", from_device="sim"
    )
    assert poses.asked == ["sim"]
    # The box is in the image's top-left: seen from behind, the object is behind and to the right, and higher.
    direction = found.sightings[0].direction
    assert direction is not None and 120 < direction["bearing_deg"] < 170 and direction["height_m"] > 0.25
    assert (
        found.sightings[0].directions
        == "at 5 o'clock, to your right, about 3 steps away (2.3 m), higher than your phone"
    )

    elsewhere = CurrentPose("phone", "phone_x", behind, now, (0.0, 1.0, 0.0), "phone_x")
    other = await MemoryLocator(store, FakePerception({0: 0.9}), poses=Poses(elsewhere)).find("keys", phrase_en="keys")
    assert other.sightings[0].position is not None and other.sightings[0].directions is None  # another world


async def test_a_keyframe_without_depth_falls_back_to_time_apart(tmp_path: Path) -> None:
    now = time.time()
    store = FakeStore(tmp_path, [_posed("a", now - 60, similarity=0.3), _posed("b", now - 900)])
    result = await MemoryLocator(store, FakePerception({0: 0.9, 1: 0.8})).find("keys", phrase_en="keys")
    assert [s.keyframe_id for s in result.sightings] == ["a", "b"] and result.sightings[0].position is None


async def test_a_mask_is_made_once_for_the_locator_and_the_picture() -> None:
    class Backend:
        calls = 0

        async def request(self, kind: str, payload: Any) -> bytes:
            Backend.calls += 1
            return b"png"

    perception = WorkerPerception(Backend())
    assert await perception.segment(b"jpeg", [1.0, 2.0, 3.0, 4.0]) == b"png"
    assert await perception.segment(b"jpeg", [1.0, 2.0, 3.0, 4.04]) == b"png"  # same box at 0.1 px
    await perception.segment(b"other", [1.0, 2.0, 3.0, 4.0])
    assert Backend.calls == 2


# --- latency: two-stage detection, one mask -------------------------------------------------


def _many(n: int, now: float) -> list[Keyframe]:
    return [_kf(f"k{i}", now - 60, similarity=0.30 - i * 0.005) for i in range(n)]


async def test_a_confident_first_stage_skips_the_second(tmp_path: Path) -> None:
    now = time.time()
    perception = FakePerception({0: 0.8})
    locator = MemoryLocator(FakeStore(tmp_path, _many(20, now)), perception, top_k=20, first_k=8, confident=0.5)
    result = await locator.find("keys")
    t = locator.last_timings
    assert result.status == "found" and perception.detect_calls == 1 and t.detected == 8 and t.stages == 1


async def test_an_unsure_first_stage_detects_the_rest(tmp_path: Path) -> None:
    now = time.time()
    perception = FakePerception({0: 0.4})  # seen, but below `confident`
    locator = MemoryLocator(FakeStore(tmp_path, _many(20, now)), perception, top_k=20, first_k=8, confident=0.5)
    await locator.find("keys")
    t = locator.last_timings
    assert perception.detect_calls == 2 and t.detected == 20 and t.stages == 2
    # Without staging everything goes in one call.
    plain = FakePerception({0: 0.4})
    await MemoryLocator(FakeStore(tmp_path / "b", _many(20, now)), plain, top_k=20).find("keys")
    assert plain.detect_calls == 1


async def test_the_first_stage_favours_recent_frames_not_only_similar_ones(tmp_path: Path) -> None:
    now = time.time()
    old = [_kf(f"old{i}", now - 7200, similarity=0.20 - i * 0.01) for i in range(9)]
    recent = _kf("recent", now - 60, similarity=0.11)  # the least similar, but a minute old
    store = FakeStore(tmp_path, [*old, recent])
    locator = MemoryLocator(store, FakePerception({0: 0.9}), top_k=10, first_k=7, confident=0.5)
    await locator.find("keys")
    detected = {kid for kid, _, _ in store.cache}
    assert len(detected) == 7 and "recent" in detected and "old8" not in detected


async def test_only_the_best_candidate_gets_a_mask(tmp_path: Path) -> None:
    now = time.time()
    frames = [_posed(f"k{i}", now - 60 * i) for i in range(4)]
    store = FakeStore(tmp_path, frames)
    for kf in frames:
        store.depths[kf.id] = 2.0
    perception = FakePerception({0: 0.9, 1: 0.8, 2: 0.7, 3: 0.6})  # all four frames see it
    locator = MemoryLocator(store, perception, top_k=4)
    result = await locator.find("keys")
    t = locator.last_timings
    assert result.status == "found" and t.placed == 4  # every candidate has a position (box for the others)
    assert getattr(perception, "segment_calls", 0) == 1 and t.masked == 1


def test_question_time_models_stay_loaded_unless_an_idle_limit_is_set() -> None:
    from basir.memory.models import PerceptionModel

    model = PerceptionModel.__new__(PerceptionModel)  # no weights: only the idle logic
    model.device, model._dino, model._sam, model._last_query = "cpu", object(), object(), 0.0
    model.idle_unload_s = 0.0
    model.idle()
    assert model._dino is not None and model._sam is not None  # 0 = resident (the default)
    model.idle_unload_s = 1.0
    model.idle()
    assert model._dino is None and model._sam is None


# --- separate sessions (docs/35) ------------------------------------------------------------


def test_a_segment_or_relocalised_session_belongs_to_its_phone_session() -> None:
    assert session_root("phone_a_20261208-120000") == "phone_a_20261208-120000"
    assert session_root("phone_a_20261208-120000.s2") == "phone_a_20261208-120000"
    assert session_root("phone_a_20261208-120000.s2.h") == "phone_a_20261208-120000"
    assert session_root("phone_my.phone_20261208-120000") == "phone_my.phone_20261208-120000"  # a dotted device id


def _sessions_store(tmp_path: Path, now: float) -> FakeStore:
    keyframes = [
        _posed("mine", now - 60, session="phone_a_1", similarity=0.2, device="a"),
        _posed("mine-seg", now - 30, session="phone_a_1.s1", similarity=0.25, device="a"),
        _posed("old", now - 9000, session="phone_a_0", similarity=0.4, device="a"),
        _posed("other", now - 10, session="phone_b_1", similarity=0.5, device="b"),
    ]
    store = FakeStore(tmp_path, keyframes)
    store.depths = {kf.id: 2.0 for kf in keyframes}
    return store


def _seen(result: Any) -> set[str]:
    return {s.keyframe_id for s in result.sightings}


async def test_a_phone_question_searches_only_its_own_session(tmp_path: Path) -> None:
    now = time.time()
    store = _sessions_store(tmp_path, now)
    here = CurrentPose("a", "phone_a_1.s1", np.eye(4), now, (0.0, -1.0, 0.0), "phone_a_1.s1")
    locator = MemoryLocator(store, FakePerception({0: 0.9, 1: 0.8, 2: 0.7}), poses=Poses(here), separate_sessions=True)
    result = await locator.find("keys", phrase_en="keys", from_device="a")
    assert result.status == "found" and _seen(result) <= {"mine", "mine-seg"}  # not phone b, not a's old session


async def test_a_phone_not_streaming_searches_its_latest_session(tmp_path: Path) -> None:
    store = _sessions_store(tmp_path, time.time())
    locator = MemoryLocator(store, FakePerception({0: 0.9, 1: 0.8}), poses=Poses(None), separate_sessions=True)
    assert await locator.scope("a") == "phone_a_1"
    assert await locator.scope("never-streamed") == "never-streamed:none"
    nothing = await locator.find("keys", phrase_en="keys", from_device="never-streamed")
    assert nothing.status == "not_found" and "this session" in nothing.message


async def test_the_console_and_shared_mode_search_every_session(tmp_path: Path) -> None:
    store = _sessions_store(tmp_path, time.time())
    separate = MemoryLocator(store, FakePerception({0: 0.9}), poses=Poses(None), separate_sessions=True)
    shared = MemoryLocator(store, FakePerception({0: 0.9}), poses=Poses(None))
    assert await separate.scope(None) is None  # the Console asks without a phone
    assert await shared.scope("a") is None
    assert "other" in _seen(await shared.find("keys", phrase_en="keys", from_device="a"))


def test_a_sighting_without_a_keyframe_has_no_picture(client: Any) -> None:
    """2026-12-14: a link with an empty keyframe id reached the database as uuid '' (a 500)."""
    links = client.app.state.sighting_links
    e = int(time.time()) + 60
    query = {"k": "", "b": "1.0", "p": "lamp", "e": e, "s": links._sign("", "1.0", "lamp", e)}
    response = client.get("/memory/sighting.jpg", params=query)
    assert response.status_code == 404  # never the database's uuid error
