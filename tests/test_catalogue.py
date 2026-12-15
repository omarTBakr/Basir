"""The object catalogue (basir/memory/catalogue.py), the Objects and Guide me routes (docs/33)."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from pathlib import Path
import time
from types import SimpleNamespace
from typing import Any

import cv2
from fastapi.testclient import TestClient
import numpy as np
import pytest

from basir.api.tabs import tab
from basir.memory.catalogue import Catalogue, Seen, _distinct, chunks, load_nouns, merge, thumbnail
from basir.memory.models import nms, prompt
from basir.memory.store import CatalogueObject, Keyframe, SessionFrame
from basir.spatial.directions import CurrentPose


def obj(
    label: str = "mug", xyz: tuple[float, ...] | None = (1.0, 0.0, 0.0), world: str = "home", **kw: Any
) -> CatalogueObject:
    base = dict(
        id="o1",
        world=world,
        label=label,
        xyz=xyz,
        first_seen=100.0,
        last_seen=100.0,
        sightings=1,
        keyframe_id="k1",
        box=(0, 0, 10, 10),
        score=0.5,
        thumb_path="objects/o1.jpg",
    )
    return CatalogueObject(**(base | kw))  # type: ignore[arg-type]


def seen(xyz: tuple[float, ...] | None = (1.2, 0.0, 0.0), score: float = 0.6, world: str = "home") -> Seen:
    return Seen("mug", score, (1, 1, 9, 9), "k2", 200.0, world, xyz)


# --- pure rules ------------------------------------------------------------------------


def test_the_noun_list_loads_and_chunks() -> None:
    nouns = load_nouns()
    assert len(nouns) >= 60 and "keys" in nouns and len(set(nouns)) == len(nouns)
    parts = chunks(nouns, 16)
    assert all(len(p) <= 16 for p in parts) and sum(len(p) for p in parts) == len(nouns)


def test_overlapping_boxes_of_one_noun_keep_the_best_and_other_nouns_stay() -> None:
    boxes = [
        {"box": [0, 0, 10, 10], "score": 0.3, "label": "mug"},
        {"box": [1, 1, 10, 10], "score": 0.5, "label": "mug"},  # overlaps the first: it wins
        {"box": [0, 0, 10, 10], "score": 0.2, "label": "cup"},  # same place, another noun: kept
        {"box": [50, 50, 60, 60], "score": 0.25, "label": "mug"},  # another mug elsewhere: kept
    ]
    assert [(b["label"], b["score"]) for b in nms(boxes)] == [("mug", 0.5), ("mug", 0.25), ("cup", 0.2)]
    assert prompt(" Water Bottle. ") == "a photo of a water bottle"


def test_a_nearby_sighting_merges_and_a_better_view_replaces_the_thumbnail() -> None:
    merged = merge([obj()], seen(), merge_m=0.5)
    assert merged.id == "o1" and merged.sightings == 2 and merged.last_seen == 200.0
    assert merged.xyz is not None and merged.xyz[0] == pytest.approx(1.1)  # running mean
    assert merged.keyframe_id == "k2" and merged.thumb_path is None  # better score: new best view
    worse = merge([obj(score=0.9)], seen(score=0.4), merge_m=0.5)
    assert worse.keyframe_id == "k1" and worse.thumb_path == "objects/o1.jpg"


def test_far_away_or_another_world_is_a_new_object() -> None:
    assert merge([obj()], seen(xyz=(3.0, 0.0, 0.0)), merge_m=0.5).id != "o1"
    assert merge([obj(world="other")], seen(), merge_m=0.5).id != "o1"


def test_unplaced_sightings_merge_per_world() -> None:
    assert merge([obj(xyz=None)], seen(xyz=None), merge_m=0.5).id == "o1"
    assert merge([obj()], seen(xyz=None), merge_m=0.5).id != "o1"  # a placed one is not the unplaced one


def test_duplicate_boxes_keep_the_best() -> None:
    boxes = [
        {"label": "mug", "box": [0, 0, 10, 10], "score": 0.5},
        {"label": "mug", "box": [1, 1, 10, 10], "score": 0.7},
        {"label": "cup", "box": [0, 0, 10, 10], "score": 0.4},
    ]
    assert [(b["label"], b["score"]) for b in _distinct(boxes)] == [("mug", 0.7), ("cup", 0.4)]


def test_the_thumbnail_is_a_square_jpeg() -> None:
    ok, jpeg = cv2.imencode(".jpg", np.full((120, 160, 3), 200, np.uint8))
    assert ok
    mask = np.zeros((120, 160), np.uint8)
    mask[40:80, 60:100] = 255
    _, png = cv2.imencode(".png", mask)
    out = cv2.imdecode(np.frombuffer(thumbnail(jpeg.tobytes(), [60, 40, 100, 80], png.tobytes()), np.uint8), 1)
    assert out.shape == (160, 160, 3)


# --- the scan, on fakes ----------------------------------------------------------------


class FakeStore:
    def __init__(self, root: Path) -> None:
        self.keyframe_dir = root
        self.saved: dict[str, CatalogueObject] = {}
        self.marked: list[str] = []
        self.sightings: list[tuple[Any, ...]] = []
        depth = np.full((48, 64), 2.0, np.float32)
        self._depth = depth
        _, jpeg = cv2.imencode(".jpg", np.full((48, 64, 3), 128, np.uint8))
        (root / "kf.jpg").write_bytes(jpeg.tobytes())

    def path(self, kf: Keyframe) -> Path:
        return self.keyframe_dir / kf.jpeg_path

    async def depth(self, kf: Keyframe) -> np.ndarray:
        return self._depth

    async def session_frame(self, session: str) -> SessionFrame:
        return SessionFrame("home", (0.0, -1.0, 0.0))

    async def session_transform(self, session: str) -> np.ndarray | None:
        t = np.eye(4)
        t[0, 3] = 10.0  # relocalised: 10 m along x in the home world
        return t

    async def objects(
        self, world: str | None = None, label: str | None = None, limit: int = 200
    ) -> list[CatalogueObject]:
        return [
            o
            for o in self.saved.values()
            if (world is None or o.world == world) and (label is None or o.label == label)
        ]

    async def save_object(self, o: CatalogueObject) -> None:
        self.saved[o.id] = o

    async def mark_catalogued(self, keyframe_id: str) -> None:
        self.marked.append(keyframe_id)

    async def add_sighting(self, *args: Any) -> None:
        self.sightings.append(args)


class FakePerception:
    def __init__(self) -> None:
        self.prompts: list[list[str]] = []

    async def detect_nouns(self, jpeg: bytes, nouns: list[str]) -> list[dict[str, Any]]:
        self.prompts.append(nouns)
        if "mug" in nouns:
            return [
                {"label": "mug", "box": [16, 12, 48, 36], "score": 0.8},
                {"label": "mug", "box": [0, 0, 4, 4], "score": 0.1},
            ]
        return []

    async def segment(self, jpeg: bytes, box: list[float]) -> bytes:
        raise RuntimeError("no SAM here")  # the thumbnail is made without the mask


def keyframe(kid: str, t: float) -> Keyframe:
    k = {"fx": 50.0, "fy": 50.0, "cx": 32.0, "cy": 24.0, "width": 64, "height": 48}
    return Keyframe(kid, "cam", "sess", t, "kf.jpg", 64, 48, np.eye(4).flatten().tolist(), "kf.png", intrinsics=k)


def test_a_scan_places_merges_and_marks(tmp_path: Path) -> None:
    store, perception = FakeStore(tmp_path), FakePerception()
    cat = Catalogue(store, perception, ["keys", "mug", "chair"], chunk=2, min_score=0.35)
    first = asyncio.run(cat.scan(keyframe("k1", 100.0)))
    assert perception.prompts == [["keys", "mug"], ["chair"]]
    assert len(first) == 1 and first[0].label == "mug" and first[0].world == "home"
    assert first[0].xyz is not None and first[0].xyz[0] == pytest.approx(10.0, abs=0.3)  # through the transform
    assert first[0].thumb_path is not None and (tmp_path / first[0].thumb_path).exists()
    second = asyncio.run(cat.scan(keyframe("k2", 200.0)))
    assert second[0].id == first[0].id and second[0].sightings == 2 and len(store.saved) == 1
    assert store.marked == ["k1", "k2"] and cat.scanned == 2
    # every placed box is also remembered, in the session's own coordinates (the transform is applied on reading)
    session, device, label, xyz, _score, t_wall, kid, _box, source = store.sightings[0]
    assert (session, device, label, kid, t_wall) == ("sess", "cam", "mug", "k1", 100.0) and len(store.sightings) == 2
    assert source == "explore"  # docs/57: the home scan marks its own "scan"
    assert xyz[0] == pytest.approx(0.0, abs=0.3) and xyz[2] == pytest.approx(2.0, abs=0.1)


def test_while_a_phone_explores_its_newest_keyframe_is_scanned_on_a_busy_worker(tmp_path: Path) -> None:
    store = FakeStore(tmp_path)
    asked: list[bool] = []

    async def uncatalogued(limit: int, newest: bool = False) -> list[Keyframe]:
        asked.append(newest)
        return [keyframe("fresh", time.time())] if newest else []

    store.uncatalogued = uncatalogued  # type: ignore[method-assign]

    async def scenario() -> None:
        cat = Catalogue(store, FakePerception(), ["mug"], idle_s=0.5, idle_for=lambda: 0.0, explore_s=0.05)
        cat.start()
        await asyncio.sleep(0.2)
        await cat.stop()

    asyncio.run(scenario())
    assert asked and all(asked) and "fresh" in store.marked and store.sightings


def test_the_scan_waits_for_an_idle_worker(tmp_path: Path) -> None:
    store = FakeStore(tmp_path)
    calls: list[int] = []

    async def uncatalogued(limit: int) -> list[Keyframe]:
        calls.append(limit)
        return []

    store.uncatalogued = uncatalogued  # type: ignore[attr-defined]

    async def scenario(idle: float) -> None:
        cat = Catalogue(store, FakePerception(), ["mug"], idle_s=0.5, idle_for=lambda: idle, poll_s=0.01)
        cat.start()
        await asyncio.sleep(0.1)
        await cat.stop()

    asyncio.run(scenario(0.0))
    assert calls == []  # busy worker: never asked the database
    asyncio.run(scenario(5.0))
    assert calls


# --- routes ----------------------------------------------------------------------------


class RouteStore:
    def __init__(self, root: Path, objects: list[CatalogueObject]) -> None:
        self.keyframe_dir = root
        self._objects = {o.id: o for o in objects}

    async def objects(
        self, world: str | None = None, label: str | None = None, limit: int = 200
    ) -> list[CatalogueObject]:
        return [
            o
            for o in self._objects.values()
            if (world is None or o.world == world) and (label is None or o.label == label)
        ]

    async def get_object(self, object_id: str) -> CatalogueObject | None:
        return self._objects.get(object_id)

    async def uncatalogued_count(self) -> int:
        return 3

    async def clear_objects(self) -> int:
        n = len(self._objects)
        self._objects.clear()
        return n


MUG_ID = "00000000-0000-0000-0000-000000000001"


@pytest.fixture
def with_objects(client: TestClient, tmp_path: Path) -> TestClient:
    (tmp_path / "objects").mkdir()
    (tmp_path / "objects" / "mug.jpg").write_bytes(b"\xff\xd8thumb")
    mug = obj(id=MUG_ID, xyz=(1.0, 0.0, 2.0), world="w1", thumb_path="objects/mug.jpg", last_seen=time.time() - 120)
    keys = obj(id="00000000-0000-0000-0000-000000000002", label="keys", xyz=None, world="w1", thumb_path=None)
    client.app.state.memory = SimpleNamespace(store=RouteStore(tmp_path, [mug, keys]))  # type: ignore[attr-defined]
    return client


def test_the_tabs_are_built_now() -> None:
    assert tab("objects").enabled and tab("guide").enabled  # type: ignore[union-attr]


def test_objects_api_page_and_thumbnail(with_objects: TestClient) -> None:
    data = with_objects.get("/api/objects", params={"label": "mug"}).json()
    assert data["on"] and data["pending"] == 3 and [o["label"] for o in data["objects"]] == ["mug"]
    page = with_objects.get("/partials/objects").text
    assert "mug" in page and "keys" in page and "Guide me" in page and "no position" in page
    assert with_objects.get(f"/objects/{MUG_ID}/thumb.jpg").content == b"\xff\xd8thumb"
    assert with_objects.get("/objects/not-a-uuid/thumb.jpg").status_code == 404
    assert with_objects.get("/objects").status_code == 200
    assert with_objects.post("/api/objects/clear").json() == {"removed": 2}


def test_objects_without_memory_say_why(client: TestClient) -> None:
    assert client.get("/api/objects").json()["on"] is False


class FakeGuidance:
    def __init__(self) -> None:
        self.started: list[tuple[str, str, Any]] = []
        self.stopped: list[str] = []

    def start(self, device: str, phrase: str, targets: list[Any], sink: Any, say: Any = None, lang: str = "en") -> None:
        self.started.append((device, phrase, targets[0]))

    def stop(self, device: str, why: str) -> None:
        self.stopped.append(device)

    def replan(self, device: str) -> bool:
        return device == "cam"

    def view(self, device: str) -> dict[str, Any] | None:
        return {"guide": {"text": "go forward 2.0 m", "phrase": "mug", "distance_m": 2.0, "state": "guiding"}}


def test_guide_starts_from_an_object_in_the_phone_world(with_objects: TestClient) -> None:
    state = with_objects.app.state.ingest  # type: ignore[attr-defined]
    fake = state.guidance = FakeGuidance()
    try:
        body = {"device": "cam", "object_id": MUG_ID}
        assert with_objects.post("/api/guide", json=body).status_code == 409  # no pose yet
        state.poses["cam"] = CurrentPose("cam", "s", np.eye(4), time.time(), (0.0, 1.0, 0.0), "w2")
        assert "w2" in with_objects.post("/api/guide", json=body).json()["detail"]  # another world
        state.poses["cam"] = replace(state.poses["cam"], world="w1")
        r = with_objects.post("/api/guide", json=body).json()
        assert r["started"] and r["label"] == "mug" and not r["phone_hears"]
        assert fake.started[0][2].xyz.tolist() == [1.0, 0.0, 2.0]
        assert with_objects.post("/api/guide", json={"device": "cam", "phrase": "Mug"}).json()["started"]
        assert with_objects.post("/api/guide", json={"device": "cam", "phrase": "keys"}).status_code == 404
        assert with_objects.post("/api/guide/replan", json={"device": "cam"}).json() == {"replanned": True}
        assert with_objects.post("/api/guide/stop", json={"device": "cam"}).json() == {"stopped": True}
        assert fake.stopped == ["cam"]
        assert with_objects.get("/api/guide/cam").json()["active"]
        assert with_objects.get(f"/guide?object={MUG_ID}").status_code == 200
    finally:
        state.guidance = None
        state.poses.pop("cam", None)


def test_guide_without_guidance_is_refused(client: TestClient) -> None:
    assert client.post("/api/guide/stop", json={"device": "cam"}).status_code == 503
