"""The robot's search (docs/61): the robot program's relay (robot/basir_robot/search.py) and the laptop's answer to a
stop's views (basir/api/ingest.py `search_look`)."""

from __future__ import annotations

import asyncio
import base64
import json
import time
from types import SimpleNamespace
from typing import Any

from basir_robot.camera import Shot
from basir_robot.search import SearchRelay
import numpy as np
import pytest

JPEG = b"\xff\xd8\xff\xe0" + b"0" * 32


class FakeRos:
    def __init__(self, listening: bool = True) -> None:
        self.listening = listening
        self.gotos: list[tuple[list[float], str]] = []
        self.searches: list[tuple[str, list[float] | None]] = []
        self.hints: list[dict[str, Any]] = []

    def goto(self, position: list[float], label: str) -> None:
        self.gotos.append((position, label))

    def search(self, label: str, target: list[float] | None = None, seen_from: list[float] | None = None) -> bool:
        if self.listening:
            self.searches.append((label, target))
            self.seen_from = seen_from
        return self.listening

    def search_hint(self, hint: dict[str, Any]) -> None:
        self.hints.append(hint)


class FakeCamera:
    def __init__(self) -> None:
        self.number = 0

    def latest(self) -> Shot:
        self.number += 1
        return Shot(time.monotonic(), JPEG, 64, 48, self.number)

    def close(self) -> None:
        pass


def _relay(ros: FakeRos, connected: bool = True) -> tuple[SearchRelay, list[dict[str, Any]]]:
    sent: list[dict[str, Any]] = []

    async def send(message: dict[str, Any]) -> bool:
        sent.append(message)
        return connected

    return SearchRelay(FakeCamera(), ros, send), sent


def test_a_remembered_thing_is_made_sure_of_without_searching() -> None:
    ros = FakeRos()
    relay, sent = _relay(ros)
    assert asyncio.run(relay.start(" keys "))
    assert sent == [{"type": "locate", "q": "keys", "sure": True}]
    assert (
        relay.located(
            {
                "type": "located",
                "q": "keys",
                "found": True,
                "position": [1, 2, 0.3],
                "label": "keys",
                "from": [0, 0, 0.6],
            }
        )
        is None
    )
    assert ros.searches == [("keys", [1.0, 2.0, 0.3])] and ros.gotos == []  # the scan node closes in on it
    assert ros.seen_from == [0, 0, 0.6]
    relay.located({"type": "located", "q": "cup", "found": True, "position": [3, 1, 0.8], "label": "cup"})
    assert ros.gotos == [([3, 1, 0.8], "cup")]  # "Take me there": straight to it


def test_an_unknown_thing_starts_the_search_and_take_me_there_does_not() -> None:
    ros = FakeRos()
    relay, _ = _relay(ros)
    assert relay.located({"type": "located", "q": "keys", "found": False}) is None  # a plain "Take me there"
    assert ros.searches == []
    asyncio.run(relay.start("keys"))
    assert relay.located({"type": "located", "q": "keys", "found": False}) is None
    assert ros.searches == [("keys", None)] and relay.label == "keys"


def test_a_search_before_navigation_is_up_says_why() -> None:
    relay, _ = _relay(FakeRos(listening=False))
    asyncio.run(relay.start("keys"))
    why = relay.located({"type": "located", "q": "keys", "found": False})
    assert why is not None and "starting" in why


def test_a_stops_views_go_to_the_laptop_and_its_answer_to_ros() -> None:
    ros = FakeRos()
    relay, sent = _relay(ros)

    async def stop() -> None:
        for i, bearing in enumerate((0.0, 1.2)):
            await relay.view(
                {"state": "looking", "search": "keys", "view": i, "x": 1.0, "y": 2.0, "bearing": bearing},
                time.monotonic() - 0.01,
            )
        await relay.looked("keys")

    asyncio.run(stop())
    message = sent[-1]
    assert message["type"] == "search_look" and message["q"] == "keys" and 3.0 <= message["since_s"] < 10
    assert [v["bearing"] for v in message["views"]] == [0.0, 1.2]
    assert base64.b64decode(message["views"][0]["jpeg"]) == JPEG
    assert relay.views == []
    relay.answered({"type": "search_look", "q": "keys", "found": False, "scores": [[1.0, 2.0, 0.0, 0.11]]})
    relay.answered(
        {
            "type": "search_look",
            "q": "keys",
            "found": True,
            "position": [3, 4, 0.5],
            "label": "keys",
            "from": [1, 2, 0.6],
        }
    )
    assert ros.hints == [
        {"scores": [[1.0, 2.0, 0.0, 0.11]], "found": None},
        {"scores": [], "found": {"x": 3.0, "y": 4.0, "z": 0.5, "label": "keys", "from": [1.0, 2.0, 0.6]}},
    ]


def test_no_laptop_lets_the_search_go_on_by_distance() -> None:
    ros = FakeRos()
    relay, _ = _relay(ros, connected=False)
    assert asyncio.run(relay.looked("keys")) is False
    assert ros.hints == [{"scores": [], "found": None}]


def test_other_scan_states_are_ignored() -> None:
    relay, _ = _relay(FakeRos())
    relay.on_state({"state": "looking"})  # the room scan's look-around: not a search
    relay.label, relay.views = "keys", []
    relay.on_state({"state": "not_found", "search": "keys"})
    assert relay.label is None


# ---- the laptop ----
def _socket(locator: Any) -> Any:
    state = SimpleNamespace(ask=SimpleNamespace(locator=locator), settings=SimpleNamespace(home_world="home"))
    return SimpleNamespace(app=SimpleNamespace(state=state))


class FakePerception:
    async def embed_images(self, jpegs: list[bytes]) -> np.ndarray:
        return np.array([[1.0, 0.0], [0.6, 0.8]])[: len(jpegs)]

    async def embed_text(self, texts: list[str]) -> np.ndarray:
        assert texts == ["a photo of a keys"]
        return np.array([[0.0, 2.0]])


class FakeLocator:
    def __init__(self, sightings: list[Any], checked: str = "confirmed") -> None:
        self.sightings, self.checked = sightings, checked
        self.perception = FakePerception()

    async def find(self, q: str, since_minutes: float | None = None, from_device: str | None = None) -> Any:
        self.since_minutes = since_minutes
        status = "found" if self.sightings else "not_found"
        return SimpleNamespace(
            sightings=self.sightings, phrase_en="keys", status=status, message="", checked=self.checked
        )


def _views(n: int = 2) -> list[dict[str, Any]]:
    jpeg = base64.b64encode(JPEG).decode()
    return [{"x": 1.0, "y": 2.0, "bearing": 0.6 * i, "jpeg": jpeg} for i in range(n)]


def test_search_look_scores_each_view_against_the_thing() -> None:
    from basir.api.ingest import _search_look

    state = SimpleNamespace(poses={"robot-1": SimpleNamespace(world="robot-map")})
    body = {"type": "search_look", "q": "keys", "views": _views()}
    locator = FakeLocator([])
    reply = asyncio.run(_search_look(_socket(locator), state, "robot-1", body))  # type: ignore[arg-type]
    assert reply["found"] is False
    assert [row[:3] for row in reply["scores"]] == [[1.0, 2.0, 0.0], [1.0, 2.0, 0.6]]
    assert [row[3] for row in reply["scores"]] == [0.0, 0.8]  # cosines, whatever the embeddings' lengths
    assert locator.since_minutes == 0.5  # only this stop's views (30 s when the robot does not say)
    json.dumps(reply)


def test_search_look_reports_a_sighting_on_the_robots_map() -> None:
    from basir.api.ingest import _search_look

    seen = SimpleNamespace(
        position=(3.0, 4.0, 0.5), world="robot-map", session="robot-1_x", seen="just now", seen_from=[1, 2, 0.6]
    )
    state = SimpleNamespace(poses={"robot-1": SimpleNamespace(world="robot-map")})
    body = {"type": "search_look", "q": "keys", "views": _views()}
    reply = asyncio.run(_search_look(_socket(FakeLocator([seen])), state, "robot-1", body))  # type: ignore[arg-type]
    assert reply["found"] is True and reply["position"] == [3.0, 4.0, 0.5] and reply["label"] == "keys"
    assert reply["from"] == [1.0, 2.0, 0.6]
    doubtful = FakeLocator([seen], checked="unsure")  # the picture check doubted it: keep looking
    reply = asyncio.run(_search_look(_socket(doubtful), state, "robot-1", body))  # type: ignore[arg-type]
    assert reply["found"] is False and len(reply["scores"]) == 2


def test_search_look_refuses_a_bad_body() -> None:
    from basir.api.ingest import _search_look

    state = SimpleNamespace(poses={})
    socket = _socket(FakeLocator([]))
    not_jpeg = [{"x": 0, "y": 0, "bearing": 0, "jpeg": base64.b64encode(b"GIF89a").decode()}]
    for views in ([], _views(9), [{"x": 0, "y": 0, "jpeg": "AAAA"}], not_jpeg, "x"):
        reply = asyncio.run(_search_look(socket, state, "robot-1", {"q": "keys", "views": views}))  # type: ignore[arg-type]
        assert reply["found"] is False and reply["scores"] == [] and "views" in reply["message"]


# ---- every picture of a stop (not only the kept keyframes) ----
def _real_views(bearings: tuple[float, ...] = (0.0, 0.6)) -> list[dict[str, Any]]:
    import cv2

    ok, jpeg = cv2.imencode(".jpg", np.zeros((100, 200, 3), np.uint8))
    assert ok
    data = base64.b64encode(jpeg.tobytes()).decode()
    return [{"x": 1.0, "y": 2.0, "bearing": b, "jpeg": data} for b in bearings]


class DetectingPerception(FakePerception):
    def __init__(self, boxes: list[list[dict[str, Any]]]) -> None:
        self.boxes = boxes

    async def detect(self, jpegs: list[bytes], phrase: str) -> list[list[dict[str, Any]]]:
        assert phrase == "keys"
        return self.boxes[: len(jpegs)]


class FakeReranker:
    top = 4

    def __init__(self, outcome: str, pick: int | None = 0) -> None:
        self.outcome, self.pick, self.asked = outcome, pick, 0

    async def choose(self, crops: list[np.ndarray], description: str) -> Any:
        self.asked = len(crops)
        return SimpleNamespace(outcome=self.outcome, pick=self.pick, why="")


def _detecting(boxes: list[list[dict[str, Any]]], reranker: Any = None) -> FakeLocator:
    locator = FakeLocator([])
    locator.perception = DetectingPerception(boxes)  # type: ignore[assignment]
    locator.det_min, locator.confident, locator.reranker = 0.35, 0.6, reranker  # type: ignore[attr-defined]
    return locator


def test_search_look_sees_the_thing_in_a_stops_own_picture_as_a_bearing() -> None:
    import math

    from basir.api.ingest import _search_look

    state = SimpleNamespace(poses={"robot-1": SimpleNamespace(world="robot-map")})
    # 90 degrees wide, 200 px: a box centred at x = 150 is 26.6 degrees right of the view, which is clockwise
    boxes: list[list[dict[str, Any]]] = [[], [{"box": [140, 40, 160, 60], "score": 0.5}]]
    reranker = FakeReranker("pick", 0)
    body = {"q": "keys", "views": _real_views(), "hfov_deg": 90}
    reply = asyncio.run(_search_look(_socket(_detecting(boxes, reranker)), state, "robot-1", body))  # type: ignore[arg-type]
    assert reply["found"] is True and reply["label"] == "keys" and "position" not in reply
    assert reply["ray"][:2] == [1.0, 2.0]
    assert reply["ray"][2] == pytest.approx(0.6 - math.atan(0.5), abs=1e-3)
    assert reranker.asked == 1
    json.dumps(reply)


def test_search_look_needs_the_picture_check_or_a_sure_box() -> None:
    from basir.api.ingest import _search_look

    state = SimpleNamespace(poses={"robot-1": SimpleNamespace(world="robot-map")})
    body = {"q": "keys", "views": _real_views()}
    weak: list[list[dict[str, Any]]] = [[{"box": [90, 40, 110, 60], "score": 0.5}], []]
    # the picture check says none of the crops shows it: keep looking (scores as before)
    seen = SimpleNamespace(
        position=(3.0, 4.0, 0.5), world="robot-map", session="robot-1_x", seen="just now", seen_from=[1, 2, 0.6]
    )
    locator = _detecting(weak, FakeReranker("none", None))
    locator.sightings = [seen]  # the memory would say yes: not asked again once the pictures were checked
    reply = asyncio.run(_search_look(_socket(locator), state, "robot-1", body))  # type: ignore[arg-type]
    assert reply["found"] is False and len(reply["scores"]) == 2
    reply = asyncio.run(_search_look(_socket(_detecting(weak, FakeReranker("timeout", None))), state, "robot-1", body))  # type: ignore[arg-type]
    assert reply["found"] is False
    # no picture check: a box under `confident` is not enough, one over it is
    reply = asyncio.run(_search_look(_socket(_detecting(weak)), state, "robot-1", body))  # type: ignore[arg-type]
    assert reply["found"] is False
    sure: list[list[dict[str, Any]]] = [[{"box": [90, 40, 110, 60], "score": 0.8}], []]
    reply = asyncio.run(_search_look(_socket(_detecting(sure)), state, "robot-1", body))  # type: ignore[arg-type]
    assert reply["found"] is True and reply["ray"][2] == pytest.approx(0.0, abs=1e-3)  # centred: the view's bearing


def test_the_relay_sends_the_field_of_view_and_passes_a_ray_on() -> None:
    ros = FakeRos()
    sent: list[dict[str, Any]] = []

    async def send(message: dict[str, Any]) -> bool:
        sent.append(message)
        return True

    relay = SearchRelay(FakeCamera(), ros, send, None, lambda: 70.0)
    asyncio.run(relay.looked("keys"))
    assert sent[-1]["hfov_deg"] == 70.0
    relay.answered({"type": "search_look", "q": "keys", "found": True, "ray": [1, 2, 0.5], "label": "keys"})
    assert ros.hints[-1] == {"scores": [], "found": {"ray": [1.0, 2.0, 0.5], "label": "keys"}}
