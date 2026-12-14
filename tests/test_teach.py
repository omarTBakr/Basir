"""The front camera for faces, the phone owner's face, and objects Basir is not sure about (docs/42). The models are
faked; `tests/test_memory_store.py` checks the store against Postgres."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import time
from types import SimpleNamespace
from typing import Any
import uuid

from fastapi.testclient import TestClient
import numpy as np
import pytest

from basir.api.protocol import FrameHeader, ProtocolError, decode_frame, encode_frame
from basir.ask.llm import Finished, TextDelta, ToolCall
from basir.ask.session import AskSession
from basir.ask.tools import TEACH_TOOL_NAMES, NoMemoryYet, asks_object, run_teach_tool
from basir.memory.store import CatalogueObject, session_root
from basir.people.service import (
    ASK_NAME_LINE,
    ENROL_DONE_LINE,
    ENROL_FAILED_LINE,
    SEEN_FRONT_LINE,
    PeopleService,
)
from basir.teach.service import ASK_LINE, GUESS_LINE, TeachOptions, TeachService, crop_jpeg, unsure_boxes
from tests.test_people import (
    AHMED,
    FRAME_JPEG,
    ROOT,
    SARA,
    FakeAsk,
    FakeStore,
    RouteStore,
    ScriptedLLM,
    face,
    frame,
    service,
    unit,
)

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


OWNER = unit(7)


def look_unit(seed: int, near: np.ndarray | None = None, noise: float = 0.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.normal(size=768).astype(np.float32)
    if near is not None:
        v = near + noise * v / np.linalg.norm(v)
    return (v / np.linalg.norm(v)).astype(np.float32)


MONITOR, KETTLE = look_unit(11), look_unit(12)


# --- the wire format ----------------------------------------------------------------------------------


def test_a_front_frame_says_so_and_enrol_needs_the_front_camera() -> None:
    header, _, _ = decode_frame(
        encode_frame(FrameHeader(seq=1, timestamp=0.0, camera="front", enrol=True), b"\xff\xd8")
    )
    assert header.camera == "front" and header.enrol
    back, _, _ = decode_frame(encode_frame(FrameHeader(seq=1, timestamp=0.0, enrol=True), b"\xff\xd8"))
    assert back.camera == "back" and not back.enrol  # enrol only means something for the front camera
    raw = json.dumps({"seq": 1, "timestamp": 0, "camera": "side"}).encode()
    with pytest.raises(ProtocolError, match="camera"):
        decode_frame(len(raw).to_bytes(4, "big") + raw + b"\xff\xd8")


# --- the front camera and the owner's face ---------------------------------------------------------------


class OwnerStore(FakeStore):
    def __init__(self) -> None:
        super().__init__()
        self.faces_of: dict[str, list[np.ndarray]] = {}
        self.names: dict[str, dict[str, Any]] = {}
        self.thumbs: dict[str, bytes | None] = {}

    async def owner_faces(self, device: str) -> list[np.ndarray]:
        return list(self.faces_of.get(device, []))

    async def set_owner(self, device: str, faces: list[np.ndarray], thumb_jpeg: bytes | None = None) -> None:
        self.faces_of[device], self.thumbs[device] = list(faces), thumb_jpeg

    async def delete_owner(self, device: str) -> bool:
        self.names.pop(device, None)
        return self.faces_of.pop(device, None) is not None

    async def owner(self, device: str) -> dict[str, Any] | None:
        if device not in self.faces_of:
            return None
        return dict(self.names.get(device, {"name": None, "name_asked": None}))

    async def set_owner_name(self, device: str, name: str | None) -> bool:
        if device not in self.faces_of:
            return False
        self.names.setdefault(device, {"name": None, "name_asked": None})["name"] = name
        return True

    async def owner_name_asked(self, device: str) -> None:
        self.names.setdefault(device, {"name": None, "name_asked": None})["name_asked"] = time.time()

    async def owners(self) -> list[dict[str, Any]]:
        return [
            {
                "device": d,
                "created": time.time(),
                "thumb_path": None,
                "faces": len(f),
                "name": self.names.get(d, {}).get("name"),
            }
            for d, f in self.faces_of.items()
        ]


def front_frame(wall: float, enrol: bool = False) -> Any:
    f = frame(wall)
    f.header = SimpleNamespace(pose=None, intrinsics=None, depth=None, camera="front", enrol=enrol)
    return f


async def see(svc: PeopleService, faces: list[Any], wall: float, camera: str = "back") -> list[Any]:
    phone = svc._phone("p1", session_root(ROOT))
    f = front_frame(wall) if camera == "front" else frame(wall)
    return await svc.see("p1", phone, faces, f, None, wall, camera)


async def test_the_owner_is_never_asked_about_but_shown_as_you() -> None:
    ask, store = FakeAsk(), OwnerStore()
    store.faces_of["p1"] = [OWNER]
    store.names["p1"] = {"name": None, "name_asked": time.time()}  # the name was asked today: not again
    svc = service(ask, store)
    t0 = time.time()
    for i in range(10):
        seen = await see(svc, [face(unit(70, OWNER, 0.3))], t0 + i * 0.5, "front")
        assert seen == []  # never matched against the session's people
    assert ask.said == [] and svc.phones["p1"].unknown == []  # no flip: nothing said
    tags = [e for e in ask.sent if e["type"] == "people"]
    assert tags[-1]["camera"] == "front" and tags[-1]["faces"] == [
        {"box": [200, 100, 300, 230], "name": None, "owner": True}
    ]
    live = svc.live("p1", t0 + 4.5)
    assert [(f["kind"], f["camera"]) for f in live["faces"]] == [("owner", "front")]


async def test_a_look_to_learn_the_face_is_not_a_flip() -> None:
    ask, store = FakeAsk(), OwnerStore()
    store.faces_of["p1"] = [OWNER]
    store.names["p1"] = {"name": "Omar", "name_asked": None}
    svc = service(ask, store)
    t0 = time.time()
    svc.flipped("p1", "front", look=True)  # Learn my face from the back camera: one short look
    for i in range(3):
        await see(svc, [face(OWNER)], t0 + i, "front")
    assert ask.said == [] and svc.facing["p1"] == "front"
    svc.flipped("p1", "back", look=True)
    svc.flipped("p1", "front")  # a real flip still greets once
    await see(svc, [face(OWNER)], t0 + 5, "front")
    assert len(ask.said) == 1


async def test_after_a_flip_basir_says_once_that_it_sees_you() -> None:
    from basir.people.service import OWNER_LINE

    ask, store = FakeAsk(), OwnerStore()
    store.faces_of["p1"] = [OWNER]
    store.names["p1"] = {"name": None, "name_asked": time.time()}  # the name was asked today: not again
    svc = service(ask, store)
    t0 = time.time()
    svc.flipped("p1", "front")
    ask.answering = True  # Basir is speaking: not now
    await see(svc, [face(OWNER)], t0, "front")
    assert ask.said == []
    ask.answering = False
    for i in range(1, 6):
        await see(svc, [face(OWNER)], t0 + i, "front")
    assert ask.said == [OWNER_LINE["en"]] and any(e["type"] == "owner_seen" for e in ask.sent)
    svc.flipped("p1", "back")
    svc.flipped("p1", "front")  # a new flip: said again, once
    await see(svc, [face(OWNER)], t0 + 10, "front")
    await see(svc, [face(OWNER)], t0 + 11, "front")
    assert ask.said == [OWNER_LINE["en"]] * 2
    svc.flipped("p1", "back")
    await see(svc, [face(OWNER)], t0 + 12, "back")  # not on the back camera
    assert len(ask.said) == 2


async def test_basir_asks_an_unnamed_owner_once_and_greets_them_by_name() -> None:
    from basir.people.service import NAME_ASK_EVERY_S, OWNER_NAMED_LINE

    ask, store = FakeAsk(), OwnerStore()
    store.faces_of["p1"] = [OWNER]  # the face learnt before names existed: no name, never asked
    svc = service(ask, store)
    t0 = time.time()
    await see(svc, [face(OWNER)], t0, "back")
    assert ask.said == []  # only on the front camera, where the owner looks at the phone
    ask.answering = True
    await see(svc, [face(OWNER)], t0 + 1, "front")
    assert ask.said == []  # not while Basir is speaking
    ask.answering = False
    for i in range(2, 6):
        await see(svc, [face(OWNER)], t0 + i, "front")
    assert ask.said == [ASK_NAME_LINE["en"]] and svc.name_pending("p1")
    assert (await svc.owner_profile("p1")) == (True, None)
    answer = await svc.set_owner_name("p1", "  Omar  ")
    assert answer.status == "remembered" and store.names["p1"]["name"] == "Omar" and not svc.name_pending("p1")
    assert (await svc.owner_profile("p1")) == (True, "Omar")
    svc.flipped("p1", "front")
    await see(svc, [face(OWNER)], t0 + 10, "front")
    assert ask.said[-1] == OWNER_NAMED_LINE["en"].format(name="Omar")
    # a fresh service (a restart) reads the name from the store; an owner who did not answer is asked a day later
    store.names["p1"] = {"name": None, "name_asked": t0}
    later = service(FakeAsk(), store)
    await see(later, [face(OWNER)], t0 + 60, "front")
    assert later.asker("p1").said == []  # type: ignore[misc]
    await see(later, [face(OWNER)], t0 + NAME_ASK_EVERY_S + 1, "front")
    assert later.asker("p1").said == [ASK_NAME_LINE["en"]]  # type: ignore[misc]


async def test_naming_needs_a_learnt_face_and_who_is_here_includes_the_owner() -> None:
    ask, store = FakeAsk(), OwnerStore()
    svc = service(ask, store)
    assert (await svc.set_owner_name("p1", "Omar")).status == "no_owner" and store.names == {}
    store.faces_of["p1"] = [OWNER]
    store.names["p1"] = {"name": "Omar", "name_asked": None}
    svc = service(ask, store)
    t0 = time.time()
    await see(svc, [face(OWNER, (40, 60, 160, 200)), face(AHMED, (400, 60, 520, 200))], t0, "front")
    answer = await svc.who_is_here("p1")
    assert "the user, Omar" in answer.message and "1 face not introduced" in answer.message


async def test_live_faces_and_naming_one_by_its_box() -> None:
    ask, store = FakeAsk(), OwnerStore()
    svc = service(ask, store)
    t0 = time.time()
    left, right = face(AHMED, (40, 60, 160, 200)), face(SARA, (400, 60, 520, 200))
    await see(svc, [left, right], t0)
    live = svc.live("p1", t0)
    assert [f["kind"] for f in live["faces"]] == ["unknown", "unknown"] and live["facing"] == "back"
    assert svc.live_crop("p1", "back", 1) is not None and svc.live_crop("p1", "back", 5) is None
    answer = await svc.introduce("p1", "Sara", "sister", box=[401, 61, 519, 199])  # the right-hand face
    assert answer.status == "introduced"
    await see(svc, [left, right], t0 + 0.5)
    kinds = {f["name"]: f["kind"] for f in svc.live("p1", t0 + 0.5)["faces"]}
    assert kinds == {None: "unknown", "Sara": "known"}
    people = await svc.session_people("p1", None)
    assert [(p["name"], p["relation"], p["in_view"]) for p in people] == [("Sara", "sister", True)]
    assert svc.live("p1", t0 + 10)["faces"] == []  # old checks are not "in view"


async def test_face_checks_are_summed_in_the_log_and_black_front_frames_warned(caplog: Any) -> None:
    import logging

    import cv2

    from basir.people.service import STATS_EVERY_S

    class Faces:
        async def faces(self, jpeg: bytes) -> list[Any]:
            return []

    svc = PeopleService(OwnerStore(), Faces(), asker=lambda device: None)
    black = cv2.imencode(".jpg", np.zeros((480, 640, 3), np.uint8))[1].tobytes()
    phone = svc._phone("p1", session_root(ROOT))
    t0 = time.time()
    with caplog.at_level(logging.INFO, logger="basir.people"):
        for i in range(3):
            f = front_frame(t0 + i * STATS_EVERY_S / 2)
            f.jpeg = black
            await svc._check("p1", phone, f, None, f.received_wall, "front")
    assert "0 back + 3 front checks" in caplog.text
    assert "3 of 3 front-camera frames were black" in caplog.text


async def test_a_known_person_on_the_front_camera_is_next_to_you() -> None:
    ask, store = FakeAsk(), OwnerStore()
    svc = service(ask, store)
    await see(svc, [face(AHMED)], time.time())
    assert (await svc.introduce("p1", "Ahmed", "brother")).status == "introduced"
    ask.said.clear()
    await see(svc, [face(AHMED)], time.time() + 300, "front")
    assert ask.said == [SEEN_FRONT_LINE["en"].format(who="Your brother Ahmed")]
    assert (await svc.who_is_here("p1")).message.startswith("In view: Ahmed")


async def test_introducing_takes_a_face_from_the_front_camera_too() -> None:
    store = OwnerStore()
    svc = service(FakeAsk(), store)
    await see(svc, [face(SARA)], time.time(), "front")
    assert (await svc.introduce("p1", "Sara")).status == "introduced"
    assert [p.name for p in store.people_by_id.values()] == ["Sara"]


async def test_learning_the_owners_face() -> None:
    ask, store = FakeAsk(), OwnerStore()
    svc = service(ask, store)
    assert not await svc.owner_known("p1")
    await svc.enrol_start("p1")
    assert ask.said and "face" in ask.said[0]
    enrolment = svc.enrolling["p1"]
    for i in range(6):  # the holder's face, a little different each time, plus someone else further back
        svc._enrol_faces(enrolment, [face(unit(80 + i, OWNER, 0.4)), face(SARA, (500, 10, 540, 50))], FRAME_JPEG)
    svc._enrol_faces(enrolment, [face(SARA, (100, 100, 300, 330))], FRAME_JPEG)  # someone else, close: not added
    ok, n = await svc.enrol_done("p1")
    assert ok and 3 <= n <= 6 and len(store.faces_of["p1"]) == n and store.thumbs["p1"]
    assert ask.said[-1] == f"{ENROL_DONE_LINE['en']} {ASK_NAME_LINE['en']}" and await svc.owner_known("p1")
    assert svc.name_pending("p1") and store.names["p1"]["name_asked"] is not None  # the answer gets a hint
    assert all(float(np.dot(OWNER, f)) > 0.8 for f in store.faces_of["p1"])
    assert await svc.forget_owner("p1") and not await svc.owner_known("p1")


async def test_learning_fails_without_a_clear_face() -> None:
    ask, store = FakeAsk(), OwnerStore()
    svc = service(ask, store)
    await svc.enrol_start("p1")
    svc._enrol_faces(svc.enrolling["p1"], [face(OWNER, (300, 300, 340, 340))], FRAME_JPEG)  # too far
    assert await svc.enrol_done("p1") == (False, 0)
    assert ask.said[-1] == ENROL_FAILED_LINE["en"] and store.faces_of == {}
    assert await svc.enrol_done("p1") == (False, 0)  # nothing was being learnt


async def test_basir_does_not_ask_about_a_person_while_asking_about_an_object() -> None:
    ask = FakeAsk()
    svc = service(ask)
    svc.others_pending = lambda device: True
    t0 = time.time()
    for i in range(10):
        await see(svc, [face(SARA)], t0 + i * 0.5)
    assert ask.said == []


# --- objects Basir is not sure about --------------------------------------------------------------------


def box(x0: float, y0: float, x1: float, y1: float, objectness: float, label: str, score: float) -> dict[str, Any]:
    return {"box": [x0, y0, x1, y1], "objectness": objectness, "label": label, "score": score}


def test_only_clear_but_unnamed_things_are_candidates() -> None:
    boxes = [
        box(250, 180, 390, 300, 0.5, "mug", 0.1),  # an object, no noun fits: a candidate
        box(100, 100, 200, 200, 0.6, "mug", 0.6),  # named
        box(110, 105, 205, 205, 0.4, "bowl", 0.1),  # mostly inside the named mug
        box(400, 50, 450, 100, 0.2, "lamp", 0.05),  # not clearly a thing
        box(0, 0, 640, 480, 0.7, "wall", 0.05),  # the whole frame
        box(500, 300, 505, 305, 0.7, "pen", 0.05),  # a crumb
        box(300, 300, 400, 420, 0.6, "hand", 0.3),  # the user's hand
    ]
    assert [b["box"] for b in unsure_boxes(boxes, 640, 480, 0.3, 0.25)] == [[250, 180, 390, 300]]


def test_a_crop_has_a_margin() -> None:
    image = np.zeros((480, 640, 3), np.uint8)
    import cv2

    crop = cv2.imdecode(np.frombuffer(crop_jpeg(image, [100, 100, 200, 300]), np.uint8), cv2.IMREAD_COLOR)
    assert crop.shape[:2] == (241, 121)


class TeachStore:
    def __init__(self) -> None:
        self.objects: dict[str, CatalogueObject] = {}
        self.looks: dict[str, list[np.ndarray]] = {}
        self.seen: list[tuple[str, Any, float]] = []
        self.added: list[dict[str, Any]] = []

    async def add_taught_object(
        self,
        root: str,
        session: str,
        device: str,
        world: str,
        label: str,
        name: str,
        xyz: Any,
        box: Any,
        t_wall: float,
        look: np.ndarray,
        thumb_jpeg: bytes | None = None,
    ) -> CatalogueObject:
        oid = str(uuid.uuid4())
        obj = CatalogueObject(
            oid, world, label, tuple(xyz) if xyz else None, t_wall, t_wall, 1, None, tuple(box), 1.0, None, name, root
        )
        self.objects[oid], self.looks[oid] = obj, [look]
        self.added.append({"root": root, "session": session, "world": world, "xyz": xyz, "thumb": bool(thumb_jpeg)})
        return obj

    async def taught_objects(self, root: str) -> list[CatalogueObject]:
        return [o for o in self.objects.values() if o.taught_session == root]

    async def taught_looks(self, root: str) -> list[tuple[str, np.ndarray]]:
        return [(oid, lk) for oid, ls in self.looks.items() if self.objects[oid].taught_session == root for lk in ls]

    async def add_look(self, object_id: str, look: np.ndarray, t_wall: float) -> bool:
        self.looks[object_id].append(look)
        return True

    async def saw_taught(
        self, object_id: str, session: str, device: str, world: str, xyz: Any, box: Any, t_wall: float, score: float
    ) -> None:
        self.seen.append((object_id, xyz, score))


WIDE = box(250, 180, 390, 300, 0.5, "kettle", 0.15)  # centred, unnamed, OWLv2's weak guess: kettle
CORNER = box(10, 10, 90, 90, 0.5, "lamp", 0.05)


def teach(ask: FakeAsk | None, store: TeachStore | None = None, **options: Any) -> TeachService:
    opts = TeachOptions(**({"check_hz": 1.0, "ask_after_s": 2.0, "cooldown_s": 60.0} | options))
    return TeachService(store or TeachStore(), None, ["mug", "kettle"], opts, asker=lambda device: ask)


async def check(
    svc: TeachService, wall: float, boxes: list[dict[str, Any]], looks: list[np.ndarray], session: str = ROOT
) -> list[Any]:
    phone = svc._phone("p1", session_root(session))
    f = frame(wall)
    crops = [(b, b"\xff\xd8crop") for b in unsure_boxes(boxes, 640, 480, svc.options.objectness, 0.25)]
    return await svc.see("p1", phone, session, f, "w1", wall, boxes, crops, np.stack(looks) if looks else [])


async def test_an_unnamed_object_held_in_view_makes_basir_ask_once() -> None:
    ask = FakeAsk()
    svc = teach(ask)
    t0 = time.time()
    await check(svc, t0, [WIDE], [MONITOR])
    assert ask.said == []  # not steady yet
    await check(svc, t0 + 1.0, [WIDE], [MONITOR])
    await check(svc, t0 + 2.0, [WIDE], [MONITOR])
    assert ask.said == [GUESS_LINE["en"].format(guess="kettle")]
    assert svc.pending("p1") and ask.sent[-1]["type"] == "object_unknown"
    await check(svc, t0 + 3.0, [WIDE], [MONITOR])
    assert len(ask.said) == 1


async def test_no_question_about_an_object_off_centre_far_or_while_busy() -> None:
    ask = FakeAsk(answering=True)
    svc = teach(ask)
    t0 = time.time()
    for i in range(4):
        await check(svc, t0 + i, [WIDE, CORNER], [MONITOR, KETTLE])
    assert ask.said == []
    ask.answering = False
    svc.others_pending = lambda device: True  # Basir asked who someone is
    await check(svc, t0 + 5, [WIDE], [MONITOR])
    assert ask.said == []
    svc.others_pending = lambda device: False
    svc.phones["p1"].candidates[0].distance_m = 3.0  # far away
    far = svc.phones["p1"].candidates[0]
    far.first = t0 - 10
    await svc._maybe_ask("p1", svc.phones["p1"], ROOT, "w1", t0 + 6)
    assert ask.said == []


async def test_while_guiding_objects_are_checked_slowly_and_asked_about_once_guidance_ends() -> None:
    from basir.teach.service import GUIDING_CHECK_HZ

    ask = FakeAsk()
    svc = teach(ask)
    guiding = {"p1"}
    svc.guiding = lambda device: device in guiding
    started: list[float] = []

    async def no_check(*args: Any) -> None:  # the GPU check itself is tested elsewhere: only count the offers
        started.append(args[-1])
        svc.phones["p1"].checking = False

    svc._check = no_check  # type: ignore[method-assign]
    t0 = time.time()
    for i in range(10):  # 5 s of frames at 2 a second while guiding
        svc.offer("p1", ROOT, SimpleNamespace(received_wall=t0 + i * 0.5), "w1")
        await asyncio.sleep(0)
    assert len(started) == 3 and started[1] - started[0] >= 1 / GUIDING_CHECK_HZ  # checked, but at 0.5 a second
    # an unnamed object seen on the way (checks 2 s apart while guiding): not asked about while guiding
    for i in range(4):
        await check(svc, t0 + 10 + i * 2, [WIDE], [MONITOR])
    assert ask.said == []
    guiding.clear()  # guidance ended: the object, still in view and steady all along, is asked about at once
    await check(svc, t0 + 18, [WIDE], [MONITOR])
    assert ask.said == [GUESS_LINE["en"].format(guess="kettle")]


async def test_naming_the_object_and_finding_it_again() -> None:
    ask, store = FakeAsk(), TeachStore()
    svc = teach(ask, store)
    t0 = time.time()
    for i in range(3):
        await check(svc, t0 + i, [WIDE], [MONITOR])
    answer = await svc.name_object("p1", "جهاز الضغط", "Blood pressure monitor")
    assert answer.status == "named" and not svc.pending("p1")
    obj = next(iter(store.objects.values()))
    assert obj.label == "blood pressure monitor" and obj.name == "جهاز الضغط" and obj.taught_session == ROOT
    assert store.added[0]["thumb"] and store.added[0]["world"] == "w1"
    # later, another view of it: recognised, never asked about
    await check(svc, t0 + 200, [WIDE], [look_unit(13, MONITOR, 0.45)])
    assert store.seen and store.seen[0][0] == obj.id and len(ask.said) == 1
    assert len(store.looks[obj.id]) == 2  # the new view is kept


async def test_naming_without_an_object_in_view_and_skipping() -> None:
    ask = FakeAsk()
    svc = teach(ask)
    assert (await svc.name_object("p1", "mug")).status == "no_camera"
    await check(svc, time.time() - 30, [], [])
    assert (await svc.name_object("p1", "mug")).status == "no_object"
    t0 = time.time()
    for i in range(3):
        await check(svc, t0 + i, [WIDE], [KETTLE])
    assert svc.pending("p1")
    assert (await svc.skip("p1")).status == "skipped" and not svc.pending("p1")
    assert (await svc.skip("p1")).status == "nothing"
    for i in range(3, 200, 70):  # past the cooldown: still not asked about the skipped one
        await check(svc, t0 + i, [WIDE], [look_unit(14, KETTLE, 0.2)])
    assert len(ask.said) == 1


async def test_what_is_this_names_or_asks() -> None:
    svc = teach(FakeAsk())
    assert (await svc.what_is_this("p1")).status == "no_camera"
    t0 = time.time()
    await check(svc, t0, [box(240, 160, 400, 320, 0.6, "mug", 0.5)], [])
    answer = await svc.what_is_this("p1")
    assert answer.status == "named" and "mug" in answer.message
    await check(svc, t0 + 1, [WIDE], [MONITOR])
    answer = await svc.what_is_this("p1")
    assert answer.status == "unsure" and "kettle" in answer.message and svc.pending("p1")


async def test_a_removed_or_ended_object_is_not_recognised() -> None:
    store = TeachStore()
    svc = teach(FakeAsk(), store)
    t0 = time.time()
    for i in range(3):
        await check(svc, t0 + i, [WIDE], [MONITOR])
    await svc.name_object("p1", "monitor")
    oid = next(iter(store.objects))
    del store.objects[oid], store.looks[oid]
    svc.removed(oid)
    await check(svc, t0 + 10, [WIDE], [MONITOR])
    assert store.seen == []
    svc.forget_phone("p1", ROOT)
    assert "p1" not in svc.phones


def test_object_questions_are_recognised() -> None:
    for text in ("what is this?", "What's that", "this is my blood pressure monitor", "ايه ده؟", "ما هذا"):
        assert asks_object(text), text
    for text in ("where are my keys?", "who is this", "this morning was nice"):
        assert not asks_object(text), text


async def test_object_tools_check_their_arguments() -> None:
    svc = teach(FakeAsk())
    assert (await run_teach_tool("name_object", "{}", svc, "p1")).status == "error"
    assert (await run_teach_tool("name_object", "nope", svc, "p1")).status == "error"
    assert (await run_teach_tool("what_is_this", "{}", svc, "p1")).status == "no_camera"
    assert (await run_teach_tool("skip_object", {}, svc, "p1")).status == "nothing"
    assert (await run_teach_tool("teleport", {}, svc, "p1")).status == "error"


async def test_after_basir_asked_an_answer_names_the_object() -> None:
    ask, store = FakeAsk(), TeachStore()
    svc = teach(ask, store)
    t0 = time.time()
    for i in range(3):
        await check(svc, t0 + i, [WIDE], [MONITOR])
    llm = ScriptedLLM(
        [ToolCall("c1", "name_object", json.dumps({"name": "my scale", "name_en": "scale"})), Finished("tool_calls")],
        [TextDelta("Got it, your scale."), Finished("stop")],
    )

    async def send(event: Any) -> None:
        pass

    session = AskSession(llm, NoMemoryYet(), send, device="p1", teach=svc)
    await session.ask("my scale")
    await session.wait()
    messages, tools, choice = llm.calls[0]
    assert choice == "required" and "name_object" in messages[-1]["content"]  # the hint
    assert {t["function"]["name"] for t in tools} >= TEACH_TOOL_NAMES
    assert [o.label for o in store.objects.values()] == ["scale"]


# --- the stream socket and the Console ------------------------------------------------------------------


def test_front_frames_go_to_the_face_check_only(client: TestClient) -> None:
    app = client.app  # type: ignore[attr-defined]
    got: list[tuple[str, str, Any]] = []

    class People:
        def offer_front(self, device: str, session: str, frame: Any) -> bool:
            got.append((device, session, frame.header.camera))
            return True

        def offer(self, *args: Any) -> bool:
            raise AssertionError("a front frame reached the back camera's checks")

        async def owner_known(self, device: str) -> bool:
            return False

        async def enrol_start(self, device: str) -> None:
            got.append((device, "enrol", None))

        async def enrol_done(self, device: str) -> tuple[bool, int]:
            return True, 4

    app.state.ingest.people = People()
    try:
        with client.websocket_connect("/ws/stream/p8") as ws:
            ws.send_bytes(encode_frame(FrameHeader(seq=1, timestamp=0.0, camera="front"), FRAME_JPEG))
            ws.send_text(json.dumps({"type": "owner"}))
            assert json.loads(ws.receive_text()) == {"type": "owner", "enrolled": False, "people": True}
            ws.send_text(json.dumps({"type": "enrol_owner", "start": True}))
            ws.send_text(json.dumps({"type": "enrol_owner", "done": True}))
            assert json.loads(ws.receive_text()) == {"type": "owner_enrolled", "ok": True, "faces": 4}
        assert got[0][0] == "p8" and got[0][2] == "front" and got[0][1].startswith("phone_p8_")
        assert ("p8", "enrol", None) in got
        assert "p8" not in app.state.ingest.latest.frames  # never shown, mapped or queued
    finally:
        app.state.ingest.people = None


def test_owner_controls_without_people(client: TestClient) -> None:
    with client.websocket_connect("/ws/stream/p7") as ws:
        ws.send_text(json.dumps({"type": "owner"}))
        assert json.loads(ws.receive_text()) == {"type": "owner", "enrolled": False, "people": False}
        ws.send_text(json.dumps({"type": "enrol_owner", "done": True}))
        assert json.loads(ws.receive_text())["ok"] is False


class ConsoleStore(RouteStore, OwnerStore):
    def __init__(self, keyframe_dir: Path) -> None:
        RouteStore.__init__(self, keyframe_dir)
        self.faces_of, self.thumbs, self.names = {}, {}, {}


def test_the_people_tab_lists_and_forgets_owners(client: TestClient, tmp_path: Path) -> None:
    store = ConsoleStore(tmp_path)
    app = client.app  # type: ignore[attr-defined]
    app.state.memory = SimpleNamespace(store=store)
    app.state.people = PeopleService(store, None)
    store.faces_of["p1"] = [OWNER, OWNER]
    page = client.get("/partials/people").text
    assert "Owner of p1" in page and "2 views" in page
    assert client.delete("/api/owners/p1", headers={"HX-Request": "true"}).text == ""
    assert store.faces_of == {} and client.delete("/api/owners/p1").status_code == 404
    assert client.delete("/api/owners/bad%20id").status_code == 404
    assert client.get("/owners/p1/thumb.jpg").status_code == 404


def test_removing_a_taught_object_tells_the_service(client: TestClient, tmp_path: Path) -> None:
    store = RouteStore(tmp_path)
    app = client.app  # type: ignore[attr-defined]
    app.state.memory = SimpleNamespace(store=store)
    removed: list[str] = []
    app.state.teach = SimpleNamespace(removed=removed.append)
    oid = str(uuid.uuid4())
    store.objects_by_id[oid] = CatalogueObject(
        oid, "w1", "scale", None, 0.0, 1.0, 1, None, (0, 0, 1, 1), 1.0, None, "my scale", ROOT
    )
    assert client.delete(f"/api/objects/{oid}").json()["removed"] == oid and removed == [oid]
    app.state.teach = None


def test_the_phone_page_has_the_front_camera() -> None:
    root = Path(__file__).parents[1] / "basir" / "api" / "phone"
    page, script = (root / "index.html").read_text(), (root / "phone.js").read_text()
    assert 'id="front-use"' in page and 'id="front-enrol"' in page and 'id="front-status"' in page
    assert 'camera: "front"' in script and '"enrol_owner"' in script and 'exact: "user"' in script
    assert "object_unknown" in (root / "ask.js").read_text() and "object_unknown" in (root / "people.js").read_text()


def test_the_ask_line_reads_in_both_languages() -> None:
    assert ASK_LINE["en"].endswith("?") and ASK_LINE["ar"].endswith("؟")
    assert GUESS_LINE["ar"].format(guess="كوب").startswith("هل")
    asyncio.get_event_loop_policy()  # (the module imports cleanly without a running loop)


# --- the owner's name in the chat (docs/45) ----------------------------------------------------------


async def test_who_am_i_is_answered_from_the_owner_s_name() -> None:
    from basir.ask import AskSession, NoMemoryYet
    from basir.ask.llm import Finished, TextDelta
    from tests.test_people import ScriptedLLM

    store = OwnerStore()
    store.faces_of["p1"] = [OWNER]
    svc = service(FakeAsk(), store)

    async def send(event: Any) -> None:
        pass

    llm = ScriptedLLM([TextDelta("I know your face, but not your name."), Finished("stop")])
    session = AskSession(llm, NoMemoryYet(), send, device="p1", people=svc)
    await session.ask("who am I?")
    await session.wait()
    system = llm.calls[0][0][0]["content"]
    assert "not their name yet" in system and "remember_my_name" in system  # ask-owner-unknown
    assert llm.calls[0][2] == "auto"  # answered from the prompt: no tool forced (Haiku then searched for nothing)

    store.names["p1"] = {"name": "Omar", "name_asked": None}
    svc.owner_names.clear()
    llm = ScriptedLLM([TextDelta("You are Omar."), Finished("stop")])
    session = AskSession(llm, NoMemoryYet(), send, device="p1", people=svc)
    await session.ask("who am I?")
    await session.wait()
    assert "The person using this phone is Omar" in llm.calls[0][0][0]["content"]  # ask-owner-known


async def test_the_answer_to_what_should_i_call_you_is_saved_with_remember_my_name() -> None:
    from basir.ask import AskSession, NoMemoryYet
    from basir.ask.llm import Finished, TextDelta, ToolCall
    from tests.test_people import ScriptedLLM

    ask, store = FakeAsk(), OwnerStore()
    store.faces_of["p1"] = [OWNER]
    svc = service(ask, store)
    await see(svc, [face(OWNER)], time.time(), "front")
    assert ask.said == [ASK_NAME_LINE["en"]] and svc.name_pending("p1")
    llm = ScriptedLLM(
        [ToolCall("c1", "remember_my_name", json.dumps({"name": "Omar"})), Finished("tool_calls")],
        [TextDelta("Nice to meet you, Omar."), Finished("stop")],
    )
    sent: list[Any] = []

    async def send(event: Any) -> None:
        sent.append(event)

    session = AskSession(llm, NoMemoryYet(), send, device="p1", people=svc)
    await session.ask("Omar")  # a bare name: the hint says it answers the question
    await session.wait()
    messages, tools, choice = llm.calls[0]
    assert choice == "required" and "remember_my_name" in messages[-1]["content"]
    assert "remember_my_name" in {t["function"]["name"] for t in tools}
    assert store.names["p1"]["name"] == "Omar" and not svc.name_pending("p1")
    tool = next(e for e in sent if isinstance(e, dict) and e["type"] == "tool")
    assert tool["name"] == "remember_my_name" and tool["status"] == "remembered"


def test_who_am_i_and_call_me_are_told_apart() -> None:
    from basir.ask.tools import asks_self, names_self

    for text in ["who am I?", "do you know me?", "what's my name?", "أنا مين؟", "مين انا", "اسمي ايه؟"]:
        assert asks_self(text) and not names_self(text), text
    for text in ["call me Sam", "my name is Omar", "اسمي عمر", "ناديني سامي"]:
        assert names_self(text) and not asks_self(text), text
    assert not asks_self("who is this?") and not names_self("where are my keys?")


async def test_call_me_gets_the_name_hint_even_without_a_question() -> None:
    from basir.ask import AskSession, NoMemoryYet
    from basir.ask.llm import Finished, TextDelta
    from tests.test_people import ScriptedLLM

    store = OwnerStore()
    store.faces_of["p1"] = [OWNER]
    store.names["p1"] = {"name": "Omar", "name_asked": None}
    svc = service(FakeAsk(), store)

    async def send(event: Any) -> None:
        pass

    llm = ScriptedLLM([TextDelta("ok"), Finished("stop")])
    session = AskSession(llm, NoMemoryYet(), send, device="p1", people=svc)
    await session.ask("call me Sam")
    await session.wait()
    messages, _, choice = llm.calls[0]
    assert choice == "required" and "remember_my_name" in messages[-1]["content"]  # straight to the right tool
