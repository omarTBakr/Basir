"""People for one phone session (docs/41): faces, recognising, asking once, introductions, the session's end, and the
Console's People tab and Remove buttons. The face model itself is faked; `tests/test_memory_store.py` checks the store
against Postgres."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, replace
import json
from pathlib import Path
import time
from types import SimpleNamespace
from typing import Any
import uuid

import cv2
from fastapi.testclient import TestClient
import numpy as np
import pytest

from basir.api.tabs import tab
from basir.ask.llm import Finished, TextDelta, ToolCall
from basir.ask.session import AskSession
from basir.ask.speech import SpokenAudio
from basir.ask.tools import PEOPLE_TOOL_NAMES, NoMemoryYet, asks_people, run_people_tool
from basir.memory.store import CatalogueObject, Person, session_root
from basir.people import faces as fm
from basir.people.faces import Face, anchor_centres, blur_faces, decode_scrfd, face_thumbnail, model_ready
from basir.people.lifetime import SessionLifetime, device_of
from basir.people.service import ASK_LINE, PeopleOptions, PeopleService, best_match, position, who
from basir.spatial.directions import CurrentPose

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def unit(seed: int, near: np.ndarray | None = None, noise: float = 0.0) -> np.ndarray:
    """A random unit 512-d vector; with `near`, that vector plus a little noise (the same person, another view)."""
    rng = np.random.default_rng(seed)
    v = rng.normal(size=512).astype(np.float32)
    if near is not None:
        v = near + noise * v / np.linalg.norm(v)
    return (v / np.linalg.norm(v)).astype(np.float32)


AHMED, SARA = unit(1), unit(2)


def face(embedding: np.ndarray, box: tuple[float, float, float, float] = (200, 100, 300, 230)) -> Face:
    x0, y0, x1, y1 = box
    marks = ((x0 + 30, y0 + 50), (x1 - 30, y0 + 50), ((x0 + x1) / 2, y0 + 80), (x0 + 35, y1 - 30), (x1 - 35, y1 - 30))
    return Face(box, 0.9, marks, embedding)


def jpeg(width: int = 640, height: int = 480, value: int = 128) -> bytes:
    image = np.full((height, width, 3), value, np.uint8)
    cv2.rectangle(image, (200, 100), (300, 230), (30, 60, 200), -1)
    ok, buffer = cv2.imencode(".jpg", image)
    assert ok
    return buffer.tobytes()


FRAME_JPEG = jpeg()


def frame(wall: float, header: Any = None, depth: bytes | None = None) -> Any:
    return SimpleNamespace(
        jpeg=FRAME_JPEG,
        received_wall=wall,
        depth=depth,
        header=header or SimpleNamespace(pose=None, intrinsics={"width": 640, "height": 480}, depth=None),
    )


# --- the face model's pieces --------------------------------------------------------------------


def test_scrfd_outputs_decode_to_boxes_landmarks_and_one_box_per_face() -> None:
    levels = []
    for stride in fm.STRIDES:
        n = (fm.DETECT_SIZE // stride) ** 2 * fm.ANCHORS
        levels.append(n)
    scores = [np.zeros((n, 1), np.float32) for n in levels]
    boxes = [np.zeros((n, 4), np.float32) for n in levels]
    points = [np.zeros((n, 10), np.float32) for n in levels]
    centres = anchor_centres(16)
    cell = int(np.where((centres[:, 0] == 320) & (centres[:, 1] == 240))[0][0])  # anchors at (320, 240), stride 16
    for i in (cell, cell + 1):  # both anchors of the cell see the face: one box survives
        scores[1][i] = 0.9 if i == cell else 0.8
        boxes[1][i] = [2, 3, 2, 3]  # distances in strides: 32 px left/right, 48 px up/down
        points[1][i] = [-1, -1, 1, -1, 0, 0, -1, 1, 1, 1]
    out, score, marks = decode_scrfd([*scores, *boxes, *points], scale=0.5)
    assert out.shape == (1, 4) and score[0] == pytest.approx(0.9)
    assert out[0] == pytest.approx([(320 - 32) / 0.5, (240 - 48) / 0.5, (320 + 32) / 0.5, (240 + 48) / 0.5])
    assert marks[0][0] == pytest.approx([(320 - 16) / 0.5, (240 - 16) / 0.5])


def test_tiny_faces_and_low_scores_are_dropped() -> None:
    levels = [(fm.DETECT_SIZE // s) ** 2 * fm.ANCHORS for s in fm.STRIDES]
    scores = [np.zeros((n, 1), np.float32) for n in levels]
    boxes = [np.zeros((n, 4), np.float32) for n in levels]
    points = [np.zeros((n, 10), np.float32) for n in levels]
    scores[0][100], boxes[0][100] = 0.95, [1, 1, 1, 1]  # 16 px across at stride 8: too small to recognise
    scores[0][200], boxes[0][200] = 0.3, [5, 5, 5, 5]  # big enough but unsure
    out, _, _ = decode_scrfd([*scores, *boxes, *points], scale=1.0)
    assert len(out) == 0


def test_blurring_changes_only_the_face() -> None:
    image = np.zeros((480, 640, 3), np.uint8)
    image[::2, ::2] = 255  # fine detail everywhere: blurring shows
    original = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()
    blurred = cv2.imdecode(np.frombuffer(blur_faces(original, [(100, 100, 200, 220)]), np.uint8), cv2.IMREAD_COLOR)
    before = cv2.imdecode(np.frombuffer(original, np.uint8), cv2.IMREAD_COLOR)
    inside = np.abs(blurred[120:200, 120:180].astype(int) - before[120:200, 120:180].astype(int)).mean()
    outside = np.abs(blurred[300:400, 400:600].astype(int) - before[300:400, 400:600].astype(int)).mean()
    assert inside > 40 and outside < 8
    assert blur_faces(original, []) is original


def test_face_thumbnail_is_a_small_square() -> None:
    thumb = face_thumbnail(FRAME_JPEG, (200, 100, 300, 230))
    assert thumb is not None
    image = cv2.imdecode(np.frombuffer(thumb, np.uint8), cv2.IMREAD_COLOR)
    assert image.shape == (160, 160, 3)
    assert face_thumbnail(b"not a jpeg", (0, 0, 10, 10)) is None


def test_the_model_files_are_checked(tmp_path: Path) -> None:
    assert not model_ready(tmp_path)
    for name, _ in (fm.DETECTOR, fm.EMBEDDER):
        (tmp_path / name).write_bytes(b"x")
    assert model_ready(tmp_path)
    with pytest.raises(ValueError, match="SHA-256"):
        fm.check_file(tmp_path / fm.DETECTOR[0], fm.DETECTOR[1])
    with pytest.raises(FileNotFoundError):
        fm.check_file(tmp_path / "missing.onnx", "0")


def test_a_face_survives_the_worker_pipe() -> None:
    f = face(AHMED)
    back = Face.from_wire(f.to_wire())
    assert back.box == f.box and back.landmarks == f.landmarks and np.allclose(back.embedding, AHMED)


# --- recognising, asking and announcing -----------------------------------------------------------


class FakeStore:
    """The people part of MemoryStore, in memory."""

    def __init__(self) -> None:
        self.people_by_id: dict[str, Person] = {}
        self.faces: dict[str, list[np.ndarray]] = {}
        self.seen: list[tuple[str, float, Any]] = []

    async def add_person(
        self,
        session: str,
        device: str,
        name: str,
        embedding: np.ndarray,
        t_wall: float,
        relation: str = "",
        notes: str = "",
        thumb_jpeg: bytes | None = None,
    ) -> Person:
        pid = str(uuid.uuid4())
        self.people_by_id[pid] = Person(
            pid,
            session,
            device,
            name,
            relation,
            notes,
            t_wall,
            t_wall,
            None,
            None,
            "people/x.jpg" if thumb_jpeg else None,
            1,
        )
        self.faces[pid] = [embedding]
        return self.people_by_id[pid]

    async def add_face(self, person_id: str, embedding: np.ndarray, t_wall: float) -> bool:
        self.faces[person_id].append(embedding)
        return True

    async def update_person(
        self, person_id: str, name: str | None = None, relation: str | None = None, notes: str | None = None
    ) -> Person | None:
        p = self.people_by_id.get(person_id)
        if p is None:
            return None
        p = replace(
            p,
            name=name or p.name,
            relation=relation if relation is not None else p.relation,
            notes=notes if notes is not None else p.notes,
        )
        self.people_by_id[person_id] = p
        return p

    async def saw_person(self, person_id: str, t_wall: float, world: str | None = None, xyz: Any = None) -> None:
        self.seen.append((person_id, t_wall, xyz))
        p = self.people_by_id[person_id]
        self.people_by_id[person_id] = replace(
            p,
            last_seen=t_wall,
            world=world if xyz is not None else p.world,
            xyz=tuple(xyz) if xyz is not None else p.xyz,
        )

    async def get_person(self, person_id: str) -> Person | None:
        return self.people_by_id.get(person_id)

    async def people(self, session: str | None = None, limit: int = 200) -> list[Person]:
        return [p for p in self.people_by_id.values() if session is None or p.session == session]

    async def person_faces(self, session: str) -> list[tuple[str, np.ndarray]]:
        return [(pid, e) for pid, es in self.faces.items() if self.people_by_id[pid].session == session for e in es]

    async def delete_person(self, person_id: str) -> Person | None:
        self.faces.pop(person_id, None)
        return self.people_by_id.pop(person_id, None)


@dataclass
class FakeAsk:
    """What PeopleService uses of a phone's AskSession."""

    answering: bool = False
    turn_lang: str = "en"
    said: list[str] = field(default_factory=list)
    sent: list[dict[str, Any]] = field(default_factory=list)

    def say(self, text: str, lang: str | None = None) -> None:
        self.said.append(text)

    async def send(self, event: dict[str, Any]) -> None:
        self.sent.append(event)


ROOT = "phone_p1_20261213-100000"


def service(ask: FakeAsk | None = None, store: FakeStore | None = None, **options: Any) -> PeopleService:
    opts = PeopleOptions(**({"ask_after_s": 3.0, "announce_cooldown_s": 60.0} | options))
    return PeopleService(store or FakeStore(), None, opts, asker=lambda device: ask)


async def look(svc: PeopleService, faces: list[Face], wall: float, session: str = ROOT) -> list[Any]:
    phone = svc._phone("p1", session_root(session))
    return await svc.see("p1", phone, faces, frame(wall), None, wall)


async def test_an_unknown_face_in_view_makes_basir_ask_once() -> None:
    ask = FakeAsk()
    svc = service(ask)
    t0 = time.time()
    for i in range(8):  # 3.5 s in view, two checks a second
        await look(svc, [face(unit(9, SARA, 0.2))], t0 + i * 0.5)
    assert ask.said == [ASK_LINE["en"]]
    assert svc.pending("p1")
    assert any(e["type"] == "person_unknown" for e in ask.sent)
    tags = [e for e in ask.sent if e["type"] == "people"][-1]
    assert tags["faces"][0]["name"] is None and tags["width"] == 640
    for i in range(8, 20):
        await look(svc, [face(unit(10 + i, SARA, 0.2))], t0 + i * 0.5)
    assert ask.said == [ASK_LINE["en"]]  # once per face


async def test_basir_does_not_ask_while_answering_or_about_a_far_face() -> None:
    ask = FakeAsk(answering=True)
    svc = service(ask)
    t0 = time.time()
    for i in range(10):
        await look(svc, [face(SARA)], t0 + i * 0.5)
    ask.answering = False
    svc = service(ask)
    for i in range(10):
        await look(svc, [face(SARA, (10, 10, 50, 55))], t0 + i * 0.5)  # 40 px: someone across the room
    assert ask.said == []


async def test_introducing_the_face_basir_asked_about() -> None:
    ask, store = FakeAsk(), FakeStore()
    svc = service(ask, store)
    t0 = time.time()
    for i in range(8):
        await look(svc, [face(SARA)], t0 - 4 + i * 0.5)
    answer = await svc.introduce("p1", "Sara")
    assert answer.status == "introduced" and "relation" in answer.message and "notes" in answer.message
    (person,) = store.people_by_id.values()
    assert person.name == "Sara" and person.session == ROOT and person.thumb_path is not None
    assert not svc.pending("p1")
    seen = await look(svc, [face(unit(3, SARA, 0.3))], t0 + 5)
    assert seen[0].person_id == person.id
    assert ask.said == [ASK_LINE["en"]]  # just introduced: not announced right away
    update = await svc.update("p1", "sara", relation="sister", notes="likes tea")
    assert update.status == "updated" and store.people_by_id[person.id].relation == "sister"
    again = await svc.update("p1", "Sara", notes="lives in Giza")
    assert again.status == "updated" and store.people_by_id[person.id].notes == "likes tea; lives in Giza"


async def test_introducing_without_a_face_in_view_says_so() -> None:
    svc = service(FakeAsk())
    assert (await svc.introduce("p1", "Omar")).status == "no_face"  # not streaming at all
    await look(svc, [], time.time())
    assert (await svc.introduce("p1", "Omar")).status == "no_face"


async def test_a_known_person_is_announced_once_and_again_after_being_away() -> None:
    ask, store = FakeAsk(), FakeStore()
    svc = service(ask, store, announce_cooldown_s=60.0)
    t0 = time.time()
    await look(svc, [face(AHMED)], t0)
    await svc.introduce("p1", "Ahmed", relation="brother")
    await look(svc, [], t0 + 70)
    for i in range(4):
        await look(svc, [face(unit(4 + i, AHMED, 0.3))], t0 + 80 + i * 0.5)
    assert ask.said == ["Your brother Ahmed is in front of you."]
    await look(svc, [], t0 + 90)
    await look(svc, [face(AHMED)], t0 + 100)  # back after 20 s: not again
    assert len(ask.said) == 1
    await look(svc, [face(AHMED)], t0 + 200)
    assert len(ask.said) == 2
    assert any(e["type"] == "person_seen" and e["name"] == "Ahmed" for e in ask.sent)


async def test_who_is_here_find_and_forget() -> None:
    ask, store = FakeAsk(), FakeStore()
    svc = service(ask, store)
    now = time.time()
    await look(svc, [face(AHMED)], now - 1)
    await svc.introduce("p1", "Ahmed")
    await look(svc, [face(AHMED), face(SARA, (400, 100, 500, 230))], now)
    here = await svc.who_is_here("p1")
    assert here.status == "people" and "Ahmed" in here.message and "1 face not introduced" in here.message
    found = await svc.find("p1", "ahmed")
    assert found.status == "found" and "in view now" in found.message
    assert (await svc.find("p1", "Mona")).status == "not_found"
    assert (await svc.forget("p1", "Ahmed")).status == "forgotten"
    assert store.people_by_id == {} and (await svc.find("p1", "Ahmed")).status == "not_found"


async def test_skip_stops_the_question_for_that_face() -> None:
    ask = FakeAsk()
    svc = service(ask)
    t0 = time.time()
    for i in range(8):
        await look(svc, [face(SARA)], t0 + i * 0.5)
    assert (await svc.skip("p1")).status == "skipped"
    for i in range(8, 30):
        await look(svc, [face(SARA)], t0 + i * 0.5)
    assert ask.said == [ASK_LINE["en"]]
    assert (await svc.skip("p1")).status == "nothing"


async def test_find_gives_directions_from_where_the_phone_is() -> None:
    store = FakeStore()
    svc = service(FakeAsk(), store)
    now = time.time()
    await look(svc, [face(AHMED)], now)
    await svc.introduce("p1", "Ahmed")
    pid = next(iter(store.people_by_id))
    await store.saw_person(pid, now - 30, "w1", (2.0, 0.0, 0.0))  # 2 m to the right of a camera looking down +z
    svc.poses = SimpleNamespace(current_pose=lambda d: CurrentPose("p1", ROOT, np.eye(4), now, (0.0, -1.0, 0.0), "w1"))
    found = await svc.find("p1", "Ahmed")
    assert found.status == "found" and "30 seconds ago" in found.message
    assert "right" in found.people[0]["directions"]


def test_who_reads_naturally_in_both_languages() -> None:
    p = Person("1", ROOT, "p1", "Ahmed", "brother", "", 0.0, None, None, None)
    assert who(p, "en") == "Your brother Ahmed"
    assert who(replace(p, name="أحمد", relation="أخوك"), "ar") == "أحمد، أخوك،"
    assert who(replace(p, relation=""), "en") == "Ahmed"


def test_best_match_and_position() -> None:
    assert best_match(AHMED, []) == (None, -1.0)
    assert best_match(unit(7, AHMED, 0.2), [("a", AHMED), ("s", SARA)])[0] == "a"
    depth = (np.full((120, 160), 2000, np.uint16)).astype("<u2").tobytes()  # 2 m everywhere, 1 mm units
    header = SimpleNamespace(
        pose=np.eye(4).flatten().tolist(),
        intrinsics={"fx": 500.0, "fy": 500.0, "cx": 320.0, "cy": 240.0, "width": 640, "height": 480},
        depth={"width": 160, "height": 120, "scale": 0.001},
    )
    xyz = position(frame(0.0, header, depth), face(AHMED, (270, 190, 370, 290)))  # centred on (320, 240)
    assert xyz == pytest.approx([0.0, 0.0, 2.0], abs=1e-6)
    assert position(frame(0.0), face(AHMED)) is None  # no depth, no pose


async def test_a_new_session_starts_with_nobody() -> None:
    store = FakeStore()
    svc = service(FakeAsk(), store)
    now = time.time()
    await look(svc, [face(AHMED)], now)
    await svc.introduce("p1", "Ahmed")
    seen = await look(svc, [face(AHMED)], now + 1, session="phone_p1_20261213-120000")
    assert seen[0].person_id is None  # another session: its own people
    seen = await look(svc, [face(AHMED)], now + 2, session=f"{ROOT}.c1")
    assert seen[0].person_id is not None  # back in the first session (reconnected in time): Ahmed again
    svc.forget_phone("p1")
    assert "p1" not in svc.phones


# --- the Ask tools --------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "who is this?",
        "Who's here",
        "this is Ahmed",
        "meet Sara, my sister",
        "her name is Mona",
        "forget Ahmed",
        "مين ده؟",
        "ده اسمه أحمد",
        "انسى أحمد",
    ],
)
def test_people_questions_are_recognised(text: str) -> None:
    assert asks_people(text)


@pytest.mark.parametrize("text", ["where are my keys?", "what time is it", "فين المفاتيح؟"])
def test_other_questions_are_not_about_people(text: str) -> None:
    assert not asks_people(text)


async def test_people_tools_check_their_arguments() -> None:
    svc = service(FakeAsk())
    assert (await run_people_tool("introduce_person", "{}", svc, "p1")).status == "error"
    assert (await run_people_tool("introduce_person", "not json", svc, "p1")).status == "error"
    assert (await run_people_tool("who_is_here", "{}", svc, "p1")).status == "no_camera"
    result = await run_people_tool("find_person", {"name": "Ahmed"}, svc, "p1")
    assert result.status == "not_found" and json.loads(result.to_json())["status"] == "not_found"


class ScriptedLLM:
    def __init__(self, *rounds: list[Any]) -> None:
        self.rounds = list(rounds)
        self.calls: list[tuple[list[dict[str, Any]], Any, str]] = []

    async def stream(
        self, messages: list[dict[str, Any]], tools: Any = None, tool_choice: str = "auto"
    ) -> AsyncIterator[Any]:
        self.calls.append(([dict(m) for m in messages], tools, tool_choice))
        for event in self.rounds.pop(0) if self.rounds else [Finished("stop")]:
            yield event


class Speaker:
    @asynccontextmanager
    async def speak(self, text: str, voice: str | None = None, lang: str | None = None, speed: float = 1.0):  # type: ignore[no-untyped-def]
        async def chunks() -> AsyncIterator[bytes]:
            yield b"\x00\x00"

        yield SpokenAudio(22050, "v", chunks())


async def test_an_introduction_by_voice_calls_introduce_person_with_the_tools_required() -> None:
    store = FakeStore()
    svc = service(FakeAsk(), store)
    await look(svc, [face(AHMED)], time.time())
    llm = ScriptedLLM(
        [
            ToolCall("c1", "introduce_person", json.dumps({"name": "Ahmed", "relation": "brother"})),
            Finished("tool_calls"),
        ],
        [TextDelta("Nice to meet Ahmed. Anything to remember about him?"), Finished("stop")],
    )
    sent: list[Any] = []

    async def send(event: Any) -> None:
        sent.append(event)

    session = AskSession(llm, NoMemoryYet(), send, device="p1", people=svc)
    await session.ask("this is Ahmed, my brother")
    await session.wait()
    messages, tools, choice = llm.calls[0]
    assert choice == "required"
    assert {t["function"]["name"] for t in tools} >= PEOPLE_TOOL_NAMES
    assert "introduce_person" in messages[0]["content"]  # the people part of the prompt
    assert [p.name for p in store.people_by_id.values()] == ["Ahmed"]
    tool = next(e for e in sent if isinstance(e, dict) and e["type"] == "tool")
    assert tool["name"] == "introduce_person" and tool["status"] == "introduced"
    assert not any(isinstance(e, dict) and e["type"] == "sighting" for e in sent)


async def test_after_basir_asked_a_bare_name_gets_the_hint() -> None:
    ask = FakeAsk()
    svc = service(ask)
    t0 = time.time()
    for i in range(8):
        await look(svc, [face(SARA)], t0 + i * 0.5)
    llm = ScriptedLLM([TextDelta("ok"), Finished("stop")])

    async def send(event: Any) -> None:
        pass

    session = AskSession(llm, NoMemoryYet(), send, device="p1", people=svc)
    await session.ask("Sara")
    await session.wait()
    messages, _, choice = llm.calls[0]
    assert choice == "required" and "introduce_person" in messages[-1]["content"]


async def test_the_console_and_a_text_session_have_no_people_tools() -> None:
    llm = ScriptedLLM([TextDelta("hi"), Finished("stop")])

    async def send(event: Any) -> None:
        pass

    session = AskSession(llm, NoMemoryYet(), send, people=service(FakeAsk()))  # no device: the Console
    await session.ask("who is this?")
    await session.wait()
    _, tools, choice = llm.calls[0]
    assert not PEOPLE_TOOL_NAMES & {t["function"]["name"] for t in tools} and choice == "auto"


# --- the session's lifetime -----------------------------------------------------------------------


class EraseStore:
    def __init__(self, open_roots: list[str] | None = None) -> None:
        self.erased: list[str] = []
        self.open_roots = open_roots or []

    async def erase_session_memory(self, root: str) -> dict[str, int]:
        self.erased.append(root)
        return {"people": 1, "objects": 2, "sightings": 3}

    async def open_phone_sessions(self) -> list[str]:
        return self.open_roots


async def test_a_reconnect_within_the_grace_continues_the_session() -> None:
    store, ended = EraseStore(), []
    life = SessionLifetime(store, grace_s=0.2, on_end=lambda device, root: ended.append((device, root)))
    first = life.begin("p1", 1_765_000_000.0)
    assert first.startswith("phone_p1_") and life.base("p1") == first
    life.disconnected("p1")
    again = life.begin("p1")
    assert again == f"{first}.c1" and session_root(again) == first
    life.disconnected("p1")
    await asyncio.sleep(0.35)
    assert store.erased == [first] and ended == [("p1", first)] and life.base("p1") is None
    assert life.begin("p1") != first  # after the end: a new session
    await life.close()


async def test_end_session_erases_now_and_starts_a_new_session() -> None:
    store = EraseStore()
    life = SessionLifetime(store, grace_s=100)
    first = life.begin("p1")
    new = await life.end_now("p1")
    assert store.erased == [first] and new is not None and new != first and life.base("p1") == new
    await life.close()


async def test_the_start_up_sweep_ends_sessions_left_open() -> None:
    store = EraseStore(["phone_p_1_20261212-090000", "phone_p2_20261212-100000"])
    life = SessionLifetime(store, grace_s=100)
    assert await life.sweep() == store.open_roots == store.erased
    assert device_of("phone_p_1_20261212-090000") == "p_1" and device_of("tum_desk") == ""


async def test_frames_after_end_session_go_to_the_new_session(client: TestClient) -> None:
    """The stream socket's end_session: answered with the new root, and later keyframes belong to it."""
    app = client.app  # type: ignore[attr-defined]
    erased: list[str] = []

    class Store:
        async def erase_session_memory(self, root: str) -> dict[str, int]:
            erased.append(root)
            return {}

    app.state.ingest.lifetime.store = Store()
    with client.websocket_connect("/ws/stream/p9") as ws:
        first = app.state.ingest.lifetime.base("p9")
        ws.send_text(json.dumps({"type": "end_session"}))
        reply = json.loads(ws.receive_text())
        assert reply["type"] == "session_ended" and reply["session"] != first
        assert erased == [first] and app.state.ingest.lifetime.base("p9") == reply["session"]


# --- the Console --------------------------------------------------------------------------------------


class RouteStore(FakeStore):
    def __init__(self, keyframe_dir: Path) -> None:
        super().__init__()
        self.keyframe_dir = keyframe_dir
        self.objects_by_id: dict[str, CatalogueObject] = {}

    async def get_object(self, object_id: str) -> CatalogueObject | None:
        return self.objects_by_id.get(object_id)

    async def delete_object(self, object_id: str, merge_m: float = 0.5) -> CatalogueObject | None:
        return self.objects_by_id.pop(object_id, None)


@pytest.fixture
def with_people(client: TestClient, tmp_path: Path) -> tuple[TestClient, RouteStore]:
    store = RouteStore(tmp_path)
    app = client.app  # type: ignore[attr-defined]
    app.state.memory = SimpleNamespace(store=store)
    app.state.people = PeopleService(store, None)
    return client, store


async def _add(store: RouteStore, name: str) -> Person:
    (store.keyframe_dir / "people").mkdir(exist_ok=True)
    person = await store.add_person(ROOT, "p1", name, AHMED, time.time(), "brother", "", b"\xff\xd8x")
    (store.keyframe_dir / "people" / "x.jpg").write_bytes(b"\xff\xd8face")
    return person


def test_the_people_tab_lists_edits_and_removes(with_people: tuple[TestClient, RouteStore]) -> None:
    client, store = with_people
    assert tab("people").enabled  # type: ignore[union-attr]
    person = asyncio.run(_add(store, "Ahmed"))
    assert client.get("/people").status_code == 200
    page = client.get("/partials/people").text
    assert "Ahmed" in page and "brother" in page and "Remove" in page
    assert client.get(f"/people/{person.id}/thumb.jpg").content == b"\xff\xd8face"
    edited = client.post(f"/api/people/{person.id}", data={"name": "Ahmed Ali", "relation": "cousin", "notes": "tall"})
    assert edited.json()["relation"] == "cousin" and store.people_by_id[person.id].name == "Ahmed Ali"
    assert client.post(f"/api/people/{person.id}", data={"name": "  "}).status_code == 400
    card = client.post(f"/api/people/{person.id}", data={"name": "Ahmed"}, headers={"HX-Request": "true"}).text
    assert "person-card" in card
    assert client.delete(f"/api/people/{person.id}").json()["name"] == "Ahmed"
    assert store.people_by_id == {}
    assert client.delete(f"/api/people/{person.id}").status_code == 404
    assert client.delete("/api/people/not-a-uuid").status_code == 404


def test_people_off_says_why(client: TestClient) -> None:
    data = client.get("/api/people").json()
    assert data["on"] is False and data["people"] == []


def test_an_object_can_be_removed(with_people: tuple[TestClient, RouteStore]) -> None:
    client, store = with_people
    oid = str(uuid.uuid4())
    store.objects_by_id[oid] = CatalogueObject(oid, "w1", "mug", (1.0, 0.0, 2.0), 0.0, 1.0, 1, None, (0, 0, 1, 1), 0.9)
    assert client.delete(f"/api/objects/{oid}", headers={"HX-Request": "true"}).text == ""
    assert store.objects_by_id == {} and client.delete(f"/api/objects/{oid}").status_code == 404


def test_the_phone_page_has_end_session_and_people_chips(client: TestClient) -> None:
    page = (Path(__file__).parents[1] / "basir" / "api" / "phone" / "index.html").read_text()
    script = (Path(__file__).parents[1] / "basir" / "api" / "phone" / "people.js").read_text()
    assert 'id="session-end"' in page and 'id="people-here"' in page and "/phone/people.js" in page
    assert '"end_session"' in script and "session_ended" in script and "person_seen" in script


# --- the phone's People sheet and the Console's In view now (2026-12-14) ------------------------------------


def _streaming_people(with_people: tuple[TestClient, RouteStore]) -> tuple[TestClient, PeopleService]:
    client, _ = with_people
    app = client.app  # type: ignore[attr-defined]
    svc = app.state.people
    app.state.ingest.people = svc
    return client, svc


def test_the_people_sheet_lists_introduces_and_forgets(with_people: tuple[TestClient, RouteStore]) -> None:
    client, svc = _streaming_people(with_people)
    with client.websocket_connect("/ws/stream/p1") as ws:
        ws.send_text(json.dumps({"type": "people_list"}))
        empty = json.loads(ws.receive_text())
        assert empty == {
            "type": "people_list",
            "on": True,
            "people": [],
            "live": [],
            "owner": False,
            "owner_name": None,
        }
        asyncio.run(look(svc, [face(SARA)], time.time()))  # a new face in view
        ws.send_text(json.dumps({"type": "introduce", "name": " Sara ", "relation": "sister"}))
        reply, listing = json.loads(ws.receive_text()), json.loads(ws.receive_text())
        assert reply["type"] == "people_reply" and reply["action"] == "introduce" and reply["status"] == "introduced"
        assert "Now ask" not in reply["message"]  # the LLM's hint is not for the phone
        assert [(p["name"], p["relation"]) for p in listing["people"]] == [("Sara", "sister")]
        ws.send_text(json.dumps({"type": "introduce", "name": ""}))
        assert json.loads(ws.receive_text())["status"] == "bad"
        ws.receive_text()
        ws.send_text(json.dumps({"type": "forget_person", "name": "sara"}))
        assert json.loads(ws.receive_text())["status"] == "forgotten"
        assert json.loads(ws.receive_text())["people"] == []


def test_the_flip_tells_the_people_service(with_people: tuple[TestClient, RouteStore]) -> None:
    client, svc = _streaming_people(with_people)
    with client.websocket_connect("/ws/stream/p1") as ws:
        ws.send_text(json.dumps({"type": "camera", "facing": "front"}))
        ws.receive_text()
        assert svc.facing["p1"] == "front" and "p1" in svc.greet
        ws.send_text(json.dumps({"type": "camera", "facing": "back"}))
        ws.receive_text()
        assert svc.facing["p1"] == "back" and "p1" not in svc.greet


def test_the_console_shows_faces_in_view_and_names_one(with_people: tuple[TestClient, RouteStore]) -> None:
    client, svc = _streaming_people(with_people)
    assert "No phone is streaming" in client.get("/partials/people/live").text
    with client.websocket_connect("/ws/stream/p1"):
        asyncio.run(look(svc, [face(AHMED, (40, 60, 160, 200)), face(SARA)], time.time()))
        page = client.get("/partials/people/live").text
        assert page.count("Someone new") == 2 and "Name this face" in page and "back camera" in page
        assert client.get("/people/live/p1/back/0.jpg").content.startswith(b"\xff\xd8")
        assert client.get("/people/live/p1/back/9.jpg").status_code == 404
        assert client.get("/people/live/p1/side/0.jpg").status_code == 404
        named = client.post(
            "/api/people/live/p1/introduce",
            data={"name": "Ahmed", "relation": "brother", "box": "40,60,160,200"},
            headers={"HX-Request": "true"},
        )
        assert "Remembered Ahmed" in named.text
        assert client.post("/api/people/live/p1/introduce", data={"name": "X", "box": "1,2"}).status_code == 400
        asyncio.run(look(svc, [face(AHMED, (40, 60, 160, 200)), face(SARA)], time.time()))
        page = client.get("/partials/people/live").text
        assert "<strong>Ahmed</strong>" in page and page.count("Someone new") == 1
    assert "In view now" in client.get("/people").text


class LiveStore(EraseStore):
    """docs/48: remembers when each open session's phone was last connected."""

    def __init__(self, open_roots: list[str], live: dict[str, tuple[str, int, float]]) -> None:
        super().__init__(open_roots)
        self.live = live
        self.touched: list[list[tuple[str, str, int]]] = []
        self.dropped: list[str] = []

    async def live_sessions(self) -> dict[str, tuple[str, int, float]]:
        return self.live

    async def touch_live_sessions(self, sessions: list[tuple[str, str, int]]) -> None:
        self.touched.append(list(sessions))

    async def drop_live_session(self, root: str) -> None:
        self.dropped.append(root)


async def test_a_restart_keeps_a_session_whose_phone_comes_back() -> None:
    recent, old = "phone_p1_20261214-090000", "phone_p2_20261214-080000"
    store = LiveStore([recent, old], {recent: ("p1", 2, 40.0), old: ("p2", 0, 3_600.0)})
    life = SessionLifetime(store, grace_s=0.2, restart_grace_s=600)
    assert await life.sweep() == [old] and store.erased == [old] and store.dropped == [old]
    assert life.base("p1") == recent
    assert life.begin("p1") == f"{recent}.c3"  # the phone is back: the same session, its next part
    assert await life.touch() is None and store.touched[-1] == [(recent, "p1", 3)]
    await life.close()


async def test_a_kept_session_ends_if_its_phone_does_not_come_back() -> None:
    root = "phone_p1_20261214-090000"
    store = LiveStore([root], {root: ("p1", 0, 10.0)})
    life = SessionLifetime(store, grace_s=0.1, restart_grace_s=600)
    assert await life.sweep() == []
    await asyncio.sleep(0.25)
    assert store.erased == [root] and life.base("p1") is None
    await life.close()
