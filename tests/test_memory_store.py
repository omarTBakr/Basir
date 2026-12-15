"""MemoryStore against a real pgvector Postgres (the stack's), in a throwaway database.

Marked `pg`: skipped when the stack's Postgres is not running.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path
import time
import uuid

import numpy as np
import pytest

from basir.memory.store import MemoryStore, NewKeyframe, SessionFrame, memory_dsn
from utilities.config import Settings

pytestmark = [pytest.mark.anyio, pytest.mark.pg]
TEST_DB = "basir_test"


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def _unit(*values: float) -> np.ndarray:
    v = np.zeros(768, np.float32)
    v[: len(values)] = values
    return v / np.linalg.norm(v)


@pytest.fixture
async def store(tmp_path: Path) -> AsyncIterator[MemoryStore]:
    import psycopg

    dsn = memory_dsn(Settings(_env_file=tmp_path / "none.env")).rsplit("/", 1)[0] + f"/{TEST_DB}"
    try:
        admin = dsn.rsplit("/", 1)[0] + "/postgres"
        async with await psycopg.AsyncConnection.connect(admin, autocommit=True, connect_timeout=3) as conn:
            await conn.execute(f"DROP DATABASE IF EXISTS {TEST_DB}")
    except psycopg.OperationalError as e:
        pytest.skip(f"the stack's Postgres is not reachable: {e}")
    memory = MemoryStore(dsn, tmp_path / "keyframes")
    await memory.open()  # creates the database and the schema
    yield memory
    await memory.close()
    async with await psycopg.AsyncConnection.connect(admin, autocommit=True) as conn:
        await conn.execute(f"DROP DATABASE IF EXISTS {TEST_DB}")


def _frame(session: str, t: float, embedding: np.ndarray) -> NewKeyframe:
    return NewKeyframe("realme-14", session, t, 1.5, b"\xff\xd8 jpeg", 640, 480, embedding)


async def test_nearest_finds_the_most_similar_keyframes(store: MemoryStore) -> None:
    now = time.time()
    a = await store.insert(_frame("s1", now - 100, _unit(1, 0)))
    b = await store.insert(_frame("s1", now - 50, _unit(0, 1)))
    await store.insert(_frame("s2", now - 10, _unit(1, 1)))
    assert await store.count() == 3
    nearest = await store.nearest(_unit(1, 0.1), 2)
    assert nearest[0].id == a.id and nearest[0].similarity > nearest[1].similarity
    assert store.path(a).read_bytes() == b"\xff\xd8 jpeg"
    assert (await store.nearest(_unit(0, 1), 5, since=now - 60))[0].id == b.id
    assert all(kf.t_wall >= now - 60 for kf in await store.nearest(_unit(0, 1), 5, since=now - 60))


async def test_nearest_can_keep_to_one_phone_session(store: MemoryStore) -> None:
    now = time.time()
    await store.insert(_frame("phone_a_1", now - 30, _unit(1, 0)))
    await store.insert(_frame("phone_a_1.s1", now - 20, _unit(1, 0)))
    await store.insert(_frame("phone_a_10", now - 10, _unit(1, 0)))  # starts with the same text: another session
    await store.insert(_frame("phone_b_1", now - 5, _unit(1, 0)))
    scoped = await store.nearest(_unit(1, 0), 10, session="phone_a_1")
    assert sorted(kf.session for kf in scoped) == ["phone_a_1", "phone_a_1.s1"]
    assert await store.latest_session("realme-14") == "phone_b_1"


async def test_similarities_of_listed_keyframes_to_a_text(store: MemoryStore) -> None:
    now = time.time()
    a = await store.insert(_frame("s1", now - 100, _unit(1, 0)))
    b = await store.insert(_frame("s1", now - 50, _unit(0, 1)))
    sims = await store.similarities([a.id, b.id], _unit(1, 0))
    assert sims[a.id] == pytest.approx(1.0, abs=1e-4) and sims[b.id] == pytest.approx(0.0, abs=1e-4)
    assert await store.similarities([], _unit(1, 0)) == {}


async def test_detections_are_cached_and_go_with_their_session(store: MemoryStore) -> None:
    kf = await store.insert(_frame("s1", time.time(), _unit(1)))
    await store.cache_boxes(kf.id, "keys", "dino", [{"box": [1, 2, 3, 4], "score": 0.5}])
    await store.cache_boxes(kf.id, "mouse", "dino", [])
    cached = await store.cached_boxes([kf.id], "keys", "dino")
    assert cached == {kf.id: [{"box": [1, 2, 3, 4], "score": 0.5}]}
    assert (await store.cached_boxes([kf.id], "mouse", "dino")) == {kf.id: []}
    sessions = await store.sessions()
    assert sessions[0]["session"] == "s1" and sessions[0]["keyframes"] == 1 and sessions[0]["latest"] == [kf.id]
    assert await store.delete_session("s1") == 1
    assert await store.count() == 0 and not (store.keyframe_dir / "s1").exists()
    assert await store.cached_boxes([kf.id], "keys", "dino") == {}


async def test_a_posed_session_records_its_world_and_up(store: MemoryStore) -> None:
    pose = [float(v) for v in np.eye(4).reshape(-1)]
    frame = NewKeyframe(
        "sim", "room", time.time(), 1.0, b"\xff\xd8", 640, 480, _unit(1), pose=pose, up=[0, 0, 1], world="tum-freiburg1"
    )
    await store.insert(frame)
    assert await store.session_frame("room") == SessionFrame("tum-freiburg1", (0.0, 0.0, 1.0))
    assert await store.session_frame("phone_x") == SessionFrame("phone_x", (0.0, 1.0, 0.0))  # never seen: its own
    await store.delete_session("room")
    assert (await store.session_frame("room")).world == "room"


async def test_sightings_are_read_in_their_sessions_current_world(store: MemoryStore) -> None:
    now = time.time()
    pose = [float(v) for v in np.eye(4).reshape(-1)]
    await store.insert(NewKeyframe("p", "phone_p_1", now, 1.0, b"\xff\xd8", 640, 480, _unit(1), pose=pose))
    await store.add_sighting("phone_p_1", "p", "keys", [0.0, 0.0, 2.0], 0.8, now - 60)
    await store.add_sighting("phone_p_1.s1", "p", "keys", [1.0, 0.0, 0.0], 0.7, now - 10)
    await store.add_sighting("phone_q_1", "q", "keys", [9.0, 0.0, 0.0], 0.9, now)  # another phone's session
    await store.add_sighting("phone_p_1", "p", "cup", [5.0, 0.0, 0.0], 0.9, now)
    shift = np.eye(4)
    shift[0, 3] = 3.0
    await store.join_world("phone_p_1.s1", "p", "phone_p_1", [0.0, -1.0, 0.0], shift)  # the segment merged back
    got = await store.remembered(["keys"], "phone_p_1")
    assert [(r.session, r.world) for r in got] == [("phone_p_1.s1", "phone_p_1"), ("phone_p_1", "phone_p_1")]
    assert got[0].xyz == pytest.approx((4.0, 0.0, 0.0)) and got[1].xyz == pytest.approx((0.0, 0.0, 2.0))
    assert [r.label for r in await store.remembered(["keys", "cup"], "phone_p_1", since=now - 30)] == ["cup", "keys"]
    await store.mark_stale([got[0].id])
    assert [r.session for r in await store.remembered(["keys"], "phone_p_1")] == ["phone_p_1"]


async def test_forget_all_empties_every_memory_table(store: MemoryStore) -> None:
    now = time.time()
    await store.insert(NewKeyframe("p", "phone_p_1", now, 1.0, b"\xff\xd8", 640, 480, _unit(1)))
    await store.add_sighting("phone_p_1", "p", "keys", [0.0, 0.0, 2.0], 0.8, now)
    before = await store.forget_all()
    assert before["keyframes"] == 1 and before["object_sightings"] == 1
    assert set((await store.table_counts()).values()) == {0} and await store.count() == 0


# --- people and the end of a session (docs/41) ---------------------------------------------------


def _face(seed: int) -> np.ndarray:
    v = np.random.default_rng(seed).normal(size=512).astype(np.float32)
    return v / np.linalg.norm(v)


async def test_people_are_kept_per_session_with_their_faces(store: MemoryStore) -> None:
    now = time.time()
    root = "phone_p_20261213-100000"
    ahmed = await store.add_person(root, "p", "Ahmed", _face(1), now, "brother", "", b"\xff\xd8thumb")
    await store.add_person("phone_q_20261213-100000", "q", "Sara", _face(2), now)
    assert (store.keyframe_dir / ahmed.thumb_path).read_bytes() == b"\xff\xd8thumb"  # type: ignore[operator]
    assert await store.add_face(ahmed.id, _face(3), now)
    assert not await store.add_face(ahmed.id, _face(1), now)  # the same view again adds nothing
    faces = await store.person_faces(root)
    assert [pid for pid, _ in faces] == [ahmed.id, ahmed.id]
    await store.saw_person(ahmed.id, now + 5, "w1", [1.0, 2.0, 3.0])
    updated = await store.update_person(ahmed.id, notes="likes tea")
    assert updated is not None and updated.notes == "likes tea" and updated.relation == "brother"
    assert updated.xyz == (1.0, 2.0, 3.0) and updated.world == "w1" and updated.faces == 2
    assert [p.name for p in await store.people(root)] == ["Ahmed"]
    gone = await store.delete_person(ahmed.id)
    assert gone is not None and not (store.keyframe_dir / ahmed.thumb_path).exists()  # type: ignore[operator]
    assert await store.person_faces(root) == [] and await store.delete_person(ahmed.id) is None


async def test_removing_one_object_takes_its_nearby_sightings(store: MemoryStore) -> None:
    from basir.memory.store import CatalogueObject

    now = time.time()
    await store.insert(
        NewKeyframe("p", "phone_p_1", now, 1.0, b"\xff\xd8", 640, 480, _unit(1), pose=list(np.eye(4).flatten()))
    )
    (store.keyframe_dir / "objects").mkdir(parents=True, exist_ok=True)
    (store.keyframe_dir / "objects" / "m.jpg").write_bytes(b"\xff\xd8")
    mug = CatalogueObject(
        "00000000-0000-0000-0000-00000000000a",
        "phone_p_1",
        "mug",
        (0.0, 0.0, 2.0),
        now,
        now,
        2,
        None,
        (0, 0, 1, 1),
        0.9,
        "objects/m.jpg",
    )
    await store.save_object(mug)
    await store.add_sighting("phone_p_1", "p", "mug", [0.1, 0.0, 2.0], 0.8, now)  # this mug
    await store.add_sighting("phone_p_1", "p", "mug", [3.0, 0.0, 0.0], 0.8, now)  # another mug across the room
    removed = await store.delete_object(mug.id, merge_m=0.5)
    assert removed is not None and await store.get_object(mug.id) is None
    assert not (store.keyframe_dir / "objects" / "m.jpg").exists()
    assert [r.xyz for r in await store.remembered(["mug"])] == [(3.0, 0.0, 0.0)]


async def test_a_session_end_erases_its_people_and_objects_but_not_its_keyframes(store: MemoryStore) -> None:
    from basir.memory.store import CatalogueObject

    now = time.time()
    root, other = "phone_p_20261213-100000", "phone_q_20261213-100000"
    pose = list(np.eye(4).flatten())
    await store.insert(NewKeyframe("p", root, now, 1.0, b"\xff\xd8", 640, 480, _unit(1), pose=pose, world="arA"))
    await store.insert(NewKeyframe("p", f"{root}.c1", now, 1.0, b"\xff\xd8", 640, 480, _unit(2), pose=pose))
    await store.insert(NewKeyframe("q", other, now, 1.0, b"\xff\xd8", 640, 480, _unit(3), pose=pose))
    for world, label in (("arA", "mug"), (f"{root}.c1", "keys"), (other, "chair")):
        oid = f"00000000-0000-0000-0000-{abs(hash(label)) % 10**12:012d}"
        await store.save_object(
            CatalogueObject(oid, world, label, (0.0, 0.0, 1.0), now, now, 1, None, (0, 0, 1, 1), 0.9)
        )
    await store.add_sighting(f"{root}.c1", "p", "keys", [0.0, 0.0, 1.0], 0.8, now)
    await store.add_person(root, "p", "Ahmed", _face(1), now)
    await store.add_person(other, "q", "Sara", _face(2), now)
    assert set(await store.open_phone_sessions()) == {root, other}
    counts = await store.erase_session_memory(root)
    assert counts == {"people": 1, "objects": 2, "sightings": 1}
    assert [o.label for o in await store.objects()] == ["chair"]
    assert [p.name for p in await store.people()] == ["Sara"]
    assert await store.count() == 3 and await store.open_phone_sessions() == [other]
    assert await store.uncatalogued(10) and all(k.session == other for k in await store.uncatalogued(10))
    await store.clear_objects()  # a re-scan skips the ended session's keyframes
    assert {k.session for k in await store.uncatalogued(10)} == {other}


# --- taught objects and the phone owner (docs/42) -------------------------------------------------


async def test_a_taught_object_is_kept_with_its_session_and_found_by_name(store: MemoryStore) -> None:
    now = time.time()
    root = "phone_p_20261213-110000"
    obj = await store.add_taught_object(
        root,
        root,
        "p",
        "w1",
        "blood pressure monitor",
        "جهاز الضغط",
        [0.0, 0.0, 1.5],
        [1, 2, 3, 4],
        now,
        _unit(1),
        b"\xff\xd8crop",
    )
    assert obj.name == "جهاز الضغط" and obj.taught_session == root and obj.as_dict()["taught"]
    assert (store.keyframe_dir / obj.thumb_path).read_bytes() == b"\xff\xd8crop"  # type: ignore[operator]
    assert [r.label for r in await store.remembered(["blood pressure monitor"], root)] == ["blood pressure monitor"]
    assert await store.add_look(obj.id, _unit(1, 1), now) and not await store.add_look(obj.id, _unit(1), now)
    assert [oid for oid, _ in await store.taught_looks(root)] == [obj.id, obj.id]
    await store.saw_taught(obj.id, root, "p", "w1", [1.0, 0.0, 1.5], [1, 2, 3, 4], now + 10, 0.9)
    again = await store.get_object(obj.id)
    assert again is not None and again.sightings == 2 and again.xyz == (1.0, 0.0, 1.5)
    assert len(await store.remembered(["blood pressure monitor"], root)) == 2
    await store.saw_taught(obj.id, root, "p", "", None, [1, 2, 3, 4], now + 20, 0.9)  # no position: place kept
    kept = await store.get_object(obj.id)
    assert kept is not None and kept.xyz == (1.0, 0.0, 1.5) and kept.world == "w1"
    await store.clear_objects()  # the catalogue's Clear keeps what the user taught
    assert [o.id for o in await store.taught_objects(root)] == [obj.id]
    assert root in await store.open_phone_sessions()
    counts = await store.erase_session_memory(root)
    assert counts["objects"] == 1 and await store.taught_objects(root) == [] and await store.taught_looks(root) == []
    assert not (store.keyframe_dir / obj.thumb_path).exists()  # type: ignore[operator]


async def test_the_phone_owner_is_kept_across_sessions(store: MemoryStore) -> None:
    assert await store.owner_faces("p") == []
    await store.set_owner("p", [_face(1), _face(2)], b"\xff\xd8me")
    assert len(await store.owner_faces("p")) == 2
    [owner] = await store.owners()
    assert owner["device"] == "p" and owner["faces"] == 2
    assert (store.keyframe_dir / owner["thumb_path"]).read_bytes() == b"\xff\xd8me"
    await store.set_owner("p", [_face(3)])  # learnt again: replaces
    assert len(await store.owner_faces("p")) == 1
    await store.erase_session_memory("phone_p_20261213-110000")
    assert len(await store.owner_faces("p")) == 1  # a session's end does not forget the owner
    assert await store.delete_owner("p") and not await store.delete_owner("p") and await store.owners() == []


async def test_the_owner_s_name_is_kept_and_survives_learning_the_face_again(store: MemoryStore) -> None:
    assert await store.owner("p") is None and not await store.set_owner_name("p", "Omar")  # no face: nobody to name
    await store.set_owner("p", [_face(1)])
    assert await store.owner("p") == {"name": None, "name_asked": None}
    await store.owner_name_asked("p")
    assert (await store.owner("p"))["name_asked"] is not None  # type: ignore[index]
    assert await store.set_owner_name("p", "Omar")
    await store.set_owner("p", [_face(2), _face(3)])  # the face learnt again: the name stays
    assert (await store.owner("p"))["name"] == "Omar" and (await store.owners())[0]["name"] == "Omar"  # type: ignore[index]


async def test_live_sessions_remember_when_their_phone_was_here(store: MemoryStore) -> None:
    """docs/48: what a restart needs to keep a session its phone comes back to."""
    root = "phone_p_20261214-100000"
    await store.touch_live_sessions([(root, "p", 0)])
    await store.touch_live_sessions([(root, "p", 2)])  # the phone reconnected twice since
    live = await store.live_sessions()
    assert live[root][:2] == ("p", 2) and 0 <= live[root][2] < 5
    await store.drop_live_session(root)
    assert await store.live_sessions() == {}


async def test_a_room_scan_s_sessions_sightings_and_objects(store: MemoryStore) -> None:
    """docs/57: the scan's sessions are found by prefix; its sightings by source; a new scan detaches the sessions
    that joined the old one, and forgets the home world's catalogue objects but not the ones a person taught."""
    from basir.memory.store import CatalogueObject

    now = time.time()
    pose = [float(v) for v in np.eye(4).reshape(-1)]
    kf = await store.insert(
        NewKeyframe("p", "scan_p_1", now, 1.0, b"\xff\xd8", 640, 480, _unit(1), pose=pose, up=[0, 1, 0], world="home")
    )
    await store.insert(NewKeyframe("p", "phone_p_2", now, 1.0, b"\xff\xd8", 640, 480, _unit(2), pose=pose))
    shift = np.eye(4)
    shift[0, 3] = 2.0
    await store.join_world("phone_p_2", "p", "home", [0.0, 1.0, 0.0], shift)
    assert await store.world_sessions("home", "scan_") == ["scan_p_1"]
    await store.add_sighting("scan_p_1", "p", "keys", [0.0, 0.0, 2.0], 0.8, now - 86400, kf.id, None, "scan")
    await store.add_sighting("phone_p_2", "p", "keys", [1.0, 0.0, 0.0], 0.7, now)
    got = await store.remembered(["keys"], None, None, source="scan")
    assert [(r.session, r.world, r.source) for r in got] == [("scan_p_1", "home", "scan")]
    ids = [i for i, _, _ in await store.session_sightings("scan_p_1")]
    assert len(ids) == 1
    a, b = str(uuid.uuid4()), str(uuid.uuid4())
    for name, taught in ((a, None), (b, "phone_p_2")):
        await store.save_object(
            CatalogueObject(
                name, "home", "keys", (0.0, 0.0, 2.0), now, now, 1, None, (1, 2, 3, 4), 0.8, None, None, taught
            )
        )
    async with store._pool.connection() as conn:  # taught objects are written by the teach flow (docs/42)
        await conn.execute("UPDATE objects SET taught_session = 'phone_p_2' WHERE id = %s", (b,))
    assert await store.clear_world_objects("home") == 1
    assert [o.id for o in await store.objects(world="home")] == [b]
    assert await store.detach_world("home", "scan_") == ["phone_p_2"]
    assert (await store.session_frame("phone_p_2")).world == "phone_p_2"
    assert (await store.session_frame("scan_p_1")).world == "home"
    assert await store.delete_sightings(ids) == 1
    assert await store.remembered(["keys"], None, None, source="scan") == []
