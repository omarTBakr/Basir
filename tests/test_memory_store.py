"""MemoryStore against a real pgvector Postgres (the stack's), in a throwaway database.

Marked `pg`: skipped when the stack's Postgres is not running.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path
import time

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
