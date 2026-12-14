"""The keyframe memory in Postgres (pgvector): keyframe rows with their SigLIP 2 embedding, and a
cache of Grounding DINO results per (keyframe, phrase).

The JPEG (and the AR depth PNG) of each keyframe live on disk under `keyframe_dir`, at
`<session>/<t_wall>.jpg`; the row keeps the path relative to that folder, so the folder can move.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
import hashlib
import json
import logging
from pathlib import Path
import re
from typing import Any
import uuid

import numpy as np

from basir.core.geometry import WEBXR_UP
from basir.pipelines.airflow_client import STACK_ENV
from utilities.config import Settings, parse_env_file

logger = logging.getLogger("basir.memory.store")

SCHEMA = Path(__file__).with_name("schema.sql")


def memory_dsn(settings: Settings, stack_env: Path = STACK_ENV) -> str:
    """`memory_db_url`, or the stack's Postgres (env/stack.env credentials) with database `basir`."""
    if settings.memory_db_url:
        return settings.memory_db_url
    env = parse_env_file(stack_env)
    user, password = env.get("POSTGRES_USER", "basir"), env.get("POSTGRES_PASSWORD", "")
    port = env.get("POSTGRES_PORT", "15433")
    return f"postgresql://{user}:{password}@127.0.0.1:{port}/basir"


UP_UPDATE_DEG = 1.0


def _angle_deg(a: Sequence[float], b: Sequence[float]) -> float:
    u, v = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    cos = float(np.dot(u, v) / max(np.linalg.norm(u) * np.linalg.norm(v), 1e-12))
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))


_DERIVED = re.compile(r"(\.c\d+)?(\.r\d+)?(\.s\d+)?(\.h)?$")


def session_root(session: str) -> str:
    """The phone session a memory session belongs to: `x.c1` (reconnected within the grace period, docs/41),
    `x.r1` (AR restart), `x.s2` (tracking segment) and `x.s2.h` (relocalised) -> `x`."""
    return _DERIVED.sub("", session, count=1)


@dataclass(frozen=True)
class Keyframe:
    """One stored keyframe (without its embedding, which stays in the database)."""

    id: str
    device: str
    session: str
    t_wall: float  # seconds since the epoch
    jpeg_path: str  # relative to keyframe_dir
    width: int
    height: int
    pose: list[float] | None = None
    depth_path: str | None = None
    similarity: float = 0.0  # to the query text, when returned by `nearest`
    intrinsics: dict[str, float] | None = None  # of the JPEG (and the depth PNG, stored at the same size)

    @property
    def K(self) -> np.ndarray | None:
        k = self.intrinsics
        if not k:
            return None
        return np.array([[k["fx"], 0.0, k["cx"]], [0.0, k["fy"], k["cy"]], [0.0, 0.0, 1.0]])

    @property
    def pose_matrix(self) -> np.ndarray | None:
        return np.asarray(self.pose, dtype=np.float64).reshape(4, 4) if self.pose else None


@dataclass(frozen=True)
class NewKeyframe:
    device: str
    session: str
    t_wall: float
    t_sensor: float | None
    jpeg: bytes
    width: int
    height: int
    embedding: np.ndarray
    pose: list[float] | None = None
    intrinsics: dict[str, float] | None = None
    depth_png: bytes | None = None
    up: list[float] | None = None  # the pose's world up; stored per session
    world: str | None = None  # the pose's world frame; None = the session's own


@dataclass(frozen=True)
class Remembered:
    """One stored sighting of an object, its position moved into its session's current world (docs/33)."""

    id: int
    label: str
    world: str
    xyz: tuple[float, float, float]
    score: float
    t_wall: float
    device: str
    session: str
    keyframe_id: str | None
    box: tuple[float, ...]
    source: str
    camera: tuple[float, float, float] | None = None  # where the camera stood when it saw it, in `world`


@dataclass(frozen=True)
class CatalogueObject:
    """One thing in the object catalogue: a label at a place in a world, with its best view (docs/33)."""

    id: str
    world: str
    label: str
    xyz: tuple[float, ...] | None  # None: seen in a keyframe without depth or pose
    first_seen: float
    last_seen: float
    sightings: int
    keyframe_id: str | None
    box: tuple[float, ...]
    score: float
    thumb_path: str | None = None
    name: str | None = None  # docs/42: the user's name for a taught object ("جهاز الضغط")
    taught_session: str | None = None  # docs/42: the phone session root that taught it; None = the catalogue's

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name or self.label,
            "taught": self.taught_session is not None,
            "world": self.world,
            "label": self.label,
            "xyz": [round(v, 3) for v in self.xyz] if self.xyz is not None else None,
            "first_seen": self.first_seen,
            "last_seen": self.last_seen,
            "sightings": self.sightings,
            "keyframe_id": self.keyframe_id,
            "box": list(self.box),
            "score": round(self.score, 3),
            "has_thumb": self.thumb_path is not None,
        }


@dataclass(frozen=True)
class Person:
    """Someone introduced in one phone session (docs/41)."""

    id: str
    session: str  # the phone session's root
    device: str
    name: str
    relation: str
    notes: str
    created: float
    last_seen: float | None
    world: str | None
    xyz: tuple[float, ...] | None
    thumb_path: str | None = None
    faces: int = 0

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "session": self.session,
            "device": self.device,
            "name": self.name,
            "relation": self.relation,
            "notes": self.notes,
            "created": self.created,
            "last_seen": self.last_seen,
            "world": self.world,
            "xyz": [round(v, 3) for v in self.xyz] if self.xyz is not None else None,
            "has_thumb": self.thumb_path is not None,
            "faces": self.faces,
        }


MAX_FACES = 8  # face embeddings kept per person: the first, then views unlike those kept
MAX_LOOKS = 6  # docs/42: looks kept per taught object
LOOK_SAME_VIEW = 0.95  # a look this like a kept one adds nothing
FACE_SAME_VIEW = 0.9  # a new face this similar to a kept one adds nothing


def _family(column: str) -> str:
    """SQL: `column` is the phone session %s (the root) or one of its parts (root.…); takes the root twice."""
    return f"({column} = %s OR left({column}, length(%s) + 1) = %s || '.')"


@dataclass(frozen=True)
class SessionFrame:
    """The world a session's poses are in, and that world's up axis."""

    world: str
    up: tuple[float, float, float]


class MemoryStore:
    """Async access to the `basir` database. `open()` before use, `close()` at shutdown."""

    def __init__(self, dsn: str, keyframe_dir: Path) -> None:
        self.dsn = dsn
        self.keyframe_dir = Path(keyframe_dir)
        self._pool: Any = None
        self._sessions_known: dict[str, tuple[float, ...]] = {}  # session -> the world up recorded for it

    async def open(self) -> None:
        """Create the `basir` database if needed, apply the schema, and open the pool."""
        import psycopg
        from psycopg_pool import AsyncConnectionPool

        await _ensure_database(self.dsn)
        async with await psycopg.AsyncConnection.connect(self.dsn, autocommit=True) as conn:
            await conn.execute(SCHEMA.read_text())
        self._pool = AsyncConnectionPool(self.dsn, min_size=1, max_size=4, open=False, configure=_configure)
        await self._pool.open(wait=True, timeout=10)
        self.keyframe_dir.mkdir(parents=True, exist_ok=True)

    async def close(self) -> None:
        if self._pool is not None:
            await self._pool.close()
            self._pool = None

    # --- writing --------------------------------------------------------------------------

    async def insert(self, frame: NewKeyframe) -> Keyframe:
        """Write the keyframe's files, then its row."""
        kid = str(uuid.uuid4())
        stamp = f"{frame.t_wall:.3f}"
        rel = f"{frame.session}/{stamp}.jpg"
        folder = self.keyframe_dir / frame.session
        folder.mkdir(parents=True, exist_ok=True)
        (self.keyframe_dir / rel).write_bytes(frame.jpeg)
        depth_rel = None
        if frame.depth_png is not None:
            depth_rel = f"{frame.session}/{stamp}.png"
            (self.keyframe_dir / depth_rel).write_bytes(frame.depth_png)
        async with self._pool.connection() as conn:
            up = tuple(float(v) for v in (frame.up or WEBXR_UP))
            known = self._sessions_known.get(frame.session)
            if frame.pose is not None and known is None:
                await conn.execute(
                    "INSERT INTO memory_sessions (session, device, world, world_up) VALUES (%s, %s, %s, %s)"
                    " ON CONFLICT (session) DO NOTHING",
                    (frame.session, frame.device, frame.world or frame.session, list(up)),
                )
                self._sessions_known[frame.session] = up
            elif frame.pose is not None and known is not None and _angle_deg(known, up) > UP_UPDATE_DEG:
                # a colour-only phone's up settles as gravity readings come in (docs/32): keep the latest
                await conn.execute(
                    "UPDATE memory_sessions SET world_up = %s WHERE session = %s", (list(up), frame.session)
                )
                self._sessions_known[frame.session] = up
            await conn.execute(
                "INSERT INTO keyframes (id, device, session, t_wall, t_sensor, jpeg_path, depth_path, pose,"
                " intrinsics, width, height, embedding) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)",
                (
                    kid,
                    frame.device,
                    frame.session,
                    datetime.fromtimestamp(frame.t_wall, UTC),
                    frame.t_sensor,
                    rel,
                    depth_rel,
                    frame.pose,
                    json.dumps(frame.intrinsics) if frame.intrinsics else None,
                    frame.width,
                    frame.height,
                    np.asarray(frame.embedding, dtype=np.float32),
                ),
            )
        return Keyframe(
            kid,
            frame.device,
            frame.session,
            frame.t_wall,
            rel,
            frame.width,
            frame.height,
            frame.pose,
            depth_rel,
            intrinsics=frame.intrinsics,
        )

    async def cache_boxes(self, keyframe_id: str, phrase: str, model: str, boxes: list[dict[str, Any]]) -> None:
        async with self._pool.connection() as conn:
            await conn.execute(
                "INSERT INTO detections (keyframe_id, phrase, model, boxes) VALUES (%s,%s,%s,%s)"
                " ON CONFLICT (keyframe_id, phrase, model) DO UPDATE SET boxes = EXCLUDED.boxes",
                (keyframe_id, phrase, model, json.dumps(boxes)),
            )

    async def clear_detections(self) -> int:
        """Forget every cached detection (e.g. to time detection from scratch); returns the rows removed."""
        async with self._pool.connection() as conn:
            cursor = await conn.execute("DELETE FROM detections")
            return int(cursor.rowcount or 0)

    async def delete_session(self, session: str) -> int:
        """Remove a session's rows (detections cascade) and files; returns the keyframes removed."""
        async with self._pool.connection() as conn:
            cur = await conn.execute("DELETE FROM keyframes WHERE session = %s", (session,))
            removed = cur.rowcount
            await conn.execute("DELETE FROM memory_sessions WHERE session = %s", (session,))
        self._sessions_known.pop(session, None)
        folder = self.keyframe_dir / session
        if folder.is_dir() and folder.resolve().parent == self.keyframe_dir.resolve():
            for path in folder.iterdir():
                path.unlink(missing_ok=True)
            folder.rmdir()
        return int(removed)

    # --- reading --------------------------------------------------------------------------

    async def nearest(
        self, text_embedding: np.ndarray, k: int, since: float | None = None, session: str | None = None
    ) -> list[Keyframe]:
        """The `k` keyframes most similar to the text embedding (cosine), optionally since a wall time.

        `session`: only that phone session's keyframes (its tracking segments included, see `session_root`)."""
        query = (
            "SELECT id, device, session, extract(epoch from t_wall), jpeg_path, width, height, pose, depth_path,"
            " 1 - (embedding <=> %s) AS similarity, intrinsics FROM keyframes"
        )
        vector = np.asarray(text_embedding, dtype=np.float32)
        params: list[Any] = [vector]
        where: list[str] = []
        if since is not None:
            where.append("t_wall >= %s")
            params.append(datetime.fromtimestamp(since, UTC))
        if session is not None:
            where.append("(session = %s OR left(session, %s) = %s)")
            params += [session, len(session) + 1, session + "."]
        if where:
            query += " WHERE " + " AND ".join(where)
        query += " ORDER BY embedding <=> %s LIMIT %s"
        params += [vector, k]
        async with self._pool.connection() as conn:
            rows = await (await conn.execute(query, params)).fetchall()
        return [_keyframe(r[:9], similarity=float(r[9]), intrinsics=r[10]) for r in rows]

    async def similarities(self, keyframe_ids: list[str], text_embedding: np.ndarray) -> dict[str, float]:
        """Cosine of each listed keyframe to a text embedding (Phase 5 place prior)."""
        if not keyframe_ids:
            return {}
        async with self._pool.connection() as conn:
            rows = await (
                await conn.execute(
                    "SELECT id, 1 - (embedding <=> %s) FROM keyframes WHERE id = ANY(%s::uuid[])",
                    (np.asarray(text_embedding, dtype=np.float32), keyframe_ids),
                )
            ).fetchall()
        return {str(r[0]): float(r[1]) for r in rows}

    async def cached_boxes(self, keyframe_ids: list[str], phrase: str, model: str) -> dict[str, list[dict[str, Any]]]:
        if not keyframe_ids:
            return {}
        async with self._pool.connection() as conn:
            rows = await (
                await conn.execute(
                    "SELECT keyframe_id, boxes FROM detections"
                    " WHERE keyframe_id = ANY(%s) AND phrase = %s AND model = %s",
                    (keyframe_ids, phrase, model),
                )
            ).fetchall()
        return {str(r[0]): r[1] for r in rows}

    async def get(self, keyframe_id: str) -> Keyframe | None:
        async with self._pool.connection() as conn:
            row = await (
                await conn.execute(
                    "SELECT id, device, session, extract(epoch from t_wall), jpeg_path, width, height, pose,"
                    " depth_path, intrinsics FROM keyframes WHERE id = %s",
                    (keyframe_id,),
                )
            ).fetchone()
        if row is None:
            return None
        return _keyframe(row[:9], intrinsics=row[9])

    async def latest_session(self, device: str) -> str | None:
        """The phone session `device` streamed most recently (its root, without segment suffixes)."""
        async with self._pool.connection() as conn:
            row = await (
                await conn.execute(
                    "SELECT session FROM keyframes WHERE device = %s ORDER BY t_wall DESC LIMIT 1", (device,)
                )
            ).fetchone()
        return session_root(row[0]) if row else None

    async def session_frame(self, session: str) -> SessionFrame:
        """The session's world and up axis (its own world, WebXR up, if it was never recorded)."""
        async with self._pool.connection() as conn:
            row = await (
                await conn.execute("SELECT world, world_up FROM memory_sessions WHERE session = %s", (session,))
            ).fetchone()
        if row is None:
            return SessionFrame(session, WEBXR_UP)
        up = [float(v) for v in row[1]]
        return SessionFrame(row[0], (up[0], up[1], up[2]))

    async def depth(self, keyframe: Keyframe) -> np.ndarray | None:
        """The keyframe's depth in metres (float32), or None."""
        if not keyframe.depth_path:
            return None
        import cv2

        mm = cv2.imread(str(self.keyframe_dir / keyframe.depth_path), cv2.IMREAD_UNCHANGED)
        return None if mm is None else mm.astype(np.float32) / 1000.0

    async def count(self) -> int:
        async with self._pool.connection() as conn:
            row = await (await conn.execute("SELECT count(*) FROM keyframes")).fetchone()
        return int(row[0]) if row else 0

    async def sessions(self, limit: int = 20) -> list[dict[str, Any]]:
        """Sessions, newest first: device, keyframes, first and last time, the latest keyframe id."""
        async with self._pool.connection() as conn:
            rows = await (
                await conn.execute(
                    "SELECT session, min(device), count(*),"
                    " extract(epoch from min(t_wall)), extract(epoch from max(t_wall)),"
                    " (array_agg(id ORDER BY t_wall DESC))[1:6] FROM keyframes GROUP BY session"
                    " ORDER BY max(t_wall) DESC LIMIT %s",
                    (limit,),
                )
            ).fetchall()
        return [
            {
                "session": r[0],
                "device": r[1],
                "keyframes": r[2],
                "first": float(r[3]),
                "last": float(r[4]),
                "latest": [str(i) for i in r[5]],
            }
            for r in rows
        ]

    def path(self, keyframe: Keyframe) -> Path:
        return self.keyframe_dir / keyframe.jpeg_path

    # --- the object catalogue (docs/33) ---------------------------------------------------

    async def uncatalogued(self, limit: int, newest: bool = False) -> list[Keyframe]:
        """Keyframes the catalogue has not scanned yet, oldest first (newest first while a phone explores)."""
        order = "DESC" if newest else "ASC"
        async with self._pool.connection() as conn:
            rows = await (
                await conn.execute(
                    "SELECT id, device, session, extract(epoch from t_wall), jpeg_path, width, height, pose,"
                    f" depth_path, intrinsics FROM keyframes WHERE catalogued_at IS NULL ORDER BY t_wall {order}"
                    " LIMIT %s",
                    (limit,),
                )
            ).fetchall()
        return [_keyframe(r[:9], intrinsics=r[9]) for r in rows]

    async def uncatalogued_count(self) -> int:
        async with self._pool.connection() as conn:
            row = await (await conn.execute("SELECT count(*) FROM keyframes WHERE catalogued_at IS NULL")).fetchone()
        return int(row[0]) if row else 0

    async def mark_catalogued(self, keyframe_id: str) -> None:
        async with self._pool.connection() as conn:
            await conn.execute("UPDATE keyframes SET catalogued_at = now() WHERE id = %s", (keyframe_id,))

    async def objects(
        self, world: str | None = None, label: str | None = None, limit: int = 200
    ) -> list[CatalogueObject]:
        """Catalogued objects, most recently seen first, optionally of one world and/or label."""
        query = (
            "SELECT id, world, label, xyz, extract(epoch from first_seen), extract(epoch from last_seen), sightings,"
            " keyframe_id, box, score, thumb_path, name, taught_session FROM objects"
        )
        where: list[str] = []
        params: list[Any] = []
        if world is not None:
            where.append("world = %s")
            params.append(world)
        if label is not None:
            where.append("label = %s")
            params.append(label)
        if where:
            query += " WHERE " + " AND ".join(where)
        query += " ORDER BY last_seen DESC LIMIT %s"
        params.append(limit)
        async with self._pool.connection() as conn:
            rows = await (await conn.execute(query, params)).fetchall()
        return [_object(r) for r in rows]

    async def get_object(self, object_id: str) -> CatalogueObject | None:
        async with self._pool.connection() as conn:
            row = await (
                await conn.execute(
                    "SELECT id, world, label, xyz, extract(epoch from first_seen), extract(epoch from last_seen),"
                    " sightings, keyframe_id, box, score, thumb_path, name, taught_session FROM objects WHERE id = %s",
                    (object_id,),
                )
            ).fetchone()
        return _object(row) if row else None

    async def save_object(self, obj: CatalogueObject) -> None:
        """Insert or update one object (by id)."""
        async with self._pool.connection() as conn:
            await conn.execute(
                "INSERT INTO objects (id, world, label, xyz, first_seen, last_seen, sightings, keyframe_id, box,"
                " score, thumb_path) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) ON CONFLICT (id) DO UPDATE SET"
                " xyz = EXCLUDED.xyz, last_seen = EXCLUDED.last_seen, sightings = EXCLUDED.sightings,"
                " keyframe_id = EXCLUDED.keyframe_id, box = EXCLUDED.box, score = EXCLUDED.score,"
                " thumb_path = EXCLUDED.thumb_path",
                (
                    obj.id,
                    obj.world,
                    obj.label,
                    list(obj.xyz) if obj.xyz is not None else None,
                    datetime.fromtimestamp(obj.first_seen, UTC),
                    datetime.fromtimestamp(obj.last_seen, UTC),
                    obj.sightings,
                    obj.keyframe_id,
                    list(obj.box),
                    obj.score,
                    obj.thumb_path,
                ),
            )

    MEMORY_TABLES = (
        "owner_faces",
        "owners",
        "object_looks",
        "person_faces",
        "people",
        "ended_sessions",
        "live_sessions",
        "object_sightings",
        "objects",
        "detections",
        "keyframes",
        "memory_sessions",
    )

    async def table_counts(self) -> dict[str, int]:
        """Rows in each memory table."""
        async with self._pool.connection() as conn:
            return {
                t: int((await (await conn.execute(f"SELECT count(*) FROM {t}")).fetchone() or (0,))[0])
                for t in self.MEMORY_TABLES
            }

    async def forget_all(self) -> dict[str, int]:
        """Empty every memory table in one transaction (start clean); returns the rows each held. The keyframe files
        on disk are the caller's to remove (`scripts/forget.py`)."""
        counts = await self.table_counts()
        async with self._pool.connection() as conn, conn.transaction():
            await conn.execute(f"TRUNCATE {', '.join(self.MEMORY_TABLES)} RESTART IDENTITY CASCADE")
        return counts

    async def clear_objects(self) -> int:
        """Forget the catalogue (objects and the scanned marks), e.g. after changing the noun list. Keyframes of
        ended phone sessions stay marked, so their objects do not come back (docs/41); objects the user taught stay
        (docs/42)."""
        async with self._pool.connection() as conn:
            cur = await conn.execute("DELETE FROM objects WHERE taught_session IS NULL")  # taught ones stay
            await conn.execute(
                "UPDATE keyframes k SET catalogued_at = NULL WHERE NOT EXISTS (SELECT 1 FROM ended_sessions e"
                " WHERE k.session = e.session OR left(k.session, length(e.session) + 1) = e.session || '.')"
            )
        return int(cur.rowcount or 0)

    async def delete_object(self, object_id: str, merge_m: float = 0.5) -> CatalogueObject | None:
        """Remove one catalogue object, its thumbnail, and its sightings (same label and world, within `merge_m`);
        None if there is no such object. It comes back only if the camera sees it again."""
        obj = await self.get_object(object_id)
        if obj is None:
            return None
        stale: list[int] = []
        if obj.xyz is not None:
            here = np.asarray(obj.xyz, dtype=np.float64)
            for r in await self.remembered([obj.label], limit=10_000):
                if r.world == obj.world and float(np.linalg.norm(np.asarray(r.xyz) - here)) <= merge_m:
                    stale.append(r.id)
        async with self._pool.connection() as conn:
            await conn.execute("DELETE FROM objects WHERE id = %s", (object_id,))
            if stale:
                await conn.execute("DELETE FROM object_sightings WHERE id = ANY(%s)", (stale,))
        self._unlink(obj.thumb_path)
        return obj

    def _unlink(self, rel: str | None) -> None:
        """Remove a file under keyframe_dir (never outside it)."""
        if not rel:
            return
        path = (self.keyframe_dir / rel).resolve()
        if self.keyframe_dir.resolve() in path.parents:
            path.unlink(missing_ok=True)

    # --- people (docs/41) -------------------------------------------------------------------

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
        """A new person in phone session `session` (a root), with their first face."""
        pid = str(uuid.uuid4())
        rel = None
        if thumb_jpeg:
            rel = f"people/{pid}.jpg"
            (self.keyframe_dir / "people").mkdir(parents=True, exist_ok=True)
            (self.keyframe_dir / rel).write_bytes(thumb_jpeg)
        seen = datetime.fromtimestamp(t_wall, UTC)
        async with self._pool.connection() as conn, conn.transaction():
            await conn.execute(
                "INSERT INTO people (id, session, device, name, relation, notes, last_seen, thumb_path)"
                " VALUES (%s, %s, %s, %s, %s, %s, %s, %s)",
                (pid, session, device, name, relation, notes, seen, rel),
            )
            await conn.execute(
                "INSERT INTO person_faces (person_id, embedding, t_wall) VALUES (%s, %s, %s)",
                (pid, np.asarray(embedding, dtype=np.float32), seen),
            )
        person = await self.get_person(pid)
        assert person is not None
        return person

    async def add_face(self, person_id: str, embedding: np.ndarray, t_wall: float) -> bool:
        """Keep another view of a person's face, unless `MAX_FACES` are kept or it is like one of them."""
        vector = np.asarray(embedding, dtype=np.float32)
        async with self._pool.connection() as conn:
            row = await (
                await conn.execute(
                    "SELECT count(*), coalesce(max(1 - (embedding <=> %s)), 0) FROM person_faces WHERE person_id = %s",
                    (vector, person_id),
                )
            ).fetchone()
            if row is None or int(row[0]) >= MAX_FACES or float(row[1]) >= FACE_SAME_VIEW:
                return False
            await conn.execute(
                "INSERT INTO person_faces (person_id, embedding, t_wall) VALUES (%s, %s, %s)",
                (person_id, vector, datetime.fromtimestamp(t_wall, UTC)),
            )
        return True

    async def update_person(
        self, person_id: str, name: str | None = None, relation: str | None = None, notes: str | None = None
    ) -> Person | None:
        sets, args = [], []
        for column, value in (("name", name), ("relation", relation), ("notes", notes)):
            if value is not None:
                sets.append(f"{column} = %s")
                args.append(value)
        if sets:
            async with self._pool.connection() as conn:
                await conn.execute(f"UPDATE people SET {', '.join(sets)} WHERE id = %s", (*args, person_id))
        return await self.get_person(person_id)

    async def saw_person(
        self, person_id: str, t_wall: float, world: str | None = None, xyz: Sequence[float] | None = None
    ) -> None:
        """They were in view at `t_wall` (at `xyz` in `world`, when the frame had depth and a pose)."""
        async with self._pool.connection() as conn:
            if xyz is None:
                await conn.execute(
                    "UPDATE people SET last_seen = %s WHERE id = %s", (datetime.fromtimestamp(t_wall, UTC), person_id)
                )
            else:
                await conn.execute(
                    "UPDATE people SET last_seen = %s, world = %s, xyz = %s WHERE id = %s",
                    (datetime.fromtimestamp(t_wall, UTC), world, [float(v) for v in xyz], person_id),
                )

    _PERSON = (
        "SELECT p.id, p.session, p.device, p.name, p.relation, p.notes, extract(epoch from p.created),"
        " extract(epoch from p.last_seen), p.world, p.xyz, p.thumb_path,"
        " (SELECT count(*) FROM person_faces f WHERE f.person_id = p.id) FROM people p"
    )

    async def get_person(self, person_id: str) -> Person | None:
        async with self._pool.connection() as conn:
            row = await (await conn.execute(self._PERSON + " WHERE p.id = %s", (person_id,))).fetchone()
        return _person(row) if row else None

    async def people(self, session: str | None = None, limit: int = 200) -> list[Person]:
        """People, most recently seen first; of one phone session (root) when given."""
        sql, args = self._PERSON, list[Any]()
        if session is not None:
            sql += " WHERE p.session = %s"
            args.append(session)
        sql += " ORDER BY coalesce(p.last_seen, p.created) DESC LIMIT %s"
        args.append(limit)
        async with self._pool.connection() as conn:
            rows = await (await conn.execute(sql, args)).fetchall()
        return [_person(r) for r in rows]

    async def person_faces(self, session: str) -> list[tuple[str, np.ndarray]]:
        """(person id, face embedding) of everyone in a phone session: what a face in view is compared with."""
        async with self._pool.connection() as conn:
            rows = await (
                await conn.execute(
                    "SELECT f.person_id, f.embedding FROM person_faces f JOIN people p ON p.id = f.person_id"
                    " WHERE p.session = %s",
                    (session,),
                )
            ).fetchall()
        return [(str(r[0]), _vector(r[1])) for r in rows]

    async def delete_person(self, person_id: str) -> Person | None:
        """Forget a person: their row, face embeddings and thumbnail; None if there is no such person."""
        person = await self.get_person(person_id)
        if person is None:
            return None
        async with self._pool.connection() as conn:
            await conn.execute("DELETE FROM people WHERE id = %s", (person_id,))
        self._unlink(person.thumb_path)
        return person

    # --- the end of a phone session (docs/41) ------------------------------------------------

    # --- objects the user taught, and the phone owner's face (docs/42) -----------------------------------

    async def add_taught_object(
        self,
        root: str,
        session: str,
        device: str,
        world: str,
        label: str,
        name: str,
        xyz: Sequence[float] | None,
        box: Sequence[float],
        t_wall: float,
        look: np.ndarray,
        thumb_jpeg: bytes | None = None,
    ) -> CatalogueObject:
        """An object the user named: a catalogue object in `world` kept with phone session `root`, its first look,
        and a sighting (in `session`'s coordinates) when it has a position."""
        oid = str(uuid.uuid4())
        rel = None
        if thumb_jpeg:
            rel = f"objects/{oid}.jpg"
            (self.keyframe_dir / "objects").mkdir(parents=True, exist_ok=True)
            (self.keyframe_dir / rel).write_bytes(thumb_jpeg)
        seen = datetime.fromtimestamp(t_wall, UTC)
        async with self._pool.connection() as conn, conn.transaction():
            await conn.execute(
                "INSERT INTO objects (id, world, label, xyz, first_seen, last_seen, sightings, keyframe_id, box, score,"
                " thumb_path, name, taught_session) VALUES (%s,%s,%s,%s,%s,%s,1,NULL,%s,1.0,%s,%s,%s)",
                (
                    oid,
                    world,
                    label,
                    [float(v) for v in xyz] if xyz is not None else None,
                    seen,
                    seen,
                    [float(v) for v in box],
                    rel,
                    name,
                    root,
                ),
            )
            await conn.execute(
                "INSERT INTO object_looks (object_id, embedding, t_wall) VALUES (%s, %s, %s)",
                (oid, np.asarray(look, dtype=np.float32), seen),
            )
            if xyz is not None:
                await conn.execute(
                    "INSERT INTO object_sightings (session, device, label, xyz, score, box, t_wall, source)"
                    " VALUES (%s, %s, %s, %s, 1.0, %s, %s, 'taught')",
                    (session, device, label, [float(v) for v in xyz], [float(v) for v in box], seen),
                )
        obj = await self.get_object(oid)
        assert obj is not None
        return obj

    async def taught_objects(self, root: str) -> list[CatalogueObject]:
        """The objects phone session `root` taught, newest first."""
        async with self._pool.connection() as conn:
            rows = await (
                await conn.execute(
                    "SELECT id, world, label, xyz, extract(epoch from first_seen), extract(epoch from last_seen),"
                    " sightings, keyframe_id, box, score, thumb_path, name, taught_session FROM objects"
                    " WHERE taught_session = %s ORDER BY last_seen DESC",
                    (root,),
                )
            ).fetchall()
        return [_object(r) for r in rows]

    async def taught_looks(self, root: str) -> list[tuple[str, np.ndarray]]:
        """(object id, look) for every look of the objects phone session `root` taught."""
        async with self._pool.connection() as conn:
            rows = await (
                await conn.execute(
                    "SELECT l.object_id, l.embedding FROM object_looks l JOIN objects o ON o.id = l.object_id"
                    " WHERE o.taught_session = %s",
                    (root,),
                )
            ).fetchall()
        return [(str(r[0]), _vector(r[1])) for r in rows]

    async def add_look(self, object_id: str, look: np.ndarray, t_wall: float) -> bool:
        """Keep another look of a taught object, unless MAX_LOOKS are kept or it is like one of them."""
        vector = np.asarray(look, dtype=np.float32)
        async with self._pool.connection() as conn:
            row = await (
                await conn.execute(
                    "SELECT count(*), coalesce(max(1 - (embedding <=> %s)), 0) FROM object_looks WHERE object_id = %s",
                    (vector, object_id),
                )
            ).fetchone()
            if row is None or int(row[0]) >= MAX_LOOKS or float(row[1]) >= LOOK_SAME_VIEW:
                return False
            await conn.execute(
                "INSERT INTO object_looks (object_id, embedding, t_wall) VALUES (%s, %s, %s)",
                (object_id, vector, datetime.fromtimestamp(t_wall, UTC)),
            )
        return True

    async def saw_taught(
        self,
        object_id: str,
        session: str,
        device: str,
        world: str,
        xyz: Sequence[float] | None,
        box: Sequence[float],
        t_wall: float,
        score: float,
    ) -> None:
        """A taught object recognised again: last seen, place (when the frame had one) and a sighting."""
        seen = datetime.fromtimestamp(t_wall, UTC)
        point = [float(v) for v in xyz] if xyz is not None else None
        async with self._pool.connection() as conn, conn.transaction():
            row = await (
                await conn.execute(
                    "UPDATE objects SET last_seen = %s, sightings = sightings + 1,"
                    " world = CASE WHEN %s::real[] IS NULL THEN world ELSE %s END, xyz = coalesce(%s::real[], xyz)"
                    " WHERE id = %s RETURNING label",
                    (seen, point, world, point, object_id),
                )
            ).fetchone()
            if row is not None and point is not None:
                await conn.execute(
                    "INSERT INTO object_sightings (session, device, label, xyz, score, box, t_wall, source)"
                    " VALUES (%s, %s, %s, %s, %s, %s, %s, 'taught')",
                    (session, device, row[0], point, float(score), [float(v) for v in box], seen),
                )

    async def owner_faces(self, device: str) -> list[np.ndarray]:
        """The phone owner's kept faces (empty: not learnt yet)."""
        async with self._pool.connection() as conn:
            rows = await (
                await conn.execute("SELECT embedding FROM owner_faces WHERE device = %s", (device,))
            ).fetchall()
        return [_vector(r[0]) for r in rows]

    async def set_owner(self, device: str, faces: Sequence[np.ndarray], thumb_jpeg: bytes | None = None) -> None:
        """Learn (or learn again) the owner of `device` from these faces."""
        rel = None
        if thumb_jpeg:
            rel = f"people/owner-{hashlib.sha256(device.encode()).hexdigest()[:16]}.jpg"
            (self.keyframe_dir / "people").mkdir(parents=True, exist_ok=True)
            (self.keyframe_dir / rel).write_bytes(thumb_jpeg)
        async with self._pool.connection() as conn, conn.transaction():
            old = await (
                await conn.execute(
                    "DELETE FROM owners WHERE device = %s RETURNING thumb_path, name, name_asked", (device,)
                )
            ).fetchone()
            name, asked = (old[1], old[2]) if old is not None else (None, None)  # learning the face again keeps them
            await conn.execute(
                "INSERT INTO owners (device, thumb_path, name, name_asked) VALUES (%s, %s, %s, %s)",
                (device, rel, name, asked),
            )
            for face in faces:
                await conn.execute(
                    "INSERT INTO owner_faces (device, embedding) VALUES (%s, %s)",
                    (device, np.asarray(face, dtype=np.float32)),
                )
        if old is not None and old[0] and old[0] != rel:
            self._unlink(old[0])

    async def owners(self) -> list[dict[str, Any]]:
        """Every phone whose owner's face is learnt: device, when, thumbnail, how many faces."""
        async with self._pool.connection() as conn:
            rows = await (
                await conn.execute(
                    "SELECT o.device, extract(epoch from o.created), o.thumb_path, count(f.id), o.name FROM owners o"
                    " LEFT JOIN owner_faces f ON f.device = o.device GROUP BY o.device ORDER BY o.created DESC"
                )
            ).fetchall()
        return [
            {"device": r[0], "created": float(r[1]), "thumb_path": r[2], "faces": int(r[3]), "name": r[4]} for r in rows
        ]

    async def owner(self, device: str) -> dict[str, Any] | None:
        """The owner of `device`: {name, name_asked (epoch s or None)}, or None when the face is not learnt."""
        async with self._pool.connection() as conn:
            row = await (
                await conn.execute(
                    "SELECT name, extract(epoch from name_asked) FROM owners WHERE device = %s", (device,)
                )
            ).fetchone()
        if row is None:
            return None
        return {"name": row[0], "name_asked": None if row[1] is None else float(row[1])}

    async def set_owner_name(self, device: str, name: str | None) -> bool:
        """What to call the owner of `device` (docs/45); False when the owner's face is not learnt."""
        async with self._pool.connection() as conn:
            cur = await conn.execute("UPDATE owners SET name = %s WHERE device = %s", (name, device))
        return cur.rowcount > 0

    async def owner_name_asked(self, device: str) -> None:
        """Basir asked the owner's name now (so it does not ask again within a day)."""
        async with self._pool.connection() as conn:
            await conn.execute("UPDATE owners SET name_asked = now() WHERE device = %s", (device,))

    async def delete_owner(self, device: str) -> bool:
        """Forget the owner's face of `device` (Console); False if none was learnt."""
        async with self._pool.connection() as conn:
            row = await (
                await conn.execute("DELETE FROM owners WHERE device = %s RETURNING thumb_path", (device,))
            ).fetchone()
        if row is None:
            return False
        self._unlink(row[0])
        return True

    async def erase_session_memory(self, root: str) -> dict[str, int]:
        """A phone session ended: forget its people and its objects (and their sightings and thumbnails), and mark
        its keyframes scanned, so the catalogue does not find them again. Keyframes themselves stay."""
        family = _family("session")
        three = (root, root, root)
        async with self._pool.connection() as conn:
            sessions = {
                r[0]
                for r in await (
                    await conn.execute(f"SELECT DISTINCT session FROM keyframes WHERE {family}", three)
                ).fetchall()
            }
            rows = await (
                await conn.execute(f"SELECT session, world FROM memory_sessions WHERE {family}", three)
            ).fetchall()
            sessions |= {r[0] for r in rows}
            worlds = sessions | {r[1] for r in rows}
            if worlds:
                shared = await (
                    await conn.execute(
                        f"SELECT DISTINCT world FROM memory_sessions WHERE world = ANY(%s) AND NOT {family}",
                        (list(worlds), *three),
                    )
                ).fetchall()
                worlds -= {r[0] for r in shared}  # a world other sessions still use (a shared home) keeps its objects
            people = await (await conn.execute("SELECT thumb_path FROM people WHERE session = %s", (root,))).fetchall()
            gone = await (
                await conn.execute(
                    "DELETE FROM objects WHERE world = ANY(%s) OR taught_session = %s RETURNING thumb_path",
                    (list(worlds), root),
                )
            ).fetchall()
            sightings = await conn.execute(f"DELETE FROM object_sightings WHERE {family}", three)
            removed_people = await conn.execute("DELETE FROM people WHERE session = %s", (root,))
            await conn.execute(
                f"UPDATE keyframes SET catalogued_at = now() WHERE catalogued_at IS NULL AND {family}", three
            )
            await conn.execute(
                "INSERT INTO ended_sessions (session) VALUES (%s) ON CONFLICT (session) DO UPDATE SET ended = now()",
                (root,),
            )
        for (rel,) in [*people, *gone]:
            self._unlink(rel)
        return {
            "people": int(removed_people.rowcount or 0),
            "objects": len(gone),
            "sightings": int(sightings.rowcount or 0),
        }

    async def touch_live_sessions(self, sessions: Sequence[tuple[str, str, int]]) -> None:
        """(root, device, part) of every open session: its phone is connected now (docs/48)."""
        if not sessions:
            return
        async with self._pool.connection() as conn:
            for root, device, part in sessions:
                await conn.execute(
                    "INSERT INTO live_sessions (session, device, part) VALUES (%s, %s, %s) ON CONFLICT (session)"
                    " DO UPDATE SET device = EXCLUDED.device, part = EXCLUDED.part, last_seen = now()",
                    (root, device, part),
                )

    async def live_sessions(self) -> dict[str, tuple[str, int, float]]:
        """root -> (device, part, seconds since its phone was last connected)."""
        async with self._pool.connection() as conn:
            rows = await (
                await conn.execute(
                    "SELECT session, device, part, EXTRACT(EPOCH FROM now() - last_seen) FROM live_sessions"
                )
            ).fetchall()
        return {r[0]: (r[1], int(r[2]), float(r[3])) for r in rows}

    async def drop_live_session(self, root: str) -> None:
        async with self._pool.connection() as conn:
            await conn.execute("DELETE FROM live_sessions WHERE session = %s", (root,))

    async def open_phone_sessions(self) -> list[str]:
        """Roots of phone sessions that have keyframes or people and have not ended (for the start-up sweep)."""
        async with self._pool.connection() as conn:
            rows = await (
                await conn.execute(
                    "SELECT DISTINCT session FROM keyframes WHERE session LIKE 'phone\\_%%'"
                    " UNION SELECT DISTINCT session FROM people"
                    " UNION SELECT DISTINCT taught_session FROM objects WHERE taught_session IS NOT NULL"
                )
            ).fetchall()
            ended = {r[0] for r in await (await conn.execute("SELECT session FROM ended_sessions")).fetchall()}
        return sorted({session_root(r[0]) for r in rows} - ended)

    async def add_sighting(
        self,
        session: str,
        device: str,
        label: str,
        xyz: Sequence[float],
        score: float,
        t_wall: float,
        keyframe_id: str | None = None,
        box: Sequence[float] | None = None,
        source: str = "explore",
    ) -> None:
        """Remember that `label` was at `xyz` (in `session`'s own coordinates) at `t_wall`."""
        async with self._pool.connection() as conn:
            await conn.execute(
                "INSERT INTO object_sightings (session, device, label, xyz, score, keyframe_id, box, t_wall, source)"
                " VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)",
                (
                    session,
                    device,
                    label,
                    [float(v) for v in xyz],
                    float(score),
                    keyframe_id,
                    [float(v) for v in box] if box is not None else None,
                    datetime.fromtimestamp(t_wall, UTC),
                    source,
                ),
            )

    async def remembered(
        self, labels: Sequence[str], root: str | None = None, since: float | None = None, limit: int = 50
    ) -> list[Remembered]:
        """Fresh (not stale) sightings of any of `labels`, newest first, within phone session `root` (and its
        segments) when given; positions moved by the session's t_world_session into its world."""
        sql = (
            "SELECT s.id, s.label, coalesce(m.world, s.session), s.xyz, s.score, extract(epoch from s.t_wall),"
            " s.device, s.session, s.keyframe_id::text, s.box, s.source, m.t_world_session, k.pose"
            " FROM object_sightings s LEFT JOIN memory_sessions m ON m.session = s.session"
            " LEFT JOIN keyframes k ON k.id = s.keyframe_id"
            " WHERE s.label = ANY(%s) AND NOT s.stale"
        )
        args: list[Any] = [list(labels)]
        if root is not None:
            sql += " AND (s.session = %s OR s.session LIKE %s)"
            args += [root, f"{root}.%"]
        if since is not None:
            sql += " AND s.t_wall >= %s"
            args.append(datetime.fromtimestamp(since, UTC))
        sql += " ORDER BY s.t_wall DESC LIMIT %s"
        args.append(limit)
        async with self._pool.connection() as conn:
            rows = await (await conn.execute(sql, args)).fetchall()
        out = []
        for r in rows:
            xyz = np.asarray(r[3], dtype=np.float64)
            t = np.asarray(r[11], dtype=np.float64).reshape(4, 4) if r[11] is not None else np.eye(4)
            xyz = t[:3, :3] @ xyz + t[:3, 3]
            camera = None
            if len(r) > 12 and r[12] is not None and len(r[12]) == 16:
                c = t @ np.asarray(r[12], dtype=np.float64).reshape(4, 4)[:, 3]
                camera = (float(c[0]), float(c[1]), float(c[2]))
            out.append(
                Remembered(
                    int(r[0]),
                    r[1],
                    r[2],
                    (float(xyz[0]), float(xyz[1]), float(xyz[2])),
                    float(r[4]),
                    float(r[5]),
                    r[6],
                    r[7],
                    r[8],
                    tuple(float(v) for v in (r[9] or [])),
                    r[10],
                    camera,
                )
            )
        return out

    async def mark_stale(self, ids: Sequence[int]) -> None:
        """Guidance went to these places and the object was not there."""
        if not ids:
            return
        async with self._pool.connection() as conn:
            await conn.execute("UPDATE object_sightings SET stale = true WHERE id = ANY(%s)", (list(ids),))

    async def session_transform(self, session: str) -> np.ndarray | None:
        """T_world_session of a relocalised session (docs/32), None = identity / not relocalised."""
        async with self._pool.connection() as conn:
            row = await (
                await conn.execute("SELECT t_world_session FROM memory_sessions WHERE session = %s", (session,))
            ).fetchone()
        if row is None or row[0] is None:
            return None
        return np.asarray(row[0], dtype=np.float64).reshape(4, 4)

    async def join_world(
        self, session: str, device: str, world: str, up: Sequence[float], T_world_session: np.ndarray
    ) -> None:
        """Relocalisation: the session's poses are now in `world` through `T_world_session` (row made if new)."""
        transform = [float(v) for v in np.asarray(T_world_session).flatten()]
        async with self._pool.connection() as conn:
            await conn.execute(
                "INSERT INTO memory_sessions (session, device, world, world_up, t_world_session)"
                " VALUES (%s, %s, %s, %s, %s) ON CONFLICT (session) DO UPDATE SET world = EXCLUDED.world,"
                " world_up = EXCLUDED.world_up, t_world_session = EXCLUDED.t_world_session",
                (session, device, world, list(up), transform),
            )
        self._sessions_known[session] = tuple(float(v) for v in up)

    async def world_up(self, world: str) -> tuple[float, float, float] | None:
        """The up axis of a world (from its first session), or None when no session is in it yet."""
        async with self._pool.connection() as conn:
            row = await (
                await conn.execute(
                    "SELECT world_up FROM memory_sessions WHERE world = %s ORDER BY created LIMIT 1", (world,)
                )
            ).fetchone()
        if row is None:
            return None
        up = [float(v) for v in row[0]]
        return (up[0], up[1], up[2])

    async def nearest_views(self, image_embedding: np.ndarray, world: str, k: int) -> list[Keyframe]:
        """The `k` keyframes of `world` that look most like an image and have depth and a pose (relocalisation)."""
        vector = np.asarray(image_embedding, dtype=np.float32)
        async with self._pool.connection() as conn:
            rows = await (
                await conn.execute(
                    "SELECT k.id, k.device, k.session, extract(epoch from k.t_wall), k.jpeg_path, k.width, k.height,"
                    " k.pose, k.depth_path, 1 - (k.embedding <=> %s), k.intrinsics FROM keyframes k"
                    " JOIN memory_sessions s ON s.session = k.session WHERE s.world = %s"
                    " AND k.depth_path IS NOT NULL AND k.pose IS NOT NULL ORDER BY k.embedding <=> %s LIMIT %s",
                    (vector, world, vector, k),
                )
            ).fetchall()
        return [_keyframe(r[:9], similarity=float(r[9]), intrinsics=r[10]) for r in rows]


def _object(r: Any) -> CatalogueObject:
    return CatalogueObject(
        id=str(r[0]),
        world=r[1],
        label=r[2],
        xyz=tuple(float(v) for v in r[3]) if r[3] else None,
        first_seen=float(r[4]),
        last_seen=float(r[5]),
        sightings=int(r[6]),
        keyframe_id=str(r[7]) if r[7] else None,
        box=tuple(float(v) for v in r[8]),
        score=float(r[9]),
        thumb_path=r[10],
        name=r[11] if len(r) > 11 else None,
        taught_session=r[12] if len(r) > 12 else None,
    )


def _vector(value: Any) -> np.ndarray:
    """A pgvector column as float32 (psycopg's adapter returns `pgvector.Vector`, or an array)."""
    to_numpy = getattr(value, "to_numpy", None)
    return np.asarray(to_numpy() if to_numpy is not None else value, dtype=np.float32)


def _person(r: Any) -> Person:
    return Person(
        id=str(r[0]),
        session=r[1],
        device=r[2],
        name=r[3],
        relation=r[4],
        notes=r[5],
        created=float(r[6]),
        last_seen=float(r[7]) if r[7] is not None else None,
        world=r[8],
        xyz=tuple(float(v) for v in r[9]) if r[9] else None,
        thumb_path=r[10],
        faces=int(r[11]),
    )


def _keyframe(r: Any, similarity: float = 0.0, intrinsics: Any = None) -> Keyframe:
    """A Keyframe from (id, device, session, epoch, jpeg_path, width, height, pose, depth_path)."""
    pose = [float(v) for v in r[7]] if r[7] else None
    return Keyframe(str(r[0]), r[1], r[2], float(r[3]), r[4], r[5], r[6], pose, r[8], similarity, intrinsics or None)


async def _configure(conn: Any) -> None:
    from pgvector.psycopg import register_vector_async

    await register_vector_async(conn)


async def _ensure_database(dsn: str) -> None:
    """Create the database named in `dsn` (on an older volume, init-databases.sh never made it)."""
    import psycopg
    from psycopg import sql
    from psycopg.conninfo import conninfo_to_dict, make_conninfo

    info = conninfo_to_dict(dsn)
    name = str(info.get("dbname") or "basir")
    admin = make_conninfo(dsn, dbname="postgres")
    async with await psycopg.AsyncConnection.connect(admin, autocommit=True) as conn:
        exists = await (await conn.execute("SELECT 1 FROM pg_database WHERE datname = %s", (name,))).fetchone()
        if not exists:
            await conn.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
            logger.info("Created database %s", name)
