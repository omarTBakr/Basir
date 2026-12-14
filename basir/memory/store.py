"""The keyframe memory in Postgres (pgvector): keyframe rows with their SigLIP 2 embedding, and a
cache of Grounding DINO results per (keyframe, phrase).

The JPEG (and the AR depth PNG) of each keyframe live on disk under `keyframe_dir`, at
`<session>/<t_wall>.jpg`; the row keeps the path relative to that folder, so the folder can move.
"""

from __future__ import annotations

from datetime import UTC, datetime
import json
import logging
from pathlib import Path
from typing import Any
import uuid

import numpy as np

from basir.core.geometry import WEBXR_UP
from basir.memory.store_objects import ObjectStore
from basir.memory.store_people import PeopleStore
from basir.memory.store_sessions import SessionStore
from basir.memory.store_types import (  # the records, re-exported: basir.memory.store.Keyframe …
    FACE_SAME_VIEW,
    LOOK_SAME_VIEW,
    MAX_FACES,
    MAX_LOOKS,
    SCHEMA,
    UP_UPDATE_DEG,
    CatalogueObject,
    Keyframe,
    NewKeyframe,
    Person,
    Remembered,
    SessionFrame,
    StoreBase,
    _angle_deg,
    _configure,
    _ensure_database,
    _keyframe,
    memory_dsn,
    session_root,
)

logger = logging.getLogger("basir.memory.store")


class MemoryStore(ObjectStore, PeopleStore, SessionStore, StoreBase):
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


__all__ = [
    "FACE_SAME_VIEW",
    "LOOK_SAME_VIEW",
    "MAX_FACES",
    "MAX_LOOKS",
    "SCHEMA",
    "UP_UPDATE_DEG",
    "CatalogueObject",
    "Keyframe",
    "MemoryStore",
    "NewKeyframe",
    "Person",
    "Remembered",
    "SessionFrame",
    "StoreBase",
    "memory_dsn",
    "session_root",
]
