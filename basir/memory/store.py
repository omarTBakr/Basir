"""The keyframe memory in Postgres (pgvector): keyframe rows with their SigLIP 2 embedding, and a
cache of Grounding DINO results per (keyframe, phrase).

The JPEG (and the AR depth PNG) of each keyframe live on disk under `keyframe_dir`, at
`<session>/<t_wall>.jpg`; the row keeps the path relative to that folder, so the folder can move.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
import json
import logging
from pathlib import Path
from typing import Any
import uuid

import numpy as np

from basir.pipelines.airflow_client import STACK_ENV
from utilities.config import Settings, parse_env_file

logger = logging.getLogger("basir.memory.store")

SCHEMA = Path(__file__).with_name("schema.sql")
EMBEDDING_DIM = 768


def memory_dsn(settings: Settings, stack_env: Path = STACK_ENV) -> str:
    """`memory_db_url`, or the stack's Postgres (env/stack.env credentials) with database `basir`."""
    if settings.memory_db_url:
        return settings.memory_db_url
    env = parse_env_file(stack_env)
    user, password = env.get("POSTGRES_USER", "basir"), env.get("POSTGRES_PASSWORD", "")
    port = env.get("POSTGRES_PORT", "15433")
    return f"postgresql://{user}:{password}@127.0.0.1:{port}/basir"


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


class MemoryStore:
    """Async access to the `basir` database. `open()` before use, `close()` at shutdown."""

    def __init__(self, dsn: str, keyframe_dir: Path) -> None:
        self.dsn = dsn
        self.keyframe_dir = Path(keyframe_dir)
        self._pool: Any = None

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
            kid, frame.device, frame.session, frame.t_wall, rel, frame.width, frame.height, frame.pose, depth_rel
        )

    async def cache_boxes(self, keyframe_id: str, phrase: str, model: str, boxes: list[dict[str, Any]]) -> None:
        async with self._pool.connection() as conn:
            await conn.execute(
                "INSERT INTO detections (keyframe_id, phrase, model, boxes) VALUES (%s,%s,%s,%s)"
                " ON CONFLICT (keyframe_id, phrase, model) DO UPDATE SET boxes = EXCLUDED.boxes",
                (keyframe_id, phrase, model, json.dumps(boxes)),
            )

    async def delete_session(self, session: str) -> int:
        """Remove a session's rows (detections cascade) and files; returns the keyframes removed."""
        async with self._pool.connection() as conn:
            cur = await conn.execute("DELETE FROM keyframes WHERE session = %s", (session,))
            removed = cur.rowcount
        folder = self.keyframe_dir / session
        if folder.is_dir() and folder.resolve().parent == self.keyframe_dir.resolve():
            for path in folder.iterdir():
                path.unlink(missing_ok=True)
            folder.rmdir()
        return int(removed)

    # --- reading --------------------------------------------------------------------------

    async def nearest(self, text_embedding: np.ndarray, k: int, since: float | None = None) -> list[Keyframe]:
        """The `k` keyframes most similar to the text embedding (cosine), optionally since a wall time."""
        query = (
            "SELECT id, device, session, extract(epoch from t_wall), jpeg_path, width, height, pose, depth_path,"
            " 1 - (embedding <=> %s) AS similarity FROM keyframes"
        )
        vector = np.asarray(text_embedding, dtype=np.float32)
        params: list[Any] = [vector]
        if since is not None:
            query += " WHERE t_wall >= %s"
            params.append(datetime.fromtimestamp(since, UTC))
        query += " ORDER BY embedding <=> %s LIMIT %s"
        params += [vector, k]
        async with self._pool.connection() as conn:
            rows = await (await conn.execute(query, params)).fetchall()
        return [
            Keyframe(
                str(r[0]), r[1], r[2], float(r[3]), r[4], r[5], r[6], list(r[7]) if r[7] else None, r[8], float(r[9])
            )
            for r in rows
        ]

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
                    "SELECT id, device, session, extract(epoch from t_wall), jpeg_path, width, height, pose, depth_path"
                    " FROM keyframes WHERE id = %s",
                    (keyframe_id,),
                )
            ).fetchone()
        if row is None:
            return None
        return Keyframe(
            str(row[0]), row[1], row[2], float(row[3]), row[4], row[5], row[6], list(row[7]) if row[7] else None, row[8]
        )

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
