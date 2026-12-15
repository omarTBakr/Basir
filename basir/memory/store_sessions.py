"""Phone sessions, part of `MemoryStore`: their end (docs/41), kept through a restart (docs/48), sightings and
worlds (docs/32, docs/33)."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any

import numpy as np

from basir.memory.store_types import (
    Keyframe,
    Remembered,
    StoreBase,
    _family,
    _keyframe,
    session_root,
)

SCAN_PREFIX = "scan_"  # the memory sessions of a room scan (docs/57): scan_<device>_<time>


class SessionStore(StoreBase):
    """Session ends, live sessions, sightings and worlds."""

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
        self,
        labels: Sequence[str],
        root: str | None = None,
        since: float | None = None,
        limit: int = 50,
        source: str | None = None,
    ) -> list[Remembered]:
        """Fresh (not stale) sightings of any of `labels`, newest first, within phone session `root` (and its
        segments) when given, of one `source` when given; positions moved by the session's t_world_session into its
        world."""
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
        if source is not None:
            sql += " AND s.source = %s"
            args.append(source)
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

    # --- the home scan (docs/57) ---------------------------------------------------------------------------------

    async def world_sessions(self, world: str, prefix: str) -> list[str]:
        """Sessions in `world` whose name starts with `prefix` (the home scans: `scan_`)."""
        async with self._pool.connection() as conn:
            rows = await (
                await conn.execute(
                    "SELECT session FROM memory_sessions WHERE world = %s AND starts_with(session, %s)"
                    " ORDER BY created",
                    (world, prefix),
                )
            ).fetchall()
        return [r[0] for r in rows]

    async def detach_world(self, world: str, keep_prefix: str) -> list[str]:
        """Every session in `world` not named `keep_prefix`… goes back to its own coordinates: a new home scan has
        a new origin, so a transform measured against the old one is wrong now. Returns the sessions detached."""
        async with self._pool.connection() as conn:
            rows = await (
                await conn.execute(
                    "UPDATE memory_sessions SET world = session, t_world_session = NULL"
                    " WHERE world = %s AND NOT starts_with(session, %s) RETURNING session",
                    (world, keep_prefix),
                )
            ).fetchall()
        return [r[0] for r in rows]

    async def session_sightings(self, session: str) -> list[tuple[int, str, tuple[float, float, float]]]:
        """(id, label, xyz) of every sighting a session stored."""
        async with self._pool.connection() as conn:
            rows = await (
                await conn.execute("SELECT id, label, xyz FROM object_sightings WHERE session = %s", (session,))
            ).fetchall()
        return [(int(r[0]), r[1], (float(r[2][0]), float(r[2][1]), float(r[2][2]))) for r in rows]

    async def delete_sightings(self, ids: Sequence[int]) -> int:
        if not ids:
            return 0
        async with self._pool.connection() as conn:
            done = await conn.execute("DELETE FROM object_sightings WHERE id = ANY(%s)", (list(ids),))
        return int(done.rowcount or 0)

    async def delete_objects(self, ids: Sequence[str]) -> int:
        """Remove catalogue objects by id, with their thumbnails (not their sightings)."""
        if not ids:
            return 0
        async with self._pool.connection() as conn:
            gone = await (
                await conn.execute("DELETE FROM objects WHERE id = ANY(%s::uuid[]) RETURNING thumb_path", (list(ids),))
            ).fetchall()
        for (rel,) in gone:
            self._unlink(rel)
        return len(gone)

    async def clear_world_objects(self, world: str) -> int:
        """Forget the catalogue objects of a world (not the ones a person taught); their thumbnails too."""
        async with self._pool.connection() as conn:
            gone = await (
                await conn.execute(
                    "DELETE FROM objects WHERE world = %s AND taught_session IS NULL RETURNING thumb_path", (world,)
                )
            ).fetchall()
        for (rel,) in gone:
            self._unlink(rel)
        return len(gone)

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
