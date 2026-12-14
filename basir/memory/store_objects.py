"""The object catalogue (docs/33) and objects the user taught (docs/42), part of `MemoryStore`."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any
import uuid

import numpy as np

from basir.memory.store_sessions import SessionStore
from basir.memory.store_types import (
    LOOK_SAME_VIEW,
    MAX_LOOKS,
    CatalogueObject,
    Keyframe,
    _keyframe,
    _object,
    _vector,
)


class ObjectStore(SessionStore):  # deleting an object marks its sightings stale
    """Catalogue objects, their looks, and taught objects."""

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
