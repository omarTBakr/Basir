"""People in a phone session (docs/41) and the phone owner (docs/42, docs/45), part of `MemoryStore`."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime
import hashlib
from typing import Any
import uuid

import numpy as np

from basir.memory.store_types import (
    FACE_SAME_VIEW,
    MAX_FACES,
    Person,
    StoreBase,
    _person,
    _vector,
)


class PeopleStore(StoreBase):
    """People, their faces, and the owner of each phone."""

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
