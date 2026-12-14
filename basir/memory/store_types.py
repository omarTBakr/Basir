"""What the keyframe memory stores (basir/memory/store.py): its records, the SQL helpers and `StoreBase`,
the state every part of `MemoryStore` shares."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import logging
from pathlib import Path
import re
from typing import Any

import numpy as np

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


class StoreBase:
    """What every part of `MemoryStore` uses: the pool, the keyframe folder, and safe file removal."""

    _pool: Any
    keyframe_dir: Path
    _sessions_known: dict[str, tuple[float, ...]]

    def _unlink(self, rel: str | None) -> None:
        """Remove a file under keyframe_dir (never outside it)."""
        if not rel:
            return
        path = (self.keyframe_dir / rel).resolve()
        if self.keyframe_dir.resolve() in path.parents:
            path.unlink(missing_ok=True)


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
