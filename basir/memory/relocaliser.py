"""Join colour-only phone sessions to the home world, so old object positions stay valid (docs/32).

The first colour-only session claims the home world (`HOME_WORLD`): its own origin becomes home's. Every later
session offers a frame every `every_s`; it is embedded (SigLIP 2), the home world's most similar keyframes with depth
and pose are fetched, and `basir.spatial.relocalise` matches it against them. When two keyframes agree on the
session-to-home transform the session joins: the store records the transform for the keyframes it already stored,
and the estimator publishes later poses in home coordinates.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
import logging
import time
from typing import Any

import numpy as np
from prometheus_client import Counter

from basir.core.types import CameraIntrinsics
from basir.memory.models import decode_rgb
from basir.spatial.relocalise import SessionAligner, StoredView, locate_in_view

logger = logging.getLogger("basir.memory.relocaliser")

RELOCALISED = Counter("basir_relocalised_total", "Colour-only sessions joined to the home world", ["how"])


@dataclass(frozen=True)
class Joined:
    """A session's place in the home world."""

    world: str
    T_world_session: np.ndarray
    up: tuple[float, float, float]


@dataclass
class _Session:
    aligner: SessionAligner = field(default_factory=SessionAligner)
    last_try: float = -1e9
    joined: Joined | None = None
    busy: bool = False


class Relocaliser:
    def __init__(
        self, store: Any, perception: Any, home: str, every_s: float = 2.0, top_k: int = 5, claim: bool = True
    ) -> None:
        self.store, self.perception = store, perception
        self.home, self.every_s, self.top_k = home, every_s, top_k
        # docs/57: False = only a room scan makes the home world; a session never claims it (no scan: no joining)
        self.claim = claim
        self.sessions: dict[str, _Session] = {}

    def joined(self, session: str) -> Joined | None:
        s = self.sessions.get(session)
        return s.joined if s is not None else None

    async def offer(
        self,
        device: str,
        session: str,
        jpeg: bytes,
        intrinsics: CameraIntrinsics,
        T_session_cam: np.ndarray,
        up: tuple[float, float, float],
        now: float | None = None,
    ) -> Joined | None:
        """One estimated frame of `session`; returns its place in home once known (at most one try per every_s)."""
        s = self.sessions.setdefault(session, _Session())
        now = time.monotonic() if now is None else now
        if s.joined is not None or s.busy or now - s.last_try < self.every_s:
            return s.joined
        s.last_try, s.busy = now, True
        try:
            s.joined = await self._try(device, session, s, jpeg, intrinsics, T_session_cam, up)
        finally:
            s.busy = False
        return s.joined

    async def _try(
        self,
        device: str,
        session: str,
        s: _Session,
        jpeg: bytes,
        intrinsics: CameraIntrinsics,
        T_session_cam: np.ndarray,
        up: tuple[float, float, float],
    ) -> Joined | None:
        home_up = await self.store.world_up(self.home)
        if home_up is None and not self.claim:
            return None  # no room scanned yet (docs/57)
        if home_up is None:  # nobody is in the home world yet: this session's origin becomes home's
            await self.store.join_world(session, device, self.home, up, np.eye(4))
            RELOCALISED.labels("claimed").inc()
            logger.info("Session %s claimed the home world %r", session, self.home)
            return Joined(self.home, np.eye(4), up)
        embedding = np.asarray(await self.perception.embed_images([jpeg]), dtype=np.float32)[0]
        views = await self.store.nearest_views(embedding, self.home, self.top_k)
        if not views:
            return None
        rgb = await asyncio.to_thread(decode_rgb, jpeg)
        for kf in views:
            view = await self._view(kf)
            if view is None:
                continue
            fix = await asyncio.to_thread(locate_in_view, rgb, intrinsics, view)
            if fix is None:
                continue
            transform = s.aligner.add(fix, T_session_cam)
            if transform is not None:
                await self.store.join_world(session, device, self.home, home_up, transform)
                RELOCALISED.labels("matched").inc()
                logger.info("Session %s joined %r (%d inliers)", session, self.home, fix.inliers)
                return Joined(self.home, transform, home_up)
        return None

    async def _view(self, kf: Any) -> StoredView | None:
        depth = await self.store.depth(kf)
        k, pose = kf.intrinsics, kf.pose_matrix
        if depth is None or not k or pose is None:
            return None
        transform = await self.store.session_transform(kf.session)
        if transform is not None:
            pose = transform @ pose
        rgb = await asyncio.to_thread(decode_rgb, self.store.path(kf).read_bytes())
        intr = CameraIntrinsics(k["fx"], k["fy"], k["cx"], k["cy"], int(k["width"]), int(k["height"]))
        return StoredView(rgb, depth, intr, pose, kf.id)
