"""What guidance learns about where an object is, kept as sightings (docs/33, "Remembered while exploring").

Guidance confirmed the object with the camera ("found"): a sighting at that 3D point, the most trusted kind.
Guidance reached the remembered place and the object was not there ("moved"): the sightings there are marked stale,
so the next question searches again instead of sending the phone back to an empty spot.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

import numpy as np

from basir.memory.locator import matching_labels
from basir.memory.store import session_root

logger = logging.getLogger("basir.memory.sightings")

STALE_RADIUS_M = 0.75  # sightings this close to an empty expected place are stale


class GuidanceOutcomes:
    """`GuidanceManager.on_outcome`: schedules the database work, never blocks guidance."""

    def __init__(self, store: Any, poses: Any, nouns: list[str]) -> None:
        self.store, self.poses, self.nouns = store, poses, nouns
        self._tasks: set[asyncio.Task[None]] = set()

    def __call__(self, device: str, phrase: str, kind: str, xyz: list[float], world: str) -> None:
        pose = self.poses.current_pose(device)
        if pose is None:
            return
        work = (
            self.found(device, phrase, xyz, pose.session)
            if kind == "found"
            else self.moved(phrase, xyz, world, pose.session)
        )
        task = asyncio.get_running_loop().create_task(work)
        self._tasks.add(task)
        task.add_done_callback(self._done)

    def _done(self, task: asyncio.Task[None]) -> None:
        self._tasks.discard(task)
        if not task.cancelled() and task.exception() is not None:
            logger.warning("Keeping a guidance outcome failed: %r", task.exception())

    def _label(self, phrase: str) -> str:
        labels = matching_labels(phrase, self.nouns)
        return max(labels, key=len) if labels else phrase.strip().lower()

    async def found(self, device: str, phrase: str, xyz: list[float], session: str) -> None:
        point = np.asarray(xyz, dtype=np.float64)
        transform = await self.store.session_transform(session)
        if transform is not None:  # stored in the session's own coordinates
            inv = np.linalg.inv(transform)
            point = inv[:3, :3] @ point + inv[:3, 3]
        await self.store.add_sighting(
            session, device, self._label(phrase), point.tolist(), 1.0, time.time(), source="guidance"
        )

    async def moved(self, phrase: str, xyz: list[float], world: str, session: str) -> None:
        labels = matching_labels(phrase, self.nouns) or [phrase.strip().lower()]
        seen = await self.store.remembered(labels, session_root(session))
        stale = [
            r.id for r in seen if r.world == world and float(np.linalg.norm(np.subtract(r.xyz, xyz))) <= STALE_RADIUS_M
        ]
        await self.store.mark_stale(stale)
        if stale:
            logger.info("%d sighting(s) of %r marked stale: not there any more", len(stale), phrase)
