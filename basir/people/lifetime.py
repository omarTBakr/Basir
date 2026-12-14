"""How long a phone session lives (docs/41): from the phone's first connection until it has been gone for
`SESSION_END_GRACE_S`, or until the user presses End session. When it ends, its people and objects are erased
(`MemoryStore.erase_session_memory`); its keyframes stay.

A phone session is one *root* (`phone_<device>_<start>`, `basir.ingest.recorder.new_session_id`). A reconnect within
the grace period continues it as a part `<root>.c<n>`: a new coordinate origin (so a new world, like an AR restart),
but the same session for questions, people and objects (`basir.memory.store.session_root` strips `.c<n>`).

At Console start (`sweep`), a phone session that has not ended is kept if its phone was connected within
`restart_grace_s` (docs/48): the server restarted under it, and the phone, which keeps retrying, continues it as
the next part. It ends like any other session if the phone is not back within `grace_s`. Older open sessions are
ended. While phones are connected, `heartbeat` records that they are (`live_sessions`), so a crash keeps them too.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from contextlib import suppress
import logging
import time
from typing import Any

from basir.ingest.recorder import new_session_id

logger = logging.getLogger("basir.people.lifetime")

OnEnd = Callable[[str, str], Awaitable[None] | None]  # (device, root), after the session's memory is erased


class SessionLifetime:
    """Phone session roots by device, and the timers that end them."""

    def __init__(self, store: Any, grace_s: float, on_end: OnEnd | None = None, restart_grace_s: float = 600.0) -> None:
        self.store = store  # MemoryStore, or None (nothing is stored: the roots still change)
        self.grace_s = grace_s
        self.restart_grace_s = restart_grace_s
        self.on_end = on_end
        self.roots: dict[str, str] = {}  # device -> its current (or pending-end) root
        self.parts: dict[str, int] = {}  # device -> connections so far in that root, minus one
        self.connected: set[str] = set()
        self._ending: dict[str, asyncio.Task[None]] = {}

    def begin(self, device: str, connected_at: float | None = None) -> str:
        """A connection starts: the memory session its frames go to (the root, or `<root>.c<n>` within the grace)."""
        self.connected.add(device)
        pending = self._ending.pop(device, None)
        if pending is not None and device in self.roots:
            pending.cancel()
            self.parts[device] = self.parts.get(device, 0) + 1
            logger.info("Phone %s is back: session %s continues", device, self.roots[device])
            return f"{self.roots[device]}.c{self.parts[device]}"
        root = new_session_id(device, connected_at or time.time())
        self.roots[device], self.parts[device] = root, 0
        return root

    def base(self, device: str) -> str | None:
        """The root the device's frames belong to now (changes when End session starts a new one)."""
        return self.roots.get(device)

    def disconnected(self, device: str) -> None:
        """The connection closed: end the session if the phone is not back within the grace period."""
        self.connected.discard(device)
        if device not in self.roots or device in self._ending:
            return
        task = asyncio.get_running_loop().create_task(self._end_later(device))
        self._ending[device] = task

    async def _end_later(self, device: str) -> None:
        await asyncio.sleep(self.grace_s)
        if self._ending.get(device) is asyncio.current_task():
            del self._ending[device]
            await self._end(device)

    async def end_now(self, device: str) -> str | None:
        """End Session on the phone: erase now; a still-connected phone continues in a new session (its root)."""
        if (pending := self._ending.pop(device, None)) is not None:
            pending.cancel()
        ended = self.roots.get(device)
        await self._end(device)
        if device not in self.connected:
            return None
        root = new_session_id(device, time.time())
        if ended is not None and (root == ended or ended.startswith(f"{root}-")):
            n = 2  # the session that just ended began this same second: number the new one
            while f"{root}-{n}" == ended:
                n += 1
            root = f"{root}-{n}"
        self.roots[device], self.parts[device] = root, 0
        return root

    async def _end(self, device: str) -> None:
        root = self.roots.pop(device, None)
        self.parts.pop(device, None)
        if root is None:
            return
        await self.erase(device, root)

    async def erase(self, device: str, root: str) -> None:
        counts: dict[str, int] = {}
        if self.store is not None:
            try:
                counts = await self.store.erase_session_memory(root)
                if hasattr(self.store, "drop_live_session"):
                    await self.store.drop_live_session(root)
            except Exception as e:  # erasing must be tried again at the next start (sweep), not crash anything
                logger.warning("Erasing session %s failed: %s", root, e)
        logger.info("Session %s ended: erased %s", root, counts or "nothing")
        if self.on_end is not None:
            result = self.on_end(device, root)
            if asyncio.iscoroutine(result):
                await result

    async def sweep(self) -> list[str]:
        """End every phone session left open by an earlier run (none is live at start); returns their roots."""
        if self.store is None:
            return []
        try:
            roots = await self.store.open_phone_sessions()
        except Exception as e:
            logger.warning("Listing open sessions failed: %s", e)
            return []
        recent: dict[str, tuple[str, int, float]] = {}
        if hasattr(self.store, "live_sessions"):
            try:
                recent = await self.store.live_sessions()
            except Exception as e:
                logger.warning("Reading live sessions failed: %s", e)
        live = set(self.roots.values())
        ended = []
        for root in roots:
            if root in live:
                continue
            seen = recent.get(root)
            device = seen[0] if seen else device_of(root)
            if seen is not None and seen[2] <= self.restart_grace_s and device and device not in self.roots:
                self.restore(device, root, seen[1])
                logger.info("Session %s kept through the restart (its phone was here %.0f s ago)", root, seen[2])
                continue
            ended.append(root)
            await self.erase(device, root)
        if ended:
            logger.info("Ended %d phone sessions left open by the last run", len(ended))
        return ended

    def restore(self, device: str, root: str, part: int) -> None:
        """A session the last run left open, kept: it continues if its phone is back within the grace period."""
        self.roots[device], self.parts[device] = root, part
        self._ending[device] = asyncio.get_running_loop().create_task(self._end_later(device))

    def open_sessions(self) -> list[tuple[str, str, int]]:
        """(root, device, part) of the sessions whose phone is connected now."""
        return [(self.roots[d], d, self.parts.get(d, 0)) for d in self.connected if d in self.roots]

    async def touch(self) -> None:
        if self.store is None or not hasattr(self.store, "touch_live_sessions"):
            return
        try:
            await self.store.touch_live_sessions(self.open_sessions())
        except Exception as e:
            logger.debug("Recording live sessions failed: %s", e)

    async def heartbeat(self, every_s: float = 30.0) -> None:
        """Record every `every_s` which sessions have their phone connected (docs/48), until cancelled."""
        while True:
            await self.touch()
            await asyncio.sleep(every_s)

    async def close(self) -> None:
        await self.touch()  # a restart keeps the sessions of the phones connected now
        for task in list(self._ending.values()):
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task
        self._ending.clear()


def device_of(root: str) -> str:
    """`phone_<device>_<YYYYmmdd-HHMMSS>` -> device ('' for another kind of session)."""
    if not root.startswith("phone_") or root.rfind("_") <= len("phone_"):
        return ""
    return root[len("phone_") : root.rfind("_")]
