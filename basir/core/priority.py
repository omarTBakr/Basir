"""Who is asking the GPU worker: questions first, then guidance, then live frames, then keyframes (Phase 6, docs/31).

Callers mark their work with `WORKER_CALLER` (a context variable: `asyncio.to_thread` carries it into the thread that
talks to the worker). `ProcessBackend` labels its wait/run metrics with it and serves waiting requests in this order.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
import itertools
import threading
import time

# Live batches are short (~3 ms) and dropped when they wait (the phone then lowers its frame rate); keyframes have
# their own queue and lose nothing by waiting, so they come last.
QUESTION, GUIDANCE, LIVE, KEYFRAME = 0, 1, 2, 3
NAMES = {QUESTION: "question", GUIDANCE: "guidance", KEYFRAME: "keyframe", LIVE: "live"}

WORKER_CALLER: ContextVar[int] = ContextVar("basir_worker_caller", default=KEYFRAME)


AGE_S = 1.0  # a request waiting this long goes first whatever its caller: nothing starves


class PriorityLock:
    """A lock that, when released, goes to the waiting request with the best priority (lowest number), then the oldest.

    A request that has waited `age_s` counts as top priority, so live frames and keyframes still get through while
    questions and guidance keep coming.
    """

    def __init__(self, age_s: float = AGE_S) -> None:
        self.age_s = age_s
        self._cond = threading.Condition()
        self._held = False
        self._waiting: list[tuple[int, int, float]] = []  # (priority, arrival number, arrival time)
        self._arrivals = itertools.count()

    def _next(self) -> tuple[int, int, float]:
        now = time.monotonic()
        return min(self._waiting, key=lambda w: (w[0] if now - w[2] < self.age_s else -1, w[1]))

    def acquire(self, priority: int, timeout: float | None = None) -> bool:
        with self._cond:
            me = (priority, next(self._arrivals), time.monotonic())
            self._waiting.append(me)
            deadline = None if timeout is None else me[2] + timeout
            while self._held or self._next() != me:
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    self._waiting.remove(me)
                    self._cond.notify_all()
                    return False
                # wake at least when the oldest could age past the others
                self._cond.wait(self.age_s / 4 if remaining is None else min(remaining, self.age_s / 4))
            self._waiting.remove(me)
            self._held = True
            return True

    def release(self) -> None:
        with self._cond:
            self._held = False
            self._cond.notify_all()

    @contextmanager
    def hold(self, priority: int) -> Iterator[None]:
        self.acquire(priority)
        try:
            yield
        finally:
            self.release()
