"""The GPU worker's priority lock (Phase 6, docs/31)."""

from __future__ import annotations

import threading
import time

from basir.core.priority import GUIDANCE, KEYFRAME, LIVE, QUESTION, PriorityLock


def _contend(lock: PriorityLock, arrivals: list[tuple[str, int]], hold_s: float = 0.02) -> list[str]:
    """Hold the lock, queue `arrivals` in order, release; the order they got it in."""
    order: list[str] = []
    done = threading.Lock()

    def worker(name: str, priority: int) -> None:
        with lock.hold(priority):
            with done:
                order.append(name)
            time.sleep(hold_s)

    lock.acquire(QUESTION)
    threads = []
    for name, priority in arrivals:
        t = threading.Thread(target=worker, args=(name, priority))
        t.start()
        threads.append(t)
        time.sleep(0.01)  # arrive in this order
    lock.release()
    for t in threads:
        t.join(5)
    return order


def test_a_question_overtakes_queued_live_frames_and_keyframes() -> None:
    arrivals = [("live", LIVE), ("keyframe", KEYFRAME), ("guidance", GUIDANCE), ("question", QUESTION)]
    order = _contend(PriorityLock(), arrivals)
    assert order == ["question", "guidance", "live", "keyframe"]


def test_equal_priorities_go_in_arrival_order() -> None:
    assert _contend(PriorityLock(), [("a", KEYFRAME), ("b", KEYFRAME), ("c", KEYFRAME)]) == ["a", "b", "c"]


def test_a_long_wait_ages_to_the_front() -> None:
    lock = PriorityLock(age_s=0.05)
    lock.acquire(QUESTION)
    got: list[str] = []
    old = threading.Thread(target=lambda: (lock.acquire(LIVE), got.append("live"), lock.release()))
    old.start()
    time.sleep(0.1)  # the live request is now older than age_s
    fresh = threading.Thread(target=lambda: (lock.acquire(QUESTION), got.append("question"), lock.release()))
    fresh.start()
    time.sleep(0.02)
    lock.release()
    old.join(5)
    fresh.join(5)
    assert got == ["live", "question"]


def test_acquire_times_out_and_leaves_the_queue_clean() -> None:
    lock = PriorityLock()
    lock.acquire(QUESTION)
    assert lock.acquire(KEYFRAME, timeout=0.05) is False
    lock.release()
    assert lock.acquire(LIVE, timeout=0.5) is True
    lock.release()
