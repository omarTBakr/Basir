"""The GPU worker: one separate process, started with `spawn`, that runs batches of frames.

The server process never touches CUDA: torch is imported, and the model loaded, only
inside the spawned child, once. Batches go over a pipe as lists of JPEG bytes; the
child answers with the batch's inference time.

`StubModel` times every streamed batch: it decodes and resizes each JPEG and runs one
convolution on the GPU (CPU if there is none). With `perception=True` the child also loads
`basir.memory.models.PerceptionModel` (SigLIP 2 resident; Grounding DINO and SAM 2 on first
question) and answers typed requests: `request("embed_images" | "embed_text" | "detect" |
"segment", payload)`. Requests and batches share the pipe, one at a time.

Lifecycle: `start` raises a clear `RuntimeError` (and cleans up the pipe and process) when the
child does not come up within `startup_timeout` (WORKER_STARTUP_TIMEOUT_S) or dies while
loading. If the child dies later, the backend logs it once, sets `basir_worker_alive` to 0 and
restarts it once; while it is down every batch fails fast with `WorkerDown`.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from contextlib import suppress
import functools
import logging
import multiprocessing
from multiprocessing.connection import Connection
import threading
import time
from typing import Any, Protocol

import cv2
import numpy as np
from prometheus_client import Gauge, Histogram

from basir.core.priority import IDLE, LIVE, NAMES, QUESTION, WORKER_CALLER, PriorityLock

logger = logging.getLogger("basir.worker")

MODEL_INPUT = 224  # square input side, like a typical vision backbone
DEFAULT_STARTUP_TIMEOUT_S = 120.0  # Settings.worker_startup_timeout_s
STOP_LOCK_TIMEOUT_S = 10.0  # stop() waits this long for a batch in flight before terminating

WORKER_ALIVE = Gauge("basir_worker_alive", "1 while the GPU worker process is up, 0 when it is down")
_WORKER_BUCKETS = (0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0)
WORKER_WAIT_SECONDS = Histogram(
    "basir_worker_wait_seconds", "Time a request waits for the GPU worker", ["caller", "kind"], buckets=_WORKER_BUCKETS
)
WORKER_RUN_SECONDS = Histogram(
    "basir_worker_run_seconds", "Time the GPU worker spends on a request", ["caller", "kind"], buckets=_WORKER_BUCKETS
)


class WorkerDown(RuntimeError):
    """The GPU worker process is not running (it died and could not be restarted, or was stopped)."""


class InferenceBackend(Protocol):
    """Runs batches of JPEG frames; `start` before the first batch, `stop` at shutdown."""

    device: str  # where inference runs, for display

    def start(self) -> None: ...

    async def infer(self, jpegs: list[bytes]) -> float:
        """Process one batch; return its inference time in seconds."""
        ...

    def stop(self) -> None: ...


class StubModel:
    """Decode, resize and one 3x3 convolution: perception-shaped work with no real output."""

    def __init__(self, device: str) -> None:
        import torch

        self._torch = torch
        self.device = _resolve_device(torch, device)
        self._weight = torch.randn(16, 3, 3, 3, device=self.device)

    def __call__(self, jpegs: list[bytes]) -> list[float]:
        """One score per frame (the mean activation), so the work cannot be skipped."""
        images = [_decode(jpeg) for jpeg in jpegs]
        x = self._torch.from_numpy(np.stack(images)).to(self.device).permute(0, 3, 1, 2).float() / 255.0
        y = self._torch.nn.functional.conv2d(x, self._weight, padding=1).relu().mean(dim=(1, 2, 3))
        return [float(v) for v in y.cpu()]  # .cpu() waits for the GPU to finish


class ProcessBackend:
    """`InferenceBackend` that runs `StubModel` in a spawned child process.

    `target(conn, device)` is the child's main function (tests pass small fakes). It must send
    `("ready", device)` or `("error", message)` once, then answer each batch with
    `("ok", seconds)` or `("error", message)` until it receives None.
    """

    def __init__(
        self,
        device: str = "auto",
        startup_timeout: float = DEFAULT_STARTUP_TIMEOUT_S,
        restarts: int = 1,
        target: Callable[[Connection, str], None] | None = None,
        perception: bool = False,
        perception_options: dict[str, Any] | None = None,
    ) -> None:
        self.device = device
        self.requested_device = device
        self.startup_timeout = startup_timeout
        self.restarts_left = restarts
        self.perception = perception
        self._target = target or functools.partial(
            _serve, perception=perception, perception_options=perception_options or {}
        )
        self._conn: Connection | None = None
        self._process: Any = None
        # one request on the pipe at a time, questions first (basir.core.priority); stop() takes it too
        self._lock = PriorityLock()
        self.alive = False
        self._others_busy = 0  # perception requests in flight from callers other than IDLE / LIVE
        self._others_done = time.monotonic()
        self._others_lock = threading.Lock()

    def idle_for(self) -> float:
        """Seconds since the last question / guidance / estimate / keyframe request ended (0 while one runs).

        The catalogue (IDLE) waits for this before each scan; live batches are short and do not count."""
        return 0.0 if self._others_busy else time.monotonic() - self._others_done

    def start(self) -> None:
        """Spawn the worker and block until its model is loaded; RuntimeError (cleaned up) if it is not."""
        context = multiprocessing.get_context("spawn")
        self._conn, child = context.Pipe()
        self._process = context.Process(
            target=self._target, args=(child, self.requested_device), name="basir-gpu-worker", daemon=True
        )
        self._process.start()
        child.close()
        try:
            if not self._conn.poll(self.startup_timeout):
                raise RuntimeError(f"GPU worker did not start within {self.startup_timeout:.0f} s")
            status, value = self._conn.recv()
        except (EOFError, OSError, ValueError, TypeError) as e:  # died while loading, or a malformed hello
            code = self._process.exitcode if self._process is not None else None
            self._shutdown()
            raise RuntimeError(f"GPU worker exited during startup (exit code {code})") from e
        except RuntimeError:
            self._shutdown()
            raise
        if status != "ready":
            self._shutdown()
            raise RuntimeError(f"GPU worker failed to start: {value}")
        self.device = str(value)
        self.alive = True
        WORKER_ALIVE.set(1)
        logger.info("GPU worker ready on %s (pid %d)", self.device, self._process.pid)

    async def infer(self, jpegs: list[bytes]) -> float:
        token = WORKER_CALLER.set(LIVE)
        try:
            return float(await asyncio.to_thread(self._roundtrip, jpegs))
        finally:
            WORKER_CALLER.reset(token)

    async def request(self, kind: str, payload: Any) -> Any:
        """A typed perception request (see the module docstring); raises WorkerDown or RuntimeError."""
        if not self.perception:
            raise RuntimeError("the GPU worker was started without the perception models")
        return await asyncio.to_thread(self._roundtrip, ("req", kind, payload))

    def stop(self) -> None:
        """Ask the worker to exit; terminate it if it does not. Waits for a batch in flight (bounded)."""
        locked = self._lock.acquire(QUESTION, timeout=STOP_LOCK_TIMEOUT_S)
        try:
            if not locked:
                logger.warning("A batch is still in flight after %.0f s; terminating the worker", STOP_LOCK_TIMEOUT_S)
            self.restarts_left = 0
            self._shutdown()
        finally:
            if locked:
                self._lock.release()

    def _shutdown(self) -> None:
        """Close the pipe and end the process (caller holds the lock, or nothing else uses the pipe yet)."""
        self.alive = False
        WORKER_ALIVE.set(0)
        if self._conn is not None:
            with suppress(OSError, ValueError):  # the worker may already be gone
                self._conn.send(None)
            self._conn.close()
            self._conn = None
        if self._process is not None:
            self._process.join(timeout=5)
            if self._process.is_alive():
                self._process.terminate()
                self._process.join(timeout=5)
            self._process = None

    def _roundtrip(self, message: Any) -> Any:
        priority = WORKER_CALLER.get()
        caller = NAMES[priority]
        kind = message[1] if isinstance(message, tuple) else "infer"
        asked = time.perf_counter()
        counted = priority not in (IDLE, LIVE)
        if counted:
            with self._others_lock:
                self._others_busy += 1
        try:
            return self._send(message, priority, caller, kind, asked)
        finally:
            if counted:
                with self._others_lock:
                    self._others_busy -= 1
                    self._others_done = time.monotonic()

    def _send(self, message: Any, priority: int, caller: str, kind: str, asked: float) -> Any:
        with self._lock.hold(priority):
            started = time.perf_counter()
            WORKER_WAIT_SECONDS.labels(caller, kind).observe(started - asked)
            if self._conn is None:
                raise WorkerDown("GPU worker is not running")
            try:
                self._conn.send(message)
                status, value = self._conn.recv()
            except (EOFError, OSError) as e:
                self._on_death()
                raise WorkerDown("GPU worker exited") from e
            finally:
                WORKER_RUN_SECONDS.labels(caller, kind).observe(time.perf_counter() - started)
        if status != "ok":
            raise RuntimeError(f"GPU worker failed: {value}")
        return value

    def _on_death(self) -> None:
        """The child died mid-batch: log once, mark it down and restart it once (caller holds the lock)."""
        code = None
        if self._process is not None:
            self._process.join(timeout=2)  # reap it, so the exit code is known
            code = self._process.exitcode
        logger.error("GPU worker died (exit code %s)", code)
        self._shutdown()
        if self.restarts_left <= 0:
            logger.error("GPU worker is down; batches will be skipped until the server restarts")
            return
        self.restarts_left -= 1
        try:
            self.start()
        except RuntimeError as e:
            logger.error("Restarting the GPU worker failed: %s", e)


IDLE_CHECK_S = 30.0  # how often the child checks whether to free the question-time models


def _serve(
    conn: Connection, device: str, perception: bool = False, perception_options: dict[str, Any] | None = None
) -> None:
    """Child process: load the model(s) once, then answer batches and requests until told to stop.

    `perception_options`: `idle_unload_s` (0 = keep the question-time models), `warm` (load and run them
    right after "ready", before the first request) and `compile_detector` (torch.compile Grounding DINO).
    """
    options = perception_options or {}
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s", datefmt="%H:%M:%S"
    )
    try:
        model = StubModel(device)
        model([_blank_jpeg()])  # warm-up: first CUDA call pays kernel and allocator setup
        memory = None
        if perception:
            from basir.memory.models import PerceptionModel

            memory = PerceptionModel(
                model.device,
                idle_unload_s=float(options.get("idle_unload_s", 0.0)),
                compile_detector=bool(options.get("compile_detector", False)),
                face_dir=options.get("face_dir"),
            )
            memory.embed_images([_blank_jpeg()])
    except Exception as e:  # e.g. CUDA out of memory: tell the parent why instead of just dying
        conn.send(("error", repr(e)))
        return
    conn.send(("ready", model.device))
    if memory is not None and options.get("warm", True):
        # After "ready": the server starts at once and its first requests wait in the pipe meanwhile.
        start = time.perf_counter()
        try:
            memory.warm()
            logging.getLogger("basir.worker").info("Question-time models warm in %.1f s", time.perf_counter() - start)
        except Exception as e:  # a failed warm-up only means the first question loads them
            logging.getLogger("basir.worker").warning("Warming the question-time models failed: %r", e)
    while True:
        if not conn.poll(IDLE_CHECK_S):
            if memory is not None:
                memory.idle()
            continue
        message = conn.recv()
        if message is None:
            return
        start = time.perf_counter()
        try:
            if isinstance(message, tuple) and message and message[0] == "req":
                if memory is None:
                    raise RuntimeError("perception models are not loaded")
                _, kind, payload = message
                conn.send(("ok", _perceive(memory, kind, payload)))
            else:
                model(message)
                conn.send(("ok", time.perf_counter() - start))
        except Exception as e:
            conn.send(("error", repr(e)))


def _perceive(memory: Any, kind: str, payload: Any) -> Any:
    if kind == "embed_images":
        return memory.embed_images(payload)
    if kind == "embed_text":
        return memory.embed_text(payload)
    if kind == "detect":
        jpegs, phrase = payload
        return memory.detect(jpegs, phrase)
    if kind == "segment":
        jpeg, box, *points = payload  # (jpeg, box) or (jpeg, box, points)
        return memory.segment(jpeg, box, points[0]) if points else memory.segment(jpeg, box)
    if kind == "detect_nouns":
        jpeg, nouns = payload
        return memory.detect_nouns(jpeg, nouns)
    if kind == "estimate_depth":
        jpeg, width = payload
        return memory.estimate_depth(jpeg, width)
    if kind == "look":  # docs/42: OWLv2 boxes with objectness, sure or not
        jpeg, nouns = payload
        return memory.look(jpeg, nouns)
    if kind == "faces":  # docs/41: [Face.to_wire(), ...] for one frame
        return [f.to_wire() for f in memory.faces(payload)]
    if kind == "memory":
        return dict(memory.memory)
    raise ValueError(f"unknown request {kind!r}")


def _resolve_device(torch: Any, device: str) -> str:
    target = device.strip().lower()
    if target != "auto":
        return target
    return "cuda" if torch.cuda.is_available() else "cpu"


def _decode(jpeg: bytes) -> np.ndarray:
    """JPEG -> MODEL_INPUT x MODEL_INPUT RGB; an undecodable frame becomes black."""
    bgr = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        return np.zeros((MODEL_INPUT, MODEL_INPUT, 3), np.uint8)
    return cv2.cvtColor(cv2.resize(bgr, (MODEL_INPUT, MODEL_INPUT)), cv2.COLOR_BGR2RGB)


def _blank_jpeg() -> bytes:
    ok, buffer = cv2.imencode(".jpg", np.zeros((MODEL_INPUT, MODEL_INPUT, 3), np.uint8))
    return buffer.tobytes() if ok else b""
