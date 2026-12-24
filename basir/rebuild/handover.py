"""Hand the GPU to the map rebuild and take it back (docs/54).

The 8 GB laptop GPU holds Gemma (llama.cpp container, ~3.3 GB), the Basir worker (~2.2-2.8 GB) and the speech
container (~1.2 GB); VGGT needs ~5.4 GB. So the Console, with no phone connected:

    refuse new phones -> stop the Gemma container (if running) -> stop the worker -> run the pipeline
    -> start the worker -> start Gemma again -> accept phones

The worker and Gemma come back even when the rebuild fails. The speech container stays up.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Sequence
import logging
from pathlib import Path
from typing import Protocol

logger = logging.getLogger("basir.rebuild.handover")

DOCKER = ("docker", "--context", "default")


async def _docker(*args: str) -> tuple[int, str]:
    process = await asyncio.create_subprocess_exec(
        *DOCKER, *args, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT
    )
    out, _ = await process.communicate()
    return process.returncode or 0, out.decode(errors="replace").strip()


class Containers(Protocol):
    async def running(self, name: str) -> bool: ...
    async def stop(self, name: str) -> None: ...
    async def start(self, name: str) -> None: ...


class Docker:
    """The few container commands the hand-over needs, on the Basir stack's Docker context."""

    async def running(self, name: str) -> bool:
        code, out = await _docker("inspect", "-f", "{{.State.Running}}", name)
        return code == 0 and out == "true"

    async def stop(self, name: str) -> None:
        code, out = await _docker("stop", name)
        if code != 0:
            raise RuntimeError(f"could not stop {name}: {out}")

    async def start(self, name: str) -> None:
        code, out = await _docker("start", name)
        if code != 0:
            logger.error("Could not start %s again: %s", name, out)


def command_runner(log: Path | None) -> Callable[[Sequence[str]], Awaitable[int]]:
    """Runs a command with its output in `log` (replaced each run), or discarded when None."""

    async def run(command: Sequence[str]) -> int:
        if log is None:
            process = await asyncio.create_subprocess_exec(
                *command, stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL
            )
            return await process.wait()
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("wb") as out:
            process = await asyncio.create_subprocess_exec(*command, stdout=out, stderr=asyncio.subprocess.STDOUT)
            return await process.wait()

    return run


class GpuHandover:
    """`await handover.run(command)`: the command runs with Gemma and the worker stopped; its exit code is returned."""

    def __init__(
        self,
        stop_worker: Callable[[], None],
        start_worker: Callable[[], None],
        container: str = "",
        docker: Containers | None = None,
        runner: Callable[[Sequence[str]], Awaitable[int]] | None = None,
    ) -> None:
        self.stop_worker = stop_worker
        self.start_worker = start_worker
        self.container = container
        self.docker: Containers = docker or Docker()
        self.runner = runner or command_runner(None)
        self.busy = False

    async def run(self, command: Sequence[str]) -> int:
        if self.busy:
            raise RuntimeError("a rebuild is already running")
        self.busy = True
        paused = False
        worker_stopped = False
        try:
            if self.container and await self.docker.running(self.container):
                await self.docker.stop(self.container)
                paused = True
            await asyncio.to_thread(self.stop_worker)
            worker_stopped = True
            logger.info("GPU handed to: %s", " ".join(command))
            code = await self.runner(command)
            logger.info("Rebuild ended with exit code %s", code)
            return int(code)
        finally:
            try:
                if worker_stopped:
                    await asyncio.to_thread(self.start_worker)
            finally:
                if paused:
                    await self.docker.start(self.container)
                self.busy = False
