"""Faces blurred in a phone's recording once it stops (docs/48).

Recordings (`datasets/<session>/rgb/*.jpg`) are kept for evaluation and replay. They used to keep every face
sharp. When a recording stops or pauses, each picture not blurred yet goes through the GPU worker's face model,
and the faces are blurred in place. `faces_blurred.txt` lists the pictures already done, so a recording resumed
after a reconnect only has its new pictures checked. Blurring faces does not change what the tracker and the
evaluation use: the room around them stays sharp.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
import logging
from pathlib import Path
from typing import Any

from basir.people.faces import blur_faces

logger = logging.getLogger(__name__)

DONE = "faces_blurred.txt"

FindFaces = Callable[[bytes], Awaitable[list[Any]]]  # basir.memory.service.WorkerPerception.faces


async def blur_recording(folder: Path, find_faces: FindFaces) -> tuple[int, int]:
    """Blur the faces in every picture of `folder` not done yet; returns (pictures checked, pictures blurred)."""
    done_path = folder / DONE
    done = set(done_path.read_text(encoding="utf-8").split()) if done_path.is_file() else set()
    pictures = sorted(p for p in (folder / "rgb").glob("*.jpg") if p.name not in done)
    blurred = 0
    with done_path.open("a", encoding="utf-8") as log:
        for picture in pictures:
            jpeg = await asyncio.to_thread(picture.read_bytes)
            faces = await find_faces(jpeg)
            if faces:
                out = await asyncio.to_thread(blur_faces, jpeg, [f.box for f in faces])
                await asyncio.to_thread(picture.write_bytes, out)
                blurred += 1
            log.write(f"{picture.name}\n")
            log.flush()
    if pictures:
        logger.info("Recording %s: %d pictures checked, faces blurred in %d", folder.name, len(pictures), blurred)
    return len(pictures), blurred
