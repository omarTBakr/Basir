"""Guidance on recorded frames: dataset frames as `LiveFrame`s, and the perception model called in-process."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from basir.core.geometry import TUM_UP
from basir.core.types import Frame
from basir.guidance.reacquire import LiveFrame

JPEG_QUALITY = 90


def live_from_frame(
    frame: Frame, device: str, world: str, up: tuple[float, float, float] = TUM_UP, wall: float | None = None
) -> LiveFrame | None:
    """A dataset frame as guidance sees a phone's frame (JPEG colour, metres depth, pose); None without a pose."""
    if frame.pose is None:
        return None
    ok, jpeg = cv2.imencode(
        ".jpg", cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]
    )
    if not ok:
        raise ValueError("could not encode the frame")
    k = frame.intrinsics
    return LiveFrame(
        device,
        frame.id,
        frame.timestamp if wall is None else wall,
        jpeg.tobytes(),
        np.asarray(frame.pose.matrix, dtype=np.float64),
        np.asarray(k.K, dtype=np.float64),
        int(k.width),
        int(k.height),
        frame.depth,
        up,
        world,
    )


class InProcessPerception:
    """`basir.guidance.reacquire.Perception` over a `PerceptionModel` in this process (benchmarks)."""

    def __init__(self, model: Any) -> None:
        self.model = model

    async def detect(self, jpegs: list[bytes], phrase: str) -> list[list[dict[str, Any]]]:
        return list(self.model.detect(jpegs, phrase))

    async def segment(self, jpeg: bytes, box: list[float]) -> bytes:
        return bytes(self.model.segment(jpeg, box))
