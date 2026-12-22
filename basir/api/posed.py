"""Frames that know where they were taken but not how far things are: the robot's (docs/59).

The robot sends its camera with the pose from its LiDAR map (slam_toolbox), so the laptop does not track it the way
it tracks a colour-only phone (basir.api.estimate): there is no ORB/PnP tracker, no tracking segments and no drops.
It still needs depth. A `PosedDepthEstimator` per connection takes the newest posed frame at most `hz` times a second,
asks the GPU worker for metric depth (caller `ESTIMATE`), multiplies it by the device's depth scale and hands the
frame on with that depth to `sink`, the same fan-out as a phone's frame: live map, keyframe memory, sightings.

Frames between two estimates still carry a pose; the receive loop passes those on as pose only (`pose_source =
"track"`: current pose, trail, guidance), as it does for a colour-only phone's frames without depth (docs/55).

The depth scale is the device's saved one (`DepthScales`, as a phone's calibration), 1.0 until it is measured. The
robot measures it from its LiDAR (`basir.api.posed.lidar_scale`) and saves it once.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import replace
import logging
import math
import time
from typing import Any

import numpy as np

from basir.api.estimate import ESTIMATE_SECONDS, DepthFn, Sink
from basir.api.framebus import QueuedFrame
from basir.core.priority import ESTIMATE, WORKER_CALLER

logger = logging.getLogger("basir.api.posed")


def needs_depth(frame: QueuedFrame) -> bool:
    """True for a frame with a pose of its own and no depth (the robot's camera)."""
    return frame.depth is None and frame.header.pose is not None and not frame.header.estimated


def pose_only(frame: QueuedFrame) -> QueuedFrame:
    """A posed frame without depth, passed on for its pose only (docs/55: not mapped or remembered)."""
    return replace(frame, header=replace(frame.header, pose_source="track"))


def scaled_depth(raw: bytes, header: dict[str, float], scale: float) -> bytes:
    """uint16 depth with every value multiplied by `scale` (0 stays 0, nothing wraps past 65535)."""
    if scale == 1.0:
        return raw
    w, h = int(header["width"]), int(header["height"])
    depth = np.frombuffer(raw, "<u2").reshape(h, w).astype(np.float32) * scale
    return np.clip(np.rint(depth), 0, 65535).astype("<u2").tobytes()


def lidar_scale(
    depth_m: np.ndarray, columns: np.ndarray, row: int, ranges_m: np.ndarray, band: int = 2
) -> float | None:
    """The depth scale that makes the estimated depth agree with the LiDAR where its scan plane crosses the image.

    `columns[i]` is the image column where LiDAR ray i lands and `row` the image row of the scan plane (both from the
    robot's camera/LiDAR extrinsics); `ranges_m[i]` is that ray's range projected onto the camera's forward axis.
    The estimated depth is read as the median of a `band`-pixel strip around the row. Returns the median ratio
    LiDAR/estimate over the rays where both are valid, or None with fewer than 20 of them or a spread over 25 %.
    """
    h, w = depth_m.shape
    top, bottom = max(0, row - band), min(h, row + band + 1)
    if top >= bottom:
        return None
    strip = depth_m[top:bottom]
    ratios = []
    for column, measured in zip(columns, ranges_m, strict=True):
        c = round(float(column))
        if not (0 <= c < w) or not (0.2 < measured < 8.0):
            continue
        values = strip[:, c]
        values = values[np.isfinite(values) & (values > 0)]
        if values.size:
            ratios.append(measured / float(np.median(values)))
    if len(ratios) < 20:
        return None
    found = np.asarray(ratios)
    median = float(np.median(found))
    spread = float(np.subtract(*np.percentile(found, [75, 25]))) / median
    return median if math.isfinite(median) and spread <= 0.25 else None


class PosedDepthEstimator:
    """Depth for one posed connection: newest frame wins, at most `hz` per second, never blocking the receive loop."""

    def __init__(
        self,
        device: str,
        session: str,
        depth_fn: DepthFn,
        sink: Sink,
        hz: float = 4.0,
        depth_width: int = 256,
        depth_scale: float = 1.0,
        session_of: Callable[[str | None], str] | None = None,
    ) -> None:
        self.device, self.session = device, session
        self.depth_fn, self.sink = depth_fn, sink
        self.period = 1.0 / hz if hz > 0 else 0.0
        self.depth_width = depth_width
        self.depth_scale = depth_scale
        self.session_of = session_of or (lambda world: session)
        self._latest: QueuedFrame | None = None
        self._ready = asyncio.Event()
        self.offered = self.estimated = self.skipped = self.failed = 0
        self.last_error = ""

    def offer(self, frame: QueuedFrame) -> None:
        if self._latest is not None:
            self.skipped += 1
        self._latest = frame
        self._ready.set()
        self.offered += 1

    def status(self) -> dict[str, Any]:
        return {
            "kind": "posed",
            "offered": self.offered,
            "estimated": self.estimated,
            "skipped": self.skipped,
            "failed": self.failed,
            "depth_scale": self.depth_scale,
            "last_error": self.last_error,
        }

    async def run(self) -> None:
        WORKER_CALLER.set(ESTIMATE)
        while True:
            await self._ready.wait()
            self._ready.clear()
            frame, self._latest = self._latest, None
            if frame is None:
                continue
            started = time.monotonic()
            try:
                await self.process(frame)
            except asyncio.CancelledError:
                raise
            except Exception as e:  # one bad frame or a worker hiccup must not end the robot's stream
                self.failed += 1
                self.last_error = repr(e)
                logger.warning("Depth for posed frame of %s failed: %r", self.device, e)
            await asyncio.sleep(max(0.0, self.period - (time.monotonic() - started)))

    async def process(self, frame: QueuedFrame) -> QueuedFrame:
        t0 = time.perf_counter()
        raw, header = await self.depth_fn(frame.jpeg, self.depth_width)
        ESTIMATE_SECONDS.labels("depth").observe(time.perf_counter() - t0)
        raw = scaled_depth(raw, header, self.depth_scale)
        done = replace(
            frame,
            header=replace(frame.header, depth=header, jpeg_bytes=len(frame.jpeg), estimated=True),
            depth=raw,
        )
        self.estimated += 1
        world = frame.header.world
        session = self.session_of(world)
        self.sink(done, world or session, session)
        return done
