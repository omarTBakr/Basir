"""Colour-only phones: the laptop estimates depth, pose and intrinsics, then the frame goes on as if the phone had
sent them (docs/32).

A phone that sends neither depth nor pose gets one `ColourOnlyEstimator` per connection. The receive loop offers it
every such frame (latest wins, never blocking); its task takes one at most `hz` times a second, asks the GPU worker
for metric depth (caller `ESTIMATE`, between guidance and live frames), aligns it with the tracker on a CPU thread and
hands the completed frame (`header.estimated = True`) to `sink`, which runs the same fan-out as an AR phone's frame:
live map, keyframe memory, current pose, guidance. Intrinsics come from the header when the phone knows them,
otherwise from a field-of-view guess.

With a `relocalise` callback (basir.memory.relocaliser), each tracking segment tries in the background to join the
home world; once it has, its poses go out in home coordinates, in world `home`, under the memory session
`<segment>.h` (the keyframes stored before the join keep their own poses and get the transform in the database).
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import replace
import logging
import math
import time
from typing import Any

from prometheus_client import Counter, Histogram

from basir.api.framebus import QueuedFrame
from basir.api.rgbd import decode_colour
from basir.core.priority import ESTIMATE, WORKER_CALLER
from basir.core.types import CameraIntrinsics
from basir.estimate.calibration import centre_median, scale_from
from basir.estimate.depth import encode_depth, small_size
from basir.estimate.gravity import GravityUp
from basir.estimate.tracker import UP_IN_FIRST_CAMERA, FeatureTracker, Track

logger = logging.getLogger("basir.api.estimate")

ESTIMATE_SECONDS = Histogram(
    "basir_estimate_seconds",
    "Colour-only frame: depth on the GPU worker plus tracking",
    ["stage"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5),
)
TRACKING_LOST = Counter("basir_tracking_lost_total", "Colour-only frames the tracker could not align", ["device"])
SEGMENTS = Counter("basir_tracking_segments_total", "Tracking restarts (new segment) of colour-only phones", ["device"])

DepthFn = Callable[[bytes, int], Awaitable[tuple[bytes, dict[str, float]]]]
Sink = Callable[[QueuedFrame, str, str], None]  # the completed frame, its world and its memory session
# (device, segment session, jpeg, colour intrinsics, T_session_cam, up) -> a basir.memory.relocaliser.Joined or None
Relocalise = Callable[[str, str, bytes, CameraIntrinsics, Any, tuple[float, float, float]], Awaitable[Any]]


CALIBRATION_FRAMES = 8


def needs_estimate(frame: QueuedFrame) -> bool:
    """True for a colour-only frame: no depth and no pose."""
    return frame.depth is None and frame.header.pose is None


def guess_intrinsics(width: int, height: int, hfov_deg: float) -> CameraIntrinsics:
    """Pinhole intrinsics from the field of view across the image's long side, principal point in the centre.

    A phone camera's field of view is quoted for its landscape (long) side; a portrait frame's 640 px are its short
    side, so spreading 65 degrees over them gave a focal length 1.3x too short and broke PnP (docs/32)."""
    f = max(width, height) / 2 / math.tan(math.radians(hfov_deg) / 2)
    return CameraIntrinsics(fx=f, fy=f, cx=width / 2, cy=height / 2, width=width, height=height)


def colour_intrinsics(header_k: dict[str, float] | None, width: int, height: int, hfov_deg: float) -> CameraIntrinsics:
    """The colour image's intrinsics: the phone's own (scaled to the JPEG's size) or the guess."""
    if header_k is None:
        return guess_intrinsics(width, height, hfov_deg)
    k = CameraIntrinsics(
        header_k["fx"], header_k["fy"], header_k["cx"], header_k["cy"], int(header_k["width"]), int(header_k["height"])
    )
    return k if (k.width, k.height) == (width, height) else k.scaled(width, height)


def segment_world(session: str, segment: int) -> str:
    """Each tracking segment is its own world until relocalisation joins it to another."""
    return session if segment == 0 else f"{session}.s{segment}"


class ColourOnlyEstimator:
    """Depth + pose for one colour-only phone connection."""

    def __init__(
        self,
        device: str,
        session: str,
        depth_fn: DepthFn,
        sink: Sink,
        hz: float = 4.0,
        depth_width: int = 256,
        hfov_deg: float = 65.0,
        tracker_factory: Callable[[CameraIntrinsics], Any] = FeatureTracker,
        relocalise: Relocalise | None = None,
        depth_scale: float = 1.0,
        on_calibrated: Callable[[str, float, float], None] | None = None,
    ) -> None:
        self.device, self.session = device, session
        self.depth_scale = depth_scale  # this phone's calibration (docs/32): every estimated depth is multiplied by it
        self.on_calibrated = on_calibrated  # (device, scale, distance_m): keep the new scale for later sessions
        # (merged segment world, world it joined, T_into_from, that world's up): the live map folds it in, memory
        # moves its keyframes into that world (docs/09, docs/32)
        self.on_merge: Callable[[str, str, Any, tuple[float, float, float]], None] | None = None
        self._calibration: (
            tuple[float, list[float], asyncio.Future[tuple[float | None, str]], Callable[[int, int], None] | None]
            | None
        ) = None
        self.depth_fn, self.sink = depth_fn, sink
        self.period = 1.0 / hz
        self.depth_width, self.hfov_deg = depth_width, hfov_deg
        self.tracker_factory = tracker_factory
        self.tracker: Any = None
        self.relocalise = relocalise
        self.joined: dict[str, Any] = {}  # segment session -> Joined
        self.ups: dict[str, GravityUp] = {}  # segment session -> its up from the phone's gravity readings
        self._relocating: asyncio.Task[None] | None = None
        self._latest: QueuedFrame | None = None
        self._ready = asyncio.Event()
        self.estimated = self.lost = self.skipped = self.failed = self.blurred = self.merges = 0
        self.last_error: str | None = None

    def offer(self, frame: QueuedFrame) -> None:
        if self._latest is not None:
            self.skipped += 1
        self._latest = frame
        self._ready.set()

    @property
    def segment(self) -> int:
        return self.tracker.segment if self.tracker is not None else 0

    def stats(self) -> dict[str, Any]:
        return {
            "estimated": self.estimated,
            "lost": self.lost,
            "skipped": self.skipped,
            "failed": self.failed,
            "blurred": self.blurred,
            "merges": self.merges,
            "segment": self.segment,
            "joined": sorted(self.joined),
            "depth_scale": self.depth_scale,
            "up": {s: (g.up, g.frozen is not None) for s, g in self.ups.items()},
            "last_error": self.last_error,
        }

    async def run(self) -> None:
        WORKER_CALLER.set(ESTIMATE)
        try:
            await self._loop()
        finally:
            if self._relocating is not None:
                self._relocating.cancel()

    async def _loop(self) -> None:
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
            except Exception as e:  # a bad frame or a worker hiccup must not end the phone's estimation
                self.failed += 1
                self.last_error = repr(e)
                logger.warning("Colour-only estimate failed for %s: %r", self.device, e)
            await asyncio.sleep(max(0.0, self.period - (time.monotonic() - started)))

    async def process(self, frame: QueuedFrame) -> QueuedFrame | None:
        """Estimate one frame; returns the completed frame (also given to the sink), or None while lost."""
        t0 = time.perf_counter()
        depth_raw, depth_header = await self.depth_fn(frame.jpeg, self.depth_width)
        depth_raw, depth_header = self._scaled(depth_raw, depth_header)
        t1 = time.perf_counter()
        ESTIMATE_SECONDS.labels("depth").observe(t1 - t0)
        track, k = await asyncio.to_thread(self._track, frame, depth_raw, depth_header)
        ESTIMATE_SECONDS.labels("track").observe(time.perf_counter() - t1)
        if track.lost:
            self.lost += 1
            TRACKING_LOST.labels(self.device).inc()
            if track.pose is not None:
                SEGMENTS.labels(self.device).inc()
                why = getattr(self.tracker, "why_lost", "") or "unknown"
                logger.info(
                    "Colour-only tracking of %s restarted as segment %d (last failure: %s)",
                    self.device,
                    track.segment,
                    why,
                )
        self.blurred += bool(getattr(track, "blurred", False))
        if track.pose is None:
            return None
        segment = segment_world(self.session, track.segment)
        merged = getattr(track, "merged", None)
        if merged is not None:
            self._merged(merged[0], segment, merged[1])
        gravity = self.ups.setdefault(segment, GravityUp())
        if frame.header.gravity is not None:
            gravity.add(track.pose, frame.header.gravity)
        up = gravity.up or UP_IN_FIRST_CAMERA  # no accelerometer: assume the phone started level
        pose, world, memory_session = track.pose, segment, segment
        joined = self.joined.get(segment)
        if joined is not None:
            pose = joined.T_world_session @ track.pose
            world, up, memory_session = joined.world, joined.up, f"{segment}.h"
        elif self.relocalise is not None and (self._relocating is None or self._relocating.done()):
            self._relocating = asyncio.create_task(self._relocalise(segment, frame.jpeg, k, track.pose, up))
        header = replace(
            frame.header,
            pose=[float(v) for v in pose.flatten()],
            intrinsics={"fx": k.fx, "fy": k.fy, "cx": k.cx, "cy": k.cy, "width": k.width, "height": k.height},
            depth=depth_header,
            jpeg_bytes=len(frame.jpeg),
            up=list(up),
            world=world,
            estimated=True,
        )
        done = replace(frame, header=header, depth=depth_raw)
        self.estimated += 1
        self.sink(done, world, memory_session)
        return done

    def _merged(self, from_segment: int, into: str, transform: Any) -> None:
        source = segment_world(self.session, from_segment)
        self.merges += 1
        logger.info("Colour-only tracking of %s: segment %s merged back into %s", self.device, source, into)
        gravity = self.ups.get(into)
        up = (gravity.up if gravity is not None else None) or UP_IN_FIRST_CAMERA
        if source in self.joined or into in self.joined or self.on_merge is None:
            return  # relocalised segments are already in another world
        self.on_merge(source, into, transform, up)

    def _scaled(self, raw: bytes, header: dict[str, float]) -> tuple[bytes, dict[str, float]]:
        """The phone's calibration applied; while calibrating, the unscaled centre depth is collected first."""
        if self.depth_scale == 1.0 and self._calibration is None:
            return raw, header
        import numpy as np

        w, h = int(header["width"]), int(header["height"])
        depth_m = np.frombuffer(raw, "<u2").reshape(h, w).astype(np.float32) * float(header["scale"])
        depth_m[depth_m <= 0] = np.nan
        if self._calibration is not None:
            distance, medians, done, progress = self._calibration
            median = centre_median(depth_m)
            if median is not None:
                medians.append(median)
                if progress is not None:
                    progress(len(medians), CALIBRATION_FRAMES)
            if len(medians) >= CALIBRATION_FRAMES and not done.done():
                scale, why = scale_from(medians, distance)
                if scale is not None:
                    self.depth_scale = scale
                    if self.tracker is not None:
                        self.tracker.restart()  # a new segment: old and new depth scales never share a tracker map
                    if self.on_calibrated is not None:
                        self.on_calibrated(self.device, scale, distance)
                self._calibration = None
                done.set_result((scale, why))
        if self.depth_scale == 1.0:
            return raw, header
        return encode_depth(np.nan_to_num(depth_m * self.depth_scale, nan=0.0))

    @property
    def calibrating(self) -> bool:
        return self._calibration is not None

    async def calibrate(
        self, distance_m: float, timeout_s: float = 15.0, progress: Callable[[int, int], None] | None = None
    ) -> tuple[float | None, str]:
        """Measure the scale from the next frames while the phone faces a wall `distance_m` away.

        Awaited off the stream's receive loop: the frames it measures arrive through that loop."""
        if not 0.3 <= distance_m <= 8.0:
            return None, "the distance must be between 0.3 and 8 metres"
        if self._calibration is not None:
            return None, "already measuring"
        done: asyncio.Future[tuple[float | None, str]] = asyncio.get_running_loop().create_future()
        self._calibration = (distance_m, [], done, progress)
        try:
            return await asyncio.wait_for(done, timeout_s)
        except TimeoutError:
            return None, "no camera frames arrived while measuring"
        finally:
            if self._calibration is not None and self._calibration[2] is done:
                self._calibration = None

    async def _relocalise(
        self, segment: str, jpeg: bytes, k: CameraIntrinsics, pose: Any, up: tuple[float, float, float]
    ) -> None:
        assert self.relocalise is not None
        try:
            joined = await self.relocalise(self.device, segment, jpeg, k, pose, up)
        except Exception as e:  # the database or the worker hiccupped: the next frame tries again
            self.last_error = f"relocalise: {e!r}"
            return
        if joined is not None:
            self.joined[segment] = joined

    def _track(self, frame: QueuedFrame, depth_raw: bytes, depth_header: dict[str, float]) -> tuple[Track, Any]:
        import numpy as np

        rgb = decode_colour(frame.jpeg)
        k = colour_intrinsics(frame.header.intrinsics, rgb.shape[1], rgb.shape[0], self.hfov_deg)
        w, h = int(depth_header["width"]), int(depth_header["height"])
        if (w, h) != small_size(rgb.shape[1], rgb.shape[0], self.depth_width):
            raise ValueError("depth size does not match the colour image")
        if self.tracker is None or (self.tracker.intrinsics.width, self.tracker.intrinsics.height) != (
            k.width,
            k.height,
        ):
            self.tracker = self.tracker_factory(k)  # features on the full colour image, depth read at its own size
        depth_m = np.frombuffer(depth_raw, "<u2").reshape(h, w).astype(np.float32) * float(depth_header["scale"])
        return self.tracker.track(rgb, depth_m, frame.header.timestamp), k
