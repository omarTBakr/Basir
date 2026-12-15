"""Colour-only phones: the laptop estimates depth, pose and intrinsics, then the frame goes on as if the phone had
sent them (docs/32).

A phone that sends neither depth nor pose gets one `ColourOnlyEstimator` per connection. The receive loop offers it
every such frame (latest wins, never blocking); its task takes one at most `hz` times a second, asks the GPU worker
for metric depth (caller `ESTIMATE`, between guidance and live frames), aligns it with the tracker on a CPU thread and
hands the completed frame (`header.estimated = True`) to `sink`, which runs the same fan-out as an AR phone's frame:
live map, keyframe memory, current pose, guidance. Intrinsics come from the header when the phone knows them,
otherwise from a field-of-view guess.
 Chained segments (`chain`, on by default; docs/32): when tracking is lost and a new segment starts, its poses go out
in the session's first segment's coordinates, anchored where the phone last had a pose there. Its turn is measured:
the gyroscope's `rotation` of the last tracked frame and the new one gives the camera's rotation between them, and
without a gyroscope gravity at least levels the guess (basir.estimate.imu). The phone is assumed not to have moved:
the anchor is off by however far it walked. A guess of that (docs/55, `GapMotion`: the walking speed at the drop and
the phone's acceleration over the gap) is logged and checked on every merge, not applied: on the 2026-12-15 13:28
walk it was 2.26 m off where holding the last position was 1.44 m off. Every segment's keyframes and sightings
then share one world (the session's), and directions work across a drop instead of only within the segment an object
was seen in. When the tracker merges a segment back into an earlier one, its exact anchor replaces the guess: later
poses use it, and the segment's stored keyframes and sightings get the correction (`on_correct`, a `t_world_session`
in the database). Before 2026-12-09 every segment was its own world until a merge, and a realme walk lost tracking
every Until a merge, a direction across the drop is said to be rough (basir.memory.locator).
5-10 s, so an object seen a few seconds earlier could not be pointed to.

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
from basir.estimate.imu import GapMotion, camera_turn, level
from basir.estimate.tracker import UP_IN_FIRST_CAMERA, DepthBudget, FeatureTracker, Track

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
MAX_CORRECTION_M = 5.0  # a merge that moves a guessed anchor further than this is a false match (a room is smaller)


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


def _segment_of(session: str, memory_session: str) -> int | None:
    """The tracker segment of a memory session of this connection's `session`; None for any other."""
    if memory_session == session:
        return 0
    rest = memory_session.removeprefix(f"{session}.s")
    return int(rest) if rest != memory_session and rest.isdigit() else None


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
        chain: bool = True,
        ration_depth: bool = False,
        calibrated: bool = True,
    ) -> None:
        self.device, self.session = device, session
        self.depth_scale = depth_scale  # this phone's calibration (docs/32): every estimated depth is multiplied by it
        self.on_calibrated = on_calibrated  # (device, scale, distance_m): keep the new scale for later sessions
        # docs/57: a phone never calibrated is tracked (calibration measures through it) but nothing it sends is kept
        # (no keyframes, map or sightings) until it is: its depths would all be off by its unknown scale
        self.calibrated = calibrated
        self.held = 0  # frames not passed on while uncalibrated
        # (merged segment world, world it joined, T_into_from, that world's up): the live map folds it in, memory
        # moves its keyframes into that world (docs/09, docs/32)
        self.on_merge: Callable[[str, str, Any, tuple[float, float, float]], None] | None = None
        # chained segments: (memory session, world, correction to apply on read, up): a merge fixed its anchor
        self.on_correct: Callable[[str, str, Any, tuple[float, float, float]], None] | None = None
        self.chain = chain
        # the tracker's state for viewers (the live map): {"lost", "segment", "segments", "merges"} on every change
        self.on_tracking: Callable[[dict[str, Any]], None] | None = None
        self._told: tuple[bool, int, int] | None = None
        self.anchors: dict[int, Any] = {}  # tracker segment -> T_root_segment (the session's first segment = root)
        # segments whose relative pose is measured (one segment, or joined by a merge) share a group; segment 0's
        # group is exact in the session's coordinates, every other group sits on a guessed anchor
        self._group: dict[int, int] = {0: 0}
        # (segment, its last pose there, that frame's gyroscope rotation): the next segment's anchor
        self._last: tuple[int, Any, list[float] | None] | None = None
        self.turns: dict[str, int] = {"gyroscope": 0, "gravity": 0, "none": 0}  # how new anchors' rotation was set
        # docs/55: how far the phone moved during a gap, measured but not applied; `guessed` keeps each chained
        # anchor as that guess would have put it, so a merge says which was nearer (metres off: [guess, held])
        self.motion = GapMotion()
        self.guessed: dict[int, Any] = {}
        self.anchor_errors: list[tuple[float, float]] = []
        self._calibration: (
            tuple[float, list[float], asyncio.Future[tuple[float | None, str]], Callable[[int, int], None] | None]
            | None
        ) = None
        self.depth_fn, self.sink = depth_fn, sink
        # docs/55: up to `hz` frames a second are tracked (CPU); depth (GPU) only for the frames that keep their
        # points (segment start, re-join, keyframe) and one a second otherwise; the rest are located without it
        self.period = 1.0 / hz
        self.budget = DepthBudget()
        self.ration_depth = ration_depth  # False: every frame waits for its depth (as before docs/55)
        self.offered = 0  # frames that reached the estimator (the phone's real rate, docs/55)
        self._rate_mark: tuple[float, int, int] = (
            time.monotonic(),
            0,
            0,
        )  # (when, offered, estimated) at the last rates()
        self.tracked_only = 0  # frames located without depth (pose only: guidance, not the map or memory)
        self.keyframe_depth = 0  # depth estimated because the tracker asked for it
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
        self.bridged = 0  # lost frames sent on with a gyroscope pose (docs/39)
        self.last_error: str | None = None
        self.lost_since: float | None = None  # wall time the pose was lost (None while tracking): no stale answers
        # docs/43: on the front camera the back camera is off. The gap is a pause: the next back frame resumes from
        # the gyroscope's turn. `_out`: the last pose sent (in its world), its rotation, world, memory session, up.
        self.paused = False
        self.pauses = 0
        self._out: tuple[Any, list[float] | None, str, str, tuple[float, ...]] | None = None

    def pause(self) -> None:
        """The phone switched to its front camera: no back frames until `paused` is cleared by the next one."""
        if not self.paused:
            self.paused = True
            self.pauses += 1
            self._latest = None  # a back frame from before the switch is stale

    def pose_now(self, rotation: list[float] | None) -> tuple[Any, str, str, tuple[float, ...]] | None:
        """While paused: the last pose sent, turned by what the gyroscope measured since (position held), with its
        world, memory session and up; None before any pose."""
        if self._out is None:
            return None
        pose, before, world, session, up = self._out
        pose = pose.copy()
        if before is not None and rotation is not None:
            pose[:3, :3] = pose[:3, :3] @ camera_turn(before, rotation)
        return pose, world, session, up

    def offer(self, frame: QueuedFrame) -> None:
        self.offered += 1
        if self._latest is not None:
            self.skipped += 1
        self._latest = frame
        self._ready.set()

    @property
    def segment(self) -> int:
        return self.tracker.segment if self.tracker is not None else 0

    def _tell(self, lost: bool, segment: int) -> None:
        state = (lost, segment, self.merges)
        if self.on_tracking is None or state == self._told:
            return
        self._told = state
        try:
            self.on_tracking({"lost": lost, "segment": segment, "segments": len(self.anchors), "merges": self.merges})
        except Exception as e:  # a viewer problem must not stop the estimate
            logger.warning("Telling the map about tracking failed: %r", e)

    def _root(self, segment: int) -> int:
        while self._group.get(segment, segment) != segment:
            segment = self._group[segment]
        return segment

    @property
    def exact(self) -> set[int]:
        """Segments whose anchor is measured (merged into segment 0's group), not a guess across a gap."""
        return {s for s in {*self._group, *self.anchors} if self._root(s) == self._root(0)}

    def anchored(self, session_a: str, session_b: str) -> bool:
        """True when positions stored under these two memory sessions were measured relative to each other (same
        segment, or segments joined by a merge); False when a guessed anchor lies between them."""
        a, b = _segment_of(self.session, session_a), _segment_of(self.session, session_b)
        if a is None or b is None or a == b:
            return True
        return self._root(a) == self._root(b)

    def rates(self) -> tuple[float, float]:
        """Frames a second received and located since the last call (docs/55: the status log line)."""
        now = time.monotonic()
        then, offered, estimated = self._rate_mark
        self._rate_mark = (now, self.offered, self.estimated)
        span = max(1e-6, now - then)
        return round((self.offered - offered) / span, 1), round((self.estimated - estimated) / span, 1)

    def stats(self) -> dict[str, Any]:
        return {
            "offered": self.offered,
            "tracked_only": self.tracked_only,
            "keyframe_depth": self.keyframe_depth,
            "estimated": self.estimated,
            "bridged": self.bridged,
            "pauses": self.pauses,
            "resumes": getattr(self.tracker, "resumes", 0),
            "lost": self.lost,
            "skipped": self.skipped,
            "failed": self.failed,
            "blurred": self.blurred,
            "merges": self.merges,
            "segment": self.segment,
            "joined": sorted(self.joined),
            "chained": sorted(s for s in self.anchors if s not in self.exact),
            "turns": dict(self.turns),
            "anchor_errors": list(self.anchor_errors),
            "lost_for_s": round(time.time() - self.lost_since, 1) if self.lost_since is not None else 0.0,
            "depth_scale": self.depth_scale,
            "calibrated": self.calibrated,
            "held_uncalibrated": self.held,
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
        import numpy as np

        t0 = time.perf_counter()
        if self.paused:  # the first back frame after the front camera (docs/43)
            self.paused = False
            if self.tracker is not None:
                before = self._out[1] if self._out is not None else None
                turn = camera_turn(before, frame.header.rotation) if before and frame.header.rotation else None
                self.tracker.resume(turn)
        depth_raw: bytes | None = None
        depth_header: dict[str, float] | None = None
        fetched: list[tuple[bytes, dict[str, float]]] = []
        now = time.monotonic()
        t1 = time.perf_counter()
        if not self.ration_depth or self.tracker is None or self._calibration is not None or self.budget.periodic(now):
            self.budget.used(now)
            depth_raw, depth_header = await self.depth_fn(frame.jpeg, self.depth_width)
            depth_raw, depth_header = self._scaled(depth_raw, depth_header)
            t1 = time.perf_counter()
            ESTIMATE_SECONDS.labels("depth").observe(t1 - t0)
            track, k = await asyncio.to_thread(self._track, frame, depth_raw, depth_header)
        else:
            track, k = await asyncio.to_thread(self._track, frame, None, None, self._fetcher(frame, fetched), fetched)
            if fetched:
                depth_raw, depth_header = fetched[0]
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
            if self.lost_since is None:
                self.lost_since = time.time()
            self._tell(True, track.segment)
            self._gap(frame.header)
            return self._bridge(frame, k)
        self.lost_since = None
        self._tell(False, track.segment)
        segment = segment_world(self.session, track.segment)
        merged = getattr(track, "merged", None)
        if merged is not None:
            self._merged(merged[0], segment, merged[1], track.segment)
        joined = self.joined.get(segment)
        if self.chain and joined is None:
            gravity = self.ups.setdefault(self.session, GravityUp())
            pose = (
                self._anchor(track, frame.header.rotation, frame.header.gravity, gravity.up, frame.header) @ track.pose
            )
            self.motion.tracked(frame.header.timestamp, pose[:3, 3])
            world, memory_session = self.session, segment  # one world for the whole session
            if frame.header.gravity is not None:
                gravity.add(pose, frame.header.gravity)
            up = gravity.up or UP_IN_FIRST_CAMERA
            self._last = (track.segment, track.pose, frame.header.rotation)
        else:
            gravity = self.ups.setdefault(segment, GravityUp())
            if frame.header.gravity is not None:
                gravity.add(track.pose, frame.header.gravity)
            up = gravity.up or UP_IN_FIRST_CAMERA  # no accelerometer: assume the phone started level
            pose, world, memory_session = track.pose, segment, segment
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
            pose_source="camera" if depth_raw is not None else "track",
        )
        done = replace(frame, header=header, depth=depth_raw)
        self.estimated += 1
        self.tracked_only += depth_raw is None
        self._out = (np.asarray(pose, dtype=np.float64), frame.header.rotation, world, memory_session, tuple(up))
        if not self.calibrated:
            self.held += 1
            return done
        self.sink(done, world, memory_session)
        return done

    def _bridge(self, frame: QueuedFrame, k: Any) -> QueuedFrame | None:
        """While tracking is lost: the last tracked pose turned by what the gyroscope measured since (position held),
        as a `pose_source="gyro"` frame for guidance only, so the arrow keeps turning with the phone and never stops
        (docs/39). None without a gyroscope, a chained session or a tracked pose to start from."""
        import numpy as np

        if not self.chain or self._last is None or frame.header.rotation is None:
            return None
        before, last_pose, last_rotation = self._last
        if last_rotation is None or before not in self.anchors:
            return None
        pose = self.anchors[before] @ last_pose
        pose[:3, :3] = pose[:3, :3] @ camera_turn(last_rotation, frame.header.rotation)
        up = self.ups.get(self.session, GravityUp()).up or UP_IN_FIRST_CAMERA
        header = replace(
            frame.header,
            pose=[float(v) for v in np.asarray(pose).flatten()],
            intrinsics={"fx": k.fx, "fy": k.fy, "cx": k.cx, "cy": k.cy, "width": k.width, "height": k.height},
            jpeg_bytes=len(frame.jpeg),
            up=list(up),
            world=self.session,
            estimated=True,
            pose_source="gyro",
        )
        done = replace(frame, header=header, depth=None)
        self.bridged += 1
        if not self.calibrated:
            self.held += 1
            return done
        self.sink(done, self.session, segment_world(self.session, before))
        return done

    def _gap(self, header: Any) -> None:
        """A frame while tracking is lost (or the new segment's first): its acceleration, turned from camera axes into
        the session's by the last tracked pose and the gyroscope's turn since, moves the gap's guess on (docs/55)."""
        import numpy as np

        if not self.chain or self._last is None or self._last[0] not in self.anchors:
            return
        accel = None
        if header.accel is not None:
            before, last_pose, last_rotation = self._last
            R = (self.anchors[before] @ last_pose)[:3, :3]
            if last_rotation is not None and header.rotation is not None:
                R = R @ camera_turn(last_rotation, header.rotation)
            accel = R @ np.asarray(header.accel, dtype=np.float64)
        self.motion.lost(header.timestamp, accel)

    def _anchor(
        self,
        track: Any,
        rotation: list[float] | None = None,
        gravity: list[float] | None = None,
        up: tuple[float, float, float] | None = None,
        header: Any = None,
    ) -> Any:
        """T_root_segment for this frame's segment. A new segment is anchored where the phone last had a pose, turned
        by what the gyroscope measured since (`rotation` of both frames), else levelled by `gravity` against `up`. The
        gap's guess of how far it moved (`header`'s time and acceleration, docs/55) is logged and kept, not applied."""
        import numpy as np

        anchor = self.anchors.get(track.segment)
        if anchor is not None:
            return anchor
        if self._last is None or self._last[0] not in self.anchors:
            anchor = np.eye(4)  # the session's first pose: the root
        else:
            before, last_pose, last_rotation = self._last
            now = self.anchors[before] @ last_pose  # T_root_cam: where the phone was, facing the same way
            how = "none"
            if last_rotation is not None and rotation is not None:
                now[:3, :3] = now[:3, :3] @ camera_turn(last_rotation, rotation)
                how = "gyroscope"
            elif gravity is not None and up is not None:
                now[:3, :3] = level(now[:3, :3], gravity, up)
                how = "gravity"
            self.turns[how] += 1
            guess = "no time"
            if header is not None:
                self._gap(header)
                offset = self.motion.offset()
                moved = now.copy()
                moved[:3, 3] = moved[:3, 3] + offset
                self.guessed[track.segment] = moved @ np.linalg.inv(track.pose)
                source = "accelerometer" if self.motion.accelerometer else "walking speed"
                guess = f"{float(np.linalg.norm(offset)):.2f} m from the {source}"
            anchor = now @ np.linalg.inv(track.pose)
            self._group.setdefault(track.segment, track.segment)
            logger.info(
                "Colour-only tracking of %s: segment %d chained to segment %d at its last pose"
                " (turn from %s; the gap guess, not applied, would move it %s)",
                self.device,
                track.segment,
                before,
                how,
                guess,
            )
        self.anchors[track.segment] = anchor
        return anchor

    def _merged(self, from_segment: int, into: str, transform: Any, into_segment: int = 0) -> None:
        source = segment_world(self.session, from_segment)
        self.merges += 1
        logger.info("Colour-only tracking of %s: segment %s merged back into %s", self.device, source, into)
        if self.chain and source not in self.joined and into not in self.joined:
            self._exact(from_segment, into_segment, transform)
            return
        gravity = self.ups.get(into)
        up = (gravity.up if gravity is not None else None) or UP_IN_FIRST_CAMERA
        if source in self.joined or into in self.joined or self.on_merge is None:
            return  # relocalised segments are already in another world
        self.on_merge(source, into, transform, up)

    def _exact(self, from_segment: int, into_segment: int, T_into_from: Any) -> None:
        """A merge measured where `from_segment` really sits in `into_segment`: replace its guessed anchor and
        correct what it stored (its poses went out through the guess)."""
        import numpy as np

        guess = self.anchors.get(from_segment)
        into_anchor = self.anchors.get(into_segment)
        if into_anchor is None:
            return
        exact = into_anchor @ T_into_from
        self.anchors[from_segment] = exact
        guessed = self.guessed.pop(from_segment, None)
        self._group.setdefault(from_segment, from_segment)
        self._group.setdefault(into_segment, into_segment)
        self._group[self._root(from_segment)] = self._root(into_segment)
        if guess is None or self.on_correct is None:
            return
        correction = exact @ np.linalg.inv(guess)  # guessed root coordinates -> measured root coordinates
        gravity = self.ups.get(self.session)
        up = (gravity.up if gravity is not None else None) or UP_IN_FIRST_CAMERA
        shift = float(np.linalg.norm(correction[:3, 3]))
        if not np.all(np.isfinite(correction)) or shift > MAX_CORRECTION_M:
            logger.warning(
                "Colour-only tracking of %s: segment %d's merge would move it %.3g m: ignored for what it stored",
                self.device,
                from_segment,
                shift,
            )
            return
        guess_shift = float(np.linalg.norm((exact @ np.linalg.inv(guessed))[:3, 3])) if guessed is not None else None
        if guess_shift is not None:
            self.anchor_errors.append((round(guess_shift, 3), round(shift, 3)))
        logger.info(
            "Colour-only tracking of %s: segment %d's anchor corrected by %.2f m (%s)",
            self.device,
            from_segment,
            shift,
            f"the gap guess would have been off by {guess_shift:.2f} m" if guess_shift is not None else "no gap guess",
        )
        self.on_correct(segment_world(self.session, from_segment), self.session, correction, up)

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
                    self.calibrated = True  # docs/57: from now on its frames are kept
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

    def _fetcher(
        self, frame: QueuedFrame, fetched: list[tuple[bytes, dict[str, float]]]
    ) -> Callable[[bytes, int], tuple[bytes, dict[str, float]] | None]:
        """Depth for a frame the tracker keeps (docs/55), asked from the tracker's thread: the event loop stays free
        while the worker estimates it. Kept in `fetched` so the frame carries it on to the map and memory."""
        loop = asyncio.get_running_loop()

        def fetch(jpeg: bytes, width: int) -> tuple[bytes, dict[str, float]] | None:
            if not fetched:

                async def estimate() -> tuple[bytes, dict[str, float]]:
                    return await self.depth_fn(jpeg, width)

                raw, header = asyncio.run_coroutine_threadsafe(estimate(), loop).result(timeout=10.0)
                fetched.append(self._scaled(raw, header))
                self.keyframe_depth += 1
                self.budget.used(time.monotonic())
            return fetched[0]

        return fetch

    def _track(
        self,
        frame: QueuedFrame,
        depth_raw: bytes | None,
        depth_header: dict[str, float] | None,
        fetch: Callable[[bytes, int], tuple[bytes, dict[str, float]] | None] | None = None,
        fetched: list[tuple[bytes, dict[str, float]]] | None = None,
    ) -> tuple[Track, Any]:
        """Locate one frame. With `depth_raw` it is used as before; without, the tracker asks for it (`fetch`) only
        when it keeps this frame's points: a segment start, a re-join or a new keyframe (docs/55)."""
        import numpy as np

        rgb = decode_colour(frame.jpeg)
        k = colour_intrinsics(frame.header.intrinsics, rgb.shape[1], rgb.shape[0], self.hfov_deg)
        size = small_size(rgb.shape[1], rgb.shape[0], self.depth_width)
        if self.tracker is None or (self.tracker.intrinsics.width, self.tracker.intrinsics.height) != (
            k.width,
            k.height,
        ):
            self.tracker = self.tracker_factory(k)  # features on the full colour image, depth read at its own size

        def metres(raw: bytes, header: dict[str, float]) -> Any:
            w, h = int(header["width"]), int(header["height"])
            if (w, h) != size:
                raise ValueError("depth size does not match the colour image")
            return np.frombuffer(raw, "<u2").reshape(h, w).astype(np.float32) * float(header["scale"])

        if depth_raw is not None and depth_header is not None:
            return self.tracker.track(rgb, metres(depth_raw, depth_header), frame.header.timestamp), k

        def source(need: str) -> Any:
            if DepthBudget.allows(need) and fetch is not None:
                got = fetch(frame.jpeg, self.depth_width)
                return None if got is None else metres(*got)
            if fetched:  # already fetched for this frame (it started a segment): use it for the rest too
                return metres(*fetched[0])
            return None  # the previous-frame candidate: only when depth is at hand

        return self.tracker.track(rgb, source, frame.header.timestamp), k
