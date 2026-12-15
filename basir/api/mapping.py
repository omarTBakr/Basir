"""Live map: fuse each phone's posed RGB-D keyframes into a voxel map and stream the new voxels to browsers.

Fusion runs in a thread per phone, off the ingest path; only the newest waiting frame is
fused (latest wins), and only when the camera moved >= MAP_KEYFRAME_M or turned >= MAP_KEYFRAME_DEG.
A map lives until it has had no frames and no browsers for MAP_IDLE_TTL_S; at most
MAP_MAX_SESSIONS maps are kept.

Browser socket `/ws/map/{device_id}` (Console listener only; invalid ids are closed with 1008).
Server -> browser:

    text   {"type": "meta", "voxels", "keyframes", "voxel_m", "trail": [[x, y, z], ...]}   on connect
    binary b"P" + u32 n + float32 xyz * n + uint8 rgb * n                                     points
    text   {"type": "stats", "voxels", "keyframes", "camera": [x, y, z], "fuse_ms"}           per keyframe
    text   {"type": "reset"}                                                                  map cleared
    text   {"type": "marker", "label", "xyz": [x, y, z], "seen", "at"}                        an Ask answer's object

The first `P` messages after `meta` are the whole map; later ones are only the new voxels.

**Worlds.** A map is in one world (coordinate frame). A new connection's world replaces the map at once. A colour-only
phone that loses tracking starts a new segment (world `<session>.sN`) and often merges back into the earlier one a
few seconds later; each segment is fused into its own map in the background, and the view switches to it only once it
has `MAP_SWITCH_KEYFRAMES` keyframes (or already had a map), so a short loss no longer wipes what is on screen. A switch
is sent as `reset`, `meta` and the new world's points.

**Pacing.** `up` is sent only when it turned by `UP_RESEND_DEG` and at most every `UP_RESEND_S`. A viewer whose queue
is full loses queued text (stats, up) first; only when points themselves overflow is it told to `resync`.
"""

from __future__ import annotations

import asyncio
from contextlib import suppress
from dataclasses import dataclass, field
import json
import logging
from pathlib import Path
import re
import tempfile
import time
from typing import Any

from fastapi import APIRouter, HTTPException, Request, Response, WebSocket, WebSocketDisconnect
import numpy as np

from basir.api.framebus import QueuedFrame
from basir.api.metrics import KEYFRAMES_FUSED, MAP_UPDATE_SECONDS, MAP_VOXELS, VIEWERS
from basir.api.protocol import valid_device_id
from basir.api.rgbd import decode_colour, pack_points
from basir.core.geometry import depth_to_points, transform_points
from basir.core.types import CameraIntrinsics
from basir.ingest.phone_frame import depth_metres
from basir.memory.store import session_root
from basir.spatial.live_map import KeyframeGate, VoxelMap
from utilities.config import Settings

logger = logging.getLogger("basir.mapping")

MIN_DEPTH_M, MAX_DEPTH_M = 0.2, 4.0
MAX_ESTIMATED_DEPTH_M = 3.5  # estimated (colour-only) depth gets unreliable further away
EDGE_RELATIVE = 0.04  # a pixel whose 4 neighbours differ by more than this share of its depth is on an edge
TARGET_COLUMNS = 160  # pixel stride is chosen so about this many columns are fused per keyframe
SNAPSHOT_CHUNK = 200_000  # points per binary message when sending the whole map
SUBSCRIBER_QUEUE = 256
UP_RESEND_DEG, UP_RESEND_S = 2.0, 2.0
MAX_BACKGROUND_WORLDS = 6  # per phone: segments fused off screen (the smallest go first, never the largest)
SAVED_CLOUD_MAX_POINTS = 600_000
MAX_MARKERS = 10  # per map: the latest found objects
MARKER_TTL_S = 300.0
CAMERA_EVERY_S = 0.5  # the phone's position goes to viewers this often, keyframe or not
ESTIMATED_MIN_OBS = 1  # estimated depth rarely hits a 2 cm voxel twice: a colour-only phone's map shows every hit
MAP_EXPERIMENT = "console-live-map"
REBUILD_EXPERIMENT = "map-rebuild"  # basir.pipelines.map_rebuild (docs/54)
CLOUD_EXPERIMENTS = ("phase0-pointcloud", MAP_EXPERIMENT, REBUILD_EXPERIMENT)
POLICY_VIOLATION, TRY_AGAIN_LATER = 1008, 1013  # WebSocket close codes

router = APIRouter()


def smooth_surfaces(depth_m: np.ndarray, relative: float = EDGE_RELATIVE) -> np.ndarray:
    """True where a pixel and its 4 neighbours lie on one surface: depth edges smear into "flying pixels" between
    the near and the far side (worse with smoothed or estimated depth), so those are left out of the map."""
    d = np.pad(depth_m, 1, mode="edge")
    centre = d[1:-1, 1:-1]
    keep = centre > 0
    for n in (d[:-2, 1:-1], d[2:, 1:-1], d[1:-1, :-2], d[1:-1, 2:]):
        keep &= (n > 0) & (np.abs(n - centre) <= relative * centre)
    return keep


def frame_points(frame: QueuedFrame) -> tuple[np.ndarray, np.ndarray]:
    """World points and colours of one posed RGB-D frame: depth-image resolution, edges dropped, colour read from
    the full-resolution picture at each depth pixel."""
    header = frame.header
    if frame.depth is None or header.pose is None or header.intrinsics is None or header.depth is None:
        raise ValueError("frame needs depth, pose and intrinsics")
    w, h = int(header.depth["width"]), int(header.depth["height"])
    depth_m = depth_metres(frame.depth, w, h, float(header.depth["scale"]))
    depth_m = np.where(smooth_surfaces(depth_m), depth_m, 0.0)
    k = header.intrinsics
    colour_k = CameraIntrinsics(k["fx"], k["fy"], k["cx"], k["cy"], int(k["width"]), int(k["height"]))
    stride = max(1, round(w / TARGET_COLUMNS))
    far = MAX_ESTIMATED_DEPTH_M if header.estimated else MAX_DEPTH_M
    points, rows, cols = depth_to_points(depth_m, colour_k.scaled(w, h).K, stride, MIN_DEPTH_M, far)
    rgb = decode_colour(frame.jpeg)
    sy, sx = rgb.shape[0] / h, rgb.shape[1] / w
    r = np.clip(((rows + 0.5) * sy).astype(int), 0, rgb.shape[0] - 1)
    c = np.clip(((cols + 0.5) * sx).astype(int), 0, rgb.shape[1] - 1)
    pose = np.asarray(header.pose, dtype=np.float64).reshape(4, 4)
    return transform_points(pose, points), rgb[r, c]


@dataclass
class WorldMap:
    """One world's map of a phone, kept off screen while another world is shown."""

    vmap: VoxelMap
    gate: KeyframeGate
    trail: list[list[float]] = field(default_factory=list)
    keyframes: int = 0


def _drop_text(queue: asyncio.Queue[bytes | str]) -> bool:
    """Make room in a full viewer queue by dropping its queued text (stats, up); False if it holds only points."""
    kept = [m for m in _drain(queue) if isinstance(m, bytes)]
    for m in kept:
        queue.put_nowait(m)
    return not queue.full()


def _drain(queue: asyncio.Queue[bytes | str]) -> list[bytes | str]:
    items = []
    while not queue.empty():
        items.append(queue.get_nowait())
    return items


def _angle_deg(a: list[float], b: list[float]) -> float:
    u, v = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    c = float(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-12))
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def _trim(background: dict[str, WorldMap], keep: int = MAX_BACKGROUND_WORLDS) -> None:
    """Drop the smallest background worlds beyond `keep`; the largest one is never dropped."""
    while len(background) > keep:
        largest = max(background, key=lambda w: background[w].vmap.shown_count())
        smallest = min((w for w in background if w != largest), key=lambda w: background[w].vmap.shown_count())
        background.pop(smallest)


def _moved_trail(trail: list[list[float]], transform: np.ndarray) -> list[list[float]]:
    if not trail:
        return []
    xyz = np.asarray(trail, dtype=np.float64) @ transform[:3, :3].T + transform[:3, 3]
    return [[round(float(v), 4) for v in p] for p in xyz]


@dataclass
class MapSession:
    """One phone's live map and the browsers watching it.

    `lock` serialises everything that reads or replaces `vmap`: a fuse step and its broadcast,
    reset, save and a browser's snapshot, so a reset never lands in the middle of a fuse step.
    """

    device: str
    vmap: VoxelMap
    gate: KeyframeGate
    trail: list[list[float]] = field(default_factory=list)
    keyframes: int = 0
    fuse_ms: float = 0.0
    pending: QueuedFrame | None = None
    wake: asyncio.Event = field(default_factory=asyncio.Event)
    subscribers: set[asyncio.Queue[bytes | str]] = field(default_factory=set)
    task: asyncio.Task[None] | None = None
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    last_active: float = field(default_factory=time.monotonic)  # last frame, or last browser leaving
    markers: list[dict[str, Any]] = field(default_factory=list)
    world: str | None = None  # the world (phone session) the map on screen is in
    pending_world: str | None = None
    background: dict[str, WorldMap] = field(default_factory=dict)  # other worlds of this phone, fused off screen
    up: list[float] | None = None  # the world's up axis (from the frames), so viewers can stand the map upright
    up_sent: tuple[list[float], float] | None = None  # the last up broadcast and when
    merges: list[tuple[str, str, np.ndarray]] = field(default_factory=list)  # (from, into, T_into_from), queued
    # a colour-only phone's chained segments (memory session -> its own voxels), so a merge that corrects one
    # segment's guessed anchor can move its points instead of leaving them doubled (docs/32)
    parts: dict[str, VoxelMap] = field(default_factory=dict)
    corrections: list[tuple[str, np.ndarray]] = field(default_factory=list)  # (memory session, correction), queued
    pending_part: str | None = None
    camera_sent: float = 0.0  # when the camera position was last sent outside a keyframe
    tracking: dict[str, Any] = field(default_factory=dict)  # the colour-only tracker's state, for viewers
    # docs/55: a colour-only phone (estimated depth): every map of it, shown, background or part, shows what one
    # keyframe saw. Set once and kept, also across a reconnect (a new world) and a reset.
    estimated: bool = False

    def live_markers(self, now: float | None = None) -> list[dict[str, Any]]:
        now = time.time() if now is None else now
        self.markers = [m for m in self.markers if now - m["at"] < MARKER_TTL_S][-MAX_MARKERS:]
        return self.markers

    def meta(self) -> dict[str, Any]:
        return {
            "type": "meta",
            "device": self.device,
            "voxels": len(self.vmap),
            "keyframes": self.keyframes,
            "voxel_m": self.vmap.voxel,
            "voxels_shown": len(self.vmap.shown()),
            "up": self.up,
            "trail": self.trail,
            "markers": self.live_markers(),
            "tracking": self.tracking,
        }

    def broadcast(self, message: bytes | str) -> None:
        for queue in list(self.subscribers):
            try:
                queue.put_nowait(message)
            except asyncio.QueueFull:
                if isinstance(message, str) or not _drop_text(queue):
                    if isinstance(message, str):
                        continue  # a slow browser loses a stats / up line, never points
                    while not queue.empty():  # points overflow: reconnect for a fresh snapshot
                        queue.get_nowait()
                    queue.put_nowait(json.dumps({"type": "resync"}))
                    continue
                queue.put_nowait(message)

    def send_up(self, up: list[float], now: float) -> None:
        """Keep the latest up; tell viewers only when it turned enough, and not too often."""
        self.up = up
        if self.up_sent is not None:
            last, at = self.up_sent
            if _angle_deg(last, up) < UP_RESEND_DEG or now - at < UP_RESEND_S:
                return
        self.up_sent = (up, now)
        self.broadcast(json.dumps({"type": "up", "up": up}))

    def idle_for(self, now: float) -> float:
        """Seconds without frames and without browsers (0 while a browser watches)."""
        return 0.0 if self.subscribers else now - self.last_active


class MapManager:
    """Live maps for every phone that sends posed RGB-D frames.

    A session is evicted (fuse task cancelled, map freed) once it has had no frames and no
    browsers for `map_idle_ttl_s`, e.g. that long after its phone disconnected. At most
    `map_max_sessions` are kept: the longest-idle unwatched one makes room for a new phone.
    """

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.sessions: dict[str, MapSession] = {}
        self._janitor: asyncio.Task[None] | None = None

    def session(self, device: str) -> MapSession | None:
        """The device's session, created if needed; None for an invalid id or when every slot is watched."""
        if not valid_device_id(device):
            return None
        if device not in self.sessions:
            self.evict_idle()
            if len(self.sessions) >= self.settings.map_max_sessions and not self._evict_one():
                logger.warning("No room for a live map for %s (%d sessions)", device, len(self.sessions))
                return None
            s = self.settings
            self.sessions[device] = MapSession(
                device,
                VoxelMap(s.map_voxel_m, s.map_max_points, s.map_min_obs),
                KeyframeGate(s.map_keyframe_m, s.map_keyframe_deg),
            )
            self._start_janitor()
        return self.sessions[device]

    def submit(self, frame: QueuedFrame, world: str | None = None, part: str | None = None) -> None:
        """Offer a frame for fusion; frames without depth, pose or intrinsics are ignored.

        `world`: the frame's coordinate frame (its phone session, or a tracking segment of it). A frame from another
        world than the map's starts the map again, so two sessions' points never share one map.
        `part`: the colour-only tracking segment (memory session) the frame belongs to, when it differs from `world`:
        its points are also kept apart, so `correct` can move them. Every frame's camera position goes to viewers
        (at most every `CAMERA_EVERY_S`), not only a fused keyframe's, so the marker follows the phone."""
        header = frame.header
        if frame.depth is None or header.pose is None or header.intrinsics is None:
            return
        session = self.session(frame.device)
        if session is None:
            return
        if world is not None and session.world is None:
            session.world = world
        up = [float(v) for v in header.up] if header.up is not None else [0.0, 1.0, 0.0]  # absent = WebXR
        if world is None or world == session.world:
            session.send_up(up, time.monotonic())
        if header.estimated and not session.estimated:
            # estimated depth: show what one keyframe saw, the map grows live. Before docs/55 only the session's first
            # map got this: after a reconnect (a new world) the 2026-12-15 13:28 walk showed 107 k of 1.2 M voxels.
            session.estimated = True
            for vmap in (session.vmap, *(w.vmap for w in session.background.values()), *session.parts.values()):
                vmap.min_obs = ESTIMATED_MIN_OBS
        now = time.monotonic()
        if (world is None or world == session.world) and now - session.camera_sent >= CAMERA_EVERY_S:
            session.camera_sent = now
            camera = [round(float(header.pose[i]), 4) for i in (3, 7, 11)]
            session.broadcast(json.dumps({"type": "camera", "camera": camera}))
        session.pending, session.pending_world, session.pending_part = frame, world, part
        session.last_active = time.monotonic()
        session.wake.set()
        if session.task is None or session.task.done():
            session.task = asyncio.create_task(self._fuse_loop(session))

    def add_marker(self, device: str, label: str, xyz: list[float], seen: str) -> bool:
        """Show a found object in `device`'s map (its world); False if that phone has no live map."""
        session = self.sessions.get(device)
        if session is None:
            return False
        marker = {
            "type": "marker",
            "label": label[:60],
            "xyz": [float(v) for v in xyz],
            "seen": seen,
            "at": time.time(),
        }
        session.markers.append(marker)
        session.live_markers()
        session.broadcast(json.dumps(marker))
        return True

    def merge(self, device: str, source: str, into: str, transform: np.ndarray) -> None:
        """Tracking segment `source` merged back into world `into` (docs/09): fold its points in, moved by the 4x4
        `transform` (into-from-source). Queued, so it lands before the next frame, which is already in `into`."""
        session = self.sessions.get(device)
        if session is None or source == into:
            return
        session.merges.append((source, into, np.asarray(transform, dtype=np.float64)))
        session.wake.set()
        if session.task is None or session.task.done():
            session.task = asyncio.create_task(self._fuse_loop(session))

    def correct(self, device: str, part: str, correction: np.ndarray) -> None:
        """A chained segment's guessed anchor was measured by a merge: move the points it fused by `correction`
        (guessed -> measured session coordinates) and send viewers the corrected map."""
        session = self.sessions.get(device)
        if session is None or part not in session.parts:
            return
        session.corrections.append((part, np.asarray(correction, dtype=np.float64)))
        session.wake.set()
        if session.task is None or session.task.done():
            session.task = asyncio.create_task(self._fuse_loop(session))

    def tracking(self, device: str, state: dict[str, Any]) -> None:
        """The colour-only tracker's state changed (lost, a new segment, a merge): tell viewers."""
        session = self.sessions.get(device)
        if session is None:
            return
        session.tracking = state
        session.broadcast(json.dumps({"type": "tracking", **state}))

    def disconnected(self, device: str) -> None:
        """The phone left: its map stays for `map_idle_ttl_s` (so it can still be saved), then is evicted."""
        if (session := self.sessions.get(device)) is not None:
            session.last_active = time.monotonic()

    def evict_idle(self, now: float | None = None) -> list[str]:
        """Evict every session idle for longer than `map_idle_ttl_s`; return their device ids."""
        now = time.monotonic() if now is None else now
        ttl = self.settings.map_idle_ttl_s
        stale = [d for d, s in self.sessions.items() if s.idle_for(now) > ttl]
        for device in stale:
            self._evict(device)
        return stale

    def _evict_one(self) -> bool:
        """Make room: evict the longest-idle session nobody watches."""
        unwatched = [s for s in self.sessions.values() if not s.subscribers]
        if not unwatched:
            return False
        self._evict(min(unwatched, key=lambda s: s.last_active).device)
        return True

    def _evict(self, device: str) -> None:
        session = self.sessions.pop(device)
        if session.task is not None:
            session.task.cancel()
        with suppress(KeyError):
            MAP_VOXELS.remove(device)
        logger.info("Evicted the live map of %s (%d voxels)", device, len(session.vmap))

    def _start_janitor(self) -> None:
        if self._janitor is not None and not self._janitor.done():
            return
        try:
            self._janitor = asyncio.get_running_loop().create_task(self._sweep())
        except RuntimeError:  # no running loop (a direct call): idle maps are swept on the next create
            self._janitor = None

    async def _sweep(self) -> None:
        period = max(1.0, min(60.0, self.settings.map_idle_ttl_s / 4))
        while self.sessions:
            await asyncio.sleep(period)
            self.evict_idle()

    async def _fuse_loop(self, session: MapSession) -> None:
        while True:
            await session.wake.wait()
            session.wake.clear()
            if session.merges:
                async with session.lock:
                    merges, session.merges = session.merges, []
                    for source, into, transform in merges:
                        await asyncio.to_thread(self._merge, session, source, into, transform)
            if session.corrections:
                async with session.lock:
                    corrections, session.corrections = session.corrections, []
                    await asyncio.to_thread(self._correct, session, corrections)
            frame, session.pending = session.pending, None
            world, part = session.pending_world, session.pending_part
            if frame is None:
                continue
            async with session.lock:
                if world is None or world == session.world:
                    await self._fuse_step(session, frame, part)
                elif session.world is not None and session_root(world) != session_root(session.world):
                    self._switch(session, world, WorldMap(*self._empty(session)))  # a new connection: start again now
                    await self._fuse_step(session, frame)
                else:
                    await self._fuse_background(session, frame, world)

    def _empty(self, session: MapSession | None = None) -> tuple[VoxelMap, KeyframeGate]:
        s = self.settings
        min_obs = ESTIMATED_MIN_OBS if session is not None and session.estimated else s.map_min_obs
        return VoxelMap(s.map_voxel_m, s.map_max_points, min_obs), KeyframeGate(s.map_keyframe_m, s.map_keyframe_deg)

    async def _fuse_background(self, session: MapSession, frame: QueuedFrame, world: str) -> None:
        """Fuse a frame of another tracking segment off screen; show that world once it has enough keyframes."""
        other = session.background.pop(world, None) or WorldMap(*self._empty(session))
        session.background[world] = other  # most recent last
        _trim(session.background)
        if world not in session.background:  # it was the smallest: it comes back with its next frame
            session.background[world] = other
        if frame.header.pose is None:
            return
        pose = np.asarray(frame.header.pose).reshape(4, 4)
        if other.gate.accept(pose):
            try:
                await asyncio.to_thread(self._fuse, other.vmap, frame)
            except Exception:
                logger.exception("Fusing a keyframe from %s failed", session.device)
                return
            other.keyframes += 1
            other.trail.append([round(float(v), 4) for v in pose[:3, 3]])
        # the screen moves to this segment only once it shows more than the map on screen: a short segment after a
        # tracking loss builds off screen and usually merges back, instead of blanking the view for a fragment
        if (
            other.keyframes >= self.settings.map_switch_keyframes
            and other.vmap.shown_count() > session.vmap.shown_count()
            and world in session.background
        ):
            self._switch(session, world, session.background.pop(world))
            if frame.header.up is not None:
                session.send_up([float(v) for v in frame.header.up], time.monotonic())

    def _switch(self, session: MapSession, world: str, shown: WorldMap) -> None:
        """Show `world`: the current map goes to the background, viewers get reset + meta + the new map's points."""
        if session.world is None:
            pass  # the shown map was merged into `world`: nothing to keep
        elif session_root(world) == session_root(session.world):
            session.background[session.world] = WorldMap(session.vmap, session.gate, session.trail, session.keyframes)
            _trim(session.background)
        else:
            session.background.clear()
            session.parts.clear()
        session.world = world
        session.vmap, session.gate, session.trail, session.keyframes = (
            shown.vmap,
            shown.gate,
            shown.trail,
            shown.keyframes,
        )
        session.markers.clear()
        MAP_VOXELS.labels(session.device).set(len(session.vmap))
        session.broadcast(json.dumps({"type": "reset"}))
        session.broadcast(json.dumps(session.meta()))
        xyz, rgb = session.vmap.points()
        for start in range(0, len(xyz), SNAPSHOT_CHUNK):
            session.broadcast(pack_points(xyz[start : start + SNAPSHOT_CHUNK], rgb[start : start + SNAPSHOT_CHUNK]))

    def _merge(self, session: MapSession, source: str, into: str, transform: np.ndarray) -> None:
        """Fold world `source` into world `into` (runs in a thread under `session.lock`).

        Shown `into` absorbs a background `source`: viewers get only the voxels that became visible. A shown `source`
        goes into `into` (from the background, or a new map if it was dropped) and the merged map is shown."""
        if source == session.world:
            src = WorldMap(session.vmap, session.gate, session.trail, session.keyframes)
        elif source in session.background:
            src = session.background.pop(source)
        else:
            return
        if into == session.world:
            shown = session.vmap.absorb(src.vmap, transform)
            session.trail.extend(_moved_trail(src.trail, transform))
            session.keyframes += src.keyframes
            MAP_VOXELS.labels(session.device).set(len(session.vmap))
            if len(shown):
                xyz, rgb = session.vmap.points(shown)
                for start in range(0, len(xyz), SNAPSHOT_CHUNK):
                    session.broadcast(
                        pack_points(xyz[start : start + SNAPSHOT_CHUNK], rgb[start : start + SNAPSHOT_CHUNK])
                    )
            session.broadcast(json.dumps(session.meta()))
            logger.info("Live map of %s: %s folded into %s (%d voxels shown)", session.device, source, into, len(shown))
            return
        dst = session.background.pop(into, None) or WorldMap(*self._empty(session))
        dst.vmap.absorb(src.vmap, transform)
        dst.trail = dst.trail + _moved_trail(src.trail, transform)
        dst.keyframes += src.keyframes
        if src.gate.last is not None:
            dst.gate.last = transform @ src.gate.last
        if source != session.world:  # a background segment into another background one
            session.background[into] = dst
            return
        session.world = None  # nothing to keep: the shown map is part of `into` now
        self._switch(session, into, dst)
        logger.info("Live map of %s: %s merged into %s, shown", session.device, source, into)

    def _correct(self, session: MapSession, corrections: list[tuple[str, np.ndarray]]) -> None:
        """Move corrected segments' voxels and rebuild the shown map from the segments (runs in a thread under
        `session.lock`); viewers get reset + meta + the whole corrected map."""
        for part, correction in corrections:
            old = session.parts.get(part)
            if old is None:
                continue
            moved = VoxelMap(old.voxel, old.max_points, old.min_obs)
            moved.absorb(old, correction)
            session.parts[part] = moved
        rebuilt = VoxelMap(session.vmap.voxel, session.vmap.max_points, session.vmap.min_obs)
        for vmap in session.parts.values():
            rebuilt.absorb(vmap, np.eye(4))
        session.vmap = rebuilt
        MAP_VOXELS.labels(session.device).set(len(session.vmap))
        session.broadcast(json.dumps({"type": "reset"}))
        session.broadcast(json.dumps(session.meta()))
        xyz, rgb = session.vmap.points()
        for start in range(0, len(xyz), SNAPSHOT_CHUNK):
            session.broadcast(pack_points(xyz[start : start + SNAPSHOT_CHUNK], rgb[start : start + SNAPSHOT_CHUNK]))
        logger.info("Live map of %s: %d segment(s) corrected by a merge, map rebuilt", session.device, len(corrections))

    async def _fuse_step(self, session: MapSession, frame: QueuedFrame, part: str | None = None) -> None:
        """Gate, fuse (in a thread) and broadcast one frame; the caller holds `session.lock`."""
        if frame.header.pose is None:
            return
        pose = np.asarray(frame.header.pose).reshape(4, 4)
        if not session.gate.accept(pose):
            return
        started = time.perf_counter()
        try:
            xyz, rgb = await asyncio.to_thread(self._fuse, session.vmap, frame)
            if part is not None:
                kept = session.parts.get(part)
                if kept is None:
                    kept = VoxelMap(session.vmap.voxel, session.vmap.max_points, session.vmap.min_obs)
                    session.parts[part] = kept
                await asyncio.to_thread(self._fuse, kept, frame)
        except Exception:
            logger.exception("Fusing a keyframe from %s failed", session.device)
            return
        seconds = time.perf_counter() - started
        session.keyframes += 1
        session.fuse_ms = round(seconds * 1000, 1)
        camera = [round(float(v), 4) for v in pose[:3, 3]]
        session.trail.append(camera)
        MAP_UPDATE_SECONDS.observe(seconds)
        KEYFRAMES_FUSED.labels(session.device).inc()
        MAP_VOXELS.labels(session.device).set(len(session.vmap))
        if len(xyz):
            session.broadcast(pack_points(xyz, rgb))
        session.broadcast(
            json.dumps(
                {
                    "type": "stats",
                    "voxels": len(session.vmap),
                    "keyframes": session.keyframes,
                    "camera": camera,
                    "fuse_ms": session.fuse_ms,
                }
            )
        )

    @staticmethod
    def _fuse(vmap: VoxelMap, frame: QueuedFrame) -> tuple[np.ndarray, np.ndarray]:
        """Runs in a thread on one fixed `vmap` (the caller holds the session lock, so reset cannot swap it)."""
        points, colours = frame_points(frame)
        return vmap.points(vmap.insert(points, colours))

    async def reset(self, device: str) -> bool:
        """Clear a phone's map (waits for a running fuse step to finish); False if there is none."""
        session = self.sessions.get(device)
        if session is None:
            return False
        async with session.lock:
            self._clear(session)
        return True

    def _clear(self, session: MapSession) -> None:
        """Empty the map, trail and markers and tell the viewers; the caller holds `session.lock`."""
        session.vmap, session.gate = self._empty(session)
        session.background.clear()
        session.parts.clear()
        session.trail.clear()
        session.markers.clear()
        session.keyframes = 0
        MAP_VOXELS.labels(session.device).set(0)
        session.broadcast(json.dumps({"type": "reset"}))

    async def save(self, device: str) -> dict[str, Any]:
        """Write the map (.ply) and camera trail (.csv) and log them as an MLflow run (blocking work in a thread)."""
        session = self.sessions.get(device)
        if session is None:
            raise ValueError(f"no live map for {device}")
        async with session.lock:
            return await asyncio.to_thread(self._save, session)

    def _save(self, session: MapSession) -> dict[str, Any]:
        import open3d as o3d

        from utilities.experiment import log_artifact, log_metrics, log_params, start_run

        device = session.device
        if not len(session.vmap):
            raise ValueError(f"no live map for {device}")
        xyz, rgb = session.vmap.points()
        stamp = time.strftime("%Y%m%d-%H%M%S")
        s = self.settings
        out_dir: Path = s.live_map_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        ply, csv = out_dir / f"{device}-{stamp}.ply", out_dir / f"{device}-{stamp}.trajectory.csv"
        cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(xyz.astype(np.float64)))
        cloud.colors = o3d.utility.Vector3dVector(rgb.astype(np.float64) / 255)
        o3d.io.write_point_cloud(ply, cloud)
        np.savetxt(csv, np.array(session.trail).reshape(-1, 3), delimiter=",", header="x,y,z", comments="", fmt="%.4f")
        # The app's own settings, not the global ones: a Console built with explicit Settings logs to its store.
        with start_run(MAP_EXPERIMENT, run_name=f"{device}-{stamp}", tags={"device": device}, settings=s) as run_id:
            log_params({"voxel_m": s.map_voxel_m, "keyframe_m": s.map_keyframe_m, "keyframe_deg": s.map_keyframe_deg})
            log_metrics({"voxels": len(session.vmap), "keyframes": session.keyframes})
            log_artifact(ply)
            log_artifact(csv)
        return {"ply": str(ply), "run_id": run_id, "voxels": len(session.vmap)}

    async def stop(self) -> None:
        tasks = [s.task for s in self.sessions.values() if s.task is not None]
        if self._janitor is not None:
            tasks.append(self._janitor)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


def _maps(request: Request | WebSocket) -> MapManager:
    return request.app.state.ingest.maps


def _check_device(device_id: str) -> None:
    if not valid_device_id(device_id):
        raise HTTPException(404, "invalid device id")


MESH_FILE = "mesh.ply"  # the rebuild's solid room next to its cloud (docs/57)
RUN_ID = re.compile(r"[0-9a-f]{32}")


@router.websocket("/ws/map/{device_id}")
async def map_socket(websocket: WebSocket, device_id: str) -> None:
    """Send the whole map, then new voxels and stats as keyframes are fused."""
    if not valid_device_id(device_id):
        await websocket.close(POLICY_VIOLATION, "invalid device id")
        return
    session = _maps(websocket).session(device_id)
    if session is None:
        await websocket.close(TRY_AGAIN_LATER, "too many live maps")
        return
    queue: asyncio.Queue[bytes | str] = asyncio.Queue(SUBSCRIBER_QUEUE)
    await websocket.accept()
    VIEWERS.labels("map").inc()
    async with session.lock:  # snapshot and subscribe at once: no fuse step is missed or sent twice
        meta = session.meta()
        xyz, rgb = session.vmap.points()
        session.subscribers.add(queue)
    closed: asyncio.Task[None] | None = None
    try:
        await websocket.send_text(json.dumps(meta))
        for start in range(0, len(xyz), SNAPSHOT_CHUNK):
            await websocket.send_bytes(
                pack_points(xyz[start : start + SNAPSHOT_CHUNK], rgb[start : start + SNAPSHOT_CHUNK])
            )
        closed = asyncio.create_task(_wait_closed(websocket))
        while True:
            getter = asyncio.create_task(queue.get())
            done, _ = await asyncio.wait({getter, closed}, return_when=asyncio.FIRST_COMPLETED)
            if closed in done:
                getter.cancel()
                return
            message = getter.result()
            if isinstance(message, bytes):
                await websocket.send_bytes(message)
            else:
                await websocket.send_text(message)
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        if closed is not None:
            closed.cancel()
        session.subscribers.discard(queue)
        session.last_active = time.monotonic()
        VIEWERS.labels("map").dec()


async def _wait_closed(websocket: WebSocket) -> None:
    """Return when the browser disconnects (it sends nothing else on this socket)."""
    while (await websocket.receive())["type"] != "websocket.disconnect":
        pass


@router.get("/api/map/sessions")
async def map_sessions(request: Request) -> list[dict[str, Any]]:
    return [
        {"device": s.device, "voxels": len(s.vmap), "keyframes": s.keyframes, "fuse_ms": s.fuse_ms}
        for s in _maps(request).sessions.values()
    ]


@router.post("/api/map/{device_id}/reset")
async def map_reset(request: Request, device_id: str) -> dict[str, bool]:
    _check_device(device_id)
    return {"reset": await _maps(request).reset(device_id)}


@router.post("/api/map/{device_id}/save")
async def map_save(request: Request, device_id: str) -> dict[str, Any]:
    _check_device(device_id)
    try:
        return await _maps(request).save(device_id)
    except ValueError as e:
        raise HTTPException(404, str(e)) from e


@router.get("/api/map/runs")
async def map_runs(request: Request) -> list[dict[str, Any]]:
    """Recent MLflow runs of the point-cloud experiments (their .ply can be opened in the 3D map)."""
    return await asyncio.to_thread(_list_cloud_runs, request.app.state.settings.mlflow_uri)


@router.get("/api/map/runs/{run_id}/cloud")
async def map_run_cloud(request: Request, run_id: str) -> Response:
    """A saved run's first .ply artifact as one binary points message (voxel-limited)."""
    try:
        body = await asyncio.to_thread(_load_run_cloud, request.app.state.settings.mlflow_uri, run_id)
    except (FileNotFoundError, ValueError) as e:
        raise HTTPException(404, str(e)) from e
    return Response(body, media_type="application/octet-stream")


@router.get("/api/map/runs/{run_id}/mesh")
async def map_run_mesh(request: Request, run_id: str) -> Response:
    """A saved run's solid room (docs/57): its `mesh.ply` as is (binary PLY with vertex colours), for PLYLoader."""
    if not RUN_ID.fullmatch(run_id):
        raise HTTPException(404, "invalid run id")
    try:
        body = await asyncio.to_thread(_load_run_mesh, request.app.state.settings.mlflow_uri, run_id)
    except (FileNotFoundError, OSError) as e:
        raise HTTPException(404, f"run {run_id} has no solid room") from e
    return Response(body, media_type="application/octet-stream")


def _load_run_mesh(tracking_uri: str, run_id: str) -> bytes:
    import mlflow

    with tempfile.TemporaryDirectory(prefix="basir-mesh-") as tmp:
        try:
            local = mlflow.artifacts.download_artifacts(
                run_id=run_id, artifact_path=MESH_FILE, tracking_uri=tracking_uri, dst_path=tmp
            )
        except Exception as e:  # mlflow raises its own errors for a missing artifact
            raise FileNotFoundError(str(e)) from e
        return Path(local).read_bytes()


def _list_cloud_runs(tracking_uri: str) -> list[dict[str, Any]]:
    from mlflow.tracking import MlflowClient

    try:
        client = MlflowClient(tracking_uri=tracking_uri)
        ids = [e.experiment_id for name in CLOUD_EXPERIMENTS if (e := client.get_experiment_by_name(name))]
        runs = client.search_runs(ids, max_results=30, order_by=["attributes.start_time DESC"]) if ids else []
    except Exception as e:
        logger.warning("Listing point-cloud runs failed: %s", e)
        return []
    return [
        {
            "run_id": r.info.run_id,
            "name": r.info.run_name,
            "started": r.info.start_time,
            "points": r.data.metrics.get("points_downsampled")
            or r.data.metrics.get("voxels")
            or r.data.metrics.get("points"),
            "up": _up_tag(r.data.tags.get("basir.up")),
            "triangles": int(r.data.metrics.get("triangles") or 0),  # docs/57: a solid room to open (mesh.ply)
        }
        for r in runs
        # a pipeline's steps carry no cloud (its parent run does), nor does a run that failed or is still going
        if "basir.step" not in r.data.tags and r.data.tags.get("basir.status", "succeeded") == "succeeded"
    ]


def _up_tag(value: str | None) -> list[float] | None:
    """A run's `basir.up` tag ("0,1,0") as the cloud's up axis, None when absent or malformed."""
    try:
        up = [float(v) for v in (value or "").split(",")]
    except ValueError:
        return None
    return up if len(up) == 3 and any(up) else None


def _load_run_cloud(tracking_uri: str, run_id: str) -> bytes:
    import mlflow
    import open3d as o3d

    client = mlflow.tracking.MlflowClient(tracking_uri=tracking_uri)
    plies = [a.path for a in client.list_artifacts(run_id) if a.path.endswith(".ply") and a.path != MESH_FILE]
    ply = plies[0] if plies else None
    if ply is None:
        raise FileNotFoundError(f"run {run_id} has no .ply artifact")
    with tempfile.TemporaryDirectory(prefix="basir-cloud-") as tmp:  # deleted once read, so nothing leaks
        local = mlflow.artifacts.download_artifacts(
            run_id=run_id, artifact_path=ply, tracking_uri=tracking_uri, dst_path=tmp
        )
        cloud = o3d.io.read_point_cloud(Path(local))
    voxel = 0.01
    while len(cloud.points) > SAVED_CLOUD_MAX_POINTS:
        cloud, voxel = cloud.voxel_down_sample(voxel), voxel * 1.5
    xyz = np.asarray(cloud.points, np.float32)
    rgb = (np.asarray(cloud.colors) * 255).astype(np.uint8) if cloud.has_colors() else np.full_like(xyz, 200, np.uint8)
    return pack_points(xyz, rgb)
