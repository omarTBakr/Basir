"""Stream the robot's camera to the laptop over `/ws/stream/{device}`, and pass control messages both ways.

One loop per run: connect (TLS pinned, token as the first message), send the newest camera frame with its pose at
`fps`, read the server's replies (per-frame results, control answers) and reconnect with backoff when the link drops.
Close code 1013 means the laptop is building the room and has lent the GPU away: the client waits and comes back.

Control messages from the robot screen (scan start/stop, ...) reach the server through `send_control`; the server's
answers are kept in `Telemetry.replies` for the screen to read from the robot's local `/status`.
"""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass, field
import json
import logging
import time
from typing import Any

from websockets.asyncio.client import ClientConnection, connect
from websockets.exceptions import ConnectionClosed, InvalidStatus

from basir_robot.camera import Camera
from basir_robot.link import CertificateChanged, Link, check_pin, unverified_context
from basir_robot.pose import NoPose, PoseSource, gravity_in_camera
from basir_robot.wire import Intrinsics, encode

logger = logging.getLogger("basir_robot.stream")
TRY_AGAIN_LATER = 1013
POLICY_VIOLATION = 1008
BACKOFF_S = (1, 2, 5, 10, 20)
BUILDING_WAIT_S = 20.0


@dataclass
class Telemetry:
    """What the robot screen's Camera tab shows about the link."""

    connected: bool = False
    sent: int = 0
    results: int = 0
    dropped: int = 0
    latency_ms: float = 0.0
    rtt_ms: float = 0.0
    send_fps: float = 0.0
    last_error: str = ""
    closed_reason: str = ""
    posed: int = 0
    unposed: int = 0
    replies: deque[dict[str, Any]] = field(default_factory=lambda: deque(maxlen=50))
    since: float = field(default_factory=time.time)

    def public(self) -> dict[str, Any]:
        return {
            "connected": self.connected,
            "sent": self.sent,
            "results": self.results,
            "dropped": self.dropped,
            "latency_ms": round(self.latency_ms, 1),
            "rtt_ms": round(self.rtt_ms, 1),
            "send_fps": self.send_fps,
            "posed": self.posed,
            "unposed": self.unposed,
            "last_error": self.last_error,
            "closed_reason": self.closed_reason,
            "replies": list(self.replies)[-10:],
        }


class Streamer:
    """Sends the camera at `fps` while connected; reconnects forever until `stop()`."""

    def __init__(
        self,
        link: Link,
        camera: Camera,
        pose: PoseSource | None = None,
        intrinsics: Intrinsics | None = None,
        fps: float = 10.0,
        hfov_deg: float = 78.0,
    ) -> None:
        self.link, self.camera = link, camera
        self.pose = pose or NoPose()
        self.intrinsics, self.hfov_deg = intrinsics, hfov_deg
        self.period = 1.0 / fps
        self.telemetry = Telemetry()
        self._socket: ClientConnection | None = None
        self._stopping = asyncio.Event()
        self._sent_at: dict[int, float] = {}
        self._seq = 0
        self.on_obstacles: Callable[[dict[str, Any]], None] | None = None  # docs/61, set by the robot program
        self.obstacle_sets = 0
        self.depth_scale_ok = False
        self.handlers: dict[str, Callable[[dict[str, Any]], None]] = {}  # reply type -> callback (still listed)

    def stop(self) -> None:
        self._stopping.set()

    async def send_control(self, message: dict[str, Any]) -> bool:
        """A control message to the server on the stream socket (False when not connected)."""
        socket = self._socket
        if socket is None:
            return False
        await socket.send(json.dumps(message))
        return True

    def frame_intrinsics(self, width: int, height: int) -> Intrinsics:
        if self.intrinsics is None:
            return Intrinsics.from_fov(width, height, self.hfov_deg)
        if (self.intrinsics.width, self.intrinsics.height) != (width, height):
            return self.intrinsics.scaled(width, height)
        return self.intrinsics

    def message(self, seq: int, taken: float, jpeg: bytes, width: int, height: int) -> bytes | None:
        """One frame's message: the JPEG with the pose for `taken` (when known), gravity and intrinsics. None for a
        frame without its pose from a pose source that always gives one (ROS starting): such a frame would go the
        phone's way, colour-only tracking, and the memory session it starts would stay in a world of its own, so
        nothing the robot sees there would be on its map (a restart in Gazebo, 2026-12-23)."""
        located = self.pose.locate(taken)
        if located is None:
            self.telemetry.unposed += 1
            if getattr(self.pose, "posed_only", False):
                return None
            return encode(seq, taken, jpeg, intrinsics=self.frame_intrinsics(width, height))
        self.telemetry.posed += 1
        return encode(
            seq,
            taken,
            jpeg,
            pose=located.row_major(),
            world=located.world,
            up=located.up,
            gravity=gravity_in_camera(located.pose, located.up),
            intrinsics=self.frame_intrinsics(width, height),
        )

    async def run(self) -> None:
        attempt = 0
        while not self._stopping.is_set():
            wait = float(BACKOFF_S[min(attempt, len(BACKOFF_S) - 1)])
            try:
                await self._session()
                attempt = 0
                wait = 1.0
            except CertificateChanged as e:
                self.telemetry.last_error = str(e)
                logger.error("%s", e)
                wait = 60.0
            except ConnectionClosed as e:
                code = e.rcvd.code if e.rcvd is not None else None
                reason = e.rcvd.reason if e.rcvd is not None else ""
                self.telemetry.closed_reason = f"{code} {reason}".strip()
                if code == TRY_AGAIN_LATER:
                    wait = BUILDING_WAIT_S
                elif code == POLICY_VIOLATION:
                    logger.error("The laptop refused the robot (%s): pair it again with --pair", reason)
                    wait = 60.0
                attempt += 1
            except (OSError, InvalidStatus, TimeoutError) as e:
                self.telemetry.last_error = repr(e)
                attempt += 1
            finally:
                self._socket = None
                self.telemetry.connected = False
            if not self._stopping.is_set():
                logger.info("Reconnecting in %.0f s", wait)
                with suppress(TimeoutError):
                    await asyncio.wait_for(self._stopping.wait(), wait)

    async def _session(self) -> None:
        ssl = unverified_context() if self.link.stream_url.startswith("wss") else None
        async with connect(self.link.stream_url, ssl=ssl, max_size=None, open_timeout=10) as socket:
            if ssl is not None:
                check_pin(socket.transport.get_extra_info("ssl_object"), self.link.fingerprint)
            await socket.send(json.dumps({"type": "auth", "token": self.link.token}))
            self._socket = socket
            self.telemetry.connected, self.telemetry.last_error, self.telemetry.closed_reason = True, "", ""
            logger.info("Streaming to %s", self.link.stream_url)
            receiver = asyncio.create_task(self._receive(socket))
            try:
                await self._send_loop(socket, receiver)
            finally:
                receiver.cancel()
                await asyncio.gather(receiver, return_exceptions=True)

    async def _send_loop(self, socket: ClientConnection, receiver: asyncio.Task[None]) -> None:
        last_number = -1
        window_start, window_sent = time.monotonic(), 0
        while not self._stopping.is_set():
            if receiver.done():  # the server closed the socket: raise its reason
                receiver.result()
                return
            started = time.monotonic()
            shot = self.camera.latest()
            if shot is not None and shot.number != last_number:
                last_number = shot.number
                message = self.message(self._seq + 1, shot.taken, shot.jpeg, shot.width, shot.height)
                if message is not None:
                    self._seq += 1
                    self._sent_at[self._seq] = time.perf_counter()
                    await socket.send(message)
                    self.telemetry.sent += 1
                    window_sent += 1
            if (span := time.monotonic() - window_start) >= 2.0:
                self.telemetry.send_fps = round(window_sent / span, 1)
                window_start, window_sent = time.monotonic(), 0
            await asyncio.sleep(max(0.0, self.period - (time.monotonic() - started)))

    async def _receive(self, socket: ClientConnection) -> None:
        async for message in socket:
            if isinstance(message, bytes):
                continue
            try:
                body = json.loads(message)
            except ValueError:
                continue
            if not isinstance(body, dict):
                continue
            if "seq" in body and "latency_ms" in body:  # a per-frame result
                now = time.perf_counter()
                seq = int(body["seq"])
                sent = self._sent_at.pop(seq, None)
                for old in [s for s in self._sent_at if s < seq]:
                    del self._sent_at[old]
                self.telemetry.results += 1
                self.telemetry.latency_ms = float(body.get("latency_ms", 0.0))
                self.telemetry.dropped = int(body.get("dropped", 0))
                if sent is not None:
                    self.telemetry.rtt_ms = (now - sent) * 1000
            elif body.get("type") == "lidar_scale":
                self.depth_scale_ok = bool(body.get("ok"))
                self.telemetry.replies.append({"at": time.time(), **body})
            elif body.get("type") == "obstacles":  # several a second: handed to ROS, kept out of the replies list
                self.obstacle_sets += 1
                if self.on_obstacles is not None:
                    try:
                        self.on_obstacles(body)
                    except Exception as e:  # a bad set must not drop the link
                        self.telemetry.last_error = f"obstacles: {e!r}"
            else:
                self.telemetry.replies.append({"at": time.time(), **body})
                handler = self.handlers.get(str(body.get("type")))
                if handler is not None:
                    try:
                        handler(body)
                    except Exception as e:
                        self.telemetry.last_error = f"{body.get('type')}: {e!r}"
