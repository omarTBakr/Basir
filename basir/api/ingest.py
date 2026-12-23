"""Phone ingest: one WebSocket per phone at `/ws/stream/{device_id}` (wire format in `protocol`).

Each received frame goes onto the phone's latest-frame-wins queue in the `FrameBus`, becomes
the phone's newest frame for Live views and is offered to its live map; a sender task streams
that phone's results back on the same socket.

The route is served twice: by the Console (loopback, no token needed) and by the phone-only
listener on the LAN (`create_ingest_app`), where every phone needs its token. The token is
sent as the first WebSocket message, `{"type": "auth", "token": "bsr_..."}`, or as an
`Authorization: Bearer ...` header; never in the URL, where uvicorn would log it (a `?token=`
query is refused). On the Console, `OriginGuard` stops browsers on other sites from using
the tokenless route: browsers always send `Origin` on WebSockets, and only the Console's own
pages match it; clients with no `Origin` are local programs such as the phone simulator.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass, field, replace
import functools
import json
import logging
import math
from pathlib import Path
import time
from typing import Any

from fastapi import APIRouter, FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import numpy as np
from pydantic import BaseModel, Field
from starlette.responses import Response
from starlette.websockets import WebSocketState

from basir import __version__
from basir.api.devices import DeviceRegistry, DeviceSession
from basir.api.estimate import ColourOnlyEstimator, needs_estimate
from basir.api.framebus import FrameBus, QueuedFrame
from basir.api.mapping import MapManager
from basir.api.metrics import FRAMES_DROPPED, FRAMES_RECEIVED, QUEUE_DEPTH, WS_CONNECTIONS
from basir.api.middleware import add_standard_middleware, get_request_id, ip_or_local_host
from basir.api.pairing import PairingRequests
from basir.api.posed import PosedDepthEstimator, needs_depth, pose_only
from basir.api.protocol import DEVICE_ID, ProtocolError, decode_frame, valid_device_id
from basir.api.tokens import TokenStore
from basir.api.viewer import LatestFrames
from basir.core.geometry import WEBXR_UP
from basir.guidance.reacquire import LiveFrame, Target
from basir.guidance.session import Trust, TrustLevel
from basir.ingest.recorder import RecordedFrame, SessionRecorder, new_session_id, valid_session_id
from basir.ingest.walks import WALK_NAME, clean_mark, load_walks
from basir.scan.coverage import ScanCoverage
from basir.spatial.directions import POSE_MAX_AGE_S, CurrentPose
from basir.spatial.walked import Trail

LOST_POSE_S = 1.5  # a colour-only phone lost this long has no current pose
# docs/43: the front camera looks the other way: half a turn about the camera's y axis (raw, unmirrored pictures)
FRONT_FROM_BACK = np.diag([-1.0, 1.0, -1.0, 1.0])
FRONT_HFOV_DEG = 70.0  # a selfie camera's field of view across the long side, without its intrinsics

logger = logging.getLogger("basir.ingest")

POLICY_VIOLATION = 1008  # WebSocket close codes
TRY_AGAIN_LATER = 1013
BUILDING_REASON = "building the room: try again when it is ready"  # the phone shows the build's progress on this


def rebuilding(websocket: WebSocket) -> bool:
    """True while the GPU is lent to a map or room build. The flag lives on the Console app: a phone's socket is on
    the phone app, whose state points to the Console (docs/57: the first scan's phone was let back in mid-build)."""
    owner = getattr(websocket.app.state, "console", websocket.app)
    return bool(getattr(owner.state, "rebuilding", False))


HINT_EVERY_S = 1.0  # docs/57: the scan hint is reconsidered this often (sent only when it changed)
SCAN_WALK = "scan"  # the recording's walk name for a room scan (session.json), docs/57
SCAN_MIN_FRAMES = 60  # fewer and the room cannot be built: say so and build nothing
REPLACED = 4001  # a newer, authenticated connection from the same phone took over
TAKEOVER_TIMEOUT_S = 5.0
AUTH_TIMEOUT_S = 10.0  # a LAN client must send its auth message this soon after connecting
PHONE_PAGE = Path(__file__).parent / "phone"
ROBOT_PAGE = Path(__file__).parent / "robot"  # docs/59: the robot's 10" screen
SHARED_ASSETS = frozenset({"tokens.css", "basir-logo-dark.svg"})  # served to phones from static/ (docs/50)
JPEG_MAGIC = b"\xff\xd8"

router = APIRouter()


@dataclass
class IngestState:
    """What the ingest endpoint shares with the batcher, the Live view and the live map."""

    bus: FrameBus
    devices: DeviceRegistry
    worker_device: str
    latest: LatestFrames
    maps: MapManager
    tokens: TokenStore
    pairing: PairingRequests
    datasets_dir: Path | None = None  # where recordings go (settings.datasets_dir)
    recordings: dict[str, SessionRecorder] = field(default_factory=dict)  # by device
    memory: Any = None  # basir.memory.service.KeyframeMemory, when the keyframe memory is on
    poses: dict[str, CurrentPose] = field(default_factory=dict)  # each phone's latest pose, for directions
    trails: dict[str, Trail] = field(default_factory=dict)  # where each phone has walked, for walked paths (docs/38)
    rotation_sources: dict[str, str] = field(default_factory=dict)  # each phone's last reported gyroscope source
    guidance: Any = None  # basir.guidance.manager.GuidanceManager, when guidance is on
    # colour-only phones (docs/32): makes a ColourOnlyEstimator(device, session, sink); None = such frames get none
    estimate: Callable[[str, str, Callable[[QueuedFrame, str, str], None]], ColourOnlyEstimator] | None = None
    estimators: dict[str, ColourOnlyEstimator] = field(default_factory=dict)  # by device, while connected
    # docs/59: frames with a pose and no depth (the robot's LiDAR-map pose): makes a PosedDepthEstimator(device,
    # session, sink, session_of); None = such frames go on as they are
    posed: Callable[..., PosedDepthEstimator] | None = None
    posed_estimators: dict[str, PosedDepthEstimator] = field(default_factory=dict)  # by device, while connected
    calibrations: dict[str, asyncio.Task[None]] = field(default_factory=dict)  # a running distance calibration
    lifetime: Any = None  # basir.people.lifetime.SessionLifetime: phone session roots and their end (docs/41)
    people: Any = None  # basir.people.service.PeopleService, when people are on (docs/41)
    teach: Any = None  # basir.teach.service.TeachService: objects Basir is not sure about (docs/42)
    blur_recordings: bool = True  # docs/48: faces blurred in a recording once it stops
    blurring: set[asyncio.Task[Any]] = field(default_factory=set)
    # docs/57: (device, recording folder, frames) -> minutes the room build takes; starts it once the phone is gone
    on_scan: Callable[[str, Path, int], float] | None = None
    scan_grace_s: float = 60.0  # a scan whose phone left is built if it does not come back within this
    scan_waits: dict[str, asyncio.Task[Any]] = field(default_factory=dict)  # by device
    coverage: dict[str, ScanCoverage] = field(default_factory=dict)  # docs/57: a scanning phone's guidance, by device

    def end_scan(self, device: str, root: Path, frames: int) -> tuple[str, float]:
        """A room scan ended (Done, Stop, or its phone gone): build the room, or say it is too short (docs/57)."""
        if frames < SCAN_MIN_FRAMES or self.on_scan is None:
            logger.info("Room scan of %s: %d frames, too short to build", device, frames)
            self._blur_later(root)
            return "too_short", 0.0
        logger.info("Room scan of %s ended with %d frames: building the room", device, frames)
        return "building", self.on_scan(device, root, frames)

    def scan_left(self, device: str, root: Path, frames: int) -> None:
        """The scanning phone disconnected: build its scan unless it resumes within `scan_grace_s`."""

        async def wait() -> None:
            await asyncio.sleep(self.scan_grace_s)
            self.scan_waits.pop(device, None)
            current = self.recordings.get(device)
            if current is not None and current.root == root:
                return  # it came back and goes on scanning
            self.end_scan(device, root, frames)

        if (old := self.scan_waits.pop(device, None)) is not None:
            old.cancel()
        self.scan_waits[device] = asyncio.create_task(wait())

    def current_pose(self, device: str | None = None, max_age_s: float = POSE_MAX_AGE_S) -> CurrentPose | None:
        """`device`'s latest pose, or (no device) the most recent of any phone; None if older than `max_age_s`, or
        if the phone is colour-only and its tracking has been lost for `LOST_POSE_S`: the last pose then faces the
        way the user did before turning, and a direction from it would be wrong (2026-12-10 walk)."""
        if device is not None:
            pose = self.poses.get(device)
        else:
            pose = max(self.poses.values(), key=lambda p: p.wall, default=None)
        if pose is None or time.time() - pose.wall > max_age_s:
            return None
        estimator = self.estimators.get(pose.device)
        lost = getattr(estimator, "lost_since", None)
        return None if lost is not None and time.time() - lost > LOST_POSE_S else pose

    def tracking_lost(self, device: str) -> bool:
        """True while `device` streams colour only and its tracker has lost its place for `LOST_POSE_S`."""
        lost = getattr(self.estimators.get(device), "lost_since", None)
        return lost is not None and time.time() - lost > LOST_POSE_S

    def scanning(self, device: str) -> bool:
        """True while `device` records a room scan: no guidance then, only detection and the scan (docs/57)."""
        recorder = self.recordings.get(device)
        return recorder is not None and recorder.walk == SCAN_WALK

    def needs_sensors(self, device: str) -> bool:
        """True when `device` streams colour only and says its motion sensors are off: guidance needs them for an
        exact arrow (docs/39). A phone with its own pose (AR) or no status yet is not held back."""
        return device in self.estimators and self.rotation_sources.get(device) == "none"

    def anchored(self, device: str, session_a: str, session_b: str) -> bool:
        """Were positions under these two memory sessions measured relative to each other? False when a guessed
        anchor across a tracking drop lies between them (directions are then rough, docs/32)."""
        estimator = self.estimators.get(device)
        return estimator.anchored(session_a, session_b) if estimator is not None else True

    def record_guide(self, device: str, event: dict[str, Any]) -> None:
        """A guidance event sent to `device`: into its recording, if one is running (docs/38)."""
        if (recorder := self.recordings.get(device)) is not None:
            recorder.guide(event)

    def record_question(self, device: str, record: dict[str, Any]) -> None:
        """An Ask question from `device`: into its recording, if one is running (docs/40)."""
        if (recorder := self.recordings.get(device)) is not None:
            recorder.question(record)

    def trust_for(self, device: str) -> Trust:
        """How far `device`'s pose can be trusted relative to a guidance target's sighting: "rough" when a guessed
        anchor lies between the two segments, else "sure". Never "lost" (docs/39): while the tracker is lost the
        gyroscope carries the pose on, and the arrow's uncertainty says how far to trust it."""

        def trust(target: Target, frame: LiveFrame) -> TrustLevel:
            if target.session and frame.session and not self.anchored(device, target.session, frame.session):
                return "rough"
            return "sure"

        return trust

    def stop_recording(self, device: str, blur: bool = True) -> dict[str, Any] | None:
        recorder = self.recordings.pop(device, None)
        if recorder is None:
            return None
        status = recorder.close()
        if blur:  # a room scan is blurred after its build: the build has the GPU first (docs/57)
            self._blur_later(recorder.root)
        return status

    def _blur_later(self, folder: Path) -> None:
        """docs/48: the stopped recording's faces are blurred in the background (needs the GPU worker's face model)."""
        if not self.blur_recordings or self.memory is None:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:  # server shutdown (a worker thread): left for the next stop of this recording
            return
        from basir.people.recording_blur import blur_recording

        task = loop.create_task(blur_recording(folder, self.memory.perception.faces))
        self.blurring.add(task)
        task.add_done_callback(self._blurred)

    def _blurred(self, task: asyncio.Task[Any]) -> None:
        self.blurring.discard(task)
        if not task.cancelled() and (e := task.exception()) is not None:
            logger.warning("Blurring a recording's faces failed: %s", e)


class PairAsk(BaseModel):
    """A phone asking to join: its device ID and a name to show on the Devices tab."""

    device: str = Field(pattern=DEVICE_ID.pattern)
    label: str = ""


def create_ingest_app(console: FastAPI) -> FastAPI:
    """The phone-only app for the LAN listener: the phone page (`/`), pairing, `/ws/stream/{id}` and
    `/ws/ask/{id}` (token required) and `/healthz`."""
    app = FastAPI(title="Basir ingest", version=__version__, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.console = console
    app.state.require_token = True
    # Any IP literal as Host (phones connect by LAN address), no domain names (DNS rebinding);
    # cross-site POSTs and WebSockets are refused.
    add_standard_middleware(app, allowed_host=ip_or_local_host)
    app.include_router(router)
    from basir.api.ask import phone_router  # basir.api.ask imports this module

    app.include_router(phone_router)
    from basir.api.memory import phone_router as memory_phone_router

    app.include_router(memory_phone_router)
    from basir.api.guide import phone_router as guide_phone_router

    app.include_router(guide_phone_router)
    app.mount("/phone", RevalidatedStaticFiles(directory=PHONE_PAGE), name="phone")
    app.mount("/robot", RevalidatedStaticFiles(directory=ROBOT_PAGE, html=True), name="robot")
    app.mount("/static/ask", RevalidatedStaticFiles(directory=PHONE_PAGE.parent / "static" / "ask"), name="ask-assets")

    @app.get("/static/{name}", include_in_schema=False)
    def shared_asset(name: str) -> FileResponse:
        """The Console's design tokens and logo, shared with the phone page (docs/50); nothing else in static/."""
        if name not in SHARED_ASSETS:
            raise HTTPException(404, "not found")
        return FileResponse(PHONE_PAGE.parent / "static" / name, headers={"Cache-Control": "no-cache"})

    @app.get("/", include_in_schema=False)
    def phone_page(request: Request) -> FileResponse:
        """The page a phone opens (QR code on the Devices tab): pairs, then streams from the browser."""
        state = getattr(console.state, "ingest", None)
        if state is not None and request.client:
            state.pairing.seen(request.client.host)
        return FileResponse(PHONE_PAGE / "index.html", headers={"Cache-Control": "no-store"})

    @app.get("/build")
    def build_status() -> dict[str, Any]:
        """The room build's progress for the phone's waiting page (docs/57): no token, it says nothing private."""
        from basir.api.ui import build_progress

        return build_progress(console) or {"state": "none", "percent": 0.0, "line": ""}

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok", "service": "basir"}

    @app.post("/pair")
    async def pair(request: Request, ask: PairAsk) -> dict[str, str]:
        """Ask to join; the phone shows the returned code and polls `/pair/{id}` until approved."""
        state = _ready(request)
        address = request.client.host if request.client else "?"
        try:
            pending = state.pairing.open(ask.device, ask.label or ask.device, address)
        except ValueError as e:
            raise HTTPException(429, str(e)) from e
        logger.info(
            "Phone %s (%s) asks to pair, code %s (request %s)", ask.device, address, pending.code, get_request_id()
        )
        return {"request_id": pending.id, "code": pending.code, "status": "pending"}

    @app.get("/pair/{request_id}")
    async def pair_status(request: Request, request_id: str) -> dict[str, object]:
        """`pending`, `denied`, or once `approved` with the token (handed over a single time)."""
        answer = _ready(request).pairing.collect(request_id)
        if answer is None:
            raise HTTPException(404, "unknown or expired pairing request")
        return answer

    return app


class RevalidatedStaticFiles(StaticFiles):
    """Static files the browser must revalidate on every load (`no-cache` + the ETag).

    Without a Cache-Control header Chrome reuses a script by heuristic for hours, so a phone
    kept running yesterday's `phone.js` against today's page (and never showed the Ask card).
    """

    def file_response(self, *args: Any, **kwargs: Any) -> Response:
        response = super().file_response(*args, **kwargs)
        response.headers["Cache-Control"] = "no-cache"
        return response


def _ready(request: Request) -> IngestState:
    state = getattr(request.app.state.console.state, "ingest", None)
    if state is None:
        raise HTTPException(503, "server is starting")
    return state


def _state(websocket: WebSocket) -> IngestState | None:
    owner = getattr(websocket.app.state, "console", websocket.app)
    return getattr(owner.state, "ingest", None)


def _bearer(websocket: WebSocket) -> str | None:
    auth = websocket.headers.get("authorization", "")
    return auth[7:].strip() if auth.lower().startswith("bearer ") else None


async def _auth_message(websocket: WebSocket) -> str | None:
    """The token from the first message, `{"type": "auth", "token": "..."}`, or None (wrong shape, timeout)."""
    try:
        message = await asyncio.wait_for(websocket.receive(), AUTH_TIMEOUT_S)
    except TimeoutError:
        return None
    try:
        body = json.loads(message.get("text") or "")
    except ValueError:
        return None
    if not isinstance(body, dict) or body.get("type") != "auth" or not isinstance(body.get("token"), str):
        return None
    return body["token"]


@router.websocket("/ws/stream/{device_id}")
async def stream(websocket: WebSocket, device_id: str) -> None:
    """Receive one phone's frames and send back its results until it disconnects."""
    if not valid_device_id(device_id):  # before any state, metric or log line is created for it
        await websocket.close(POLICY_VIOLATION, "invalid device id")
        return
    state = _state(websocket)
    if state is None:
        await websocket.close(TRY_AGAIN_LATER, "server is starting")
        return
    if rebuilding(websocket):  # the GPU is lent to the map rebuild (docs/54)
        await websocket.close(TRY_AGAIN_LATER, BUILDING_REASON)
        return
    verified = getattr(websocket.app.state, "require_token", False)
    if verified and not await _authenticate(websocket, state, device_id):
        return
    session = state.devices.connect(device_id)
    if session is None and verified:
        # The phone proved its token: its old connection is stale (Wi-Fi dropped, page reloaded).
        await _take_over(state, device_id)
        session = state.devices.connect(device_id)
    if session is None:
        await websocket.close(POLICY_VIOLATION, "device id already connected")
        return
    session.websocket = websocket
    session.task = asyncio.current_task()
    if websocket.client_state is WebSocketState.CONNECTING:
        await websocket.accept()
    WS_CONNECTIONS.inc()
    logger.info("Phone %s connected (request %s)", device_id, get_request_id())
    sender = asyncio.create_task(_send_results(websocket, session))
    try:
        await _receive_frames(websocket, state, session)
    except WebSocketDisconnect:
        pass
    finally:
        # Everything here before the last line is synchronous on purpose: this handler can be cancelled during its
        # own cleanup (a takeover of a dead peer, server shutdown, Starlette's TestClient on leaving the block), and
        # a cancellation landing on an await would skip the rest and leave the phone "already connected".
        sender.cancel()
        state.bus.remove(device_id)
        state.devices.disconnect(device_id)
        state.latest.forget(device_id)
        state.maps.disconnected(device_id)  # map evicted after MAP_IDLE_TTL_S
        if state.lifetime is not None:  # the session ends unless the phone is back within the grace period
            state.lifetime.disconnected(device_id)
        scan = state.recordings.get(device_id)
        scan_root = scan.root if scan is not None and scan.walk == SCAN_WALK else None
        if (stopped := state.stop_recording(device_id, blur=scan_root is None)) is not None:  # resumed on reconnect
            logger.info("Recording %s paused at %d frames (disconnected)", device_id, stopped["frames"])
            if scan_root is not None:  # docs/57: built if the phone does not come back to it
                state.scan_left(device_id, scan_root, int(stopped["frames"]))
        session.closed.set()
        with suppress(KeyError):
            QUEUE_DEPTH.remove(device_id)
        WS_CONNECTIONS.dec()
        logger.info("Phone %s disconnected after %d frames", device_id, session.received)
        await _cancel_and_wait(sender)  # a send to a closed socket is expected here


async def _take_over(state: IngestState, device_id: str) -> None:
    """Close a device's current connection (code 4001) and wait until its handler has cleaned up."""
    old = state.devices.sessions.get(device_id)
    if old is None:
        return
    logger.info("Phone %s reconnected: replacing its old connection", device_id)
    if old.websocket is not None:
        with suppress(Exception):
            await old.websocket.close(REPLACED, "replaced by a newer connection")
    try:
        await asyncio.wait_for(old.closed.wait(), TAKEOVER_TIMEOUT_S)
    except TimeoutError:
        if old.task is not None:  # a dead peer that never answers the close: end its handler
            old.task.cancel()
            with suppress(TimeoutError):
                await asyncio.wait_for(old.closed.wait(), TAKEOVER_TIMEOUT_S)


async def _authenticate(websocket: WebSocket, state: IngestState, device_id: str) -> bool:
    """Check the device token (Bearer header before accepting, else the first message); close with 1008 if wrong."""
    if "token" in websocket.query_params:
        logger.warning("Refused phone %s: token in the URL (request %s)", device_id, get_request_id())
        await websocket.close(POLICY_VIOLATION, "send the token as the first message, not in the URL")
        return False
    bearer = _bearer(websocket)
    if bearer is None:
        await websocket.accept()
    token = bearer if bearer is not None else await _auth_message(websocket)
    if state.tokens.verify(device_id, token):
        return True
    logger.warning("Refused phone %s: missing, wrong or expired token (request %s)", device_id, get_request_id())
    with suppress(RuntimeError):  # the client may already have gone
        await websocket.close(POLICY_VIOLATION, "missing, wrong or expired device token")
    return False


async def _receive_frames(websocket: WebSocket, state: IngestState, session: DeviceSession) -> None:
    device = session.device
    owner = getattr(websocket.app.state, "console", websocket.app)
    max_side = owner.state.settings.ingest_max_image_side
    lifetime = state.lifetime
    # keyframes of this connection: the phone session's root, or `<root>.c<n>` when it came back in time (docs/41)
    memory_session = (
        lifetime.begin(device, session.connected_at)
        if lifetime is not None
        else new_session_id(device, session.connected_at)
    )
    root = lifetime.base(device) if lifetime is not None else memory_session
    estimator: ColourOnlyEstimator | None = None
    estimator_task: asyncio.Task[None] | None = None
    posed: PosedDepthEstimator | None = None
    posed_task: asyncio.Task[None] | None = None
    origins = OriginSessions(memory_session)  # an AR restart (new origin) gets its own memory session
    hint_at, last_progress = 0.0, None
    try:
        while True:
            message = await websocket.receive()
            if message["type"] == "websocket.disconnect":
                return
            data = message.get("bytes")
            if data is None and message.get("text") is not None:
                await _control(websocket, state, session, message["text"])
                continue
            try:
                if data is None:
                    raise ProtocolError("frames must be binary messages")
                header, jpeg, depth = decode_frame(data, max_side)
                if not jpeg.startswith(JPEG_MAGIC):
                    raise ProtocolError("payload is not a JPEG")
            except ProtocolError as e:
                await websocket.send_text(json.dumps({"error": str(e)}))
                continue
            if lifetime is not None and (base := lifetime.base(device)) is not None and base != root:
                # End session on the phone: what follows is a new phone session (its own world and memory)
                root = memory_session = base
                origins = OriginSessions(memory_session)
                if estimator is not None and state.estimators.get(device) is estimator:
                    del state.estimators[device]
                if estimator_task is not None:
                    await _cancel_and_wait(estimator_task)
                estimator, estimator_task = None, None
                if posed is not None and state.posed_estimators.get(device) is posed:
                    del state.posed_estimators[device]
                if posed_task is not None:
                    await _cancel_and_wait(posed_task)
                posed, posed_task = None, None
            if header.camera == "front":  # docs/42: the selfie camera is for faces only, never mapped or recorded
                front = _front_frame(state, device, QueuedFrame(device, header, jpeg, time.perf_counter()))
                if state.people is not None:
                    state.people.offer_front(device, root, front)
                continue
            frame = QueuedFrame(device, header, jpeg, time.perf_counter(), depth)
            state.latest.publish(frame)
            if (recorder := state.recordings.get(device)) is not None:
                recorder.submit(
                    RecordedFrame(
                        header.timestamp,
                        frame.received_wall,
                        jpeg,
                        header.pose,
                        header.intrinsics,
                        depth,
                        header.depth,
                        header.gravity,
                        header.rotation,
                        header.accel,
                    )
                )
            if (coverage := state.coverage.get(device)) is not None:  # docs/57: how much of the room is covered
                if recorder is None or recorder.walk != SCAN_WALK:
                    state.coverage.pop(device, None)
                else:
                    try:
                        coverage.look(header.timestamp, header.rotation, header.gravity)
                        if estimator is not None and estimator.lost_since is not None:
                            coverage.tracked(header.timestamp, None)
                        if header.timestamp - hint_at >= HINT_EVERY_S:
                            hint_at = header.timestamp
                            # no guidance while scanning: the phone only hears how much is covered, silently (the
                            # full hint, where to point next, is for a robot: GET /api/scan/{device}/hint)
                            hint = coverage.hint(header.timestamp)
                            progress = {"type": "scan_progress", "covered": hint["covered"], "ready": hint["ready"]}
                            if progress != last_progress:
                                last_progress = progress
                                await websocket.send_text(json.dumps(progress))
                    except (WebSocketDisconnect, RuntimeError):
                        raise
                    except Exception:  # the coverage count must never end the stream
                        logger.exception("Scan coverage of %s failed on one frame", device)
            if needs_estimate(frame) and state.estimate is not None:
                if estimator is None:
                    sink = functools.partial(_fan_out, state)
                    estimator = state.estimate(device, memory_session, sink)
                    estimator.on_merge = functools.partial(_merged, state, device)
                    estimator.on_correct = functools.partial(_corrected, state, device)
                    estimator.on_tracking = functools.partial(state.maps.tracking, device)
                    state.estimators[device] = estimator
                    estimator_task = asyncio.create_task(estimator.run())
                estimator.offer(frame)
            elif needs_depth(frame) and state.posed is not None:
                if posed is None:
                    posed = state.posed(device, memory_session, functools.partial(_fan_out, state), origins.session)
                    owner = getattr(websocket.app.state, "console", websocket.app)
                    if (scales := getattr(owner.state, "depth_scales", None)) is not None:
                        posed.on_scale = functools.partial(_save_lidar_scale, scales, device)
                    state.posed_estimators[device] = posed
                    posed_task = asyncio.create_task(posed.run())
                posed.offer(frame)  # depth for the newest, at most estimate_hz; this one goes on for its pose
                for reply in posed.take_replies():  # docs/61: obstacles below the LiDAR plane, LiDAR depth scale
                    await websocket.send_text(json.dumps(reply))
                in_session = origins.session(header.world)
                _fan_out(state, pose_only(frame), header.world or in_session, in_session)
            else:
                in_session = origins.session(header.world)
                _fan_out(state, frame, header.world or in_session, in_session)
            dropped = state.bus.put(frame)
            session.record_received(dropped, frame.received_wall)
            FRAMES_RECEIVED.labels(device).inc()
            if dropped:
                FRAMES_DROPPED.labels(device).inc()
            QUEUE_DEPTH.labels(device).set(state.bus.depth(device))
    finally:
        if estimator is not None and state.estimators.get(device) is estimator:  # before the await: see stream()
            del state.estimators[device]
        if posed is not None and state.posed_estimators.get(device) is posed:
            del state.posed_estimators[device]
        if estimator_task is not None:
            await _cancel_and_wait(estimator_task)
        if posed_task is not None:
            await _cancel_and_wait(posed_task)


async def _cancel_and_wait(task: asyncio.Task[Any]) -> None:
    """Cancel a child task and wait for it, without swallowing a cancellation aimed at the caller itself."""
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        current = asyncio.current_task()
        if current is not None and current.cancelling():
            raise
    except Exception:  # the child's own failure (a send to a closed socket): already over, nothing to clean
        pass


class OriginSessions:
    """Memory sessions of one connection, one per coordinate origin.

    A phone that restarts AR (the page went to the background and came back) gets a new origin and says so with a
    new `world` label. Its keyframes then go to `<session>.r<n>`, so positions from two origins never share one
    memory session; the first label (or none) keeps the plain session."""

    def __init__(self, session: str) -> None:
        self.base = session
        self._by_world: dict[str | None, str] = {}

    def session(self, world: str | None) -> str:
        if world not in self._by_world:
            n = len(self._by_world)
            self._by_world[world] = self.base if n == 0 else f"{self.base}.r{n}"
        return self._by_world[world]


def _merged(
    state: IngestState, device: str, source: str, into: str, transform: Any, up: tuple[float, float, float]
) -> None:
    """A colour-only phone's tracking segment `source` merged back into `into`: the live map folds its points in, and
    its keyframes' positions join that world (T_into_source), so a sighting there is comparable again."""
    state.maps.merge(device, source, into, transform)
    store = getattr(state.memory, "store", None)
    if store is None:
        return
    task = asyncio.create_task(store.join_world(source, device, into, up, transform))
    _background.add(task)
    task.add_done_callback(_joined)


def _corrected(
    state: IngestState, device: str, session: str, world: str, correction: Any, up: tuple[float, float, float]
) -> None:
    """A chained segment's guessed anchor was replaced by a merge's measurement: its stored keyframes and sightings
    are moved by `correction` when read (docs/32), and the live map moves the points that segment fused."""
    state.maps.correct(device, session, correction)
    if (trail := state.trails.get(device)) is not None:
        trail.correct(session, np.asarray(correction, dtype=np.float64))
    store = getattr(state.memory, "store", None)
    if store is None:
        return
    task = asyncio.create_task(store.join_world(session, device, world, up, correction))
    _background.add(task)
    task.add_done_callback(_joined)


_background: set[asyncio.Task[None]] = set()


def _joined(task: asyncio.Task[None]) -> None:
    _background.discard(task)
    if not task.cancelled() and task.exception() is not None:
        logger.warning("Joining a merged segment's keyframes failed: %r", task.exception())


def _fan_out(state: IngestState, frame: QueuedFrame, world: str, session: str) -> None:
    """A frame with whatever geometry it has (the phone's, or estimated): live map, memory, pose, guidance.

    `session`: the memory session its keyframes go to (an estimated frame's tracking segment has its own)."""
    header = frame.header
    gyro = header.pose_source == "gyro"  # a tracking drop bridged by the gyroscope: guidance only (docs/39)
    # docs/55: a colour-only frame tracked without depth of its own: a real pose (trail, recording, guidance), but
    # the map and memory keep to the frames with depth, as before
    pose_only = gyro or header.pose_source == "track"
    if not pose_only:
        state.maps.submit(frame, world, session if header.estimated and session != world else None)
    if state.memory is not None and not pose_only:
        state.memory.offer(
            frame.device,
            session,
            frame.jpeg,
            frame.received_wall,
            header.timestamp,
            header.pose,
            header.intrinsics,
            frame.depth,
            header.depth,
            header.up,
            header.world,
        )
    if header.pose is not None:
        state.poses[frame.device] = CurrentPose(
            frame.device,
            session,
            np.asarray(header.pose, dtype=np.float64).reshape(4, 4),
            frame.received_wall,
            tuple(header.up or WEBXR_UP),
            world,
        )
        if not gyro:
            state.trails.setdefault(frame.device, Trail()).add(world, session, state.poses[frame.device].pose[:3, 3])
            if header.estimated and (coverage := state.coverage.get(frame.device)) is not None:
                coverage.tracked(header.timestamp, state.poses[frame.device].pose[:3, 3], header.up)
        if (recorder := state.recordings.get(frame.device)) is not None and header.estimated and not gyro:
            recorder.estimated(header.timestamp, session, header.pose, header.intrinsics, header.up)
        if state.guidance is not None:
            state.guidance.submit(frame, world, session)
    if state.people is not None:  # docs/41: faces in view, at most PEOPLE_CHECK_HZ
        state.people.offer(frame.device, session, frame, world)
    if state.teach is not None and not pose_only:  # docs/42: objects Basir cannot name
        state.teach.offer(frame.device, session, frame, world)


def _front_frame(state: IngestState, device: str, frame: QueuedFrame) -> QueuedFrame:
    """A front-camera frame with a pose (docs/43): the back camera's, half a turn round, so a face gets a place.

    While the phone streams only its front camera (the flip button), a colour-only phone's estimator is paused: its
    last pose turned by the gyroscope since is also the phone's current pose, so directions asked meanwhile still turn
    with the phone, and the back camera resumes from it."""
    from basir.api.estimate import colour_intrinsics
    from basir.api.rgbd import decode_colour

    header = frame.header
    estimator = state.estimators.get(device)
    got = None
    if estimator is not None and estimator.paused:
        got = estimator.pose_now(header.rotation)
        if got is not None:
            pose, world, session, up = got
            state.poses[device] = CurrentPose(device, session, pose, frame.received_wall, up, world)
    if got is None and (current := state.current_pose(device)) is not None:
        got = (current.pose, current.world, current.session, current.up)
    if got is None:
        return frame
    try:
        rgb = decode_colour(frame.jpeg)
    except ValueError:
        return frame
    k = colour_intrinsics(None, rgb.shape[1], rgb.shape[0], FRONT_HFOV_DEG)
    pose = np.asarray(got[0], dtype=np.float64) @ FRONT_FROM_BACK
    return QueuedFrame(
        device,
        replace(
            header,
            pose=[float(v) for v in pose.flatten()],
            intrinsics={"fx": k.fx, "fy": k.fy, "cx": k.cx, "cy": k.cy, "width": k.width, "height": k.height},
            world=got[1],
            up=list(got[3]),
            pose_source="gyro",
        ),
        frame.jpeg,
        frame.received_at,
        None,
        frame.received_wall,
    )


async def _control(websocket: WebSocket, state: IngestState, session: DeviceSession, text: str) -> None:
    """A JSON control message on the stream socket:

    `{"type": "record", "on": bool, "session"?: id, "walk"?: name}`: start (or resume that session) / stop
    recording, optionally of a guided test walk; answered with `{"type": "recording", ...}` (`SessionRecorder.status`).
    `{"type": "scan", "on": bool}`: the room scan (docs/57): start recording the walk, or end it and build the room
    (`{"type": "scan", "state": "building", "minutes"}`, then the socket is closed: the build takes the GPU).
    `{"type": "walks"}`: the guided test walks (docs/40), answered with `{"type": "walks", "walks": [...]}`.
    `{"type": "mark", "step", "kind", ...}`: a guided walk moved to a step; into the recording's marks.jsonl,
    answered with `{"type": "marked", "step", "recording": bool}`.
    `{"type": "record_status"}`: the current recording's numbers.
    `{"type": "end_session"}`: End session (docs/41): this phone session's people and objects are erased now, and the
    frames that follow start a new session; answered with `{"type": "session_ended", "session": new root}`.
    `{"type": "camera", "facing": "front" | "back"}` (docs/43): the phone switched cameras. On the front camera a
    colour-only phone's tracker pauses (the gap is not a loss) and the next back frame resumes from the gyroscope's
    turn; answered with `{"type": "camera", "facing"}`.
    `{"type": "owner"}` (docs/42): whether the phone owner's face is learnt: `{"type": "owner", "enrolled", "people"}`.
    `{"type": "enrol_owner", "start": true}` / `{"type": "enrol_owner", "done": true}`: learn the owner's face from
    the front frames marked `enrol` sent in between; answered with `{"type": "owner_enrolled", "ok", "faces"}`.
    `{"type": "people_list"}` (2026-12-14, the phone's People sheet): this session's people, the faces in view now
    and whether the owner's face is learnt: `{"type": "people_list", "people", "live", "owner", "on"}`.
    `{"type": "introduce", "name", "relation"?}`: name the new face in view (typed instead of said);
    `{"type": "forget_person", "name"}`: forget one person. Both answered with `{"type": "people_reply", "action",
    "status", "message"}` and then a fresh `people_list`.
    `{"type": "status", "battery", "charging", "pressure", "fps_target", ...}`: the phone's own state,
    shown on the Live and Devices tabs.
    `{"type": "calibrate", "distance_m": 2.0}`: a colour-only phone faces a wall that far away. Measured in the
    background from the next frames (this loop keeps receiving them): `{"type": "calibration_progress", "frames",
    "of"}` per frame, then `{"type": "calibration", "ok", "scale", "was", "why"}` (docs/32).
    `{"type": "calibration_status"}`: the phone's current depth scale (`scale` null = not calibrated).
    """
    try:
        body = json.loads(text)
    except ValueError:
        body = None
    if not isinstance(body, dict):
        await websocket.send_text(
            json.dumps({"error": "frames must be binary messages; text messages must be JSON control objects"})
        )
        return
    device, kind = session.device, body.get("type")
    if kind in ("scan", "record") and body.get("on") and rebuilding(websocket):  # docs/57: nothing over a build
        why = "the room is being built: wait until it ends"
        reply_type = "scan" if kind == "scan" else "recording"
        await websocket.send_text(json.dumps({"type": reply_type, "state": "error", "on": False, "error": why}))
        return
    # a robot sending map poses is not a colour-only phone: its first few frames before SLAM had a pose must not make
    # it look uncalibrated (docs/59; its depth scale comes from its LiDAR)
    unmeasured = device not in state.posed_estimators and not getattr(state.estimators.get(device), "calibrated", True)
    if kind in ("scan", "record") and body.get("on") and unmeasured:  # docs/57: calibrate once, first
        reply_type = "scan" if kind == "scan" else "recording"
        why = "calibrate this phone's distance first (once per phone)"
        reply = {"type": reply_type, "state": "error", "on": False, "error": why, "calibrate": True}
        await websocket.send_text(json.dumps(reply))
        return
    if kind == "status":
        keys = (
            "battery",
            "charging",
            "pressure",
            "fps_target",
            "fps_sent",
            "encode_ms",
            "encoder",
            "mode",
            "skipped",
            "rotation_source",
            "sensors",
        )
        session.client_status = {k: body[k] for k in keys if k in body} | {"at": time.time()}
        if isinstance(body.get("rotation_source"), str):
            state.rotation_sources[device] = body["rotation_source"]
        estimator = state.estimators.get(device)
        sensors = body.get("sensors")
        turned_off = [str(n) for n in sensors.get("off", [])][:3] if isinstance(sensors, dict) else []
        if estimator is not None and turned_off:  # the user's choice in Settings → Phone sensors
            logger.info("Phone %s: sensors turned off in its Settings: %s", device, ", ".join(turned_off))
        if estimator is not None and body.get("rotation_source") == "none" and "gyro" in turned_off:
            pass  # said above: off by the user, not a missing permission
        elif estimator is not None and body.get("rotation_source") == "none" and isinstance(sensors, dict):
            # docs/38: the 2026-12-10 19:10 walk sent no gyroscope or gravity at all, and directions across every
            # tracking drop were guesses. Say why, once per status, so the next walk's log shows the cause.
            logger.warning(
                "Phone %s sends no motion sensors (secure page %s, %s motion events, rotation rate %s, gravity %s,"
                " orientation sensor %s): turns across a tracking drop are unknown, directions there are rough",
                device,
                sensors.get("secure"),
                sensors.get("motion_events"),
                sensors.get("rate"),
                sensors.get("accel"),
                sensors.get("sensor_error") or "not tried",
            )
        if estimator is not None:  # one line per 10 s: the next recorded walk shows why frames were few or lost
            stats = estimator.stats()
            received, located = estimator.rates()
            logger.info(
                "Phone %s status: %s fps target, %s sent (JPEG %s ms on the %s), %s received, %s located,"
                " %s frames skipped on the phone, rotation from %s; tracker segment %s, lost for %.1f s,"
                " new anchors turned by %s",
                device,
                body.get("fps_target"),
                body.get("fps_sent"),
                body.get("encode_ms"),
                body.get("encoder", "page"),
                received,
                located,
                body.get("skipped"),
                body.get("rotation_source"),
                stats["segment"],
                stats["lost_for_s"],
                stats["turns"],
            )
    elif kind == "record" and not body.get("on") and getattr(state.recordings.get(device), "walk", None) == SCAN_WALK:
        await _scan(websocket, state, device, False)  # docs/57: stopping a room scan ends it: the room is built
    elif kind == "record":
        if body.get("on"):
            reply = await _start_recording(state, device, body.get("session"), body.get("walk"))
        else:
            reply = state.stop_recording(device) or {"type": "recording", "on": False}
        await websocket.send_text(json.dumps(reply))
    elif kind == "scan":
        await _scan(websocket, state, device, bool(body.get("on")))
    elif kind == "walks":
        try:
            walks = [w.model_dump(exclude_none=True) for w in await asyncio.to_thread(load_walks)]
            reply = {"type": "walks", "walks": walks}
        except (OSError, ValueError) as e:  # a broken script: say which, do not drop the stream
            logger.warning("Could not load the guided walks: %s", e)
            reply = {"type": "walks", "walks": [], "error": f"could not load the walks: {e}"}
        await websocket.send_text(json.dumps(reply, ensure_ascii=False))
    elif kind == "mark":
        mark = clean_mark(body)
        recorder = state.recordings.get(device)
        if mark is None:
            reply = {"error": "a mark needs 'step' (a step id) and 'kind' (a step kind, start or end)"}
        else:
            if recorder is not None:
                recorder.mark(mark)
            reply = {"type": "marked", "step": mark["step"], "recording": recorder is not None}
        await websocket.send_text(json.dumps(reply))
    elif kind == "calibrate":
        estimator = state.estimators.get(device)
        distance = body.get("distance_m")
        if estimator is None:
            reply = {"type": "calibration", "ok": False, "why": "start the camera first (colour-only mode)"}
        elif isinstance(distance, bool) or not isinstance(distance, int | float):
            reply = {"type": "calibration", "ok": False, "why": "'distance_m' must be a number"}
        elif (running := state.calibrations.get(device)) is not None and not running.done():
            reply = {"type": "calibration", "ok": False, "why": "already measuring"}
        else:
            state.calibrations[device] = asyncio.create_task(
                _calibrate(websocket, state, device, estimator, float(distance))
            )
            return
        await websocket.send_text(json.dumps(reply))
    elif kind == "locate":
        # docs/61: the robot's "take me to it": the remembered object, in the robot's map frame, answered with
        # {"type": "located", "q", "found", "position"?, "label"?, "message"}
        await websocket.send_text(
            json.dumps(await _locate_for_robot(websocket, state, device, body.get("q"), sure=body.get("sure") is True))
        )
    elif kind == "search_look":
        # docs/61: a stop of the robot's search, its views' pictures; answered with {"type": "search_look", "q",
        # "found", "position"?, "label"?, "scores": [[x, y, bearing, score], ...]}
        await websocket.send_text(json.dumps(await _search_look(websocket, state, device, body)))
    elif kind == "lidar_scale":
        # docs/61: the robot's LiDAR points projected into its image, `points` = [[u, v, z], ...]; measured on the
        # next estimated frame, answered with {"type": "lidar_scale", "ok", "scale", "why"} after it
        posed = state.posed_estimators.get(device)
        points, size = body.get("points"), body.get("image_size")
        if posed is None:
            await websocket.send_text(json.dumps({"type": "lidar_scale", "ok": False, "why": "no posed frames yet"}))
            return
        try:
            array = np.asarray(points, dtype=np.float64).reshape(-1, 3)
            width, height = (int(v) for v in size or ())
            if not (0 < len(array) <= 2000 and width > 0 and height > 0):
                raise ValueError("size")
        except (TypeError, ValueError):
            why = "'points' must be up to 2000 [u, v, z] and 'image_size' [width, height]"
            await websocket.send_text(json.dumps({"type": "lidar_scale", "ok": False, "why": why}))
            return
        posed.measure_lidar(array, (width, height))
    elif kind == "calibration_status":
        estimator = state.estimators.get(device)
        scale = estimator.depth_scale if estimator is not None and estimator.depth_scale != 1.0 else None
        if scale is None:  # not streaming yet: the scale saved for this phone
            owner = getattr(websocket.app.state, "console", websocket.app)
            if (scales := getattr(owner.state, "depth_scales", None)) is not None:
                scale = scales.get(device)
        # docs/57: `required` = this phone must calibrate before anything it streams is kept
        required = estimator is not None and not estimator.calibrated
        reply = {"type": "calibration", "ok": scale is not None, "scale": scale, "why": "", "required": required}
        await websocket.send_text(json.dumps(reply))
    elif kind == "record_status":
        recorder = state.recordings.get(device)
        await websocket.send_text(json.dumps(recorder.status() if recorder else {"type": "recording", "on": False}))
    elif kind == "end_session":
        # docs/41: forget this session's people and objects now; the phone goes on in a new session
        new = await state.lifetime.end_now(device) if state.lifetime is not None else None
        await websocket.send_text(json.dumps({"type": "session_ended", "session": new}))
    elif kind == "camera":
        facing = "front" if body.get("facing") == "front" else "back"
        look = body.get("look") is True  # a short look (Learn my face from the back camera), not a flip
        if facing == "front" and (estimator := state.estimators.get(device)) is not None:
            estimator.pause()
        if state.people is not None:
            state.people.flipped(device, facing, look=look)
        if look:  # one look with the front camera to learn the owner's face, not a flip
            logger.debug("Phone %s looks with its %s camera", device, facing)
        else:
            logger.info("Phone %s now streams its %s camera", device, facing)
        await websocket.send_text(json.dumps({"type": "camera", "facing": facing}))
    elif kind == "owner":
        known = state.people is not None and await state.people.owner_known(device)
        await websocket.send_text(json.dumps({"type": "owner", "enrolled": known, "people": state.people is not None}))
    elif kind == "enrol_owner":
        if state.people is None:
            await websocket.send_text(json.dumps({"type": "owner_enrolled", "ok": False, "faces": 0}))
        elif body.get("start"):
            await state.people.enrol_start(device)
        else:
            ok, faces = await state.people.enrol_done(device)
            await websocket.send_text(json.dumps({"type": "owner_enrolled", "ok": ok, "faces": faces}))
    elif kind in ("introduce", "forget_person"):
        name = body.get("name")
        relation = body.get("relation") or ""
        if state.people is None:
            reply = {"status": "off", "message": "People are off on the laptop."}
        elif not isinstance(name, str) or not name.strip() or len(name) > 60 or not isinstance(relation, str):
            reply = {"status": "bad", "message": "Type a name (up to 60 letters)."}
        elif kind == "introduce":
            answer = await state.people.introduce(device, name.strip(), relation.strip()[:60])
            reply = {"status": answer.status, "message": answer.message.split(" Now ask")[0]}
        else:
            answer = await state.people.forget(device, name.strip())
            reply = {"status": answer.status, "message": answer.message}
        logger.info("Phone %s: %s %r → %s", device, kind, name, reply["status"])
        await websocket.send_text(json.dumps({"type": "people_reply", "action": kind} | reply))
        await websocket.send_text(json.dumps(await _people_list(state, device)))
    elif kind == "people_list":
        await websocket.send_text(json.dumps(await _people_list(state, device)))
    else:
        await websocket.send_text(json.dumps({"error": f"unknown control message {kind!r}"}))


async def _people_list(state: IngestState, device: str) -> dict[str, Any]:
    """The phone's People sheet: this session's people, the faces in view now, the owner's face learnt or not."""
    if state.people is None:
        return {"type": "people_list", "on": False, "people": [], "live": [], "owner": False}
    root = state.lifetime.base(device) if state.lifetime is not None else None
    return {
        "type": "people_list",
        "on": True,
        "people": await state.people.session_people(device, root),
        "live": state.people.live(device)["faces"],
        "owner": await state.people.owner_known(device),
        "owner_name": await state.people.owner_name(device),  # docs/45: what Basir calls the owner
    }


async def _locate_for_robot(
    websocket: WebSocket, state: IngestState, device: str, q: Any, sure: bool = False
) -> dict[str, Any]:

    if not isinstance(q, str) or not q.strip() or len(q) > 200:
        return {"type": "located", "q": q, "found": False, "message": "'q' must name a thing"}
    owner = getattr(websocket.app.state, "console", websocket.app)
    locator = getattr(getattr(owner.state, "ask", None), "locator", None)
    if locator is None or not hasattr(locator, "find"):
        return {"type": "located", "q": q, "found": False, "message": "the memory is not running"}
    settings = getattr(owner.state, "settings", None)
    home_world = getattr(settings, "home_world", "home")
    room = await _robot_room_object(locator, device, q, home_world)
    if room is not None:
        return room
    result, goal = await _live_goal(locator, state, device, q, home_world, sure=sure)
    if goal is None:
        why = result.message if result.status != "found" else "I remember it, but not on the robot's map."
        return {"type": "located", "q": q, "found": False, "message": why}
    position, sighting = goal
    return {
        "type": "located",
        "q": q,
        "found": True,
        "position": [round(v, 3) for v in position],
        "label": result.phrase_en or q,
        "seen": getattr(sighting, "seen", ""),
        "from": _seen_from(sighting, home_world),
        "message": result.message,
    }


UNSURE_CHECKS = ("unsure", "no_match")  # the picture check did not confirm the find (basir.memory.locator)


async def _live_goal(
    locator: Any,
    state: IngestState,
    device: str,
    q: str,
    home_world: str,
    sure: bool = False,
    since_s: float | None = None,
) -> tuple[Any, Any]:
    """The locator's answer and, from its sightings, where the robot should drive (None: not on its map).

    `sure`: only a find the picture check did not doubt. A search keeps looking rather than drive to a doubtful one:
    in the Gazebo home the first unsure "red ball" was 2.3 m from the ball (2026-12-23). `since_s`: only what was
    seen in that many last seconds (a search stop's own views)."""
    from basir.api.posed import robot_goal

    if since_s is None:
        result = await locator.find(q.strip(), from_device=device)
    else:
        result = await locator.find(q.strip(), since_minutes=since_s / 60, from_device=device)
    if sure and getattr(result, "checked", "") in UNSURE_CHECKS:
        return result, None
    current = state.poses.get(device)
    return result, robot_goal(result.sightings, device, current.world if current else None, home_world)


def _seen_from(sighting: Any, home_world: str) -> list[float] | None:
    """Where the camera stood for a sighting in the robot's map (the robot triangulates with it, docs/61)."""
    where = getattr(sighting, "seen_from", None)
    if where is None or getattr(sighting, "world", None) == home_world or len(where) < 3:
        return None
    return [round(float(v), 3) for v in where[:3]]


SEARCH_MAX_VIEWS = 8
SEARCH_MAX_JPEG = 400_000  # base64 characters per view


def _search_views(raw: Any) -> list[tuple[float, float, float, bytes]] | None:
    """A `search_look`'s views as (x, y, bearing, jpeg), or None when the body is wrong."""
    import base64
    import binascii

    if not isinstance(raw, list) or not 0 < len(raw) <= SEARCH_MAX_VIEWS:
        return None
    views = []
    for v in raw:
        if not isinstance(v, dict) or not isinstance(v.get("jpeg"), str) or len(v["jpeg"]) > SEARCH_MAX_JPEG:
            return None
        try:
            x, y, bearing = (float(v[k]) for k in ("x", "y", "bearing"))
            jpeg = base64.b64decode(v["jpeg"], validate=True)
        except (KeyError, TypeError, ValueError, binascii.Error):
            return None
        if not all(math.isfinite(n) for n in (x, y, bearing)) or not jpeg.startswith(b"\xff\xd8"):
            return None
        views.append((x, y, bearing, jpeg))
    return views


SEARCH_HFOV_DEG = 78.0  # the robot camera's, when a search_look does not say


async def _seen_in_views(
    locator: Any, views: list[tuple[float, float, float, bytes]], phrase: str, hfov_deg: float
) -> tuple[str, list[float]] | None:
    """docs/61: the thing in one of a search stop's own pictures, as (label, [x, y, bearing] of the ray to it).

    The memory keeps only some of the robot's frames as keyframes (2-17 a minute in Gazebo), so a stop could miss
    what its pictures showed. Detection runs on every view; the picture check must pick one (a doubtful find costs
    a drive to it). Only a bearing: the robot's map gives the distance, two bearings the place."""
    import cv2

    from basir.memory import describe as dsc

    perception = getattr(locator, "perception", None)
    if perception is None or not hasattr(perception, "detect"):
        return None
    try:
        found = await perception.detect([v[3] for v in views], phrase)
    except Exception as e:  # the search goes on by its views
        logger.warning("Robot search: detecting %r failed: %s", phrase, e)
        return None
    det_min = float(getattr(locator, "det_min", 0.35))
    best: list[tuple[float, int, list[float]]] = []
    for i, boxes in enumerate(found):
        ok = [b for b in boxes or [] if float(b.get("score", 0.0)) >= det_min]
        if ok:
            b = max(ok, key=lambda b: float(b["score"]))
            best.append((float(b["score"]), i, [float(v) for v in b["box"]]))
    if not best:
        return None
    best.sort(reverse=True)
    reranker = getattr(locator, "reranker", None)
    if reranker is None:  # no picture check: only a sure detection
        if best[0][0] < float(getattr(locator, "confident", 0.6)):
            return None
        chosen = best[0]
    else:
        pool = best[: int(getattr(reranker, "top", 4))]
        crops = []
        for _, i, box in pool:
            image = cv2.imdecode(np.frombuffer(views[i][3], np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                return None
            crops.append(dsc.crop(image, box))
        verdict = await reranker.choose(crops, phrase)
        logger.info(
            "Robot search: picture check %r over %d views: %s %s (%s)",
            phrase,
            len(pool),
            verdict.outcome,
            verdict.pick,
            verdict.why,
        )
        if verdict.outcome != "pick" or verdict.pick is None or not 0 <= verdict.pick < len(pool):
            return None
        chosen = pool[verdict.pick]
    _, i, box = chosen
    image = cv2.imdecode(np.frombuffer(views[i][3], np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None:
        return None
    width = image.shape[1]
    fx = (width / 2) / math.tan(math.radians(hfov_deg) / 2)
    x, y, bearing, _ = views[i]
    off = math.atan(((box[0] + box[2]) / 2 - width / 2) / fx)  # right of centre is clockwise: yaw goes down
    turned = math.atan2(math.sin(bearing - off), math.cos(bearing - off))
    return phrase, [round(x, 3), round(y, 3), round(turned, 4)]


async def _search_look(websocket: WebSocket, state: IngestState, device: str, body: dict[str, Any]) -> dict[str, Any]:
    """docs/61: one stop of the robot's search. Is the thing in one of the stop's pictures (`_seen_in_views`; the
    memory's keyframes since the stop began only when there is no detector)? If not, how much each view looked
    like it (SigLIP 2, picture against "a photo of a <thing>"), so the robot goes on towards the most alike."""
    q = body.get("q")
    reply: dict[str, Any] = {"type": "search_look", "q": q, "found": False, "scores": []}
    views = _search_views(body.get("views"))
    since = body.get("since_s", 30.0)  # the stop's own views only, not an old place remembered
    since_s = (
        min(120.0, max(5.0, float(since))) if isinstance(since, int | float) and not isinstance(since, bool) else 30.0
    )
    if not isinstance(q, str) or not q.strip() or len(q) > 200 or views is None:
        return reply | {"message": f"'q' must name a thing and 'views' be 1 to {SEARCH_MAX_VIEWS} pictures"}
    owner = getattr(websocket.app.state, "console", websocket.app)
    locator = getattr(getattr(owner.state, "ask", None), "locator", None)
    if locator is None or not hasattr(locator, "find"):
        return reply | {"message": "the memory is not running"}
    home_world = getattr(getattr(owner.state, "settings", None), "home_world", "home")
    hfov = body.get("hfov_deg", SEARCH_HFOV_DEG)
    hfov_deg = (
        min(150.0, max(30.0, float(hfov)))
        if isinstance(hfov, int | float) and not isinstance(hfov, bool) and math.isfinite(hfov)
        else SEARCH_HFOV_DEG
    )
    seen = await _seen_in_views(locator, views, q.strip(), hfov_deg)
    if seen is not None:  # every picture of the stop, not only those the memory kept as keyframes
        label, ray = seen
        logger.info("Robot %s search: saw the %s, bearing %.2f from %s", device, label, ray[2], ray[:2])
        return reply | {"found": True, "label": label, "ray": ray, "seen": "just now"}
    result, goal = None, None
    # the memory only when no detector ran on the pictures: its keyframes are some of the same pictures, and asking
    # again gave the picture check a second chance to be wrong (Gazebo's red ball taken for an umbrella, 2026-12-23)
    if not hasattr(getattr(locator, "perception", None), "detect"):
        try:
            result, goal = await _live_goal(locator, state, device, q, home_world, sure=True, since_s=since_s)
        except Exception as e:  # the search goes on by its views
            logger.warning("Robot search: locating %r failed: %s", q, e)
    if goal is not None:
        position, sighting = goal
        label = getattr(result, "phrase_en", "") or q
        logger.info("Robot %s search: saw the %s at %s", device, label, [round(v, 2) for v in position])
        return reply | {
            "found": True,
            "position": [round(float(v), 3) for v in position],
            "label": label,
            "seen": getattr(sighting, "seen", ""),
            "from": _seen_from(sighting, home_world),
        }
    perception = getattr(locator, "perception", None)
    if perception is None:
        return reply | {"message": "no picture model"}
    phrase = (getattr(result, "phrase_en", "") or q).strip()
    try:
        images = np.asarray(await perception.embed_images([v[3] for v in views]), dtype=np.float64)
        text = np.asarray(await perception.embed_text([f"a photo of a {phrase}"]), dtype=np.float64)[0]
    except Exception as e:
        logger.warning("Robot search: scoring views failed: %s", e)
        return reply | {"message": "could not score the views"}
    images /= np.linalg.norm(images, axis=1, keepdims=True) + 1e-9
    text /= np.linalg.norm(text) + 1e-9
    scores = images @ text
    reply["scores"] = [
        [round(x, 3), round(y, 3), round(b, 3), round(float(s), 4)]
        for (x, y, b, _), s in zip(views, scores, strict=True)
    ]
    logger.info("Robot %s search for %r: view scores %s", device, phrase, [round(float(s), 3) for s in scores])
    return reply


async def _robot_room_object(locator: Any, device: str, q: str, home_world: str) -> dict[str, Any] | None:
    """docs/61: the object of that name in the room built from this robot's own scan, as a `located` reply in its
    map's frame; None when the room is someone else's or has no such object.

    The locator searches a device's own world, and the robot lives in robot-map, so it never offered the robot the
    room built from its scan: objects merged over several views. In the Gazebo home that object was 0.2 m from the
    truth, the live sighting the locator gave instead 1.7 m (2026-12-22)."""
    from basir.memory.locator import matching_labels
    from basir.memory.store_sessions import SCAN_PREFIX
    from basir.rebuild.walk import POSED_TO_ROOM

    store = getattr(locator, "store", None)
    if store is None or not hasattr(store, "world_sessions"):
        return None
    try:
        sessions = await store.world_sessions(home_world, SCAN_PREFIX)
        if not any(s.startswith(f"{SCAN_PREFIX}{device}_") for s in sessions):
            return None
        english = q.strip().lower()
        labels = {english, *matching_labels(english, list(getattr(locator, "nouns", []) or []))}
        found = [
            o
            for o in await store.objects(world=home_world, limit=1000)
            if o.xyz is not None and ((o.label or "").lower() in labels or (o.name or "").lower() in labels)
        ]
    except Exception as e:  # a database hiccup: the locator still answers
        logger.warning("Robot room lookup failed: %s", e)
        return None
    if not found:
        return None
    best = max(found, key=lambda o: (o.sightings, o.last_seen))
    position = np.linalg.inv(POSED_TO_ROOM) @ np.array([*best.xyz[:3], 1.0])
    return {
        "type": "located",
        "q": q,
        "found": True,
        "position": [round(float(v), 3) for v in position[:3]],
        "label": best.name or best.label,
        "seen": "in the scanned room",
        "message": f"The {best.name or best.label} in the room the robot scanned.",
    }


def _save_lidar_scale(scales: Any, device: str, scale: float) -> None:
    """docs/61: the robot's depth scale, measured against its LiDAR; kept like a phone's calibration."""
    try:
        scales.set(device, scale, 0.0)
    except OSError as e:
        logger.warning("Could not save the LiDAR depth scale of %s: %s", device, e)


async def _calibrate(
    websocket: WebSocket, state: IngestState, device: str, estimator: ColourOnlyEstimator, distance: float
) -> None:
    """Measure the depth scale while the receive loop goes on feeding frames; report progress and the result."""

    def send(message: dict[str, Any]) -> None:
        task = asyncio.ensure_future(websocket.send_text(json.dumps(message)))
        task.add_done_callback(lambda t: t.exception())  # a closed socket is fine here

    was = estimator.depth_scale
    try:
        scale, why = await estimator.calibrate(
            distance, progress=lambda n, of: send({"type": "calibration_progress", "frames": n, "of": of})
        )
        reply = {"type": "calibration", "ok": scale is not None, "scale": scale, "was": was, "why": why}
        with suppress(Exception):
            await websocket.send_text(json.dumps(reply))
        logger.info("Calibration of %s at %.2f m: %s", device, distance, f"scale {scale:.3f}" if scale else why)
    finally:
        state.calibrations.pop(device, None)


async def _scan(websocket: WebSocket, state: IngestState, device: str, on: bool) -> None:
    """The room scan (docs/57): a recording named "scan"; when it ends, the room is built from it."""
    if on:
        current = state.recordings.get(device)
        if current is not None and current.walk != SCAN_WALK:
            reply: dict[str, Any] = {"type": "scan", "state": "error", "error": "stop the recording first"}
        elif state.on_scan is None:
            reply = {"type": "scan", "state": "error", "error": "this server cannot build a room"}
        else:
            status = await _start_recording(state, device, None, SCAN_WALK)
            reply = {"type": "scan", "state": "error", "error": status["error"]} if status.get("error") else {}
            if not reply:
                reply = {"type": "scan", "state": "scanning", "folder": status["folder"]}
                state.coverage.setdefault(device, ScanCoverage())  # kept when a scan resumes after a drop
                if state.guidance is not None:  # no guidance while scanning: it would talk over Basir
                    state.guidance.stop(device, "scanning the room")
                await websocket.send_text(json.dumps(status))  # the record button and REC dot follow it too
        await websocket.send_text(json.dumps(reply))
        return
    recorder = state.recordings.get(device)
    if recorder is None or recorder.walk != SCAN_WALK:
        await websocket.send_text(json.dumps({"type": "scan", "state": "error", "error": "not scanning"}))
        return
    status = state.stop_recording(device, blur=False) or {}
    frames = int(status.get("frames", 0))
    outcome, minutes = state.end_scan(device, recorder.root, frames)  # before any send: the phone may be closing
    with suppress(Exception):  # Stop closes the phone's socket right after its message
        await websocket.send_text(json.dumps(status))
        if outcome == "too_short":
            await websocket.send_text(json.dumps({"type": "scan", "state": "too_short", "frames": frames}))
            return
        await websocket.send_text(json.dumps({"type": "scan", "state": "building", "minutes": round(minutes)}))
        await websocket.close(TRY_AGAIN_LATER, BUILDING_REASON)


async def _start_recording(state: IngestState, device: str, session_id: Any, walk: Any = None) -> dict[str, Any]:
    if (waiting := state.scan_waits.pop(device, None)) is not None:  # docs/57: the scanning phone is back
        waiting.cancel()
    if (current := state.recordings.get(device)) is not None:
        return current.status()
    if state.datasets_dir is None:
        return {"type": "recording", "on": False, "error": "recording is not available on this server"}
    if session_id is not None and not (isinstance(session_id, str) and valid_session_id(session_id, device)):
        return {"type": "recording", "on": False, "error": "unknown session id"}
    if walk is not None and not (isinstance(walk, str) and WALK_NAME.match(walk)):
        return {"type": "recording", "on": False, "error": "unknown walk"}
    try:
        recorder = await asyncio.to_thread(SessionRecorder, state.datasets_dir, device, session_id, walk)
    except OSError as e:
        logger.warning("Could not start recording %s: %s", device, e)
        return {"type": "recording", "on": False, "error": f"could not create the folder: {e}"}
    state.recordings[device] = recorder
    return recorder.status()


async def _send_results(websocket: WebSocket, session: DeviceSession) -> None:
    while True:
        result = await session.results.get()
        await websocket.send_text(result.to_json())
