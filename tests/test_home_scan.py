"""The room scan (docs/57): a rebuilt walk kept as the home room, its objects, the phone's scan control."""

from __future__ import annotations

import asyncio
import contextlib
from dataclasses import dataclass, field
import json
from pathlib import Path
import time
from typing import Any

import cv2
from fastapi.testclient import TestClient
import numpy as np
import pytest

from basir.api.protocol import FrameHeader, encode_frame
from basir.core.types import CameraIntrinsics, Frame
from basir.memory.relocaliser import Relocaliser
from basir.memory.store import Keyframe
from basir.rebuild.home import home_frames, keyframe_files, single_views, store_home
from basir.rebuild.walk import Rebuilt


def _pose(x: float = 0.0, yaw_deg: float = 0.0) -> np.ndarray:
    pose = np.eye(4)
    a = np.radians(yaw_deg)
    pose[:3, :3] = [[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]]
    pose[0, 3] = x
    return pose


def test_one_home_keyframe_per_30_cm_or_15_degrees() -> None:
    poses = [_pose(0.11 * i) for i in range(10)]  # 1 m in 11 cm steps
    assert home_frames(poses) == [0, 3, 6, 9]
    turning = [_pose(0, 5.5 * i) for i in range(7)]  # 33 degrees in 5.5 degree steps
    assert home_frames(turning) == [0, 3, 6]


def test_a_thing_seen_from_one_keyframe_only_is_dropped() -> None:
    sightings = [
        (1, "cup", (0.0, 0.0, 1.0)),
        (2, "cup", (0.1, 0.0, 1.0)),  # the same cup from another view
        (3, "cup", (2.0, 0.0, 1.0)),  # another cup, seen once: dropped
        (4, "chair", (0.0, 0.0, 1.0)),  # another label at the same place, once: dropped
        (5, "lamp", (0.0, 0.0, 3.0)),
        (6, "lamp", (0.25, 0.0, 3.0)),
        (7, "lamp", (0.5, 0.0, 3.0)),  # chained: 7 is 0.5 m from 5 but 0.25 m from 6
    ]
    assert sorted(single_views(sightings)) == [3, 4]


def test_a_home_keyframe_s_depth_and_intrinsics_are_at_the_frame_s_size() -> None:
    rgb = np.full((480, 640, 3), 100, np.uint8)
    depth = np.full((294, 518), 2.5, np.float32)
    depth[0, 0] = 0.0
    k = np.array([[400.0, 0, 259], [0, 400.0, 147], [0, 0, 1]])
    jpeg, png, intrinsics = keyframe_files(rgb, depth, k)
    assert cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR).shape == (480, 640, 3)
    mm = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_UNCHANGED)
    assert mm.dtype == np.uint16 and mm.shape == (480, 640) and mm[240, 320] == 2500 and mm[0, 0] == 0
    assert intrinsics["width"] == 640 and intrinsics["fx"] == pytest.approx(400 * 640 / 518)
    assert intrinsics["cy"] == pytest.approx(147 * 480 / 294)


# --- storing the scan ---------------------------------------------------------------------------------------------


@dataclass
class HomeStore:
    keyframe_dir: Path
    sessions: dict[str, str] = field(default_factory=dict)  # session -> world
    keyframes: list[Any] = field(default_factory=list)
    sightings: list[tuple[int, str, str, tuple[float, float, float]]] = field(default_factory=list)
    deleted: list[str] = field(default_factory=list)
    detached: list[str] = field(default_factory=list)
    objects_cleared: int = 0
    saved: list[Any] = field(default_factory=list)

    async def world_sessions(self, world: str, prefix: str) -> list[str]:
        return [s for s, w in self.sessions.items() if w == world and s.startswith(prefix)]

    async def insert(self, new: Any) -> Keyframe:
        self.sessions[new.session] = new.world
        kid = f"k{len(self.keyframes)}"
        folder = self.keyframe_dir / new.session
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{kid}.jpg").write_bytes(new.jpeg)
        (folder / f"{kid}.png").write_bytes(new.depth_png)
        kf = Keyframe(
            id=kid,
            device=new.device,
            session=new.session,
            t_wall=new.t_wall,
            jpeg_path=f"{new.session}/{kid}.jpg",
            width=new.width,
            height=new.height,
            pose=new.pose,
            intrinsics=new.intrinsics,
            depth_path=f"{new.session}/{kid}.png",
        )
        self.keyframes.append(kf)
        return kf

    def path(self, kf: Keyframe) -> Path:
        return self.keyframe_dir / kf.jpeg_path

    async def depth(self, kf: Keyframe) -> np.ndarray | None:
        mm = cv2.imread(str(self.keyframe_dir / str(kf.depth_path)), cv2.IMREAD_UNCHANGED)
        return mm.astype(np.float32) / 1000.0

    async def detach_world(self, world: str, keep_prefix: str) -> list[str]:
        gone = [s for s, w in self.sessions.items() if w == world and not s.startswith(keep_prefix)]
        for s in gone:
            self.sessions[s] = s
        self.detached += gone
        return gone

    async def clear_world_objects(self, world: str) -> int:
        self.objects_cleared += 1
        return 0

    async def session_frame(self, session: str) -> Any:
        return type("F", (), {"world": self.sessions[session], "up": (0.0, 1.0, 0.0)})()

    async def session_transform(self, session: str) -> np.ndarray | None:
        return None

    async def add_sighting(self, session: str, device: str, label: str, xyz: list[float], *rest: Any) -> None:
        assert rest[-1] == "scan"
        self.sightings.append((len(self.sightings) + 1, session, label, (xyz[0], xyz[1], xyz[2])))

    async def objects(self, **_: Any) -> list[Any]:
        return list(self.saved)

    async def delete_objects(self, ids: list[str]) -> int:
        self.saved = [o for o in self.saved if o.id not in ids]
        return len(ids)

    async def save_object(self, obj: Any) -> None:
        self.saved = [o for o in self.saved if o.id != obj.id] + [obj]

    async def mark_catalogued(self, kid: str) -> None:
        pass

    async def session_sightings(self, session: str) -> list[tuple[int, str, tuple[float, float, float]]]:
        return [(i, label, xyz) for i, s, label, xyz in self.sightings if s == session]

    async def delete_sightings(self, ids: list[int]) -> int:
        self.sightings = [s for s in self.sightings if s[0] not in ids]
        return len(ids)

    async def delete_session(self, session: str) -> int:
        self.deleted.append(session)
        self.sessions.pop(session, None)
        return 1


class ScanPerception:
    """A cup 2 m in front of where the walk starts, in every frame; a chair only in the first."""

    def __init__(self) -> None:
        self.frames = 0

    async def embed_images(self, jpegs: list[bytes]) -> np.ndarray:
        return np.ones((len(jpegs), 4), np.float32) / 2

    async def detect_nouns(self, jpeg: bytes, nouns: list[str]) -> list[dict[str, Any]]:
        self.frames += 1
        u = 320 - 300 * 0.33 * (self.frames - 1) / 2  # the keyframes are 33 cm apart, the cup 2 m away
        boxes = [{"label": "cup", "score": 0.6, "box": [u - 20, 220.0, u + 20, 260.0]}]
        if self.frames == 1:
            boxes.append({"label": "chair", "score": 0.5, "box": [10.0, 10.0, 60.0, 60.0]})
        return boxes

    async def segment(self, jpeg: bytes, box: list[float]) -> bytes:
        raise RuntimeError("no SAM here")


def _walk(n: int) -> tuple[Rebuilt, list[Frame]]:
    """The camera steps 11 cm a frame along +x, looking along +z at a wall 2 m away."""
    k = np.array([[300.0, 0, 160], [0, 300.0, 120], [0, 0, 1]])
    intrinsics = CameraIntrinsics(fx=600, fy=600, cx=320, cy=240, width=640, height=480)
    poses, depths, frames = [], [], []
    for i in range(n):
        pose = np.eye(4)
        pose[0, 3] = 0.11 * i
        poses.append(pose)
        depths.append(np.full((240, 320), 2.0, np.float16))
        frames.append(Frame(i, float(i), np.full((480, 640, 3), 90 + i, np.uint8), intrinsics))
    rebuilt = Rebuilt(
        report=None,  # type: ignore[arg-type]
        timestamps=[float(i) for i in range(n)],
        poses=poses,
        xyz=np.zeros((0, 3)),
        rgb=np.zeros((0, 3)),
        depths=depths,
        intrinsics=[k] * n,
    )
    return rebuilt, frames


def test_a_rebuilt_scan_becomes_the_home_room(tmp_path: Path) -> None:
    store = HomeStore(tmp_path)
    store.sessions |= {"scan_phone_old": "home", "phone_p_1": "home", "phone_q_1": "phone_q_1"}
    rebuilt, frames = _walk(10)
    report = asyncio.run(
        store_home(rebuilt, frames, store, ScanPerception(), ["cup", "chair"], "phone", "home", started=1000.0)
    )
    assert report.session.startswith("scan_phone_") and store.sessions[report.session] == "home"
    assert report.keyframes == 4 and len(store.keyframes) == 4  # every 30 cm of a 1 m walk
    assert all(kf.pose is not None and kf.intrinsics["width"] == 640 for kf in store.keyframes)
    # the cup is seen from 4 keyframes (kept); the chair from one (dropped)
    assert {label for _, _, label, _ in store.sightings} == {"cup"} and report.dropped_single_view == 1
    cup = store.sightings[0][3]
    assert cup[2] == pytest.approx(2.0, abs=0.1) and abs(cup[0]) < 0.1  # in front of the first keyframe
    assert report.replaced == ["scan_phone_old"] and store.deleted == ["scan_phone_old"]
    assert report.detached == ["phone_p_1"] and store.sessions["phone_p_1"] == "phone_p_1"  # the old origin is gone
    assert store.objects_cleared == 1
    assert report.objects == 1 and [o.label for o in store.saved] == ["cup"]  # the one-view chair is no object


# --- joining it ---------------------------------------------------------------------------------------------------


class NoHome:
    async def world_up(self, world: str) -> None:
        return None


class Anything:
    async def embed_images(self, jpegs: list[bytes]) -> np.ndarray:
        raise AssertionError("never asked: there is no home to search")


def test_without_a_scan_no_session_claims_the_home_world() -> None:
    reloc = Relocaliser(NoHome(), Anything(), "home", claim=False)
    k = CameraIntrinsics(fx=500, fy=500, cx=320, cy=240, width=640, height=480)
    joined = asyncio.run(reloc.offer("phone", "s1", b"", k, np.eye(4), (0.0, -1.0, 0.0)))
    assert joined is None


# --- the phone's scan control ------------------------------------------------------------------------------------


def _frame(i: int) -> bytes:
    ok, jpeg = cv2.imencode(".jpg", np.full((48, 64, 3), 120, np.uint8))
    assert ok
    return encode_frame(FrameHeader(seq=i, timestamp=10.0 + i * 0.1), jpeg.tobytes())


def _until(ws: Any, kind: str, state: str | None = None) -> dict[str, Any]:
    for _ in range(50):
        message = json.loads(ws.receive_text())
        if message.get("type") == kind and (state is None or message.get("state") == state):
            return message
    raise AssertionError(f"no {kind} {state or ''}")


def test_a_scan_records_and_done_starts_the_room_build(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    import basir.api.ingest as ingest

    monkeypatch.setattr(ingest, "SCAN_MIN_FRAMES", 3)
    built: list[tuple[str, Path, int]] = []
    state = client.app.state.ingest  # type: ignore[attr-defined]
    state.on_scan = lambda device, folder, frames: built.append((device, folder, frames)) or 7.0
    with client.websocket_connect("/ws/stream/scan-a") as ws:
        ws.send_text(json.dumps({"type": "scan", "on": True}))
        assert _until(ws, "scan", "scanning")["folder"]
        for i in range(4):
            ws.send_bytes(_frame(i))
        time.sleep(0.5)
        ws.send_text(json.dumps({"type": "scan", "on": False}))
        assert _until(ws, "scan", "building")["minutes"] == 7
    assert built and built[0][0] == "scan-a" and built[0][2] == 4
    assert json.loads((built[0][1] / "session.json").read_text())["walk"] == "scan"


def test_a_scanning_phone_gets_no_guidance_only_its_coverage(client: TestClient) -> None:
    """docs/57: while scanning nothing is said to the phone (no hints, no guidance: it talked over Basir). The phone
    only hears how much is covered; where to point next stays for a robot, from the Console."""
    from types import SimpleNamespace

    from tests.test_scan_coverage import sensors

    ingest = client.app.state.ingest  # type: ignore[attr-defined]
    ingest.on_scan = lambda *a: 1.0
    stopped: list[tuple[str, str]] = []
    ingest.guidance = SimpleNamespace(stop=lambda device, why: stopped.append((device, why)))
    _, jpeg = cv2.imencode(".jpg", np.full((48, 64, 3), 120, np.uint8))
    with client.websocket_connect("/ws/stream/scan-h") as ws:
        ws.send_text(json.dumps({"type": "scan", "on": True}))
        _until(ws, "scan", "scanning")
        assert stopped == [("scan-h", "scanning the room")]  # a running guidance ends when the scan starts
        refused = client.post("/api/guide", json={"device": "scan-h", "phrase": "cup"})
        assert refused.status_code == 409 and "scanning" in refused.json()["detail"]
        for i in range(25):  # 2.4 s turning 0 -> 72 degrees to the left
            rotation, gravity = sensors(3.0 * i)
            header = FrameHeader(seq=i, timestamp=10.0 + i * 0.1, rotation=rotation, gravity=gravity)
            ws.send_bytes(encode_frame(header, jpeg.tobytes()))
        progress = _until(ws, "scan_progress")
        assert set(progress) == {"type", "covered", "ready"} and 0 < progress["covered"] < 1
        robot = client.get("/api/scan/scan-h/hint").json()
        assert robot["type"] == "scan_hint" and sum(robot["sectors"]) >= 2 and robot["say"]
        ws.send_text(json.dumps({"type": "scan", "on": False}))
        seen = []
        with contextlib.suppress(Exception):
            while True:
                seen.append(json.loads(ws.receive_text())["type"])
        assert "scan_hint" not in seen
    assert client.get("/api/scan/nobody/hint").status_code == 404
    assert not ingest.scanning("scan-h")
    ingest.guidance = None  # the fake has no close() for the app's shutdown


def test_a_scan_too_short_builds_nothing(client: TestClient) -> None:
    built: list[Any] = []
    client.app.state.ingest.on_scan = lambda *a: built.append(a) or 1.0  # type: ignore[attr-defined]
    with client.websocket_connect("/ws/stream/scan-b") as ws:
        ws.send_text(json.dumps({"type": "scan", "on": True}))
        _until(ws, "scan", "scanning")
        ws.send_bytes(_frame(0))
        time.sleep(0.3)
        ws.send_text(json.dumps({"type": "scan", "on": False}))
        assert _until(ws, "scan", "too_short")["frames"] == 1
    assert built == []


# --- the build's progress (docs/57) --------------------------------------------------------------------------------


def test_the_build_s_progress_is_weighed_by_stage_and_told_in_one_line(tmp_path: Path) -> None:
    from basir.rebuild.progress import Progress, describe, percent_of, read_progress

    assert percent_of("start", 0, 0, True) == 0.0
    halfway = percent_of("vggt", 5, 10, True)
    assert percent_of("depth", 10, 10, True) < halfway < percent_of("vggt", 10, 10, True)
    assert percent_of("objects", 4, 4, True) == pytest.approx(1.0)
    assert percent_of("mesh", 1, 1, False) == pytest.approx(1.0)  # no home stages in a plain rebuild
    assert percent_of("fuse", 1, 1, False) < percent_of("mesh", 1, 2, False)  # the solid room after the cloud
    path = tmp_path / "rebuild" / "progress.json"
    progress = Progress(path, "phone_p_1", home=True)
    progress.started -= 120  # two minutes in
    progress.step("vggt", 30, 60)
    snap = read_progress(path)
    assert snap is not None and snap["state"] == "running" and snap["eta_s"] > 0
    line = describe(snap)
    assert line.startswith("Building the scanned room: ") and "(30 of 60)" in line and "left" in line
    progress.passed("The room is ready: 40 views and 7 things found in it.")
    assert describe(read_progress(path)) == "The room is ready: 40 views and 7 things found in it."
    progress.failed("CUDA out of memory")
    assert "failed: CUDA out of memory" in describe(read_progress(path))


def test_the_console_banner_follows_the_build(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    from basir.rebuild.handover import GpuHandover
    from basir.rebuild.progress import PROGRESS_FILE, Progress

    release = asyncio.Event()

    async def run(self: GpuHandover, command: list[str]) -> int:
        progress = Progress(client.app.state.settings.outputs_dir / PROGRESS_FILE, "phone_p_1", True)  # type: ignore[attr-defined]
        progress.step("objects", 3, 10)
        progress.preview(np.zeros((5, 3)), np.full((5, 3), 200))  # docs/57: the room so far
        await release.wait()
        progress.passed("The room is ready: 12 views and 3 things found in it.", {"run_id": "ab" * 16})
        return 0

    monkeypatch.setattr(GpuHandover, "run", run)
    assert client.get("/partials/build").text.strip() == ""  # no build yet: no banner
    assert "rebuilding" in client.post("/api/pipelines/map_rebuild/run").text
    banner = ""
    for _ in range(50):
        banner = client.get("/partials/build").text
        if "of 10" in banner:
            break
        time.sleep(0.05)
    assert "<progress" in banner and "(3 of 10)" in banner and "Finding the things" in banner
    assert 'href="/map?source=building"' in banner  # Watch it build
    shown = client.get("/api/rebuild/progress").json()
    assert shown["state"] == "running" and shown["preview"] == 1
    assert len(client.get("/api/rebuild/preview").content) > 5 * 15  # 5 points: xyz float32 + rgb
    from basir.api.ingest import create_ingest_app

    with TestClient(create_ingest_app(client.app), base_url="http://192.168.1.20:18001") as phone:  # type: ignore[arg-type]
        assert phone.get("/build").json()["state"] == "running"
    client.portal.call(release.set)  # type: ignore[union-attr]
    task = client.app.state.map_rebuild_task  # type: ignore[attr-defined]
    client.portal.call(lambda: asyncio.wait_for(asyncio.shield(task), 5))  # type: ignore[union-attr]
    done = client.get("/partials/build").text
    assert "The room is ready: 12 views" in done and f'href="/map?run={"ab" * 16}"' in done  # Open the room in 3D


def test_a_saved_room_s_mesh_is_served_as_is(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    from basir.api import mapping

    monkeypatch.setattr(mapping, "_load_run_mesh", lambda uri, run_id: b"ply\nformat binary_little_endian 1.0\n")
    assert client.get(f"/api/map/runs/{'ab' * 16}/mesh").content.startswith(b"ply")
    assert client.get("/api/map/runs/not-a-run/mesh").status_code == 404

    def missing(uri: str, run_id: str) -> bytes:
        raise FileNotFoundError("no mesh.ply")

    monkeypatch.setattr(mapping, "_load_run_mesh", missing)
    assert client.get(f"/api/map/runs/{'cd' * 16}/mesh").status_code == 404


# --- every end of a scan builds (docs/57) --------------------------------------------------------------------------


def test_stopping_the_camera_during_a_scan_builds_too(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    import basir.api.ingest as ingest

    monkeypatch.setattr(ingest, "SCAN_MIN_FRAMES", 2)
    built: list[Any] = []
    client.app.state.ingest.on_scan = lambda *a: built.append(a) or 3.0  # type: ignore[attr-defined]
    with client.websocket_connect("/ws/stream/scan-c") as ws:
        ws.send_text(json.dumps({"type": "scan", "on": True}))
        _until(ws, "scan", "scanning")
        for i in range(3):
            ws.send_bytes(_frame(i))
        time.sleep(0.4)
        ws.send_text(json.dumps({"type": "record", "on": False}))  # an older page's Stop
        assert _until(ws, "scan", "building")["minutes"] == 3
    assert len(built) == 1 and built[0][2] == 3


def test_a_scan_whose_phone_left_is_built_unless_it_comes_back(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    import basir.api.ingest as ingest

    monkeypatch.setattr(ingest, "SCAN_MIN_FRAMES", 2)
    state = client.app.state.ingest  # type: ignore[attr-defined]
    built: list[Any] = []
    state.on_scan = lambda *a: built.append(a) or 3.0
    state.scan_grace_s = 0.5
    with client.websocket_connect("/ws/stream/scan-d") as ws:  # leaves, comes back in time: no build
        ws.send_text(json.dumps({"type": "scan", "on": True}))
        _until(ws, "scan", "scanning")
        for i in range(3):
            ws.send_bytes(_frame(i))
        time.sleep(0.3)
    session = json.loads(
        (sorted((client.app.state.settings.datasets_dir).glob("phone_scan-d_*"))[-1] / "session.json").read_text()
    )  # type: ignore[attr-defined]
    assert session["walk"] == "scan" and "scan-d" in state.scan_waits
    with client.websocket_connect("/ws/stream/scan-d") as ws:
        folder = sorted(client.app.state.settings.datasets_dir.glob("phone_scan-d_*"))[-1]  # type: ignore[attr-defined]
        ws.send_text(json.dumps({"type": "record", "on": True, "session": folder.name, "walk": "scan"}))
        _until(ws, "recording")
        time.sleep(0.8)
        assert built == []  # the grace ended while it was back: nothing built
        ws.send_bytes(_frame(9))
        time.sleep(0.3)
    time.sleep(0.9)  # left for good: built after the grace
    assert len(built) == 1 and built[0][0] == "scan-d" and built[0][2] == 4


# --- phone and laptop in step during a build (docs/57) ------------------------------------------------------------


def test_a_phone_on_the_phone_port_is_refused_while_the_room_is_built(client: TestClient) -> None:
    """The first live scan's phone reconnected mid-build: the flag was read from the phone app, not the Console."""
    from starlette.websockets import WebSocketDisconnect

    from basir.api.ingest import create_ingest_app

    client.app.state.rebuilding = True  # type: ignore[attr-defined]
    try:
        phone = TestClient(create_ingest_app(client.app), base_url="http://192.168.1.20:18001")  # type: ignore[arg-type]
        late = "ws://192.168.1.20:18001/ws/stream/late-phone"  # a LAN host header, as a real phone sends
        with phone, pytest.raises(WebSocketDisconnect) as refused, phone.websocket_connect(late):
            pass
        assert refused.value.code == 1013 and "building" in refused.value.reason
    finally:
        client.app.state.rebuilding = False  # type: ignore[attr-defined]


def test_scanning_or_recording_is_refused_while_the_room_is_built(client: TestClient) -> None:
    with client.websocket_connect("/ws/stream/busy-a") as ws:
        client.app.state.rebuilding = True  # type: ignore[attr-defined]
        try:
            ws.send_text(json.dumps({"type": "scan", "on": True}))
            assert "being built" in _until(ws, "scan", "error")["error"]
            ws.send_text(json.dumps({"type": "record", "on": True}))
            assert "being built" in _until(ws, "recording")["error"]
        finally:
            client.app.state.rebuilding = False  # type: ignore[attr-defined]


def test_the_done_button_is_not_inside_the_guidance_panel() -> None:
    html = (Path(__file__).resolve().parent.parent / "basir/api/phone/index.html").read_text()
    guide = html[
        html.index('<section id="guide-arrows"') : html.index("</section>", html.index('<section id="guide-arrows"'))
    ]
    assert 'id="scan-done"' in html and 'id="scan-done"' not in guide


# --- calibration first, once per phone (docs/57) ------------------------------------------------------------------


def test_an_uncalibrated_phone_must_measure_before_scanning(client: TestClient) -> None:
    from types import SimpleNamespace

    state = client.app.state.ingest  # type: ignore[attr-defined]
    with client.websocket_connect("/ws/stream/cal-a") as ws:
        ws.send_bytes(_frame(0))
        time.sleep(0.2)
        state.estimators["cal-a"] = SimpleNamespace(calibrated=False, depth_scale=1.0)
        try:
            ws.send_text(json.dumps({"type": "scan", "on": True}))
            refused = _until(ws, "scan", "error")
            assert refused["calibrate"] and "calibrate" in refused["error"]
            ws.send_text(json.dumps({"type": "calibration_status"}))
            assert _until(ws, "calibration")["required"] is True
        finally:
            state.estimators.pop("cal-a", None)


def test_the_console_can_make_a_phone_calibrate_again(client: TestClient) -> None:
    scales = client.app.state.depth_scales  # type: ignore[attr-defined]
    scales.set("cal-b", 1.25, 2.0)
    page = client.post("/api/devices/cal-b/calibration/forget").text
    assert scales.get("cal-b") is None and "Paired" in page
