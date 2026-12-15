"""Recording a phone stream in the TUM layout, the stream's control messages, and reconnect takeover."""

from __future__ import annotations

from collections.abc import Iterator
import json
from pathlib import Path
import time

import cv2
from fastapi.testclient import TestClient
import numpy as np
import pytest
from starlette.websockets import WebSocketDisconnect
from websockets.exceptions import ConnectionClosed
from websockets.sync.client import connect

from basir.api.ingest import create_ingest_app
from basir.api.protocol import FrameHeader, encode_frame
from basir.core.geometry import make_transform, matrix_to_quaternion, quaternion_to_matrix
from basir.ingest.recorder import (
    RecordedFrame,
    SessionRecorder,
    depth_png,
    list_recordings,
    new_session_id,
    valid_session_id,
)
from basir.ingest.sources.tum import TUMDatasetSource
from tests.conftest import LanServer

W, H, DW, DH = 64, 48, 16, 12  # colour and depth sizes (the phone sends 640x480 and 160x120)
INTRINSICS = {"fx": 50.0, "fy": 51.0, "cx": 32.0, "cy": 24.0, "width": W, "height": H}


def _jpeg(value: int = 120) -> bytes:
    ok, data = cv2.imencode(".jpg", np.full((H, W, 3), value, np.uint8))
    assert ok
    return data.tobytes()


def _pose(i: int) -> list[float]:
    angle = 0.1 * i
    rotation = quaternion_to_matrix(0.0, np.sin(angle / 2), 0.0, np.cos(angle / 2))
    return make_transform(rotation, [0.1 * i, -0.2, 1.5]).reshape(-1).tolist()


def _depth(mm: int = 1500) -> bytes:
    return np.full((DH, DW), mm, "<u2").tobytes()  # wire scale 0.001: millimetres


def _frame(i: int, *, depth: bool = True, pose: bool = True) -> RecordedFrame:
    return RecordedFrame(
        timestamp=10.0 + i * 0.2,
        received_wall=time.time(),
        jpeg=_jpeg(),
        pose=_pose(i) if pose else None,
        intrinsics=INTRINSICS,
        depth=_depth(1500 + i) if depth else None,
        depth_meta={"width": DW, "height": DH, "scale": 0.001} if depth else None,
    )


# --- geometry -------------------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(20))
def test_matrix_to_quaternion_inverts_quaternion_to_matrix(seed: int) -> None:
    q = np.random.default_rng(seed).normal(size=4)
    q /= np.linalg.norm(q)
    back = matrix_to_quaternion(quaternion_to_matrix(*q))
    assert np.allclose(quaternion_to_matrix(*back), quaternion_to_matrix(*q), atol=1e-9)
    assert back[3] >= 0


# --- the recorder ---------------------------------------------------------------------------


def test_a_recording_replays_through_the_tum_source(tmp_path: Path) -> None:
    recorder = SessionRecorder(tmp_path, "realme-14")
    for i in range(5):
        recorder.submit(_frame(i))
    recorder.submit(_frame(9, depth=False))
    recorder.submit(_frame(10, pose=False))
    status = recorder.close()
    assert (status["frames"], status["depth_frames"], status["pose_frames"], status["on"]) == (7, 6, 6, False)

    source = TUMDatasetSource(recorder.root)
    assert source.intrinsics_source == "intrinsics.json"
    frames = list(source)
    assert len(frames) == 5
    first, last = frames[0], frames[-1]
    assert first.rgb.shape == (H, W, 3) and first.depth is not None and first.depth.shape == (H, W)
    assert np.allclose(first.depth, 1.500) and np.allclose(last.depth, 1.504)  # mm → m, upsampled exactly
    assert source.intrinsics.fx == 50.0 and source.intrinsics.depth_scale == 1000.0
    assert last.pose is not None and np.allclose(last.pose.matrix.reshape(-1), _pose(4), atol=1e-5)
    assert last.timestamp == pytest.approx(10.8)
    info = json.loads((recorder.root / "session.json").read_text())
    assert info["frames"] == 7 and info["device"] == "realme-14"
    assert len((recorder.root / "t_wall.txt").read_text().splitlines()) == 8  # header + every frame
    assert len((recorder.root / "associations.txt").read_text().splitlines()) == 7  # header + 6 with depth


def test_a_colour_only_recording_replays_without_depth_or_pose(tmp_path: Path) -> None:
    recorder = SessionRecorder(tmp_path, "realme-14")
    for i in range(3):
        recorder.submit(RecordedFrame(10.0 + i * 0.1, time.time(), _jpeg(), None, None, None, None))
    status = recorder.close()
    assert status["frames"] == 3 and status["colour_only"]
    with pytest.raises(ValueError, match="colour-only"):
        TUMDatasetSource(recorder.root)  # poses required by default
    frames = list(TUMDatasetSource(recorder.root, require_pose=False))
    assert len(frames) == 3 and frames[0].rgb.shape == (H, W, 3)
    assert all(f.depth is None and f.pose is None for f in frames)
    assert json.loads((recorder.root / "session.json").read_text())["intrinsics"] == "unknown (camera mode)"
    again = SessionRecorder(tmp_path, "realme-14", recorder.session_id)
    assert again.written == 3  # resume counts colour-only frames too
    again.close()


def test_replay_script_plays_a_colour_only_recording(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from scripts.replay import main

    recorder = SessionRecorder(tmp_path, "realme-14")
    for i in range(2):
        recorder.submit(RecordedFrame(10.0 + i * 0.1, time.time(), _jpeg(), None, None, None, None))
    recorder.close()
    assert main([str(recorder.root), "--no-window", "--speed", "0"]) == 0
    assert "colour only" in capsys.readouterr().out


def test_recording_again_with_the_session_id_appends(tmp_path: Path) -> None:
    first = SessionRecorder(tmp_path, "realme-14")
    for i in range(3):
        first.submit(_frame(i))
    first.close()
    again = SessionRecorder(tmp_path, "realme-14", first.session_id)
    assert again.resumed and again.written == 3
    for i in range(3, 5):
        again.submit(_frame(i))
    assert again.close()["frames"] == 5
    assert len(TUMDatasetSource(again.root)) == 5
    assert list_recordings(tmp_path)[0]["session"] == first.session_id


def test_session_ids_belong_to_their_device() -> None:
    sid = new_session_id("realme-14", 1_800_000_000)
    assert valid_session_id(sid, "realme-14")
    assert not valid_session_id(sid, "other-phone")
    assert not valid_session_id("../../etc", "realme-14")
    assert not valid_session_id("phone_realme-14_../x", "realme-14")


def test_depth_is_upsampled_without_blending() -> None:
    raw = np.array([[1000, 3000]], "<u2").tobytes()
    out = depth_png(raw, {"width": 2, "height": 1, "scale": 0.001}, (4, 2))
    assert out.dtype == np.uint16 and set(np.unique(out)) == {1000, 3000}  # no 2000 in between


# --- the stream: control messages ------------------------------------------------------------


def _wire_frame(i: int) -> bytes:
    header = FrameHeader(
        seq=i,
        timestamp=10.0 + i * 0.2,
        pose=_pose(i),
        intrinsics=INTRINSICS,
        depth={"width": DW, "height": DH, "scale": 0.001},
    )
    return encode_frame(header, _jpeg(), _depth())


def _until(ws: object, kind: str) -> dict:
    for _ in range(50):
        message = json.loads(ws.receive_text())  # type: ignore[attr-defined]
        if message.get("type") == kind:
            return message
    raise AssertionError(f"no {kind}")


def test_record_on_and_off_over_the_stream(client: TestClient) -> None:
    with client.websocket_connect("/ws/stream/rec-a") as ws:
        ws.send_text(json.dumps({"type": "record", "on": True}))
        started = _until(ws, "recording")
        assert started["on"] and started["session"].startswith("phone_rec-a_")
        for i in range(4):
            ws.send_bytes(_wire_frame(i))
        time.sleep(0.5)
        ws.send_text(json.dumps({"type": "record", "on": False}))
        stopped = _until(ws, "recording")
    assert not stopped["on"] and stopped["frames"] == 4
    assert len(TUMDatasetSource(stopped["folder"])) == 4
    assert client.get("/api/recordings").json()["recordings"][0]["frames"] == 4
    assert "rec-a" in client.get("/partials/devices").text


def test_a_foreign_session_id_is_refused(client: TestClient) -> None:
    with client.websocket_connect("/ws/stream/rec-b") as ws:
        ws.send_text(json.dumps({"type": "record", "on": True, "session": "phone_someone-else_20261206-120000"}))
        reply = _until(ws, "recording")
    assert not reply["on"] and "unknown session" in reply["error"]


def test_disconnecting_pauses_the_recording(client: TestClient) -> None:
    with client.websocket_connect("/ws/stream/rec-c") as ws:
        ws.send_text(json.dumps({"type": "record", "on": True}))
        session = _until(ws, "recording")["session"]
        ws.send_bytes(_wire_frame(0))
        time.sleep(0.3)
    assert "rec-c" not in client.app.state.ingest.recordings  # type: ignore[attr-defined]
    with client.websocket_connect("/ws/stream/rec-c") as ws:
        ws.send_text(json.dumps({"type": "record", "on": True, "session": session}))
        assert _until(ws, "recording")["frames"] == 1  # resumed where it stopped
        ws.send_text(json.dumps({"type": "record", "on": False}))
        _until(ws, "recording")


def test_phone_status_shows_on_the_devices_tab(client: TestClient) -> None:
    with client.websocket_connect("/ws/stream/bat-a") as ws:
        ws.send_text(json.dumps({"type": "status", "battery": 0.15, "charging": False, "pressure": "serious"}))
        ws.send_bytes(_wire_frame(0))
        time.sleep(0.3)
        stats = next(d for d in client.get("/api/live").json()["devices"] if d["device"] == "bat-a")
        assert (stats["battery"], stats["charging"], stats["pressure"]) == (0.15, False, "serious")
        page = client.get("/partials/devices").text
        assert "15%" in page and "serious" in page


def test_sensors_turned_off_on_the_phone_show_as_its_user_s_choice(client: TestClient) -> None:
    """Settings → Phone sensors (docs/38): a sensor turned off is named on the Devices tab, not taken for a missing
    permission; unknown names are dropped."""
    with client.websocket_connect("/ws/stream/sens-a") as ws:
        status = {"type": "status", "rotation_source": "none", "sensors": {"off": ["gyro", "motion", "camera?"]}}
        ws.send_text(json.dumps(status))
        ws.send_bytes(_wire_frame(0))
        time.sleep(0.3)
        stats = next(d for d in client.get("/api/live").json()["devices"] if d["device"] == "sens-a")
        assert stats["sensors_off"] == ["gyro", "motion"] and stats["rotation_source"] == "none"
        assert "gyro, motion off (by its user)" in client.get("/partials/devices").text


# --- reconnect takeover ----------------------------------------------------------------------

PHONE_WS = "ws://192.168.1.20:18001"


@pytest.fixture
def phones(client: TestClient) -> Iterator[TestClient]:
    with TestClient(create_ingest_app(client.app), base_url="http://192.168.1.20:18001") as phone:  # type: ignore[arg-type]
        yield phone


def test_a_reconnect_with_the_token_replaces_the_stale_connection(lan_server: LanServer) -> None:
    token = lan_server.console.state.ingest.tokens.create("realme-14")
    auth = json.dumps({"type": "auth", "token": token})
    url = lan_server.phone_url.replace("http", "ws") + "/ws/stream/realme-14"
    status = json.dumps({"type": "record_status"})
    with connect(url) as old:
        old.send(auth)
        old.send(status)
        assert json.loads(old.recv(timeout=10))["type"] == "recording"  # the old connection is up
        with connect(url) as new:
            new.send(auth)
            with pytest.raises(ConnectionClosed) as replaced:
                while True:
                    old.recv(timeout=10)
            assert replaced.value.rcvd is not None and replaced.value.rcvd.code == 4001
            new.send(status)
            assert json.loads(new.recv(timeout=10))["on"] is False  # the new one works
            assert "realme-14" in lan_server.console.state.ingest.devices.sessions


def test_without_the_token_a_second_connection_is_still_refused(client: TestClient) -> None:
    with (
        client.websocket_connect("/ws/stream/dup-z"),
        pytest.raises(WebSocketDisconnect) as refused,
        client.websocket_connect("/ws/stream/dup-z") as ws,
    ):
        ws.receive_text()
    assert refused.value.code == 1008


def test_estimated_poses_and_guidance_events_are_recorded_for_scoring(tmp_path: Path) -> None:
    recorder = SessionRecorder(tmp_path, "realme-14")
    pose = np.eye(4).reshape(-1).tolist()
    k = {"fx": 500.0, "fy": 500.0, "cx": 320.0, "cy": 240.0, "width": 640, "height": 480}
    recorder.estimated(1.5, "phone_x.s2", pose, k, [0.0, -1.0, 0.0])
    recorder.estimated(1.6, "phone_x.s2", None, k, None)  # no pose: nothing to write
    recorder.guide({"type": "guide", "arrow": "scan", "trust": "rough", "say": "استدر ببطء"})
    recorder.close()
    lines = [x for x in (recorder.root / "estimated.txt").read_text().splitlines() if not x.startswith("#")]
    assert len(lines) == 1 and lines[0].split()[:2] == ["1.500000", "phone_x.s2"] and len(lines[0].split()) == 27
    events = [json.loads(x) for x in (recorder.root / "guide.jsonl").read_text(encoding="utf-8").splitlines()]
    assert events == [{"type": "guide", "arrow": "scan", "trust": "rough", "say": "استدر ببطء"}]
