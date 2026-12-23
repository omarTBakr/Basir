"""The robot client (robot/basir_robot, docs/59): its wire format, poses, link file, local web and a live stream."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import stat
import time
import urllib.error
import urllib.request

from basir_robot.camera import Shot, encode_jpeg
from basir_robot.link import Link, fingerprint_of, pretty
from basir_robot.local_web import RobotWeb
from basir_robot.pose import FixedPose, NoPose, gravity_in_camera, ros_to_camera, transform
from basir_robot.stream import Streamer
from basir_robot.wire import Intrinsics, encode
import numpy as np
import pytest

from basir.api.protocol import decode_frame
from tests.conftest import LanServer

ORIGIN = "https://192.168.1.20:18001"


class StillCamera:
    """One grey frame, renumbered on every read so the streamer sends it again."""

    def __init__(self) -> None:
        self.jpeg = encode_jpeg(np.full((48, 64, 3), 128, np.uint8))
        self.n = 0
        self.fps = 10.0

    def latest(self) -> Shot:
        self.n += 1
        return Shot(time.monotonic(), self.jpeg, 64, 48, self.n)

    def close(self) -> None:
        pass


def test_wire_matches_the_server_decoder() -> None:
    pose = transform(1.0, 2.0, 0.6, 0, 0, 0, 1)
    camera = ros_to_camera(pose)
    message = encode(
        7,
        12.5,
        b"\xff\xd8jpeg",
        pose=[float(v) for v in camera.reshape(16)],
        world="robot-map",
        up=[0.0, 0.0, 1.0],
        gravity=gravity_in_camera(camera),
        intrinsics=Intrinsics(500, 500, 320, 240, 640, 480),
    )
    header, jpeg, depth = decode_frame(message)
    assert (header.seq, header.timestamp, jpeg, depth) == (7, 12.5, b"\xff\xd8jpeg", None)
    assert header.world == "robot-map" and header.up == [0.0, 0.0, 1.0]
    assert header.intrinsics is not None and header.intrinsics["fx"] == 500
    assert np.allclose(np.reshape(header.pose, (4, 4)), camera)


def test_wire_without_pose_is_colour_only() -> None:
    header, _, _ = decode_frame(encode(1, 0.0, b"j", world="ignored-without-pose"))
    assert header.pose is None and header.world is None


def test_wire_refuses_nan() -> None:
    with pytest.raises(ValueError):
        encode(1, 0.0, b"j", pose=[float("nan")] * 16)


def test_ros_camera_link_becomes_opencv_axes() -> None:
    # A camera link at the map origin looking along the map's x axis (ROS: x forward, z up).
    camera = ros_to_camera(np.eye(4))
    assert np.allclose(camera[:3, 2], [1, 0, 0])  # OpenCV z (forward) = map x
    assert np.allclose(camera[:3, 1], [0, 0, -1])  # OpenCV y (down) = map -z
    assert np.allclose(gravity_in_camera(camera), [0, -1, 0])  # up is camera -y when level


def test_gravity_follows_a_tilted_camera() -> None:
    # +30 deg about the ROS y axis (left) turns x forward down towards -z: the camera looks 30 deg down.
    pitch_down = transform(0, 0, 0.6, 0, np.sin(np.radians(15)), 0, np.cos(np.radians(15)))
    g = gravity_in_camera(ros_to_camera(pitch_down))
    assert np.allclose(g, [0, -np.cos(np.radians(30)), -np.sin(np.radians(30))])  # up leans backwards


def test_link_file_is_private(tmp_path: Path) -> None:
    link = Link("https://10.0.0.2:18001", "robot-1", "secret", fingerprint_of(b"der"))
    path = link.save(tmp_path)
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert Link.load(tmp_path) == link
    assert link.stream_url == "wss://10.0.0.2:18001/ws/stream/robot-1"
    assert pretty("abcd") == "AB:CD"


def _get(url: str, origin: str | None = None, data: bytes | None = None) -> tuple[int, dict[str, str], bytes]:
    request = urllib.request.Request(url, data=data, method="POST" if data is not None else "GET")
    if origin:
        request.add_header("Origin", origin)
    if data is not None:
        request.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(request, timeout=5) as r:
            return r.status, dict(r.headers), r.read()
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers), e.read()


@pytest.fixture
def robot_web() -> object:
    sent: list[dict[str, object]] = []
    web = RobotWeb(
        StillCamera(),
        lambda: {"ok": True},
        allowed_origin=ORIGIN + "/robot",
        link=lambda: {"device": "robot-1", "token": "t0ken"},
        control=lambda m: sent.append(m) or (m.get("why") or True),
    )
    server = web.serve(port=0)
    base = f"http://127.0.0.1:{server.server_address[1]}"
    yield base, sent
    web.close()


def test_local_web_serves_the_page_only(robot_web: tuple[str, list[dict[str, object]]]) -> None:
    base, sent = robot_web
    status, headers, body = _get(f"{base}/status", ORIGIN)
    assert status == 200 and json.loads(body) == {"ok": True}
    assert headers["Access-Control-Allow-Origin"] == ORIGIN
    assert _get(f"{base}/status", "https://evil.example")[0] == 403
    assert json.loads(_get(f"{base}/link", ORIGIN)[2]) == {"device": "robot-1", "token": "t0ken"}
    assert _get(f"{base}/link")[0] == 404  # no Origin: not the page, no token
    assert _get(f"{base}/link", "https://evil.example")[0] == 403
    assert _get(f"{base}/control", "https://evil.example", b'{"type": "scan", "on": true}')[0] == 403
    assert _get(f"{base}/control", ORIGIN, b'{"type": "scan", "on": true}')[0] == 200
    assert sent == [{"type": "scan", "on": True}]
    assert _get(f"{base}/control", ORIGIN, b"[1]")[0] == 400
    status, _, body = _get(f"{base}/control", ORIGIN, b'{"type": "scan", "on": true, "why": "still starting"}')
    assert status == 409 and json.loads(body) == {"sent": False, "error": "still starting"}  # refused, with why
    status, headers, body = _get(f"{base}/frame.jpg")
    assert status == 200 and body[:2] == b"\xff\xd8"


def test_local_web_feed_is_mjpeg(robot_web: tuple[str, list[dict[str, object]]]) -> None:
    base, _ = robot_web
    with urllib.request.urlopen(f"{base}/feed.mjpg", timeout=5) as r:
        assert r.headers["Content-Type"].startswith("multipart/x-mixed-replace")
        chunk = r.read(400)
    assert b"--basirframe" in chunk and b"\xff\xd8" in chunk


def test_streamer_builds_posed_and_unposed_frames() -> None:
    link = Link("http://127.0.0.1:1", "robot-1", "t", "")
    unposed = Streamer(link, StillCamera(), NoPose())
    header, _, _ = decode_frame(unposed.message(1, 0.0, b"j", 640, 480))
    assert header.pose is None and header.intrinsics is not None and header.intrinsics["width"] == 640
    posed = Streamer(link, StillCamera(), FixedPose(np.eye(4), "robot-map"), Intrinsics(900, 900, 640, 360, 1280, 720))
    header, _, _ = decode_frame(posed.message(2, 0.0, b"j", 640, 360))
    assert header.world == "robot-map" and header.gravity is not None
    assert header.intrinsics is not None and header.intrinsics["fx"] == pytest.approx(450)  # scaled to the frame


def test_streamer_streams_to_the_phone_listener(lan_server: LanServer) -> None:
    token = lan_server.console.state.ingest.tokens.create("robot-1")
    link = Link(lan_server.phone_url, "robot-1", token, "")
    streamer = Streamer(link, StillCamera(), NoPose(), fps=20)

    async def go() -> None:
        task = asyncio.create_task(streamer.run())
        deadline = time.monotonic() + 10
        while streamer.telemetry.results < 3 and time.monotonic() < deadline:
            await asyncio.sleep(0.05)
        assert await streamer.send_control({"type": "record_status"})
        await asyncio.sleep(0.3)
        streamer.stop()
        await asyncio.wait_for(task, 5)

    asyncio.run(go())
    assert streamer.telemetry.sent >= 3 and streamer.telemetry.results >= 3
    assert any(r.get("type") == "recording" for r in streamer.telemetry.replies)


def test_streamer_with_a_wrong_token_is_refused(lan_server: LanServer) -> None:
    link = Link(lan_server.phone_url, "robot-1", "wrong", "")
    streamer = Streamer(link, StillCamera(), NoPose(), fps=20)

    async def go() -> None:
        task = asyncio.create_task(streamer.run())
        deadline = time.monotonic() + 5
        while not streamer.telemetry.closed_reason and time.monotonic() < deadline:
            await asyncio.sleep(0.05)
        streamer.stop()
        await asyncio.wait_for(task, 5)

    asyncio.run(go())
    assert streamer.telemetry.closed_reason.startswith("1008")
    assert streamer.telemetry.results == 0


def test_a_pose_source_that_always_poses_sends_no_unposed_frame() -> None:
    class Starting(NoPose):
        posed_only = True  # like RosLink while ROS is still starting

    streamer = Streamer(Link("http://127.0.0.1:1", "robot-1", "t", ""), StillCamera(), Starting())
    assert streamer.message(1, 0.0, b"j", 640, 480) is None
    assert streamer.telemetry.unposed == 1
