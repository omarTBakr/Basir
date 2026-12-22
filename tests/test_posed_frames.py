"""Frames with their own pose and no depth, the robot's (docs/59): depth only, no tracker; LiDAR depth scale."""

from __future__ import annotations

import asyncio
import functools
import json
import time

from basir_robot.camera import encode_jpeg
from basir_robot.pose import FixedPose
from basir_robot.wire import Intrinsics, encode
import numpy as np
from websockets.sync.client import connect

from basir.api.framebus import QueuedFrame
from basir.api.posed import PosedDepthEstimator, lidar_scale, needs_depth, scaled_depth
from basir.api.protocol import FrameHeader
from tests.conftest import LanServer

POSE = [1.0, 0, 0, 0.5, 0, 1, 0, 0, 0, 0, 1, 0.6, 0, 0, 0, 1]


def _frame(pose: list[float] | None = POSE, depth: bytes | None = None) -> QueuedFrame:
    return QueuedFrame(
        "robot-1", FrameHeader(seq=1, timestamp=0.0, pose=pose, world="robot-map"), b"\xff\xd8", 0.0, depth
    )


async def _depth(jpeg: bytes, width: int) -> tuple[bytes, dict[str, float]]:
    return np.full((3, 4), 1000, "<u2").tobytes(), {"width": 4, "height": 3, "scale": 0.001}


def test_needs_depth_only_for_posed_frames_without_depth() -> None:
    assert needs_depth(_frame())
    assert not needs_depth(_frame(pose=None))
    assert not needs_depth(_frame(depth=b"\x00\x00"))


def test_scaled_depth_multiplies_and_clips() -> None:
    raw = np.array([[0, 1000, 60000]], "<u2").tobytes()
    out = np.frombuffer(scaled_depth(raw, {"width": 3, "height": 1, "scale": 0.001}, 1.2), "<u2")
    assert out.tolist() == [0, 1200, 65535]


def test_estimator_adds_scaled_depth_and_keeps_the_pose() -> None:
    got: list[tuple[QueuedFrame, str, str]] = []
    estimator = PosedDepthEstimator(
        "robot-1", "s1", _depth, lambda f, w, s: got.append((f, w, s)), depth_scale=1.5, session_of=lambda w: "s1"
    )
    done = asyncio.run(estimator.process(_frame()))
    assert (
        done.header.pose == POSE
        and done.header.estimated
        and done.header.depth
        == {
            "width": 4,
            "height": 3,
            "scale": 0.001,
        }
    )
    assert done.depth is not None and set(np.frombuffer(done.depth, "<u2").tolist()) == {1500}
    assert got == [(done, "robot-map", "s1")]


def test_lidar_scale_recovers_the_factor() -> None:
    rng = np.random.default_rng(0)
    true = 2.0 + rng.random((480, 640)) * 2  # metres
    estimate = true / 1.18  # the estimate reads 18 % short
    columns = np.linspace(20, 620, 60)
    row = 300
    ranges = np.array([true[row, round(c)] for c in columns])
    assert abs(lidar_scale(estimate, columns, row, ranges) - 1.18) < 0.02


def test_lidar_scale_refuses_too_few_rays() -> None:
    depth = np.full((10, 10), 2.0)
    assert lidar_scale(depth, np.arange(5), 5, np.full(5, 2.0)) is None


def test_posed_robot_frames_get_depth_without_the_tracker(lan_server: LanServer) -> None:
    state = lan_server.console.state.ingest
    sunk: list[tuple[QueuedFrame, str, str]] = []

    def sink(original: object, frame: QueuedFrame, world: str, session: str) -> None:
        sunk.append((frame, world, session))

    state.posed = lambda device, session, fan_out, session_of: PosedDepthEstimator(
        device, session, _depth, functools.partial(sink, fan_out), hz=50, session_of=session_of
    )
    token = state.tokens.create("robot-1")
    jpeg = encode_jpeg(np.full((48, 64, 3), 100, np.uint8))
    located = FixedPose(np.eye(4)).locate(0.0)
    assert located is not None
    ws_url = lan_server.phone_url.replace("http", "ws")
    with connect(f"{ws_url}/ws/stream/robot-1") as ws:
        ws.send(json.dumps({"type": "auth", "token": token}))
        for seq in range(1, 6):
            ws.send(
                encode(
                    seq,
                    float(seq),
                    jpeg,
                    pose=located.row_major(),
                    world="robot-map",
                    up=[0.0, 0.0, 1.0],
                    intrinsics=Intrinsics(60, 60, 32, 24, 64, 48),
                )
            )
            time.sleep(0.05)
        deadline = time.monotonic() + 5
        while not sunk and time.monotonic() < deadline:
            time.sleep(0.05)
        assert "robot-1" in state.posed_estimators
        assert "robot-1" not in state.estimators  # no colour-only tracker for a posed device
        pose = state.poses["robot-1"]
    frame, world, _ = sunk[0]
    assert world == "robot-map" and frame.depth is not None and frame.header.estimated
    assert np.allclose(pose.pose, np.reshape(located.row_major(), (4, 4)))
    assert pose.up == (0.0, 0.0, 1.0)


def test_robot_page_is_served(lan_server: LanServer) -> None:
    import httpx

    page = httpx.get(f"{lan_server.phone_url}/robot/", timeout=5)
    assert page.status_code == 200 and "Scan" in page.text and "/robot/robot.js" in page.text
    script = httpx.get(f"{lan_server.phone_url}/robot/robot.js", timeout=5)
    assert script.status_code == 200 and "createAsk" in script.text
    assert script.headers["cache-control"] == "no-cache"


def test_lidar_scale_message_before_frames_is_refused(lan_server: LanServer) -> None:
    state = lan_server.console.state.ingest
    token = state.tokens.create("robot-2")
    ws_url = lan_server.phone_url.replace("http", "ws")
    with connect(f"{ws_url}/ws/stream/robot-2") as ws:
        ws.send(json.dumps({"type": "auth", "token": token}))
        ws.send(json.dumps({"type": "lidar_scale", "points": [[1, 2, 3]], "image_size": [64, 48]}))
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            body = json.loads(ws.recv(timeout=5))
            if body.get("type") == "lidar_scale":
                assert body == {"type": "lidar_scale", "ok": False, "why": "no posed frames yet"}
                return
        raise AssertionError("no lidar_scale reply")


def test_locate_refuses_an_empty_name(lan_server: LanServer) -> None:
    state = lan_server.console.state.ingest
    token = state.tokens.create("robot-3")
    ws_url = lan_server.phone_url.replace("http", "ws")
    with connect(f"{ws_url}/ws/stream/robot-3") as ws:
        ws.send(json.dumps({"type": "auth", "token": token}))
        ws.send(json.dumps({"type": "locate", "q": "  "}))
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            body = json.loads(ws.recv(timeout=5))
            if body.get("type") == "located":
                assert body["found"] is False and "name" in body["message"]
                return
        raise AssertionError("no located reply")


def test_robot_room_object_is_turned_back_into_the_robot_map() -> None:
    import asyncio
    from types import SimpleNamespace

    from basir.api.ingest import _robot_room_object
    from basir.rebuild.walk import POSED_TO_ROOM

    room_xyz = (POSED_TO_ROOM @ np.array([4.8, 0.8, 0.1, 1.0]))[:3]

    def thing(label: str, sightings: int) -> SimpleNamespace:
        return SimpleNamespace(label=label, name=None, xyz=tuple(room_xyz), sightings=sightings, last_seen=1.0)

    class Store:
        def __init__(self) -> None:
            self.sessions = ["scan_robot-1_20261222-231206"]

        async def world_sessions(self, world: str, prefix: str) -> list[str]:
            return self.sessions

        async def objects(self, world: str | None = None, limit: int = 200) -> list[SimpleNamespace]:
            return [thing("desk", 3), thing("trash can", 4)]

    locator = SimpleNamespace(store=Store(), nouns=["trash can", "desk"])
    reply = asyncio.run(_robot_room_object(locator, "robot-1", "the trash can", "home"))
    assert reply is not None and reply["label"] == "trash can"
    assert np.allclose(reply["position"], [4.8, 0.8, 0.1], atol=1e-3)
    assert asyncio.run(_robot_room_object(locator, "robot-1", "sofa", "home")) is None
    locator.store.sessions = ["scan_phone-9_20261215-201719"]  # a phone's room: not in the robot's frame
    assert asyncio.run(_robot_room_object(locator, "robot-1", "trash can", "home")) is None
