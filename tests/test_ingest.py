"""Tests for basir/api/ingest.py and devices.py: two phones over WebSocket, drops and result routing."""

from __future__ import annotations

from collections.abc import Callable
import json
import threading
import time

import cv2
from fastapi.testclient import TestClient
import numpy as np
import pytest
from starlette.websockets import WebSocketDisconnect

from basir.api.protocol import FrameHeader, encode_frame
from tests.conftest import FakeBackend

_, _JPEG = cv2.imencode(".jpg", np.zeros((48, 64, 3), np.uint8))
JPEG = _JPEG.tobytes()


def message(seq: int) -> bytes:
    return encode_frame(FrameHeader(seq=seq, timestamp=1.0 + seq / 30), JPEG)


def device_stats(client: TestClient, device: str) -> dict:
    return next(d for d in client.get("/api/live").json()["devices"] if d["device"] == device)


def wait_until(condition: Callable[[], bool], timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        if time.monotonic() > deadline:
            raise AssertionError("condition not met in time")
        time.sleep(0.01)


def test_results_are_routed_to_the_sending_phone(client: TestClient) -> None:
    with (
        client.websocket_connect("/ws/stream/route-a") as a,
        client.websocket_connect("/ws/stream/route-b") as b,
    ):
        for seq in range(3):
            a.send_bytes(message(seq))
            b.send_bytes(message(100 + seq))
            result_a, result_b = json.loads(a.receive_text()), json.loads(b.receive_text())
            assert (result_a["device"], result_a["seq"]) == ("route-a", seq)
            assert (result_b["device"], result_b["seq"]) == ("route-b", 100 + seq)
            assert result_a["latency_ms"] >= result_a["queue_ms"] >= 0
        live = client.get("/api/live").json()
        assert {d["device"] for d in live["devices"]} == {"route-a", "route-b"}
        assert live["worker_device"] == "fake"
    # Both disconnected: the cleanup is synchronous, so it has run by the time the TestClient leaves the block.
    assert client.get("/api/live").json()["devices"] == []


def test_cleanup_survives_a_cancelled_handler(client: TestClient) -> None:
    """The flaky-test cause (2026-12-14): the TestClient cancels the handler right after the disconnect (anyio
    keeps cancelling at every await), like a takeover of a dead peer; a cancellation on the cleanup's first await
    left the phone "already connected" and its recording open."""
    import asyncio
    import concurrent.futures

    state = client.app.state.ingest  # type: ignore[attr-defined]
    # a raw cancel (not anyio's scope) makes the TestClient re-raise it on leaving the block: expected here
    with pytest.raises(concurrent.futures.CancelledError), client.websocket_connect("/ws/stream/cancel-a") as ws:
        ws.send_text(json.dumps({"type": "record", "on": True}))
        ws.send_bytes(message(0))
        ws.receive_text()
        handler = state.devices.sessions["cancel-a"].task

        async def keep_cancelling() -> None:
            while not handler.done():
                handler.cancel()
                await asyncio.sleep(0)

        ws.portal.call(keep_cancelling)
        assert "cancel-a" not in state.devices.sessions
        assert "cancel-a" not in state.recordings
    assert client.get("/api/live").json()["devices"] == []


def test_cancel_and_wait_keeps_the_callers_own_cancellation() -> None:
    import asyncio

    from basir.api.ingest import _cancel_and_wait

    async def main() -> tuple[bool, bool]:
        child = asyncio.create_task(asyncio.sleep(10))
        await asyncio.sleep(0)
        await _cancel_and_wait(child)  # the child's cancellation is swallowed
        swallowed = child.cancelled()

        async def parent() -> None:
            stuck = asyncio.create_task(asyncio.sleep(10))
            await asyncio.sleep(0)
            asyncio.current_task().cancel()  # type: ignore[union-attr]
            await _cancel_and_wait(stuck)

        outer = asyncio.create_task(parent())
        await asyncio.gather(outer, return_exceptions=True)
        return swallowed, outer.cancelled()

    assert asyncio.run(main()) == (True, True)


def test_latest_frame_wins_while_the_worker_is_busy(client: TestClient, backend: FakeBackend) -> None:
    backend.gate = threading.Event()
    with client.websocket_connect("/ws/stream/busy-a") as ws:
        ws.send_bytes(message(0))
        assert backend.entered.wait(5)  # frame 0 is in the worker, which is now blocked
        for seq in range(1, 5):
            ws.send_bytes(message(seq))
        wait_until(lambda: device_stats(client, "busy-a")["received"] == 5)
        stats = device_stats(client, "busy-a")
        assert stats["dropped"] == 2 and stats["queue_depth"] == 2  # queue size 2: frames 1 and 2 were replaced
        backend.gate.set()
        results = [json.loads(ws.receive_text()) for _ in range(3)]
    assert [r["seq"] for r in results] == [0, 3, 4]
    assert results[-1]["dropped"] == 2
    metrics = client.get("/metrics").text
    assert 'basir_frames_dropped_total{device="busy-a"} 2.0' in metrics
    assert 'basir_frames_received_total{device="busy-a"} 5.0' in metrics


def test_frames_from_two_phones_share_a_batch(client: TestClient, backend: FakeBackend) -> None:
    backend.gate = threading.Event()
    with (
        client.websocket_connect("/ws/stream/share-a") as a,
        client.websocket_connect("/ws/stream/share-b") as b,
    ):
        a.send_bytes(message(0))
        assert backend.entered.wait(5)
        a.send_bytes(message(1))
        b.send_bytes(message(1))
        wait_until(lambda: device_stats(client, "share-b")["received"] == 1)
        backend.gate.set()
        a.receive_text()
        assert json.loads(a.receive_text())["batch_size"] == 2
        assert json.loads(b.receive_text())["batch_size"] == 2
    assert backend.batches == [1, 2]


def test_bad_messages_get_an_error_and_the_stream_continues(client: TestClient) -> None:
    with client.websocket_connect("/ws/stream/bad-a") as ws:
        ws.send_text("hello")
        assert "binary" in json.loads(ws.receive_text())["error"]
        ws.send_bytes(b"\x00\x00")
        assert "error" in json.loads(ws.receive_text())
        ws.send_bytes(encode_frame(FrameHeader(0, 1.0), b"PNG not JPEG"))
        assert "JPEG" in json.loads(ws.receive_text())["error"]
        ws.send_bytes(message(1))
        assert json.loads(ws.receive_text())["seq"] == 1


def test_duplicate_and_invalid_device_ids_are_refused(client: TestClient) -> None:
    with client.websocket_connect("/ws/stream/dup-a"):
        with pytest.raises(WebSocketDisconnect) as refused, client.websocket_connect("/ws/stream/dup-a"):
            pass
        assert refused.value.code == 1008
    with pytest.raises(WebSocketDisconnect), client.websocket_connect("/ws/stream/bad id!"):
        pass


def test_connection_gauge_follows_connections(client: TestClient) -> None:
    def gauge() -> float:
        line = next(x for x in client.get("/metrics").text.splitlines() if x.startswith("basir_ws_connections "))
        return float(line.split()[1])

    before = gauge()
    with client.websocket_connect("/ws/stream/gauge-a"):
        assert gauge() == before + 1
    wait_until(lambda: gauge() == before)


def test_the_current_pose_is_the_latest_and_expires() -> None:
    import time as _time

    import numpy as np

    from basir.api.ingest import IngestState
    from basir.spatial.directions import CurrentPose

    state = IngestState(None, None, "cpu", None, None, None, None)  # type: ignore[arg-type]
    now = _time.time()
    state.poses["a"] = CurrentPose("a", "s-a", np.eye(4), now - 5, (0.0, 1.0, 0.0), "s-a")
    state.poses["b"] = CurrentPose("b", "s-b", np.eye(4), now - 1, (0.0, 0.0, 1.0), "tum-freiburg1")
    assert state.current_pose("a").device == "a"  # type: ignore[union-attr]
    assert state.current_pose().device == "b"  # type: ignore[union-attr]  # the most recent phone
    assert state.current_pose("a", max_age_s=2) is None and state.current_pose("nobody") is None


def test_posed_frames_reach_guidance_with_the_phone_world(client: TestClient) -> None:
    class Recorder:
        def __init__(self) -> None:
            self.got: list[tuple[str, int, str]] = []

        def submit(self, frame, world: str, session: str = "") -> None:  # type: ignore[no-untyped-def]
            self.got.append((frame.device, frame.header.seq, world))
            self.session = session

        def view(self, device: str) -> None:
            return None

    state = client.app.state.ingest  # type: ignore[attr-defined]
    recorder = state.guidance = Recorder()
    pose = np.eye(4).reshape(-1).tolist()
    with client.websocket_connect("/ws/stream/guide-a") as ws:
        ws.send_bytes(message(0))  # no pose: nothing to guide with
        ws.receive_text()
        ws.send_bytes(encode_frame(FrameHeader(seq=1, timestamp=1.0, pose=pose, world="tum-freiburg1"), JPEG))
        ws.receive_text()
    state.guidance = None
    assert recorder.got == [("guide-a", 1, "tum-freiburg1")]
    assert recorder.session  # the memory session of the pose, for how far guidance can trust it (docs/38)
    assert len(state.trails["guide-a"]) == 1  # where the phone has walked, for walked paths


def test_an_ar_restart_gets_its_own_memory_session() -> None:
    from basir.api.ingest import OriginSessions
    from basir.memory.store import session_root

    origins = OriginSessions("phone_a_1")
    assert origins.session("xr_abc_1") == "phone_a_1"  # the first origin keeps the plain session
    assert origins.session("xr_abc_1") == "phone_a_1"
    assert origins.session("xr_abc_2") == "phone_a_1.r1"  # AR restarted: a new origin, a new memory session
    assert session_root("phone_a_1.r1") == "phone_a_1"  # still the same phone session for questions
    assert OriginSessions("s").session(None) == "s"


def test_calibration_measures_while_the_stream_keeps_receiving(client: TestClient) -> None:
    """The bug the realme hit: `calibrate` was awaited inside the receive loop, so no frame arrived to measure."""
    from basir.api.estimate import ColourOnlyEstimator
    from basir.estimate.depth import encode_depth, small_size
    from basir.estimate.tracker import Track

    class StillTracker:
        def __init__(self, k) -> None:  # type: ignore[no-untyped-def]
            self.intrinsics, self.segment, self.restarts = k, 0, 0

        def track(self, rgb, depth_m, t=None):  # type: ignore[no-untyped-def]
            return Track(np.eye(4), self.segment, True, False)

        def restart(self) -> None:
            self.segment += 1
            self.restarts += 1

    async def depth(jpeg: bytes, width: int):  # type: ignore[no-untyped-def]
        w, h = small_size(64, 48, width)
        return encode_depth(np.full((h, w), 1.5, np.float32))  # the wall "looks" 1.5 m away

    state = client.app.state.ingest  # type: ignore[attr-defined]
    made: list[ColourOnlyEstimator] = []

    def factory(device, session, sink):  # type: ignore[no-untyped-def]
        made.append(
            ColourOnlyEstimator(device, session, depth, sink, hz=200, depth_width=64, tracker_factory=StillTracker)
        )
        return made[-1]

    state.estimate = factory
    texts: list[dict] = []
    with client.websocket_connect("/ws/stream/cal-a") as ws:
        ws.send_bytes(message(0))
        ws.receive_text()
        ws.send_text(json.dumps({"type": "calibrate", "distance_m": 1.2}))
        for seq in range(1, 60):
            time.sleep(0.02)
            ws.send_bytes(message(seq))
            while True:
                m = json.loads(ws.receive_text())
                texts.append(m)
                if m.get("seq") == seq or m.get("type") == "calibration":
                    break
            if any(t.get("type") == "calibration" for t in texts):
                break
        # Close here and let the handler finish its cleanup: leaving the block cancels the app straight after the
        # disconnect, and a handler still awaiting its child tasks then ends cancelled (1 run in 15-30)
        connection = state.devices.sessions["cal-a"]
        ws.close()
        wait_until(connection.closed.is_set)  # after this only the already cancelled sender is awaited
        time.sleep(0.2)
    result = next(t for t in texts if t.get("type") == "calibration")
    assert result["ok"] and result["scale"] == pytest.approx(0.8) and result["was"] == 1.0
    assert any(t.get("type") == "calibration_progress" for t in texts)
    assert made[0].tracker.restarts == 1  # the new scale starts a new tracking segment
