"""Tests for basir/api/mapping.py: posed RGB-D frames from a phone grow a live map that browsers receive."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import threading
import time

from fastapi.testclient import TestClient
from fastapi.websockets import WebSocketDisconnect
import numpy as np
import pytest

from basir.api.framebus import QueuedFrame
from basir.api.mapping import MapManager, frame_points, smooth_surfaces
from basir.api.phone_simulator import RecordedFrame, record
from basir.api.protocol import encode_frame
from basir.api.rgbd import unpack_points
from basir.ingest.datasets.toy import TOY_BASE_DEPTH_M, create_toy_dataset
from basir.ingest.sources.tum import TUMDatasetSource
from basir.spatial.live_map import KeyframeGate, VoxelMap
from tests.conftest import server_settings
from utilities.config import get_settings


@pytest.fixture
def toy_frames(tmp_path: Path) -> list[RecordedFrame]:
    return record(TUMDatasetSource(create_toy_dataset(tmp_path / "toy", num_frames=3)), depth_width=32)


def queued(frame: RecordedFrame, device: str = "phone-1") -> QueuedFrame:
    return QueuedFrame(device, frame.header, frame.jpeg, 0.0, frame.depth)


def test_frame_points_are_in_the_world_at_the_toy_depth(toy_frames: list[RecordedFrame]) -> None:
    first = toy_frames[0]
    xyz, rgb = frame_points(queued(first))
    assert len(xyz) == 32 * 24 and rgb.dtype == np.uint8  # depth (32x24) is smaller than colour (64x48)
    camera = np.asarray(first.header.pose).reshape(4, 4)
    forward = (xyz - camera[:3, 3]) @ camera[:3, 2]  # distance along the optical axis
    assert np.allclose(forward, TOY_BASE_DEPTH_M, atol=0.002)


def test_frames_without_depth_are_not_mapped(toy_frames: list[RecordedFrame]) -> None:
    with pytest.raises(ValueError):
        frame_points(QueuedFrame("p", toy_frames[0].header, toy_frames[0].jpeg, 0.0, None))


def receive_points(ws: object, until: int) -> tuple[int, dict]:
    """Read map messages until `until` points arrived; return the count and the last stats message."""
    received, stats = 0, {}
    while received < until:
        message = ws.receive()  # type: ignore[attr-defined]
        if message.get("bytes") is not None:
            received += len(unpack_points(message["bytes"])[0])
        elif message.get("text"):
            stats = json.loads(message["text"])
    return received, stats


def test_live_map_grows_and_streams_to_browsers(client: TestClient, toy_frames: list[RecordedFrame]) -> None:
    first = toy_frames[0]
    with client.websocket_connect("/ws/map/map-phone") as viewer:
        meta = json.loads(viewer.receive_text())
        assert meta["type"] == "meta" and meta["voxels"] == 0 and meta["trail"] == []
        with client.websocket_connect("/ws/stream/map-phone") as phone:
            phone.send_bytes(encode_frame(first.header, first.jpeg, first.depth))
            phone.receive_text()  # the inference result
            points, _ = receive_points(viewer, 1)
            stats = json.loads(viewer.receive_text())
    assert points > 0 and stats["type"] == "stats" and stats["keyframes"] == 1 and stats["voxels"] == points
    sessions = client.get("/api/map/sessions").json()
    assert sessions == [{"device": "map-phone", "voxels": points, "keyframes": 1, "fuse_ms": stats["fuse_ms"]}]

    with client.websocket_connect("/ws/map/map-phone") as late:  # a new browser gets the whole map first
        meta = json.loads(late.receive_text())
        assert meta["voxels"] == points and len(meta["trail"]) == 1
        assert receive_points(late, points)[0] == points
    assert "basir_keyframes_fused_total" in client.get("/metrics").text


@pytest.mark.slow
def test_save_writes_a_ply_and_an_mlflow_run_then_reset_clears(
    client: TestClient, toy_frames: list[RecordedFrame], tmp_path: Path
) -> None:
    maps = client.app.state.ingest.maps  # type: ignore[attr-defined]
    session = maps.session("saver")
    xyz, rgb = frame_points(queued(toy_frames[0], "saver"))
    session.vmap.insert(xyz, rgb)
    session.trail.append([0.0, 0.0, 0.0])

    saved = client.post("/api/map/saver/save").json()
    assert Path(saved["ply"]).is_file() and saved["ply"].startswith(str(tmp_path))
    assert saved["voxels"] == len(session.vmap) and saved["run_id"]
    runs = client.get("/api/map/runs").json()  # the app's own store (tmp_path), not the global settings' one
    assert [r["run_id"] for r in runs] == [saved["run_id"]]
    cloud = client.get(f"/api/map/runs/{saved['run_id']}/cloud")
    assert cloud.status_code == 200 and len(unpack_points(cloud.content)[0]) == saved["voxels"]

    assert client.post("/api/map/saver/reset").json() == {"reset": True}
    assert len(maps.sessions["saver"].vmap) == 0
    assert client.post("/api/map/saver/save").status_code == 404
    assert client.post("/api/map/nobody/reset").json() == {"reset": False}


@pytest.mark.slow
def test_save_logs_to_the_apps_store_not_the_global_one(
    client: TestClient, toy_frames: list[RecordedFrame], tmp_path: Path, clean_env: pytest.MonkeyPatch
) -> None:
    from mlflow.tracking import MlflowClient

    clean_env.setenv("BASIR_DATA_DIR", str(tmp_path / "global"))  # a different global store
    get_settings.cache_clear()
    global_uri = get_settings().mlflow_uri
    assert str(tmp_path / "global") in global_uri
    maps = client.app.state.ingest.maps  # type: ignore[attr-defined]
    session = maps.session("own-store")
    session.vmap.insert(*frame_points(queued(toy_frames[0], "own-store")))
    saved = client.post("/api/map/own-store/save").json()
    assert saved["run_id"]
    assert MlflowClient(global_uri).get_experiment_by_name("console-live-map") is None


@pytest.mark.slow
def test_opening_a_saved_cloud_leaves_no_temp_dir(
    client: TestClient, toy_frames: list[RecordedFrame], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import tempfile

    maps = client.app.state.ingest.maps  # type: ignore[attr-defined]
    maps.session("cloud").vmap.insert(*frame_points(queued(toy_frames[0], "cloud")))
    run_id = client.post("/api/map/cloud/save").json()["run_id"]
    scratch = tmp_path / "tmp"  # every temporary directory from here on is made in here
    scratch.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))
    for _ in range(2):
        assert client.get(f"/api/map/runs/{run_id}/cloud").status_code == 200
    assert list(scratch.iterdir()) == []


@pytest.mark.parametrize("device", ["bad id", "<img>", "x" * 65, "a%0Ab"])
def test_invalid_device_ids_create_no_map(client: TestClient, device: str) -> None:
    with pytest.raises(WebSocketDisconnect) as closed, client.websocket_connect(f"/ws/map/{device}") as ws:
        ws.receive_text()
    assert closed.value.code == 1008
    assert client.post(f"/api/map/{device}/reset").status_code == 404
    assert client.post(f"/api/map/{device}/save").status_code == 404
    assert client.get("/api/map/sessions").json() == []


def manager(tmp_path: Path, **overrides: object) -> MapManager:
    return MapManager(server_settings(tmp_path, **overrides))


def test_idle_maps_are_evicted_after_the_ttl(tmp_path: Path) -> None:
    maps = manager(tmp_path, map_idle_ttl_s=60)
    session = maps.session("gone")
    assert session is not None
    session.last_active = 1000.0
    maps.disconnected("gone")  # the phone left: the clock restarts now
    now = session.last_active
    assert maps.evict_idle(now + 59) == [] and "gone" in maps.sessions
    session.subscribers.add(asyncio.Queue())  # a browser still watching keeps it
    assert maps.evict_idle(now + 3600) == []
    session.subscribers.clear()
    assert maps.evict_idle(now + 61) == ["gone"] and maps.sessions == {}


def test_session_count_is_capped(tmp_path: Path) -> None:
    maps = manager(tmp_path, map_max_sessions=2)
    a, b = maps.session("a"), maps.session("b")
    assert a is not None and b is not None
    a.last_active, b.last_active = time.monotonic() - 2, time.monotonic() - 1  # both well within the TTL
    assert maps.session("c") is not None  # the longest-idle map ("a") made room
    assert sorted(maps.sessions) == ["b", "c"]
    for s in maps.sessions.values():
        s.subscribers.add(asyncio.Queue())
    assert maps.session("d") is None  # every map is watched: no room
    assert maps.session("not valid") is None


def test_eviction_cancels_the_fuse_task(tmp_path: Path, toy_frames: list[RecordedFrame]) -> None:
    async def scenario() -> None:
        maps = manager(tmp_path, map_idle_ttl_s=1)
        maps.submit(queued(toy_frames[0], "phone"))
        task = maps.sessions["phone"].task
        assert task is not None
        await asyncio.sleep(0)
        assert maps.evict_idle(time.monotonic() + 10) == ["phone"]
        await asyncio.gather(task, return_exceptions=True)
        assert task.cancelled() or task.done()
        await maps.stop()

    asyncio.run(scenario())


def test_reset_waits_for_a_running_fuse_step(
    tmp_path: Path, toy_frames: list[RecordedFrame], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A reset during fusion must not swap the map under the fuse thread (that broadcast NaN points)."""
    entered, release = threading.Event(), threading.Event()
    real_fuse = MapManager._fuse

    def slow_fuse(vmap: VoxelMap, frame: QueuedFrame) -> tuple[np.ndarray, np.ndarray]:
        entered.set()
        release.wait(10)
        return real_fuse(vmap, frame)

    monkeypatch.setattr(MapManager, "_fuse", staticmethod(slow_fuse))

    async def scenario() -> list[bytes | str]:
        maps = manager(tmp_path)
        queue: asyncio.Queue[bytes | str] = asyncio.Queue()
        maps.submit(queued(toy_frames[0], "phone"))
        maps.sessions["phone"].subscribers.add(queue)
        await asyncio.to_thread(entered.wait, 10)
        reset = asyncio.create_task(maps.reset("phone"))
        await asyncio.sleep(0.05)
        assert not reset.done()  # blocked on the session lock while the fuse step runs
        release.set()
        assert await reset
        await maps.stop()
        return [queue.get_nowait() for _ in range(queue.qsize())]

    messages = asyncio.run(scenario())
    kinds = [json.loads(m)["type"] if isinstance(m, str) else "points" for m in messages]
    assert kinds == ["points", "stats", "reset"]  # the whole fuse step, then the reset; never interleaved
    xyz, _ = unpack_points(messages[0])  # type: ignore[arg-type]
    assert np.isfinite(xyz).all()


def test_a_found_object_is_marked_in_a_live_map_and_kept_for_new_viewers(tmp_path: Path) -> None:
    maps = manager(tmp_path)
    assert not maps.add_marker("nobody", "keys", [0, 0, 0], "now")  # no map: nothing to mark
    session = maps.session("sim")
    assert session is not None
    viewer: asyncio.Queue[bytes | str] = asyncio.Queue(8)
    session.subscribers.add(viewer)
    assert maps.add_marker("sim", "teddy bear", [1.5, 0.8, 0.9], "1 minute ago")
    sent = json.loads(viewer.get_nowait())  # type: ignore[arg-type]
    assert sent["type"] == "marker" and sent["label"] == "teddy bear" and sent["xyz"] == [1.5, 0.8, 0.9]
    assert [m["label"] for m in session.meta()["markers"]] == ["teddy bear"]
    session.markers[0]["at"] -= 3600  # an hour later it is gone
    assert session.meta()["markers"] == []


def test_a_new_session_starts_the_phones_live_map_again(tmp_path: Path, toy_frames: list[RecordedFrame]) -> None:
    async def scenario() -> None:
        maps = manager(tmp_path)

        async def fused(n: int) -> None:
            for _ in range(200):
                if maps.sessions["phone"].keyframes == n and maps.sessions["phone"].pending is None:
                    return
                await asyncio.sleep(0.01)
            raise AssertionError("not fused")

        maps.submit(queued(toy_frames[0], "phone"), "phone_phone_1")
        await fused(1)
        first = maps.sessions["phone"]
        first.markers.append({"type": "marker", "label": "keys", "xyz": [0, 0, 0], "seen": "now", "at": time.time()})
        watcher: asyncio.Queue[bytes | str] = asyncio.Queue()
        first.subscribers.add(watcher)
        maps.submit(queued(toy_frames[0], "phone"), "phone_phone_2")  # the phone reconnected: a new origin
        await fused(1)
        assert first.world == "phone_phone_2" and first.markers == [] and len(first.trail) == 1
        messages = []
        while not watcher.empty():
            messages.append(watcher.get_nowait())
        assert '{"type": "reset"}' in messages
        await maps.stop()

    asyncio.run(scenario())


def test_a_colour_only_phone_that_reconnects_still_sees_every_keyframe_s_points(
    tmp_path: Path, toy_frames: list[RecordedFrame]
) -> None:
    """docs/55: after a page reload (a new world) the 2026-12-15 13:28 walk's map showed 107 k of 1.2 M voxels: the
    new world's map was built with MAP_MIN_OBS (2), and estimated depth rarely hits a voxel twice."""
    from dataclasses import replace

    async def scenario() -> None:
        maps = manager(tmp_path, map_keyframe_m=0.0, map_keyframe_deg=0.0)

        async def fused(n: int) -> None:
            for _ in range(200):
                if maps.sessions["phone"].keyframes == n and maps.sessions["phone"].pending is None:
                    return
                await asyncio.sleep(0.01)
            raise AssertionError("not fused")

        frames = [replace(queued(f, "phone"), header=replace(f.header, estimated=True)) for f in toy_frames]
        maps.submit(frames[0], "phone_phone_1")
        await fused(1)
        maps.submit(frames[1], "phone_phone_1")
        await fused(2)
        maps.submit(frames[0], "phone_phone_2")  # the phone reconnected: a new world
        await fused(1)
        session = maps.sessions["phone"]
        assert session.world == "phone_phone_2" and session.vmap.min_obs == 1
        assert session.vmap.shown_count() == len(session.vmap) > 0
        await maps.reset("phone")
        assert maps.sessions["phone"].vmap.min_obs == 1  # a reset keeps it: still a colour-only phone
        await maps.stop()

    asyncio.run(scenario())


def test_depth_edges_are_left_out_of_the_map() -> None:
    depth = np.full((20, 20), 1.0)
    depth[:, 10:] = 3.0  # a table edge in front of a wall: pixels at the step would smear between the two
    keep = smooth_surfaces(depth)
    assert keep[5, 2] and keep[5, 15]
    assert not keep[5, 9] and not keep[5, 10]  # both sides of the step
    noisy = depth.copy()
    noisy[4, 4] = 1.03  # 3 % off its neighbours: still one surface
    assert smooth_surfaces(noisy)[4, 4]
    assert not smooth_surfaces(np.zeros((3, 3))).any()  # no depth, nothing kept


def test_the_map_meta_tells_viewers_which_way_is_up(tmp_path: Path, toy_frames: list[RecordedFrame]) -> None:
    async def scenario() -> None:
        from dataclasses import replace

        maps = manager(tmp_path)
        frame = queued(toy_frames[0], "phone")
        frame = replace(frame, header=replace(frame.header, up=None))
        maps.submit(frame, "w")
        assert maps.sessions["phone"].meta()["up"] == [0.0, 1.0, 0.0]  # no up in the header: WebXR's +y
        watcher: asyncio.Queue[bytes | str] = asyncio.Queue()
        maps.sessions["phone"].subscribers.add(watcher)
        maps.submit(replace(frame, header=replace(frame.header, up=[0.0, 0.0, 1.0])), "w")
        assert maps.sessions["phone"].meta()["up"] == [0.0, 0.0, 1.0]  # meta always has the latest...
        assert watcher.empty()  # ...but viewers hear of it at most every 2 s
        session = maps.sessions["phone"]
        assert session.up_sent is not None
        session.up_sent = (session.up_sent[0], session.up_sent[1] - 10)
        maps.submit(replace(frame, header=replace(frame.header, up=[0.0, 0.0, 1.0])), "w")
        assert json.loads(watcher.get_nowait()) == {"type": "up", "up": [0.0, 0.0, 1.0]}  # 2 s later: sent
        session.up_sent = (session.up_sent[0], session.up_sent[1] - 10)
        maps.submit(replace(frame, header=replace(frame.header, up=[0.0, 0.01, 1.0])), "w")
        assert watcher.empty()  # turned less than 2 degrees: not sent
        await maps.stop()

    asyncio.run(scenario())


def test_a_short_tracking_loss_keeps_the_map_on_screen(tmp_path: Path, toy_frames: list[RecordedFrame]) -> None:
    async def scenario() -> None:
        maps = manager(tmp_path, map_switch_keyframes=2, map_keyframe_m=0.0, map_keyframe_deg=0.0)

        async def settle() -> None:
            for _ in range(200):
                if maps.sessions["phone"].pending is None:
                    await asyncio.sleep(0.05)
                    return
                await asyncio.sleep(0.01)

        for f in toy_frames[:2]:
            maps.submit(queued(f, "phone"), "s")
            await settle()
        session = maps.sessions["phone"]
        shown = len(session.vmap)
        watcher: asyncio.Queue[bytes | str] = asyncio.Queue()
        session.subscribers.add(watcher)
        maps.submit(queued(toy_frames[2], "phone"), "s.s1")  # lost: a new segment, its first keyframe
        await settle()
        assert session.world == "s" and len(session.vmap) == shown and "s.s1" in session.background
        assert not any(m == '{"type": "reset"}' for m in _drain_all(watcher))  # nothing wiped on screen
        maps.submit(queued(toy_frames[0], "phone"), "s.s1")  # two keyframes, but no bigger than the map on screen
        await settle()
        assert session.world == "s" and not any(m == '{"type": "reset"}' for m in _drain_all(watcher))
        maps.submit(queued(toy_frames[1], "phone"), "s.s1")  # now it shows more than "s": it takes the screen
        await settle()
        assert session.world == "s.s1" and "s" in session.background
        messages = _drain_all(watcher)
        assert messages[0] == '{"type": "reset"}' and json.loads(messages[1])["type"] == "meta"
        await maps.stop()

    asyncio.run(scenario())


def test_a_segment_that_merges_back_is_folded_into_the_map_on_screen(
    tmp_path: Path, toy_frames: list[RecordedFrame]
) -> None:
    async def scenario() -> None:
        maps = manager(tmp_path, map_switch_keyframes=2, map_keyframe_m=0.0, map_keyframe_deg=0.0)

        async def settle() -> None:
            for _ in range(200):
                session = maps.sessions["phone"]
                if session.pending is None and not session.merges:
                    await asyncio.sleep(0.05)
                    return
                await asyncio.sleep(0.01)

        for f in toy_frames[:2]:
            maps.submit(queued(f, "phone"), "s")
            await settle()
        session = maps.sessions["phone"]
        before, keyframes = session.vmap.shown_count(), session.keyframes
        maps.submit(queued(toy_frames[2], "phone"), "s.s1")  # lost: a segment off screen
        await settle()
        watcher: asyncio.Queue[bytes | str] = asyncio.Queue()
        session.subscribers.add(watcher)
        shift = np.eye(4)
        shift[0, 3] = 5.0  # the tracker found segment 1 lies 5 m along x in "s"
        maps.merge("phone", "s.s1", "s", shift)
        await settle()
        assert session.world == "s" and "s.s1" not in session.background
        assert session.vmap.shown_count() > before and session.keyframes == keyframes + 1
        messages = _drain_all(watcher)
        assert '{"type": "reset"}' not in messages  # folded in: nothing wiped on screen
        points = [m for m in messages if isinstance(m, bytes)]
        assert points and json.loads(next(m for m in messages if isinstance(m, str)))["type"] == "meta"
        xyz, _ = unpack_points(points[0])
        assert float(np.min(xyz[:, 0])) > 3.0  # the new voxels were moved into "s"'s frame
        await maps.stop()

    asyncio.run(scenario())


def test_the_largest_background_map_is_never_dropped() -> None:
    from basir.api.mapping import WorldMap, _trim

    def world(points: int) -> WorldMap:
        vmap = VoxelMap(0.1, 10_000, 1)
        vmap.insert(np.arange(points * 3, dtype=np.float64).reshape(points, 3), np.zeros((points, 3), np.uint8))
        return WorldMap(vmap, KeyframeGate(0.0, 0.0))

    background = {"big": world(50), **{f"s{i}": world(i + 1) for i in range(8)}}
    _trim(background, keep=3)
    assert set(background) == {"big", "s7", "s6"}


def test_absorbing_a_voxel_map_keeps_its_observation_counts() -> None:
    a, b = VoxelMap(0.1, 1000, min_obs=2), VoxelMap(0.1, 1000, min_obs=2)
    p = np.array([[0.05, 0.05, 0.05]])
    c = np.array([[200, 100, 0]], np.uint8)
    b.insert(p, c)
    b.insert(p, c)  # seen twice in segment b: shown there
    a.insert(p + np.array([1.0, 0.0, 0.0]), c)  # seen once in a, where b's voxel lands after the move below
    shift = np.eye(4)
    shift[0, 3] = 1.0
    shown = a.absorb(b, shift)
    assert a.shown_count() == 1 and len(shown) == 1
    xyz, rgb = a.points(shown)
    assert xyz[0] == pytest.approx([1.05, 0.05, 0.05], abs=1e-6) and list(rgb[0]) == [200, 100, 0]


def _drain_all(queue: asyncio.Queue[bytes | str]) -> list[bytes | str]:
    items = []
    while not queue.empty():
        items.append(queue.get_nowait())
    return items


def test_a_slow_viewer_loses_text_before_points() -> None:
    from basir.api.mapping import MapSession

    session = MapSession("p", VoxelMap(0.02, 100), KeyframeGate(0.05, 5))
    queue: asyncio.Queue[bytes | str] = asyncio.Queue(3)
    session.subscribers.add(queue)
    session.broadcast(b"P1")
    session.broadcast("stats")
    session.broadcast("stats")
    session.broadcast("stats")  # full: text dropped, quietly
    session.broadcast(b"P2")  # full of text: the text goes, the points stay
    assert _drain_all(queue) == [b"P1", b"P2"]
    for _ in range(3):
        session.broadcast(b"P")
    session.broadcast(b"P")  # full of points: only now a resync
    assert _drain_all(queue) == ['{"type": "resync"}']


def test_a_merge_correction_moves_a_chained_segment_s_points_and_the_camera_goes_out_every_frame(
    tmp_path: Path, toy_frames: list[RecordedFrame]
) -> None:
    """Colour-only chained segments share the session's world; a merge that measures one segment's anchor moves the
    points it fused (they were placed by a guess), instead of leaving them doubled (2026-12-10 walk)."""
    from dataclasses import replace

    async def scenario() -> None:
        maps = manager(tmp_path, map_keyframe_m=0.0, map_keyframe_deg=0.0)

        async def settle() -> None:
            for _ in range(200):
                session = maps.sessions["phone"]
                if session.pending is None and not session.corrections:
                    await asyncio.sleep(0.05)
                    return
                await asyncio.sleep(0.01)

        frames = [replace(queued(f, "phone"), header=replace(f.header, estimated=True)) for f in toy_frames]
        watcher: asyncio.Queue[bytes | str] = asyncio.Queue()
        maps.submit(frames[0], "s", "s")
        await settle()
        session = maps.sessions["phone"]
        assert session.vmap.min_obs == 1  # estimated depth: shown at the first hit
        session.subscribers.add(watcher)
        session.camera_sent = 0.0
        maps.submit(frames[1], "s", "s.s1")
        await settle()
        assert set(session.parts) == {"s", "s.s1"}
        messages = [json.loads(m) for m in _drain_all(watcher) if isinstance(m, str)]
        assert any(m["type"] == "camera" for m in messages)
        shift = np.eye(4)
        shift[0, 3] = 5.0
        maps.correct("phone", "s.s1", shift)
        await settle()
        messages = _drain_all(watcher)
        assert '{"type": "reset"}' in messages  # the corrected map replaces the guessed one
        xyz = np.concatenate([unpack_points(m)[0] for m in messages if isinstance(m, bytes)])
        assert float(np.max(xyz[:, 0])) > 4.0 and float(np.min(xyz[:, 0])) < 1.0  # s.s1 moved, s stayed
        maps.tracking("phone", {"lost": True, "segment": 1, "segments": 2, "merges": 0})
        assert json.loads(_drain_all(watcher)[-1])["lost"] is True and session.meta()["tracking"]["lost"]
        await maps.stop()

    asyncio.run(scenario())
