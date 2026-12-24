"""The after-walk map rebuild (docs/54): chunk joining, metric scale, gravity, the clutter score, the walk with a fake
model, the GPU hand-over, the Console's button and the 3D map's listing."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
import numpy as np
import pytest
from starlette.websockets import WebSocketDisconnect

from basir.api.mapping import _up_tag
from basir.core.types import CameraIntrinsics, Frame
from basir.pipelines import map_rebuild as mr
from basir.rebuild import geometry as g
from basir.rebuild.handover import GpuHandover, command_runner
from basir.rebuild.walk import Estimated, rebuild_frames, segment_offsets

H, W = 48, 64
K = np.array([[60.0, 0, W / 2], [0, 60.0, H / 2], [0, 0, 1]])


def rot_y(deg: float) -> np.ndarray:
    a = np.radians(deg)
    return np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])


def walk(n: int) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """n cameras sliding along x and turning a little, all facing a bumpy wall z = 3 + 0.2 sin(3x) (world-from-camera
    poses; depth = distance along the camera's z, the pixel ray scaled so its camera z is 1)."""
    poses, depths = [], []
    v, u = np.mgrid[0:H, 0:W]
    camera_rays = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones((H, W))], -1)
    for i in range(n):
        pose = np.eye(4)
        pose[:3, :3] = rot_y(2.0 * i)
        pose[:3, 3] = [0.1 * i, 0.0, 0.0]
        d = camera_rays @ pose[:3, :3].T  # world direction of each pixel's ray
        depth = np.full((H, W), 3.0)
        for _ in range(30):  # fixed point: where the ray meets the wall
            x = pose[0, 3] + depth * d[..., 0]
            depth = (3.0 + 0.2 * np.sin(3 * x) - pose[2, 3]) / d[..., 2]
        poses.append(pose)
        depths.append(depth)
    return poses, depths


def similarity(scale: float, rotation: np.ndarray, shift: np.ndarray) -> np.ndarray:
    m = np.eye(4)
    m[:3, :3] = scale * rotation
    m[:3, 3] = shift
    return m


def in_frame(
    poses: list[np.ndarray], depths: list[np.ndarray], frames: list[int], s: float, r: np.ndarray, t: np.ndarray
) -> g.ChunkResult:
    """A chunk as a model would give it: its own frame (s, r, t applied) and its own scale."""
    moved = []
    for i in frames:
        p = np.eye(4)
        p[:3, :3] = r @ poses[i][:3, :3]
        p[:3, 3] = s * r @ poses[i][:3, 3] + t
        moved.append(p)
    return g.ChunkResult(
        frames, moved, [depths[i] * s for i in frames], [np.ones((H, W)) for _ in frames], [K] * len(frames)
    )


def test_chunks_overlap_and_cover_the_walk() -> None:
    assert g.chunk_starts(10, 24, 8) == [0]
    starts = g.chunk_starts(100, 24, 8)
    assert starts[:3] == [0, 16, 32] and starts[-1] + 24 == 100
    covered = set().union(*(range(s, s + 24) for s in starts))
    assert covered == set(range(100))
    with pytest.raises(ValueError):
        g.chunk_starts(10, 8, 8)


def test_umeyama_finds_a_similarity() -> None:
    rng = np.random.default_rng(0)
    src = rng.normal(size=(50, 3))
    dst = 2.5 * src @ rot_y(30).T + [1, 2, 3]
    s, r, t = g.umeyama(src, dst)
    assert s == pytest.approx(2.5) and np.allclose(r, rot_y(30)) and np.allclose(t, [1, 2, 3])


def test_chunks_in_their_own_frames_and_scales_are_joined_into_one() -> None:
    poses, depths = walk(12)
    first = in_frame(poses, depths, list(range(0, 8)), 1.0, np.eye(3), np.zeros(3))
    second = in_frame(poses, depths, list(range(4, 12)), 0.5, rot_y(25), np.array([3.0, -1.0, 2.0]))
    joined = g.join_chunks(12, [first, second])
    assert joined.join_scales[1] == pytest.approx(2.0, rel=1e-3)  # the second chunk was half size
    for got, want in zip(joined.poses, poses, strict=True):
        assert np.allclose(got[:3, 3], want[:3, 3], atol=1e-3) and np.allclose(got[:3, :3], want[:3, :3], atol=1e-3)
    assert np.allclose(joined.depths[11], depths[11], atol=1e-3)


def test_the_room_is_joined_chunk_by_chunk_as_join_chunks_does() -> None:
    poses, depths = walk(12)
    first = in_frame(poses, depths, list(range(0, 8)), 1.0, np.eye(3), np.zeros(3))
    second = in_frame(poses, depths, list(range(4, 12)), 0.5, rot_y(25), np.array([3.0, -1.0, 2.0]))
    joiner = g.ChunkJoiner(12)
    assert joiner.add(first) == list(range(8)) and joiner.add(second) == list(range(8, 12))
    at_once = g.join_chunks(12, [first, second])
    assert all(np.allclose(a, b) for a, b in zip(joiner.joined().poses, at_once.poses, strict=True))


def rot_x(deg: float) -> np.ndarray:
    a = np.radians(deg)
    return np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])


def test_the_upright_join_finds_scale_shift_and_turn_about_the_vertical() -> None:
    rng = np.random.default_rng(1)
    src = rng.normal(size=(200, 3))
    dst = 0.7 * src @ rot_y(-35).T + [1.0, 2.0, -3.0]
    scale, rotation, shift = g.umeyama_yaw(src, dst)
    assert scale == pytest.approx(0.7) and np.allclose(rotation, rot_y(-35)) and np.allclose(shift, [1, 2, -3])
    dst[:40] += rng.normal(scale=2.0, size=(40, 3))  # a fifth of the pairs wrong (an edge, a moving thing)
    scale, rotation, _ = g.robust_fit(src, dst, g.umeyama)
    assert scale == pytest.approx(0.7, abs=0.03) and np.allclose(rotation, rot_y(-35), atol=0.03)


def test_with_gravity_every_chunk_is_stood_upright_and_tilt_cannot_drift() -> None:
    """docs/57: the 16:46 walk's frames disagreed on up by 13 degrees after the join; with each chunk levelled on
    its own frames' gravity, every frame's up is +Y whatever tilt the model gave each chunk."""
    poses, depths = walk(12)
    up = np.array([0.0, -1.0, 0.0])  # camera y down: up is -y in every camera of this walk
    first = in_frame(poses, depths, list(range(0, 8)), 1.0, rot_x(7), np.zeros(3))
    second = in_frame(poses, depths, list(range(4, 12)), 0.5, rot_x(-9) @ rot_y(25), np.array([3.0, -1.0, 2.0]))
    joiner = g.ChunkJoiner(12, [up] * 12)
    joiner.add(first)
    joiner.add(second)
    joined = joiner.joined()
    for p in joined.poses:
        assert np.degrees(np.arccos(np.clip((p[:3, :3] @ up)[1], -1, 1))) < 0.5
    assert joiner.unlevelled == 0 and joined.join_scales[1] == pytest.approx(2.0, rel=1e-3)
    shaky = g.ChunkJoiner(12, [up] * 4 + [rot_x(40) @ up] * 4 + [up] * 4)  # a chunk whose gravity is not trusted
    shaky.add(first)
    assert shaky.unlevelled == 1


def box_room() -> np.ndarray:
    """A 4 x 3 m room, 2.5 m high, as points on its floor (y = 0), ceiling and four walls, 5 cm apart."""
    a, b = np.meshgrid(np.arange(0, 4, 0.05), np.arange(0, 3, 0.05))
    floor = np.stack([a.ravel(), np.zeros(a.size), b.ravel()], 1)
    ceiling = floor + np.array([0.0, 2.5, 0.0])
    x, h = np.meshgrid(np.arange(0, 4, 0.05), np.arange(0, 2.5, 0.05))
    z, h2 = np.meshgrid(np.arange(0, 3, 0.05), np.arange(0, 2.5, 0.05))
    walls = [
        np.stack([x.ravel(), h.ravel(), np.zeros(x.size)], 1),
        np.stack([x.ravel(), h.ravel(), np.full(x.size, 3.0)], 1),
        np.stack([np.zeros(z.size), h2.ravel(), z.ravel()], 1),
        np.stack([np.full(z.size, 4.0), h2.ravel(), z.ravel()], 1),
    ]
    return np.concatenate([floor, ceiling, *walls])


def test_the_room_is_stood_on_its_floor_with_its_walls_on_the_axes() -> None:
    room = box_room()
    tilted = room @ (rot_x(8) @ rot_y(30)).T + [0.5, -1.4, 2.0]
    transform, info = g.room_frame(tilted)
    back = tilted @ transform[:3, :3].T + transform[:3, 3]
    assert info["floor_tilt_deg"] == pytest.approx(8.0, abs=0.5)
    assert info["wall_yaw_deg"] is not None
    floor = back[: 80 * 60]
    assert np.abs(floor[:, 1]).max() < 0.02  # the floor flat at y = 0
    for wall in (back[80 * 60 * 2 :][: 80 * 50], back[-60 * 50 :]):  # one wall each way: on a constant x or z
        assert min(np.ptp(wall[:, 0]), np.ptp(wall[:, 2])) < 0.03
    assert g.room_frame(np.zeros((10, 3)))[1] == {"floor_tilt_deg": None, "wall_yaw_deg": None}


def test_a_frame_in_no_chunk_is_an_error() -> None:
    poses, depths = walk(4)
    with pytest.raises(ValueError, match="in no chunk"):
        g.join_chunks(4, [in_frame(poses, depths, [0, 1], 1.0, np.eye(3), np.zeros(3))])


def test_metric_scale_is_the_median_depth_ratio() -> None:
    model = [np.full((20, 20), 1.0), np.full((20, 20), 2.0)]
    metric = [np.full((20, 20), 1.5), np.full((20, 20), 3.0)]
    assert g.metric_scale(model, metric) == pytest.approx(1.5)
    with pytest.raises(ValueError):
        g.metric_scale(model, [np.zeros((20, 20))] * 2)


def test_gravity_turns_the_map_upright() -> None:
    poses = [np.eye(4), np.eye(4)]
    poses[1][:3, :3] = rot_y(90)  # turning about the up axis keeps up up
    up_in_camera = np.array([0.0, 0.0, 1.0])  # the camera looked straight down: its up was +z... in the camera
    turn, spread = g.gravity_rotation([np.eye(4), np.eye(4)], [up_in_camera, up_in_camera])
    assert np.allclose(turn @ up_in_camera, [0, 1, 0]) and spread == pytest.approx(0.0, abs=1e-6)
    _, spread = g.gravity_rotation(poses, [np.array([0.0, 1.0, 0.0])] * 2)
    assert spread == pytest.approx(0.0, abs=1e-6)


def test_a_point_floating_in_front_of_a_seen_wall_is_clutter() -> None:
    k = np.array([[100.0, 0, 50], [0, 100.0, 50], [0, 0, 1]])
    wall = np.full((100, 100), 2.0)
    checks = [(wall, k, np.eye(4))]
    assert g.free_space_violations(np.array([[0.0, 0.0, 2.0]]), checks) == 0.0
    assert g.free_space_violations(np.array([[0.0, 0.0, 1.0]]), checks) == 1.0  # seen as empty
    assert g.free_space_violations(np.array([[0.0, 0.0, 3.0]]), checks) == 0.0  # hidden behind the wall


def test_a_walk_is_rebuilt_in_metres_upright_and_scored() -> None:
    n = 14
    poses, depths = walk(n)
    frames = [
        Frame(i, float(i), np.full((H, W, 3), 120, np.uint8), CameraIntrinsics(60, 60, W / 2, H / 2, W, H))
        for i in range(n)
    ]
    calls: list[list[int]] = []

    def model(rgbs: list[np.ndarray], idx: list[int]) -> g.ChunkResult:
        calls.append(idx)
        # every chunk in its own frame, at a third of the true size
        return in_frame(poses, depths, idx, 1 / 3, rot_y(10 * len(calls)), np.array([len(calls), 0.0, 0.0]))

    up = np.array([0.0, -1.0, 0.0])  # camera y points down, so up is -y in the camera (no tilt in this walk)
    estimated = {float(i): Estimated(poses[i], "c1" if i < 7 else "c1.s1", up) for i in range(n)}
    shown: list[tuple[np.ndarray, np.ndarray]] = []
    rebuilt = rebuild_frames(
        "walk", frames, depths, model, estimated, chunk=8, overlap=3, preview=lambda x, c: shown.append((x, c))
    )
    report = rebuilt.report
    # docs/57: the room so far after the last chunk, then the finished cloud; both in metres, upright
    assert len(shown) == 2 and all(len(x) == len(c) > 10 for x, c in shown)
    rough, final = shown[0][0], shown[1][0]
    # the final one is also squared to its walls (a turn about the vertical; this walk has no floor to stand on), so
    # heights are what the two share: the lowest point agrees (in metres, upright)
    assert rough[:, 1].min() == pytest.approx(final[:, 1].min(), abs=0.15)
    assert report.floor_tilt_deg is None and report.wall_yaw_deg is not None
    assert rebuilt.mesh is not None and report.triangles == len(rebuilt.mesh.triangles)
    assert calls[0] == list(range(8)) and calls[-1][-1] == n - 1
    assert report.metres_per_unit == pytest.approx(3.0, rel=1e-3)
    assert report.gravity_spread_deg == pytest.approx(0.0, abs=0.5)
    world_up = rebuilt.poses[0][:3, :3] @ up
    assert np.allclose(world_up, [0, 1, 0], atol=1e-3)  # the map stands upright
    assert report.points > 100 and report.violations < 0.02
    assert {s.name for s in report.segments} == {"c1", "c1.s1"} and all(s.rms_m < 0.01 for s in report.segments)


def test_segment_offsets_show_how_far_the_live_positions_were() -> None:
    poses, _ = walk(6)
    shifted = [p.copy() for p in poses]
    for p in shifted[3:]:
        p[:3, 3] += [0, 0, 0.5]  # the second segment was placed half a metre off ... but rigidly: no error left
    est = {float(i): Estimated(shifted[i], "a" if i < 3 else "b", np.array([0, -1.0, 0])) for i in range(6)}
    offsets = {o.name: o.rms_m for o in segment_offsets([float(i) for i in range(6)], poses, est)}
    assert offsets == {"a": 0.0, "b": 0.0}


class FakeDocker:
    def __init__(self, running: bool) -> None:
        self.up = running
        self.calls: list[str] = []

    async def running(self, name: str) -> bool:
        return self.up

    async def stop(self, name: str) -> None:
        self.calls.append(f"stop {name}")

    async def start(self, name: str) -> None:
        self.calls.append(f"start {name}")


def test_the_handover_frees_the_gpu_and_always_gives_it_back() -> None:
    order: list[str] = []
    docker = FakeDocker(running=True)

    async def runner(command: Sequence[str]) -> int:
        order.append("run " + command[0])
        return 0

    handover = GpuHandover(
        lambda: order.append("worker stop"), lambda: order.append("worker start"), "llm", docker, runner
    )
    assert asyncio.run(handover.run(["rebuild"])) == 0
    assert docker.calls == ["stop llm", "start llm"]
    assert order == ["worker stop", "run rebuild", "worker start"]

    async def broken(command: Sequence[str]) -> int:
        raise RuntimeError("out of memory")

    docker, order = FakeDocker(running=True), []
    handover = GpuHandover(
        lambda: order.append("worker stop"), lambda: order.append("worker start"), "llm", docker, broken
    )
    with pytest.raises(RuntimeError):
        asyncio.run(handover.run(["rebuild"]))
    assert order == ["worker stop", "worker start"] and docker.calls == ["stop llm", "start llm"] and not handover.busy

    docker = FakeDocker(running=False)  # Gemma was not running: it is not started afterwards
    asyncio.run(GpuHandover(lambda: None, lambda: None, "llm", docker, runner).run(["rebuild"]))
    assert docker.calls == []


def test_the_console_rebuilds_only_with_no_phone_and_refuses_phones_meanwhile(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    started: list[Sequence[str]] = []
    release = asyncio.Event()

    async def run(self: GpuHandover, command: Sequence[str]) -> int:
        started.append(command)
        await release.wait()
        return 0

    monkeypatch.setattr(GpuHandover, "run", run)
    state = client.app.state  # type: ignore[attr-defined]
    state.ingest.devices.sessions["phone-1"] = object()
    assert "connected" in client.post("/api/pipelines/map_rebuild/run").text and not started
    state.ingest.devices.sessions.clear()
    assert "rebuilding" in client.post("/api/pipelines/map_rebuild/run").text
    assert state.rebuilding
    with pytest.raises(WebSocketDisconnect) as refused, client.websocket_connect("/ws/stream/phone-2"):
        pass
    assert refused.value.code == 1013 and "building" in refused.value.reason
    assert "already rebuilding" in client.post("/api/pipelines/map_rebuild/run").text
    assert "Rebuild the newest walk" in client.get("/partials/pipelines").text
    client.portal.call(release.set)  # type: ignore[union-attr]
    task = state.map_rebuild_task
    client.portal.call(lambda: asyncio.wait_for(asyncio.shield(task), 5))  # type: ignore[union-attr]
    assert started[0][-1] == "map_rebuild" and not state.rebuilding
    assert "Finished building" in client.get("/partials/pipelines").text
    assert "Finished building" in client.get("/partials/build").text  # docs/57: the banner over every page


def test_a_rebuilt_run_says_which_way_is_up() -> None:
    assert _up_tag("0,1,0") == [0.0, 1.0, 0.0]
    assert _up_tag(None) is None and _up_tag("up") is None and _up_tag("0,0,0") is None and _up_tag("1,2") is None


def test_the_pipeline_logs_its_cloud_on_the_parent_run_and_gates(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from basir.rebuild import walk

    logged: list[tuple[str, Any]] = []
    monkeypatch.setattr(mr, "open_run", lambda *a, **k: logged.append(("open", k["tags"])) or "parent-1")
    monkeypatch.setattr(mr, "close_run", lambda run_id, failed, tags: logged.append(("close", failed)))
    monkeypatch.setattr(
        mr, "log_to_run", lambda run_id, metrics, files: logged.append(("parent", sorted(Path(f).name for f in files)))
    )
    monkeypatch.setattr(mr, "check_env", lambda: {"cuda": True})
    monkeypatch.setattr(mr, "log_metrics", lambda m: None)
    report = walk.RebuildReport("phone_x", 10, 24, 8, 1.0, 1.0, 1.0, 1.0, 0.0, 100, 0.4)
    fake = walk.Rebuilt(report, [0.0], [np.eye(4)], np.zeros((1, 3), np.float32), np.zeros((1, 3), np.uint8))
    monkeypatch.setattr(walk, "rebuild_recording", lambda *a, **k: fake)
    monkeypatch.setattr(
        walk, "write_outputs", lambda r, folder: {"ply": folder / "cloud.ply", "report": folder / "report.json"}
    )
    with pytest.raises(mr.GateFailed, match="40%"):
        mr.run_locally(mr.RebuildParams(recording=str(tmp_path / "phone_x")), "wf-1")
    assert logged[0] == (
        "open",
        {"basir.pipeline": "map_rebuild", "basir.workflow_id": "wf-1", "basir.status": "running", "basir.up": "0,1,0"},
    )
    assert ("parent", ["cloud.ply", "report.json"]) in logged and logged[-1] == ("close", True)


def test_the_rebuild_output_goes_to_its_log(tmp_path: Path) -> None:
    import sys

    log = tmp_path / "rebuild" / "last.log"
    run = command_runner(log)
    code = asyncio.run(run([sys.executable, "-c", "import sys; print('chunk 1/2'); sys.exit(3)"]))
    assert code == 3 and "chunk 1/2" in log.read_text()


def test_only_frames_that_turned_or_moved_enough_are_rebuilt_the_sharpest_of_each_run() -> None:
    """docs/57: at ~7 fps neighbouring frames repeat each other; a third of them build the same room 3x faster."""
    from basir.rebuild.walk import select_frames

    rng = np.random.default_rng(0)
    blurred = np.full((H, W, 3), 120, np.uint8)
    frames, estimated = [], {}
    for i in range(30):  # turning 1 degree per frame: about one frame in four is new enough
        sharp = i % 4 == 2
        rgb = rng.integers(0, 255, (H, W, 3), dtype=np.uint8) if sharp else blurred
        frames.append(Frame(i, float(i), rgb, CameraIntrinsics(60, 60, W / 2, H / 2, W, H)))
        pose = np.eye(4)
        pose[:3, :3] = rot_y(1.0 * i)
        estimated[float(i)] = Estimated(pose, "c1" if i < 25 else "c1.s1", np.array([0.0, -1.0, 0.0]))
    kept = select_frames(frames, estimated)
    ids = [f.id for f in kept]
    assert ids[0] == 0 and ids[-1] == 29 and 7 <= len(kept) <= 10
    assert sum(i % 4 == 2 for i in ids[1:-2]) >= len(ids[1:-2]) - 1  # each run is stood for by its sharp frame
    assert 25 in ids  # a new tracking segment always starts a frame
    assert select_frames(frames, {}) == frames  # nothing to judge by: all frames


def test_the_cameras_up_is_the_phones_gravity_not_the_worlds_up(tmp_path: Path) -> None:
    """estimated.txt's up is the tracker world's: once a session joins the +Y-up home world it reads 0 1 0 for every
    frame (the 16:46 scan: 598 of 658 frames), which tilted the rebuilt room. imu.txt has the camera's own."""
    from basir.rebuild.walk import read_estimated

    pose = np.eye(4)
    pose[:3, :3] = rot_x(30)  # the camera pitched in the world
    flat = " ".join(f"{v:.6f}" for v in pose.ravel())
    (tmp_path / "estimated.txt").write_text(
        "# header\n"
        f"1.000000 s.h {flat} 60 60 32 24 64 48 0.00000 1.00000 0.00000\n"
        f"2.000000 s.h {flat} 60 60 32 24 64 48 0.00000 1.00000 0.00000\n"
    )
    (tmp_path / "imu.txt").write_text("# header\n1.000000 0.0 -0.8 -0.6 0 0 0 1 0 0 0\n")
    est = read_estimated(tmp_path)
    assert np.allclose(est[1.0].up, [0.0, -0.8, -0.6])  # the phone's gravity, in camera axes
    assert np.allclose(est[2.0].up, rot_x(30).T @ [0.0, 1.0, 0.0])  # no imu line: the world's up turned into the camera
