"""Low obstacles from the robot's tilted camera and the LiDAR depth scale (docs/61)."""

from __future__ import annotations

import asyncio
import math

from basir_robot.pose import project_scan, transform
import numpy as np
import pytest

from basir.api.framebus import QueuedFrame
from basir.api.posed import PosedDepthEstimator, lidar_scale_points, low_obstacles
from basir.api.protocol import FrameHeader

W, H = 160, 120
INTR = {"fx": 120.0, "fy": 120.0, "cx": 80.0, "cy": 60.0, "width": 320, "height": 240}  # colour image twice the size
CAM_Z, TILT = 0.6, 0.45  # camera height, looking down this much


def camera_pose(tilt: float = TILT, height: float = CAM_Z) -> np.ndarray:
    """OpenCV camera axes in a z-up world, looking along +x and pitched down by `tilt`."""
    forward = np.array([math.cos(tilt), 0.0, -math.sin(tilt)])
    right = np.array([0.0, -1.0, 0.0])
    down = np.cross(forward, right)
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = right, down, forward, [0.0, 0.0, height]
    return T


def render(T: np.ndarray, box: tuple[float, float, float, float, float] | None = None) -> np.ndarray:
    """Depth (metres along the camera's z) of a flat floor, with an optional box (x0, x1, y0, y1, top)."""
    fx, cx = INTR["fx"] * W / INTR["width"], INTR["cx"] * W / INTR["width"]
    fy, cy = INTR["fy"] * H / INTR["height"], INTR["cy"] * H / INTR["height"]
    v, u = np.mgrid[0:H, 0:W]
    rays = np.stack([(u - cx) / fx, (v - cy) / fy, np.ones_like(u, dtype=float)], -1) @ T[:3, :3].T
    origin = T[:3, 3]
    with np.errstate(divide="ignore", invalid="ignore"):
        t_floor = np.where(rays[..., 2] < 0, -origin[2] / rays[..., 2], np.inf)
    t = t_floor
    if box is not None:
        x0, x1, y0, y1, top = box
        with np.errstate(divide="ignore", invalid="ignore"):
            t_top = (top - origin[2]) / rays[..., 2]
            hit = origin + rays * t_top[..., None]
            on_top = (t_top > 0) & (hit[..., 0] >= x0) & (hit[..., 0] <= x1) & (hit[..., 1] >= y0) & (hit[..., 1] <= y1)
            t_front = (x0 - origin[0]) / rays[..., 0]
            hit = origin + rays * t_front[..., None]
            on_front = (
                (t_front > 0) & (hit[..., 1] >= y0) & (hit[..., 1] <= y1) & (hit[..., 2] <= top) & (hit[..., 2] >= 0)
            )
        t = np.where(on_top, np.minimum(t, t_top), t)
        t = np.where(on_front, np.minimum(t, t_front), t)
    depth = t  # the ray's z component in camera axes is 1, so t is the depth
    return np.where(np.isfinite(depth), depth, 0).astype(np.float32)


def test_a_flat_floor_has_no_obstacles() -> None:
    T = camera_pose()
    assert len(low_obstacles(render(T), INTR, T.reshape(-1))) == 0


def test_a_low_table_is_found_where_it_stands() -> None:
    T = camera_pose()
    table = (1.2, 1.6, -0.3, 0.3, 0.25)  # 25 cm high: below the LiDAR plane
    points = low_obstacles(render(T, table), INTR, T.reshape(-1))
    assert len(points) > 10
    assert points[:, 0].min() >= 1.15 and points[:, 0].max() <= 1.65
    assert np.all(np.abs(points[:, 1]) <= 0.35)
    assert np.all((points[:, 2] >= 0.04) & (points[:, 2] <= 0.30))


def test_a_wrong_scale_is_corrected_by_the_floor() -> None:
    T = camera_pose()
    info: dict[str, float] = {}
    # depth 20 % short: measured from z = 0 the far floor would rise into the obstacle band; from the fitted floor not
    assert len(low_obstacles(render(T) * 0.8, INTR, T.reshape(-1), info=info)) == 0
    assert info["scale"] == pytest.approx(1.25, rel=0.02) and info["floor_share"] > 0.9
    table = (1.2, 1.6, -0.3, 0.3, 0.25)
    points = low_obstacles(render(T, table) * 0.8, INTR, T.reshape(-1))
    assert len(points) > 10 and points[:, 0].min() >= 1.15 and points[:, 0].max() <= 1.65


def test_a_tilted_floor_estimate_is_levelled() -> None:
    T = camera_pose()
    depth = render(T)
    _, u = np.mgrid[0:H, 0:W]
    tilted = depth * (1 + 0.08 * (u - W / 2) / W)  # the model's floor leans a few degrees sideways
    assert len(low_obstacles(tilted.astype(np.float32), INTR, T.reshape(-1))) == 0


def test_no_floor_in_view_gives_nothing() -> None:
    T = camera_pose(tilt=-0.3)  # looking up: walls only
    wall = np.full((H, W), 2.0, np.float32)
    assert len(low_obstacles(wall, INTR, T.reshape(-1))) == 0


def test_project_scan_and_lidar_scale_points() -> None:
    # laser 0.28 m below a level camera, both facing +x; a wall 2 m ahead
    t_cam_laser = transform(0.0, 0.0, -0.28, 0, 0, 0, 1)
    angles = np.linspace(-0.6, 0.6, 121)
    ranges = 2.0 / np.cos(angles)
    uvz = project_scan(ranges, -0.6, angles[1] - angles[0], t_cam_laser, 120, 120, 80, 60, 160, 120)
    assert len(uvz) > 50
    assert np.allclose(uvz[:, 2], 2.0)
    assert np.allclose(uvz[:, 1], 60 + 120 * 0.28 / 2.0)  # below the centre row
    depth = np.full((60, 80), 2.0 / 1.25, np.float32)  # the estimate is 25 % short
    assert lidar_scale_points(depth, uvz, (160, 120)) == pytest.approx(1.25, rel=1e-3)
    assert lidar_scale_points(depth, uvz[:5], (160, 120)) is None


def _frame(T: np.ndarray, up: list[float] | None = None) -> QueuedFrame:
    header = FrameHeader(
        seq=1, timestamp=5.0, pose=T.reshape(-1).tolist(), intrinsics=dict(INTR), world="robot-map", up=up or [0, 0, 1]
    )
    return QueuedFrame("robot-1", header, b"\xff\xd8", 0.0, None)


def test_estimator_sends_obstacles_and_measures_the_scale() -> None:
    T = camera_pose()
    depth_m = render(T, (1.2, 1.6, -0.3, 0.3, 0.25)) / 1.25  # the model's depth is 25 % short

    async def depth_fn(jpeg: bytes, width: int) -> tuple[bytes, dict[str, float]]:
        return np.rint(depth_m * 1000).astype("<u2").tobytes(), {"width": W, "height": H, "scale": 0.001}

    saved: list[float] = []
    est = PosedDepthEstimator("robot-1", "s", depth_fn, lambda f, w, s: None)
    est.on_scale = saved.append
    # LiDAR points: the floor ahead in the image, at their true depth
    v, u = np.mgrid[70:120:4, 4:156:6]
    true = render(T)[v, u]
    est.measure_lidar(np.stack([u * 2.0, v * 2.0, true], -1).reshape(-1, 3), (320, 240))
    done = asyncio.run(est.process(_frame(T)))
    replies = est.take_replies()
    kinds = [r["type"] for r in replies]
    assert kinds == ["lidar_scale", "obstacles"]
    assert replies[0]["ok"] and replies[0]["scale"] == pytest.approx(1.25, rel=0.02) and saved == [replies[0]["scale"]]
    points = np.asarray(replies[1]["points"])
    assert len(points) > 10 and points[:, 0].min() >= 1.15  # found at the true place, with the corrected depth
    assert done.depth is not None
    assert est.take_replies() == []
    # a world that is not z-up (a phone's) gets no obstacles
    est2 = PosedDepthEstimator("p", "s", depth_fn, lambda f, w, s: None)
    asyncio.run(est2.process(_frame(T, up=[0, -1, 0])))
    assert est2.take_replies() == []


def test_aim_at_and_robot_goal() -> None:
    from types import SimpleNamespace

    from basir_robot.frontiers import aim_at

    from basir.api.posed import robot_goal
    from basir.rebuild.walk import POSED_TO_ROOM

    pan, tilt = aim_at((2.0, 2.0, 0.0), (1.0, 1.0, 0.0))
    assert pan == pytest.approx(math.pi / 4) and 0 < tilt < 0.9  # left and down at a floor object
    assert aim_at((0.0, 5.0, 2.0), (0.0, 0.0, 0.0))[1] < 0  # above the camera: looks up
    in_map = SimpleNamespace(position=[1.0, 2.0, 0.3], world="robot-map", session="robot-1:s")
    phone = SimpleNamespace(position=[9.0, 9.0, 9.0], world="phone-x", session="p")
    room_p = (POSED_TO_ROOM @ np.array([1.5, -0.5, 0.4, 1.0]))[:3].tolist()
    in_room = SimpleNamespace(position=room_p, world="home", session="scan_robot-1_20261222")
    other_room = SimpleNamespace(position=room_p, world="home", session="scan_phone-9_20261222")
    assert robot_goal([phone, in_map], "robot-1", "robot-map", "home") == ([1.0, 2.0, 0.3], in_map)
    goal = robot_goal([other_room, in_room], "robot-1", "robot-map", "home")
    assert goal is not None and np.allclose(goal[0], [1.5, -0.5, 0.4]) and goal[1] is in_room
    assert robot_goal([phone, other_room], "robot-1", "robot-map", "home") is None
    goal = robot_goal([in_map, in_room], "robot-1", "robot-map", "home")  # the built room wins over a live sighting
    assert goal is not None and goal[1] is in_room


def test_camera_obstacles_are_remembered_then_forgotten() -> None:
    from basir_robot.ros_pose import OBSTACLE_MEMORY_S, ObstacleCell, remember_obstacles

    cells: dict[tuple[int, int], ObstacleCell] = {}
    assert len(remember_obstacles(cells, [[0.2, 0.9, 0.25], [0.21, 0.91, 0.2]], now=0.0)) == 1  # one 5 cm cell
    kept = remember_obstacles(cells, [], now=10.0)  # an empty set (looking elsewhere) keeps the table
    assert kept == [(pytest.approx(0.2), pytest.approx(0.9), 0.2)]
    assert remember_obstacles(cells, [[3.0, 1.0, 0.1]], now=OBSTACLE_MEMORY_S + 1) == [
        (pytest.approx(3.0), pytest.approx(1.0), 0.1)
    ]


def test_nothing_is_remembered_where_the_robot_stands() -> None:
    from basir_robot.ros_pose import ObstacleCell, remember_obstacles

    cells: dict[tuple[int, int], ObstacleCell] = {}
    remember_obstacles(cells, [[1.2, 1.6, 0.3]], now=0.0)  # in front of where the robot will stop
    kept = remember_obstacles(cells, [[1.05, 1.1, 0.08], [0.7, 0.9, 0.26]], now=1.0, robot_xy=(1.2, 1.13))
    assert sorted((round(x, 2), round(y, 2)) for x, y, _ in kept) == [(0.7, 0.9), (1.2, 1.6)]
    kept = remember_obstacles(cells, [], now=2.0, robot_xy=(1.2, 1.5))  # it drove onto a remembered cell: forgotten
    assert [(round(x, 2), round(y, 2)) for x, y, _ in kept] == [(0.7, 0.9)]


def test_a_camera_obstacle_counts_once_seen_from_a_second_view() -> None:
    from basir_robot.ros_pose import ObstacleCell, remember_obstacles

    cells: dict[tuple[int, int], ObstacleCell] = {}
    table, noise = [0.7, 0.9, 0.26], [2.0, 0.2, 0.06]
    assert remember_obstacles(cells, [table, noise], now=0.0, view=(0.0, 0.0, 0.5)) == []
    assert remember_obstacles(cells, [table, noise], now=0.5, view=(0.05, 0.0, 0.55)) == []  # the same view again
    kept = remember_obstacles(cells, [table], now=1.0, view=(0.4, 0.0, 0.6))  # the robot moved: the table again
    assert [(round(x, 2), round(y, 2)) for x, y, _ in kept] == [(0.7, 0.9)]
    kept = remember_obstacles(cells, [], now=2.0, view=(0.4, 0.0, 2.0))  # confirmed cells stay
    assert len(kept) == 1


def test_camera_cells_near_the_robot_can_be_forgotten() -> None:
    from basir_robot.ros_pose import ObstacleCell, forget_obstacles, remember_obstacles

    cells: dict[tuple[int, int], ObstacleCell] = {}
    remember_obstacles(cells, [[1.0, 1.0, 0.1], [1.5, 1.0, 0.1], [3.0, 1.0, 0.25]], now=0.0)
    assert forget_obstacles(cells, (1.0, 1.2), 1.0) == 2
    assert [(round(x, 2), round(y, 2)) for x, y, _ in remember_obstacles(cells, [], now=1.0)] == [(3.0, 1.0)]
