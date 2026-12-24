"""The robot program's ROS 2 side (docs/59, docs/60): one rclpy node on its own thread that gives

- the camera's pose: the tf2 transform map -> camera_link **at the moment the picture was taken** (slam_toolbox +
  the URDF with the pan/tilt angles), None when that is older than `max_age_s` (SLAM lost, the bringup not running).
  - The frame's time is the Pi's monotonic clock; it becomes ROS time through the offset between the two clocks,
    minus `camera_latency_s` (a USB camera's frames are some 80 ms old when grabbed).
  - A Gazebo image brings its own ROS stamp, turned into monotonic time on arrival, so it needs no latency.
  - The newest transform used to stand in for every frame. While the robot turned, that put pictures up to ~15
    degrees off, and the room build failed its free-space check: 35 % with all frames vs 6.7 % with only the
    still ones (sim, 2026-12-22).
- `RosImageCamera`: a sensor_msgs/Image topic (the Gazebo camera) as a `Camera`;
- the map for the robot screen: slam_toolbox's /map drawn as a PNG with the robot on it (`map_png`);
- the scan: `start_scan()` / `stop_scan()` publish /basir/scan_cmd, and /basir/scan_state is kept in `scan_state`;
- the camera's pan/tilt (`aim`, docs/61), the laptop's low obstacles as a PointCloud2 on /camera_obstacles for Nav2
  (`publish_obstacles`) and the LiDAR scan projected into the image for the depth scale (`lidar_points`).

Needs rclpy, tf2_ros and the ROS message packages (ROS 2 Jazzy on the Pi, or the simulator's container).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
import threading
import time
from typing import Any

import cv2
import numpy as np

from basir_robot.camera import Shot, encode_jpeg
from basir_robot.pose import MAP_UP, Located, project_scan, ros_to_camera, transform
from basir_robot.wire import Intrinsics

OBSTACLE_CELL_M = 0.05  # the laptop's obstacle cell (basir.api.posed.OBSTACLE_VOXEL)
OBSTACLE_MEMORY_S = 600.0  # how long a cell the camera marked is republished (a bag moved away goes after this)
OBSTACLE_CLEAR_M = 0.3  # the robot's radius (0.24 m) and a margin: no camera obstacle there
OBSTACLE_VIEW_MOVE_M = 0.25  # a cell counts once seen from two views this far apart...
OBSTACLE_VIEW_TURN = 0.3  # ...or with the camera turned this much (radians)


@dataclass
class ObstacleCell:
    z: float
    seen: float  # when last marked
    views: list[tuple[float, float, float]] = field(
        default_factory=list
    )  # (robot x, y, camera bearing) it was seen from
    confirmed: bool = False


def _other_view(a: tuple[float, float, float], b: tuple[float, float, float]) -> bool:
    turn = abs(math.atan2(math.sin(a[2] - b[2]), math.cos(a[2] - b[2])))
    return math.hypot(a[0] - b[0], a[1] - b[1]) >= OBSTACLE_VIEW_MOVE_M or turn >= OBSTACLE_VIEW_TURN


def remember_obstacles(
    cells: dict[tuple[int, int], ObstacleCell],
    points: list[list[float]],
    now: float,
    robot_xy: tuple[float, float] | None = None,
    view: tuple[float, float, float] | None = None,
) -> list[tuple[float, float, float]]:
    """Add `points` (map x, y, z) to `cells` (5 cm cell -> ObstacleCell), forget cells older than OBSTACLE_MEMORY_S,
    and return every confirmed cell as a point to publish.

    - A cell is confirmed once it was marked from two different views (`view` = robot x, y and the camera's map
      bearing; another view is OBSTACLE_VIEW_MOVE_M away or turned OBSTACLE_VIEW_TURN). Monocular depth noise near
      the floor mostly comes from one view and is not seen again: over a 10-minute Gazebo search 65 % of the cells
      remembered from single sets were more than 25 cm from anything real, and they walled the robot in
      (2026-12-23). A set with no `view` confirms at once.
    - Nothing can be where the robot stands: points and cells within OBSTACLE_CLEAR_M of `robot_xy` are dropped. With
      the camera tilted steeply down at a find, one point 15 cm from the robot's centre put it inside an obstacle
      and Nav2 could neither drive nor turn.
    """

    def clear(x: float, y: float) -> bool:
        return robot_xy is not None and math.hypot(x - robot_xy[0], y - robot_xy[1]) < OBSTACLE_CLEAR_M

    for p in points:
        x, y, z = (float(c) for c in p[:3])
        if clear(x, y):
            continue
        key = (round(x / OBSTACLE_CELL_M), round(y / OBSTACLE_CELL_M))
        cell = cells.get(key)
        if cell is None:
            cell = cells[key] = ObstacleCell(z, now)
        cell.z, cell.seen = z, now
        if view is None:
            cell.confirmed = True
        elif not cell.confirmed:
            if any(_other_view(view, v) for v in cell.views):
                cell.confirmed = True
            elif len(cell.views) < 8:
                cell.views.append(view)
    for key in [
        k
        for k, c in cells.items()
        if now - c.seen > OBSTACLE_MEMORY_S or clear(k[0] * OBSTACLE_CELL_M, k[1] * OBSTACLE_CELL_M)
    ]:
        del cells[key]
    return [(i * OBSTACLE_CELL_M, j * OBSTACLE_CELL_M, c.z) for (i, j), c in cells.items() if c.confirmed]


def forget_obstacles(cells: dict[tuple[int, int], ObstacleCell], xy: tuple[float, float], radius: float) -> int:
    """Forget the remembered camera cells within `radius` of `xy`; how many went."""
    near = [k for k in cells if math.hypot(k[0] * OBSTACLE_CELL_M - xy[0], k[1] * OBSTACLE_CELL_M - xy[1]) < radius]
    for k in near:
        del cells[k]
    return len(near)


def draw_map(data: np.ndarray, robot_cell: tuple[float, float] | None, heading: float | None, scale: int = 3) -> bytes:
    """An occupancy grid (rows bottom-up, as ROS stores it) as a PNG: unknown grey, free light, walls dark, the robot a
    blue dot with a heading tick. Flipped so north is up on the screen."""
    image = np.full((*data.shape, 3), 60, np.uint8)  # unknown
    image[(data >= 0) & (data < 25)] = (235, 235, 230)
    image[data >= 65] = (30, 30, 30)
    image = cv2.resize(image, (data.shape[1] * scale, data.shape[0] * scale), interpolation=cv2.INTER_NEAREST)
    if robot_cell is not None:
        r, c = robot_cell
        centre = (round(c * scale), round(r * scale))
        cv2.circle(image, centre, 3 * scale, (219, 128, 29), -1)  # BGR: Basir's accent blue
        if heading is not None:
            tip = (round(centre[0] + 6 * scale * math.cos(heading)), round(centre[1] + 6 * scale * math.sin(heading)))
            cv2.line(image, centre, tip, (219, 128, 29), max(1, scale))
    ok, png = cv2.imencode(".png", np.ascontiguousarray(image[::-1]))
    if not ok:
        raise ValueError("PNG encoding failed")
    return png.tobytes()


class RosLink:
    posed_only = True  # a frame without its map pose is not sent (Streamer.message)

    """The robot's ROS 2 node: pose source (`locate`, `status`), camera topic, map picture and scan commands."""

    def __init__(
        self,
        world: str = "robot-map",
        map_frame: str = "map",
        camera_frame: str = "camera_link",
        base_frame: str = "base_footprint",
        max_age_s: float = 0.5,
        sim_time: bool = False,
        camera_latency_s: float = 0.0,
    ) -> None:
        import rclpy
        from rclpy.executors import MultiThreadedExecutor
        from rclpy.node import Node
        from rclpy.parameter import Parameter
        from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
        from std_msgs.msg import String
        from tf2_ros import Buffer, TransformListener

        if not rclpy.ok():
            rclpy.init()
        self.world, self.map_frame, self.camera_frame, self.base_frame = world, map_frame, camera_frame, base_frame
        self.max_age_s = max_age_s
        self.camera_latency_s = camera_latency_s
        # in Gazebo the transforms carry simulation time: the node's clock must too, or every pose looks stale
        overrides = [Parameter("use_sim_time", Parameter.Type.BOOL, True)] if sim_time else []
        self.node = Node("basir_robot_program", parameter_overrides=overrides)
        self.buffer = Buffer()
        self.listener = TransformListener(self.buffer, self.node)
        latched = QoSProfile(
            depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE
        )
        self._scan_cmd = self.node.create_publisher(String, "/basir/scan_cmd", 10)
        self._goto = self.node.create_publisher(String, "/basir/goto", 10)
        self._search = self.node.create_publisher(String, "/basir/search", 10)
        self._search_hint = self.node.create_publisher(String, "/basir/search_hint", 10)
        from sensor_msgs.msg import JointState
        from std_msgs.msg import Float64

        self._pan_cmd = self.node.create_publisher(Float64, "/pan_cmd", 10)
        self._tilt_cmd = self.node.create_publisher(Float64, "/tilt_cmd", 10)
        self.pantilt_target = (0.0, 0.0)
        self.pantilt_now: tuple[float, float] | None = None
        self.node.create_subscription(JointState, "/joint_states", self._on_joints, 10)
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import LaserScan, PointCloud2

        self._scan: Any = None
        self.node.create_subscription(LaserScan, "/scan", self._on_scan, qos_profile_sensor_data)
        self._obstacles_pub = self.node.create_publisher(PointCloud2, "/camera_obstacles", 10)
        self.obstacle_points = 0
        self._obstacle_cells: dict[tuple[int, int], ObstacleCell] = {}  # 5 cm cell -> what the camera marked there
        self.scan_state: dict[str, Any] = {"state": "unknown"}
        self.on_scan_state: Any = None  # callback(dict), set by the robot program
        self.node.create_subscription(String, "/basir/scan_state", self._on_scan_state, latched)
        self.node.create_subscription(String, "/basir/forget_obstacles", self._on_forget_obstacles, 10)
        self._map: tuple[np.ndarray, float, float, float] | None = None
        self._map_png: bytes | None = None
        self._map_png_at = 0.0
        from nav_msgs.msg import OccupancyGrid

        self.node.create_subscription(OccupancyGrid, "/map", self._on_map, latched)
        self.executor = MultiThreadedExecutor()
        self.executor.add_node(self.node)
        self.thread = threading.Thread(target=self.executor.spin, name="ros", daemon=True)
        self.thread.start()
        self.found = self.missing = 0
        self.last_error = ""

    # ---- pose ----
    def ros_seconds(self) -> float:
        return float(self.node.get_clock().now().nanoseconds) * 1e-9

    def ros_time_of(self, taken: float) -> float:
        """A monotonic timestamp (when a frame was grabbed) in the node's ROS clock (wall or Gazebo time)."""
        return self.ros_seconds() - (time.monotonic() - taken) - self.camera_latency_s

    def _lookup(self, target: str, at: float | None = None) -> tuple[np.ndarray, float] | None:
        from rclpy.duration import Duration
        from rclpy.time import Time

        try:
            if at is None:
                t = self.buffer.lookup_transform(self.map_frame, target, Time())
            else:  # the transform when the picture was taken; wait a little for one that has not arrived yet
                when = Time(nanoseconds=int(at * 1e9), clock_type=self.node.get_clock().clock_type)
                t = self.buffer.lookup_transform(self.map_frame, target, when, timeout=Duration(seconds=0.06))
        except Exception as e:  # not yet published, SLAM restarted, or the picture is older than the TF buffer
            self.last_error = type(e).__name__
            return None
        stamp = t.header.stamp.sec + t.header.stamp.nanosec * 1e-9
        age = max(0.0, self.node.get_clock().now().nanoseconds * 1e-9 - stamp)
        tr, q = t.transform.translation, t.transform.rotation
        return transform(tr.x, tr.y, tr.z, q.x, q.y, q.z, q.w), age

    def locate(self, taken: float) -> Located | None:
        found = self._lookup(self.camera_frame, self.ros_time_of(taken))
        if found is None:
            self.missing += 1
            return None
        pose, age = found
        if age > self.max_age_s:
            self.missing += 1
            self.last_error = f"transform {age:.1f} s old"
            return None
        self.found += 1
        return Located(ros_to_camera(pose), self.world, MAP_UP, age)

    def status(self) -> dict[str, Any]:
        return {
            "source": "ros",
            "world": self.world,
            "found": self.found,
            "missing": self.missing,
            "last_error": self.last_error if self.missing and not self.found else "",
            "scan": self.scan_state,
            "pantilt": {
                "target": [round(v, 2) for v in self.pantilt_target],
                "now": [round(v, 2) for v in self.pantilt_now] if self.pantilt_now else None,
            },
        }

    # ---- camera obstacles and LiDAR depth scale (docs/61) ----
    def _on_scan(self, msg: Any) -> None:
        self._scan = msg

    def publish_obstacles(self, message: dict[str, Any]) -> None:
        """The laptop's `{"type": "obstacles", "points": [[x, y, z], ...]}` (map frame) -> /camera_obstacles, with
        every cell marked in the last OBSTACLE_MEMORY_S.

        Each set holds only what the camera sees now. The camera layer has nothing that re-marks a cell the way the
        LiDAR re-marks walls, so a costmap reset or resize (the global costmap resizes as the SLAM map grows) lost the
        coffee table in Gazebo. Republishing the remembered cells puts them back."""
        from sensor_msgs_py import point_cloud2
        from std_msgs.msg import Header

        if message.get("world") not in (None, self.world):
            return
        pose = self._robot_pose()
        robot = (pose[0], pose[1]) if pose is not None else None
        view = None
        if pose is not None and self.pantilt_now is not None:
            view = (pose[0], pose[1], pose[2] + self.pantilt_now[0])
        points = remember_obstacles(self._obstacle_cells, message.get("points", []), time.monotonic(), robot, view)
        header = Header()
        header.frame_id = self.map_frame
        header.stamp = self.node.get_clock().now().to_msg()
        self._obstacles_pub.publish(point_cloud2.create_cloud_xyz32(header, points))
        self.obstacle_points = len(points)

    def _robot_pose(self) -> tuple[float, float, float] | None:
        """The robot's map x, y and yaw now, or None."""
        from rclpy.time import Time

        try:
            t = self.buffer.lookup_transform(self.map_frame, self.base_frame, Time())
        except Exception:
            return None
        q = t.transform.rotation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        return float(t.transform.translation.x), float(t.transform.translation.y), yaw

    def lidar_points(self, intrinsics: Intrinsics, laser_frame: str = "laser_link") -> np.ndarray | None:
        """The newest LiDAR scan as (u, v, z) in the camera image, or None without a scan or the transform."""
        from rclpy.time import Time

        scan = self._scan
        if scan is None:
            return None
        try:
            t = self.buffer.lookup_transform(self.camera_frame, laser_frame, Time())
        except Exception as e:
            self.last_error = type(e).__name__
            return None
        tr, q = t.transform.translation, t.transform.rotation
        i = intrinsics
        return project_scan(
            np.asarray(scan.ranges, dtype=np.float64),
            scan.angle_min,
            scan.angle_increment,
            transform(tr.x, tr.y, tr.z, q.x, q.y, q.z, q.w),
            i.fx,
            i.fy,
            i.cx,
            i.cy,
            i.width,
            i.height,
        )

    # ---- pan/tilt ----
    def _on_joints(self, msg: Any) -> None:
        joints = dict(zip(msg.name, msg.position, strict=False))
        if "pan_joint" in joints and "tilt_joint" in joints:
            self.pantilt_now = (float(joints["pan_joint"]), float(joints["tilt_joint"]))

    def aim(self, pan: float, tilt: float) -> tuple[float, float]:
        """Point the camera (radians; a positive pan looks left, a positive tilt looks down). The base node clamps
        to the calibrated limits and ramps; during a scan the scan node's next view overrides this."""
        from std_msgs.msg import Float64

        pan = max(-math.pi / 2, min(math.pi / 2, float(pan)))
        tilt = max(-0.6, min(0.9, float(tilt)))
        self.pantilt_target = (pan, tilt)
        self._pan_cmd.publish(Float64(data=pan))
        self._tilt_cmd.publish(Float64(data=tilt))
        return self.pantilt_target

    # ---- map ----
    def _on_map(self, msg: Any) -> None:
        data = np.asarray(msg.data, dtype=np.int8).reshape(msg.info.height, msg.info.width)
        o = msg.info.origin.position
        self._map = (data, msg.info.resolution, o.x, o.y)

    def map_available(self) -> bool:
        return self._map is not None

    def map_png(self) -> bytes | None:
        """The map with the robot on it, redrawn at most once a second."""
        if self._map is None:
            return None
        if self._map_png is not None and time.monotonic() - self._map_png_at < 1.0:
            return self._map_png
        data, resolution, ox, oy = self._map
        robot = self._lookup(self.base_frame)
        cell, heading = None, None
        if robot is not None:
            pose = robot[0]
            cell = ((pose[1, 3] - oy) / resolution, (pose[0, 3] - ox) / resolution)
            heading = math.atan2(pose[1, 0], pose[0, 0])  # drawn before the flip, rows along +y
        self._map_png, self._map_png_at = draw_map(data, cell, heading), time.monotonic()
        return self._map_png

    # ---- scan ----
    def _on_forget_obstacles(self, msg: Any) -> None:
        """The scan node's `{"x", "y", "radius"}`: two goals in a row failed, maybe a fence of camera noise."""
        try:
            body = json.loads(msg.data)
            x, y, radius = float(body["x"]), float(body["y"]), float(body.get("radius", 1.0))
        except (ValueError, KeyError, TypeError):
            return
        gone = forget_obstacles(self._obstacle_cells, (x, y), radius)
        if gone:
            self.last_error = f"forgot {gone} camera obstacle cells near the robot"

    def _on_scan_state(self, msg: Any) -> None:
        try:
            self.scan_state = json.loads(msg.data)
        except ValueError:
            return
        if self.on_scan_state is not None:
            self.on_scan_state(self.scan_state)

    def start_scan(self) -> bool:
        """False while no scan node listens yet (ROS still starting after boot): a start sent then would be lost."""
        from std_msgs.msg import String

        if self._scan_cmd.get_subscription_count() == 0:
            return False
        self._scan_cmd.publish(String(data="start"))
        return True

    def goto(self, position: list[float], label: str) -> None:
        """Drive to a remembered object (map frame) and point the camera at it; the scan node does it (docs/61)."""
        from std_msgs.msg import String

        x, y, z = (float(v) for v in position[:3])
        self._goto.publish(String(data=json.dumps({"x": x, "y": y, "z": z, "label": label})))

    def search_ready(self) -> bool:
        return bool(self._search.get_subscription_count())

    def search(self, label: str, target: list[float] | None = None, seen_from: list[float] | None = None) -> bool:
        """Look for something (docs/61), or with `target` (map frame, seen from the camera at `seen_from`) make sure
        where a remembered one is and go to it; False while no scan node listens yet."""
        from std_msgs.msg import String

        if self._search.get_subscription_count() == 0:
            return False
        self._search.publish(String(data=json.dumps({"label": label, "target": target, "from": seen_from})))
        return True

    def search_hint(self, hint: dict[str, Any]) -> None:
        """The laptop's answer to a search stop's views: scores per view, or where the thing is."""
        from std_msgs.msg import String

        self._search_hint.publish(String(data=json.dumps(hint)))

    def stop_scan(self) -> None:
        from std_msgs.msg import String

        self._scan_cmd.publish(String(data="stop"))

    def camera(self, topic: str) -> RosImageCamera:
        return RosImageCamera(self, topic)

    def close(self) -> None:
        import rclpy

        self.executor.shutdown()
        self.node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


class RosImageCamera:
    """A sensor_msgs/Image topic (rgb8 or bgr8) as a `Camera`: the newest image as a JPEG."""

    def __init__(self, link: RosLink, topic: str) -> None:
        from rclpy.qos import qos_profile_sensor_data

        self.link = link
        from sensor_msgs.msg import Image

        self._lock = threading.Lock()
        self._shot: Shot | None = None
        self._count = 0
        self.fps = 0.0
        self.error = ""
        self._window = (time.monotonic(), 0)
        link.node.create_subscription(Image, topic, self._on_image, qos_profile_sensor_data)

    def _on_image(self, msg: Any) -> None:
        try:
            channels = 3 if msg.encoding in ("rgb8", "bgr8") else 0
            if not channels:
                self.error = f"unsupported encoding {msg.encoding}"
                return
            image = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)[:, : msg.width * 3]
            image = image.reshape(msg.height, msg.width, 3)
            bgr = image[:, :, ::-1] if msg.encoding == "rgb8" else image
            self._count += 1
            # when it was taken, in monotonic time: its own ROS stamp, as old as it is now on the node's clock
            stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            age = max(0.0, self.link.ros_seconds() - stamp) if stamp > 0 else 0.0
            taken = time.monotonic() - age
            shot = Shot(taken, encode_jpeg(np.ascontiguousarray(bgr)), msg.width, msg.height, self._count)
        except Exception as e:  # a malformed image must not kill the ROS thread
            self.error = repr(e)
            return
        with self._lock:
            self._shot = shot
        start, n = self._window
        n += 1
        if (span := time.monotonic() - start) >= 2.0:
            self.fps, self._window = round(n / span, 1), (time.monotonic(), 0)
        else:
            self._window = (start, n)

    def latest(self) -> Shot | None:
        with self._lock:
            return self._shot

    def close(self) -> None:
        pass
