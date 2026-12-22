"""The robot program's ROS 2 side (docs/59, docs/60): one rclpy node on its own thread that gives

- the camera's pose: the newest tf2 transform map -> camera_link (slam_toolbox + the URDF with the pan/tilt angles),
  None when it is older than `max_age_s` (SLAM lost, the bringup not running). Not interpolated to the frame's time:
  the camera's timestamps are the Pi's monotonic clock, and the robot stands still while it looks around;
- `RosImageCamera`: a sensor_msgs/Image topic (the Gazebo camera) as a `Camera`;
- the map for the robot screen: slam_toolbox's /map drawn as a PNG with the robot on it (`map_png`);
- the scan: `start_scan()` / `stop_scan()` publish /basir/scan_cmd, and /basir/scan_state is kept in `scan_state`.

Needs rclpy, tf2_ros and the ROS message packages (ROS 2 Jazzy on the Pi, or the simulator's container).
"""

from __future__ import annotations

import json
import math
import threading
import time
from typing import Any

import cv2
import numpy as np

from basir_robot.camera import Shot, encode_jpeg
from basir_robot.pose import MAP_UP, Located, ros_to_camera, transform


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
    """The robot's ROS 2 node: pose source (`locate`, `status`), camera topic, map picture and scan commands."""

    def __init__(
        self,
        world: str = "robot-map",
        map_frame: str = "map",
        camera_frame: str = "camera_link",
        base_frame: str = "base_footprint",
        max_age_s: float = 0.5,
        sim_time: bool = False,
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
        # in Gazebo the transforms carry simulation time: the node's clock must too, or every pose looks stale
        overrides = [Parameter("use_sim_time", Parameter.Type.BOOL, True)] if sim_time else []
        self.node = Node("basir_robot_program", parameter_overrides=overrides)
        self.buffer = Buffer()
        self.listener = TransformListener(self.buffer, self.node)
        latched = QoSProfile(
            depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE
        )
        self._scan_cmd = self.node.create_publisher(String, "/basir/scan_cmd", 10)
        self.scan_state: dict[str, Any] = {"state": "unknown"}
        self.on_scan_state: Any = None  # callback(dict), set by the robot program
        self.node.create_subscription(String, "/basir/scan_state", self._on_scan_state, latched)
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
    def _lookup(self, target: str) -> tuple[np.ndarray, float] | None:
        from rclpy.time import Time

        try:
            t = self.buffer.lookup_transform(self.map_frame, target, Time())
        except Exception as e:  # not yet published, or SLAM restarted
            self.last_error = type(e).__name__
            return None
        stamp = t.header.stamp.sec + t.header.stamp.nanosec * 1e-9
        age = max(0.0, self.node.get_clock().now().nanoseconds * 1e-9 - stamp)
        tr, q = t.transform.translation, t.transform.rotation
        return transform(tr.x, tr.y, tr.z, q.x, q.y, q.z, q.w), age

    def locate(self, taken: float) -> Located | None:
        found = self._lookup(self.camera_frame)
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
        }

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
    def _on_scan_state(self, msg: Any) -> None:
        try:
            self.scan_state = json.loads(msg.data)
        except ValueError:
            return
        if self.on_scan_state is not None:
            self.on_scan_state(self.scan_state)

    def start_scan(self) -> None:
        from std_msgs.msg import String

        self._scan_cmd.publish(String(data="start"))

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
            shot = Shot(time.monotonic(), encode_jpeg(np.ascontiguousarray(bgr)), msg.width, msg.height, self._count)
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
