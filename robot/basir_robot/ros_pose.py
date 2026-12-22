"""The camera's pose from ROS 2: the transform map -> camera_link, kept by slam_toolbox and the robot's URDF.

Runs a small rclpy node on its own thread with a tf2 buffer. `locate()` gives the newest transform (not one
interpolated to the frame's time: the camera's timestamps are the Pi's monotonic clock, not ROS time) with its age,
and None when the transform is older than `max_age_s` (SLAM lost, the bringup not running). The robot stands still
while it looks around during a scan (docs/59), so the newest transform is the right one where it matters.

Needs rclpy and tf2_ros, from ROS 2 Jazzy on the Pi or the simulator's container; nothing else imports this module.
"""

from __future__ import annotations

import threading
import time
from typing import Any

from basir_robot.pose import MAP_UP, Located, ros_to_camera, transform


class TfPose:
    def __init__(
        self,
        world: str = "robot-map",
        map_frame: str = "map",
        camera_frame: str = "camera_link",
        max_age_s: float = 0.5,
    ) -> None:
        import rclpy
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.node import Node
        from tf2_ros import Buffer, TransformListener

        if not rclpy.ok():
            rclpy.init()
        self.world, self.map_frame, self.camera_frame, self.max_age_s = world, map_frame, camera_frame, max_age_s
        self.node = Node("basir_robot_pose")
        self.buffer = Buffer()
        self.listener = TransformListener(self.buffer, self.node)
        self.executor = SingleThreadedExecutor()
        self.executor.add_node(self.node)
        self.thread = threading.Thread(target=self.executor.spin, name="ros-tf", daemon=True)
        self.thread.start()
        self.found = self.missing = 0
        self.last_error = ""

    def locate(self, taken: float) -> Located | None:
        from rclpy.time import Time

        try:
            t = self.buffer.lookup_transform(self.map_frame, self.camera_frame, Time())
        except Exception as e:  # not yet published, or SLAM restarted
            self.missing += 1
            self.last_error = type(e).__name__
            return None
        stamp = t.header.stamp.sec + t.header.stamp.nanosec * 1e-9
        now = self.node.get_clock().now().nanoseconds * 1e-9
        age = max(0.0, now - stamp)
        if age > self.max_age_s:
            self.missing += 1
            self.last_error = f"transform {age:.1f} s old"
            return None
        tr, q = t.transform.translation, t.transform.rotation
        self.found += 1
        return Located(ros_to_camera(transform(tr.x, tr.y, tr.z, q.x, q.y, q.z, q.w)), self.world, MAP_UP, age)

    def status(self) -> dict[str, Any]:
        return {
            "source": "ros",
            "world": self.world,
            "found": self.found,
            "missing": self.missing,
            "last_error": self.last_error,
            "checked_at": time.time(),
        }

    def close(self) -> None:
        import rclpy

        self.executor.shutdown()
        self.node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
