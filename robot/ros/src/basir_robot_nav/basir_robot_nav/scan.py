"""The robot's room scan (docs/60): drive to frontiers, stop, look around with the camera, until the room is mapped.

Topics:
    /basir/scan_cmd    std_msgs/String in: "start" | "stop" (the robot program forwards the screen's Start/Stop)
    /basir/scan_state  std_msgs/String out, JSON: {"state", "explored", "stops", "goal"?, "why"?}
                       states: idle, choosing, driving, looking, returning, done, stopped, failed
    /map               nav_msgs/OccupancyGrid in (slam_toolbox)
    /pan_cmd /tilt_cmd std_msgs/Float64 out: the camera's pan/tilt (radians)
Action: navigate_to_pose (Nav2).

The frontier choice is basir_robot.frontiers (tested without ROS). The scan runs on its own thread and waits on
futures that the executor (main thread) completes.
"""

from __future__ import annotations

import json
import math
import threading
import time

from action_msgs.msg import GoalStatus
from basir_robot.frontiers import Grid, choose, explored_share, find_frontiers
from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import OccupancyGrid
import numpy as np
import rclpy
from rclpy.action import ActionClient
from rclpy.duration import Duration
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from std_msgs.msg import Float64, String
from tf2_ros import Buffer, TransformListener

PAN_ANGLES = (0.0, -1.2, -0.6, 0.6, 1.2)  # looked at in this order at each stop, then back to 0


def _yaw(q: object) -> float:
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))  # type: ignore[attr-defined]


class Scan(Node):
    def __init__(self) -> None:
        super().__init__("basir_scan")
        self.min_frontier_m = self.declare_parameter("min_frontier_m", 0.5).value
        self.look_settle_s = self.declare_parameter("look_settle_s", 1.0).value
        self.goal_timeout_s = self.declare_parameter("goal_timeout_s", 60.0).value
        self.max_minutes = self.declare_parameter("max_minutes", 20.0).value
        self.tf = Buffer()
        self.listener = TransformListener(self.tf, self)
        self.nav = ActionClient(self, NavigateToPose, "navigate_to_pose")
        latched = QoSProfile(
            depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE
        )
        self.create_subscription(OccupancyGrid, "/map", self._on_map, latched)
        self.create_subscription(String, "/basir/scan_cmd", self._on_cmd, 10)
        self.state_pub = self.create_publisher(String, "/basir/scan_state", latched)
        self.pan_pub = self.create_publisher(Float64, "/pan_cmd", 10)
        self.tilt_pub = self.create_publisher(Float64, "/tilt_cmd", 10)
        self.grid: Grid | None = None
        self.stop_flag = threading.Event()
        self.worker: threading.Thread | None = None
        self.stops = 0
        self.goal_handle = None
        self._say("idle")

    # ---- inputs ----
    def _on_map(self, msg: OccupancyGrid) -> None:
        data = np.asarray(msg.data, dtype=np.int8).reshape(msg.info.height, msg.info.width)
        o = msg.info.origin.position
        self.grid = Grid(data, msg.info.resolution, o.x, o.y)

    def _on_cmd(self, msg: String) -> None:
        command = msg.data.strip().lower()
        if command == "start" and (self.worker is None or not self.worker.is_alive()):
            self.stop_flag.clear()
            self.worker = threading.Thread(target=self._run, daemon=True)
            self.worker.start()
        elif command == "stop":
            self.stop_flag.set()
            if self.goal_handle is not None:
                self.goal_handle.cancel_goal_async()

    # ---- outputs ----
    def _say(self, state: str, **extra: object) -> None:
        explored = round(explored_share(self.grid), 3) if self.grid is not None else 0.0
        body = {"state": state, "explored": explored, "stops": self.stops, **extra}
        self.state_pub.publish(String(data=json.dumps(body)))
        self.get_logger().info(f"scan: {state} {extra if extra else ''}")

    def _pan(self, angle: float, tilt: float = 0.0) -> None:
        self.pan_pub.publish(Float64(data=float(angle)))
        self.tilt_pub.publish(Float64(data=float(tilt)))

    # ---- helpers ----
    def _robot(self) -> tuple[float, float, float] | None:
        try:
            t = self.tf.lookup_transform("map", "base_footprint", Time(), timeout=Duration(seconds=0.5))
        except Exception:
            return None
        tr = t.transform.translation
        return tr.x, tr.y, _yaw(t.transform.rotation)

    def _wait(self, future: object, timeout: float) -> bool:
        deadline = time.monotonic() + timeout
        while not future.done():  # type: ignore[attr-defined]
            if self.stop_flag.is_set() or time.monotonic() > deadline:
                return False
            time.sleep(0.05)
        return True

    def _go(self, x: float, y: float, yaw: float | None = None) -> bool | None:
        """True when Nav2 reached the pose, False when it tried and failed, None when it refused the goal (not
        active yet, or the goal is outside the map), so the frontier is not written off."""
        goal = NavigateToPose.Goal()
        pose = PoseStamped()
        pose.header.frame_id = "map"
        pose.header.stamp = self.get_clock().now().to_msg()
        pose.pose.position.x, pose.pose.position.y = float(x), float(y)
        if yaw is not None:
            pose.pose.orientation.z, pose.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        else:
            pose.pose.orientation.w = 1.0
        goal.pose = pose
        sent = self.nav.send_goal_async(goal)
        if not self._wait(sent, 10) or not sent.result().accepted:
            return None
        self.goal_handle = sent.result()
        result = self.goal_handle.get_result_async()
        ok = self._wait(result, self.goal_timeout_s)
        if not ok:
            self.goal_handle.cancel_goal_async()
            self.goal_handle = None
            return False
        self.goal_handle = None
        return result.result().status == GoalStatus.STATUS_SUCCEEDED

    def _look_around(self) -> None:
        self._say("looking")
        for angle in PAN_ANGLES:
            if self.stop_flag.is_set():
                break
            self._pan(angle)
            time.sleep(self.look_settle_s)  # the camera settles; the robot program keeps sending frames
        self._pan(0.0)

    # ---- the scan ----
    def _run(self) -> None:
        self.stops = 0
        failed: list[tuple[float, float]] = []
        if not self.nav.wait_for_server(timeout_sec=30):
            self._say("failed", why="Nav2 is not running")
            return
        started = time.monotonic()
        deadline = started + 60 * self.max_minutes
        start = None
        while start is None and not self.stop_flag.is_set():
            start = self._robot()
            time.sleep(0.2)
        self._look_around()  # the first view, before moving
        empty_rounds = refused = 0
        while not self.stop_flag.is_set() and time.monotonic() < deadline:
            self._say("choosing")
            robot = self._robot()
            if robot is None or self.grid is None:
                time.sleep(0.5)
                continue
            frontiers = find_frontiers(self.grid, self.min_frontier_m)
            target = choose(frontiers, *robot, failed=failed)
            if target is None:
                empty_rounds += 1  # the map may still be catching up after the last stop
                if empty_rounds >= 3:
                    break
                time.sleep(2.0)
                continue
            empty_rounds = 0
            self._say("driving", goal=[round(target.x, 2), round(target.y, 2)])
            reached = self._go(target.x, target.y)
            if reached:
                self.stops += 1
                self._look_around()
            elif reached is None:
                refused += 1
                if refused >= 10:
                    self._say("failed", why="Nav2 keeps refusing goals: is it active?")
                    return
                time.sleep(2.0)
            else:
                failed.append((target.x, target.y))
        if self.stop_flag.is_set():
            self._say("stopped")
            return
        if start is not None:
            self._say("returning")
            self._go(start[0], start[1], start[2])
        self._say("done", minutes=round((time.monotonic() - started) / 60, 1), failed=len(failed))


def main() -> None:
    rclpy.init()
    node = Scan()
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    try:
        executor.spin()
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
