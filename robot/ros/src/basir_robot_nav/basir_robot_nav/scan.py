"""The robot's room scan (docs/60): drive to frontiers, stop, look around with the camera, until the room is mapped.

Topics:
    /basir/scan_cmd    std_msgs/String in: "start" | "stop" (the robot program forwards the screen's Start/Stop)
    /basir/goto        std_msgs/String in, JSON {"x", "y", "z", "label"}: drive to an object Basir remembers, in the
                       map frame, stop in front of it and point the camera at it (docs/61); "stop" on scan_cmd ends it
    /basir/search      std_msgs/String in, JSON {"label", "target"?}: look for something (docs/61): drive between
                       frontiers and viewpoints, look around at each stop; once the laptop sees it (or with
                       "target", where it remembers it), close in on it until two looks agree, then go to it;
                       "stop" on scan_cmd ends it
    /basir/search_hint std_msgs/String in, JSON {"scores": [[x, y, bearing, score], ...], "found": {x, y, z,
                       label} | null}: the laptop's answer to a stop's views, relayed by the robot program
    /basir/scan_state  std_msgs/String out, JSON: {"state", "explored", "stops", "goal"?, "why"?}
                       states: idle, choosing, driving, looking, returning, done, stopped, failed; for a go-to
                       (with "goto": label): going, arrived, unreachable; for a search (with "search": label):
                       searching, looking (one per settled view, with "view", "x", "y", "bearing"), looked,
                       found, checking (a nearer look), not_found, stopped, then the go-to's states
    /map               nav_msgs/OccupancyGrid in (slam_toolbox)
    /basir/forget_obstacles std_msgs/String out, JSON {"x", "y", "radius"}: two search goals failed in a row, the
                       robot program forgets the camera obstacles near it
    /pan_cmd /tilt_cmd std_msgs/Float64 out: the camera's pan/tilt (radians; a positive tilt looks down)
    /pantilt/settled   std_msgs/Bool in (the real robot's base node); in simulation /joint_states reaching the
                       target stands in for it
Action: navigate_to_pose (Nav2).

The frontier choice is basir_robot.frontiers (tested without ROS). The scan runs on its own thread and waits on
futures that the executor (main thread) completes.

The camera works in two ways (docs/61):
- **while driving** it looks down (`drive_tilt`, about 25 degrees) and toward the goal, so the laptop's depth sees
  things below the LiDAR plane (a coffee table, shoes, a bag) and sends them back as camera obstacles for Nav2;
- **at each stop** it looks level through `PAN_ANGLES`, then low through `LOW_PANS`, waiting for the servos to
  settle before each view.
"""

from __future__ import annotations

import json
import math
import os
import threading
import time

from action_msgs.msg import GoalStatus
from basir_robot.frontiers import (
    Grid,
    View,
    aim_at,
    approach_pose,
    choose,
    explored_share,
    find_frontiers,
    height_at,
    nearest_on_ray,
    ray_estimate,
    side_viewpoints,
    triangulate,
    unvisited,
    view_gains,
    viewpoints,
)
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
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, Float64, String
from tf2_ros import Buffer, TransformListener

PAN_ANGLES = (0.0, -1.2, -0.6, 0.6, 1.2)  # looked at level in this order at each stop
LOW_PANS = (0.6, 0.0, -0.6)  # then at `drive_tilt`: the floor and low tables
DRIVE_PAN_LIMIT = 0.6  # while driving the camera turns at most this far toward the goal
CLOSE_IN_STANDOFF_M = 1.2  # a found thing is looked at again from about this far
CLOSE_IN_TRIES = 3
REJECTED_RADIUS_M = 0.7
# Bearings from a box in a picture (not from a depth estimate) cross well at a smaller angle: in Gazebo three looks
# were each within 0.03 rad of the ball, the two most different 18 degrees apart, and crossed 0.23 m from it
BEARING_MIN_ANGLE = 0.25  # a later find this near one no nearer look confirmed is the same mistake
CAMERA_HEIGHT_M = 0.51  # when the laptop does not say where the camera stood (mechanical_design/dims.py)


def _xyz(value: object) -> tuple[float, float, float] | None:
    """[x, y, z] from a JSON message, or None."""
    if not isinstance(value, list | tuple) or len(value) < 3:
        return None
    try:
        return float(value[0]), float(value[1]), float(value[2])
    except (TypeError, ValueError):
        return None


def _yaw(q: object) -> float:
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))  # type: ignore[attr-defined]


class Scan(Node):
    def __init__(self) -> None:
        super().__init__("basir_scan")
        self.min_frontier_m = self.declare_parameter("min_frontier_m", 0.5).value
        self.look_hold_s = self.declare_parameter("look_hold_s", 0.7).value  # still frames per view, once settled
        self.drive_tilt = self.declare_parameter("drive_tilt", 0.45).value
        self.map_file = str(self.declare_parameter("map_file", "").value)  # where a finished scan saves the map
        self.goal_timeout_s = self.declare_parameter("goal_timeout_s", 60.0).value
        self.max_minutes = self.declare_parameter("max_minutes", 20.0).value
        self.search_max_minutes = self.declare_parameter("search_max_minutes", 10.0).value
        self.hint_timeout_s = self.declare_parameter("hint_timeout_s", 15.0).value  # the laptop's answer per stop
        self.tf = Buffer()
        self.listener = TransformListener(self.tf, self)
        self.nav = ActionClient(self, NavigateToPose, "navigate_to_pose")
        latched = QoSProfile(
            depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE
        )
        self.create_subscription(OccupancyGrid, "/map", self._on_map, latched)
        self.create_subscription(String, "/basir/scan_cmd", self._on_cmd, 10)
        self.create_subscription(String, "/basir/goto", self._on_goto, 10)
        self.create_subscription(String, "/basir/search", self._on_search, 10)
        self.create_subscription(String, "/basir/search_hint", self._on_hint, 10)
        self.hint: dict | None = None
        self.hint_event = threading.Event()
        self.create_subscription(Bool, "/pantilt/settled", self._on_settled, 10)
        self.create_subscription(JointState, "/joint_states", self._on_joints, 10)
        self.settled_msg: tuple[float, bool] | None = None  # (when, value) from the real base node
        self.joints: dict[str, float] = {}
        self.aim = (0.0, 0.0)
        self.state_pub = self.create_publisher(String, "/basir/scan_state", latched)
        self.pan_pub = self.create_publisher(Float64, "/pan_cmd", 10)
        self.tilt_pub = self.create_publisher(Float64, "/tilt_cmd", 10)
        self.forget_pub = self.create_publisher(String, "/basir/forget_obstacles", 10)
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

    def _on_settled(self, msg: Bool) -> None:
        self.settled_msg = (time.monotonic(), bool(msg.data))

    def _on_joints(self, msg: JointState) -> None:
        self.joints.update(zip(msg.name, msg.position, strict=False))

    def _on_goto(self, msg: String) -> None:
        try:
            body = json.loads(msg.data)
            target = (float(body["x"]), float(body["y"]), float(body.get("z", 0.0)))
        except (ValueError, KeyError, TypeError):
            self.get_logger().warning(f"bad goto: {msg.data!r}")
            return
        if self.worker is not None and self.worker.is_alive():
            self._say("busy", goto=str(body.get("label", "")))
            return
        self.stop_flag.clear()
        self.worker = threading.Thread(target=self._goto, args=(target, str(body.get("label", ""))), daemon=True)
        self.worker.start()

    def _on_search(self, msg: String) -> None:
        known = known_from = None
        try:
            body = json.loads(msg.data)
            label = str(body["label"]).strip()
            if body.get("target") is not None:
                known = _xyz(body["target"])
                known_from = _xyz(body.get("from"))
        except (ValueError, KeyError, TypeError, IndexError):
            label = ""
        if not label:
            self.get_logger().warning(f"bad search: {msg.data!r}")
            return
        if self.worker is not None and self.worker.is_alive():
            self._say("busy", search=label)
            return
        self.stop_flag.clear()
        self.worker = threading.Thread(target=self._search, args=(label, known, known_from), daemon=True)
        self.worker.start()

    def _on_hint(self, msg: String) -> None:
        try:
            self.hint = json.loads(msg.data)
        except ValueError:
            return
        self.hint_event.set()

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
        self.aim = (float(angle), float(tilt))
        self.pan_pub.publish(Float64(data=float(angle)))
        self.tilt_pub.publish(Float64(data=float(tilt)))

    def _settled(self) -> bool:
        if self.settled_msg is not None and time.monotonic() - self.settled_msg[0] < 0.5:
            return self.settled_msg[1]
        pan, tilt = self.joints.get("pan_joint"), self.joints.get("tilt_joint")
        if pan is None or tilt is None:
            return True  # nothing reports the servos: fall back to the hold time alone
        return abs(pan - self.aim[0]) < 0.03 and abs(tilt - self.aim[1]) < 0.03

    def _look(self, angle: float, tilt: float) -> None:
        self._pan(angle, tilt)
        time.sleep(0.1)  # let the new target reach the base node before asking whether it arrived
        deadline = time.monotonic() + 4.0
        while not self._settled() and time.monotonic() < deadline and not self.stop_flag.is_set():
            time.sleep(0.05)
        time.sleep(self.look_hold_s)  # the robot program keeps sending frames

    # ---- helpers ----
    def _robot(self) -> tuple[float, float, float] | None:
        try:
            t = self.tf.lookup_transform("map", "base_footprint", Time(), timeout=Duration(seconds=0.5))
        except Exception:
            return None
        tr = t.transform.translation
        return tr.x, tr.y, _yaw(t.transform.rotation)

    def _wait(self, future: object, timeout: float, during: object = None) -> bool:
        deadline = time.monotonic() + timeout
        next_call = 0.0
        while not future.done():  # type: ignore[attr-defined]
            if self.stop_flag.is_set() or time.monotonic() > deadline:
                return False
            if during is not None and time.monotonic() >= next_call:
                during()  # type: ignore[operator]
                next_call = time.monotonic() + 0.5
            time.sleep(0.05)
        return True

    def _drive_look(self, x: float, y: float) -> None:
        """While driving: the camera down and toward the goal, so low obstacles ahead get seen."""
        robot = self._robot()
        if robot is None:
            return
        bearing = math.atan2(y - robot[1], x - robot[0]) - robot[2]
        bearing = math.atan2(math.sin(bearing), math.cos(bearing))
        pan = max(-DRIVE_PAN_LIMIT, min(DRIVE_PAN_LIMIT, bearing))
        if abs(pan - self.aim[0]) > 0.1 or abs(self.aim[1] - self.drive_tilt) > 0.01:
            self._pan(round(pan, 1), self.drive_tilt)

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
        ok = self._wait(result, self.goal_timeout_s, during=lambda: self._drive_look(x, y))
        if not ok:
            self.goal_handle.cancel_goal_async()
            self.goal_handle = None
            return False
        self.goal_handle = None
        return result.result().status == GoalStatus.STATUS_SUCCEEDED

    def _look_around(self) -> None:
        self._say("looking")
        views = [(a, 0.0) for a in PAN_ANGLES] + [(a, self.drive_tilt) for a in LOW_PANS]
        for angle, tilt in views:
            if self.stop_flag.is_set():
                break
            self._look(angle, tilt)
        self._pan(0.0, self.drive_tilt)

    # ---- go to an object ----
    def _goto(self, target: tuple[float, float, float], label: str) -> None:
        """Stop in front of the object, nearer first; things on tables or against walls need a longer standoff."""
        if not self.nav.wait_for_server(timeout_sec=10):
            self._say("unreachable", goto=label, why="Nav2 is not running")
            return
        robot = self._robot()
        if robot is None:
            self._say("unreachable", goto=label, why="the robot does not know where it is")
            return
        self._say("going", goto=label, target=[round(v, 2) for v in target])
        for standoff in (0.6, 0.9, 1.2):
            if self.stop_flag.is_set():
                self._say("stopped", goto=label)
                return
            x, y, yaw = approach_pose(target[0], target[1], robot[0], robot[1], standoff)
            if self._go(x, y, yaw):
                here = self._robot() or (x, y, yaw)
                pan, tilt = aim_at(target, here)
                self._look(pan, tilt)
                self._say("arrived", goto=label, pan=round(pan, 2), tilt=round(tilt, 2))
                return
        self._say("unreachable", goto=label, why="no free place to stop near it")

    # ---- search ----
    def _search_look(self, label: str, views: list[tuple[float, float]] | None = None) -> dict | None:
        """Look through `views` (pan, tilt; default level round `PAN_ANGLES`), telling the robot program each settled
        view (it keeps the picture), then wait for the laptop's answer: view scores, or where the thing is. None when
        no answer came in time."""
        robot = self._robot()
        self.hint, self.hint_event = None, threading.Event()
        for i, (angle, tilt) in enumerate(views or [(a, 0.0) for a in PAN_ANGLES]):
            if self.stop_flag.is_set():
                return None
            self._look(angle, tilt)
            here = self._robot() or robot
            if here is None:
                continue
            bearing = math.atan2(math.sin(here[2] + angle), math.cos(here[2] + angle))
            self._say(
                "looking", search=label, view=i, x=round(here[0], 3), y=round(here[1], 3), bearing=round(bearing, 3)
            )
            time.sleep(0.3)  # the robot program takes the next frame after this message
        self._pan(0.0, self.drive_tilt)
        self._say("looked", search=label)
        deadline = time.monotonic() + self.hint_timeout_s
        while not self.hint_event.is_set() and time.monotonic() < deadline and not self.stop_flag.is_set():
            time.sleep(0.05)
        return self._placed(self.hint)

    def _placed(self, hint: dict | None) -> dict | None:
        """A find seen in a stop's own pictures comes as a bearing (`ray`): placed along it by the map, from the
        camera there (docs/61)."""
        found = (hint or {}).get("found")
        if not found or "ray" not in found:
            return hint
        try:
            x, y, bearing = (float(v) for v in found["ray"][:3])
        except (TypeError, ValueError):
            return {**(hint or {}), "found": None}
        ex, ey, ez = ray_estimate(self.grid, (x, y, bearing))
        self.get_logger().info(f"search: seen along bearing {bearing:.2f} from ({x:.2f}, {y:.2f})")
        placed = {
            "x": ex,
            "y": ey,
            "z": ez,
            "label": found.get("label"),
            "from": [x, y, CAMERA_HEIGHT_M],
            "along_ray": True,
        }
        return {**(hint or {}), "found": placed}

    def _close_in(
        self, label: str, target: tuple[float, float, float], seen_from: tuple[float, float, float] | None = None
    ) -> tuple[tuple[float, float, float], bool] | None:
        """Where the thing really is. The bearing of a find is good, its distance (monocular depth) is not: in the
        Gazebo home a red ball 2.3 m away behind a coffee table took the table's depth and was placed 0.7 m away,
        the same again when looked at from the same spot (2026-12-23). So it is looked at again from somewhere else,
        nearer first when it is far, then from the side, and the place is where the bearing lines cross
        (`triangulate`). Returns the place and whether a look here saw it; None when stopped."""
        rays: list[tuple[tuple[float, float, float], tuple[float, float, float]]] = []
        if seen_from is not None:
            rays.append((seen_from, target))
        bearings: list[tuple[tuple[float, float, float], tuple[float, float, float]]] = []  # from boxes in pictures
        seen = False
        for attempt in range(CLOSE_IN_TRIES):
            robot = self._robot()
            if robot is None or self.stop_flag.is_set():
                break
            far = math.hypot(target[0] - robot[0], target[1] - robot[1]) > CLOSE_IN_STANDOFF_M + 0.3
            if attempt == 0 and far:
                places = [approach_pose(target[0], target[1], robot[0], robot[1], CLOSE_IN_STANDOFF_M)]
            else:  # a new bearing on it
                places = side_viewpoints((target[0], target[1]), (robot[0], robot[1]), CLOSE_IN_STANDOFF_M)
            for x, y, yaw in places:
                if self._go(x, y, yaw):
                    break
                if self.stop_flag.is_set():
                    return None
            here = self._robot() or robot
            pan, tilt = aim_at(target, here)
            # at it, level along the same bearing (it may be farther than thought), and either side
            views = [(pan, tilt), (pan, 0.0), (max(-1.5, pan - 0.5), 0.0), (min(1.5, pan + 0.5), 0.0)]
            self._say("checking", search=label, target=[round(v, 2) for v in target])
            hint = self._search_look(label, views)
            if self.stop_flag.is_set():
                return None
            found = (hint or {}).get("found")
            if not found:
                continue  # not seen from here: another side
            seen = True
            new = (float(found["x"]), float(found["y"]), float(found.get("z", 0.0)))
            camera = found.get("from") or [here[0], here[1], CAMERA_HEIGHT_M]
            if found.get("along_ray"):  # only its bearing is known: the guess so far, moved onto the new bearing
                new = (*nearest_on_ray((float(camera[0]), float(camera[1])), new, target), new[2])
            ray = ((float(camera[0]), float(camera[1]), float(camera[2])), new)
            rays.append(ray)
            if found.get("along_ray"):
                bearings.append(ray)
            target = new
            crossed = triangulate([(f[0], f[1], e[0], e[1]) for f, e in rays])
            if crossed is None and len(bearings) >= 2:  # a box's own bearing is good to about 2 degrees
                crossed = triangulate([(f[0], f[1], e[0], e[1]) for f, e in bearings], min_angle=BEARING_MIN_ANGLE)
            if crossed is not None:
                z = height_at(rays[-1][0], rays[-1][1], crossed)
                target = (crossed[0], crossed[1], max(0.0, z))
                self.get_logger().info(f"search: {label} triangulated at {target} from {len(rays)} looks")
                break
        return target, seen

    def _search(
        self,
        label: str,
        known: tuple[float, float, float] | None = None,
        known_from: tuple[float, float, float] | None = None,
    ) -> None:
        """Drive to the most promising unvisited place, look round, ask the laptop; until it sees the thing, nothing
        is left to visit, or the time is up (docs/61)."""
        self.stops = 0
        if not self.nav.wait_for_server(timeout_sec=30):
            self._say("not_found", search=label, why="Nav2 is not running")
            return
        started = time.monotonic()
        deadline = started + 60 * self.search_max_minutes
        visited: list[tuple[float, float]] = []
        failed: list[tuple[float, float]] = []
        views: list[View] = []
        refused = in_a_row = 0
        rejected: list[tuple[float, float]] = []  # finds no nearer look confirmed
        at_stop = True  # look from where it stands first
        if known is not None:
            if self._found(label, known, label, remembered=True, seen_from=known_from):
                return  # the laptop remembered it and a nearer look agreed
            rejected.append((known[0], known[1]))
        while not self.stop_flag.is_set() and time.monotonic() < deadline:
            robot = self._robot()
            if robot is None or self.grid is None:
                time.sleep(0.5)
                continue
            if at_stop:
                visited.append((robot[0], robot[1]))
                hint = self._search_look(label)
                if self.stop_flag.is_set():
                    break
                found = (hint or {}).get("found")
                target_xyz = _xyz([found.get("x"), found.get("y"), found.get("z", 0.0)]) if found else None
                if target_xyz is not None and not any(
                    math.hypot(target_xyz[0] - x, target_xyz[1] - y) < REJECTED_RADIUS_M for x, y in rejected
                ):
                    name = str(found.get("label") or label)
                    if self._found(label, target_xyz, name, seen_from=_xyz(found.get("from"))):
                        return
                    rejected.append((target_xyz[0], target_xyz[1]))
                    here = self._robot()
                    if here is not None:
                        visited.append((here[0], here[1]))
                for row in (hint or {}).get("scores") or []:
                    try:
                        views.append(View(*(float(v) for v in row[:4])))
                    except (TypeError, ValueError):
                        continue
                at_stop = False
            self._say("searching", search=label)
            candidates = find_frontiers(self.grid, self.min_frontier_m) + unvisited(viewpoints(self.grid), visited)
            target = choose(candidates, *robot, gains=view_gains(candidates, views), failed=failed)
            if target is None:
                self._say("not_found", search=label, why="nowhere left to look")
                return
            self._say("searching", search=label, goal=[round(target.x, 2), round(target.y, 2)])
            reached = self._go(target.x, target.y)
            if reached:
                self.stops += 1
                at_stop = True
                in_a_row = 0
            elif reached is None:
                refused += 1
                if refused >= 10:
                    self._say("not_found", search=label, why="Nav2 keeps refusing goals")
                    return
                time.sleep(2.0)
            else:
                failed.append((target.x, target.y))
                visited.append((target.x, target.y))
                in_a_row += 1
                if in_a_row >= 2:  # maybe camera noise fenced the robot in: the LiDAR still sees the walls
                    self.forget_pub.publish(String(data=json.dumps({"x": robot[0], "y": robot[1], "radius": 1.0})))
                    self.get_logger().info(
                        "search: two goals failed in a row, camera obstacles near the robot forgotten"
                    )
                    in_a_row = 0
        if self.stop_flag.is_set():
            self._say("stopped", search=label)
            return
        self._say("not_found", search=label, why="I ran out of time")

    def _found(
        self,
        label: str,
        target: tuple[float, float, float],
        name: str,
        remembered: bool = False,
        seen_from: tuple[float, float, float] | None = None,
    ) -> bool:
        """Close in on a find and go to it. False when no nearer look saw it again: the search goes on. One look is not
        enough: the picture check took Gazebo's green bottle for "a green cone-shaped canopy", an umbrella, and three
        nearer looks did not (2026-12-23)."""
        self._say("found", search=label, target=[round(v, 2) for v in target], label=name)
        closed = self._close_in(label, target, seen_from)
        if closed is None:
            self._say("stopped", search=label)
            return True
        sure, seen = closed
        if not seen:
            why = "not where it was remembered" if remembered else "a nearer look did not see it"
            self._say("searching", search=label, why=why)
            return False
        self._goto(sure, name)
        return True

    def _save_map(self) -> bool:
        """slam_toolbox's pose graph to `map_file`, so the next start carries on in the same map (docs/61)."""
        if not self.map_file:
            return False
        from slam_toolbox.srv import SerializePoseGraph

        os.makedirs(os.path.dirname(self.map_file), exist_ok=True)
        client = self.create_client(SerializePoseGraph, "/slam_toolbox/serialize_map")
        if not client.wait_for_service(timeout_sec=5.0):
            return False
        future = client.call_async(SerializePoseGraph.Request(filename=self.map_file))
        if not self._wait(future, 20.0) or future.result() is None:
            return False
        return future.result().result == 0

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
        saved = False
        if start is not None:
            self._say("returning")
            # back at the start (the parking spot): the map is saved from there, so the next start matches it
            if self._go(start[0], start[1], start[2]):
                saved = self._save_map()
        self._say("done", minutes=round((time.monotonic() - started) / 60, 1), failed=len(failed), map_saved=saved)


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
