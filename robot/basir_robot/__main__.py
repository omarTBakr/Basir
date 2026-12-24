"""Run the robot client: `python -m basir_robot` (docs/59).

First time, pair with the laptop (its address is on the Devices tab):

    python -m basir_robot --pair https://192.168.1.20:18001

Then run it (the systemd unit in robot/setup does this at boot):

    python -m basir_robot --camera /dev/video2 --pose none     # colour-only, the laptop tracks the camera
    python -m basir_robot --camera /dev/video2 --pose ros      # the robot's LiDAR map pose (ROS 2 running)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import math
from pathlib import Path
import platform
import signal
import sys
import time
from typing import Any

import numpy as np

from basir_robot import __version__
from basir_robot.camera import Camera, FileCamera, UvcCamera
from basir_robot.link import CONFIG_DIR, Link, pair
from basir_robot.local_web import RobotWeb
from basir_robot.pose import FixedPose, NoPose, PoseSource
from basir_robot.search import SearchRelay
from basir_robot.stream import Streamer
from basir_robot.wire import Intrinsics

logger = logging.getLogger("basir_robot")


def load_intrinsics(path: Path) -> Intrinsics | None:
    """The camera calibration written by `python -m basir_robot.calibrate` (None until it has run)."""
    if not path.is_file():
        return None
    data = json.loads(path.read_text())
    return Intrinsics(data["fx"], data["fy"], data["cx"], data["cy"], int(data["width"]), int(data["height"]))


def make_camera(spec: str, width: int, height: int, fps: int, ros: Any = None) -> Camera:
    path = Path(spec)
    if spec.startswith("ros:"):  # a ROS image topic: ros:/camera/image (the simulator's camera)
        if ros is None:
            raise SystemExit("a ros: camera needs ROS (--pose ros)")
        camera: Camera = ros.camera(spec[4:])
        return camera
    if spec.isdigit() or spec.startswith("/dev/"):
        return UvcCamera(int(spec) if spec.isdigit() else spec, width, height, fps)
    if path.exists():
        return FileCamera(path, fps=min(fps, 15))
    raise SystemExit(f"no camera at {spec}")


def make_pose(kind: str, world: str, sim_time: bool = False, camera_latency_s: float = 0.0) -> PoseSource:
    if kind == "none":
        return NoPose()
    if kind == "fixed":  # a bench test: camera 0.6 m up, looking along the map's x axis
        t = np.eye(4)
        t[2, 3] = 0.6
        return FixedPose(t, world)
    if kind == "ros":
        from basir_robot.ros_pose import RosLink  # needs rclpy (ROS 2 on the Pi, or the simulator's container)

        return RosLink(world=world, sim_time=sim_time, camera_latency_s=camera_latency_s)
    raise SystemExit(f"unknown pose source {kind}")


def parse(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="basir_robot", description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--pair", metavar="SERVER", help="pair with the laptop at https://ADDRESS:18001, then exit")
    p.add_argument("--device", default="robot-1", help="this robot's device id (default robot-1)")
    p.add_argument("--label", default=f"Robot ({platform.node()})", help="the name shown on the Devices tab")
    p.add_argument(
        "--camera",
        default="/dev/video0",
        help="V4L2 device, its index, a video file, an image folder, or ros:/topic (with --pose ros)",
    )
    p.add_argument("--size", default="1280x720", help="camera size (the Lyra: 1280x720, 1920x1080, 3840x2160)")
    p.add_argument("--camera-fps", type=int, default=30)
    p.add_argument("--fps", type=float, default=10.0, help="frames sent to the laptop per second")
    p.add_argument("--hfov", type=float, default=78.0, help="horizontal field of view until calibrated (degrees)")
    p.add_argument("--pose", choices=["none", "fixed", "ros"], default="none")
    p.add_argument("--world", default="robot-map", help="the world name of the robot's map poses")
    p.add_argument("--sim-time", action="store_true", help="use the simulator's clock for ROS (Gazebo only)")
    p.add_argument(
        "--camera-latency",
        type=float,
        default=None,
        help="seconds between the picture and the grab, for its pose (default 0.08 for a USB camera, 0 for ros:)",
    )
    p.add_argument("--web-port", type=int, default=8090, help="the robot screen helper on localhost")
    p.add_argument("--config", type=Path, default=CONFIG_DIR)
    p.add_argument("-v", "--verbose", action="store_true")
    return p.parse_args(argv)


async def run(args: argparse.Namespace) -> int:
    link = Link.load(args.config)
    if link is None:
        print("Not paired yet: run with --pair https://<laptop>:18001", file=sys.stderr)
        return 2
    width, height = (int(v) for v in args.size.lower().split("x"))
    latency = args.camera_latency
    if latency is None:
        latency = 0.0 if args.camera.startswith("ros:") else 0.08
    pose = make_pose(args.pose, args.world, args.sim_time, latency)
    ros: Any = pose if args.pose == "ros" else None
    camera = make_camera(args.camera, width, height, args.camera_fps, ros)
    streamer = Streamer(
        link, camera, pose, load_intrinsics(args.config / "camera.json"), fps=args.fps, hfov_deg=args.hfov
    )
    started = time.time()

    def status() -> dict[str, Any]:
        shot = camera.latest()
        return {
            "version": __version__,
            "device": link.device,
            "server": link.server,
            "uptime_s": round(time.time() - started),
            "camera": {
                "fps": getattr(camera, "fps", None),
                "size": [shot.width, shot.height] if shot else None,
                "age_s": round(time.monotonic() - shot.taken, 2) if shot else None,
                "error": getattr(camera, "error", ""),
                "calibrated": streamer.intrinsics is not None,
            },
            "pose": pose.status(),
            "link": streamer.telemetry.public(),
            "map": {"available": bool(ros is not None and ros.map_available())},
            "obstacles": {
                "sets": streamer.obstacle_sets,
                "points": getattr(ros, "obstacle_points", 0),
                "depth_scale_measured": streamer.depth_scale_ok,
            },
        }

    loop = asyncio.get_running_loop()
    relay: SearchRelay | None = None

    async def control(message: dict[str, Any]) -> bool | str:
        """The screen's control messages: a scan also starts or stops the robot's driving (docs/60); `pantilt`
        moves the camera from the Camera tab and stays on the robot (docs/61)."""
        if message.get("type") == "pantilt":
            if ros is None:
                return False
            pan, tilt = ros.pantilt_target
            if message.get("centre"):
                pan, tilt = 0.0, 0.0
            pan = float(message.get("pan", pan)) + float(message.get("pan_by", 0.0))
            tilt = float(message.get("tilt", tilt)) + float(message.get("tilt_by", 0.0))
            ros.aim(pan, tilt)
            return True
        if message.get("type") == "goto":  # "take me to it": the laptop says where, the robot drives (docs/61)
            q = message.get("q")
            if ros is None or not isinstance(q, str) or not q.strip():
                return False
            return await streamer.send_control({"type": "locate", "q": q.strip()})
        if message.get("type") == "search":  # look for it: remembered things are driven to, others searched for
            q = message.get("q")
            if relay is None or not isinstance(q, str) or not q.strip() or len(q) > 200:
                return False
            if ros is not None and not ros.search_ready():
                return "The robot's navigation is still starting. Try again in a few seconds."
            return await relay.start(q)
        if message.get("type") == "goto_stop":
            if ros is None:
                return False
            ros.stop_scan()
            return True
        if ros is not None and message.get("type") == "scan":
            if message.get("on"):
                if not ros.start_scan():
                    return "The robot's navigation is still starting. Try again in a few seconds."
            else:
                ros.stop_scan()
        return await streamer.send_control(message)

    if ros is not None:

        def scan_state(state: dict[str, Any]) -> None:
            """The robot finished (or gave up) driving the scan: end the recording, the laptop builds the room."""
            streamer.telemetry.replies.append({"at": time.time(), "type": "robot_scan", **state})
            if state.get("state") in ("done", "failed"):
                asyncio.run_coroutine_threadsafe(streamer.send_control({"type": "scan", "on": False}), loop)

        ros.on_scan_state = scan_state
        streamer.on_obstacles = ros.publish_obstacles  # docs/61: the laptop's low obstacles -> Nav2

        def hfov_deg() -> float:  # the calibrated fx when there is one
            k = streamer.intrinsics
            if k is None:
                return float(streamer.hfov_deg)
            return math.degrees(2 * math.atan(k.width / (2 * k.fx)))

        relay = SearchRelay(camera, ros, streamer.send_control, loop, hfov_deg)

        def located(reply: dict[str, Any]) -> None:
            why = relay.located(reply)
            if why is not None:
                state = {"type": "robot_scan", "state": "not_found", "search": reply.get("q"), "why": why}
                streamer.telemetry.replies.append({"at": time.time(), **state})

        streamer.handlers["located"] = located
        streamer.handlers["search_look"] = relay.answered
        measured = {"scan": False}

        def scan_state_and_scale(state: dict[str, Any]) -> None:
            scan_state(state)
            relay.on_state(state)
            if state.get("state") == "looking" and not measured["scan"]:
                measured["scan"] = True  # once per program run: the first stop's level, centred view
                asyncio.run_coroutine_threadsafe(measure_depth_scale(), loop)
            elif state.get("state") in ("done", "failed", "stopped"):
                measured["scan"] = streamer.depth_scale_ok

        ros.on_scan_state = scan_state_and_scale

        async def measure_depth_scale() -> None:
            """Send the LiDAR scan projected into the camera image once the camera is level and centred; the laptop
            measures its depth scale on the next frame (docs/61)."""
            for _ in range(30):
                now = ros.pantilt_now
                if now is None or (abs(now[0]) < 0.03 and abs(now[1]) < 0.03):
                    break
                await asyncio.sleep(0.2)
            await asyncio.sleep(0.6)  # settled
            shot = camera.latest()
            if shot is None:
                return
            points = ros.lidar_points(streamer.frame_intrinsics(shot.width, shot.height))
            if points is None or len(points) < 20:
                streamer.telemetry.last_error = "depth scale: too few LiDAR points in the camera's view"
                return
            await streamer.send_control(
                {
                    "type": "lidar_scale",
                    "image_size": [shot.width, shot.height],
                    "points": np.round(points[:: max(1, len(points) // 400)], 3).tolist(),
                }
            )

    web = RobotWeb(
        camera,
        status,
        allowed_origin=link.server,
        link=lambda: {"device": link.device, "token": link.token},
        control=control,
        loop=loop,
        map_png=ros.map_png if ros is not None else None,
    )
    web.serve(args.web_port)
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, streamer.stop)
    try:
        await streamer.run()
    finally:
        web.close()
        camera.close()
        close = getattr(pose, "close", None)
        if close is not None:
            close()
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO, format="%(asctime)s %(name)s %(message)s"
    )
    if args.pair:
        pair(args.pair, args.device, args.label, args.config)
        return 0
    return asyncio.run(run(args))


if __name__ == "__main__":
    sys.exit(main())
