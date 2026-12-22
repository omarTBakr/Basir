"""The robot's first-power-on check, one part at a time, with what to fix when a part fails (docs/61).

Run it on the Pi with the robot program and the ROS bringup running and **the wheels off the ground** (the robot on
a box):

    ~/basir-venv/bin/python -m basir_robot.selftest            # all steps
    ~/basir-venv/bin/python -m basir_robot.selftest wheels     # one step: esp32 imu lidar camera servos wheels link

It asks you to do things (press the e-stop, turn the robot by hand, put a hand in front of the LiDAR) and to say
what you saw. What it learns about the wiring is written so the next start uses it:
- `~/.config/basir-robot/base.yaml`: the base node's `invert_left`, `invert_right`, `swap_sides`;
- `~/.config/basir-robot/robot.env`: `LIDAR_YAW` for the bringup.
The results go to `~/.config/basir-robot/selftest.json`.

The decisions (which wheel is wired how, which way the LiDAR faces, whether the IMU is upright) are plain functions
below, tested without hardware (tests/test_robot_selftest.py).
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
import json
import math
import os
from pathlib import Path
import time
from typing import Any
import urllib.request

G = 9.80665
STEPS = ("esp32", "imu", "lidar", "camera", "servos", "wheels", "link")


def config_dir() -> Path:
    return Path(os.environ.get("BASIR_ROBOT_HOME", Path.home() / ".config" / "basir-robot"))


@dataclass
class Result:
    step: str
    ok: bool
    detail: str
    fix: str = ""
    learnt: dict[str, Any] = field(default_factory=dict)


# ---- decisions (pure, tested) ----


def imu_upright(accel: tuple[float, float, float]) -> tuple[bool, str]:
    """The board lies flat with z up when gravity reads about +9.8 on z and little on x and y."""
    x, y, z = accel
    size = math.sqrt(x * x + y * y + z * z)
    if not 8.8 < size < 10.8:
        return False, f"gravity reads {size:.1f} m/s^2, not ~9.8: check the GY-87's I2C wires and its 3.3 V supply"
    if z < 0.9 * size:
        return False, (
            f"gravity is on ({x:+.1f}, {y:+.1f}, {z:+.1f}): mount the GY-87 flat, components up "
            "(the EKF uses its z axis as the robot's yaw rate)"
        )
    return True, f"gravity ({x:+.1f}, {y:+.1f}, {z:+.1f}) m/s^2"


def yaw_rate_sign(peak_wz: float) -> tuple[bool, str]:
    """Turning the robot left (counter-clockwise from above) by hand must read a positive yaw rate."""
    if abs(peak_wz) < 0.3:
        return False, f"no turn seen (peak {peak_wz:+.2f} rad/s): turn it further and faster, about a quarter turn"
    if peak_wz < 0:
        return False, "a left turn reads negative: the GY-87 is upside down (mount it components up)"
    return True, f"left turn reads {peak_wz:+.2f} rad/s"


def lidar_yaw(before: list[float], after: list[float], angle_min: float, increment: float) -> float | None:
    """Where the hand appeared (the beam that got shortest compared with before), in the LiDAR's own angles, turned
    into the `lidar_yaw` that makes that direction the robot's front. None when nothing got nearer."""
    best, best_i = 0.0, None
    for i, (b, a) in enumerate(zip(before, after, strict=False)):
        if not (math.isfinite(a) and 0.05 < a < 0.6):
            continue
        drop = (b if math.isfinite(b) and b > 0 else 12.0) - a
        if drop > best:
            best, best_i = drop, i
    if best_i is None or best < 0.15:
        return None
    angle = angle_min + increment * best_i
    yaw = -angle  # the hand is at the robot's front: rotating the LiDAR frame by -angle puts it at 0
    return math.atan2(math.sin(yaw), math.cos(yaw))


def wiring(first: tuple[str, str], second: tuple[str, str]) -> tuple[dict[str, bool] | None, str]:
    """The base node's wiring fixes from what was seen.

    `first`: (side, direction) seen when only the RIGHT side was driven forward; `second`: the same for the LEFT
    side. A side is 'left', 'right' or 'none'; a direction 'forward' or 'backward'. The node swaps sides before it
    inverts, and `invert_*` refer to the ESP32's output channels, so each channel's inversion is what was seen on it.
    """
    (s1, d1), (s2, d2) = first, second
    if "none" in (s1, s2):
        return None, (
            "a side did not turn: check that MDD10A's PWM/DIR wires to the ESP32, its motor wires, and the motor "
            "supply (e-stop released, fuse)"
        )
    if s1 == s2:
        return None, "both tests turned the same side: one MDD10A gets both signals; check the ESP32 pins"
    params = {"swap_sides": s1 == "left", "invert_right": d1 == "backward", "invert_left": d2 == "backward"}
    changes = [k for k, v in params.items() if v]
    return params, ("wired right" if not changes else "fixed in software: " + ", ".join(changes))


def write_base_yaml(path: Path, params: dict[str, Any]) -> None:
    """The base node's parameters in ROS's YAML layout (robot.launch.py passes the file when it exists)."""
    lines = ["basir_base:", "  ros__parameters:"]
    lines += [f"    {k}: {json.dumps(v)}" for k, v in sorted(params.items())]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


def write_env(path: Path, values: dict[str, str]) -> None:
    """KEY=value lines, keeping keys already there (systemd's EnvironmentFile)."""
    old: dict[str, str] = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if "=" in line and not line.startswith("#"):
                k, v = line.split("=", 1)
                old[k.strip()] = v.strip()
    old.update(values)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{k}={v}\n" for k, v in sorted(old.items())))


# ---- the interactive run (ROS) ----


class Robot:
    """The topics the steps watch and drive, on one rclpy node spun on a thread."""

    def __init__(self) -> None:
        import threading

        import rclpy
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.node import Node
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import Imu, JointState, LaserScan
        from std_msgs.msg import Bool

        if not rclpy.ok():
            rclpy.init()
        self.node = Node("basir_selftest")
        self.estop: list[tuple[float, bool]] = []
        self.imu: list[tuple[float, tuple[float, float, float], float]] = []
        self.scans: list[tuple[float, Any]] = []
        self.joints: dict[str, float] = {}
        self.node.create_subscription(Bool, "/base/estop", lambda m: self.estop.append((time.monotonic(), m.data)), 10)
        self.node.create_subscription(Imu, "/imu", self._on_imu, 50)
        self.node.create_subscription(LaserScan, "/scan", self._on_scan, qos_profile_sensor_data)
        self.node.create_subscription(JointState, "/joint_states", self._on_joints, 10)
        from geometry_msgs.msg import Twist
        from std_msgs.msg import Float64

        self.cmd = self.node.create_publisher(Twist, "/cmd_vel", 10)
        self.pan = self.node.create_publisher(Float64, "/pan_cmd", 10)
        self.tilt = self.node.create_publisher(Float64, "/tilt_cmd", 10)
        self.executor = SingleThreadedExecutor()
        self.executor.add_node(self.node)
        threading.Thread(target=self.executor.spin, daemon=True).start()

    def _on_imu(self, m: Any) -> None:
        a = m.linear_acceleration
        self.imu.append((time.monotonic(), (a.x, a.y, a.z), m.angular_velocity.z))
        del self.imu[:-2000]

    def _on_scan(self, m: Any) -> None:
        self.scans.append((time.monotonic(), m))
        del self.scans[:-50]

    def _on_joints(self, m: Any) -> None:
        self.joints.update(zip(m.name, m.position, strict=False))

    def since(self, items: list, seconds: float) -> list:
        cut = time.monotonic() - seconds
        return [i for i in items if i[0] >= cut]

    def drive(self, linear: float, angular: float, seconds: float) -> None:
        from geometry_msgs.msg import Twist

        t = Twist()
        t.linear.x, t.angular.z = linear, angular
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            self.cmd.publish(t)
            time.sleep(0.05)
        self.cmd.publish(Twist())

    def aim(self, pan: float, tilt: float) -> None:
        from std_msgs.msg import Float64

        self.pan.publish(Float64(data=pan))
        self.tilt.publish(Float64(data=tilt))

    def set_base(self, params: dict[str, bool]) -> bool:
        from rclpy.parameter import Parameter
        from rclpy.parameter_client import AsyncParameterClient

        client = AsyncParameterClient(self.node, "basir_base")
        if not client.wait_for_services(timeout_sec=3.0):
            return False
        future = client.set_parameters([Parameter(k, value=v) for k, v in params.items()])
        end = time.monotonic() + 3
        while not future.done() and time.monotonic() < end:
            time.sleep(0.05)
        return future.done()


Ask = Callable[[str], str]


def choose(ask: Ask, question: str, options: list[str]) -> str:
    keys = {o[0]: o for o in options}
    while True:
        answer = ask(f"{question} [{'/'.join(o[0] + ')' + o[1:] for o in options)}] ").strip().lower()[:1]
        if answer in keys:
            return keys[answer]


def wait_key(ask: Ask, what: str) -> None:
    ask(f"{what} Then press Enter. ")


def step_esp32(robot: Robot, ask: Ask) -> Result:
    time.sleep(1.0)
    if not robot.since(robot.estop, 1.0):
        return Result(
            "esp32",
            False,
            "no STATUS from the ESP32",
            "check the USB cable, /dev/basir_esp32 "
            "(robot/setup/find_devices.sh) and that the firmware is flashed (pio run -t upload)",
        )
    wait_key(ask, "Press the e-stop in.")
    time.sleep(0.5)
    pressed = any(v for _, v in robot.since(robot.estop, 0.4))
    wait_key(ask, "Release the e-stop.")
    time.sleep(0.5)
    released = not any(v for _, v in robot.since(robot.estop, 0.4))
    if not pressed:
        return Result(
            "esp32",
            False,
            "the ESP32 did not see the e-stop",
            "check the divider from the motor supply (after the e-stop) to ESTOP_SENSE (firmware/src/main.cpp)",
        )
    if not released:
        return Result("esp32", False, "the e-stop still reads pressed", "check the e-stop's contacts and the divider")
    return Result("esp32", True, "heartbeat and e-stop both work")


def step_imu(robot: Robot, ask: Ask) -> Result:
    time.sleep(1.0)
    recent = robot.since(robot.imu, 1.0)
    if len(recent) < 50:
        return Result(
            "imu",
            False,
            f"{len(recent)} IMU messages in 1 s",
            "the base node publishes /imu only after "
            "2 s still at start; check the GY-87 on I2C bus 1 (i2cdetect -y 1 shows 68)",
        )
    n = len(recent)
    mean = (*(sum(r[1][i] for r in recent) / n for i in range(3)),)
    ok, detail = imu_upright(mean)
    if not ok:
        return Result("imu", False, detail, detail)
    wait_key(
        ask,
        "Get ready to turn the whole robot LEFT (counter-clockwise seen from above) by about a quarter "
        "turn, within 3 s after you press Enter.",
    )
    time.sleep(3.0)
    peak = max((r[2] for r in robot.since(robot.imu, 3.0)), key=abs, default=0.0)
    ok, turn = yaw_rate_sign(peak)
    return Result("imu", ok, f"{detail}; {turn}", "" if ok else turn)


def step_lidar(robot: Robot, ask: Ask) -> Result:
    time.sleep(2.0)
    scans = robot.since(robot.scans, 2.0)
    rate = len(scans) / 2.0
    if rate < 6:
        return Result(
            "lidar",
            False,
            f"/scan at {rate:.1f} Hz",
            "check /dev/basir_lidar, the LD06's 5 V and that "
            "its motor spins; journalctl -u basir-ros shows the driver's errors",
        )
    before = list(scans[-1][1].ranges)
    wait_key(
        ask, "Hold your hand flat about 20 cm in front of the robot's FRONT, level with the LiDAR, and keep it there."
    )
    time.sleep(1.0)
    scan = robot.scans[-1][1]
    yaw = lidar_yaw(before, list(scan.ranges), scan.angle_min, scan.angle_increment)
    if yaw is None:
        return Result(
            "lidar",
            False,
            f"/scan at {rate:.1f} Hz, but no hand seen",
            "hold it closer (10-30 cm), level with the LiDAR's window",
        )
    current = float(os.environ.get("LIDAR_YAW", "0") or 0)
    total = math.atan2(math.sin(current + yaw), math.cos(current + yaw))
    learnt = {"LIDAR_YAW": f"{total:.3f}"}
    fix = "" if abs(yaw) < 0.2 else f"written LIDAR_YAW={total:.3f}; restart basir-ros to use it"
    return Result("lidar", True, f"/scan at {rate:.1f} Hz; front is {math.degrees(yaw):+.0f} deg off", fix, learnt)


def _helper_status() -> dict[str, Any] | None:
    try:
        with urllib.request.urlopen("http://127.0.0.1:8090/status", timeout=2) as r:
            return json.loads(r.read())
    except (OSError, ValueError):
        return None


def step_camera(robot: Robot, ask: Ask) -> Result:
    status = _helper_status()
    if status is None:
        return Result(
            "camera",
            False,
            "the robot program is not answering on 127.0.0.1:8090",
            "systemctl status basir-robot; journalctl -u basir-robot",
        )
    cam = status.get("camera", {})
    fps = cam.get("fps") or 0
    if fps < 5:
        return Result(
            "camera",
            False,
            f"camera at {fps} fps ({cam.get('error') or 'no error'})",
            "check the Lyra's USB cable and that it shows as /dev/video0 (v4l2-ctl --list-devices); "
            "turn its auto-framing off",
        )
    return Result("camera", True, f"camera {cam.get('size')} at {fps} fps")


def step_servos(robot: Robot, ask: Ask) -> Result:
    for pan, tilt, wait in ((0.0, 0.0, 1.5), (0.8, 0.0, 1.5), (-0.8, 0.0, 2.0), (0.0, 0.45, 1.5), (0.0, 0.0, 1.0)):
        robot.aim(pan, tilt)
        time.sleep(wait)
    seen = choose(
        ask,
        "The camera should have turned LEFT, then RIGHT, then looked DOWN, then centred. Did it?",
        ["yes", "mixed up", "no movement"],
    )
    if seen == "no movement":
        return Result(
            "servos",
            False,
            "the servos did not move",
            "check the XL4016 at 6.0 V into the PCA9685's V+ terminal, the common ground, and i2cdetect -y 1 shows 40",
        )
    if seen == "mixed up":
        return Result(
            "servos",
            False,
            "directions or channels are wrong",
            "run python -m basir_robot.pantilt_calibrate (f / g flip a direction; pan on channel 0, tilt on 1)",
        )
    return Result("servos", True, "pan and tilt follow")


def step_wheels(robot: Robot, ask: Ask) -> Result:
    wait_key(ask, "Put the robot on a box with ALL FOUR WHEELS OFF THE GROUND.")
    if not robot.set_base({"invert_left": False, "invert_right": False, "swap_sides": False}):
        return Result("wheels", False, "cannot reach the base node", "systemctl status basir-ros")
    track, speed = 0.30, 0.15
    seen = []
    for side, angular in (("RIGHT", speed * 2 / track), ("LEFT", -speed * 2 / track)):
        wait_key(ask, f"Watch the wheels: only the {side} side should turn, forward, for 1.5 s.")
        robot.drive(speed, angular, 1.5)
        where = choose(ask, "Which side turned?", ["left", "right", "none"])
        direction = "forward"
        if where != "none":
            direction = choose(ask, "Which way?", ["forward", "backward"])
            same = choose(ask, "Did its front and rear wheels turn the same way?", ["yes", "no"])
            if same == "no":
                return Result(
                    "wheels",
                    False,
                    f"the {where} side's two motors disagree",
                    "swap the two wires of "
                    "the motor that turned the wrong way at its MDD10A terminal (or flip 'reversed' for "
                    "it in firmware/src/main.cpp and flash again)",
                )
        seen.append((where, direction))
    params, detail = wiring(seen[0], seen[1])
    if params is None:
        return Result("wheels", False, detail, detail)
    robot.set_base(params)
    wait_key(ask, "Check: the robot should now drive all wheels FORWARD for 1.5 s.")
    robot.drive(speed, 0.0, 1.5)
    ok = choose(ask, "Did all four turn forward?", ["yes", "no"]) == "yes"
    return Result("wheels", ok, detail, "" if ok else "run this step again", params)


def step_link(robot: Robot, ask: Ask) -> Result:
    status = _helper_status()
    if status is None:
        return Result("link", False, "the robot program is not answering", "systemctl status basir-robot")
    link = status.get("link", {})
    if not link.get("connected"):
        why = link.get("closed_reason") or link.get("last_error") or "not connected"
        return Result(
            "link",
            False,
            f"not connected to the laptop: {why}",
            "is Basir running on the laptop? "
            "403 = approve the robot on the Console's Devices tab; a certificate error = pair again",
        )
    return Result(
        "link",
        True,
        f"connected; {link.get('sent')} frames sent, {link.get('results')} answered, "
        f"round trip {link.get('rtt_ms')} ms",
    )


RUNNERS: dict[str, Callable[[Robot, Ask], Result]] = {
    "esp32": step_esp32,
    "imu": step_imu,
    "lidar": step_lidar,
    "camera": step_camera,
    "servos": step_servos,
    "wheels": step_wheels,
    "link": step_link,
}


def save(results: list[Result], folder: Path) -> None:
    base: dict[str, Any] = {}
    env: dict[str, str] = {}
    for r in results:
        if r.step == "wheels" and r.learnt:
            base.update(r.learnt)
        if r.step == "lidar" and r.learnt:
            env.update(r.learnt)
    if base:
        write_base_yaml(folder / "base.yaml", base)
    if env:
        write_env(folder / "robot.env", env)
    earlier: dict[str, Any] = {}
    path = folder / "selftest.json"
    if path.exists():
        try:
            earlier = json.loads(path.read_text()).get("steps", {})
        except ValueError:
            earlier = {}
    earlier.update({r.step: asdict(r) | {"at": time.time()} for r in results})
    path.write_text(json.dumps({"steps": earlier}, indent=2) + "\n")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("steps", nargs="*", choices=STEPS, help="steps to run (default: all)")
    args = p.parse_args(argv)
    robot = Robot()
    results = []
    for name in args.steps or STEPS:
        print(f"\n== {name}")
        r = RUNNERS[name](robot, input)
        print(("PASS  " if r.ok else "FAIL  ") + r.detail)
        if r.fix:
            print("      " + r.fix)
        results.append(r)
    save(results, config_dir())
    failed = [r.step for r in results if not r.ok]
    print("\nAll passed." if not failed else f"\nFailed: {', '.join(failed)}. Fix and run those steps again.")
    print(f"Saved in {config_dir()}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
