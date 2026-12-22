"""The real Basir robot (docs/61): the LD06 driver, the base node (ESP32 motors, GY-87 IMU, pan/tilt servos), then
the same stack as the simulator (launch/common.py) on the wall clock.

    ros2 launch basir_robot_bringup robot.launch.py
    ros2 launch basir_robot_bringup robot.launch.py lidar_yaw:=3.1416   # the LD06 mounted cable-forward

The serial ports are the names robot/setup's udev rule gives them (/dev/basir_lidar, /dev/basir_esp32). The base
node's wiring fixes and IMU mount come from ~/.config/basir-robot/base.yaml when it exists (the self-test writes it).
"""

import os
from pathlib import Path
import sys

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import stack

CONFIG = Path(os.environ.get("BASIR_ROBOT_HOME", Path.home() / ".config" / "basir-robot"))


def _stack(context: object) -> list:
    fresh = LaunchConfiguration("fresh_map").perform(context) == "true"
    return stack(sim=False, lidar_yaw=LaunchConfiguration("lidar_yaw"), nav_delay_s=10.0, fresh_map=fresh)


def generate_launch_description() -> LaunchDescription:
    base_params: list = [
        {
            "port": LaunchConfiguration("esp32_port"),
            "pantilt_config": str(CONFIG / "pantilt.json"),
        }
    ]
    if (CONFIG / "base.yaml").exists():
        base_params.append(str(CONFIG / "base.yaml"))
    return LaunchDescription(
        [
            DeclareLaunchArgument("lidar_port", default_value="/dev/basir_lidar"),
            DeclareLaunchArgument("esp32_port", default_value="/dev/basir_esp32"),
            DeclareLaunchArgument("lidar_yaw", default_value="0.0"),
            Node(
                package="ldlidar_stl_ros2",
                executable="ldlidar_stl_ros2_node",
                name="LD06",
                output="screen",
                parameters=[
                    {"product_name": "LDLiDAR_LD06"},
                    {"topic_name": "scan"},
                    {"frame_id": "laser_link"},
                    {"port_name": LaunchConfiguration("lidar_port")},
                    {"port_baudrate": 230400},
                    {"laser_scan_dir": True},
                    {"enable_angle_crop_func": False},
                    {"angle_crop_min": 135.0},
                    {"angle_crop_max": 225.0},
                ],
            ),
            Node(package="basir_robot_nav", executable="base", output="screen", parameters=base_params),
            DeclareLaunchArgument("fresh_map", default_value="false", description="ignore the saved map"),
            OpaqueFunction(function=_stack),
        ]
    )
