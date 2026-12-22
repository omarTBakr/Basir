"""The Basir robot in Gazebo Harmonic (docs/60): the home world, the robot, the sensor bridge, then the stack the
real robot runs too (launch/common.py).

    ros2 launch basir_robot_bringup sim.launch.py            # headless
    ros2 launch basir_robot_bringup sim.launch.py gui:=true  # with the Gazebo window
"""

import os
import sys

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.conditions import IfCondition, UnlessCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import share, stack


def _stack(context: object) -> list:
    fresh = LaunchConfiguration("fresh_map").perform(context) == "true"
    return stack(sim=True, fresh_map=fresh)


def generate_launch_description() -> LaunchDescription:
    world = share("basir_robot_bringup", "worlds", "home.sdf")
    gui = LaunchConfiguration("gui")
    gz_sim = share("ros_gz_sim", "launch", "gz_sim.launch.py")
    return LaunchDescription(
        [
            DeclareLaunchArgument("gui", default_value="false"),
            DeclareLaunchArgument("x", default_value="1.0"),
            DeclareLaunchArgument("y", default_value="1.5"),
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(gz_sim),
                launch_arguments={"gz_args": f"-r -s --headless-rendering {world}", "on_exit_shutdown": "true"}.items(),
                condition=UnlessCondition(gui),
            ),
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(gz_sim),
                launch_arguments={"gz_args": f"-r {world}", "on_exit_shutdown": "true"}.items(),
                condition=IfCondition(gui),
            ),
            Node(
                package="ros_gz_sim",
                executable="create",
                arguments=[
                    *("-topic", "robot_description", "-name", "basir"),
                    *("-x", LaunchConfiguration("x"), "-y", LaunchConfiguration("y"), "-z", "0.02"),
                ],
            ),
            Node(
                package="ros_gz_bridge",
                executable="parameter_bridge",
                parameters=[
                    {"config_file": share("basir_robot_bringup", "params", "bridge.yaml"), "use_sim_time": True}
                ],
            ),
            DeclareLaunchArgument("fresh_map", default_value="false", description="ignore the saved map"),
            OpaqueFunction(function=_stack),
        ]
    )
