"""The Basir robot in Gazebo Harmonic (docs/60): the home world, the robot, the sensor bridge, LiDAR odometry
(rf2o) + IMU in an EKF, slam_toolbox, Nav2 and the scan node.

    ros2 launch basir_robot_bringup sim.launch.py            # headless
    ros2 launch basir_robot_bringup sim.launch.py gui:=true  # with the Gazebo window
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, TimerAction
from launch.conditions import IfCondition, UnlessCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import Command, LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description() -> LaunchDescription:
    bringup = get_package_share_directory("basir_robot_bringup")
    description = get_package_share_directory("basir_robot_description")
    params = os.path.join(bringup, "params")
    world = os.path.join(bringup, "worlds", "home.sdf")
    xacro_file = os.path.join(description, "urdf", "basir_robot.urdf.xacro")
    sim_time = {"use_sim_time": True}
    gui = LaunchConfiguration("gui")
    robot_description = ParameterValue(Command(["xacro ", xacro_file, " sim:=true"]), value_type=str)

    gz_sim = os.path.join(get_package_share_directory("ros_gz_sim"), "launch", "gz_sim.launch.py")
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
                package="robot_state_publisher",
                executable="robot_state_publisher",
                parameters=[{"robot_description": robot_description, **sim_time}],
            ),
            Node(
                package="ros_gz_sim",
                executable="create",
                arguments=[
                    "-topic",
                    "robot_description",
                    "-name",
                    "basir",
                    "-x",
                    LaunchConfiguration("x"),
                    "-y",
                    LaunchConfiguration("y"),
                    "-z",
                    "0.02",
                ],
            ),
            Node(
                package="ros_gz_bridge",
                executable="parameter_bridge",
                parameters=[{"config_file": os.path.join(params, "bridge.yaml"), **sim_time}],
            ),
            Node(
                package="rf2o_laser_odometry",
                executable="rf2o_laser_odometry_node",
                name="rf2o_laser_odometry",
                parameters=[
                    {
                        "laser_scan_topic": "/scan",
                        "odom_topic": "/odom_rf2o",
                        "publish_tf": False,
                        "base_frame_id": "base_footprint",
                        "odom_frame_id": "odom",
                        "init_pose_from_topic": "",
                        "freq": 10.0,
                        **sim_time,
                    }
                ],
            ),
            Node(
                package="robot_localization",
                executable="ekf_node",
                name="ekf_filter_node",
                parameters=[os.path.join(params, "ekf.yaml"), sim_time],
            ),
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(
                    os.path.join(get_package_share_directory("slam_toolbox"), "launch", "online_async_launch.py")
                ),
                launch_arguments={
                    "slam_params_file": os.path.join(params, "slam.yaml"),
                    "use_sim_time": "true",
                }.items(),
            ),
            TimerAction(  # Nav2 once the map and the transforms exist
                period=8.0,
                actions=[
                    IncludeLaunchDescription(
                        PythonLaunchDescriptionSource(
                            os.path.join(get_package_share_directory("nav2_bringup"), "launch", "navigation_launch.py")
                        ),
                        launch_arguments={
                            "params_file": os.path.join(params, "nav2.yaml"),
                            "use_sim_time": "true",
                            "autostart": "true",
                        }.items(),
                    ),
                    Node(package="basir_robot_nav", executable="scan", parameters=[sim_time]),
                ],
            ),
        ]
    )
