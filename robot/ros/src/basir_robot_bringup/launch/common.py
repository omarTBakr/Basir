"""What the simulated and the real robot share (docs/60, docs/61): robot_state_publisher, LiDAR odometry (rf2o) +
IMU in an EKF, slam_toolbox, then Nav2 and the scan node once the map and the transforms exist.

The map is kept across restarts (docs/61).
- When a scan ends back at its start, the scan node saves slam_toolbox's pose graph to
  `<config>/maps/home.posegraph`.
- The next start loads it and carries on mapping from its first node (`map_start_at_dock`). That node is where the
  first scan began, so **the robot must be parked there** when it starts: the robot's parking spot.
- Then positions Basir remembered in the robot's map (`robot-map`) stay valid after a reboot, for go-to.
- `fresh_map:=true` starts an empty map instead.
"""

import os
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch.actions import IncludeLaunchDescription, TimerAction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import Command
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

CONFIG = Path(os.environ.get("BASIR_ROBOT_HOME", Path.home() / ".config" / "basir-robot"))
SAVED_MAP = CONFIG / "maps" / "home"  # slam_toolbox adds .posegraph and .data


def slam_overrides(fresh: bool = False) -> dict:
    """Load the saved map, starting at its first node, unless asked for a fresh one or none is saved."""
    if fresh or not SAVED_MAP.with_suffix(".posegraph").exists():
        return {}
    return {"map_file_name": str(SAVED_MAP), "map_start_at_dock": True}


def share(package: str, *parts: str) -> str:
    return os.path.join(get_package_share_directory(package), *parts)


def robot_description(sim: bool, lidar_yaw: object = "0.0") -> ParameterValue:
    xacro_file = share("basir_robot_description", "urdf", "basir_robot.urdf.xacro")
    return ParameterValue(
        Command(["xacro ", xacro_file, f" sim:={'true' if sim else 'false'}", " lidar_yaw:=", lidar_yaw]),
        value_type=str,
    )


# Brings slam_toolbox to active and retries until it is: whichever transition its state still needs.
SLAM_UP = """
for _ in $(seq 1 90); do
  case "$(ros2 lifecycle get /slam_toolbox 2>/dev/null)" in
    active*) echo "slam_toolbox active"; exit 0 ;;
    unconfigured*) ros2 lifecycle set /slam_toolbox configure ;;
    inactive*) ros2 lifecycle set /slam_toolbox activate ;;
  esac
  sleep 1
done
echo "slam_toolbox did not become active in 90 s" >&2
exit 1
"""


def slam_node(params: str, clock: dict, fresh: bool) -> list:
    """slam_toolbox's async node (a lifecycle node), brought to active by a retrying loop, with the saved map's
    parameters added.

    Its own online_async_launch.py emits configure, then activate from an OnStateTransition handler. That handler
    can miss the transition when configure is quick: in Gazebo slam_toolbox stayed inactive, so there was no map
    and Nav2's bringup aborted (2026-12-22, one start in three). The loop asks the node its state instead."""
    from launch.actions import ExecuteProcess
    from launch_ros.actions import LifecycleNode

    node = LifecycleNode(
        package="slam_toolbox",
        executable="async_slam_toolbox_node",
        name="slam_toolbox",
        namespace="",
        output="screen",
        parameters=[
            os.path.join(params, "slam.yaml"),
            {"use_lifecycle_manager": False, **clock},
            slam_overrides(fresh),
        ],
    )
    up = ExecuteProcess(cmd=["bash", "-c", SLAM_UP], name="slam_up", output="screen")
    return [node, up]


def stack(sim: bool, lidar_yaw: object = "0.0", nav_delay_s: float = 8.0, fresh_map: bool = False) -> list:
    params = share("basir_robot_bringup", "params")
    clock = {"use_sim_time": sim}
    return [
        Node(
            package="robot_state_publisher",
            executable="robot_state_publisher",
            parameters=[{"robot_description": robot_description(sim, lidar_yaw), **clock}],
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
                    **clock,
                }
            ],
        ),
        Node(
            package="robot_localization",
            executable="ekf_node",
            name="ekf_filter_node",
            parameters=[os.path.join(params, "ekf.yaml"), clock],
        ),
        *slam_node(params, clock, fresh_map),
        TimerAction(
            period=nav_delay_s,
            actions=[
                IncludeLaunchDescription(
                    PythonLaunchDescriptionSource(share("nav2_bringup", "launch", "navigation_launch.py")),
                    launch_arguments={
                        "params_file": os.path.join(params, "nav2.yaml"),
                        "use_sim_time": "true" if sim else "false",
                        "autostart": "true",
                    }.items(),
                ),
                Node(
                    package="basir_robot_nav",
                    executable="scan",
                    parameters=[{**clock, "map_file": str(SAVED_MAP)}],
                ),
            ],
        ),
    ]
