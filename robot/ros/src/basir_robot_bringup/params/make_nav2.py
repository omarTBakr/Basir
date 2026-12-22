"""Write nav2.yaml from Nav2 Jazzy's own nav2_params.yaml, changed for the Basir robot (docs/60).

    docker --context default run --rm basir-robot-sim:jazzy cat \
        /opt/ros/jazzy/share/nav2_bringup/params/nav2_params.yaml > /tmp/nav2_default.yaml
    python3 make_nav2.py /tmp/nav2_default.yaml > nav2.yaml

Changes: base_footprint as the robot frame (no wheel odometry: the EKF's odom), a 0.24 m radius (0.32 m body,
wheels 0.36 m apart outside), slow speeds for a home (0.35 m/s, 1.5 rad/s; the motors give ~0.48 m/s), the
Smac 2D planner, Regulated Pure Pursuit with in-place turns, and the obstacle layers fed by the LD06 /scan.

Camera obstacles (docs/61): a second obstacle layer, `camera_layer`, takes /camera_obstacles. These are the points
the laptop found 5-30 cm above the floor in the tilted camera's depth, below the LiDAR plane.
- It is a layer of its own because an obstacle layer clears with every clearing source over the whole 2D grid. The
  LiDAR's rays pass over a coffee table, so in a shared layer they would erase the table at once.
- The camera only marks:
  - in the rolling local costmap its marks leave with the window;
  - in the global costmap they stay for the run, as furniture does.
- No Collision Monitor source: a camera source that goes quiet (the laptop busy building) would stop the robot.
"""

import sys

import yaml

RADIUS = 0.24
VX_MAX, VX_MIN, WZ_MAX = 0.35, -0.2, 1.5


def patch(p: dict) -> dict:
    text = yaml.safe_dump(p).replace("base_link", "base_footprint")
    p = yaml.safe_load(text)
    # no wheel encoders: the robot's speed comes from the EKF (rf2o LiDAR odometry + IMU), not /odom
    for server in p.values():
        params = server.get("ros__parameters", {}) if isinstance(server, dict) else {}
        if "odom_topic" in params:
            params["odom_topic"] = "/odometry/filtered"
    ctrl = p["controller_server"]["ros__parameters"]
    ctrl["odom_topic"] = "/odometry/filtered"
    # Regulated Pure Pursuit, not MPPI: in the simulated home MPPI crept at ~1 cm/s through open floor whatever the
    # costmap tuning, and its 2000 x 56 rollouts at 20 Hz would also load the Pi 5's CPU. RPP follows the Smac path,
    # slows near obstacles and in turns, and turns in place towards the path first (skid steer).
    ctrl["FollowPath"] = {
        "plugin": "nav2_regulated_pure_pursuit_controller::RegulatedPurePursuitController",
        "desired_linear_vel": VX_MAX,
        "lookahead_dist": 0.5,
        "min_lookahead_dist": 0.3,
        "max_lookahead_dist": 0.9,
        "lookahead_time": 1.5,
        "rotate_to_heading_angular_vel": 1.2,
        "transform_tolerance": 0.2,
        "use_velocity_scaled_lookahead_dist": True,
        "min_approach_linear_velocity": 0.05,
        "approach_velocity_scaling_dist": 0.6,
        "use_collision_detection": True,
        "max_allowed_time_to_collision_up_to_carrot": 1.0,
        "use_regulated_linear_velocity_scaling": True,
        "use_cost_regulated_linear_velocity_scaling": True,
        "regulated_linear_scaling_min_radius": 0.6,
        "regulated_linear_scaling_min_speed": 0.08,
        "cost_scaling_dist": 0.4,
        "cost_scaling_gain": 1.0,
        "inflation_cost_scaling_factor": 10.0,
        "use_rotate_to_heading": True,
        "rotate_to_heading_min_angle": 0.6,
        "max_angular_accel": 2.5,
        "allow_reversing": False,
        "interpolate_curvature_after_goal": False,
        "use_fixed_curvature_lookahead": False,
        "stateful": True,
    }
    ctrl["progress_checker"].update({"required_movement_radius": 0.3, "movement_time_allowance": 15.0})
    ctrl["general_goal_checker"].update({"xy_goal_tolerance": 0.2, "yaw_goal_tolerance": 0.4})
    for name in ("local_costmap", "global_costmap"):
        c = p[name][name]["ros__parameters"]
        c["robot_radius"] = RADIUS
        # a steep fall-off: with the default 3.0 the whole of a 1 m doorway cost so much that MPPI crept through
        # it at 3 cm/s and the progress check gave up (sim, 2026-12-22)
        c["inflation_layer"].update({"inflation_radius": 0.55, "cost_scaling_factor": 10.0})
        c["camera_layer"] = {
            "plugin": "nav2_costmap_2d::ObstacleLayer",
            "enabled": True,
            "observation_sources": "camera",
            "camera": {
                "topic": "/camera_obstacles",
                "data_type": "PointCloud2",
                "marking": True,
                "clearing": False,
                "min_obstacle_height": 0.03,
                "max_obstacle_height": 0.31,
                # measured from the cloud's frame origin, which is the map's (the points come in map coordinates),
                # not from the robot: 4 m dropped the far half of the home. The laptop limits them to 1.5 m from the
                # camera already.
                "obstacle_max_range": 50.0,
                "obstacle_min_range": 0.0,
                "observation_persistence": 0.0,
                "expected_update_rate": 0.0,
                "inf_is_valid": False,
            },
        }
        plugins = c["plugins"]
        plugins.insert(plugins.index("inflation_layer"), "camera_layer")
    p["planner_server"]["ros__parameters"]["GridBased"] = {
        "plugin": "nav2_smac_planner::SmacPlanner2D",
        "tolerance": 0.25,
        "downsample_costmap": False,
        "allow_unknown": True,
        "max_iterations": 1000000,
        "max_planning_time": 2.0,
        "cost_travel_multiplier": 2.0,
        "use_final_approach_orientation": False,
    }
    vs = p["velocity_smoother"]["ros__parameters"]
    vs.update(
        {
            "max_velocity": [VX_MAX, 0.0, WZ_MAX],
            "min_velocity": [VX_MIN, 0.0, -WZ_MAX],
            "max_accel": [1.0, 0.0, 2.5],
            "max_decel": [-1.0, 0.0, -2.5],
        }
    )
    return p


if __name__ == "__main__":
    with open(sys.argv[1]) as f:
        params = yaml.safe_load(f)
    print("# Generated by make_nav2.py from Nav2 Jazzy's nav2_params.yaml: edit that script, not this file.")
    print(yaml.safe_dump(patch(params), sort_keys=False))
