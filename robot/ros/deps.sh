#!/usr/bin/env bash
# ROS packages the robot needs that Jazzy does not ship (docs/61), pinned, built into one workspace.
# Used by the simulator image (robot/sim/Dockerfile) and the Pi installer (robot/setup/install.sh), so both run the
# same code:  bash robot/ros/deps.sh /opt/basir/deps
#   rf2o_laser_odometry  LiDAR odometry (the robot has no wheel encoders)
#   ldlidar_stl_ros2     the LD06 LiDAR's driver
set -eo pipefail  # not -u: ROS setup scripts read unset variables
WS=${1:?usage: deps.sh <workspace>}
mkdir -p "$WS/src"
fetch() {  # name url branch commit
  if [ ! -d "$WS/src/$1/.git" ]; then git clone -b "$3" "$2" "$WS/src/$1"; fi
  git -C "$WS/src/$1" fetch -q origin "$3"
  git -C "$WS/src/$1" checkout -q "$4"
}
fetch rf2o_laser_odometry https://github.com/MAPIRlab/rf2o_laser_odometry.git ros2 \
  b38c68e46387b98845ecbfeb6660292f967a00d3
fetch ldlidar_stl_ros2 https://github.com/ldrobotSensorTeam/ldlidar_stl_ros2.git master \
  bf668a89baf722a787dadc442860dcbf33a82f5a
# the pinned LD06 driver leaves pthread.h commented out; GCC 13 (Ubuntu 24.04) needs it included
sed -i 's|^//#include <pthread.h>|#include <pthread.h>|' "$WS/src/ldlidar_stl_ros2/ldlidar_driver/include/logger/log_module.h"
source /opt/ros/jazzy/setup.bash
cd "$WS" && colcon build --cmake-args -DCMAKE_BUILD_TYPE=Release
rm -rf "$WS/build" "$WS/log"
