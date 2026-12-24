#!/usr/bin/env bash
# In the sim container: the robot program on the simulated camera and the map pose (docs/59, docs/60).
# Pair first (once): robot_program.sh --pair https://<laptop>:18001
set -eo pipefail  # not -u: ROS setup scripts read unset variables
source /ws/env.sh
cd /basir/robot
exec python3 -m basir_robot --camera ros:/camera/image --pose ros --sim-time --device robot-sim "$@"
