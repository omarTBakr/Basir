#!/usr/bin/env bash
# In the sim container: build the robot's ROS packages from the read-only mount, then launch the simulation.
set -eo pipefail  # not -u: ROS setup scripts read unset variables
source /opt/ros/jazzy/setup.bash
source /opt/basir/deps/install/setup.bash
rm -rf /ws/src && mkdir -p /ws/src && cp -R /basir/robot/ros/src/. /ws/src/
cd /ws && colcon build --event-handlers console_cohesion- > /ws/build.log 2>&1 || { cat /ws/build.log; exit 1; }
cat > /ws/env.sh <<'ENV'
source /opt/ros/jazzy/setup.bash
source /opt/basir/deps/install/setup.bash
source /ws/install/setup.bash
export PYTHONPATH=/basir/robot:${PYTHONPATH:-}
ENV
source /ws/env.sh
exec ros2 launch basir_robot_bringup sim.launch.py "$@"
