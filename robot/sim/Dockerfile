# The robot's ROS 2 stack in simulation (docs/60): ROS 2 Jazzy, Gazebo Harmonic, slam_toolbox, Nav2,
# robot_localization, rf2o laser odometry (no wheel encoders), and the robot program's Python needs.
# Built and run with `docker --context default compose -f robot/sim/compose.yml ...` from the repo root (the build
# context is robot/, so the image can copy robot/ros/deps.sh).
FROM osrf/ros:jazzy-desktop

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
      ros-jazzy-ros-gz \
      ros-jazzy-slam-toolbox \
      ros-jazzy-navigation2 \
      ros-jazzy-nav2-bringup \
      ros-jazzy-robot-localization \
      ros-jazzy-xacro \
      ros-jazzy-joint-state-publisher \
      python3-opencv python3-numpy python3-pip git \
    && rm -rf /var/lib/apt/lists/*

# rf2o_laser_odometry and the LD06 driver have no Jazzy release: built from source, pinned (robot/ros/deps.sh, the
# same script the Pi's installer runs). The LD06 driver is unused in simulation; building it here proves it builds.
COPY ros/deps.sh /tmp/deps.sh
RUN bash /tmp/deps.sh /opt/basir/deps

# The robot program needs websockets >= 13 (its asyncio client); Ubuntu 24.04 packages 10.4. Same on the Pi.
RUN pip install --no-cache-dir --break-system-packages "websockets==15.0.1"

ENV ROS_DOMAIN_ID=42
WORKDIR /basir
