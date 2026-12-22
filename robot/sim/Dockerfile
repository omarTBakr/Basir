# The robot's ROS 2 stack in simulation (docs/60): ROS 2 Jazzy, Gazebo Harmonic, slam_toolbox, Nav2,
# robot_localization, rf2o laser odometry (no wheel encoders), and the robot program's Python needs.
# Built and run with `docker --context default compose -f robot/sim/compose.yml ...` from the repo root.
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

# rf2o_laser_odometry has no Jazzy release: build it from source, pinned.
WORKDIR /opt/rf2o_ws/src
RUN git clone -b ros2 https://github.com/MAPIRlab/rf2o_laser_odometry.git \
    && git -C rf2o_laser_odometry checkout b38c68e46387b98845ecbfeb6660292f967a00d3 \
    && cd /opt/rf2o_ws && . /opt/ros/jazzy/setup.sh \
    && colcon build --cmake-args -DCMAKE_BUILD_TYPE=Release \
    && rm -rf build log

# The robot program needs websockets >= 13 (its asyncio client); Ubuntu 24.04 packages 10.4. Same on the Pi.
RUN pip install --no-cache-dir --break-system-packages "websockets==15.0.1"

ENV ROS_DOMAIN_ID=42
WORKDIR /basir
