#!/usr/bin/env bash
# Set up the robot's Raspberry Pi 5 (docs/61): Ubuntu Server 24.04 (64-bit) -> ROS 2 Jazzy, the robot's ROS
# packages, the robot program's Python, the I2C bus and USB power, and the services that start it all at boot.
#
#   git clone <the Basir repo> ~/Basir && cd ~/Basir
#   bash robot/setup/install.sh              # on the Pi, as the robot's user (it asks for sudo)
#   bash robot/setup/install.sh --no-hardware  # in a container: skips config.txt, udev, groups, services, kiosk
#
# Safe to run again (after a git pull, for example): every step checks what is already there.
set -eo pipefail  # not -u: ROS setup scripts read unset variables

HARDWARE=1
[ "${1:-}" = "--no-hardware" ] && HARDWARE=0
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
ROBOT_USER=${SUDO_USER:-$(id -un)}
ROBOT_HOME=$(getent passwd "$ROBOT_USER" | cut -d: -f6)
VENV="$ROBOT_HOME/basir-venv"
SUDO=sudo
[ "$(id -u)" = 0 ] && SUDO=
say() { printf '\n== %s\n' "$*"; }

. /etc/os-release
if [ "$VERSION_ID" != "24.04" ]; then
  echo "Ubuntu 24.04 is needed for ROS 2 Jazzy (this is $PRETTY_NAME)" >&2
  exit 1
fi

say "ROS 2 Jazzy apt source"
if [ ! -f /etc/apt/sources.list.d/ros2.sources ] && [ ! -f /etc/apt/sources.list.d/ros2.list ]; then
  $SUDO apt-get update
  $SUDO apt-get install -y curl ca-certificates software-properties-common
  $SUDO add-apt-repository -y universe
  version=$(curl -fsSL https://api.github.com/repos/ros-infrastructure/ros-apt-source/releases/latest \
    | grep -F '"tag_name"' | cut -d'"' -f4)
  curl -fsSL -o /tmp/ros2-apt-source.deb \
    "https://github.com/ros-infrastructure/ros-apt-source/releases/download/${version}/ros2-apt-source_${version}.${VERSION_CODENAME}_all.deb"
  $SUDO apt-get install -y /tmp/ros2-apt-source.deb
fi

say "ROS 2 Jazzy and the robot's packages"
$SUDO apt-get update
$SUDO env DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
  ros-jazzy-ros-base ros-jazzy-slam-toolbox ros-jazzy-navigation2 ros-jazzy-nav2-bringup \
  ros-jazzy-robot-localization ros-jazzy-xacro ros-jazzy-robot-state-publisher ros-jazzy-sensor-msgs-py \
  ros-jazzy-tf2-ros python3-colcon-common-extensions python3-venv python3-pip python3-opencv python3-numpy \
  git build-essential cmake openssl i2c-tools v4l-utils usbutils

say "Drivers built from source (rf2o LiDAR odometry, the LD06 driver)"
$SUDO mkdir -p /opt/basir && $SUDO chown "$ROBOT_USER" /opt/basir
bash "$REPO/robot/ros/deps.sh" /opt/basir/deps

say "The robot's ROS packages -> /opt/basir/ws"
rm -rf /opt/basir/ws/src && mkdir -p /opt/basir/ws/src && cp -R "$REPO/robot/ros/src/." /opt/basir/ws/src/
(
  source /opt/ros/jazzy/setup.bash
  source /opt/basir/deps/install/setup.bash
  cd /opt/basir/ws && colcon build --event-handlers console_cohesion-
)
cat > /opt/basir/env.sh <<ENV
# sourced by the services and by hand: ROS, the drivers, the robot's packages and the robot program's code
source /opt/ros/jazzy/setup.bash
source /opt/basir/deps/install/setup.bash
source /opt/basir/ws/install/setup.bash
export PYTHONPATH=$REPO/robot:\${PYTHONPATH:-}
export ROS_DOMAIN_ID=42
ENV

say "The robot program's Python -> $VENV"
# --system-site-packages: rclpy and the ROS messages come from /opt/ros; websockets must be >= 13 (Ubuntu has 10.4)
[ -x "$VENV/bin/python" ] || python3 -m venv --system-site-packages "$VENV"
"$VENV/bin/pip" install -q --upgrade pip
"$VENV/bin/pip" install -q -r "$REPO/robot/requirements.txt" "websockets==15.0.1" pyserial smbus2
# the ROS nodes (base, scan) run on the system python3: they need the same two packages
$SUDO env PIP_BREAK_SYSTEM_PACKAGES=1 pip3 install -q pyserial smbus2 "websockets==15.0.1"

if [ "$HARDWARE" = 0 ]; then
  say "Done (no hardware steps)."
  exit 0
fi

say "Serial ports, I2C and the camera for $ROBOT_USER"
$SUDO usermod -aG dialout,i2c,video,render,input "$ROBOT_USER"

say "/boot/firmware/config.txt: I2C on, full USB current (the Pi 5 on a 5 V 5 A converter, not its own PSU)"
CONFIG=/boot/firmware/config.txt
for line in "dtparam=i2c_arm=on" "usb_max_current_enable=1"; do
  grep -qxF "$line" "$CONFIG" || echo "$line" | $SUDO tee -a "$CONFIG" >/dev/null
done

say "Services"
mkdir -p "$ROBOT_HOME/.config/basir-robot"
for unit in basir-ros basir-robot; do
  sed -e "s|@USER@|$ROBOT_USER|g" -e "s|@HOME@|$ROBOT_HOME|g" -e "s|@VENV@|$VENV|g" \
    "$REPO/robot/setup/systemd/$unit.service.in" | $SUDO tee "/etc/systemd/system/$unit.service" >/dev/null
done
$SUDO systemctl daemon-reload
$SUDO systemctl enable basir-ros.service basir-robot.service

say "The robot screen: Chromium in cage on the touch screen, logged in on tty1"
$SUDO env DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
  cage pipewire pipewire-pulse wireplumber fonts-noto-core fonts-noto-color-emoji
snap list chromium >/dev/null 2>&1 || $SUDO snap install chromium
$SUDO mkdir -p /etc/systemd/system/getty@tty1.service.d
printf '[Service]\nExecStart=\nExecStart=-/sbin/agetty --autologin %s --noclear %%I $TERM\n' "$ROBOT_USER" \
  | $SUDO tee /etc/systemd/system/getty@tty1.service.d/autologin.conf >/dev/null
PROFILE="$ROBOT_HOME/.bash_profile"
MARK="# basir robot screen"
if ! grep -qF "$MARK" "$PROFILE" 2>/dev/null; then
  printf '\n%s\n[ "$(tty)" = /dev/tty1 ] && exec bash %s/robot/setup/kiosk.sh\n' "$MARK" "$REPO" >> "$PROFILE"
fi
$SUDO loginctl enable-linger "$ROBOT_USER"

cat <<DONE

== Done. Next (docs/61, robot/setup/README.md):
  1. sudo reboot                       (groups, I2C and USB power take effect)
  2. bash $REPO/robot/setup/find_devices.sh   (names the ESP32 and LiDAR ports)
  3. $VENV/bin/python -m basir_robot --pair https://<laptop-ip>:18001   then approve it on the Console's Devices tab
  4. $VENV/bin/python -m basir_robot.pantilt_calibrate   (basir-ros stopped)
  5. sudo systemctl start basir-ros basir-robot && $VENV/bin/python -m basir_robot.selftest
DONE
