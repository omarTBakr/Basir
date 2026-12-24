#!/usr/bin/env bash
# Give the ESP32 and the LD06 LiDAR fixed names (/dev/basir_esp32, /dev/basir_lidar) by the USB port each is
# plugged into (docs/61). Both may use the same USB-serial chip (CP210x), so the chip alone cannot tell them apart.
# Plug each into the port it will live in, when asked; afterwards keep them in those ports.
set -eo pipefail

ports() { ls /dev/ttyUSB* /dev/ttyACM* 2>/dev/null || true; }
id_path() { udevadm info -q property -n "$1" | sed -n 's/^ID_PATH=//p'; }
learn() {  # name
  read -r -p "Unplug the ESP32 and the LiDAR's USB adapter, then press Enter. "
  local before after new
  before=$(ports)
  read -r -p "Plug in ONLY the $1 (into the port it will stay in), wait 3 s, press Enter. "
  after=$(ports)
  new=$(comm -13 <(echo "$before" | sort) <(echo "$after" | sort) | head -1)
  if [ -z "$new" ]; then
    echo "no new serial port appeared: check the cable (a charge-only USB cable has no data wires)" >&2
    exit 1
  fi
  echo "  $1 is $new at $(id_path "$new")" >&2
  id_path "$new"
}

esp32=$(learn "ESP32")
lidar=$(learn "LiDAR adapter")
if [ "$esp32" = "$lidar" ]; then
  echo "both were found on the same port: plug them into different USB ports" >&2
  exit 1
fi
rules=/etc/udev/rules.d/99-basir.rules
printf '%s\n' \
  "# Basir robot (robot/setup/find_devices.sh): serial ports by physical USB port" \
  "SUBSYSTEM==\"tty\", ENV{ID_PATH}==\"$esp32\", SYMLINK+=\"basir_esp32\", MODE=\"0660\", GROUP=\"dialout\"" \
  "SUBSYSTEM==\"tty\", ENV{ID_PATH}==\"$lidar\", SYMLINK+=\"basir_lidar\", MODE=\"0660\", GROUP=\"dialout\"" \
  | sudo tee "$rules" >/dev/null
sudo udevadm control --reload && sudo udevadm trigger --subsystem-match=tty
sleep 1
ls -l /dev/basir_esp32 /dev/basir_lidar
echo "Written to $rules. Plug both in and keep them in these ports."
