# Setting up the robot's Raspberry Pi

The wiring, the first power-on order and what each check means are in
[docs/61](../../docs/61-robot-hardware-bringup.md). These are the commands, in order.

## 1. Flash the SD card (on the laptop)
1. Install Raspberry Pi Imager.
2. Choose **Raspberry Pi 5** → *Other general-purpose OS* → *Ubuntu* → **Ubuntu Server 24.04.x LTS (64-bit)**.
3. In the Imager's settings:
   - user `basir` and a password;
   - your Wi-Fi (5 GHz);
   - SSH on;
   - hostname `basir-robot`.
4. Write it to the 64 GB A2 microSD card. The slot is under the Pi.

## 2. Install (on the Pi, over SSH: `ssh basir@basir-robot.local`)
```bash
sudo apt-get update && sudo apt-get install -y git
git clone https://github.com/omarTBakr/Basir.git ~/Basir
bash ~/Basir/robot/setup/install.sh        # 20-40 min: ROS 2 Jazzy, drivers, services, the screen
sudo reboot
```

## 3. Name the USB serial ports
```bash
bash ~/Basir/robot/setup/find_devices.sh   # asks you to plug the ESP32, then the LiDAR, into their ports
```

## 4. Pair with the laptop
Basir must be running on the laptop.
```bash
~/basir-venv/bin/python -m basir_robot --pair https://<laptop-ip>:18001
```
- Check that the fingerprint it prints matches the Console's **Devices** tab, then press **Approve** there.
- The screen shows the robot page from then on.

## 5. Calibrate the pan/tilt
```bash
sudo systemctl stop basir-ros
~/basir-venv/bin/python -m basir_robot.pantilt_calibrate
```
Arrow keys: `a`/`d` and `w`/`s`.
1. Point the camera straight ahead and level, then press `c`.
2. Set the limits with `{` `}` (pan) and `[` `]` (tilt).
3. Press `q` to save.

## 6. Self-test, with the wheels off the ground
```bash
sudo systemctl start basir-ros basir-robot
~/basir-venv/bin/python -m basir_robot.selftest
```
- It checks the ESP32 and the e-stop, the IMU, the LiDAR, the camera, the servos, each wheel side, and the laptop
  link.
- Wiring mistakes in the wheels and the LiDAR's direction are fixed in software, in `~/.config/basir-robot/`.
- After it changes the LiDAR's direction, run `sudo systemctl restart basir-ros`.

## Day to day
| | |
| --- | --- |
| Logs | `journalctl -u basir-ros -f`, `journalctl -u basir-robot -f` |
| A shell with ROS | `source /opt/basir/env.sh` |
| After a `git pull` | `bash ~/Basir/robot/setup/install.sh && sudo systemctl restart basir-ros basir-robot` |
| Camera other than /dev/video0 | `CAMERA=/dev/video2` in `~/.config/basir-robot/robot.env` |
