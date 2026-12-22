# 59 The robot: its Pi client and its 10-inch screen

## Why

Basir is moving from the phone onto a small robot:
- a Raspberry Pi 5 (16 GB);
- an LD06 LiDAR;
- a Hollyland Lyra USB camera on an MG995 pan/tilt;
- a GY-87 IMU;
- an ESP32 driving 2× Cytron MDD10A and 4× JGB37-545 motors (skid steer);
- a 10-inch HDMI touch screen with its own speakers.

The laptop keeps doing all the AI (detection, depth, memory, Claude). The robot only has to:
- see,
- know where it is,
- drive,
- show its screen.

The robot changes three things about scanning, compared with the phone:
1. **It knows where its camera is.** The LiDAR map (slam_toolbox) gives the robot's pose, and the mast and pan/tilt
   give the camera's place on the robot. The laptop no longer has to track the camera, which on the phone restarts
   every minute or two (docs/57).
2. **It can stop and look.** At each stop it pans the camera, so the scan keeps a few sharp frames instead of a blurry
   walk.
3. **It can build during the scan.** Gemma is gone from the GPU (docs/58), and VGGT's pose estimation is not needed
   when the poses are known.

There is **no load balancer**:
- the room build is 247 of 266 s inside VGGT on the one 8 GB GPU (docs/57);
- copies of the app would share that GPU, so they would gain no speed and could run out of GPU memory;
- the speed has to come from known poses and fewer, sharper frames.

Look again only if a second GPU or computer joins.

## What is built (2026-12-22, branch `robot_pi`)

### The robot program (`robot/basir_robot`, runs on the Pi)

It needs numpy, OpenCV and websockets only (`robot/requirements.txt`), so the Pi never installs the server's AI stack.
Run it with:

```
python -m basir_robot --pair https://<laptop>:18001     # once: approve the code on the Devices tab
python -m basir_robot --camera /dev/video0 --pose none  # colour-only, the laptop tracks the camera (today)
python -m basir_robot --camera /dev/video0 --pose ros   # the robot's LiDAR-map pose (needs ROS 2)
python -m basir_robot.calibrate --square 0.025          # once: the camera's intrinsics from a checkerboard
```

- **Camera (`camera.py`):**
  - The Lyra is read over V4L2 in MJPEG (1280×720, 1920×1080 or 3840×2160 at 30 fps) on a thread that keeps the
    newest frame.
  - Turn the Lyra's auto-framing off in its app: a camera that crops by itself changes its intrinsics under the map.
  - `FileCamera` plays a folder or a video instead (tests, the simulator).
- **Wire (`wire.py`):** the phone's `/ws/stream` format (`basir.api.protocol`), not a new one. It is a copy of the
  encoder, and a test checks it against the server's decoder.
  - A posed frame carries:
    - `pose` = T_map_cam in OpenCV axes;
    - `world` = `robot-map`;
    - `up` = `[0, 0, 1]` (ROS maps are z up);
    - `gravity` from the pose;
    - the intrinsics.
  - An unposed frame is colour-only, like a phone without AR.
- **Pose (`pose.py`, `ros_pose.py`):**
  - `none`;
  - `fixed`, for a bench test;
  - `ros`: the newest tf2 transform map → camera_link. A ROS camera link (x forward, z up) is turned into OpenCV axes
    (x right, y down, z forward). A transform older than 0.5 s counts as no pose.
- **Link (`link.py`):**
  - Pairing is the phone's flow: POST `/pair`, approve the 4-digit code on the Devices tab, then collect the token.
  - The laptop's certificate is self-signed, so the robot pins its SHA-256 at pairing (printed then) and refuses any
    other later. The robot must be paired again when the laptop's address changes and the certificate is remade.
  - The token and the pin are kept in `~/.config/basir-robot/link.json`, mode 600.
- **Stream (`stream.py`):**
  - sends the newest frame at 10 fps with the token as the first message;
  - reconnects with backoff (1, 2, 5, 10 and 20 s);
  - waits 20 s on 1013 (the laptop is building the room);
  - on 1008 (token refused), says to pair again;
  - forwards control messages (scan start/stop) from the screen.
- **Screen helper (`local_web.py`, 127.0.0.1:8090 only):**
  - `/feed.mjpg` and `/frame.jpg`: the raw camera;
  - `/status`: camera, pose, link numbers and the server's control replies;
  - `/link`: the device id and token, for the page's voice socket;
  - `/control`: forwarded to the laptop.
  - Only the laptop's own origin (the robot page) may read `/status` and `/link` or post `/control`. CORS and Chrome's
    private-network preflight are answered for that origin only, so another page open on the Pi can't take the token.

### The laptop

- **`/robot/` on the phone listener (`basir/api/robot/`):** the robot's screen, 1024×600, dark, touch-first, with
  three tabs on a left rail.
  - **Scan:** Start and Stop send `{"type": "scan", "on": …}` through the robot program (the phone's scan, docs/57).
    The tab shows the coverage and the room build's progress (`GET /build`). The map panel shows the robot's LiDAR
    map once the helper serves one (`/map.png`, with the ROS bringup).
  - **Find:** hold the round button to ask, or type. It uses the shared `/static/ask/voice.js` on
    `/ws/ask/robot-1`, with the robot's token from the helper. The answer and the picture where the thing was seen
    show on screen, and the answer plays on the screen's speakers.
  - **Camera (debugging):** the Pi's raw feed (only while the tab is open, to save the Pi the JPEG stream), the
    camera rate, size and calibration, the link's send rate, sent and answered counts, server latency, round trip and
    drops, the pose source and posed/unposed counts, and the last errors. `?tab=camera` opens it directly.
  - Status dots: Robot (the helper answers), Laptop (the stream is connected), Position (posed frames are arriving).
- **Frames with a pose and no depth (`basir/api/posed.py`):** they skip the colour-only tracker.
  - A `PosedDepthEstimator` per connection takes the newest frame at most `ESTIMATE_HZ` times a second. It asks the
    GPU worker for depth only, multiplies it by the device's saved depth scale (`DepthScales`, 1.0 until measured) and
    hands the frame to the usual fan-out: live map, keyframes, sightings.
  - The frames in between go on for their pose only (trail, guidance).
  - `lidar_scale` measures the depth scale from the LiDAR: the median ratio of LiDAR range to estimated depth along
    the image row where the scan plane crosses. At least 20 rays are needed, and the spread must stay under 25 %.
    Wiring it to the LiDAR data comes with the ROS bringup.

### Checked on this laptop (the Lyra on USB, no robot yet)

- **The live link:** paired as `robot-1` and approved through the Console.
  - Camera: 29.9 fps at 1280×720.
  - Sending: 9.9 fps.
  - Server latency: 24 ms.
  - Round trip: 24.7 ms.
  - Drops: 5 of 278.
- **After a server restart,** the robot program reconnected by itself.
- **The robot page,** screenshotted at 1024×600 in headless Chrome:
  - all three tabs render;
  - the Camera tab shows the live Lyra feed and the numbers above;
  - "where is the mouse?" typed on the robot's Ask socket was answered by Claude from the keyframe memory.
- **Checks:** ruff, mypy (with `robot/basir_robot`, also in CI), and pytest (1161 passed). New tests:
  - `tests/test_robot_client.py`: the wire format against the server's decoder, the axes and gravity, the private
    link file, the helper's origin rules, the MJPEG feed, and a stream against the phone listener with a good and a
    wrong token;
  - `tests/test_posed_frames.py`: depth-only frames that skip the tracker, the scaling, `lidar_scale`, and the page
    being served.

## Next

1. **The ROS 2 bringup (`robot/ros/`), developed in a Gazebo simulation on the laptop first:**
   - URDF from the bought parts;
   - drivers: the LD06 driver, `rf2o_laser_odometry` (there are no wheel encoders) and a `robot_localization` EKF
     with the IMU gyro;
   - mapping and driving: slam_toolbox, Nav2 and frontier exploration;
   - a `basir_scan` node that stops, pans the camera through 5 angles, and sends Done when no frontier is left.
2. **ESP32 firmware (`robot/firmware/`):**
   - framed speed commands;
   - a 300 ms watchdog that stops the motors;
   - the e-stop cuts motor power only.
3. **Room build from known poses:** fuse frames during the scan (TSDF), with VGGT only as an optional refine. The
   target is under 30 s after Done, compared with 266 s.
4. **Pi setup (`robot/setup/`):**
   - Ubuntu 24.04 and ROS 2 Jazzy;
   - systemd units for the robot program, the bringup and the kiosk;
   - Chromium `--kiosk https://<laptop>:18001/robot/` trusting the laptop's certificate by its key;
   - `usb_max_current_enable=1`.
5. **Detection boxes on the Camera tab** (the server adds them to the per-frame result when the robot asks), and the
   Devices tab showing the certificate fingerprint next to a pairing request.
