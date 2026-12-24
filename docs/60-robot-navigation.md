# 60 · Robot navigation and the auto-scan (built in Gazebo)

The robot scans a room by itself: it drives to the edge of what it has mapped, stops, looks around with the pan
camera, and repeats until nothing is left to explore. Then it drives back and the laptop builds the room. This page
covers the navigation choice, what is built, and what the simulator measured. The robot program and its screen are
in [docs/59](59-robot-client-and-screen.md).

## Which navigation model

Learned end-to-end navigation models are not yet reliable enough to drive a home robot alone:

- [A 2026 real-robot evaluation](https://arxiv.org/abs/2603.25937) of GNM, ViNT, NoMaD and others found frequent
  collisions, confusion between similar-looking places, and failures in unseen scenes.
- In [CostNav](https://arxiv.org/pdf/2511.20216), GNM, NoMaD and NavDP met their service targets 0–1 % of the time.
- Newer foundation models (Nav-FoM, HoloNav-0, LocalNav) mostly report simulation benchmarks or bigger robots; their
  code and weights could not be confirmed.

What works on a small robot today is a **hybrid**: classical LiDAR navigation for motion and safety, with foundation
models deciding *what to go to* and *where to look*
([VLFM](https://arxiv.org/abs/2312.03275)-style semantic frontiers; [OpenFrontier](https://arxiv.org/pdf/2603.05377)
is a 2026 version). Basir already has the semantic half: its memory of where things are, the detector, SigLIP 2 and
Claude.

| Layer | What | Status |
| --- | --- | --- |
| Motion | Nav2: Smac 2D planner, Regulated Pure Pursuit, collision monitor; slam_toolbox map; EKF on LiDAR odometry (rf2o) + IMU | built, tested in Gazebo |
| Room scan | `scan` node: nearest-cheapest frontier, stop, 5 pan angles, back to start | built, tested in Gazebo |
| Go to a remembered object | Nav2 goal 0.6 m in front of it (`frontiers.approach_pose`), then guide-by-looks | pose helper built; node to do |
| Search for an unseen object | frontiers scored by SigLIP 2 views, Claude as tie-breaker | to do |

No learned local policy for now. If Nav2 struggles in tight spots on the real robot, NavDP or NoMaD can be tried
behind the same `/cmd_vel`.

## What is built

- `robot/ros/src/basir_robot_description`: the robot as xacro (three floors, four 130 mm wheels on skid steer, LD06 LiDAR
  scanning at 0.565 m on its riser, IMU, pan/tilt camera at 0.51 m, the screen), sizes from
  `robot/mechanical_design/dims.py`, with the Gazebo sensors and plugins.
- `robot/ros/src/basir_robot_bringup`: the simulated two-room home (`worlds/make_home.py`), the sensor bridge, the
  EKF, slam_toolbox, and Nav2 settings generated from Nav2's own defaults (`params/make_nav2.py`).
- `robot/ros/src/basir_robot_nav`: the `scan` node, the real robot's `base` node (ESP32 serial, MPU6050, PCA9685),
  and `ground_truth_check` (sim only).
- `robot/basir_robot`: `frontiers.py` (tested without ROS) and `RosLink`: the map pose, the ROS camera, `/map.png`
  for the Scan tab, and the scan's start/stop. Start on the screen starts both the drive and the recording; when the
  scan node says done, the robot program ends the recording and the laptop builds the room.
- `robot/sim`: the Docker image (ROS 2 Jazzy, Gazebo Harmonic, rf2o pinned) and compose file.

```bash
docker --context default build -t basir-robot-sim:jazzy robot/sim
docker --context default compose -f robot/sim/compose.yml up -d sim
docker --context default compose -f robot/sim/compose.yml exec sim bash /basir/robot/sim/robot_program.sh --pair https://<laptop>:18001
docker --context default compose -f robot/sim/compose.yml exec sim bash /basir/robot/sim/robot_program.sh
```

## Measured in Gazebo (2026-12-22)

| What | Result |
| --- | --- |
| Full scan of the 7 × 5 m flat | 1.3–2.2 min, 3–4 stops, 0–1 unreachable frontier |
| Map | both rooms, the doorway, all furniture the LiDAR can see; 95 % explored |
| Map pose vs ground truth | 9.9 cm RMSE, 20 cm worst, over 9.3 m |
| Frames to the laptop | 431–468 posed frames per scan |
| Room build after Done | **fails**: 82 % of points violate free space (gate ≤ 25 %), after ~5 min |

Found and fixed on the way:

- **Cylinder wheels spin in place in Gazebo**: sphere collisions for the wheels.
- **Nav2 read the speed from `/odom`**, which nothing publishes on a robot without encoders: `/odometry/filtered`.
- **MPPI crept at about 1 cm/s** in open floor whatever the costmap tuning. Regulated Pure Pursuit drives at the set
  speed and costs far less CPU, which also suits the Pi 5.
- **The robot program's clock**: in the simulator it must use simulation time (`--sim-time`).
- **Ubuntu 24.04's websockets is 10.4**; the robot program needs 13 or newer (pip, also on the Pi).
- **The phone calibration gate blocked a robot** whose first frames came before SLAM had a pose.
- **A room build waits until every device disconnects**, so a second robot or phone left connected stops it.

## Open

- Done in [docs/61](61-robot-hardware-bringup.md): the room build from robot frames (fused at the robot's own poses,
  8.6–18 % violations in Gazebo), obstacles below the LiDAR plane (the tilted camera's depth into a `camera_layer`),
  the LiDAR depth scale, go-to, the Pi setup scripts, `robot.launch.py` and the guided self-test.
  - The live TSDF during the scan is no longer needed: the posed build takes under 6 s.
  - No Collision Monitor source for the camera: if the laptop went quiet, the robot would stop dead.
- Done in docs/61 as well: the search (frontiers and viewpoints scored by how much the views look like the thing,
  and a find placed where two bearings cross).
- Everything on the real robot: the measurements in docs/61, then the same tests as in Gazebo.
