# 61. Robot hardware bring-up

The software for the robot is meant to be finished before the parts arrive. What is left on the day is wiring, one
install script and a guided self-test.

The commands are in [robot/setup/README.md](../robot/setup/README.md). This page covers:
- the wiring;
- the order to power things on the first time;
- what the software does with the two servos;
- what to measure on the built robot.

The navigation design is in [docs/60](60-robot-navigation.md) and the robot program in
[docs/59](59-robot-client-and-screen.md).

## Wiring

### USB into the Pi 5 (four ports, four devices)
| Port | Device | Why there |
| --- | --- | --- |
| USB 3 (blue) | Hollyland Lyra camera | the most data: MJPEG at 1280×720, 30 fps |
| USB 3 (blue) | touch screen's touch USB | |
| USB 2 | ESP32 (motor board) | keep it here: `find_devices.sh` names it by port |
| USB 2 | LD06 LiDAR's USB adapter | keep it here: same chip as the ESP32's (CP210x) |

The screen's video goes to **micro-HDMI 0**, the port nearer the USB-C power socket. Its speakers play over HDMI.

### I2C on the Pi's 40-pin header (bus 1)
| Pi pin | Signal | PCA9685 (0x40) | GY-87 (MPU6050 0x68) |
| --- | --- | --- | --- |
| 1 | 3.3 V | VCC (logic only) | VCC |
| 3 | SDA (GPIO 2) | SDA | SDA |
| 5 | SCL (GPIO 3) | SCL | SCL |
| 6 | GND | GND | GND |

- The **servo power never comes from the Pi.** Two MG995s can pull more than 2 A when they stall.
- **XL4016 set to 6.0 V → the PCA9685's green V+ terminal.** Set the voltage with a multimeter *before* connecting the
  servos.
- Check the bus with `i2cdetect -y 1`. It should show 40, 68 and 70 (the PCA9685's all-call address). The GY-87's
  other chips may show too: 1e and 77.

### Servos on the PCA9685
| Channel | Servo | Moves |
| --- | --- | --- |
| 0 | MG995 at the bottom of the bracket | **pan**: left/right |
| 1 | MG995 at the top | **tilt**: up/down |

Signal (orange) goes to the inner row; the brown wire is ground.

### ESP32 → the two MDD10A (from `robot/firmware/src/main.cpp`)
| Motor | MDD10A | PWM pin | DIR pin |
| --- | --- | --- | --- |
| left front | #1 channel 1 | GPIO 25 | GPIO 26 |
| left rear | #1 channel 2 | GPIO 27 | GPIO 14 |
| right front | #2 channel 1 | GPIO 32 | GPIO 33 |
| right rear | #2 channel 2 | GPIO 18 | GPIO 19 |

- Each MDD10A's GND ties to the ESP32's GND.
- **E-stop sense:** take the motor supply *after* the e-stop through a 100 kΩ / 27 kΩ divider (12.6 V → 2.7 V) to
  **GPIO 34**.
- The firmware marks the right motors as reversed, because they are mounted mirrored.
- The self-test finds any other mix-up, and the base node fixes it in software (`invert_left`, `invert_right`,
  `swap_sides`).
- One exception needs a hardware fix: if the two motors on *one* side disagree, swap that motor's two wires at the
  MDD10A, or flip its `reversed` flag in the firmware.

### Power
```
3S2P pack (12.6 V) ── 10 A fuse ──┬── e-stop ── both MDD10A (motors) ── divider ── ESP32 GPIO 34
                                  ├── Mini560 5 V 5 A ── Pi 5 USB-C (the screen from the Pi or a second Mini560)
                                  └── XL4016 at 6.0 V ── PCA9685 V+ (servos)
ESP32: powered by its USB cable from the Pi (that cable is also its serial link)
All grounds common.
```
- The e-stop cuts **the motors only**. The Pi and the ESP32 stay on, so the robot keeps its map and the screen
  keeps working.
- The ESP32 also stops the motors on its own if the Pi stops sending for 300 ms. A crashed program or a pulled cable
  stops the robot either way.
- The installer sets `usb_max_current_enable=1`. The Pi 5 can't tell that the Mini560 is a 5 A supply, so without
  this it limits its USB ports to 600 mA, too little for the camera and the LiDAR.

## First power-on, in this order
1. **Before anything is connected:**
   - set the XL4016 to 6.0 V and the Mini560s to 5.1 V with a multimeter;
   - check that the pack's fuse is in.
2. **Flash the ESP32** from the laptop (`cd robot/firmware && pio run -t upload`), over USB with no motor power.
3. Install the Pi (robot/setup), pair it, and calibrate the pan/tilt.
4. Put the robot **on a box with the wheels off the ground**. Release the e-stop and run the self-test.
5. On the floor, start a scan from the screen. Keep a hand near the e-stop on the first runs.

## The self-test (`python -m basir_robot.selftest`)
| Step | Checks | It asks you to | It learns |
| --- | --- | --- | --- |
| esp32 | STATUS frames arrive | press, then release, the e-stop | |
| imu | about 9.8 m/s² on +z; a left turn reads a positive yaw rate | turn the robot left by hand | |
| lidar | /scan at about 10 Hz | hold a hand 20 cm in front | `LIDAR_YAW` (which way the LD06 faces) |
| camera | the robot program gets frames at 5 fps or more | | |
| servos | they move | say whether it went left, right, down | |
| wheels | each side alone, then all forward | say which side turned, which way | `invert_left`, `invert_right`, `swap_sides` |
| link | connected to the laptop, frames answered | | |

What it learns goes to `~/.config/basir-robot/`:
- `base.yaml`, which `robot.launch.py` passes to the base node;
- `robot.env`, which the services read.

The decisions are plain functions with tests (`tests/test_robot_selftest.py`). One test simulates miswired motors and
checks that the learnt fix drives them forward.

## The two servos: what the software does with them
- **Smooth moves** (`basir_robot/pantilt.py`):
  - each servo ramps at 1.5 rad/s instead of jumping, so the mast doesn't shake and the frames aren't blurred;
  - the servos give no feedback, so the software keeps an estimate of where they are. That estimate goes into
    `/joint_states`, so the camera's position in each frame is right while it moves;
  - `/pantilt/settled` turns true 0.25 s after both servos arrive. The scan waits for it before each view.
  - On shutdown the pulses stop, so the servos go quiet.
- **Calibration** (`python -m basir_robot.pantilt_calibrate`): the centre pulse, the direction and safe limits per
  servo, saved in `~/.config/basir-robot/pantilt.json`.
- **While driving, the camera looks down** (about 25°) and toward the goal. At each stop it looks level through 5 pan
  angles, then low through 3, which catches things on the floor and on low tables.
- **Low obstacles:** the LD06 sees one plane at 32 cm. A coffee table, a shoe or a bag lower than that was invisible
  to it: the 25 cm table in the Gazebo home never reached the map. Now:
  1. the laptop already estimates depth for the robot's frames (Depth Anything V2 × the robot's depth scale);
  2. `basir.api.posed.low_obstacles` fits the floor in each frame (RANSAC), rescales that frame's depth so the floor
     sits at the camera's known height, and keeps the points 8–30 cm above that floor, within 1.5 m. A 5 cm floor
     cell needs three samples. This runs at most twice a second. (It was 5 cm: over a 7-minute search the false
     cells had a median height of 8 cm; from 8 cm half of them go and 81 % of the table's cells stay);
  3. the result goes back on the robot's socket as `{"type": "obstacles", "points": [...]}`;
  4. the robot program publishes it as a PointCloud2 on `/camera_obstacles`, with every cell it marked in the last
     10 minutes (a costmap reset or resize would otherwise lose a table the camera no longer sees). A cell counts
     only once seen from two views (the robot 0.25 m elsewhere or the camera turned 0.3 rad): depth noise mostly
     comes from one view. Nothing is kept within 0.3 m of where the robot stands, and when two goals in a row fail
     the cells within 1 m are forgotten (a fence of noise);
  5. Nav2 takes it into a separate `camera_layer` in both costmaps.
  - The layer is separate because the LiDAR clears the cells its rays cross. Its rays pass *over* the table and would
    erase it.
  - There is no Collision Monitor source for the camera: if the laptop went quiet (building a room), the robot would
    stop dead.
- **The depth scale comes from the LiDAR:**
  - at the scan's first look (level, centred, standing still), the robot projects its LiDAR points into the camera
    image (`basir_robot.pose.project_scan`) and sends them as `{"type": "lidar_scale", ...}`;
  - the laptop compares them with the next frame's depth (`lidar_scale_points`, the median ratio) and saves the scale
    like a phone's calibration.
  - The first version measured heights from z = 0 of the map. On a Gazebo scan the depth's floor, a few percent off in
    scale and slightly bent, rose into the band everywhere: 146,519 obstacle points on empty floor over 255 tilted
    frames. Measured from each frame's own fitted floor, within 1.5 m: 2,828, and 98.5 % of all points within 25 cm of
    a real wall or piece of furniture. The coffee table was seen in 228 of the 255 frames. The floor fit's scale
    (1.013) agreed with the LiDAR's.
  - Those false points had filled the costmap: the scan before the fix failed 8 goals and could not drive home. The
    next one took 1.6 min, explored 95 % and saved its map.
  - With the robot beside the coffee table, all 45 of its cells were lethal in both costmaps. After a fresh scan
    with the 10-minute memory (2.1 min, 3 stops), all 45 were still lethal in the global costmap when it ended.

## The room build from the robot's frames
- **The robot's frames are fused at its own poses** (`basir.rebuild.walk.rebuild_posed`), with no VGGT, and only the
  level look-around views. The tilted driving views are mostly floor, and a monocular floor bends slightly: with them
  the free-space check gave 38 %, with only the level ones 10 %.
  - On the simulated home's plain walls, VGGT's chunks joined at scales from 0.45 to 1.34. Its camera path was 2.3 m
    (RMS) away from the robot's, so 82 % of the points violated free space, and the build took 243 s.
  - With the robot's poses, the same recording builds in **16 s** (fuse 0.6 s, mesh 12 s).
  - **End to end in Gazebo** (2026-12-22), two scans: 1.6 and 2.1 min; rooms built from 37 and 70 level frames in
    under 6 s with **8.6 %** and **18.2 %** violations (target ≤ 25 %); ready about 1.5 min after Done (most of it the
    depth model and the object catalogue). It found
    the green bottle (as "trash can") 0.2 m from where it stands and the coffee table (as "desk") 0.14 m off.
- **Each frame's pose is looked up for the moment the picture was taken.** It used to be the newest one.
  - With the newest pose, frames taken while turning landed up to ~15° off. The check showed 35 % violations with
    all frames, against **6.7 %** with only the frames taken standing still (target ≤ 25 %).
  - Gazebo images carry their own timestamp. A USB camera's frame time is its grab time minus 80 ms
    (`--camera-latency`).
- The room keeps the robot's map, only turned +Y up: room (x, y, z) = map (x, z, −y), `POSED_TO_ROOM`. Objects found
  in the room are therefore in the robot's own coordinates for go-to.
- **The robot's scan becomes the home room**, like a phone's scan: it replaces the home scan stored before (in the
  Gazebo test it replaced the phone's, which was then built again from its recording). Disconnect the simulator's
  robot from a laptop that keeps a real home.

## Go-to ("Take me there" on the Find tab)
- The robot asks the laptop for the thing (`{"type": "locate", "q": ...}`). The laptop answers from **the room built
  from this robot's scan** first, turned back into the robot's map; only if that has none, from the memory's live
  sightings in the robot's map.
  - The memory's own search keeps to a device's own world, and the robot's is robot-map, so it never offered the
    built room. In Gazebo the live sighting it gave was 1.7 m from the green bottle; the room's object 0.2 m.
- The scan node drives to a point 0.6 m in front of it (then 0.9 m, 1.2 m if that is blocked) and points the camera at
  it. In Gazebo it stopped 0.77 m from the bottle's position in the room (0.9 m stand-off: the bed was in the way)
  with the camera turned to it.

## Search ("Search" on the Find tab)
For something Basir has not seen, or not where the robot can get to.
- **First the laptop is asked** (`locate` with `sure`). If it remembers the thing, the robot goes there to make sure
  (below) instead of driving round the house. A find the picture check doubted counts as not found.
- **Otherwise the robot looks from place to place:**
  - the places are the map's frontiers, plus free spots 1 m apart over the known map (`frontiers.viewpoints`), at
    least 0.35 m from walls, skipping those within 0.9 m of a spot it already looked from. After a scan the map is
    all known, so frontiers alone would end the search at once;
  - at each stop it looks round level (5 views). The robot program sends the 5 pictures to the laptop in one
    `search_look` message;
  - the laptop runs the detector on every one of the stop's pictures and the picture check on the best boxes
    (`_seen_in_views`). A find is a bearing: the view's bearing turned by the box's column (the camera's field of
    view comes in the message, from its calibration when there is one). The scan node puts a first guess on that
    bearing, just short of what its map has there (`frontiers.ray_estimate`). Before, the stop only asked the memory,
    which keeps some of the robot's frames as keyframes (2–17 a minute), and a stop could miss what its pictures
    showed;
  - if nothing is seen, SigLIP 2 scores each picture against "a photo of a <thing>". The memory (what it saw since
    the stop began, `since_s`) is asked only when there is no detector: it holds some of the same pictures, and
    asking it again gave the picture check a second chance to be wrong (it took the red ball for an umbrella
    seconds after saying no to the same ball);
  - the next place is the cheapest by distance plus turning, divided by `1 + gain`. A place gets a gain (up to 2)
    when a high-scoring view looked towards it (`frontiers.view_gains`; scores are normalised over the search, and
    all gains are 0 when the scores differ by under 0.02, which is SigLIP noise);
  - it ends `not_found` when no place is left, or after 10 minutes. Stop on the screen ends it at once.
- **Making sure where it is (`_close_in`):**
  - the direction of a find is good, but its distance comes from monocular depth. In Gazebo the red ball, 2.3 m away
    behind the coffee table, took the table's depth: it was placed 0.7 m away, and the same again when looked at
    from the same spot;
  - so the robot looks at it again from somewhere else: nearer first when it is far, then from 1.2 m to one side.
    The place is where the bearing lines cross (`frontiers.triangulate`), and the height is read off the last look's
    angle (`height_at`). Lines from a depth estimate need at least 26° between them (at 20° the ball came out
    0.43 m off); bearings from boxes in pictures, good to about 2°, need 14°;
  - a second bearing from about the same place cannot place it, so it keeps the distance guess and only turns it
    onto the new bearing (`frontiers.nearest_on_ray`). Before, the second guess was the wall behind the ball, and
    the robot went there;
  - then the go-to above: in front of it, camera on it.
- **A find needs a second look:** a find counts only once a nearer look sees it again. The picture check once took
  Gazebo's green bottle for an umbrella ("a green cone-shaped canopy"); none of the three nearer looks agreed, and the
  search went on. Finds within 0.7 m of a rejected one are ignored.
- **In Gazebo (2026-12-23), the ball is 2.3 m from the start behind the coffee table:**

  | Search | Result |
  | --- | --- |
  | "red ball", remembered 1.6 m from where it is | one side look, triangulated 0.20 m from the ball; the robot stopped 0.77 m from it, camera aimed, 28 s |
  | "red ball", from the far side | seen at the first stop; triangulated 0.43 m off (bearings 20° apart, so now at least 26°); stopped 0.37 m from it, 37 s |
  | "umbrella" (not in the house) | `not_found` after 6.0 min, 15 stops out of 20 goals |
  | "red ball", remembered at a wrong place (before the stop's own pictures were checked) | the nearer looks round the wrong place did not see the ball 2.4 m beyond; ran out of time (10 min, 5 stops) |
  | the same, checking the stop's own pictures | seen in both nearer looks; the bearings crossed 0.12 m from the ball; stopped 0.79 m from it, 49 s |
  | "red ball" from the start, nothing remembered there | seen at the first stop, 9 s; bearing 0.97 rad, the ball is at 1.01 |
  | "red ball" from the far side, checking the stop's own pictures | one look from 0.6 m west of the ball crossed the remembered bearing 0.10 m from it; stopped 0.81 m from it, 25 s |
  | "umbrella", checking the stop's own pictures | `not_found` after 6.3 min, 14 stops, "nowhere left to look". In the run before, the picture check twice took something for an umbrella (a dark shape, then the red ball through the memory); the nearer looks rejected both, but they cost 3 minutes, so the memory is no longer asked once the pictures were checked |

- **Camera obstacles over a long search:** before the fixes below the robot got walled in. The umbrella search
  reached 2 of 19 goals: 65 % of the remembered camera cells were more than 25 cm from anything real (floor noise
  of 6–9 cm). Each fix:
  - a cell counts once seen from two views;
  - the floor threshold went from 5 to 8 cm;
  - no cell is kept where the robot stands;
  - cells within 1 m are forgotten after two failed goals.

  After them, 5 % were false, the coffee table kept 145 cells, and the same search reached 15 of 20 goals.
- **Open:**
  - the gains: SigLIP scores of views here differed by under 0.02 for "umbrella" (noise, so no gain); for a thing in
    view, the views' spread was 0.02–0.04.
- **Restarts:** a frame without its ROS pose is no longer sent. One sent while ROS was starting put a memory
  session in a world of its own, and nothing seen in it was on the robot's map.

## Starting up
- `slam_toolbox` is a lifecycle node. A short loop asks its state and sends configure or activate until it is
  active. The event chain in slam_toolbox's own launch file missed a quick configure: no map, Nav2 gave up (one Gazebo
  start in three). With the loop, 5 of 5 cold starts came up.
- Start on the screen while ROS is still starting is refused with "The robot's navigation is still starting" (the
  scan node is not listening yet) instead of being lost.
- The saved map loads at the next start (`maps/home.posegraph`): in Gazebo the map was there at once, 7.1 × 5.1 m.

## Measure on the built robot
Change these in `robot/ros/src/basir_robot_description/urdf/basir_robot.urdf.xacro` and run the installer again:
- `lidar_z`: the LD06's scan plane above the floor;
- `pan_z` and `mast_x`: where the pan axis is;
- `track`: the distance between the left and right wheel centres;
- `wheel_radius`.

`track` also goes into the base node's `track_m` (`~/.config/basir-robot/base.yaml`).

## Tests
- `tests/test_robot_pantilt.py`:
  - pulse math, trims and limits; the ramp and settling; the PCA9685 registers;
  - the calibration keys;
  - the wiring helper, IMU decoding and gyro offset.
- `tests/test_robot_obstacles.py`:
  - a flat floor gives no obstacles; a low table is found where it stands;
  - a depth 20 % short, a floor leaning sideways and a view with no floor give no false obstacles;
  - remembered camera cells are republished, then forgotten after 10 minutes;
  - LiDAR projection and its scale;
  - the estimator sends obstacles and measures the scale.
- `tests/test_rebuild_posed.py`: known poses fuse cleanly and turn to +Y up; a wrong view shows as violations; the
  level views are kept; a recording whose first frame came before the first pose still counts as posed.
- `tests/test_posed_frames.py`: the room object for go-to, turned back into the robot's map; a phone's room refused.
- `tests/test_robot_frontiers.py`: frontiers, viewpoints over a known room, places already looked from, view gains,
  the bearing crossing and the height along a look.
- `tests/test_robot_search.py`:
  - the robot program's relay: a remembered thing is made sure of, an unknown one is searched for, a stop's
    pictures go to the laptop and its answer to ROS, no laptop means distance only;
  - the laptop's `search_look`: the scores, a find on the robot's map, a doubted find ignored, bad bodies refused.
- `tests/test_robot_selftest.py`: the self-test's decisions, the saved files, the kiosk's certificate pin.
- **Without hardware, in the sim container:**
  - the real base node ran against a fake ESP32 and a fake I2C bus: 20 SPEED frames a second with the right side
    speeds, a stop as soon as commands end, the gyro offset removed, the pan ramp, settled, and the pulses off at
    shutdown;
  - both launch files load (`--show-args`);
  - the LD06 driver builds on Jazzy, after a one-line fix the deps script applies.
- `install.sh` passes shellcheck and ran to the end in a clean `ubuntu:24.04` container with `--no-hardware`.
