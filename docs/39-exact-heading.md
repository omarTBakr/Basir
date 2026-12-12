# 39. The exact heading: one precise direction to move, never "lost", ready for a robot

2026-12-11. Requirement:
- Guidance shows an arrow pointing the exact way to move.
- It must be precise and accurate, because a robot will steer by the same number later.
- Guidance never says it lost track.

The four soft arrows (docs/34, docs/38) stay as the coarse action. The exact arrow sits in the middle of the screen
and turns to the angle.

## What is sent

Every guide event carries `heading` (`basir/spatial/heading.py`, `Heading`):

| field | meaning |
| --- | --- |
| `relative_deg` | angle to move, from where the camera faces, + = right (clockwise seen from above), [-180, 180) |
| `world_yaw_deg` | the same direction in the world's floor plane (see Frame) |
| `distance_m` | to the object, along the floor |
| `uncertainty_deg` | how far off the angle may be (the cone behind the arrow) |
| `waypoint` | the world point the angle aims at |
| `path` | the walked path being followed (world xyz), or empty for a straight line |
| `source` | `camera` (tracked pose) or `gyro` (a tracking drop bridged by the gyroscope) |
| `pose_age_s` | seconds since the last camera pose |
| `t`, `seq`, `world` | ingest clock, the frame it was computed for, the session's world |
| `frame` | the frame definition, as text |

What it aims at:
- The point 1 m along the walked path (pure pursuit, docs/38).
- Or the object itself, once it is nearer than that.

The coarse arrow, the voice and the robot feed all derive from this one number. Only the coarse arrow has the
0.5 s hold; the exact angle is never held or rounded.

## Frame (for a robot)
- **World:** the session's world, in metres. `up` is sent with each guide event; gravity measures it.
- **Floor plane:** the plane at right angles to `up`. `floor_axes(up)` (`basir/spatial/navigation.py`) gives e1, e2.
  - `world_yaw_deg = atan2(d·e2, d·e1)` for the direction d, counter-clockwise seen from above.
  - `relative_deg` is measured the other way round, + = right, from the camera's forward direction (OpenCV +z, or
    the top of the image when the camera points at the floor).
- **A robot with its own odometry:**
  1. Read `world_yaw_deg` and the robot's own yaw in the same world. The two must share a world: the robot is the
     guided device, or it is anchored to it.
  2. Turn by `wrap(world_yaw - robot_yaw)` (with the sign flipped to + = right if its controller uses that), then
     drive.
  3. Slow down when `uncertainty_deg` is large.
  - A robot that is itself the guided device can use `relative_deg` directly.
- **Feeds:**
  - `GET /api/guide/{device}/heading`: the newest heading.
  - `WS /ws/guide/{device}` (Console): every heading as it is computed, at the frame rate guidance runs at.
  - `WS /ws/heading/{device_id}` (phone listener): the same, after the device's token.

## Never "lost"
- **Tracking drops are bridged.** When the colour-only tracker loses its place, `ColourOnlyEstimator._bridge`
  (`basir/api/estimate.py`) sends each frame on with the last tracked pose, turned by the gyroscope's rotation since
  then (`basir.estimate.imu.camera_turn`), with the position held.
  - Such a frame is marked `pose_source="gyro"`.
  - It reaches guidance and the current pose only; it is never mapped, remembered or added to the walked trail.
  - So the arrow keeps turning with the phone through the drop, and is exact again at the next tracked frame.
- **Trust no longer says "lost".**
  - A guessed anchor between the phone's segment and the sighting's ("rough", docs/38) adds 20° to the uncertainty,
    and the detector also scans the whole frame. Two sightings in the same place re-anchor the target, as before.
  - The arrow is never hidden; the "scan" and "stop" states are gone.
- **Wording.** No guidance line says "lost" (a test checks the English and the Arabic).
  - When the found object leaves the picture, the event is `guide_out_of_view`: "It's out of view. Follow the arrow
    back to it."

## Uncertainty

`uncertainty_deg` is the sum of three parts, capped at 90°:
- **The camera checks.** The median of the last 9 checks' errors: the box centre's ray against the pose's bearing,
  `basir.spatial.validate`. The default is 5° until the first check.
- **Gyroscope drift.** 0.5°/s since the last camera pose.
- **Possible walk while bridged.** atan(walked / distance to the object), with walking assumed at 0.6 m/s.

## Motion sensors are required
- **The cause of the earlier errors.** The 2026-12-10 walks had the browser's motion sensors off
  (`rotation_source: none`). Directions across tracking drops were then 69° off (docs/38).
- **Guidance refuses to start without them.**
  - Applies to a colour-only phone that reports `rotation_source: none` (`IngestState.needs_sensors`).
  - `POST /api/guide` answers 409 `needs_sensors`.
  - An Ask answer sends `guide_needs_sensors` instead of starting.
- **The phone's prompt.** It shows a full-screen prompt with the steps (Chrome: ⋮ → Site settings → Motion
  sensors → Allow, then reload) and a button. On iOS, the button asks for `DeviceMotionEvent` permission.

## The arrow on the phone
- **Drawing.** `ask.js` draws the arrow and a cone of ± `uncertainty_deg`.
- **Turning between updates.** Between the laptop's events the arrow is turned at screen rate:
  - by how far the phone itself turned since the frame the heading was computed for;
  - phone.js remembers each sent frame's gyroscope rotation by `seq`, and `turnedRight` measures the turn about
    gravity;
  - so the arrow does not lag behind the network, and it is corrected at every event, at most every 0.2 s.
- **Text and touch.**
  - The text under the arrow, and the screen reader, say the angle in words: "40° to your left · 2.1 m".
  - A buzz every 1.5 s gets longer the further off the phone points.

## Accuracy gate: median ≤ 5°, 95th percentile ≤ 15°
- **How it is measured.** Every perception check that sees the object compares the pose's bearing with the
  picture's (`guide_check`, field `source`).
- **Reporting.** `scripts/eval_directions.py` prints median / 95th percentile against the gate, split into camera and
  gyroscope poses, with PASS or FAIL. It logs `walk_gate_pass` to MLflow "directions".
- **Simulation** (`tests/test_directions_sim.py`): a walker steering by the exact heading. The camera pose has 2° and
  3 cm noise, and tracking drops for 1.5 s every 6 s, bridged by a gyroscope drifting 0.3°/s. It arrives, and it
  meets the gate on 5 seeds.
- **Not yet measured on a real walk.** There is no walk recorded with motion sensors on yet. The gate is verified
  only once one is recorded and scored:

      uv run python scripts/eval_directions.py --latest <device> --mlflow

  If it fails on camera poses, the colour-only pose itself is the limit. The next step is then the learned pose
  from the accuracy plan (Depth Anything 3 / VGGT-SLAM, docs/38's follow-up).

**2026-12-12:** the angle is also played as sound and vibration patterns, so guidance works without looking at the
screen: see [docs/40](40-guided-walks-and-cues.md).
