# 32 Colour-only phones: depth, pose, relocalisation and floor paths

The target phones send only the colour image: no depth, no pose and no calibration. Before this page every stage
after ingest dropped such frames (live map, memory placement, guidance). Now the laptop estimates what the phone
does not send, and the frame goes on as if an ARCore phone had sent it.

## Step 0: which model, which tracker (`scripts/bench_colour_only.py`)

TUM fr1/desk and fr1/room, every 4th frame (≈ 7 fps, like a phone), 150 frames each. Depth and pose are hidden and
scored against the sensor and motion capture. MLflow experiment `colour-only`; JSON in `reports/colour_only/`.

| Depth model (true intrinsics) | AbsRel desk / room | δ<1.25 desk / room | ms / frame | weights |
|---|---|---|---|---|
| Depth Anything V2 Metric-Indoor **Small** | 0.45 / 0.23 | 0.26 / 0.60 | ~15 | 48 MB |
| Depth Anything V2 Metric-Indoor **Base** | **0.24 / 0.18** | **0.64 / 0.79** | ~36 | 194 MB |
| Depth Anything V2 Metric-Indoor **Large** | 0.28 / 0.19 | 0.50 / 0.76 | ~100 | 641 MB |

| Tracker → ATE, metric (no scale fit), desk / room | sensor depth | DAv2 Small | DAv2 Base | DAv2 Large |
|---|---|---|---|---|
| **ORB + PnP** on the last keyframe's depth (`FeatureTracker`), ~7 ms | 0.05 / 0.19 m | 0.46 / 0.47 m | **0.18 / 0.24 m** | 0.24 / 0.18 m |
| Open3D hybrid RGB-D odometry, ~33 ms | 0.68 / 0.40 m | 0.28 m (54 % kept) / 1.12 m | 0.70 / 0.54 m | 0.55 / 0.70 m |

- **Chosen: DAv2 Metric-Indoor Base + ORB/PnP.** Base has half Small's depth error and matches Large at a third of
  the time. The 65° field-of-view guess instead of the true intrinsics costs 2–4 cm of ATE.
- Photometric odometry diverges even on the sensor's own depth at phone frame rates, so it was removed.
- Depth Anything 3 (Apache-2.0) was planned as option B. Running it needs code from its GitHub checkout, which this
  session was not allowed to run; the script still has `--models da3m` for when that is approved.

## The estimator (`basir/estimate/`, `basir/api/estimate.py`)

```
phone (colour only) ──/ws/stream──▶ ingest ──▶ live view + live inference (unchanged)
                                       └─▶ ColourOnlyEstimator (one per connection, latest frame wins, ESTIMATE_HZ)
                                              ├─ GPU worker "estimate_depth" (priority ESTIMATE: after guidance,
                                              │   before live frames) → uint16 depth, 256 columns
                                              ├─ FeatureTracker (CPU thread) → pose, segment
                                              ├─ intrinsics: the phone's, else ESTIMATE_HFOV_DEG
                                              └─▶ same fan-out as an AR frame: live map, memory, current pose, guidance
```

- The frame's header gets `pose`, `intrinsics`, `depth`, `up` (from the phone's gravity, see below; −y of the first
  camera when the phone sends none), `world` and `estimated = true`. Nothing downstream needed changing.
- **Lost tracking:** 3 s without a pose starts a new tracker *segment* with its own origin. Its keyframes go to a
  memory session `<session>.s<n>`. `basir_tracking_lost_total` and `basir_tracking_segments_total` count these events.
- **Chained segments** (`ESTIMATE_CHAIN_SEGMENTS`, on, since 2026-12-09): the new segment's poses go out in the
  session's first segment's coordinates, anchored at the last pose the phone had before the drop (assumed not to have
  moved during the gap). The whole session is one world, `<session>`, so a sighting from before a drop can be pointed
  to after it. When the tracker merges the segment back, the measured anchor replaces the guess for later poses, and
  the segment's stored keyframes and sightings get the correction as their memory session's `t_world_session`
  (`on_correct` → `store.join_world`); the live map keeps the guessed points.
  - Why: the user's two live realme sessions on 2026-12-09 lost tracking every 5–10 s (8 and 7 segments in about
    80 s, none merged back), and directions only worked within a segment, so for a few seconds after an object was
    seen.
  - Measured on the realme recording streamed through the Console: 3 drops, every segment in one world; questions
    asked 2 s after the last drop (door, bed, cabinet, lamp, all seen in earlier segments) were answered from stored
    positions with directions. The guessed anchors were off by **0.6–2.3 m** where a merge measured them, mostly the
    phone's turn during the gap, so a direction to something seen before a drop is rough until the segment merges.
  - `ESTIMATE_CHAIN_SEGMENTS=false` gives the old behaviour: each segment its own world `<session>.s<n>` until a merge.
- **Metrics:** `basir_estimate_seconds{stage=depth|track}`, `basir_worker_*{caller="estimate"}`.

## Relocalisation: back into the home map (`basir/spatial/relocalise.py`, `basir/memory/relocaliser.py`)

> **Off by default since [35](35-separate-sessions.md):** sessions are independent (`SEPARATE_SESSIONS=true`).
> Everything below applies only with `SEPARATE_SESSIONS=false`.

1. The first colour-only session claims the home world (`HOME_WORLD`, default `home`): its origin becomes home's.
2. Every later segment tries, at most every 2 s and in the background:
   - SigLIP 2 embedding → the home world's 5 most similar keyframes that have depth and a pose (pgvector);
   - ORB matches lifted to 3D by the stored depth → PnP + RANSAC (≥ 30 inliers) → the camera in home;
   - `SessionAligner` accepts the session-to-home transform when two different keyframes agree within 20 cm and 5°.
3. After the join:
   - `memory_sessions.t_world_session` maps the keyframes stored before the join (the locator and the catalogue apply
     it);
   - later poses go out in home coordinates, world `home`, memory session `<segment>.h`.
4. Until then the segment stays its own world, as before.

## Floor map and path (`basir/spatial/navigation.py`)

- **Grid:** the guided phone's live-map voxels flattened onto the floor in 5 cm cells.
  - The floor is the most common height among the lowest 30 % of points.
  - Obstacles are points 0.1–1.8 m above the floor, grown by 0.3 m.
  - Unseen cells are free but cost 3×.
- **Path:** A*, 8-connected, from the phone to the free cell nearest the object, cut to straight legs.
- **Next step:** distance to the next waypoint, the turn to face it, the turn after it, and the distance left.
- **Guidance:** `GuidanceSession` re-plans at most every 2 s. While a path has a bend and the object is over 1.5 m
  away, guide events carry `step` and `path`, and the spoken line is a path line ("Go forward about 2 metres, then
  turn left." / «تقدّم حوالي 2 متر، ثم استدر يسارًا.»). Close by, or with a straight path, plain directions return.
- **The phone's guidance view** (`basir/api/phone/ask.js`):
  - a big arrow toward the next waypoint, turned by the compass between server updates;
  - the instruction, and the distance left;
  - a top-down mini-map: the path, the phone and the object;
  - Re-plan, I'm lost and Stop, sent on the Ask socket as `guide_replan` / `guide_stop`;
  - a vibration on each turn and on "Found it".

## Gravity and distance calibration

Two errors made colour-only directions a few metres off on the realme. Both are now fixed by the phone, not guessed.

**Up from gravity** (`basir/estimate/gravity.py`).
- Before, the world's up was *assumed* to be −y of the first camera: right only if the phone started perfectly level.
  A phone started 30° tilted tilted every bearing, distance and the floor grid by 30°.
- Now the phone page reads `devicemotion` (`accelerationIncludingGravity`, low-passed), turns it by the screen angle
  into the camera's axes and sends it as `gravity` in every colour-only header.
- `GravityUp` turns each reading into the tracking segment's world with the frame's pose. Their mean is the world up.
  It freezes, so later drift cannot tilt it, once the mean of the last 20 readings is within 4° of the mean of the 20
  before, or after 60 readings in any case. A reading more than 20° off is a jolt and is ignored.
- A hand-held phone jitters by several degrees per reading. The first rule ("20 readings in a row within 5°") never
  froze on the realme, so the up changed a little on every frame and the live map was told about it 3 times a second.
- The memory session's `world_up` follows it, and so does the live map (`{"type": "up"}`, at most every 2 s).
- Measured on TUM with the Kinect's own accelerometer (axes fitted against motion capture: (−ax, −ay, az), median 4.5°
  off), first tracking segment, DAv2 Base:

  | | fr1/desk | fr1/room |
  |---|---|---|
  | Up error, "the phone started level" | 42.7° | 41.2° |
  | Up error, gravity | **5.4°** | **9.5°** |

  TUM's camera starts pointed down at the desk, which is the worst case for the old assumption. The end-to-end eval
  below anchors room by its true first pose, so it does not show this gain. On a phone it is the larger fix.

**One-time distance calibration** (`basir/estimate/calibration.py`).
- Depth Anything V2's metric depth is off by a camera-dependent factor (about 15 % too far on TUM).
- In camera mode, the phone's Settings has **Calibrate distance**. Enter a distance (default 2 m), stand that far from
  a flat wall, aim at it and tap **Measure**.
- The phone sends `{"type": "calibrate", "distance_m"}` on the stream socket. The measurement runs in the background
  while the socket keeps receiving frames, and the phone shows "Measuring… 3/8" from `calibration_progress` messages.
- The estimator takes the median depth of the central 20 % of the next 8 frames, leaving out the 2 highest and the 2
  lowest (a hand passing in front). scale = distance / median, which must be within 0.5–1.5, and the kept frames must
  agree within 12 %. Otherwise the reply says why (e.g. "the phone moved while measuring").
- Success shows "depth × 0.86 (was 1.00)". The new scale starts a new tracking segment (`FeatureTracker.restart()`),
  so keyframes measured at the old scale never mix with the new one.
- **Fixed 2026-12-08:** the first version awaited the measurement inside the socket's receive loop. No frame could
  arrive to be measured, so on the realme it always ended with "no camera frames arrived while measuring".
- The scale is kept per phone in `depth_scales.json` next to `devices.json` (the data folder, git-ignored) and multiplied into every later
  estimated depth, so the tracker, map, memory and guidance all see scaled depth. The Devices tab shows it.

### End-to-end with the calibration (2026-12-08)

`scripts/eval_spatial.py --colour-only --calibrate` simulates the calibration on the first fr1/room frame: the
sensor's centre depth stands in for the measured wall distance. The scale found (0.78) is reused for fr1/desk (same
camera). MLflow `colour-only-calibrated-20261208-163353`, `reports/colour_only/eval_spatial_calibrated/`:

| | no calibration (loop closure on) | calibrated |
|---|---|---|
| Position error, median / p90 | 49 cm / — | **43 cm** / 123 cm |
| Within 30 cm | — | 40 % |
| Directions within 30° (191 scored) | 77 % | **93 %**, median 7.4° |
| fr1/room tracked / ATE | 86 % / 0.79 m | 86 % / 0.71 m |
| fr1/desk join error | 40 cm, 10.5° | 19 cm, 5.0° |

- **Bearings now meet the gate (≥ 90 %). The position median (≤ 30 cm) does not.**
- Four objects are within 30 cm (one at 7 cm). Three are still far off (2.0, 1.1 and 0.8 m), all in the part of
  fr1/room where the tracker drifts.
- One frame gave 0.78; the trajectory-fitted scale is 0.83–0.88, so a single-frame calibration over-corrects a little.
  The phone's version averages 5 frames of a flat wall, which should be steadier.
- What is left is room-loop drift. A small pose graph that spreads each loop correction over the keyframes since the
  last fix is the next step.

### The live map (docs/09)

- Depth edges are dropped (a pixel is kept only if its 4 neighbours are within 4 % of its depth).
- Estimated depth is capped at 3.5 m.
- Colour comes from the full-size picture.
- A voxel is shown only once 2 keyframes saw it (`MAP_MIN_OBS`).
- The viewer stands the map on the server's `up`.

## Settings

| Setting | Default | Meaning |
|---|---|---|
| `ESTIMATE` | `true` | Estimate depth and pose for phones that send neither |
| `ESTIMATE_HZ` | `10` | Tracked frames a second per phone; depth only for kept frames ([55](55-faster-tracking.md)) |
| `ESTIMATE_DEPTH_WIDTH` | `256` | Columns of the estimated depth |
| `ESTIMATE_HFOV_DEG` | `65` | Field of view assumed when the phone sends no intrinsics |
| `HOME_WORLD` | `home` | With `SEPARATE_SESSIONS=false`: the world colour-only sessions join; empty = no relocalisation |

## End-to-end on TUM (`scripts/eval_spatial.py --colour-only`)

fr1/room is fed with estimated depth and pose, anchored to the TUM frame by its first frame's true pose (a home
origin). fr1/desk has to relocalise into room's keyframes on its own. Then every labelled object is asked for, as in
[27](27-spatial-memory.md).

Run 2026-12-08 (MLflow `colour-only-20261208-120724`, `reports/colour_only/eval_spatial/`), compared with the same
evaluation on the sensor's depth and motion-capture pose ([27](27-spatial-memory.md)):

| | colour-only | sensor depth + mocap |
|---|---|---|
| Objects found and placed | 10 / 10 | 10 / 10 |
| Position error, median / p90 | **38 cm** / 238 cm | 11 cm |
| Within 30 cm | 20 % | — |
| Directions within 30° (191 scored) | **81 %**, median 11° | 100 % |
| Answer time, cold p50 | 1.57 s | — |
| fr1/room: frames tracked / ATE | 62 % / 0.89 m | — |
| fr1/desk: relocalised after / join error | 10.2 s / 30 cm, 8° | — |

**The gate (median ≤ 30 cm, bearings ≥ 90 %) is not met.**

- Six objects land within 40 cm: teddy bear 31, book 24, telephone 26, laptop 33, letter tray 38, game controller 39.
- Three objects are far off: plant 2.2 m, fan 1.4 m, water bottle 3.9 m. All three are in the part of fr1/room where the
  tracker has drifted.
- **Why:** the whole room loop (≈ 49 s) is far longer than the 150 benchmark frames.
  - Frame-to-keyframe PnP drifts to 0.89 m by the end.
  - After a loss, a new segment is not tied back to the first one.
  - Relocalisation itself works: desk joined by itself, 30 cm / 8° off.

### Loop closure, re-joining and merging segments (tried next, kept on)

`FeatureTracker` keeps the segment's keyframes (up to 400) and uses them three ways:
- **Loop closure:** each new keyframe is matched against up to 8 older keyframes within 3 m, skipping the 5 newest.
  At ≥ 45 inliers, with a jump of at most 1.5 m, the pose snaps to the older one.
- **Re-joining:** while lost, each frame is tried against the stored keyframes near the last pose.
- **Merging:** after a new segment starts, its keyframes are matched against the earlier segment's (nearest where
  tracking was lost). Once two agree within 20 cm and 5°, the new segment moves into the earlier one's frame.

Tracker alone (`DAv2 Base`, 65° guess, whole sequences at stride 4; anchored = first frame on the true pose, as the
evaluation does):

| | fr1/desk anchored ATE | fr1/room anchored ATE | fr1/room frames in one segment |
|---|---|---|---|
| Last keyframe only (before) | 0.42 m | 0.71 m | 62 % |
| + loop closure, re-joining, merging | **0.40 m** | **0.65 m** | **83 %** (1 merge) |
| (diagnostic) the same with depth × 0.86 | 0.16 m | 0.58 m | 86 % |

End-to-end (MLflow `colour-only-20261208-130410`, `reports/colour_only/eval_spatial_loop/`):

| | before | with loop closure |
|---|---|---|
| Position error, median | 38 cm | 49 cm |
| Directions within 30° | 81 % | 77 % |
| fr1/room tracked / ATE | 62 % / 0.89 m | 86 % / 0.79 m |
| fr1/desk join error | 30 cm, 8° | 40 cm, 10.5° |

- **End-to-end got worse even though the tracker got better.**
  - Room keeps more frames now, including drifted ones, and desk relocalises against those keyframes: its join error
    grows, and the desk objects (book, telephone, game controller) move with it.
  - It stays on because, on a phone, losing tracking now continues the same map instead of forgetting it.
  - `FeatureTracker(loop_closure=False)` turns it off.
- **The main remaining error is depth scale.** Depth Anything V2's metric depth is about 15 % too far on TUM's Kinect
  views: the fitted trajectory scale is 0.83 on desk and 0.88 on room.
  - With depth × 0.86, desk's fitted ATE drops from 0.19 to 0.05 m.
  - A factor fitted on TUM must not be shipped for the realme, so the default stays 1.0.
- **Next:**
  1. ~~A one-time scale calibration on the user's phone~~: done, see [Gravity and distance calibration](#gravity-and-distance-calibration).
  2. Spread each loop correction back over the keyframes since the last fix (a small pose graph), instead of a
     snap.

### Tracking a walking phone (2026-12-09)

The realme recording `datasets/phone_phone-uomc_20261209-062853` (562 portrait frames, 640x853, ~4.5 fps) restarted
tracking every 1–10 s on the server. Almost every restart said "N feature matches". The causes were in the tracker:

- Each frame was matched only against the last keyframe, with no motion model. A fast turn left too little overlap.
- Three failed frames in a row (0.75 s at 4 Hz) started a new segment.
- Re-joining and merging needed 45 inliers, tracking only 25, so recovery almost never happened.
- PnP accepted only 3 px reprojection error, too tight for estimated depth.
- The 65° field-of-view guess was spread across the portrait frame's **short** side, so the focal length was
  1.3x too short.

What changed (`basir/estimate/tracker.py`, `basir/api/estimate.py`):

- Each frame is matched against the current keyframe, **the previous tracked frame** and the two keyframes nearest
  the pose a constant-velocity model predicts. The best PnP wins.
- **Tracking is lost by time**: a new segment starts only after 3 s with no pose (the frame's own timestamp), and
  each failed frame first tries to re-join the stored keyframes.
- A keyframe is made only from a pose with ≥ 40 inliers, so a weak pose never seeds the next match.
- ORB uses 2000 features (FAST threshold 12). PnP accepts 5 px. Re-joining and merging need 30 inliers.
- The last four lost segments are kept as merge candidates, not only the first one. **A merge is reported**
  (`Track.merged`): the live map folds that segment's points in, and memory moves its keyframes and sightings into
  the joined world (`store.join_world`).
- A new segment never reuses a merged segment's number.
- The field-of-view guess applies to the image's **long** side.
- A motion-blur skip (Laplacian variance against the recent frames) is built, but **off**
  (`blur_ratio=0`). On both the recording and TUM it skipped more usable frames than it saved.

**Replaying a recording** (`scripts/replay_colour_only.py`, `basir/estimate/offline.py`):

- A phone recording or a TUM sequence is read at the server's rate (4 Hz).
- Depth Anything V2 runs once per frame and is cached in `outputs/depth_cache/<sequence>.npz`. Stop the Console the
  first time: the GPU has 8 GB.
- The tracker then runs on the CPU in seconds and prints:
  - the share of frames tracked;
  - failures by reason;
  - segments and merges;
  - the longest run without a restart;
  - for TUM, the position error over that run.
- `--csv` writes one line per frame.

| At 4 Hz (`--hz 4`) | before | after |
|---|---|---|
| realme walk: tracking restarts | 10 | 3 (2 merged back) |
| realme walk: frames tracked | 94 % (split into 10 maps) | 94 %, longest run 62 % |
| fr1/desk: ATE (rigid) / segments | 0.76 m / 2 | **0.22 m / 1** |
| fr1/room: ATE (rigid) | 0.42 m | **0.28 m** |

The remaining losses on the realme walk are views of a nearly blank whiteboard and a plain wall (sharp, but almost no
features). Those segments merge back once a textured place is seen again.

The colour-only evaluation pipeline (docs/36) runs these three replays and gates on them.

### A live walk with questions (2026-12-10)

The user recorded a live walk (`datasets/phone_phone-uomc_20261210-090931`, 149 s) and reported wrong directions and a
3D map that did not look live. What the recording and the Console log showed:

- **The phone slowed itself down.** It sent 2.2 frames a second (the 2026-12-09 recording: 4.4), with 26 gaps over
  1 s and up to 6 s. `phone.js` cut its rate whenever the laptop's live-batch latency passed 600 ms, and live
  batches are the GPU worker's lowest priority, behind questions and the scan. Replaying the older walk at the rate
  the phone fell to gives more restarts (4 Hz: 3 segments, 2.2 Hz: 4, 1.5 Hz: 6). Now, in camera mode only the
  upload backlog and the phone's heat lower the rate, never below 5 a second unless the phone is hot (the tracker
  keeps only the newest frame anyway). The phone reports frames it skipped, and the Console logs them every 10 s
  with the rate and where its rotation comes from.
- **Guessed anchors were far off.** 10 drops in 2.5 minutes; across segments the same object sat a median 3.2 m
  apart, and the bearings to the two places differed by a median 114° (`scripts/eval_consistency.py`, which compares
  each label's position between a session's segments). The anchor assumed the phone neither moved nor turned while
  lost. Now the phone sends its gyroscope orientation with every frame (`rotation`, a quaternion, from
  `RelativeOrientationSensor` or the integrated `devicemotion` rotation rate), and a new segment's anchor is turned by
  the rotation measured between the last tracked frame and the new one (`basir/estimate/imu.py`). Without a gyroscope,
  gravity levels the guess (tilt and roll). Recordings now keep both (`imu.txt`). Older recordings have neither, so a
  replay of this walk shows "turn from none" and still disagrees by 2.6 m. The gain needs a new walk.
- **Rough directions are said to be rough** (the user's choice). Until a merge measures it, a direction from one
  segment to an object stored by another goes through a guessed anchor. The answer still points, but adds "rough: the
  phone lost track of its position after seeing it, so this may be off". The estimator tracks which segments are
  joined by merges (`anchored`), and the same or merged segments get a plain answer.
  **Changed on 2026-12-10 (docs/38):** a rough direction no longer lights an arrow. On the 19:10 walk, one rough arrow
  in six pointed the wrong way. Guidance now asks the user to turn slowly and re-anchors the target once the camera
  sees it.
- **No direction from a stale pose.** While tracking was lost, the phone's last pose stayed "current" for 30 s, facing
  the way the user did before turning. A colour-only phone lost for 1.5 s now has no current pose. A question then
  hears "the phone has lost track of where you are… move the phone slowly", plus any sighting in words.
- **A pose blew up to 10^14 m.** Re-joining after one failed frame accepted a PnP pose with no jump check (reproduced
  on the 2026-12-09 recording at frame 328.97, 40 inliers). The step check also grew with the gap (a 6 s gap allowed
  a 12 m jump). Now a pose more than 4 m from the keyframe it matched is refused, a re-join further than 1.5 m from
  where tracking was lost is refused, the gap allowance is capped at 4 steps, and a merge that would move a segment
  more than 5 m is not applied to what it stored. Replayed, the older walk stays within 2.2 m. The blown-up rows of the 04:03 session (s7, s8) and of the 2026-12-09 replay (s1), 173 sightings and 20 keyframes,
  were deleted.
- **The live map.** It was live, but in colour-only mode it looked frozen: the camera marker moved only when a
  keyframe was fused, nothing was fused while lost, a voxel needed two hits (estimated depth rarely hits a 2 cm voxel
  twice), and a merge's correction never reached the map, so corrected segments stayed doubled. Now the camera
  position goes out every 0.5 s, estimated frames show voxels at the first hit, the page shows "tracking lost" and the
  segment count, and each chained segment keeps its own voxels, so a correction moves them and the map is rebuilt.
  Streamed through the Console at 4 fps, a viewer got 100 camera updates, 18 tracking changes and a rebuild after a
  merge corrected a segment by 1.26 m.
- **Positions were stored.** 232 sightings while streaming, each in its segment's coordinates.

## Not done yet

- A new live walk with the gyroscope: the cross-segment disagreement should fall well under 1 m for most labels.

- Walking through a real home with the realme in colour-only mode (the user's test).
- A saved, merged map per world: the floor path uses the guided phone's *live* map, which starts empty with each
  connection.
- Re-planning onto the relocalised home map from stored keyframes.
