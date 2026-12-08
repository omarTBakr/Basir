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

- The frame's header gets `pose`, `intrinsics`, `depth`, `up` = −y of the first camera, `world` and
  `estimated = true`. Nothing downstream needed changing.
- **Lost tracking:** `lost_after` failed alignments in a row start a new *segment* with its own origin. Its world is
  `<session>.s<n>` and its keyframes go to a memory session of the same name, so positions from two origins are
  never mixed. `basir_tracking_lost_total` and `basir_tracking_segments_total` count these events.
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

## Settings

| Setting | Default | Meaning |
|---|---|---|
| `ESTIMATE` | `true` | Estimate depth and pose for phones that send neither |
| `ESTIMATE_HZ` | `4` | Estimated frames a second per phone |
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
  1. A one-time scale calibration on the user's phone, e.g. against a sheet of A4 paper (21 × 29.7 cm) or one
     measured distance.
  2. Then spread each loop correction back over the keyframes since the last fix (a small pose graph), instead of a
     snap.

## Not done yet

- Walking through a real home with the realme in colour-only mode (the user's test).
- A saved, merged map per world: the floor path uses the guided phone's *live* map, which starts empty with each
  connection.
- Re-planning onto the relocalised home map from stored keyframes.
