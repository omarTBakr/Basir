# 55 Every frame tracked, depth only where it is kept

The 2026-12-15 walk with the realme phone restarted its colour-only tracking 12 times in three and a half minutes,
every time because too few features matched ("1–16 feature matches"). Each restart started a new piece of the
map, placed only by the gyroscope's turn, and the 3D map fanned out into copies of each wall. Two causes, both in
the code, kept the tracker at about 3 frames a second while the phone turned:

1. **The phone sent about 3.2 frames a second, not 10.** In camera mode `tick()` drew the frame, waited for the
   JPEG encode, sent it, and only then waited a full `1000 / fps`. The realme's slow encode was added to every
   period.
2. **The laptop tracked only `ESTIMATE_HZ` (4) frames a second, and each one waited for GPU depth.** Locating a
   frame does not need its own depth: PnP matches it against its keyframe's 3D points. A frame's depth is only
   used when the tracker keeps its points: a new segment, a re-join, a new keyframe, and the previous-frame
   candidate.

## What changed

- **Phone** (`basir/api/phone/phone.js`): each capture is timed from the start of the previous one, and two
  canvases let one JPEG encode while the next frame is drawn (sent in order). The status message adds `fps_sent`
  and `encode_ms`.
- **Tracker** (`FeatureTracker.track(rgb, depth_m | DepthSource, t)`): depth can be a function the tracker asks
  only when it keeps the frame (`"start"`, `"rejoin"`, `"keyframe"`, and `"weak"` when a match has fewer inliers
  than a keyframe needs, so the previous-frame candidate is fresh for the next fast turn). Without depth a due
  keyframe waits a frame (`depth_waits`).
- **Estimator** (`ColourOnlyEstimator(ration_depth=True)` in the app): every frame up to `ESTIMATE_HZ` (now 10) is
  tracked. `DepthBudget` decides which wait for depth: the first frame, a calibration, anything the tracker keeps,
  and one frame a second otherwise, so a phone standing still still feeds the map and memory. The tracker asks for
  depth from its own thread (`run_coroutine_threadsafe`), so the event loop is never blocked.
- **Fan-out**: a frame located without depth goes out with `pose_source="track"`. It moves the current pose and the
  trail, is written to the recording's `estimated.txt`, and reaches guidance and the people check, but not the live
  map, memory or the teach offer, like the gyroscope-bridged frames of docs/39.
- **Log**: the 10-second status line now says `N fps target, N sent (JPEG N ms), N received, N located`, so the
  next walk shows where frames go missing.
- **Offline**: `replay(..., ration_depth=True)` does what the server does; `scripts/replay_colour_only.py` now
  defaults to `--hz 10` and rations depth, and `--hz 4 --every-depth` replays the old way. The colour-only pipeline
  replays at 10 Hz with rationed depth.

## Measured (cached depth, `scripts/replay_colour_only.py`)

| Sequence | Old: 4 Hz, depth every frame | New: 10 Hz, depth for kept frames |
| --- | --- | --- |
| TUM fr1/desk | 74/74 tracked, 1 segment, 74 depth frames, ATE 0.22 m | 166/166, 1 segment, **68** depth frames, ATE 0.22 m |
| TUM fr1/room | 159/170, 2 segments (1 merged), 170 depth frames | **378/379, 1 segment**, 159 depth frames |
| realme 2026-12-14 21:47 | 5 segments, 2 merged | 4 segments, 3 merged, 198 depth frames of 494 |
| realme 2026-12-09 06:28 | 3 segments, 1 merged | 3 segments, 1 merged, 198 of 562 |
| realme 2026-12-10 09:09 | 9 segments, 1 merged | 10 segments, 1 merged, 134 of 328 |

The recordings were made at 2–5 frames a second, so they cannot show what 10 frames a second does; the live walk
is the test. What mattered on the way:

- **Rationing keyframes split the walk.** Capping keyframe depth at 4, 6 or 8 a second put a due keyframe off by a
  frame during fast turns, and fr1/room broke into 3, 2 and 2 segments. Keyframes always get depth; their rate
  follows the motion (about 4 a second on fr1/room, 2 on fr1/desk), close to the old load.
- **The previous-frame candidate matters on the phone.** Refreshed only on frames with depth, the 09:09 recording
  went from 9 to 11 segments with no merge; giving weak matches depth brought it to 10 with one merge.

**Not met:** the colour-only pipeline's TUM gate (position error ≤ 0.35 m) fails on fr1/room at 0.415 m. The error
is measured over the longest run without a restart, which was 62 % of the walk before (0.28 m) and is now all of
it; tracking every frame with every frame's depth gives the same 0.41 m, so it is the longer run's drift, not the
rationing.

## The second walk: the phone's JPEG, and how far it moved while lost

The next realme walk (13:04–13:06, 303 frames) restarted twice in two minutes, not 12 times in three and a half:
3 segments, 1 merged, and the merge moved its segment 0.27 m (the first walk's merges: 0.33–1.04 m). The laptop
located almost every frame it got. The phone was now the limit: it sent 1–5.5 frames a second, because its JPEG
encode took 337–2,321 ms, slower as the walk went on. Chrome on Android encodes `canvas.toBlob` in the page's idle
time, and the camera preview keeps the page busy. The gyroscope and gravity both worked ("rotation from sensor").

- **The JPEG on a thread of its own** (`basir/api/phone/encoder.js`): the frame is taken with
  `createImageBitmap(video)` at its stream size, handed to a worker, drawn on an `OffscreenCanvas` and encoded
  with `convertToBlob`. Where there is no `OffscreenCanvas`, or the worker fails 3 times or takes over 3 s, the
  page encodes as before. The status says which (`encoder`: `worker` or `page`), and so does the log line.
- **The capture time** is the frame's `timestamp` now, not the time it was sent after its encode, so its turn and
  acceleration belong to the moment of the picture.
- **How far the phone moved while lost** (`GapMotion` in `basir/estimate/imu.py`). A new segment starts where the
  phone last had a pose, turned by the gyroscope. A guess of how far it moved is computed: from the walking speed
  at the drop (the tracked positions of the last second, at most 2 m/s), followed by the phone's acceleration over
  the gap. That acceleration is the new `accel` field: the mean of `devicemotion`'s `acceleration`, gravity removed,
  in camera axes, since the last frame. The laptop turns it into the session's axes with the last tracked pose and
  the gyroscope's turn since. Speed is forgotten over a second (`FORGET_S`), because a phone accelerometer's bias
  builds up within seconds, and the guess is capped at 1 m (`MAX_GAP_M`).
- **Checked on every merge**: the merge's log line says how far holding the last position was off and how far the
  guess would have been (`anchor_errors` in the estimator's stats: `(guess, held)`). Recordings keep `accel` as
  three more columns of `imu.txt`.

## The third walk: the guess is only measured, and the map shows every point again

The 13:28–13:33 walk sent 8–10 frames a second (JPEG 94–159 ms on the worker) and located 7–9 of them; tracking
restarted 4 times in about three and a half minutes. Two things made its map look worse:

- **The guess of how far the phone moved was wrong.** Applied, it put all 4 new segments 0.82–1.00 m on, at or near
  its cap; the one merge found it 2.26 m off, where holding the last position would have been 1.44 m off. The last
  tracked poses before a drop are the ones going wrong, so the walking speed taken from them is unreliable, and a
  phone's acceleration over 0.3–1 s is too noisy. The guess is now logged at every chain ("the gap guess, not
  applied, would move it …") and checked at every merge, but not applied. Recorded walks keep `accel`, so it can be
  tuned offline.
- **The live map hid 91 % of its points.** The page was reloaded at 13:29, a new connection is a new world, and that
  world's map was built with `MAP_MIN_OBS` (2): only the session's first map showed what a single keyframe saw.
  Estimated depth rarely hits a 2 cm voxel twice, so the viewer showed 107 k of the 1.2 M voxels the server held.
  `MapSession.estimated` now marks a colour-only phone once, and every map of it (shown, background, the
  segments' parts, after a reconnect or a reset) shows single hits.

## Settings

| Setting | Default | Meaning |
| --- | --- | --- |
| `ESTIMATE_HZ` | `10` (was 4) | Colour-only frames tracked a second per phone; only kept frames wait for depth |

## Phone sensors, each one on or off

The phone's Settings has a **Phone sensors** section with one toggle per motion sensor. All are **on by default**,
and each choice is kept on the phone (`basir-sensor-<name>` in localStorage).

| Toggle | Read from | Sent as | Off means |
| --- | --- | --- | --- |
| Gyroscope (turns) | `RelativeOrientationSensor`, else `devicemotion.rotationRate` | `rotation` | `rotation_source` is `none`. Turns across a tracking drop are unknown, directions there are rough, and exact guidance asks for it back. |
| Gravity (which way is up) | `devicemotion.accelerationIncludingGravity` | `gravity` | The laptop assumes the phone is held level. |
| Motion (how far it moved) | `devicemotion.acceleration` | `accel` | No gap guess (it is only measured, never applied). |

Under each toggle, a line says whether the sensor is **working**, has **no readings yet** (with the Chrome
site-settings hint), or is **off**. The status message carries `sensors.off`, so:
- the laptop logs it as the user's choice, not a missing permission;
- the Devices tab shows "gyro off (by its user)".

The guidance card's "turn on motion sensors" button also turns the gyroscope and gravity back on.
