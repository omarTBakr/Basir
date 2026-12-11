# 38 Reliable directions: walked paths, one action rule, and checking every arrow against the camera

The user's recorded walk on 2026-12-10 at 19:10 (`phone_phone-uomc_20261210-190958`, memory session
`phone_phone-uomc_20261210-190640`) asked for the computer, the desk lamp, the laptop and the bed. The arrows often
pointed the wrong way. This page covers why, what changed, and how a walk is now scored.

## What was wrong

1. **The phone sent no motion sensors.** `imu.txt` of the recording is empty, and the Console's status lines say
   `rotation from none` for the whole walk. Camera-mode tracking restarted 19 times in about 7 minutes. Each restart
   was joined to the last pose as if the user had not turned at all (`turn from none`), so every turn made during a
   dropout turned the whole map. This undid the gyroscope fix of docs/32: it only works if the phone sends readings.
2. **Rough directions still showed an arrow.** A direction that crossed a guessed join was spoken as "rough", but the
   phone still lit left or right.
3. **The floor path depended on the depth map.** A* ran on a floor grid made from single-camera depth (about 15 % off,
   with holes) and was re-planned every 2 s, so it could swing from one side to the other.
4. **Nothing measured whether an arrow was right.** `eval_guidance.py` only scores "found it" and the mask.

### Measured on that walk

`scripts/eval_directions.py --latest phone-uomc` points at each stored sighting from its own keyframe. The object's
position comes either from the same tracking segment or from the other segments, and the box in that frame gives the
true bearing (method below):

| Object placed from | Checks | Median error | Arrow right | Wrong side |
| --- | ---: | ---: | ---: | ---: |
| The same tracking segment (pose measured) | 198 | 6° | 83 % | 0 % |
| Other segments (across a guessed join, no sensors) | 259 | 69° | 21 % | 17 % |

Within one segment the pose is good. Across a tracking drop with no gyroscope, the direction is close to a guess, and
one arrow in six pointed the opposite way. The run is in MLflow experiment `directions`.

## What changed

> **2026-12-11: superseded in part by [docs/39](39-exact-heading.md).** Guidance no longer hides the arrow or says
> "stop": a guessed join (`rough`) and a tracking drop (now bridged by the gyroscope) widen the exact arrow's
> uncertainty instead, and the whole-frame scan and re-anchoring below run alongside it.

### 1. How sure a direction is (`trust`)

Every guidance step now asks how far the phone's current pose can be trusted relative to the sighting it points at
(`IngestState.trust_for`, `basir/api/ingest.py`):

| Trust | When | The phone shows | Spoken |
| --- | --- | --- | --- |
| `sure` | same segment, or segments joined by a measured merge | one of the four arrows | the usual lines |
| `rough` | a guessed join lies between them | no arrow; the side arrows breathe blue | "I'm not sure which way it is. Turn slowly on the spot and I'll tell you when I see it." |
| `lost` | the tracker has lost its place for 1.5 s | no arrow, red edge | "Stop for a moment, I lost my place. Move the phone slowly." |

With `rough`, the arrow that was wrong one time in six is no longer shown.

### 2. Turn and find: the camera re-anchors the target

While `rough`, each check runs the detector on the **whole frame** (`Reacquirer.scan`), not only where the pose
expects the object. When it sees the object twice in a row within 0.5 m (score ≥ 0.45), the target moves to that live
3D point, in the current segment's pose. Trust becomes `sure`, "There it is." is spoken, and the arrows come back
pointing the right way. Out-of-view checks while `sure` also look at the whole frame every fourth time. If the picture
then disagrees with the pose by more than 35°, the target is re-anchored the same way.

### 3. The shortest path along floor you have walked (`basir/spatial/walked.py`)

Every position the phone has been at is floor a person stood on. `Trail` keeps a point every 25 cm per phone, in its
world, broken at tracking jumps (more than 1 m in one frame) and at new segments, and moved when a merge corrects a
segment. `plan_walked` builds a graph:

- edges between consecutive trail points (walked, so certainly passable);
- shortcuts up to 2 m where the floor grid sees a clear straight line (only 0.5 m apart without a grid);
- the start is the phone, joined to trail points within 1.5 m;
- the goal is where the camera stood when it saw the object (the sighting's keyframe, `Sighting.seen_from`), then a
  straight last leg to the object.

Dijkstra gives the shortest walked path, which is simplified and then shortened where the grid sees clear lines.
When the phone or the goal is off the trail, guidance falls back to the grid's A* path, and then to a plain bearing
(`LiveMapRoutes.route_for`, `basir/api/guide.py`).

A re-planned path replaces the current one only if it is at least 15 % shorter, or once the phone is more than 1 m off
the current one. So the path stops swinging.

### 4. One action rule, held steady

- **Aim point:** the arrow aims at a point 1 m further along the path (pure pursuit, `next_step(lookahead_m=1.0)`),
  not at the next corner.
- **The edges:** forward up to 30°, left or right up to 135°, then turn around ("back"). They are
  `basir.spatial.validate.action_for`, which is also used for the spoken turn and by the camera check. Before, the
  spoken turn used 25° while the arrow used 30°, so the voice could say "turn right" while the arrow showed forward.
- **Holding the arrow:** leaving forward, or swapping sides, must be called for 0.5 s before it shows, on top of the
  existing 10° hysteresis, so a one-frame wobble never flips the arrow. Turning *to* forward shows at once: stopping
  late makes the user overshoot.
- "Back" means turn around. Nobody is asked to walk backwards.

### 5. Every arrow is checked against the picture (`basir/spatial/validate.py`)

Whenever a check sees the object (found, tracked or a whole-frame sighting), the bearing from the pose to the target is
compared with the bearing of the box centre in that frame. The box bearing uses only the camera's own tilt, not its
position or heading.

- **The event:** guidance sends `guide_check {pose_bearing_deg, seen_bearing_deg, error_deg, pose_action, seen_action,
  arrow_ok, wrong_side}`.
- **The metrics:** Prometheus keeps `basir_direction_error_degrees{trust}` and
  `basir_direction_arrows{result=right|off|wrong_side}`.

### 6. The motion sensors report why they are silent

The phone sends `sensors {secure, motion_events, rate, accel, sensor_error}` with each status. If none arrive, the
Console logs a warning with the reason. The phone also shows: "Motion sensors are off: directions after a turn can't
be trusted. Chrome: ⋮ → Site settings → Motion sensors → Allow, then reload."

### 7. Recordings keep what is needed to score them

A recording now also writes:
- `estimated.txt`: per colour-only frame, the segment, T_world_cam, the intrinsics and up;
- `guide.jsonl`: every guidance event the phone got.

## Scoring a walk

```bash
uv run python scripts/eval_directions.py --latest phone-uomc --show      # newest session of that phone
uv run python scripts/eval_directions.py --recording datasets/phone_<…>   # a recording with guide.jsonl
uv run python scripts/eval_directions.py --latest phone-uomc --mlflow    # log to MLflow "directions"
```

- **From `guide.jsonl`:** per question, it reports the seconds, found or not and when, arrow changes per minute, the
  number of steps at each trust level, re-anchors, and the camera checks (median error, arrow right, wrong side).
- **From the memory:** the table above, computed from the stored sightings. This works for any colour-only session.
  - **"same":** the object is placed from the same segment's other sightings. This is the method's own noise, from a
    second chair or a loose box.
  - **"across":** the object is placed from the other segments. This is what guidance would have said across a drop.
  - Sightings closer than 0.8 m to the camera are skipped.

## Replaying the walk through the Console

The recorded walk's 791 images were streamed into the running Console as a camera-only phone (no pose, no sensors, 5
frames a second, recording on). "Take me to the lamp" was asked at frame 435, about 55 % through. Three runs found
four problems, all fixed:

1. **The lamp was declared moved, then gone, while in plain view.** There were three misses in 1.5 s on blurred, dark
   frames. Now:
   - a frame less than half as sharp as the recent median counts as no look at all;
   - "moved" needs its misses spread over at least 4 s;
   - a confident detection elsewhere in the frame is a sighting, since the pose may be off.
2. **The voice said "Turn left" while the held arrow showed forward.** The spoken line now follows the arrow that is
   lit.
3. **After "There it is", the walked path made an 8.5 m detour to a lamp 2.2 m straight ahead.** Re-anchoring had
   cleared where the camera stood when it saw the object. It now records the current camera position.
4. **The last place gave up after 4.4 s.** The detector did not recognise the lamp anywhere in those frames. When the
   last place is missing, guidance now says "Turn slowly on the spot and I'll look around" and scans the whole frame
   for 20 s before "I can't see it".

The final run (`scripts/eval_directions.py --recording datasets/phone_sim-walk_20261210-…`):
- the answer: "straight ahead, about 1.5 m";
- the first remembered place was empty, so it went to the next;
- a tracking drop gave "Turn slowly…" with no arrow;
- two sightings at frame 577 gave "There it is" and a forward arrow, with a 1.9 m path;
- then "Found it" and tracking;
- 6 camera checks, arrow right 6/6, wrong side 0.

The weak point that is left is the detector on dim, smeared frames. It took about 22 s of scanning before it named the
lamp again.

## Tests

- `tests/test_directions_sim.py`:
  - the picture bearing is independent of heading and tilt;
  - `validate` catches swapped sides;
  - the walked path goes round a wall through the doorway the user walked (4.5–6.5 m against an 8 m walk);
  - with no trail nearby, there is no walked path;
  - trail jumps and corrections are handled;
  - the look-ahead turns the user back onto the path sooner than aiming at the corner;
  - a simulated walker who obeys the arrows, starting with their back to the goal and with 8° of yaw noise and 3 cm
    of position noise, arrives with **no wrong-side arrow** (5 seeds);
  - `rough` shows "scan" and `lost` shows "stop";
  - two whole-frame sightings re-anchor the target, and the next arrow points the right way.
- `tests/test_direction_scoring.py`: event scoring per question, and the stored-sightings check catching a segment
  turned by a guess.
- `tests/test_guidance.py`: the 0.5 s hold, with no flip on one-frame wobbles.
- `tests/test_recorder.py`: `estimated.txt` and `guide.jsonl` are written.

## Next

- **A walk with motion sensors:** the next walk should show `rotation from gyroscope` or `sensor` in the Console log.
  If it doesn't, the new warning gives the reason. With the gyroscope, the "across" error should drop and fewer steps
  should be `rough`.
- **Score that walk:** run `eval_directions.py` on it. The walk-level numbers (arrow right, wrong side, re-anchors,
  time to found) are the acceptance check. Target: wrong side 0 % among `sure` checks.
