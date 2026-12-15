# 29 Guidance (on TUM): guide me to it, "Found it", keep the mask on it

Spatial memory ([27](27-spatial-memory.md)) answers "where is the teddy bear?" with a position and one set of directions.
Guidance keeps going after the answer:

1. **Live directions.** As the phone moves, "Turn right, about 2.0 metres" updates, with an arrow on the screen and an
   occasional spoken hint.
2. **Re-acquisition.** When the remembered spot comes into the camera's view, Basir looks there. If the object is
   there, it says "Found it", vibrates the phone and draws the object's mask over the camera view.
3. **Tracking.** The mask stays on the object while the user walks up to it, then guidance ends.
4. **Moved objects.** If the camera clearly sees the spot and the object is not there, Basir says "It's not where I
   last saw it. It may have moved." It then goes to the next place the object was seen, or says it can't see it.

Guidance works **within one world** ([27](27-spatial-memory.md#worlds-and-the-up-axis)): TUM fr1 sequences
(`tum-freiburg1`), and one phone AR session (positions are in that session's frame until the AprilTag home frame
exists). Colour-only streams have no pose, so they get no guidance.

## How it runs

[`basir/guidance/`](../basir/guidance/):

| Piece | What it does |
|---|---|
| `AskGuide` (`ask.py`) | Starts guidance after a found answer, on the asking phone (the Console Ask tab and `POST /api/ask` use the phone that moved last), if a sighting has a position in that phone's world. It stops guidance on a new question or when the asking socket closes. |
| `GuidanceManager` (`manager.py`) | One task per guided device. Ingest hands it every posed frame (`submit`, a newest-frame slot that never blocks ingest). It steps the session and sends its events to the asking socket. Lines with `say` are spoken through `AskSession.say` (after an answer, and counted as an echo so the microphone does not take them for a question). `view(device)` is what the Live tab draws. |
| `GuidanceSession` (`session.py`) | The state machine: `guiding → tracking → done`. Directions on every frame (events at most 4 a second, and only after a ≥ 10° or ≥ 0.3 m change). A perception check at most every 0.5 s (`GUIDANCE_CHECK_HZ`). Spoken lines are fixed English and Arabic templates (instant, no LLM). Hints come at most every 4 s. |
| `view_of` (`projection.py`) | Projects the target into the frame: in view (2 % margin)? Hidden? A depth reading more than 0.3 m nearer than the point means something is in front of it. |
| `Reacquirer` (`reacquire.py`) | Grounding DINO on the frame. The 3 boxes nearest the projected point are segmented by SAM 2, and each mask becomes a 3D point (frame depth + pose). **Found** when the nearest one is within 0.5 m (`GUIDANCE_FOUND_M`) of the target. This 3D check replaces the planned embedding check: depth and pose are already there, and it is what keeps a second mug across the room from being "found". **Missing** when the spot is visible with depth and nothing of the kind is there. Otherwise **unknown**. Since 2026-12-15 a box that looks like the stored picture of the object is found too, wherever the pose puts it ([56](56-guide-by-looks.md)). |
| `Tracker` (`reacquire.py`) | Follows the **live anchor**: where the object was just seen, smoothed, not the memory's estimate. Each step detects again, accepting only a mask within 0.35 m of the anchor. It keeps looking while the anchor is up to a quarter of the frame past the edge, so a half-visible object stays tracked. If the detector misses, the last box is moved with the projected anchor and SAM 2 re-segments it. Three lost steps go back to guiding. |

Rules that came from the evaluation (below):

- "Found it" needs **two found checks in a row within 0.25 m**. The second check runs on the very next frame, so it
  costs ~0.2 s, not 0.5 s.
- After "found", the target **moves to the live point**. If the track is lost, re-acquiring looks where the object
  really is.

The phone draws everything itself in AR mode ([`phone.js`](../basir/api/phone/phone.js) `drawGuide`). The target's
position is in the AR session's own world, so every animation frame projects it with the WebXR view:
- a yellow ring when it is on screen, an arrow at the edge pointing the way to turn when it is not;
- the mask polygon in green;
- a directions card with an arrow rotated by the bearing.

The Console's Live tab draws the latest directions and mask over the frame, and the Ask tab shows the spoken lines as
notes. Events: [24](24-ask-voice.md#wire-protocol-both-websockets). Settings: [01](01-setup.md).

## Budget (step 0, before building)

`scripts/bench_guidance.py`, on fr1_desk frames where the laptop is in view, next to the running stack:

| | Time | Result |
|---|---|---|
| Re-acquire check (detect + 1 mask + 3D) | 174 ms p50, 219 ms p95 | found 18 / 20 |
| Box-moving tracker step (SAM 2 only) | 106 ms p50 | kept 17 / 20 |
| SAM 2 *video* streaming (`Sam2VideoModel`) | — | **out of GPU memory** next to the stack (0.16 GB to load, then 96 MB more did not fit) |

The rule was SAM 2 video only with ≤ 0.3 GB extra VRAM, and it cannot even run. The tracker uses the resident
models: **no new GPU memory** (7.40 of 8 GB with guidance running, the same as before).

## Evaluation

`scripts/eval_guidance.py` (MLflow `phase4-guidance`), on fr1_room and fr1_desk:

- **Memory.** Both sequences, as in spatial memory. Each of the 10 labelled objects is asked for, and the locator's estimate
  is the target.
- **Replay.** Each sequence in which the object comes into view is replayed frame by frame through a
  `GuidanceSession`, in replay time with a check every 0.5 s.
- **Visibility.** The ground-truth position, projected with the ground-truth pose and depth, says when the object is
  really in view.
- **Ground-truth masks.** [`eval/phase4/masks.yaml`](../eval/phase4/masks.yaml): the 20 spatial memory label frames, each with
  a hand-placed box and the label click, turned into a mask by SAM 2 and checked by eye (`--labels-only` writes
  `gt_*.jpg`). On those frames a check is forced and the mask the user would see is compared. No mask scores 0.
  Because the reference is SAM's, IoU measures "the right object, the right extent", not edge quality.
- **Moved test.** The same replay with the target shifted 1.5 m to a spot that the replay sees and where the detector
  plus depth find nothing of the kind. The office has a second laptop, several bottles and books; spots holding another
  one are skipped. A run counts if the empty spot was seen on at least 3 checks.

Final run (2026-12-07):

| Metric | Result | Target |
|---|---|---|
| Median mask IoU on the 20 ground-truth frames (PLAN's done-when) | **0.86** | > 0.7 ✅ |
| Found within 3 s of coming into view (15 object-sequence runs) | **80 %** (100 % eventually; median 0.04 s) | ≥ 80 % ✅ |
| "It may have moved" said, never "found" (13 runs; 2 spots seen too little) | **100 %** | 100 % ✅ |
| False "found" (said more than 0.5 m from the true position) | **3** | 0 ❌ |
| Tracking coverage (visible checks after "found" with a mask) | 75 % | |
| Check time | 0.17 s p50, 0.29 s p95 (detect + segment; "missing" 0.07 s) | < 0.5 s |

Getting there took five runs:

| Change | IoU | Found ≤ 3 s | False "found" | Moved |
|---|---|---|---|---|
| First build (box-moving tracker, first box within 0.5 m) | 0.64 | 86 % | 7 | 87 % |
| SAM picks the candidate that best fills the box; anchor; tight 0.35 m | 0.38 | 86 % | 4 | 87 % |
| Reverted the SAM rule; the tracker detects again each step | 0.78 | 86 % | 4 | 87 % |
| Two agreeing checks for "Found it"; moved runs need the spot seen | 0.95 | 64 % | 7 | 100 % |
| The confirming check on the next frame; tracking past the edge | **0.86** | **80 %** | **3** | **100 %** |

What the runs showed:

- **The box-moving tracker drifts.** It slid from the book onto the book beside it, and from the cereal box onto a book.
  Detecting again at each step, with the 3D check against the live anchor, fixed that.
- **"Fill the box" is wrong for SAM.** It made whole laptops, not screens, but inside the tracker a large mask made a
  larger box, which made a larger mask: the water bottle grew into the table. Reverted. SAM 2's single best mask on a
  detector box is right for most objects.
- **The moved test first counted real other instances** (the second laptop, other bottles) as false finds.

## Known

- **The 3 false "found"s are all the cereal box in fr1_room.** The memory places it 0.43 m from its true position
  (a spatial memory error), right next to another carton, and that carton is within 0.5 m of the estimate. Guidance cannot fix
  a wrong memory. Two remedies:
  - better placement in spatial memory (more masks, or tracking objects across keyframes);
  - attribute checks (a VLM, smart querying).
- **The book** is found 0.25–0.31 m from its label: the desk has several books, and the found one is a neighbour within
  the 0.5 m radius. It counts as found, not false.
- The ground-truth frames where the mask scores 0 are moments between checks with no mask shown (lost, or not yet
  confirmed), not wrong masks.
- In AR mode the mask polygon comes from a frame ~0.2–0.3 s old and is drawn as is, so it trails a fast-moving camera.
  The ring, projected by the phone every frame, does not trail.
- Guidance started by `POST /api/ask` has no socket to report to: it runs until its timeout or the end of tracking,
  visible only in the Live tab (useful for the TUM demo).
- The AprilTag home frame (guidance across AR sessions) and SAM 3 are later work.

Re-run: stop the Console, then `python scripts/eval_guidance.py [--reuse-memory]` (about 15 minutes) and
`python scripts/bench_guidance.py`.
