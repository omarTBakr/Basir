# 27 Spatial memory (on TUM)

Keyframe memory ([26](26-memory.md)) says *when* and *in which picture* an object was seen. Spatial memory adds *where in the room* it is,
and *how to get there from where you stand*:

> "Where is the teddy bear?" → "It is about two metres away, about 30° to your right, lower than your phone. I saw it a
> minute ago." The picture is on the screen, and an orange sphere marks the bear in the Console's 3D map.

It works for keyframes that carry **depth and a pose**: TUM sequences (from `scripts/remember.py` or `scripts/simulate_phones.py`),
and the phone in AR mode. Colour-only streams keep the keyframe memory answer, with no directions.

## How a position is made

At question time, after ranking ([26](26-memory.md)), for up to 5 of the best keyframes that have depth and a pose
([`basir/memory/locator.py`](../basir/memory/locator.py) `_place`):

1. **Mask.** SAM 2 segments the detected box. `WorkerPerception` keeps the last 64 masks (by JPEG hash and box), so the
   sighting picture reuses the same mask instead of running SAM again. If SAM fails, the central half of the box is used.
2. **Position** ([`basir/spatial/locate3d.py`](../basir/spatial/locate3d.py) `mask_position`). The mask is resized to the
   depth image (nearest neighbour), eroded by 3 px (the edge often reads the background), and every pixel with depth
   between 0.1 and 8 m is back-projected and moved to the world with the keyframe's pose. The **median** point is the
   object's position; fewer than 30 pixels with depth gives no position.
3. **Places.** `choose()` keeps the best sighting plus others more than **0.5 m** from it. Sightings in another world
   always count as another place. Without positions, keyframe memory's rule applies (at least 2 minutes apart).

Guidance ([29](29-guidance.md)) turns these one-off directions into live guidance to the object; smart querying
([30](30-smart-querying.md)) picks which one when several alike were seen.

## Worlds and the up axis

A position means something only inside its **world**: the frame its poses are in.

- A frame header may carry `up` (the world's up direction, default `[0, 1, 0]`, WebXR) and `world` (a name; default: the
  session itself). See [09](09-server-and-ui.md) and [02](02-geometry.md).
- The first posed keyframe of a session records both in the `memory_sessions` table (`MemoryStore.session_frame`).
- TUM fr1 sequences were all recorded under one motion-capture system, so `tum_world()` names them `tum-freiburg1`
  and their up axis is +z. Two TUM sessions therefore share positions, as two phone sessions will once the AprilTag
  home frame exists (PLAN R1).
- A WebXR phone session is its own world: its origin is wherever the phone started.

## Directions

[`basir/spatial/directions.py`](../basir/spatial/directions.py) `directions(target, T_world_cam, up)`:

- The camera's forward axis and the vector to the target are projected onto the floor plane (perpendicular to `up`).
  The signed angle between them is the **bearing** (positive = right), and the projected length is the **distance**.
  The **height** is measured along `up`. If the phone points straight down, the top of the image stands in for forward.
- `describe()` turns these into English: *straight ahead* (≤ 20°), *behind you* (≥ 160°), *right next to you*
  (< 0.4 m), *at about the height of your phone* (± 0.25 m), *lower / higher than your phone*, *near the floor*
  (≥ 0.9 m below the phone).
- The asker's pose comes from `IngestState.current_pose(device)`: the latest pose of the asking phone, or, for the
  Console, of the most recent posed device. It is ignored when older than 30 s. Directions are given only when that pose
  is in the **same world** as the sighting.
- Gemma receives `directions` with the sighting and says it first, in the question's language (prompt lines in English
  and Arabic). The phone card and the Ask tab show the text after "seen …".

## The 3D map marker

`AskServices.on_sighting` → `MapManager.add_marker()` for each live map whose device is in the sighting's world. The
viewers get `{"type": "marker", label, xyz, seen, at}`; `map.js` draws a sphere, a label (drawn on a canvas with
`fillText`, no HTML), and a dashed line from the phone. A map keeps the last 10 markers for 5 minutes, and a newly
opened page gets them in its `meta` message.

## Evaluation

`uv run python scripts/eval_spatial.py` (stop the Console first; same GPU):

1. **Ground truth** from [`eval/phase3/objects.yaml`](../eval/phase3/objects.yaml): 10 objects in fr1_room and
   fr1_desk, each with 2 hand-placed pixels on frames of the two sequences. The truth is the ground-truth depth there
   (5×5 median), back-projected with the ground-truth pose and averaged. The two views agree within 3–10 cm (the teddy
   bear: 25 cm, belly versus head). `--labels-only` writes an overlay per label to check them by eye.
2. Both sequences are fed through the real keyframe path ([`basir/memory/replay.py`](../basir/memory/replay.py)) into a
   throwaway database `basir_eval`.
3. Each object is asked for once; the best sighting's position is compared with the truth, and the bearing to it with
   the true bearing from 10 ground-truth poses of each sequence (objects closer than 0.5 m are not scored).
4. Metrics, overlays and `results.json` go to MLflow experiment **`phase3-spatial`**.

Result on 2026-12-07 (RTX 4060 8 GB, 58 keyframes):

| Metric | Result | Target |
|---|---|---|
| Objects placed | 10 / 10 | |
| Median position error | **11 cm** | < 30 cm |
| p90 position error | 40 cm | |
| Within 30 cm | 8 / 10 | |
| Bearings within ±30° | **100 %** of 191 (median error 1°) | ≥ 80 % |
| Query latency, cached models | 2.05 s median (detection + 5 masks); **0.63 s** after [28](28-latency.md) | < 2 s |
| Same query again (detections cached) | 0.04 s | |

The two misses: *telephone* (47 cm) — Grounding DINO boxed a blurred dark object at the back of the desk;
*cereal box* (40 cm) — it picked the blue OpenCV book cover. Both are detection errors, not geometry errors. The first query
after start takes about 38 s while Grounding DINO and SAM 2 load.

**Not built here:** the AprilTag home frame on the phone (until then each phone session is its own world), rebuilding
the voxel map from stored keyframes after a restart, and an Airflow DAG for this evaluation (the Airflow container has
no GPU and cannot reach the memory database at 127.0.0.1; run the script on the host).
