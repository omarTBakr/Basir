# 57 The room scan: walk the room once, keep it as home

## Why

Four realme walks (2026-12-14/15) showed the live colour-only map has reached its limit. Tracking restarts every
minute or two, and every frame's depth is guessed separately, so the pieces never line up: the walls come out doubled
and fanned. The after-walk VGGT rebuild ([54](54-map-rebuild.md)) of the same walk had 9.5 % free-space violations,
against 51 % for the live map, and its walls were single and straight.

So the room is now **scanned once and kept**. One slow walk is rebuilt with VGGT and stored as the home room, and the
objects in it are found and placed in that rebuilt 3D room. Later sessions only find where the phone is in it.

## The flow

1. **On the phone:** Settings → **Scan the room** → **Start scanning**. This starts the camera itself if it is not
   running yet, and closes Settings. The laptop records the walk as
   `datasets/phone_<device>_<time>` with `walk = "scan"` in `session.json`. A **Done scanning** button sits over the
   camera.
2. **Done** (or **Stop**, or the phone gone for more than 60 s without coming back to the scan: every end of a scan
   builds, with nothing to press on the laptop):
   - the recording stops;
   - with fewer than 60 frames nothing is built ("too short");
   - otherwise the phone is told how long the build takes (about 2 min + 1 min per 285 frames) and the stream
     closes. The build takes the GPU, and phones get 1013 "try again in a few minutes" until it ends.
3. **The build:** `scripts/run_pipeline.py map_rebuild --phone <folder> --home` runs through `GpuHandover`, which
   stops Gemma and the worker and then starts them again.
   - The steps are check_env → rebuild → gate (≤ 25 % violations) → **home**.
   - The MLflow run is named `home-<recording>`, and the 3D map tab lists it under Saved run.
4. **The home step** (`basir/rebuild/home.py`, `store_home`):
   - **Keyframes:** one per 0.3 m moved or 15° turned along the rebuilt path. They go into the memory as session
     `scan_<device>_<time>` in the world `HOME_WORLD` (`home`). Each one has:
     - its rebuilt pose and the VGGT metric depth (resized to the frame, 16-bit mm);
     - the intrinsics scaled to the frame;
     - its SigLIP 2 embedding;
     - up = +Y.
   - **Sessions that had joined the old home** go back to their own world. Their transform was measured against
     the old scan's origin.
   - **Objects:** the home world's catalogue objects are cleared (objects a person taught stay). The catalogue's
     own scan then runs on every home keyframe in the rebuild's process: OWLv2 over the catalogue nouns, with each
     box placed in 3D from the rebuilt depth and pose. Its sightings are marked `source = 'scan'`.
   - **One-view things are dropped:** sightings of one label within 0.3 m of each other (chained) are one thing. A
     thing seen from fewer than 2 home keyframes is deleted, because one-frame detections are where the false ones
     are.
   - **The previous scan** (its keyframes and, by cascade, its sightings) is deleted only once the new one is stored.
5. **Progress, all the way through:**
   - The build writes `outputs/rebuild/progress.json` at every step: depth per 10 frames, every VGGT chunk, every
     home keyframe and every object pass (`basir/rebuild/progress.py`).
   - The percentage weighs each stage by its share of a typical build, and the time left is the time so far scaled
     by what is left.
   - The Console shows it as a banner with a bar over every page (`/partials/build`, every 3 s), for example "Building
     the scanned room: 46 %. Building the 3D room (31 of 88), about 5 minutes left." It stays 10 minutes after the
     end with the result ("The room is ready: 40 views and 7 things found in it") or why it failed.
   - The phone's page shows the same line and bar (`GET /build`, every 3 s) and says "The room is ready" when done,
     with a button to start the camera again.
6. **The scan's faces are blurred** once the worker is back ([48](48-session-privacy-and-restart.md)). The build
   reads the frames first.

## Joining it

With `HOME_FROM_SCAN=true` (the default), colour-only sessions get the `Relocaliser` even with `SEPARATE_SESSIONS` on.
- It is built with `claim = false`: with no scan yet, nothing joins and no session claims the home world. With
  `SEPARATE_SESSIONS=false`, sessions still claim home as before.
- Once a live frame matches a home keyframe (SigLIP nearest views, then `locate_in_view` PnP against the stored
  depth), the session's poses, keyframes and sightings are in home coordinates.
- The phone's directions then point into the scanned room.

## Asking

`MemoryLocator(home_scan=True)` answers "where is my X?" from:
1. this session's own sightings, newest first;
2. the scan's sightings in the phone's current world, whatever their age.

A place seen again live therefore comes first. Session end still erases people and the session's own sightings. The
scan's sightings belong to the `scan_` session, which is never a phone session, so they stay.

## The Console

The Objects tab names the current scan and has **Forget the home scan** (`POST /api/home_scan/forget`). It deletes
the scan's keyframes and sightings and the home world's catalogue objects, and detaches the sessions that had joined
it.

## Phone and laptop in step

- **Done** sits on the camera view while a scan runs. Done, Stop, or the phone gone for more than 60 s all start
  the build.
- **Nothing streams over a build.** The phone port refuses new streams with 1013 "building the room" while the
  Console builds, and `scan` or `record on` are refused. The phone shows the build's progress (`GET /build`)
  instead of reconnecting, also after a page reload. When the build ends it says so and offers Start camera.
- The first live scan (2026-12-15) showed why: the flag was read from the phone app, not the Console. The phone
  came back 40 s into the build and recorded into a stopped worker.

## Depth calibration: once per phone, required

A colour-only phone guesses depth (Depth Anything V2). Its scale is off by 15–25 % until it is measured against a
wall at a known distance.
- **Required now.** A phone with no saved scale is tracked, because calibration measures through the tracker, but
  nothing it streams is kept: no keyframes, no live map, no sightings. Scan and record are refused with
  "calibrate first".
- On stream start the phone asks `calibration_status`. If `required`, a full-screen card covers the camera
  (distance, Measure, progress; no skip).
- **Kept.** The scale is saved under the device id in `depth_scales.json` (git-ignored). The estimator applies it
  and starts keeping frames at once; it is never asked again. Clearing the browser's data makes a new device id,
  which is asked once more.
- The Devices tab shows each phone's scale, the distance and when it was measured, with **Calibrate again**
  (`POST /api/devices/{id}/calibration/forget`).

## Watching it build

- The chunks are joined as VGGT returns them (`ChunkJoiner`). Each placed frame's confident depth goes into a
  preview cloud in metres and upright with what is known so far, thinned to 5 cm.
- About every 10 s the preview is written to `outputs/rebuild/preview.npz`, with a revision number in
  `progress.json`. The finished cloud replaces it before the solid room is made.
- The banner has **Watch it build**: the 3D map's **Building** view (`/map?source=building`) polls
  `/api/rebuild/progress` and reloads `/api/rebuild/preview` when the revision changes, keeping the user's view.
  When the build passes it opens the saved run. The banner then offers **Open the room in 3D** (`/map?run=<id>`).
- Early chunks can shift a little when the final scale and up are fitted.

## The solid room (mesh)

The build's cloud is points. A **solid** room is a triangle mesh, made straight from the posed depth maps:
- each frame's metric depth (unsure pixels and depth edges dropped) is integrated into a truncated signed distance
  volume (TSDF): 2 cm voxels, 8 cm truncation, colour, Open3D's `VoxelBlockGrid` (the legacy
  `ScalableTSDFVolume` integrates nothing in the 0.20 wheel);
- marching cubes pulls out the surface;
- pieces under 1 % of the triangles are dropped, and the mesh is decimated to at most 400k triangles.

`mesh.ply` is logged on the run next to `cloud.ply` (metric `triangles`). The 3D map shows a saved room as
**Solid surface** or **Points**.

### Do images need a point cloud before a mesh?

No.
- **TSDF from depth (used here).** The build already has a metric depth map and a pose for every frame. Fusing those
  into a TSDF keeps what a cloud loses: the space between the camera and a surface is known to be empty. So a wall
  seen from many frames becomes one surface, not a thick smear. It takes seconds to a minute on the CPU.
- **Poisson reconstruction** (CloudCompare's mesh step) is for when only points exist, e.g. a LiDAR scan without
  its poses. It has to guess the inside and outside from normals.
- **Straight from images, no geometry step:** neural methods. NeRF or Gaussian splatting is trained per scene, and
  2DGS or SuGaR extracts the surface. That is 20–60 min per room on an 8 GB GPU, and they struggle with blank walls.
  An option for later, when photo-real views matter more than build time.

## Scan guidance: where to point next

`basir/scan/coverage.py` `ScanCoverage` follows a running scan from the phone's own sensors, so it keeps working
when tracking is lost:
- **headings:** 12 sectors of 30°, from the gyroscope's orientation around gravity, counted only while the camera
  looks roughly level and moves slowly;
- **floor and ceiling:** seen when the camera pitches 35° or more down or up;
- **places:** 0.5 m cells from tracked positions;
- **pace:** a turn above 60°/s or a walk above 0.6 m/s is called out.

The hint, most important first:
1. slow down;
2. turn back to where tracking was lost;
3. turn toward the nearest unseen heading (`turn_deg`, + = right);
4. the floor;
5. the ceiling;
6. walk into the room;
7. tap Done.

Coverage is 80 % headings and 20 % floor; Done lights up at 90 %.
- **Phone: no guidance while scanning.** Spoken hints went out of the phone's speaker while Ask's microphone was
  open, so they talked over Basir (second live scan). Now, while a scan records:
  - the phone gets only `{"type": "scan_progress", "covered", "ready"}` when it changes, shown silently ("73 %
    covered"), and Done lights up at 90 %;
  - the phone's own spoken warnings are held (their vibration stays);
  - a running guidance stops when the scan starts, and a guide request is refused ("scanning the room: guidance is
    off until it ends"), from the Console and from a found answer alike;
  - Ask stays on: Basir still answers.
- **Robot:** `GET /api/scan/{device}/hint` returns the same JSON. A mobile base turns by `turn_deg` and walks when
  `key` is `walk`. Only the driver is missing.

## An upright room

The second live scan (16:46) came out tilted: walls leaning, the floor off the grid. Two causes:
- **The wrong up.** `estimated.txt`'s last three columns are the tracker *world's* up, not the camera's. They
  agree only until the world changes: once the session joined the +Y-up home world, every frame read `0 1 0` (598
  of 658 frames), and the rebuild levelled most of the walk on that constant. `read_estimated` now takes each
  frame's up from `imu.txt` (the phone's gravity, camera axes), else the world's up turned into the camera by the
  tracker's pose. In the tracker's own world the frames' ups then agree within 2.8° (median), down from 10.6°.
- **Tilt drift between chunks.** Each chunk was joined to the walk with a free rotation, so small tilts added
  up.

What the build does now (`basir/rebuild/geometry.py`):
1. **Each chunk stands on its own gravity**: the mean of its frames' ups turned onto +Y. It is then joined by
   scale, shift and a turn about the vertical only (`umeyama_yaw`), refitted without the point pairs far off
   the first fit (`robust_fit`). The walk is upright from the first chunk and tilt cannot drift. A chunk whose
   frames disagree on up by more than 10° keeps the free join and is counted (`unlevelled_chunks`).
2. **On its floor** (`level_on_floor`): RANSAC on the lowest 30 % of the room finds the biggest plane within 15°
   of level that is wide (not a slice of a wall's foot) and has almost nothing under it. The room is laid flat on
   it at y = 0. No floor seen: gravity alone.
3. **Walls on the axes** (`square_to_walls`): the headings of near-level normals, folded into 0–90°, peak where
   the walls are; the room turns so that peak is on X.

The cloud, the mesh, the poses and the home world's objects all get the same turn. The report adds
`unlevelled_chunks`, `floor_tilt_deg` and `wall_yaw_deg`.

## A faster build

Where a chunk's time goes (24 frames, 518 × 686, the 8 GB laptop GPU): VGGT's aggregator 12.6 s, the depth head
1.6 s, the camera head 0.02 s. The attention already runs as one fused kernel, so the time is set by how many
frames are looked at. A bfloat16 depth head would save under 1 s, and it does not fit next to the speech model.

- **Fewer, sharper frames** (`select_frames`): at ~7 fps neighbouring frames repeat each other. A frame is kept
  once the tracker says the phone turned 4° or moved 8 cm since the last one kept (or its tracking segment
  changed). From each such run the sharpest frame (Laplacian variance) stands for it.
- **A preview at constant cost**: the preview keeps one point per 5 cm cell as frames come, instead of
  re-thinning the whole room after every chunk. That re-thinning is why chunks grew from 15 s to 18 s.
- **Timings** per part are in the report and on the MLflow run (`seconds_model`, `seconds_join`,
  `seconds_preview`, `seconds_fuse`, `seconds_mesh`).

The second live scan rebuilt offline (same 658 frames, no home step):

| | Before | Now |
| --- | --- | --- |
| Frames rebuilt | 658 (41 chunks) | 259 (16 chunks) |
| Build | 717 s | 266 s (model 247, join 1, preview 4, fuse 5, mesh 7) |
| Frames' up after the join (median spread) | 12.7° | 1.0° |
| Chunks not levelled | – | 0 |
| Free-space violations | 5.8 % | 3.0 % |
| Floor tilt left after gravity / wall turn | – | 4.1° / 31.1° |

Not wired in:
- **FastVGGT** (training-free token merging in VGGT's global attention): it reports its gains on hundreds of
  frames at once, and these chunks are 24.
- **A lower input size** (392 × 518, ~40 % fewer tokens): it costs detail.
- **Streaming models** (StreamVGGT, CUT3R): they could build during the walk, but the GPU is Gemma's then.

## Settings

| Setting | Default | |
| --- | --- | --- |
| `HOME_FROM_SCAN` | `true` | Sessions join a scanned room even with `SEPARATE_SESSIONS` on; only a scan makes the home world then |
| `HOME_WORLD` | `home` | The world the scan is stored in |
| `REQUIRE_CALIBRATION` | `true` | A colour-only phone must measure its depth scale once before anything it streams is kept |

## First live scan (realme, 2026-12-15)

- 604 frames recorded, 522 rebuilt in 9.5 min;
- 13 % free-space violations (gate 25 %);
- 3.09 metres per VGGT unit;
- 54 home keyframes and 354 sightings kept, 81 one-view sightings dropped.

Rebuilt again offline with the solid room (same scan, no home step):
- 33 chunks in 9.4 min, 34 preview revisions written while it ran;
- the mesh took 8.5 s on the CPU: 622k triangles, decimated to 400k; `mesh.ply` is 16 MB;
- the cloud: 539k points, 13.5 % violations, peak 5.36 GiB on the GPU.

Still to measure: how fast a new session joins, and the direction error to scanned objects.
