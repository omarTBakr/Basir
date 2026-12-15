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

## Settings

| Setting | Default | |
| --- | --- | --- |
| `HOME_FROM_SCAN` | `true` | Sessions join a scanned room even with `SEPARATE_SESSIONS` on; only a scan makes the home world then |
| `HOME_WORLD` | `home` | The world the scan is stored in |

## Not measured yet

There are no live numbers yet. They come from the first scan with the realme:
- build time;
- keyframes and objects kept;
- how fast a new session joins;
- the direction error to scanned objects.
