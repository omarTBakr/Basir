# 33 The Objects tab and the Guide me tab

Both tabs were greyed placeholders. They now use the keyframe memory: a background catalogue of what is in the home,
and a way to send a phone to any of it from the Console.

## The catalogue (`basir/memory/catalogue.py`)

- **What it looks for:** `basir/memory/catalogue_nouns.yaml`, 80 household nouns (keys, wallet, glasses, mug,
  charger, remote control, …), sent to OWLv2 base in one pass (since 2026-12-09; Grounding DINO before, in prompts of 16 nouns). The
  detector benchmark ([37](37-detector-benchmark.md)) found it finds about 2.5× as many objects as Grounding DINO
  tiny did on the scan, in ~70 ms instead of 470 ms; questions and guidance keep Grounding DINO. A new worker
  request, `detect_nouns`, returns each box with the noun it matched.
- **When:** only while the GPU is idle.
  - Requests run as the new lowest priority `IDLE` (after questions, guidance, estimation, live frames and keyframes).
  - Each scan also waits until no other request has run for `CATALOGUE_IDLE_S` (the worker's `idle_for()`), so it
    never delays an answer.
- **Each keyframe once, oldest first** (`keyframes.catalogued_at`):
  - boxes under `CATALOGUE_MIN_SCORE` are dropped, and the same label boxed twice over one spot is kept once;
  - each box is placed in 3D from the central half of the box, the keyframe's depth and pose, and its session's
    relocalisation transform ([32](32-colour-only.md)).
- **Merging into objects** (table `objects`):
  - same label, same world, within `CATALOGUE_MERGE_M` (0.5 m) → one object;
  - its position is the running mean, and sightings and last seen are updated;
  - a better-scored view becomes the best view and gets a new SAM 2 mask thumbnail (outside the mask dimmed);
  - a box from a keyframe without depth or pose joins the one unplaced object of that label in that world.
- **Metrics:** `basir_catalogue_keyframes_total`, `basir_catalogue_objects`, `basir_worker_*{caller="idle"}`.

## Remembered while exploring (2026-12-09)

**Why:** the user asked that an object found once be remembered with its place, so a later question can compare
that place with where they stand.

- **Recording.** A streaming phone keeps the GPU busy, so the idle scan used to wait until it stopped. Now, while
  keyframes arrive, the catalogue scans the newest one every `CATALOGUE_EXPLORE_S` (2 s), as `KEYFRAME` priority.
- **The sightings table.** Every placed box is also stored in `object_sightings`:
  - label, score, keyframe, box and time;
  - the position **in the session's own coordinates**. Its world and `t_world_session` are applied when it is
    read, so a tracking segment that merges back later still lands in the right place.
- **Answering.** "Where is my X" first looks for sightings in the **phone's current world**:
  - labels are matched from the noun list (every word of the label in the question: "my car keys" → `keys`), plus
    the question's own phrase;
  - only sightings newer than `REMEMBER_MAX_AGE_S` (6 h) count;
  - the answer gives the newest sighting of up to three places, each with direction and distance from where the
    phone is now ("seen 3 minutes ago, about 80° to your right"), and guidance starts;
  - the keyframe search runs as before when there is no such sighting, no current pose, or the question describes
    the object (colour, near something).
- **Every identification stores a position** (2026-12-09). Besides the scan, when a question's keyframe search
  finds the object, its placed point is stored too (`source = search`, label from the noun list, else the
  question's English phrase). The next question answers from it with directions.
- **Same session only** (the user's choice). Each phone session has its own coordinates, and a colour-only phone
  cannot line up today's with yesterday's, so only sightings of the current session (and its merged segments) are
  compared with where the phone is. If this session has neither a sighting nor a keyframe hit, the newest sighting
  from one of **this phone's earlier sessions** is told in words: "last seen 2 hours ago, in an earlier session…
  look around". Its picture is shown, but with no position, no direction and no guidance. Once the camera sees the
  object again, the scan stores it in this session, and the next question points to it.
- **Tracking drops** (2026-12-09). With chained segments ([32](32-colour-only.md)) the whole session is one world,
  so a sighting from before a drop is pointed to after it. A sighting in a world the phone is not in (chaining off,
  or a relocalised session) is told in words like an earlier session's ("…in this session, but the phone lost track
  of its position since then…"), and a keyframe-search hit that cannot be pointed to says why in its message.
- **Rough and lost** (2026-12-10). A direction that crosses a tracking drop not yet merged back is given with
  "rough: … this may be off" (`Sighting.rough`). A phone whose tracking is lost gets no direction at all, and hears
  that it should move the phone slowly first. A `find_object` call that names no object ("get-to", which Gemma once
  sent for "how do I get to it?") is refused before any search ([32](32-colour-only.md)).
- **Guidance corrects it.**
  - "Found it" (camera-confirmed) adds a sighting with `source = guidance`.
  - "It may have moved" marks the sightings within 0.75 m of the empty spot `stale`, so the next question searches
    again.
- **Measured** (the realme recording streamed through the Console): sightings arrived while streaming (cabinet,
  television, desk, chair, …). "Where is the television?" answered from memory with a direction, without a keyframe
  search. A question asked before the segment merged back still went to the full search.

## Objects tab (`/objects`)

- **Cards:** thumbnail, label, world, "seen 12 min ago", sightings, **Guide me** (placed objects only) and
  **Remove** (`DELETE /api/objects/{id}`: the object, its thumbnail and its sightings within `CATALOGUE_MERGE_M`; it
  comes back only if the camera sees it again, 2026-12-13).
- **Filters:** label and world. The cards refresh every 5 s, with a count of keyframes still to scan.
- **JSON:** `GET /api/objects?world=&label=`.
- **Thumbnails:** `GET /objects/{id}/thumb.jpg`.
- **Reset:** `POST /api/objects/clear` forgets the catalogue and scans everything again (after editing the noun list),
  except the keyframes of ended phone sessions.
- **Lifetime (2026-12-13):** a phone session's objects are erased when the session ends
  ([41](41-people-and-session-lifetime.md)).
- **Named by you ([42](42-front-camera-and-unsure-objects.md)):** objects you named after Basir asked show your
  name; Clear keeps them.

## Guide me tab (`/guide`)

- **Controls:** pick a streaming phone and an object (from the catalogue, or a typed label: the most recently seen
  object of that label in the phone's world), then Start, Re-plan or Stop.
- **Live view:** the spoken line, the distance, the state and the distance along the path. A top-down drawing shows
  the phone and the way it points, the floor path and the object (1 grid square = 1 m).
- **The phone hears and sees the guidance** when its Ask socket is open (the guidance view of
  [32](32-colour-only.md)); otherwise only the Console shows it.
- **Refused:** a phone without a current pose, an object in another world, or an object without a position.
- **API:** `POST /api/guide {device, object_id | phrase}`, `POST /api/guide/stop {device}`,
  `POST /api/guide/replan {device}`, `GET /api/guide/{device}`.

## Settings

| Setting | Default | Meaning |
|---|---|---|
| `CATALOGUE` | `true` | Run the background scan |
| `CATALOGUE_CHUNK` | `128` | Nouns per OWLv2 pass |
| `CATALOGUE_MIN_SCORE` | `0.25` | OWLv2 score a catalogue box needs (same wrong-box rate as Grounding DINO at 0.35, 2.4× the objects) |
| `CATALOGUE_MERGE_M` | `0.5` | Same label and world this close: one object |
| `CATALOGUE_IDLE_S` | `0.5` | Quiet time on the GPU worker before each scan |
| `CATALOGUE_EXPLORE_S` | `2.0` | While a phone streams, scan its newest keyframe this often (0 = only when idle) |
| `REMEMBER_MAX_AGE_S` | `21600` | A where-question answers from a sighting this recent before searching (0 = never) |

## Not done yet

- Remembered answers use the noun list's labels; an object outside the list is remembered only once guidance has
  found it.
- Catalogue recall and position error against the spatial memory labels have not been measured.
