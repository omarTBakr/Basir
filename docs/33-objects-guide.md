# 33 The Objects tab and the Guide me tab (Phases 2 and 4 in the Console)

Both tabs were greyed placeholders. They now use the keyframe memory: a background catalogue of what is in the home,
and a way to send a phone to any of it from the Console.

## The catalogue (`basir/memory/catalogue.py`)

- **What it looks for:** `basir/memory/catalogue_nouns.yaml`, 80 household nouns (keys, wallet, glasses, mug,
  charger, remote control, …), sent to Grounding DINO in prompts of `CATALOGUE_CHUNK` (16) nouns. A new worker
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

## Objects tab (`/objects`)

- **Cards:** thumbnail, label, world, "seen 12 min ago", sightings, and **Guide me** (placed objects only).
- **Filters:** label and world. The cards refresh every 5 s, with a count of keyframes still to scan.
- **JSON:** `GET /api/objects?world=&label=`.
- **Thumbnails:** `GET /objects/{id}/thumb.jpg`.
- **Reset:** `POST /api/objects/clear` forgets the catalogue and scans everything again (after editing the noun list).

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
| `CATALOGUE_CHUNK` | `16` | Nouns per prompt |
| `CATALOGUE_MIN_SCORE` | `0.35` | Detector score a catalogue box needs |
| `CATALOGUE_MERGE_M` | `0.5` | Same label and world this close: one object |
| `CATALOGUE_IDLE_S` | `0.5` | Quiet time on the GPU worker before each scan |

## Not done yet

- The locator does not yet answer from the catalogue first (it still detects on the top keyframes).
- Catalogue recall and position error against the Phase 3 labels have not been measured.
