# 41. People, and memory that lasts one session

2026-12-13. Basir now remembers people as well as objects. You introduce someone ("this is Ahmed, my brother"), or
Basir notices a face it doesn't know and asks who it is; then it asks for their details. People **and** the objects
seen are kept only for one phone session and erased when it ends. The Console has a People tab, and every person
and every object has a Remove button.

## Using it on the phone

- **Introduce someone:** point the camera at their face and say "this is Ahmed" or «ده أحمد، أخويا». Basir
  remembers the face and asks, one short question at a time, who they are to you and anything to remember about
  them. "No" or "skip" stops the questions.
- **Basir asks:** when a face it doesn't know stays near and in view for 3 s (`PEOPLE_ASK_AFTER_S`), Basir says once
  "I don't know this person. Who is it?". Answer with a name, or say "skip" and it won't ask about that face again
  this session. It never asks while it is answering or guiding you.
- **Announcements:** when someone you introduced comes into view, Basir says "Your brother Ahmed is in front of you"
  and the phone buzzes. It says it again only after they've been out of view for 2 min
  (`PEOPLE_ANNOUNCE_COOLDOWN_S`).
- **Ask about people:**
  - "Who is here?" or «مين ده؟»
  - "Where is Ahmed?": when they were last seen, with directions when the frame had depth and a pose.
  - "Forget Ahmed" or «انسى أحمد».
- **On screen:** the names of the people in view show as chips above the captions, with "someone new" for faces not
  introduced.
- **Settings → This session → End session and forget:** erases this session's people and objects now. The camera
  keeps streaming into a new session.

## How long things are kept

A *phone session* starts when the phone connects. It ends when the phone has been gone for 2 min
(`SESSION_END_GRACE_S`), or when you press End session.

| | while the session lives | when it ends |
| --- | --- | --- |
| People (names, relations, notes, face embeddings, thumbnails) | kept, used to recognise | **erased** |
| Objects and their sightings (Objects tab, "where is …") | kept | **erased**; the catalogue never re-scans the session |
| Unknown faces | in memory only, never stored | gone |
| Keyframes (pictures, embeddings, depth) | kept | **kept**, with faces blurred (`BLUR_FACES`) |
| Recordings (Record, guided walks) | written | kept: you started them |

- **Reconnects:** a reconnect within the grace period, after a Wi-Fi drop or a page reload, continues the same
  session.
  - Its keyframes go to a part `<session>.c<n>`, with a new world, as after an AR restart.
  - People, objects and questions carry on.
- **Console restarts:** a Console restart ends every phone session. Nothing is live at start, so the start-up sweep
  erases what an earlier run left open.

## How it works

```
phone frame (with geometry) ─► PeopleService.offer   ≤ PEOPLE_CHECK_HZ (2/s) per phone, one check at a time
   GPU worker "faces" (LIVE priority): SCRFD boxes + 5 landmarks → aligned 112×112 → ArcFace 512-d
   each face vs the session's people (cosine ≥ FACE_MATCH, 0.40)
     known   → last seen, position (depth at the face centre + pose), more views kept (≤ 8, not near-duplicates)
               → "… is in front of you" (once per appearance)
     unknown → an in-memory cluster → near (≥ 60 px) and in view 3 s → "Who is it?" once
   → {"type": "people", "faces": [{box, name}]} on the phone's Ask socket
```

- **Face model:** InsightFace `buffalo_l`.
  - The SCRFD-10G detector takes about 9 ms a frame; the ArcFace R50 embedding takes about 5 ms a face; together
    they use about 0.2 GB of GPU memory on the RTX 4060.
  - It runs in PyTorch inside the GPU worker: `onnx2torch` converts the ONNX files at load time, so no second CUDA
    runtime is loaded.
  - It loads on the first face request (`basir/people/faces.py`, `PerceptionModel.faces`).
- **Ask tools** (`basir/ask/tools.py`, `PEOPLE_TOOLS`):
  - `introduce_person`, `update_person`, `who_is_here`, `find_person`, `forget_person` and `skip_person`.
  - They are offered only to a phone's session; the Console's Ask has no camera.
  - People questions and introductions make the first LLM round call a tool, like where-questions do.
  - After Basir asked who someone is, the next question gets a hint, so a bare "Sara" is taken as the answer.
  - The people instructions are appended to the system prompt in code (`PEOPLE_PROMPT`). A Langfuse production
    version that predates them still gets them.
- **Store** (`basir/memory/schema.sql`):
  - `people` and `person_faces` (`vector(512)`), keyed by the session root.
  - `ended_sessions`, which `clear_objects` respects.
  - `MemoryStore.erase_session_memory(root)` removes the session's people, the objects in worlds only that session
    used, their sightings and thumbnails, and marks its keyframes scanned.
- **Lifetime** (`basir/people/lifetime.py`):
  - `SessionLifetime.begin` is called at connect and returns `<root>` or `<root>.c<n>`.
  - `disconnected` starts the grace timer, `end_now` handles End session, and `sweep` runs at start.
- **Console:**
  - **People tab:** a card per person (face, name, relation, notes, last seen, session), with **Edit**
    (`POST /api/people/{id}`) and **Remove** (`DELETE /api/people/{id}`).
  - **Objects tab:** each card has **Remove** (`DELETE /api/objects/{id}`). It deletes the object, its thumbnail
    and its sightings within `CATALOGUE_MERGE_M`. The object comes back only if the camera sees it again.

## Installing the face model

The weights are InsightFace's and are for **non-commercial research only**. Basir does not download them by itself:

```bash
mkdir -p ~/.cache/basir/faces && cd /tmp
curl -LO https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip   # 289 MB
unzip -o buffalo_l.zip det_10g.onnx w600k_r50.onnx -d ~/.cache/basir/faces && rm buffalo_l.zip
sha256sum ~/.cache/basir/faces/*.onnx
# 5838f7fe053675b1c7a08b633df49e7af5495cee0493c7dcf6697200b85b5b91  det_10g.onnx
# 4c06341c33c2ca1f86781dab0e829f88ad5b64be9fba56e56bc9ebdefc619e43  w600k_r50.onnx
```

The worker checks both checksums before loading. Without the files, people are off: the Console logs why, the People
tab says so, faces aren't blurred, and everything else works as before.

## Settings

| Setting | Default | What it does |
| --- | --- | --- |
| `PEOPLE` | `true` | Recognise people you introduce (needs the face model) |
| `FACE_MODEL_DIR` | `~/.cache/basir/faces` | Where `det_10g.onnx` and `w600k_r50.onnx` are |
| `FACE_MATCH` | `0.40` | Cosine at which two faces are the same person |
| `PEOPLE_CHECK_HZ` | `2` | Face checks a second per streaming phone |
| `PEOPLE_ASK_AFTER_S` | `3` | An unknown face in view this long: Basir asks once (`0` = never asks) |
| `PEOPLE_ANNOUNCE_COOLDOWN_S` | `120` | Out of view at least this long before being announced again |
| `SESSION_END_GRACE_S` | `120` | A phone gone this long has ended its session |
| `BLUR_FACES` | `true` | Blur faces in stored keyframe pictures |

## Limits and next steps

- **Follow-up ([42](42-front-camera-and-unsure-objects.md)):** the front camera for faces, the phone owner's face
  (never asked about), and objects Basir is not sure about.

- **`FACE_MATCH`:** 0.40 is ArcFace's usual operating point, not measured on Basir's own frames yet. Phone frames
  are small and often blurred. The next step is a pairs evaluation (true matches at a 1 % false-match rate) on a
  public face set and on a recorded walk.
- **Faces only:** someone seen from behind isn't recognised.
- **Spoken lines:** announcements and the "who is it?" question go through the Ask socket. Without the speech
  service they show and buzz but aren't spoken.
- **Privacy:** Langfuse traces of a turn that introduced someone contain their name and notes. Traces are
  self-hosted, but they outlive the session. Trimming them is a follow-up.
