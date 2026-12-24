# 26 Keyframe memory: "where is my mouse?"

Basir remembers what the phone's camera saw and answers "where is …?" with **when** it last saw the object and
**the picture**, with the object outlined. This is keyframe memory, L1 temporal memory. It finds the object in a frame,
not yet in 3D.

```
stream (every frame) ─► CandidateGate ─► queue ─► SigLIP 2 image embedding ─► Novelty ─► pgvector + JPEG on disk
                        rate, move/turn,          (GPU worker, batches of 8)  cos < 0.92   keyframes table
                        blur

"where is my mouse?" ─► Gemma 4 ─► find_object(phrase, phrase_en)
    ─► SigLIP 2 text embedding ─► top 20 keyframes (HNSW cosine) ─► Grounding DINO on those, "mouse" (cached)
    ─► score = 0.4·similarity + 0.4·detection + 0.2·recency ─► best sighting + up to 2 older ones
    ─► "seen 3 minutes ago" spoken, and a signed image link ─► SAM 2 mask drawn on the keyframe ─► phone / Ask tab
```

Nothing is detected while streaming. Objects are looked for only when someone asks, so any phrase works and the
GPU does no detection on frames nobody asks about. Each detection is cached per keyframe and phrase, so asking again
is instant.

## 1. Which frames become keyframes

`basir/memory/gate.py`, called from the phone ingest for every frame (`basir/api/ingest.py`):

- **Rate.** Colour only (no AR pose): one candidate per `KEYFRAME_INTERVAL_S` (1 s). With an AR pose: when the
  camera moved 15 cm or turned 10° (the live map's `KeyframeGate`). Never more than 2 per second per phone.
- **Blur.** Sharpness is the variance of the Laplacian of a 160 px grey copy. Its scale depends on the scene and the
  camera: TUM fr1_room has a median of about 1700, and a realme colour stream about 400. So a frame is dropped when it
  scores under **half the median of that phone's last 15 measured frames**, or under the absolute floor
  `KEYFRAME_BLUR_MIN` (60, a frame of nothing). On fr1_room this drops about 6 % of frames, the visibly smeared ones.
- **Novelty.** After embedding, a candidate is stored only if its cosine to that phone's last stored keyframe is
  below `KEYFRAME_NOVELTY_MAX` (0.92). A phone lying still stores nothing new.

Measured: fr1_room (1352 frames over 45 s) → 85 candidates → **46 keyframes**.

Metrics: `basir_keyframes_candidates_total{device}`, `basir_keyframes_stored_total{outcome}` (stored, similar,
dropped, error) and `basir_keyframes`.

## 2. Where they are stored

- **Postgres with pgvector**, database `basir` on the stack's Postgres (:15433). The image is
  `basir/postgres:17.10-pgvector0.8.7`, built from `Docker/postgres/Dockerfile`: the Alpine image plus pgvector built
  from a pinned commit. It must stay Alpine: the existing volume's databases use musl's `en_US.utf8` collation, and a
  Debian (glibc) pgvector image would silently corrupt their text indexes.
- `basir/memory/schema.sql`, applied on every Console start:
  - `keyframes`: id, device, session, time, the JPEG path, the AR pose and intrinsics, and the depth PNG path when
    present (for spatial memory), size, and `embedding vector(768)` with an HNSW cosine index.
  - `detections`: a cache of Grounding DINO boxes per (keyframe, phrase, model). A miss is cached as `[]`. Deleting
    a keyframe deletes its rows.
- **Files**: `KEYFRAME_DIR` (default `~/.local/share/basir/keyframes`, on the laptop's own disk, not the USB drive),
  as `<session>/<time>.jpg`. Sessions are named `phone_<device>_<connection start>`, like recordings.
- The Devices tab has a **Memory** panel: keyframes per session, the latest thumbnails, and **Forget**, which
  deletes a session's rows and files.

### Starting clean (`scripts/forget.py`, 2026-12-09)

Stop the Console, then:
- `uv run python scripts/forget.py` shows what would go: rows in `keyframes`, `detections`, `memory_sessions`,
  `objects` and `object_sightings`, plus the files and MB under the keyframe folder;
- `--yes` empties those tables in one transaction and deletes every file inside the keyframe folder (pictures,
  depth, catalogue thumbnails). This cannot be undone.

It refuses while the Console answers on port 18000. Recordings, the depth cache, phone calibration, pairing and MLflow
are kept. First run, 2026-12-09: 2,189 keyframes, 3,898 objects, 741 sightings, 1,140 detections, 155 sessions and
8,209 files (332 MB) deleted.

## 3. Answering

`basir/memory/locator.py`, `MemoryLocator.find(phrase, since_minutes, phrase_en)`:

1. Embed the question with SigLIP 2's text tower. It is multilingual, so «الماوس» and "mouse" both work.
2. Take the 20 nearest keyframes from pgvector (`LOCATE_TOP_K`), optionally only the last N minutes.
3. Run Grounding DINO on them with the **English** name. Grounding DINO reads only English, so `find_object` has a
   required `phrase_en` argument, which Gemma fills in for Arabic questions. Results are cached.
4. Score each frame: 0.4 × similarity (rescaled over the 20, over a range of at least 0.05) + 0.4 × the detection
   score + 0.2 × recency (e^(−age / 1 h)). A frame counts only if the detector scores it at least `LOCATE_DET_MIN`
   (0.35). If none does, the answer is **not found**: the best wrong frame is never shown.
5. Return the best sighting and up to 2 older ones at least 2 minutes apart from it.

The tool's answer to Gemma holds how long ago, which phone and the scores, but no ids or boxes. The prompt tells
Gemma to say when it was seen and that the picture is on screen, and never to name a room or place the tool did not
give.

**The picture.** After a found answer, the Ask session sends `{"type": "sighting", "phrase", "seen", "seen_s_ago",
"device", "keyframe_id", "image"}`. `image` is a signed link (`/memory/sighting.jpg?…`, HMAC with a key that lives as
long as the Console, valid 24 h), served by the Console and the phone listener, so the phone needs no token in the URL
and nobody can list keyframes. Signing the link starts the render in the background: SAM 2 cuts the object out with
the box as its prompt, and the mask and box are drawn on the keyframe. By the time the phone fetches it, it's ready.
The phone shows it above the captions (tap it to enlarge), and the Console's Ask tab shows it under the answer.
`POST /api/ask` returns it in `sightings`.

## 4. Models and GPU memory

All three run in the GPU worker process (`basir/memory/models.py`, `PERCEPTION_MODEL=siglip`; tests use `stub`),
loaded through `transformers` at pinned revisions:

| Model | Use | Loaded | VRAM (allocated) |
|---|---|---|---|
| `google/siglip2-base-patch16-256` | image and text embeddings, 768-d | at start, fp16 | 0.77 GB |
| `IDEA-Research/grounding-dino-tiny` | open-vocabulary boxes | at start (warmed), bf16, frames at 480 px | 0.36 GB |
| `google/owlv2-base-patch16-ensemble` | the catalogue scan only: 80 nouns in one pass ([37](37-detector-benchmark.md)) | at start (warmed), bf16 | 0.32 GB |
| `facebook/sam2.1-hiera-tiny` | mask from a box | at start (warmed) | 0.13 GB |

Since 2026-12-07 Grounding DINO and SAM 2 are loaded and run once when the worker starts, and stay resident
(`MEMORY_IDLE_UNLOAD_S=0`): loading them at the first question cost ~20 s, again after every 10 idle minutes
([28](28-latency.md)). Peak with all three: **1.64 GB allocated** (1.88 GB with OWLv2 for the scan since 2026-12-09, so about 7.6 of 8 GB in all), and the
worker process takes 1.9 GB. With Gemma (4.1 GB) and Whisper (1.2 GB) the GPU sits at **7.35 of 8 GB**.

That leaves no room for anything else. **Ollama must not hold models** while Basir runs: it reloads them on every
request from another app (notebookllm-minus), and then the detector fails with CUDA out of memory. Stop it with
`sudo systemctl stop ollama` while using Basir.

Grounding DINO runs in bfloat16 (half the memory of fp32, and without fp16's overflow in its deformable attention)
and at the keyframe's own 480 px instead of the processor's 800 px default, which only upscaled and doubled the
attention memory.

## 5. Measured (RTX 4060 laptop, fr1_room, 46 keyframes)

| Step | Time |
|---|---|
| Text embedding | 2–12 ms |
| Top 20 from pgvector | under 70 ms (0 ms warm) |
| Grounding DINO, 20 frames, first question ever (loads the model; now done at start) | 12 s |
| Grounding DINO, 20 frames, a new phrase | 1.45–1.55 s |
| The same phrase again (cached) | 0.2 s |
| SAM 2 mask, first (loads) / then | 9.5 s / 0.12 s |
| Typed question to the full answer text, Gemma included (`POST /api/ask`) | 0.9–3.2 s |

Results on fr1_room: computer monitor (0.91), keyboard (0.79), teddy bear (0.94), chair (0.79) and water bottle
(0.91) found; elephant **not found**. In Arabic, «وين الدبدوب؟» found the teddy bear.

## 6. Try it

```
scripts/stack.sh up --voice                      # Postgres with pgvector, speech (Gemma: add --local-llm)
uv run python scripts/remember.py fr1/room --ask "computer monitor" --ask chair   # replay a dataset into memory
uv run python scripts/serve.py                   # then ask on the phone or in the Ask tab
```

`scripts/remember.py` feeds a recorded sequence (a TUM preset or a phone recording, colour only works) through the
same gate, embedding and store as a live stream, spreads it over the last minutes (`--ago` moves it back), and can
query it. Stop the Console first: both load the models on the same GPU.

Tests: `tests/test_memory.py` (gate, novelty, ranking, locator with fakes, links, overlay, worker protocol),
`tests/test_memory_store.py` (`pg` marker: a throwaway `basir_test` database), and `tests/test_memory_gpu.py` (`gpu`
marker, deselected by default: the real models on fr1_room).

## Not yet

- The formal evaluation: 30 labelled queries over 3 recorded sessions, Recall@3, as an Airflow DAG (PLAN §7).
- Retention: keyframes are kept until a session is forgotten from the Devices tab.
- Small objects that never reach the top 20 (Small objects: tile embeddings, larger k).

## Why image embeddings, not Gemma captions (measured 2026-12-06)

Instead of embedding keyframe images, we could ask Gemma 4 to describe each keyframe and embed
the text. We measured that on 8 TUM frames (4 from `fr1_desk`, 4 from `fr1_room`) with Gemma 4
E4B Q4_0 on llama.cpp on the RTX 4060:

| Prompt | Time per frame | Output |
|---|---|---|
| One-sentence caption | 0.60 s (0.37 s with 2 parallel slots) | about 25 tokens at 60 tokens/s |
| Inventory of every object with colour and place | 4.5 s | 130–300 tokens; 5 of 8 hit the 300-token cap |

Each image costs only about 140–185 prompt tokens, so the vision encoder sees a small,
low-detail image. What the captions missed:

- In the room frame, the **small plastic bottle** beside the red letter trays was never named
  ("Object on shelf: white"). That is exactly the kind of "where is my water bottle?" object
  Basir is for. The bear's chair became a "table".
- In the desk frame (motion-blurred), the laptop became a "keyboard", and the small red object
  and the disc were not mentioned.

A caption holds only what the model chose to say. Whatever it leaves out can never be found by
text search. An image embedding keeps the whole frame, and Grounding DINO then looks for the
asked-for object explicitly. Speed points the same way: at 2 keyframes/s per phone, inventory
captions cannot keep up, and they would hold the llama.cpp slots that Ask needs.

**Decision:**
- Keep SigLIP 2 image embeddings as the index.
- Gemma captions can come later as background enrichment of stored keyframes, when the
  GPU is idle, for keyword and hybrid search ("the mug I had this morning").
- Add a **sharpness check** to the keyframe filter (built: see [the gate](#1-which-frames-become-keyframes)).
  Blur ruined one of the 8 sampled frames.
