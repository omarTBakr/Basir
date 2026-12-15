# Setup and configuration

How to install Basir on a fresh machine, check that it can see the GPU, and configure it. Every setting the built features read is listed here.

## Prerequisites

| Need | Why |
|---|---|
| Linux | Developed and run on Fedora; the stack needs the native Docker Engine |
| [uv](https://docs.astral.sh/uv/) | Installs Python 3.12 (pinned in `.python-version`) and every dependency from `uv.lock` |
| NVIDIA GPU with a recent driver | The models run on CUDA; developed on an RTX 4060 Laptop (8 GB) |
| Docker Engine + NVIDIA Container Toolkit | Only for the [local stack](08-local-stack.md) |

## Install

```bash
uv sync                                    # everything, incl. torch with CUDA (several GB)
cp env/.env.example env/.env               # then adjust (see the table below)
uv run python scripts/check_env.py         # versions, CUDA check, resolved paths
uv run python scripts/check_env.py --langfuse   # also send one smoke trace to Langfuse
```

`uv sync` installs the runtime dependencies plus the `dev` group (DVC, pytest, ruff, SciPy for the geometry cross-checks). Every script is run as `uv run python scripts/<name>.py`, so nothing is installed outside the project's `.venv`.

**`check_env.py`** prints the Python and package versions (torch, numpy, opencv-python, open3d, pydantic, tqdm, mlflow, langfuse), runs a small fp16 matmul on CUDA, and shows the resolved device, datasets folder, MLflow store and whether Langfuse is on. It exits with 1 when CUDA is missing, or when `--langfuse` is given and the smoke trace can't be sent.

## How settings are resolved

All settings live in one pydantic model, `Settings`, in [`utilities/config.py`](../utilities/config.py). Code reads them through `get_settings()`, which caches one instance (call `get_settings.cache_clear()` to reload).

Precedence, lowest to highest:

```text
field default  <  env file  <  <FIELD> environment variable  <  BASIR_<FIELD> environment variable  <  keyword arguments
```

- **Env file.** `env/.env` (git-ignored), copied from `env/.env.example`. Set `ENV_FILE` to read a different file instead.
- **`BASIR_` prefix.** `BASIR_DEVICE=cpu` wins over `DEVICE=cuda`. Use it to pin generic names such as `DEVICE` that other tools may also set.
- **Names are case-insensitive**, and an **empty value means "unset"**: `DATA_DIR=` falls back to the default rather than to an empty path.
- **Keyword arguments** (`Settings(device="cpu")`) are for tests.

Only what the built features use is configurable. Each later feature adds its own settings when it's built.

## Every setting

| Setting | Default | Does what |
|---|---|---|
| `APP_ENV` | `development` | `development`, `staging` or `production`; also tags Langfuse traces |
| `DEVICE` | `auto` | `auto`, `cuda`, `cpu` or `mps`; `auto` picks CUDA, then MPS, then CPU |
| `DATA_DIR` | the project folder | Root for `datasets/`, `outputs/`, `mlflow.db` and `mlartifacts/`; a relative path starts at the project root |
| `MLFLOW_TRACKING_URI` | `sqlite:///<DATA_DIR>/mlflow.db` | Where runs are recorded; `http://127.0.0.1:15000` for the local stack. An `http://` URI also turns on the UI's run links |
| `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` | unset | Runtime tracing; off until **both** are set |
| `LANGFUSE_BASE_URL` | Langfuse Cloud | Langfuse server URL (`scripts/stack.sh up --langfuse` sets `http://127.0.0.1:13001`) |
| `AIRFLOW_URL` | `http://127.0.0.1:18080` | Airflow API server and UI that `run_pipeline.py` and the Console's Pipelines tab use |
| `AIRFLOW_USERNAME`, `AIRFLOW_PASSWORD` | `admin`, blank | Airflow user for the REST API; a blank password means `AIRFLOW_ADMIN_PASSWORD` from `env/stack.env` |
| `GRAFANA_URL` | `http://127.0.0.1:13000` | Grafana, embedded on the Dashboards page |
| `PROMETHEUS_URL` | `http://127.0.0.1:19090` | Prometheus of the local stack |
| `INGEST_QUEUE_SIZE` | `2` | Frames kept per phone before the oldest is dropped (≥ 1) |
| `BATCH_MAX_SIZE` | `8` | Most frames per GPU micro-batch (≥ 1) |
| `BATCH_MAX_WAIT_MS` | `20` | Longest wait after a batch's first frame before it's sent (≥ 0) |
| `INGEST_HOST`, `INGEST_PORT` | `0.0.0.0`, `18001` | The phone-only listener (phone page, pairing, stream); the Console stays on `127.0.0.1:18000` |
| `INGEST_TLS` | `true` | HTTPS with a self-signed certificate on the phone listener (phone browsers need it for the camera and AR) |
| `MLFLOW_EMBED_PORT`, `AIRFLOW_EMBED_PORT`, `LANGFUSE_EMBED_PORT` | `18002`, `18003`, `18004` | Loopback ports that serve frameable copies of the MLflow, Airflow and Langfuse UIs |
| `VIEW_MAX_FPS` | `15` | Most frames per second sent to a Live view |
| `MAP_VOXEL_M` | `0.02` | Live map voxel size in metres |
| `MAP_KEYFRAME_M`, `MAP_KEYFRAME_DEG` | `0.05`, `5` | A frame is fused into the live map after the camera moved this far or turned this much |
| `MAP_MAX_POINTS` | `2000000` | Most voxels per live map |
| `MAP_MIN_OBS` | `2` | A voxel is shown once this many keyframes saw it (one-frame outliers stay hidden) |
| `MAP_SWITCH_KEYFRAMES` | `5` | A colour-only phone's new tracking segment can take the screen once it has this many keyframes and shows more than the map on screen |
| `PERCEPTION_MODEL` | `siglip` | `siglip`: the GPU worker loads SigLIP 2 (and Grounding DINO / SAM 2 on demand) for the keyframe memory ([26](26-memory.md)); `stub`: no memory (tests) |
| `MEMORY_DB_URL` | empty | Keyframe memory database; empty means the stack's Postgres on `POSTGRES_PORT` with `env/stack.env`'s credentials, database `basir` |
| `KEYFRAME_DIR` | `~/.local/share/basir/keyframes` | Where keyframe JPEGs (and depth PNGs) are written; keep it off the USB drive |
| `KEYFRAME_INTERVAL_S` | `1.0` | Colour only: at most one keyframe candidate per this many seconds per phone |
| `KEYFRAME_BLUR_MIN` | `60` | Absolute sharpness floor; the main blur check is relative to the phone's recent frames |
| `KEYFRAME_NOVELTY_MAX` | `0.92` | A candidate is stored only if its cosine to the phone's last keyframe is below this |
| `LOCATE_TOP_K`, `LOCATE_DET_MIN` | `20`, `0.35` | Keyframes searched per question, and the detector score a sighting needs |
| `LOCATE_FIRST_K`, `LOCATE_CONFIDENT` | `8`, `0.5` | Detect this many of them first; the rest only without a detection this sure (`0` = all at once) ([28](28-latency.md)) |
| `MEMORY_IDLE_UNLOAD_S`, `MEMORY_WARM` | `0`, `true` | Free Grounding DINO + SAM 2 after this long idle (`0` = never); load and run them when the worker starts |
| `DETECTOR_COMPILE` | `false` | `torch.compile` Grounding DINO (measured 1.11x and a recompile per phrase length: off) |
| `ESTIMATE`, `ESTIMATE_HZ` | `true`, `10` | Colour-only phones: estimate depth and pose on the laptop; this many frames a second are tracked per phone, only kept frames wait for depth ([32](32-colour-only.md), [55](55-faster-tracking.md)) |
| `ESTIMATE_CHAIN_SEGMENTS` | `true` | Colour-only: a tracking restart continues from the last pose, so the session stays one world and directions survive a drop (approximate until a merge) ([32](32-colour-only.md)) |
| `ESTIMATE_DEPTH_WIDTH`, `ESTIMATE_HFOV_DEG` | `256`, `65` | Columns of the estimated depth; field of view assumed without the phone's intrinsics |
| `SEPARATE_SESSIONS` | `true` | Every phone session is independent: its own live map and world, its questions search only its own keyframes, no relocalisation; the Console still searches all ([35](35-separate-sessions.md)) |
| `HOME_WORLD` | `home` | With `SEPARATE_SESSIONS=false`: the world colour-only sessions relocalise into (the first one claims it); empty = off |
| `HOME_FROM_SCAN` | `true` | Once a room is scanned, colour-only sessions join it even with `SEPARATE_SESSIONS` on; no session claims home without a scan ([57](57-home-scan.md)) |
| `CATALOGUE`, `CATALOGUE_CHUNK`, `CATALOGUE_MIN_SCORE` | `true`, `128`, `0.25` | The background object catalogue: on, nouns per OWLv2 pass, box score floor (OWLv2 scale, [37](37-detector-benchmark.md)) ([33](33-objects-guide.md)) |
| `CATALOGUE_MERGE_M`, `CATALOGUE_IDLE_S` | `0.5`, `0.5` | Same label and world this close is one object; quiet time on the GPU worker before each scan |
| `CATALOGUE_EXPLORE_S` | `2.0` | While a phone streams, scan its newest keyframe this often (0 = only when idle) |
| `PEOPLE`, `FACE_MODEL_DIR`, `FACE_MATCH` | `true`, `~/.cache/basir/faces`, `0.40` | Recognise people you introduce, by face, for one phone session; where the face model is; the cosine for the same person ([41](41-people-and-session-lifetime.md)) |
| `PEOPLE_CHECK_HZ`, `PEOPLE_ASK_AFTER_S`, `PEOPLE_ANNOUNCE_COOLDOWN_S` | `2`, `3`, `120` | Face checks a second per phone; an unknown face in view this long makes Basir ask once (`0` = never); out of view this long before being announced again |
| `SESSION_END_GRACE_S`, `BLUR_FACES` | `120`, `true` | A phone gone this long has ended its session (its people and objects are erased); blur faces in stored keyframes |
| `UNSURE_OBJECTS`, `UNSURE_CHECK_HZ`, `UNSURE_OBJECTNESS` | `true`, `1`, `0.3` | Ask about objects Basir cannot name and learn what you call them; checks a second per phone; OWLv2 objectness for an unnamed thing ([42](42-front-camera-and-unsure-objects.md)) |
| `UNSURE_NEAR_M`, `UNSURE_ASK_AFTER_S`, `UNSURE_ASK_COOLDOWN_S`, `TAUGHT_MATCH` | `1.5`, `2`, `120`, `0.85` | Ask only about an object this close, centred this long, at most this often; SigLIP 2 cosine for an object you taught |
| `REMEMBER_MAX_AGE_S` | `21600` | A where-question answers from a remembered sighting this recent before searching (0 = never) |
| `GUIDANCE` | `true` | After a found answer, guide the asking phone to the object ([29](29-guidance.md)) |
| `GUIDANCE_CHECK_HZ`, `GUIDANCE_TIMEOUT_S`, `GUIDANCE_TRACK_S` | `2`, `120`, `10` | Perception checks a second; stop after this long; keep the mask on it this long after "Found it" |
| `GUIDANCE_TOTAL_CHECK_HZ` | `4` | Checks a second for all guided phones together; with more than two guided at once each one slows down, so questions keep their ~2 s ([31](31-live-load.md)) |
| `QUERY_RERANK` | `true` | Smart querying picture check: the local Gemma (vision projector on the CPU, `LLM_MMPROJ_OFFLOAD` in `env/stack.env` to move it) picks the described object among the top crops ([30](30-smart-querying.md)) |
| `QUERY_RERANK_TOP`, `QUERY_RERANK_SIDE`, `QUERY_RERANK_MARGIN`, `QUERY_RERANK_TIMEOUT_S` | `4`, `160`, `0.2`, `1.5` | Crops shown; pixels per crop; check only when the best two score closer than this; give up after this long |
| `GUIDANCE_LOOKS_MIN` | `0.85` | A live box is the object when it looks this much like its stored picture (SigLIP 2 cosine), wherever the pose puts it ([56](56-guide-by-looks.md)) |
| `GUIDANCE_FOUND_M`, `GUIDANCE_MISSING_CHECKS`, `GUIDANCE_SPEAK_EVERY_S` | `0.5`, `3`, `4` | A live mask is the object within this distance; checks that see the spot empty before "it may have moved"; at most one spoken hint this often |

Derived values are read-only properties on `Settings`, not settings: `datasets_dir`, `outputs_dir`, `mlflow_uri`, `mlflow_artifacts_dir`, `mlflow_ui_url`, `devices_file`, `certs_dir`, `live_map_dir`, `langfuse_enabled`, `effective_device` (with `auto` resolved) and `default_camera_intrinsics` (the TUM / Kinect v1 camera, used when a dataset has no calibration of its own; see [Geometry](02-geometry.md#camera-intrinsics)).

## Stack settings

The Docker stack has its own env file, `env/stack.env` (git-ignored). `scripts/stack.sh up` creates it from `env/stack.env.example` the first time, with random passwords. It's covered in [Local stack](08-local-stack.md#stack-settings).

Notes:

- **Secrets stay local.** `env/.env` and `env/stack.env` are git-ignored; only the `.example` files are committed.
- **Without the stack** everything still works: runs go to the local SQLite file, Langfuse stays off, and the server UI marks the missing services as *not reachable*.
