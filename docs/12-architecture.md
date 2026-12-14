# Architecture and project structure

How the code is split, and the rules that keep it that way. The full UML (user stories, use cases, sequence and class diagrams) lives in [`software_engineering/`](../software_engineering/README.md).

## Modules

```mermaid
flowchart TB
  subgraph entry["scripts/ (command line only)"]
    scripts["download_dataset · check_env · replay · visualize_pointcloud<br/>worker · run_pipeline · serve · simulate_phones · stack.sh"]
  end
  subgraph domain["basir/"]
    core["core/<br/>types · geometry"]
    datasets["ingest/datasets/<br/>presets · layout · toy · prepare · tum_format"]
    sources["ingest/sources/<br/>FrameSource · TUMDatasetSource"]
    phoneframe["ingest/phone_frame<br/>frame_from_message (wire → Frame)"]
    playback["ingest/playback<br/>Pacer · PlaybackStats"]
    spatial["spatial/<br/>pointcloud · fusion · live_map"]
    pipelines["pipelines/<br/>dag · phase0 · phase0_steps · runner<br/>airflow_task · airflow_client"]
    api["api/ (the Console)<br/>app · protocol · ingest · framebus · batcher · worker · devices<br/>rgbd · viewer · mapping · pairing · tokens · tls · lan · devices_page<br/>phone_simulator · embed · tabs · metrics · middleware<br/>dag · mlflow_view · airflow_view · services · grafana · ui"]
  end
  subgraph shared["utilities/"]
    config["config<br/>Settings"]
    exp["experiment<br/>MLflow"]
    trace["tracing<br/>Langfuse"]
    util["utility<br/>downloads · archives · PNG · .env"]
  end
  scripts --> datasets & sources & playback & spatial & pipelines & api & exp
  pipelines --> datasets & sources & playback & spatial & exp
  api --> core & spatial & phoneframe & sources & config & exp
  phoneframe --> core
  datasets --> util & config
  sources --> datasets & core
  playback --> core
  spatial --> core
  exp --> config
  trace --> config
  config --> util
```

## Rules

- **Scripts are thin.** Each one parses arguments, calls `basir/`, and logs to MLflow. No script imports another script, so everything reusable lives in the library.
- **One job per module.** Dataset preparation is split into the catalogue (`presets`), the index files (`layout`), the synthetic test data (`toy`), the file formats (`tum_format`) and the download pipeline (`prepare`). Playback pacing is separate from any display, and map building (`spatial/pointcloud`) is separate from the viewer.
- **Frame sources are interchangeable.** Anything that yields `Frame`s satisfies [`FrameSource`](../basir/ingest/sources/base.py): the TUM dataset today, phone recordings later. The live phone stream is pushed, not pulled: each message becomes a `Frame` through [`frame_from_message`](../basir/ingest/phone_frame.py), the one place that turns the wire format into domain types (intrinsics scaled to the depth resolution, depth in metres).
- **Depth scale has two conventions.** `CameraIntrinsics.depth_scale` is raw units per metre (TUM 5000); the wire `depth.scale` is metres per unit (ARCore 0.001). Only `phone_frame` converts between them; everything downstream reads `Frame.depth` in metres.
- **Geometry has no I/O.** [`basir/core`](../basir/core/types.py) depends on numpy only, so it's fast to test and safe to reuse in every feature.
- **Ask talks to two services, never to models directly.** [`basir/ask`](../basir/ask/__init__.py) calls the llama.cpp server and the speech service over HTTP and WebSocket; the only way the LLM learns where things are is the `find_object` tool and its `Locator` ([Ask](24-ask-voice.md)).
- **The server is one process plus one GPU worker.** [`basir/api`](../basir/api/__init__.py) holds the FastAPI app (the Console): phone ingest with per-phone tokens on a LAN-only listener, micro-batching, the spawned GPU worker, the live colour + depth view, the live 3D map, Prometheus metrics and the tabbed UI ([Server and UI](09-server-and-ui.md)).
- **Pipelines keep I/O in activities.** Workflow code stays deterministic; activities do the work and the logging ([Pipelines](07-pipelines.md)).
- **Scripts never import MLflow or Langfuse directly.** They go through [`utilities/experiment.py`](../utilities/experiment.py) and [`utilities/tracing.py`](../utilities/tracing.py). Logging failures produce one warning and never stop a run.
- **`utilities/` is generic, `basir/` is the domain.** Settings, run tracking, tracing and helpers (URLs, hashing, archives, downloads, PNG writing, `.env` parsing) know nothing about Basir's domain.

## Project structure

```text
Basir/
├── basir/
│   ├── core/
│   │   ├── types.py                # Frame, Pose, CameraIntrinsics
│   │   └── geometry.py             # rotations, transforms, projection, depth → points, consistency
│   ├── ingest/
│   │   ├── datasets/
│   │   │   ├── presets.py          # the TUM RGB-D catalogue and name resolution
│   │   │   ├── layout.py           # associations.txt and dataset_meta.json
│   │   │   ├── toy.py              # synthetic dataset with known geometry (tests)
│   │   │   ├── prepare.py          # resolve, download, extract, index a dataset
│   │   │   └── tum_format.py       # TUM file formats + per-sensor calibration (stdlib only)
│   │   ├── sources/
│   │   │   ├── base.py             # FrameSource interface
│   │   │   └── tum.py              # TUMDatasetSource
│   │   ├── phone_frame.py          # frame_from_message: phone message → Frame (one depth-scale convention)
│   │   └── playback.py             # real-time pacing and playback statistics
│   ├── spatial/
│   │   ├── pointcloud.py           # fused cloud, consistency score, top-down image
│   │   ├── fusion.py               # the geometry check: fuse, score against the targets, save outputs
│   │   ├── live_map.py             # keyframe gate + incremental voxel map for the live 3D map
│   │   ├── locate3d.py             # a found object's mask + depth + pose → one 3D point
│   │   ├── directions.py           # the way to an object: clock hour, steps, height (docs/46)
│   │   ├── heading.py              # the exact direction to move (docs/39)
│   │   ├── navigation.py           # floor map and a walkable path around furniture (docs/32)
│   │   ├── walked.py               # the shortest way along floor the user really walked (docs/38)
│   │   ├── relocalise.py           # a new colour-only session back into the saved home map (docs/32)
│   │   ├── consistency.py          # do a session's tracking segments agree?
│   │   ├── validate.py             # check a direction against where the object sits in the picture
│   │   └── evaluate.py             # position and direction errors against hand-placed points
│   ├── estimate/                   # colour-only phones: depth (DAv2), pose (ORB + PnP), gravity, gyro bridge, calibration (docs/32)
│   ├── memory/                     # keyframe memory in Postgres + pgvector: gate, store, locator, catalogue, sightings (docs/21, docs/33)
│   │   ├── store.py                # MemoryStore: keyframes, plus the parts below (one class, as before)
│   │   ├── store_types.py          # its records (Keyframe, CatalogueObject, Person …) and SQL helpers
│   │   ├── store_objects.py        # the catalogue and taught objects
│   │   ├── store_people.py         # people and the phone owner
│   │   └── store_sessions.py       # session ends, live sessions, sightings, worlds
│   ├── query/                      # the picture check: the local Gemma reranks the closest candidates (docs/30)
│   ├── guidance/                   # live guidance to a found object, "Found it", scoring of guided walks (docs/29, docs/38)
│   ├── people/                     # faces (InsightFace), people in a session, session lifetime (docs/41)
│   │   ├── service.py              # PeopleService: checks, introductions, the owner, the Ask tools
│   │   └── records.py              # its constants, spoken lines, records and helpers
│   ├── teach/                      # objects Basir is not sure of, and objects the user teaches it (docs/42)
│   ├── bench/                      # model comparisons before a model goes into the app (docs/37)
│   ├── prompts.py                  # every LLM prompt, versioned in Langfuse (docs/45)
│   ├── pipelines/
│   │   ├── dag.py                  # steps + dependencies, as dag.json / Mermaid
│   │   ├── phase0.py               # the geometry-check DAG's shape and params (no third-party imports)
│   │   ├── phase0_steps.py         # its steps, each logged as a nested MLflow run; execute / run_locally
│   │   ├── runner.py               # runs one step in Basir's environment (JSON in / out)
│   │   ├── airflow_task.py         # Airflow side: starts the runner, maps non-retryable failures
│   │   └── airflow_client.py       # Airflow REST API client (JWT), run / task URLs
│   ├── ask/                        # Ask: voice or text, Arabic or English (docs/24)
│   │   ├── session.py              # AskSession: transcript → LLM ⇄ tools → sentences → TTS, barge-in
│   │   ├── llm.py                  # llama.cpp OpenAI-compatible client: streamed text and tool calls
│   │   ├── claude.py               # the same surface on Claude (LLM_PROVIDER=anthropic, docs/24)
│   │   ├── speech.py               # speech service client: /stt WebSocket, /tts streaming
│   │   ├── tools.py                # find_object, people and teach tools, the locating triggers
│   │   ├── language.py             # Arabic / English detection, the answer-language line
│   │   ├── prompts.py              # re-exports basir/prompts.py
│   │   ├── sentences.py            # SentenceBuffer: speak each sentence as soon as it is written
│   │   └── monitor.py              # AskMonitor: every conversation's turns, audio, LLM calls, timings (Conversations tab)
│   └── api/                        # the Console: phone ingest, GPU worker, live view and map, metrics, web UI
│       ├── app.py                  # app factory; lifespan starts the GPU worker, batcher and live maps
│       ├── ask.py                  # /ask, /api/ask, /ws/ask (Console) and /ws/ask/{device_id} (phone, token)
│       ├── protocol.py             # wire format (JSON header + JPEG + optional depth), validation, device ids
│       ├── ingest.py               # /ws/stream/{device_id}; the phone-only LAN app (phone page, /pair)
│       ├── framebus.py             # per-phone latest-frame-wins queues (FrameBus interface)
│       ├── batcher.py              # micro-batching across phones, result routing
│       ├── worker.py               # spawned GPU process (InferenceBackend, restart once) + stub model
│       ├── estimate.py             # colour-only phones: depth, pose and intrinsics estimated on the laptop
│       ├── memory.py               # keyframe memory routes (sighting pictures, signed links)
│       ├── guide.py                # the Guide me tab and the floor-path planner
│       ├── objects.py              # the Objects tab (background catalogue)
│       ├── people.py               # the People tab
│       ├── langfuse_view.py        # Langfuse status and every prompt's versions (Dashboards)
│       ├── devices.py              # connected phones and their rolling stats
│       ├── rgbd.py                 # decode colour / depth, encode depth PNGs and point batches
│       ├── viewer.py               # /ws/view/{device_id}: live colour + depth
│       ├── mapping.py              # /ws/map/{device_id}, /api/map/*: live voxel maps, idle eviction, save
│       ├── pairing.py              # pairing requests (phone asks, Devices tab approves)
│       ├── tokens.py               # per-phone tokens (SHA-256 hashes on disk, TOKEN_TTL_DAYS expiry)
│       ├── tls.py                  # self-signed certificate for the phone listener
│       ├── lan.py                  # LAN / hotspot addresses for the QR codes
│       ├── devices_page.py         # the Devices tab
│       ├── phone_simulator.py      # phones replaying a dataset over WebSocket
│       ├── embed.py                # frameable loopback proxies of the MLflow and Airflow UIs
│       ├── tabs.py                 # tab registry: sidebar, routes, "coming later" pages
│       ├── metrics.py              # Prometheus metrics, HTTP timing, /metrics
│       ├── middleware.py           # request IDs, Host/Origin checks, log redaction
│       ├── mlflow_view.py          # MLflow layer: running, latest per experiment, pipelines
│       ├── airflow_view.py         # running / recent Airflow DAG runs and task states
│       ├── dag.py                  # dag.json parsing and SVG layout
│       ├── services.py             # Grafana / Prometheus reachability
│       ├── grafana.py              # which dashboards and panels are embedded
│       ├── ui.py                   # pages and HTMX fragments
│       ├── phone/                  # the page a phone opens: index.html, phone.js (pairing, stream), strings.js (EN/AR text), ask.js, people.js, walk.js, cues.js
│       ├── templates/              # Jinja2 (Live, 3D map, Devices, Pipelines, Experiments, Dashboards, coming later)
│       └── static/                 # style.css (light / dark), live.js, map.js, logos
├── utilities/
│   ├── config.py                   # Settings (env file + environment)
│   ├── environment.py              # installed package versions
│   ├── experiment.py               # MLflow run tracking (incl. parent / nested runs)
│   ├── tracing.py                  # Langfuse tracing (no-op without keys)
│   └── utility.py                  # URLs, hashing, archives, downloads, PNG, .env parsing
├── dags/                           # Airflow DAG files (phase0.py), mounted into the Airflow containers
├── scripts/                        # command line only
│   ├── download_dataset.py         # get a preset / URL / archive ready on disk
│   ├── check_env.py                # versions, CUDA, paths, Langfuse smoke trace
│   ├── replay.py                   # real-time RGB-D playback window
│   ├── visualize_pointcloud.py     # the geometry check
│   ├── run_pipeline.py             # trigger a pipeline (Airflow DAG) and print its links
│   ├── serve.py                    # Console :18000 (loopback), phone listener :18001 (LAN), embeds :18002/:18003
│   ├── simulate_phones.py          # N simulated phones streaming a dataset
│   └── stack.sh                    # local stack: up / down / status / logs
├── Docker/                         # the local stack: docker-compose.yml + one folder per service
├── env/                            # .env.example and stack.env.example (the real files are git-ignored)
├── docs/                           # this documentation
├── software_engineering/           # UML: user stories, use cases, sequence, class and deployment diagrams (PlantUML + PNG, render.sh)
├── tests/                          # one test file per module + shared fixtures
├── logo/                           # logo (scan + chat) and README image, light / dark SVG + PNG
│   └── src/                        # generators that rebuild them from the geometry check scan
├── datasets/                       # downloaded sequences (git-ignored)
│   └── *.dvc                       # DVC pointers to the tracked sequences
├── .dvc/                           # DVC config (remote) and local cache
├── outputs/                        # point clouds and images (git-ignored)
├── mlartifacts/                    # MLflow artifacts (git-ignored)
└── pyproject.toml                  # dependencies (uv), pytest markers, ruff and mypy config
```

The logo and README image are built from the room Basir reconstructed in geometry check; [`logo/src/README.md`](../logo/src/README.md) explains how to rebuild them.
