# Software engineering docs

UML for Basir, written in PlantUML. Every `.puml` has its rendered `.png` committed next to it.
Geometry check and its infrastructure (`basir/core`, `basir/ingest`, `basir/spatial`, `basir/api`, `basir/pipelines`, `utilities/`,
the Docker stack) are built on the [`main` branch](https://github.com/omarTBakr/Basir/tree/main); the diagrams marked
*as built* below follow that code, and so do the keyframe-memory and spatial-memory diagrams (`ingest_keyframe`, `query_where_is`, `memory`, `spatial`) and the guidance diagrams (`guidance_reacquire`, `guidance` classes and use cases). The `query_and_guidance` class diagram and later diagrams describe the **planned** design from the project's
design plan, plus the deployment decision taken since: a realme phone running ARCore records and displays, and the laptop
(RTX 4060, 8 GB) is the server. Update a diagram in the same change as the code that makes it true or different.

## Implementation status (living section, updated as work lands)

_Last updated: 2026-12-13._ ✅ built on [`main`](https://github.com/omarTBakr/Basir/tree/main) · 🔄 built, its real-phone check still to do · the branch named is where it was built (kept on GitHub) · ⏳ designed, not built.

| Area | Diagrams | Status |
|---|---|---|
| Core data model and geometry | [core_types](4_class_diagrams/core_types.png) | ✅ `Frame`, `Pose`, `CameraIntrinsics`, geometry; `Keyframe` / `Sighting` / `QueryResult` ⏳ (no object tracks since the 2026-12-06 re-plan) |
| Frame sources and datasets | [ingest_and_spatial](4_class_diagrams/ingest_and_spatial.png) | ✅ `FrameSource`, `TUMDatasetSource`, dataset prep, voxel map; `RecordingSource` ⏳ |
| Data versioning | — | ✅ DVC: one `.dvc` per TUM sequence, local remote `dvc-remotes/Basir` |
| Replay and evaluation | [replay_eval](3_sequence_diagrams/replay_eval.png), [evaluation](2_use_case_diagrams/evaluation.png) | ✅ replay, point-cloud check with MLflow, depth-consistency gate |
| Pipelines (Airflow + laptop) | [pipeline_airflow](3_sequence_diagrams/pipeline_airflow.png), [pipeline_colour_only](3_sequence_diagrams/pipeline_colour_only.png), [pipelines](4_class_diagrams/pipelines.png) | ✅ geometry-check DAG on Apache Airflow 3.3.2 (`dags/phase0.py`), MLflow parent/child runs, `run_pipeline.py` over the REST API; Console Pipelines tab. ✅ 2026-12-09: colour-only evaluation pipeline (TUM desk + room + newest phone recording at 4 Hz, gate) runs on the laptop or from the tab's button and shows next to geometry check; first run passed ([docs/36](../docs/36-pipelines.md)) |
| Multi-phone streaming | [async_ingest](3_sequence_diagrams/async_ingest.png), [phone_pairing](3_sequence_diagrams/phone_pairing.png), [phone_stream](3_sequence_diagrams/phone_stream.png), [phone_app](2_use_case_diagrams/phone_app.png) | ✅ per-phone latest-frame queues → one GPU worker with micro-batching (stub model); pairing with hashed, expiring tokens; phone **page** (WebXR colour + depth + pose); native app ⏳ |
| Phone page: ask, record, stay connected | [phone_stream](3_sequence_diagrams/phone_stream.png), [04_phone_app](1_user_stories/04_phone_app.png) | 🔄 on `phone_page`: colour-only camera stream as the working mode; always-listening bubble in the middle of the stream with barge-in (echo-filtered); Record (TUM layout on the laptop, colour only or with depth and pose, resumes after a reconnect), stream reconnect with takeover, wake lock, adaptive frame rate, battery / CPU load on the Devices tab, Resume AR after backgrounding |
| Live view and live map | [live_map](3_sequence_diagrams/live_map.png) | ✅ Live tab (colour + depth), 3D map tab (voxel fusion per phone, save to `.ply` + MLflow) |
| Server, Console and observability | [api_console](4_class_diagrams/api_console.png), [local_stack](5_deployment_diagrams/local_stack.png) | ✅ FastAPI Console with tabs (HTMX), loopback-only Host + Origin checks, embedded MLflow / Airflow / Grafana; Docker stack (`Docker/<service>/`, one compose with `include`): Postgres, MLflow, Airflow, statsd-exporter, Prometheus, Grafana, exporters; CI (GitHub Actions + pre-commit) |
| Ask: voice and text, Arabic and English | [ask_voice](3_sequence_diagrams/ask_voice.png), [ask](4_class_diagrams/ask.png), [querying](2_use_case_diagrams/querying.png), [local_stack](5_deployment_diagrams/local_stack.png) | 🔄 on `ask_voice`: hold-to-ask on the phone page and the Console Ask tab; Whisper speech to text, Gemma 4 E4B on llama.cpp with the `find_object` tool (answered by the keyframe memory keyframe memory, below), tiny-voca / Piper text to speech, barge-in; `llm` and `speech` containers in the stack's `voice` profile; **Conversations** tab: every conversation live with question audio, the exact LLM messages, tool calls, spoken sentences and timings |
| Keyframe memory | [ingest_keyframe](3_sequence_diagrams/ingest_keyframe.png), [query_where_is](3_sequence_diagrams/query_where_is.png), [memory](4_class_diagrams/memory.png), [local_stack](5_deployment_diagrams/local_stack.png) | 🔄 on `keyframe_memory` (2026-12-06): keyframes from the stream (rate, move/turn, relative blur check, novelty), SigLIP 2 embeddings in **pgvector** (`basir/postgres:17.10-pgvector0.8.7`, Alpine), Grounding DINO on the top 20 at question time with a detections cache, SAM 2 mask on the signed sighting picture shown on the phone and in the Ask tab; Memory panel on Devices; 30-query evaluation ⏳ |
| Spatial memory (on TUM) | [query_where_is](3_sequence_diagrams/query_where_is.png), [spatial](4_class_diagrams/spatial.png), [memory](4_class_diagrams/memory.png) | 🔄 on `spatial_memory` (2026-12-07): 3D position from the SAM 2 mask + depth + pose, places 0.5 m apart, `up`/`world` header fields and `memory_sessions`, directions from the asker's current pose, sphere marker in the 3D map; `scripts/eval_spatial.py` on fr1_room + fr1_desk: median 11 cm, bearings 100 % within 30° (MLflow `phase3-spatial`); phone AprilTag home frame ⏳ |
| Latency pass (before guidance) | [query_where_is](3_sequence_diagrams/query_where_is.png), [memory](4_class_diagrams/memory.png) | 🔄 on `spatial_memory` (2026-12-07): models warm at start (first question 20 s → ~1.5 s), "Let me look" heard ~1.0 s after the question, one SAM mask, two-stage detection (search 1.57 → 0.63 s, same winner 10/10), `tool_choice: required` for where-questions (Arabic searches 12/24 → 24/24); answer starts 1.85–2.5 s; [docs/28](../docs/28-latency.md) |
| Guidance (on TUM) | [guidance_reacquire](3_sequence_diagrams/guidance_reacquire.png), [guidance (classes)](4_class_diagrams/guidance.png), [guidance (use cases)](2_use_case_diagrams/guidance.png) | 🔄 on `guidance` (2026-12-07): after a found answer, live directions on the asking phone (ring / edge arrow drawn by the phone in AR, card, spoken hints in English and Arabic), re-acquisition (Grounding DINO + SAM 2 + depth, found within 0.5 m, two agreeing checks), tracking by re-detecting near the live anchor, "it may have moved" → next sighting; Live tab overlay; no new GPU model (SAM 2 video does not fit). `scripts/eval_guidance.py`: mask IoU 0.86, found ≤ 3 s 80 %, moved 100 %, 3 false finds (cereal box, a spatial memory placement error); [docs/29](../docs/29-guidance.md) |
| Smart querying | [query_where_is](3_sequence_diagrams/query_where_is.png), [query (classes)](4_class_diagrams/query.png) | 🔄 on `smart_querying` (2026-12-07): `find_object` attributes / near / place (+ a parse fallback for descriptions left in the name), every distinct box a candidate, SigLIP 2 attribute / near / place scores, the local Gemma picture check on close calls (vision projector on the CPU, no extra VRAM); TUM smoke set 93 % end to end (baseline 57 %); the 30-query realme gate waits for a staged recording; [docs/30](../docs/30-smart-querying.md) |
| Live pipeline under load | [async_ingest](3_sequence_diagrams/async_ingest.png), [api_console](4_class_diagrams/api_console.png) | 🔄 on `live_pipeline` (2026-12-07): `scripts/load_live.py`; GPU worker `PriorityLock` (question > guidance > live > keyframe, 1 s aging) with `basir_worker_wait/run_seconds{caller,kind}`; guidance check budget shared across phones (4/s); no WebSocket compression; plain answers 1.3–1.6 s p50 (≤ 2.2 s p95) at 1–4 simulated phones with guidance, 2 keyframes/s at 4; native app not needed; the realme live demo is the user's test; [docs/31](../docs/31-live-load.md) |
| Colour-only phones (docs/32) | [colour_only_ingest](3_sequence_diagrams/colour_only_ingest.png), [relocalise](3_sequence_diagrams/relocalise.png), [colour_only (classes)](4_class_diagrams/colour_only.png), [07_colour_only_objects_guide](1_user_stories/07_colour_only_objects_guide.png) | 🔄 on `colour_only_and_directions` (2026-12-08): the benchmark chose Depth Anything V2 Metric-Indoor Base + ORB/PnP (ATE 0.18–0.24 m on TUM; Open3D RGB-D odometry 0.5–0.7 m even on sensor depth, dropped); per-phone estimator at 4 Hz (GPU priority ESTIMATE), tracking segments, relocalisation into `HOME_WORLD` (two keyframes agree within 20 cm / 5°), floor grid + A* path guidance; end-to-end TUM eval: 10/10 placed, median 38 cm, bearings 81 % (gate ≤ 30 cm / ≥ 90 % not met); loop closure + re-joining + merging segments: tracker better (room 83 % in one segment), end-to-end 49 cm / 77 %; phone gravity sets each segment's up (TUM up error 42° → 5–10°) and a one-time per-phone distance calibration fixes the depth scale: calibrated end-to-end 43 cm / bearings **93 %** (bearing gate met, position gate not: room-loop drift); four soft arrows replace the guidance view; live map: edge filter, 2-keyframe rule, auto up in the viewer; 2026-12-08 fixes after the realme test: live map updates while streaming (paced `up`, per-segment maps, viewer drains in animation frames), safe zoom + Frame all, calibration no longer blocks the stream (8 frames, progress, new segment); 2026-12-09 from the user's realme recording: tracker matches the previous frame + nearest keyframes with a motion model, lost after 3 s, long-side field of view, merges reported (recording 10 restarts → 3, 2 merged back; TUM desk at 4 Hz 0.76 → 0.22 m); live map keeps the biggest map on screen and folds merged segments in (no blanking), viewer flies to the pointer / double-click / WASD; offline replay tool with cached depth; desk relocalised alone in 10 s; the realme walk-through is the user's test; 2026-12-09 chained segments: a tracking restart continues from the last pose, so the whole session is one world and directions survive a drop (the user's live sessions dropped every 5–10 s, none merged); a merge replaces the guessed anchor and corrects stored keyframes (guesses off 0.6–2.3 m on the recording); 2026-12-10 from the user's live walk: the phone throttled itself to 2.2 fps on GPU latency (camera mode now ≥ 5 fps), segments disagreed by a median 3.2 m / 114° (`eval_consistency.py`): new anchors are turned by the phone's gyroscope (gravity levels them without one), directions across an unmerged drop are said to be rough, no direction from a lost phone's stale pose, tracker guards stop a 10¹⁴ m pose, the live map sends the camera every 0.5 s and tracking state and moves corrected segments ([live_map](3_sequence_diagrams/live_map.png)); [docs/32](../docs/32-colour-only.md) |
| Object catalogue, Objects and Guide me tabs (docs/33) | [catalogue_scan](3_sequence_diagrams/catalogue_scan.png), [query_where_is](3_sequence_diagrams/query_where_is.png), [guide_tab](3_sequence_diagrams/guide_tab.png), [catalogue_guide (classes)](4_class_diagrams/catalogue_guide.png) | 🔄 on `colour_only_and_directions` (2026-12-08): background scan for 80 nouns at priority IDLE, only after the worker is quiet 0.5 s; merged by label + world within 0.5 m; mask thumbnails; Objects tab; Guide me tab (phone + object, Start / Re-plan / Stop, top-down drawing); 2026-12-09: objects remembered while exploring (`object_sightings`, newest keyframe scanned every 2 s while streaming), where-questions answer from the newest sighting in the phone's world with a direction from where it stands, guidance found / moved updates them; a question's search hit is stored too; only the current session is pointed to, an earlier session's sighting is told in words with no arrow; a sighting in a world the phone is not in (same session) is told in words too, and a search hit that cannot be pointed to says why; `scripts/forget.py` starts clean; 2026-12-10: rough directions across a drop, a lost phone is told to move slowly, `find_object("get-to")` refused; [docs/33](../docs/33-objects-guide.md) |
| Phone page decluttered (docs/34) | [04_phone_app](1_user_stories/04_phone_app.png) | 🔄 merged into `colour_only_and_directions` from `phone_ui` (2026-12-08): one primary action per screen, Settings panel, Arabic RTL, 48 px+ targets, the guidance view; [docs/34](../docs/34-phone-ui.md) |
| Independent phone sessions (docs/35) | [query_where_is](3_sequence_diagrams/query_where_is.png), [colour_only_ingest](3_sequence_diagrams/colour_only_ingest.png) | 🔄 on `colour_only_and_directions` (2026-12-08): `SEPARATE_SESSIONS` on by default: a phone's questions search only its own session (current, else latest; segments included), the Console searches all; the live map restarts on a new session or segment; no relocalisation into `HOME_WORLD`; [docs/35](../docs/35-separate-sessions.md) |
| Detector benchmark (docs/37) | [bench_detectors](3_sequence_diagrams/bench_detectors.png) | ✅ 2026-12-09 on `colour_only_and_directions`: 11 candidates on 579 hand-checked boxes (100 frames, TUM + realme); scan: OmDet-Turbo AP50 0.63, OWLv2 0.60 vs Grounding DINO tiny 0.23 (470 → ~70 ms); question: OWLv2 0.66 vs 0.53; the catalogue scan uses OWLv2 since 2026-12-09 (questions keep Grounding DINO: end-to-end 93 % vs ~79 % with OWLv2); [docs/37](../docs/37-detector-benchmark.md) |
| Roadmap DAG | [phases_dag](0_roadmap/phases_dag.png), [se_workflow_dag](0_roadmap/se_workflow_dag.png) | ✅ 2026-12-10: features and side tracks with the dependencies PLAN.md states, coloured by status; how one change lands (plan → code + tests → checks → diagrams → docs → push) |
| Locating trigger (docs/24) | [ask_voice](3_sequence_diagrams/ask_voice.png), [ask](4_class_diagrams/ask.png) | ✅ 2026-12-10 on `colour_only_and_directions`: «Can you give me directions for my lamp?» got "I do not have directions" without a search; `asks_location` now also covers directions, the way, take/guide me, can you find (English + Arabic) and forces the find_object call; a follow-up that names no object gets the last object as a hint; live Gemma on 6 direction questions: 0/6 searched before, 6/6 now |
| Langfuse: Ask traces and versioned prompts (docs/06) | [local_stack](5_deployment_diagrams/local_stack.png), [whole_system (deployment)](5_deployment_diagrams/whole_system.png), [ask](4_class_diagrams/ask.png) | ✅ 2026-12-10 on `colour_only_and_directions`: self-hosted in the stack (`scripts/stack.sh up --langfuse`, 127.0.0.1:13001, db `langfuse` in the stack's Postgres); prompts `ask-system-en` / `ask-system-ar` served from the `production` label (60 s cache, the code's text when Langfuse is off or down); every LLM round is a generation linked to its prompt version; `scripts/langfuse_prompts.py` pushes or lists versions; the Console's Dashboards page shows Langfuse's status, the prompt versions and the framed UI |
| Reliable directions (docs/38) | [directions_heading](3_sequence_diagrams/directions_heading.png), [directions (classes)](4_class_diagrams/directions.png) | ✅ 2026-12-10 on `colour_only_and_directions`: the user's 19:10 walk had wrong-side arrows; cause: the phone sent no motion sensors, so 19 tracking restarts were joined with no turn: from the stored sightings, directions across a drop were 69° off (arrow right 21 %, wrong side 17 %) vs 6° / 83 % / 0 % within a segment (`scripts/eval_directions.py`, MLflow `directions`). Now: trust per step (sure / rough / lost): rough shows no arrow and asks to turn slowly, the detector looks at the whole frame and two sightings re-anchor the target in the current pose; lost says stop; shortest path along the walked trail (Dijkstra, grid shortcuts, grid A* fallback), kept unless 15 % shorter; one action rule (forward ≤ 30°, turn, turn around > 135°) with a 1 m look-ahead and a 0.5 s hold; every check that sees the object compares pose vs picture (`guide_check`, `basir_direction_error_degrees`); the phone reports why its sensors are silent; recordings keep `estimated.txt` and `guide.jsonl`; simulated walker with 8° yaw noise: no wrong-side arrow |
| Exact heading (docs/39) | [directions_heading](3_sequence_diagrams/directions_heading.png), [directions (classes)](4_class_diagrams/directions.png) | ✅ 2026-12-11 on `colour_only_and_directions`: one exact angle to move (+ = right) with an uncertainty cone, in every guide event; the phone turns the arrow at screen rate by its own gyroscope between updates; tracking drops are bridged by the gyroscope (`pose_source` gyro, guidance only), so the arrow is never hidden and no line says lost; motion sensors required (409 `needs_sensors`, phone prompt); robot feed `GET /api/guide/{device}/heading`, `WS /ws/guide/{device}`, `WS /ws/heading/{device_id}`; accuracy gate median ≤ 5°, 95 % ≤ 15° in `eval_directions.py` (camera vs gyro); simulated walker with drops meets it on 5 seeds; real-walk gate waits on a walk recorded with sensors on |
| Guided walks and cues (docs/40) | [guided_walk](3_sequence_diagrams/guided_walk.png), [directions (classes)](4_class_diagrams/directions.png), [04_phone_app](1_user_stories/04_phone_app.png) | 🔄 2026-12-12 on `guided_walks_and_cues`: the exact heading as sound (pitch ahead/behind, stereo side, on-track double tick, faster when close) and vibration patterns (right / left / behind), silent while Ask hears, thinks or speaks, Try the cues in Settings; a guided test walk (`eval/walks/*.yaml`) spoken and marked step by step into the recording (`marks.jsonl`), every phone Ask question saved with it (`questions.jsonl`), `scripts/score_walk.py` scores each step and the heading gate; checked in desktop Chrome against a test server; the walk on the realme C75 is the user's test |
| People and session lifetime (docs/41) | [people (sequence)](3_sequence_diagrams/people.png), [people (classes)](4_class_diagrams/people.png), [people (use cases)](2_use_case_diagrams/people.png), [08_people_and_session_lifetime](1_user_stories/08_people_and_session_lifetime.png) | 🔄 2026-12-13 on `people_and_session_lifetime`: faces on the GPU (InsightFace buffalo_l, SCRFD + ArcFace run in PyTorch via onnx2torch, ~9 + 5 ms, 0.2 GB); people introduced by voice or after Basir asks once about an unknown face, with relation and notes; announced on coming into view; who is here / where is / forget; people **and** the session's objects erased when the phone session ends (End session, or 2 min gone; a reconnect in time continues it as `.c<n>`); start-up sweep; People tab with Edit / Remove, Remove on every object; faces blurred in stored keyframes; `FACE_MATCH` 0.40 not yet measured on phone frames, the live test is the user's |
| Robot integration | [06_robot_integration](1_user_stories/06_robot_integration.png) | ⏳ planned |

## Observability

Two tools, two questions. **MLflow** answers "did this change make Basir better?": one run per script or evaluation, with params, metrics and artifacts (`utilities/experiment.py`). **Langfuse** (self-hosted, `scripts/stack.sh up --langfuse`) answers "what happened in this one request?": a trace per Ask turn with each LLM round linked to the prompt version it used, and it versions the Ask system prompts (`utilities/tracing.py`, `scripts/langfuse_prompts.py`; off until keys are set).

## Rendering

```bash
software_engineering/render.sh                       # every diagram
software_engineering/render.sh 3_sequence_diagrams/query_where_is.puml
```

Rendering needs `java` and graphviz (`dot`). On first run `render.sh` downloads the pinned
PlantUML jar (1.2026.9, checked against its published SHA-256) into `.tools/`, which is
gitignored, so nothing is installed outside the repository. Set `PLANTUML_JAR` to use a
different jar. `_style.iuml` holds the shared look.

## 0. Roadmap — `0_roadmap/`

| Scope | Diagram |
| --- | --- |
| **Roadmap DAG**: every feature and side track, its status, and what it needs | [phases_dag](0_roadmap/phases_dag.png) |
| **Software-engineering DAG**: how one change lands | [se_workflow_dag](0_roadmap/se_workflow_dag.png) |

## 1. User stories — `1_user_stories/`

| Epic | Diagram |
| --- | --- |
| **Whole system**: every epic and story, with status | [whole_system](1_user_stories/whole_system.png) |
| Building the spatial memory | [01_memory_building](1_user_stories/01_memory_building.png) |
| Asking "where is my ...?" (L1 temporal, L2 relative) | [02_finding_objects](1_user_stories/02_finding_objects.png) |
| Guidance, re-acquisition, moved objects | [03_guidance_and_reacquisition](1_user_stories/03_guidance_and_reacquisition.png) |
| Phone app: record, stream, display | [04_phone_app](1_user_stories/04_phone_app.png) |
| Evaluation and development on the laptop | [05_evaluation_and_development](1_user_stories/05_evaluation_and_development.png) |
| Robot integration (later, L3) | [06_robot_integration](1_user_stories/06_robot_integration.png) |
| Colour-only phones, object catalogue, Guide me (*as built*) | [07_colour_only_objects_guide](1_user_stories/07_colour_only_objects_guide.png) |
| People and memory that lasts one session (*as built*, docs/41) | [08_people_and_session_lifetime](1_user_stories/08_people_and_session_lifetime.png) |

## 2. Use case diagrams — `2_use_case_diagrams/`

| Scope | Diagram |
| --- | --- |
| **Whole system** | [system_overview](2_use_case_diagrams/system_overview.png) |
| Building the spatial memory | [memory_building](2_use_case_diagrams/memory_building.png) |
| Asking where an object is | [querying](2_use_case_diagrams/querying.png) |
| Guidance and re-acquisition (*as built*) | [guidance](2_use_case_diagrams/guidance.png) |
| Phone app | [phone_app](2_use_case_diagrams/phone_app.png) |
| People and session lifetime (*as built*, docs/41) | [people](2_use_case_diagrams/people.png) |
| Evaluation and development | [evaluation](2_use_case_diagrams/evaluation.png) |

## 3. Sequence diagrams — `3_sequence_diagrams/`

| Flow | Diagram |
| --- | --- |
| **Whole system**: remember → ask → directions → found it | [system_overview](3_sequence_diagrams/system_overview.png) |
| Ingest (as built): frame → gate → SigLIP 2 embedding → novelty → pgvector row (no detection at ingest) | [ingest_keyframe](3_sequence_diagrams/ingest_keyframe.png) |
| Query (as built): find_object → top-20 keyframes → Grounding DINO (cached) → rank → signed picture with the SAM 2 mask | [query_where_is](3_sequence_diagrams/query_where_is.png) |
| Guidance loop: live directions, re-acquisition, tracking, next sighting (*as built*) | [guidance_reacquire](3_sequence_diagrams/guidance_reacquire.png) |
| Exact heading: gyroscope bridge, never lost, robot feed (*as built*, docs/39; replaces the docs/38 trust sequence) | [directions_heading](3_sequence_diagrams/directions_heading.png) |
| Guided test walk + sound and vibration cues (*as built*, docs/40) | [guided_walk](3_sequence_diagrams/guided_walk.png) |
| People: recognise, ask once, introduce, end of session (*as built*, docs/41) | [people](3_sequence_diagrams/people.png) |
| Ask (as built): hold to talk → Whisper → Gemma 4 + find_object → spoken answer, barge-in | [ask_voice](3_sequence_diagrams/ask_voice.png) |
| Phone page (as built): WebXR session, token auth, WebSocket stream, recording, reconnect, resume | [phone_stream](3_sequence_diagrams/phone_stream.png) |
| Async ingest (as built): per-phone queues → batcher → GPU worker → results, live view and map fan-out | [async_ingest](3_sequence_diagrams/async_ingest.png) |
| Phone pairing (as built): QR code, 4-digit code, approve on the laptop, hashed expiring token | [phone_pairing](3_sequence_diagrams/phone_pairing.png) |
| Live map (as built): keyframe gate, voxel fusion, map viewer, save, idle eviction | [live_map](3_sequence_diagrams/live_map.png) |
| Pipelines (as built): geometry-check DAG on Airflow, MLflow parent/child runs, Console Pipelines tab | [pipeline_airflow](3_sequence_diagrams/pipeline_airflow.png) |
| Colour-only evaluation pipeline (as built): the tab's button, replays with cached depth, gate, MLflow pipeline run | [pipeline_colour_only](3_sequence_diagrams/pipeline_colour_only.png) |
| Detector benchmark (as built): frames, pooled draft, corrections by eye, every candidate timed and scored, report + MLflow | [bench_detectors](3_sequence_diagrams/bench_detectors.png) |
| Replay a session and score it | [replay_eval](3_sequence_diagrams/replay_eval.png) |
| Colour-only frame (as built): estimate depth on the GPU worker, ORB/PnP pose, relocalise, same fan-out | [colour_only_ingest](3_sequence_diagrams/colour_only_ingest.png) |
| Relocalisation (as built): SigLIP 2 → home keyframes → ORB + PnP on stored depth → two agree → join | [relocalise](3_sequence_diagrams/relocalise.png) |
| Object catalogue (as built): idle GPU → noun chunks → place → merge → thumbnail | [catalogue_scan](3_sequence_diagrams/catalogue_scan.png) |
| Guide me tab (as built): Console → catalogue object → guidance with a floor path → phone view | [guide_tab](3_sequence_diagrams/guide_tab.png) |

## 4. Class diagrams — `4_class_diagrams/`

| Scope | Diagram |
| --- | --- |
| **Whole system**, packages and main classes | [system_overview](4_class_diagrams/system_overview.png) |
| Core data model and geometry (`basir.core`) | [core_types](4_class_diagrams/core_types.png) |
| Frame sources, keyframes, localization (`basir.ingest`, `basir.spatial`) | [ingest_and_spatial](4_class_diagrams/ingest_and_spatial.png) |
| Model adapters (`basir.perception`) | [perception](4_class_diagrams/perception.png) |
| Keyframe memory as built: gate, service, pgvector store, locator, GPU models, sighting links (`basir.memory`, `basir.api.memory`) | [memory](4_class_diagrams/memory.png) |
| People and session lifetime as built: faces, PeopleService, SessionLifetime, store, Ask tools (`basir.people`, docs/41) | [people](4_class_diagrams/people.png) |
| Query engine, LLM clients, guidance, server (`basir.query`, `basir.guidance`, `basir.api`; planned) | [query_and_guidance](4_class_diagrams/query_and_guidance.png) |
| Guidance (`basir.guidance`, *as built*) | [guidance](4_class_diagrams/guidance.png) |
| Reliable directions (`basir.spatial.walked`, `basir.spatial.validate`, `basir.guidance.scoring`, *as built*) | [directions](4_class_diagrams/directions.png) |
| Smart querying (`Description`, `describe`, `Reranker`, *as built*, smart querying) | [query](4_class_diagrams/query.png) |
| Server and Console as built: apps, ingest, devices, live map, views, middleware (`basir.api`) | [api_console](4_class_diagrams/api_console.png) |
| Pipelines as built: the Airflow DAG file, steps, runner, Airflow client (`basir.pipelines`, `dags/`) | [pipelines](4_class_diagrams/pipelines.png) |
| Colour-only as built: MetricDepth, FeatureTracker, ColourOnlyEstimator, Relocaliser, relocalise, navigation | [colour_only](4_class_diagrams/colour_only.png) |
| Catalogue and tabs as built: Catalogue, CatalogueObject, merge, store methods, objects / guide routers, LiveMapRoutes | [catalogue_guide](4_class_diagrams/catalogue_guide.png) |
| Ask as built: session, LLM and speech clients, find_object tool and Locator, routes (`basir.ask`, `basir.api.ask`) | [ask](4_class_diagrams/ask.png) |

## 5. Deployment diagram — `5_deployment_diagrams/`

| Scope | Diagram |
| --- | --- |
| **Whole system**: where every part runs (phones, the Console process and its models, the stack by role) | [whole_system](5_deployment_diagrams/whole_system.png) |
| The laptop (Console, phone listener, GPU worker), the Docker stack (Postgres, MLflow, Airflow, statsd-exporter, Prometheus, Grafana, exporters; llm and speech in the `voice` profile, Langfuse in the `langfuse` profile), mounts and volumes, phones over Wi-Fi | [local_stack](5_deployment_diagrams/local_stack.png) |
