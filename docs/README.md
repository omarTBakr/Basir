# Basir documentation

One page per feature that's built, and a placeholder for each one that isn't. Start with [Setup](01-setup.md), then [Replay and point clouds](05-replay-and-pointcloud.md) for the geometry check. The UML (user stories, use cases, sequence and class diagrams) lives in [`software_engineering/`](../software_engineering/README.md).

## Built

| Page | Covers |
|---|---|
| [01 Setup and configuration](01-setup.md) | Prerequisites, `uv sync`, `check_env.py`, settings precedence and every setting key |
| [02 Geometry and camera conventions](02-geometry.md) | x right / y down / z forward, `T_world_cam`, depth factor 5000, per-sensor calibration, the consistency score |
| [03 Datasets](03-datasets.md) | `download_dataset.py`, the 18 TUM presets, the TUM folder format, `TUMDatasetSource`, the toy dataset |
| [04 Data versioning with DVC](04-data-versioning.md) | Tracked datasets, the local remote, the hardlink cache and `dvc unprotect` |
| [05 Replay and the point-cloud check](05-replay-and-pointcloud.md) | `replay.py`, `visualize_pointcloud.py`, fusion, the depth-consistency gate and its results |
| [06 Experiment tracking and tracing](06-experiment-tracking.md) | MLflow experiments, standard tags, parent / child pipeline runs and their tag schema; Langfuse tracing |
| [07 Pipelines](07-pipelines.md) | The Airflow DAG `phase0`, its tasks and retries, `run_pipeline.py`, `dag.json`, adding a DAG |
| [08 Local stack](08-local-stack.md) | Docker Compose services and ports, native Docker Engine for the GPU, stack settings, Grafana dashboards and panel ids |
| [09 Server and UI](09-server-and-ui.md) | FastAPI on :18000, the `/ws/stream/{device_id}` protocol, latest-frame queues, micro-batching, the GPU worker, `basir_*` metrics, the four pages |
| [10 Async processing](10-async-processing.md) | Why live frames use asyncio and pipelines use Airflow, and why not Celery |
| [11 Testing and code quality](11-testing.md) | pytest and the `network` marker, fixtures, ruff, mypy, CI and pre-commit |
| [12 Architecture and project structure](12-architecture.md) | Module map, the design rules, the file tree |
| [25 The phone page](25-phone-page.md) | Hold-to-ask and hands-free Ask on the phone, recording sessions in the TUM layout, reconnecting, wake lock, adaptive frame rate, battery and heat, resuming AR |
| [26 Keyframe memory](26-memory.md) | Keyframes from the stream, SigLIP 2 in pgvector, OWLv2 + SAM 2 at question time, "seen 3 min ago" with the picture, VRAM and timings |
| [27 Spatial memory (on TUM)](27-spatial-memory.md) | 3D position from the SAM 2 mask + depth + pose, places 0.5 m apart, worlds and the up axis, directions from where you stand, the 3D map marker, the TUM evaluation (median 11 cm, bearings 100 % within 30°) |
| [28 Latency](28-latency.md) | Where a question's time goes; models warm at start, "Let me look" at ~1 s, one mask, two-stage detection (1.57 → 0.63 s), required tool call for where-questions; what was tried and dropped (batching, smaller input, torch.compile, TensorRT) |
| [29 Guidance (on TUM)](29-guidance.md) | After a found answer: live directions, "Found it" with the mask (OWLv2 + SAM 2 + depth, 3D check), tracking, "it may have moved"; the budget (SAM 2 video does not fit) and the evaluation (IoU 0.86, found ≤ 3 s 80 %, moved 100 %) |
| [30 Smart querying](30-smart-querying.md) | "The white book", "the chair with the teddy bear": attributes, near and place in the tool call, every box a candidate, SigLIP 2 attribute / near / place scores, the local Gemma picture check on close calls; TUM smoke set 93 % (baseline 57 %); the realme recording guide for the gate |
| [31 The live pipeline under load](31-live-load.md) | `load_live.py` (N phones + questions + guidance), the GPU worker's priority lock (question > guidance > live > keyframe), the shared guidance budget, no WebSocket compression; answers 1.3–1.6 s p50 at 1–4 phones, 2 keyframes/s at 4; py-spy profile; the native-app decision (not now) |
| [32 Colour-only phones](32-colour-only.md) | Phones that send only colour: the depth / tracker benchmark (Depth Anything V2 Base + ORB/PnP chosen, RGB-D odometry dropped), the per-phone estimator, tracking segments, relocalising a session into the home world, the floor map + A* path, path guidance and the phone's guidance view |
| [33 Objects and Guide me tabs](33-objects-guide.md) | The background object catalogue (80 nouns, idle GPU only, merged by label and 3D position, mask thumbnails), the Objects tab, the Guide me tab and its API |
| [35 Independent phone sessions](35-separate-sessions.md) | `SEPARATE_SESSIONS` (on): each phone session has its own live map, world and memory scope; a phone's questions search only its own session, the Console all; no relocalisation into a shared home |
| [36 Pipelines](36-pipelines.md) | Why the Pipelines tab showed only geometry check; the colour-only evaluation pipeline (TUM + the newest phone recording at 4 Hz, gate), run on the laptop or from the tab |
| [37 Detector benchmark](37-detector-benchmark.md) | Eleven open-vocabulary detectors on 100 hand-checked frames (TUM + realme), scan and question jobs; OWLv2 base best for questions and near-best for the scan; the scan uses OWLv2 since 2026-12-09, questions keep Grounding DINO (end-to-end 93 % vs ~79 %) |
| [38 Reliable directions](38-directions.md) | Why the 2026-12-10 arrows pointed the wrong way (no motion sensors; 69° median error across a tracking drop vs 6° within one); trust levels with turn-and-find re-anchoring, shortest path along walked floor, one held action rule, every arrow checked against the camera; `scripts/eval_directions.py` |
| [39 Exact heading](39-exact-heading.md) | One precise angle to move (+ = right), its uncertainty cone, turned at screen rate by the phone's gyroscope; tracking drops bridged by the gyroscope so guidance never says lost; motion sensors required; REST and WebSocket heading feed for a robot; accuracy gate median ≤ 5°, 95 % ≤ 15° |
| [42 Front camera and unsure objects](42-front-camera-and-unsure-objects.md) | The selfie camera for faces only (both cameras, or one at a time), the phone owner's face learnt once and never asked about; Basir asks about objects it cannot name (OWLv2 objectness, close and centred, once every 2 min) and recognises what you named; hold to talk reopens its transcript socket |
| [43 The camera flip button](43-camera-flip.md) | A button on the streaming screen flips to the front camera (faces only); the back camera's tracking pauses instead of being lost, the pose turns with the gyroscope meanwhile, and flipping back resumes in the same space; front-camera faces get a place from their size |
| [44 The camera flip fixed, and people you can see](44-camera-flip-fix-and-people-ui.md) | The flip's black picture fixed (the video source set once, the other camera retried); the owner shown as You and greeted once after a flip; face boxes and chips on the phone, a People sheet to introduce and forget by typing, and In view now with Name this face on the Console's People tab |
| [45 Basir knows who you are; every prompt versioned](45-owner-name-and-versioned-prompts.md) | The owner's name, asked once after the face is learnt and kept across sessions, so "who am I?" is answered; `remember_my_name`; every LLM prompt in one registry, versioned in Langfuse; why the local llama server stays (the picture check) |
| [46 Answers made for listening; cloud defaults](46-spoken-answers-and-cloud-defaults.md) | Spoken answers never send the user to the screen; directions as a clock face and steps; Haiku by default with a 15 s Claude timeout; what really goes to the cloud; stale docs fixed |
| [47 The phone says its problems; answers without the internet](47-spoken-warnings-and-offline-answers.md) | Lost connection, low battery and heat said aloud and vibrated, never over Basir; Claude falls back to the local Gemma; a spoken apology when no model answers |
| [48 What is left after a session; surviving a restart](48-session-privacy-and-restart.md) | A session's end also forgets the Console monitor's conversations and deletes their Langfuse traces; faces blurred in recordings once they stop; sessions whose phone was here in the last 10 minutes kept through a Console restart |
| [49 GPU memory and the cold start, measured](49-gpu-memory-and-cold-start.md) | The local Gemma's context is not its cost (128 MiB for half the cache); every GPU process measured; the cold start is the Python environment on the USB drive (105 s against 3.8 s), and `scripts/local_env.sh` builds a copy on the laptop's disk |
| [56 Guidance that recognises the object by its looks](56-guide-by-looks.md) | The phone shows the object zoomed in (the whole keyframe a tap away) until guidance finds it, then only the live outline; each live box is compared with the stored picture (SigLIP 2), so a colour-only phone with an off pose still finds the object; threshold from the TUM pairs |
| [58 All Claude, and guidance that asks Claude about unsure looks](58-all-claude-and-unsure-looks.md) | The picture check moves to Claude and the local Gemma is off (its own stack profile); guidance asks Claude whether a box with unsure looks is the same object, and places a looks match without depth along the camera ray; SigLIP vs DINOv2 measured on the realme scan |
| [50 The two UIs reviewed and polished](50-ui-review.md) | A review of the Console and the phone page (contrast, tap targets, focus, TalkBack labels, reduced motion), then one set of design tokens for both, a bottom bar that always fits, translated accessible names, before and after screenshots |
| [55 Every frame tracked, depth only where it is kept](55-faster-tracking.md) | Why the realme walk kept restarting (the phone sent 3 frames a second, the laptop tracked 4 and each waited for depth), tracking every frame with depth only for kept frames, the phone's capture loop, measured on TUM and the recordings |
| [51 Every turn kept for review](51-review-log.md) | Each Ask turn (question, tool results, answer, which model answered, the picture shown with faces blurred) kept on the laptop in `review/` after the session ends, until deleted from the Conversations tab (`REVIEW_LOG`) |
| [52 Find answers that check themselves](52-find-that-checks-itself.md) | Every where-answer picture-checked (remembered places too; rejected ones forgotten), masks that are not one object not drawn, "that's not it" (`wrong_object`), follow-ups and known objects search instead of "I haven't checked", taught names found by their noun |
| [53 Why the live map is a mess, measured](53-live-map-clutter.md) | `scripts/replay_map.py` rebuilds a recording's map offline and scores clutter: 51 % of the realme map's points float in space another view saw as empty, and edge, range and seen-twice filters do not lower it: the keyframes are placed wrong, so the fix is the after-walk rebuild |
| [57 The room scan](57-home-scan.md) | Walk the room once: VGGT rebuilds it into the home room (keyframes with rebuilt poses and depth, objects placed in it, one-view things dropped); later sessions relocalise into it and "where is" answers from it; HOME_FROM_SCAN |
| [59 The robot: its Pi client and its 10-inch screen](59-robot-client-and-screen.md) | The robot program on the Pi (Lyra camera over the phone's wire format, pinned pairing, a localhost helper), the `/robot/` screen with Scan, Find and Camera tabs, depth for frames that bring their own LiDAR-map pose; no load balancer (one GPU) |
| [60 Robot navigation and the auto-scan](60-robot-navigation.md) | Why a hybrid (Nav2 + Basir's semantic layer) beats today's learned navigation models, with sources; the ROS 2 packages, the frontier scan node and the Gazebo home; measured scan time, map pose error, and the fixes; the room build from robot frames (since fixed, docs/61) |
| [61 Robot hardware bring-up](61-robot-hardware-bringup.md) | Wiring tables, first power-on, the guided self-test, the Pi setup (`robot/setup`), the two servos (smooth moves, calibration, looking down while driving), low obstacles from the camera's depth into Nav2, the LiDAR depth scale, the room built from the robot's own poses, go-to; Gazebo end to end: 1.6–2.1 min scans, 8.6–18 % violations, the 25 cm table kept in the costmap |
| [54 The after-walk map rebuild](54-map-rebuild.md) | VGGT against MASt3R-SLAM on the realme walk (VGGT: 9.5 % free-space violations against the live map's 51 %; MASt3R-SLAM lost track at 1.9 fps); the Pipelines tab's rebuild button lends it the GPU (Gemma and the worker stop, phones wait) and the 3D map shows the result upright |
| [41 People and session lifetime](41-people-and-session-lifetime.md) | People you introduce (or Basir asks about), recognised by face on the GPU (SCRFD + ArcFace), announced and found by voice; people and objects erased when the phone session ends (End session, or 2 min gone); People tab, Remove buttons, faces blurred in keyframes |
| [40 Guided walks and cues](40-guided-walks-and-cues.md) | A guided test walk on the phone: scripted steps spoken and marked in the recording, every Ask question saved with it, `score_walk.py` scores each step; the exact heading as sound (pitch, stereo side, on-track tick) and vibration patterns (right / left / behind), with Try the cues |
| [34 The phone page, decluttered](34-phone-ui.md) | The UI review (low vision, voice first): one primary action per screen, a Settings panel for language / voice / hands-free / record / technical status, Settings + Stop in the stream view, Arabic right-to-left, 48 px+ targets, "depth estimated by the laptop", the hidden full-screen guidance placeholder |
| [24 Ask: voice and text, Arabic and English](24-ask-voice.md) | Speech to text (Whisper), Gemma 4 on llama.cpp with the `find_object` tool, text to speech, barge-in, the phone's hold-to-ask button, GPU memory |

## Planned, not built

| Page | Covers |
|---|---|
| [21 Perception, spatial memory, query and guidance (planned)](21-planned-perception-memory-query.md) | Object-level memory, 3D spatial memory and directions, re-acquisition, smart querying |
| [22 ARCore phone app](22-planned-arcore-phone-app.md) | The Android app that streams pose, depth and video to the server |
| [23 Robot integration](23-planned-robot-integration.md) | ROS 2 and Nav2 paths to remembered objects |

## Status by feature

| Feature | Status |
|---|---|
| Setup: environment, TUM data, geometry, frame source, replay, point-cloud check, MLflow + Langfuse wiring, DVC, Airflow pipeline, local stack | **Built**, final visual check pending |
| L1 temporal memory: keyframes, SigLIP embeddings in pgvector, query-time detection + SAM 2 mask, "seen 42 s ago" answers, Console Ask tab | **Built** ([26](26-memory.md)); the 30-query evaluation is pending |
| Small objects and speed: more frames searched, tile embeddings, ingest detection only if needed | The object catalogue and Objects tab are **built** ([33](33-objects-guide.md)); small-object tiling is planned |
| L2 spatial memory: 3D positions from mask + depth + pose, grouped sightings, bearing + distance directions | **Built on TUM** ([27](27-spatial-memory.md)): median 11 cm, bearings 100 % within 30°; the phone AprilTag home frame is next |
| Re-acquisition and segmentation: live guidance, "Found it!" mask, tracking, moved-object handling | **Built on TUM** ([29](29-guidance.md)), plus floor-path guidance and the Guide me tab ([32](32-colour-only.md), [33](33-objects-guide.md)) |
| Smart querying: LLM query parsing, hybrid retrieval, VLM reranking | **Built** ([30](30-smart-querying.md)); the realme gate waits on the recording |
| Real-time live pipeline: phone streaming to the laptop, async workers, latency budget | **Built** ([31](31-live-load.md)); colour-only phones estimated on the laptop ([32](32-colour-only.md)) |
| Robot integration: ROS 2, Nav2 paths (L3) | Planned |
| Evaluation and hardening (ongoing) | Planned |

## Conventions for these pages

- Every command shown exists in the repo; run Python scripts as `uv run python scripts/<name>.py`.
- Paths are relative to the repository root.
- When a feature lands, its page is updated in the same change, and a placeholder page becomes a real one.
