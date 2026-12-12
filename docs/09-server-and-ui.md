# Server and UI

One process runs the **Basir Console**: it takes frames from several phones at once, runs them on the GPU, shows each phone's colour and depth live, fuses a live 3D map, exports Prometheus metrics at `/metrics` and brings MLflow, Airflow and Grafana into one web UI.

The code is in [`basir/api`](../basir/api/__init__.py).

## Run it

```bash
uv run python scripts/serve.py                         # Console http://127.0.0.1:18000 + phone listener https://<lan-ip>:18001
uv run python scripts/serve.py --no-lan                # no phone listener on the LAN
```

Then open **Devices** and follow the steps (see [Connect a phone](#connect-a-phone)).

On start-up the app spawns the GPU worker and waits until its model is loaded, then starts the batcher; on shutdown it stops both and the live map tasks.

## Listeners: the Console stays on the laptop, phones come in over Wi-Fi

| Listener | Address | Serves |
|---|---|---|
| Console | `127.0.0.1:18000` | Every page, `/metrics`, the Live and map sockets, and `/ws/stream` **without** a token for local programs (the simulator); browsers on other sites are refused (see [Security](#security)) |
| Phones | `INGEST_HOST:INGEST_PORT` (`0.0.0.0:18001`), HTTPS | Only the phone page (`/`), pairing (`/pair`), `/ws/stream/{device_id}` (token required) and `/healthz` |
| MLflow UI | `127.0.0.1:18002` | A frameable copy of MLflow for the Experiments tab |
| Airflow UI | `127.0.0.1:18003` | A frameable copy of the Airflow UI for the Pipelines tab |

All four run in one process and share one state (frame queues, devices, live maps), built by `basir.api.app.create_app`; `basir.api.ingest.create_ingest_app` and `basir.api.embed.create_proxy_app` make the other three. Nothing but the phone stream is reachable from the network.

## Connect a phone

Nothing is installed on the phone: the phone listener serves a **phone page** that pairs and streams from Chrome ([`basir/api/phone`](../basir/api/phone/index.html)). The **Devices** tab walks through it one step at a time and moves to the next step by itself:

1. **Open Basir on the phone.** Same Wi-Fi as the laptop; scan the QR code on the Devices tab (it holds `https://<lan-ip>:18001/`). Chrome warns once about the self-signed certificate: *Advanced*, *Proceed*. The step completes when the phone opens the page.
2. **Approve the phone.** The page asks to pair (`POST /pair` with its device ID) and shows a 4-digit code; the Devices tab shows the same code with **Approve** / **Deny**. On approval the phone collects its token (`GET /pair/{id}`, handed over once) and keeps it in the browser.
3. **Start streaming on the phone.** **Start AR stream** sends colour, depth and the phone's position (WebXR `immersive-ar` with `camera-access` and `depth-sensing`, about 5 frames/s); **Start camera stream** sends colour only (any browser, about 10 frames/s).
4. **Done.** Links to Live and the 3D map. Next time the phone opens the page with its stored token and only has to tap Start; a forgotten phone pairs again by itself.

**What the phone needs.** Chrome. For depth and the 3D map: an ARCore phone with *Google Play Services for AR* and the ARCore Depth API (realme 14 / 15). Without WebXR the page offers the camera stream only. A native app ([ARCore phone app](22-planned-arcore-phone-app.md)) comes later for higher frame rates and background streaming; it will speak the same protocol and pairing.

**HTTPS.** Phone browsers allow the camera and WebXR only on secure pages, so the phone listener serves HTTPS with a self-signed certificate made at start-up for the laptop's LAN address ([`tls.py`](../basir/api/tls.py), kept in `<DATA_DIR>/certs/`, remade when the address changes). `INGEST_TLS=false` turns it off.

**Pose and depth from WebXR.** The page converts WebXR's camera (y up, looking down -z) to Basir's camera convention (y down, z forward), takes the intrinsics from the view's projection matrix, and samples depth on a 160-column grid aligned with the colour image, in millimetres. WebXR's world is y-up: set *World up axis* to **Y (ARCore)** in the 3D map.

**Tokens.** Only a token's SHA-256 hash is stored, in `<DATA_DIR>/devices.json` (git-ignored), with when it was made and when it expires (`TOKEN_TTL_DAYS`, default 30; the Devices tab shows it). The phone sends it as the first WebSocket message, `{"type": "auth", "token": "bsr_..."}`, or as `Authorization: Bearer ...`; a missing, wrong or expired token is closed with code **1008** and the phone pairs again. **Forget** on the Devices tab revokes it. *Advanced: pair by hand* creates a token for a client that can't ask to pair.

**Which network.** The phone joins the same Wi-Fi as the laptop: the router the laptop is on, or a hotspot the laptop shares. The Devices tab shows one QR code per network the laptop is on, and the certificate covers every one of those addresses.

**Firewall.** On Fedora, a hotspot the laptop shares (NetworkManager zone `nm-shared`) blocks its clients until the port is allowed once: `sudo firewall-cmd --zone=nm-shared --add-port=18001/tcp` (add `--permanent` to keep it). For the router's network the Workstation zone already allows high ports; otherwise `sudo firewall-cmd --add-port=18001/tcp`. "This site can't be reached" on the phone means the firewall or the network, not the page.

**Embedded MLflow and Airflow.** MLflow sends `X-Frame-Options: SAMEORIGIN` and both UIs load assets from absolute paths, so the Console can neither frame them directly nor host them under a prefix. Each gets its own loopback port that forwards requests and replaces the upstream frame headers with a CSP `frame-ancestors` that names only the Console's origins ([`embed.py`](../basir/api/embed.py), see [Security](#security)). The MLflow copy runs only when `MLFLOW_TRACKING_URI` is an HTTP server. Airflow's UI works at the root of its port with no `base_url` set (it takes its base path from the request); log in once inside the frame as `admin`, and the session cookie (127.0.0.1, `SameSite=Lax`) is shared with the Console's site.

## Security

The Console has no login: it trusts whoever can reach `127.0.0.1`. The checks below keep a website open in the laptop's browser, or another device on the Wi-Fi, from using that trust.

| Threat | Guard |
|---|---|
| DNS rebinding (a site's name re-pointed at 127.0.0.1) | The Console and the embed proxies accept only `Host: 127.0.0.1` or `localhost` (`TrustedHostMiddleware`, 400 otherwise). The phone listener accepts any IP literal (phones connect by address), `localhost` and `*.local`, but no other domain name. |
| A site opening `/ws/view` (camera), `/ws/map` or `/ws/stream`, or posting to pair, revoke, approve, deny, reset or save (CSRF) | `OriginGuard` ([`middleware.py`](../basir/api/middleware.py)) on every listener: a WebSocket handshake or a POST/PUT/PATCH/DELETE whose `Origin` is not the listener's own origin (same host and port as `Host`) is refused (403; `Origin: null` too). Browsers always send `Origin` on WebSockets and cross-origin POSTs, and HTMX posts are same-origin, so the Console keeps working. A request without `Origin` comes from a local program and passes, unless `Sec-Fetch-Site` says another site sent it. |
| Tokenless `/ws/stream` on the Console | Kept, for the phone simulator and other local programs. Browsers cannot omit `Origin`, so only the Console's own pages could use it from a browser; a local program can already read `devices.json`, so a token would not stop it. Phones always use the LAN listener, where a token is required. |
| Script injection through device or run names | The Live and 3D map pages build `<select>` options with `textContent`, never `innerHTML`; Jinja escapes everything in the templates. |
| Clickjacking through the MLflow and Airflow copies | `Content-Security-Policy: frame-ancestors http://127.0.0.1:<console> http://localhost:<console>` replaces the upstream frame headers. The proxies send the upstream its own `Host`, `Origin` and `Referer` and drop `Forwarded`/`X-Forwarded-*`, allow only GET, HEAD, POST, PATCH and DELETE, cap request bodies at 16 MB, and rewrite `Location` to a path on the proxy (a redirect to any other origin becomes `/`). |
| Tokens in logs | Tokens never travel in the URL (`?token=` is refused), and `scripts/serve.py` adds a filter to uvicorn's loggers that replaces `bsr_...` and `token=...` with `[redacted]`. Both apps give every request a request ID (`RequestIDMiddleware`, echoed as `X-Request-ID` and printed in the pairing, connect and refusal log lines) and record HTTP metrics, so `/pair` shows up in `basir_http_requests`. |
| Stolen or forgotten phones | Tokens expire after `TOKEN_TTL_DAYS` (default 30); **Forget** revokes one at once. The token file is written under a lock to a unique temp file and swapped in with `os.replace`, so concurrent pairing and revoking never lose an entry. |

**File permissions.** `devices.json` and the TLS key are given mode `0600`, but on the NTFS data drive (`ntfs3`, mounted `uid=1000` with no permission mapping) `chmod` does nothing and every local user who can read the mount can read them. There is no separate setting for their location yet; `DATA_DIR` moves them, but also moves datasets and outputs. Until `DEVICES_FILE` / `CERTS_DIR` settings exist, keep the whole `DATA_DIR` on the NVMe (ext4/btrfs) if other people use the laptop.

## Tabs

The sidebar comes from one registry, [`tabs.py`](../basir/api/tabs.py). **Adding a feature** = a router module with its page at `/<key>`, a template, and one `Tab(...)` entry. A tab with a `phase` is greyed out and its page says what it will do.

| Group | Tab | Shows |
|---|---|---|
| Operate | **Live** (`/live`, also `/`) | The chosen phone's **colour and depth side by side** (depth colourised, near = red, with a range slider), a stats bar (received / shown fps, latency, dropped, queue, pose), and every phone's numbers below |
| Operate | **3D map** (`/map`) | The phone's **live map** growing as it walks, with the camera trail; or a saved run's `.ply` from MLflow; or a local `.ply`. Point size, colour (camera / height), up axis (Z for TUM, Y for ARCore), trail, follow. **Save** writes `.ply` + trajectory and an MLflow run; **Reset** clears the map |
| Operate | **Ask** (`/ask`) | Questions by voice (hold to talk, or the space bar) or text, in Arabic or English; the answer is written and spoken. Language picker (auto / English / العربية) and voice on / off ([Ask](24-ask-voice.md)) |
| Operate | **Devices** (`/devices`) | A step-by-step guide to connect a phone (QR code, approve with a code, start), connected phones and paired phones (forget) |
| Observe | **Conversations** (`/conversations`) | Every Ask conversation live, from phones, the Ask tab and the API: transcript, question audio, the messages sent to Gemma, tool calls and results, the answer, each spoken sentence with audio, timings, errors; the llm and speech services' status; the Ask server log ([Ask](24-ask-voice.md#watching-and-debugging-the-conversations-tab)) |
| Observe | **Dashboards** (`/dashboards`) | Grafana panels and whole dashboards, embedded in kiosk mode, plus whether Grafana, Prometheus and its scrape of this server are up. Panels are listed in [`grafana.py`](../basir/api/grafana.py) |
| Observe | **Experiments** (`/experiments`) | MLflow summary: what runs now, the latest run per experiment with pass / fail and key metrics. **Full UI** shows MLflow itself in the page; **Open in new tab** links to it |
| Observe | **Pipelines** (`/pipelines`) | Airflow DAG runs (running first) with each task's state, then recent pipeline runs from MLflow with their DAG drawn and every step coloured by its Airflow state (queued, running, up for retry, failed, upstream failed, ...), linking to the run in Airflow and MLflow. **Full UI** shows the Airflow UI in the page ([Pipelines](07-pipelines.md)) |
| Coming later | Objects (Phase 2), Guide me (Phase 4), Robot (Phase 7) | What each will do |

The header shows a dot per service (MLflow, Airflow, Grafana, Prometheus, LLM, Speech) and the GPU utilization, refreshed every 15 s. Every external service is optional: when one is down its section says *not reachable* and the rest still works. Pages are server-rendered Jinja2 with [HTMX](https://htmx.org) 2.0.4; the 3D map uses [three.js](https://threejs.org) 0.160.0 (both pinned, from a CDN); light and dark themes.

## Live view

The browser opens **`/ws/view/{device_id}`** only while the Live tab shows that phone, so no frames go to the laptop's browser otherwise ([`viewer.py`](../basir/api/viewer.py)). Every phone's newest frame is kept (`LatestFrames`); the socket sends it at most `VIEW_MAX_FPS` (15) times a second:

| Message | Content |
|---|---|
| binary `C` + JPEG | Colour, as the phone sent it |
| binary `D` + PNG | Depth colourised with turbo (near = red, far = blue, no reading = dark grey), when the phone sends depth |
| text JSON `{"type": "stats", ...}` | The phone's numbers, `shown_fps`, `pose`, `colour` and `depth` sizes; `connected: false` when it's gone |

The browser sends `{"depth_max_m": 3.0}` to set the far end of the colour scale (default 3 m).

## Live map

Each phone that sends **depth, pose and intrinsics** gets a live map ([`mapping.py`](../basir/api/mapping.py), [`basir/spatial/live_map.py`](../basir/spatial/live_map.py)):

1. **Keyframe gate.** A frame is fused only when the camera moved at least `MAP_KEYFRAME_M` (5 cm) or turned at least `MAP_KEYFRAME_DEG` (5°) since the last keyframe.
2. **Fusion off the ingest path.** One task per phone fuses in a thread; while it works, only the newest waiting frame is kept (latest wins), so the stream never waits for the map.
3. **Points.** Depth is back-projected at its own resolution (intrinsics are scaled), between 0.2 and 4 m (3.5 m for depth estimated by the laptop), with a pixel stride that keeps about 160 columns, then moved to the world with the pose. Two filters keep the cloud clean:
   - **Depth edges:** a pixel is kept only if its 4 neighbours are within 4 % of its depth. Pixels at a step (a table edge in front of a wall) would otherwise smear into streaks between the two surfaces.
   - **Colour:** each point takes its colour from the full-size picture, not from a copy shrunk to the depth's size.
4. **Voxel map.** Points are averaged per `MAP_VOXEL_M` (2 cm) voxel, up to `MAP_MAX_POINTS` (2 M). A voxel is **shown only once `MAP_MIN_OBS` (2) keyframes saw it**, so a one-frame outlier never appears. Each insert returns only the voxels that just became shown, with their averaged position and colour.
5. **Streaming.** **`/ws/map/{device_id}`** sends `{"type": "meta", "voxels", "voxels_shown", "keyframes", "voxel_m", "trail", "up"}`, the whole map as binary `P` messages (`"P"` + uint32 count + float32 xyz + uint8 rgb, little-endian), then per keyframe the new voxels and `{"type": "stats", "voxels", "keyframes", "camera", "fuse_ms"}`. `{"type": "reset"}` follows a reset; `{"type": "resync"}` asks a stalled browser to reconnect; `{"type": "up", "up"}` follows a change of the world's up axis (a colour-only phone's gravity settling).

6. **Worlds and pacing.** Each tracking segment of a colour-only phone is fused into its own map, off screen.
   - **The screen keeps the map that shows the most.** It moves to another segment only once that segment has
     `MAP_SWITCH_KEYFRAMES` (5) keyframes **and** more shown voxels than the map on screen. A short segment after a
     tracking loss no longer blanks the view for a fragment.
   - **A merge folds in.** When the tracker merges a segment back (docs/32), every voxel of it (with its observation
     counts) is moved into the parent map by the merge transform. Viewers get only the voxels that became visible,
     as an append, not a reset. If the merged segment was the one on screen, the merged map replaces it in one go.
   - Up to 6 segments are kept off screen. The smallest go first; the largest is never dropped.
   - A new connection replaces the map at once.
   - `up` goes out at most every 2 s, and only when it turned ≥ 2°.
   - A viewer whose queue (256) is full loses queued text first. It is told to `resync` only when points overflow.

**The viewer** (`static/map.js`, three.js):

- Messages are handled in animation frames, about 8 ms' worth at a time, so a burst never stalls the socket. On a `resync` the old points stay on screen until the new snapshot arrives.
- **Navigation** (a help line sits at the bottom of the map):
  - drag turns around the target; right-drag pans;
  - **the wheel flies towards the point under the pointer** (20 % of the way per notch). With nothing under the
    pointer it flies through, so it never gets stuck at the orbit centre;
  - the page never scrolls under the map;
  - **double-click** a point to look at it and orbit around it;
  - **W A S D** or the arrow keys fly, **Q E** go down and up, and Shift is faster;
  - **Frame all** shows the whole map again.
- **Follow camera** moves the view with the phone, keeping the user's angle. Any drag, wheel or key turns it off.
- Only the first map of a phone or file moves the camera. Later segment switches, merges and reconnects keep the
  view. A dropped socket reconnects and keeps the points until the new snapshot arrives.

- **Up: Auto** (the default) turns the map so the server's `up` is the screen's up, so the floor lies on the grid for any phone. *Z* and *Y* force an axis for saved clouds.
- Camera colours are converted from sRGB to linear before drawing; before, they looked washed out.
- Points are soft round discs about 1.6 voxels wide (the size slider scales them), not square sprites that alias at a distance.
- New voxels are uploaded as a partial buffer range instead of the whole buffer.

| Endpoint | Does |
|---|---|
| `POST /api/map/{device}/save` | Writes `outputs/live_map/<device>-<time>.ply` and `.trajectory.csv`, logs both to an MLflow run in experiment `console-live-map` |
| `POST /api/map/{device}/reset` | Clears the map and the trail |
| `GET /api/map/sessions` | Phones with a map and their sizes |
| `GET /api/map/runs` | Recent runs of `phase0-pointcloud` and `console-live-map` |
| `GET /api/map/runs/{run_id}/cloud` | That run's first `.ply` as one `P` message (voxel-thinned to at most 600 k points) |

**Load test without a phone.** `uv run python scripts/simulate_phones.py 2` replays `fr1/desk` as two phones on the Console's loopback listener (no token there), with depth and pose, so the Live view and the live map work too:

| `simulate_phones.py` option | Default | Does |
|---|---|---|
| `phones` | | Number of simulated phones |
| `--fps` | 15 | Frames per second per phone; 0 = as fast as possible |
| `--dataset` | `fr1/desk` | Preset key or dataset folder |
| `--duration` | 30 | Seconds to stream |
| `--max-frames` | 300 | Frames loaded and looped |
| `--url` | `ws://127.0.0.1:18000` | Server WebSocket base URL |
| `--colour-only` | off | Send only the colour picture and the gravity from the sequence's `accelerometer.txt`, like a phone without AR ([docs/32](32-colour-only.md)) |
| `--device` | | One phone with this device id instead of `phone-1`, `phone-2`, … |

It prints per phone: frames sent and fps, results, dropped, errors, mean and max batch size, server latency p50 / p95 and round trip p50 / p95.

## Multi-phone ingest

```mermaid
flowchart LR
  p1["phone 1"] -- "JPEG + JSON header" --> ws1["WebSocket<br/>/ws/stream/phone-1"]
  p2["phone 2"] --> ws2["WebSocket<br/>/ws/stream/phone-2"]
  ws1 --> q1["queue phone-1<br/>latest frame wins"]
  ws2 --> q2["queue phone-2<br/>latest frame wins"]
  q1 & q2 --> batcher["batcher<br/>≤ 8 frames or 20 ms"]
  batcher -- "pipe" --> gpu["GPU worker process<br/>(spawn, model loaded once)"]
  gpu --> batcher
  batcher -- "result" --> ws1 & ws2
```

- **One small queue per phone, newest frame wins** ([`framebus.py`](../basir/api/framebus.py)). The queue holds `INGEST_QUEUE_SIZE` frames (default 2). When a phone sends faster than the GPU keeps up, the oldest waiting frame is dropped and counted (`basir_frames_dropped_total`). A late frame is worth less than a fresh one for guidance, so latency stays bounded instead of growing with a backlog.
- **One GPU worker, micro-batched across phones** ([`batcher.py`](../basir/api/batcher.py)). A batch closes at `BATCH_MAX_SIZE` frames (8) or `BATCH_MAX_WAIT_MS` (20 ms) after its first frame, whichever comes first, so frames from several phones share one GPU call. The batcher takes frames round-robin across phones, rotating who goes first, so no phone is always last. A failed batch is logged and skipped.
- **A separate GPU process** ([`worker.py`](../basir/api/worker.py)). The worker is started with `spawn`; torch is imported and the model loaded only there, once, with a warm-up call. The server process never initialises CUDA. Batches go over a pipe as lists of JPEG bytes, one batch in flight at a time.
- **Results go back on the same socket**, tagged with the phone's own `seq`.
- **Swappable.** The queues sit behind the `FrameBus` interface and the worker behind `InferenceBackend`, so Redis Streams or a second GPU can replace them without touching the WebSocket code.
- **Stub model plus the perception models.** `StubModel` decodes each JPEG, resizes it to 224x224 and runs one 3x3 convolution, so the live frame timings stay comparable. With `PERCEPTION_MODEL=siglip` (the default) the same process also holds SigLIP 2, Grounding DINO and SAM 2 and answers typed requests (`embed_images`, `embed_text`, `detect`, `segment`) through `ProcessBackend.request`, for the keyframe memory ([26](26-memory.md)). Tests use `PERCEPTION_MODEL=stub`.

## Wire protocol

Each phone holds one WebSocket at **`/ws/stream/{device_id}`**. The format is defined in [`basir/api/protocol.py`](../basir/api/protocol.py).

**Device IDs** are 1 to 64 characters of `A-Z a-z 0-9 . _ -`. An invalid ID, or one that's already connected, is closed with code **1008** (policy violation).

**Phone → server:** one **binary** message per frame (protocol v2; v1 clients that send no depth keep working).

```text
+---------------+---------------------+--------------------+------------------------------------+
| header length | JSON header (UTF-8) | JPEG bytes         | depth (optional): uint16           |
| (uint32, BE)  |                     | (colour image)     | little-endian, width x height      |
+---------------+---------------------+--------------------+------------------------------------+
```

| Header field | Required | Meaning |
|---|---|---|
| `seq` | yes | Per-phone frame counter |
| `timestamp` | yes | Sensor time in seconds |
| `pose` | no | `T_world_cam` as 16 numbers, row-major 4x4 (see [Geometry](02-geometry.md)) |
| `intrinsics` | no | `{"fx", "fy", "cx", "cy", "width", "height"}` of the colour image |
| `depth` | no | `{"width", "height", "scale"}`; `scale` = metres per unit (ARCore DEPTH16: `0.001`) |
| `jpeg_bytes` | with `depth` | Length of the JPEG part, so the depth that follows can be found |
| `up` | no | The world's up direction, 3 numbers (default `[0, 1, 0]`, WebXR; TUM replays send `[0, 0, 1]`) |
| `world` | no | Name of the world the pose is in (`[A-Za-z0-9_-]`, up to 64); default: the session itself. Positions are compared and directions given only within one world ([27](27-spatial-memory.md)) |

Without `depth`, everything after the header is the JPEG. The live map needs `depth`, `pose` and `intrinsics`.

**Server → phone:** one **text** message (JSON) per processed frame.

```json
{"device": "phone-1", "seq": 17, "batch_size": 3, "queue_ms": 4.1,
 "inference_ms": 6.3, "latency_ms": 12.0, "dropped": 2}
```

| Field | Meaning |
|---|---|
| `queue_ms` | Receipt on the server → batch sent to the worker |
| `inference_ms` | The whole batch inside the worker |
| `latency_ms` | Receipt on the server → result ready |
| `dropped` | How many of this phone's frames were replaced by newer ones so far |

A malformed message (not binary, bad header, payload not a JPEG, depth of the wrong size) is answered with `{"error": "..."}` and the connection stays open.

## Metrics

All metrics have the prefix `basir_`, are served at `/metrics`, scraped by Prometheus every 5 s and shown on Grafana's *Basir server* dashboard. **The names are a contract with that dashboard; don't rename them.**

| Metric | Type | Labels | Meaning |
|---|---|---|---|
| `basir_http_requests_total` | counter | `method`, `path`, `status` | HTTP requests; `path` is the route template, not the raw path |
| `basir_http_request_seconds` | histogram | | HTTP request duration |
| `basir_ws_connections` | gauge | | Phones connected |
| `basir_frames_received_total` | counter | `device` | Frames received |
| `basir_frames_dropped_total` | counter | `device` | Frames replaced by a newer one before inference |
| `basir_queue_depth` | gauge | `device` | Frames waiting for inference |
| `basir_batch_size` | histogram | | Frames per GPU batch |
| `basir_inference_seconds` | histogram | | GPU worker time per batch |
| `basir_frame_latency_seconds` | histogram | | Frame receipt to result |
| `basir_viewers` | gauge | `kind` | Browser sockets watching a phone (`live`) or its map (`map`) |
| `basir_map_voxels` | gauge | `device` | Voxels in the phone's live map |
| `basir_keyframes_fused_total` | counter | `device` | Keyframes fused into the live map |
| `basir_map_update_seconds` | histogram | | Time to fuse one keyframe |

**Request IDs.** Every HTTP request and WebSocket connection gets an `X-Request-ID`, echoed in the response (or WebSocket accept) headers. A client-supplied ID is kept when it's 1 to 128 printable characters; otherwise a new one is generated.

## Modules

| Module | Holds |
|---|---|
| `app` | The Console app factory; the lifespan starts the GPU worker, batcher and live maps |
| `tabs` | The tab registry the sidebar and the "coming later" pages read |
| `protocol` | The wire format |
| `rgbd` | Decoding colour and depth, the depth PNG, the binary point format |
| `framebus` | Per-phone latest-frame-wins queues (`FrameBus`, `InProcessFrameBus`) |
| `batcher` | Micro-batching across phones and result routing |
| `worker` | The spawned GPU process (`InferenceBackend`, `ProcessBackend`) and `StubModel` |
| `devices` | Connected phones and their rolling statistics |
| `ingest` | The `/ws/stream/{device_id}` endpoint and the phone-only LAN app |
| `tokens`, `pairing`, `tls`, `lan` | Per-phone tokens (hashed), pairing requests, the self-signed certificate, the LAN address |
| `phone/` | The phone page: pairing, camera and WebXR AR streaming |
| `viewer` | Newest frame per phone and the `/ws/view` Live socket |
| `mapping` | Live map fusion, `/ws/map` and the map APIs |
| `embed` | The frameable MLflow / Airflow proxies |
| `metrics` | Metric definitions, HTTP timing and `/metrics` |
| `middleware` | Request IDs |
| `mlflow_view`, `airflow_view` | Read-only summaries of MLflow runs and Airflow DAG runs (via its REST API) for the UI |
| `dag` | `dag.json` parsing and SVG layout |
| `services`, `grafana` | Grafana / Prometheus reachability, and which panels are embedded |
| `phone_simulator` | Simulated phones replaying a dataset over WebSocket (load tests and the test suite) |
| `ui`, `devices_page` | Pages and HTMX fragments |

Why frames go through asyncio queues rather than a task queue is explained in [Async processing](10-async-processing.md).
