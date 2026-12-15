# Local stack

One Docker Compose project runs the services around Basir: experiment tracking (MLflow), pipeline orchestration (Apache Airflow), monitoring (Prometheus, Grafana and exporters) and, in the `voice` profile, the [Ask](24-ask-voice.md) feature's LLM and speech services, and in the `langfuse` profile, [Langfuse](06-experiment-tracking.md#self-hosted-in-the-stack) (Ask traces and versioned prompts). Everything binds to `127.0.0.1`, images are pinned, every long-running container has a healthcheck, and data lives in named volumes (MLflow artifacts stay on the host, in `mlartifacts/`).

## Commands

```bash
scripts/stack.sh up             # build, start, wait until every container is healthy (up to 20 min), print the URLs
scripts/stack.sh up --voice     # also speech (Whisper + TTS) on the GPU
scripts/stack.sh up --voice --local-llm   # and llm (llama.cpp, Gemma 4): only for LLM_PROVIDER=local (docs/58)
scripts/stack.sh up --langfuse  # also Langfuse (UI :13001); the flags combine
scripts/stack.sh status         # containers, URLs and Prometheus target health
scripts/stack.sh logs mlflow    # follow one or more services' logs (all without a name)
scripts/stack.sh down           # stop (voice services too); volumes are kept
```

Then point Basir at the MLflow server with `MLFLOW_TRACKING_URI=http://127.0.0.1:15000` in `env/.env`. Without it, runs go to the local SQLite file as before (the tests always use SQLite).

## Native Docker Engine, for the GPU

The stack runs on the **native Docker Engine** (Docker context `default`), because Docker Desktop's VM can't reach the GPU.

```bash
sudo systemctl start docker     # start the engine; stack.sh says so when it can't reach it
docker context ls               # `default` is the native engine
```

Set `BASIR_DOCKER_CONTEXT` to use another context. The GPU exporter also needs the **NVIDIA Container Toolkit**.

## Layout

The Docker files live under `Docker/`, one subdirectory per service, tied together by a single Compose file. The env files live under `env/`.

```text
Docker/
├── docker-compose.yml           # the whole stack; scripts/stack.sh runs it
├── postgres/                    # creates the mlflow and airflow databases
├── mlflow/                      # MLflow server image (Postgres driver, migrates its schema on start)
├── airflow/                     # Airflow image (+ Basir's environment) and its five services
├── statsd-exporter/             # Airflow's StatsD metrics -> Prometheus (mappings.yml)
├── prometheus/                  # prometheus.yml: the scrape targets
├── grafana/                     # datasource + dashboard provisioning, dashboard JSON
└── <service>/                   # one folder per further service
env/
├── .env.example                 # Basir settings template (see Setup)
├── .env                         # your Basir settings (git-ignored)
├── stack.env.example            # stack passwords and ports template
└── stack.env                    # created by `scripts/stack.sh up` (git-ignored)
```

## Services

| Service | URL | What it does |
|---|---|---|
| **MLflow** | http://127.0.0.1:15000 | Tracking server on Postgres; migrates its schema on start and stores artifacts in `mlartifacts/` on the host. Accepts the Host headers `127.0.0.1`, `localhost` and `mlflow` (how Airflow's tasks reach it) and rejects others (`--allowed-hosts`, MLflow's DNS-rebinding guard) |
| **Airflow** | http://127.0.0.1:18080 | Runs the [pipelines](07-pipelines.md): web UI and REST API (`/api/v2`), user `admin`, password `AIRFLOW_ADMIN_PASSWORD` in `env/stack.env` |
| **Grafana** | http://127.0.0.1:13000 | Dashboards; anonymous viewers allowed and embedding on, admin login in `env/stack.env` |
| **Prometheus** | http://127.0.0.1:19090 | Scrapes the host, GPU, Postgres, Airflow and the Basir server; keeps 30 days |
| **Postgres** | `127.0.0.1:15433` | Databases `mlflow`, `airflow` and `basir` (the keyframe memory, with pgvector). Image `basir/postgres:17.10-pgvector0.8.7`, built from `Docker/postgres/Dockerfile`: Alpine plus a pinned pgvector, Alpine because the volume's collation is musl's ([26](26-memory.md#2-where-they-are-stored)). 15433 because 5432 is often taken by a system Postgres |
| node-exporter | `127.0.0.1:19101` | Host metrics (CPU, memory, disks incl. the data drive, network) |
| gpu-exporter | `127.0.0.1:19835` | NVIDIA GPU metrics (`nvidia-smi`) |
| postgres-exporter | `127.0.0.1:19187` | Postgres metrics |
| statsd-exporter | `127.0.0.1:19102` | Airflow's StatsD metrics (UDP 9125 inside the network) as Prometheus metrics |
| **llm** (`--local-llm`) | http://127.0.0.1:18085 | llama.cpp server (`server-cuda12-b11749`) with Gemma 4 E4B Q4_0 (`ggml-org/gemma-4-E4B-it-GGUF`), OpenAI-compatible API with tool calls; model in the `llm-models` volume (4.6 GB on first start) |
| **langfuse-web / -worker** (`--langfuse`) | http://127.0.0.1:13001 | Langfuse 4.76 with ClickHouse (2 GB cap), Redis (noeviction) and MinIO, none on a host port; database `langfuse` in the stack's Postgres ([06](06-experiment-tracking.md#self-hosted-in-the-stack)) |
| **speech** (`--voice`) | http://127.0.0.1:18090 | Whisper large-v3-turbo speech to text and tiny-voca / Piper text to speech, Arabic and English ([speech/](../speech/README.md)); models in the `speech-models` volume (about 2 GB) |

### Prometheus targets

| Job | Target | Interval |
|---|---|---|
| `prometheus` | `127.0.0.1:19090` | 15 s |
| `node` | `127.0.0.1:19101` | 15 s |
| `gpu` | `127.0.0.1:19835` | 15 s |
| `postgres` | `127.0.0.1:19187` | 15 s |
| `airflow` | `127.0.0.1:19102` (statsd-exporter) | 15 s |
| `basir` | `127.0.0.1:18000` (`/metrics`) | 5 s |
| `llm` | `127.0.0.1:18085` (llama.cpp `/metrics`; DOWN without `--local-llm`) | 15 s |

**The `basir` target is DOWN** until the Basir server runs on port 18000 (`uv run python scripts/serve.py`). That's expected. `uv run pytest -m network` checks that every other target is up.

```mermaid
flowchart LR
  subgraph host["host network (127.0.0.1)"]
    prom[Prometheus :19090]
    graf[Grafana :13000]
    node[node-exporter :19101]
    app["Basir server :18000<br/>/metrics"]
  end
  subgraph compose["compose network"]
    pg[(Postgres :15433)]
    mlf[MLflow :15000]
    af["Airflow :18080<br/>api-server, scheduler,<br/>dag-processor, triggerer"]
    sx[statsd-exporter :19102]
    gpu[gpu-exporter :19835]
    pge[postgres-exporter :19187]
  end
  mlf --> pg
  af --> pg
  af -- "tasks log runs" --> mlf
  af -- StatsD --> sx
  pge --> pg
  mlf --> art[("mlartifacts/<br/>on the host")]
  prom --> node & gpu & pge & sx & app
  graf --> prom
```

Notes:

- **Prometheus, Grafana and node-exporter use the host network**, so they can reach loopback-only services such as the Basir server and report the laptop's real network interfaces. node-exporter runs as your user so it can read drives mounted under `/run/media/<user>`.
- **Logs are capped** at 3 x 10 MB per container.

### Airflow

Five services from one image (`basir/airflow:3.3.2`, built from `apache/airflow:3.3.2-python3.12` plus Basir's dependencies from `uv.lock` with CPU torch in `/opt/basir-venv`):

| Service | Does | Healthcheck |
|---|---|---|
| `airflow-init` | One-shot: creates the `airflow` database if the Postgres volume predates it, runs `airflow db migrate`, exits | (exits 0; the others wait for it) |
| `airflow-api-server` | Web UI, REST API, and the Execution API the running tasks report to; `127.0.0.1:18080` | `GET /api/v2/monitor/health` |
| `airflow-scheduler` | Schedules runs and runs tasks with the **LocalExecutor** (at most 4 at once) | its health server on :8974 |
| `airflow-dag-processor` | Parses `dags/` | `airflow jobs check` |
| `airflow-triggerer` | Runs deferred tasks (none yet; part of Airflow 3's standard layout) | `airflow jobs check` |

- **Mounts.** `dags/`, `basir/` and `utilities/` go read-only to `/opt/basir`, so editing a DAG or a step needs no rebuild. `datasets/` and `outputs/` go read-write at their **host paths** (`BASIR_DATA_DIR`, which `stack.sh` exports: `DATA_DIR` from `env/.env`, else the project folder), so every path logged to MLflow is valid on the host. Tasks log to `http://mlflow:5000`, whose artifact proxy writes to `mlartifacts/`.
- **User.** The containers run as your user (`HOST_UID`, group 0), so the files they write in `outputs/` are yours.
- **Logs** are in the `airflow-logs` volume and in the UI (each task's log). **Metadata** (runs, task states, XComs) is in the `airflow` database.
- **Auth.** Airflow 3's simple auth manager with one user, `admin`; the password comes from `env/stack.env` at every start. The REST API takes a JWT from `POST /auth/token`. Airflow logs a warning that this auth manager is meant for development. For a shared deployment, switch to the FAB auth manager (already in the image).
- **Metrics.** StatsD with InfluxDB-style tags → statsd-exporter → Prometheus job `airflow` → the *Airflow* dashboard.

## Stack settings

`env/stack.env` is read by the Compose file through `scripts/stack.sh`. The first `up` copies `env/stack.env.example` to it with random passwords (`chmod 600`). Edit `env/stack.env`, never the example.

| Setting | Default | Does |
|---|---|---|
| `POSTGRES_USER`, `POSTGRES_PASSWORD` | `basir`, random | Postgres superuser shared by MLflow and Airflow |
| `POSTGRES_PORT` | `15433` | Host port for Postgres |
| `GRAFANA_ADMIN_USER`, `GRAFANA_ADMIN_PASSWORD` | `admin`, random | Grafana admin login (anonymous visitors get the Viewer role) |
| `MLFLOW_ARTIFACTS_DIR` | `./mlartifacts` | Host folder for MLflow artifacts |
| `AIRFLOW_ADMIN_PASSWORD` | random | Password of Airflow's `admin` user (UI and REST API) |
| `AIRFLOW_FERNET_KEY` | random | Encrypts connections and variables in Airflow's database; keep it, or they can't be read |
| `AIRFLOW_JWT_SECRET` | random | Signs the JWTs Airflow's components and API clients use |
| `AIRFLOW_API_SECRET_KEY` | random | The API server's secret key |

| `LLM_GPU_LAYERS` | `99` (all) | Gemma 4 layers on the GPU; lower it if the 8 GB run out ([GPU memory](24-ask-voice.md#gpu-memory)) |
| `SPEECH_DEVICE`, `SPEECH_GPU_MIN_FREE_MB` | `auto`, `1500` | Whisper on the GPU while that much is free, else the CPU |
| `SPEECH_CPU_THREADS`, `SPEECH_ARABIC_WHISPER` | `8`, `auto` | CPU threads for Whisper on the CPU; use the Arabic-dialect Whisper when its model is installed |

`scripts/stack.sh` fills in any blank or missing `AIRFLOW_*` value, including in an `env/stack.env` made before Airflow joined the stack, and never changes an existing one.

## Grafana dashboards

Five dashboards are provisioned into the folder *Basir* from `Docker/grafana/dashboards/`. The Host dashboard is Grafana's home page. Embed one panel with:

```text
http://127.0.0.1:13000/d-solo/<uid>/?orgId=1&panelId=<id>&kiosk&theme=light
```

| Dashboard | uid | Panels (id) |
|---|---|---|
| Host resources | `basir-host` | 1 CPU · 2 memory · 3 root disk · 4 data drive (My Passport) · 5 CPU by mode · 6 memory · 7 disk space per mount · 8 disk I/O · 9 network · 10 load |
| GPU | `basir-gpu` | 1 utilization · 2 memory · 3 temperature · 4 power · 5 utilization over time · 6 memory · 7 temperature · 8 power vs limit · 9 clocks |
| Postgres | `basir-postgres` | 1 up · 2 connections · 3 `mlflow` size · 4 `airflow` size · 5 connections by database · 6 by state · 7 database size · 8 transactions · 9 rows written · 10 cache hit ratio |
| Airflow | `basir-airflow` | 1 scheduler heartbeats/min · 2 DAG runs running · 3 queued tasks · 4 DAG import errors · 5 DAG runs by state · 6 task instances by state · 7 task duration · 8 executor slots · 9 DAG run duration · 10 scheduler loop duration |
| Basir server | `basir-server` | 1 up · 2 WebSocket connections · 3 frames/s · 4 dropped % · 5 queue depth · 6 inference p95 · 7 frames · 8 queue depth and connections · 9 inference latency p50/p95/p99 · 10 batch size · 11 HTTP requests · 12 live map voxels · 13 keyframes fused · 14 map update latency · 15 browser viewers |

The Basir server dashboard reads the `basir_*` metrics listed in [Server and UI](09-server-and-ui.md#metrics). Which panels the server's Dashboards page embeds is set in one place, [`basir/api/grafana.py`](../basir/api/grafana.py); keep it in step when a panel id changes.
