# Cleanup review: layout, naming, duplication, dead code

_Branch `cleanup_dead_code_2` (from `phase6_live`), 2026-12-08._ This is a critique with proposals. The only code
removed on this branch is what was provably unused; every file move below is a proposal, not done.

## 1. How dead code was looked for

| Check | Result |
| --- | --- |
| `uvx vulture basir scripts utilities dags --min-confidence 80` | 1 hit: `exc` in `AirflowClient.__exit__(self, *exc)`, the context-manager signature. Not dead. |
| Same at 60 % confidence | ~65 hits. All are FastAPI routes (registered by decorators), dataclass fields read in templates or tests, Jinja-called methods (`AirflowSnapshot.by_run_id`, `TokenInfo.expires_label`), `logging.Handler.emit`, or test-only helpers (below). |
| `ruff check --select F401,F841 .` | Clean. |
| AST scan: every top-level function, class, method and constant in `basir/ utilities/ scripts/ dags/`, counted as a Python name/attribute/import/string use anywhere in those plus `tests/`, and as a word in templates and JS | Nothing unreferenced beyond the two items removed below. |
| Modules nothing imports | None. Every `basir/**.py` and `utilities/*.py` is imported; every `scripts/*.py` is named in docs or tests. |
| Templates and static files | All 17 templates are rendered or included; all `static/` files (`style.css`, `live.js`, `map.js`, `ask/voice.js`, `ask/worklet.js`, both logo SVGs) are linked. Jinja macros all called; every JS function called. |
| `utilities/config.py` settings nobody reads | None. Every field and property is read by code (`mlflow_tracking_uri` only through `mlflow_uri`, by design). |
| Relative links and backticked repo paths in `docs/`, `README.md`, `software_engineering/README.md`, `speech/`, `eval/` | No broken links. |
| Declared dependencies with no import | `python-multipart` (needed by FastAPI `Form`) and `torchvision` (needed by the transformers image processors for Grounding DINO / SAM 2). Both are used indirectly; keep. |

### Removed

- `basir/memory/store.py`: `EMBEDDING_DIM` (never read; the vector size comes from the model).
- `basir/spatial/locate3d.py`: `ObjectPosition.as_list()` (no caller), and its line in
  `software_engineering/4_class_diagrams/spatial.puml` (re-rendered `spatial.png`).

### Kept on purpose although only tests use them

- `basir/api/rgbd.py:decode_colour`: an upcoming colour-only estimator needs it.
- `basir/api/rgbd.py:unpack_points`: the Python mirror of what `map.js` decodes; the mapping tests use it to read the
  wire format. Worth keeping as the format's executable spec.
- `basir/ingest/phone_frame.py:wire_scale_from_depth_scale`: the inverse of `depth_scale_from_wire`, used by the
  round-trip test; documented in the module docstring.
- `speech/.../tinyvoca/catt/models.py`: unused `verbose` arguments (vulture 100 %) are part of vendored CATT's public
  signature. Leave vendored code alone.

The codebase is in good shape on dead code: the previous phases cleaned up after themselves. The real debt is in
**layout and duplication**, below.

## 2. Layout critique

### 2.1 `basir/api/` is a flat package of 28 modules (plus `__init__`) doing five jobs

It holds, side by side:

- **Phone ingest and the GPU path**: `ingest`, `protocol`, `framebus`, `batcher`, `worker`, `devices`, `rgbd`,
  `phone_simulator`.
- **Pairing and security**: `pairing`, `tokens`, `tls`, `middleware`, `lan`.
- **Console UI**: `app`, `ui`, `tabs`, `devices_page`, `viewer`, `mapping`, `memory`, `ask`, `templates/`, `static/`.
- **Views of other services**: `airflow_view`, `mlflow_view`, `grafana`, `services`, `embed`, `dag`.
- **Metrics**: `metrics`.

Problems this causes:

- `api` is not an API layer; it is the whole server, including the GPU worker process (`worker.py`) and a test
  harness (`phone_simulator.py`, used by `scripts/simulate_phones.py` and `scripts/load_live.py`).
- Two "devices" modules (`devices.py` = connected-phone sessions and stats, `devices_page.py` = the Devices tab) and
  two "dag" modules (`api/dag.py` = UI layout of a DAG, `pipelines/dag.py` = the DAG definition) invite the wrong import.
- `api/memory.py` and `api/ask.py` are route modules, but `basir/memory/` and `basir/ask/` are domain packages with the
  same names.

**Proposal** (one PR per step, after `phone_side` merges so `basir/api/phone/` is not disturbed):

```
basir/server/            # was basir/api
  app.py, metrics.py, middleware.py
  ingest/   protocol.py framebus.py batcher.py worker.py sessions.py (was devices.py) rgbd.py
  pairing/  pairing.py tokens.py tls.py lan.py
  console/  ui.py tabs.py devices_tab.py (was devices_page.py) viewer.py mapping.py
            memory_routes.py ask_routes.py templates/ static/
  views/    airflow.py mlflow.py grafana.py services.py embed.py dag_layout.py (was api/dag.py)
basir/sim/phone_simulator.py   # or scripts/_lib/, it is a load/test tool, not server code
```

If a rename of the top package is too disruptive, do only the sub-packages under `basir/api/`.

### 2.2 Querying is split between `basir/memory/` and `basir/query/`

`basir/query/` holds one module (`rerank.py`), while the query logic proper lives in `basir/memory/locator.py`
(526 lines, the largest file in the repo) and `basir/memory/describe.py` (Phase 5 attribute / near / place scoring).
`memory/` therefore mixes storage (`store`, `gate`, `service`), the GPU models (`models`), and query answering
(`locator`, `describe`).

**Proposal:** move `memory/locator.py` and `memory/describe.py` to `basir/query/` (`query/locator.py`,
`query/describe.py`), and split `locator.py` into candidate collection / scoring / answer building. `basir/memory/`
then means "what was seen and stored", `basir/query/` "answering a question about it". Update
`4_class_diagrams/memory.puml` and `query.puml` in the same change.

### 2.3 Three "replay" modules and one "playback"

`basir/ingest/playback.py` (pacing recorded frames), `basir/memory/replay.py` (feed a recording into memory),
`basir/guidance/replay.py` (recorded frames as `LiveFrame`s + in-process perception) and `scripts/replay.py`.
Each is reasonable on its own, but the names do not say which layer they belong to, and both `memory/replay.py` and
`guidance/replay.py` exist only for scripts and tests.

**Proposal:** gather the offline/eval drivers under `basir/offline/` (`offline/memory_feed.py`,
`offline/guidance_frames.py`), keeping `ingest/playback.py` where it is (it is used by the live simulator too).

### 2.4 `basir/guidance/ask.py` vs `basir/ask/`

`guidance/ask.py` is the bridge from an answered question to guidance (`Guide`). The name reads like a second Ask
implementation. **Proposal:** rename to `guidance/bridge.py` (or `guidance/from_answer.py`).

### 2.5 `basir/spatial/` mixes Phase 0 evaluation with runtime code

`spatial/fusion.py` (Phase 0 cloud check, `meets_targets`) and `spatial/evaluate.py` (Phase 3 eval, also
`meets_targets`) sit next to runtime modules (`live_map`, `locate3d`, `directions`). Two public functions with the
same name and different signatures in one package is a trap. **Proposal:** rename to `fusion.meets_phase0_targets`
and `evaluate.meets_phase3_targets`, or move both evaluation modules to `basir/eval/`.

### 2.6 UML class diagrams that no longer describe anything

- `4_class_diagrams/query_and_guidance.puml` (planned) is superseded by the as-built `query.puml` and `guidance.puml`;
  7 of its 13 classes (`QueryEngine`, `QueryParser`, `Retriever`, `DirectionsPlanner`, `ClaudeClient`,
  `LocalVLMClient`, `GuidanceLoop`) do not exist and will not under the current design.
- `4_class_diagrams/perception.puml` describes a `basir.perception` adapter package (17 classes: `Detector`,
  `YOLOWorldDetector`, `SAM3Detector`, `ModelRegistry`, ...) that was never built; the models live in
  `basir/memory/models.py`.
- `4_class_diagrams/system_overview.puml` names 13 of those planned classes, and `core_types.puml` still shows
  `ParsedQuery` / `QueryResult`; `ingest_and_spatial.puml` shows 10 planned sources/providers.

**Proposal:** delete `query_and_guidance.puml`; redraw `perception.puml` from `memory/models.py`
(`PerceptionModel`, SigLIP 2, Grounding DINO, SAM 2) and `system_overview.puml` from the as-built diagrams; mark
remaining planned classes with a `<<planned>>` stereotype so readers can tell. This needs the user's call on whether
the planned design is still wanted as a record.

## 3. Duplicated helpers

| Helper | Copies | Proposal |
| --- | --- | --- |
| JPEG → RGB | `api/rgbd.py:decode_colour`, `ingest/phone_frame.py:decode_rgb`, `memory/models.py:decode_rgb` (same 4 lines, different error text) | One `basir/core/images.py:decode_jpeg_rgb`; the three become imports (keep the `decode_colour` name as an alias if the estimator wants it). |
| Box IoU | `memory/describe.py:iou`, `scripts/bench_perception.py:iou` | `basir/core/geometry.py:box_iou`. |
| Mask IoU | `scripts/bench_guidance.py:iou`, `scripts/eval_guidance.py:iou` | `basir/core/geometry.py:mask_iou` (or a shared `scripts/_evalkit.py`). |
| Eval database DSN | `eval_dsn()` and `EVAL_DB = "basir_eval"` copied in `scripts/eval_guidance.py`, `eval_query.py`, `eval_spatial.py` | Move into `basir/memory/store.py` (next to `memory_dsn`) as `eval_dsn(settings)`. |
| Percentiles / mean | `api/phone_simulator.py:_pct/_mean`, `api/devices.py:_mean`, `scripts/load_live.py:percentile`, `np.percentile` elsewhere | Use `np.percentile` / `statistics` everywhere; drop the hand-rolled ones. |
| `run_url` | `pipelines/airflow_client.py:run_url` (Airflow) and `utilities/experiment.py:run_url` (MLflow) | Not a duplicate, a name clash; rename to `airflow_run_url` / `mlflow_run_url`. |
| Depth "PNG" | `api/rgbd.py:depth_png` returns a colourised PNG; `ingest/recorder.py:depth_png` returns a **uint16 millimetre array**, not a PNG; `api/viewer.py` and `memory/service.py` each wrap one of them in a private `_depth_png` | Rename the recorder one to `wire_depth_to_mm` (it is the TUM conversion), and let `memory/service.py` stop importing a recorder internal. |

## 4. Smaller naming and placement notes

- `utilities/utility.py` is a grab bag (URL/archive checks, downloads with resume, checksums, PNG writers for toy
  data, `.env` parsing). Split into `utilities/download.py`, `utilities/archive.py`, `utilities/envfile.py`; the PNG
  writers belong next to their only user, `basir/ingest/datasets/toy.py`.
- `utilities/` vs `basir/core/`: both are "shared helpers". Keep `utilities/` for process-level concerns (config,
  MLflow, Langfuse, environment) and say so in its `__init__` docstring; anything numeric goes in `basir/core/`.
- `env/.env.example` lacks every Phase 1-6 setting (`memory_db_url`, `keyframe_*`, `locate_*`, `guidance_*`,
  `query_rerank_*`, `memory_warm`, `detector_compile`, `perception_model`). They are documented in the phase docs
  but a new machine will not discover them. Add a commented block per phase.
- `basir/api/phone_simulator.py` and `scripts/eval_*` share a pattern of "set up a temporary eval DB, feed a
  sequence, score it". A small `scripts/_evalkit.py` (or `basir/offline/`) would remove ~60 lines from each eval
  script.

## 5. Suggested order

1. Helper dedupe (section 3): small, behaviour-preserving, testable now.
2. UML clean-up (2.6), once the user decides whether planned designs stay as a record.
3. `query/` vs `memory/` move (2.2) and `guidance/ask.py` rename (2.4).
4. `basir/api/` sub-packages (2.1), after `phone_side` lands.
