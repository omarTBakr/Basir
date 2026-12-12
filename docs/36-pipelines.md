# 36 Pipelines: Geometry check on Airflow, the colour-only evaluation on the laptop

**Why the Pipelines tab looked stale.** The tab is live, not a fixed page. It shows Airflow's DAG runs and the MLflow
runs tagged `basir.pipeline`, each drawn from its `dag.json`. The only pipeline was geometry check (`dags/phase0.py`, TUM
replay and point clouds from the sensor's depth), and nobody had run it since November. The new work runs inside the
server, and its evaluations went to the Experiments tab without that tag, so the tab had nothing new to show.

## The colour-only evaluation (`basir/pipelines/colour_only.py`)

```
check_env -> replay_tum:fr1/desk ----\
          -> replay_tum:fr1/room -----> gate
          -> replay_phone:<newest> --/
```

- **The replays** run depth and the tracker over each sequence at the phone's 4 Hz, through
  `basir.estimate.offline` (docs/32). Depth is cached in `outputs/depth_cache/`; only the first run of a sequence
  needs the GPU.
- **The gate:**
  - TUM: position error ≤ 0.35 m (rigid alignment, longest segment) and ≥ 90 % of frames tracked;
  - the phone recording: ≥ 85 % tracked and at most 4 separate maps (segments minus merges).
- **Where it runs:** on the laptop, not Airflow. The Airflow container has no GPU and no route to the memory
  database.
- **What it logs:** a parent run in MLflow experiment `colour-only-pipeline`, tagged `basir.pipeline=colour_only`
  with `dag.json`, plus one child run per step. The tab draws it next to geometry check.

Run it:

- `uv run python scripts/run_pipeline.py colour_only [--phone datasets/phone_…]`;
- or **Run colour-only eval** in the Pipelines tab. It is refused while a phone streams in camera mode, since it
  needs the GPU. The tab shows "running…" and then the outcome.

First run (2026-12-09, `colour-only-20261209-074136`): **passed**.

| Sequence | Frames (4 Hz) | Tracked | Segments / merges | Position error |
|---|---|---|---|---|
| fr1/desk | 74 | 100 % | 1 / 0 | 0.22 m |
| fr1/room | 170 | 94 % | 2 / 1 | 0.28 m |
| realme walk 2026-12-09 | 324 | 94 % | 3 / 2 | (no ground truth) |

## Not done yet

- An Airflow DAG that triggers the evaluation on the host.
- Guidance and question evaluations (`eval_guidance.py`, `eval_query.py`) as pipeline steps.
