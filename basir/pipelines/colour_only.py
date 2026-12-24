"""The colour-only evaluation pipeline: how well a phone without AR is tracked, logged so the Pipelines tab shows it.

    check_env -> replay_tum:<each TUM sequence>   (position error against the ground truth, at the phone's 4 Hz)
    check_env -> replay_phone:<recording>         (the latest phone recording: share tracked, restarts, merges)
    every replay -> gate

It runs on the laptop, not on Airflow: the Airflow container has no GPU, and Depth Anything V2 runs once per frame
(cached under outputs/depth_cache/, so later runs need no GPU). `scripts/run_pipeline.py colour_only` starts it, as
does the Pipelines tab's button. The parent MLflow run is tagged `basir.pipeline` with `dag.json`, and each step is a
child run, like Phase 0's (docs/36).
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
import json
import logging
from pathlib import Path
import platform
import tempfile
import time
from typing import Any

from basir.pipelines.dag import Dag, Step
from utilities.config import get_settings
from utilities.experiment import close_run, log_metrics, log_params, open_run, set_tags, start_run

logger = logging.getLogger("basir.pipelines.colour_only")

PIPELINE = "colour_only"
EXPERIMENT = "colour-only-pipeline"
DEFAULT_TUM = ("fr1/desk", "fr1/room")
# the gate (docs/32): TUM tracked at the phone's rate with at most this error, a real walk mostly in one map
MAX_ATE_M = 0.35
MIN_TUM_TRACKED = 0.9
MIN_PHONE_TRACKED = 0.85
MAX_PHONE_SEGMENTS = 4


class GateFailed(RuntimeError):
    """The colour-only tracking missed a target."""


@dataclass
class ColourOnlyParams:
    tum: list[str] = field(default_factory=lambda: list(DEFAULT_TUM))
    phone: str | None = None  # a datasets/phone_* folder; None = the newest recording
    hz: float = 10.0  # ESTIMATE_HZ: tracked frames a second; depth only for keyframes (docs/55)


@dataclass
class ReplaySummary:
    name: str
    kind: str  # "tum" or "phone"
    frames: int
    tracked_share: float
    segments: int
    merges: int
    longest_share: float
    ate_m: float | None
    ate_scaled_m: float | None
    reasons: dict[str, int]


def latest_recording(datasets_dir: Path) -> Path | None:
    """The newest phone recording with frames."""
    folders = sorted(datasets_dir.glob("phone_*/rgb.txt"), key=lambda p: p.stat().st_mtime, reverse=True)
    return folders[0].parent if folders else None


def colour_only_dag(tum: list[str], phone: str | None) -> Dag:
    steps = [Step("check_env", "check_env")]
    steps += [Step(f"replay_tum:{d}", "replay_tum", d, ("check_env",)) for d in tum]
    if phone is not None:
        steps.append(Step(f"replay_phone:{Path(phone).name}", "replay_phone", phone, ("check_env",)))
    steps.append(Step("gate", "gate", None, tuple(s.name for s in steps if s.activity.startswith("replay"))))
    return Dag(tuple(steps))


@contextmanager
def _step(name: str, depends_on: tuple[str, ...], parent: str | None, dataset: str | None = None) -> Iterator[None]:
    tags = {"basir.step": name, "basir.depends_on": ",".join(depends_on), "basir.status": "running"}
    if dataset:
        tags["basir.dataset"] = dataset
    with start_run(EXPERIMENT, run_name=name, tags=tags, parent_run_id=parent):
        succeeded = False
        try:
            yield
            succeeded = True
        finally:
            set_tags({"basir.status": "succeeded" if succeeded else "failed"})


def check_env() -> dict[str, Any]:
    import torch

    settings = get_settings()
    found = {"python": platform.python_version(), "cuda": torch.cuda.is_available()}
    log_params(found | {"data_dir": str(settings.base_data_dir)})
    return found


def replay_one(name: str, kind: str, hz: float) -> ReplaySummary:
    """Replay one sequence through depth + tracker (depth cached) and log its numbers."""
    from basir.estimate.calibration import DepthScales
    from basir.estimate.offline import cached_depths, device_of, load_frames, replay
    from basir.ingest.datasets.prepare import dataset_dir

    settings = get_settings()
    root = dataset_dir(name)
    frames = load_frames(root, hz)
    device = device_of(root)
    scale = (DepthScales(settings.devices_file.with_name("depth_scales.json")).get(device) if device else None) or 1.0
    depths = cached_depths(frames, settings.outputs_dir / "depth_cache" / f"{root.name}.npz")
    report = replay(root.name, frames, depths, hz, depth_scale=scale, ration_depth=True)
    log_params({"sequence": root.name, "hz": hz, "frames": len(frames), "depth_scale": scale})
    metrics = {
        "tracked_share": report.tracked_share,
        "segments": report.segments,
        "merges": report.merges,
        "longest_share": report.longest_track / max(1, report.frames),
        "ms_per_frame": report.ms_per_frame,
    }
    if report.ate_m is not None:
        metrics |= {"ate_m": report.ate_m, "ate_scaled_m": report.ate_scaled_m or 0.0}
    log_metrics(metrics)
    return ReplaySummary(
        name,
        kind,
        report.frames,
        round(report.tracked_share, 3),
        report.segments,
        report.merges,
        round(metrics["longest_share"], 3),
        None if report.ate_m is None else round(report.ate_m, 3),
        None if report.ate_scaled_m is None else round(report.ate_scaled_m, 3),
        report.reasons,
    )


def gate(results: list[ReplaySummary]) -> list[str]:
    """Every target that was missed (empty when the gate passes)."""
    missed = []
    for r in results:
        if r.kind == "tum":
            if r.ate_m is None or r.ate_m > MAX_ATE_M:
                missed.append(f"{r.name}: position error {r.ate_m} m (target <= {MAX_ATE_M})")
            if r.tracked_share < MIN_TUM_TRACKED:
                missed.append(f"{r.name}: {r.tracked_share:.0%} tracked (target >= {MIN_TUM_TRACKED:.0%})")
        else:
            if r.tracked_share < MIN_PHONE_TRACKED:
                missed.append(f"{r.name}: {r.tracked_share:.0%} tracked (target >= {MIN_PHONE_TRACKED:.0%})")
            if r.segments - r.merges > MAX_PHONE_SEGMENTS:
                missed.append(f"{r.name}: {r.segments - r.merges} separate maps (target <= {MAX_PHONE_SEGMENTS})")
    return missed


def run_locally(params: ColourOnlyParams, workflow_id: str | None = None) -> dict[str, Any]:
    """Run every step in DAG order in this process; returns the results. Raises GateFailed on a missed target."""
    settings = get_settings()
    phone = params.phone
    if phone is None:
        latest = latest_recording(settings.datasets_dir)
        phone = str(latest) if latest is not None else None
    dag = colour_only_dag(params.tum, phone)
    workflow_id = workflow_id or f"colour-only-{time.strftime('%Y%m%d-%H%M%S')}"
    tags = {"basir.pipeline": PIPELINE, "basir.workflow_id": workflow_id, "basir.status": "running"}
    with tempfile.TemporaryDirectory() as tmp:
        dag_json, dag_mmd = Path(tmp) / "dag.json", Path(tmp) / "dag.mmd"
        dag_json.write_text(json.dumps(dag.to_json(), indent=2))
        dag_mmd.write_text(dag.to_mermaid())
        parent = open_run(
            EXPERIMENT,
            run_name=workflow_id,
            tags=tags,
            params=asdict(params) | {"phone": phone},
            artifacts=[dag_json, dag_mmd],
        )
    succeeded = False
    results: dict[str, Any] = {"workflow_id": workflow_id, "parent_run_id": parent}
    try:
        for step in dag.steps:
            with _step(step.name, step.depends_on, parent, step.dataset):
                if step.activity == "check_env":
                    results["check_env"] = check_env()
                elif step.activity in ("replay_tum", "replay_phone"):
                    assert step.dataset is not None
                    kind = "tum" if step.activity == "replay_tum" else "phone"
                    summary = replay_one(step.dataset, kind, params.hz)
                    results.setdefault("replays", []).append(asdict(summary))
                    logger.info("%s: %s", step.name, summary)
                else:
                    replays = [ReplaySummary(**r) for r in results.get("replays", [])]
                    missed = gate(replays)
                    log_metrics({"passed": float(not missed), "missed": len(missed)})
                    results["missed"] = missed
                    if missed:
                        raise GateFailed("; ".join(missed))
        succeeded = True
    finally:
        close_run(parent, failed=not succeeded, tags={"basir.status": "succeeded" if succeeded else "failed"})
    return results
