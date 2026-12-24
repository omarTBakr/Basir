"""The after-walk map rebuild: a recorded walk through VGGT, logged so the 3D map tab and the Pipelines tab show it.

    check_env -> rebuild:<recording> -> gate [-> home]

With `home` (a scan walk, docs/57) a passing rebuild becomes the home room: `basir.rebuild.home.store_home`.

It runs on the laptop, not on Airflow (it needs the GPU). The Console's Pipelines tab starts it through
`basir.rebuild.handover` (Gemma and the worker are stopped for it, and no phone may connect meanwhile);
`scripts/run_pipeline.py map_rebuild` runs it directly and expects the GPU free. The parent MLflow run (experiment
`map-rebuild`) carries the cloud (`cloud.ply`, metres, +Y up), the rebuilt poses and the report; the 3D map tab lists
it under Saved run as "rebuilt-<recording>" (docs/54).
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
import json
import logging
from pathlib import Path
import platform
import tempfile
import time
from typing import Any

from basir.pipelines.colour_only import latest_recording
from basir.pipelines.dag import Dag, Step
from basir.rebuild.progress import PROGRESS_FILE, Progress
from utilities.config import get_settings
from utilities.experiment import close_run, log_metrics, log_params, log_to_run, open_run, set_tags, start_run

logger = logging.getLogger("basir.pipelines.map_rebuild")

PIPELINE = "map_rebuild"
EXPERIMENT = "map-rebuild"
UP_TAG = "basir.up"  # the cloud's up axis, read by the 3D map tab
MAX_VIOLATIONS = 0.25  # the live map of the 2026-12-14 walk: 0.51; VGGT: 0.095 (docs/53, docs/54)


class GateFailed(RuntimeError):
    """The rebuilt map missed its target."""


@dataclass
class RebuildParams:
    recording: str | None = None  # a datasets/phone_* folder; None = the newest recording
    chunk: int = 24
    overlap: int = 8
    home: bool = False  # docs/57: store the rebuilt walk as the home room (keyframes + objects)


def rebuild_dag(recording: str, home: bool = False) -> Dag:
    steps = [
        Step("check_env", "check_env"),
        Step(f"rebuild:{Path(recording).name}", "rebuild", recording, ("check_env",)),
        Step("gate", "gate", None, (f"rebuild:{Path(recording).name}",)),
    ]
    if home:
        steps.append(Step("home", "home", None, ("gate",)))
    return Dag(tuple(steps))


def make_home(root: Path, rebuilt: Any, settings: Any, progress: Any = None) -> dict[str, Any]:
    """The home step (docs/57): the rebuilt walk's keyframes and objects into the memory, as the home world."""
    import asyncio

    from basir.estimate.offline import load_frames
    from basir.memory.catalogue import load_nouns
    from basir.memory.models import PerceptionModel
    from basir.memory.store import MemoryStore, memory_dsn
    from basir.rebuild.home import LocalPerception, store_home

    by_time = {f.timestamp: f for f in load_frames(root, 0)}
    frames = [by_time[t] for t in rebuilt.timestamps]  # the rebuilt frames, in the rebuild's order
    info = json.loads((root / "session.json").read_text()) if (root / "session.json").is_file() else {}
    device = str(info.get("device") or root.name.removeprefix("phone_").rsplit("_", 1)[0])

    async def run() -> dict[str, Any]:
        store = MemoryStore(memory_dsn(settings), settings.keyframe_path)
        await store.open()
        try:
            perception = LocalPerception(PerceptionModel("cuda", idle_unload_s=0))
            report = await store_home(
                rebuilt,
                frames,
                store,
                perception,
                load_nouns(),
                device,
                settings.home_world,
                progress=progress,
                chunk=settings.catalogue_chunk,
                min_score=settings.catalogue_min_score,
                merge_m=settings.catalogue_merge_m,
            )
            return asdict(report)
        finally:
            await store.close()

    return asyncio.run(run())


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

    found: dict[str, Any] = {"python": platform.python_version(), "cuda": torch.cuda.is_available()}
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        found |= {"gpu_free_gib": round(free / 2**30, 2), "gpu_total_gib": round(total / 2**30, 2)}
    log_params(found)
    return found


def gate(violations: float) -> list[str]:
    return (
        []
        if violations <= MAX_VIOLATIONS
        else [f"{violations:.0%} of points violate free space (target <= {MAX_VIOLATIONS:.0%})"]
    )


def _finished(results: dict[str, Any], workflow_id: str) -> str:
    home = results.get("home")
    if home:
        return (
            f"The room is ready: {home['keyframes']} views and {home['objects']} things found in it"
            f" (3D map → Saved run {workflow_id})."
        )
    return f"The map is rebuilt (3D map → Saved run {workflow_id})."


def run_locally(params: RebuildParams, workflow_id: str | None = None) -> dict[str, Any]:
    """Run the steps in order in this process. Raises GateFailed when the rebuilt map misses its target."""
    from basir.rebuild.vggt import VggtModel
    from basir.rebuild.walk import rebuild_recording, write_outputs

    settings = get_settings()
    recording = params.recording
    if recording is None:
        latest = latest_recording(settings.datasets_dir)
        if latest is None:
            raise FileNotFoundError(f"no phone recording in {settings.datasets_dir}")
        recording = str(latest)
    root = Path(recording)
    if not root.is_absolute():
        root = settings.datasets_dir / root
    dag = rebuild_dag(str(root), params.home)
    kind = "home" if params.home else "rebuilt"  # docs/57: a home scan is listed as home-<recording>
    workflow_id = workflow_id or f"{kind}-{root.name.removeprefix('phone_')}-{time.strftime('%H%M%S')}"
    tags = {"basir.pipeline": PIPELINE, "basir.workflow_id": workflow_id, "basir.status": "running", UP_TAG: "0,1,0"}
    with tempfile.TemporaryDirectory() as tmp:
        dag_json, dag_mmd = Path(tmp) / "dag.json", Path(tmp) / "dag.mmd"
        dag_json.write_text(json.dumps(dag.to_json(), indent=2))
        dag_mmd.write_text(dag.to_mermaid())
        parent = open_run(
            EXPERIMENT,
            run_name=workflow_id,
            tags=tags,
            params=asdict(params) | {"recording": root.name},
            artifacts=[dag_json, dag_mmd],
        )
    succeeded = False
    results: dict[str, Any] = {"workflow_id": workflow_id, "parent_run_id": parent}
    progress = Progress(settings.outputs_dir / PROGRESS_FILE, root.name, params.home)  # docs/57
    model = VggtModel(settings.rebuild_code_dir)
    try:
        for step in dag.steps:
            with _step(step.name, step.depends_on, parent, step.dataset):
                if step.activity == "check_env":
                    results["check_env"] = check_env()
                elif step.activity == "rebuild":
                    rebuilt = rebuild_recording(
                        root, model, settings, params.chunk, params.overlap, progress.step, progress.preview
                    )
                    results["rebuilt"] = rebuilt
                    rebuilt.report.peak_gib = round(model.peak_gib, 2)
                    model.unload()
                    files = write_outputs(rebuilt, settings.outputs_dir / "rebuild" / workflow_id)
                    report = rebuilt.report
                    metrics = {
                        "points": report.points,
                        "violations": report.violations,
                        "seconds": report.seconds,
                        "peak_gib": report.peak_gib,
                        "metres_per_unit": report.metres_per_unit,
                        "join_scale_min": report.join_scale_min,
                        "join_scale_max": report.join_scale_max,
                        "triangles": report.triangles,
                    }
                    metrics["unlevelled_chunks"] = report.unlevelled_chunks
                    for name in ("gravity_spread_deg", "floor_tilt_deg", "wall_yaw_deg"):
                        if (value := getattr(report, name)) is not None:
                            metrics[name] = value
                    metrics |= {f"seconds_{part}": value for part, value in report.timings.items()}
                    log_metrics(metrics)
                    log_to_run(parent, metrics, files.values())  # the cloud goes on the parent: the 3D map opens it
                    results["report"] = asdict(report)
                    results["files"] = {k: str(v) for k, v in files.items()}
                    logger.info("%s: %s", step.name, json.dumps(asdict(report)))
                elif step.activity == "home":
                    home = make_home(root, results.pop("rebuilt"), settings, progress.step)
                    log_metrics(
                        {k: float(v) for k, v in home.items() if k in ("keyframes", "sightings", "objects", "seconds")}
                    )
                    results["home"] = home
                else:
                    missed = gate(results["report"]["violations"])
                    log_metrics({"passed": float(not missed), "missed": len(missed)})
                    results["missed"] = missed
                    if missed:
                        raise GateFailed("; ".join(missed))
        succeeded = True
        results.pop("rebuilt", None)
        shown = dict(results.get("home") or results.get("report") or {}, run_id=parent)  # the banner opens the run
        progress.passed(_finished(results, workflow_id), shown)
    except Exception as e:
        progress.failed(str(e) or type(e).__name__)
        raise
    finally:
        model.unload()
        close_run(parent, failed=not succeeded, tags={"basir.status": "succeeded" if succeeded else "failed"})
    return results
