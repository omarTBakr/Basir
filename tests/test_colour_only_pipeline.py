"""The colour-only evaluation pipeline (docs/36): its DAG, its gate, a local run and the Pipelines tab's button."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
import pytest

from basir.pipelines import colour_only as co


def test_the_dag_replays_each_sequence_then_gates() -> None:
    dag = co.colour_only_dag(["fr1/desk", "fr1/room"], "/data/datasets/phone_x_1")
    assert [s.name for s in dag.steps] == [
        "check_env",
        "replay_tum:fr1/desk",
        "replay_tum:fr1/room",
        "replay_phone:phone_x_1",
        "gate",
    ]
    assert dag.step("gate").depends_on == ("replay_tum:fr1/desk", "replay_tum:fr1/room", "replay_phone:phone_x_1")
    assert dag.step("replay_phone:phone_x_1").dataset == "/data/datasets/phone_x_1"  # the folder it replays


def summary(kind: str, tracked: float, segments: int = 1, merges: int = 0, ate: float | None = 0.2) -> co.ReplaySummary:
    return co.ReplaySummary("s", kind, 100, tracked, segments, merges, tracked, ate, ate, {})


def test_the_gate_names_every_missed_target() -> None:
    assert co.gate([summary("tum", 1.0), summary("phone", 0.94, segments=3, merges=2)]) == []
    missed = co.gate([summary("tum", 0.8, ate=0.5), summary("phone", 0.5, segments=9, merges=1)])
    assert len(missed) == 4 and "position error 0.5 m" in missed[0] and "8 separate maps" in missed[3]


def test_a_local_run_logs_a_pipeline_run_and_stops_at_the_gate(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    runs: list[tuple[str, Any]] = []
    monkeypatch.setattr(co, "open_run", lambda *a, **k: runs.append(("open", k["tags"])) or "parent-1")
    monkeypatch.setattr(co, "close_run", lambda run_id, failed, tags: runs.append(("close", (run_id, failed))))
    monkeypatch.setattr(co, "check_env", lambda: {"cuda": True})
    monkeypatch.setattr(co, "log_metrics", lambda m: None)
    replies = {"fr1/desk": summary("tum", 1.0), "phone": summary("phone", 0.4)}
    monkeypatch.setattr(co, "replay_one", lambda name, kind, hz: replies["phone" if kind == "phone" else name])
    with pytest.raises(co.GateFailed, match="40% tracked"):
        co.run_locally(co.ColourOnlyParams(tum=["fr1/desk"], phone=str(tmp_path / "phone_x")), "wf-1")
    assert runs[0] == (
        "open",
        {"basir.pipeline": "colour_only", "basir.workflow_id": "wf-1", "basir.status": "running"},
    )
    assert runs[-1] == ("close", ("parent-1", True))  # closed as failed


def test_the_pipelines_tab_starts_the_eval_but_not_while_a_phone_streams(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    started: list[tuple[str, ...]] = []

    class Process:
        returncode = None

    async def spawn(*args: str, **kwargs: Any) -> Process:
        started.append(args)
        return Process()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    state = client.app.state  # type: ignore[attr-defined]
    state.ingest.estimators["phone-1"] = object()
    assert "streaming" in client.post("/api/pipelines/colour_only/run").text and not started
    state.ingest.estimators.clear()
    assert "running" in client.post("/api/pipelines/colour_only/run").text
    assert started[0][-1] == "colour_only" and started[0][-2].endswith("run_pipeline.py")
    assert "already running" in client.post("/api/pipelines/colour_only/run").text and len(started) == 1
    assert "Run colour-only eval" in client.get("/partials/pipelines").text
