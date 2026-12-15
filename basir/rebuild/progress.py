"""How far the room build has come (docs/57), so nobody waits 10 minutes in the dark.

The rebuild process (`basir.pipelines.map_rebuild`) writes `outputs/rebuild/progress.json` at every step, chunk and
keyframe; the Console's status banner and the phone's build page (`GET /build`) read it every few seconds. The
overall percentage weighs each stage by its share of a typical build (the 2026-12-14 walk, docs/54), and the time
left is the time so far scaled by what is left.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path
import time
from typing import Any

# (stage, what the user reads, share of a typical build)
STAGES: tuple[tuple[str, str, float], ...] = (
    ("start", "Starting: pausing the language model, loading the walk", 0.04),
    ("depth", "Measuring depth in the walk's frames", 0.14),
    ("vggt", "Building the 3D room", 0.52),
    ("fuse", "Joining the pieces and checking the room", 0.04),
    ("mesh", "Making the solid room", 0.06),
    ("keyframes", "Storing the room's views", 0.07),
    ("objects", "Finding the things in the room", 0.17),
)
HOME_ONLY = ("keyframes", "objects")
MIN_PERCENT_FOR_ETA = 0.06  # earlier guesses swing too much to show
PROGRESS_FILE = Path("rebuild") / "progress.json"  # under settings.outputs_dir
PREVIEW_FILE = Path("rebuild") / "preview.npz"  # the room so far (xyz, rgb), docs/57


@dataclass
class Snapshot:
    state: str  # running | passed | failed
    stage: str
    label: str
    done: int
    total: int
    percent: float  # 0..1 of the whole build
    started: float  # epoch seconds
    updated: float
    eta_s: float | None
    recording: str = ""
    home: bool = False
    message: str = ""
    result: dict[str, Any] = field(default_factory=dict)
    preview: int = 0  # revision of the preview cloud next to this file (0 = none yet)


def _stages(home: bool) -> list[tuple[str, str, float]]:
    return [s for s in STAGES if home or s[0] not in HOME_ONLY]


def percent_of(stage: str, done: int, total: int, home: bool) -> float:
    """The whole build's share done when `stage` is `done` of `total` through."""
    stages = _stages(home)
    whole = sum(w for _, _, w in stages)
    before = 0.0
    for name, _, weight in stages:
        if name == stage:
            inside = min(1.0, done / total) if total > 0 else 0.0
            return min(1.0, (before + weight * inside) / whole)
        before += weight
    return 0.0


class Progress:
    """Writes the snapshot (atomically: the readers never see half a file); `None` path = off."""

    def __init__(self, path: Path | None, recording: str = "", home: bool = False) -> None:
        self.path, self.recording, self.home = path, recording, home
        self.started = time.time()
        self.stage_name = "start"
        self.revision = 0
        self.last: tuple[str, int, int] = ("start", 0, 0)
        if path is not None:
            path.with_name(PREVIEW_FILE.name).unlink(missing_ok=True)  # the last build's room is not this one's
        self.write("start")

    def write(
        self,
        stage: str,
        done: int = 0,
        total: int = 0,
        state: str = "running",
        message: str = "",
        result: dict[str, Any] | None = None,
    ) -> Snapshot:
        self.stage_name = stage
        now = time.time()
        percent = 1.0 if state == "passed" else percent_of(stage, done, total, self.home)
        elapsed = now - self.started
        eta = elapsed / percent * (1 - percent) if state == "running" and percent >= MIN_PERCENT_FOR_ETA else None
        label = next((text for name, text, _ in STAGES if name == stage), stage)
        snap = Snapshot(
            state,
            stage,
            label,
            done,
            total,
            round(percent, 4),
            self.started,
            now,
            None if eta is None else round(eta),
            self.recording,
            self.home,
            message,
            result or {},
            self.revision,
        )
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(asdict(snap)))
            os.replace(tmp, self.path)
        return snap

    def step(self, stage: str, done: int = 0, total: int = 0) -> None:
        self.last = (stage, done, total)
        self.write(stage, done, total)

    def preview(self, xyz: Any, rgb: Any) -> None:
        """Keep the room built so far next to the progress file and tell the readers it changed."""
        if self.path is None:
            return
        import numpy as np

        target = self.path.with_name(PREVIEW_FILE.name)
        tmp = target.with_name(".preview.tmp.npz")
        np.savez(tmp, xyz=np.asarray(xyz, np.float32), rgb=np.asarray(rgb, np.uint8))
        os.replace(tmp, target)
        self.revision += 1
        self.write(*self.last)

    def passed(self, message: str, result: dict[str, Any] | None = None) -> None:
        self.write(self.stage_name, state="passed", message=message, result=result)

    def failed(self, message: str) -> None:
        self.write(self.stage_name, state="failed", message=message)


def read_progress(path: Path) -> dict[str, Any] | None:
    """The last snapshot, or None when no build has written one."""
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def describe(snapshot: dict[str, Any] | None, now: float | None = None) -> str:
    """One line for the Console and the phone: what it is doing, how far, how long still."""
    if not snapshot:
        return ""
    now = time.time() if now is None else now
    what = "the scanned room" if snapshot.get("home") else "the map"
    if snapshot.get("state") == "passed":
        return snapshot.get("message") or f"Finished building {what}."
    if snapshot.get("state") == "failed":
        return f"Building {what} failed: {snapshot.get('message') or 'see the server log'}"
    line = f"Building {what}: {round(100 * float(snapshot.get('percent', 0)))} %. {snapshot.get('label', '')}"
    total = int(snapshot.get("total") or 0)
    if total:
        line += f" ({snapshot.get('done', 0)} of {total})"
    eta = snapshot.get("eta_s")
    if eta is not None:
        minutes = max(1, round(float(eta) / 60))
        line += f", about {minutes} minute{'s' if minutes != 1 else ''} left"
    return line + "."
