"""Replay a recording through the colour-only tracker offline, with numbers (docs/32, "Replaying a recording").

A phone recording (`datasets/phone_*`, colour only) or a TUM sequence is read at the server's estimate rate, its
Depth Anything V2 depth is computed once on the GPU and cached (float16 at the server's 256 columns, one `.npz` per
sequence and rate), and the tracker runs over it on the CPU. Tracker changes then re-run in seconds. The report says
how much of the walk was tracked, how often and why tracking was lost, how many segments it took, and, for TUM, the
position error against the ground truth.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import time
from typing import Any

import cv2
import numpy as np

from basir.core.types import CameraIntrinsics, Frame
from basir.estimate.depth import small_size

DEPTH_WIDTH = 256  # Settings.estimate_depth_width
HFOV_DEG = 65.0  # Settings.estimate_hfov_deg


@dataclass
class FrameResult:
    timestamp: float
    tracked: bool
    segment: int
    keyframe: bool
    lost: bool
    blurred: bool
    inliers: int
    why: str
    position: tuple[float, float, float] | None


@dataclass
class ReplayReport:
    name: str
    frames: int
    hz: float
    tracked: int = 0
    lost: int = 0
    blurred: int = 0
    segments: int = 1  # the first segment plus every restart
    merges: int = 0
    rejoins: int = 0
    closures: int = 0
    keyframes: int = 0
    depth_frames: int = 0  # frames that had depth (all of them unless `depth_hz` rations it)
    longest_track: int = 0  # frames of the longest run without a restart
    reasons: dict[str, int] = field(default_factory=dict)
    ate_m: float | None = None  # TUM only: over the longest segment, rigid alignment
    ate_scaled_m: float | None = None
    ms_per_frame: float = 0.0
    results: list[FrameResult] = field(default_factory=list, repr=False)

    @property
    def tracked_share(self) -> float:
        return self.tracked / self.frames if self.frames else 0.0

    def summary(self) -> dict[str, Any]:
        out = {k: v for k, v in self.__dict__.items() if k != "results"}
        out["tracked_share"] = round(self.tracked_share, 3)
        out["longest_share"] = round(self.longest_track / self.frames, 3) if self.frames else 0.0
        return out

    def write_csv(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w") as f:
            f.write("timestamp,tracked,segment,keyframe,lost,blurred,inliers,x,y,z,why\n")
            for r in self.results:
                x, y, z = r.position or ("", "", "")
                f.write(
                    f"{r.timestamp:.4f},{int(r.tracked)},{r.segment},{int(r.keyframe)},{int(r.lost)},"
                    f'{int(r.blurred)},{r.inliers},{x},{y},{z},"{r.why}"\n'
                )


def at_rate(timestamps: list[float], hz: float) -> list[int]:
    """Indices of the frames a server estimating at `hz` would take (one every 1/hz seconds, latest first)."""
    if hz <= 0:
        return list(range(len(timestamps)))
    keep, next_t = [], -math.inf
    for i, t in enumerate(timestamps):
        if t >= next_t:
            keep.append(i)
            next_t = t + 1.0 / hz
    return keep


def load_frames(root: Path, hz: float, max_frames: int | None = None) -> list[Frame]:
    from basir.ingest.sources.tum import TUMDatasetSource

    source = TUMDatasetSource(root, require_pose=False)
    frames = list(source)
    picked = [frames[i] for i in at_rate([f.timestamp for f in frames], hz)]
    return picked[:max_frames]


def device_of(root: Path) -> str | None:
    """The phone a recording came from (session.json), None for a dataset."""
    try:
        data = json.loads((root / "session.json").read_text())
    except (OSError, ValueError):
        return None
    device = data.get("device") if isinstance(data, dict) else None
    return device if isinstance(device, str) else None


def cached_depths(
    frames: list[Frame],
    cache: Path,
    model: Callable[[np.ndarray, int], np.ndarray] | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> list[np.ndarray]:
    """Each frame's estimated depth (metres, DEPTH_WIDTH columns), from `cache` (by timestamp) or computed and added.

    One cache file per sequence holds every frame computed so far, whatever rate picked it."""
    known: dict[float, np.ndarray] = {}
    if cache.exists():
        data = np.load(cache)
        known = {float(t): d for t, d in zip(data["stamps"], data["depth"], strict=True)}
    missing = [f for f in frames if f.timestamp not in known]
    if missing:
        if model is None:
            from basir.estimate.depth import MetricDepth

            model = MetricDepth("cuda")
        for n, f in enumerate(missing):
            known[f.timestamp] = model(f.rgb, DEPTH_WIDTH).astype(np.float16)
            if progress is not None and (n % 10 == 9 or n == len(missing) - 1):
                progress(n + 1, len(missing))  # docs/57: the room build's progress
        stamps = sorted(known)
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, stamps=np.array(stamps), depth=np.stack([known[t] for t in stamps]))
    return [known[f.timestamp].astype(np.float32) for f in frames]


def _umeyama(src: np.ndarray, dst: np.ndarray, scale: bool) -> tuple[np.ndarray, np.ndarray, float]:
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    u, d, vt = np.linalg.svd(xd.T @ xs / len(src))
    sign = np.eye(3)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        sign[2, 2] = -1
    r = u @ sign @ vt
    s = float(np.trace(np.diag(d) @ sign) / xs.var(0).sum()) if scale else 1.0
    return r, mu_d - s * r @ mu_s, s


def ate(est: np.ndarray, gt: np.ndarray, scale: bool) -> float:
    r, t, s = _umeyama(est, gt, scale)
    aligned = (s * (r @ est.T)).T + t
    return float(np.sqrt(np.mean(np.sum((aligned - gt) ** 2, axis=1))))


def runs(results: list[FrameResult]) -> Iterator[list[int]]:
    """Index runs of one tracking segment each, split at every restart (a lost frame that has a pose)."""
    current: list[int] = []
    for i, r in enumerate(results):
        if r.lost and r.tracked and current:
            yield current
            current = []
        if r.tracked:
            current.append(i)
    if current:
        yield current


def replay(
    name: str,
    frames: list[Frame],
    depths: list[np.ndarray],
    hz: float,
    intrinsics: CameraIntrinsics | None = None,
    depth_scale: float = 1.0,
    tracker_factory: Callable[[CameraIntrinsics], Any] | None = None,
    ration_depth: bool = False,
) -> ReplayReport:
    """Run the tracker over `frames` with their estimated `depths`, like ColourOnlyEstimator does.

    `ration_depth`: as the server since docs/55 (`DepthBudget`): a frame is located against its keyframe and uses its
    depth only to start or re-join a segment, become a keyframe, or once a second otherwise. False: every frame's."""
    from basir.api.estimate import guess_intrinsics
    from basir.estimate.tracker import DepthBudget, FeatureTracker

    h, w = frames[0].rgb.shape[:2]
    k = intrinsics or guess_intrinsics(w, h, HFOV_DEG)
    tracker = (tracker_factory or FeatureTracker)(k)
    dw, dh = small_size(w, h, DEPTH_WIDTH)
    report = ReplayReport(name=name, frames=len(frames), hz=hz)
    reasons: Counter[str] = Counter()
    budget = DepthBudget() if ration_depth else None
    t0 = time.perf_counter()
    for f, d in zip(frames, depths, strict=True):
        if d.shape != (dh, dw):
            d = cv2.resize(d, (dw, dh), interpolation=cv2.INTER_NEAREST)
        scaled = d * depth_scale
        if budget is None or budget.periodic(f.timestamp):
            if budget is not None:
                budget.used(f.timestamp)
            report.depth_frames += 1
            track = tracker.track(f.rgb, scaled, f.timestamp)
        else:
            asked: list[str] = []

            def source(
                need: str, scaled: np.ndarray = scaled, asked: list[str] = asked, t: float = f.timestamp
            ) -> np.ndarray | None:
                assert budget is not None
                if asked or budget.allows(need):
                    if not asked:
                        budget.used(t)
                    asked.append(need)
                    return scaled
                return None

            track = tracker.track(f.rgb, source, f.timestamp)
            report.depth_frames += bool(asked)
        blurred = bool(getattr(track, "blurred", False))
        tracked = track.pose is not None
        why = tracker.why_lost if (track.lost or blurred) else ""
        if track.lost:
            report.lost += 1
            reasons[_reason(why)] += 1
        if track.lost and tracked:
            report.segments += 1
        report.blurred += blurred
        report.tracked += tracked
        report.keyframes += track.keyframe
        pos = tuple(float(v) for v in track.pose[:3, 3]) if track.pose is not None else None
        report.results.append(
            FrameResult(
                f.timestamp,
                tracked,
                track.segment,
                track.keyframe,
                track.lost,
                blurred,
                int(getattr(tracker, "last_inliers", 0)),
                why,
                pos,  # type: ignore[arg-type]
            )
        )
    report.ms_per_frame = 1000 * (time.perf_counter() - t0) / max(1, len(frames))
    report.merges, report.rejoins = tracker.merges, tracker.rejoins
    report.closures = tracker.closures
    report.reasons = dict(reasons.most_common())
    longest = max(runs(report.results), key=len, default=[])
    report.longest_track = len(longest)
    if len(longest) >= 3 and all(frames[i].pose is not None for i in longest):
        est = np.array([report.results[i].position for i in longest])
        gt = np.stack([frames[i].pose.matrix[:3, 3] for i in longest])  # type: ignore[union-attr]
        report.ate_m, report.ate_scaled_m = ate(est, gt, False), ate(est, gt, True)
    return report


def _reason(why: str) -> str:
    """The failure's kind without its number: '14 feature matches' -> 'feature matches'."""
    words = [w for w in why.split() if not any(c.isdigit() for c in w)]
    return " ".join(words) or "unknown"
