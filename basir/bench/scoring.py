"""Frames, hand-checked boxes and the scores of a detector against them (docs/37).

The label file (`eval/detectors/boxes.yaml`) lists, per frame, every visible instance of the labelled words; a word
in `absent` appears in none of the frames, so any box for it is a false alarm. Words outside both lists are ignored
(they may be in a frame without a label).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
import itertools
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

IOU_MATCH = 0.5


@dataclass(frozen=True)
class Box:
    label: str
    xyxy: tuple[float, float, float, float]
    score: float = 1.0


@dataclass
class LabelledFrame:
    key: str  # "<sequence>/<timestamp>"
    path: Path
    boxes: list[Box] = field(default_factory=list)


@dataclass
class LabelSet:
    words: list[str]  # labelled: every visible instance is boxed
    absent: list[str]  # in none of the frames
    frames: list[LabelledFrame]


def iou(a: Sequence[float], b: Sequence[float]) -> float:
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def sharpness(path: Path) -> float:
    grey = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if grey is None:
        return 0.0
    return float(cv2.Laplacian(cv2.resize(grey, (320, 240)), cv2.CV_64F).var())


def pick_frames(paths: Sequence[Path], n: int) -> list[Path]:
    """`n` frames spread evenly over the sequence, the sharpest of each stretch (as the keyframe gate would keep)."""
    if len(paths) <= n:
        return list(paths)
    edges = np.linspace(0, len(paths), n + 1).astype(int)
    return [max(paths[a:b], key=sharpness) for a, b in itertools.pairwise(edges) if b > a]


def load_labels(path: Path, root: Path) -> LabelSet:
    data = yaml.safe_load(path.read_text())
    frames = [
        LabelledFrame(
            key,
            root / f["image"],
            [Box(b["label"], tuple(float(v) for v in b["box"])) for b in f.get("boxes") or []],  # type: ignore[arg-type]
        )
        for key, f in data["frames"].items()
    ]
    return LabelSet([str(w) for w in data["words"]], [str(w) for w in data.get("absent") or []], frames)


def save_labels(path: Path, labels: LabelSet, root: Path, header: str = "") -> None:
    data: dict[str, Any] = {
        "words": labels.words,
        "absent": labels.absent,
        "frames": {
            f.key: {
                "image": str(f.path.relative_to(root)),
                "boxes": [{"label": b.label, "box": [round(v, 1) for v in b.xyxy]} for b in f.boxes],
            }
            for f in labels.frames
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(header + yaml.safe_dump(data, sort_keys=False, allow_unicode=True, width=120))


@dataclass
class Scored:
    """Every prediction marked hit or false alarm, best first, and how many labelled objects there are."""

    scores: list[float]
    hits: list[bool]
    positives: int
    frames: int
    absent_alarms: list[float]  # scores of boxes for absent words

    def at(self, threshold: float) -> tuple[float, float]:
        """(recall, false alarms per frame) keeping boxes scoring >= threshold."""
        keep = [h for s, h in zip(self.scores, self.hits, strict=True) if s >= threshold]
        found = sum(keep)
        return found / max(1, self.positives), (len(keep) - found) / max(1, self.frames)

    def recall_at_alarms(self, max_per_frame: float) -> tuple[float, float]:
        """The best recall with at most `max_per_frame` false alarms per frame, and the score cut-off that gives it."""
        best, cut = 0.0, 1.0
        for t in sorted(set(self.scores), reverse=True):
            recall, alarms = self.at(t)
            if alarms <= max_per_frame and recall >= best:
                best, cut = recall, t
        return best, cut

    def best_f1(self) -> tuple[float, float]:
        """The best F1 over score cut-offs, and the cut-off; with no scores (all equal) it is F1 of every box."""
        best, cut = 0.0, 1.0
        for t in sorted(set(self.scores), reverse=True):
            keep = [h for s, h in zip(self.scores, self.hits, strict=True) if s >= t]
            tp = sum(keep)
            f1 = 2 * tp / (len(keep) + self.positives) if keep else 0.0
            if f1 > best:
                best, cut = f1, t
        return best, cut

    def ap50(self) -> float:
        """Average precision (all-point interpolation) at IoU 0.5."""
        if not self.positives:
            return 0.0
        hits = np.asarray(self.hits, dtype=float)
        tp, fp = np.cumsum(hits), np.cumsum(1 - hits)
        recall = tp / self.positives
        precision = tp / np.maximum(tp + fp, 1e-9)
        r = np.concatenate([[0.0], recall, [recall[-1] if len(recall) else 0.0]])
        p = np.concatenate([[1.0], precision, [0.0]])
        p = np.maximum.accumulate(p[::-1])[::-1]
        return float(np.sum((r[1:] - r[:-1]) * p[1:]))

    def curve(self, points: int = 40) -> list[tuple[float, float, float]]:
        """(threshold, recall, false alarms per frame) over the score range."""
        if not self.scores:
            return []
        cuts = np.quantile(self.scores, np.linspace(0, 1, points))
        return [(float(t), *self.at(float(t))) for t in sorted(set(cuts.tolist()), reverse=True)]


def score(labels: LabelSet, predictions: dict[str, list[Box]], words: Iterable[str] | None = None) -> Scored:
    """Match each frame's predictions (best first, one label each) to its labelled boxes of the same word.

    `words`: only these labelled words count (default: all). A box for an absent word is a false alarm; a box for
    any other word is ignored."""
    counted = set(words) if words is not None else set(labels.words)
    absent = set(labels.absent)
    scores: list[float] = []
    hits: list[bool] = []
    alarms: list[float] = []
    positives = 0
    for frame in labels.frames:
        truth = [b for b in frame.boxes if b.label in counted]
        positives += len(truth)
        used: set[int] = set()
        for p in sorted(predictions.get(frame.key, []), key=lambda b: -b.score):
            if p.label in absent:
                scores.append(p.score)
                hits.append(False)
                alarms.append(p.score)
                continue
            if p.label not in counted:
                continue
            best, which = 0.0, -1
            for i, t in enumerate(truth):
                if i not in used and t.label == p.label and (o := iou(p.xyxy, t.xyxy)) > best:
                    best, which = o, i
            hit = best >= IOU_MATCH
            if hit:
                used.add(which)
            scores.append(p.score)
            hits.append(hit)
    order = np.argsort(-np.asarray(scores), kind="stable") if scores else np.asarray([], dtype=int)
    return Scored([scores[i] for i in order], [hits[i] for i in order], positives, len(labels.frames), sorted(alarms))
