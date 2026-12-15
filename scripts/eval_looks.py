"""How well a picture embedding tells "the same object" from "another object" on the phone's own frames (docs/56, 58).

Guidance compares each live box with the object's stored picture. The threshold was tuned on TUM pairs and never
fires on the realme (live checks scored 0.65-0.68 against 0.85). This script measures it on the phone's sightings:

- **same**: two sightings with the same label, at most `SAME_M` apart in the world, from different keyframes
  (one object seen from two views, as guidance sees it again);
- **other label**: sightings of different labels at least `OTHER_M` apart (another object in the same room);
- **same label elsewhere**: the same label at least `OTHER_M` apart (another chair, another cup).

Each box is cropped as guidance crops it (`basir.guidance.reacquire.box_crops`), embedded by every model asked for,
and the cosine ranges plus the best threshold (by F1) are printed per model. Read-only: nothing in the database
changes.

    uv run python scripts/eval_looks.py --device phone-uomc --source scan
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import dataclass
import itertools
from pathlib import Path
import random
import sys
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from basir.guidance.reacquire import box_crops
from basir.memory.models import SIGLIP
from basir.memory.store import memory_dsn
from utilities.config import get_settings

SAME_M = 0.3  # two sightings of one object (the home scan merges within 0.3 m)
OTHER_M = 0.8  # far enough apart to be another object
MAX_PAIRS = 3000  # per kind, sampled
MODELS = {
    "siglip2": SIGLIP[0],  # the one guidance uses today
    "dinov2-small": "facebook/dinov2-small",
    "dinov2-base": "facebook/dinov2-base",
}


@dataclass
class Sighting:
    label: str
    xyz: np.ndarray
    keyframe: str
    jpeg: Path
    box: list[float]


def load(device: str, source: str | None) -> list[Sighting]:
    import psycopg

    settings = get_settings()
    root = settings.keyframe_path
    query = (
        "select s.label, s.xyz, s.keyframe_id::text, k.jpeg_path, s.box from object_sightings s"
        " join keyframes k on k.id = s.keyframe_id where s.device = %s and not s.stale and s.box is not null"
    )
    args: list[Any] = [device]
    if source:
        query += " and s.source = %s"
        args.append(source)
    here = Path.cwd() / "env" / "stack.env"  # a worktree has none: run from the checkout that holds it
    with psycopg.connect(memory_dsn(settings, here) if here.exists() else memory_dsn(settings)) as conn:
        rows = conn.execute(query, args).fetchall()
    out = []
    for label, xyz, keyframe, jpeg, box in rows:
        path = Path(root) / jpeg
        if path.exists():
            out.append(Sighting(label, np.asarray(xyz, float), keyframe, path, [float(v) for v in box]))
    return out


def pairs(sightings: list[Sighting], seed: int = 0) -> dict[str, list[tuple[int, int]]]:
    kinds: dict[str, list[tuple[int, int]]] = {"same": [], "other label": [], "same label elsewhere": []}
    for i, j in itertools.combinations(range(len(sightings)), 2):
        a, b = sightings[i], sightings[j]
        if a.keyframe == b.keyframe:
            continue
        d = float(np.linalg.norm(a.xyz - b.xyz))
        if a.label == b.label and d <= SAME_M:
            kinds["same"].append((i, j))
        elif a.label == b.label and d >= OTHER_M:
            kinds["same label elsewhere"].append((i, j))
        elif a.label != b.label and d >= OTHER_M:
            kinds["other label"].append((i, j))
    rng = random.Random(seed)
    return {k: rng.sample(v, min(len(v), MAX_PAIRS)) for k, v in kinds.items()}


def crops(sightings: list[Sighting]) -> list[bytes]:
    return [box_crops(s.jpeg.read_bytes(), [s.box])[0] for s in sightings]


def embedder(name: str, device: str) -> Callable[[list[bytes]], np.ndarray]:
    import torch
    from transformers import AutoImageProcessor, AutoModel, AutoProcessor

    repo = MODELS[name]
    model = AutoModel.from_pretrained(repo).to(device).eval()
    processor = (
        AutoProcessor.from_pretrained(repo) if name.startswith("siglip") else AutoImageProcessor.from_pretrained(repo)
    )

    def embed(jpegs: list[bytes]) -> np.ndarray:
        from basir.memory.models import decode_rgb

        images = [decode_rgb(j) for j in jpegs]
        out = []
        with torch.inference_mode():
            for start in range(0, len(images), 32):
                inputs = processor(images=images[start : start + 32], return_tensors="pt").to(device)
                if name.startswith("siglip"):
                    features = model.get_image_features(pixel_values=inputs["pixel_values"])
                    if not isinstance(features, torch.Tensor):  # newer transformers return an output object
                        features = features.pooler_output
                else:
                    features = model(**inputs).last_hidden_state[:, 0]  # the CLS token
                out.append(torch.nn.functional.normalize(features.float(), dim=-1).cpu().numpy())
        return np.concatenate(out)

    return embed


def best_threshold(same: np.ndarray, other: np.ndarray) -> tuple[float, float, float, float]:
    """(threshold, precision, recall, F1) with the best F1 for "same" = cosine >= threshold."""
    best = (1.0, 0.0, 0.0, 0.0)
    for t in np.linspace(0.3, 0.99, 139):
        tp, fp = float((same >= t).sum()), float((other >= t).sum())
        if tp == 0:
            continue
        precision, recall = tp / (tp + fp), tp / len(same)
        f1 = 2 * precision * recall / (precision + recall)
        if f1 > best[3]:
            best = (float(t), precision, recall, f1)
    return best


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", default="phone-uomc")
    parser.add_argument("--source", default="scan", help="sightings source (blank = all)")
    parser.add_argument("--models", default=",".join(MODELS))
    parser.add_argument("--torch-device", default="cpu")
    args = parser.parse_args()
    sightings = load(args.device, args.source or None)
    kinds = pairs(sightings)
    print(f"{len(sightings)} sightings; pairs: " + ", ".join(f"{k} {len(v)}" for k, v in kinds.items()))
    if not kinds["same"]:
        print("no same-object pairs: nothing to measure")
        return 1
    images = crops(sightings)
    for name in args.models.split(","):
        vectors = embedder(name, args.torch_device)(images)
        scores = {k: np.array([float(vectors[i] @ vectors[j]) for i, j in v]) for k, v in kinds.items()}
        other = np.concatenate([scores["other label"], scores["same label elsewhere"]])
        t, precision, recall, f1 = best_threshold(scores["same"], other)
        print(f"\n{name}")
        for k, v in scores.items():
            if len(v):
                q = np.percentile(v, [5, 25, 50, 75, 95])
                spread = "  ".join(
                    f"{n} {x:.3f}" for n, x in zip(("p5", "p25", "median", "p75", "p95"), q, strict=True)
                )
                print(f"  {k:22s} n={len(v):5d}  {spread}")
        print(f"  best threshold {t:.3f}: precision {precision:.2f}, recall {recall:.2f}, F1 {f1:.2f}")
        hard = scores["same label elsewhere"]
        if len(hard):
            print(f"  same label elsewhere at or above it: {float((hard >= t).mean()):.0%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
