"""Colour-only phones, step 0: which depth model and which tracker give usable geometry from colour alone (docs/32).

Every candidate runs on TUM sequences with their depth and pose hidden, and is scored against them.

Depth (one image at a time, metres): ``gt`` (the sensor: the upper bound for each tracker), Depth Anything V2
Metric-Indoor ``dav2s`` / ``dav2b`` / ``dav2l`` (Small 25 M, Base 97 M, Large 335 M; transformers), and ``da3m``
(Depth Anything 3 Metric-Large, 0.35 B, Apache-2.0; metres = focal * output / 300; needs ``DA3_SRC``, a checkout of
github.com/ByteDance-Seed/Depth-Anything-3's src/ folder, plus ``--with addict --with einops --with omegaconf``).

Pose, with basir.estimate's own trackers on depth downscaled to 256 columns like the server: ``pnp`` (ORB matched to
the last keyframe, PnP + RANSAC on its depth) and ``odom`` (Open3D hybrid RGB-D odometry).

Intrinsics: the true ones, or a 65 degree horizontal field of view guess.

Reported per sequence: depth AbsRel and delta < 1.25; ATE RMSE (metric: rigid alignment only; and scale-aligned) over
the longest tracking segment, its share of the frames and the number of segments; ms per frame; peak GPU memory.
MLflow ``colour-only``; JSON in reports/colour_only/.

    uv run python scripts/bench_colour_only.py [--datasets fr1/desk,fr1/room] [--stride 4] [--models gt,dav2s]
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
from pathlib import Path
import sys
import time
import types
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np
import torch

from basir.core.types import CameraIntrinsics, Frame
from basir.estimate.depth import small_size
from basir.estimate.tracker import FeatureTracker, OdometryTracker
from basir.ingest.datasets.prepare import dataset_dir
from basir.ingest.sources.tum import TUMDatasetSource
from utilities.experiment import log_artifact, log_metrics, log_params, set_tags, start_run

ROOT = Path(__file__).resolve().parent.parent
EXPERIMENT = "colour-only"
GUESS_HFOV_DEG = 65.0
DEPTH_WIDTH = 256  # Settings.estimate_depth_width
logger = logging.getLogger("bench_colour_only")


# ---------- scoring ----------
def depth_errors(pred: np.ndarray, gt: np.ndarray) -> tuple[float, float]:
    """AbsRel and the share of pixels with max(pred/gt, gt/pred) < 1.25, over valid ground truth (0.1-8 m)."""
    valid = (gt > 0.1) & (gt < 8.0) & (pred > 0)
    if not valid.any():
        return math.nan, math.nan
    p, g = pred[valid], gt[valid]
    absrel = float(np.mean(np.abs(p - g) / g))
    delta = float(np.mean(np.maximum(p / g, g / p) < 1.25))
    return absrel, delta


def umeyama(src: np.ndarray, dst: np.ndarray, scale: bool) -> tuple[np.ndarray, np.ndarray, float]:
    """R, t, s minimising |dst - (s R src + t)| (Umeyama 1991). src, dst: N x 3."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    cov = xd.T @ xs / len(src)
    u, d, vt = np.linalg.svd(cov)
    sign = np.eye(3)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        sign[2, 2] = -1
    r = u @ sign @ vt
    s = float(np.trace(np.diag(d) @ sign) / xs.var(0).sum()) if scale else 1.0
    t = mu_d - s * r @ mu_s
    return r, t, s


def ate_rmse(est: np.ndarray, gt: np.ndarray, scale: bool) -> tuple[float, float]:
    """ATE RMSE (m) of camera positions after alignment, and the scale found (1 when not fitted)."""
    r, t, s = umeyama(est, gt, scale)
    aligned = (s * (r @ est.T)).T + t
    return float(np.sqrt(np.mean(np.sum((aligned - gt) ** 2, axis=1)))), s


def guess_intrinsics(width: int, height: int, hfov_deg: float = GUESS_HFOV_DEG) -> CameraIntrinsics:
    f = width / 2 / math.tan(math.radians(hfov_deg) / 2)
    return CameraIntrinsics(fx=f, fy=f, cx=width / 2, cy=height / 2, width=width, height=height)


# ---------- depth models ----------
class DepthV2Small:
    name = "dav2s"
    repo = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"

    def __init__(self) -> None:
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        self.processor = AutoImageProcessor.from_pretrained(self.repo)
        self.model = AutoModelForDepthEstimation.from_pretrained(self.repo, dtype=torch.float16).cuda().eval()

    @torch.inference_mode()
    def depth(self, rgb: np.ndarray, intr: CameraIntrinsics) -> np.ndarray:
        inputs = self.processor(images=rgb, return_tensors="pt").to("cuda", torch.float16)
        out = self.model(**inputs).predicted_depth  # 1 x h x w, metres (the indoor head is metric)
        up = torch.nn.functional.interpolate(out[None].float(), size=rgb.shape[:2], mode="bilinear")
        return up[0, 0].cpu().numpy()


class DepthV2Base(DepthV2Small):
    name = "dav2b"
    repo = "depth-anything/Depth-Anything-V2-Metric-Indoor-Base-hf"


class DepthV2Large(DepthV2Small):
    name = "dav2l"
    repo = "depth-anything/Depth-Anything-V2-Metric-Indoor-Large-hf"


class DepthOracle:
    """The sensor's own depth: the upper bound for each tracker."""

    name = "gt"

    def depth(self, rgb: np.ndarray, intr: CameraIntrinsics, frame: Frame | None = None) -> np.ndarray:
        assert frame is not None and frame.depth is not None
        return frame.depth.astype(np.float32)


def _load_da3(name: str) -> Any:
    """DA3 from DA3_SRC; packages only its export code needs are stubbed."""
    src = os.environ.get("DA3_SRC")
    if not src:
        raise SystemExit("Set DA3_SRC to the src/ folder of a Depth-Anything-3 checkout")
    sys.path.insert(0, src)
    for missing in ("moviepy", "moviepy.editor", "plyfile", "pycolmap", "gsplat", "trimesh", "imageio", "e3nn"):
        try:
            __import__(missing)
        except ImportError:
            sys.modules[missing] = types.ModuleType(missing)
    from depth_anything_3.api import DepthAnything3

    return DepthAnything3.from_pretrained(name).to("cuda").eval()


class DepthDA3Metric:
    name = "da3m"

    def __init__(self) -> None:
        self.model = _load_da3("depth-anything/DA3METRIC-LARGE")

    def depth(self, rgb: np.ndarray, intr: CameraIntrinsics) -> np.ndarray:
        pred = self.model.inference([rgb], process_res=504)
        raw = cv2.resize(pred.depth[0].astype(np.float32), (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR)
        return (intr.fx + intr.fy) / 2 * raw / 300.0


# ---------- run ----------
def gpu_peak_mb() -> float:
    return torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else 0.0


def run_tracker(name: str, frames: list[Frame], depths: list[np.ndarray], intr: CameraIntrinsics) -> dict[str, Any]:
    """Run one of basir.estimate's trackers over a sequence (depth downscaled like the server does)."""
    h, w = frames[0].rgb.shape[:2]
    dw, dh = small_size(w, h, DEPTH_WIDTH)
    if name == "odom":
        tracker: Any = OdometryTracker(intr.scaled(dw, dh))
    else:
        tracker = FeatureTracker(intr)
    poses = np.full((len(frames), 4, 4), np.nan)
    segments = np.full(len(frames), -1)
    t0 = time.perf_counter()
    for i, (f, d) in enumerate(zip(frames, depths, strict=True)):
        small_d = cv2.resize(d, (dw, dh), interpolation=cv2.INTER_NEAREST)
        rgb = cv2.resize(f.rgb, (dw, dh), interpolation=cv2.INTER_AREA) if name == "odom" else f.rgb
        tr = tracker.track(rgb, small_d)
        if tr.pose is not None:
            poses[i], segments[i] = tr.pose, tr.segment
    ms = 1000 * (time.perf_counter() - t0) / len(frames)
    seg_ids, counts = np.unique(segments[segments >= 0], return_counts=True)
    best = seg_ids[np.argmax(counts)] if len(seg_ids) else -1
    keep = segments == best
    gt = np.stack([f.pose.matrix[:3, 3] for f in frames])  # type: ignore[union-attr]
    if keep.sum() < 3:
        return {"pose": name, "coverage": 0.0, "segments": len(seg_ids), "pose_ms": ms}
    ate, _ = ate_rmse(poses[keep, :3, 3], gt[keep], scale=False)
    ate_s, scale = ate_rmse(poses[keep, :3, 3], gt[keep], scale=True)
    return {
        "pose": name,
        "ate_m": ate,
        "ate_scaled_m": ate_s,
        "scale": scale,
        "coverage": float(keep.mean()),
        "segments": len(seg_ids),
        "pose_ms": ms,
    }


def run_sequence(
    name: str, stride: int, max_frames: int, models: dict[str, Any], trackers: list[str]
) -> list[dict[str, Any]]:
    root = dataset_dir(name)
    frames = [f for f in TUMDatasetSource(root, stride=stride, max_frames=max_frames) if f.pose is not None]
    true_k = frames[0].intrinsics
    h, w = frames[0].rgb.shape[:2]
    rows = []
    for dname, model in models.items():
        for kname, intr in (("true", true_k), ("guess65", guess_intrinsics(w, h))):
            if dname == "gt" and kname != "true":
                continue
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            depths = [model.depth(f.rgb, intr, f) if dname == "gt" else model.depth(f.rgb, intr) for f in frames]
            depth_ms = 1000 * (time.perf_counter() - t0) / len(frames)
            errs = [depth_errors(d, f.depth) for d, f in zip(depths, frames, strict=True) if f.depth is not None]
            for tname in trackers:
                row = {
                    "sequence": name,
                    "depth": dname,
                    "intrinsics": kname,
                    "frames": len(frames),
                    "absrel": float(np.nanmean([e[0] for e in errs])),
                    "delta1": float(np.nanmean([e[1] for e in errs])),
                    "depth_ms": depth_ms,
                    "gpu_peak_mb": gpu_peak_mb(),
                } | run_tracker(tname, frames, depths, intr)
                rows.append(row)
                print(json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()}), flush=True)
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", default="fr1/desk,fr1/room")
    parser.add_argument("--stride", type=int, default=4, help="every Nth frame (TUM is 30 fps; phones send ~8)")
    parser.add_argument("--max-frames", type=int, default=200)
    parser.add_argument("--models", default="gt,dav2s,dav2b,dav2l", help="depth: gt, dav2s, dav2b, dav2l, da3m")
    parser.add_argument("--trackers", default="pnp,odom", help="pose from basir.estimate: pnp, odom")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING)
    wanted = args.models.split(",")
    models: dict[str, Any] = {}
    loaders = {
        "gt": DepthOracle,
        "dav2s": DepthV2Small,
        "dav2b": DepthV2Base,
        "dav2l": DepthV2Large,
        "da3m": DepthDA3Metric,
    }
    load_mb = {}
    for m in wanted:
        before = torch.cuda.memory_allocated()
        models[m] = loaders[m]()
        load_mb[m] = (torch.cuda.memory_allocated() - before) / 2**20
    print("weights on GPU (MB):", {k: round(v) for k, v in load_mb.items()}, flush=True)
    rows: list[dict[str, Any]] = []
    with start_run(EXPERIMENT, run_name=f"bench-{time.strftime('%Y%m%d-%H%M%S')}"):
        set_tags({"step": "0"})
        log_params(
            {"stride": args.stride, "max_frames": args.max_frames, "models": args.models, "trackers": args.trackers}
        )
        for name in args.datasets.split(","):
            rows.extend(run_sequence(name, args.stride, args.max_frames, models, args.trackers.split(",")))
        for r in rows:
            key = f"{r['sequence'].replace('/', '_')}_{r['depth']}_{r['pose']}_{r['intrinsics']}"
            log_metrics({f"{key}_{k}": float(v) for k, v in r.items() if isinstance(v, int | float)})
        out = ROOT / "reports" / "colour_only"
        out.mkdir(parents=True, exist_ok=True)
        path = out / "bench.json"
        path.write_text(json.dumps({"weights_mb": load_mb, "rows": rows}, indent=2))
        log_artifact(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
