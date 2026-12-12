"""Metric depth from one colour image, for phones that send no depth (docs/32).

Depth Anything V2 Metric-Indoor-Base (Apache-2.0, 97 M parameters, 0.19 GB in fp16, ~36 ms a frame) runs inside the
GPU worker process; on TUM it had half Small's depth error and matched Large at a third of the time. The server only
sees the encoded result: depth at a small size (`width` columns), which is all the live map, the memory's 3D placement
and the tracker need, sent like phone depth (uint16 millimetres) so `decode_depth` and every consumer stay unchanged.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

REPO = "depth-anything/Depth-Anything-V2-Metric-Indoor-Base-hf"
WIRE_SCALE = 0.001  # metres per uint16 step, like ARCore depth on the phone page
MAX_DEPTH_M = 20.0  # the indoor head's range; anything past it is dropped


def encode_depth(depth_m: np.ndarray) -> tuple[bytes, dict[str, float]]:
    """float metres -> (uint16 little-endian bytes, the header's `depth` dict). 0 or non-finite = no reading."""
    clean = np.where(np.isfinite(depth_m) & (depth_m > 0) & (depth_m < MAX_DEPTH_M), depth_m, 0.0)
    values = np.round(clean / WIRE_SCALE).astype("<u2")
    height, width = values.shape
    return values.tobytes(), {"width": float(width), "height": float(height), "scale": WIRE_SCALE}


def small_size(width: int, height: int, target_width: int) -> tuple[int, int]:
    """(w, h) with `target_width` columns (never larger than the image) and the image's aspect ratio."""
    w = min(target_width, width)
    return w, max(1, round(height * w / width))


class MetricDepth:
    """The depth model, loaded on first use in the GPU worker."""

    def __init__(self, device: str) -> None:
        self.device = device
        self._model: Any = None
        self._processor: Any = None

    def load(self) -> None:
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
        self._processor = AutoImageProcessor.from_pretrained(REPO)
        self._model = AutoModelForDepthEstimation.from_pretrained(REPO, dtype=dtype).to(self.device).eval()

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def __call__(self, rgb: np.ndarray, width: int) -> np.ndarray:
        """RGB uint8 image -> float32 metres at `width` columns (aspect kept)."""
        import torch

        if self._model is None:
            self.load()
        dtype = next(self._model.parameters()).dtype
        with torch.inference_mode():
            inputs = self._processor(images=rgb, return_tensors="pt").to(self.device, dtype)
            out = self._model(**inputs).predicted_depth  # 1 x h x w, metres (the indoor head is metric)
        depth = out[0].float().cpu().numpy()
        w, h = small_size(rgb.shape[1], rgb.shape[0], width)
        return cv2.resize(depth, (w, h), interpolation=cv2.INTER_LINEAR)

    def unload(self) -> None:
        self._model = None
        self._processor = None
