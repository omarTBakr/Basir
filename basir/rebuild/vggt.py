"""VGGT (Meta, CVPR 2025) as the after-walk map model (docs/54).

VGGT looks at a batch of frames together and returns every frame's camera pose, intrinsics and depth. It is not on
PyPI and its package pins numpy<2, so its code (plain PyTorch) is fetched once at a pinned commit into
`Settings.rebuild_dir / "vggt"` and imported from there; the weights (facebook/VGGT-1B, ~5 GB, Meta's research
licence) come from Hugging Face. Only the camera and depth heads are built.

On the 8 GB laptop GPU, with Gemma and the Basir worker stopped: 24 frames at 518 x 686 peak at 5.4 GB with the
backbone in bfloat16 and the depth head decoding 2 frames at a time.
"""

from __future__ import annotations

import logging
from pathlib import Path
import subprocess
import sys
from typing import Any

import cv2
import numpy as np

from basir.rebuild.geometry import ChunkResult

logger = logging.getLogger("basir.rebuild.vggt")

REPO = "https://github.com/facebookresearch/vggt.git"
COMMIT = "a288dd0f14786c93483e45524328726ab7b1b4ce"
WEIGHTS = ("facebook/VGGT-1B", "model.pt")
WIDTH, HEIGHT = 518, 686  # multiples of the 14 px patch; the phone's 3:4 portrait
HEAD_FRAMES = 2  # frames the depth head decodes at once (8 by default does not fit next to the speech model)


def ensure_code(folder: Path) -> Path:
    """VGGT's code at COMMIT in `folder` (cloned on first use), importable from then on."""
    if not (folder / "vggt" / "models" / "vggt.py").exists():  # a namespace package: no __init__.py
        logger.info("Fetching VGGT's code into %s", folder)
        folder.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--quiet", REPO, str(folder)], check=True)
    head = subprocess.run(["git", "-C", str(folder), "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
    if head.stdout.strip() != COMMIT:
        subprocess.run(["git", "-C", str(folder), "fetch", "--quiet", "origin", COMMIT], check=False)
        subprocess.run(["git", "-C", str(folder), "checkout", "--quiet", COMMIT], check=True)
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))
    return folder


class VggtModel:
    """`model(rgbs, frames)` -> ChunkResult for one chunk of the walk (RGB uint8 frames, any size)."""

    def __init__(self, code_dir: Path, device: str = "cuda") -> None:
        self.code_dir = code_dir
        self.device = device
        self.model: Any = None
        self.peak_gib = 0.0

    def load(self) -> None:
        import torch

        ensure_code(self.code_dir)
        from huggingface_hub import hf_hub_download
        from vggt.models.vggt import VGGT

        model = VGGT(enable_point=False, enable_track=False)
        state = torch.load(hf_hub_download(*WEIGHTS), map_location="cpu")
        model.load_state_dict(state, strict=False)  # the point and track heads' weights are not used
        del state
        model.aggregator.to(torch.bfloat16)
        aggregate = model.aggregator.forward

        def aggregator_bf16(images: Any) -> Any:  # the heads run in float32 with autocast off
            tokens, start = aggregate(images.to(torch.bfloat16))
            return [t.float() if t is not None else None for t in tokens], start

        model.aggregator.forward = aggregator_bf16
        decode = model.depth_head.forward
        model.depth_head.forward = lambda *a, **k: decode(*a, **(k | {"frames_chunk_size": HEAD_FRAMES}))
        self.model = model.eval().to(self.device)

    def unload(self) -> None:
        import torch

        self.model = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def __call__(self, rgbs: list[np.ndarray], frames: list[int]) -> ChunkResult:
        import torch

        if self.model is None:
            self.load()  # puts VGGT's code on the path first
        from vggt.utils.pose_enc import pose_encoding_to_extri_intri

        batch = np.stack([cv2.resize(rgb, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA) for rgb in rgbs])
        images = torch.from_numpy(batch).permute(0, 3, 1, 2).float().div(255).to(self.device)[None]
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            out = self.model(images)
        if torch.cuda.is_available():
            self.peak_gib = max(self.peak_gib, torch.cuda.max_memory_allocated() / 2**30)
        extrinsics, intrinsics = pose_encoding_to_extri_intri(out["pose_enc"].float(), (HEIGHT, WIDTH))
        extrinsics, intrinsics = extrinsics[0].cpu().numpy(), intrinsics[0].cpu().numpy()
        depth = out["depth"][0, ..., 0].float().cpu().numpy()
        confidence = out["depth_conf"][0].float().cpu().numpy()
        poses = []
        for e in extrinsics:  # camera-from-world 3 x 4 -> world-from-camera 4 x 4
            m = np.eye(4)
            m[:3, :4] = e
            poses.append(np.linalg.inv(m))
        del out, images
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return ChunkResult(list(frames), poses, list(depth), list(confidence), list(intrinsics))
