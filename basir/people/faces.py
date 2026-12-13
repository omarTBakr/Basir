"""Faces: find them in a frame, turn each into a 512-d identity embedding, and blur them (docs/41).

The model is InsightFace's `buffalo_l` pair, run in PyTorch on the GPU (inside the GPU worker, like the other
perception models): the ONNX files are converted once with `onnx2torch`, so no second CUDA runtime is loaded.

- SCRFD-10G (`det_10g.onnx`): face boxes and five landmarks (eyes, nose, mouth corners), ~9 ms at 640 px.
- ArcFace R50 (`w600k_r50.onnx`): the face cut out and aligned to 112 x 112 by its landmarks, ~5 ms; two
  embeddings of one person have a cosine of ~0.4 and more, two people usually below ~0.2 (`FACE_MATCH`).

The weights are for non-commercial research only (InsightFace's terms). They are not downloaded here: put
`det_10g.onnx` and `w600k_r50.onnx` in `FACE_MODEL_DIR` (docs/41 has the commands and checksums). Each file is
checked against its SHA-256 before it is loaded. `FaceModel` is the interface the rest of Basir uses, so another
model (OpenCV YuNet + SFace, Apache-2.0) can replace this one.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import logging
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np

logger = logging.getLogger("basir.people.faces")

DETECTOR = ("det_10g.onnx", "5838f7fe053675b1c7a08b633df49e7af5495cee0493c7dcf6697200b85b5b91")
EMBEDDER = ("w600k_r50.onnx", "4c06341c33c2ca1f86781dab0e829f88ad5b64be9fba56e56bc9ebdefc619e43")
DETECT_SIZE = 640  # SCRFD's input side; frames are letterboxed into it
STRIDES = (8, 16, 32)
ANCHORS = 2  # per grid cell
DETECT_MIN = 0.5  # face score kept
NMS_IOU = 0.4
MIN_FACE_PX = 24  # smaller faces are too blurry to recognise (and rarely the person you talk to)
# Where ArcFace expects the five landmarks in its 112 x 112 input.
ARCFACE_POINTS = np.array(
    [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]],
    dtype=np.float32,
)


@dataclass(frozen=True)
class Face:
    """One face in a frame: its box and landmarks in frame pixels, and its unit-length identity embedding."""

    box: tuple[float, float, float, float]  # x0, y0, x1, y1
    score: float
    landmarks: tuple[tuple[float, float], ...]  # five (x, y)
    embedding: np.ndarray  # float32 (512,), L2-normalised

    @property
    def area(self) -> float:
        return max(0.0, self.box[2] - self.box[0]) * max(0.0, self.box[3] - self.box[1])

    @property
    def center(self) -> tuple[float, float]:
        return ((self.box[0] + self.box[2]) / 2, (self.box[1] + self.box[3]) / 2)

    def to_wire(self) -> dict[str, Any]:
        """For the worker's pipe (plain types and one array)."""
        return {
            "box": list(self.box),
            "score": self.score,
            "landmarks": [list(p) for p in self.landmarks],
            "embedding": self.embedding,
        }

    @staticmethod
    def from_wire(data: dict[str, Any]) -> Face:
        box = [float(v) for v in data["box"]]
        return Face(
            (box[0], box[1], box[2], box[3]),
            float(data["score"]),
            tuple((float(p[0]), float(p[1])) for p in data["landmarks"]),
            np.asarray(data["embedding"], dtype=np.float32),
        )


class FaceModel(Protocol):
    def faces(self, jpeg: bytes) -> list[Face]: ...


def check_file(path: Path, sha256: str) -> None:
    """Raise FileNotFoundError / ValueError unless `path` exists and has that SHA-256."""
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing: see docs/41 for where to get the face model")
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    if digest.hexdigest() != sha256:
        raise ValueError(f"{path} does not match its SHA-256: download it again (docs/41)")


def model_ready(model_dir: Path) -> bool:
    """Both model files are where FACE_MODEL_DIR says (their checksums are checked when the worker loads them)."""
    folder = Path(model_dir).expanduser()
    return all((folder / name).is_file() for name, _ in (DETECTOR, EMBEDDER))


class ArcFaceModel:
    """SCRFD + ArcFace in PyTorch (inside the GPU worker)."""

    def __init__(self, model_dir: Path, device: str) -> None:
        import onnx
        from onnx2torch import convert
        import torch

        self.torch = torch
        self.device = device
        nets = []
        for name, sha in (DETECTOR, EMBEDDER):
            path = Path(model_dir).expanduser() / name
            check_file(path, sha)
            nets.append(convert(onnx.load(str(path))).to(device).eval())
        self.detector, self.embedder = nets
        self._anchors: dict[int, np.ndarray] = {}

    def faces(self, jpeg: bytes) -> list[Face]:
        bgr = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("undecodable JPEG")
        boxes, scores, landmarks = self.detect(bgr)
        if not len(boxes):
            return []
        crops = np.stack([align(bgr, lm) for lm in landmarks])
        embeddings = self.embed(crops)
        return [
            Face(
                (float(b[0]), float(b[1]), float(b[2]), float(b[3])),
                float(s),
                tuple((float(p[0]), float(p[1])) for p in lm),
                e,
            )
            for b, s, lm, e in zip(boxes, scores, landmarks, embeddings, strict=True)
        ]

    def detect(self, bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Boxes (n, 4), scores (n,), landmarks (n, 5, 2) in the frame's pixels."""
        h, w = bgr.shape[:2]
        scale = DETECT_SIZE / max(h, w)
        resized = cv2.resize(bgr, (round(w * scale), round(h * scale)))
        canvas = np.zeros((DETECT_SIZE, DETECT_SIZE, 3), np.uint8)
        canvas[: resized.shape[0], : resized.shape[1]] = resized
        x = (cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) - 127.5) / 128.0
        tensor = self.torch.from_numpy(x.transpose(2, 0, 1)[None]).to(self.device)
        with self.torch.inference_mode():
            outputs = [o.float().cpu().numpy() for o in self.detector(tensor)]
        return decode_scrfd(outputs, scale, self._anchor_centres)

    def embed(self, crops: np.ndarray) -> np.ndarray:
        """Aligned 112 x 112 BGR crops (n, 112, 112, 3) -> unit embeddings (n, 512)."""
        x = (crops[..., ::-1].astype(np.float32) - 127.5) / 127.5
        tensor = self.torch.from_numpy(np.ascontiguousarray(x.transpose(0, 3, 1, 2))).to(self.device)
        with self.torch.inference_mode():
            features = self.embedder(tensor).float().cpu().numpy()
        return features / np.maximum(np.linalg.norm(features, axis=1, keepdims=True), 1e-12)

    def _anchor_centres(self, stride: int) -> np.ndarray:
        if stride not in self._anchors:
            self._anchors[stride] = anchor_centres(stride)
        return self._anchors[stride]


def anchor_centres(stride: int, size: int = DETECT_SIZE) -> np.ndarray:
    """(cells * ANCHORS, 2) pixel centres of one SCRFD level, row by row, each repeated per anchor."""
    side = size // stride
    ys, xs = np.mgrid[:side, :side]
    centres = (np.stack([xs, ys], axis=-1).reshape(-1, 2) * stride).astype(np.float32)
    return np.repeat(centres, ANCHORS, axis=0)


def decode_scrfd(
    outputs: list[np.ndarray], scale: float, centres_for: Any = anchor_centres, threshold: float = DETECT_MIN
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """SCRFD's nine outputs (scores, box distances and landmark offsets for strides 8, 16, 32) -> faces in the
    original frame (divided by the letterbox `scale`), best first, overlaps removed."""
    levels = len(STRIDES)
    boxes, scores, points = [], [], []
    for i, stride in enumerate(STRIDES):
        score = outputs[i].reshape(-1)
        keep = score >= threshold
        if not keep.any():
            continue
        centres = centres_for(stride)[keep]
        d = outputs[i + levels].reshape(-1, 4)[keep] * stride
        boxes.append(np.concatenate([centres - d[:, :2], centres + d[:, 2:]], axis=1))
        k = outputs[i + 2 * levels].reshape(-1, 10)[keep].reshape(-1, 5, 2) * stride
        points.append(k + centres[:, None, :])
        scores.append(score[keep])
    if not boxes:
        return np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros((0, 5, 2), np.float32)
    box = np.concatenate(boxes) / scale
    score = np.concatenate(scores)
    point = np.concatenate(points) / scale
    big = np.minimum(box[:, 2] - box[:, 0], box[:, 3] - box[:, 1]) >= MIN_FACE_PX
    box, score, point = box[big], score[big], point[big]
    order = nms(box, score)
    return box[order].astype(np.float32), score[order].astype(np.float32), point[order].astype(np.float32)


def nms(boxes: np.ndarray, scores: np.ndarray, overlap: float = NMS_IOU) -> list[int]:
    """Indices kept, best first."""
    order = list(np.argsort(-scores))
    kept: list[int] = []
    while order:
        i = order.pop(0)
        kept.append(int(i))
        order = [j for j in order if _iou(boxes[i], boxes[j]) < overlap]
    return kept


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / union) if union > 0 else 0.0


def align(bgr: np.ndarray, landmarks: np.ndarray) -> np.ndarray:
    """The face cut out to ArcFace's 112 x 112, its five landmarks moved onto ARCFACE_POINTS (similarity)."""
    matrix, _ = cv2.estimateAffinePartial2D(np.asarray(landmarks, np.float32), ARCFACE_POINTS, method=cv2.LMEDS)
    if matrix is None:  # degenerate landmarks: a plain resize of the face's box
        x0, y0 = np.min(landmarks, axis=0).astype(int)
        x1, y1 = np.max(landmarks, axis=0).astype(int)
        crop = bgr[max(0, y0) : max(y0 + 1, y1), max(0, x0) : max(x0 + 1, x1)]
        return cv2.resize(crop, (112, 112))
    return cv2.warpAffine(bgr, matrix, (112, 112), borderValue=0.0)


def blur_faces(jpeg: bytes, boxes: list[tuple[float, ...]] | list[list[float]], quality: int = 90) -> bytes:
    """The frame with each face box (grown by 20 %) blurred beyond recognition; unchanged without boxes."""
    if not boxes:
        return jpeg
    bgr = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        return jpeg
    h, w = bgr.shape[:2]
    for box in boxes:
        x0, y0, x1, y1 = (float(v) for v in box[:4])
        gx, gy = (x1 - x0) * 0.1, (y1 - y0) * 0.1
        a, b = max(0, int(x0 - gx)), max(0, int(y0 - gy))
        c, d = min(w, int(x1 + gx) + 1), min(h, int(y1 + gy) + 1)
        if c - a < 2 or d - b < 2:
            continue
        region = bgr[b:d, a:c]
        small = cv2.resize(region, (max(1, (c - a) // 12), max(1, (d - b) // 12)), interpolation=cv2.INTER_AREA)
        bgr[b:d, a:c] = cv2.GaussianBlur(cv2.resize(small, (c - a, d - b), interpolation=cv2.INTER_LINEAR), (0, 0), 3)
    ok, out = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return out.tobytes() if ok else jpeg


def face_thumbnail(jpeg: bytes, box: tuple[float, ...], side: int = 160) -> bytes | None:
    """A square JPEG of one face (grown by 40 %) for the People tab, or None."""
    bgr = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        return None
    h, w = bgr.shape[:2]
    x0, y0, x1, y1 = (float(v) for v in box[:4])
    cx, cy, half = (x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0) * 0.7
    a, b, c, d = int(max(0, cx - half)), int(max(0, cy - half)), int(min(w, cx + half)), int(min(h, cy + half))
    if c - a < 4 or d - b < 4:
        return None
    ok, out = cv2.imencode(".jpg", cv2.resize(bgr[b:d, a:c], (side, side)), [cv2.IMWRITE_JPEG_QUALITY, 85])
    return out.tobytes() if ok else None
