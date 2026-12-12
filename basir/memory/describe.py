"""Phase 5 scoring for described objects: "the red mug", "the book next to the lamp", "the keys in the kitchen".

Pure helpers used by `MemoryLocator` when the question describes the object (docs/30):

- attribute: SigLIP 2 similarity of each candidate's crop to "a photo of a red mug", minus its similarity to
  "a photo of a mug", so the attribute counts and the noun does not;
- near: how close the candidate's box is to a box of the other object in the same keyframe;
- place: SigLIP 2 similarity of the whole keyframe to "a photo of a kitchen".

Each becomes a 0..1 score over the candidates, weighted into `Candidate.score`.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

W_ATTRIBUTE, W_NEAR, W_PLACE = 0.5, 0.3, 0.2
CROP_MARGIN = 0.15  # crop the box plus this share of its size on each side
CONTEXT_MARGIN = 0.6  # wider crops for the picture check of "next to …": the other object must show
MIN_ATTRIBUTE_RANGE = 0.02  # SigLIP differences between crops are small: do not blow noise up
MIN_PLACE_RANGE = 0.02
NEAR_SCALE = 1.5  # near score exp(-d / scale), d = centre distance in the candidate box's diagonals
SAME_BOX_IOU = 0.5
MAX_BOXES_PER_FRAME = 4


def iou(a: list[float], b: list[float]) -> float:
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def distinct_boxes(boxes: list[dict], det_min: float, cap: int = MAX_BOXES_PER_FRAME) -> list[dict]:
    """The boxes of one keyframe that pass `det_min`, best first, without near-duplicates (IoU > 0.5)."""
    kept: list[dict] = []
    for b in sorted(boxes, key=lambda b: b["score"], reverse=True):
        if b["score"] < det_min:
            break
        if all(iou(b["box"], k["box"]) <= SAME_BOX_IOU for k in kept):
            kept.append(b)
        if len(kept) >= cap:
            break
    return kept


def crop(image: np.ndarray, box: list[float], margin: float = CROP_MARGIN) -> np.ndarray:
    """The box plus `margin` of its size on each side, clipped to the image."""
    h, w = image.shape[:2]
    bw, bh = box[2] - box[0], box[3] - box[1]
    x0, y0 = max(0, int(box[0] - margin * bw)), max(0, int(box[1] - margin * bh))
    x1, y1 = min(w, math.ceil(box[2] + margin * bw)), min(h, math.ceil(box[3] + margin * bh))
    if x1 <= x0 or y1 <= y0:
        return image
    return image[y0:y1, x0:x1]


def jpeg(image: np.ndarray, quality: int = 90) -> bytes:
    ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("could not encode the crop")
    return data.tobytes()


def spread(values: np.ndarray | list[float], min_range: float) -> np.ndarray:
    """Min-max to 0..1 over at least `min_range`, so near-equal values stay near-equal."""
    v = np.asarray(values, dtype=np.float64)
    if v.size == 0:
        return v
    return (v - v.min()) / max(float(v.max() - v.min()), min_range)


def attribute_scores(crops: np.ndarray, described: np.ndarray, plain: np.ndarray) -> np.ndarray:
    """0..1 per crop: how much more the crop looks like the described object than like the plain noun.

    `crops` is (n, d) of unit image embeddings; `described` and `plain` are unit text embeddings (d,).
    """
    if len(crops) == 0:
        return np.zeros(0)
    gain = crops @ described - crops @ plain
    return spread(gain, MIN_ATTRIBUTE_RANGE)


def near_score(box: list[float], others: list[list[float]]) -> float:
    """1 when a box of the other object touches this one, falling off with distance; 0 with none in the frame.

    A box that is this one (IoU > 0.5: the detector called the same thing both) does not count.
    """
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    diagonal = max(math.hypot(box[2] - box[0], box[3] - box[1]), 1.0)
    best = 0.0
    for o in others:
        if iou(box, o) > SAME_BOX_IOU:
            continue
        ox, oy = (o[0] + o[2]) / 2, (o[1] + o[3]) / 2
        d = math.hypot(cx - ox, cy - oy) / diagonal
        best = max(best, math.exp(-d / NEAR_SCALE))
    return best
