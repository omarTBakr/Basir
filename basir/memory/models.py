"""Perception models, inside the GPU worker process (never imported by the server process).

- SigLIP 2 (base/256, 768-d): image and text embeddings in one space; multilingual text, so
  Arabic phrases work. Loaded at start and kept resident (~0.4 GB fp16).
- Grounding DINO tiny: open-vocabulary boxes for an English phrase (questions and guidance).
- OWLv2 base: the catalogue's whole noun list in one pass (the background scan that stores object positions).
  The detector benchmark (docs/37) found it far better for the scan (AP50 0.60 against 0.23, ~70 ms against
  470 ms); for described questions the end-to-end test stayed better with Grounding DINO (93 % against ~79 %), so
  the two are split (the user's choice, 2026-12-09).
- SAM 2.1 tiny: an instance mask from the winning box, at question time only.

Grounding DINO, OWLv2 and SAM 2 are loaded and run once by `warm()` when the worker starts, and stay resident
(`idle_unload_s` = 0, the default; a positive value frees them after that long without a question).
Loading them at the first question cost ~20 s. Every model is pinned to a Hugging Face revision.
"""

from __future__ import annotations

import io
import logging
import time
from typing import Any

import cv2
import numpy as np

from basir.spatial.locate3d import mask_ok

logger = logging.getLogger("basir.memory.models")

SIGLIP = ("google/siglip2-base-patch16-256", "3f9f96cb90da5dbc758b01813f2f6f1aee24c1ab")
DINO = ("IDEA-Research/grounding-dino-tiny", "a2bb814dd30d776dcf7e30523b00659f4f141c71")
OWLV2 = ("google/owlv2-base-patch16-ensemble", "cfd3195ba4ea9592eec887ded089f4c08eff231d")
SAM = ("facebook/sam2.1-hiera-tiny", "de431c4043854a71d8101e17995dfe596bf101a5")
TEXT_LENGTH = 64  # SigLIP 2 was trained with text padded to 64 tokens
DETECTOR_NAME = "grounding-dino-tiny"
# Keyframes are 640x480: detect at that size instead of the processor's default 800 px shortest side,
# which upscales (no new detail) and roughly doubles the deformable attention's memory.
DETECT_SIZE = {"shortest_edge": 480, "longest_edge": 800}


NOUN_FLOOR = 0.1  # OWLv2 boxes kept by detect_nouns; the catalogue applies CATALOGUE_MIN_SCORE (OWLv2 scale)
NMS_IOU = 0.5  # OWLv2 returns overlapping boxes for one object: keep the best of each label's overlaps


def prompt(word: str) -> str:
    """OWLv2's text query for a noun phrase (the CLIP-style template the benchmark used)."""
    return f"a photo of a {word.strip().lower().rstrip('.')}"


def iou(a: list[float], b: list[float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def nms(boxes: list[dict[str, Any]], overlap: float = NMS_IOU) -> list[dict[str, Any]]:
    """Best first; a box overlapping a better box of the same label by `overlap` or more is dropped."""
    kept: list[dict[str, Any]] = []
    for b in sorted(boxes, key=lambda b: -b["score"]):
        if all(k.get("label") != b.get("label") or iou(k["box"], b["box"]) < overlap for k in kept):
            kept.append(b)
    return kept


def decode_rgb(jpeg: bytes) -> np.ndarray:
    bgr = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("undecodable JPEG")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


class PerceptionModel:
    """What the worker runs for the keyframe memory."""

    detector_name = DETECTOR_NAME

    def __init__(
        self, device: str, idle_unload_s: float = 0.0, compile_detector: bool = False, face_dir: str | None = None
    ) -> None:
        import torch
        from transformers import AutoModel, AutoProcessor

        self.torch = torch
        self.device = device
        self.dtype = torch.float16 if device.startswith("cuda") else torch.float32
        self.detector_dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
        self.idle_unload_s = idle_unload_s
        self.compile_detector = compile_detector and device.startswith("cuda")
        name, revision = SIGLIP
        self.siglip_processor = AutoProcessor.from_pretrained(name, revision=revision)
        self.siglip = AutoModel.from_pretrained(name, revision=revision, torch_dtype=self.dtype).to(device).eval()
        self._dino: Any = None
        self._owlv2: Any = None
        self._sam: Any = None
        self._depth: Any = None  # basir.estimate.depth.MetricDepth, loaded by the first colour-only phone
        self.face_dir = face_dir  # docs/41: where det_10g.onnx and w600k_r50.onnx are; None = no faces
        self._faces: Any = None  # basir.people.faces.ArcFaceModel, loaded by the first face request
        self._last_query = 0.0
        self.memory: dict[str, float] = {"siglip_gb": self._allocated_gb()}

    # --- embeddings ----------------------------------------------------------------------

    def embed_images(self, jpegs: list[bytes]) -> np.ndarray:
        images = [decode_rgb(j) for j in jpegs]
        with self.torch.inference_mode():
            inputs = self.siglip_processor(images=images, return_tensors="pt").to(self.device)
            features = self.siglip.get_image_features(pixel_values=inputs["pixel_values"].to(self.dtype))
        return self._normalised(features)

    def embed_text(self, texts: list[str]) -> np.ndarray:
        with self.torch.inference_mode():
            inputs = self.siglip_processor(
                text=[t.lower() for t in texts],
                padding="max_length",
                max_length=TEXT_LENGTH,
                truncation=True,
                return_tensors="pt",
            ).to(self.device)
            features = self.siglip.get_text_features(**inputs)
        return self._normalised(features)

    def _normalised(self, features: Any) -> np.ndarray:
        if not isinstance(features, self.torch.Tensor):  # newer transformers return an output object
            features = features.pooler_output
        features = features.float()
        features = features / features.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        return features.cpu().numpy().astype(np.float32)

    # --- detection and segmentation (loaded on first question) ---------------------------

    def detect(
        self, jpegs: list[bytes], phrase: str, box_threshold: float = 0.25, batch: int = 1
    ) -> list[list[dict[str, Any]]]:
        """Boxes for `phrase` in each image: [{"box": [x0, y0, x1, y1], "score": s}, ...], best first."""
        processor, model = self._load_dino()
        text = phrase.strip().lower().rstrip(".") + "."
        out: list[list[dict[str, Any]]] = []
        for i in range(0, len(jpegs), batch):
            images = [decode_rgb(j) for j in jpegs[i : i + batch]]
            with self.torch.inference_mode():
                inputs = processor(images=images, text=[text] * len(images), size=DETECT_SIZE, return_tensors="pt").to(
                    self.device
                )
                inputs["pixel_values"] = inputs["pixel_values"].to(self.detector_dtype)
                outputs = model(**inputs)
                results = processor.post_process_grounded_object_detection(
                    outputs,
                    inputs["input_ids"],
                    threshold=box_threshold,
                    text_threshold=box_threshold,
                    target_sizes=[img.shape[:2] for img in images],
                )
            for result in results:
                pairs = sorted(
                    (
                        (round(float(score), 4), [round(float(v), 1) for v in box.tolist()])
                        for box, score in zip(result["boxes"], result["scores"], strict=True)
                    ),
                    reverse=True,
                )
                out.append([{"box": box, "score": score} for score, box in pairs[:5]])
        return out

    def detect_nouns(self, jpeg: bytes, nouns: list[str], box_threshold: float = NOUN_FLOOR) -> list[dict[str, Any]]:
        """Boxes for any of `nouns` in one image (the catalogue, docs/33): [{"box", "score", "label"}, ...].

        OWLv2 reads any number of queries in one pass; each box carries the noun of its best query."""
        return self._owlv2_boxes([decode_rgb(jpeg)], nouns, box_threshold)[0]

    def look(self, jpeg: bytes, nouns: list[str], objectness: float = 0.1, top: int = 12) -> list[dict[str, Any]]:
        """What OWLv2 sees in one frame, sure or not (docs/42): up to `top` boxes by objectness, each with its
        best noun and that noun's score: [{"box", "objectness", "label", "score"}, ...].

        A thing with a high objectness and a low best score is an object Basir cannot name."""
        processor, model = self._load_owlv2()
        image = decode_rgb(jpeg)
        h, w = image.shape[:2]
        side = float(max(h, w))  # OWLv2 pads to a square at the bottom and right
        torch = self.torch
        with torch.inference_mode():
            inputs = processor(text=[[prompt(n) for n in nouns]], images=[image], return_tensors="pt").to(self.device)
            inputs["pixel_values"] = inputs["pixel_values"].to(self.detector_dtype)
            out = model(**inputs)
            obj = torch.sigmoid(out.objectness_logits[0].float().reshape(-1))
            scores, labels = torch.sigmoid(out.logits[0].float()).max(dim=-1)
            boxes = out.pred_boxes[0].float()
            order = torch.argsort(obj, descending=True)[: top * 4]
            picked = [(int(i), float(obj[i])) for i in order.tolist() if float(obj[i]) >= objectness]
            found: list[dict[str, Any]] = []
            for i, o in picked:
                cx, cy, bw, bh = (float(v) * side for v in boxes[i].tolist())
                x0, y0 = max(0.0, cx - bw / 2), max(0.0, cy - bh / 2)
                x1, y1 = min(float(w), cx + bw / 2), min(float(h), cy + bh / 2)
                if x1 - x0 < 4 or y1 - y0 < 4:
                    continue
                found.append(
                    {
                        "box": [round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1)],
                        "objectness": round(o, 4),
                        "label": nouns[int(labels[i])].strip().lower(),
                        "score": round(float(scores[i]), 4),
                    }
                )
        kept: list[dict[str, Any]] = []
        for f in found:  # by objectness: drop a box mostly covered by a better one
            if all(iou(f["box"], k["box"]) < 0.5 for k in kept):
                kept.append(f)
            if len(kept) == top:
                break
        return kept

    def _owlv2_boxes(self, images: list[np.ndarray], words: list[str], threshold: float) -> list[list[dict[str, Any]]]:
        processor, model = self._load_owlv2()
        with self.torch.inference_mode():
            inputs = processor(text=[[prompt(w) for w in words]] * len(images), images=images, return_tensors="pt")
            inputs = inputs.to(self.device)
            inputs["pixel_values"] = inputs["pixel_values"].to(self.detector_dtype)
            outputs = model(**inputs)
            # OWLv2 pads each image to a square at the bottom and right: boxes come back in that square
            sides = [(max(img.shape[:2]),) * 2 for img in images]
            results = processor.post_process_grounded_object_detection(outputs, threshold=threshold, target_sizes=sides)
        out = []
        for image, result in zip(images, results, strict=True):
            h, w = image.shape[:2]
            found = []
            for box, score, label in zip(result["boxes"], result["scores"], result["labels"], strict=True):
                x0, y0, x1, y1 = (float(v) for v in box.tolist())
                x0, y0, x1, y1 = max(0.0, x0), max(0.0, y0), min(float(w), x1), min(float(h), y1)
                if x1 > x0 and y1 > y0:
                    found.append(
                        {
                            "box": [round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1)],
                            "score": round(float(score), 4),
                            "label": words[int(label)].strip().lower(),
                        }
                    )
            out.append(nms(found))
        return out

    def segment(self, jpeg: bytes, box: list[float], points: list[list[float]] | None = None) -> bytes:
        """The instance mask inside `box` as a PNG (0/255, the image's size); `points` are extra positive clicks."""
        processor, model = self._load_sam()
        image = decode_rgb(jpeg)
        prompts: dict[str, Any] = {"input_boxes": [[box]]}
        if points:
            prompts |= {"input_points": [[[list(p) for p in points]]], "input_labels": [[[1] * len(points)]]}
        with self.torch.inference_mode():
            inputs = processor(images=image, return_tensors="pt", **prompts).to(self.device)
            outputs = model(**inputs, multimask_output=False)
            masks = processor.post_process_masks(outputs.pred_masks.cpu(), inputs["original_sizes"].cpu())[0]
        mask = np.asarray(masks).reshape(-1, image.shape[0], image.shape[1])[0] > 0
        ok, png = cv2.imencode(".png", mask.astype(np.uint8) * 255)
        if not ok:
            raise ValueError("could not encode the mask")
        return png.tobytes()

    def _load_dino(self) -> tuple[Any, Any]:
        self._last_query = time.monotonic()
        if self._dino is None:
            from transformers import AutoProcessor, GroundingDinoForObjectDetection

            name, revision = DINO
            before = self._allocated_gb()
            processor = AutoProcessor.from_pretrained(name, revision=revision)
            # bfloat16 on the GPU: half the memory of fp32, and its range avoids fp16's overflow in
            # Grounding DINO's deformable attention. The RTX 4060 (Ada) supports it natively.
            model = GroundingDinoForObjectDetection.from_pretrained(
                name, revision=revision, torch_dtype=self.detector_dtype
            )
            model = model.to(self.device).eval()  # type: ignore[arg-type]
            if self.compile_detector:  # compiled on its first call, in warm(); same 480 px shape after that
                model = self.torch.compile(model, dynamic=False)  # type: ignore[assignment]
            self._dino = (processor, model)
            self.memory["dino_gb"] = self._allocated_gb() - before
            logger.info("Loaded %s (%.2f GB)", name, self.memory["dino_gb"])
        return self._dino

    def _load_owlv2(self) -> tuple[Any, Any]:
        if self._owlv2 is None:
            from transformers import Owlv2ForObjectDetection, Owlv2Processor

            name, revision = OWLV2
            before = self._allocated_gb()
            processor = Owlv2Processor.from_pretrained(name, revision=revision)
            model = Owlv2ForObjectDetection.from_pretrained(name, revision=revision, dtype=self.detector_dtype)
            model = model.to(self.device).eval()  # type: ignore[arg-type]
            self._owlv2 = (processor, model)
            self.memory["owlv2_gb"] = self._allocated_gb() - before
            logger.info("Loaded %s (%.2f GB)", name, self.memory["owlv2_gb"])
        return self._owlv2

    def _load_sam(self) -> tuple[Any, Any]:
        self._last_query = time.monotonic()
        if self._sam is None:
            from transformers import Sam2Model, Sam2Processor

            name, revision = SAM
            before = self._allocated_gb()
            processor = Sam2Processor.from_pretrained(name, revision=revision)
            model = Sam2Model.from_pretrained(name, revision=revision)
            model = model.to(self.device).eval()  # type: ignore[arg-type]
            self._sam = (processor, model)
            self.memory["sam_gb"] = self._allocated_gb() - before
            logger.info("Loaded %s (%.2f GB)", name, self.memory["sam_gb"])
        return self._sam

    def warm(self) -> None:
        """Load Grounding DINO, OWLv2 and SAM 2 and run each once, so no question or scan pays for loading."""
        ok, jpeg = cv2.imencode(".jpg", np.full((480, 640, 3), 127, np.uint8))
        if not ok:
            raise ValueError("could not encode the warm-up image")
        self.detect([jpeg.tobytes()], "chair")
        self.detect_nouns(jpeg.tobytes(), ["chair", "cup"])
        self.segment(jpeg.tobytes(), [100.0, 100.0, 300.0, 300.0])

    def estimate_depth(self, jpeg: bytes, width: int) -> tuple[bytes, dict[str, float]]:
        """Metric depth for a phone that sends none (docs/32): uint16 bytes + the header's `depth` dict."""
        from basir.estimate.depth import MetricDepth, encode_depth

        if self._depth is None:
            before = self._allocated_gb()
            self._depth = MetricDepth(self.device)
            self._depth.load()
            self.memory["depth_gb"] = self._allocated_gb() - before
            logger.info("Loaded the depth model (%.2f GB)", self.memory["depth_gb"])
        return encode_depth(self._depth(decode_rgb(jpeg), width))

    def faces(self, jpeg: bytes) -> list[Any]:
        """Faces in one frame (docs/41): `basir.people.faces.Face` list, best first."""
        if self.face_dir is None:
            raise RuntimeError("the face model is off (FACE_MODEL_DIR)")
        if self._faces is None:
            from pathlib import Path

            from basir.people.faces import ArcFaceModel

            before = self._allocated_gb()
            self._faces = ArcFaceModel(Path(self.face_dir), self.device)
            self.memory["faces_gb"] = self._allocated_gb() - before
            logger.info("Loaded the face model (%.2f GB)", self.memory["faces_gb"])
        return list(self._faces.faces(jpeg))

    def idle(self) -> None:
        """Free Grounding DINO and SAM 2 after `idle_unload_s` without a question (never when it is 0)."""
        if self.idle_unload_s <= 0:
            return
        if (self._dino or self._sam) and time.monotonic() - self._last_query > self.idle_unload_s:
            self._dino = self._sam = None
            if self.device.startswith("cuda"):
                self.torch.cuda.empty_cache()
            logger.info("Unloaded the detector and the segmenter after %.0f s idle", self.idle_unload_s)

    def _allocated_gb(self) -> float:
        if not self.device.startswith("cuda"):
            return 0.0
        return float(self.torch.cuda.memory_allocated()) / 1e9


CROP_MARGIN = 0.4  # docs/56: the zoomed picture shows the box plus this share of its size on every side
CROP_MIN_SIDE = 256  # pixels of the original frame, so a small object still shows what is around it


def zoom_crop(jpeg: bytes, box: list[float], margin: float = CROP_MARGIN, min_side: int = CROP_MIN_SIDE) -> bytes:
    """The part of a picture around `box` (x0, y0, x1, y1 in its pixels), square-ish, at least `min_side` wide and
    tall where the picture allows, as a JPEG: the guide shows the object itself, not the whole keyframe (docs/56)."""
    bgr = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("undecodable JPEG")
    h, w = bgr.shape[:2]
    x0, y0, x1, y1 = (float(v) for v in box)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    side_w = max((x1 - x0) * (1 + 2 * margin), min_side)
    side_h = max((y1 - y0) * (1 + 2 * margin), min_side)
    side_w, side_h = min(side_w, w), min(side_h, h)
    left = round(min(max(cx - side_w / 2, 0), w - side_w))
    top = round(min(max(cy - side_h / 2, 0), h - side_h))
    crop = bgr[top : top + round(side_h), left : left + round(side_w)]
    ok, out = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise ValueError("could not encode the crop")
    return out.tobytes()


def mask_overlay(jpeg: bytes, box: list[float] | None, mask_png: bytes | None, label: str = "") -> bytes:
    """The keyframe with the mask tinted and the box drawn, as a JPEG (for the phone and the Console)."""
    bgr = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("undecodable JPEG")
    colour = np.array([255, 140, 30], np.float32)  # BGR: Basir blue
    if mask_png:
        mask = cv2.imdecode(np.frombuffer(mask_png, np.uint8), cv2.IMREAD_GRAYSCALE)
        on = mask > 127 if mask is not None and mask.shape == bgr.shape[:2] else None
        if on is not None and box and on.any() and not mask_ok(on, box):  # docs/52: not one object: just the box
            on = None
        if on is not None:
            bgr[on] = (bgr[on] * 0.45 + colour * 0.55).astype(np.uint8)
            contours, _ = cv2.findContours(on.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(bgr, contours, -1, (255, 255, 255), 2)
    if box:
        x0, y0, x1, y1 = (round(v) for v in box)
        cv2.rectangle(bgr, (x0, y0), (x1, y1), (255, 160, 60), 2)
        if label and label.isascii():  # OpenCV cannot draw Arabic script
            cv2.putText(bgr, label, (x0 + 3, max(14, y0 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(
                bgr, label, (x0 + 3, max(14, y0 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA
            )
    ok, out = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 88])
    if not ok:
        raise ValueError("could not encode the overlay")
    return io.BytesIO(out.tobytes()).getvalue()
