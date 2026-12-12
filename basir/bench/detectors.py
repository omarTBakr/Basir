"""The detectors compared by `scripts/bench_detectors.py` (docs/37), behind one interface: a picture and words in,
labelled boxes with scores out.

Every model runs at its usual input size for 640x480 keyframes (Grounding DINO family at 480 px like the app, the
others at their fixed sizes), in bf16 on the GPU where the model allows it, one frame at a time. Each word list is
split into the chunks the model can read at once. A per-word non-maximum suppression (IoU 0.5) is applied to every
model alike, so duplicate boxes do not count as false alarms for one model and not another.
"""

from __future__ import annotations

from collections.abc import Sequence
import contextlib
from dataclasses import dataclass
import gc
from pathlib import Path
import time
from typing import Any

import numpy as np

from basir.bench.scoring import Box, iou

# The Grounding DINO settings the benchmark ran with (the app keeps its own copies in basir.memory.models)
DETECT_SIZE = {"shortest_edge": 480, "longest_edge": 800}


def match_noun(label: str, nouns: list[str]) -> str | None:
    """The noun a Grounding DINO text span stands for: exact, else the longest noun inside it or containing it."""
    label = label.strip().lower()
    if label in nouns:
        return label
    hits = [n for n in nouns if n in label or (label and label in n)]
    return max(hits, key=len) if hits else None


LOW_THRESHOLD = 0.05  # keep weak boxes too: the score cut-off is chosen afterwards, per model
NMS_IOU = 0.5
FULL_SIZE = {"shortest_edge": 800, "longest_edge": 1333}  # the processors' own default
# Ultralytics saves weights and its text model in the working folder: keep them out of the project
YOLO_CACHE = Path.home() / ".cache" / "basir" / "ultralytics"


def nms(boxes: list[Box], overlap: float = NMS_IOU) -> list[Box]:
    kept: list[Box] = []
    for b in sorted(boxes, key=lambda b: -b.score):
        if all(k.label != b.label or iou(k.xyxy, b.xyxy) < overlap for k in kept):
            kept.append(b)
    return kept


def _box(label: str, xyxy: Sequence[float], score: float, w: int, h: int) -> Box:
    x0, y0, x1, y1 = (float(v) for v in xyxy)
    return Box(label, (max(0.0, x0), max(0.0, y0), min(float(w), x1), min(float(h), y1)), float(score))


@dataclass
class Spec:
    name: str
    family: str  # gdino, owlv2, omdet, florence, yolo
    repo: str
    revision: str | None = None
    chunk: int = 128  # words per forward pass (the whole list for models that read any number at once)
    scan: bool = True  # tried for the scan job (all 80 nouns on every keyframe)
    question: bool = True  # tried for the question job (one phrase)
    scores: bool = True  # gives a confidence per box (Florence-2 does not)
    licence: str = "Apache-2.0"
    size: dict[str, int] | None = None  # Grounding DINO family: input size (default: the app's 480 px)


SPECS = [
    Spec(
        "grounding-dino-tiny",
        "gdino",
        "IDEA-Research/grounding-dino-tiny",
        "a2bb814dd30d776dcf7e30523b00659f4f141c71",
        16,
    ),
    Spec(
        "grounding-dino-base",
        "gdino",
        "IDEA-Research/grounding-dino-base",
        "12bdfa3120f3e7ec7b434d90674b3396eccf88eb",
        16,
        scan=False,
    ),
    Spec(
        "mm-grounding-dino-tiny",
        "gdino",
        "openmmlab-community/mm_grounding_dino_tiny_o365v1_goldg_v3det",
        "ef2053aa1e0cc9d9cee1df31ca919ee9aae4fc8e",
        16,
    ),
    Spec("llmdet-tiny", "gdino", "iSEE-Laboratory/llmdet_tiny", "d05199165a19320a9236396e20fca0a5e065189c", 16),
    Spec(
        "grounding-dino-tiny-800",
        "gdino",
        "IDEA-Research/grounding-dino-tiny",
        "a2bb814dd30d776dcf7e30523b00659f4f141c71",
        16,
        size=FULL_SIZE,
    ),
    Spec(
        "mm-grounding-dino-tiny-800",
        "gdino",
        "openmmlab-community/mm_grounding_dino_tiny_o365v1_goldg_v3det",
        "ef2053aa1e0cc9d9cee1df31ca919ee9aae4fc8e",
        16,
        size=FULL_SIZE,
    ),
    Spec(
        "llmdet-tiny-800",
        "gdino",
        "iSEE-Laboratory/llmdet_tiny",
        "d05199165a19320a9236396e20fca0a5e065189c",
        16,
        size=FULL_SIZE,
    ),
    Spec("owlv2-base", "owlv2", "google/owlv2-base-patch16-ensemble", "cfd3195ba4ea9592eec887ded089f4c08eff231d"),
    Spec(
        "omdet-turbo",
        "omdet",
        "omlab/omdet-turbo-swin-tiny-hf",
        "0baefcd002897ce30b1f5e840591fe0e7b99d3fb",
        question=True,
    ),
    Spec(
        "florence-2-base",
        "florence",
        "florence-community/Florence-2-base",
        "00921df66db728a9ceb750f5eca43e5c203a2051",
        1,
        scan=False,
        scores=False,
        licence="MIT",
    ),
    Spec("yolo-world-v2-s", "yolo", "yolov8s-worldv2.pt", question=False, licence="AGPL-3.0"),
    Spec("yolo-world-v2-m", "yolo", "yolov8m-worldv2.pt", question=False, licence="AGPL-3.0"),
    Spec("yoloe-11s", "yolo", "yoloe-11s-seg.pt", question=False, licence="AGPL-3.0"),
    Spec("yoloe-11m", "yolo", "yoloe-11m-seg.pt", question=False, licence="AGPL-3.0"),
]


def spec(name: str) -> Spec:
    return next(s for s in SPECS if s.name == name)


class Detector:
    """Load once, then `detect(rgb, words)`; `load_s` and the CUDA peak are read by the bench."""

    def __init__(self, s: Spec, device: str = "cuda") -> None:
        import torch

        self.spec, self.device, self.torch = s, device, torch
        self.dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
        self._words: tuple[str, ...] | None = None
        start = time.perf_counter()
        self._load()
        self.load_s = time.perf_counter() - start

    # --- loading ---------------------------------------------------------------------------------
    def _load(self) -> None:
        s = self.spec
        if s.family == "yolo":
            self._load_yolo()
            return
        import transformers as t

        kinds: dict[str, tuple[Any, Any]] = {
            "gdino": (t.AutoProcessor, t.AutoModelForZeroShotObjectDetection),
            "owlv2": (t.Owlv2Processor, t.Owlv2ForObjectDetection),
            "omdet": (t.AutoProcessor, t.OmDetTurboForObjectDetection),
            "florence": (t.AutoProcessor, t.Florence2ForConditionalGeneration),
        }
        proc_cls, model_cls = kinds[s.family]
        self.processor = proc_cls.from_pretrained(s.repo, revision=s.revision)
        dtype = self.dtype if s.family != "omdet" else self.torch.float32  # omdet's fused ops want fp32
        self.model = model_cls.from_pretrained(s.repo, revision=s.revision, dtype=dtype).to(self.device).eval()
        self.model_dtype = dtype

    def _load_yolo(self) -> None:
        from ultralytics import YOLO, YOLOE, YOLOWorld

        YOLO_CACHE.mkdir(parents=True, exist_ok=True)
        with contextlib.chdir(YOLO_CACHE):
            self._open_yolo(YOLO, YOLOE, YOLOWorld)

    def _open_yolo(self, YOLO: Any, YOLOE: Any, YOLOWorld: Any) -> None:
        if self.spec.repo.startswith("yoloe"):
            self.model = YOLOE(self.spec.repo)
        elif "world" in self.spec.repo:
            self.model = YOLOWorld(self.spec.repo)
        else:
            self.model = YOLO(self.spec.repo)

    def close(self) -> None:
        del self.model
        gc.collect()
        if self.device.startswith("cuda"):
            self.torch.cuda.empty_cache()

    # --- detection -------------------------------------------------------------------------------
    def detect(self, rgb: np.ndarray, words: Sequence[str]) -> list[Box]:
        words = [w.strip().lower() for w in words]
        out: list[Box] = []
        step = self.spec.chunk
        with self.torch.inference_mode():
            for i in range(0, len(words), step):
                out += getattr(self, f"_{self.spec.family}")(rgb, words[i : i + step])
        return nms(out)

    def _gdino(self, rgb: np.ndarray, words: list[str]) -> list[Box]:
        h, w = rgb.shape[:2]
        text = ". ".join(words) + "."
        inputs = self.processor(images=[rgb], text=[text], size=self.spec.size or DETECT_SIZE, return_tensors="pt").to(
            self.device
        )
        inputs["pixel_values"] = inputs["pixel_values"].to(self.model_dtype)
        outputs = self.model(**inputs)
        result = self.processor.post_process_grounded_object_detection(
            outputs, inputs["input_ids"], threshold=LOW_THRESHOLD, text_threshold=LOW_THRESHOLD, target_sizes=[(h, w)]
        )[0]
        labels = result.get("text_labels", result.get("labels", []))
        boxes = []
        for box, sc, label in zip(result["boxes"], result["scores"], labels, strict=True):
            noun = match_noun(str(label), words)
            if noun is not None:
                boxes.append(_box(noun, box.tolist(), float(sc), w, h))
        return boxes

    def _owlv2(self, rgb: np.ndarray, words: list[str]) -> list[Box]:
        h, w = rgb.shape[:2]
        inputs = self.processor(text=[[f"a photo of a {x}" for x in words]], images=rgb, return_tensors="pt")
        inputs = inputs.to(self.device)
        inputs["pixel_values"] = inputs["pixel_values"].to(self.model_dtype)
        outputs = self.model(**inputs)
        side = max(h, w)  # OWLv2 pads to a square: boxes come back in the padded frame
        result = self.processor.post_process_grounded_object_detection(
            outputs, threshold=LOW_THRESHOLD, target_sizes=[(side, side)]
        )[0]
        return [
            _box(words[int(label)], box.tolist(), float(sc), w, h)
            for box, sc, label in zip(result["boxes"], result["scores"], result["labels"], strict=True)
        ]

    def _omdet(self, rgb: np.ndarray, words: list[str]) -> list[Box]:
        h, w = rgb.shape[:2]
        inputs = self.processor(images=rgb, text=words, return_tensors="pt").to(self.device)
        outputs = self.model(**inputs)
        result = self.processor.post_process_grounded_object_detection(
            outputs, text_labels=[words], threshold=LOW_THRESHOLD, nms_threshold=NMS_IOU, target_sizes=[(h, w)]
        )[0]
        labels = result.get("text_labels", result.get("classes", []))
        return [
            _box(str(label), box.tolist(), float(sc), w, h)
            for box, sc, label in zip(result["boxes"], result["scores"], labels, strict=True)
        ]

    def _florence(self, rgb: np.ndarray, words: list[str]) -> list[Box]:
        h, w = rgb.shape[:2]
        task = "<CAPTION_TO_PHRASE_GROUNDING>"
        boxes = []
        for word in words:
            inputs = self.processor(text=task + word, images=rgb, return_tensors="pt").to(self.device)
            inputs["pixel_values"] = inputs["pixel_values"].to(self.model_dtype)
            ids = self.model.generate(**inputs, max_new_tokens=128, num_beams=3, do_sample=False)
            text = self.processor.batch_decode(ids, skip_special_tokens=False)[0]
            parsed: Any = self.processor.post_process_generation(text, task=task, image_size=(w, h))
            for box in parsed.get(task, {}).get("bboxes", []):
                boxes.append(_box(word, box, 1.0, w, h))  # Florence-2 gives no confidence
        return boxes

    def _yolo(self, rgb: np.ndarray, words: list[str]) -> list[Box]:
        h, w = rgb.shape[:2]
        if self._words != tuple(words):  # text embeddings once per word list, as the app would
            with contextlib.chdir(YOLO_CACHE):  # the text model is fetched on first use
                if self.spec.repo.startswith("yoloe"):
                    self.model.set_classes(words, self.model.get_text_pe(words))
                else:
                    self.model.set_classes(words)
            self._words = tuple(words)
        result = self.model.predict(rgb[:, :, ::-1], conf=LOW_THRESHOLD, imgsz=640, verbose=False)[0]
        names = result.names
        return [
            _box(str(names[int(c)]), xyxy, float(sc), w, h)
            for xyxy, sc, c in zip(
                result.boxes.xyxy.tolist(), result.boxes.conf.tolist(), result.boxes.cls.tolist(), strict=True
            )
        ]
