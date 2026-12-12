"""The real perception models on TUM fr1_room frames: SigLIP 2 retrieval, Grounding DINO, SAM 2.

Deselected by default; run with `uv run pytest -m gpu tests/test_memory_gpu.py` (needs ~1.7 GB of
free VRAM and the pinned models in the Hugging Face cache, or the network to fetch them).
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

pytestmark = [pytest.mark.gpu, pytest.mark.slow]

ROOM = Path(__file__).resolve().parent.parent / "datasets" / "rgbd_dataset_freiburg1_room" / "rgb"


@pytest.fixture(scope="module")
def model():  # type: ignore[no-untyped-def]
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA GPU")
    if not ROOM.is_dir():
        pytest.skip("fr1_room is not downloaded (scripts/prepare_datasets.py)")
    from basir.memory.models import PerceptionModel

    return PerceptionModel("cuda")


@pytest.fixture(scope="module")
def frames() -> list[bytes]:
    files = sorted(ROOM.glob("*.png"))[::25][:48]
    return [cv2.imencode(".jpg", cv2.imread(str(f)))[1].tobytes() for f in files]


def test_embeddings_are_unit_vectors_and_text_finds_matching_frames(model, frames: list[bytes]) -> None:  # type: ignore[no-untyped-def]
    images = model.embed_images(frames)
    assert images.shape == (len(frames), 768)
    assert np.allclose(np.linalg.norm(images, axis=1), 1.0, atol=1e-3)
    english, arabic = model.embed_text(["a computer monitor", "شاشة كمبيوتر"])
    top_en = set(np.argsort(images @ english)[-5:])
    top_ar = set(np.argsort(images @ arabic)[-5:])
    assert len(top_en & top_ar) >= 2  # the multilingual text tower agrees across languages


def test_the_detector_finds_a_monitor_and_sam_masks_it(model, frames: list[bytes]) -> None:  # type: ignore[no-untyped-def]
    found = model.detect(frames[:10], "computer monitor")
    best = max((b for boxes in found for b in boxes), key=lambda b: b["score"])
    assert best["score"] >= 0.5
    frame = frames[next(i for i, boxes in enumerate(found) if best in boxes)]
    mask = cv2.imdecode(np.frombuffer(model.segment(frame, best["box"]), np.uint8), cv2.IMREAD_GRAYSCALE)
    x0, y0, x1, y1 = (round(v) for v in best["box"])
    inside = mask[y0:y1, x0:x1] > 0
    assert inside.mean() > 0.2 and (mask > 0).sum() <= inside.sum() * 1.5  # mostly within its box
    assert all(b["score"] < 0.35 for boxes in model.detect(frames[:4], "elephant") for b in boxes)


def test_the_scan_finds_desk_objects_in_one_pass(model, frames: list[bytes]) -> None:  # type: ignore[no-untyped-def]
    """OWLv2 (the catalogue's detector) labels its boxes with the asked nouns; nothing for an absent one."""
    nouns = ["monitor", "keyboard", "chair", "elephant"]
    found = [b for jpeg in frames[:10] for b in model.detect_nouns(jpeg, nouns) if b["score"] >= 0.25]
    labels = {b["label"] for b in found}
    assert labels <= set(nouns) and "elephant" not in labels and len(labels & {"monitor", "keyboard", "chair"}) >= 2


def test_the_teddy_bears_mask_lands_within_30_cm_of_its_label(model) -> None:  # type: ignore[no-untyped-def]
    """Detect, mask and back-project the bear on one fr1_room frame; compare with eval/phase3's label."""
    from basir.ingest.sources.tum import TUMDatasetSource
    from basir.spatial.evaluate import frame_at, ground_truth, load_labels
    from basir.spatial.locate3d import mask_position

    labels = load_labels(Path(__file__).resolve().parent.parent / "eval" / "phase3" / "objects.yaml")
    labels["objects"] = [o for o in labels["objects"] if o["phrase"] == "teddy bear"]
    frames = {"fr1/room": list(TUMDatasetSource(ROOM.parent, require_pose=False))}
    truth = ground_truth(labels, frames)["teddy bear"]
    frame = frame_at(frames["fr1/room"], truth.points[0].rgb)
    jpeg = cv2.imencode(".jpg", cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2BGR))[1].tobytes()
    best = max(model.detect([jpeg], "teddy bear")[0], key=lambda b: b["score"])
    mask = cv2.imdecode(np.frombuffer(model.segment(jpeg, best["box"]), np.uint8), cv2.IMREAD_GRAYSCALE) > 0
    assert frame.depth is not None and frame.pose is not None
    position = mask_position(mask, frame.depth, frame.intrinsics.K, frame.pose.matrix)
    assert position is not None and float(np.linalg.norm(position.xyz - truth.xyz)) < 0.30


def test_warm_loads_the_question_time_models(model) -> None:  # type: ignore[no-untyped-def]
    model.warm()
    assert model._dino is not None and model._sam is not None
    assert model.memory["dino_gb"] > 0 and model.memory["sam_gb"] > 0 and model.memory["owlv2_gb"] > 0


def test_guidance_reacquires_the_laptop_on_a_live_desk_frame_and_tracks_it(model) -> None:  # type: ignore[no-untyped-def]
    """Phase 4: the real detector + SAM 2 + depth find the laptop at its labelled 3D point, not elsewhere."""
    import asyncio

    from basir.guidance.reacquire import Reacquirer, Target, Tracker
    from basir.guidance.replay import InProcessPerception, live_from_frame
    from basir.ingest.sources.tum import TUMDatasetSource
    from basir.spatial.evaluate import frame_at, point_xyz

    root = ROOM.parent.parent / "rgbd_dataset_freiburg1_desk"
    if not root.is_dir():
        pytest.skip("fr1_desk is not downloaded")
    frames = list(TUMDatasetSource(root, require_pose=False))
    label = frame_at(frames, 1305031461.591690)
    xyz = point_xyz(label, (130, 380))
    assert xyz is not None
    perception = InProcessPerception(model)
    i = frames.index(label)
    live = [live_from_frame(f, "gpu-test", "tum-freiburg1") for f in frames[i : i + 31 : 15]]
    target = Target("laptop", xyz, "tum-freiburg1")

    async def run() -> tuple[str, str, str]:
        found = await Reacquirer(perception).check(live[0], target)  # type: ignore[arg-type]
        tracker = Tracker(perception)
        tracker.start(found)
        steps = [await tracker.step(f, target) for f in live[1:]]  # type: ignore[arg-type]
        elsewhere = Target("laptop", xyz + np.array([1.5, 0.0, 0.0]), "tum-freiburg1")
        wrong = await Reacquirer(perception).check(live[0], elsewhere)  # type: ignore[arg-type]
        return found.kind, ",".join(s.kind for s in steps), wrong.kind

    found, tracked, wrong = asyncio.run(run())
    assert found == "found"
    assert tracked == "tracked,tracked"
    assert wrong != "found"  # a spot 1.5 m away is never "found", though a laptop is in the frame
