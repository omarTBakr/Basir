"""Phase 5 step 0: can the local Gemma 4 E4B pick the right crop, and how fast?

Crops come from the hand-placed boxes in eval/phase4/masks.yaml (TUM fr1). Each trial shows the target crop among
the crops of other objects, shuffled, and asks which one is the phrase. Two layouts:

- ``separate``: 5 images in one message;
- ``montage``: one image with the 5 crops side by side, numbered.

Prints accuracy and time per layout and writes reports/bench_rerank/results.json. Needs the llm container with the
vision projector (Docker/llm/compose.yml) and the TUM fr1 sequences.

Usage:
    python scripts/bench_rerank.py [--trials 20] [--side 160] [--crops 4]
"""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path
import random
import statistics
import sys
import time

import cv2
import httpx
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from basir.query.rerank import montage, parse_pick
from utilities.config import get_settings

ROOT = Path(__file__).resolve().parents[1]
SEQ = {"fr1/room": "rgbd_dataset_freiburg1_room", "fr1/desk": "rgbd_dataset_freiburg1_desk"}


def crop(entry: dict, side: int) -> np.ndarray:
    folder = ROOT / "datasets" / SEQ[entry["seq"]] / "rgb"
    image = cv2.imread(str(folder / f"{entry['rgb']:.6f}.png"))
    assert image is not None, entry
    x0, y0, x1, y1 = (int(v) for v in entry["box"])
    piece = image[y0:y1, x0:x1]
    scale = side / max(piece.shape[:2])
    return cv2.resize(piece, (max(1, round(piece.shape[1] * scale)), max(1, round(piece.shape[0] * scale))))


def data_url(image: np.ndarray) -> str:
    ok, jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85])
    assert ok
    return "data:image/jpeg;base64," + base64.b64encode(jpeg.tobytes()).decode()


def ask(client: httpx.Client, url: str, model: str, images: list[str], question: str) -> tuple[str, float]:
    content: list[dict] = [{"type": "image_url", "image_url": {"url": u}} for u in images]
    content.append({"type": "text", "text": question})
    start = time.perf_counter()
    reply = client.post(
        f"{url}/v1/chat/completions",
        json={
            "model": model,
            "messages": [{"role": "user", "content": content}],
            "max_tokens": 40,
            "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": False},
        },
        timeout=60,
    )
    reply.raise_for_status()
    return reply.json()["choices"][0]["message"]["content"], time.perf_counter() - start


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--side", type=int, default=160)
    parser.add_argument("--crops", type=int, default=4, help="crops per question, the target included")
    args = parser.parse_args()
    settings = get_settings()
    entries = yaml.safe_load((ROOT / "eval/phase4/masks.yaml").read_text())["frames"]
    rng = random.Random(7)
    results: dict[str, dict] = {}
    with httpx.Client() as client:
        ask(client, settings.llm_url, settings.llm_model, [data_url(crop(entries[0], args.side))], "What is this?")
        for layout in ("montage", "separate"):
            times, right = [], 0
            for t in range(args.trials):
                target = entries[t % len(entries)]
                others = rng.sample([e for e in entries if e["phrase"] != target["phrase"]], args.crops - 1)
                tiles = [target, *others]
                rng.shuffle(tiles)
                crops = [crop(e, args.side) for e in tiles]
                answer_at = tiles.index(target) + 1
                question = (
                    f"These are {len(crops)} numbered pictures. Which one shows the {target['phrase']}? "
                    'Answer only with JSON: {"pick": <number or null>, "why": "<a few words>"}'
                )
                images = [data_url(montage(crops, args.side))] if layout == "montage" else [data_url(c) for c in crops]
                text, seconds = ask(client, settings.llm_url, settings.llm_model, images, question)
                pick, _ = parse_pick(text, len(crops))
                right += pick == answer_at
                times.append(seconds)
                print(f"{layout} {target['phrase']:16s} want {answer_at} got {pick} in {seconds:.2f} s")
            results[layout] = {
                "accuracy": right / args.trials,
                "p50_s": statistics.median(times),
                "p95_s": sorted(times)[int(0.95 * (len(times) - 1))],
            }
            print(layout, results[layout])
    out = ROOT / "reports/bench_rerank"
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(
        json.dumps({"side": args.side, "crops": args.crops, "results": results}, indent=2)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
