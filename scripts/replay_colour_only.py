"""Replay a phone recording or TUM sequence through the colour-only tracker offline (docs/32).

Depth is computed once on the GPU (stop the Console first: it holds most of the 8 GB) and cached under
outputs/depth_cache/; later runs need no GPU and take seconds. Prints the summary as JSON and writes a per-frame CSV.

    uv run python scripts/replay_colour_only.py datasets/phone_phone-uomc_20261209-062853 [--hz 4] [--csv out.csv]
    uv run python scripts/replay_colour_only.py fr1/desk --hz 4 --every-depth   # the server before docs/55
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from basir.estimate.calibration import DepthScales
from basir.estimate.offline import cached_depths, device_of, load_frames, replay
from basir.ingest.datasets.prepare import dataset_dir
from utilities.config import get_settings


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("recording", help="a datasets/phone_* folder, or a TUM name such as fr1/desk")
    p.add_argument("--hz", type=float, default=10.0, help="tracking rate, like ESTIMATE_HZ (0 = every frame)")
    p.add_argument(
        "--every-depth",
        action="store_true",
        help="give every frame its depth (the server before docs/55); default: keyframes only, like the server",
    )
    p.add_argument("--max-frames", type=int, default=None)
    p.add_argument("--depth-scale", type=float, default=None, help="default: the phone's saved calibration, else 1")
    p.add_argument("--csv", type=Path, default=None, help="per-frame results")
    args = p.parse_args(argv)

    root = dataset_dir(args.recording)
    frames = load_frames(root, args.hz, args.max_frames)
    if not frames:
        print(f"No frames in {root}", file=sys.stderr)
        return 1
    settings = get_settings()
    device = device_of(root)
    scale = args.depth_scale
    if scale is None:
        saved = DepthScales(settings.devices_file.with_name("depth_scales.json")).get(device) if device else None
        scale = saved or 1.0
    cache = settings.outputs_dir / "depth_cache" / f"{root.name}.npz"
    depths = cached_depths(frames, cache)
    report = replay(root.name, frames, depths, args.hz, depth_scale=scale, ration_depth=not args.every_depth)
    summary = report.summary() | {"depth_scale": scale}
    print(json.dumps(summary, indent=2))
    if args.csv is not None:
        report.write_csv(args.csv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
