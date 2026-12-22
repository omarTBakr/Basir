"""Measure the robot camera's intrinsics once with a printed checkerboard: `python -m basir_robot.calibrate`.

Print a 9x6 inner-corner checkerboard (OpenCV's pattern), measure one square, and hold it in front of the camera at
different distances and angles. Every `--every` seconds a frame where the whole board is found is kept; after
`--shots` of them the intrinsics are solved and written to `~/.config/basir-robot/camera.json`, which the client
sends with every frame. Auto-framing must stay off: it changes the intrinsics.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

from basir_robot.camera import UvcCamera
from basir_robot.link import CONFIG_DIR


def board_points(cols: int, rows: int, square_m: float) -> np.ndarray:
    grid = np.zeros((rows * cols, 3), np.float32)
    grid[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square_m
    return grid


def solve(
    corners: list[np.ndarray], size: tuple[int, int], cols: int, rows: int, square_m: float
) -> tuple[dict[str, float], float]:
    """Intrinsics (fx, fy, cx, cy, width, height) and the RMS reprojection error in pixels."""
    objects = [board_points(cols, rows, square_m)] * len(corners)
    rms, k, _, _, _ = cv2.calibrateCamera(objects, corners, size, None, None)
    return (
        {
            "fx": float(k[0, 0]),
            "fy": float(k[1, 1]),
            "cx": float(k[0, 2]),
            "cy": float(k[1, 2]),
            "width": size[0],
            "height": size[1],
        },
        float(rms),
    )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--camera", default="/dev/video0")
    p.add_argument("--size", default="1280x720")
    p.add_argument("--cols", type=int, default=9)
    p.add_argument("--rows", type=int, default=6)
    p.add_argument("--square", type=float, default=0.025, help="one square's side in metres")
    p.add_argument("--shots", type=int, default=20)
    p.add_argument("--every", type=float, default=1.0)
    p.add_argument("--out", type=Path, default=CONFIG_DIR / "camera.json")
    args = p.parse_args(argv)
    width, height = (int(v) for v in args.size.lower().split("x"))
    camera = UvcCamera(int(args.camera) if args.camera.isdigit() else args.camera, width, height)
    found: list[np.ndarray] = []
    last = 0.0
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    try:
        while len(found) < args.shots:
            shot = camera.latest()
            if shot is None or time.monotonic() - last < args.every:
                time.sleep(0.05)
                continue
            grey = cv2.imdecode(np.frombuffer(shot.jpeg, np.uint8), cv2.IMREAD_GRAYSCALE)
            if grey is None:
                continue
            ok, corners = cv2.findChessboardCorners(grey, (args.cols, args.rows))
            if not ok:
                continue
            found.append(cv2.cornerSubPix(grey, corners, (11, 11), (-1, -1), criteria))
            last = time.monotonic()
            print(f"board {len(found)}/{args.shots}")
    finally:
        camera.close()
    intrinsics, rms = solve(found, (width, height), args.cols, args.rows, args.square)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({**intrinsics, "rms_px": rms}, indent=2))
    print(f"fx {intrinsics['fx']:.1f} fy {intrinsics['fy']:.1f}, error {rms:.2f} px -> {args.out}")
    return 0 if rms < 1.0 else 1


if __name__ == "__main__":
    sys.exit(main())
