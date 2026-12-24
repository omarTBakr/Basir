"""The robot's side of the phone <-> server wire format (`basir.api.protocol`, which documents it).

A copy of the encoder, not an import: the Pi does not install the server package. `tests/test_robot_client.py`
checks that what this writes is exactly what `basir.api.protocol.decode_frame` reads.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import struct
from typing import Any

_LENGTH = struct.Struct(">I")


@dataclass(frozen=True)
class Intrinsics:
    """Pinhole intrinsics of the colour image, in pixels."""

    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int

    def as_header(self) -> dict[str, float]:
        return {
            "fx": self.fx,
            "fy": self.fy,
            "cx": self.cx,
            "cy": self.cy,
            "width": self.width,
            "height": self.height,
        }

    def scaled(self, width: int, height: int) -> Intrinsics:
        sx, sy = width / self.width, height / self.height
        return Intrinsics(self.fx * sx, self.fy * sy, self.cx * sx, self.cy * sy, width, height)

    @staticmethod
    def from_fov(width: int, height: int, hfov_deg: float) -> Intrinsics:
        """A guess from the horizontal field of view, principal point in the centre (until the camera is calibrated)."""
        f = width / 2 / math.tan(math.radians(hfov_deg) / 2)
        return Intrinsics(f, f, width / 2, height / 2, width, height)


def _finite(values: list[float], name: str) -> list[float]:
    out = [float(v) for v in values]
    if not all(math.isfinite(v) for v in out):
        raise ValueError(f"{name} has a NaN or infinite value")
    return out


def encode(
    seq: int,
    timestamp: float,
    jpeg: bytes,
    *,
    pose: list[float] | None = None,
    world: str | None = None,
    up: list[float] | None = None,
    gravity: list[float] | None = None,
    rotation: list[float] | None = None,
    intrinsics: Intrinsics | None = None,
) -> bytes:
    """One binary message: u32 big-endian header length, the JSON header, the JPEG (protocol v1, colour only).

    `pose` is T_world_cam (camera x right, y down, z forward), row-major 4x4, in the world named `world` whose up
    axis is `up`. `gravity` is up in camera axes. Nothing is sent for a value that is None.
    """
    header: dict[str, Any] = {"seq": int(seq), "timestamp": float(timestamp)}
    if pose is not None:
        if len(pose) != 16:
            raise ValueError("pose must be 16 numbers")
        header["pose"] = _finite(pose, "pose")
        if world is not None:
            header["world"] = world
        if up is not None:
            header["up"] = _finite(up, "up")
    if gravity is not None:
        header["gravity"] = _finite(gravity, "gravity")
    if rotation is not None:
        header["rotation"] = _finite(rotation, "rotation")
    if intrinsics is not None:
        header["intrinsics"] = intrinsics.as_header()
    payload = json.dumps(header, separators=(",", ":")).encode()
    return _LENGTH.pack(len(payload)) + payload + jpeg
