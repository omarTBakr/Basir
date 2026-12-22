"""The Pi's side of the serial link to the ESP32 motor board (robot/firmware, docs/60).

Same frames as `robot/firmware/lib/basir_link/basir_link.h`:

    0xAA  len  cmd  payload  crc8      len = 1 + payload bytes, crc8 (poly 0x07) over len, cmd, payload

Pi -> ESP32: SPEED (int16 left, int16 right, thousandths of full speed), STOP, PING.
ESP32 -> Pi: STATUS (flags: bit 0 e-stop, bit 1 stopped by its 300 ms watchdog; int16 left, right; uint32 ms).
`Base` turns a twist (m/s, rad/s) into side speeds for skid steer and keeps sending it, because the board stops the
motors when 300 ms pass without a frame.
"""

from __future__ import annotations

from dataclasses import dataclass
import struct

START = 0xAA
MAX_LEN = 32
SPEED, STOP, PING, STATUS = 0x01, 0x02, 0x03, 0x81
FULL = 1000


def crc8(data: bytes) -> int:
    crc = 0
    for byte in data:
        crc ^= byte
        for _ in range(8):
            crc = ((crc << 1) ^ 0x07) & 0xFF if crc & 0x80 else (crc << 1) & 0xFF
    return crc


def frame(cmd: int, payload: bytes = b"") -> bytes:
    if len(payload) + 1 > MAX_LEN:
        raise ValueError("payload too long")
    body = bytes([len(payload) + 1, cmd]) + payload
    return bytes([START]) + body + bytes([crc8(body)])


def speed_frame(left: float, right: float) -> bytes:
    """Side speeds from -1 to 1 (clamped)."""
    to_int = [max(-FULL, min(FULL, round(v * FULL))) for v in (left, right)]
    return frame(SPEED, struct.pack("<hh", *to_int))


@dataclass(frozen=True)
class Status:
    estop: bool
    watchdog_stopped: bool
    left: float
    right: float
    ms: int


class Decoder:
    """Bytes in, complete frames out; bad frames are counted and skipped."""

    def __init__(self) -> None:
        self.buffer = bytearray()
        self.errors = 0

    def feed(self, data: bytes) -> list[tuple[int, bytes]]:
        self.buffer += data
        out: list[tuple[int, bytes]] = []
        while True:
            start = self.buffer.find(START)
            if start < 0:
                self.buffer.clear()
                return out
            del self.buffer[:start]
            if len(self.buffer) < 2:
                return out
            length = self.buffer[1]
            if not 1 <= length <= MAX_LEN:
                self.errors += 1
                del self.buffer[:1]
                continue
            if len(self.buffer) < length + 3:
                return out
            body, crc = bytes(self.buffer[1 : length + 2]), self.buffer[length + 2]
            if crc8(body) != crc:
                self.errors += 1
                del self.buffer[:1]
                continue
            out.append((body[1], body[2:]))
            del self.buffer[: length + 3]


def parse_status(payload: bytes) -> Status:
    flags, left, right, ms = struct.unpack("<BhhI", payload)
    return Status(bool(flags & 1), bool(flags & 2), left / FULL, right / FULL, ms)


def twist_to_sides(linear: float, angular: float, track_m: float, max_speed: float) -> tuple[float, float]:
    """Skid steer: m/s and rad/s -> side speeds as a fraction of `max_speed` m/s (wheel surface speed), scaled
    together so neither side passes 1 (keeps the turn's shape)."""
    left = (linear - angular * track_m / 2) / max_speed
    right = (linear + angular * track_m / 2) / max_speed
    biggest = max(1.0, abs(left), abs(right))
    return left / biggest, right / biggest
