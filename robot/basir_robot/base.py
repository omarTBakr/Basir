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
import math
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


def wire_sides(left: float, right: float, invert_left: bool, invert_right: bool, swap: bool) -> tuple[float, float]:
    """Undo wiring mistakes in software (found by `python -m basir_robot.selftest`): a side wired backwards, or the
    two MDD10As on the wrong sides."""
    if swap:
        left, right = right, left
    return (-left if invert_left else left), (-right if invert_right else right)


G = 9.80665
ACCEL_LSB_PER_G = 16384.0  # MPU6050 at +-2 g
GYRO_LSB_PER_DPS = 65.5  # MPU6050 at +-500 deg/s


@dataclass(frozen=True)
class ImuSample:
    accel: tuple[float, float, float]  # m/s^2
    gyro: tuple[float, float, float]  # rad/s


def imu_from_raw(raw: list[int] | bytes, mount_yaw: float = 0.0) -> ImuSample:
    """The MPU6050's 14 bytes from register 0x3B (accel xyz, temperature, gyro xyz, big-endian int16) in SI units,
    turned by `mount_yaw` about z so x points forward on the robot whatever way the GY-87 is screwed down."""
    v = struct.unpack(">7h", bytes(raw))
    ax, ay, az = (a / ACCEL_LSB_PER_G * G for a in v[0:3])
    gx, gy, gz = (math.radians(w / GYRO_LSB_PER_DPS) for w in v[4:7])
    c, s = math.cos(mount_yaw), math.sin(mount_yaw)
    return ImuSample((c * ax - s * ay, s * ax + c * ay, az), (c * gx - s * gy, s * gx + c * gy, gz))


class GyroBias:
    """The gyro's offset, averaged over the first `seconds` while the robot stands still. The EKF uses only the yaw
    rate and there are no wheel encoders, so an uncorrected offset of 0.5 deg/s turns the map 30 degrees a minute
    whenever the LiDAR odometry is weak. Moving during the window restarts it."""

    def __init__(self, samples: int = 200, still_rad_s: float = 0.05) -> None:
        self.samples, self.still = samples, still_rad_s
        self.sum = [0.0, 0.0, 0.0]
        self.count = 0
        self.restarts = 0
        self.bias: tuple[float, float, float] | None = None

    def add(self, gyro: tuple[float, float, float]) -> None:
        if self.bias is not None:
            return
        if self.count and max(abs(g - s / self.count) for g, s in zip(gyro, self.sum, strict=True)) > self.still:
            self.sum, self.count = [0.0, 0.0, 0.0], 0
            self.restarts += 1
        self.sum = [s + g for s, g in zip(self.sum, gyro, strict=True)]
        self.count += 1
        if self.count >= self.samples:
            self.bias = (self.sum[0] / self.count, self.sum[1] / self.count, self.sum[2] / self.count)

    def correct(self, gyro: tuple[float, float, float]) -> tuple[float, float, float]:
        b = self.bias or (0.0, 0.0, 0.0)
        return gyro[0] - b[0], gyro[1] - b[1], gyro[2] - b[2]
