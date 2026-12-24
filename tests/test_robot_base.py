"""The Pi side of the ESP32 serial link (robot/basir_robot/base.py); the firmware side is tested by `pio test`."""

from __future__ import annotations

import struct

from basir_robot.base import STATUS, Decoder, crc8, frame, parse_status, speed_frame, twist_to_sides
import pytest


def test_crc_matches_the_firmware() -> None:
    assert crc8(b"123456789") == 0xF4  # same check value as test_known_crc in robot/firmware


def test_speed_frame_layout() -> None:
    assert speed_frame(-0.5, 2.0) == bytes([0xAA, 5, 0x01]) + struct.pack("<hh", -500, 1000) + bytes(
        [crc8(bytes([5, 0x01]) + struct.pack("<hh", -500, 1000))]
    )


def test_decoder_skips_noise_and_bad_frames() -> None:
    status = frame(STATUS, struct.pack("<BhhI", 3, 250, -250, 1234))
    broken = bytearray(status)
    broken[-1] ^= 0xFF
    d = Decoder()
    got = d.feed(b"\x00\x13" + bytes(broken) + status[:4])
    assert got == [] and d.errors == 1
    got = d.feed(status[4:])
    assert len(got) == 1 and got[0][0] == STATUS
    s = parse_status(got[0][1])
    assert s.estop and s.watchdog_stopped and s.left == 0.25 and s.right == -0.25 and s.ms == 1234


def test_twist_to_sides() -> None:
    assert twist_to_sides(0.2, 0.0, 0.3, 0.4) == (0.5, 0.5)
    left, right = twist_to_sides(0.0, 1.0, 0.3, 0.3)  # turn in place, left
    assert left == pytest.approx(-0.5) and right == pytest.approx(0.5)
    left, right = twist_to_sides(0.4, 2.0, 0.3, 0.4)  # too fast: scaled down together
    assert right == pytest.approx(1.0) and left == pytest.approx(0.25 / 1.75)
