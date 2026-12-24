"""The camera's pan/tilt (robot/basir_robot/pantilt.py) and the base node's pure helpers (wiring, IMU)."""

from __future__ import annotations

import math
from pathlib import Path
import struct

from basir_robot.base import GyroBias, imu_from_raw, wire_sides
from basir_robot.pantilt import PanTilt, PanTiltConfig, Pca9685, ServoConfig
from basir_robot.pantilt_calibrate import Calibration
import pytest


class FakePwm:
    def __init__(self) -> None:
        self.pulses: dict[int, float] = {}
        self.offs: list[int] = []

    def pulse(self, channel: int, us: float) -> None:
        self.pulses[channel] = us

    def off(self, channel: int) -> None:
        self.offs.append(channel)


def test_pulse_math_with_trim_direction_and_limits() -> None:
    s = ServoConfig(channel=0, min_rad=-1.0, max_rad=0.5, centre_us=1520, direction=-1)
    assert s.pulse_us(0.0) == 1520
    assert s.pulse_us(0.5) == pytest.approx(1520 - 0.5 * 2000 / math.pi)
    assert s.pulse_us(3.0) == s.pulse_us(0.5)  # clamped to the limit
    assert ServoConfig(channel=0, min_rad=-9, max_rad=9).pulse_us(9) == 2500  # never past the servo's pulse range


def test_ramp_estimate_and_settled() -> None:
    pwm = FakePwm()
    pt = PanTilt(pwm, PanTiltConfig(max_speed_rad_s=1.0, settle_s=0.25))
    pt.aim(pan=0.5, tilt=9.0)  # tilt clamps to 0.9
    pt.step(0.1)
    assert pt.angles == pytest.approx((0.1, 0.1))
    assert not pt.settled
    for _ in range(4):
        pt.step(0.1)
    assert pt.angles[0] == pytest.approx(0.5) and not pt.settled  # tilt is still on its way
    for _ in range(4):
        pt.step(0.1)
    assert pt.angles == pytest.approx((0.5, 0.9))
    assert not pt.settled  # arrived, mechanics still moving
    for _ in range(3):
        pt.step(0.1)
    assert pt.settled
    assert pwm.pulses[0] == pytest.approx(1500 + 0.5 * 2000 / math.pi)
    pt.relax()
    assert sorted(pwm.offs) == [0, 1] and not pt.enabled


def test_no_pulses_before_the_first_aim() -> None:
    pwm = FakePwm()
    pt = PanTilt(pwm)
    pt.step(0.02)
    assert pwm.pulses == {}


def test_config_round_trip(tmp_path: Path) -> None:
    c = PanTiltConfig()
    c.pan.centre_us, c.tilt.direction = 1475, -1
    path = c.save(tmp_path / "pantilt.json")
    back = PanTiltConfig.load(path)
    assert back.pan.centre_us == 1475 and back.tilt.direction == -1 and back.tilt.max_rad == 0.9
    assert PanTiltConfig.load(tmp_path / "missing.json").pan.centre_us == 1500


class FakeBus:
    def __init__(self) -> None:
        self.writes: list[tuple[int, int, object]] = []

    def write_byte_data(self, address: int, register: int, value: int) -> None:
        self.writes.append((address, register, value))

    def write_i2c_block_data(self, address: int, register: int, data: list[int]) -> None:
        self.writes.append((address, register, list(data)))


def test_pca9685_registers() -> None:
    bus = FakeBus()
    pca = Pca9685(bus)
    assert (0x40, 0xFE, 121) in bus.writes  # 50 Hz prescaler
    pca.pulse(1, 1500)
    assert bus.writes[-1] == (0x40, 0x06 + 4, [0, 0, 307 & 0xFF, 307 >> 8])
    pca.off(1)
    assert bus.writes[-1] == (0x40, 0x0A, [0, 0, 0, 0x10])


def test_calibration_keys_follow_the_direction() -> None:
    cal = Calibration.start(PanTiltConfig())
    cal.key("a")  # pan left: positive radians
    assert cal.angle(cal.config.pan, cal.pan_us) > 0
    cal.key("w")  # tilt up: negative radians
    assert cal.angle(cal.config.tilt, cal.tilt_us) < 0
    cal.key("f")
    assert cal.config.pan.direction == -1
    for _ in range(3):
        cal.key("S")  # down, ten times bigger
    cal.key("[")
    assert cal.config.tilt.max_rad > 0.3
    cal.key("c")
    assert cal.config.pan.centre_us == cal.pan_us
    assert not cal.key("q")


def test_calibration_problems() -> None:
    cal = Calibration.start(PanTiltConfig())
    assert cal.problems() == []
    cal.config.tilt.max_rad = 0.2
    assert any("look down" in p for p in cal.problems())


def test_wire_sides() -> None:
    assert wire_sides(0.2, 0.5, False, False, False) == (0.2, 0.5)
    assert wire_sides(0.2, 0.5, True, False, True) == (-0.5, 0.2)


def test_imu_from_raw_and_mount_yaw() -> None:
    raw = struct.pack(">7h", 16384, 0, 16384, 0, 0, 0, round(65.5 * 90))
    s = imu_from_raw(raw)
    assert s.accel == pytest.approx((9.80665, 0, 9.80665))
    assert s.gyro[2] == pytest.approx(math.pi / 2)
    turned = imu_from_raw(raw, mount_yaw=math.pi / 2)
    assert turned.accel[:2] == pytest.approx((0, 9.80665), abs=1e-9)


def test_gyro_bias_restarts_when_moved() -> None:
    g = GyroBias(samples=10, still_rad_s=0.05)
    for _ in range(5):
        g.add((0.01, 0.0, 0.02))
    g.add((0.0, 0.0, 0.5))  # picked up
    assert g.restarts == 1 and g.bias is None
    for _ in range(10):
        g.add((0.01, 0.0, 0.02))
    assert g.bias == pytest.approx((0.01, 0.0, 0.02))
    assert g.correct((0.01, 0.0, 0.12)) == pytest.approx((0.0, 0.0, 0.1))
