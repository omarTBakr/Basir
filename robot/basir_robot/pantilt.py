"""The camera's pan/tilt: two MG995 servos on a PCA9685 (docs/61).

Hobby servos give no feedback, so `PanTilt` keeps an estimate of where each one is:
- it ramps toward the target at `max_speed_rad_s`, so the MG995s never jump. A jump shakes the mast and blurs frames,
  and the estimate stays honest because the servo can follow the ramp;
- `/joint_states` gets the estimate, so the camera's TF is right while it moves;
- `settled` turns true `settle_s` after the estimate reaches the target, so a look waits for the mechanics.

`ServoConfig` holds one servo's trims, found with `python -m basir_robot.pantilt_calibrate` and saved as JSON in
`~/.config/basir-robot/pantilt.json`:
- the centre pulse;
- the direction;
- the limits, so the camera never hits the mast or the screen.
The defaults match the URDF joints (`robot/ros/src/basir_robot_description`).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
import os
from pathlib import Path
import time
from typing import Protocol

PERIOD_US = 20_000  # 50 Hz
COUNTS = 4096


def config_path() -> Path:
    home = Path(os.environ.get("BASIR_ROBOT_HOME", Path.home() / ".config" / "basir-robot"))
    return home / "pantilt.json"


@dataclass
class ServoConfig:
    channel: int
    min_rad: float
    max_rad: float
    centre_us: float = 1500.0
    us_per_rad: float = 2000.0 / math.pi  # 500..2500 us over 180 degrees (MG995)
    direction: int = 1  # -1 when the servo is mounted the other way round
    min_us: float = 500.0
    max_us: float = 2500.0

    def clamp(self, radians: float) -> float:
        return max(self.min_rad, min(self.max_rad, radians))

    def pulse_us(self, radians: float) -> float:
        us = self.centre_us + self.direction * self.clamp(radians) * self.us_per_rad
        return max(self.min_us, min(self.max_us, us))


@dataclass
class PanTiltConfig:
    pan: ServoConfig = field(default_factory=lambda: ServoConfig(channel=0, min_rad=-math.pi / 2, max_rad=math.pi / 2))
    tilt: ServoConfig = field(default_factory=lambda: ServoConfig(channel=1, min_rad=-0.6, max_rad=0.9))
    max_speed_rad_s: float = 1.5
    settle_s: float = 0.25

    @classmethod
    def load(cls, path: Path | None = None) -> PanTiltConfig:
        path = path or config_path()
        if not path.exists():
            return cls()
        data = json.loads(path.read_text())
        return cls(
            pan=ServoConfig(**data["pan"]),
            tilt=ServoConfig(**data["tilt"]),
            max_speed_rad_s=float(data.get("max_speed_rad_s", 1.5)),
            settle_s=float(data.get("settle_s", 0.25)),
        )

    def save(self, path: Path | None = None) -> Path:
        path = path or config_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2) + "\n")
        return path


class PwmOut(Protocol):
    def pulse(self, channel: int, us: float) -> None: ...
    def off(self, channel: int) -> None: ...


class Pca9685:
    """The PCA9685 at 50 Hz over I2C (an smbus2.SMBus or anything with the same two methods)."""

    def __init__(self, bus: object, address: int = 0x40, oscillator_hz: float = 25e6) -> None:
        self.bus, self.address = bus, address
        prescale = round(oscillator_hz / (COUNTS * 50)) - 1
        self._write(0x00, 0x10)  # sleep, so the prescaler can be set
        self._write(0xFE, prescale)
        self._write(0x00, 0x20)  # wake, register auto-increment
        time.sleep(0.005)

    def _write(self, register: int, value: int) -> None:
        self.bus.write_byte_data(self.address, register, value)  # type: ignore[attr-defined]

    def pulse(self, channel: int, us: float) -> None:
        counts = max(0, min(COUNTS - 1, round(us / PERIOD_US * COUNTS)))
        self.bus.write_i2c_block_data(  # type: ignore[attr-defined]
            self.address, 0x06 + 4 * channel, [0, 0, counts & 0xFF, counts >> 8]
        )

    def off(self, channel: int) -> None:
        """No pulses: the servo goes limp and quiet (bit 4 of OFF_H is 'full off')."""
        self.bus.write_i2c_block_data(self.address, 0x06 + 4 * channel, [0, 0, 0, 0x10])  # type: ignore[attr-defined]


@dataclass
class _Joint:
    config: ServoConfig
    target: float = 0.0
    estimate: float = 0.0
    reached_at: float = 0.0


class PanTilt:
    """Targets in, ramped pulses out. Call `step` at a steady rate (the base node uses 50 Hz)."""

    def __init__(self, out: PwmOut, config: PanTiltConfig | None = None, start: tuple[float, float] = (0.0, 0.0)):
        self.out = out
        self.config = config or PanTiltConfig()
        # The servos' real position at power-on is unknown; start the estimate where the caller says (centre after a
        # clean shutdown) and let the first ramp go from there.
        self.joints = {
            "pan": _Joint(self.config.pan, start[0], start[0]),
            "tilt": _Joint(self.config.tilt, start[1], start[1]),
        }
        self.now = 0.0
        self.enabled = False

    def aim(self, pan: float | None = None, tilt: float | None = None) -> None:
        for name, value in (("pan", pan), ("tilt", tilt)):
            if value is not None and math.isfinite(value):
                joint = self.joints[name]
                new = joint.config.clamp(value)
                if abs(new - joint.target) > 1e-6:
                    joint.target, joint.reached_at = new, math.inf
        self.enabled = True

    def step(self, dt: float) -> None:
        self.now += dt
        limit = self.config.max_speed_rad_s * dt
        for joint in self.joints.values():
            error = joint.target - joint.estimate
            joint.estimate += max(-limit, min(limit, error))
            if abs(joint.target - joint.estimate) < 1e-6:
                joint.estimate = joint.target
                joint.reached_at = min(joint.reached_at, self.now)
            if self.enabled:
                self.out.pulse(joint.config.channel, joint.config.pulse_us(joint.estimate))

    @property
    def angles(self) -> tuple[float, float]:
        return self.joints["pan"].estimate, self.joints["tilt"].estimate

    @property
    def settled(self) -> bool:
        return all(self.now - j.reached_at >= self.config.settle_s for j in self.joints.values())

    def relax(self) -> None:
        """Stop the pulses (shutdown): the MG995s stop buzzing and drawing holding current."""
        for joint in self.joints.values():
            self.out.off(joint.config.channel)
        self.enabled = False
