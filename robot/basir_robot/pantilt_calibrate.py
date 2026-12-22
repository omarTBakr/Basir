"""Find the pan/tilt servos' centres, directions and limits, then save them (docs/61).

Run it on the Pi from a terminal (an SSH session is fine), with basir-ros stopped because both talk to the PCA9685:

    sudo systemctl stop basir-ros
    ~/basir-venv/bin/python -m basir_robot.pantilt_calibrate

Keys:
    a / d    pan left / right          w / s    tilt up / down
    A D W S  the same, ten times bigger
    c        this is straight ahead and level: save as the centre of both servos
    [ / ]    this is the lowest / highest safe tilt     { / }    this is the furthest safe right / left pan
    f        flip the pan direction    g        flip the tilt direction
    q        save and quit             x        quit without saving

While moving it works on raw pulses, so a wrong direction or centre cannot fool it.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import sys

from basir_robot.pantilt import PanTiltConfig, Pca9685, ServoConfig

STEP_US = 10.0


@dataclass
class Calibration:
    config: PanTiltConfig
    pan_us: float
    tilt_us: float
    message: str = ""

    @classmethod
    def start(cls, config: PanTiltConfig) -> Calibration:
        return cls(config, config.pan.centre_us, config.tilt.centre_us)

    def angle(self, servo: ServoConfig, us: float) -> float:
        return (us - servo.centre_us) / (servo.us_per_rad * servo.direction)

    def key(self, k: str) -> bool:
        """Apply one key; False means quit."""
        pan, tilt = self.config.pan, self.config.tilt
        moves = {"a": ("pan", 1), "d": ("pan", -1), "w": ("tilt", -1), "s": ("tilt", 1)}
        if k.lower() in moves:
            which, sign = moves[k.lower()]
            step = STEP_US * (10 if k.isupper() else 1)
            # 'left' is a positive pan (ROS: counter-clockwise from above) and 'up' a negative tilt (the URDF tilt
            # axis is +y, so a positive tilt looks down); the pulse direction follows the servo's `direction`.
            servo = pan if which == "pan" else tilt
            delta = sign * servo.direction * step
            if which == "pan":
                self.pan_us = max(servo.min_us, min(servo.max_us, self.pan_us + delta))
            else:
                self.tilt_us = max(servo.min_us, min(servo.max_us, self.tilt_us + delta))
        elif k == "c":
            pan.centre_us, tilt.centre_us = self.pan_us, self.tilt_us
            self.message = f"centre saved: pan {pan.centre_us:.0f} us, tilt {tilt.centre_us:.0f} us"
        elif k == "[":
            tilt.max_rad = round(self.angle(tilt, self.tilt_us), 3)
            self.message = f"lowest tilt: {tilt.max_rad:+.2f} rad"
        elif k == "]":
            tilt.min_rad = round(self.angle(tilt, self.tilt_us), 3)
            self.message = f"highest tilt: {tilt.min_rad:+.2f} rad"
        elif k == "{":
            pan.min_rad = round(self.angle(pan, self.pan_us), 3)
            self.message = f"furthest right pan: {pan.min_rad:+.2f} rad"
        elif k == "}":
            pan.max_rad = round(self.angle(pan, self.pan_us), 3)
            self.message = f"furthest left pan: {pan.max_rad:+.2f} rad"
        elif k in "fg":
            servo = pan if k == "f" else tilt
            servo.direction = -servo.direction
            self.message = f"{'pan' if k == 'f' else 'tilt'} direction is now {servo.direction:+d}"
        elif k in "qx":
            return False
        return True

    def problems(self) -> list[str]:
        pan, tilt = self.config.pan, self.config.tilt
        out = []
        if not pan.min_rad < 0 < pan.max_rad:
            out.append("the pan limits must be on both sides of the centre (set them with { and })")
        if not tilt.min_rad < 0 < tilt.max_rad:
            out.append("the tilt limits must be on both sides of level (set them with ] and [)")
        if tilt.max_rad < 0.3:
            out.append("the camera can't look down 0.3 rad: the scan tilts it to about 0.45 rad to see low obstacles")
        return out


def _read_key() -> str:
    import termios
    import tty

    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setraw(fd)
        return sys.stdin.read(1)
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


def main() -> None:
    from smbus2 import SMBus

    config = PanTiltConfig.load()
    pwm = Pca9685(SMBus(1))
    cal = Calibration.start(config)
    print(__doc__)
    while True:
        pwm.pulse(config.pan.channel, cal.pan_us)
        pwm.pulse(config.tilt.channel, cal.tilt_us)
        pan_deg = math.degrees(cal.angle(config.pan, cal.pan_us))
        tilt_deg = math.degrees(cal.angle(config.tilt, cal.tilt_us))
        print(
            f"\rpan {cal.pan_us:6.0f} us ({pan_deg:+5.0f} deg)  tilt {cal.tilt_us:6.0f} us ({tilt_deg:+5.0f} deg)  "
            f"{cal.message:<50}",
            end="",
            flush=True,
        )
        k = _read_key()
        if not cal.key(k):
            break
    print()
    pwm.off(config.pan.channel)
    pwm.off(config.tilt.channel)
    if k == "x":
        print("not saved")
        return
    for problem in cal.problems():
        print("check:", problem)
    print("saved to", config.save())


if __name__ == "__main__":
    main()
