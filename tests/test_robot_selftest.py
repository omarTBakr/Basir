"""The self-test's decisions (robot/basir_robot/selftest.py), without hardware."""

from __future__ import annotations

import math
from pathlib import Path

from basir_robot.selftest import Result, imu_upright, lidar_yaw, save, wiring, yaw_rate_sign


def test_imu_upright() -> None:
    assert imu_upright((0.1, -0.2, 9.8))[0]
    ok, why = imu_upright((0.0, 0.0, -9.8))
    assert not ok and "flat" in why
    assert not imu_upright((0.0, 0.0, 2.0))[0]  # a dead or mis-scaled sensor


def test_yaw_rate_sign() -> None:
    assert yaw_rate_sign(1.2)[0]
    assert "upside down" in yaw_rate_sign(-1.2)[1]
    assert not yaw_rate_sign(0.1)[0]


def test_lidar_yaw_finds_the_hand() -> None:
    n, inc = 360, math.radians(1)
    before = [3.0] * n
    after = list(before)
    for i in (178, 179, 180, 181):  # the LiDAR's 180 degrees is the robot's front: mounted backwards
        after[i] = 0.2
    yaw = lidar_yaw(before, after, 0.0, inc)
    assert yaw is not None and abs(abs(yaw) - math.pi) < 0.05
    after[90] = 0.18  # a nearer reading wins
    assert lidar_yaw(before, after, 0.0, inc) is not None
    assert lidar_yaw(before, before, 0.0, inc) is None


def test_wiring_from_what_was_seen() -> None:
    assert wiring(("right", "forward"), ("left", "forward")) == (
        {"swap_sides": False, "invert_right": False, "invert_left": False},
        "wired right",
    )
    params, _ = wiring(("left", "backward"), ("right", "forward"))
    assert params == {"swap_sides": True, "invert_right": True, "invert_left": False}
    assert wiring(("none", "forward"), ("left", "forward"))[0] is None
    assert wiring(("left", "forward"), ("left", "forward"))[0] is None


def test_wiring_fix_really_drives_forward() -> None:
    """Simulate miswired hardware, learn the fix, check that commands then come out right."""
    from basir_robot.base import wire_sides

    def hardware(ch_left: float, ch_right: float) -> dict[str, float]:
        # channel L drives the physical right side backwards; channel R drives the left side forwards
        return {"right": -ch_left, "left": ch_right}

    def seen(cmd_left: float, cmd_right: float) -> tuple[str, str]:
        out = hardware(*wire_sides(cmd_left, cmd_right, False, False, False))
        side = max(out, key=lambda k: abs(out[k]))
        return side, "forward" if out[side] > 0 else "backward"

    params, _ = wiring(seen(0, 1), seen(1, 0))
    assert params is not None
    fixed = hardware(*wire_sides(0.3, 0.7, params["invert_left"], params["invert_right"], params["swap_sides"]))
    assert fixed == {"left": 0.3, "right": 0.7}


def test_save_writes_ros_params_and_env(tmp_path: Path) -> None:
    results = [
        Result("wheels", True, "", learnt={"swap_sides": True, "invert_left": False, "invert_right": True}),
        Result("lidar", True, "", learnt={"LIDAR_YAW": "3.142"}),
        Result("imu", False, "bad", "fix it"),
    ]
    (tmp_path / "robot.env").write_text("LAPTOP=192.168.1.11\n")
    save(results, tmp_path)
    assert (tmp_path / "base.yaml").read_text() == (
        "basir_base:\n  ros__parameters:\n    invert_left: false\n    invert_right: true\n    swap_sides: true\n"
    )
    assert (tmp_path / "robot.env").read_text() == "LAPTOP=192.168.1.11\nLIDAR_YAW=3.142\n"
    assert '"imu"' in (tmp_path / "selftest.json").read_text()


def test_spki_pin_matches_openssl_of_a_real_certificate(tmp_path: Path) -> None:
    import base64
    import hashlib
    import subprocess

    from basir_robot.kiosk_pin import spki_pin

    key, cert = tmp_path / "k.pem", tmp_path / "c.der"
    subprocess.run(
        [
            "openssl",
            "req",
            "-x509",
            "-newkey",
            "ec",
            "-pkeyopt",
            "ec_paramgen_curve:prime256v1",
            "-nodes",
            "-keyout",
            str(key),
            "-outform",
            "DER",
            "-out",
            str(cert),
            "-days",
            "1",
            "-subj",
            "/CN=test",
        ],
        check=True,
        capture_output=True,
    )
    spki = subprocess.run(
        ["openssl", "pkey", "-in", str(key), "-pubout", "-outform", "DER"], check=True, capture_output=True
    ).stdout
    assert spki_pin(cert.read_bytes()) == base64.b64encode(hashlib.sha256(spki).digest()).decode()
