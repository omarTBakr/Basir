"""The exact heading (basir.spatial.heading, docs/39): angles, aim point and uncertainty."""

from __future__ import annotations

import math

import numpy as np
import pytest

from basir.spatial.heading import DEFAULT_ERROR_DEG, GYRO_DRIFT_DEG_S, Uncertainty, floor_yaw, heading

UP = (0.0, 1.0, 0.0)


def facing(yaw_deg: float, at: tuple[float, float, float] = (0.0, 1.4, 0.0)) -> np.ndarray:
    """Camera at `at` facing +z turned by `yaw_deg` to the right (OpenCV: x right, y down, z forward). With y up and
    facing +z, the right-hand side is -x."""
    a = math.radians(yaw_deg)
    forward = np.array([-math.sin(a), 0.0, math.cos(a)])
    down = np.array([0.0, -1.0, 0.0])
    right = np.cross(down, forward)
    T = np.eye(4)
    T[:3, :3] = np.column_stack([right, down, forward])
    T[:3, 3] = at
    return T


def test_relative_angle_is_exact_and_signed_right_positive() -> None:
    target = np.array([-1.0, 1.4, 1.0])  # 45 degrees to the right of +z
    for yaw, want in ((0.0, 45.0), (45.0, 0.0), (90.0, -45.0), (-135.0, 180.0)):
        h = heading(target, facing(yaw), UP, t=0.0, world="w", source="camera", uncertainty=Uncertainty())
        assert abs(((h.relative_deg - want + 180) % 360) - 180) < 1e-6, (yaw, h.relative_deg)


def test_world_yaw_does_not_depend_on_where_the_phone_faces() -> None:
    target = np.array([-1.0, 1.4, 1.0])
    yaws = {
        round(
            heading(target, facing(y), UP, t=0, world="w", source="camera", uncertainty=Uncertainty()).world_yaw_deg, 6
        )
        for y in (0, 30, -100)
    }
    assert len(yaws) == 1
    assert floor_yaw(np.array([-1.0, 0.0, 1.0]), UP) == pytest.approx(next(iter(yaws)))


def test_it_aims_along_the_path_then_at_the_object_when_close() -> None:
    path = [np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 3.0]), np.array([3.0, 0.0, 3.0])]
    far = heading(
        path[-1], facing(0, (0.0, 1.4, 0.0)), UP, t=0, world="w", source="camera", uncertainty=Uncertainty(), path=path
    )
    assert far.waypoint[0] == pytest.approx(0.0) and far.waypoint[2] == pytest.approx(1.0)  # 1 m along the first leg
    assert far.relative_deg == pytest.approx(0.0, abs=1e-6)
    near = heading(
        np.array([0.5, 0.0, 0.5]), facing(0), UP, t=0, world="w", source="camera", uncertainty=Uncertainty(), path=path
    )
    assert near.waypoint == [0.5, 0.0, 0.5]


def test_uncertainty_grows_while_bridged_and_comes_back_with_the_camera() -> None:
    u = Uncertainty()
    target = np.array([0.0, 1.4, 3.0])
    cam = heading(target, facing(0), UP, t=10.0, world="w", source="camera", uncertainty=u)
    assert cam.uncertainty_deg == pytest.approx(DEFAULT_ERROR_DEG)
    gyro = heading(target, facing(20), UP, t=12.0, world="w", source="gyro", uncertainty=u)
    assert gyro.source == "gyro" and gyro.pose_age_s == pytest.approx(2.0)
    assert gyro.uncertainty_deg > cam.uncertainty_deg + 2 * GYRO_DRIFT_DEG_S
    back = heading(target, facing(20), UP, t=12.5, world="w", source="camera", uncertainty=u)
    assert back.uncertainty_deg == pytest.approx(DEFAULT_ERROR_DEG)


def test_camera_checks_set_the_base_uncertainty() -> None:
    u = Uncertainty()
    for e in (2.0, -3.0, 2.5):
        u.checked(e)
    assert u.degrees(0.0, 2.0) == pytest.approx(2.5)
