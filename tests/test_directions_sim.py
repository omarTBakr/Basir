"""Directions checked against known answers (docs/38): the picture's bearing, the walked-path planner in a simulated
flat, a simulated walker following the arrows through tracking noise, and what guidance shows when it is unsure.

World: OpenCV-style, up = -y, the floor is the x-z plane. A camera with yaw 0 looks along +z; yaw +90 looks along +x.
"""

from __future__ import annotations

from dataclasses import replace
import itertools
import math
from typing import Any

import cv2
import numpy as np
import pytest

from basir.guidance.reacquire import LiveFrame, Reacquirer, Target, Tracker
from basir.guidance.session import GuidanceSession, choose_arrow
from basir.spatial.directions import directions
from basir.spatial.navigation import build_grid, next_step
from basir.spatial.validate import action_for, pixel_bearing, validate, wrap
from basir.spatial.walked import Trail, path_length, plan_walked

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


W, H = 640, 480
K = np.array([[500.0, 0, 320], [0, 500.0, 240], [0, 0, 1]])
UP = (0.0, -1.0, 0.0)
EYE = -1.3  # the phone's height: y is down, the floor is y = 0


def pose(yaw_deg: float, x: float = 0.0, z: float = 0.0, pitch_deg: float = 0.0) -> np.ndarray:
    """Camera at (x, EYE, z) turned `yaw_deg` to the right, tilted `pitch_deg` down."""
    a, p = math.radians(yaw_deg), math.radians(pitch_deg)
    yaw = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
    pitch = np.array([[1, 0, 0], [0, math.cos(p), -math.sin(p)], [0, math.sin(p), math.cos(p)]])
    T = np.eye(4)
    T[:3, :3] = yaw @ pitch
    T[:3, 3] = (x, EYE, z)
    return T


def box_at(u: float, v: float = 240.0, half: float = 20.0) -> list[float]:
    return [u - half, v - half, u + half, v + half]


# --- the picture's bearing ---------------------------------------------------------------------


def test_a_box_in_the_middle_is_straight_ahead_and_off_centre_boxes_are_to_their_side() -> None:
    assert pixel_bearing(box_at(320), K, pose(0), UP) == pytest.approx(0.0, abs=1e-6)
    right = pixel_bearing(box_at(320 + 500), K, pose(0), UP)  # u - cx = fx: 45 degrees to the right
    assert right == pytest.approx(45.0, abs=1e-6)
    assert pixel_bearing(box_at(320 - 500), K, pose(0), UP) == pytest.approx(-45.0, abs=1e-6)


def test_the_bearing_seen_does_not_depend_on_where_the_camera_faces_or_tilts() -> None:
    for yaw in (-150, -40, 0, 70, 179):
        assert pixel_bearing(box_at(320 + 500), K, pose(yaw, 2.0, -1.0), UP) == pytest.approx(45.0, abs=1e-6)
    tilted = pixel_bearing(box_at(320 + 200, 300), K, pose(30, pitch_deg=35), UP)
    assert 0 < tilted < 45  # tilted down, a box right of centre is still to the right


def test_validate_says_whether_the_pose_arrow_is_the_picture_arrow() -> None:
    # The object is 2 m along +x; the camera faces +x and sees it dead centre: both say forward.
    good = validate([2.0, EYE, 0.0], box_at(320), K, pose(90), UP)
    assert good.arrow_ok and not good.wrong_side and abs(good.error_deg) < 1e-6
    # The pose believes the camera faces -x (a wrong anchor) while it sees the object 60 degrees to the right.
    bad = validate([2.0, EYE, 0.0], box_at(320 + 500 * math.tan(math.radians(60))), K, pose(-90), UP)
    assert bad.seen_action == "right" and bad.pose_action == "back" and not bad.arrow_ok
    swapped = validate([0.0, EYE, -2.0], box_at(320 - 500), K, pose(0), UP)  # pose: behind; picture: left
    assert not swapped.arrow_ok
    mirror = validate([-2.0, EYE, 2.0], box_at(320 + 500), K, pose(0), UP)  # pose: 45 left; picture: 45 right
    assert mirror.wrong_side and mirror.error_deg == pytest.approx(-90.0, abs=1e-6)


def test_actions_follow_the_arrow_edges_and_wrap_keeps_angles_in_range() -> None:
    actions = [action_for(b) for b in (0, 29, -31, 100, 136, -170)]
    assert actions == ["forward", "forward", "left", "right", "back", "back"]
    assert all(action_for(b) == choose_arrow(b) for b in range(-180, 181, 5))  # one rule for the phone and the check
    assert wrap(190) == -170 and wrap(-190) == 170


# --- the walked path ---------------------------------------------------------------------------


def walk(
    points: list[tuple[float, float]], trail: Trail | None = None, session: str = "s0", step: float = 0.1
) -> Trail:
    """Walk straight between floor points (x, z) at eye height, a pose every `step` metres."""
    trail = trail or Trail()
    for (x0, z0), (x1, z1) in itertools.pairwise(points):
        n = max(1, round(math.hypot(x1 - x0, z1 - z0) / step))
        for i in range(n + 1):
            trail.add("w", session, (x0 + (x1 - x0) * i / n, EYE, z0 + (z1 - z0) * i / n))
    return trail


def flat_with_wall() -> np.ndarray:
    """Floor points of a 6 x 6 m room plus a wall from x = -3 to x = 1 at z = 2 (a doorway past x = 1)."""
    xs, zs = np.meshgrid(np.arange(-3, 3, 0.05), np.arange(-1, 5, 0.05))
    floor = np.stack([xs.ravel(), np.zeros(xs.size), zs.ravel()], axis=1)
    wx, wy = np.meshgrid(np.arange(-3, 1.0, 0.05), np.arange(-1.6, -0.2, 0.1))
    wall = np.stack([wx.ravel(), wy.ravel(), np.full(wx.size, 2.0)], axis=1)
    return np.concatenate([floor, wall])


def test_the_walked_path_goes_round_the_wall_the_way_the_user_walked() -> None:
    # The user walked from (0, 0) east to the doorway (2, 0), north through it to (2, 4), then west to (0, 4).
    trail = walk([(0, 0), (2, 0), (2, 4), (0, 4)])
    target = np.array([0.0, -0.8, 4.3])  # a mug on a table by the end of the walk
    grid = build_grid(flat_with_wall(), UP)
    path = plan_walked(trail, (0.0, EYE, 0.0), target, UP, seen_from=(0.0, EYE, 4.0), grid=grid)
    assert path is not None
    xs = [p[0] for p in path]
    assert max(xs) > 1.0  # through the doorway, not through the wall at x < 1
    length = path_length(path, UP)
    # the shortest way round the wall's end at x = 1 (plus the 0.3 m clearance) is about 4.9 m; the walk was 8 m
    assert 4.5 < length < 6.5


def test_without_a_floor_map_it_keeps_to_the_walk_and_off_the_trail_there_is_no_walked_path() -> None:
    trail = walk([(0, 0), (2, 0), (2, 4), (0, 4)])
    path = plan_walked(trail, (0.0, EYE, 0.0), (0.0, -0.8, 4.3), UP, seen_from=(0.0, EYE, 4.0))
    assert path is not None and 7.3 < path_length(path, UP) < 8.4  # the walk, the last 1.5 m straight to it
    assert plan_walked(trail, (-2.5, EYE, -0.5), (0.0, -0.8, 4.3), UP) is None  # 2.5 m from any walked floor


def test_a_tracking_jump_breaks_the_trail_and_a_correction_moves_its_segment() -> None:
    trail = walk([(0, 0), (1, 0)])
    trail.add("w", "s0", (3.0, EYE, 0.0))  # 2 m in one frame: a jump, not a step
    assert trail.runs[-1] != trail.runs[-2]
    walk([(3, 0), (3, 1)], trail, session="s1")
    T = np.eye(4)
    T[:3, 3] = (0.0, 0.0, -1.0)
    before = [p.copy() for p, s in zip(trail.points, trail.sessions, strict=True) if s == "s1"]
    trail.correct("s1", T)
    after = [p for p, s in zip(trail.points, trail.sessions, strict=True) if s == "s1"]
    assert all(np.allclose(a, b + np.array([0, 0, -1])) for a, b in zip(after, before, strict=True))
    trail.add("other-world", "x", (0.0, EYE, 0.0))
    assert len(trail) == 1  # a new world starts a new trail


def test_the_arrow_aims_ahead_along_the_path_not_at_the_corner() -> None:
    path = [np.array([0.0, EYE, 0.0]), np.array([0.0, EYE, 3.0]), np.array([3.0, EYE, 3.0])]
    # Standing beside the first leg, 0.5 m off it, facing along it: the look-ahead pulls gently back onto it.
    near = next_step(path, pose(0, x=-0.5, z=1.0), UP, lookahead_m=1.0)
    corner = next_step(path, pose(0, x=-0.5, z=1.0), UP)
    assert near is not None and corner is not None
    assert 0 < near.heading_error_deg < 35 and near.turn == "straight"
    assert near.heading_error_deg > corner.heading_error_deg  # aiming 1 m ahead turns back sooner than the corner


# --- a simulated walker following the arrows -------------------------------------------------------


class Blind:
    """Detection never fires: guidance by geometry only."""

    async def detect(self, jpegs: list[bytes], phrase: str) -> list[list[dict[str, Any]]]:
        return [[] for _ in jpegs]

    async def segment(self, jpeg: bytes, box: list[float]) -> bytes:
        return b""


def live(T: np.ndarray, seq: int, session: str = "s0") -> LiveFrame:
    return LiveFrame("phone", seq, float(seq), b"jpeg", T, K, W, H, None, UP, "w", session)


def guided(trail: Trail | None, target: Target, perception: Any = None, trust: Any = None) -> GuidanceSession:
    perception = perception or Blind()

    def route(T: np.ndarray, t: Target, up: tuple[float, float, float]) -> list[np.ndarray] | None:
        return None if trail is None else plan_walked(trail, T[:3, 3], t.xyz, up, t.seen_from)

    return GuidanceSession(
        "mug", [target], Reacquirer(perception), Tracker(perception), now=0.0, timeout_s=1e9, route=route, trust=trust
    )


async def follow(s: GuidanceSession, x: float, z: float, yaw: float, steps: int, noise_deg: float, seed: int) -> dict:
    """A walker who obeys the lit arrow, 5 steps a second: forward = 0.2 m, left/right = turn 15 degrees, back =
    turn 30 (turning round takes a while).
    The pose guidance sees has yaw noise; the walker moves in the true world. Returns where they ended and how
    many arrows pointed the wrong way against the true geometry."""
    rng = np.random.default_rng(seed)
    wrong = flips = 0
    last = None
    for i in range(steps):
        seen = pose(yaw + rng.normal(0, noise_deg), x + rng.normal(0, 0.03), z + rng.normal(0, 0.03))
        await s.step(live(seen, i), 0.2 * i)
        arrow = s.arrow
        flips += int(last is not None and arrow != last)
        last = arrow
        truth = s.path and next_step(s.path, pose(yaw, x, z), UP, lookahead_m=1.0)
        opposite = ({"left", "right"}, {"forward", "back"})
        if truth and arrow and {arrow, choose_arrow(truth.heading_error_deg)} in opposite:
            wrong += 1
        if arrow == "forward":
            x, z = x + 0.2 * math.sin(math.radians(yaw)), z + 0.2 * math.cos(math.radians(yaw))
        elif arrow in ("left", "right"):
            yaw += 15 if arrow == "right" else -15
        elif arrow == "back":
            yaw += 30
        if math.hypot(x - float(s.target.xyz[0]), z - float(s.target.xyz[2])) < 0.6:
            return {"arrived": True, "steps": i, "wrong": wrong, "flips": flips}
    return {"arrived": False, "steps": steps, "wrong": wrong, "flips": flips}


@pytest.mark.parametrize("seed", range(5))
async def test_a_walker_following_the_arrows_round_the_wall_arrives_despite_tracking_noise(seed: int) -> None:
    trail = walk([(0, 0), (2, 0), (2, 4), (0, 4)])
    target = Target("mug", np.array([0.0, -0.8, 4.3]), "w", seen_from=np.array([0.0, EYE, 4.0]))
    s = guided(trail, target)
    result = await follow(s, 0.0, 0.0, yaw=180.0, steps=200, noise_deg=8.0, seed=seed)  # starts facing away
    assert result["arrived"], result
    assert result["wrong"] == 0, result  # never sent the wrong side, through 8 degrees of yaw noise
    assert result["flips"] <= 25, result


# --- unsure directions -------------------------------------------------------------------------------


class SeesAt:
    """The detector sees the object at a fixed box from the n-th call on."""

    def __init__(self, box: list[float], after: int = 0) -> None:
        self.box, self.after, self.calls = box, after, 0

    async def detect(self, jpegs: list[bytes], phrase: str) -> list[list[dict[str, Any]]]:
        self.calls += 1
        return [[{"box": self.box, "score": 0.7, "label": phrase}] if self.calls > self.after else [] for _ in jpegs]

    async def segment(self, jpeg: bytes, box: list[float]) -> bytes:
        mask = np.zeros((H, W), np.uint8)
        x0, y0, x1, y1 = (round(v) for v in box)
        mask[y0:y1, x0:x1] = 255
        return cv2.imencode(".png", mask)[1].tobytes()


async def test_rough_and_gyro_poses_keep_the_exact_arrow_and_only_widen_its_uncertainty() -> None:
    target = Target("mug", np.array([2.0, EYE, 0.0]), "w", session="s0")
    level = {"now": "sure"}
    s = guided(None, target, trust=lambda t, f: level["now"])
    sure = next(e for e in await s.step(live(pose(0), 0, "s3"), 0.0) if e["type"] == "guide")
    assert sure["arrow"] == "right" and abs(sure["heading"]["relative_deg"] - 90) < 1  # 2 m along +x, facing +z
    level["now"] = "rough"
    rough = next(e for e in await s.step(live(pose(0), 1, "s3"), 0.5) if e["type"] == "guide")
    assert rough["arrow"] == "right" and rough["heading"]["uncertainty_deg"] > sure["heading"]["uncertainty_deg"]
    level["now"] = "sure"
    f = replace(live(pose(0), 2, "s3"), pose_source="gyro")  # a tracking drop bridged by the gyroscope
    gyro = next(e for e in await s.step(f, 1.0) if e["type"] == "guide")
    assert gyro["heading"]["source"] == "gyro" and gyro["arrow"] == "right"


def test_no_guidance_line_says_lost() -> None:
    from basir.guidance.session import LINES, WHERE

    for table in (LINES, WHERE):
        for texts in table.values():
            assert "lost" not in texts["en"].lower() and "فقد" not in texts["ar"], texts


async def test_rough_guidance_re_anchors_on_the_picture_and_the_arrows_then_point_the_right_way() -> None:
    # Memory says the mug is 2 m to the right (+x), but the anchor was guessed: it really is straight ahead, 2 m.
    target = Target("mug", np.array([2.0, EYE, 0.0]), "w", session="s0")
    perception = SeesAt(box_at(320))

    def trust(t: Target, f: LiveFrame) -> str:
        return "sure" if t.session == f.session else "rough"  # s0 -> s3 crosses a guessed anchor

    s = guided(None, target, perception, trust)
    depth = np.full((H, W), 2.0, np.float32)
    events: list[dict[str, Any]] = []
    for i in range(4):
        f = LiveFrame("phone", i, float(i), b"jpeg", pose(0), K, W, H, depth, UP, "w", "s3")
        events += await s.step(f, 0.6 * i)
    seen = [e for e in events if e["type"] == "guide_seen"]
    assert seen, events
    assert seen[0]["check"]["wrong_side"] is False and seen[0]["check"]["pose_action"] == "right"
    assert seen[0]["check"]["seen_action"] == "forward"
    assert s.target.session == "s3" and np.allclose(s.target.xyz, [0.0, EYE, 2.0], atol=0.05)
    assert s.target.seen_from is not None and np.allclose(s.target.seen_from, [0.0, EYE, 0.0])  # the path's goal
    after = events[events.index(seen[0]) + 1 :]
    assert [e["arrow"] for e in after if e["type"] == "guide"][:1] == ["forward"]  # sure again, the right way
    assert s.stats.reanchored == 1 and s.stats.validations


# --- the exact heading through tracking drops (docs/39) ---------------------------------------------


@pytest.mark.parametrize("seed", range(5))
async def test_a_walker_steering_by_the_exact_heading_through_gyro_drops_stays_within_5_and_15_degrees(
    seed: int,
) -> None:
    """A walker (or robot) turns to the exact heading and walks, 5 steps a second. The camera pose has 2° yaw and
    3 cm noise; every 6 s tracking drops for 1.5 s, and the gyroscope (0.3°/s drift) carries the yaw on while the
    position stays where tracking left it. The arrow must be shown on every frame, and its angle against the true
    one must meet the accuracy gate: median <= 5°, 95th percentile <= 15°."""
    rng = np.random.default_rng(seed)
    goal = np.array([float(rng.uniform(-3, 3)), EYE, float(rng.uniform(3, 5))])
    s = guided(None, Target("mug", goal, "w"))
    x = z = 0.0
    yaw = float(rng.uniform(-180, 180))
    errors: list[float] = []
    covered = 0
    held: tuple[float, float] | None = None  # (x, z) where tracking dropped
    drop_yaw0 = 0.0
    for i in range(150):
        t = 0.2 * i
        dropped = (t % 6.0) >= 4.5
        if dropped:
            if held is None:
                held, drop_yaw0 = (x, z), yaw
            gyro_yaw = drop_yaw0 + (yaw - drop_yaw0) + 0.3 * (t % 6.0 - 4.5)
            seen = pose(gyro_yaw, held[0], held[1])
            frame = replace(live(seen, i), pose_source="gyro")
        else:
            held = None
            frame = live(pose(yaw + rng.normal(0, 2.0), x + rng.normal(0, 0.03), z + rng.normal(0, 0.03)), i)
        await s.step(frame, t)
        h = s.heading
        assert h is not None, "the arrow must never be hidden"
        true = directions(goal, pose(yaw, x, z), UP)
        if true.distance_m < 0.6:
            break
        error = abs(wrap(h.relative_deg - true.bearing_deg))
        errors.append(error)
        covered += int(error <= h.uncertainty_deg)
        yaw += float(np.clip(h.relative_deg, -30, 30))  # turn towards it, at most 30° per step
        a = math.radians(yaw)
        if abs(h.relative_deg) < 30:
            x, z = x + 0.2 * math.sin(a), z + 0.2 * math.cos(a)
    errors.sort()
    assert directions(goal, pose(yaw, x, z), UP).distance_m < 0.6, "the walker must arrive"
    assert errors[len(errors) // 2] <= 5.0, errors
    assert errors[int(0.95 * (len(errors) - 1))] <= 15.0, errors
    assert covered >= 0.8 * len(errors)  # the uncertainty says honestly how far off it may be
