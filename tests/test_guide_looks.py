"""Guidance by the object's looks: the zoomed picture, and live boxes compared with the stored one (docs/56).

Same synthetic scene as tests/test_guidance.py: a 640x480 camera at the origin looking down +z at a flat wall 2 m
away, the remembered object at (0, 0, 2) in the middle of the image.
"""

from __future__ import annotations

import asyncio
from dataclasses import replace
from typing import Any

import cv2
import numpy as np
import pytest

from basir.guidance.reacquire import Reacquirer, Target, box_crops, quarters
from basir.guidance.session import targets_from
from basir.memory.models import zoom_crop
from tests.test_guidance import CENTRE_BOX, OBJECT, FakePerception, det, frame

STORED = np.array([1.0, 0.0, 0.0])  # the stored picture's embedding (unit)


def picture(w: int = 640, h: int = 480) -> bytes:
    rng = np.random.default_rng(3)
    return cv2.imencode(".jpg", rng.integers(0, 255, (h, w, 3), dtype=np.uint8))[1].tobytes()


def size_of(jpeg: bytes) -> tuple[int, int]:
    image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    return int(image.shape[1]), int(image.shape[0])


class LooksPerception(FakePerception):
    """Like the guidance tests' fake, and each crop it embeds gets the next similarity to the stored picture."""

    def __init__(self, boxes: list[list[dict[str, Any]]], similar: list[float]) -> None:
        super().__init__(boxes)
        self.similar = list(similar)
        self.embedded = 0

    async def embed_images(self, jpegs: list[bytes]) -> np.ndarray:
        self.embedded += len(jpegs)
        out = []
        for _ in jpegs:
            c = self.similar.pop(0) if self.similar else 0.0
            out.append([c, float(np.sqrt(max(0.0, 1 - c * c))), 0.0])
        return np.asarray(out)


async def stored(target: Target) -> np.ndarray:
    return STORED


def mug(box: tuple[float, float, float, float] | None = (10.0, 10.0, 50.0, 50.0)) -> Target:
    return Target("mug", OBJECT, "w", "kf", box=box)


def test_the_zoomed_picture_is_the_box_with_room_around_it() -> None:
    jpeg = picture()
    assert size_of(zoom_crop(jpeg, [300, 220, 340, 260])) == (256, 256)  # a small object: at least 256 px
    assert size_of(zoom_crop(jpeg, [100, 100, 300, 200])) == (360, 256)  # 200 x 100 box, 40 % each side
    assert size_of(zoom_crop(jpeg, [0, 0, 640, 480])) == (640, 480)  # never more than the picture
    assert size_of(zoom_crop(jpeg, [600, 440, 640, 480])) == (256, 256)  # at the corner: shifted inside


def test_crops_and_quarters_stay_aligned_with_their_boxes() -> None:
    crops = box_crops(picture(), [[0, 0, 100, 100], [5, 5, 6, 6]])
    assert len(crops) == 2 and size_of(crops[0]) == (110, 110) and size_of(crops[1]) == (640, 480)
    assert quarters(640, 480)[3] == [320, 240, 640, 480]


def test_a_box_that_looks_like_the_stored_object_is_found_where_the_pose_put_it_elsewhere() -> None:
    """The colour-only pose is off: the mug shows 1 m right of where it should be, but it looks the same."""
    live = replace(frame(), jpeg=picture())
    off = [520.0, 200.0, 600.0, 280.0]  # its 3D point is about 1 m from the remembered one
    perception = LooksPerception([[det(off)]], [0.93])
    check = asyncio.run(Reacquirer(perception, looks=stored).check(live, mug()))
    assert check.kind == "found" and check.extra["by_looks"] and check.box == off
    assert check.extra["looks"] == pytest.approx(0.93) and check.extra["distance_m"] > 0.9


def test_a_box_unlike_the_stored_object_away_from_the_spot_is_not_found() -> None:
    live = replace(frame(), jpeg=picture())
    perception = LooksPerception([[det([520.0, 200.0, 600.0, 280.0])]], [0.6])
    check = asyncio.run(Reacquirer(perception, looks=stored).check(live, mug()))
    assert check.kind == "missing" and check.extra["looks"] == pytest.approx(0.6)


def test_the_3d_check_still_finds_it_and_nothing_changes_without_a_stored_picture() -> None:
    live = replace(frame(), jpeg=picture())
    check = asyncio.run(Reacquirer(LooksPerception([[det(CENTRE_BOX)]], [0.2]), looks=stored).check(live, mug()))
    assert check.kind == "found" and not check.extra.get("by_looks")  # at the spot: found, whatever it looks like
    perception = LooksPerception([[det([520.0, 200.0, 600.0, 280.0])]], [0.99])
    check = asyncio.run(Reacquirer(perception, looks=stored).check(live, mug(box=None)))
    assert check.kind == "missing" and perception.embedded == 0


def test_a_scan_finds_the_best_looking_box_and_without_boxes_points_to_the_best_quarter() -> None:
    live = replace(frame(), jpeg=picture())
    boxes = [det([20.0, 20.0, 100.0, 100.0], 0.9), det([520.0, 200.0, 600.0, 280.0], 0.5)]
    check = asyncio.run(Reacquirer(LooksPerception([boxes], [0.4, 0.9]), looks=stored).scan(live, mug(), 0.3))
    assert check.kind == "found" and check.box == [520.0, 200.0, 600.0, 280.0] and check.extra["by_looks"]
    check = asyncio.run(Reacquirer(LooksPerception([[]], [0.1, 0.2, 0.3, 0.88]), looks=stored).scan(live, mug(), 0.3))
    assert check.kind == "seen" and check.extra["tile"] == 3 and check.box == [320, 240, 640, 480]


def test_the_stored_picture_is_embedded_once_per_target() -> None:
    calls = []

    async def looks(target: Target) -> np.ndarray:
        calls.append(target.keyframe_id)
        return STORED

    live = replace(frame(), jpeg=picture())
    reacquirer = Reacquirer(LooksPerception([[det(CENTRE_BOX)], [det(CENTRE_BOX)]], [0.5, 0.5]), looks=looks)
    asyncio.run(reacquirer.check(live, mug()))
    asyncio.run(reacquirer.check(live, mug()))
    assert calls == ["kf"]


def test_guidance_targets_carry_the_sighting_s_box() -> None:
    from basir.ask.tools import Sighting

    s = Sighting(1.0, "phone", "kf", 0.9, box=[1.0, 2.0, 3.0, 4.0], position=[0.0, 0.0, 2.0], world="w")
    assert targets_from([s], "mug", "w")[0].box == (1.0, 2.0, 3.0, 4.0)
