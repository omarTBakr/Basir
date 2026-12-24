"""Unsure looks go to Claude, and a look-match without depth is placed along the camera ray (docs/58).

Same synthetic scene as tests/test_guidance.py: a 640x480 camera at the origin looking down +z, the remembered mug at
(0, 0, 2) in the middle of the image.
"""

from __future__ import annotations

import asyncio
from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from basir.guidance.looks import SameObject, parse_same, same_object_from
from basir.guidance.reacquire import Reacquirer, ray_point
from tests.test_guidance import det, frame
from tests.test_guide_looks import LooksPerception, mug, picture, stored
from utilities.config import Settings

OFF = [520.0, 200.0, 600.0, 280.0]  # a box right of the image centre: about 1 m from the remembered spot at 2 m


class Claude:
    """A same-object check that answers from a list and counts the questions."""

    def __init__(self, *answers: bool | None) -> None:
        self.answers = list(answers)
        self.asked: list[str] = []

    async def same(self, stored: bytes, live: bytes, phrase: str) -> bool | None:
        assert stored == b"stored" and live[:2] == b"\xff\xd8"  # the stored picture, the live box as a JPEG
        self.asked.append(phrase)
        return self.answers.pop(0) if self.answers else None


async def stored_picture(target: Any) -> bytes:
    return b"stored"


class Clock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


def reacquirer(similar: list[float], claude: Claude | None, clock: Clock | None = None, boxes: int = 1) -> Reacquirer:
    perception = LooksPerception([[det(OFF)]] * boxes, similar)
    return Reacquirer(
        perception, looks=stored, picture=stored_picture, same=claude, clock=clock or Clock(), looks_unsure=0.72
    )


def test_an_unsure_box_that_claude_says_is_the_same_object_is_found() -> None:
    claude = Claude(True)
    check = asyncio.run(reacquirer([0.8], claude).check(replace(frame(), jpeg=picture()), mug()))
    assert claude.asked == ["mug"]
    assert check.kind == "found" and check.box == OFF and check.extra["by_looks"] and check.extra["asked"]


def test_a_no_or_no_answer_keeps_it_unfound() -> None:
    for answer in (False, None):
        check = asyncio.run(reacquirer([0.8], Claude(answer)).check(replace(frame(), jpeg=picture()), mug()))
        assert check.kind == "missing" and not check.extra.get("by_looks")


def test_claude_is_asked_only_in_the_unsure_band_and_not_too_often() -> None:
    live = replace(frame(), jpeg=picture())
    low = Claude(True)
    asyncio.run(reacquirer([0.6], low).check(live, mug()))
    assert low.asked == []  # clearly another object: no question
    sure = Claude(True)
    check = asyncio.run(reacquirer([0.9], sure).check(live, mug()))
    assert sure.asked == [] and check.kind == "found"  # clearly the object: no question either
    clock, claude = Clock(), Claude(False, True, True)
    r = reacquirer([0.8, 0.8, 0.8], claude, clock, boxes=3)
    asyncio.run(r.check(live, mug()))
    clock.now += 1.0
    asyncio.run(r.check(live, mug()))  # a second later: not asked again
    clock.now += 1.5
    found = asyncio.run(r.check(live, mug()))
    assert len(claude.asked) == 2 and found.kind == "found" and r.asked == [False, True]


def test_without_claude_the_band_is_not_a_match() -> None:
    check = asyncio.run(reacquirer([0.8], None).check(replace(frame(), jpeg=picture()), mug()))
    assert check.kind == "missing"


def test_a_look_match_on_a_frame_without_depth_is_placed_along_the_ray() -> None:
    live = replace(frame(depth=None), jpeg=picture())
    check = asyncio.run(reacquirer([0.93], None).check(live, mug()))
    assert check.kind == "found" and check.extra["ray"] and check.position is not None
    assert float(np.linalg.norm(check.position)) == pytest.approx(2.0)  # as far as the mug was expected
    assert check.position[0] > 0.5  # to the right, where the box is
    scan = asyncio.run(reacquirer([0.93], None).scan(live, mug(), 0.3))
    assert scan.kind == "found" and scan.extra["ray"] and scan.box == OFF


def test_the_ray_point_goes_through_the_box_centre() -> None:
    live = frame(depth=None)
    centre = ray_point(live, [300.0, 220.0, 340.0, 260.0], mug())
    assert centre is not None and np.allclose(centre, [0.0, 0.0, 2.0], atol=1e-6)


def test_the_answer_is_read_from_json_only() -> None:
    assert parse_same('{"same": true, "why": "same scratch"}') is True
    assert parse_same('Sure. {"same": false}') is False
    assert parse_same('{"same": "yes"}') is None and parse_same("yes") is None and parse_same("") is None


class _Messages:
    def __init__(self, reply: Any, delay: float = 0.0) -> None:
        self.reply, self.delay, self.seen = reply, delay, {}

    async def create(self, **body: Any) -> Any:
        self.seen.update(body)
        await asyncio.sleep(self.delay)
        if isinstance(self.reply, Exception):
            raise self.reply
        return type("Message", (), {"content": [type("Block", (), {"text": self.reply})()]})()


def _same(reply: Any, delay: float = 0.0, timeout_s: float = 1.0) -> tuple[SameObject, _Messages]:
    messages = _Messages(reply, delay)
    return SameObject("key", timeout_s=timeout_s, client=type("Client", (), {"messages": messages})()), messages


def test_claude_sees_both_pictures_and_never_raises() -> None:
    check, messages = _same('{"same": true, "why": "same logo"}')
    assert asyncio.run(check.same(b"\xff\xd8a", b"\xff\xd8b", "mouse")) is True
    first, second, text = messages.seen["messages"][0]["content"]
    assert first["type"] == second["type"] == "image" and first["source"]["data"] != second["source"]["data"]
    assert "same individual mouse" in text["text"] and messages.seen["thinking"] == {"type": "disabled"}
    slow, _ = _same('{"same": true}', delay=1.0, timeout_s=0.05)
    assert asyncio.run(slow.same(b"a", b"b", "mouse")) is None
    broken, _ = _same(RuntimeError("no network"))
    assert asyncio.run(broken.same(b"a", b"b", "mouse")) is None


def test_the_check_is_on_only_with_claude_and_a_key(clean_env: pytest.MonkeyPatch) -> None:
    assert same_object_from(Settings(_env_file=None, llm_provider="local")) is None
    assert same_object_from(Settings(_env_file=None, llm_provider="anthropic")) is None  # no key
    on = Settings(_env_file=None, llm_provider="anthropic", anthropic_api_key="k")
    assert isinstance(same_object_from(on), SameObject)
    assert same_object_from(on.model_copy(update={"guidance_ask_same": False})) is None
