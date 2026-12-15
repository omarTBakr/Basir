"""How far the phone moved while tracking was lost: walking speed and acceleration across a gap, measured (docs/55)."""

from __future__ import annotations

import asyncio
import math
from pathlib import Path
import time

import numpy as np
import pytest

from basir.api.framebus import QueuedFrame
from basir.api.protocol import FrameHeader, ProtocolError, decode_frame, encode_frame
from basir.estimate.imu import FORGET_S, MAX_GAP_M, GapMotion
from basir.estimate.tracker import Track
from basir.ingest.recorder import RecordedFrame, SessionRecorder
from tests.test_estimate import chained, frame, texture
from tests.test_recorder import _jpeg

JPEG = b"\xff\xd8\xff\xe0fake"


def test_the_walking_speed_at_the_drop_carries_on_and_is_forgotten() -> None:
    motion = GapMotion()
    for i in range(5):  # 0.5 m/s along x, a frame every 0.25 s
        motion.tracked(i * 0.25, [0.125 * i, 0.0, 0.0])
    motion.lost(1.5, None)  # 0.5 s lost, no accelerometer
    assert motion.offset() == pytest.approx([0.5 * FORGET_S * (1 - math.exp(-0.5 / FORGET_S)), 0.0, 0.0])
    assert not motion.accelerometer
    motion.tracked(2.0, [1.0, 0.0, 0.0])  # tracked again: the next gap starts from nothing
    assert motion.offset() == pytest.approx([0.0, 0.0, 0.0])


def test_the_acceleration_moves_a_phone_that_stood_still_and_the_guess_is_capped() -> None:
    motion = GapMotion()
    motion.tracked(0.0, [0.0, 0.0, 0.0])
    motion.tracked(0.5, [0.0, 0.0, 0.0])
    motion.lost(1.0, [0.0, 0.0, 2.0])  # 2 m/s^2 forward for 0.5 s
    v = 2.0 * 0.5
    assert motion.offset() == pytest.approx([0.0, 0.0, v * FORGET_S * (1 - math.exp(-0.5 / FORGET_S))])
    assert motion.accelerometer
    for t in (2.0, 3.0, 4.0):
        motion.lost(t, [0.0, 0.0, 9.0])  # far too much: never more than MAX_GAP_M
    assert float(np.linalg.norm(motion.offset())) == pytest.approx(MAX_GAP_M)


def test_a_clock_jump_adds_no_motion() -> None:
    motion = GapMotion()
    motion.tracked(0.0, [0.0, 0.0, 0.0])
    motion.lost(30.0, [5.0, 0.0, 0.0])  # the front camera's pause, or a phone clock reset
    motion.lost(29.0, [5.0, 0.0, 0.0])
    assert motion.offset() == pytest.approx([0.0, 0.0, 0.0])


def test_a_frame_may_carry_its_acceleration() -> None:
    message = encode_frame(FrameHeader(seq=1, timestamp=1.0, accel=[0.1, -0.2, 0.0]), JPEG)
    header, _, _ = decode_frame(message)
    assert header.accel == [0.1, -0.2, 0.0]
    for bad in ([0.0, 0.0], [0.0, 0.0, 99.0], [0.0, "x", 0.0]):
        with pytest.raises(ProtocolError):
            decode_frame(encode_frame(FrameHeader(seq=1, timestamp=1.0, accel=bad), JPEG))  # type: ignore[arg-type]


def test_the_gap_guess_follows_the_acceleration_but_the_anchor_stays_at_the_last_pose() -> None:
    """Held still, then pushed forward while lost: the guess (turned into the session's axes by the last tracked
    pose) says the phone moved ahead, but it is only kept for the merge's check; the new segment starts at the last
    pose (the 2026-12-15 13:28 walk: the applied guess was 2.26 m off, holding 1.44 m)."""
    sent: list[QueuedFrame] = []
    turned = np.eye(4)
    turned[:3, :3] = [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]]  # camera forward (z) = session x
    est = chained(
        [
            Track(turned, 0, True, False),
            Track(turned, 0, False, False),
            Track(None, 0, False, True),
            Track(np.eye(4), 1, True, True),
        ],
        sent,
    )
    image = texture(4, 160, 120)
    asyncio.run(est.process(frame(0, image)))
    asyncio.run(est.process(frame(1, image)))
    asyncio.run(est.process(frame(2, image, accel=[0.0, 0.0, 1.0])))  # lost: 1 m/s^2 forward for 1 s
    asyncio.run(est.process(frame(3, image)))  # the new segment's first frame, 1 s later
    v = 1.0
    first = v * FORGET_S * (1 - math.exp(-1.0 / FORGET_S))
    second = v * math.exp(-1.0 / FORGET_S) * FORGET_S * (1 - math.exp(-1.0 / FORGET_S))
    pose = np.asarray(sent[-1].header.pose).reshape(4, 4)
    assert pose[:3, 3] == pytest.approx([0.0, 0.0, 0.0])
    assert est.guessed[1][:3, 3] == pytest.approx([first + second, 0.0, 0.0])


def test_the_recording_keeps_the_acceleration(tmp_path: Path) -> None:
    recorder = SessionRecorder(tmp_path, "realme-14")
    recorder.submit(RecordedFrame(10.0, time.time(), _jpeg(), None, None, None, None, None, None, [0.5, 0.0, -0.25]))
    recorder.close()
    lines = (recorder.root / "imu.txt").read_text().splitlines()
    assert "accel_x" in lines[0]
    assert lines[1].split()[1:] == ["-"] * 7 + ["0.5000", "0.0000", "-0.2500"]
