"""Connects an answered "where is …?" to live guidance: the `Guide` an `AskSession` reports to."""

from __future__ import annotations

import asyncio
from typing import Any, Protocol

from basir.ask.tools import FindResult
from basir.guidance.manager import GuidanceManager
from basir.guidance.session import targets_from
from basir.spatial.directions import CurrentPose


class PoseSource(Protocol):
    def current_pose(self, device: str | None = None) -> CurrentPose | None: ...


class AskGuide:
    """Starts guidance on the asking phone (the Console Ask tab: the phone that moved last), in its world."""

    def __init__(self, manager: GuidanceManager, poses: PoseSource) -> None:
        self.manager = manager
        self.poses = poses
        self._pending: set[asyncio.Future[Any]] = set()

    def found(self, result: FindResult, session: Any) -> None:
        if result.checked == "no_match":
            return  # none of the ones seen looks like the described one: do not lead the user to the wrong one
        pose = self.poses.current_pose(session.device)
        if pose is None:
            return  # no posed phone right now: the one-off answer is all there is
        scanning = getattr(self.poses, "scanning", None)
        if scanning is not None and scanning(pose.device):
            return  # docs/57: no guidance while the room is scanned; the spoken answer is all there is
        needs = getattr(self.poses, "needs_sensors", None)
        if needs is not None and needs(pose.device):
            # docs/39: an exact arrow needs the gyroscope; without it the phone shows how to turn the sensors on
            task = asyncio.ensure_future(session.send({"type": "guide_needs_sensors", "phrase": result.phrase}))
            self._pending.add(task)
            task.add_done_callback(self._pending.discard)
            return
        targets = targets_from(result.sightings, result.phrase_en or result.phrase, pose.world)
        if targets:
            self.manager.start(pose.device, result.phrase, targets, session.send, session.say, session.turn_lang)

    def stop(self, session: Any, why: str) -> None:
        self.manager.stop_sink(session.send, why)
