"""Look for the target where it should be in the live frame, and keep its mask while the user approaches.

`Reacquirer.check`: Grounding DINO on the frame, the boxes nearest the projected point first, SAM 2 on the best,
then the mask's 3D point (frame depth + pose). **Found** only if that point is within `found_m` of the remembered
position: depth and pose make the check geometric, so a second mug across the room is never "found".

`Tracker.step`: after "found" it follows the live 3D anchor (where the object was just seen). Each step looks for
the object again (Grounding DINO + SAM 2, accepted only within `keep_m` of the anchor): the phrase and the 3D check
keep it on the same object. If the detector misses, the last box is moved with the projected anchor and SAM 2
re-segments it. No new model; ~0.17 s per step (docs/29).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Literal, Protocol

import cv2
import numpy as np

from basir.guidance.projection import MARGIN, View, depth_at, scale_intrinsics, view_of
from basir.spatial.locate3d import mask_position

CheckKind = Literal["found", "missing", "unknown", "tracked", "lost", "seen"]
MAX_BOXES = 3  # boxes segmented per check, nearest the projected point first
TRACK_MARGIN = -0.25  # while tracking, keep looking until the anchor is a quarter of the frame past the edge


class Perception(Protocol):
    async def detect(self, jpegs: list[bytes], phrase: str) -> list[list[dict[str, Any]]]: ...

    async def segment(self, jpeg: bytes, box: list[float]) -> bytes: ...


@dataclass(frozen=True)
class LiveFrame:
    """One live frame with what guidance needs (depth in metres at its own resolution)."""

    device: str
    seq: int
    wall: float
    jpeg: bytes
    pose: np.ndarray  # T_world_cam
    K: np.ndarray  # of the colour image
    width: int
    height: int
    depth: np.ndarray | None
    up: tuple[float, float, float]
    world: str
    session: str = ""  # the memory session (tracking segment) of this frame's pose
    pose_source: str = "camera"  # "gyro": a tracking drop bridged by the gyroscope (docs/39)


@dataclass(frozen=True)
class Target:
    phrase: str  # what the detector looks for (English)
    xyz: np.ndarray
    world: str
    keyframe_id: str = ""
    seen: str = ""
    session: str = ""  # the memory session whose pose placed it: is the phone's pose measured relative to it?
    seen_from: np.ndarray | None = None  # the camera's position when it was seen (the walked path's goal)


@dataclass
class Check:
    kind: CheckKind
    view: View
    box: list[float] | None = None
    mask: np.ndarray | None = None  # bool, colour image size
    position: np.ndarray | None = None
    score: float = 0.0
    seconds: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)


def decode_mask(png: bytes, size: tuple[int, int]) -> np.ndarray | None:
    decoded = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_GRAYSCALE)
    if decoded is None:
        return None
    if decoded.shape[::-1] != size:
        decoded = cv2.resize(decoded, size, interpolation=cv2.INTER_NEAREST)
    mask = decoded > 0
    return mask if mask.any() else None


def mask_point(frame: LiveFrame, mask: np.ndarray) -> np.ndarray | None:
    """The mask's 3D point in the world, from the frame's own depth (at its own resolution)."""
    if frame.depth is None:
        return None
    K = scale_intrinsics(frame.K, (frame.width, frame.height), (frame.depth.shape[1], frame.depth.shape[0]))
    position = mask_position(mask, frame.depth, K, frame.pose)
    return None if position is None else position.xyz


def _distance_to(box: list[float], u: float, v: float) -> float:
    x0, y0, x1, y1 = box
    dx = max(x0 - u, 0.0, u - x1)
    dy = max(y0 - v, 0.0, v - y1)
    return float(np.hypot(dx, dy))  # 0 when the point is inside the box


class Reacquirer:
    def __init__(
        self, perception: Perception, found_m: float = 0.5, det_min: float = 0.35, margin: float = MARGIN
    ) -> None:
        self.perception = perception
        self.found_m = found_m
        self.det_min = det_min
        self.margin = margin  # negative: the point may be that share of the frame outside it (part still shows)

    async def check(self, frame: LiveFrame, target: Target) -> Check:
        view = view_of(target.xyz, frame.pose, frame.K, frame.width, frame.height, frame.depth, margin=self.margin)
        if not view.in_view or view.occluded:
            return Check("unknown", view)
        found = (await self.perception.detect([frame.jpeg], target.phrase))[0]
        boxes = sorted(
            (b for b in found if b["score"] >= self.det_min), key=lambda b: _distance_to(b["box"], view.u, view.v)
        )
        nearest: float | None = None
        best: Check | None = None
        for b in boxes[:MAX_BOXES]:
            box = [float(x) for x in b["box"]]
            mask = decode_mask(await self.perception.segment(frame.jpeg, box), (frame.width, frame.height))
            if mask is None:
                continue
            point = mask_point(frame, mask)
            if point is None:
                continue
            distance = float(np.linalg.norm(point - target.xyz))
            if nearest is None or distance < nearest:
                nearest = distance
                if distance <= self.found_m:  # the closest in 3D wins, not the first close enough
                    best = Check("found", view, box, mask, point, float(b["score"]), extra={"distance_m": distance})
            if distance <= self.found_m / 4:
                break  # right on the spot: no need to look at the rest
        if best is not None:
            return best
        # Nothing of that kind at the spot. Only a frame that really sees the spot (depth agrees) can say so.
        kind: CheckKind = "missing" if view.visible else "unknown"
        best_box = max(boxes, key=lambda b: float(b["score"]), default=None)  # seen, but not at the spot
        return Check(kind, view, extra={"boxes": len(boxes), "nearest_m": nearest, "best": best_box})

    async def scan(self, frame: LiveFrame, target: Target, min_score: float) -> Check:
        """Look for the object anywhere in the frame, wherever the pose says it should be (docs/38): "seen" with the
        most confident box and, with depth, its 3D point in this frame's pose; "unknown" when nothing is that sure.

        Used when the pose cannot be trusted relative to the sighting (a guessed anchor lies between them), and now
        and then when the pose says the object is out of view, to check that it really is."""
        view = view_of(target.xyz, frame.pose, frame.K, frame.width, frame.height, frame.depth, margin=self.margin)
        found = [b for b in (await self.perception.detect([frame.jpeg], target.phrase))[0] if b["score"] >= min_score]
        if not found:
            return Check("unknown", view, extra={"scanned": True})
        best = max(found, key=lambda b: float(b["score"]))
        box = [float(x) for x in best["box"]]
        return Check("seen", view, box, None, box_point(frame, box), float(best["score"]), extra={"scanned": True})


def box_point(frame: LiveFrame, box: list[float]) -> np.ndarray | None:
    """World point at the box centre from the frame's depth; None without a reading there."""
    if frame.depth is None:
        return None
    u, v = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    z = depth_at(frame.depth, u, v, (frame.width, frame.height), window=4)
    if z is None or z <= 0:
        return None
    p_cam = np.linalg.inv(frame.K) @ np.array([u, v, 1.0]) * z
    return np.asarray(frame.pose[:3, :3] @ p_cam + frame.pose[:3, 3], dtype=np.float64)


class Tracker:
    """Keeps the found object's mask frame after frame by moving its box with the projected 3D point."""

    def __init__(self, perception: Perception, keep_m: float = 0.35, det_min: float = 0.35) -> None:
        self.perception = perception
        self.keep_m = keep_m
        self.detect = Reacquirer(perception, found_m=keep_m, det_min=det_min, margin=TRACK_MARGIN)
        self.box: list[float] | None = None
        self.view: View | None = None
        self.anchor: np.ndarray | None = None

    def start(self, check: Check) -> None:
        self.box, self.view = check.box, check.view
        self.anchor = check.position  # follow where the object was just seen, not the memory's estimate

    async def step(self, frame: LiveFrame, target: Target) -> Check:
        if self.anchor is not None:
            target = replace(target, xyz=self.anchor)
        view = view_of(target.xyz, frame.pose, frame.K, frame.width, frame.height, frame.depth, margin=TRACK_MARGIN)
        if self.box is None or self.view is None or not view.in_view:
            return Check("lost", view)
        again = await self.detect.check(frame, target)
        if again.kind == "found" and again.box is not None and again.position is not None:
            self._keep(again.box, view, again.position)
            return Check("tracked", view, again.box, again.mask, again.position, again.score)
        box = self._moved_box(view, frame.width, frame.height)
        if box is None:
            return Check("lost", view)
        mask = decode_mask(await self.perception.segment(frame.jpeg, box), (frame.width, frame.height))
        point = mask_point(frame, mask) if mask is not None else None
        if mask is None or point is None or float(np.linalg.norm(point - target.xyz)) > self.keep_m:
            return Check("lost", view, box)
        ys, xs = np.nonzero(mask)
        tight = [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]
        self._keep(tight, view, point)
        return Check("tracked", view, tight, mask, point)

    def _keep(self, box: list[float], view: View, point: np.ndarray) -> None:
        self.box, self.view = box, view
        self.anchor = 0.7 * self.anchor + 0.3 * point if self.anchor is not None else point  # smoothed

    def _moved_box(self, view: View, width: int, height: int) -> list[float] | None:
        assert self.box is not None and self.view is not None
        x0, y0, x1, y1 = self.box
        scale = self.view.z / view.z if view.z > 0 and self.view.z > 0 else 1.0
        cx, cy = (x0 + x1) / 2 + view.u - self.view.u, (y0 + y1) / 2 + view.v - self.view.v
        hw, hh = (x1 - x0) / 2 * scale, (y1 - y0) / 2 * scale
        box = [max(0.0, cx - hw), max(0.0, cy - hh), min(float(width), cx + hw), min(float(height), cy + hh)]
        return box if box[2] - box[0] >= 4 and box[3] - box[1] >= 4 else None


def mask_polygon(mask: np.ndarray, max_points: int = 64) -> list[list[int]]:
    """The mask's largest outline as at most `max_points` [x, y] pixels (for drawing on the phone)."""
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []
    contour = max(contours, key=cv2.contourArea)
    epsilon = 1.0
    approx = cv2.approxPolyDP(contour, epsilon, True)
    while len(approx) > max_points:
        epsilon *= 1.5
        approx = cv2.approxPolyDP(contour, epsilon, True)
    return [[int(x), int(y)] for x, y in approx.reshape(-1, 2)]
