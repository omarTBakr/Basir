"""Look for the target where it should be in the live frame, and keep its mask while the user approaches.

`Reacquirer.check`: Grounding DINO on the frame, the boxes nearest the projected point first, SAM 2 on the best,
then the mask's 3D point (frame depth + pose). **Found** only if that point is within `found_m` of the remembered
position: depth and pose make the check geometric, so a second mug across the room is never "found".

**By its looks** (docs/56): with a `looks` source, the stored picture of the object (the sighting's box in its
keyframe) is embedded once (SigLIP 2) and every candidate box is compared with it. A box that looks like the stored
object counts as found even where the pose puts it elsewhere: on a colour-only phone the pose is the weak part, the
picture is not. When the detector sees nothing, the whole frame's four quarters are compared instead, and the best
one is reported as "seen" there.

**Unsure looks** (docs/58): a box between `looks_unsure` and `looks_min` goes to Claude with the stored picture
(`basir.guidance.looks.SameObject`), at most once per `ASK_EVERY_S`; a yes counts as a match. A match on a frame
with no depth reading there (a colour-only phone measures depth for some frames only) is placed along the camera
ray through its box, at the distance the object was expected: found, and the arrows follow the picture.

`Tracker.step`: after "found" it follows the live 3D anchor (where the object was just seen). Each step looks for
the object again (Grounding DINO + SAM 2, accepted only within `keep_m` of the anchor): the phrase and the 3D check
keep it on the same object. If the detector misses, the last box is moved with the projected anchor and SAM 2
re-segments it. No new model; ~0.17 s per step (docs/29).
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field, replace
import logging
import math
import time
from typing import Any, Literal, Protocol

import cv2
import numpy as np

from basir.guidance.looks import ASK_EVERY_S, LOOKS_UNSURE, SameObjectCheck
from basir.guidance.projection import MARGIN, View, depth_at, scale_intrinsics, view_of
from basir.spatial.locate3d import mask_position

logger = logging.getLogger("basir.guidance.reacquire")

CheckKind = Literal["found", "missing", "unknown", "tracked", "lost", "seen"]
LOOKS_MIN = 0.85  # SigLIP 2 cosine, stored crop vs a live box: "the same object" (docs/56, tuned on the replay)
LOOKS_MARGIN = 0.1  # share of a box added around it before it is embedded
MAX_BOXES = 3  # boxes segmented per check, nearest the projected point first
RAY_MIN_M, RAY_MAX_M = 0.3, 8.0  # docs/58: a look-match without depth is placed this near / far at most
TRACK_MARGIN = -0.25  # while tracking, keep looking until the anchor is a quarter of the frame past the edge


class Perception(Protocol):
    async def detect(self, jpegs: list[bytes], phrase: str) -> list[list[dict[str, Any]]]: ...

    async def segment(self, jpeg: bytes, box: list[float]) -> bytes: ...


# docs/56: (target) -> the unit embedding of its stored picture, or None without one
Looks = Callable[["Target"], Awaitable[np.ndarray | None]]
# docs/58: (target) -> its stored picture as a JPEG (the crop the phone shows), or None without one
Picture = Callable[["Target"], Awaitable[bytes | None]]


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
    box: tuple[float, float, float, float] | None = None  # the object's box in its keyframe (docs/56: its looks)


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


def box_crops(jpeg: bytes, boxes: list[list[float]], margin: float = LOOKS_MARGIN) -> list[bytes]:
    """Each box of a picture, widened by `margin` of its size, as JPEGs (for embedding)."""
    bgr = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        return []
    h, w = bgr.shape[:2]
    crops = []
    for x0, y0, x1, y1 in boxes:
        mx, my = (x1 - x0) * margin, (y1 - y0) * margin
        a, b = int(max(0, x0 - mx)), int(max(0, y0 - my))
        c, d = int(min(w, x1 + mx)), int(min(h, y1 + my))
        if c - a < 4 or d - b < 4:
            a, b, c, d = 0, 0, w, h  # a sliver: the whole picture, so the lists stay aligned (it will not match)
        ok, out = cv2.imencode(".jpg", bgr[b:d, a:c], [cv2.IMWRITE_JPEG_QUALITY, 90])
        crops.append(out.tobytes() if ok else jpeg)
    return crops


def quarters(width: int, height: int) -> list[list[float]]:
    """The frame's four quarters as boxes."""
    w2, h2 = width / 2, height / 2
    return [[0, 0, w2, h2], [w2, 0, width, h2], [0, h2, w2, height], [w2, h2, width, height]]


class Reacquirer:
    def __init__(
        self,
        perception: Perception,
        found_m: float = 0.5,
        det_min: float = 0.35,
        margin: float = MARGIN,
        looks: Looks | None = None,
        looks_min: float = LOOKS_MIN,
        picture: Picture | None = None,
        same: SameObjectCheck | None = None,
        looks_unsure: float = LOOKS_UNSURE,
        ask_every_s: float = ASK_EVERY_S,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.perception = perception
        self.found_m = found_m
        self.det_min = det_min
        self.margin = margin  # negative: the point may be that share of the frame outside it (part still shows)
        self.looks, self.looks_min = looks, looks_min
        self._looks: dict[tuple[str, Any], np.ndarray | None] = {}  # the targets' stored-picture embeddings
        self.picture, self.same, self.looks_unsure = picture, same, looks_unsure  # docs/58: Claude on unsure looks
        self.ask_every_s, self.clock = ask_every_s, clock
        self._pictures: dict[tuple[str, Any], bytes | None] = {}
        self._asked_at = -math.inf
        self.asked: list[bool | None] = []  # each same-object answer, for the guidance stats

    async def target_looks(self, target: Target) -> np.ndarray | None:
        """The target's stored picture, embedded once per target (None without a picture or a `looks` source)."""
        if self.looks is None or not target.keyframe_id or target.box is None:
            return None
        key = (target.keyframe_id, target.box)
        if key not in self._looks:
            try:
                self._looks[key] = await self.looks(target)
            except Exception as e:  # a missing keyframe file must not stop guidance: the 3D check still works
                logger.warning("No stored picture for %r: %s", target.phrase, e)
                self._looks[key] = None
        return self._looks[key]

    async def target_picture(self, target: Target) -> bytes | None:
        """The target's stored picture (JPEG), read once per target."""
        if self.picture is None or not target.keyframe_id or target.box is None:
            return None
        key = (target.keyframe_id, target.box)
        if key not in self._pictures:
            try:
                self._pictures[key] = await self.picture(target)
            except Exception as e:
                logger.warning("No stored picture for %r: %s", target.phrase, e)
                self._pictures[key] = None
        return self._pictures[key]

    async def match(
        self, jpeg: bytes, boxes: list[list[float]], looks: list[float] | None, target: Target
    ) -> tuple[int | None, bool]:
        """(index of the box that is the object by its looks, or None; whether Claude said so).

        The most similar box at `looks_min` or above; else, if it is in the unsure band and Claude may be asked now,
        Claude's answer about it (docs/58)."""
        if not looks or not boxes:
            return None, False
        i = int(np.argmax(looks))
        if looks[i] >= self.looks_min:
            return i, False
        if self.same is None or looks[i] < self.looks_unsure or self.clock() - self._asked_at < self.ask_every_s:
            return None, False
        stored = await self.target_picture(target)
        crops = box_crops(jpeg, [boxes[i]])
        if stored is None or not crops:
            return None, False
        self._asked_at = self.clock()
        verdict = await self.same.same(stored, crops[0], target.phrase)
        self.asked.append(verdict)
        return (i, True) if verdict else (None, False)

    async def similarity(self, jpeg: bytes, boxes: list[list[float]], target: Target) -> list[float] | None:
        """How much each box of `jpeg` looks like the target's stored picture (cosine), or None if unknown."""
        stored = await self.target_looks(target)
        embed = getattr(self.perception, "embed_images", None)
        if stored is None or embed is None or not boxes:
            return None
        crops = box_crops(jpeg, boxes)
        if len(crops) != len(boxes):
            return None
        vectors = np.asarray(await embed(crops), dtype=np.float64)
        return [float(v) for v in vectors @ np.asarray(stored, dtype=np.float64)]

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
        candidates = [[float(x) for x in b["box"]] for b in boxes[:MAX_BOXES]]
        looks = await self.similarity(frame.jpeg, candidates, target)
        hit, asked = await self.match(frame.jpeg, candidates, looks, target)
        by_looks: Check | None = None
        for i, b in enumerate(boxes[:MAX_BOXES]):
            box = candidates[i]
            mask = decode_mask(await self.perception.segment(frame.jpeg, box), (frame.width, frame.height))
            if mask is None:
                continue
            point = mask_point(frame, mask)
            similar = looks[i] if looks is not None else None
            if i == hit:  # docs/56/58: it is the object by its looks, wherever the pose puts it
                placed = point if point is not None else ray_point(frame, box, target)
                if placed is not None:
                    extra_hit = {"looks": similar, "by_looks": True, "asked": asked, "ray": point is None}
                    extra_hit["distance_m"] = float(np.linalg.norm(placed - target.xyz))
                    by_looks = Check("found", view, box, mask, placed, float(b["score"]), extra=extra_hit)
            if point is None:
                continue
            distance = float(np.linalg.norm(point - target.xyz))
            extra: dict[str, Any] = {"distance_m": distance, "looks": similar}
            if nearest is None or distance < nearest:
                nearest = distance
                if distance <= self.found_m:  # the closest in 3D wins, not the first close enough
                    best = Check("found", view, box, mask, point, float(b["score"]), extra=extra)
            if distance <= self.found_m / 4 and (hit is None or i >= hit):
                break  # right on the spot: no need to look at the rest
        if best is not None:
            return best
        if by_looks is not None:  # docs/56: it looks like the stored one, though the pose puts it elsewhere
            return by_looks
        # Nothing of that kind at the spot. Only a frame that really sees the spot (depth agrees) can say so.
        kind: CheckKind = "missing" if view.visible else "unknown"
        best_box = max(boxes, key=lambda b: float(b["score"]), default=None)  # seen, but not at the spot
        best_looks = max(looks) if looks else None
        return Check(
            kind, view, extra={"boxes": len(boxes), "nearest_m": nearest, "best": best_box, "looks": best_looks}
        )

    async def scan(self, frame: LiveFrame, target: Target, min_score: float) -> Check:
        """Look for the object anywhere in the frame, wherever the pose says it should be (docs/38): "seen" with the
        most confident box and, with depth, its 3D point in this frame's pose; "unknown" when nothing is that sure.

        Used when the pose cannot be trusted relative to the sighting (a guessed anchor lies between them), and now
        and then when the pose says the object is out of view, to check that it really is."""
        view = view_of(target.xyz, frame.pose, frame.K, frame.width, frame.height, frame.depth, margin=self.margin)
        found = [b for b in (await self.perception.detect([frame.jpeg], target.phrase))[0] if b["score"] >= min_score]
        if not found:
            # docs/56: the detector sees nothing; the quarter of the frame that looks most like the stored picture
            tiles = quarters(frame.width, frame.height)
            looks = await self.similarity(frame.jpeg, tiles, target)
            if looks is not None and max(looks) >= self.looks_min:
                t = int(np.argmax(looks))
                point = box_point(frame, tiles[t])
                placed = point if point is not None else ray_point(frame, tiles[t], target)  # docs/58: no depth there
                extra = {"scanned": True, "looks": looks[t], "by_looks": True, "tile": t, "ray": point is None}
                return Check("seen", view, tiles[t], None, placed, 0.0, extra=extra)
            return Check("unknown", view, extra={"scanned": True, "looks": max(looks) if looks else None})
        top = sorted(found, key=lambda b: float(b["score"]), reverse=True)[:MAX_BOXES]
        boxes = [[float(x) for x in b["box"]] for b in top]
        looks = await self.similarity(frame.jpeg, boxes, target)
        i, asked = await self.match(frame.jpeg, boxes, looks, target)
        if i is not None and looks is not None:
            # docs/56/58: one of them is the stored object by its looks: found, with its mask, wherever the pose
            # says it is (along the camera ray when this frame has no depth there)
            mask = decode_mask(await self.perception.segment(frame.jpeg, boxes[i]), (frame.width, frame.height))
            point = mask_point(frame, mask) if mask is not None else None
            placed = point if point is not None else ray_point(frame, boxes[i], target)
            if mask is not None and placed is not None:
                extra = {"scanned": True, "looks": looks[i], "by_looks": True, "asked": asked, "ray": point is None}
                return Check("found", view, boxes[i], mask, placed, float(top[i]["score"]), extra=extra)
        box = boxes[0]
        seen: dict[str, Any] = {"scanned": True, "looks": looks[0] if looks is not None else None}
        return Check("seen", view, box, None, box_point(frame, box), float(top[0]["score"]), extra=seen)


def ray_point(frame: LiveFrame, box: list[float], target: Target) -> np.ndarray | None:
    """The world point on the camera ray through the box centre, as far from the camera as the target was expected
    (docs/58): where a look-match goes when the frame has no depth there."""
    pose = np.asarray(frame.pose, dtype=np.float64)
    centre = pose[:3, 3]
    expected = float(np.linalg.norm(np.asarray(target.xyz, dtype=np.float64) - centre))
    if not np.isfinite(expected) or expected <= 0:
        return None
    u, v = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    ray = pose[:3, :3] @ (np.linalg.inv(np.asarray(frame.K, dtype=np.float64)) @ np.array([u, v, 1.0]))
    ray /= np.linalg.norm(ray)
    return centre + ray * min(max(expected, RAY_MIN_M), RAY_MAX_M)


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
