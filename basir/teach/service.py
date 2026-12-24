"""Objects Basir is not sure about, and objects the user teaches it (docs/42).

    every geometry frame (`offer`) → at most UNSURE_CHECK_HZ per phone, one check at a time, never while guiding:
      OWLv2 over the frame (GPU worker, `LIVE`): boxes with objectness and their best catalogue noun
        objectness ≥ UNSURE_OBJECTNESS, best noun score < CATALOGUE_MIN_SCORE, not a person or a hand,
        0.5 to 25 % of the frame                                                     → a candidate
      candidates are cropped and embedded (SigLIP 2) and compared with this session's taught objects:
        a taught object (cosine ≥ TAUGHT_MATCH) → last seen, place, a sighting ("where is …" finds it)
        else near (≤ UNSURE_NEAR_M when the frame has depth), centred, in view UNSURE_ASK_AFTER_S → once every
        UNSURE_ASK_COOLDOWN_S, never while answering or guiding: "I'm not sure what this is. What is it?"
        (or "Is this a mug, or something else?" when OWLv2 had a weak guess)
      the answer → `name_object`: a catalogue object with the user's name, kept with the phone session

`what_is_this` names the object in the middle of the view on request (or asks the user, when unsure). Everything
taught is erased with the phone session (MemoryStore.erase_session_memory), like the catalogue's objects.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass, field
import logging
import time
from typing import Any

import cv2
import numpy as np

from basir.core.priority import LIVE, WORKER_CALLER
from basir.memory.locator import bare_label
from basir.memory.store import CatalogueObject, session_root

logger = logging.getLogger("basir.teach")

IGNORED = ("person", "hand")  # also asked for in each pass: a box that is one of these is never "unknown"
IGNORE_SCORE = 0.15
MIN_AREA, MAX_AREA = 0.005, 0.25  # share of the frame: crumbs and walls are not objects to ask about
CENTRE = (0.2, 0.8)  # the box centre within this part of the width and height
SAME_IOU = 0.3  # the same candidate in two checks in a row
SAME_LOOK = 0.85  # the same candidate as a skipped one
GUESS_SCORE = 0.12  # a best noun at least this sure is offered as a guess
PENDING_S = 60.0
FRESH_S = 4.0
GUIDING_CHECK_HZ = 0.5  # while guiding: still checked (asked after guidance), guidance keeps its GPU budget
LOOK_EVERY_S = 5.0  # another look of a taught object is offered to the store at most this often
CROP_PAD = 0.1

ASK_LINE = {
    "en": "I'm not sure what this is in front of you. What is it?",
    "ar": "لست متأكداً ما هذا الشيء أمامك. ما هو؟",
}
GUESS_LINE = {"en": "Is this a {guess}, or something else?", "ar": "هل هذا {guess}، أم شيء آخر؟"}


@dataclass
class TeachOptions:
    check_hz: float = 1.0
    objectness: float = 0.3
    min_score: float = 0.25  # the catalogue's: a box at least this sure is named already
    near_m: float = 1.5
    ask_after_s: float = 2.0
    cooldown_s: float = 120.0
    match: float = 0.85

    @staticmethod
    def from_settings(settings: Any) -> TeachOptions:
        return TeachOptions(
            settings.unsure_check_hz,
            settings.unsure_objectness,
            settings.catalogue_min_score,
            settings.unsure_near_m,
            settings.unsure_ask_after_s,
            settings.unsure_ask_cooldown_s,
            settings.taught_match,
        )


@dataclass
class Candidate:
    """A box OWLv2 is not sure about, in one frame."""

    box: list[float]
    objectness: float
    guess: str  # OWLv2's best noun ("" when too unsure to offer it)
    look: np.ndarray  # SigLIP 2 of the crop
    crop: bytes  # JPEG of the crop (the thumbnail if it is named)
    xyz: list[float] | None
    distance_m: float | None
    first: float  # start of its current time in view
    centred: bool = False


@dataclass
class Pending:
    candidate: Candidate
    session: str  # the memory session (its coordinates) and world of the frame
    world: str | None
    asked: float


@dataclass
class PhoneTeach:
    root: str
    looks: list[tuple[str, np.ndarray]] | None = None  # (object id, look) of this session's taught objects
    objects: dict[str, CatalogueObject] = field(default_factory=dict)
    candidates: list[Candidate] = field(default_factory=list)  # of the latest check
    named: list[tuple[str, list[float], float]] = field(default_factory=list)  # (label, box, score) latest check
    latest_wall: float = 0.0
    latest_session: str = ""
    latest_world: str | None = None
    latest_size: tuple[int, int] = (0, 0)
    pending: Pending | None = None
    skipped: list[np.ndarray] = field(default_factory=list)
    last_asked: float = 0.0
    looks_added: dict[str, float] = field(default_factory=dict)
    last_check: float = 0.0
    checking: bool = False


@dataclass(frozen=True)
class TeachAnswer:
    status: str
    message: str
    objects: list[dict[str, Any]] = field(default_factory=list)


class TeachService:
    def __init__(
        self,
        store: Any,
        perception: Any,
        nouns: list[str],
        options: TeachOptions | None = None,
        asker: Callable[[str], Any] | None = None,
        guiding: Callable[[str], bool] | None = None,
    ) -> None:
        self.store = store
        self.perception = perception
        self.nouns = [n for n in nouns if n not in IGNORED]
        self.options = options or TeachOptions()
        self.asker = asker
        self.guiding = guiding or (lambda device: False)
        self.others_pending: Callable[[str], bool] = lambda device: False  # Basir asked who someone is
        self.phones: dict[str, PhoneTeach] = {}
        self.enabled = True
        self.errors = 0
        self._tasks: set[asyncio.Task[None]] = set()

    # --- frames --------------------------------------------------------------------------

    def offer(self, device: str, session: str, frame: Any, world: str | None = None) -> bool:
        if not self.enabled or self.options.check_hz <= 0:
            return False
        phone = self._phone(device, session_root(session))
        wall = float(getattr(frame, "received_wall", time.time()))
        # 2026-12-14: checked while guiding too (more slowly), so an object seen on the way is asked about once
        # guidance ends; before, a guided search (up to 120 s) meant no check at all.
        hz = min(self.options.check_hz, GUIDING_CHECK_HZ) if self.guiding(device) else self.options.check_hz
        if phone.checking or wall - phone.last_check < 1.0 / hz:
            return False
        phone.checking, phone.last_check = True, wall
        task = asyncio.get_running_loop().create_task(self._check(device, phone, session, frame, world, wall))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return True

    def _phone(self, device: str, root: str) -> PhoneTeach:
        phone = self.phones.get(device)
        if phone is None or phone.root != root:
            phone = self.phones[device] = PhoneTeach(root)
        return phone

    async def _check(
        self, device: str, phone: PhoneTeach, session: str, frame: Any, world: str | None, wall: float
    ) -> None:
        try:
            token = WORKER_CALLER.set(LIVE)
            try:
                boxes = await self.perception.look(frame.jpeg, [*self.nouns, *IGNORED])
                crops = await asyncio.to_thread(self._candidates, boxes, frame)
                looks = await self.perception.embed_images([c[1] for c in crops]) if crops else np.zeros((0, 1))
            finally:
                WORKER_CALLER.reset(token)
            await self.see(device, phone, session, frame, world, wall, boxes, crops, looks)
        except Exception as e:
            self.errors += 1
            if self.errors in (1, 10, 100, 1000):
                logger.warning("Checking objects from %s failed (%d so far): %r", device, self.errors, e)
        finally:
            phone.checking = False

    def _candidates(self, boxes: list[dict[str, Any]], frame: Any) -> list[tuple[dict[str, Any], bytes]]:
        """The boxes worth a closer look, with their crops (JPEG)."""
        image = cv2.imdecode(np.frombuffer(frame.jpeg, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            return []
        h, w = image.shape[:2]
        out = []
        for b in unsure_boxes(boxes, w, h, self.options.objectness, self.options.min_score):
            out.append((b, crop_jpeg(image, b["box"])))
        return out

    async def see(
        self,
        device: str,
        phone: PhoneTeach,
        session: str,
        frame: Any,
        world: str | None,
        wall: float,
        boxes: list[dict[str, Any]],
        crops: list[tuple[dict[str, Any], bytes]],
        looks: np.ndarray,
    ) -> list[Candidate]:
        """Act on one checked frame (also called by tests, without the worker)."""
        from basir.people.service import _size, position_at

        width, height = _size(frame)
        gallery = await self._looks(phone)
        previous = phone.candidates
        current: list[Candidate] = []
        for (b, crop), look in zip(crops, looks, strict=True):
            look = np.asarray(look, dtype=np.float32)
            oid, sim = _best(look, gallery)
            x0, y0, x1, y1 = b["box"]
            xyz, distance = position_at(frame, ((x0 + x1) / 2, (y0 + y1) / 2))
            if oid is not None and sim >= self.options.match:
                await self._recognised(device, phone, oid, session, world, xyz, b["box"], look, wall, sim)
                continue
            first = wall
            for p in previous:
                if _iou(p.box, b["box"]) >= SAME_IOU and wall - phone.latest_wall < self._same_within():
                    first = p.first
                    break
            cx, cy = (x0 + x1) / 2 / max(width, 1), (y0 + y1) / 2 / max(height, 1)
            guess = b["label"] if b["score"] >= GUESS_SCORE else ""
            current.append(
                Candidate(
                    b["box"],
                    float(b["objectness"]),
                    guess,
                    look,
                    crop,
                    xyz,
                    distance,
                    first,
                    CENTRE[0] <= cx <= CENTRE[1] and CENTRE[0] <= cy <= CENTRE[1],
                )
            )
        phone.candidates = current
        phone.named = [(b["label"], b["box"], float(b["score"])) for b in boxes if b["score"] >= self.options.min_score]
        phone.latest_wall, phone.latest_session, phone.latest_world = wall, session, world
        phone.latest_size = (width, height)
        if phone.pending is not None and wall - phone.pending.asked > PENDING_S:
            phone.pending = None
        await self._maybe_ask(device, phone, session, world, wall)
        return current

    async def _looks(self, phone: PhoneTeach) -> list[tuple[str, np.ndarray]]:
        if phone.looks is None:
            phone.looks = await self.store.taught_looks(phone.root)
            phone.objects = {o.id: o for o in await self.store.taught_objects(phone.root)}
        return phone.looks

    async def _recognised(
        self,
        device: str,
        phone: PhoneTeach,
        oid: str,
        session: str,
        world: str | None,
        xyz: list[float] | None,
        box: list[float],
        look: np.ndarray,
        wall: float,
        sim: float,
    ) -> None:
        await self.store.saw_taught(
            oid, session, device, world or "", xyz if world is not None else None, box, wall, sim
        )
        if sim < 0.95 and wall - phone.looks_added.get(oid, 0.0) > LOOK_EVERY_S:
            phone.looks_added[oid] = wall
            if await self.store.add_look(oid, look, wall):
                phone.looks = None

    async def _maybe_ask(self, device: str, phone: PhoneTeach, session: str, world: str | None, wall: float) -> None:
        o = self.options
        if o.ask_after_s <= 0 or phone.pending is not None or wall - phone.last_asked < o.cooldown_s:
            return
        for c in sorted(phone.candidates, key=lambda c: -c.objectness):
            near = c.distance_m is None or c.distance_m <= o.near_m
            steady = wall - c.first >= o.ask_after_s
            skipped = any(float(np.dot(s, c.look)) >= SAME_LOOK for s in phone.skipped)
            if not (c.centred and near and steady) or skipped:
                continue
            ask = self.asker(device) if self.asker is not None else None
            if ask is None or self._busy(device, ask):
                return
            phone.pending, phone.last_asked = Pending(c, session, world, wall), wall
            distance = "?" if c.distance_m is None else f"{c.distance_m:.1f} m"
            logger.info("Asked %s about an object it is not sure of (guess %r, %s)", device, c.guess, distance)
            lang = getattr(ask, "turn_lang", "en")
            line = GUESS_LINE if c.guess else ASK_LINE
            ask.say(line.get(lang, line["en"]).format(guess=c.guess), lang)
            await _send(ask, {"type": "object_unknown", "box": [round(v, 1) for v in c.box], "guess": c.guess})
            return

    def _same_within(self) -> float:
        """A candidate in the previous check is the same one if that check is at most this old (three checks)."""
        return 3.0 / min(self.options.check_hz, GUIDING_CHECK_HZ)

    def _busy(self, device: str, session: Any) -> bool:
        return bool(getattr(session, "answering", False)) or self.guiding(device) or self.others_pending(device)

    # --- the Ask tools -----------------------------------------------------------------------

    def pending(self, device: str) -> bool:
        """Basir asked what an object is and the user has not answered yet."""
        phone = self.phones.get(device)
        return phone is not None and phone.pending is not None

    def _to_name(self, phone: PhoneTeach) -> tuple[Candidate, str, str | None] | None:
        """The object the user is naming: the one Basir asked about, else the most central fresh candidate."""
        if phone.pending is not None:
            p = phone.pending
            return p.candidate, p.session, p.world
        if time.time() - phone.latest_wall > FRESH_S or not phone.candidates:
            return None
        c = min(phone.candidates, key=lambda c: _off_centre(c.box, phone.latest_size))
        return c, phone.latest_session, phone.latest_world

    async def name_object(self, device: str, name: str, name_en: str = "") -> TeachAnswer:
        phone = self.phones.get(device)
        if phone is None:
            return TeachAnswer("no_camera", "The camera is not streaming. Ask the user to start the camera first.")
        found = self._to_name(phone)
        if found is None:
            return TeachAnswer(
                "no_object",
                "No unfamiliar object is in the middle of the view."
                " Ask the user to hold the camera on it and try again.",
            )
        c, session, world = found
        label = bare_label(name_en or name)[:60]  # "my bed" is kept as the name; "bed" is what a search matches
        obj = await self.store.add_taught_object(
            phone.root,
            session,
            device,
            world or session,
            label,
            name,
            c.xyz if world is not None else None,
            c.box,
            time.time(),
            c.look,
            c.crop,
        )
        phone.looks = None
        phone.candidates = [x for x in phone.candidates if x is not c]
        if phone.pending is not None and phone.pending.candidate is c:
            phone.pending = None
        return TeachAnswer(
            "named", f"Remembered the {name} for this session; 'where is the {name}?' will find it.", [_card(obj)]
        )

    async def skip(self, device: str) -> TeachAnswer:
        phone = self.phones.get(device)
        if phone is None or phone.pending is None:
            return TeachAnswer("nothing", "There was no object to skip.")
        phone.skipped = [*phone.skipped[-49:], phone.pending.candidate.look]
        phone.pending = None
        return TeachAnswer("skipped", "Fine: Basir will not ask about this object again in this session.")

    async def what_is_this(self, device: str) -> TeachAnswer:
        """The object in the middle of the view: a taught one, a catalogue noun, or "not sure" (then ask)."""
        phone = self.phones.get(device)
        if phone is None or time.time() - phone.latest_wall > FRESH_S:
            return TeachAnswer("no_camera", "The camera is not streaming right now, so nothing can be seen.")
        size = phone.latest_size
        await self._looks(phone)
        middle = [(label, box, score) for label, box, score in phone.named if _off_centre(box, size) < 0.3]
        if middle:
            label, _, score = min(middle, key=lambda n: _off_centre(n[1], size))
            sure = "quite sure" if score >= 0.4 else "fairly sure"
            return TeachAnswer("named", f"It looks like a {label} ({sure}).", [{"name": label}])
        if phone.candidates:
            c = min(phone.candidates, key=lambda c: _off_centre(c.box, size))
            phone.pending = Pending(c, phone.latest_session, phone.latest_world, time.time())
            guess = f" Maybe a {c.guess}, but not sure." if c.guess else ""
            return TeachAnswer(
                "unsure", f"Not sure what it is.{guess} Ask the user what it is, then call name_object with the answer."
            )
        return TeachAnswer("nothing", "Nothing stands out in the middle of the view.")

    # --- the Console and the end of a session ------------------------------------------------

    def removed(self, object_id: str) -> None:
        """The Console removed an object: forget its looks."""
        for phone in self.phones.values():
            if object_id in phone.objects or phone.looks is not None:
                phone.objects.pop(object_id, None)
                phone.looks = None

    def forget_phone(self, device: str, root: str | None = None) -> None:
        phone = self.phones.get(device)
        if phone is not None and (root is None or phone.root == root):
            del self.phones[device]

    async def close(self) -> None:
        for task in list(self._tasks):
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)


def unsure_boxes(
    boxes: list[dict[str, Any]], width: int, height: int, objectness: float, min_score: float
) -> list[dict[str, Any]]:
    """Boxes that are clearly a thing but no catalogue noun fits: not a person or hand, not tiny, not a wall, and
    not mostly inside a box that is named."""
    named = [b for b in boxes if b["score"] >= min_score and b["label"] not in IGNORED]
    out = []
    for b in boxes:
        x0, y0, x1, y1 = b["box"]
        area = (x1 - x0) * (y1 - y0) / max(width * height, 1)
        if b["objectness"] < objectness or b["score"] >= min_score or not MIN_AREA <= area <= MAX_AREA:
            continue
        if b["label"] in IGNORED and b["score"] >= IGNORE_SCORE:
            continue
        if any(_iou(b["box"], n["box"]) >= 0.5 for n in named):
            continue
        out.append(b)
    return out


def crop_jpeg(image: np.ndarray, box: list[float]) -> bytes:
    h, w = image.shape[:2]
    x0, y0, x1, y1 = box
    px, py = (x1 - x0) * CROP_PAD, (y1 - y0) * CROP_PAD
    a, b = max(0, int(x0 - px)), max(0, int(y0 - py))
    c, d = min(w, int(x1 + px) + 1), min(h, int(y1 + py) + 1)
    ok, jpeg = cv2.imencode(".jpg", image[b:d, a:c], [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise ValueError("could not encode the crop")
    return jpeg.tobytes()


def _best(look: np.ndarray, gallery: list[tuple[str, np.ndarray]]) -> tuple[str | None, float]:
    best, sim = None, -1.0
    for oid, kept in gallery:
        s = float(np.dot(kept, look))
        if s > sim:
            best, sim = oid, s
    return best, sim


def _iou(a: list[float], b: list[float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _off_centre(box: list[float] | tuple[float, ...], size: tuple[int, int]) -> float:
    """How far the box centre is from the middle of the frame, as a share of the frame's half-diagonal."""
    w, h = max(size[0], 1), max(size[1], 1)
    cx, cy = (box[0] + box[2]) / 2 / w - 0.5, (box[1] + box[3]) / 2 / h - 0.5
    return float(np.hypot(cx, cy) / np.hypot(0.5, 0.5))


def _card(obj: CatalogueObject) -> dict[str, Any]:
    return {"name": obj.name or obj.label, "label": obj.label}


async def _send(session: Any, event: dict[str, Any]) -> None:
    try:
        await session.send(event)
    except Exception as e:  # the phone went away mid-send
        logger.debug("Sending %s failed: %s", event.get("type"), e)
