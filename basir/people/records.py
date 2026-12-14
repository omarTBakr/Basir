"""People (docs/41): the constants, spoken lines, in-memory records and helper functions `PeopleService`
(basir/people/service.py) uses. Split out of service.py; service.py re-exports what other modules import."""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
from typing import Any

import cv2
import numpy as np

from basir.memory.store import Person
from basir.people.faces import Face

logger = logging.getLogger("basir.people")


UNKNOWN_GAP_S = 1.5  # an unknown face out of view this long starts its in-view time again
UNKNOWN_FORGET_S = 60.0  # a cluster not seen this long is dropped (unless the user said to skip it)
ASK_MIN_FACE_PX = 60  # only a near face (the person you are with) makes Basir ask
PENDING_S = 60.0  # an unanswered "who is it?" lapses after this long
FRESH_FACE_S = 4.0  # introduce_person takes a face seen this recently
ADD_FACE_EVERY_S = 5.0  # another view of a known face is offered to the store at most this often
MAX_SKIPPED = 50

ENROL_MIN_FACE_PX = 80  # the owner's face is close to the front camera
ENROL_FACES = 6  # faces kept of the owner
ENROL_MIN = 3  # fewer than this: learning failed
ENROL_SAME_VIEW = 0.95

ASK_LINE = {"en": "I don't know this person. Who is it?", "ar": "لا أعرف هذا الشخص. من هو؟"}
SEEN_LINE = {"en": "{who} is in front of you.", "ar": "{who} أمامك."}
SEEN_FRONT_LINE = {"en": "{who} is next to you.", "ar": "{who} بجانبك."}  # the front camera faces the holder
ENROL_START_LINE = {
    "en": "Hold the phone in front of your face for a few seconds, so I learn it is you.",
    "ar": "امسك الهاتف أمام وجهك لبضع ثوانٍ حتى أتعرف عليك.",
}
ENROL_DONE_LINE = {"en": "Done. I will know it is you.", "ar": "تم. سأعرف أنك أنت."}
OWNER_LINE = {"en": "I can see you.", "ar": "أراك."}  # after a flip to the front camera, once (2026-12-14)
# docs/45: what to call the owner, asked once after the face is learnt (or when an unnamed owner is next seen)
OWNER_NAMED_LINE = {"en": "I can see you, {name}.", "ar": "أراك يا {name}."}
ASK_NAME_LINE = {"en": "What should I call you?", "ar": "بماذا أناديك؟"}
NAME_PENDING_S = 60.0  # an unanswered "what should I call you?" lapses after this long
NAME_ASK_EVERY_S = 24 * 3600.0  # an owner who did not answer is asked again at most once a day
OWNER_NAME_MAX = 60
STATS_EVERY_S = 10.0  # a summary of the face checks of each phone goes to the log this often
DARK_MEAN = 8.0  # a front frame darker than this on average is a camera that gives nothing (logged)
LIVE_S = 3.0  # the People tab and the phone's People sheet show faces from checks this recent

ENROL_FAILED_LINE = {
    "en": "I could not see your face clearly. Try again from Settings.",
    "ar": "لم أرَ وجهك بوضوح. حاول مرة أخرى من الإعدادات.",
}


def who(person: Person, lang: str) -> str:
    """'Your brother Ahmed' / 'أحمد، أخوك' / 'Ahmed'."""
    if not person.relation:
        return person.name
    if lang == "ar":
        return f"{person.name}، {person.relation}،"
    return f"Your {person.relation} {person.name}"


@dataclass
class Unknown:
    """A face Basir does not know, seen in this session (memory only)."""

    embedding: np.ndarray
    first: float  # start of the current time in view
    last: float
    face: Face
    jpeg: bytes  # the frame of `face`, for the thumbnail if it is introduced
    asked: bool = False
    skipped: bool = False

    def add(self, face: Face, jpeg: bytes, wall: float) -> None:
        if wall - self.last > UNKNOWN_GAP_S:
            self.first = wall
        self.last = wall
        mean = self.embedding + face.embedding
        self.embedding = (mean / max(float(np.linalg.norm(mean)), 1e-12)).astype(np.float32)
        if face.area >= self.face.area * 0.8 or wall - self.last > 1.0:
            self.face, self.jpeg = face, jpeg


@dataclass
class InFrame:
    face: Face
    person_id: str | None
    similarity: float


@dataclass
class PhonePeople:
    root: str
    gallery: list[tuple[str, np.ndarray]] | None = None  # (person id, face) of this session; None = reload
    people: dict[str, Person] = field(default_factory=dict)
    unknown: list[Unknown] = field(default_factory=list)
    pending: Unknown | None = None  # the face Basir asked about
    pending_at: float = 0.0
    visible: dict[str, float] = field(default_factory=dict)  # person id -> last time in view
    faces_added: dict[str, float] = field(default_factory=dict)
    latest: list[InFrame] = field(default_factory=list)
    latest_wall: float = 0.0
    latest_jpeg: bytes = b""
    last_check: float = 0.0
    checking: bool = False
    # docs/42: the front camera's own latest check
    front_latest: list[InFrame] = field(default_factory=list)
    front_wall: float = 0.0
    front_jpeg: bytes = b""
    front_last_check: float = 0.0
    front_checking: bool = False
    # 2026-12-14: the owner is shown ("You"), never matched, asked about or announced
    owner_back: list[Face] = field(default_factory=list)
    owner_front: list[Face] = field(default_factory=list)
    stats: dict[str, int] = field(default_factory=dict)  # face checks since the last log summary
    stats_since: float = 0.0


@dataclass
class Enrolment:
    """Learning the phone owner's face from the front camera (docs/42)."""

    started: float
    faces: list[np.ndarray] = field(default_factory=list)
    thumb: bytes | None = None
    best_area: float = 0.0


@dataclass
class PeopleOptions:
    match: float = 0.40
    check_hz: float = 2.0
    ask_after_s: float = 3.0
    announce_cooldown_s: float = 120.0

    @staticmethod
    def from_settings(settings: Any) -> PeopleOptions:
        return PeopleOptions(
            settings.face_match,
            settings.people_check_hz,
            settings.people_ask_after_s,
            settings.people_announce_cooldown_s,
        )


@dataclass(frozen=True)
class PeopleAnswer:
    """What a people tool hands back to the LLM (status, message and the people it is about)."""

    status: str
    message: str
    people: list[dict[str, Any]] = field(default_factory=list)


def _fresh(phone: PhonePeople, now: float) -> list[tuple[InFrame, bytes]]:
    """Faces of both cameras' latest checks, when recent, with their frames."""
    out: list[tuple[InFrame, bytes]] = []
    if now - phone.latest_wall <= FRESH_FACE_S:
        out += [(i, phone.latest_jpeg) for i in phone.latest]
    if now - phone.front_wall <= FRESH_FACE_S:
        out += [(i, phone.front_jpeg) for i in phone.front_latest]
    return out


def best_match(embedding: np.ndarray, gallery: list[tuple[str, np.ndarray]]) -> tuple[str | None, float]:
    """The person whose kept face is most like `embedding`, and that cosine; (None, -1) for an empty gallery."""
    best, sim = None, -1.0
    for pid, face in gallery:
        s = float(np.dot(face, embedding))
        if s > sim:
            best, sim = pid, s
    return best, sim


FACE_WIDTH_M = 0.16  # an adult face's box across (SCRFD), for its distance without depth


def position(frame: Any, face: Face) -> list[float] | None:
    """The face's point in the frame's world (depth at its centre, pose, intrinsics), or None. Without depth (the
    front camera, docs/43), the distance comes from the face's size."""
    xyz = position_at(frame, face.center)[0]
    if xyz is not None:
        return xyz
    header = getattr(frame, "header", None)
    k = getattr(header, "intrinsics", None)
    if header is None or header.pose is None or not k or "fx" not in k:
        return None
    width = face.box[2] - face.box[0]
    if width < 8:
        return None
    z = k["fx"] * FACE_WIDTH_M / width
    u, v = face.center
    camera = np.array([(u - k["cx"]) / k["fx"] * z, (v - k["cy"]) / k["fy"] * z, z, 1.0])
    world = np.asarray(header.pose, dtype=np.float64).reshape(4, 4) @ camera
    return [float(world[0]), float(world[1]), float(world[2])]


def position_at(frame: Any, pixel: tuple[float, float]) -> tuple[list[float] | None, float | None]:
    """The world point at `pixel` (median depth of a small patch there, the pose and intrinsics) and its distance
    from the camera in metres; (None, None) without depth, (None, distance) without a pose."""
    header = getattr(frame, "header", None)
    if header is None or getattr(frame, "depth", None) is None or not header.depth:
        return None, None
    from basir.api.rgbd import decode_depth

    try:
        depth = decode_depth(frame.depth, header)
    except ValueError:
        return None, None
    width, height = _size(frame)
    if not width or not height:
        return None, None
    u, v = pixel
    du, dv = int(u * depth.shape[1] / width), int(v * depth.shape[0] / height)
    patch = depth[max(0, dv - 2) : dv + 3, max(0, du - 2) : du + 3]
    readings = patch[patch > 0]
    if not readings.size:
        return None, None
    z = float(np.median(readings))
    k = header.intrinsics
    if header.pose is None or k is None:
        return None, z
    camera = np.array([(u - k["cx"]) / k["fx"] * z, (v - k["cy"]) / k["fy"] * z, z, 1.0])
    world = np.asarray(header.pose, dtype=np.float64).reshape(4, 4) @ camera
    return [float(world[0]), float(world[1]), float(world[2])], float(np.linalg.norm(camera[:3]))


def _size(frame: Any) -> tuple[int, int]:
    k = getattr(getattr(frame, "header", None), "intrinsics", None) or {}
    if k.get("width") and k.get("height"):
        return int(k["width"]), int(k["height"])
    import cv2

    image = cv2.imdecode(np.frombuffer(frame.jpeg, np.uint8), cv2.IMREAD_REDUCED_GRAYSCALE_2)
    return (image.shape[1] * 2, image.shape[0] * 2) if image is not None else (0, 0)


def _dark(jpeg: bytes) -> bool:
    """A frame that is (almost) black: a front camera the phone did not really open."""
    grey = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_REDUCED_GRAYSCALE_8)
    return grey is not None and float(grey.mean()) < DARK_MEAN


def _norm(name: str) -> str:
    return " ".join(name.lower().replace("ـ", "").split())


def _card(person: Person) -> dict[str, Any]:
    """What the LLM reads about a person."""
    card: dict[str, Any] = {"name": person.name}
    if person.relation:
        card["relation"] = person.relation
    if person.notes:
        card["notes"] = person.notes
    return card


async def _send(session: Any, event: dict[str, Any]) -> None:
    try:
        await session.send(event)
    except Exception as e:  # the phone went away mid-send
        logger.debug("Sending %s failed: %s", event.get("type"), e)
