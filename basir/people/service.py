"""People in one phone session (docs/41): who is in view, introductions, and what Basir says about them.

    every geometry frame (`offer`) → at most PEOPLE_CHECK_HZ per phone, one check at a time:
      faces in the frame (GPU worker, `LIVE`) → each compared with that session's people (cosine ≥ FACE_MATCH)
        known   → last seen (+ position from depth and pose); "Ahmed is in front of you" once per appearance
        unknown → a cluster in memory only; one in view for PEOPLE_ASK_AFTER_S → "I don't know this person.
                  Who is it?" once (never while an answer is spoken or guidance runs)
      → `{"type": "people", "faces": [...]}` to the phone's Ask socket (name tags over the faces)

The Ask tools (`basir.ask.tools.PEOPLE_TOOLS`) call `introduce`, `update`, `who_is_here`, `find`, `forget` and
`skip`. Everything is kept per phone session root; `forget_phone` drops the in-memory state when it ends.

docs/42: the phone may also send its front (selfie) camera (`offer_front`): faces only, never mapped or remembered,
with the same matching ("Ahmed is next to you"). The phone owner's face, learnt once from the front camera
(`enrol_start` → `enrol frames` → `enrol_done`) and kept across sessions, is dropped from both cameras: Basir never
asks about or announces the person holding the phone.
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
from basir.memory.store import Person, session_root
from basir.people.faces import Face, face_thumbnail
from basir.spatial.directions import CurrentPose, directions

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


class PeopleService:
    def __init__(
        self,
        store: Any,
        perception: Any,
        options: PeopleOptions | None = None,
        asker: Callable[[str], Any] | None = None,
        poses: Any = None,
        guiding: Callable[[str], bool] | None = None,
    ) -> None:
        self.store = store
        self.perception = perception
        self.options = options or PeopleOptions()
        self.asker = asker  # device -> its open AskSession (announcements, questions, name tags), or None
        self.poses = poses  # IngestState: current_pose(device), for directions to a person
        self.guiding = guiding or (lambda device: False)
        self.phones: dict[str, PhonePeople] = {}
        self.others_pending: Callable[[str], bool] = lambda device: False  # docs/42: Basir asked about an object
        self.owner_faces: dict[str, list[np.ndarray]] = {}  # device -> the owner's faces (loaded once)
        self.enrolling: dict[str, Enrolment] = {}
        self.greet: set[str] = set()  # phones just flipped to the front camera: say "I can see you" once
        self.facing: dict[str, str] = {}  # device -> the camera it streams ("back" | "front")
        self.owner_names: dict[str, dict[str, Any] | None] = {}  # device -> store.owner(device), loaded once
        self.naming: dict[str, float] = {}  # device -> when Basir asked the owner's name (unanswered)
        self.enabled = True
        self.errors = 0
        self._tasks: set[asyncio.Task[None]] = set()

    # --- frames --------------------------------------------------------------------------

    def offer(self, device: str, session: str, frame: Any, world: str | None = None) -> bool:
        """A frame with whatever geometry it has; checked for faces when it is time (never blocks)."""
        if not self.enabled:
            return False
        root = session_root(session)
        phone = self._phone(device, root)
        wall = float(getattr(frame, "received_wall", time.time()))
        if phone.checking or wall - phone.last_check < 1.0 / self.options.check_hz:
            return False
        phone.checking, phone.last_check = True, wall
        task = asyncio.get_running_loop().create_task(self._check(device, phone, frame, world, wall, "back"))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return True

    def offer_front(self, device: str, session: str, frame: Any) -> bool:
        """A front-camera frame (docs/42): faces only; with a pose from ingest (docs/43), faces get a place too. While
        learning the owner, it is for that."""
        if not self.enabled:
            return False
        phone = self._phone(device, session_root(session))
        wall = float(getattr(frame, "received_wall", time.time()))
        enrol = bool(getattr(frame.header, "enrol", False)) and device in self.enrolling
        if phone.front_checking or (not enrol and wall - phone.front_last_check < 1.0 / self.options.check_hz):
            return False
        phone.front_checking, phone.front_last_check = True, wall
        world = getattr(frame.header, "world", None)  # set with a pose by ingest (docs/43)
        task = asyncio.get_running_loop().create_task(self._check(device, phone, frame, world, wall, "front"))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return True

    def _phone(self, device: str, root: str) -> PhonePeople:
        phone = self.phones.get(device)
        if phone is None or phone.root != root:
            phone = self.phones[device] = PhonePeople(root)
        return phone

    async def _check(
        self, device: str, phone: PhonePeople, frame: Any, world: str | None, wall: float, camera: str
    ) -> None:
        try:
            token = WORKER_CALLER.set(LIVE)
            try:
                faces = await self.perception.faces(frame.jpeg)
            finally:
                WORKER_CALLER.reset(token)
            dark = camera == "front" and not faces and await asyncio.to_thread(_dark, frame.jpeg)
            if camera == "front" and device in self.enrolling and getattr(frame.header, "enrol", False):
                await asyncio.to_thread(self._enrol_faces, self.enrolling[device], faces, frame.jpeg)
            else:
                await self.see(device, phone, faces, frame, world, wall, camera)
            self._count(device, phone, camera, wall, dark)
        except Exception as e:
            self.errors += 1
            if self.errors in (1, 10, 100, 1000):
                logger.warning("Checking faces from %s failed (%d so far): %r", device, self.errors, e)
        finally:
            if camera == "front":
                phone.front_checking = False
            else:
                phone.checking = False

    async def see(
        self,
        device: str,
        phone: PhonePeople,
        faces: list[Face],
        frame: Any,
        world: str | None,
        wall: float,
        camera: str = "back",
    ) -> list[InFrame]:
        """Match the faces of one frame and act on them (also called by tests, without the worker)."""
        gallery = await self._gallery(phone)
        owner = await self._owner(device)
        seen: list[InFrame] = []
        owners: list[Face] = []
        for face in faces:
            if owner and max(float(np.dot(o, face.embedding)) for o in owner) >= self.options.match:
                owners.append(face)  # the person holding the phone (docs/42): shown as "You", nothing else
                continue
            pid, sim = best_match(face.embedding, gallery)
            seen.append(InFrame(face, pid if sim >= self.options.match else None, sim))
        if camera == "front":
            phone.front_latest, phone.front_wall, phone.front_jpeg, phone.owner_front = seen, wall, frame.jpeg, owners
        else:
            phone.latest, phone.latest_wall, phone.latest_jpeg, phone.owner_back = seen, wall, frame.jpeg, owners
        if camera == "front" and owners and (device in self.greet or await self._should_ask_name(device, wall)):
            await self._greet_owner(device, wall)
        for item in seen:
            if item.person_id is not None:
                await self._known(device, phone, item, frame, world, wall, camera)
            else:
                self._unknown(phone, item.face, frame.jpeg, wall)
        phone.unknown = [u for u in phone.unknown if u.skipped or wall - u.last < UNKNOWN_FORGET_S]
        if phone.pending is not None and wall - phone.pending_at > PENDING_S:
            phone.pending = None
        await self._maybe_ask(device, phone, wall)
        await self._tags(device, phone, frame, camera)
        return seen

    async def _gallery(self, phone: PhonePeople) -> list[tuple[str, np.ndarray]]:
        if phone.gallery is None:
            phone.gallery = await self.store.person_faces(phone.root)
            phone.people = {p.id: p for p in await self.store.people(phone.root)}
        return phone.gallery

    async def _known(
        self,
        device: str,
        phone: PhonePeople,
        item: InFrame,
        frame: Any,
        world: str | None,
        wall: float,
        camera: str = "back",
    ) -> None:
        pid = item.person_id
        assert pid is not None
        xyz = position(frame, item.face)
        await self.store.saw_person(pid, wall, world if xyz is not None else None, xyz)
        if item.similarity < 0.9 and wall - phone.faces_added.get(pid, 0.0) > ADD_FACE_EVERY_S:
            phone.faces_added[pid] = wall
            if await self.store.add_face(pid, item.face.embedding, wall):
                phone.gallery = None
        previous = phone.visible.get(pid)
        phone.visible[pid] = wall
        # in view a moment ago, or back after less than the cooldown: nothing to say (also when it is not said now
        # because Basir is busy: it is said only after they have been away a while again)
        if previous is not None and wall - previous < max(UNKNOWN_GAP_S, self.options.announce_cooldown_s):
            return
        person = phone.people.get(pid) or await self.store.get_person(pid)
        session = self._ask_session(device)
        if person is None or session is None or self._busy(device, session):
            return
        lang = getattr(session, "turn_lang", "en")
        line = SEEN_FRONT_LINE if camera == "front" else SEEN_LINE
        session.say(line.get(lang, line["en"]).format(who=who(person, lang)), lang)
        await _send(session, {"type": "person_seen", "id": pid, "name": person.name, "relation": person.relation})

    def _unknown(self, phone: PhonePeople, face: Face, jpeg: bytes, wall: float) -> None:
        best, sim = None, -1.0
        for u in phone.unknown:
            s = float(np.dot(u.embedding, face.embedding))
            if s > sim:
                best, sim = u, s
        if best is not None and sim >= self.options.match:
            best.add(face, jpeg, wall)
        else:
            phone.unknown.append(Unknown(face.embedding.copy(), wall, wall, face, jpeg))

    async def _maybe_ask(self, device: str, phone: PhonePeople, wall: float) -> None:
        if self.options.ask_after_s <= 0 or phone.pending is not None:
            return
        for u in phone.unknown:
            near = min(u.face.box[2] - u.face.box[0], u.face.box[3] - u.face.box[1]) >= ASK_MIN_FACE_PX
            steady = u.last == wall and wall - u.first >= self.options.ask_after_s
            if u.asked or u.skipped or not near or not steady:
                continue
            session = self._ask_session(device)
            if session is None or self._busy(device, session):
                return
            u.asked = True
            phone.pending, phone.pending_at = u, wall
            lang = getattr(session, "turn_lang", "en")
            session.say(ASK_LINE.get(lang, ASK_LINE["en"]), lang)
            await _send(session, {"type": "person_unknown", "box": list(u.face.box)})
            return

    async def _tags(self, device: str, phone: PhonePeople, frame: Any, camera: str = "back") -> None:
        session = self._ask_session(device)
        if session is None:
            return
        tags: list[dict[str, Any]] = []
        for item in phone.front_latest if camera == "front" else phone.latest:
            person = phone.people.get(item.person_id or "")
            tags.append({"box": [round(v, 1) for v in item.face.box], "name": person.name if person else None})
        for face in phone.owner_front if camera == "front" else phone.owner_back:
            tags.append({"box": [round(v, 1) for v in face.box], "name": None, "owner": True})
        size = _size(frame)
        await _send(session, {"type": "people", "camera": camera, "faces": tags, "width": size[0], "height": size[1]})

    def _ask_session(self, device: str) -> Any:
        return self.asker(device) if self.asker is not None else None

    def _busy(self, device: str, session: Any) -> bool:
        return (
            bool(getattr(session, "answering", False))
            or self.guiding(device)
            or self.others_pending(device)
            or device in self.enrolling
        )

    def _count(self, device: str, phone: PhonePeople, camera: str, wall: float, dark: bool) -> None:
        """Face checks of one phone, summed and logged every STATS_EVERY_S (nothing logged when idle)."""
        stats = phone.stats
        if not stats:
            phone.stats_since = wall
        latest = phone.front_latest if camera == "front" else phone.latest
        owners = phone.owner_front if camera == "front" else phone.owner_back
        stats[f"checks_{camera}"] = stats.get(f"checks_{camera}", 0) + 1
        stats["known"] = stats.get("known", 0) + sum(1 for i in latest if i.person_id is not None)
        stats["unknown"] = stats.get("unknown", 0) + sum(1 for i in latest if i.person_id is None)
        stats["owner"] = stats.get("owner", 0) + len(owners)
        stats["dark"] = stats.get("dark", 0) + int(dark)
        if wall - phone.stats_since < STATS_EVERY_S:
            return
        logger.info(
            "Faces on %s, last %.0f s: %d back + %d front checks; faces seen: %d known, %d unknown, %d owner",
            device,
            wall - phone.stats_since,
            stats.get("checks_back", 0),
            stats.get("checks_front", 0),
            stats["known"],
            stats["unknown"],
            stats["owner"],
        )
        if stats["dark"]:
            logger.warning(
                "%s: %d of %d front-camera frames were black: the front camera gives no picture",
                device,
                stats["dark"],
                stats.get("checks_front", 0),
            )
        phone.stats = {}

    # --- the camera in use (docs/43, 2026-12-14) --------------------------------------------------

    def flipped(self, device: str, facing: str, look: bool = False) -> None:
        """The phone now streams its `facing` camera; on the front one Basir says once that it sees the owner. A short
        `look` (learning the owner's face from the back camera) is not a flip: no greeting."""
        self.facing[device] = facing
        if look:
            return
        if facing == "front":
            self.greet.add(device)
        else:
            self.greet.discard(device)

    async def _greet_owner(self, device: str, now: float) -> None:
        """The owner is on the front camera: after a flip say once that Basir sees them (by name when known), and
        ask an unnamed owner what to call them (docs/45)."""
        session = self._ask_session(device)
        if session is None or self._busy(device, session):
            return  # said at a later front frame
        greet = device in self.greet
        self.greet.discard(device)
        lang = getattr(session, "turn_lang", "en")
        name = await self.owner_name(device)
        ask = name is None and await self._should_ask_name(device, now)
        lines = []
        if greet:
            logger.info("%s flipped to the front camera and sees its owner: saying so once", device)
            line = OWNER_NAMED_LINE if name else OWNER_LINE
            lines.append(line.get(lang, line["en"]).format(name=name))
        if ask:
            lines.append(ASK_NAME_LINE.get(lang, ASK_NAME_LINE["en"]))
            await self._asked_name(device, now)
        if lines:
            session.say(" ".join(lines), lang)
        if greet:
            await _send(session, {"type": "owner_seen", "name": name})

    # --- the owner's name (docs/45) ----------------------------------------------------------------

    async def _owner_row(self, device: str) -> dict[str, Any] | None:
        if device not in self.owner_names:
            fetch = getattr(self.store, "owner", None)
            self.owner_names[device] = await fetch(device) if fetch is not None else None
        return self.owner_names[device]

    async def owner_name(self, device: str) -> str | None:
        """What to call the owner of `device`, or None (not told yet, or no face learnt)."""
        row = await self._owner_row(device)
        return (row or {}).get("name") or None

    async def _should_ask_name(self, device: str, now: float) -> bool:
        """An owner whose face is learnt but not their name, not asked within a day, no question open."""
        if self.name_pending(device):
            return False
        row = await self._owner_row(device)
        if row is None or row.get("name"):
            return False
        asked = row.get("name_asked")
        return asked is None or now - float(asked) >= NAME_ASK_EVERY_S

    async def _asked_name(self, device: str, now: float | None = None) -> None:
        now = time.time() if now is None else now
        self.naming[device] = now
        row = await self._owner_row(device)
        if row is not None:
            row["name_asked"] = now
        mark = getattr(self.store, "owner_name_asked", None)
        if mark is not None:
            await mark(device)
        logger.info("Asked the owner of %s what to call them", device)

    def name_pending(self, device: str) -> bool:
        """Basir asked the owner's name and they have not answered yet (the question gets a hint)."""
        asked = self.naming.get(device)
        if asked is not None and time.time() - asked > NAME_PENDING_S:
            self.naming.pop(device, None)
            asked = None
        return asked is not None

    async def owner_profile(self, device: str) -> tuple[bool, str | None]:
        """(the owner's face is learnt, their name): what the Ask prompt says about who is using the phone."""
        return await self.owner_known(device), await self.owner_name(device)

    async def set_owner_name(self, device: str, name: str) -> PeopleAnswer:
        """remember_my_name: what to call the owner, kept across sessions."""
        name = " ".join(name.split())[:OWNER_NAME_MAX]
        if not name:
            return PeopleAnswer("error", "No name was given. Ask the user what to call them.")
        if not await self.owner_known(device):
            return PeopleAnswer(
                "no_owner",
                "The owner's face is not learnt yet, so the name cannot be kept with it. Tell the user to tap"
                " 'Learn my face' in the People sheet first; you can still call them by this name now.",
            )
        saved = await self.store.set_owner_name(device, name)
        if not saved:
            return PeopleAnswer("no_owner", "The owner's face is not learnt yet. Ask the user to learn it first.")
        row = await self._owner_row(device)
        self.owner_names[device] = {**(row or {}), "name": name}
        self.naming.pop(device, None)
        logger.info("The owner of %s is called %s now", device, name)
        return PeopleAnswer("remembered", f"Remembered: the user is called {name}, in every session.")

    # --- what is in view now: the phone's People sheet and the Console's People tab -------------------

    def live(self, device: str, now: float | None = None) -> dict[str, Any]:
        """Faces in view now, per camera: {camera, facing, checked, faces: [{camera, index, box, kind, name, id}]}."""
        now = time.time() if now is None else now
        phone = self.phones.get(device)
        out: dict[str, Any] = {
            "device": device,
            "facing": self.facing.get(device, "back"),
            "faces": [],
            "checked": None,
        }
        if phone is None:
            return out
        checked = max(phone.latest_wall, phone.front_wall)
        out["checked"] = checked or None
        for camera, wall, latest, owners in (
            ("back", phone.latest_wall, phone.latest, phone.owner_back),
            ("front", phone.front_wall, phone.front_latest, phone.owner_front),
        ):
            if now - wall > LIVE_S:
                continue
            for index, item in enumerate(latest):
                person = phone.people.get(item.person_id or "")
                out["faces"].append(
                    {
                        "camera": camera,
                        "index": index,
                        "box": [round(v, 1) for v in item.face.box],
                        "kind": "known" if person else "unknown",
                        "name": person.name if person else None,
                        "id": person.id if person else None,
                    }
                )
            for index, face in enumerate(owners):
                out["faces"].append(
                    {
                        "camera": camera,
                        "index": len(latest) + index,
                        "box": [round(v, 1) for v in face.box],
                        "kind": "owner",
                        "name": None,
                        "id": None,
                    }
                )
        return out

    def live_crop(self, device: str, camera: str, index: int) -> bytes | None:
        """A thumbnail of one face of `live()` (index as given there), from the frame it was found in."""
        phone = self.phones.get(device)
        if phone is None:
            return None
        latest, owners, jpeg = (
            (phone.front_latest, phone.owner_front, phone.front_jpeg)
            if camera == "front"
            else (phone.latest, phone.owner_back, phone.latest_jpeg)
        )
        boxes = [i.face.box for i in latest] + [f.box for f in owners]
        if not jpeg or not 0 <= index < len(boxes):
            return None
        return face_thumbnail(jpeg, boxes[index])

    async def session_people(self, device: str, root: str | None) -> list[dict[str, Any]]:
        """This phone session's people for the phone's People sheet: id, name, relation, last seen, in view now."""
        phone = self.phones.get(device)
        root = phone.root if phone is not None else root
        if root is None:
            return []
        now = time.time()
        in_view = {f["id"] for f in self.live(device, now)["faces"] if f["id"]}
        out = []
        for person in await self.store.people(root):
            out.append(
                {
                    "id": person.id,
                    "name": person.name,
                    "relation": person.relation,
                    "seen_s": None if person.last_seen is None else round(now - person.last_seen),
                    "in_view": person.id in in_view,
                }
            )
        return out

    # --- the phone owner (docs/42) ---------------------------------------------------------------

    async def _owner(self, device: str) -> list[np.ndarray]:
        if device not in self.owner_faces:
            fetch = getattr(self.store, "owner_faces", None)
            self.owner_faces[device] = list(await fetch(device)) if fetch is not None else []
        return self.owner_faces[device]

    async def owner_known(self, device: str) -> bool:
        return bool(await self._owner(device))

    async def enrol_start(self, device: str) -> None:
        """Start learning the owner's face: the phone sends front frames marked `enrol` for a few seconds."""
        self.enrolling[device] = Enrolment(time.time())
        await self._say(device, ENROL_START_LINE)

    def _enrol_faces(self, enrolment: Enrolment, faces: list[Face], jpeg: bytes) -> None:
        near = [f for f in faces if min(f.box[2] - f.box[0], f.box[3] - f.box[1]) >= ENROL_MIN_FACE_PX]
        if not near:
            return
        face = max(near, key=lambda f: f.area)  # the holder is the biggest face on the front camera
        if len(enrolment.faces) >= ENROL_FACES:
            return
        if any(float(np.dot(k, face.embedding)) >= ENROL_SAME_VIEW for k in enrolment.faces):
            return
        if enrolment.faces and max(float(np.dot(k, face.embedding)) for k in enrolment.faces) < self.options.match:
            return  # someone else's face: the owner's views agree with each other
        enrolment.faces.append(face.embedding.copy())
        if face.area > enrolment.best_area:
            enrolment.best_area, enrolment.thumb = face.area, face_thumbnail(jpeg, face.box)

    async def enrol_done(self, device: str) -> tuple[bool, int]:
        """Keep the owner's face if enough clear views came in; (learnt, views)."""
        enrolment = self.enrolling.pop(device, None)
        if enrolment is None:
            return False, 0
        n = len(enrolment.faces)
        logger.info("Learning the owner's face of %s: %d distinct views (needs %d)", device, n, ENROL_MIN)
        if n < ENROL_MIN:
            await self._say(device, ENROL_FAILED_LINE)
            return False, n
        await self.store.set_owner(device, enrolment.faces, enrolment.thumb)
        self.owner_faces[device] = list(enrolment.faces)
        for phone in self.phones.values():  # the owner may have been an unknown face a moment ago
            phone.unknown = [
                u
                for u in phone.unknown
                if max(float(np.dot(o, u.embedding)) for o in enrolment.faces) < self.options.match
            ]
            if phone.pending is not None and phone.pending not in phone.unknown:
                phone.pending = None
        self.owner_names.pop(device, None)  # reloaded: learning the face again keeps the name
        if await self.owner_name(device) is None:
            session = self._ask_session(device)
            if session is not None:
                lang = getattr(session, "turn_lang", "en")
                done, ask = (
                    ENROL_DONE_LINE.get(lang, ENROL_DONE_LINE["en"]),
                    ASK_NAME_LINE.get(lang, ASK_NAME_LINE["en"]),
                )
                session.say(f"{done} {ask}", lang)
                await self._asked_name(device)
                return True, n
        await self._say(device, ENROL_DONE_LINE)
        return True, n

    async def forget_owner(self, device: str) -> bool:
        """Console: forget the owner's face of `device` (and their name)."""
        self.owner_faces.pop(device, None)
        self.owner_names.pop(device, None)
        self.naming.pop(device, None)
        return bool(await self.store.delete_owner(device))

    async def _say(self, device: str, line: dict[str, str]) -> None:
        session = self._ask_session(device)
        if session is None:
            return
        lang = getattr(session, "turn_lang", "en")
        session.say(line.get(lang, line["en"]), lang)

    # --- the Ask tools -----------------------------------------------------------------------

    def pending(self, device: str) -> bool:
        """Basir asked who someone is and the user has not answered yet (the question gets a hint)."""
        phone = self.phones.get(device)
        return phone is not None and phone.pending is not None

    def _face_to_introduce(self, phone: PhonePeople, box: list[float] | None = None) -> tuple[Face, bytes] | None:
        now = time.time()
        unknown = [(i, jpeg) for i, jpeg in _fresh(phone, now) if i.person_id is None]
        if box is not None:  # the Console named one face: the unknown face nearest that box
            if not unknown:
                return None
            chosen, jpeg = min(
                unknown, key=lambda pair: sum(abs(a - b) for a, b in zip(pair[0].face.box, box, strict=False))
            )
            return chosen.face, jpeg
        if phone.pending is not None and now - phone.pending.last <= PENDING_S:
            return phone.pending.face, phone.pending.jpeg
        if not unknown:
            return None
        biggest, jpeg = max(unknown, key=lambda pair: pair[0].face.area)
        return biggest.face, jpeg

    async def introduce(
        self, device: str, name: str, relation: str = "", notes: str = "", box: list[float] | None = None
    ) -> PeopleAnswer:
        phone = self.phones.get(device)
        if phone is None:
            return PeopleAnswer("no_face", "The camera is not streaming. Ask the user to start the camera first.")
        await self._gallery(phone)
        existing = self._by_name(phone, name)
        if existing is not None:
            person = await self.store.update_person(existing.id, relation=relation or None, notes=notes or None)
            phone.people[existing.id] = person or existing
            return PeopleAnswer(
                "updated", f"{name} was already introduced; the details were updated.", [_card(person or existing)]
            )
        found = self._face_to_introduce(phone, box)
        if found is None:
            return PeopleAnswer(
                "no_face", "No face is in view. Ask the user to point the camera at the person's face and try again."
            )
        face, jpeg = found
        thumb = await asyncio.to_thread(face_thumbnail, jpeg, face.box)
        person = await self.store.add_person(
            phone.root, device, name, face.embedding, time.time(), relation, notes, thumb
        )
        phone.people[person.id] = person
        phone.gallery = None
        phone.visible[person.id] = time.time()  # in view now: not announced right after being introduced
        if phone.pending is not None and phone.pending.face is face:
            phone.unknown = [u for u in phone.unknown if u is not phone.pending]
            phone.pending = None
        else:
            same = self.options.match
            phone.unknown = [u for u in phone.unknown if float(np.dot(u.embedding, face.embedding)) < same]
        missing = [w for w, v in (("relation", relation), ("notes", notes)) if not v]
        ask = f" Now ask, one at a time, for: {', '.join(missing)} (the user may say no)." if missing else ""
        return PeopleAnswer("introduced", f"Remembered {name}'s face for this session.{ask}", [_card(person)])

    async def update(
        self, device: str, name: str, relation: str | None = None, notes: str | None = None, new_name: str | None = None
    ) -> PeopleAnswer:
        phone = self.phones.get(device)
        if phone is None:
            return PeopleAnswer("not_found", "Nobody has been introduced in this session.")
        await self._gallery(phone)
        person = self._by_name(phone, name)
        if person is None:
            return PeopleAnswer("not_found", f"Nobody called {name} was introduced in this session.")
        if notes and person.notes and notes not in person.notes:
            notes = f"{person.notes}; {notes}"
        updated = await self.store.update_person(person.id, new_name or None, relation or None, notes or None)
        phone.people[person.id] = updated or person
        return PeopleAnswer("updated", f"Saved the details about {name}.", [_card(updated or person)])

    async def who_is_here(self, device: str) -> PeopleAnswer:
        phone = self.phones.get(device)
        now = time.time()
        if phone is None or now - max(phone.latest_wall, phone.front_wall) > FRESH_FACE_S:
            return PeopleAnswer("no_camera", "The camera is not streaming right now, so nobody can be seen.")
        await self._gallery(phone)
        fresh = [i for i, _ in _fresh(phone, now)]
        known = list({i.person_id: phone.people[i.person_id] for i in fresh if i.person_id in phone.people}.values())
        unknown = sum(1 for i in fresh if i.person_id is None)
        owner_in_view = (now - phone.front_wall <= FRESH_FACE_S and bool(phone.owner_front)) or (
            now - phone.latest_wall <= FRESH_FACE_S and bool(phone.owner_back)
        )
        if not known and not unknown and not owner_in_view:
            return PeopleAnswer("nobody", "No face is in view.")
        message = "In view: " + ", ".join(p.name for p in known) if known else "Nobody you introduced is in view."
        if owner_in_view:
            name = await self.owner_name(device)
            you = f"the user, {name}" if name else "the user (the phone's owner; you do not know their name yet)"
            message = f"{message} Also in view: {you}." if known else f"In view: {you}."
        if unknown:
            message += f" Also {unknown} face{'s' if unknown > 1 else ''} not introduced yet."
        return PeopleAnswer("people", message, [_card(p) for p in known])

    async def find(self, device: str, name: str) -> PeopleAnswer:
        phone = self.phones.get(device)
        if phone is None:
            return PeopleAnswer("not_found", "Nobody has been introduced in this session.")
        await self._gallery(phone)
        person = self._by_name(phone, name)
        if person is None:
            return PeopleAnswer("not_found", f"Nobody called {name} was introduced in this session.")
        person = await self.store.get_person(person.id) or person
        card = _card(person)
        if person.last_seen is None:
            return PeopleAnswer("not_seen", f"{person.name} has not been seen since the introduction.", [card])
        ago = time.time() - person.last_seen
        from basir.ask.tools import describe_age

        card["seen"] = describe_age(ago)
        in_view = ago < 2.0
        current: CurrentPose | None = self.poses.current_pose(device) if self.poses is not None else None
        if person.xyz is not None and current is not None and current.world == person.world:
            card["directions"] = directions(np.asarray(person.xyz), current.pose, current.up).text
        message = f"{person.name} is in view now." if in_view else f"{person.name} was last seen {describe_age(ago)}."
        return PeopleAnswer("found", message, [card])

    async def forget(self, device: str, name: str) -> PeopleAnswer:
        phone = self.phones.get(device)
        person = None
        if phone is not None:
            await self._gallery(phone)
            person = self._by_name(phone, name)
        if phone is None or person is None:
            return PeopleAnswer("not_found", f"Nobody called {name} was introduced in this session.")
        await self.forget_person(person.id)
        return PeopleAnswer("forgotten", f"Forgot {person.name}: their name and face are gone.")

    async def skip(self, device: str) -> PeopleAnswer:
        phone = self.phones.get(device)
        if phone is None or phone.pending is None:
            return PeopleAnswer("nothing", "There was no one to skip.")
        phone.pending.skipped = True
        phone.pending = None
        skipped = [u for u in phone.unknown if u.skipped]
        if len(skipped) > MAX_SKIPPED:
            phone.unknown.remove(skipped[0])
        return PeopleAnswer("skipped", "Fine: this person will not be asked about again in this session.")

    def _by_name(self, phone: PhonePeople, name: str) -> Person | None:
        wanted = _norm(name)
        if not wanted:
            return None
        people = list(phone.people.values())
        exact = [p for p in people if _norm(p.name) == wanted]
        if exact:
            return exact[0]
        partial = [p for p in people if wanted in _norm(p.name) or _norm(p.name) in wanted]
        return partial[0] if len(partial) == 1 else None

    # --- the Console and the end of a session --------------------------------------------------

    async def forget_person(self, person_id: str) -> Person | None:
        """Remove a person (Console Remove, or "forget Ahmed"); the phone's state follows."""
        person = await self.store.delete_person(person_id)
        for phone in self.phones.values():
            if person_id in phone.people or phone.gallery is not None:
                phone.people.pop(person_id, None)
                phone.visible.pop(person_id, None)
                phone.gallery = None
        return person

    async def edited(self, person: Person) -> None:
        for phone in self.phones.values():
            if person.id in phone.people:
                phone.people[person.id] = person

    def forget_phone(self, device: str, root: str | None = None) -> None:
        """The phone's session ended: drop what was kept in memory for it."""
        phone = self.phones.get(device)
        if phone is not None and (root is None or phone.root == root):
            del self.phones[device]

    async def close(self) -> None:
        for task in list(self._tasks):
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)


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
