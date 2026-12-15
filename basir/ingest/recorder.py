"""Record a phone's stream to disk in the TUM RGB-D layout, so it replays like the TUM sequences.

    <datasets>/phone_<device>_<YYYYmmdd-HHMMSS>/
        rgb/<t>.jpg              the colour JPEG exactly as the phone sent it (no re-encoding)
        depth/<t>.png            16-bit depth in millimetres (depth_scale 1000), upsampled with
                                 nearest-neighbour to the colour size so one set of intrinsics fits both
        rgb.txt                  every frame: t rgb/<t>.jpg
        depth.txt                frames with depth
        groundtruth.txt          frames with a pose: the ARCore T_world_cam, t tx ty tz qx qy qz qw
        associations.txt         frames with depth: t rgb t depth
        associations_with_gt.txt frames with depth and a pose: t rgb t depth t tx ty tz qx qy qz qw
        t_wall.txt               every frame: t <server wall-clock receipt time>
        imu.txt                  frames with phone sensors: t gx gy gz qx qy qz qw ax ay az (gravity in camera
                                 axes, the gyroscope's rotation quaternion and the acceleration without gravity,
                                 "-" for a missing one; docs/32, docs/55)
        estimated.txt            colour-only frames: the server's estimate, t segment T_world_cam(16) fx fy cx cy
                                 w h up (docs/38)
        guide.jsonl              every guidance event sent to the phone, one JSON object a line (docs/38)
        marks.jsonl              guided test walk: one line per step the phone moved to (docs/40)
        questions.jsonl          every Ask question asked from this phone while recording: transcript, tool
                                 call, result, answer (docs/40)
        intrinsics.json          fx fy cx cy width height depth_scale, from the first frame that has them
        session.json             device, session id, start, frame counts

`t` is the phone's own timestamp (seconds). Every text file is appended one line per frame and
flushed, so a crash or a dropped connection loses nothing already written; recording again with
the same session id appends to the same folder. Writing runs on one background thread with a
bounded queue: the event loop never waits for the disk, and frames are dropped (and counted)
if the disk falls behind.

Colour-only streams (the camera mode: no depth, no pose, no intrinsics) are recorded too: they
fill rgb.txt and t_wall.txt only, and `TUMDatasetSource` replays them from rgb.txt with
`require_pose=False`. Frames with depth and a pose also go into the associations files, so an AR
recording replays exactly like a TUM sequence.
"""

from __future__ import annotations

from contextlib import suppress
from dataclasses import dataclass
from datetime import datetime
import json
import logging
from pathlib import Path
import queue
import re
import threading
import time
from typing import Any

import cv2
import numpy as np

from basir.core.geometry import matrix_to_quaternion

logger = logging.getLogger("basir.ingest.recorder")

DEPTH_SCALE = 1000.0  # raw units per metre in the saved depth PNGs (millimetres)
QUEUE_FRAMES = 64
SESSION_ID = re.compile(r"^phone_[A-Za-z0-9_-]{1,64}_\d{8}-\d{6}$")


@dataclass(frozen=True)
class RecordedFrame:
    """What the recorder needs from one received frame."""

    timestamp: float  # the phone's clock, seconds
    received_wall: float  # the server's wall clock on receipt
    jpeg: bytes
    pose: list[float] | None  # row-major 4x4 T_world_cam, OpenCV camera axes
    intrinsics: dict[str, float] | None  # at the colour resolution
    depth: bytes | None  # uint16 little-endian
    depth_meta: dict[str, float] | None  # width, height, scale (metres per unit)
    gravity: list[float] | None = None  # up in camera axes, from the phone's accelerometer
    rotation: list[float] | None = None  # the phone's gyroscope orientation, quaternion x y z w
    accel: list[float] | None = None  # m/s^2 without gravity, camera axes, mean since the last frame (docs/55)


def new_session_id(device: str, started: float | None = None) -> str:
    stamp = datetime.fromtimestamp(started or time.time()).strftime("%Y%m%d-%H%M%S")
    return f"phone_{device}_{stamp}"


def valid_session_id(session_id: str, device: str) -> bool:
    """A session id this device may append to (its own, well formed)."""
    return bool(SESSION_ID.match(session_id)) and session_id.startswith(f"phone_{device}_")


def pose_line(t: float, pose: list[float]) -> str:
    m = np.asarray(pose, dtype=np.float64).reshape(4, 4)
    qx, qy, qz, qw = matrix_to_quaternion(m[:3, :3])
    tx, ty, tz = m[:3, 3]
    return f"{t:.6f} {tx:.6f} {ty:.6f} {tz:.6f} {qx:.6f} {qy:.6f} {qz:.6f} {qw:.6f}"


def depth_png(raw: bytes, meta: dict[str, float], size: tuple[int, int]) -> np.ndarray:
    """Wire depth (uint16, `scale` metres per unit) → uint16 millimetres at `size` (width, height)."""
    w, h, scale = int(meta["width"]), int(meta["height"]), float(meta["scale"])
    metres = np.frombuffer(raw, "<u2").reshape(h, w).astype(np.float32) * np.float32(scale)
    mm = np.clip(np.round(metres * DEPTH_SCALE), 0, 65535).astype(np.uint16)
    if (w, h) != size:  # nearest-neighbour: no blending across depth edges
        return np.asarray(cv2.resize(mm, size, interpolation=cv2.INTER_NEAREST), dtype=np.uint16)
    return mm


class SessionRecorder:
    """One recording: frames in, TUM files out, on a background thread."""

    def __init__(self, datasets_dir: Path, device: str, session_id: str | None = None, walk: str | None = None) -> None:
        self.device = device
        self.walk = walk  # the guided test walk being recorded (docs/40), or None
        self.session_id = session_id or new_session_id(device)
        self.root = Path(datasets_dir) / self.session_id
        self.resumed = self.root.is_dir()
        if self.resumed and self.walk is None:  # resuming a guided walk keeps its name (docs/40)
            with suppress(OSError, ValueError):
                self.walk = json.loads((self.root / "session.json").read_text()).get("walk")
        (self.root / "rgb").mkdir(parents=True, exist_ok=True)
        (self.root / "depth").mkdir(exist_ok=True)
        self.started = time.time()
        self.written = self._count_existing()
        self.depth_frames = 0
        self.pose_frames = 0
        self.dropped = 0
        self.error: str | None = None
        self._size: tuple[int, int] | None = None
        self._queue: queue.Queue[RecordedFrame | tuple[str, str] | None] = queue.Queue(QUEUE_FRAMES)
        names = ("rgb", "depth", "groundtruth", "associations", "associations_with_gt", "t_wall", "imu", "estimated")
        self._files = {
            name: open(self.root / f"{name}.txt", "a", encoding="utf-8")  # noqa: SIM115 - closed in close()
            for name in names
        }
        for name in ("guide", "marks", "questions"):
            self._files[name] = open(self.root / f"{name}.jsonl", "a", encoding="utf-8")  # noqa: SIM115
        if not self.resumed:
            self._header()
        self._thread = threading.Thread(target=self._run, name=f"recorder-{device}", daemon=True)
        self._thread.start()
        logger.info("%s recording %s to %s", "Resumed" if self.resumed else "Started", device, self.root)

    # --- the event loop side ---------------------------------------------------------------

    def submit(self, frame: RecordedFrame) -> None:
        """Queue one frame (never blocks)."""
        try:
            self._queue.put_nowait(frame)
        except queue.Full:
            self.dropped += 1

    def estimated(
        self,
        timestamp: float,
        session: str,
        pose: list[float] | None,
        intrinsics: dict[str, float] | None,
        up: list[float] | None,
    ) -> None:
        """The server's colour-only estimate for a recorded frame (docs/38): its tracking segment, T_world_cam, the
        intrinsics it assumed and the world's up, so a walk can be scored offline exactly as it was guided."""
        if pose is None:
            return
        k = intrinsics or {}
        intr = " ".join(f"{float(k.get(n, 0)):.3f}" for n in ("fx", "fy", "cx", "cy", "width", "height"))
        u = " ".join(f"{float(v):.5f}" for v in (up or (0.0, -1.0, 0.0)))
        line = f"{timestamp:.6f} {session} {' '.join(f'{float(v):.6f}' for v in pose)} {intr} {u}"
        self._put(("estimated", line))

    def guide(self, event: dict[str, Any]) -> None:
        """One guidance event sent to the phone (arrow, spoken line, check), as a JSON line."""
        self._put(("guide", json.dumps(event, default=float, ensure_ascii=False)))

    def mark(self, event: dict[str, Any]) -> None:
        """A guided test walk moved to a step (docs/40): the step as the phone sent it, plus the server's clock."""
        self._put(("marks", json.dumps({"t_wall": time.time(), **event}, default=float, ensure_ascii=False)))

    def question(self, record: dict[str, Any]) -> None:
        """One Ask question from this phone while recording (docs/40)."""
        self._put(("questions", json.dumps({"t_wall": time.time(), **record}, default=str, ensure_ascii=False)))

    def _put(self, item: tuple[str, str]) -> None:
        try:
            self._queue.put_nowait(item)
        except queue.Full:
            self.dropped += 1

    def status(self) -> dict[str, Any]:
        return {
            "type": "recording",
            "on": self._thread.is_alive(),
            "session": self.session_id,
            "folder": str(self.root),
            "frames": self.written,
            "depth_frames": self.depth_frames,
            "pose_frames": self.pose_frames,
            "colour_only": self.depth_frames == 0 and self.pose_frames == 0,
            "dropped": self.dropped,
            "seconds": round(time.time() - self.started, 1),
            "walk": self.walk,
            "error": self.error,
        }

    def close(self, timeout: float = 10.0) -> dict[str, Any]:
        """Write what is queued, close the files, and return the final status."""
        if self._thread.is_alive():
            self._queue.put(None)
            self._thread.join(timeout)
        status = self.status()
        status["on"] = False
        logger.info("Stopped recording %s: %d frames in %s", self.device, self.written, self.root)
        return status

    # --- the writer thread -----------------------------------------------------------------

    def _run(self) -> None:
        try:
            while (frame := self._queue.get()) is not None:
                if isinstance(frame, tuple):
                    self._files[frame[0]].write(frame[1] + "\n")
                    self._files[frame[0]].flush()
                else:
                    self._write(frame)
        except Exception as e:  # a full disk or a dropped USB drive: stop, keep what is written
            logger.exception("Recording %s failed", self.device)
            self.error = f"{type(e).__name__}: {e}"
        finally:
            for f in self._files.values():
                f.close()
            self._write_session()

    def _write(self, frame: RecordedFrame) -> None:
        k = frame.intrinsics
        if k is not None and self._size is None:
            self._size = (int(k["width"]), int(k["height"]))
            if not (self.root / "intrinsics.json").is_file():
                intrinsics = {key: float(k[key]) for key in ("fx", "fy", "cx", "cy")}
                intrinsics |= {"width": self._size[0], "height": self._size[1], "depth_scale": DEPTH_SCALE}
                (self.root / "intrinsics.json").write_text(json.dumps(intrinsics, indent=2))
        t = f"{frame.timestamp:.6f}"
        rgb = f"rgb/{t}.jpg"
        (self.root / rgb).write_bytes(frame.jpeg)
        lines = {"rgb": f"{t} {rgb}", "t_wall": f"{t} {frame.received_wall:.6f}"}
        if frame.gravity is not None or frame.rotation is not None or frame.accel is not None:
            g = " ".join(f"{v:.5f}" for v in frame.gravity) if frame.gravity is not None else "- - -"
            q = " ".join(f"{v:.6f}" for v in frame.rotation) if frame.rotation is not None else "- - - -"
            a = " ".join(f"{v:.4f}" for v in frame.accel) if frame.accel is not None else "- - -"
            lines["imu"] = f"{t} {g} {q} {a}"
        pose = pose_line(frame.timestamp, frame.pose) if frame.pose is not None else None
        if pose is not None:
            lines["groundtruth"] = pose
            self.pose_frames += 1
        if frame.depth is not None and frame.depth_meta is not None and self._size is not None:
            depth = f"depth/{t}.png"
            if not cv2.imwrite(str(self.root / depth), depth_png(frame.depth, frame.depth_meta, self._size)):
                raise OSError(f"could not write {depth}")
            lines |= {"depth": f"{t} {depth}", "associations": f"{t} {rgb} {t} {depth}"}
            if pose is not None:
                lines["associations_with_gt"] = f"{t} {rgb} {t} {depth} {pose}"
            self.depth_frames += 1
        for name, line in lines.items():
            self._files[name].write(line + "\n")
            self._files[name].flush()
        self.written += 1
        if self.written % 50 == 0:
            self._write_session()

    def _header(self) -> None:
        headers = {
            "rgb": "# colour images (JPEG as sent by the phone): timestamp filename",
            "depth": "# depth images (16-bit PNG, millimetres): timestamp filename",
            "groundtruth": "# ARCore pose T_world_cam: timestamp tx ty tz qx qy qz qw",
            "associations": "# t_rgb rgb t_depth depth",
            "associations_with_gt": "# t_rgb rgb t_depth depth t_gt tx ty tz qx qy qz qw",
            "t_wall": "# timestamp server_wall_clock_receipt",
            "imu": "# timestamp gravity_x gravity_y gravity_z (camera axes) rotation_qx qy qz qw (gyroscope)"
            " accel_x accel_y accel_z (m/s^2, no gravity)",
            "estimated": "# colour-only estimate: t segment T_world_cam(16, row-major) fx fy cx cy w h up_x y z",
        }
        for name, header in headers.items():
            self._files[name].write(header + "\n")
            self._files[name].flush()

    def _write_session(self) -> None:
        info = {
            "device": self.device,
            "session": self.session_id,
            "source": "Basir phone page (WebXR, ARCore)",
            "started": self.started,
            "walk": self.walk,
            "frames": self.written,
            "depth_frames": self.depth_frames,
            "pose_frames": self.pose_frames,
            "dropped": self.dropped,
            "depth_scale": DEPTH_SCALE,
            "intrinsics": "intrinsics.json" if (self.root / "intrinsics.json").is_file() else "unknown (camera mode)",
            "error": self.error,
        }
        try:
            (self.root / "session.json").write_text(json.dumps(info, indent=2))
        except OSError:
            logger.warning("Could not write session.json for %s", self.session_id)

    def _count_existing(self) -> int:
        path = self.root / "rgb.txt"
        if not path.is_file():
            return 0
        return sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line and not line.startswith("#"))


def list_recordings(datasets_dir: Path) -> list[dict[str, Any]]:
    """Recorded phone sessions, newest first, from their session.json files."""
    out = []
    for path in sorted(Path(datasets_dir).glob("phone_*/session.json"), reverse=True):
        try:
            info = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        info["folder"] = str(path.parent)
        out.append(info)
    return out
