"""Record a phone's stream to disk in the TUM RGB-D layout, so it replays like the TUM sequences.

    <datasets>/phone_<device>_<YYYYmmdd-HHMMSS>/
        rgb/<t>.jpg              the colour JPEG exactly as the phone sent it (no re-encoding)
        depth/<t>.png            16-bit depth in millimetres (depth_scale 1000), upsampled with
                                 nearest-neighbour to the colour size so one set of intrinsics fits both
        rgb.txt, depth.txt       TUM index files
        groundtruth.txt          the ARCore pose T_world_cam: t tx ty tz qx qy qz qw
        associations.txt         t rgb t depth
        associations_with_gt.txt t rgb t depth t tx ty tz qx qy qz qw   (what TUMDatasetSource reads)
        t_wall.txt               t <server wall-clock receipt time>
        intrinsics.json          fx fy cx cy width height depth_scale, from the first frame
        session.json             device, session id, start, frame counts

`t` is the phone's own timestamp (seconds). Every text file is appended one line per frame and
flushed, so a crash or a dropped connection loses nothing already written; recording again with
the same session id appends to the same folder. Writing runs on one background thread with a
bounded queue: the event loop never waits for the disk, and frames are dropped (and counted)
if the disk falls behind. Frames without depth or without a pose are counted and skipped: the
TUM layout needs both.
"""

from __future__ import annotations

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

    def __init__(self, datasets_dir: Path, device: str, session_id: str | None = None) -> None:
        self.device = device
        self.session_id = session_id or new_session_id(device)
        self.root = Path(datasets_dir) / self.session_id
        self.resumed = self.root.is_dir()
        (self.root / "rgb").mkdir(parents=True, exist_ok=True)
        (self.root / "depth").mkdir(exist_ok=True)
        self.started = time.time()
        self.written = self._count_existing()
        self.skipped_no_depth = 0
        self.skipped_no_pose = 0
        self.dropped = 0
        self.error: str | None = None
        self._size: tuple[int, int] | None = None
        self._queue: queue.Queue[RecordedFrame | None] = queue.Queue(QUEUE_FRAMES)
        self._files = {
            name: open(self.root / f"{name}.txt", "a", encoding="utf-8")  # noqa: SIM115 - closed in close()
            for name in ("rgb", "depth", "groundtruth", "associations", "associations_with_gt", "t_wall")
        }
        if not self.resumed:
            self._header()
        self._thread = threading.Thread(target=self._run, name=f"recorder-{device}", daemon=True)
        self._thread.start()
        logger.info("%s recording %s to %s", "Resumed" if self.resumed else "Started", device, self.root)

    # --- the event loop side ---------------------------------------------------------------

    def submit(self, frame: RecordedFrame) -> None:
        """Queue one frame (never blocks)."""
        if frame.depth is None or frame.depth_meta is None:
            self.skipped_no_depth += 1
            return
        if frame.pose is None or frame.intrinsics is None:
            self.skipped_no_pose += 1
            return
        try:
            self._queue.put_nowait(frame)
        except queue.Full:
            self.dropped += 1

    def status(self) -> dict[str, Any]:
        return {
            "type": "recording",
            "on": self._thread.is_alive(),
            "session": self.session_id,
            "folder": str(self.root),
            "frames": self.written,
            "skipped_no_depth": self.skipped_no_depth,
            "skipped_no_pose": self.skipped_no_pose,
            "dropped": self.dropped,
            "seconds": round(time.time() - self.started, 1),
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
                self._write(frame)
        except Exception as e:  # a full disk or a dropped USB drive: stop, keep what is written
            logger.exception("Recording %s failed", self.device)
            self.error = f"{type(e).__name__}: {e}"
        finally:
            for f in self._files.values():
                f.close()
            self._write_session()

    def _write(self, frame: RecordedFrame) -> None:
        assert frame.intrinsics is not None and frame.depth is not None and frame.depth_meta is not None
        assert frame.pose is not None
        k = frame.intrinsics
        size = (int(k["width"]), int(k["height"]))
        if self._size is None:
            self._size = size
            if not (self.root / "intrinsics.json").is_file():
                intrinsics = {key: float(k[key]) for key in ("fx", "fy", "cx", "cy")}
                intrinsics |= {"width": size[0], "height": size[1], "depth_scale": DEPTH_SCALE}
                (self.root / "intrinsics.json").write_text(json.dumps(intrinsics, indent=2))
        t = f"{frame.timestamp:.6f}"
        rgb, depth = f"rgb/{t}.jpg", f"depth/{t}.png"
        (self.root / rgb).write_bytes(frame.jpeg)
        if not cv2.imwrite(str(self.root / depth), depth_png(frame.depth, frame.depth_meta, self._size)):
            raise OSError(f"could not write {depth}")
        pose = pose_line(frame.timestamp, frame.pose)
        lines = {
            "rgb": f"{t} {rgb}",
            "depth": f"{t} {depth}",
            "groundtruth": pose,
            "associations": f"{t} {rgb} {t} {depth}",
            "associations_with_gt": f"{t} {rgb} {t} {depth} {pose}",
            "t_wall": f"{t} {frame.received_wall:.6f}",
        }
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
            "frames": self.written,
            "skipped_no_depth": self.skipped_no_depth,
            "skipped_no_pose": self.skipped_no_pose,
            "dropped": self.dropped,
            "depth_scale": DEPTH_SCALE,
            "error": self.error,
        }
        try:
            (self.root / "session.json").write_text(json.dumps(info, indent=2))
        except OSError:
            logger.warning("Could not write session.json for %s", self.session_id)

    def _count_existing(self) -> int:
        path = self.root / "associations_with_gt.txt"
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
