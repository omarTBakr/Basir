"""The robot's camera: the newest frame, grabbed on a thread, as a JPEG and its size.

`UvcCamera` reads a USB (UVC) camera such as the Hollyland Lyra through V4L2 in MJPEG. Turn the Lyra's auto-framing
off in its app first: a camera that crops and zooms by itself changes its intrinsics under the map. `FileCamera` plays
a folder of JPEGs or a video in a loop (tests, replaying a recording, the simulator's saved frames).
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
import logging
from pathlib import Path
import threading
import time
from typing import Protocol

import cv2
import numpy as np

logger = logging.getLogger("basir_robot.camera")
JPEG_QUALITY = 80


@dataclass(frozen=True)
class Shot:
    """One camera frame: when it was taken (monotonic seconds), its JPEG and size."""

    taken: float
    jpeg: bytes
    width: int
    height: int
    number: int


class Camera(Protocol):
    def latest(self) -> Shot | None: ...

    def close(self) -> None: ...


def encode_jpeg(bgr: np.ndarray, quality: int = JPEG_QUALITY) -> bytes:
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("JPEG encoding failed")
    return buf.tobytes()


class _Grabber:
    """Keeps the newest frame of a blocking `read()` loop; readers never wait for the camera."""

    def __init__(self, name: str) -> None:
        self._lock = threading.Lock()
        self._shot: Shot | None = None
        self._stop = threading.Event()
        self._count = 0
        self.fps = 0.0
        self.error = ""
        self._thread = threading.Thread(target=self._run, name=name, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def _read(self) -> np.ndarray | None:
        raise NotImplementedError

    def _run(self) -> None:
        window_start, window_count = time.monotonic(), 0
        while not self._stop.is_set():
            try:
                bgr = self._read()
            except Exception as e:  # a camera unplugged mid-run: keep trying, report it on /status
                self.error = repr(e)
                bgr = None
            if bgr is None:
                time.sleep(0.2)
                continue
            self._count += 1
            shot = Shot(time.monotonic(), encode_jpeg(bgr), bgr.shape[1], bgr.shape[0], self._count)
            with self._lock:
                self._shot = shot
            window_count += 1
            if (span := time.monotonic() - window_start) >= 2.0:
                self.fps, window_start, window_count = round(window_count / span, 1), time.monotonic(), 0

    def latest(self) -> Shot | None:
        with self._lock:
            return self._shot

    def close(self) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=2)


class UvcCamera(_Grabber):
    """A V4L2 camera in MJPEG at the asked size and rate (the Lyra: 1280x720, 1920x1080 or 3840x2160 at 30 fps)."""

    def __init__(self, device: str | int = "/dev/video0", width: int = 1280, height: int = 720, fps: int = 30) -> None:
        super().__init__("uvc-camera")
        self.device = device
        self.capture = cv2.VideoCapture(device, cv2.CAP_V4L2)
        self.capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter.fourcc(*"MJPG"))
        self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.capture.set(cv2.CAP_PROP_FPS, fps)
        self.capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not self.capture.isOpened():
            raise OSError(f"cannot open camera {device}")
        got = (int(self.capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(self.capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        if got != (width, height):
            logger.warning("Camera %s gives %dx%d, not the asked %dx%d", device, *got, width, height)
        self.start()

    def _read(self) -> np.ndarray | None:
        ok, bgr = self.capture.read()
        return bgr if ok else None

    def close(self) -> None:
        super().close()
        self.capture.release()


def _images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})


class FileCamera(_Grabber):
    """A folder of images or a video file, played in a loop at `fps`."""

    def __init__(self, path: Path, fps: float = 10.0) -> None:
        super().__init__("file-camera")
        self.path, self.period = path, 1.0 / fps
        self._frames = self._iterate()
        self.start()

    def _iterate(self) -> Iterator[np.ndarray]:
        while not self._stop.is_set():
            if self.path.is_dir():
                files = _images(self.path)
                if not files:
                    raise FileNotFoundError(f"no images in {self.path}")
                for file in files:
                    image = cv2.imread(str(file))
                    if image is not None:
                        yield image
            else:
                video = cv2.VideoCapture(str(self.path))
                if not video.isOpened():
                    raise FileNotFoundError(f"cannot open {self.path}")
                while True:
                    ok, image = video.read()
                    if not ok:
                        break
                    yield image
                video.release()

    def _read(self) -> np.ndarray | None:
        time.sleep(self.period)
        return next(self._frames, None)
