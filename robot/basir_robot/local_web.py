"""The robot's own small web server on the Pi's localhost, for the robot screen (docs/59).

The robot screen is a page served by the laptop (`/robot`), shown full screen in Chromium on the Pi. It reads this
server for what only the robot knows, so its Camera tab keeps working while the laptop is away:

    GET  /feed.mjpg   the raw camera as MJPEG (multipart/x-mixed-replace), at most `feed_fps`
    GET  /frame.jpg   the newest camera frame
    GET  /map.png     the robot's LiDAR map with the robot on it (with ROS running)
    GET  /status      the robot's state as JSON: camera, pose source, link to the laptop, scan, base
    GET  /link        {"device", "token"} so the page can open its own voice socket to the laptop
    POST /control     a JSON control message forwarded to the laptop on the stream socket (scan start/stop, ...)

It listens on 127.0.0.1 only. Browsers send an `Origin`; only the laptop's own origin (the page) may read `/status`,
`/link` or post `/control` (CORS, plus Chrome's private network access preflight), so another web page open on the
Pi cannot take the token or drive the robot.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import threading
import time
from typing import Any
from urllib.parse import urlsplit

from basir_robot.camera import Camera

logger = logging.getLogger("basir_robot.web")
MAX_BODY = 16 * 1024
BOUNDARY = "basirframe"


class RobotWeb:
    """The local server and what it serves; `serve()` starts it on a thread."""

    def __init__(
        self,
        camera: Camera,
        status: Callable[[], dict[str, Any]],
        allowed_origin: str,
        link: Callable[[], dict[str, str] | None] | None = None,
        control: Callable[[dict[str, Any]], Any] | None = None,
        loop: asyncio.AbstractEventLoop | None = None,
        feed_fps: float = 15.0,
        map_png: Callable[[], bytes | None] | None = None,
    ) -> None:
        self.camera, self.status, self.link, self.control, self.loop = camera, status, link, control, loop
        self.map_png = map_png
        parts = urlsplit(allowed_origin)
        self.allowed_origin = f"{parts.scheme}://{parts.netloc}"
        self.feed_period = 1.0 / feed_fps
        self.server: ThreadingHTTPServer | None = None

    def serve(self, port: int = 8090, host: str = "127.0.0.1") -> ThreadingHTTPServer:
        web = self

        class Handler(_Handler):
            robot = web

        self.server = ThreadingHTTPServer((host, port), Handler)
        self.server.daemon_threads = True
        threading.Thread(target=self.server.serve_forever, name="robot-web", daemon=True).start()
        logger.info("Robot screen helper on http://%s:%d", host, self.server.server_address[1])
        return self.server

    def close(self) -> None:
        if self.server is not None:
            self.server.shutdown()
            self.server.server_close()

    def forward(self, message: dict[str, Any]) -> bool | str:
        """Run the control callback on the client's event loop and wait for it: True when sent, False when it could
        not be, or a reason (str) when the robot refused it."""
        if self.control is None:
            return False
        result = self.control(message)
        if asyncio.iscoroutine(result):
            if self.loop is None:
                result.close()
                return False
            result = asyncio.run_coroutine_threadsafe(result, self.loop).result(timeout=5)
        return result if isinstance(result, str) else bool(result)


class _Handler(BaseHTTPRequestHandler):
    robot: RobotWeb
    server_version = "basir-robot"

    def log_message(self, format: str, *args: Any) -> None:
        logger.debug(format, *args)

    def _origin_ok(self) -> bool:
        origin = self.headers.get("Origin")
        return origin is None or origin == self.robot.allowed_origin

    def _cors(self) -> None:
        if self.headers.get("Origin") == self.robot.allowed_origin:
            self.send_header("Access-Control-Allow-Origin", self.robot.allowed_origin)
            self.send_header("Vary", "Origin")

    def _json(self, status: int, body: Any) -> None:
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self._cors()
        self.end_headers()
        self.wfile.write(data)

    def do_OPTIONS(self) -> None:
        if not self._origin_ok():
            self.send_error(403)
            return
        self.send_response(204)
        self._cors()
        self.send_header("Access-Control-Allow-Methods", "GET, POST")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Allow-Private-Network", "true")
        self.end_headers()

    def do_GET(self) -> None:
        path = urlsplit(self.path).path
        if path == "/feed.mjpg":
            self._feed()
        elif path == "/frame.jpg":
            shot = self.robot.camera.latest()
            if shot is None:
                self.send_error(503, "no camera frame yet")
                return
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(shot.jpeg)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(shot.jpeg)
        elif path == "/map.png":
            png = self.robot.map_png() if self.robot.map_png is not None else None
            if png is None:
                self.send_error(404, "no map yet")
                return
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(len(png)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(png)
        elif not self._origin_ok():
            self.send_error(403)
        elif path == "/status":
            self._json(200, self.robot.status())
        elif path == "/link":
            link = self.robot.link() if self.robot.link is not None else None
            if link is None or self.headers.get("Origin") != self.robot.allowed_origin:
                self._json(404, {"error": "not paired"} if link is None else {"error": "only the robot page"})
                return
            self._json(200, link)
        else:
            self.send_error(404)

    def do_POST(self) -> None:
        if urlsplit(self.path).path != "/control":
            self.send_error(404)
            return
        if self.headers.get("Origin") != self.robot.allowed_origin:
            self.send_error(403)
            return
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0 or length > MAX_BODY:
            self.send_error(400, "a JSON body up to 16 KiB")
            return
        try:
            body = json.loads(self.rfile.read(length))
        except ValueError:
            self.send_error(400, "not JSON")
            return
        if not isinstance(body, dict) or not isinstance(body.get("type"), str):
            self.send_error(400, "a JSON object with a 'type'")
            return
        try:
            sent = self.robot.forward(body)
        except Exception as e:  # the link dropped mid-send
            self._json(502, {"sent": False, "error": repr(e)})
            return
        if isinstance(sent, str):  # refused, with the reason to show on the screen
            self._json(409, {"sent": False, "error": sent})
            return
        self._json(200 if sent else 503, {"sent": sent})

    def _feed(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", f"multipart/x-mixed-replace; boundary={BOUNDARY}")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        last = -1
        try:
            while True:
                shot = self.robot.camera.latest()
                if shot is not None and shot.number != last:
                    last = shot.number
                    self.wfile.write(
                        f"--{BOUNDARY}\r\nContent-Type: image/jpeg\r\nContent-Length: {len(shot.jpeg)}\r\n\r\n".encode()
                    )
                    self.wfile.write(shot.jpeg)
                    self.wfile.write(b"\r\n")
                    self.wfile.flush()
                time.sleep(self.robot.feed_period)
        except (BrokenPipeError, ConnectionResetError):
            pass
