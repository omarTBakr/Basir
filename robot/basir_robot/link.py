"""The robot's link to the laptop: pairing, the pinned certificate and the saved token.

The phone listener uses a self-signed certificate (basir.api.tls), so there is no authority to check it against.
The robot trusts it on first use instead: pairing shows the certificate's SHA-256 fingerprint (compare it with the one
on the laptop's Devices tab), and every later connection must present the same certificate. When the laptop's address
changes the server makes a new certificate and the robot refuses it until it is paired again (`--pair`).

Pairing is the phone's flow (basir.api.pairing): POST /pair, approve the 4-digit code on the Devices tab, collect the
token from GET /pair/{id}. The token and the fingerprint are kept in `~/.config/basir-robot/link.json`, readable by
this user only.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import http.client
import json
import logging
import os
from pathlib import Path
import socket
import ssl
import time
from typing import Any
from urllib.parse import urlsplit

logger = logging.getLogger("basir_robot.link")
CONFIG_DIR = Path(os.environ.get("BASIR_ROBOT_HOME", Path.home() / ".config" / "basir-robot"))
POLL_S = 1.0


class CertificateChanged(ssl.SSLError):
    """The server presented a certificate other than the one pinned at pairing."""


@dataclass
class Link:
    server: str  # https://192.168.1.20:18001
    device: str
    token: str
    fingerprint: str  # sha256 of the server certificate (DER), hex

    def save(self, folder: Path = CONFIG_DIR) -> Path:
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "link.json"
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            json.dump(asdict(self), f, indent=2)
        return path

    @staticmethod
    def load(folder: Path = CONFIG_DIR) -> Link | None:
        path = folder / "link.json"
        if not path.is_file():
            return None
        data = json.loads(path.read_text())
        return Link(**{k: data[k] for k in ("server", "device", "token", "fingerprint")})

    @property
    def stream_url(self) -> str:
        parts = urlsplit(self.server)
        scheme = "wss" if parts.scheme == "https" else "ws"
        return f"{scheme}://{parts.netloc}/ws/stream/{self.device}"


def fingerprint_of(der: bytes) -> str:
    return hashlib.sha256(der).hexdigest()


def pretty(fingerprint: str) -> str:
    """AB:CD:... in groups, as browsers show it."""
    return ":".join(fingerprint[i : i + 2] for i in range(0, len(fingerprint), 2)).upper()


def server_certificate(server: str, timeout: float = 5.0) -> bytes:
    """The DER certificate a server presents (not verified: this is what gets pinned)."""
    parts = urlsplit(server)
    host, port = parts.hostname or "", parts.port or 443
    context = ssl.create_default_context()
    context.check_hostname, context.verify_mode = False, ssl.CERT_NONE
    with (
        socket.create_connection((host, port), timeout=timeout) as raw,
        context.wrap_socket(raw, server_hostname=host) as tls,
    ):
        der = tls.getpeercert(binary_form=True)
    if not der:
        raise ssl.SSLError("server sent no certificate")
    return der


def unverified_context() -> ssl.SSLContext:
    """TLS without the authority check; the pin is checked on the open connection (`check_pin`)."""
    context = ssl.create_default_context()
    context.check_hostname, context.verify_mode = False, ssl.CERT_NONE
    return context


def check_pin(ssl_object: Any, fingerprint: str) -> None:
    der = ssl_object.getpeercert(binary_form=True) if ssl_object is not None else None
    if der is None or fingerprint_of(der) != fingerprint:
        raise CertificateChanged("the laptop's certificate changed: pair the robot again (--pair)")


def _request(url: str, fingerprint: str, body: dict[str, Any] | None = None, timeout: float = 10.0) -> dict[str, Any]:
    """A JSON request over TLS pinned to `fingerprint` (checked before anything is sent)."""
    parts = urlsplit(url)
    connection = http.client.HTTPSConnection(
        parts.hostname or "", parts.port or 443, timeout=timeout, context=unverified_context()
    )
    try:
        connection.connect()
        check_pin(connection.sock, fingerprint)
        data = json.dumps(body).encode() if body is not None else None
        connection.request(
            "POST" if data is not None else "GET",
            parts.path or "/",
            body=data,
            headers={"Content-Type": "application/json"},
        )
        response = connection.getresponse()
        payload = response.read()
        if response.status >= 400:
            raise ConnectionError(f"{url}: HTTP {response.status} {payload[:200]!r}")
        return dict(json.loads(payload))
    finally:
        connection.close()


def pair(server: str, device: str, label: str, folder: Path = CONFIG_DIR, wait_s: float = 300.0) -> Link:
    """Ask to join, wait for the approval on the laptop's Devices tab, save and return the link."""
    fingerprint = fingerprint_of(server_certificate(server))
    print(f"Laptop certificate fingerprint (check it on the Devices tab):\n  {pretty(fingerprint)}", flush=True)
    asked = _request(f"{server.rstrip('/')}/pair", fingerprint, {"device": device, "label": label})
    print(f"Approve '{label}' on the laptop's Devices tab. Code: {asked['code']}", flush=True)
    deadline = time.monotonic() + wait_s
    while time.monotonic() < deadline:
        answer = _request(f"{server.rstrip('/')}/pair/{asked['request_id']}", fingerprint)
        if answer.get("status") == "approved":
            link = Link(server.rstrip("/"), device, str(answer["token"]), fingerprint)
            print(f"Paired. Saved to {link.save(folder)}")
            return link
        if answer.get("status") == "denied":
            raise PermissionError("the pairing was denied on the laptop")
        time.sleep(POLL_S)
    raise TimeoutError("nobody approved the pairing in time")
