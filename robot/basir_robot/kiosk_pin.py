"""What the robot screen's Chromium needs to trust the laptop (docs/61): prints `<server> <spki pin>`.

The laptop's certificate is self-signed. Chromium in kiosk mode trusts it through
`--ignore-certificate-errors-spki-list=<pin>`, the base64 SHA-256 of the certificate's public key. The pin is taken
from the certificate the laptop presents now, and only after checking that it is the one the robot paired with
(link.json's fingerprint), so the screen trusts exactly what the robot program trusts.

    PIN_LINE=$(~/basir-venv/bin/python -m basir_robot.kiosk_pin)   # robot/setup/kiosk.sh
"""

from __future__ import annotations

import base64
import hashlib
import subprocess
import sys

from basir_robot.link import Link, fingerprint_of, server_certificate


def spki_pin(der: bytes) -> str:
    """base64(sha256(SubjectPublicKeyInfo)) of a DER certificate, with the openssl command line tool."""
    public = subprocess.run(
        ["openssl", "x509", "-inform", "DER", "-pubkey", "-noout"], input=der, capture_output=True, check=True
    ).stdout
    spki = subprocess.run(
        ["openssl", "pkey", "-pubin", "-outform", "DER"], input=public, capture_output=True, check=True
    ).stdout
    return base64.b64encode(hashlib.sha256(spki).digest()).decode()


def main() -> int:
    link = Link.load()
    if link is None:
        print("not paired: python -m basir_robot --pair https://<laptop>:18001", file=sys.stderr)
        return 2
    der = server_certificate(link.server)
    if fingerprint_of(der) != link.fingerprint:
        print("the laptop's certificate is not the one paired with: pair again", file=sys.stderr)
        return 3
    print(link.server, spki_pin(der))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
