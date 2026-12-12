"""scripts/forget.py: start clean (docs/26)."""

from __future__ import annotations

from pathlib import Path
import socket
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import forget


def test_emptying_the_keyframe_folder_keeps_the_folder(tmp_path: Path) -> None:
    (tmp_path / "phone_p_1").mkdir()
    (tmp_path / "phone_p_1" / "a.jpg").write_bytes(b"x" * 10)
    (tmp_path / "thumb.jpg").write_bytes(b"y")
    assert forget.files_in(tmp_path) == (2, 11)
    forget.empty_folder(tmp_path)
    assert tmp_path.exists() and list(tmp_path.iterdir()) == []


def test_deleting_is_refused_while_the_console_runs(monkeypatch: pytest.MonkeyPatch) -> None:
    with socket.socket() as server:
        server.bind(("127.0.0.1", 0))
        server.listen()
        port = server.getsockname()[1]
        assert forget.console_running(port=port)
    monkeypatch.setattr(forget, "console_running", lambda: True)
    monkeypatch.setattr(forget, "run", lambda *a: pytest.fail("must not touch the database"))
    assert forget.main(["--yes"]) == 1
