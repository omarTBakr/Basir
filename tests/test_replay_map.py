"""The clutter score of scripts/replay_map.py (docs/53): points in space another view saw as empty."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from replay_map import violations


def test_a_point_floating_in_front_of_a_seen_wall_is_clutter() -> None:
    k = np.array([[100.0, 0, 50], [0, 100.0, 50], [0, 0, 1]])
    wall = np.full((100, 100), 2.0)  # the checking camera saw a wall 2 m ahead everywhere
    on_wall = np.array([[0.0, 0.0, 2.0], [0.1, 0.1, 2.05]])
    floating = np.array([[0.0, 0.0, 1.0]])  # 1 m in front of the wall: space seen as empty
    behind = np.array([[0.0, 0.0, 3.0]])  # hidden behind the wall: not contradicted
    checks = [(wall, k, np.eye(4))]
    assert violations(on_wall, checks) == 0.0
    assert violations(floating, checks) == 1.0
    assert violations(behind, checks) == 0.0
    assert violations(np.vstack([on_wall, floating]), checks) == 1 / 3
