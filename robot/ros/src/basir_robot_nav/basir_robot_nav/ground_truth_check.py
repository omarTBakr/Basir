"""Simulation only: how far the robot's map pose is from Gazebo's ground truth (docs/60).

Samples map -> base_footprint (slam_toolbox + EKF) and /ground_truth (Gazebo) once a second, aligns the two tracks
(2D rotation + translation, both start where the robot was spawned) and prints the absolute trajectory error when
stopped (Ctrl-C), after --seconds, or when the scan says done/failed/stopped (--until-scan-ends), as JSON on the
last line.
"""

from __future__ import annotations

import json
import math
import sys
import time

from nav_msgs.msg import Odometry
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from std_msgs.msg import String
from tf2_ros import Buffer, TransformListener


class Check(Node):
    def __init__(self) -> None:
        super().__init__("basir_ground_truth_check")
        self.tf = Buffer()
        self.listener = TransformListener(self.tf, self)
        self.truth: tuple[float, float] | None = None
        self.pairs: list[tuple[float, float, float, float]] = []
        self.create_subscription(Odometry, "/ground_truth", self._truth, 10)
        self.scan_ended = False
        latched = QoSProfile(
            depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE
        )
        self.create_subscription(String, "/basir/scan_state", self._scan, latched)
        self.scan_seen_running = False
        self.create_timer(1.0, self._sample)

    def _scan(self, msg: String) -> None:
        state = json.loads(msg.data).get("state")
        if state in ("looking", "choosing", "driving", "returning"):
            self.scan_seen_running = True
        elif state in ("done", "failed", "stopped") and self.scan_seen_running:
            self.scan_ended = True

    def _truth(self, msg: Odometry) -> None:
        self.truth = (msg.pose.pose.position.x, msg.pose.pose.position.y)

    def _sample(self) -> None:
        if self.truth is None:
            return
        try:
            t = self.tf.lookup_transform("map", "base_footprint", Time())
        except Exception:
            return
        self.pairs.append((t.transform.translation.x, t.transform.translation.y, *self.truth))


def ate(pairs: list[tuple[float, float, float, float]]) -> dict[str, float]:
    a = np.asarray([(p[0], p[1]) for p in pairs])
    b = np.asarray([(p[2], p[3]) for p in pairs])
    ca, cb = a.mean(0), b.mean(0)
    h = (a - ca).T @ (b - cb)
    u, _, vt = np.linalg.svd(h)
    r = vt.T @ u.T
    if np.linalg.det(r) < 0:
        vt[1] *= -1
        r = vt.T @ u.T
    err = np.linalg.norm((a - ca) @ r.T + cb - b, axis=1)
    path = float(np.sum(np.linalg.norm(np.diff(b, axis=0), axis=1))) if len(b) > 1 else 0.0
    return {
        "samples": len(pairs),
        "ate_rmse_m": float(math.sqrt((err**2).mean())),
        "ate_max_m": float(err.max()),
        "path_m": path,
    }


def main() -> None:
    seconds = float(sys.argv[sys.argv.index("--seconds") + 1]) if "--seconds" in sys.argv else math.inf
    until_scan_ends = "--until-scan-ends" in sys.argv
    rclpy.init()
    node = Check()
    end = time.monotonic() + seconds
    try:
        while rclpy.ok() and time.monotonic() < end and not (until_scan_ends and node.scan_ended):
            rclpy.spin_once(node, timeout_sec=0.2)
    except KeyboardInterrupt:
        pass
    print(json.dumps(ate(node.pairs) if len(node.pairs) >= 3 else {"samples": len(node.pairs)}), flush=True)
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == "__main__":
    main()
