"""The robot's dimensions, shared by design.py (the 2D sheets) and model.py (the 3D model, run inside Blender).

Millimetres. X from the plate's FRONT edge to the back, Y from its LEFT edge to the right, Z height above the floor.
Pure Python (math only), so Blender's own Python can import it.
"""

from __future__ import annotations

import math

# ---- the design (change these, everything else follows) ---------------------------------------------------------
L, W = 300, 260  # every plate: length (front to back) x width (left to right)
PLATE_T = {"bottom": 6, "middle": 5, "top": 5}
SEG = 100  # 2040 post segment between two plates
POST_X, POST_Y = 40, 20  # a post in a corner: 40 along the length, 20 across
Z_BOTTOM = 85  # underside of the bottom plate (motor brackets under it, 130 mm wheels)
Z_MIDDLE = Z_BOTTOM + PLATE_T["bottom"] + SEG
Z_TOP = Z_MIDDLE + PLATE_T["middle"] + SEG
Z_DECK = Z_TOP + PLATE_T["top"]  # the top floor's surface

WHEEL_R, WHEEL_W = 65, 60
AXLE_X = (50, 250)  # wheelbase 200
WHEEL_YC = (-40, W + 40)  # wheel centres: 10 mm gap + half a wheel outside each side -> track 340
MOTOR_D, MOTOR_LEN = 37, 75

# Screen: lcdwiki 10.1inch HDMI Display-H (RAM LCD.HDMI.10.AUDIO.1024), on its own two acrylic stands.
SCREEN_W, SCREEN_H, SCREEN_D = 236, 145.57, 20
SCREEN_HOLES = (225.99, 135.57)  # corner holes on its back
SCREEN_TILT = 25  # degrees back from vertical: the stands hold it at 65 deg to the base (RAM product picture)
SCREEN_X0 = 40  # front-bottom edge of the screen, from the plate's front edge
SCREEN_LIFT = 8  # the stands hold the screen's bottom edge this far above the deck

RISER = (240, W / 2 - 20, 20, 40)  # 2040 riser footprint on the top plate: x, y, dx, dy (rear centre)
RISER_LEN = 240
SHELF = (60, 80, 4)  # camera shelf: depth (x), width (y), thickness, on a bracket on the riser's front face
SHELF_Z = Z_TOP + PLATE_T["top"] + 125  # underside of the camera shelf (camera clears the LiDAR plate)
CAM_BOX = (30, 70, 45)  # Hollyland Lyra-sized camera on the tilt bracket
PANTILT_H = 78.5  # pan servo 36 + horn 6 + U bracket 14, then half the camera: shelf top to camera centre
LIDAR_PLATE = (80, 80, 4)
LIDAR_D, LIDAR_H, LIDAR_SCAN = 40, 34, 20  # LD06: footprint, height, scan plane above its base (approx.)
BRACKET_OFF = 11  # corner bracket: plate hole centre this far from the profile face (check yours)

Z_RISER_TOP = Z_DECK + RISER_LEN
Z_LIDAR_BASE = Z_RISER_TOP + LIDAR_PLATE[2]
Z_SCAN = Z_LIDAR_BASE + LIDAR_SCAN
CAM_Z = SHELF_Z + SHELF[2] + PANTILT_H
OVERALL = Z_LIDAR_BASE + LIDAR_H


def screen_corners():
    """The tilted screen in the side view (x, z): front-bottom, front-top, back-top, back-bottom."""
    t = math.radians(SCREEN_TILT)
    x0, z0 = SCREEN_X0, Z_DECK + SCREEN_LIFT + SCREEN_D * math.sin(t)  # lowest (back-bottom) corner on the stands
    up = (math.sin(t), math.cos(t))
    back = (math.cos(t), -math.sin(t))
    ft = (x0 + SCREEN_H * up[0], z0 + SCREEN_H * up[1])
    return [
        (x0, z0),
        ft,
        (ft[0] + SCREEN_D * back[0], ft[1] + SCREEN_D * back[1]),
        (x0 + SCREEN_D * back[0], z0 + SCREEN_D * back[1]),
    ]


SCREEN_TOP_Z = max(z for _, z in screen_corners())
SCREEN_BACK_X = max(x for x, _ in screen_corners())


def stand_profile(z_deck=Z_DECK):
    """One acrylic stand seen from the side (x, z): a foot on the deck, a lip in front of the screen's bottom edge,
    and a back leg up the screen's back to about a third of its height (as in RAM's product picture)."""
    fb, _, _, bb = screen_corners()
    dz = z_deck - Z_DECK
    t = math.radians(SCREEN_TILT)
    k = 0.35 * SCREEN_H
    back_pt = (bb[0] + k * math.sin(t), bb[1] + k * math.cos(t))
    pts = [
        (fb[0] - 8, Z_DECK),
        (back_pt[0] + 22, Z_DECK),
        back_pt,
        bb,
        fb,
        (fb[0] - 8, fb[1] + 10),
    ]
    return [(x, z + dz) for x, z in pts]


# ---- holes and placement (plate coordinates) ----------------------------------------------------------------------
POST_HOLES = [
    (x, y, 5.5, "post corner bracket, M5 x 20 + nut")
    for x in (10, L - 10)  # the post slot nearest the corner, clear of the motor brackets underneath
    for y in (POST_Y + BRACKET_OFF, W - POST_Y - BRACKET_OFF)
]
RX, RY, RDX, RDY = RISER
HOLES = {
    "bottom": [
        *POST_HOLES,
        (AXLE_X[0], 90, 10, "front-left motor wires up"),
        (AXLE_X[1], 90, 10, "rear-left motor wires up"),
        (66, 200, 10, "front-right motor wires up"),
        (AXLE_X[1], 170, 10, "rear-right motor wires up"),
    ],
    "middle": [
        *POST_HOLES,
        *[(x, y, 4, "zip tie for the Pi 5 case") for x in (55, 100) for y in (92, 168)],
        (200, 50, 20, "cables up and down, left"),
        (200, 210, 20, "cables up and down, right"),
    ],
    "top": [
        *POST_HOLES,
        (RX - BRACKET_OFF, RY + 10, 5.5, "riser bracket, front, M5 x 20"),
        (RX + RDX + BRACKET_OFF, RY + 30, 5.5, "riser bracket, back, M5 x 20"),
        (200, W / 2, 20, "LiDAR + camera + servo cables down"),
        (150, 40, 25, "screen HDMI + USB cables down"),
        (275, 200, 22, "emergency stop LA38 (22 mm)"),
    ],
}
# Where parts sit: x, y, dx, dy, label. Their own screw holes are marked through the part.
ZONES = {
    "bottom": [
        *[
            (ax - 20, 0 if side == 0 else W - 45, 40, 45, "motor\nbracket\n(under)", "motor")
            for ax in AXLE_X
            for side in (0, 1)
        ],
        (115, 100, 70, 60, "battery 3S2P\n(strap)", "battery"),
        (80, 10, 84, 62, "MDD10A #1\n4 x M3 spacer", "mdd10a"),
        (80, 188, 84, 62, "MDD10A #2\n4 x M3 spacer", "mdd10a"),
        (175, 10, 55, 28, "ESP32 (tape)", "esp32"),
        (175, 45, 55, 50, "XL4016 6 V\n4 x M3 spacer", "xl4016"),
        (175, 165, 55, 40, "3 x Mini560\n+ fuse (tape)", "mini560"),
        (15, 130, 45, 50, "2 x terminal\nblock", "terminal_block"),
    ],
    "middle": [
        (30, 98, 95, 64, "Pi 5 in its case\n(2 zip ties)", "pi_case"),
        (139, 121, 22, 17, "IMU", "imu"),
        (185, 117, 62, 26, "PCA9685", "pca9685"),
    ],
    "top": [
        (
            SCREEN_X0,
            (W - SCREEN_W) / 2,
            SCREEN_BACK_X - SCREEN_X0 + 25,
            SCREEN_W,
            "screen on its\n2 stands\n(tape under\nthe stands)",
            "screen",
        ),
        (RX, RY, RDX, RDY, "", ""),
        (160, 12, 40, 25, "battery %", "battery_pct"),
        (255, 180, 40, 40, "e-stop", "estop"),
    ],
}
