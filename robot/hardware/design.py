"""Draw the robot frame (3D, 2D, placement, drilling, bill of materials) into design.pdf.

Run: python robot/hardware/design.py [png_dir]  ->  robot/hardware/design.pdf (and one PNG per page)

Sizes are millimetres. Plate coordinates: X from the plate's FRONT edge to the back, Y from its LEFT edge to the
right (left as seen when driving the robot), Z is height above the floor.

v2: three identical 300 x 260 plates; the 10" screen stands on the top floor on its own acrylic stands, the camera
(pan/tilt) and the LD06 LiDAR sit on a short 2040 riser behind it, the LiDAR highest so nothing crosses its scan.
"""

from __future__ import annotations

from datetime import date
import math
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LightSource
from matplotlib.patches import Circle, Polygon, Rectangle
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

OUT = Path(__file__).with_name("design.pdf")
TITLE = "Basir robot frame v2"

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
SHELF_Z = Z_TOP + PLATE_T["top"] + 140  # underside of the camera shelf
CAM_BOX = (30, 70, 45)  # Hollyland Lyra-sized camera on the tilt bracket
PANTILT_H = 75  # pan servo + tilt bracket height above the shelf, up to the camera's centre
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
        (AXLE_X[0], 90, 10, "front motor wires up"),
        (AXLE_X[1], 90, 10, "rear motor wires up"),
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
        *[(ax - 20, 0 if side == 0 else W - 45, 40, 45, "motor\nbracket\n(under)") for ax in AXLE_X for side in (0, 1)],
        (115, 100, 70, 60, "battery 3S2P\n(velcro strap)"),
        (80, 10, 84, 62, "MDD10A #1\n4 x M3 spacer"),
        (80, 188, 84, 62, "MDD10A #2\n4 x M3 spacer"),
        (175, 10, 55, 28, "ESP32 (tape)"),
        (175, 45, 55, 50, "XL4016 6 V\n4 x M3 spacer"),
        (175, 165, 55, 40, "3 x Mini560\n+ fuse (tape)"),
        (15, 130, 45, 50, "2 x terminal\nblock"),
    ],
    "middle": [
        (30, 98, 95, 64, "Pi 5 in its case\n(2 zip ties)"),
        (139, 121, 22, 17, "IMU"),
        (185, 117, 62, 26, "PCA9685"),
    ],
    "top": [
        (
            SCREEN_X0,
            (W - SCREEN_W) / 2,
            SCREEN_BACK_X - SCREEN_X0 + 25,
            SCREEN_W,
            "screen on its\n2 stands\n(tape under\nthe stands)",
        ),
        (RX, RY, RDX, RDY, ""),
        (160, 12, 40, 25, "battery %"),
    ],
}

# ---- bill of materials ----------------------------------------------------------------------------------------------
N_POST_JOINTS = 16  # 8 segments x 2 ends
N_BRACKETS = N_POST_JOINTS + 2 + 1 + 1  # + riser (2) + LiDAR plate + camera shelf
N_PLATE_BOLTS = 4 + 4 + 4 + 2 + 1 + 1  # bottom, middle (one bolt clamps both brackets), top, riser, LiDAR, shelf
BOM = [
    # part, need, ordered, ordered where, buy from, use
    ("Acrylic cast 300 x 260 x 6 mm", 1, 0, "", "acrylic shop", "bottom plate"),
    ("Acrylic cast 300 x 260 x 5 mm", 2, 0, "", "acrylic shop", "middle + top plates"),
    ("Acrylic 4 mm 80 x 80 + 60 x 80", 1, 0, "", "acrylic shop", "LiDAR plate + camera shelf"),
    ("V-slot 2040, 1 m", 2, 2, "Future 219108", "", f"8 x {SEG} posts + {RISER_LEN} riser"),
    (
        "Corner bracket 2020/2040",
        N_BRACKETS,
        16,
        "RAM S181333",
        "Future cast L (LE 15)",
        "16 posts, 2 riser, LiDAR, shelf",
    ),
    ("T-nut M5 for the 2020 slot", N_BRACKETS, 32, "RAM S181333", "", "one per bracket"),
    (
        "M5 x 10 + nut, bracket into T-nut",
        N_BRACKETS + 4,
        20,
        "Makers 573572",
        "Makers 530188 (set of 10)",
        "one per bracket + 4 spare",
    ),
    ("M5 x 20 + nut, bracket through plate", N_PLATE_BOLTS, 20, "Makers 573572", "", "plate side of the brackets"),
    ("M5 nylon locknut", N_PLATE_BOLTS, 0, "", "Future (LE 1)", "use instead of plain nuts (vibration)"),
    ("M5 washer", 2 * N_PLATE_BOLTS, 0, "", "hardware shop", "both sides of the acrylic"),
    ("M3 x 20 + nut", 20, 20, "Makers 573572", "", "motor brackets (16), terminal blocks (4)"),
    ("M3 x 10 + nut", 28, 30, "Makers 573572", "", "MDD10A, XL4016, PCA9685, IMU, pan servo"),
    ("M3 F/F spacer 12 mm", 6, 8, "RAM S181333", "", "PCA9685 (4), IMU (2)"),
    ("M3 copper spacer M/F 10+6 + nut", 12, 0, "", "Future (LE 4)", "MDD10A x 2 (8), XL4016 (4)"),
    ('1/4"-20 x 10 mm screw', 1, 0, "", "hardware shop", "camera onto the tilt bracket"),
    ("Double-sided tape roll", 1, 0, "", "Makers 538117", "screen stands, Mini560s, ESP32"),
    ("Zip tie kit (100, 4 sizes)", 1, 0, "", "Makers 480803", "battery, Pi case, cables"),
    ("Drill tips 3, 4, 5.5, 10 mm", 4, 0, "", "Makers (4 drill tips)", "pilot, M3 + zip ties, M5, wires"),
    ("Step drill up to 25 mm", 1, 0, "", "hardware shop", "the 20, 22 and 25 mm holes"),
    ("JGB37-545 motor with bracket", 4, 4, "Makers 573572", "", "under the bottom plate"),
    ("Wheel 130 x 60 + 6 mm coupler", 4, 4, "Makers 573572", "", ""),
    ("Servo bracket set + 2 x MG995", 1, 1, "RAM + Makers", "", "camera pan/tilt"),
    ('10.1" screen with 2 acrylic stands', 1, 1, "RAM S181333", "", "top floor"),
    ("LD06 LiDAR (Okdo kit, own M2.5 screws)", 1, 1, "Makers 573572", "", "LiDAR plate on the riser"),
]


# ---- drawing helpers ------------------------------------------------------------------------------------------------
ACRYLIC, ALU, DARK, MOTOR, RED = "#a9d8f2", "#c4c4c4", "#2b2d42", "#d4a72c", "#d64545"
LS = LightSource(azdeg=225, altdeg=45)
PAGES = 9


def a4():
    return plt.figure(figsize=(11.69, 8.27))


def frame(fig, title, sheet, note=""):
    """Title at the top, a title block in the bottom-right corner."""
    fig.text(0.03, 0.955, title, fontsize=15, fontweight="bold")
    if note:
        fig.text(0.03, 0.925, note, fontsize=8.5, color="#444")
    ax = fig.add_axes([0.70, 0.015, 0.285, 0.055])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.add_patch(Rectangle((0, 0), 1, 1, fill=False, lw=1))
    ax.plot([0.66, 0.66], [0, 1], "k-", lw=0.6)
    ax.plot([0, 1], [0.5, 0.5], "k-", lw=0.6)
    ax.text(0.02, 0.73, TITLE, fontsize=8, fontweight="bold", va="center")
    ax.text(0.02, 0.25, f"units mm  ·  {date.today():%Y-%m-%d}", fontsize=7, va="center")
    ax.text(0.68, 0.73, f"sheet {sheet} / {PAGES}", fontsize=8, va="center")
    ax.text(0.68, 0.25, "not to scale", fontsize=7, va="center")
    ax.axis("off")


def oriented_box(ax, origin, ex, ey, ez, color, alpha=1.0):
    o = origin
    v = [
        o,
        tuple(o[i] + ex[i] for i in range(3)),
        tuple(o[i] + ex[i] + ey[i] for i in range(3)),
        tuple(o[i] + ey[i] for i in range(3)),
    ]
    top = [tuple(p[i] + ez[i] for i in range(3)) for p in v]
    faces = [v, top] + [[v[k], v[(k + 1) % 4], top[(k + 1) % 4], top[k]] for k in range(4)]
    poly = Poly3DCollection(
        faces, facecolors=color, edgecolors="#222", linewidths=0.25, alpha=alpha, shade=True, lightsource=LS
    )
    ax.add_collection3d(poly)


def box(ax, x, y, z, dx, dy, dz, color, alpha=1.0):
    oriented_box(ax, (x, y, z), (dx, 0, 0), (0, dy, 0), (0, 0, dz), color, alpha)


def cylinder(ax, centre, axis, r, length, color, n=28):
    """A cylinder along Y (axis 'y') or Z (axis 'z'), starting at centre."""
    cx, cy, cz = centre
    ring = [(r * math.cos(2 * math.pi * i / n), r * math.sin(2 * math.pi * i / n)) for i in range(n)]
    if axis == "y":
        a = [(cx + u, cy, cz + v) for u, v in ring]
        b = [(cx + u, cy + length, cz + v) for u, v in ring]
    else:
        a = [(cx + u, cy + v, cz) for u, v in ring]
        b = [(cx + u, cy + v, cz + length) for u, v in ring]
    faces = [a, b] + [[a[i], a[(i + 1) % n], b[(i + 1) % n], b[i]] for i in range(n)]
    ax.add_collection3d(
        Poly3DCollection(faces, facecolors=color, edgecolors=color, linewidths=0, shade=True, lightsource=LS)
    )


def prism_y(ax, profile, y0, dy, color):
    """Extrude an (x, z) outline along Y."""
    a = [(x, y0, z) for x, z in profile]
    b = [(x, y0 + dy, z) for x, z in profile]
    n = len(profile)
    faces = [a, b] + [[a[i], a[(i + 1) % n], b[(i + 1) % n], b[i]] for i in range(n)]
    ax.add_collection3d(
        Poly3DCollection(faces, facecolors=color, edgecolors="#222", linewidths=0.25, shade=True, lightsource=LS)
    )


def draw_robot(ax, explode=0.0):
    """The whole robot in 3D; explode lifts each floor by that many mm to show the stack.

    Drawn back to front (far wheels, then floor by floor from the bottom, near wheels last) with computed_zorder off,
    so the parts on a floor are drawn over its plate and visibly stand on it."""
    ax.computed_zorder = False
    zs = {"bottom": Z_BOTTOM, "middle": Z_MIDDLE + explode, "top": Z_TOP + 2 * explode}
    far, near = WHEEL_YC[1], WHEEL_YC[0]
    for xa in AXLE_X:
        cylinder(ax, (xa, far - WHEEL_W / 2, WHEEL_R), "y", WHEEL_R, WHEEL_W, DARK)
        cylinder(ax, (xa, W - MOTOR_LEN, WHEEL_R), "y", MOTOR_D / 2, MOTOR_LEN, MOTOR)
        cylinder(ax, (xa, 0, WHEEL_R), "y", MOTOR_D / 2, MOTOR_LEN, MOTOR)
    box(ax, 0, 0, zs["bottom"], L, W, PLATE_T["bottom"], ACRYLIC, 0.55)
    zb = Z_BOTTOM + PLATE_T["bottom"]
    box(ax, 80, 188, zb, 84, 62, 22, "#444")  # MDD10A x 2
    box(ax, 115, 100, zb, 70, 60, 40, "#3a9d6a")  # battery
    box(ax, 80, 10, zb, 84, 62, 22, "#444")
    for k, name in enumerate(("middle", "top")):
        z0 = zs["bottom" if k == 0 else "middle"] + PLATE_T["bottom" if k == 0 else "middle"]
        for x in (0, L - POST_X):
            for y in (W - POST_Y, 0):
                box(ax, x, y, z0 + 0.5 * explode, POST_X, POST_Y, SEG, ALU)
        box(ax, 0, 0, zs[name], L, W, PLATE_T[name], ACRYLIC, 0.55)
        if name == "middle":
            zm = zs["middle"] + PLATE_T["middle"]
            box(ax, 185, 117, zm, 62, 26, 12, "#1f6fb2")  # PCA9685
            box(ax, 30, 98, zm, 95, 64, 30, "#c0392b", 0.95)  # Pi in its case
    zt = zs["top"] + PLATE_T["top"]
    lift = zt - Z_DECK
    box(ax, RX, RY, zt, RDX, RDY, RISER_LEN, ALU)
    lx, ly, lt = LIDAR_PLATE
    box(ax, RX + RDX / 2 - lx / 2, W / 2 - ly / 2, Z_RISER_TOP + lift, lx, ly, lt, ACRYLIC, 0.9)
    cylinder(ax, (RX + RDX / 2, W / 2, Z_LIDAR_BASE + lift), "z", LIDAR_D / 2, LIDAR_H, "#111")
    sd, sw, st = SHELF
    box(ax, RX - sd, W / 2 - sw / 2, SHELF_Z + lift, sd, sw, st, ACRYLIC, 0.9)
    box(ax, RX - 45, W / 2 - 10, SHELF_Z + st + lift, 40, 20, 40, "#203a8f")  # pan servo
    cd, cw, ch = CAM_BOX
    box(ax, RX - 50, W / 2 - cw / 2, CAM_Z - ch / 2 + lift, cd, cw, ch, "#333")
    cylinder(ax, (275, 200, zt), "z", 20, 28, RED)  # e-stop
    t = math.radians(SCREEN_TILT)
    up = (math.sin(t) * SCREEN_H, 0, math.cos(t) * SCREEN_H)
    back = (math.cos(t) * SCREEN_D, 0, -math.sin(t) * SCREEN_D)
    fb = screen_corners()[0]
    y_left = (W - SCREEN_W) / 2
    stands = (y_left + 30, y_left + SCREEN_W - 36)
    prism_y(ax, stand_profile(zt), stands[1], 6, "#3d3d3d")
    oriented_box(ax, (fb[0], y_left, fb[1] + lift), back, (0, SCREEN_W, 0), up, DARK)
    prism_y(ax, stand_profile(zt), stands[0], 6, "#3d3d3d")
    for xa in AXLE_X:
        cylinder(ax, (xa, near - WHEEL_W / 2, WHEEL_R), "y", WHEEL_R, WHEEL_W, DARK)
    top = OVERALL + 2 * explode + 20
    ax.set_xlim(-40, L + 40)
    ax.set_ylim(-80, W + 80)
    ax.set_zlim(0, top)
    ax.set_box_aspect((L + 80, W + 160, top))
    ax.set_axis_off()


def hdim(ax, x0, x1, y, text, pos="below", fs=7.5):
    ax.annotate("", (x0, y), (x1, y), arrowprops={"arrowstyle": "<|-|>", "lw": 0.6, "mutation_scale": 6})
    dy = -3 if pos == "below" else 3
    ax.text((x0 + x1) / 2, y + dy, text, ha="center", va="top" if pos == "below" else "bottom", fontsize=fs)


def vdim(ax, x, y0, y1, text, side="left", fs=7.5):
    ax.annotate("", (x, y0), (x, y1), arrowprops={"arrowstyle": "<|-|>", "lw": 0.6, "mutation_scale": 6})
    dx = -3 if side == "left" else 3
    ax.text(
        x + dx, (y0 + y1) / 2, text, ha="right" if side == "left" else "left", va="center", rotation=90, fontsize=fs
    )


def level(ax, z, x0, x1, label, color="#666"):
    ax.plot([x0, x1], [z, z], color=color, lw=0.5, ls=(0, (4, 3)))
    ax.text(x1 + 4, z, label, fontsize=7, va="center", color=color)


def style_table(t, fs):
    t.auto_set_font_size(False)
    t.set_fontsize(fs)
    for (r, _), cell in t.get_celld().items():
        cell.set_linewidth(0.4)
        if r == 0:
            cell.set_facecolor("#eeeeee")
            cell.set_text_props(fontweight="bold")


# ---- pages ----------------------------------------------------------------------------------------------------
def page_3d(pdf):
    fig = a4()
    frame(
        fig,
        "3D views",
        1,
        f"overall about {OVERALL:.0f} mm tall; plates {L} x {W}; {AXLE_X[1] - AXLE_X[0] + 2 * WHEEL_R} x "
        f"{WHEEL_YC[1] - WHEEL_YC[0] + WHEEL_W:.0f} mm over the wheels; shapes are approximate",
    )
    for i, (explode, t) in enumerate(((0, "assembled, from the front-left"), (70, "exploded"))):
        ax = fig.add_axes([0.01 + i * 0.49, 0.08, 0.48, 0.82], projection="3d")
        draw_robot(ax, explode)
        ax.view_init(elev=16, azim=-128)
        ax.set_title(t, fontsize=10, y=0.97)
    pdf.savefig(fig)
    return fig


def side_view(ax):
    for name, z in (("bottom", Z_BOTTOM), ("middle", Z_MIDDLE), ("top", Z_TOP)):
        ax.add_patch(Rectangle((0, z), L, PLATE_T[name], fc=ACRYLIC, ec="k", lw=0.6))
    for z0 in (Z_BOTTOM + PLATE_T["bottom"], Z_MIDDLE + PLATE_T["middle"]):
        for x in (0, L - POST_X):
            ax.add_patch(Rectangle((x, z0), POST_X, SEG, fc=ALU, ec="k", lw=0.5))
    for xa in AXLE_X:
        ax.add_patch(Circle((xa, WHEEL_R), WHEEL_R, fc="#555", ec="k", lw=0.6))
        ax.add_patch(Circle((xa, WHEEL_R), MOTOR_D / 2, fc=MOTOR, ec="k", lw=0.4))
    ax.add_patch(Polygon(stand_profile(), closed=True, fc="#777", ec="k", lw=0.4))
    ax.add_patch(Polygon(screen_corners(), closed=True, fc=DARK, ec="k", lw=0.5))
    ax.add_patch(Rectangle((RX, Z_DECK), RDX, RISER_LEN, fc=ALU, ec="k", lw=0.6))
    sd, _, st = SHELF
    ax.add_patch(Rectangle((RX - sd, SHELF_Z), sd, st, fc=ACRYLIC, ec="k", lw=0.5))
    ax.add_patch(Rectangle((RX - 45, SHELF_Z + st), 40, 40, fc="#203a8f"))
    cd, _, ch = CAM_BOX
    ax.add_patch(Rectangle((RX - 50, CAM_Z - ch / 2), cd, ch, fc="#333"))
    lx, _, lt = LIDAR_PLATE
    ax.add_patch(Rectangle((RX + RDX / 2 - lx / 2, Z_RISER_TOP), lx, lt, fc=ACRYLIC, ec="k", lw=0.5))
    ax.add_patch(Rectangle((RX + RDX / 2 - LIDAR_D / 2, Z_LIDAR_BASE), LIDAR_D, LIDAR_H, fc="#111"))
    ax.plot([-60, L + 60], [Z_SCAN, Z_SCAN], color=RED, lw=0.7, ls="--")
    ax.text(-58, Z_SCAN + 6, f"LiDAR scan {Z_SCAN:.0f}", color=RED, fontsize=7.5)
    ax.axhline(0, color="k", lw=1.2)
    ax.text(SCREEN_X0 - 5, SCREEN_TOP_Z + 8, f"screen at {90 - SCREEN_TILT}° to the deck", fontsize=7.5)
    ax.text(RX - 55, CAM_Z, "camera\non pan/tilt", fontsize=7, ha="right", va="center")
    vdim(ax, -15, 0, Z_BOTTOM, f"{Z_BOTTOM}")
    vdim(ax, -15, Z_BOTTOM, Z_MIDDLE, f"{Z_MIDDLE - Z_BOTTOM}")
    vdim(ax, -15, Z_MIDDLE, Z_TOP, f"{Z_TOP - Z_MIDDLE}")
    vdim(ax, -45, 0, OVERALL, f"overall ≈ {OVERALL:.0f}")
    vdim(ax, L + 18, Z_DECK, Z_RISER_TOP, f"riser {RISER_LEN}", side="right")
    level(ax, SCREEN_TOP_Z, SCREEN_BACK_X + 5, L + 45, f"screen top {SCREEN_TOP_Z:.0f}")
    level(ax, CAM_Z, RX - 15, L + 45, f"camera {CAM_Z:.0f}")
    level(ax, Z_DECK, L + 5, L + 45, f"top floor {Z_DECK}")
    hdim(ax, 0, L, -20, f"plate {L}")
    hdim(ax, AXLE_X[0], AXLE_X[1], -42, f"wheelbase {AXLE_X[1] - AXLE_X[0]}")
    ax.text(0, -70, "FRONT", fontsize=8.5, fontweight="bold")
    ax.text(L, -70, "BACK", fontsize=8.5, fontweight="bold", ha="right")
    ax.set_aspect("equal")
    ax.set_xlim(-75, L + 120)
    ax.set_ylim(-80, OVERALL + 30)
    ax.axis("off")
    ax.set_title("Side, from the left", fontsize=10)


def front_view(ax):
    for name, z in (("bottom", Z_BOTTOM), ("middle", Z_MIDDLE), ("top", Z_TOP)):
        ax.add_patch(Rectangle((0, z), W, PLATE_T[name], fc=ACRYLIC, ec="k", lw=0.6))
    for z0 in (Z_BOTTOM + PLATE_T["bottom"], Z_MIDDLE + PLATE_T["middle"]):
        for y in (0, W - POST_Y):
            ax.add_patch(Rectangle((y, z0), POST_Y, SEG, fc=ALU, ec="k", lw=0.5))
    for yc in WHEEL_YC:
        ax.add_patch(Rectangle((yc - WHEEL_W / 2, 0), WHEEL_W, 2 * WHEEL_R, fc="#555", ec="k", lw=0.6))
    for y in (0, W - MOTOR_LEN):
        ax.add_patch(Rectangle((y, WHEEL_R - MOTOR_D / 2), MOTOR_LEN, MOTOR_D, fc=MOTOR, ec="k", lw=0.4))
    sh = SCREEN_TOP_Z - Z_DECK - SCREEN_LIFT
    ax.add_patch(Rectangle((RY, SCREEN_TOP_Z), RDY, Z_RISER_TOP - SCREEN_TOP_Z, fc=ALU, ec="k", lw=0.5))
    ax.add_patch(Rectangle(((W - SCREEN_W) / 2, Z_DECK + SCREEN_LIFT), SCREEN_W, sh, fc=DARK, ec="k", lw=0.5))
    ax.text(
        W / 2,
        Z_DECK + SCREEN_LIFT + sh / 2,
        f'10.1" screen\n{SCREEN_W} wide',
        color="w",
        ha="center",
        va="center",
        fontsize=8,
    )
    cw, ch = CAM_BOX[1], CAM_BOX[2]
    ax.add_patch(Rectangle((W / 2 - cw / 2, CAM_Z - ch / 2), cw, ch, fc="#333"))
    ax.add_patch(Rectangle((W / 2 - LIDAR_D / 2, Z_LIDAR_BASE), LIDAR_D, LIDAR_H, fc="#111"))
    ax.plot([-90, W + 90], [Z_SCAN, Z_SCAN], color=RED, lw=0.7, ls="--")
    ax.axhline(0, color="k", lw=1.2)
    hdim(ax, 0, W, -20, f"plate {W}")
    hdim(ax, WHEEL_YC[0], WHEEL_YC[1], -42, f"track {WHEEL_YC[1] - WHEEL_YC[0]:.0f}")
    over = WHEEL_YC[1] - WHEEL_YC[0] + WHEEL_W
    hdim(ax, WHEEL_YC[0] - WHEEL_W / 2, WHEEL_YC[1] + WHEEL_W / 2, -64, f"over wheels {over:.0f}")
    ax.set_aspect("equal")
    ax.set_xlim(-100, W + 100)
    ax.set_ylim(-80, OVERALL + 30)
    ax.axis("off")
    ax.set_title("Front", fontsize=10)


def page_elevations(pdf):
    fig = a4()
    frame(
        fig,
        "Side and front",
        2,
        f"floors at {Z_BOTTOM}, {Z_MIDDLE}, {Z_TOP} mm (undersides); screen at 65° to the deck "
        f"({SCREEN_TILT}° back from vertical) on its own stands",
    )
    side_view(fig.add_axes([0.02, 0.08, 0.56, 0.80]))
    front_view(fig.add_axes([0.58, 0.08, 0.40, 0.80]))
    pdf.savefig(fig)
    return fig


def page_top(pdf):
    fig = a4()
    frame(
        fig,
        "Top view",
        3,
        f"wheels 10 mm outside the plate sides; the screen fits the width with {(W - SCREEN_W) / 2:.0f} mm "
        "to spare each side",
    )
    ax = fig.add_axes([0.05, 0.08, 0.9, 0.83])
    ax.add_patch(Rectangle((0, 0), L, W, fc=ACRYLIC, ec="k", lw=1))
    for x in (0, L - POST_X):
        for y in (0, W - POST_Y):
            ax.add_patch(Rectangle((x, y), POST_X, POST_Y, fc=ALU, ec="k", lw=0.5))
    for xa in AXLE_X:
        for yc in WHEEL_YC:
            ax.add_patch(Rectangle((xa - WHEEL_R, yc - WHEEL_W / 2), 2 * WHEEL_R, WHEEL_W, fc="#555", ec="k", lw=0.6))
    ax.add_patch(Rectangle((SCREEN_X0, (W - SCREEN_W) / 2), SCREEN_BACK_X - SCREEN_X0, SCREEN_W, fc=DARK, alpha=0.85))
    ax.text(
        (SCREEN_X0 + SCREEN_BACK_X) / 2, W / 2, "screen", color="w", rotation=90, ha="center", va="center", fontsize=8
    )
    ax.add_patch(Rectangle((RX - SHELF[0], W / 2 - SHELF[1] / 2), SHELF[0], SHELF[1], fc=ACRYLIC, ec="k", lw=0.5))
    ax.add_patch(Rectangle((RX, RY), RDX, RDY, fc=ALU, ec="k"))
    ax.add_patch(Circle((RX + RDX / 2, W / 2), LIDAR_D / 2, fc="#111", alpha=0.85))
    ax.text(RX + RDX / 2, W / 2 + 28, "LiDAR on top", ha="center", fontsize=7)
    ax.text(RX - SHELF[0] / 2, W / 2 - SHELF[1] / 2 - 8, "camera shelf", ha="center", fontsize=7)
    ax.add_patch(Circle((275, 200), 11, fc=RED))
    ax.text(275, 214, "e-stop", ha="center", fontsize=7)
    hdim(ax, 0, L, -92, f"plate {L}")
    hdim(ax, AXLE_X[0] - WHEEL_R, AXLE_X[1] + WHEEL_R, -110, f"over wheels {AXLE_X[1] - AXLE_X[0] + 2 * WHEEL_R}")
    vdim(ax, -22, 0, W, f"plate {W}")
    vdim(ax, -45, WHEEL_YC[0], WHEEL_YC[1], f"track {WHEEL_YC[1] - WHEEL_YC[0]:.0f}")
    over = WHEEL_YC[1] - WHEEL_YC[0] + WHEEL_W
    vdim(ax, -68, WHEEL_YC[0] - WHEEL_W / 2, WHEEL_YC[1] + WHEEL_W / 2, f"over wheels {over:.0f}")
    ax.text(-4, W / 2, "FRONT", rotation=90, ha="right", va="center", fontsize=9, fontweight="bold")
    ax.set_aspect("equal")
    ax.set_xlim(-90, L + 30)
    ax.set_ylim(-125, W + 80)
    ax.axis("off")
    pdf.savefig(fig)
    return fig


def plate(ax, name, with_holes=True):
    ax.add_patch(Rectangle((0, 0), L, W, fc=ACRYLIC, ec="k", lw=1.0, alpha=0.45))
    for x in (0, L - POST_X):
        for y in (0, W - POST_Y):
            ax.add_patch(Rectangle((x, y), POST_X, POST_Y, fc="#ddd", ec="#888", lw=0.6, ls=":"))
    for x, y, dx, dy, label in ZONES[name]:
        ax.add_patch(Rectangle((x, y), dx, dy, fc="#e9f7ef", ec="#27ae60", ls="--", lw=0.7, alpha=0.9))
        ax.text(x + dx / 2, y + dy / 2, label, ha="center", va="center", fontsize=6, color="#1e8449")
    if name == "top":
        ax.add_patch(Rectangle((RX, RY), RDX, RDY, fc=ALU, ec="k", lw=0.5))
        ax.text(RX + RDX / 2, RY + RDY + 4, "riser", ha="center", fontsize=6)
    holes = HOLES[name] if with_holes else []
    for i, (x, y, d, _) in enumerate(holes, 1):
        ax.add_patch(Circle((x, y), d / 2, fc="w", ec=RED, lw=0.9))
        ax.plot([x - d / 2 - 3, x + d / 2 + 3], [y, y], color=RED, lw=0.3)
        ax.plot([x, x], [y - d / 2 - 3, y + d / 2 + 3], color=RED, lw=0.3)
        ax.text(x + d / 2 + 1.5, y + d / 2 + 1, str(i), fontsize=6.5, color=RED, fontweight="bold")
    hdim(ax, 0, L, W + 16, f"{L}", pos="above")
    vdim(ax, -14, 0, W, f"{W}")
    ax.plot(0, 0, "ko", ms=3)
    ax.text(3, 4, "0,0", fontsize=6.5)
    ax.text(0, -12, "FRONT  →  X", fontsize=7.5, fontweight="bold")
    ax.text(L, -12, "BACK", fontsize=7.5, fontweight="bold", ha="right")
    ax.text(L / 2, -24, "this edge is the robot's LEFT side (Y = 0)", fontsize=6.5, ha="center", color="#555")
    ax.set_aspect("equal")
    ax.set_xlim(-32, L + 8)
    ax.set_ylim(-30, W + 30)
    ax.axis("off")
    return holes


def page_placement(pdf):
    fig = a4()
    frame(fig, "What goes on each floor", 4, "seen from above; green = where a part sits, grey corners = posts")
    for i, name in enumerate(("bottom", "middle", "top")):
        ax = fig.add_axes([0.01 + i * 0.33, 0.13, 0.32, 0.72])
        plate(ax, name, with_holes=False)
        ax.set_title(f"{name} floor", fontsize=10)
    fig.text(
        0.03,
        0.1,
        "Under the bottom plate: the 4 motors on their brackets, axles at X 50 and 250.   "
        "Above the top floor: camera shelf and LiDAR plate on the riser.",
        fontsize=8,
    )
    pdf.savefig(fig)
    return fig


def page_drill(pdf, name, sheet):
    fig = a4()
    frame(
        fig,
        f"Drilling: {name} plate, cast acrylic {L} x {W} x {PLATE_T[name]} mm",
        sheet,
        "measure every hole from the FRONT-LEFT corner (0,0). Holes 1-4 are the same on all three plates.",
    )
    ax = fig.add_axes([0.02, 0.1, 0.58, 0.8])
    holes = plate(ax, name)
    tx = fig.add_axes([0.61, 0.1, 0.38, 0.8])
    tx.axis("off")
    rows = [[str(i), f"{x:g}", f"{y:g}", f"{d:g}", p] for i, (x, y, d, p) in enumerate(holes, 1)]
    t = tx.table(
        cellText=rows,
        colLabels=["#", "X", "Y", "Ø", "for"],
        loc="upper left",
        colWidths=[0.06, 0.09, 0.09, 0.08, 0.68],
        cellLoc="left",
    )
    style_table(t, 7.5)
    t.scale(1, 1.5)
    notes = (
        "Green dashed areas: drill the part's own holes by\n"
        "marking through the part (motor brackets, boards).\n"
        f"Bracket holes: hold a bracket on its post and check\nthe {BRACKET_OFF} mm offset before drilling.\n"
        "Acrylic: sharp bit, slow speed, wood under the plate,\n"
        "3 mm pilot first, step drill for 20-25 mm holes,\n"
        "washers both sides, don't over-tighten."
    )
    tx.text(0, 0.0, notes, fontsize=7.5, va="bottom", family="monospace")
    pdf.savefig(fig)
    return fig


def page_bom(pdf):
    fig = a4()
    frame(
        fig,
        "Bill of materials: needed, ordered, still to buy",
        8,
        "ordered = your 2026-12-24 orders RAM S181333, Makers 573572, Future 219108 (from the e-mails); red rows = buy",
    )
    ax = fig.add_axes([0.02, 0.09, 0.96, 0.83])
    ax.axis("off")
    rows, colours = [], []
    for part, need, have, where, shop, use in BOM:
        buy = max(0, need - have)
        rows.append(
            [part, str(need), f"{have}  {where}" if have else "-", str(buy) if buy else "", shop if buy else "", use]
        )
        colours.append(["#fdecea" if buy else "w"] * 6)
    t = ax.table(
        cellText=rows,
        colLabels=["part", "need", "ordered", "BUY", "from", "for"],
        cellColours=colours,
        loc="upper left",
        colWidths=[0.27, 0.05, 0.16, 0.05, 0.17, 0.30],
        cellLoc="left",
    )
    style_table(t, 7)
    t.scale(1, 1.3)
    pdf.savefig(fig)
    return fig


def stability():
    mass = [
        (1.4, WHEEL_R),  # motors + wheels
        (0.35, Z_BOTTOM + 30),  # battery
        (0.9, Z_BOTTOM + 15),  # bottom plate, drivers, posts
        (0.8, Z_MIDDLE + 15),  # middle plate, Pi, posts
        (0.7, Z_TOP + 5),  # top plate
        (0.75, (Z_DECK + SCREEN_TOP_Z) / 2),  # screen
        (0.35, CAM_Z),  # camera + servos
        (0.25, Z_LIDAR_BASE),  # LiDAR
        (0.3, Z_DECK + RISER_LEN / 2),  # riser + shelf
    ]
    m = sum(a for a, _ in mass)
    zc = sum(a * z for a, z in mass) / m
    side = math.degrees(math.atan((WHEEL_YC[1] - WHEEL_YC[0]) / 2 / zc))
    fore = math.degrees(math.atan((AXLE_X[1] - AXLE_X[0]) / 2 / zc))
    return m, zc, side, fore


def page_notes(pdf):
    fig = a4()
    frame(fig, "Assembly order and notes", 9)
    m, zc, side, fore = stability()
    text = f"""Assembly
 1. Bottom plate: drill it, bolt the 4 motor brackets underneath (M3 x 20), fit motors and wheels.
 2. Stand 4 post segments ({SEG} mm) on it, one corner bracket each: M5 x 10 into a T-nut on the post,
    M5 x 20 + washer + locknut through the plate.
 3. Bottom floor: battery (strap), MDD10A x 2 and XL4016 on M3 spacers, ESP32, Mini560s, fuse, terminal blocks.
 4. Middle plate on the posts, 4 more segments on it: at each corner ONE M5 x 20 goes through the bracket
    under the plate, the plate and the bracket on top. Pi 5 (zip ties), PCA9685 and IMU on spacers.
 5. Top plate on the upper posts, brackets underneath. Riser ({RISER_LEN} mm) with 2 brackets (holes 5, 6).
 6. Camera shelf on a bracket on the riser's front, pan/tilt on it; LiDAR plate on a bracket at the riser's top.
 7. Screen on its two stands (double-sided tape under the stands); e-stop in its 22 mm hole.

Numbers
 - Weight about {m:.1f} kg, centre of mass about {zc:.0f} mm high:
   tips at about {side:.0f}° sideways, {fore:.0f}° front-back.
 - LiDAR scan plane about {Z_SCAN:.0f} mm, camera about {CAM_Z:.0f} mm, overall about {OVERALL:.0f} mm.
 - V-slot used: 8 x {SEG} + {RISER_LEN} = {8 * SEG + RISER_LEN} mm of the 2000 mm ordered.

Check before cutting
 - Screen stands: 65° to the deck (RAM picture), drawn as {SCREEN_TILT}° back from vertical.
 - The LiDAR at {Z_SCAN:.0f} mm sees nothing lower: low tables, the bed frame, cables on the floor. The camera's
   depth obstacles (8-30 cm above the floor) cover part of that; drive slowly near furniture at first.
 - The LD06 cable must reach the Pi on the middle floor (about 35 cm): F-F jumpers on the Pi's UART or an extension.
 - Board, LiDAR and bracket-hole sizes are approximate: mark through the real parts.
 - The simulator model follows once it is built: track {WHEEL_YC[1] - WHEEL_YC[0]:.0f}, body {L} x {W},
   LiDAR {Z_SCAN:.0f} mm, camera {CAM_Z:.0f} mm.
"""
    fig.text(0.04, 0.88, text, fontsize=9, va="top", family="monospace")
    pdf.savefig(fig)
    return fig


def check():
    for name, holes in HOLES.items():
        for x, y, d, p in holes:
            edge = min(x, y, L - x, W - y) - d / 2
            assert edge >= 6, (name, p, edge)
        for i in range(len(holes)):
            for j in range(i + 1, len(holes)):
                (x1, y1, d1, p1), (x2, y2, d2, p2) = holes[i], holes[j]
                assert math.hypot(x1 - x2, y1 - y2) - (d1 + d2) / 2 >= 4, (name, p1, p2)
    assert SCREEN_W <= W, "the screen is wider than the plates"
    assert abs(min(z for _, z in screen_corners()) - (Z_DECK + SCREEN_LIFT)) < 0.01, (
        "the screen does not rest on its stands"
    )
    assert min(z for _, z in stand_profile()) == Z_DECK, "the stands do not stand on the top floor"
    assert max(x for x, _ in stand_profile()) < RX - SHELF[0], "the stands run into the camera shelf"
    assert RX - SHELF[0] > SCREEN_BACK_X, "the screen hits the camera shelf"
    assert SHELF_Z + SHELF[2] + PANTILT_H > SCREEN_TOP_Z, "the camera sits lower than the screen top"
    assert CAM_Z + CAM_BOX[2] / 2 < Z_SCAN and SCREEN_TOP_Z < Z_SCAN, "something crosses the LiDAR scan"
    assert 8 * SEG + RISER_LEN <= 2000 - 20, "not enough V-slot (2 m, with saw cuts)"
    for part, need, have, *_ in BOM:
        assert need >= 0 and have >= 0, part


def main(png_dir: Path | None = None) -> None:
    check()
    with PdfPages(OUT) as pdf:
        figs = [page_3d(pdf), page_elevations(pdf), page_top(pdf), page_placement(pdf)]
        figs += [page_drill(pdf, n, s) for n, s in (("bottom", 5), ("middle", 6), ("top", 7))]
        figs += [page_bom(pdf), page_notes(pdf)]
        pdf.infodict()["Title"] = "design"
    if png_dir:
        png_dir.mkdir(parents=True, exist_ok=True)
        for i, f in enumerate(figs, 1):
            f.savefig(png_dir / f"design_{i}.png", dpi=80)
    print(OUT)


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else None)
