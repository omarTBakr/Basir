"""Draw the robot frame design (3D views, 2D drawings, drilling plans, materials) into design.pdf.

Run: python robot/hardware/design.py  -> robot/hardware/design.pdf

Every size is in millimetres. Plate coordinates: X from the plate's FRONT edge towards the back, Y from its LEFT
edge towards the right (looking from behind the robot, as when driving it). Z is height above the floor.
The footprint matches the simulator model (robot/ros/src/basir_robot_description/urdf/basir_robot.urdf.xacro):
track 300, wheelbase 200, 130 mm wheels.
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from matplotlib.patches import Circle, Rectangle  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # noqa: E402

OUT = Path(__file__).with_name("design.pdf")

# ---- the design --------------------------------------------------------------------------------------------------
L, W = 320, 220  # every plate: length (front-back) x width (left-right)
PLATE_T = {"bottom": 6, "middle": 5, "top": 5}
POST_SEG = 100  # each 2040 post segment between two plates
POST_X, POST_Y = 40, 20  # a post's footprint in a corner (40 along the length, 20 across)
Z_BOTTOM = 85  # underside of the bottom plate above the floor
Z_MIDDLE = Z_BOTTOM + PLATE_T["bottom"] + POST_SEG  # underside of the middle plate
Z_TOP = Z_MIDDLE + PLATE_T["middle"] + POST_SEG  # underside of the top plate
Z_TOP_SURFACE = Z_TOP + PLATE_T["top"]
LIDAR_D, LIDAR_H, LIDAR_SCAN = 40, 34, 20  # LD06: footprint, height, scan plane above its base (approx.)
MAST_LEN = 840
MAST_X0 = L  # the mast stands right behind the rear edge: X 320..340, Y 90..130
MAST_Y0 = (W - 40) / 2
WHEEL_R, WHEEL_W = 65, 60
WHEELBASE, TRACK = 200, 300
AXLE_X = (L / 2 - WHEELBASE / 2, L / 2 + WHEELBASE / 2)  # 60, 260
WHEEL_YC = (W / 2 - TRACK / 2, W / 2 + TRACK / 2)  # -40, 260
MOTOR_D, MOTOR_LEN = 37, 75
SCREEN = (250, 160, 25)  # 10.1" HDMI screen, approx. width x height x depth
SCREEN_ZC = 650
CAM_Z = 990

BRACKET_OFF = 11  # corner bracket: plate hole centre this far from the post face (check against yours)

# Holes common to all three plates, so any plate can go in any layer.
COMMON = [
    *[(x, y, 5.5, "post corner bracket (M5)") for x in (30, L - 30) for y in (POST_Y + BRACKET_OFF, W - POST_Y - BRACKET_OFF)],
    *[(L - BRACKET_OFF, y, 5.5, "mast corner bracket (M5)") for y in (MAST_Y0 + 10, MAST_Y0 + 30)],
]
HOLES = {
    "bottom": [
        (AXLE_X[0], W / 2, 10, "motor wires up (front pair)"),
        (AXLE_X[1], W / 2, 10, "motor wires up (rear pair)"),
    ],
    "middle": [
        *[(x, y, 4, "zip tie, Pi 5 in its case") for x in (75, 115) for y in (72, 148)],
        (230, 50, 20, "cables up/down (left)"),
        (230, 170, 20, "cables up/down (right)"),
    ],
    "top": [
        (150, W / 2, 10, "LiDAR cable"),
        (L - 25, W / 2, 10, "screen + camera cables to the mast"),
        (255, 190, 22, "emergency stop LA38 (22 mm)"),
    ],
}
# Areas where a part sits; its own screw holes are marked through the part itself.
ZONES = {
    "bottom": [
        *[(AXLE_X[i] - 20, 0 if s == 0 else W - 45, 40, 45, "motor bracket\n(mark through)") for i in (0, 1) for s in (0, 1)],
        (85, 10, 84, 62, "MDD10A #1"),
        (85, 85, 84, 50, "battery 3S2P"),
        (85, 148, 84, 62, "MDD10A #2"),
        (180, 10, 55, 30, "ESP32"),
        (180, 50, 60, 45, "XL4016 6 V"),
        (180, 105, 60, 45, "3x Mini560\n+ fuse"),
    ],
    "middle": [
        (47, 77, 96, 66, "Pi 5 in case"),
        (154, 99, 22, 17, "IMU\n(centre)"),
        (199, 97, 62, 26, "PCA9685"),
    ],
    "top": [
        (120 - LIDAR_D / 2, W / 2 - LIDAR_D / 2, LIDAR_D, LIDAR_D, "LD06 LiDAR\n(mark through)"),
    ],
}


def all_holes(plate: str) -> list[tuple[float, float, float, str]]:
    return COMMON + HOLES[plate]


# ---- 3D helpers -------------------------------------------------------------------------------------------------
def box(ax, x, y, z, dx, dy, dz, color, alpha=1.0):
    p = [
        [(x, y, z), (x + dx, y, z), (x + dx, y + dy, z), (x, y + dy, z)],
        [(x, y, z + dz), (x + dx, y, z + dz), (x + dx, y + dy, z + dz), (x, y + dy, z + dz)],
        [(x, y, z), (x + dx, y, z), (x + dx, y, z + dz), (x, y, z + dz)],
        [(x, y + dy, z), (x + dx, y + dy, z), (x + dx, y + dy, z + dz), (x, y + dy, z + dz)],
        [(x, y, z), (x, y + dy, z), (x, y + dy, z + dz), (x, y, z + dz)],
        [(x + dx, y, z), (x + dx, y + dy, z), (x + dx, y + dy, z + dz), (x + dx, y, z + dz)],
    ]
    ax.add_collection3d(Poly3DCollection(p, facecolor=color, edgecolor="k", linewidths=0.3, alpha=alpha))


def cyl_y(ax, xc, yc0, zc, r, length, color, n=24):
    """A cylinder whose axis runs along Y (a wheel or a motor)."""
    pts = [(xc + r * math.cos(2 * math.pi * i / n), zc + r * math.sin(2 * math.pi * i / n)) for i in range(n)]
    faces = [[(px, yc0, pz) for px, pz in pts], [(px, yc0 + length, pz) for px, pz in pts]]
    for i in range(n):
        (a, b), (c, d) = pts[i], pts[(i + 1) % n]
        faces.append([(a, yc0, b), (c, yc0, d), (c, yc0 + length, d), (a, yc0 + length, b)])
    ax.add_collection3d(Poly3DCollection(faces, facecolor=color, edgecolor="none", alpha=1.0))


def cyl_z(ax, xc, yc, z0, r, h, color, n=24):
    pts = [(xc + r * math.cos(2 * math.pi * i / n), yc + r * math.sin(2 * math.pi * i / n)) for i in range(n)]
    faces = [[(px, py, z0) for px, py in pts], [(px, py, z0 + h) for px, py in pts]]
    for i in range(n):
        (a, b), (c, d) = pts[i], pts[(i + 1) % n]
        faces.append([(a, b, z0), (c, d, z0), (c, d, z0 + h), (a, b, z0 + h)])
    ax.add_collection3d(Poly3DCollection(faces, facecolor=color, edgecolor="none"))


ACRYLIC, ALU, BLACK, RED = "#9fd3f0", "#b8b8b8", "#333333", "#d33"


def draw_robot(ax):
    for name, z in (("bottom", Z_BOTTOM), ("middle", Z_MIDDLE), ("top", Z_TOP)):
        box(ax, 0, 0, z, L, W, PLATE_T[name], ACRYLIC, 0.55)
    for z0 in (Z_BOTTOM + PLATE_T["bottom"], Z_MIDDLE + PLATE_T["middle"]):
        for x in (0, L - POST_X):
            for y in (0, W - POST_Y):
                box(ax, x, y, z0, POST_X, POST_Y, POST_SEG, ALU)
    box(ax, MAST_X0, MAST_Y0, Z_BOTTOM, 20, 40, MAST_LEN, ALU)
    for xa in AXLE_X:
        for yc in WHEEL_YC:
            cyl_y(ax, xa, yc - WHEEL_W / 2, WHEEL_R, WHEEL_R, WHEEL_W, BLACK)
        cyl_y(ax, xa, 0, WHEEL_R, MOTOR_D / 2, MOTOR_LEN, "#c9a227")
        cyl_y(ax, xa, W - MOTOR_LEN, WHEEL_R, MOTOR_D / 2, MOTOR_LEN, "#c9a227")
    box(ax, 85, 85, Z_BOTTOM + 6, 84, 50, 70, "#2a7")  # battery
    box(ax, 47, 77, Z_MIDDLE + 5, 96, 66, 30, "#c33", 0.9)  # Pi in case
    cyl_z(ax, 120, W / 2, Z_TOP_SURFACE, LIDAR_D / 2, LIDAR_H, "#222")
    cyl_z(ax, 255, 190, Z_TOP_SURFACE, 20, 30, RED)  # e-stop
    sw, sh, sd = SCREEN
    box(ax, MAST_X0 - sd - 4, W / 2 - sw / 2, SCREEN_ZC - sh / 2, sd, sw, sh, "#223")
    box(ax, MAST_X0 - 4, W / 2 - 60, SCREEN_ZC - 40, 4, 120, 80, ACRYLIC, 0.8)  # screen plate
    top = Z_BOTTOM + MAST_LEN
    box(ax, MAST_X0 - 40, W / 2 - 30, top, 80, 60, 4, ACRYLIC, 0.8)  # camera cap
    box(ax, MAST_X0 - 10, W / 2 - 20, top + 4, 40, 20, 40, "#226")  # pan servo
    box(ax, MAST_X0 - 15, W / 2 - 35, CAM_Z - 25, 30, 70, 50, "#444")  # camera
    ax.set_xlim(-60, 380)
    ax.set_ylim(-110, 330)
    ax.set_zlim(0, 1020)
    ax.set_box_aspect((440, 440, 1020))
    ax.set_xlabel("X back (mm)")
    ax.set_ylabel("Y right (mm)")
    ax.set_zlabel("Z (mm)")


# ---- 2D helpers -------------------------------------------------------------------------------------------------
def hdim(ax, x0, x1, y, text, above=True):
    ax.annotate("", (x0, y), (x1, y), arrowprops={"arrowstyle": "<->", "lw": 0.7})
    ax.text((x0 + x1) / 2, y + (4 if above else -4), text, ha="center", va="bottom" if above else "top", fontsize=7)


def vdim(ax, x, y0, y1, text, left=True):
    ax.annotate("", (x, y0), (x, y1), arrowprops={"arrowstyle": "<->", "lw": 0.7})
    ax.text(x + (-4 if left else 4), (y0 + y1) / 2, text, ha="right" if left else "left", va="center", fontsize=7, rotation=90)


def page_title(fig, title, sub=""):
    fig.suptitle(title, fontsize=14, fontweight="bold", x=0.02, ha="left")
    if sub:
        fig.text(0.02, 0.925, sub, fontsize=8, ha="left", color="#444")


def a4(landscape=True):
    return plt.figure(figsize=(11.69, 8.27) if landscape else (8.27, 11.69))


def side_view(ax):
    """Seen from the left side: X left-to-right is front-to-back, Z up."""
    for name, z in (("bottom", Z_BOTTOM), ("middle", Z_MIDDLE), ("top", Z_TOP)):
        ax.add_patch(Rectangle((0, z), L, PLATE_T[name], fc=ACRYLIC, ec="k", lw=0.6))
        ax.text(POST_X + 4, z + PLATE_T[name] + 3, f"{name} plate {PLATE_T[name]} mm", ha="left", fontsize=6.5)
    for z0 in (Z_BOTTOM + PLATE_T["bottom"], Z_MIDDLE + PLATE_T["middle"]):
        for x in (0, L - POST_X):
            ax.add_patch(Rectangle((x, z0), POST_X, POST_SEG, fc=ALU, ec="k", lw=0.5))
    ax.add_patch(Rectangle((MAST_X0, Z_BOTTOM), 20, MAST_LEN, fc=ALU, ec="k", lw=0.6))
    for xa in AXLE_X:
        ax.add_patch(Circle((xa, WHEEL_R), WHEEL_R, fc="#555", ec="k", lw=0.6))
        ax.add_patch(Circle((xa, WHEEL_R), MOTOR_D / 2, fc="#c9a227", ec="k", lw=0.4))
    ax.add_patch(Rectangle((120 - LIDAR_D / 2, Z_TOP_SURFACE), LIDAR_D, LIDAR_H, fc="#222"))
    sw, sh, sd = SCREEN
    ax.add_patch(Rectangle((MAST_X0 - sd - 4, SCREEN_ZC - sh / 2), sd, sh, fc="#223"))
    top = Z_BOTTOM + MAST_LEN
    ax.add_patch(Rectangle((MAST_X0 - 40, top), 80, 4, fc=ACRYLIC, ec="k", lw=0.4))
    ax.add_patch(Rectangle((MAST_X0 - 10, top + 4), 40, 40, fc="#226"))
    ax.add_patch(Rectangle((MAST_X0 - 15, CAM_Z - 25), 30, 50, fc="#444"))
    scan = Z_TOP_SURFACE + LIDAR_SCAN
    ax.plot([-80, 420], [scan, scan], "r--", lw=0.6)
    ax.text(-85, scan + 6, f"LiDAR scan ≈ {scan} mm", color="r", fontsize=7)
    ax.axhline(0, color="k", lw=1)
    x_d = -40
    vdim(ax, x_d, 0, Z_BOTTOM, f"{Z_BOTTOM}")
    vdim(ax, x_d, Z_BOTTOM, Z_MIDDLE, f"{Z_MIDDLE - Z_BOTTOM}")
    vdim(ax, x_d, Z_MIDDLE, Z_TOP, f"{Z_TOP - Z_MIDDLE}")
    vdim(ax, -15, 0, CAM_Z + 25, f"overall ≈ {CAM_Z + 25} mm", left=True)
    vdim(ax, 380, Z_BOTTOM, Z_BOTTOM + MAST_LEN, f"mast {MAST_LEN}", left=False)
    ax.text(MAST_X0 - sd - 10, SCREEN_ZC, f"10\" screen\ncentre {SCREEN_ZC}", ha="right", va="center", fontsize=7)
    ax.text(MAST_X0 - 20, CAM_Z, f"camera ≈ {CAM_Z}", ha="right", va="center", fontsize=7)
    hdim(ax, 0, L, -25, f"plate {L}", above=False)
    hdim(ax, AXLE_X[0], AXLE_X[1], -50, f"wheelbase {WHEELBASE}", above=False)
    ax.text(0, -95, "FRONT", fontsize=8, fontweight="bold")
    ax.text(L, -95, "BACK", fontsize=8, fontweight="bold", ha="right")
    ax.set_aspect("equal")
    ax.set_xlim(-90, 430)
    ax.set_ylim(-105, 1040)
    ax.axis("off")
    ax.set_title("Side view (from the left)", fontsize=10)


def front_view(ax):
    """Seen from the front: Y left-to-right, Z up."""
    for name, z in (("bottom", Z_BOTTOM), ("middle", Z_MIDDLE), ("top", Z_TOP)):
        ax.add_patch(Rectangle((0, z), W, PLATE_T[name], fc=ACRYLIC, ec="k", lw=0.6))
    for z0 in (Z_BOTTOM + PLATE_T["bottom"], Z_MIDDLE + PLATE_T["middle"]):
        for y in (0, W - POST_Y):
            ax.add_patch(Rectangle((y, z0), POST_Y, POST_SEG, fc=ALU, ec="k", lw=0.5))
    ax.add_patch(Rectangle((MAST_Y0, Z_TOP_SURFACE), 40, MAST_LEN - (Z_TOP_SURFACE - Z_BOTTOM), fc=ALU, ec="k", lw=0.6))
    for yc in WHEEL_YC:
        ax.add_patch(Rectangle((yc - WHEEL_W / 2, 0), WHEEL_W, 2 * WHEEL_R, fc="#555", ec="k", lw=0.6))
    ax.add_patch(Rectangle((0, WHEEL_R - MOTOR_D / 2), MOTOR_LEN, MOTOR_D, fc="#c9a227", ec="k", lw=0.4))
    ax.add_patch(Rectangle((W - MOTOR_LEN, WHEEL_R - MOTOR_D / 2), MOTOR_LEN, MOTOR_D, fc="#c9a227", ec="k", lw=0.4))
    ax.add_patch(Rectangle((W / 2 - LIDAR_D / 2, Z_TOP_SURFACE), LIDAR_D, LIDAR_H, fc="#222"))
    sw, sh, _ = SCREEN
    ax.add_patch(Rectangle((W / 2 - sw / 2, SCREEN_ZC - sh / 2), sw, sh, fc="#223"))
    ax.text(W / 2, SCREEN_ZC, "screen", color="w", ha="center", va="center", fontsize=8)
    ax.add_patch(Rectangle((W / 2 - 35, CAM_Z - 25), 70, 50, fc="#444"))
    ax.axhline(0, color="k", lw=1)
    hdim(ax, 0, W, -25, f"plate {W}", above=False)
    hdim(ax, WHEEL_YC[0] - WHEEL_W / 2, WHEEL_YC[1] + WHEEL_W / 2, -80, f"over wheels {TRACK + WHEEL_W}", above=False)
    hdim(ax, WHEEL_YC[0], WHEEL_YC[1], -52, f"track {TRACK}", above=False)
    ax.set_aspect("equal")
    ax.set_xlim(-120, 340)
    ax.set_ylim(-105, 1040)
    ax.axis("off")
    ax.set_title("Front view", fontsize=10)


def plate_drawing(ax, plate):
    ax.add_patch(Rectangle((0, 0), L, W, fc=ACRYLIC, ec="k", lw=1.0, alpha=0.5))
    for x in (0, L - POST_X):
        for y in (0, W - POST_Y):
            ax.add_patch(Rectangle((x, y), POST_X, POST_Y, fc="none", ec="#777", ls=":", lw=0.8))
    for x, y, w, h, label in ZONES[plate]:
        ax.add_patch(Rectangle((x, y), w, h, fc="none", ec="#2a7", ls="--", lw=0.7))
        ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=5.5, color="#185")
    holes = all_holes(plate)
    for i, (x, y, d, _) in enumerate(holes, 1):
        ax.add_patch(Circle((x, y), d / 2, fc="w", ec="r", lw=0.8))
        ax.plot([x - d / 2 - 2, x + d / 2 + 2], [y, y], "r-", lw=0.3)
        ax.plot([x, x], [y - d / 2 - 2, y + d / 2 + 2], "r-", lw=0.3)
        ax.text(x + d / 2 + 1.5, y + d / 2 + 1.5, str(i), fontsize=6, color="r")
    hdim(ax, 0, L, W + 12, f"{L}")
    vdim(ax, -12, 0, W, f"{W}")
    ax.annotate("FRONT", (0, -18), fontsize=8, fontweight="bold")
    ax.annotate("BACK", (L, -18), fontsize=8, fontweight="bold", ha="right")
    ax.text(L / 2, -18, "this edge = robot's LEFT side (Y = 0)", fontsize=6.5, ha="center", color="#444")
    ax.plot(0, 0, "ko", ms=3)
    ax.text(2, 3, "0,0", fontsize=6)
    ax.set_aspect("equal")
    ax.set_xlim(-45, L + 15)
    ax.set_ylim(-28, W + 30)
    ax.axis("off")
    return holes


# ---- pages ------------------------------------------------------------------------------------------------------
def page_3d(pdf):
    fig = a4()
    page_title(fig, "Basir robot frame: 3D", "three identical 320 × 220 acrylic plates, 2040 post segments between them, mast at the back. "
               "Approximate shapes; sizes in mm.")
    for i, (elev, azim, t) in enumerate(((20, -135, "front-left"), (18, 45, "back-right"))):
        ax = fig.add_subplot(1, 2, i + 1, projection="3d")
        draw_robot(ax)
        ax.view_init(elev=elev, azim=azim)
        ax.set_title(t, fontsize=10)
        ax.tick_params(labelsize=6)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.9, bottom=0.03, wspace=0.0)
    pdf.savefig(fig)
    return fig


def page_elevations(pdf):
    fig = a4()
    page_title(fig, "2D: side and front", f"plate undersides at {Z_BOTTOM}, {Z_MIDDLE}, {Z_TOP} mm; "
               f"posts {POST_SEG} mm each; mast {MAST_LEN} mm from the bottom plate's underside")
    side_view(fig.add_axes([0.02, 0.03, 0.55, 0.86]))
    front_view(fig.add_axes([0.58, 0.03, 0.40, 0.86]))
    pdf.savefig(fig)
    return fig


def page_top(pdf):
    fig = a4()
    page_title(fig, "2D: top view (footprint)", "wheels 10 mm outside the plate sides; mast and screen behind the rear edge")
    ax = fig.add_axes([0.08, 0.06, 0.84, 0.82])
    ax.add_patch(Rectangle((0, 0), L, W, fc=ACRYLIC, ec="k", lw=1))
    for x in (0, L - POST_X):
        for y in (0, W - POST_Y):
            ax.add_patch(Rectangle((x, y), POST_X, POST_Y, fc=ALU, ec="k", lw=0.5))
    for xa in AXLE_X:
        for yc in WHEEL_YC:
            ax.add_patch(Rectangle((xa - WHEEL_R, yc - WHEEL_W / 2), 2 * WHEEL_R, WHEEL_W, fc="#555", ec="k", lw=0.6))
        ax.add_patch(Rectangle((xa - MOTOR_D / 2, 0), MOTOR_D, MOTOR_LEN, fc="#c9a227", ec="k", lw=0.4, alpha=0.7))
        ax.add_patch(Rectangle((xa - MOTOR_D / 2, W - MOTOR_LEN), MOTOR_D, MOTOR_LEN, fc="#c9a227", ec="k", lw=0.4, alpha=0.7))
    ax.add_patch(Rectangle((MAST_X0, MAST_Y0), 20, 40, fc=ALU, ec="k"))
    sw, _, sd = SCREEN
    ax.add_patch(Rectangle((MAST_X0 - sd - 4, W / 2 - sw / 2), sd, sw, fc="#223", alpha=0.35))
    ax.add_patch(Circle((120, W / 2), LIDAR_D / 2, fc="#222"))
    ax.text(120, W / 2 + 26, "LiDAR", ha="center", fontsize=7)
    ax.text(MAST_X0 - sd / 2, W / 2 - sw / 2 - 8, "screen above (≥ 570 mm)", ha="center", fontsize=6.5)
    hdim(ax, 0, L, WHEEL_YC[1] + WHEEL_W / 2 + 12, f"plate {L}")
    hdim(ax, AXLE_X[0], AXLE_X[1], -95, f"wheelbase {WHEELBASE}", above=False)
    hdim(ax, AXLE_X[0] - WHEEL_R, AXLE_X[1] + WHEEL_R, -115, f"over wheels {WHEELBASE + 2 * WHEEL_R}", above=False)
    vdim(ax, -15, 0, W, f"plate {W}")
    vdim(ax, -45, WHEEL_YC[0], WHEEL_YC[1], f"track {TRACK}")
    vdim(ax, -75, WHEEL_YC[0] - WHEEL_W / 2, WHEEL_YC[1] + WHEEL_W / 2, f"over wheels {TRACK + WHEEL_W}")
    ax.text(-5, W / 2, "FRONT", rotation=90, ha="right", va="center", fontsize=9, fontweight="bold")
    ax.set_aspect("equal")
    ax.set_xlim(-100, 400)
    ax.set_ylim(-130, 320)
    ax.axis("off")
    pdf.savefig(fig)
    return fig


def page_plate(pdf, plate):
    fig = a4()
    t = PLATE_T[plate]
    page_title(fig, f"Drilling: {plate} plate, cast acrylic {L} × {W} × {t} mm",
               "measure from the FRONT-LEFT corner (0,0): X along the long edge, Y along the short edge. "
               "Holes 1–6 are on every plate.")
    ax = fig.add_axes([0.02, 0.06, 0.60, 0.82])
    holes = plate_drawing(ax, plate)
    tx = fig.add_axes([0.63, 0.06, 0.36, 0.82])
    tx.axis("off")
    rows = [[str(i), f"{x:g}", f"{y:g}", f"{d:g}", p] for i, (x, y, d, p) in enumerate(holes, 1)]
    table = tx.table(cellText=rows, colLabels=["#", "X", "Y", "Ø", "for"], loc="upper left",
                     colWidths=[0.06, 0.1, 0.1, 0.09, 0.65], cellLoc="left")
    table.auto_set_font_size(False)
    table.set_fontsize(7)
    table.scale(1, 1.35)
    notes = [
        "Green dashed: where a part sits. Drill its own holes",
        "by marking through the part (motor brackets, boards).",
        "Grey dotted corners: where the 2040 posts stand.",
        "Corner bracket holes (1–4, 5–6): hold a bracket",
        f"against its post and check the {BRACKET_OFF} mm before drilling.",
        "Acrylic: drill slowly, sharp bit, wood backing under,",
        "start with 3 mm then open up; ≥ 6 mm from any edge;",
        "washers under nuts, don't over-tighten.",
    ]
    tx.text(0, 0.02, "\n".join(notes), fontsize=7, va="bottom", family="monospace")
    pdf.savefig(fig)
    return fig


MATERIALS = [
    ("Acrylic (cast), 320 × 220 × 6 mm", "1", "bottom plate", "acrylic shop (Glim / El Seyouf)"),
    ("Acrylic (cast), 320 × 220 × 5 mm", "2", "middle + top plates", "acrylic shop"),
    ("Acrylic 4 mm, 120 × 80", "1", "screen plate on the mast", "acrylic shop"),
    ("Acrylic 4 mm, 80 × 60", "1", "camera cap on top of the mast", "acrylic shop"),
    ("V-slot 2040, 1 m", "2", "cut: bar A 8 × 100 posts; bar B 840 mast", "Future (re-check cart)"),
    ("SY2020 corner bracket", "21", "16 post joints, 4 mast, 1 camera cap", "RAM: 16 in cart, +5 to buy"),
    ("T-nut M5 for 2020 slot", "23", "brackets 21 + screen plate 2", "RAM: 32 in cart"),
    ("M5 × 10 screw + nut", "23", "bracket to post (into T-nut)", "Makers: 20 in cart, +1 set"),
    ("M5 × 20 screw + nut", "17", "bracket to plate (middle: one bolt clamps both)", "Makers: 20 in cart"),
    ("M3 × 10/20 screw + nut", "≈ 24", "motor brackets, boards", "Makers: 50 in cart"),
    ("Hex spacer M3 12 mm", "8", "PCA9685, IMU off the plate", "RAM: in cart"),
    ("JGB37-545 motor with bracket", "4", "under the bottom plate, axles X 60 / 260", "Makers: in cart"),
    ("Off-road wheel 130 × 60", "4", "", "Makers: in cart"),
    ("Zip ties, velcro, washers M5", "-", "Pi case, battery, cables", "any hardware shop"),
    ("Drill bits 3, 3.5, 5.5, 10 mm + step drill to 22 mm", "-", "holes; step drill for 20/22 mm", "hardware shop"),
]


def page_materials(pdf):
    fig = a4()
    page_title(fig, "Materials and cut list", "quantities for the frame only. \"In cart\" = on the shopping list; the RAM, Makers and Future carts were empty when last checked, so re-check before buying.")
    ax = fig.add_axes([0.02, 0.30, 0.96, 0.60])
    ax.axis("off")
    t = ax.table(cellText=[list(r) for r in MATERIALS], colLabels=["part", "qty", "use", "from"],
                 loc="upper left", colWidths=[0.33, 0.06, 0.36, 0.25], cellLoc="left")
    t.auto_set_font_size(False)
    t.set_fontsize(7.5)
    t.scale(1, 1.45)
    mass = [(2.5, 75), (0.6, Z_MIDDLE + 20), (0.6, Z_TOP_SURFACE + 15), (1.0, 200), (0.45, MAST_LEN / 2 + Z_BOTTOM),
            (0.6, SCREEN_ZC), (0.3, CAM_Z)]
    m = sum(a for a, _ in mass)
    zc = sum(a * z for a, z in mass) / m
    notes = [
        "How it goes together",
        f"1. Bottom plate: 4 motors under it (brackets), 4 post segments ({POST_SEG} mm) on it with a corner",
        "   bracket each (M5 × 10 into a T-nut on the post, M5 × 20 + nut through the plate).",
        "2. Middle plate on those posts; 4 more segments on it. At each corner ONE M5 × 20 goes through the",
        "   lower bracket (under the plate), the plate and the upper bracket (on top).",
        "3. Top plate on the upper posts, brackets underneath. Mast behind the rear edge, 2 brackets each to the",
        "   bottom and top plates (holes 5–6). Screen plate on the mast with 2 T-nuts; camera cap on a bracket.",
        "",
        f"Weight ≈ {m:.1f} kg, centre of mass ≈ {zc:.0f} mm high: tips at ≈ "
        f"{math.degrees(math.atan((TRACK / 2) / zc)):.0f}° sideways, ≈ {math.degrees(math.atan((WHEELBASE / 2) / zc)):.0f}° "
        "front-back. Keep the battery low and central; the screen no higher than shown.",
        "Sizes of the LiDAR, screen and bracket hole offset are approximate: check against the real parts first.",
    ]
    fig.text(0.03, 0.04, "\n".join(notes), fontsize=8, va="bottom", family="monospace")
    pdf.savefig(fig)
    return fig


def check():
    """Holes stay off the edges and clear of each other; every plate is the same rectangle."""
    for plate in PLATE_T:
        hs = all_holes(plate)
        for x, y, d, p in hs:
            edge = min(x, y, L - x, W - y) - d / 2
            assert edge >= 6, (plate, p, edge)
        for i in range(len(hs)):
            for j in range(i + 1, len(hs)):
                (x1, y1, d1, _), (x2, y2, d2, _) = hs[i], hs[j]
                assert math.hypot(x1 - x2, y1 - y2) - (d1 + d2) / 2 >= 4, (plate, hs[i], hs[j])
    assert 950 <= CAM_Z + 25 <= 1050


def main(png_dir: Path | None = None):
    check()
    with PdfPages(OUT) as pdf:
        figs = [page_3d(pdf), page_elevations(pdf), page_top(pdf)]
        figs += [page_plate(pdf, p) for p in ("bottom", "middle", "top")]
        figs.append(page_materials(pdf))
        info = pdf.infodict()
        info["Title"] = "design"
    if png_dir:
        for i, f in enumerate(figs, 1):
            f.savefig(png_dir / f"design_{i}.png", dpi=80)
    print(OUT)


if __name__ == "__main__":
    import sys

    main(Path(sys.argv[1]) if len(sys.argv) > 1 else None)
