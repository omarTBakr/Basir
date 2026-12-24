# ruff: noqa: E402, F403, F405  (the dimensions come from dims.py by star import, shared with model.py)
"""Draw the robot frame (the parts as their shop photos, 2D views, placement, drilling, bill of materials) into
design.pdf.

Run: python robot/mechanical_design/design.py [png_dir]  ->  robot/mechanical_design/design.pdf (and one PNG per page)

Sizes are millimetres. Plate coordinates: X from the plate's FRONT edge to the back, Y from its LEFT edge to the
right (left as seen when driving the robot), Z is height above the floor.

v2: three identical 300 x 260 plates; the 10" screen stands on the top floor on its own acrylic stands, the camera
(pan/tilt) and the LD06 LiDAR sit on a short 2040 riser behind it, the LiDAR highest so nothing crosses its scan.

The part pictures are the shops' own product photos (RAM, Makers, Future; the Lyra from Hollyland), kept in
robot/mechanical_design/parts/<key>.img and
git-ignored, as is design.pdf: the photos are the shops', so they stay on this machine. A missing photo prints as
"photo missing" and the rest of the PDF still builds.
"""

from __future__ import annotations

from datetime import date
import json
import math
from pathlib import Path
import sys
import textwrap

import matplotlib

matplotlib.use("Agg")
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Circle, Polygon, Rectangle
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageChops

OUT = Path(__file__).with_name("design.pdf")
PHOTOS = Path(__file__).with_name("parts")
TITLE = "Basir robot frame v2"

from dims import *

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
# ---- every bought part, with its shop photo (robot/mechanical_design/parts/<key>.img) -------------------------------
# (photo key, name, quantity, order or cart, where it goes)
PARTS = {
    "Electronics": [
        ("pi5", "Raspberry Pi 5, 16 GB", "1", "RAM S181333", "middle floor"),
        ("pi_case", "Aluminium case for the Pi 5", "1", "RAM S181333", "middle floor, 2 zip ties"),
        ("sd_card", "microSD 64 GB", "1", "RAM S181333", "in the Pi"),
        ("pi_psu", "Pi 27 W USB-C supply", "1", "RAM S181333", "bench power"),
        ("screen", '10.1" HDMI screen + 2 stands', "1", "RAM S181333", "top floor, 65°"),
        ("micro_hdmi", "Micro-HDMI to HDMI cable 1 m", "1", "Makers 573572", "Pi to screen"),
        ("lidar", "LD06 LiDAR kit (Okdo)", "1", "Makers 573572", "top of the riser"),
        ("lyra", "Hollyland Lyra 4K webcam", "1", "yours", "tilt bracket on the riser"),
        ("cp2102", "CP2102 USB-UART", "1", "RAM S181333", "LiDAR to the Pi"),
        ("imu", "IMU board", "1", "RAM S181333", "middle floor"),
        ("pca9685", "PCA9685 16-ch servo driver", "1", "Makers 573572", "middle floor"),
        ("esp32", "ESP32 30-pin, USB-C", "1", "Makers 573572", "bottom floor"),
        ("jumper", "Jumper wires M/F 20 cm", "1", "Makers 573572", "signals"),
    ],
    "Motion": [
        ("motor", "JGB37-545 12 V 70 rpm + bracket", "4", "Makers 573572", "under the bottom plate"),
        ("wheel", "Wheel 130 x 60 + 6 mm coupler", "4", "Makers 573572", "on the motors"),
        ("mdd10a", "Cytron MDD10A motor driver", "2", "Future 219108", "bottom floor"),
        ("mg995", "MG995 metal-gear servo", "2", "Makers 573572", "camera pan + tilt"),
        ("servo_bracket", "Pan/tilt servo bracket set", "1", "RAM S181333", "camera shelf"),
        ("servo_horn", "Metal round servo horn", "-", "Makers 573572", "pan/tilt"),
        ("servo_ext", "Servo extension 100 cm", "-", "Makers 573572", "servos down to the PCA9685"),
    ],
    "Power": [
        ("battery", "3S2P 12 V Li-ion pack with BMS", "1", "Makers 573572", "bottom floor"),
        ("charger", "3S 12.6 V 2 A charger", "1", "Makers 573572", "off the robot"),
        ("battery_pct", "3S battery % indicator", "1", "Makers 573572", "top floor"),
        ("estop", "LA38 emergency stop", "1", "Makers 573572", "top floor, 22 mm hole"),
        ("fuse", "Glass fuse 10 A", "-", "Makers 573572", "battery +"),
        ("fuse_holder", "Inline fuse holder", "1", "Makers 573572", "battery +"),
        ("terminal_block", "Terminal barrier block, 3-pin", "2", "Future 219108", "power split, bottom floor"),
        ("xl4016", "XL4016 8 A buck (servos 6 V)", "1", "Makers 573572", "bottom floor"),
        ("mini560", "Mini560 5 V 5 A buck", "3", "RAM S181333", "bottom floor"),
        ("speaker_wire", "Red/black power wire", "-", "RAM S181333", "power runs"),
        ("sm_conn", "SM 2-pin connectors", "-", "RAM S181333", "plug-apart joints"),
        ("heat_shrink", "Heat shrink 3 / 5 / 6 mm", "8 m", "Makers 573572", "every joint"),
    ],
    "Frame and fasteners": [
        ("vslot", "V-slot 2040, 1 m", "2", "Future 219108", "8 posts + riser"),
        ("sy2020", "Corner bracket 2020", "16", "RAM S181333", "posts to plates"),
        ("corner_bracket", "Cast L corner bracket", "4", "Future cart", "the last 4 joints"),
        ("tnut", "T-nut M5, slide-in", "32", "RAM S181333", "brackets to posts"),
        ("m5_set", "M5 screws + nuts, sets of 10", "-", "Makers 573572 + cart", "10 and 20 mm"),
        ("locknut", "M5 nylon locknut", "16", "Future cart", "plate bolts"),
        ("m3_set", "M3 screws + nuts, sets of 10", "-", "Makers 573572", "boards, motor brackets"),
        ("copper_spacer", "M3 copper spacer 10+6", "12", "Future cart", "MDD10A, XL4016"),
        ("hex_spacer", "M3 hex spacer 12 mm F/F", "8", "RAM S181333", "PCA9685, IMU"),
        ("zip_ties", "Zip tie kit, 100", "1", "Makers cart", "battery, Pi, cables"),
        ("tape", "Double-sided fibreglass tape", "1", "Makers cart", "stands, small boards"),
    ],
    "Tools": [
        ("stripper", "Wire stripper", "1", "RAM S181333", ""),
        ("drill_tip", "Drill tips 3 / 4 / 5.5 / 10 mm", "4", "Makers cart", "all the plate holes"),
    ],
}
GRID_COLS, GRID_ROWS = 6, 4
N_PART_PAGES = math.ceil(sum(len(v) + 1 for v in PARTS.values()) / (GRID_COLS * GRID_ROWS))
RENDER_DIR = Path(__file__).with_name("renders")
RENDERS = [  # (file, title, note), made by model.py in Blender
    (
        "hero",
        "The robot in 3D",
        "from the front right; frame, every part at its real size and the wiring (Blender model, model.py)",
    ),
    (
        "rear",
        "From the back left",
        "cables zip-tied up the riser; the e-stop, the screen's back, the drive boards below",
    ),
    (
        "exploded",
        "Exploded: floor by floor",
        "each floor lifted to show what sits on it; posts and corner brackets between",
    ),
    (
        "bottom",
        "Bottom floor: power and drive wiring",
        "battery -> fuse -> e-stop -> + block -> drivers and bucks; motor leads down the 10 mm holes",
    ),
    (
        "middle",
        "Middle floor: Pi, IMU, PCA9685",
        "I2C Pi -> IMU -> PCA9685; cables up to the top floor through the holes",
    ),
    (
        "top",
        "Top floor and riser",
        "screen on its 65° stands, e-stop, battery meter; pan/tilt camera and LiDAR on the riser",
    ),
]
RENDERS = [r for r in RENDERS if (RENDER_DIR / f"{r[0]}.png").exists()]
NR = len(RENDERS)
PAGES = NR + 8 + N_PART_PAGES

_PHOTO_CACHE: dict[str, np.ndarray | None] = {}


def photo(key):
    """A part's shop photo as an RGB array, the white margin around the product cut off; None if there is none."""
    if key not in _PHOTO_CACHE:
        f = PHOTOS / f"{key}.img"
        arr = None
        if key and f.exists():
            im = Image.open(f).convert("RGBA")
            im = Image.alpha_composite(Image.new("RGBA", im.size, "white"), im).convert("RGB")
            diff = ImageChops.difference(im, Image.new("RGB", im.size, "white")).convert("L")
            bbox = diff.point(lambda v: 255 if v > 28 else 0).getbbox()
            if bbox:
                im = im.crop(bbox)
            im.thumbnail((520, 520))
            arr = np.asarray(im)
        _PHOTO_CACHE[key] = arr
    return _PHOTO_CACHE[key]


def put(ax, key, x, y, w, h, zorder=3):
    """Fit a part's photo into the box (x, y, w, h) in data units, keeping its proportions; returns its centre."""
    a = photo(key)
    if a is None:
        ax.add_patch(Rectangle((x, y), w, h, fill=False, ec="#999", ls=":", lw=0.6, zorder=zorder))
        ax.text(x + w / 2, y + h / 2, "photo\nmissing", ha="center", va="center", fontsize=5.5, color="#999")
        return x + w / 2, y + h / 2
    ih, iw = a.shape[:2]
    k = min(w / iw, h / ih)
    pw, ph = iw * k, ih * k
    x0, y0 = x + (w - pw) / 2, y + (h - ph) / 2
    ax.imshow(a, extent=(x0, x0 + pw, y0, y0 + ph), aspect="auto", zorder=zorder, interpolation="antialiased")
    return x0 + pw / 2, y0 + ph / 2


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
def callouts(ax, items, x_left, x_right, gap=34):
    """Labels in two columns at x_left / x_right, each with a leader line to its photo; items: (text, x, z, side)."""
    for side, xt in (("L", x_left), ("R", x_right)):
        last = -1e9
        for text, x, z, _ in sorted((i for i in items if i[3] == side), key=lambda i: i[2]):
            zt = max(z, last + gap)
            last = zt
            ax.annotate(
                text,
                (x, z),
                (xt, zt),
                fontsize=7,
                ha="right" if side == "L" else "left",
                va="center",
                arrowprops={"arrowstyle": "-", "lw": 0.5, "color": "#666", "shrinkA": 3, "shrinkB": 0},
            )


WIRE_KEY = [  # colour, what it carries (model.py's cable colours)
    ("#d0121b", "red: + 12 V (after the fuse and e-stop), + 6 V, + 5 V"),
    ("#18181a", "black: ground; thick black: USB / HDMI cables"),
    ("#f2cc19", "yellow / green / blue: ESP32 control, I2C (blue SDA, yellow SCL)"),
    ("#f08a1c", "brown / red / orange: servo leads (ground / + 6 V / signal)"),
    ("#8a8d92", "grey: the screen's USB (touch + power)"),
    ("#d6d8dc", "silver tips: ferrules in the screw terminals; black tips: Dupont plugs"),
]


def page_render(pdf, name, title, note, sheet, labels):
    """One Blender render, large, with numbered balloons on the parts and a numbered list beside it."""
    fig = a4()
    frame(fig, title, sheet, note)
    img = plt.imread(RENDER_DIR / f"{name}.png")
    h, w = img.shape[:2]
    ax = fig.add_axes([0.01, 0.075, 0.76, 0.84])
    ax.imshow(img, extent=(0, w, 0, h), interpolation="antialiased")
    for n, (_, u, v) in enumerate(labels, 1):
        px, py = u * w, v * h
        dx, dy = px - w / 2, py - h / 2
        k = 95 / max(1.0, math.hypot(dx, dy))
        bx, by = px + dx * k, py + dy * k
        ax.annotate(
            str(n),
            (px, py),
            (bx, by),
            fontsize=8,
            fontweight="bold",
            ha="center",
            va="center",
            color="w",
            bbox={"boxstyle": "circle,pad=0.3", "fc": "#1f4e79", "ec": "w", "lw": 0.8},
            arrowprops={"arrowstyle": "-", "lw": 0.8, "color": "#1f4e79", "shrinkA": 0, "shrinkB": 1},
        )
        ax.plot(px, py, "o", ms=2.5, color="#1f4e79")
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.set_aspect("equal")
    ax.axis("off")
    lx = fig.add_axes([0.78, 0.1, 0.21, 0.81])
    lx.axis("off")
    y = 1.0
    for n, (text, _, _) in enumerate(labels, 1):
        lines = textwrap.wrap(text, 32)
        lx.text(0.0, y, f"{n:>2}", fontsize=8, fontweight="bold", color="#1f4e79", va="top")
        lx.text(0.11, y, "\n".join(lines), fontsize=7.5, va="top", linespacing=1.15)
        y -= 0.026 * len(lines) + 0.014
    if name in ("bottom", "middle", "hero"):
        y -= 0.02
        lx.text(0.0, y, "Wire colours", fontsize=8.5, fontweight="bold", va="top")
        y -= 0.035
        for colour, text in WIRE_KEY:
            lines = textwrap.wrap(text, 34)
            lx.add_patch(Rectangle((0.0, y - 0.016), 0.08, 0.012, color=colour, transform=lx.transAxes))
            lx.text(0.11, y, "\n".join(lines), fontsize=6.8, va="top", linespacing=1.1)
            y -= 0.022 * len(lines) + 0.012
    pdf.savefig(fig)
    return fig


def page_parts(pdf, first_sheet):
    """A photo grid of every bought part: name, how many, which order or cart, where it goes."""
    cells = []
    for group, parts in PARTS.items():
        cells.append(("group", group))
        cells += [("part", part) for part in parts]
    per = GRID_COLS * GRID_ROWS
    figs = []
    for n in range(N_PART_PAGES):
        fig = a4()
        frame(
            fig,
            "Every part" + (" (continued)" if n else ""),
            first_sheet + n,
            "the shops' own photos; '-' = a pack or a length; cart = still in your Makers or Future cart",
        )
        for i, (kind, item) in enumerate(cells[n * per : (n + 1) * per]):
            r, c = divmod(i, GRID_COLS)
            x0, y0 = 0.03 + c * 0.16, 0.71 - r * 0.205
            if kind == "group":
                fig.text(x0 + 0.005, y0 + 0.1, item, fontsize=11, fontweight="bold", color="#1f4e79", va="center")
                continue
            key, name, qty, src, where = item
            ax = fig.add_axes([x0, y0 + 0.045, 0.15, 0.135])
            put(ax, key, 0, 0, 1, 1)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.axis("off")
            title = f"{qty} x {name}" if qty != "-" else name
            fig.text(
                x0 + 0.075,
                y0 + 0.043,
                textwrap.fill(title, 30),
                fontsize=6.5,
                ha="center",
                va="top",
                fontweight="bold",
                linespacing=1.1,
            )
            colour = "#c0392b" if "cart" in src else "#1e8449"
            fig.text(x0 + 0.075, y0 + 0.008, src, fontsize=6.2, ha="center", color=colour)
            fig.text(x0 + 0.075, y0 - 0.007, where, fontsize=6, ha="center", color="#555")
        pdf.savefig(fig)
        figs.append(fig)
    return figs


def side_view(ax):
    for name, z in (("bottom", Z_BOTTOM), ("middle", Z_MIDDLE), ("top", Z_TOP)):
        ax.add_patch(Rectangle((0, z), L, PLATE_T[name], fc=ACRYLIC, ec="k", lw=0.6))
    for z0 in (Z_BOTTOM + PLATE_T["bottom"], Z_MIDDLE + PLATE_T["middle"]):
        for x in (0, L - POST_X):
            ax.add_patch(Rectangle((x, z0), POST_X, SEG, fc=ALU, ec="k", lw=0.5))
    for xa in AXLE_X:
        put(ax, "wheel", xa - WHEEL_R, 0, 2 * WHEEL_R, 2 * WHEEL_R, zorder=0.5)
    ax.add_patch(Polygon(stand_profile(), closed=True, fc="#777", ec="k", lw=0.4))
    ax.add_patch(Polygon(screen_corners(), closed=True, fc=DARK, ec="k", lw=0.5))
    ax.add_patch(Rectangle((RX, Z_DECK), RDX, RISER_LEN, fc=ALU, ec="k", lw=0.6))
    sd, _, st = SHELF
    ax.add_patch(Rectangle((RX - sd, SHELF_Z), sd, st, fc=ACRYLIC, ec="k", lw=0.5))
    ax.add_patch(Rectangle((RX - 45, SHELF_Z + st), 40, 40, fc="#203a8f"))
    cd, _, ch = CAM_BOX
    put(ax, "lyra", RX - 50, CAM_Z - ch / 2, cd + 10, ch)
    lx, _, lt = LIDAR_PLATE
    ax.add_patch(Rectangle((RX + RDX / 2 - lx / 2, Z_RISER_TOP), lx, lt, fc=ACRYLIC, ec="k", lw=0.5))
    put(ax, "lidar", RX + RDX / 2 - 30, Z_LIDAR_BASE, 60, LIDAR_H + 4)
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
    put(ax, "lyra", W / 2 - cw / 2, CAM_Z - ch / 2, cw, ch)
    put(ax, "lidar", W / 2 - 30, Z_LIDAR_BASE, 60, LIDAR_H + 4)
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
        NR + 1,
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
        NR + 2,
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


def plate(ax, name, with_holes=True, photos=False):
    ax.add_patch(Rectangle((0, 0), L, W, fc=ACRYLIC, ec="k", lw=1.0, alpha=0.45))
    for x in (0, L - POST_X):
        for y in (0, W - POST_Y):
            ax.add_patch(Rectangle((x, y), POST_X, POST_Y, fc="#ddd", ec="#888", lw=0.6, ls=":"))
    for x, y, dx, dy, label, key in ZONES[name]:
        ax.add_patch(Rectangle((x, y), dx, dy, fc="#e9f7ef", ec="#27ae60", ls="--", lw=0.7, alpha=0.9))
        if photos and key:
            put(ax, key, x + 1.5, y + 1.5, dx - 3, dy - 3)
            ax.text(
                x + dx / 2,
                y + dy - 2,
                label.split("\n")[0] if dx < 60 else label.replace("\n", " ")[:30],
                ha="center",
                va="top",
                fontsize=5.5,
                color="#145a32",
                zorder=5,
                bbox={"fc": "w", "ec": "none", "alpha": 0.75, "pad": 0.6},
            )
        else:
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
    frame(
        fig,
        "What goes on each floor",
        NR + 3,
        "seen from above; each part's shop photo in the spot it sits, grey corners = posts",
    )
    for i, name in enumerate(("bottom", "middle", "top")):
        ax = fig.add_axes([0.01 + i * 0.33, 0.12, 0.32, 0.8])
        plate(ax, name, with_holes=False, photos=True)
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
        PAGES - 1,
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
    frame(fig, "Assembly order and notes", PAGES)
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
    assert CAM_Z + CAM_BOX[2] / 2 <= Z_RISER_TOP - 8, "the camera hits the LiDAR plate"
    assert 8 * SEG + RISER_LEN <= 2000 - 20, "not enough V-slot (2 m, with saw cuts)"
    for part, need, have, *_ in BOM:
        assert need >= 0 and have >= 0, part
    missing = [k for parts in PARTS.values() for k, *_ in parts if photo(k) is None]
    if missing:
        print("no photo for:", ", ".join(missing), f"(put them in {PHOTOS})")


def main(png_dir: Path | None = None) -> None:
    check()
    with PdfPages(OUT) as pdf:
        labels = json.loads((RENDER_DIR / "labels.json").read_text()) if NR else {}
        if not NR:
            print("no renders yet: run  blender -b -P robot/mechanical_design/model.py  for the 3D pages")
        figs = [page_render(pdf, n, t, note, i + 1, labels.get(n, [])) for i, (n, t, note) in enumerate(RENDERS)]
        figs += [page_elevations(pdf), page_top(pdf), page_placement(pdf)]
        figs += page_parts(pdf, NR + 4)
        d = NR + 4 + N_PART_PAGES
        figs += [page_drill(pdf, n, d + i) for i, n in enumerate(("bottom", "middle", "top"))]
        figs += [page_bom(pdf), page_notes(pdf)]
        pdf.infodict()["Title"] = "design"
    if png_dir:
        png_dir.mkdir(parents=True, exist_ok=True)
        for i, f in enumerate(figs, 1):
            f.savefig(png_dir / f"design_{i}.png", dpi=80)
    print(OUT)


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else None)
