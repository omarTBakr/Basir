# ruff: noqa: E402, F403, F405  (the dimensions come from dims.py by star import, shared with model.py)
"""Draw the robot's design PDF: the Blender renders, the drawings made from the same model (side, front, top, each
floor, assembly steps; model.py -- --views), the parts, the drill sheets and the bill of materials.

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
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle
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


def style_table(t, fs):
    t.auto_set_font_size(False)
    t.set_fontsize(fs)
    for (r, _), cell in t.get_celld().items():
        cell.set_linewidth(0.4)
        if r == 0:
            cell.set_facecolor("#eeeeee")
            cell.set_text_props(fontweight="bold")


# ---- pages ----------------------------------------------------------------------------------------------------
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
            fig.add_artist(
                FancyBboxPatch(
                    (x0 + 0.003, y0 - 0.016),
                    0.144,
                    0.198,
                    boxstyle="round,pad=0,rounding_size=0.006",
                    fc="#f6f7f9",
                    ec="#dfe3e8",
                    lw=0.6,
                    transform=fig.transFigure,
                    zorder=0,
                )
            )
            ax = fig.add_axes([x0 + 0.01, y0 + 0.05, 0.13, 0.125])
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


# ---- drawing views (orthographic renders of the Blender model, model.py -- --views) -----------------------------
VIEW_META = json.loads((RENDER_DIR / "views.json").read_text()) if (RENDER_DIR / "views.json").exists() else {}
INK, DIMC, MUTED, SCAN = "#1d2733", "#1f4e79", "#6b7480", "#c0392b"
PAGE_W, PAGE_H = 11.69, 8.27


def view_img(ax, name, alpha=1.0, zorder=0):
    """Put a drawing view on ax, in model millimetres (its own image axes: side = x, z; front = -y, z; top = x, y)."""
    m = VIEW_META[name]
    w, h = m["size"]
    s = m["mm_per_px"]
    ext = (m["u0"], m["u0"] + w * s, m["v0"], m["v0"] + h * s)
    ax.imshow(
        plt.imread(RENDER_DIR / f"{name}.png"), extent=ext, alpha=alpha, zorder=zorder, interpolation="antialiased"
    )
    return ext


def mm_axes(fig, x_in, y_in, k, xlim, ylim):
    """Axes at (x_in, y_in) inches, k inches per mm, so every view on a sheet shares one scale."""
    w, h = (xlim[1] - xlim[0]) * k, (ylim[1] - ylim[0]) * k
    ax = fig.add_axes([x_in / PAGE_W, y_in / PAGE_H, w / PAGE_W, h / PAGE_H])
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    ax.axis("off")
    return ax


def dim_h(ax, x0, x1, y, text, ext_from=None, fs=7.5, colour=DIMC):
    """Horizontal dimension at height y; ext_from = the height the extension lines start from (the part's edge)."""
    if ext_from is not None:
        s = 1 if y > ext_from else -1
        for x in (x0, x1):
            ax.plot([x, x], [ext_from + s * 2, y + s * 3], color=colour, lw=0.35, zorder=6)
    ax.annotate(
        "",
        (x0, y),
        (x1, y),
        arrowprops={"arrowstyle": "<|-|>", "lw": 0.6, "color": colour, "mutation_scale": 6},
        zorder=6,
    )
    ax.text(
        (x0 + x1) / 2,
        y - 2.5,
        text,
        ha="center",
        va="top",
        fontsize=fs,
        color=colour,
        zorder=6,
        bbox={"fc": "w", "ec": "none", "pad": 0.5},
    )


def dim_v(ax, x, y0, y1, text, ext_from=None, fs=7.5, colour=DIMC):
    """Vertical dimension at x; ext_from = the x the extension lines start from."""
    if ext_from is not None:
        s = 1 if x > ext_from else -1
        for y in (y0, y1):
            ax.plot([ext_from + s * 2, x + s * 3], [y, y], color=colour, lw=0.35, zorder=6)
    ax.annotate(
        "",
        (x, y0),
        (x, y1),
        arrowprops={"arrowstyle": "<|-|>", "lw": 0.6, "color": colour, "mutation_scale": 6},
        zorder=6,
    )
    ax.text(
        x - 2.5,
        (y0 + y1) / 2,
        text,
        ha="right",
        va="center",
        rotation=90,
        fontsize=fs,
        color=colour,
        zorder=6,
        bbox={"fc": "w", "ec": "none", "pad": 0.5},
    )


def mark(ax, x0, x1, z, label, colour=MUTED, dashed=True):
    """A height mark: a thin line from the part to the label column."""
    ax.plot([x0, x1], [z, z], color=colour, lw=0.5, ls=(0, (4, 3)) if dashed else "-", zorder=6)
    ax.text(x1 + 3, z, label, fontsize=7.5, va="center", color=colour, zorder=6)


def badges(ax, items, size=7.5):
    """Numbered dots on the parts: items [(n, x, y)], in the axes' data units."""
    for n, x, y in items:
        ax.text(
            x,
            y,
            str(n),
            fontsize=size,
            fontweight="bold",
            ha="center",
            va="center",
            color="w",
            zorder=8,
            bbox={"boxstyle": "circle,pad=0.28", "fc": DIMC, "ec": "w", "lw": 0.8},
        )


def legend(fig, x, y, items, width=32, fs=7.5, step=0.024):
    """A numbered list at figure position (x, y) going down; returns the y it ended at."""
    for n, text in items:
        lines = textwrap.wrap(text, width)
        fig.text(x, y, f"{n}", fontsize=fs, fontweight="bold", color=DIMC, va="top")
        fig.text(x + 0.018, y, "\n".join(lines), fontsize=fs, va="top", color=INK, linespacing=1.15)
        y -= step * len(lines) + 0.008
    return y


def wire_key(fig, x, y, width=36):
    fig.text(x, y, "Wire colours", fontsize=8.5, fontweight="bold", va="top", color=INK)
    y -= 0.026
    for colour, text in WIRE_KEY:
        lines = textwrap.wrap(text, width)
        fig.add_artist(Rectangle((x, y - 0.012), 0.022, 0.008, color=colour, transform=fig.transFigure))
        fig.text(x + 0.028, y, "\n".join(lines), fontsize=6.8, va="top", color=INK, linespacing=1.1)
        y -= 0.019 * len(lines) + 0.008
    return y


def page_elevations(pdf):
    """Side and front, the Blender model drawn flat at one scale, with the heights and widths that matter."""
    fig = a4()
    frame(
        fig,
        "Side and front",
        NR + 1,
        f"the model drawn flat (orthographic), one scale for both; floors at {Z_BOTTOM}, {Z_MIDDLE}, {Z_TOP} mm "
        f"(plate undersides), screen at 65° to the deck on its stands",
    )
    sx, sz = (-118, L + 150), (-82, OVERALL + 22)
    fx = (-W - 80, 70)
    k = min(6.5 / (sz[1] - sz[0]), 11.0 / (sx[1] - sx[0] + fx[1] - fx[0]))
    side = mm_axes(fig, 0.25, 0.72, k, sx, sz)
    front = mm_axes(fig, 0.25 + (sx[1] - sx[0]) * k + 0.1, 0.72, k, fx, sz)
    # side, from the left: x = front edge to back, z up
    view_img(side, "view_side")
    side.plot(sx, [0, 0], color=INK, lw=1)
    for z, nxt in ((0, Z_BOTTOM), (Z_BOTTOM, Z_MIDDLE), (Z_MIDDLE, Z_TOP)):
        dim_v(side, -36, z, nxt, f"{nxt - z:g}", ext_from=0 if z else None)
    dim_v(side, -36, Z_TOP, Z_DECK, "", ext_from=0)
    dim_v(side, -70, 0, Z_DECK, f"deck {Z_DECK}")
    dim_v(side, -104, 0, OVERALL, f"overall {OVERALL:.0f}", ext_from=RX)
    dim_v(side, L + 14, Z_DECK, Z_RISER_TOP, f"riser {RISER_LEN}", ext_from=RX + RDX)
    sc = max(screen_corners(), key=lambda p: p[1])
    mark(side, sc[0], L + 40, SCREEN_TOP_Z, f"screen top {SCREEN_TOP_Z:.0f}")
    mark(side, RX - CAM_BOX[0] / 2, L + 40, CAM_Z, f"camera {CAM_Z:.0f}")
    mark(side, sx[0], L + 40, Z_SCAN, f"LiDAR scan {Z_SCAN:.0f}", colour=SCAN)
    dim_h(side, 0, L, -20, f"plate {L}", ext_from=Z_BOTTOM)
    dim_h(side, AXLE_X[0], AXLE_X[1], -38, f"wheelbase {AXLE_X[1] - AXLE_X[0]}", ext_from=WHEEL_R)
    dim_h(
        side, AXLE_X[0] - WHEEL_R, AXLE_X[1] + WHEEL_R, -56, f"length over wheels {AXLE_X[1] - AXLE_X[0] + 2 * WHEEL_R}"
    )
    side.text(0, -78, "FRONT", fontsize=9, fontweight="bold", color=INK)
    side.text(L, -78, "BACK", fontsize=9, fontweight="bold", color=INK, ha="right")
    side.text((sx[0] + sx[1]) / 2, sz[1] - 4, "Side, from the left", fontsize=10.5, ha="center", va="top", color=INK)
    # front: x = -y (the robot's right on the left), z up
    view_img(front, "view_front")
    front.plot(fx, [0, 0], color=INK, lw=1)
    front.plot(fx, [Z_SCAN, Z_SCAN], color=SCAN, lw=0.5, ls=(0, (4, 3)))
    y0, y1 = WHEEL_YC[0] - WHEEL_W / 2, WHEEL_YC[1] + WHEEL_W / 2
    dim_h(front, -W, 0, -20, f"plate {W}", ext_from=Z_BOTTOM)
    dim_h(front, -WHEEL_YC[1], -WHEEL_YC[0], -38, f"track {WHEEL_YC[1] - WHEEL_YC[0]}", ext_from=WHEEL_R)
    dim_h(front, -y1, -y0, -56, f"width over wheels {y1 - y0:.0f}")
    ys0, ys1 = (W - SCREEN_W) / 2, (W + SCREEN_W) / 2
    dim_h(front, -ys1, -ys0, SCREEN_TOP_Z + 34, f"screen {SCREEN_W}", ext_from=SCREEN_TOP_Z)
    front.text(-W, -78, "robot's RIGHT", fontsize=8, color=INK)
    front.text(0, -78, "LEFT", fontsize=8, color=INK, ha="right")
    front.text((fx[0] + fx[1]) / 2, sz[1] - 4, "Front", fontsize=10.5, ha="center", va="top", color=INK)
    pdf.savefig(fig)
    return fig


def page_top(pdf):
    fig = a4()
    frame(
        fig,
        "Top view",
        NR + 2,
        f"seen from above, front on the left, the robot's left side at the bottom; the screen fits the width with "
        f"{(W - SCREEN_W) / 2:.0f} mm to spare each side",
    )
    xl, yl = (-125, L + 30), (-125, W + 60)
    k = min(6.75 / (yl[1] - yl[0]), 8.0 / (xl[1] - xl[0]))
    ax = mm_axes(fig, 0.3, 0.55, k, xl, yl)
    view_img(ax, "view_top")
    y0, y1 = WHEEL_YC[0] - WHEEL_W / 2, WHEEL_YC[1] + WHEEL_W / 2
    dim_h(ax, 0, L, y0 - 20, f"plate {L}", ext_from=0)
    dim_h(ax, AXLE_X[0] - WHEEL_R, AXLE_X[1] + WHEEL_R, y0 - 40, f"over wheels {AXLE_X[1] - AXLE_X[0] + 2 * WHEEL_R}")
    dim_v(ax, -40, 0, W, f"plate {W}", ext_from=0)
    dim_v(ax, -62, WHEEL_YC[0], WHEEL_YC[1], f"track {WHEEL_YC[1] - WHEEL_YC[0]}", ext_from=AXLE_X[0] - WHEEL_R)
    dim_v(ax, -84, y0, y1, f"over wheels {y1 - y0:.0f}")
    ax.text(-112, W / 2, "FRONT", rotation=90, ha="center", va="center", fontsize=10, fontweight="bold", color=INK)
    items = [
        (1, (SCREEN_X0 + SCREEN_BACK_X) / 2, W / 2 + 70, '10.1" screen on its 2 stands, 65° to the deck'),
        (2, RX - SHELF[0] / 2, W / 2 - 52, "camera shelf, pan/tilt (2 x MG995), Lyra camera"),
        (3, RX + RDX / 2, W / 2 + 34, "2040 riser; LD06 LiDAR on its plate at the top"),
        (4, 275, 200, "emergency stop, 22 mm hole"),
        (5, 180, 24, "battery % meter"),
        (6, AXLE_X[0], y1 - 12, "wheel 130 x 60 on a JGB37 motor"),
        (7, 12, 12, "corner post (2040) and brackets"),
    ]
    badges(ax, [(n, x, y) for n, x, y, _ in items])
    legend(fig, 0.73, 0.86, [(n, t) for n, *_, t in items], width=34)
    pdf.savefig(fig)
    return fig


FLOOR_ITEMS = {  # floor: [(x, y, text)] at the part, numbered on the drawing
    "bottom": [
        (150, 130, "battery 3S2P (strap)"),
        (122, 41, "MDD10A #1, left motors (4 x M3 spacer)"),
        (122, 219, "MDD10A #2, right motors"),
        (202, 24, "ESP32 (tape)"),
        (202, 70, "XL4016 6 V buck for the servos"),
        (202, 185, "3 x Mini560 5 V + fuse holder"),
        (37, 155, "2 x terminal block (+ and -)"),
        (104, 124, "XT60 battery connector"),
    ],
    "middle": [
        (77, 130, "Raspberry Pi 5 in its case (2 zip ties)"),
        (150, 129, "IMU (GY-87) on 12 mm spacers"),
        (216, 130, "PCA9685 servo driver"),
        (163, 108, "CP2102 USB-UART for the LiDAR"),
    ],
    "top": [
        (80, 130, '10.1" screen on 2 acrylic stands (tape)'),
        (250, 130, "2040 riser: camera shelf, pan/tilt, LiDAR"),
        (275, 200, "emergency stop"),
        (180, 24, "battery % meter"),
    ],
    "under": [
        (AXLE_X[0], -22, "JGB37 motor on its L bracket (M3 x 20)"),
        (AXLE_X[1], -(W + 40), "wheel 130 x 60, 6 mm coupler"),
        (AXLE_X[0], -90, "motor leads come up the 10 mm holes"),
    ],
}


def page_placement(pdf):
    """What goes on each floor: each floor drawn from above with its cables, numbered, and the underside."""
    fig = a4()
    frame(
        fig, "What goes on each floor", NR + 3, "each floor seen from above with its cables (the floors above removed)"
    )
    cells = [("bottom", "Bottom floor"), ("middle", "Middle floor"), ("top", "Top floor"), ("under", "Underside")]
    k = 2.85 / (W + 40)
    n = 1
    for i, (name, title) in enumerate(cells):
        cx, cy = 0.25 + (i % 2) * 5.75, 3.95 - (i // 2) * 3.25
        if name == "under":
            xl, yl = (-20, L + 20), (-W - 75, 75)
        else:
            xl, yl = (-12, L + 12), (-12, W + 12)
        kk = k * (W + 40) / (yl[1] - yl[0])
        ax = mm_axes(fig, cx, cy, kk, xl, yl)
        view_img(ax, "view_under" if name == "under" else f"view_floor_{name}")
        fig.text(
            (cx + (xl[1] - xl[0]) * kk / 2) / PAGE_W,
            (cy + (yl[1] - yl[0]) * kk + 0.08) / PAGE_H,
            title,
            fontsize=10,
            fontweight="bold",
            ha="center",
            color=INK,
        )
        items = FLOOR_ITEMS[name]
        badges(ax, [(n + j, x, y) for j, (x, y, _) in enumerate(items)])
        lx = (cx + (xl[1] - xl[0]) * kk + 0.12) / PAGE_W
        legend(
            fig,
            lx,
            (cy + (yl[1] - yl[0]) * kk) / PAGE_H,
            [(n + j, t) for j, (_, _, t) in enumerate(items)],
            width=24,
            fs=7,
        )
        n += len(items)
    pdf.savefig(fig)
    return fig


def plate(ax, name, with_holes=True):
    """The plate to drill: its holes exact (vector), the floor's parts as a faint picture underneath."""
    if f"view_floor_{name}" in VIEW_META:
        view_img(ax, f"view_floor_{name}", alpha=0.3, zorder=0)
    ax.add_patch(Rectangle((0, 0), L, W, fc=ACRYLIC, ec=INK, lw=1.0, alpha=0.18, zorder=1))
    for x in (0, L - POST_X):
        for y in (0, W - POST_Y):
            ax.add_patch(Rectangle((x, y), POST_X, POST_Y, fc="#ddd", ec="#888", lw=0.6, ls=":", zorder=2))
    for x, y, dx, dy, label, _ in ZONES[name]:
        if not label:
            continue
        ax.add_patch(Rectangle((x, y), dx, dy, fill=False, ec="#27ae60", ls="--", lw=0.7, zorder=2))
        ax.text(
            x + dx / 2,
            y + dy / 2,
            label,
            ha="center",
            va="center",
            fontsize=5.8,
            color="#145a32",
            zorder=4,
            bbox={"fc": "w", "ec": "none", "alpha": 0.7, "pad": 0.5},
        )
    if name == "top":
        ax.add_patch(Rectangle((RX, RY), RDX, RDY, fc=ALU, ec="k", lw=0.5, zorder=3))
    holes = HOLES[name] if with_holes else []
    for i, (x, y, d, _) in enumerate(holes, 1):
        ax.add_patch(Circle((x, y), d / 2, fc="w", ec=RED, lw=1.0, zorder=5))
        ax.plot([x - d / 2 - 3, x + d / 2 + 3], [y, y], color=RED, lw=0.35, zorder=5)
        ax.plot([x, x], [y - d / 2 - 3, y + d / 2 + 3], color=RED, lw=0.35, zorder=5)
        ax.text(
            x + d / 2 + 1.5,
            y + d / 2 + 1,
            str(i),
            fontsize=7,
            color=RED,
            fontweight="bold",
            zorder=6,
            bbox={"fc": "w", "ec": "none", "alpha": 0.8, "pad": 0.3},
        )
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
        "Faint picture: the floor's parts, to see what each\nhole is for.\n"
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


ASSEMBLY = [
    "Drill the bottom plate (sheet of holes). Motor brackets underneath (M3 x 20), motors in them, wheels on.",
    f"Four {SEG} mm posts with a corner bracket each. Battery (strap), 2 x MDD10A and the XL4016 on spacers, "
    "ESP32, Mini560s, fuse and terminal blocks.",
    "Middle plate on the posts, four more posts on it (one M5 x 20 through bracket, plate, bracket). Pi 5 "
    "(zip ties), PCA9685, IMU and CP2102 on spacers.",
    "Top plate on the upper posts. Screen on its two stands (tape under the stands), e-stop in its 22 mm hole, "
    "battery meter.",
    f"Riser ({RISER_LEN} mm) on two brackets. Camera shelf, pan/tilt and Lyra on the front; LiDAR plate and LD06 "
    "on top.",
    "Wiring: battery, XT60, fuse, e-stop, + block; up through the holes, zip-tied up the riser. Colours: sheet 1.",
]


def page_assembly(pdf):
    """Assembly in six pictures (model.py -- --views), the numbers and the checks beside them."""
    fig = a4()
    frame(fig, "Assembly, step by step", PAGES, "each picture adds one step; the cables go in last")
    for i, text in enumerate(ASSEMBLY):
        r, c = divmod(i, 3)
        x0, y0 = 0.02 + c * 0.235, 0.52 - r * 0.43
        ax = fig.add_axes([x0, y0 + 0.08, 0.23, 0.31])
        f = RENDER_DIR / f"step_{i + 1}.png"
        if f.exists():
            im = Image.open(f)
            ax.imshow(np.asarray(im.crop(im.getbbox())), interpolation="antialiased")  # trimmed to the robot
        ax.axis("off")
        fig.text(
            x0 + 0.005,
            y0 + 0.385,
            str(i + 1),
            fontsize=11,
            fontweight="bold",
            color="w",
            va="top",
            bbox={"boxstyle": "circle,pad=0.3", "fc": DIMC, "ec": "w"},
        )
        fig.text(x0 + 0.005, y0 + 0.075, textwrap.fill(text, 46), fontsize=7.2, va="top", color=INK, linespacing=1.2)
    m, zc, side, fore = stability()
    x = 0.735
    fig.text(x, 0.88, "Numbers", fontsize=10, fontweight="bold", color=INK, va="top")
    nums = [
        f"weight about {m:.1f} kg, centre of mass about {zc:.0f} mm high",
        f"tips at about {side:.0f}° sideways, {fore:.0f}° front-back",
        f"LiDAR scan {Z_SCAN:.0f} mm, camera {CAM_Z:.0f} mm, overall {OVERALL:.0f} mm",
        f"V-slot: 8 x {SEG} + {RISER_LEN} = {8 * SEG + RISER_LEN} mm of the 2000 mm ordered",
    ]
    y = 0.845
    for t in nums:
        lines = textwrap.wrap(t, 40)
        fig.text(x, y, "•  " + "\n    ".join(lines), fontsize=7.5, va="top", color=INK, linespacing=1.2)
        y -= 0.022 * len(lines) + 0.01
    y -= 0.02
    fig.text(x, y, "Check before cutting", fontsize=10, fontweight="bold", color=INK, va="top")
    y -= 0.035
    checks = [
        f"screen stands: 65° to the deck, {SCREEN_TILT}° back from vertical",
        f"the LiDAR at {Z_SCAN:.0f} mm sees nothing lower (low tables, the bed frame, cables): the camera's depth "
        "covers part of that, so drive slowly near furniture at first",
        "the LD06 cable must reach the CP2102 on the middle floor (about 35 cm)",
        "board, LiDAR and bracket holes are approximate: mark through the real parts",
        f"the simulator uses these numbers: track {WHEEL_YC[1] - WHEEL_YC[0]}, body {L} x {W}, "
        f"LiDAR {Z_SCAN:.0f}, camera {CAM_Z:.0f}",
    ]
    for t in checks:
        lines = textwrap.wrap(t, 40)
        fig.text(x, y, "•  " + "\n    ".join(lines), fontsize=7.5, va="top", color=INK, linespacing=1.2)
        y -= 0.022 * len(lines) + 0.01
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
    if VIEW_META:  # the rendered model must have the drawn sizes
        side, front = VIEW_META["view_side"], VIEW_META["view_front"]
        top_z = side["v0"] + side["size"][1] * side["mm_per_px"] - 12
        assert abs(top_z - OVERALL) < 3, f"the model is {top_z:.0f} mm high, the drawing says {OVERALL:.0f}"
        width = front["size"][0] * front["mm_per_px"] - 24
        over = WHEEL_YC[1] - WHEEL_YC[0] + WHEEL_W
        assert abs(width - over) < 3, f"the model is {width:.0f} mm wide over the wheels, the drawing says {over}"
    else:
        print("no drawing views yet: run  blender -b -P robot/mechanical_design/model.py -- --views")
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
        figs += [page_bom(pdf), page_assembly(pdf)]
        pdf.infodict()["Title"] = "design"
    if png_dir:
        png_dir.mkdir(parents=True, exist_ok=True)
        for i, f in enumerate(figs, 1):
            f.savefig(png_dir / f"design_{i}.png", dpi=80)
    print(OUT)


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else None)
