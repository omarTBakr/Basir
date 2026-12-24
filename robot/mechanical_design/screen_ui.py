"""Draw what the robot's screen shows (the Basir guidance view) into renders/screen_ui.png, for model.py's display.

Run with the project's Python (Pillow): python robot/mechanical_design/screen_ui.py
"""

from __future__ import annotations

from pathlib import Path
import subprocess

from PIL import Image, ImageDraw, ImageFilter, ImageFont

OUT = Path(__file__).with_name("renders") / "screen_ui.png"
W, H = 1024, 600  # the panel's resolution


def font(size):
    """The system's sans font (fc-match), else Pillow's own."""
    try:
        path = subprocess.run(["fc-match", "-f", "%{file}", "sans:bold"], capture_output=True, text=True).stdout
        return ImageFont.truetype(path.strip(), size)
    except (OSError, FileNotFoundError):
        return ImageFont.load_default(size)


def main() -> None:
    OUT.parent.mkdir(exist_ok=True)
    img = Image.new("RGB", (W, H), (12, 18, 30))
    d = ImageDraw.Draw(img)
    # camera view: a soft room-like gradient
    for y in range(70, H - 80):
        t = (y - 70) / (H - 150)
        d.line([(0, y), (W, y)], fill=(int(40 + 30 * t), int(46 + 26 * t), int(58 + 18 * t)))
    d.rectangle([0, H - 210, W, H - 80], fill=(82, 74, 66))  # a table top
    d.rounded_rectangle([600, 300, 760, 400], 18, fill=(190, 170, 120))  # the thing being looked for
    # the found-object outline
    glow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    gd.rounded_rectangle([586, 286, 774, 414], 24, outline=(60, 230, 140, 255), width=10)
    img.paste(glow.filter(ImageFilter.GaussianBlur(6)), (0, 0), glow.filter(ImageFilter.GaussianBlur(6)))
    d.rounded_rectangle([590, 290, 770, 410], 22, outline=(80, 255, 160), width=4)
    d.rounded_rectangle([596, 248, 742, 282], 10, fill=(80, 255, 160))
    d.text((610, 252), "your keys", font=font(22), fill=(10, 30, 20))
    # the four soft arrows; the right one lit
    a = 70
    arrows = {
        "left": [(40, H / 2), (40 + a, H / 2 - a), (40 + a, H / 2 + a)],
        "right": [(W - 40, H / 2), (W - 40 - a, H / 2 - a), (W - 40 - a, H / 2 + a)],
        "up": [(W / 2, 90), (W / 2 - a, 90 + a), (W / 2 + a, 90 + a)],
        "down": [(W / 2, H - 100), (W / 2 - a, H - 100 - a), (W / 2 + a, H - 100 - a)],
    }
    for name, pts in arrows.items():
        d.polygon(pts, fill=(80, 255, 160) if name == "right" else (255, 255, 255, 60), outline=None)
        if name != "right":
            d.polygon(pts, fill=(70, 80, 96))
    # top and bottom bars
    d.rectangle([0, 0, W, 70], fill=(10, 14, 24))
    d.text((24, 18), "Basir", font=font(32), fill=(235, 240, 250))
    d.text((W - 260, 24), "LiDAR ok   12.1 V", font=font(22), fill=(150, 220, 170))
    d.rectangle([0, H - 80, W, H], fill=(10, 14, 24))
    d.text((24, H - 58), "Turn right, about 2 m ahead", font=font(30), fill=(235, 240, 250))
    img.save(OUT)
    print(OUT)


if __name__ == "__main__":
    main()
