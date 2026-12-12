"""The phone page's directions screen and calibration control (docs/32, docs/34)."""

from __future__ import annotations

from pathlib import Path
import re

PHONE = Path(__file__).resolve().parents[1] / "basir" / "api" / "phone"
HTML = (PHONE / "index.html").read_text()
ASK = (PHONE / "ask.js").read_text()


def test_the_directions_screen_is_four_soft_arrows_and_a_stop() -> None:
    for arrow in ("forward", "left", "right", "back"):
        assert f'id="arrow-{arrow}"' in HTML and "arrow-${a}" in ASK
    assert 'id="guide-stop"' in HTML and 'id="guide-arrows" hidden' in HTML
    assert re.search(r'id="guide-arrows"[^>]*aria-label', HTML)
    assert "direction: ltr" in HTML  # left and right stay physical in Arabic


def test_the_old_guidance_view_is_gone() -> None:
    for old in ("guide-minimap", "guide-replan", "guide-lost", "guide-distance", "guide-card", "drawMinimap"):
        assert old not in HTML and old not in ASK


def test_only_the_arrow_the_laptop_picks_is_lit() -> None:
    assert 'classList.toggle("on", a === arrow)' in ASK
    assert "e.arrow" in ASK


def test_colour_only_phones_can_calibrate_distance() -> None:
    assert 'id="calibration"' in HTML and 'id="cal-distance"' in HTML and 'id="cal-measure"' in HTML
    phone = (PHONE / "phone.js").read_text()
    assert 'type: "calibrate"' in phone and "gravity" in phone


def test_the_map_viewer_zooms_safely() -> None:
    viewer = (PHONE.parent / "static" / "map.js").read_text()
    assert "controls.minDistance" in viewer and "controls.enableZoom = false" in viewer
    # the wheel flies towards the pointer, never scrolls the page, and cannot get stuck at the orbit centre
    assert '"wheel"' in viewer and "event.preventDefault()" in viewer and "{ passive: false }" in viewer
    assert '"dblclick"' in viewer and "KeyW" in viewer  # look at a point; keyboard flight
    assert "openLive(true), 2000" in viewer  # a dropped socket keeps the points
    assert "first && autoFrame" in viewer  # a segment switch or merge does not throw the camera around
    assert 'addEventListener("start"' in viewer  # Follow stops when the user takes the view
    assert 'id="frame-all"' in (PHONE.parent / "templates" / "map.html").read_text()
    assert '$("cmode").value === "rgb";\n  for' in viewer  # read once per batch, not once per point
