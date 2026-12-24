"""Open robot.blend in Blender and keep it up to date: reloads the file whenever model.py writes a new one.

Run: blender robot/mechanical_design/robot.blend -P robot/mechanical_design/live_view.py

Turn the robot to the angle you like: it stays after each reload, and its angle goes to view.json, which model.py
uses for the main shot (hero.png, sheet 1 of the PDF).
"""

from __future__ import annotations

import json
from pathlib import Path

import bpy
from bpy.app.handlers import persistent
from mathutils import Vector

BLEND = Path(__file__).resolve().with_name("robot.blend")
_seen = {"mtime": BLEND.stat().st_mtime if BLEND.exists() else 0.0}


VIEW = BLEND.with_name("view.json")
_kept = {}  # the view you had before a reload


def _views():
    for win in bpy.context.window_manager.windows:
        for area in win.screen.areas:
            if area.type == "VIEW_3D":
                yield area.spaces.active.region_3d


def _keep():
    """Remember your view (and write its angle to view.json for model.py's main shot)."""
    r3d = next(_views(), None)
    if r3d is None or r3d.view_perspective == "CAMERA":
        return
    rot = r3d.view_rotation.copy()
    if "start" not in _kept:  # the view the window opened with is not a choice: wait until you turn it
        _kept["start"] = rot
        return
    if "rot" not in _kept and rot.rotation_difference(_kept["start"]).angle < 0.02:
        return
    _kept.update(rot=rot, loc=r3d.view_location.copy(), dist=r3d.view_distance, persp=r3d.view_perspective)
    d = [round(c, 5) for c in (rot @ Vector((0, 0, 1))).normalized()]
    old = json.loads(VIEW.read_text())["direction"] if VIEW.exists() else None
    if d != old:
        VIEW.write_text(json.dumps({"direction": d}, indent=1) + "\n")


def _look():
    """Material preview, your last view (the render camera's the first time), cutters hidden."""
    for win in bpy.context.window_manager.windows:
        for area in win.screen.areas:
            if area.type != "VIEW_3D":
                continue
            for space in area.spaces:
                if space.type == "VIEW_3D":
                    space.shading.type = "MATERIAL"
                    space.overlay.show_floor = False
                    space.clip_start, space.clip_end = 1, 20000
                    r3d = space.region_3d
                    if _kept:
                        r3d.view_rotation, r3d.view_location = _kept["rot"], _kept["loc"]
                        r3d.view_distance, r3d.view_perspective = _kept["dist"], _kept["persp"]
                    elif r3d.view_perspective != "PERSP":
                        r3d.view_perspective = "CAMERA"
    for o in bpy.data.objects:
        if o.get("floor") == "cutters":
            o.hide_set(True)


@persistent
def _after_load(_):
    bpy.app.timers.register(_look, first_interval=0.3)


def _poll():
    _keep()
    if BLEND.exists():
        m = BLEND.stat().st_mtime
        if m != _seen["mtime"]:
            _seen["mtime"] = m
            bpy.ops.wm.open_mainfile(filepath=str(BLEND))
    return 2.0


bpy.app.handlers.load_post.append(_after_load)
bpy.app.timers.register(_poll, first_interval=2.0, persistent=True)
bpy.app.timers.register(_look, first_interval=0.5)
