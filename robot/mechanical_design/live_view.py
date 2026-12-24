"""Open robot.blend in Blender and keep it up to date: reloads the file whenever model.py writes a new one.

Run: blender robot/mechanical_design/robot.blend -P robot/mechanical_design/live_view.py
"""

from __future__ import annotations

from pathlib import Path

import bpy
from bpy.app.handlers import persistent

BLEND = Path(__file__).resolve().with_name("robot.blend")
_seen = {"mtime": BLEND.stat().st_mtime if BLEND.exists() else 0.0}


def _look():
    """Material preview, the render camera's view, cutters hidden."""
    for win in bpy.context.window_manager.windows:
        for area in win.screen.areas:
            if area.type != "VIEW_3D":
                continue
            for space in area.spaces:
                if space.type == "VIEW_3D":
                    space.shading.type = "MATERIAL"
                    space.overlay.show_floor = False
                    space.clip_start, space.clip_end = 1, 20000
                    space.region_3d.view_perspective = "CAMERA"
    for o in bpy.data.objects:
        if o.get("floor") == "cutters":
            o.hide_set(True)


@persistent
def _after_load(_):
    bpy.app.timers.register(_look, first_interval=0.3)


def _poll():
    if BLEND.exists():
        m = BLEND.stat().st_mtime
        if m != _seen["mtime"]:
            _seen["mtime"] = m
            bpy.ops.wm.open_mainfile(filepath=str(BLEND))
    return 2.0


bpy.app.handlers.load_post.append(_after_load)
bpy.app.timers.register(_poll, first_interval=2.0, persistent=True)
bpy.app.timers.register(_look, first_interval=0.5)
