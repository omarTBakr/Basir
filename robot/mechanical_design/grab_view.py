"""Save the angle you look at the robot from in Blender as view.json; model.py then takes the main shot from it.

In the Blender window: turn the robot to the angle you like, press Ctrl+S (saves robot.blend with your view), then
    blender -b robot/mechanical_design/robot.blend -P robot/mechanical_design/grab_view.py
(live_view.py also writes view.json by itself every few seconds while it runs.)
"""

from __future__ import annotations

import json
from pathlib import Path

import bpy
from mathutils import Vector

VIEW = Path(__file__).resolve().with_name("view.json")


def view_of(r3d):
    """Direction from the robot towards the eye (unit vector, model axes) of a 3D view."""
    if r3d.view_perspective == "CAMERA" and bpy.context.scene.camera:
        back = bpy.context.scene.camera.matrix_world.to_quaternion() @ Vector((0, 0, 1))
    else:
        back = r3d.view_rotation @ Vector((0, 0, 1))
    return [round(c, 5) for c in back.normalized()]


def views():
    """3D views, the open window's first, then the saved screens (Layout first)."""
    screens = [w.screen for wm in bpy.data.window_managers for w in wm.windows]
    screens += sorted(bpy.data.screens, key=lambda s: s.name != "Layout")
    for sc in screens:
        for area in sc.areas:
            if area.type == "VIEW_3D":
                yield area.spaces.active.region_3d


def main():
    r3d = next(views(), None)
    if r3d is None:
        raise SystemExit("no 3D view in this file")
    d = view_of(r3d)
    VIEW.write_text(json.dumps({"direction": d}, indent=1) + "\n")
    print("saved", VIEW, d)


if __name__ == "__main__":
    main()
