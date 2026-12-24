"""The robot in 3D: frame, every part at its real size, and the wiring, rendered with Blender (Cycles).

Run everything (screen picture, renders, PDF) with robot/mechanical_design/build.sh, or this file alone, headless:
    blender -b -P robot/mechanical_design/model.py                 (Blender 4.5 LTS, installed in ~/.local/opt)
    blender -b -P robot/mechanical_design/model.py -- --animate    (turntable + build frames in renders/frames)
    blender -b -P robot/mechanical_design/model.py -- --readme     (logo/basir-robot.png, the README's header picture)
    blender -b -P robot/mechanical_design/model.py -- --views      (flat drawing views + assembly steps for design.py)
Watch it while editing: blender robot/mechanical_design/robot.blend -P robot/mechanical_design/live_view.py

Writes robot/mechanical_design/renders/*.png + labels.json (design.py puts them in design.pdf), robot.glb (open it in
any glTF viewer to turn it around) and robot.blend. Millimetres; the dimensions come from dims.py, the same numbers
as the 2D sheets. X from the plate's front edge to the back, Y from its left edge to the right, Z up.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import bmesh
import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Matrix, Vector

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from dims import (  # noqa: E402
    AXLE_X,
    CAM_BOX,
    CAM_Z,
    HOLES,
    LIDAR_PLATE,
    PLATE_T,
    POST_HOLES,
    POST_X,
    POST_Y,
    RDX,
    RDY,
    RISER_LEN,
    RX,
    RY,
    SCREEN_H,
    SCREEN_TILT,
    SCREEN_W,
    SEG,
    SHELF,
    SHELF_Z,
    WHEEL_R,
    WHEEL_W,
    WHEEL_YC,
    Z_BOTTOM,
    Z_DECK,
    Z_LIDAR_BASE,
    Z_MIDDLE,
    Z_RISER_TOP,
    Z_TOP,
    L,
    W,
    screen_corners,
    stand_profile,
)

RENDERS = HERE / "renders"
ZB = Z_BOTTOM + PLATE_T["bottom"]  # bottom floor surface
ZM = Z_MIDDLE + PLATE_T["middle"]  # middle floor surface
ZT = Z_DECK  # top floor surface
EXPLODE = 170
FLOOR_OFFSET = {"wheels": 0, "bottom": 0, "posts1": 0.5, "middle": 1, "posts2": 1.5, "top": 2}

# ---- scene -----------------------------------------------------------------------------------------------------------
bpy.ops.wm.read_factory_settings(use_empty=True)
SCENE = bpy.context.scene
ROOT = bpy.data.objects.new("robot", None)
SCENE.collection.objects.link(ROOT)
COLLS: dict[str, bpy.types.Collection] = {}


def coll(name):
    if name not in COLLS:
        c = bpy.data.collections.new(name)
        SCENE.collection.children.link(c)
        COLLS[name] = c
    return COLLS[name]


# ---- materials -------------------------------------------------------------------------------------------------------
MATS: dict[str, bpy.types.Material] = {}


def mat(name, color, metal=0.0, rough=0.5, transmission=0.0, emission=None, strength=0.0, coat=0.0):
    if name in MATS:
        return MATS[name]
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*color, 1)
    b.inputs["Metallic"].default_value = metal
    b.inputs["Roughness"].default_value = rough
    b.inputs["Transmission Weight"].default_value = transmission
    b.inputs["Coat Weight"].default_value = coat
    if transmission:
        b.inputs["IOR"].default_value = 1.49
    if emission:
        b.inputs["Emission Color"].default_value = (*emission, 1)
        b.inputs["Emission Strength"].default_value = strength
    # the flat drawing views (Workbench) use this colour: display (sRGB) values, acrylic see-through
    m.diffuse_color = (*(c ** (1 / 2.2) for c in color), 0.22 if transmission else 1.0)
    MATS[name] = m
    return m


def srgb(h):
    """'#rrggbb' -> linear RGB."""
    c = [int(h[i : i + 2], 16) / 255 for i in (1, 3, 5)]
    return tuple(x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c)


ACRYLIC = mat("acrylic", (0.92, 0.97, 1.0), rough=0.02, transmission=1.0)
VSLOT = mat("v-slot black anodised", srgb("#1b1b1d"), metal=0.7, rough=0.35)
CAST = mat("cast aluminium", srgb("#b9bcc0"), metal=1.0, rough=0.42)
STEEL = mat("steel", srgb("#c9ccd1"), metal=1.0, rough=0.25)
ZINC = mat("zinc screw", srgb("#d6d8dc"), metal=1.0, rough=0.3)
BRASS = mat("brass", srgb("#c8a24a"), metal=1.0, rough=0.3)
COPPER = mat("copper winding", srgb("#c16f3a"), metal=1.0, rough=0.3)
RUBBER = mat("tyre rubber", srgb("#161616"), rough=0.8)
RIM_RED = mat("wheel rim red", srgb("#b3121b"), metal=0.3, rough=0.35, coat=0.6)
BLACK = mat("black plastic", srgb("#161617"), rough=0.45)
MATTE = mat("matte black", srgb("#232325"), rough=0.7)
WHITE = mat("white nylon", srgb("#efefe8"), rough=0.6)
BATT = mat("battery wrap blue", srgb("#1f63c6"), rough=0.35, coat=0.4)
PCB_BLUE = mat("pcb blue", srgb("#1d4fa8"), rough=0.4, coat=0.3)
PCB_BLACK = mat("pcb black", srgb("#1d241f"), rough=0.4, coat=0.3)
PCB_GREEN = mat("pcb green", srgb("#1f6b3a"), rough=0.4, coat=0.3)
TERM_GREEN = mat("terminal green", srgb("#2e9e4b"), rough=0.5)
CHIP = mat("chip", srgb("#202022"), rough=0.35)
GOLD = mat("gold pins", srgb("#d9b44a"), metal=1.0, rough=0.25)
CAP = mat("capacitor", srgb("#232a5c"), rough=0.3)
YELLOW = mat("yellow", srgb("#e8b81c"), rough=0.45)
RED = mat("red plastic", srgb("#c8161d"), rough=0.35, coat=0.5)
PINK = mat("cp2102 pink", srgb("#e0448f"), rough=0.4)
SCREEN_ON = mat("screen image", srgb("#0d1b2a"), rough=0.08, emission=srgb("#2b6cb0"), strength=1.6, coat=1.0)
GLASS = mat("lens glass", srgb("#06080c"), metal=0.2, rough=0.03, coat=1.0)
LED_G = mat("led green", srgb("#20d060"), emission=srgb("#20ff70"), strength=6)
LED_R = mat("led red", srgb("#ff3020"), emission=srgb("#ff3020"), strength=6)
FLOOR = mat("floor", srgb("#ececea"), rough=0.9)


def image_mat(name, path, strength=1.4):
    """An emissive picture (the screen), or the plain screen colour if the picture was not drawn yet."""
    if not path.exists():
        print("no", path, "- run screen_ui.py for the screen picture")
        return SCREEN_ON
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    b = nt.nodes["Principled BSDF"]
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = bpy.data.images.load(str(path))
    nt.links.new(tex.outputs["Color"], b.inputs["Base Color"])
    nt.links.new(tex.outputs["Color"], b.inputs["Emission Color"])
    b.inputs["Emission Strength"].default_value = strength
    b.inputs["Roughness"].default_value = 0.12
    b.inputs["Coat Weight"].default_value = 1.0
    return m


SCREEN_UI = image_mat("screen picture", HERE / "renders" / "screen_ui.png")
WIRE = {
    "red": mat("wire red", srgb("#d0121b"), rough=0.4),
    "black": mat("wire black", srgb("#18181a"), rough=0.45),
    "orange": mat("wire orange", srgb("#f08a1c"), rough=0.4),
    "brown": mat("wire brown", srgb("#6b3a1e"), rough=0.45),
    "yellow": mat("wire yellow", srgb("#f2cc19"), rough=0.4),
    "blue": mat("wire blue", srgb("#1f5fd0"), rough=0.4),
    "green": mat("wire green", srgb("#1ea84a"), rough=0.4),
    "grey": mat("wire grey", srgb("#8a8d92"), rough=0.5),
    "cable": mat("cable black", srgb("#121214"), rough=0.55),
}


# ---- geometry --------------------------------------------------------------------------------------------------------
def _axis_rot(axis):
    if axis == "x":
        return Matrix.Rotation(math.pi / 2, 4, "Y")
    if axis == "y":
        return Matrix.Rotation(-math.pi / 2, 4, "X")
    return Matrix.Identity(4)


class Part:
    """One object made of boxes, cylinders and prisms, each with its own material."""

    def __init__(self, name, floor):
        self.name, self.floor = name, floor
        self.bm = bmesh.new()
        self.mats: list[bpy.types.Material] = []

    def _set(self, verts, m):
        if m not in self.mats:
            self.mats.append(m)
        i = self.mats.index(m)
        for f in {f for v in verts for f in v.link_faces}:
            f.material_index = i

    def box(self, x0, y0, z0, dx, dy, dz, m, rot=None):
        """Box from its min corner; rot (Matrix) turns it about its centre."""
        c = Matrix.Translation((x0 + dx / 2, y0 + dy / 2, z0 + dz / 2))
        s = Matrix.Diagonal((dx, dy, dz, 1))
        ret = bmesh.ops.create_cube(self.bm, size=1, matrix=c @ (rot or Matrix.Identity(4)) @ s)
        self._set(ret["verts"], m)
        return self

    def cyl(self, centre, axis, r, length, m, seg=32, r2=None):
        """Cylinder (or cone, with r2) centred on centre, along axis 'x' / 'y' / 'z'."""
        mx = Matrix.Translation(centre) @ _axis_rot(axis)
        ret = bmesh.ops.create_cone(
            self.bm, cap_ends=True, segments=seg, radius1=r, radius2=r if r2 is None else r2, depth=length, matrix=mx
        )
        self._set(ret["verts"], m)
        return self

    def prism_y(self, profile, y0, dy, m):
        """Extrude an (x, z) outline from y0 to y0 + dy."""
        a = [self.bm.verts.new((x, y0, z)) for x, z in profile]
        b = [self.bm.verts.new((x, y0 + dy, z)) for x, z in profile]
        n = len(profile)
        self.bm.faces.new(list(reversed(a)))
        self.bm.faces.new(b)
        for i in range(n):
            self.bm.faces.new((a[i], a[(i + 1) % n], b[(i + 1) % n], b[i]))
        self._set(a + b, m)
        return self

    def prism_z(self, outline, z0, dz, m, offset=(0, 0)):
        """Extrude an (x, y) outline from z0 to z0 + dz."""
        ox, oy = offset
        a = [self.bm.verts.new((x + ox, y + oy, z0)) for x, y in outline]
        b = [self.bm.verts.new((x + ox, y + oy, z0 + dz)) for x, y in outline]
        n = len(outline)
        self.bm.faces.new(list(reversed(a)))
        self.bm.faces.new(b)
        for i in range(n):
            self.bm.faces.new((a[i], a[(i + 1) % n], b[(i + 1) % n], b[i]))
        self._set(a + b, m)
        return self

    def ring(self, mx, r_in, r_out, length, m, seg=48):
        """A tube (annulus extruded along local Z), placed by the matrix mx."""
        rings = []
        for z in (-length / 2, length / 2):
            for r in (r_out, r_in):
                rings.append(
                    [
                        self.bm.verts.new(
                            mx @ Vector((r * math.cos(2 * math.pi * i / seg), r * math.sin(2 * math.pi * i / seg), z))
                        )
                        for i in range(seg)
                    ]
                )
        bo, bi, to, ti = rings
        for i in range(seg):
            j = (i + 1) % seg
            self.bm.faces.new((bo[i], bo[j], to[j], to[i]))
            self.bm.faces.new((bi[j], bi[i], ti[i], ti[j]))
            self.bm.faces.new((bo[j], bo[i], bi[i], bi[j]))
            self.bm.faces.new((to[i], to[j], ti[j], ti[i]))
        self._set([v for r in rings for v in r], m)
        return self

    def quad_uv(self, corners, m):
        """One face with UVs 0..1 (corners: u0v0, u1v0, u1v1, u0v1), for an image."""
        uv = self.bm.loops.layers.uv.verify()
        vs = [self.bm.verts.new(c) for c in corners]
        f = self.bm.faces.new(vs)
        for loop, co in zip(f.loops, ((0, 0), (1, 0), (1, 1), (0, 1)), strict=True):
            loop[uv].uv = co
        self._set(vs, m)
        return self

    def obox(self, centre, size, rot, m):
        """Box of size (x, y, z) centred on centre, turned by rot (a 4x4 matrix)."""
        sx, sy, sz = size
        c = Vector(centre)
        return self.box(c.x - sx / 2, c.y - sy / 2, c.z - sz / 2, sx, sy, sz, m, rot=rot)

    def done(self, bevel=0.0, cutter=None, smooth=True):
        mesh = bpy.data.meshes.new(self.name)
        bmesh.ops.recalc_face_normals(self.bm, faces=self.bm.faces)
        self.bm.to_mesh(mesh)
        self.bm.free()
        for m in self.mats:
            mesh.materials.append(m)
        for p in mesh.polygons:
            p.use_smooth = smooth
        if smooth:
            mesh.set_sharp_from_angle(angle=math.radians(32))
        obj = bpy.data.objects.new(self.name, mesh)
        coll(self.floor).objects.link(obj)
        obj.parent = ROOT
        obj["floor"] = self.floor
        if cutter is not None:
            mod = obj.modifiers.new("holes", "BOOLEAN")
            mod.object = cutter
            mod.operation = "DIFFERENCE"
            mod.solver = "EXACT"
        if bevel:
            mod = obj.modifiers.new("bevel", "BEVEL")
            mod.width = bevel
            mod.segments = 2
            mod.limit_method = "ANGLE"
        return obj


def at(centre, axis):
    return Matrix.Translation(centre) @ _axis_rot(axis)


def towards(direction):
    """Rotation taking local +Z to direction."""
    return Vector(direction).normalized().to_track_quat("Z", "Y").to_matrix().to_4x4()


def _fillet(points, rad=7.0, n=6):
    """Polyline with every corner rounded (radius rad): tidy bends instead of free curves."""
    pts = [Vector(p) for p in points]
    out = [pts[0]]
    for i in range(1, len(pts) - 1):
        a, b, c = pts[i - 1], pts[i], pts[i + 1]
        da, dc = a - b, c - b
        if da.length < 1e-6 or dc.length < 1e-6:
            continue
        r = min(rad, da.length / 2.2, dc.length / 2.2)
        p1, p2 = b + da.normalized() * r, b + dc.normalized() * r
        out += [(1 - t) ** 2 * p1 + 2 * (1 - t) * t * b + t * t * p2 for t in (k / n for k in range(n + 1))]
    out.append(pts[-1])
    return out


PLUGS = {  # body (size, material) around the wire's end, the end itself at the plug's tip
    "ferrule": [((2.4, 2.4, 9), "zinc")],
    "dupont": [((2.6, 2.6, 14), "black")],
    "usb": [((12, 4.5, 12), "zinc"), ((16, 8, 18), "cable")],
    "usbc": [((8.4, 2.6, 7), "zinc"), ((11, 6, 16), "cable")],
    "hdmi": [((6.5, 2.4, 6), "zinc"), ((12, 7, 18), "cable")],
}


def plug(name, floor, tip, direction, kind):
    """A connector whose tip sits at tip, pointing along direction (from the cable into the socket)."""
    rot = towards(direction)
    d = Vector(direction).normalized()
    p = Part(f"{name} {kind}", floor)
    back = 0.0
    for size, mname in PLUGS[kind]:
        m = {"zinc": ZINC, "black": BLACK, "cable": WIRE["cable"]}[mname]
        p.obox(Vector(tip) - d * (back + size[2] / 2), size, rot, m)
        back += size[2]
    obj = p.done(0.3)
    obj["wire"] = True
    coll("wires").objects.link(obj)
    coll(floor).objects.unlink(obj)
    return back


def wire(name, floor, points, colour, r=1.3, ends=(None, None)):
    """A cable through points (corners rounded), with an optional connector at each end, as a mesh."""
    pts = [Vector(p) for p in points]
    for k, (i, j) in enumerate(((0, 1), (-1, -2))):
        kind = ends[k]
        if kind:
            d = (pts[i] - pts[j]).normalized()
            length = plug(name, floor, pts[i], d, kind)
            pts[i] = pts[i] - d * (length - 1)
    cu = bpy.data.curves.new(name, "CURVE")
    cu.dimensions = "3D"
    cu.bevel_depth = r
    cu.bevel_resolution = 3
    cu.use_fill_caps = True
    sp = cu.splines.new("POLY")
    path = _fillet(pts, rad=max(5.0, 4 * r))
    sp.points.add(len(path) - 1)
    for pt, co in zip(sp.points, path, strict=True):
        pt.co = (*co, 1.0)
    cu.materials.append(WIRE[colour])
    tmp = bpy.data.objects.new(name + "-curve", cu)
    SCENE.collection.objects.link(tmp)
    dg = bpy.context.evaluated_depsgraph_get()
    mesh = bpy.data.meshes.new_from_object(tmp.evaluated_get(dg))
    bpy.data.objects.remove(tmp)
    bpy.data.curves.remove(cu)
    obj = bpy.data.objects.new(name, mesh)
    coll("wires").objects.link(obj)
    obj.parent = ROOT
    obj["floor"] = floor
    obj["wire"] = True
    return obj


def pair(name, floor, points, r=1.3, sep=3.0, axis=(0, 1, 0), colours=("red", "black"), ends=(None, None)):
    """A red/black pair: the same path, the second one shifted by sep along axis."""
    a = Vector(axis) * sep
    wire(name + " +", floor, points, colours[0], r, ends)
    wire(name + " -", floor, [tuple(Vector(p) + a) for p in points], colours[1], r, ends)


def bundle(name, floor, points, colours, r=0.7, step=(1.0, 1.0, 0.0), ends=(None, None)):
    """Thin parallel conductors (jumpers, servo leads)."""
    for i, c in enumerate(colours):
        off = Vector(step) * (i * 2.0 * r)
        wire(f"{name} {c}", floor, [tuple(Vector(p) + off) for p in points], c, r, ends)


def tie(name, floor, point, direction, r=4.0):
    """A zip tie round a cable bundle at point, the bundle running along direction."""
    p = Part(name, floor)
    p.ring(Matrix.Translation(point) @ towards(direction), r, r + 1.2, 3.2, WHITE, seg=24)
    p.box(point[0] - 2, point[1] - 2, point[2] + r, 4, 4, 3, WHITE, rot=towards(direction))
    obj = p.done(0.2)
    obj["wire"] = True
    return obj


def cutter(name, holes, z0, t):
    p = Part(name, "cutters")
    for x, y, d, _ in holes:
        p.cyl((x, y, z0 + t / 2), "z", d / 2, t + 4, BLACK, seg=40)
    obj = p.done()
    obj.hide_render = True
    obj.display_type = "WIRE"
    obj.hide_set(True)
    return obj


# ---- profiles -------------------------------------------------------------------------------------------------------
def vslot_2040(lx=40, ly=20):
    """2040 V-slot cross-section (simplified slots), lx along X, ly along Y, from (0, 0)."""
    long_x = lx >= ly
    a, b = (lx, ly) if long_x else (ly, lx)
    pts = [(0, 0), (a / 4 - 3, 0), (a / 4 - 3, 6), (a / 4 + 3, 6), (a / 4 + 3, 0)]
    pts += [(3 * a / 4 - 3, 0), (3 * a / 4 - 3, 6), (3 * a / 4 + 3, 6), (3 * a / 4 + 3, 0), (a, 0)]
    pts += [(a, b / 2 - 3), (a - 6, b / 2 - 3), (a - 6, b / 2 + 3), (a, b / 2 + 3), (a, b)]
    pts += [(3 * a / 4 + 3, b), (3 * a / 4 + 3, b - 6), (3 * a / 4 - 3, b - 6), (3 * a / 4 - 3, b)]
    pts += [(a / 4 + 3, b), (a / 4 + 3, b - 6), (a / 4 - 3, b - 6), (a / 4 - 3, b), (0, b)]
    pts += [(0, b / 2 + 3), (6, b / 2 + 3), (6, b / 2 - 3), (0, b / 2 - 3)]
    return pts if long_x else [(y, x) for x, y in pts]


# ---- frame -----------------------------------------------------------------------------------------------------------
def build_frame():
    for name, z in (("bottom", Z_BOTTOM), ("middle", Z_MIDDLE), ("top", Z_TOP)):
        t = PLATE_T[name]
        cut = cutter(f"{name} holes", HOLES[name], z, t)
        Part(f"{name} plate (cast acrylic {L}x{W}x{t})", name).box(0, 0, z, L, W, t, ACRYLIC).done(
            0.6, cut, smooth=False
        )
    for k, z0 in enumerate((ZB, ZM)):
        floor = f"posts{k + 1}"
        p = Part(f"2040 posts, floor {k + 1}", floor)
        for x in (0, L - POST_X):
            for y in (0, W - POST_Y):
                p.prism_z(vslot_2040(), z0, SEG, VSLOT, offset=(x, y))
        p.done(0.4)
    # corner brackets at every post joint, with their bolts
    joints = [(ZB, +1, "posts1"), (Z_MIDDLE, -1, "posts1"), (ZM, +1, "posts2"), (Z_TOP, -1, "posts2")]
    for z, up, floor in joints:
        p = Part(f"corner brackets {floor} {'up' if up > 0 else 'down'}", floor)
        for x, y, _, _ in POST_HOLES:
            inner = 1 if y < W / 2 else -1
            yface = POST_Y if inner > 0 else W - POST_Y
            foot_y = yface if inner > 0 else yface - 20
            foot_z = z if up > 0 else z - 3
            p.box(x - 10, foot_y, foot_z, 20, 20, 3, CAST)
            leg_y = yface if inner > 0 else yface - 3
            leg_z = z if up > 0 else z - 20
            p.box(x - 10, leg_y, leg_z, 20, 3, 20, CAST)
            prof = [(0, 0), (14, 0), (0, 14)]
            gy = [(yy, zz) for yy, zz in prof]
            for gx in (x - 10, x + 8):
                outline = [(gx, foot_y + (gy0 if inner > 0 else 20 - gy0)) for gy0, _ in gy]
                del outline
            p.box(x - 1, leg_y + (3 if inner > 0 else -12), foot_z + (3 if up > 0 else -12), 2, 12, 12, CAST)
            # plate bolt head on the far side of the plate, locknut under the bracket foot
            pt = PLATE_T["bottom"] if z in (ZB, Z_BOTTOM) else PLATE_T["middle"] if z in (ZM, Z_MIDDLE) else 5
            hz = z - pt - 3.5 if up > 0 else z + pt
            p.cyl((x, y, hz + 1.75), "z", 4.6, 3.5, ZINC, seg=6)
            p.cyl((x, y, (foot_z + 3 + 2.5) if up > 0 else (foot_z - 2.5)), "z", 4.6, 5, ZINC, seg=6)
            p.cyl((x, yface - inner * 0.5 + inner * 2, leg_z + 10), "y", 4.2, 3, ZINC, seg=6)
        p.done(0.3)


# ---- under the bottom plate ------------------------------------------------------------------------------------------
def build_drive():
    for xa in AXLE_X:
        for side, yc in (("left", WHEEL_YC[0]), ("right", WHEEL_YC[1])):
            w = Part(f"wheel 130x60 {side} x{xa}", "wheels")
            out = 1 if yc > W / 2 else -1
            w.ring(at((xa, yc, WHEEL_R), "y"), 42, WHEEL_R - 6, WHEEL_W - 2, RUBBER, seg=72)
            for sd in (-1, 1):  # two rows of lugs, staggered, slanted opposite ways
                for i in range(22):
                    a = 2 * math.pi * (i + (0.5 if sd > 0 else 0)) / 22
                    rr = WHEEL_R - 4.5
                    rot = Matrix.Rotation(-a, 4, "Y") @ Matrix.Rotation(sd * 0.35, 4, "X")
                    c = (xa + rr * math.cos(a), yc + sd * (WHEEL_W / 4 + 1), WHEEL_R + rr * math.sin(a))
                    w.obox(c, (9, WHEEL_W / 2 - 3, 10), rot, RUBBER)
            face = yc + out * (WHEEL_W / 2 - 5)
            w.ring(at((xa, yc, WHEEL_R), "y"), 36, 43, WHEEL_W - 8, RIM_RED, seg=64)  # rim barrel
            w.ring(at((xa, face, WHEEL_R), "y"), 33, 44, 5, RIM_RED, seg=64)  # outer lip
            for k in range(5):  # spokes
                a = 2 * math.pi * k / 5 + 0.3
                c = (xa + 24 * math.cos(a), face - out * 2, WHEEL_R + 24 * math.sin(a))
                w.obox(c, (24, 6, 9), Matrix.Rotation(-a, 4, "Y"), RIM_RED)
            w.cyl((xa, face - out * 2, WHEEL_R), "y", 13, 10, RIM_RED, seg=40)  # hub
            w.cyl((xa, face + out * 3.5, WHEEL_R), "y", 6, 4, STEEL, seg=6)  # hex coupler nut
            w.cyl((xa, face + out * 5.6, WHEEL_R), "y", 3, 1.2, STEEL, seg=16)
            w.done(0.5)
            # JGB37-545 motor: gearbox at the wheel, motor can, end cap with its two terminals; L bracket under plate
            inward = 1 if side == "left" else -1
            y0 = 0 if side == "left" else W
            m = Part(f"JGB37 motor {side} x{xa}", "wheels")
            m.cyl((xa, y0 + inward * 13.5, WHEEL_R), "y", 18.5, 27, BRASS, seg=40)
            m.cyl((xa, y0 + inward * 51, WHEEL_R), "y", 17.5, 48, STEEL, seg=40)
            m.cyl((xa, y0 + inward * 77.5, WHEEL_R), "y", 15, 5, BLACK, seg=32)
            for dx in (-6, 6):
                m.box(xa + dx - 1.5, y0 + inward * 80 - 0.5, WHEEL_R - 2, 3, 3 * inward or 3, 4, BRASS)
            m.cyl((xa, y0 - inward * 10, WHEEL_R), "y", 3, 22, STEEL, seg=16)  # shaft into the coupler
            m.cyl((xa, y0 - inward * 10, WHEEL_R), "y", 7, 12, BRASS, seg=24)  # coupler
            bx = y0 - 3 if side == "left" else y0
            m.box(xa - 20, bx, WHEEL_R - 22, 40, 3, Z_BOTTOM - (WHEEL_R - 22), STEEL)
            fy = y0 - 3 if side == "left" else y0 - 42
            m.box(xa - 20, fy, Z_BOTTOM - 3, 40, 45, 3, STEEL)
            m.done(0.3)


# ---- boards ----------------------------------------------------------------------------------------------------------
def standoffs(p, x0, y0, dx, dy, z, h, inset=3.5, m=BRASS, hexagon=True):
    for x in (x0 + inset, x0 + dx - inset):
        for y in (y0 + inset, y0 + dy - inset):
            p.cyl((x, y, z + h / 2), "z", 2.8, h, m, seg=6 if hexagon else 16)


def header(p, x0, y0, n, along="x", pitch=2.54, rows=1, h=8.5, colour=CHIP):
    lx, ly = (n * pitch, rows * pitch) if along == "x" else (rows * pitch, n * pitch)
    p.box(x0, y0, 0, lx, ly, 2.5, colour)
    return lx, ly


def terminal(p, x0, y0, z, n, along="x", m=TERM_GREEN):
    """Green screw terminal, n positions, 5 mm pitch, 10 mm tall, with its screws."""
    lx, ly = (5 * n, 8) if along == "x" else (8, 5 * n)
    p.box(x0, y0, z, lx, ly, 10, m)
    for i in range(n):
        cx = x0 + 2.5 + 5 * i if along == "x" else x0 + 4
        cy = y0 + 4 if along == "x" else y0 + 2.5 + 5 * i
        p.cyl((cx, cy, z + 10.2), "z", 1.6, 0.6, ZINC, seg=16)


def build_bottom_floor():
    z = ZB
    # battery 3S2P: six 18650s in blue wrap, a velcro strap over it
    b = Part("battery 3S2P 12 V 5100 mAh", "bottom")
    b.box(116, 101, z, 68, 58, 40, BATT)
    b.box(140, 99, z, 20, 62, 41.5, MATTE)
    b.box(138, 99, z + 41.5, 24, 62, 0.01, MATTE)
    b.done(6)
    # MDD10A x 2 on 10 mm spacers
    for k, y0 in ((1, 10), (2, 188)):
        p = Part(f"MDD10A motor driver #{k}", "bottom")
        standoffs(p, 80, y0, 84, 62, z, 10)
        pz = z + 10
        p.box(80, y0, pz, 84, 62, 1.6, PCB_BLACK)
        top = pz + 1.6
        terminal(p, 80.5, y0 + 23, top, 2, along="y")  # power in, front edge
        edge = y0 + 62 - 8 if k == 1 else y0
        terminal(p, 95, edge, top, 2)  # motor 1
        terminal(p, 135, edge, top, 2)  # motor 2
        for cx in (110, 122, 134, 146):
            p.box(cx, y0 + 22, top, 7, 7, 1.4, CHIP)
        for cx in (100, 118):
            p.cyl((cx, y0 + 40, top + 6), "z", 4, 12, CAP, seg=24)
        p.box(160, y0 + 23, top, 3, 16, 8.5, CHIP)  # control header
        for i in range(5):
            p.box(160.6, y0 + 24 + i * 3, top + 8.5, 0.6, 0.6, 3, GOLD)
        p.box(140, y0 + 47, top, 6, 4, 2, ZINC)
        p.box(150, y0 + 47, top, 6, 4, 2, ZINC)
        p.done(0.2)
    # XL4016 buck on 8 mm spacers
    p = Part("XL4016 buck converter (servos 6 V)", "bottom")
    standoffs(p, 175, 45, 55, 50, z, 8)
    pz = z + 8
    p.box(175, 45, pz, 55, 50, 1.6, PCB_BLUE)
    top = pz + 1.6
    for hx in (182, 205):
        p.box(hx, 47, top, 18, 14, 4, MATTE)
        for i in range(6):
            p.box(hx + i * 3.2, 47, top + 4, 1.4, 14, 14, MATTE)
    p.cyl((206, 78, top + 4.5), "z", 10, 9, COPPER, seg=40)
    p.cyl((206, 78, top + 4.6), "z", 4, 9.2, MATTE, seg=24)
    p.cyl((187, 80, top + 7), "z", 5, 14, CAP, seg=24)
    p.cyl((224, 82, top + 7), "z", 5, 14, CAP, seg=24)
    p.box(218, 66, top, 8, 8, 8, PCB_BLUE)
    p.cyl((222, 70, top + 9), "z", 2, 2, ZINC, seg=16)
    terminal(p, 175.5, 58, top, 2, along="y")
    terminal(p, 221.5, 47.5, top, 2, along="y")
    p.done(0.2)
    # 3 x Mini560 5 V on tape, the fuse holder next to them
    for i, (x0, y0) in enumerate(((176, 166), (176, 184), (203, 166))):
        p = Part(f"Mini560 5 V #{i + 1}", "bottom")
        p.box(x0, y0, z, 22, 17, 1.0, WHITE)  # tape
        p.box(x0, y0, z + 1, 22, 17, 1.6, PCB_BLUE)
        p.box(x0 + 8, y0 + 5, z + 2.6, 7, 7, 3.5, MATTE)
        p.box(x0 + 2, y0 + 6, z + 2.6, 4, 5, 1.2, CHIP)
        p.box(x0 + 16, y0 + 4, z + 2.6, 4, 9, 2.4, CAP)
        p.done(0.15)
    p = Part("fuse holder + 10 A fuse", "bottom")
    p.cyl((214, 196, z + 6), "x", 6, 30, BLACK, seg=24)
    p.cyl((214, 196, z + 6), "x", 6.6, 6, BLACK, seg=24)
    p.done(0.3)
    # ESP32 on tape
    p = Part("ESP32 30-pin", "bottom")
    p.box(175, 10, z, 55, 28, 1.0, WHITE)
    p.box(175, 10, z + 1, 55, 28, 1.6, PCB_BLACK)
    top = z + 2.6
    p.box(195, 15, top, 18, 18, 3.2, STEEL)
    p.box(213, 17, top, 12, 14, 0.8, PCB_BLUE)
    p.box(226, 20, top, 6, 8, 3, STEEL)  # USB-C
    for yy in (10.5, 35):
        p.box(178, yy, top, 38, 2.5, 2.5, CHIP)
    p.box(180, 22, top, 3, 3, 1, ZINC)
    p.box(186, 22, top, 3, 3, 1, ZINC)
    p.done(0.15)
    # XT60 pair between the battery and the harness
    p = Part("XT60 battery connector (pair)", "bottom")
    p.box(97, 117, z, 15, 16, 8.4, YELLOW)
    p.box(82, 117.6, z + 0.3, 15, 14.8, 7.8, YELLOW)
    p.box(95.5, 116.5, z, 3, 17, 8.8, YELLOW)
    p.done(1.0)
    # 2 x 3-pin barrier terminal blocks
    p = Part("2 x terminal barrier block 3-pin", "bottom")
    for y0 in (135, 160):
        p.box(17, y0, z, 40, 15, 14, BLACK)
        for i in range(3):
            p.box(17 + 13.3 * i, y0, z + 14, 1.2, 15, 3, BLACK)
            p.cyl((23 + 14 * i, y0 + 7.5, z + 14.5), "z", 2.8, 1.5, ZINC, seg=20)
        for xx in (17 - 4, 57):
            p.box(xx, y0 + 4, z, 4, 7, 2, BLACK)
    p.done(0.3)


def build_middle_floor():
    z = ZM
    p = Part("Raspberry Pi 5 in its aluminium case", "middle")
    p.box(30, 98, z, 95, 64, 26, MATTE)
    for i in range(11):
        p.box(36 + i * 7.5, 101, z + 26, 3.5, 58, 4, MATTE)
    p.box(40, 156, z + 26, 52, 5, 0.6, CHIP)  # GPIO opening
    for i in range(20):
        p.box(41 + i * 2.54, 157.5, z + 26, 0.6, 0.6, 5, GOLD)
    p.box(125, 102, z + 3, 3, 14, 14, STEEL)  # ethernet
    p.box(125, 120, z + 4, 3, 14, 15, STEEL)  # USB
    p.box(125, 138, z + 4, 3, 14, 15, STEEL)
    p.box(38, 97, z + 7, 9, 2, 4, STEEL)  # USB-C power
    p.box(54, 97, z + 7, 7, 2, 3.5, STEEL)  # micro-HDMI x2
    p.box(66, 97, z + 7, 7, 2, 3.5, STEEL)
    for xx in (55, 100):  # zip ties through the plate
        p.box(xx - 2, 95, z + 26.5, 4, 70, 1.2, WHITE)
        p.box(xx - 2, 95, z - 1, 4, 1.2, 28.7, WHITE)
        p.box(xx - 2, 163.8, z - 1, 4, 1.2, 28.7, WHITE)
    p.done(1.2)
    p = Part("IMU on 12 mm spacers", "middle")
    standoffs(p, 139, 121, 22, 17, z, 12, inset=2.5)
    p.box(139, 121, z + 12, 22, 17, 1.6, PCB_BLUE)
    p.box(146, 126, z + 13.6, 5, 5, 1, CHIP)
    p.box(140, 135.5, z + 13.6, 20, 2.5, 2.5, CHIP)
    p.done(0.1)
    p = Part("PCA9685 servo driver on 12 mm spacers", "middle")
    standoffs(p, 185, 117, 62, 26, z, 12)
    pz = z + 12
    p.box(185, 117, pz, 62, 26, 1.6, PCB_BLUE)
    top = pz + 1.6
    for row, m in enumerate((MATTE, RED, YELLOW)):
        p.box(198, 135 + row * 2.54, top, 16 * 2.54, 2.54, 8.5, m)
        for k in range(16):
            p.box(198.95 + k * 2.54, 135.95 + row * 2.54, top + 8.5, 0.64, 0.64, 3, GOLD)
    p.box(205, 124, top, 10, 6, 1.4, CHIP)
    terminal(p, 210, 117.5, top, 2)
    p.cyl((228, 126, top + 4), "z", 3, 8, CAP, seg=20)
    for xx in (186, 243):
        p.box(xx, 122, top, 2.5, 15, 2.5, CHIP)
    p.done(0.15)
    p = Part("CP2102 USB-UART (LiDAR)", "middle")
    p.box(128, 120, z + 5, 12, 12, 5, STEEL)
    p.box(140, 120.5, z + 4.5, 22, 11, 6, PINK)
    p.done(0.5)


def screen_frame():
    """Origin at the screen's front-bottom edge, u up the screen, b into it (back), as in dims.screen_corners()."""
    t = math.radians(SCREEN_TILT)
    fb = screen_corners()[0]
    u = Vector((math.sin(t), 0, math.cos(t)))
    b = Vector((math.cos(t), 0, -math.sin(t)))
    return Vector((fb[0], 0, fb[1])), u, b


def screen_point(up, back, y):
    o, u, b = screen_frame()
    return tuple(o + u * up + b * back + Vector((0, y, 0)))


def build_top_floor():
    z = ZT
    o, u, b = screen_frame()
    rot = Matrix(((b.x, 0, u.x, 0), (0, 1, 0, 0), (b.z, 0, u.z, 0), (0, 0, 0, 1)))
    y0 = (W - SCREEN_W) / 2

    def sbox(p, back0, up0, yy, dback, dup, dy, m):
        c = o + b * (back0 + dback / 2) + u * (up0 + dup / 2) + Vector((0, yy + dy / 2, 0))
        p.box(c.x - dback / 2, c.y - dy / 2, c.z - dup / 2, dback, dy, dup, m, rot=rot)

    p = Part('10.1" HDMI screen', "top")
    sbox(p, 0, 0, y0, 9, SCREEN_H, SCREEN_W, BLACK)
    disp = (W - SCREEN_W) / 2 + 7, (W + SCREEN_W) / 2 - 7  # the picture: u from the viewer's left (robot's right)

    def corner(u, v):
        return tuple(
            o + b * -0.4 + uvec * (8 + v * (SCREEN_H - 16)) + Vector((0, disp[1] - u * (disp[1] - disp[0]), 0))
        )

    uvec = u
    pic = Part('10.1" screen picture', "top")
    pic.quad_uv([corner(0, 0), corner(1, 0), corner(1, 1), corner(0, 1)], SCREEN_UI)
    pic.done(smooth=False)
    sbox(p, 9, 18, y0 + 40, 9, 60, 120, PCB_GREEN)  # driver board on the back
    sbox(p, 12, 22, y0 + 52, 7, 9, 15, STEEL)  # HDMI
    sbox(p, 12, 22, y0 + 72, 7, 8, 10, STEEL)  # USB
    p.done(0.8)
    st = Part("screen stands (acrylic, 65 deg)", "top")
    for ys in (y0 + 30, y0 + SCREEN_W - 36):
        st.prism_y(stand_profile(), ys, 6, ACRYLIC)
    st.done(0.4, smooth=False)
    # emergency stop LA38 in its 22 mm hole
    p = Part("emergency stop LA38", "top")
    p.cyl((275, 200, z + 2), "z", 16, 4, YELLOW, seg=40)
    p.cyl((275, 200, z + 8), "z", 10, 8, YELLOW, seg=32)
    p.cyl((275, 200, z + 16), "z", 20, 8, RED, seg=48, r2=17)
    p.cyl((275, 200, z + 21.5), "z", 17, 3, RED, seg=48, r2=12)
    p.box(260, 185, Z_TOP - 36, 30, 30, 36, MATTE)
    p.box(262, 187, Z_TOP - 46, 26, 26, 10, BLACK)
    p.done(0.6)
    p = Part("battery % indicator", "top")
    p.box(160, 12, z, 40, 25, 8, BLACK)
    for i in range(4):
        p.box(166 + i * 7, 22, z + 8, 5, 5, 0.6, LED_G if i < 3 else LED_R)
    p.done(0.6)
    # riser, its brackets, camera shelf, pan/tilt, camera, LiDAR
    p = Part("2040 riser 240 mm", "top")
    p.prism_z(vslot_2040(RDX, RDY), z, RISER_LEN, VSLOT, offset=(RX, RY))
    p.done(0.4)
    p = Part("riser, shelf and LiDAR brackets", "top")
    p.box(RX - 20, RY, z, 20, 20, 3, CAST)  # front, foot on the deck
    p.box(RX - 3, RY, z, 3, 20, 20, CAST)
    p.box(RX + RDX, RY + 20, z, 20, 20, 3, CAST)  # back
    p.box(RX + RDX, RY + 20, z, 3, 20, 20, CAST)
    sd, sw, sth = SHELF
    p.box(RX - 20, RY + 10, SHELF_Z - 3, 20, 20, 3, CAST)  # under the camera shelf
    p.box(RX - 3, RY + 10, SHELF_Z - 20, 3, 20, 20, CAST)
    p.box(RX + RDX, RY + 10, Z_RISER_TOP - 20, 3, 20, 20, CAST)  # under the LiDAR plate
    p.box(RX + RDX, RY + 10, Z_RISER_TOP - 3, 20, 20, 3, CAST)
    p.done(0.3)
    p = Part("camera shelf (acrylic 4 mm)", "top")
    p.box(RX - sd, W / 2 - sw / 2, SHELF_Z, sd, sw, sth, ACRYLIC)
    p.done(0.5, smooth=False)
    zs = SHELF_Z + sth
    p = Part("pan/tilt: 2 x MG995 + bracket set", "top")
    p.box(190, 120, zs, 40.7, 19.7, 36, BLACK)  # pan servo, shaft up
    p.box(183, 120, zs + 26, 54.5, 19.7, 2.5, BLACK)
    p.cyl((200, 130, zs + 38), "z", 3, 4, WHITE, seg=16)
    p.cyl((200, 130, zs + 40.5), "z", 11, 2, STEEL, seg=32)  # round metal horn
    zu = zs + 42
    p.box(186, 110, zu, 44, 46, 3, MATTE)  # U bracket
    p.box(186, 110, zu, 44, 3, 12, MATTE)
    p.box(186, 153, zu, 44, 3, 12, MATTE)
    p.box(190, 156, zu - 6, 40.7, 19.7, 18, BLACK)  # tilt servo on the side
    p.box(186, 110, zu + 12, 44, 46, 2, MATTE)  # camera plate
    p.done(0.4)
    cd, cw, ch = CAM_BOX
    cz0 = zu + 14  # on the camera plate
    assert abs(cz0 + ch / 2 - CAM_Z) < 0.01, (cz0, CAM_Z)
    p = Part("Hollyland Lyra 4K webcam", "top")
    p.box(190, W / 2 - cw / 2, cz0, cd, cw, ch, MATTE)
    p.cyl((190, W / 2 + 15, CAM_Z), "x", 17, 2, STEEL, seg=48)
    p.cyl((189.6, W / 2 + 15, CAM_Z), "x", 13.5, 2, GLASS, seg=48)
    p.cyl((189.8, W / 2 - 22, CAM_Z + 12), "x", 1.6, 1, LED_G, seg=12)
    p.box(220, W / 2 - 6, CAM_Z - 6, 2, 12, 5, STEEL)  # USB-C at the back
    p.cyl((205, W / 2, cz0 - 0.5), "z", 3.2, 1, ZINC, seg=16)  # 1/4"-20 screw
    p.done(5)
    lx, ly, lt = LIDAR_PLATE
    p = Part("LiDAR plate (acrylic 4 mm)", "top")
    p.box(RX + RDX / 2 - lx / 2, W / 2 - ly / 2, Z_RISER_TOP, lx, ly, lt, ACRYLIC)
    p.done(0.5, smooth=False)
    p = Part("LD06 LiDAR", "top")
    cx = RX + RDX / 2
    p.box(cx - 19.3, W / 2 - 19.3, Z_LIDAR_BASE, 38.6, 38.6, 12, MATTE)
    p.cyl((cx, W / 2, Z_LIDAR_BASE + 17), "z", 18.5, 10, MATTE, seg=48)
    p.cyl((cx, W / 2, Z_LIDAR_BASE + 22.5), "z", 18.7, 4, GLASS, seg=48)
    p.cyl((cx, W / 2, Z_LIDAR_BASE + 29), "z", 18.5, 9, MATTE, seg=48)
    p.cyl((cx + 19, W / 2 + 12, Z_LIDAR_BASE + 4), "x", 2, 6, WHITE, seg=12)
    p.done(1.0)


# ---- wiring ----------------------------------------------------------------------------------------------------------
def build_wiring():
    """Every cable, routed the way a tidy build would be: along lanes on the plates (a lane height k per crossing
    level, so cables cross over each other), through the drilled holes, zip-tied up the riser, and ending in the
    connector its terminal takes (ferrule, Dupont, USB, HDMI)."""
    zb, zm = ZB, ZM

    def bt(x, y, k=0):  # on the bottom floor, lane level k
        return (x, y, zb + 1.6 + 2.8 * k)

    def md(x, y, k=0):  # on the middle floor
        return (x, y, zm + 2.0 + 3.2 * k)

    sc = 106.0  # height of a barrier-block screw clamp
    f = ("ferrule", "ferrule")
    # -- battery -> XT60 -> fuse -> e-stop (top floor) -> + block; battery - -> XT60 -> - block
    wire("battery + lead", "bottom", [(116, 121, zb + 30), (114, 121, zb + 18), (112, 121, zb + 4.2)], "red", 1.6)
    wire("battery - lead", "bottom", [(116, 129, zb + 30), (114, 129, zb + 18), (112, 129, zb + 4.2)], "black", 1.6)
    wire(
        "12 V: XT60 to fuse",
        "bottom",
        [
            (82, 121, zb + 4.2),
            (74, 121, zb + 2),
            bt(72, 112),
            bt(72, 98),
            bt(240, 98),
            bt(240, 196),
            (230, 196, zb + 6),
        ],
        "red",
        1.6,
    )
    wire(
        "12 V: fuse to e-stop",
        "bottom",
        [
            (199, 196, zb + 6),
            bt(194, 196),
            bt(194, 206),
            (200, 210, zb + 14),
            (200, 210, ZM + 36),
            (262, 197, ZM + 36),
            (264, 196, Z_TOP - 50),
        ],
        "red",
        1.6,
    )
    wire(
        "12 V: e-stop to + block",
        "bottom",
        [
            (284, 204, Z_TOP - 50),
            (284, 204, ZM + 30),
            (203, 213, ZM + 30),
            (202, 213, zb + 14),
            bt(202, 213, 1),
            bt(172, 213, 1),
            bt(172, 180, 1),
            bt(65, 180, 1),
            bt(65, 126, 1),
            bt(23, 126, 1),
            (23, 131, sc),
            (23, 140, sc),
        ],
        "red",
        1.6,
        ends=(None, "ferrule"),
    )
    wire(
        "ground: XT60 to - block",
        "bottom",
        [(82, 129, zb + 4.2), (74, 129, zb + 2), bt(62, 129), bt(62, 186), bt(23, 186), (23, 180, sc), (23, 170, sc)],
        "black",
        1.6,
        ends=(None, "ferrule"),
    )
    # -- blocks -> the two motor drivers, the 6 V buck, the 5 V bucks
    wire(
        "12 V to MDD10A #1",
        "bottom",
        [(37, 140, sc), (37, 130, sc), bt(33, 126), bt(33, 38), bt(74, 38), (80, 35.5, 106.5), (85, 35.5, 106.5)],
        "red",
        1.3,
        ends=f,
    )
    wire(
        "ground to MDD10A #1",
        "bottom",
        [
            (37, 162, sc),
            (37, 157, sc),
            bt(40, 155, 1),
            bt(68, 155, 1),
            bt(68, 41, 1),
            (78, 40.5, 106.5),
            (85, 40.5, 106.5),
        ],
        "black",
        1.3,
        ends=f,
    )
    wire(
        "12 V to MDD10A #2",
        "bottom",
        [(51, 140, sc), (51, 130, sc), bt(54, 126), bt(74, 126), bt(74, 213.5), (80, 213.5, 106.5), (85, 213.5, 106.5)],
        "red",
        1.3,
        ends=f,
    )
    wire(
        "ground to MDD10A #2",
        "bottom",
        [
            (51, 169, sc),
            (51, 178, sc),
            bt(54, 190, 1),
            bt(77, 190, 1),
            bt(77, 218.5, 1),
            (80, 218.5, 106.5),
            (85, 218.5, 106.5),
        ],
        "black",
        1.3,
        ends=f,
    )
    wire(
        "12 V to XL4016",
        "bottom",
        [
            (37.8, 140, sc),
            (38.5, 130, sc),
            bt(39, 126, 2),
            bt(39, 80, 2),
            bt(170, 80, 2),
            bt(170, 60.5, 2),
            (175, 60.5, 105),
            (180, 60.5, 105),
        ],
        "red",
        1.0,
        ends=f,
    )
    wire(
        "ground to XL4016",
        "bottom",
        [
            (37.8, 162, sc),
            (41, 157, sc),
            bt(42, 154, 2),
            bt(42, 84, 2),
            bt(173, 84, 2),
            bt(173, 65.5, 2),
            (176, 65.5, 105),
            (180, 65.5, 105),
        ],
        "black",
        1.0,
        ends=f,
    )
    wire(
        "12 V to the Mini560s",
        "bottom",
        [(51.8, 140, sc), (54, 130, sc), bt(59, 126, 2), bt(59, 163, 2), bt(172, 163, 2), (178, 169, zb + 3.5)],
        "red",
        0.8,
    )
    wire(
        "ground to the Mini560s",
        "bottom",
        [(51.8, 169, sc), (52, 180, sc), bt(56, 187, 2), bt(172, 187, 2), (178, 180, zb + 3.5)],
        "black",
        0.8,
    )

    # -- motor leads: down the four 10 mm holes to the motors' end caps
    def motor(name, start, lane, hole, cap, k):
        hx, hy = hole
        pts = [start, (start[0], start[1] + lane, 106.5), bt(start[0], start[1] + 2 * lane, k)]
        pts += [bt(hx + 8 * (1 if start[0] > hx else -1), hy + (8 if lane > 0 else -8), k), (hx, hy, zb - 1)]
        pts += [(hx, hy, Z_BOTTOM - 6), cap]
        pair(name, "bottom", pts, r=0.9, sep=2.6, axis=(1, 0, 0))

    motor("motor leads front-left", (96.5, 68, 106.5), 6, (AXLE_X[0], 90), (AXLE_X[0], 83, 66), 0)
    motor("motor leads rear-left", (136.5, 68, 106.5), 6, (AXLE_X[1], 90), (AXLE_X[1], 83, 66), 0)
    motor("motor leads front-right", (96.5, 192, 106.5), -6, (66, 200), (AXLE_X[0], W - 83, 66), 2)
    motor("motor leads rear-right", (136.5, 192, 106.5), -6, (AXLE_X[1], 170), (AXLE_X[1], W - 83, 66), 2)
    # -- ESP32 -> MDD10A control headers (Dupont jumpers)
    sig = ["yellow", "green", "blue", "black"]
    bundle(
        "ESP32 to MDD10A #1",
        "bottom",
        [(180, 37, zb + 18), (180, 37, zb + 26), (170, 37, zb + 30), (161.5, 35, zb + 30), (161.5, 35, zb + 27)],
        sig,
        r=0.6,
        step=(0, 1.25, 0),
        ends=("dupont", "dupont"),
    )
    bundle(
        "ESP32 to MDD10A #2",
        "bottom",
        [
            (190, 37, zb + 18),
            (190, 37, zb + 36),
            (200, 98, zb + 36),
            (200, 160, zb + 36),
            (170, 205, zb + 34),
            (161.5, 213, zb + 34),
            (161.5, 213, zb + 27),
        ],
        sig,
        r=0.6,
        step=(0, 1.25, 0),
        ends=("dupont", "dupont"),
    )
    # -- up to the middle floor through the left 20 mm hole: ESP32 USB, 6 V for the servos
    wire(
        "ESP32 USB to the Pi",
        "bottom",
        [
            (232.5, 24, zb + 3.6),
            (242, 24, zb + 4),
            (244, 40, zb + 40),
            (201, 50, Z_MIDDLE - 30),
            (201, 50, zm + 8),
            md(185, 68),
            md(140, 96),
            md(134, 145),
            (128, 145, zm + 7),
            (125.5, 145, zm + 7),
        ],
        "cable",
        1.8,
        ends=("usbc", "usb"),
    )
    pair(
        "6 V: XL4016 to the PCA9685",
        "bottom",
        [
            (229.5, 50, 105.6),
            (236, 50, 106),
            (240, 52, zb + 40),
            (203, 46, Z_MIDDLE - 28),
            (203, 46, zm + 8),
            md(212.5, 95),
            (212.5, 110, zm + 17),
            (212.5, 118, zm + 17),
        ],
        r=1.0,
        sep=5,
        axis=(1, 0, 0),
        ends=f,
    )
    # -- 5 V from a Mini560 up the right hole and round to the Pi's USB-C
    wire(
        "5 V: Mini560 to the Pi USB-C",
        "bottom",
        [
            (198, 172, zb + 3.5),
            bt(204, 178, 2),
            (206, 204, zb + 24),
            (206, 206, Z_MIDDLE - 10),
            (206, 206, zm + 6),
            md(190, 190),
            md(22, 190),
            md(22, 90),
            md(42.5, 90),
            (42.5, 96.5, zm + 9),
        ],
        "cable",
        1.8,
        ends=(None, "usbc"),
    )
    # -- middle floor: I2C Pi -> IMU -> PCA9685
    i2c = ["red", "black", "blue", "yellow"]
    bundle(
        "I2C: Pi to IMU",
        "middle",
        [
            (41.5, 158.2, zm + 38),
            (41.5, 158.2, zm + 46),
            (100, 150, zm + 44),
            (148, 137, zm + 34),
            (148, 136.8, zm + 24),
        ],
        i2c,
        r=0.6,
        step=(1.27, 0, 0),
        ends=("dupont", "dupont"),
    )
    bundle(
        "I2C: IMU to PCA9685",
        "middle",
        [
            (155, 136.8, zm + 24),
            (155, 136.8, zm + 32),
            (172, 130, zm + 34),
            (187.2, 124, zm + 30),
            (187.2, 124, zm + 24),
        ],
        i2c,
        r=0.6,
        step=(0, 1.27, 0),
        ends=("dupont", "dupont"),
    )
    # -- servo, LiDAR and camera cables: up the top hole, zip-tied along the riser's side faces
    rl, rr = RY - 4, RY + RDY + 4
    servo = ["brown", "red", "orange"]
    bundle(
        "servo lead: pan",
        "middle",
        [
            (199.3, 137, zm + 31),
            (199.3, 137, zm + 44),
            (199, 133, Z_TOP - 24),
            (199, 131, ZT + 10),
            (226, 114, ZT + 16),
            (247, rl, ZT + 32),
            (247, rl, SHELF_Z + 8),
            (238, 116, SHELF_Z + 14),
            (231, 126, SHELF_Z + 16),
        ],
        servo,
        r=0.6,
        step=(0.9, 0.9, 0),
        ends=("dupont", None),
    )
    bundle(
        "servo lead: tilt",
        "middle",
        [
            (201.8, 137, zm + 31),
            (201.8, 137, zm + 44),
            (203, 133, Z_TOP - 24),
            (203, 131, ZT + 10),
            (230, 114, ZT + 16),
            (251, rl, ZT + 32),
            (251, rl, SHELF_Z + 46),
            (238, 152, SHELF_Z + 52),
            (231, 162, SHELF_Z + 52),
        ],
        servo,
        r=0.6,
        step=(0.9, 0.9, 0),
        ends=("dupont", None),
    )
    cx = RX + RDX / 2
    wire(
        "LiDAR cable to the CP2102",
        "middle",
        [
            (cx + 19.5, W / 2 + 12, Z_LIDAR_BASE + 4),
            (cx + 30, W / 2 + 14, Z_LIDAR_BASE + 4),
            (cx + 44, rr, Z_LIDAR_BASE + 2),
            (cx + 44, rr, Z_RISER_TOP - 14),
            (cx, rr, Z_RISER_TOP - 24),
            (cx, rr, ZT + 30),
            (226, 146, ZT + 14),
            (197, 134, ZT + 6),
            (197, 134, Z_TOP - 26),
            (176, 127, zm + 20),
            (166, 126, zm + 7.5),
            (162.5, 126, zm + 7.5),
        ],
        "cable",
        1.3,
        ends=(None, "dupont"),
    )
    wire(
        "Lyra USB-C to the Pi",
        "middle",
        [
            (222.5, W / 2, CAM_Z - 3.5),
            (234, W / 2, CAM_Z - 4),
            (246, rl - 2, CAM_Z - 30),
            (256, rl - 2, SHELF_Z - 8),
            (256, rl - 2, ZT + 32),
            (232, 118, ZT + 16),
            (204, 127, ZT + 6),
            (204, 127, Z_TOP - 26),
            (172, 150, zm + 40),
            (138, 145, zm + 15),
            (128, 145, zm + 15),
            (125.5, 145, zm + 15),
        ],
        "cable",
        1.9,
        ends=("usbc", "usb"),
    )
    for k, zz in enumerate((ZT + 60, ZT + 120, SHELF_Z - 20, Z_RISER_TOP - 30)):  # zip ties round the riser
        p = Part(f"zip tie on the riser {k + 1}", "top")
        p.box(RX - 2, rl - 5, zz, RDX + 16, 2.5, 3, WHITE)
        p.box(RX - 2, rr + 2.5, zz, RDX + 16, 2.5, 3, WHITE)
        p.box(RX - 2, rl - 5, zz, 2.5, RDY + 16, 3, WHITE)
        p.box(RX + RDX + 11.5, rl - 5, zz, 2.5, RDY + 16, 3, WHITE)
        p.box(RX + RDX + 11.5, rl - 6, zz - 1, 5, 5, 5, WHITE)
        p.done(0.3)
    # -- the screen: micro-HDMI and USB from the Pi, up the 25 mm hole, into the ports on the screen's back
    y0 = (W - SCREEN_W) / 2
    hdmi_in, hdmi_low = screen_point(22.5, 15.5, y0 + 59.5), screen_point(2, 15.5, y0 + 59.5)
    usb_in, usb_low = screen_point(22.5, 15.5, y0 + 77), screen_point(2, 15.5, y0 + 77)
    wire(
        "micro-HDMI: Pi to screen",
        "middle",
        [
            (57.5, 96.5, zm + 9),
            md(57.5, 86),
            md(110, 52),
            (147, 41, zm + 30),
            (147, 41, ZT + 6),
            (hdmi_low[0] + 6, hdmi_low[1], hdmi_low[2] - 4),
            hdmi_low,
            hdmi_in,
        ],
        "cable",
        2.4,
        ends=("hdmi", "hdmi"),
    )
    wire(
        "USB: Pi to screen (touch + power)",
        "middle",
        [
            (125.5, 127, zm + 15),
            (134, 127, zm + 15),
            (140, 100, zm + 40),
            (153, 45, zm + 40),
            (153, 45, ZT + 6),
            (usb_low[0] + 6, usb_low[1], usb_low[2] - 4),
            usb_low,
            usb_in,
        ],
        "grey",
        1.8,
        ends=("usb", "usbc"),
    )
    # -- battery meter, fed after the e-stop
    pair(
        "battery meter feed",
        "top",
        [
            (276, 190, Z_TOP - 50),
            (270, 150, Z_TOP - 14),
            (160, 50, Z_TOP - 10),
            (144, 34, Z_TOP - 8),
            (144, 34, ZT + 4),
            (156, 24.5, ZT + 3),
            (160.5, 24.5, ZT + 3),
        ],
        r=0.6,
        sep=1.5,
        axis=(0, 1, 0),
    )
    # -- zip ties along the lanes
    for k, (pt, d) in enumerate(
        (
            ((33, 90, zb + 3), (0, 1, 0)),
            ((150, 98, zb + 3), (1, 0, 0)),
            ((62, 160, zb + 3), (0, 1, 0)),
            ((120, 163, zb + 6), (1, 0, 0)),
            ((240, 150, zb + 3), (0, 1, 0)),
            ((22, 140, zm + 3), (0, 1, 0)),
            ((100, 190, zm + 3), (1, 0, 0)),
        )
    ):
        tie(f"zip tie {k + 1}", "bottom" if pt[2] < zm else "middle", pt, d, r=3.6)


# ---- lights, camera, render ------------------------------------------------------------------------------------------
def studio():
    world = bpy.data.worlds.new("studio")
    SCENE.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (*srgb("#ececea"), 1)
    bg.inputs["Strength"].default_value = 0.7
    Part("floor", "studio").box(-40000, -40000, -2, 80000, 80000, 2, FLOOR).done(smooth=False)
    for name, rot, power, angle in (
        ("key", (math.radians(50), 0, math.radians(-140)), 3.0, 10),
        ("top", (math.radians(8), 0, 0), 1.2, 40),
        ("fill", (math.radians(65), 0, math.radians(-30)), 1.0, 25),
        ("rim", (math.radians(35), 0, math.radians(60)), 1.6, 6),
    ):
        lt = bpy.data.lights.new(name, "SUN")
        lt.energy = power
        lt.angle = math.radians(angle)
        ob = bpy.data.objects.new(name, lt)
        ob.rotation_euler = rot
        coll("studio").objects.link(ob)
    r = SCENE.render
    r.engine = "CYCLES"
    r.resolution_x, r.resolution_y = 1754, 1240
    r.film_transparent = False
    SCENE.view_settings.view_transform = "AgX"
    SCENE.view_settings.look = "AgX - Medium High Contrast"
    c = SCENE.cycles
    c.samples = 160
    c.use_denoising = True
    c.caustics_reflective = c.caustics_refractive = False
    c.max_bounces = 10
    c.transmission_bounces = 10
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for kind in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = kind
        except TypeError:
            continue
        prefs.get_devices()
        if any(d.type == kind for d in prefs.devices):
            for d in prefs.devices:
                d.use = d.type == kind
            c.device = "GPU"
            print("cycles on", kind)
            break


def visible_coords(objs):
    pts = []
    for o in objs:
        for corner in o.bound_box:
            pts.append(o.matrix_world @ Vector(corner))
    return pts


def aim(direction, objs, margin=1.08, lens=50):
    """Point the camera along -direction and back it off until objs fill the frame; returns it and the centre."""
    cam_data = bpy.data.cameras.get("cam") or bpy.data.cameras.new("cam")
    cam_data.lens = lens
    cam_data.clip_start, cam_data.clip_end = 5, 200000
    cam = bpy.data.objects.get("cam") or bpy.data.objects.new("cam", cam_data)
    if cam.name not in SCENE.collection.objects:
        SCENE.collection.objects.link(cam)
    SCENE.camera = cam
    pts = visible_coords(objs)
    centre = sum(pts, Vector()) / len(pts)
    d = Vector(direction).normalized()
    cam.rotation_euler = (-d).to_track_quat("-Z", "Y").to_euler()
    cam.location = centre + d * 3000
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    loc, _ = cam.camera_fit_coords(dg, [c for p in pts for c in p])
    cam.location = centre + (Vector(loc) - centre) * margin
    bpy.context.view_layer.update()
    return cam, centre


def render(path):
    SCENE.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)


def shoot(name, direction, objs, labels, lens=50, margin=1.08):
    cam, _ = aim(direction, objs, margin, lens)
    render(RENDERS / f"{name}.png")
    out = []
    for text, p in labels:
        uv = world_to_camera_view(SCENE, cam, Vector(p))
        if 0 <= uv.x <= 1 and 0 <= uv.y <= 1:
            out.append([text, round(uv.x, 4), round(uv.y, 4)])
    return out


def show(floors, wires=True):
    for o in SCENE.objects:
        f = o.get("floor")
        if f is None or f in ("studio",):
            continue
        hidden = f == "cutters" or f not in floors or (bool(o.get("wire")) and not wires)
        o.hide_render = hidden
    return [o for o in SCENE.objects if o.get("floor") in floors and not o.hide_render and not o.get("wire")]


def explode(factor):
    """Lift each floor by factor x its share of EXPLODE (0 = assembled)."""
    for o in SCENE.objects:
        f = o.get("floor")
        if f in FLOOR_OFFSET and o.parent == ROOT:
            o.location.z = EXPLODE * FLOOR_OFFSET[f] * factor
    bpy.context.view_layer.update()


def animate():
    """Frames for a 360-degree turntable and a build (floors dropping into place), for build.sh to join."""
    SCENE.cycles.samples = 48
    SCENE.render.resolution_x, SCENE.render.resolution_y = 1000, 706
    frames = RENDERS / "frames"
    frames.mkdir(exist_ok=True)
    for old in frames.glob("*.png"):
        old.unlink()
    every = list(FLOOR_OFFSET)
    explode(0)
    cam, centre = aim((-1.0, -0.95, 0.55), show(every), 1.12)
    off = cam.location - centre
    n = 72
    for i in range(n):
        cam.location = centre + Matrix.Rotation(2 * math.pi * i / n, 4, "Z") @ off
        cam.rotation_euler = (centre - cam.location).to_track_quat("-Z", "Y").to_euler()
        render(frames / f"turn_{i:03d}.png")
    explode(1)
    cam, centre = aim((-1.0, -0.9, 0.5), show(every, wires=False), 1.04)
    m = 40
    for i in range(m + 16):
        t = min(1.0, i / m)
        explode((1 - t) ** 2)
        show(every, wires=i >= m)
        render(frames / f"build_{i:03d}.png")
    explode(0)


ANGLES = {  # candidate main-shot directions (from the robot towards the eye); x = back, y = left-to-right, z = up
    "front-left low": (-1.0, -0.95, 0.35),
    "front-left": (-1.0, -0.95, 0.62),
    "front-left high": (-0.8, -0.75, 1.1),
    "left side": (-0.35, -1.0, 0.45),
    "front": (-1.0, -0.3, 0.5),
    "front-right": (-1.0, 0.95, 0.62),
    "rear-left": (1.0, -0.95, 0.62),
    "rear-right": (1.0, 0.95, 0.62),
    "top-down three quarter": (-0.55, -0.55, 1.6),
}


def angles():
    """Quick previews of the robot from each candidate angle (and view.json's), to choose the main shot."""
    SCENE.cycles.samples = 40
    SCENE.render.resolution_x, SCENE.render.resolution_y = 900, 640
    out = RENDERS / "angles"
    out.mkdir(exist_ok=True)
    cands = dict(ANGLES)
    view = HERE / "view.json"
    if view.exists():
        cands["yours (Blender)"] = tuple(json.loads(view.read_text())["direction"])
    every = list(FLOOR_OFFSET)
    explode(0)
    for name, d in cands.items():
        aim(d, show(every))
        render(out / f"{name}.png")


MM_PER_PX = 0.25  # the drawing views' scale: 4 px per mm, the same for every whole-robot view

DRAW_VIEWS = {  # name: (towards the eye, image right, floors shown, wires shown)
    "view_side": ((0, -1, 0), (1, 0, 0), None, True),
    "view_front": ((-1, 0, 0), (0, -1, 0), None, True),
    "view_back": ((1, 0, 0), (0, 1, 0), None, True),
    "view_top": ((0, 0, 1), (1, 0, 0), None, True),
    "view_floor_bottom": ((0, 0, 1), (1, 0, 0), ["bottom"], True),
    "view_floor_middle": ((0, 0, 1), (1, 0, 0), ["middle"], True),
    "view_floor_top": ((0, 0, 1), (1, 0, 0), ["top"], True),
    "view_under": ((0, 0, -1), (1, 0, 0), ["bottom", "wheels"], False),
}


def views():
    """Orthographic drawing views (flat colours, outlines, white) and, in views.json, how a model point (mm) lands
    on each image, so design.py draws dimensions exactly on them."""
    r = SCENE.render
    r.engine = "BLENDER_WORKBENCH"
    r.film_transparent = True
    SCENE.display.render_aa = "16"
    sh = SCENE.display.shading
    sh.light = "STUDIO"
    sh.color_type = "TEXTURE"
    sh.show_object_outline = True
    sh.object_outline_color = (0.08, 0.08, 0.1)
    sh.show_cavity = True
    sh.cavity_type = "BOTH"
    sh.curvature_ridge_factor = sh.curvature_valley_factor = 1.0
    sh.show_specular_highlight = True
    SCENE.view_settings.view_transform = "Standard"
    SCENE.view_settings.look = "None"
    for o in coll("studio").objects:
        o.hide_render = True
    cam_data = bpy.data.cameras.new("draw")
    cam_data.type = "ORTHO"
    cam_data.clip_start, cam_data.clip_end = 1, 20000
    cam = bpy.data.objects.new("draw", cam_data)
    SCENE.collection.objects.link(cam)
    SCENE.camera = cam
    every = list(FLOOR_OFFSET)
    explode(0)
    out = {}
    for name, (back, right, floors, wires) in DRAW_VIEWS.items():
        objs = show(floors or every, wires)
        if floors == ["bottom", "wheels"]:  # the underside: the motors and their brackets belong to "wheels"
            objs = show(["bottom", "wheels"], False)
        b, u = Vector(back).normalized(), Vector(right).normalized()
        v = b.cross(u)  # image up
        pts = visible_coords(objs)
        us, vs, bs = [p.dot(u) for p in pts], [p.dot(v) for p in pts], [p.dot(b) for p in pts]
        pad = 12
        u0, u1, v0, v1 = min(us) - pad, max(us) + pad, min(vs) - pad, max(vs) + pad
        w, h = round((u1 - u0) / MM_PER_PX), round((v1 - v0) / MM_PER_PX)
        r.resolution_x, r.resolution_y = w, h
        cam_data.sensor_fit = "HORIZONTAL" if w >= h else "VERTICAL"
        cam_data.ortho_scale = max(w, h) * MM_PER_PX
        centre = u * (u0 + u1) / 2 + v * (v0 + v1) / 2 + b * (max(bs) + 2000)
        cam.matrix_world = Matrix.Translation(centre) @ Matrix((u, v, b)).transposed().to_4x4()
        bpy.context.view_layer.update()
        render(RENDERS / f"{name}.png")
        out[name] = {"u": list(u), "v": list(v), "u0": u0, "v0": v0, "mm_per_px": MM_PER_PX, "size": [w, h]}
    (RENDERS / "views.json").write_text(json.dumps(out, indent=1) + "\n")
    assembly_steps()
    show(every)


ON_RISER = ("riser", "shelf", "pan/tilt", "Lyra", "LiDAR", "LD06")
STEPS = [  # what is built after each assembly step
    lambda o, f: f == "wheels" or o.name.startswith("bottom plate"),
    lambda o, f: f in ("wheels", "bottom", "posts1"),
    lambda o, f: f in ("wheels", "bottom", "posts1", "middle", "posts2"),
    lambda o, f: f in FLOOR_OFFSET and not (f == "top" and any(k in o.name for k in ON_RISER)),
    lambda o, f: f in FLOOR_OFFSET,
    lambda o, f: f in FLOOR_OFFSET,
]


def assembly_steps():
    """One picture per assembly step, the same camera for all, cables only in the last one."""
    SCENE.render.resolution_x, SCENE.render.resolution_y = 1100, 1000
    view = HERE / "view.json"
    d = tuple(json.loads(view.read_text())["direction"]) if view.exists() else (-1.0, 0.95, 0.62)
    aim((d[0], d[1], max(d[2], 0.55)), show(list(FLOOR_OFFSET)), 1.04)
    for i, built in enumerate(STEPS, 1):
        for o in SCENE.objects:
            f = o.get("floor")
            if f is None or f == "studio":
                continue
            wire = bool(o.get("wire"))
            o.hide_render = f == "cutters" or not built(o, f) or (wire and i < len(STEPS))
        render(RENDERS / f"step_{i}.png")


README_OPTIONS = {
    "a-main-angle": (None, 0.0),
    "b-low-front": ((-1.0, 0.45, 0.22), 0.0),
    "c-exploded": (None, 0.8),
    "d-high-three-quarter": ((-0.75, 0.75, 0.95), 0.0),
}


def readme_picture(options=False):
    """The README's header picture: the robot on a transparent background with a soft floor shadow.

    With options, quick previews of each README_OPTIONS entry go to renders/readme/ to choose from."""
    r = SCENE.render
    r.film_transparent = True
    bpy.data.objects["floor"].is_shadow_catcher = True  # only its shadows show
    view = HERE / "view.json"
    main_d = tuple(json.loads(view.read_text())["direction"]) if view.exists() else (-1.0, 0.95, 0.62)
    if not options:
        r.resolution_x, r.resolution_y = 1600, 1300
        SCENE.cycles.samples = 256
        aim(main_d, show(list(FLOOR_OFFSET)), 1.03)
        render(HERE.parents[1] / "logo" / "basir-robot.png")
        return
    r.resolution_x, r.resolution_y = 800, 650
    SCENE.cycles.samples = 64
    out = RENDERS / "readme"
    out.mkdir(exist_ok=True)
    for name, (d, spread) in README_OPTIONS.items():
        explode(spread)
        aim(d or main_d, show(list(FLOOR_OFFSET)), 1.03)
        render(out / f"{name}.png")
    explode(0)


def main():
    RENDERS.mkdir(exist_ok=True)
    build_frame()
    build_drive()
    build_bottom_floor()
    build_middle_floor()
    build_top_floor()
    build_wiring()
    studio()
    if "--animate" in sys.argv:
        animate()
        return
    if "--views" in sys.argv:
        views()
        return
    if "--angles" in sys.argv:
        angles()
        return
    if "--readme" in sys.argv or "--readme-options" in sys.argv:
        readme_picture("--readme-options" in sys.argv)
        return
    sc = screen_point(SCREEN_H * 0.6, 0, W / 2)
    common = [
        ("LD06 LiDAR", (RX + 10, W / 2, Z_LIDAR_BASE + 25)),
        ("Hollyland Lyra camera", (190, W / 2 + 15, CAM_Z)),
        ("pan/tilt: 2 x MG995", (205, 130, SHELF_Z + 25)),
        ('10.1" screen at 65°', sc),
        ("emergency stop", (275, 200, ZT + 18)),
        ("battery % meter", (180, 24, ZT + 8)),
        ("Raspberry Pi 5 in its case", (60, 98, ZM + 20)),
        ("PCA9685 servo driver", (216, 130, ZM + 20)),
        ("battery 3S2P", (130, 101, ZB + 30)),
        ("MDD10A motor driver", (100, 10, ZB + 12)),
        ("wheel 130 x 60", (AXLE_X[0], WHEEL_YC[0] - 30, WHEEL_R + 30)),
        ("2040 riser", (RX, RY, ZT + 90)),
        ("acrylic plate 300 x 260", (10, 60, Z_TOP + 5)),
    ]
    rear = [
        ("LD06 LiDAR", (RX + 20, W / 2, Z_LIDAR_BASE + 25)),
        ("cables zip-tied up the riser", (RX + RDX, RY + RDY + 4, ZT + 120)),
        ("emergency stop", (275, 215, ZT + 18)),
        ("PCA9685 servo driver", (247, 130, ZM + 16)),
        ("XL4016 6 V buck", (230, 70, ZB + 15)),
        ("fuse holder", (229, 196, ZB + 6)),
        ("3 x Mini560 5 V", (225, 175, ZB + 3)),
        ("JGB37 motor", (AXLE_X[1], W - 50, WHEEL_R + 18)),
        ("MDD10A #2", (164, 220, ZB + 12)),
        ("corner bracket", (290, W - 30, ZM + 10)),
    ]
    labels = {}
    every = list(FLOOR_OFFSET)
    explode(0)
    view = HERE / "view.json"  # the angle picked in Blender (grab_view.py / live_view.py), else the default one
    hero = tuple(json.loads(view.read_text())["direction"]) if view.exists() else (-1.0, -0.95, 0.62)
    if hero[1] > 0:  # seen from the right: point at the right-hand twin of the parts on the left
        twin = {
            "MDD10A motor driver": (100, W - 10, ZB + 12),
            "wheel 130 x 60": (AXLE_X[0], WHEEL_YC[1] + 30, WHEEL_R + 30),
            "acrylic plate 300 x 260": (10, W - 60, Z_TOP + 5),
        }
        common = [(t, twin.get(t, p)) for t, p in common if t != "battery % meter"]  # hidden behind the screen
    labels["hero"] = shoot("hero", hero, show(every), common)
    back = (1.0, -0.95, 0.55) if hero[1] > 0 else (1.0, 0.9, 0.55)  # the rear shot from the other side
    if hero[1] > 0:
        rear = [
            (t, (p[0], W - p[1], p[2]))
            if t in ("cables zip-tied up the riser", "JGB37 motor", "corner bracket")
            else (t, p)
            for t, p in rear
        ]
        rear = [("MDD10A #1", (164, 40, ZB + 12)) if t == "MDD10A #2" else (t, p) for t, p in rear]
    labels["rear"] = shoot("rear", back, show(every), rear)
    explode(1)
    off = [
        (t, (p[0], p[1], p[2] + EXPLODE * k))
        for (t, p), k in zip(common, (2, 2, 2, 2, 2, 2, 1, 1, 0, 0, 0, 2, 2), strict=True)
    ]
    labels["exploded"] = shoot("exploded", (-1.0, -0.9, 0.5), show(every, wires=False), off)
    explode(0)
    bottom = [
        ("2 x terminal block (+ / -)", (37, 150, ZB + 14)),
        ("battery 3S2P (strap)", (150, 101, ZB + 35)),
        ("MDD10A #1 (left motors)", (122, 15, ZB + 14)),
        ("MDD10A #2 (right motors)", (122, 245, ZB + 14)),
        ("ESP32", (200, 12, ZB + 4)),
        ("XL4016 6 V buck (servos)", (205, 50, ZB + 24)),
        ("3 x Mini560 5 V", (187, 168, ZB + 4)),
        ("fuse holder 10 A", (214, 196, ZB + 12)),
        ("12 V up to the e-stop and back", (200, 209, ZB + 70)),
        ("motor leads down the 10 mm holes", (AXLE_X[0], 90, ZB)),
        ("USB + 5 V up to the Pi", (199, 51, ZB + 70)),
    ]
    labels["bottom"] = shoot("bottom", (-0.55, -0.75, 1.15), show(["wheels", "bottom"]), bottom, margin=1.04)
    middle = [
        ("Raspberry Pi 5 (aluminium case, 2 zip ties)", (55, 98, ZM + 26)),
        ("IMU", (150, 121, ZM + 14)),
        ("PCA9685 servo driver", (216, 117, ZM + 18)),
        ("CP2102 (LiDAR USB)", (150, 120, ZM + 9)),
        ("I2C: Pi -> IMU -> PCA9685", (100, 150, ZM + 40)),
        ("micro-HDMI + USB up to the screen", (110, 60, ZM + 40)),
        ("USB + 5 V from below", (200, 50, ZM + 15)),
        ("servo, LiDAR, camera cables up", (200, 134, ZM + 60)),
        ("corner bracket", (10, 31, ZM + 2)),
    ]
    labels["middle"] = shoot(
        "middle", (-0.6, -0.8, 1.0), show(["middle", "posts1", "posts2", "bottom"]), middle, margin=1.0
    )
    top = [
        ('10.1" screen on its 2 stands, 65°', sc),
        ("micro-HDMI + USB into the screen", screen_point(22.5, 15.5, (W - SCREEN_W) / 2 + 66)),
        ("emergency stop", (275, 200, ZT + 18)),
        ("battery % meter", (180, 24, ZT + 8)),
        ("camera shelf", (RX - 30, W / 2 - 40, SHELF_Z + 2)),
        ("MG995 pan + tilt", (205, 120, SHELF_Z + 20)),
        ("Hollyland Lyra", (190, W / 2 + 15, CAM_Z)),
        ("LD06 LiDAR", (RX + 10, W / 2, Z_LIDAR_BASE + 25)),
        ("zip ties round the riser", (RX, RY - 4, ZT + 120)),
    ]
    tops = [o for o in show(every) if o.get("floor") == "top"]
    labels["top"] = shoot("top", (-1.0, -0.7, 0.55), tops, top, margin=1.06)
    show(every)
    (RENDERS / "labels.json").write_text(json.dumps(labels, indent=1))
    # exports: glb in metres (glTF), blend in mm
    for o in SCENE.objects:
        if o.get("floor") == "cutters":
            o.hide_set(False)
    bpy.ops.wm.save_as_mainfile(filepath=str(HERE / "robot.blend"))
    ROOT.scale = (0.001, 0.001, 0.001)
    for o in SCENE.objects:
        o.select_set(o.get("floor") not in (None, "studio", "cutters"))
    bpy.ops.export_scene.gltf(filepath=str(HERE / "robot.glb"), use_selection=True, export_apply=True)
    print("renders in", RENDERS)


main()
