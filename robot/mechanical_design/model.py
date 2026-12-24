"""The robot in 3D: frame, every part at its real size, and the wiring, rendered with Blender (Cycles).

Run (headless, from the repo root):
    blender -b -P robot/mechanical_design/model.py     (Blender 4.5 LTS, installed in ~/.local/opt)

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
    m.diffuse_color = (*color, 1)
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
FLOOR = mat("floor", srgb("#e7e7e4"), rough=0.85)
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

    def done(self, bevel=0.0, cutter=None):
        mesh = bpy.data.meshes.new(self.name)
        bmesh.ops.recalc_face_normals(self.bm, faces=self.bm.faces)
        self.bm.to_mesh(mesh)
        self.bm.free()
        for m in self.mats:
            mesh.materials.append(m)
        for p in mesh.polygons:
            p.use_smooth = True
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


def wire(name, floor, points, colour, r=1.3):
    """A cable along smooth curve through points, turned into a mesh (so it exports with the model)."""
    cu = bpy.data.curves.new(name, "CURVE")
    cu.dimensions = "3D"
    cu.bevel_depth = r
    cu.bevel_resolution = 3
    cu.resolution_u = 16
    cu.use_fill_caps = True
    sp = cu.splines.new("BEZIER")
    sp.bezier_points.add(len(points) - 1)
    for bp, p in zip(sp.bezier_points, points, strict=True):
        bp.co = p
        bp.handle_left_type = bp.handle_right_type = "AUTO"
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


def pair(name, floor, points, r=1.3, sep=3.0, axis=(0, 1, 0), colours=("red", "black")):
    """A red/black pair: the same path, the second one shifted by sep along axis."""
    a = Vector(axis) * sep
    wire(name + " +", floor, points, colours[0], r)
    wire(name + " -", floor, [tuple(Vector(p) + a) for p in points], colours[1], r)


def bundle(name, floor, points, colours, r=0.7, step=(1.0, 1.0, 0.0)):
    """Thin parallel conductors (jumpers, servo leads)."""
    for i, c in enumerate(colours):
        off = Vector(step) * (i * 1.5 * r)
        wire(f"{name} {c}", floor, [tuple(Vector(p) + off) for p in points], c, r)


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
        Part(f"{name} plate (cast acrylic {L}x{W}x{t})", name).box(0, 0, z, L, W, t, ACRYLIC).done(0.6, cut)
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
            w.cyl((xa, yc, WHEEL_R), "y", WHEEL_R - 6, WHEEL_W, RUBBER, seg=64)
            for i in range(28):  # tread lugs
                a = 2 * math.pi * i / 28
                rot = Matrix.Rotation(-a, 4, "Y") @ Matrix.Rotation(math.radians(18 * (1 if i % 2 else -1)), 4, "X")
                cx = xa + (WHEEL_R - 4) * math.cos(a)
                cz = WHEEL_R + (WHEEL_R - 4) * math.sin(a)
                w.box(cx - 5, yc - WHEEL_W / 2 + 2 + (i % 2) * 8, cz - 4, 10, WHEEL_W - 12, 8, RUBBER, rot=rot)
            out = 1 if yc > W / 2 else -1
            w.cyl((xa, yc + out * (WHEEL_W / 2 - 3), WHEEL_R), "y", 38, 8, RIM_RED, seg=48)
            w.cyl((xa, yc + out * (WHEEL_W / 2 + 1), WHEEL_R), "y", 9, 4, STEEL, seg=6)
            for i in range(6):
                a = 2 * math.pi * i / 6
                w.box(
                    xa - 3,
                    yc + out * (WHEEL_W / 2 - 1) - 2,
                    WHEEL_R - 1.5,
                    30,
                    4,
                    3,
                    RIM_RED,
                    rot=Matrix.Rotation(-a, 4, "Y"),
                )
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
    sbox(p, -0.3, 8, y0 + 7, 0.4, SCREEN_H - 16, SCREEN_W - 14, SCREEN_ON)
    sbox(p, 9, 18, y0 + 40, 9, 60, 120, PCB_GREEN)  # driver board on the back
    sbox(p, 12, 22, y0 + 52, 7, 9, 15, STEEL)  # HDMI
    sbox(p, 12, 22, y0 + 72, 7, 8, 10, STEEL)  # USB
    p.done(0.8)
    st = Part("screen stands (acrylic, 65 deg)", "top")
    for ys in (y0 + 30, y0 + SCREEN_W - 36):
        st.prism_y(stand_profile(), ys, 6, ACRYLIC)
    st.done(0.4)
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
    p.done(0.5)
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
    p.done(0.5)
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
    zb = ZB
    tb = lambda i, yrow: (23 + 14 * i, yrow + 7.5, zb + 15.5)  # noqa: E731 - terminal block screw i
    tbp, tbn = 135, 160
    # battery + -> fuse -> up to the e-stop -> back down to the + block
    wire("battery + to fuse", "bottom", [(184, 150, zb + 30), (195, 170, zb + 34), (199, 196, zb + 8)], "red")
    wire(
        "fuse to e-stop",
        "bottom",
        [
            (229, 196, zb + 6),
            (238, 206, zb + 20),
            (203, 209, zb + 70),
            (200, 209, Z_MIDDLE + 2),
            (200, 209, ZM + 30),
            (240, 205, Z_TOP - 60),
            (268, 200, Z_TOP - 47),
        ],
        "red",
    )
    wire(
        "e-stop to + block",
        "bottom",
        [
            (282, 200, Z_TOP - 47),
            (250, 214, Z_TOP - 70),
            (201, 213, ZM + 25),
            (201, 213, Z_MIDDLE),
            (190, 205, zb + 60),
            (60, 150, zb + 30),
            tb(0, tbp),
        ],
        "red",
    )
    wire("battery - to - block", "bottom", [(116, 140, zb + 28), (90, 158, zb + 26), tb(0, tbn)], "black")
    # blocks -> MDD10A #1, #2, XL4016, Mini560s
    pair(
        "12 V to MDD10A #1",
        "bottom",
        [tb(1, tbp), (45, 100, zb + 22), (70, 36, zb + 18), (81, 35, zb + 16)],
        axis=(0, 1, 0),
        sep=5,
    )
    pair(
        "12 V to MDD10A #2",
        "bottom",
        [tb(2, tbp), (60, 185, zb + 22), (72, 212, zb + 18), (81, 213, zb + 16)],
        axis=(0, 1, 0),
        sep=5,
    )
    pair(
        "12 V to XL4016",
        "bottom",
        [tb(1, tbp), (90, 92, zb + 36), (165, 62, zb + 26), (176, 60, zb + 15)],
        r=1.0,
        axis=(0, 1, 0),
        sep=5,
    )
    pair(
        "12 V to Mini560s",
        "bottom",
        [tb(2, tbp), (110, 182, zb + 48), (170, 178, zb + 12), (177, 172, zb + 4)],
        r=0.8,
        axis=(0, 1, 0),
        sep=3,
    )
    # motor leads, through the 10 mm holes
    for k, (y_edge, yend, label) in enumerate(((72, 78, "left"), (188, W - 78, "right"))):
        for j, (tx, xa) in enumerate(((97, AXLE_X[0]), (137, AXLE_X[1]))):
            hx = xa + (2 if j == 0 else -2)
            pts = [
                (tx, y_edge + (2 if k == 0 else -2), zb + 22),
                (hx + (10 if j == 0 else -10), 95, zb + 10),
                (hx, 90, zb - 2),
                (hx, 90, Z_BOTTOM - 6),
            ]
            pts += (
                [(hx, (90 + yend) / 2, Z_BOTTOM - 8), (xa, yend + (4 if k == 0 else -4), 66)]
                if k
                else [(xa, yend + 3, 70)]
            )
            pair(f"motor leads {label} {j + 1}", "bottom", pts, r=0.9, axis=(1, 0, 0), sep=2.5)
    # ESP32 -> MDD10A control headers (jumpers)
    bundle(
        "ESP32 to MDD10A #1",
        "bottom",
        [(186, 36, zb + 5), (178, 40, zb + 18), (162, 34, zb + 21)],
        ["yellow", "green", "blue", "black"],
        r=0.6,
        step=(0, 1, 0),
    )
    bundle(
        "ESP32 to MDD10A #2",
        "bottom",
        [(194, 36, zb + 5), (200, 70, zb + 40), (196, 150, zb + 46), (170, 205, zb + 30), (162, 212, zb + 21)],
        ["yellow", "green", "blue", "black"],
        r=0.6,
        step=(0, 1, 0),
    )
    # ESP32 USB and 5 V up to the Pi, through the left 20 mm hole of the middle plate
    wire(
        "ESP32 USB to the Pi",
        "bottom",
        [
            (232, 24, zb + 4),
            (244, 34, zb + 25),
            (201, 50, Z_MIDDLE - 15),
            (201, 50, ZM + 15),
            (160, 90, ZM + 20),
            (131, 127, ZM + 11),
        ],
        "cable",
        r=1.8,
    )
    wire(
        "Mini560 5 V to the Pi USB-C",
        "bottom",
        [
            (186, 172, zb + 5),
            (196, 120, zb + 50),
            (197, 52, Z_MIDDLE - 10),
            (197, 52, ZM + 18),
            (120, 80, ZM + 30),
            (42, 92, ZM + 14),
            (42, 98, ZM + 9),
        ],
        "cable",
        r=1.8,
    )
    pair(
        "XL4016 6 V to the PCA9685",
        "bottom",
        [
            (229, 52, zb + 15),
            (236, 50, zb + 40),
            (204, 50, Z_MIDDLE - 10),
            (204, 50, ZM + 18),
            (212, 100, ZM + 26),
            (212, 119, ZM + 22),
        ],
        r=1.0,
        axis=(1, 0, 0),
        sep=4,
    )
    # middle floor: I2C from the Pi header to the IMU and on to the PCA9685
    bundle(
        "I2C Pi to IMU",
        "middle",
        [(60, 158, ZM + 31), (100, 150, ZM + 40), (148, 137, ZM + 17)],
        ["red", "black", "blue", "yellow"],
        r=0.6,
        step=(1, 0, 0),
    )
    bundle(
        "I2C IMU to PCA9685",
        "middle",
        [(156, 137, ZM + 17), (172, 132, ZM + 24), (186, 124, ZM + 16)],
        ["red", "black", "blue", "yellow"],
        r=0.6,
        step=(0, 1, 0),
    )
    # up to the top: servos, LiDAR and camera run up the riser's left / right faces, zip-tied
    rl, rr = RY - 3, RY + RDY + 3  # just outside the riser's side faces
    bundle(
        "servo lead pan",
        "middle",
        [
            (201, 141, ZM + 22),
            (200, 134, Z_TOP - 30),
            (199, 130, Z_TOP + 12),
            (226, 113, ZT + 18),
            (247, rl, ZT + 30),
            (247, rl, SHELF_Z - 10),
            (238, rl, SHELF_Z + 8),
            (230, 128, SHELF_Z + 14),
        ],
        ["brown", "red", "orange"],
        r=0.7,
        step=(1, 0, 0),
    )
    bundle(
        "servo lead tilt",
        "middle",
        [
            (205, 141, ZM + 22),
            (204, 134, Z_TOP - 30),
            (203, 130, Z_TOP + 12),
            (230, 113, ZT + 18),
            (252, rl, ZT + 30),
            (252, rl, SHELF_Z + 30),
            (238, 150, SHELF_Z + 50),
            (231, 165, SHELF_Z + 46),
        ],
        ["brown", "red", "orange"],
        r=0.7,
        step=(1, 0, 0),
    )
    lx = RX + RDX / 2
    wire(
        "LiDAR cable to the CP2102",
        "middle",
        [
            (lx, W / 2 + 19, Z_LIDAR_BASE + 4),
            (lx, rr + 1, Z_RISER_TOP - 15),
            (lx, rr + 1, ZT + 30),
            (220, 145, ZT + 12),
            (197, 133, Z_TOP + 5),
            (195, 133, Z_TOP - 30),
            (170, 128, ZM + 20),
            (162, 126, ZM + 7.5),
        ],
        "cable",
        r=1.4,
    )
    wire(
        "Lyra USB-C to the Pi",
        "middle",
        [
            (222, W / 2, CAM_Z - 3),
            (240, 118, CAM_Z - 25),
            (256, rl - 1, SHELF_Z - 30),
            (256, rl - 1, ZT + 30),
            (234, 118, ZT + 15),
            (203, 126, Z_TOP + 8),
            (201, 126, Z_TOP - 30),
            (150, 128, ZM + 20),
            (130, 145, ZM + 11),
        ],
        "cable",
        r=2.0,
    )
    for zz in (ZT + 60, ZT + 120, SHELF_Z - 20, Z_RISER_TOP - 30):  # zip ties round the riser + cables
        p = Part(f"zip tie z{zz:.0f}", "top")
        p.box(RX - 2, rl - 4, zz, RDX + 14, 2.5, 3, WHITE)
        p.box(RX - 2, rr + 1.5, zz, RDX + 14, 2.5, 3, WHITE)
        p.box(RX - 2, rl - 4, zz, 2.5, RDY + 14, 3, WHITE)
        p.box(RX + RDX + 9.5, rl - 4, zz, 2.5, RDY + 14, 3, WHITE)
        p.done(0.3)
    # screen: micro-HDMI + USB from the Pi, up through the 25 mm hole
    hdmi = screen_point(26, 19, (W - SCREEN_W) / 2 + 59)
    usb = screen_point(26, 19, (W - SCREEN_W) / 2 + 77)
    wire(
        "micro-HDMI Pi to screen",
        "middle",
        [
            (57, 97, ZM + 9),
            (70, 70, ZM + 25),
            (148, 40, Z_TOP - 25),
            (149, 40, ZT + 12),
            (hdmi[0] + 25, hdmi[1], hdmi[2] + 2),
            hdmi,
        ],
        "cable",
        r=2.6,
    )
    wire(
        "USB Pi to screen (touch + power)",
        "middle",
        [
            (127, 141, ZM + 11),
            (140, 90, ZM + 40),
            (153, 44, Z_TOP - 25),
            (153, 44, ZT + 12),
            (usb[0] + 25, usb[1], usb[2] + 2),
            usb,
        ],
        "grey",
        r=1.8,
    )
    # e-stop to the battery meter (sense wires)
    pair(
        "battery % sense",
        "top",
        [(268, 192, Z_TOP - 40), (230, 120, Z_TOP - 25), (200, 128, Z_TOP + 2), (185, 40, ZT + 1), (182, 30, ZT + 4)],
        r=0.6,
        axis=(1, 0, 0),
        sep=1.6,
    )
    del tbn


# ---- lights, camera, render ------------------------------------------------------------------------------------------
def studio():
    world = bpy.data.worlds.new("studio")
    SCENE.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (0.82, 0.84, 0.88, 1)
    bg.inputs["Strength"].default_value = 0.55
    Part("floor", "studio").box(-3000, -3000, -2, 6000, 6000, 2, FLOOR).done()
    for name, rot, power, angle in (
        ("key", (math.radians(50), 0, math.radians(-140)), 3.2, 8),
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


def shoot(name, direction, objs, labels, lens=50, margin=1.08):
    cam_data = bpy.data.cameras.get("cam") or bpy.data.cameras.new("cam")
    cam_data.lens = lens
    cam_data.clip_start, cam_data.clip_end = 5, 20000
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
    SCENE.render.filepath = str(RENDERS / f"{name}.png")
    bpy.ops.render.render(write_still=True)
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


def explode(on):
    for o in SCENE.objects:
        f = o.get("floor")
        if f in FLOOR_OFFSET and o.parent == ROOT:
            o.location.z = EXPLODE * FLOOR_OFFSET[f] if on else 0
    bpy.context.view_layer.update()


def main():
    RENDERS.mkdir(exist_ok=True)
    build_frame()
    build_drive()
    build_bottom_floor()
    build_middle_floor()
    build_top_floor()
    build_wiring()
    studio()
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
    explode(False)
    labels["hero"] = shoot("hero", (-1.0, -0.95, 0.62), show(every), common)
    labels["rear"] = shoot("rear", (1.0, 0.9, 0.55), show(every), rear)
    explode(True)
    off = [
        (t, (p[0], p[1], p[2] + EXPLODE * k))
        for (t, p), k in zip(common, (2, 2, 2, 2, 2, 2, 1, 1, 0, 0, 0, 2, 2), strict=True)
    ]
    labels["exploded"] = shoot("exploded", (-1.0, -0.9, 0.5), show(every, wires=False), off)
    explode(False)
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
        ("micro-HDMI + USB in", (hdmi_pt := screen_point(26, 19, (W - SCREEN_W) / 2 + 59))),
        ("emergency stop", (275, 200, ZT + 18)),
        ("battery % meter", (180, 24, ZT + 8)),
        ("camera shelf", (RX - 30, W / 2 - 40, SHELF_Z + 2)),
        ("MG995 pan + tilt", (205, 120, SHELF_Z + 20)),
        ("Hollyland Lyra", (190, W / 2 + 15, CAM_Z)),
        ("LD06 LiDAR", (RX + 10, W / 2, Z_LIDAR_BASE + 25)),
        ("zip ties round the riser", (RX, RY - 4, ZT + 120)),
    ]
    del hdmi_pt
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
