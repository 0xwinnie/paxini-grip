#!/usr/bin/env python3
"""Blender 5.3 parametric CAD builder for the PAXINI-DexUMI Wearable Exoskeleton Glove.

Run with:
    /Applications/Blender.app/Contents/MacOS/Blender --background --python scripts/build_dexumi_stl.py

Generates smooth, beveled, organically contoured, watertight binary STLs (1 BU = 1 mm)
under ``cad/paxini_dexumi/`` tailored to the user's real hardware:
  - Paxini square USB-C adapter box (40.5 x 40.5 x 10.5 mm) moved OFF the palm -> dorsal hub
  - 4x Paxini GEN4 DP-S2015-Elite fingertips (15 x 20 mm base housing) on Thumb/Index/Middle/Ring
  - 4x rigid dorsal distal ArUco tag frames (16.4 x 16.4 mm recess) locked to the fingertip caps
  - 4x articulated anti-drift dorsal linkages (M3 / 3 mm pin pivots + internal cable channel)
  - Wrist-mounted 35-deg Ego-UMI 1080p webcam dock (1/4"-20 slot + clip lip for UGREEN 1080p)

Also renders a studio EEVEE product preview of the ACTUAL exported STLs to
``cad/paxini_dexumi/dexumi_stl_preview.png`` so every bevel, bore, and curve is visually verified.
"""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import bmesh
import bpy
from mathutils import Euler, Matrix, Vector


OUT_DIR = Path(__file__).resolve().parent.parent / "cad" / "paxini_dexumi"


# ---------------------------------------------------------------------------
# Blender Scene & Mesh Primitives (1 BU = 1.0 mm)
# ---------------------------------------------------------------------------

def clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 0.001  # display mm; internal 1 BU = 1 mm


def new_obj(name: str, bm: bmesh.types.BMesh) -> bpy.types.Object:
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    return obj


def make_rounded_rect_prism(
    name: str,
    sx: float,
    sy: float,
    sz: float,
    radius: float,
    *,
    segs: int = 10,
    center: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    bevel_z: float = 0.0,
) -> bpy.types.Object:
    """Create a smooth rounded-corner rectangular prism centered at ``center``."""
    r = max(0.0, min(radius, 0.48 * min(sx, sy)))
    hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5
    pts_2d: List[Tuple[float, float]] = []
    if r <= 1e-4:
        pts_2d = [(-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)]
    else:
        corners = [
            (hx - r, hy - r, 0.0, 0.5 * math.pi),
            (-hx + r, hy - r, 0.5 * math.pi, math.pi),
            (-hx + r, -hy + r, math.pi, 1.5 * math.pi),
            (hx - r, -hy + r, 1.5 * math.pi, 2.0 * math.pi),
        ]
        for ccx, ccy, a0, a1 in corners:
            for i in range(segs + 1):
                a = a0 + (a1 - a0) * (i / segs)
                pts_2d.append((ccx + r * math.cos(a), ccy + r * math.sin(a)))

    bm = bmesh.new()
    bot = [bm.verts.new((px, py, -hz)) for px, py in pts_2d]
    top = [bm.verts.new((px, py, hz)) for px, py in pts_2d]
    n = len(pts_2d)
    bm.faces.new(list(reversed(bot)))
    bm.faces.new(top)
    for i in range(n):
        j = (i + 1) % n
        bm.faces.new((bot[i], bot[j], top[j], top[i]))

    if bevel_z > 0.0:
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        edges_z = [
            e for e in bm.edges
            if abs(e.verts[0].co.z - e.verts[1].co.z) < 1e-3
            and (abs(abs(e.verts[0].co.z) - hz) < 1e-3)
        ]
        bmesh.ops.bevel(
            bm,
            geom=edges_z,
            offset=min(bevel_z, 0.42 * sz),
            segments=3,
            affect="EDGES",
            clamp_overlap=True,
        )

    obj = new_obj(name, bm)
    obj.location = Vector(center)
    return obj


def make_cylinder(
    name: str,
    radius: float,
    height: float,
    *,
    segs: int = 36,
    center: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    rot_deg: Tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> bpy.types.Object:
    bm = bmesh.new()
    bmesh.ops.create_cone(
        bm,
        cap_ends=True,
        cap_tris=False,
        segments=segs,
        radius1=radius,
        radius2=radius,
        depth=height,
    )
    obj = new_obj(name, bm)
    obj.location = Vector(center)
    obj.rotation_euler = Euler(tuple(math.radians(a) for a in rot_deg), "XYZ")
    return obj


def make_box(
    name: str,
    sx: float,
    sy: float,
    sz: float,
    *,
    center: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    rot_deg: Tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> bpy.types.Object:
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=(sx, sy, sz), verts=bm.verts)
    obj = new_obj(name, bm)
    obj.location = Vector(center)
    obj.rotation_euler = Euler(tuple(math.radians(a) for a in rot_deg), "XYZ")
    return obj


def apply_transform(obj: bpy.types.Object) -> None:
    bpy.context.view_layer.update()
    mat = obj.matrix_world.copy()
    obj.data.transform(mat)
    obj.matrix_world = Matrix.Identity(4)


def bool_op(
    target: bpy.types.Object,
    cutter: bpy.types.Object,
    op: str = "DIFFERENCE",
    *,
    solver: str = "EXACT",
    delete_cutter: bool = True,
) -> bpy.types.Object:
    """Apply a clean boolean operation and remove the temporary cutter."""
    bpy.context.view_layer.update()
    mod = target.modifiers.new(name=f"Bool_{op}", type="BOOLEAN")
    mod.operation = op
    mod.object = cutter
    if hasattr(mod, "solver"):
        mod.solver = solver
    bpy.ops.object.select_all(action="DESELECT")
    target.select_set(True)
    bpy.context.view_layer.objects.active = target
    bpy.ops.object.modifier_apply(modifier=mod.name)
    if delete_cutter:
        mesh_data = cutter.data
        bpy.data.objects.remove(cutter, do_unlink=True)
        if mesh_data.users == 0:
            bpy.data.meshes.remove(mesh_data)
    return target


def clean_and_verify_mesh(obj: bpy.types.Object) -> dict:
    """Triangulate, merge duplicate vertices, fix normals, and verify manifold watertightness."""
    apply_transform(obj)
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-4)
    bmesh.ops.triangulate(bm, faces=bm.faces)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.normal_update()

    non_manifold = sum(1 for e in bm.edges if not e.is_manifold)
    boundary = sum(1 for e in bm.edges if e.is_boundary)
    vol_mm3 = bm.calc_volume(signed=True)
    if vol_mm3 < 0:
        bmesh.ops.reverse_faces(bm, faces=bm.faces)
        vol_mm3 = -vol_mm3

    xs = [v.co.x for v in bm.verts]
    ys = [v.co.y for v in bm.verts]
    zs = [v.co.z for v in bm.verts]
    stats = {
        "name": obj.name,
        "verts": len(bm.verts),
        "tris": len(bm.faces),
        "watertight": bool(non_manifold == 0 and boundary == 0 and vol_mm3 > 0),
        "non_manifold": non_manifold,
        "boundary": boundary,
        "vol_cm3": round(vol_mm3 / 1000.0, 3),
        "pla_g": round((vol_mm3 / 1000.0) * 1.24, 2),
        "size_mm": [round(max(xs) - min(xs), 2), round(max(ys) - min(ys), 2), round(max(zs) - min(zs), 2)],
    }

    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()
    return stats


def place_on_build_plate(obj: bpy.types.Object) -> None:
    """Shift object so its lowest Z vertex rests cleanly at Z = 0, centered in X/Y."""
    apply_transform(obj)
    verts = [v.co for v in obj.data.vertices]
    cx = 0.5 * (min(v.x for v in verts) + max(v.x for v in verts))
    cy = 0.5 * (min(v.y for v in verts) + max(v.y for v in verts))
    zmin = min(v.z for v in verts)
    obj.data.transform(Matrix.Translation((-cx, -cy, -zmin)))
    obj.data.update()


def export_stl(obj: bpy.types.Object, filename: str) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / filename
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.wm.stl_export(
        filepath=str(out_path),
        export_selected_objects=True,
        global_scale=1.0,
        ascii_format=False,
    )
    return out_path


# ---------------------------------------------------------------------------
# PART 1: Dorsal Paxini Hub (Moves 40.5x40.5 mm Paxini Box OFF Palm -> Back of Hand)
# ---------------------------------------------------------------------------

def build_dorsal_paxini_hub() -> bpy.types.Object:
    """Ergonomic curved dorsal hand shell with snap-in Paxini box bay + 4 knuckle clevises."""
    # Main sculpted rounded body (64 x 58 x 11.5 mm, generous 10.5 mm corners + 1.8 mm bevels)
    hub = make_rounded_rect_prism(
        "01_dorsal_paxini_hub",
        64.0, 58.0, 11.5, radius=10.5, segs=12, center=(0.0, 1.0, 5.75), bevel_z=1.8,
    )

    # Ergonomic side Velcro palm-strap wings (positioned cleanly rearward at Y = -9.0, clear of thumb clevis!)
    wings = make_rounded_rect_prism(
        "tmp_wings",
        82.0, 24.0, 5.2, radius=5.0, segs=10, center=(0.0, -9.0, 2.6), bevel_z=1.0,
    )
    bool_op(hub, wings, "UNION")

    # Gentle ergonomic concave arch under the hub (R = 95 mm cylinder along Y) to hug back of hand
    arch_cut = make_cylinder(
        "tmp_arch", radius=95.0, height=76.0, segs=64,
        center=(0.0, 1.0, -93.2), rot_deg=(90.0, 0.0, 0.0),
    )
    bool_op(hub, arch_cut, "DIFFERENCE")

    # 4 rock-solid fan-angled double-ear knuckle clevis mounts for Thumb, Index, Middle, Ring
    # Thumb sits cleanly at front-left corner (+16 Y), completely clear of left palm strap (-9 Y)!
    clevis_specs = [
        (-33.5, 14.0, 52.0),   # Thumb-Tip (front-left thumb base, clear of palm strap!)
        (-17.5, 31.5, 9.0),    # Index-Tip
        (0.0,   33.0, 0.0),    # Middle-Tip
        (17.5,  31.5, -9.0),   # Ring-Tip
    ]
    for idx, (cx, cy, yaw) in enumerate(clevis_specs):
        boss = make_rounded_rect_prism(
            f"tmp_boss_{idx}", 14.0, 13.0, 8.8, radius=3.5, segs=8, center=(0.0, 0.0, 0.0), bevel_z=0.8
        )
        boss.location = Vector((cx, cy, 4.9))
        boss.rotation_euler = Euler((0.0, 0.0, math.radians(yaw)), "XYZ")
        bool_op(hub, boss, "UNION")

    # 1. Precision snap-in bay for the 40.5 x 40.5 mm Paxini USB-C adapter box (41.4 x 41.4 mm clear)
    bay = make_rounded_rect_prism(
        "tmp_bay", 41.4, 41.4, 10.0, radius=5.2, segs=10, center=(0.0, -2.5, 8.4),
    )
    bool_op(hub, bay, "DIFFERENCE")

    # 2. Clean discrete sensor-wire routing channels passing BETWEEN the knuckle clevises
    # (preserves 100% solid knuckle wall behind every clevis ear!)
    for wx in (-9.0, 9.0):
        wch = make_rounded_rect_prism(
            f"tmp_fwire_{wx}", 6.5, 16.0, 6.5, radius=1.8, segs=6, center=(wx, 23.0, 8.6),
        )
        bool_op(hub, wch, "DIFFERENCE")
    # Small side wire notch toward Thumb link (cleanly behind the Thumb clevis ear!)
    twch = make_rounded_rect_prism(
        "tmp_twire", 12.0, 5.5, 6.0, radius=1.8, segs=6, center=(-23.0, 1.5, 8.8),
    )
    bool_op(hub, twch, "DIFFERENCE")

    # 3. Rear USB-C plug & white cable exit cutout (-Y wall of bay, 15 mm wide)
    rear_usbc = make_rounded_rect_prism(
        "tmp_usbc", 15.0, 16.0, 10.0, radius=3.0, segs=6, center=(0.0, -25.0, 8.2),
    )
    bool_op(hub, rear_usbc, "DIFFERENCE")

    # 4. Left & right rounded Velcro palm-strap pass-through slots (16 x 3.4 mm at Y = -9.0)
    for sx in (-36.0, 36.0):
        slot = make_rounded_rect_prism(
            f"tmp_slot_{sx}", 3.4, 16.0, 10.0, radius=1.4, segs=6, center=(sx, -9.0, 3.0),
        )
        bool_op(hub, slot, "DIFFERENCE")

    # 5. Cut inner clevis tongue slots (7.8 mm wide) + Ø3.3 mm pivot pin bores
    for idx, (cx, cy, yaw) in enumerate(clevis_specs):
        ang = math.radians(yaw)
        fx, fy = -math.sin(ang), math.cos(ang)
        c_slot = make_box(
            f"tmp_cslot_{idx}", 7.8, 12.5, 10.5,
            center=(cx + fx * 2.4, cy + fy * 2.4, 6.2), rot_deg=(0.0, 0.0, yaw),
        )
        bool_op(hub, c_slot, "DIFFERENCE")

        pin = make_cylinder(
            f"tmp_pin_{idx}", radius=1.65, height=19.0, segs=24,
            center=(cx + fx * 2.0, cy + fy * 2.0, 5.2), rot_deg=(0.0, 90.0, yaw),
        )
        bool_op(hub, pin, "DIFFERENCE")

    place_on_build_plate(hub)
    return hub


# ---------------------------------------------------------------------------
# PART 2: Articulated Anti-Drift Dorsal Finger Link (Print 3x Finger + 1x Thumb)
# ---------------------------------------------------------------------------

def build_dorsal_link(name: str, length_cc: float = 42.0) -> bpy.types.Object:
    """Sleek tapered dog-bone dorsal exoskeleton link with Ø3.3 mm pivot bores & wire channel."""
    # Main rounded strut body (flat on Z=0 for instant 5-minute zero-support print!)
    # Width 7.2 mm (fits cleanly inside 7.8 mm clevis slot with 0.3 mm per-side clearance)
    # Height 5.6 mm (strong in bending, sleek profile along finger back)
    total_l = length_cc + 9.0
    link = make_rounded_rect_prism(
        name, 7.2, total_l, 5.6, radius=3.5, segs=12, center=(0.0, 0.0, 2.8), bevel_z=0.9,
    )

    # Subtle ergonomic side waist scallops along middle section so it looks sculpted & light
    for sx in (-4.4, 4.4):
        waist = make_rounded_rect_prism(
            f"tmp_w_{sx}", 2.2, max(12.0, length_cc - 14.0), 8.0, radius=1.0, segs=8,
            center=(sx, 0.0, 2.8),
        )
        bool_op(link, waist, "DIFFERENCE")

    # Underside cable-routing channel (2.6 mm wide x 2.0 mm deep) to hide the black Paxini wire
    wire_ch = make_rounded_rect_prism(
        "tmp_wch", 2.6, max(14.0, length_cc - 9.0), 2.4, radius=0.8, segs=6,
        center=(0.0, 0.0, 0.8),
    )
    bool_op(link, wire_ch, "DIFFERENCE")

    # Twin Ø3.3 mm horizontal hinge pin bores at Y = ±length_cc/2 (centered at Z = 2.8 mm)
    for sy in (-0.5 * length_cc, 0.5 * length_cc):
        bore = make_cylinder(
            f"tmp_bore_{sy}", radius=1.65, height=12.0, segs=24,
            center=(0.0, sy, 2.8), rot_deg=(0.0, 90.0, 0.0),
        )
        bool_op(link, bore, "DIFFERENCE")

    place_on_build_plate(link)
    return link


# ---------------------------------------------------------------------------
# PART 3: Sculpted Anatomical Fingertip Calibration Cap (Finger + Thumb)
# ---------------------------------------------------------------------------

def build_fingertip_cap(
    name: str,
    *,
    finger_w: float = 18.0,
    finger_h: float = 16.0,
    length_y: float = 25.0,
) -> bpy.types.Object:
    """Organic rounded-stadium anatomical fingertip thimble rigidly fusing:
      - Palmar Paxini DP-S2015-Elite pocket (15.6 x 20.6 mm + rear FPC slot, open dome)
      - Dorsal flat recessed ArUco bezel (16.4 x 16.4 mm, rounded corners)
      - Rear dorsal double-ear hinge clevis (mates directly with 02_dorsal_link)
      - Side flex-relief slit so it hugs any finger cleanly over the matte-black glove

    Exported oriented upright on its flat rear face (Z=0) for ZERO-SUPPORT printing!
    """
    wall = 2.6
    ow = finger_w + 2.0 * wall
    oh = finger_h + 2.0 * wall

    # Build in ergonomic hand frame first: X=width, Y=finger length (0 rear -> length_y tip), Z=vertical (+Z dorsal)
    # 1. Smooth rounded outer anatomical barrel (elliptical/stadium cross-section along Y)
    body = make_rounded_rect_prism(
        name, ow, oh, length_y, radius=min(ow, oh) * 0.40, segs=14,
        center=(0.0, 0.0, 0.5 * length_y), bevel_z=0.8,
    )
    # Note: here Z is finger length (0=rear sitting flat on build plate -> length_y=tip),
    #       Y is dorsal(+Y)/palmar(-Y)! Zero rotation needed for upright zero-support print!

    # 2. Palmar Paxini DP-S2015-Elite rounded mounting saddle (-Y side)
    palmar_y_floor = -0.5 * oh
    pocket_depth = 3.2
    saddle = make_rounded_rect_prism(
        "tmp_saddle", 20.4, pocket_depth + 3.0, length_y, radius=2.6, segs=8,
        center=(0.0, palmar_y_floor - 0.5 * pocket_depth + 1.2, 0.5 * length_y), bevel_z=0.5,
    )
    bool_op(body, saddle, "UNION")

    # 3. Dorsal smooth flat ArUco target plate (+Y side, flush from Z=0..length_y -> ZERO overhang!)
    dorsal_y_base = 0.5 * oh
    deck = make_rounded_rect_prism(
        "tmp_deck", 19.6, 4.2, length_y, radius=2.4, segs=8,
        center=(0.0, dorsal_y_base + 0.6, 0.5 * length_y), bevel_z=0.5,
    )
    bool_op(body, deck, "UNION")

    # 4. Rear dorsal hinge clevis boss (extends slightly backward/upward at Z=0..7.5 mm on +Y dorsal spine)
    clevis = make_rounded_rect_prism(
        "tmp_fclev", 13.2, 7.6, 8.0, radius=2.4, segs=8,
        center=(0.0, dorsal_y_base + 4.8, 4.0), bevel_z=0.6,
    )
    bool_op(body, clevis, "UNION")

    # --- SUBTRACTIONS ---
    # A. Ergonomic rounded-stadium inner finger tunnel (through Z)
    tunnel = make_rounded_rect_prism(
        "tmp_tunnel", finger_w, finger_h, length_y + 4.0,
        radius=min(finger_w, finger_h) * 0.42, segs=14,
        center=(0.0, 0.0, 0.5 * length_y),
    )
    bool_op(body, tunnel, "DIFFERENCE")

    # B. Smooth side flex-relief slit on +X cheek ONLY (3.6 mm wide) so Velcro/glove fits snugly
    slit = make_box(
        "tmp_slit", wall + 6.0, 3.6, length_y + 4.0,
        center=(0.5 * finger_w + 1.5, 0.0, 0.5 * length_y),
    )
    bool_op(body, slit, "DIFFERENCE")

    # C. Palmar Paxini DP-S2015-Elite sensor pocket (15.6 x 20.6 mm rounded cavity)
    sens_cav = make_rounded_rect_prism(
        "tmp_scav", 15.6, pocket_depth + 2.0, 20.6, radius=2.2, segs=8,
        center=(0.0, palmar_y_floor - 0.5 * pocket_depth - 0.6, 1.8 + 10.3),
    )
    bool_op(body, sens_cav, "DIFFERENCE")

    # D. Rear FPC cable exit slot (7.8 mm wide) + front center relief notch (8.4 mm, eliminates bridge)
    rear_cbl = make_box(
        "tmp_rcbl", 7.8, pocket_depth + 3.0, 4.0,
        center=(0.0, palmar_y_floor - 0.5 * pocket_depth - 0.5, 1.0),
    )
    bool_op(body, rear_cbl, "DIFFERENCE")

    front_notch = make_box(
        "tmp_fnotch", 8.6, pocket_depth + 3.0, 4.5,
        center=(0.0, palmar_y_floor - 0.5 * pocket_depth - 0.5, length_y - 1.2),
    )
    bool_op(body, front_notch, "DIFFERENCE")

    # E. Dorsal recessed ArUco alignment frame (16.4 x 16.4 x 0.9 mm pocket centered on upper Z)
    aruco_pock = make_rounded_rect_prism(
        "tmp_apock", 16.4, 2.2, 16.4, radius=1.2, segs=6,
        center=(0.0, dorsal_y_base + 2.7, length_y - 9.2),
    )
    bool_op(body, aruco_pock, "DIFFERENCE")

    # F. Rear dorsal hinge clevis tongue slot (7.8 mm) + Ø3.3 mm pivot pin bore
    c_slot = make_box(
        "tmp_fcslot", 7.8, 9.0, 9.0,
        center=(0.0, dorsal_y_base + 5.4, 3.6),
    )
    bool_op(body, c_slot, "DIFFERENCE")

    pin_bore = make_cylinder(
        "tmp_fpin", radius=1.65, height=18.0, segs=24,
        center=(0.0, dorsal_y_base + 5.2, 4.0), rot_deg=(0.0, 90.0, 0.0),
    )
    bool_op(body, pin_bore, "DIFFERENCE")

    place_on_build_plate(body)
    return body


# ---------------------------------------------------------------------------
# PART 4: Ego-UMI 35-deg Wrist Camera Mount (UGREEN 1080p Webcam Dock)
# ---------------------------------------------------------------------------

def build_wrist_camera_mount() -> bpy.types.Object:
    """Curved ergonomic wrist cuff + 35-deg downward-angled UGREEN 1080p webcam platform."""
    # 1. Curved wrist cuff base (68 x 34 x 9 mm, rounded ergonomic corners)
    cuff = make_rounded_rect_prism(
        "04_ego_umi_wrist_camera_mount",
        68.0, 34.0, 9.5, radius=8.0, segs=12, center=(0.0, 0.0, 4.75), bevel_z=1.5,
    )

    # Concave wrist underside contour (R = 46 mm along Y so it sits comfortably over a gloved wrist)
    wrist_arch = make_cylinder(
        "tmp_warch", radius=46.0, height=50.0, segs=48,
        center=(0.0, 0.0, -43.2), rot_deg=(90.0, 0.0, 0.0),
    )
    bool_op(cuff, wrist_arch, "DIFFERENCE")

    # 2. Angled 35-deg camera pedestal rising from the top of the wrist cuff
    # Tilts +35 deg forward (+Y = toward fingertips) so the webcam looks straight down at bread/dough!
    pedestal = make_rounded_rect_prism(
        "tmp_ped", 44.0, 26.0, 12.0, radius=5.0, segs=10, center=(0.0, 0.0, 0.0), bevel_z=1.2,
    )
    pedestal.location = Vector((0.0, 1.0, 13.5))
    pedestal.rotation_euler = Euler((math.radians(-30.0), 0.0, 0.0), "XYZ")
    bool_op(cuff, pedestal, "UNION")

    # Side Velcro wrist-strap pass-through slots (22 x 3.6 mm)
    for sx in (-28.5, 28.5):
        wslot = make_rounded_rect_prism(
            f"tmp_wslot_{sx}", 3.6, 22.0, 16.0, radius=1.5, segs=6, center=(sx, 0.0, 4.5),
        )
        bool_op(cuff, wslot, "DIFFERENCE")

    # Rear clip lip slot + standard 1/4"-20 (Ø6.6 mm) tripod bolt hole through angled camera deck
    # Fits UGREEN 1080p bottom 1/4"-20 tripod thread OR clip-on clamp!
    bolt = make_cylinder(
        "tmp_bolt", radius=3.3, height=34.0, segs=28,
        center=(0.0, 1.0, 14.0), rot_deg=(-30.0, 0.0, 0.0),
    )
    bool_op(cuff, bolt, "DIFFERENCE")

    # Countersink recess underneath for 1/4"-20 screw head (Ø13 mm)
    csink = make_cylinder(
        "tmp_csink", radius=6.8, height=12.0, segs=28,
        center=(0.0, 1.0, 4.0), rot_deg=(-30.0, 0.0, 0.0),
    )
    bool_op(cuff, csink, "DIFFERENCE")

    # Rear USB-C cable routing tunnel along the wrist cuff center (for Paxini hub cable!)
    cbl_pass = make_rounded_rect_prism(
        "tmp_cblp", 9.0, 40.0, 4.8, radius=2.0, segs=6, center=(0.0, 0.0, 2.8),
    )
    bool_op(cuff, cbl_pass, "DIFFERENCE")

    place_on_build_plate(cuff)
    return cuff


# ---------------------------------------------------------------------------
# Assembled Showcase & Studio EEVEE Render of the REAL Exported STLs
# ---------------------------------------------------------------------------

def duplicate_obj(src: bpy.types.Object, new_name: str) -> bpy.types.Object:
    dup = src.copy()
    dup.data = src.data.copy()
    dup.name = new_name
    bpy.context.collection.objects.link(dup)
    return dup


def build_assembly_and_render(parts: dict) -> Path:
    """Arrange real exported STLs into BOTH an assembled right-hand DexUMI showcase
    and a studio-lit EEVEE engineering inspection sheet.
    """
    # Clone parts into an assembled hand pose (for 05_dexumi_full_assembly.stl + hero render)
    asm_objs: List[bpy.types.Object] = []

    hub = duplicate_obj(parts["hub"], "asm_hub")
    hub.location = Vector((0.0, 0.0, 0.0))
    asm_objs.append(hub)

    wrist = duplicate_obj(parts["wrist"], "asm_wrist")
    wrist.location = Vector((0.0, -48.0, 0.0))
    asm_objs.append(wrist)

    # Finger specs: (name, hub_pivot_xy, yaw_deg, link_key, link_len, cap_key)
    finger_layout = [
        ("thumb",  (-35.5, 15.5),  52.0, "link_thumb",  32.0, "cap_thumb"),
        ("index",  (-18.0, 33.5),   9.0, "link_finger", 42.0, "cap_finger"),
        ("middle", (0.0,   35.0),   0.0, "link_finger", 42.0, "cap_finger"),
        ("ring",   (18.0,  33.5),  -9.0, "link_finger", 42.0, "cap_finger"),
    ]
    for tag, (px, py), yaw, lkey, llen, ckey in finger_layout:
        ang = math.radians(yaw)
        fx, fy = -math.sin(ang), math.cos(ang)

        lnk = duplicate_obj(parts[lkey], f"asm_link_{tag}")
        lnk.location = Vector((px + fx * (llen * 0.5), py + fy * (llen * 0.5), 4.6))
        lnk.rotation_euler = Euler((math.radians(-6.0), 0.0, ang), "XYZ")
        asm_objs.append(lnk)

        cap = duplicate_obj(parts[ckey], f"asm_cap_{tag}")
        # Rotate cap from print orientation (Z=+finger length, +Y=dorsal ArUco deck) into hand pose:
        # Rotate -90 deg around X -> old +Z becomes +Y (finger forward), old +Y becomes +Z (dorsal UP!)
        # Wait: Rx(-90) maps (x, y, z) -> (x, z, -y) [dorsal down]; Rx(+90) maps (x, y, z) -> (x, -z, y) [dorsal UP, tip -Y]
        # So Rx(+90) followed by Rz(180 + yaw) puts dorsal ArUco UP (+Z) and finger tip FORWARD (+Y)!
        cap.rotation_euler = Euler((math.radians(78.0), 0.0, math.radians(180.0 + yaw)), "XYZ")
        cap.location = Vector((px + fx * (llen + 12.0), py + fy * (llen + 12.0), -11.0))
        asm_objs.append(cap)

    # Export combined full-assembly reference STL
    bpy.ops.object.select_all(action="DESELECT")
    for o in asm_objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = asm_objs[0]
    asm_stl = OUT_DIR / "05_dexumi_full_assembly.stl"
    bpy.ops.wm.stl_export(
        filepath=str(asm_stl),
        export_selected_objects=True,
        global_scale=1.0,
        ascii_format=False,
    )
    print(f"[OK] Reference assembly exported -> {asm_stl}")

    # Arrange individual print-plate parts cleanly on the right side for a full 2-in-1 product sheet
    parts["hub"].location = Vector((122.0, 26.0, 0.0))
    parts["wrist"].location = Vector((122.0, -34.0, 0.0))
    parts["link_finger"].location = Vector((182.0, 26.0, 0.0))
    parts["link_thumb"].location = Vector((198.0, 26.0, 0.0))
    parts["cap_finger"].location = Vector((182.0, -24.0, 0.0))
    parts["cap_thumb"].location = Vector((216.0, -24.0, 0.0))

    # Matte PA12-CF carbon-black industrial material + electric-blue accent on fingertip caps
    mat_dark = bpy.data.materials.new("PA12_MatteBlack")
    mat_dark.use_nodes = True
    bsdf = mat_dark.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (0.06, 0.07, 0.09, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.42
    bsdf.inputs["Metallic"].default_value = 0.12

    mat_accent = bpy.data.materials.new("PA12_SlateBlue")
    mat_accent.use_nodes = True
    bsdf2 = mat_accent.node_tree.nodes.get("Principled BSDF")
    bsdf2.inputs["Base Color"].default_value = (0.09, 0.19, 0.34, 1.0)
    bsdf2.inputs["Roughness"].default_value = 0.36
    bsdf2.inputs["Metallic"].default_value = 0.18

    for o in bpy.context.scene.objects:
        if o.type == "MESH":
            o.data.materials.clear()
            o.data.materials.append(mat_accent if "cap" in o.name else mat_dark)
            # Smooth shading for curved bevels (Blender 4.1+ shade_smooth_by_angle or smooth polygons)
            for p in o.data.polygons:
                p.use_smooth = True

    # Clean light studio cyclorama floor
    floor = make_box("studio_floor", 900.0, 900.0, 2.0, center=(95.0, 0.0, -24.0))
    mat_floor = bpy.data.materials.new("StudioFloor")
    mat_floor.use_nodes = True
    bsdf_f = mat_floor.node_tree.nodes.get("Principled BSDF")
    bsdf_f.inputs["Base Color"].default_value = (0.86, 0.88, 0.91, 1.0)
    bsdf_f.inputs["Roughness"].default_value = 0.78
    floor.data.materials.append(mat_floor)

    # 3-point studio lighting
    def add_light(lname, ltype, loc, rot_deg, energy, size=120.0, color=(1.0, 1.0, 1.0)):
        ldata = bpy.data.lights.new(lname, type=ltype)
        ldata.energy = energy
        ldata.color = color
        if ltype == "AREA":
            ldata.size = size
        lobj = bpy.data.objects.new(lname, ldata)
        bpy.context.collection.objects.link(lobj)
        lobj.location = Vector(loc)
        lobj.rotation_euler = Euler(tuple(math.radians(a) for a in rot_deg), "XYZ")

    add_light("Key", "AREA", (40.0, -140.0, 240.0), (32.0, -10.0, 12.0), 420000.0, size=180.0, color=(1.0, 0.99, 0.96))
    add_light("Fill", "AREA", (240.0, 120.0, 180.0), (-30.0, 35.0, 140.0), 190000.0, size=200.0, color=(0.86, 0.93, 1.0))
    add_light("Rim", "AREA", (-90.0, 160.0, 140.0), (-48.0, -22.0, -25.0), 260000.0, size=140.0, color=(0.90, 0.96, 1.0))

    # Camera framed cleanly over both Assembled DexUMI (left, incl. Thumb!) and Individual Print Parts (right)
    cam_data = bpy.data.cameras.new("StudioCam")
    cam_data.lens = 40.0
    cam_data.clip_end = 5000.0
    cam_obj = bpy.data.objects.new("StudioCam", cam_data)
    bpy.context.collection.objects.link(cam_obj)
    cam_obj.location = Vector((78.0, -280.0, 245.0))
    direction = Vector((76.0, 14.0, 0.0)) - cam_obj.location
    cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    bpy.context.scene.camera = cam_obj

    # Ambient world light
    world = bpy.data.worlds.new("StudioWorld")
    bpy.context.scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs["Color"].default_value = (0.78, 0.81, 0.85, 1.0)
        bg.inputs["Strength"].default_value = 0.65

    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x = 1440
    scene.render.resolution_y = 840
    scene.render.image_settings.file_format = "PNG"
    preview_png = OUT_DIR / "dexumi_stl_preview.png"
    scene.render.filepath = str(preview_png)
    bpy.ops.render.render(write_still=True)
    print(f"[OK] Real STL Blender EEVEE studio render -> {preview_png}")
    return preview_png


def main() -> int:
    clear_scene()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    hub = build_dorsal_paxini_hub()
    st_hub = clean_and_verify_mesh(hub)
    export_stl(hub, "01_dorsal_paxini_hub.stl")
    print(f"[STL] 01_dorsal_paxini_hub.stl: {st_hub}")

    link_f = build_dorsal_link("02_dorsal_link_finger", length_cc=42.0)
    st_lf = clean_and_verify_mesh(link_f)
    export_stl(link_f, "02_dorsal_link_finger.stl")
    print(f"[STL] 02_dorsal_link_finger.stl: {st_lf}")

    link_t = build_dorsal_link("02b_dorsal_link_thumb", length_cc=32.0)
    st_lt = clean_and_verify_mesh(link_t)
    export_stl(link_t, "02b_dorsal_link_thumb.stl")
    print(f"[STL] 02b_dorsal_link_thumb.stl: {st_lt}")

    cap_f = build_fingertip_cap("03_fingertip_cap_finger", finger_w=18.0, finger_h=16.0)
    st_cf = clean_and_verify_mesh(cap_f)
    export_stl(cap_f, "03_fingertip_cap_finger.stl")
    print(f"[STL] 03_fingertip_cap_finger.stl: {st_cf}")

    cap_t = build_fingertip_cap("03b_fingertip_cap_thumb", finger_w=21.0, finger_h=17.5)
    st_ct = clean_and_verify_mesh(cap_t)
    export_stl(cap_t, "03b_fingertip_cap_thumb.stl")
    print(f"[STL] 03b_fingertip_cap_thumb.stl: {st_ct}")

    wrist = build_wrist_camera_mount()
    st_wr = clean_and_verify_mesh(wrist)
    export_stl(wrist, "04_ego_umi_wrist_camera_mount.stl")
    print(f"[STL] 04_ego_umi_wrist_camera_mount.stl: {st_wr}")

    for st in (st_hub, st_lf, st_lt, st_cf, st_ct, st_wr):
        assert st["watertight"], f"Non-watertight STL: {st}"

    build_assembly_and_render(
        {
            "hub": hub,
            "link_finger": link_f,
            "link_thumb": link_t,
            "cap_finger": cap_f,
            "cap_thumb": cap_t,
            "wrist": wrist,
        }
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
