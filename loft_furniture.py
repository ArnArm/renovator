"""
Editorial Collector's Loft Interior Module
==========================================
Implements a cohesive Warm Mid-Century Collector's Loft aesthetic:
  - L1 Entryway: Crown-cut Roasted Walnut unified millwork spine, Nicholson-style
    wood/chalk 3D relief over breaker box, 2.00 m floor-to-ceiling backlit mirror,
    Walnut & Cognac saddle-leather bench, earth-impasto canvas with brass gallery light.
  - L1 WC: 1:1 flush_wall_v2 (Verde Alpi marble + Roasted Walnut + Botanical lithograph).
  - L1 Kitchen & Island: Roasted Walnut cabinetry & Stair 1 wrap, 30 mm Brushed Steel
    worktop, Oxidized Bronze/Corten slab backsplash (insp_013/061), Honed Grey Stone
    waterfall island with 3 Mondo distressed Cognac leather armchair barstools (insp_036),
    and wide George Nelson Washi Saucer rice-paper pendant (insp_027/048/053).
  - L1 Double-Height Living Room: 4-bay 3.29 x 3.34 m Walnut Library, Vinyl & Media wall
    under HVAC soffit, calm organic art TV frame, faded Antique Oatmeal/Sage/Burgundy Heriz
    rug, deep Espresso Velvet L-sofa (insp_027/053), Bauhaus Chrome & Smoked-Glass coffee
    table (insp_006/048), Smoked-Oak side drum, free-standing Cognac leather & walnut
    lounge chair (insp_034/063), Carol Home Moss-Bouclé 3-legged ottoman (insp_058/059),
    and 3-lantern staggered Akari / Washi rice-paper cluster (insp_048/053).
  - L2 Mezzanine: 6-door Walnut Stair 2 & under-HVAC storage wall, Warm Oatmeal Wool Grid
    rug, 2 Walnut & Creamy-Bouclé lounge chairs, Walnut disc table + Zara Home butter-cream
    glass sphere lamp (insp_028), Carol Home turned Walnut sculptural floor vessel (insp_058),
    and Walnut workstation w/ Distressed Cognac-Leather chair & Aged-Bronze task lamp.
  - L3 Private Quarters (100% preserving #ECE4D5 walls, smoked oak parquet & cognac sills):
    - Parents' Master Bedroom: Walnut wardrobe + full-width Fluted Walnut headboard wainscot
      (insp_083), moody Plum-Indigo Rothko canvas (insp_009), low Terracotta-Clay Velvet bed
      (insp_005) w/ Rumpled Oatmeal duvet & Oxblood throw (insp_055), Zara Home butter-glass
      chrome wall sconces (insp_028), Washi pendant, and Dusty Slate-Mist bordered wool rug.
    - 2-Kids' Nordic Room: Honey-Oak wardrobe w/ muted Slate & Clay split-circle pulls,
      Twin Honey-Oak daybeds w/ Oatmeal Windowpane linen & Slate/Clay/Caramel cushions,
      symmetrical Oak desks + Pegboards + Clay/Slate Flowerpot lamps, low under-window
      Montessori toy/book bench, and George Nelson Washi Saucer ceiling pendant.
"""

import math
import random
import bmesh
import bpy
from mathutils import Euler, Matrix, Vector

import level3_interior as l3i


# =============================================================================
# 1. SHARED SCULPTURAL FURNITURE & MILLWORK GEOMETRY HELPERS
# =============================================================================
def _set_smooth(obj):
    if hasattr(obj.data, "polygons"):
        for p in obj.data.polygons:
            p.use_smooth = True


def _apply_world_uv(obj, uv_scale=1.0, uv_origin=(0.0, 0.0, 0.0)):
    mesh = obj.data
    bm = bmesh.new()
    bm.from_mesh(mesh)
    uv_layer = bm.loops.layers.uv.verify()
    mw = obj.matrix_world
    su, sv = uv_scale if isinstance(uv_scale, (tuple, list)) else (uv_scale, uv_scale)
    ox, oy, oz = uv_origin
    for f in bm.faces:
        n = (mw.to_3x3() @ f.normal).normalized()
        ax, ay, az = abs(n.x), abs(n.y), abs(n.z)
        for lp in f.loops:
            p = mw @ lp.vert.co
            px, py, pz = p.x - ox, p.y - oy, p.z - oz
            if az >= ax and az >= ay:
                lp[uv_layer].uv = (px * su, py * sv)
            elif ax >= ay:
                lp[uv_layer].uv = (py * su, pz * sv)
            else:
                lp[uv_layer].uv = (px * su, pz * sv)
    bm.to_mesh(mesh)
    bm.free()


def add_panel_with_round_hole(name, x0, x1, y0, y1, z0, z1, hole_cy, hole_cz, hole_r, col, mat, n_seg=32, uv_scale=(1.0 / 0.85, 1.0 / 1.20)):
    """Build a watertight YZ-plane wood panel [x0..x1, y0..y1, z0..z1] with a clean circular cutout."""
    corners = [
        (y1, z1),
        (y0, z1),
        (y0, z0),
        (y1, z0),
    ]
    angles = sorted(set(
        [2.0 * math.pi * k / n_seg for k in range(n_seg)]
        + [math.atan2(cz - hole_cz, cy - hole_cy) % (2.0 * math.pi) for cy, cz in corners]
    ))
    bm = bmesh.new()
    in_verts = []
    out_verts = []
    for ang in angles:
        ca, sa = math.cos(ang), math.sin(ang)
        in_verts.append(bm.verts.new((x0, hole_cy + hole_r * ca, hole_cz + hole_r * sa)))
        ty = ((y1 - hole_cy) / ca) if ca > 1e-8 else (((y0 - hole_cy) / ca) if ca < -1e-8 else 1e9)
        tz = ((z1 - hole_cz) / sa) if sa > 1e-8 else (((z0 - hole_cz) / sa) if sa < -1e-8 else 1e9)
        t = min(ty, tz)
        out_verts.append(bm.verts.new((x0, hole_cy + t * ca, hole_cz + t * sa)))
    n = len(angles)
    front_faces = []
    for i in range(n):
        j = (i + 1) % n
        front_faces.append(bm.faces.new((in_verts[i], out_verts[i], out_verts[j], in_verts[j])))
    res = bmesh.ops.extrude_face_region(bm, geom=front_faces)
    ext_verts = [g for g in res["geom"] if isinstance(g, bmesh.types.BMVert)]
    bmesh.ops.translate(bm, vec=(x1 - x0, 0.0, 0.0), verts=ext_verts)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    col.objects.link(obj)
    obj.data.materials.append(mat)
    _apply_world_uv(obj, uv_scale)
    return obj


def add_rbox(name, x0, x1, y0, y1, z0, z1, col, mat, bevel=0.008, segs=2, uv_scale=1.0, smooth=False):
    """Create a clean beveled box bounded exactly by [x0..x1, y0..y1, z0..z1]."""
    dx, dy, dz = x1 - x0, y1 - y0, z1 - z0
    if dx <= 1e-4 or dy <= 1e-4 or dz <= 1e-4:
        return None
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    for v in bm.verts:
        v.co.x *= dx
        v.co.y *= dy
        v.co.z *= dz
    if bevel > 0.0:
        b_clamped = min(bevel, dx * 0.42, dy * 0.42, dz * 0.42)
        bmesh.ops.bevel(
            bm, geom=list(bm.edges), offset=b_clamped, offset_type="OFFSET",
            segments=segs, profile=0.5, affect="EDGES", clamp_overlap=True
        )
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    obj.location = ((x0 + x1) * 0.5, (y0 + y1) * 0.5, (z0 + z1) * 0.5)
    col.objects.link(obj)
    if mat is not None:
        obj.data.materials.append(mat)
    if uv_scale is not None:
        _apply_world_uv(obj, uv_scale)
    if smooth:
        _set_smooth(obj)
    return obj


def add_sculpted_module(
    name, x0, x1, y0, y1, z0, z1, col, mat,
    round_r=0.075, crown=0.022, seam_x=0, seam_y=0, seam_z=0,
    seam_depth=0.015, uv_scale=1.65,
):
    """Create a plump Italian modular sofa block (Camaleonda / Tufty-Time style)
    with generous pillowed edges, soft lofted crown, and optional quilted channel seams."""
    dx, dy, dz = x1 - x0, y1 - y0, z1 - z0
    if dx <= 1e-4 or dy <= 1e-4 or dz <= 1e-4:
        return None
    hx, hy, hz = 0.5 * dx, 0.5 * dy, 0.5 * dz
    r = min(round_r, hx * 0.46, hy * 0.46, hz * 0.46)
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=2.0)
    bmesh.ops.subdivide_edges(bm, edges=list(bm.edges), cuts=14, use_grid_fill=True)

    # Channel positions in normalized [-1, 1] space
    sx_pos = [(-1.0 + 2.0 * (i + 1) / (seam_x + 1)) for i in range(seam_x)]
    sy_pos = [(-1.0 + 2.0 * (i + 1) / (seam_y + 1)) for i in range(seam_y)]
    sz_pos = [(-1.0 + 2.0 * (i + 1) / (seam_z + 1)) for i in range(seam_z)]

    for v in bm.verts:
        u, w, t = v.co.x, v.co.y, v.co.z  # each in [-1, 1] on cube surface
        # Map cube surface smoothly onto rounded-box (signed-distance projection!)
        px, py, pz = u * hx, w * hy, t * hz
        ix, iy, iz = hx - r, hy - r, hz - r
        qx = max(abs(px) - ix, 0.0)
        qy = max(abs(py) - iy, 0.0)
        qz = max(abs(pz) - iz, 0.0)
        qlen = math.sqrt(qx * qx + qy * qy + qz * qz)
        if qlen > 1e-6:
            sx = 1.0 if px >= 0 else -1.0
            sy = 1.0 if py >= 0 else -1.0
            sz = 1.0 if pz >= 0 else -1.0
            px = sx * (ix + r * (qx / qlen))
            py = sy * (iy + r * (qy / qlen))
            pz = sz * (iz + r * (qz / qlen))

        # Soft plush cushion loft/crown on top & outer vertical faces (flat bottom at z0)
        nu = px / max(hx, 1e-4)
        nw = py / max(hy, 1e-4)
        nt = pz / max(hz, 1e-4)
        top_w = max(0.0, nt) ** 1.4
        face_env_xy = max(0.0, (1.0 - nu * nu) * (1.0 - nw * nw))
        face_env_z = max(0.0, 1.0 - nt * nt)
        pz += crown * top_w * face_env_xy
        px += (crown * 0.45) * (1.0 if nu >= 0 else -1.0) * (abs(nu) ** 2.2) * max(0.0, 1.0 - nw * nw) * face_env_z
        py += (crown * 0.45) * (1.0 if nw >= 0 else -1.0) * (abs(nw) ** 2.2) * max(0.0, 1.0 - nu * nu) * face_env_z

        # Subtle architectural quilted seam channels (Tufty-Time / Camaleonda grid)
        indent = 0.0
        for sp in sx_pos:
            d = (nu - sp) / 0.11
            indent = max(indent, math.exp(-d * d))
        for sp in sy_pos:
            d = (nw - sp) / 0.11
            indent = max(indent, math.exp(-d * d))
        for sp in sz_pos:
            d = (nt - sp) / 0.14
            indent = max(indent, math.exp(-d * d))
        if indent > 1e-4 and nt > -0.65:
            # Pull surface slightly inward along outward radial/top direction
            pull = seam_depth * indent * (0.35 + 0.65 * max(0.0, nt + 0.25))
            if top_w > 0.35:
                pz -= pull
            else:
                # Subtle side tuck where vertical seams wrap around cushion edge
                r_xy = math.sqrt(px * px + py * py) + 1e-5
                px -= (px / r_xy) * pull * 0.55
                py -= (py / r_xy) * pull * 0.55

        v.co.x, v.co.y, v.co.z = px, py, pz

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    obj.location = ((x0 + x1) * 0.5, (y0 + y1) * 0.5, (z0 + z1) * 0.5)
    col.objects.link(obj)
    if mat is not None:
        obj.data.materials.append(mat)
    if uv_scale is not None:
        _apply_world_uv(obj, uv_scale)
    _set_smooth(obj)
    return obj


def add_rug_box(name, x0, x1, y0, y1, z0, z1, col, mat, bevel=0.005):
    """Create a bounded [0..1]x[0..1] UV-mapped architectural wool rug (edge-to-edge composition!)."""
    obj = add_rbox(name, x0, x1, y0, y1, z0, z1, col, mat, bevel=bevel, uv_scale=None)
    if obj is not None:
        _apply_world_uv(obj, uv_scale=(1.0 / max(0.05, x1 - x0), 1.0 / max(0.05, y1 - y0)), uv_origin=(x0, y0, z0))
    return obj


def add_rotated_box(name, center, size_xyz, rot_deg_xyz, col, mat, bevel=0.006, segs=2, smooth=False):
    dx, dy, dz = size_xyz
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    for v in bm.verts:
        v.co.x *= dx
        v.co.y *= dy
        v.co.z *= dz
    if bevel > 0.0:
        b_c = min(bevel, dx * 0.42, dy * 0.42, dz * 0.42)
        bmesh.ops.bevel(
            bm, geom=list(bm.edges), offset=b_c, offset_type="OFFSET",
            segments=segs, profile=0.5, affect="EDGES", clamp_overlap=True
        )
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    obj.location = center
    obj.rotation_euler = tuple(math.radians(a) for a in rot_deg_xyz)
    col.objects.link(obj)
    obj.data.materials.append(mat)
    _apply_world_uv(obj, 1.0)
    if smooth:
        _set_smooth(obj)
    return obj


def add_cylinder(name, center_xy, z0, z1, r_bot, r_top, col, mat, segs=32, bevel_top=0.0, uv_scale=1.0):
    h = z1 - z0
    if h <= 1e-4:
        return None
    bm = bmesh.new()
    bmesh.ops.create_cone(
        bm, cap_ends=True, cap_tris=False, segments=segs,
        radius1=r_bot, radius2=r_top, depth=h
    )
    if bevel_top > 0.0:
        top_edges = [e for e in bm.edges if all(v.co.z > h * 0.45 for v in e.verts)]
        if top_edges:
            bmesh.ops.bevel(
                bm, geom=top_edges, offset=min(bevel_top, h * 0.35, r_top * 0.35),
                segments=2, affect="EDGES", clamp_overlap=True
            )
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    obj.location = (center_xy[0], center_xy[1], (z0 + z1) * 0.5)
    col.objects.link(obj)
    obj.data.materials.append(mat)
    if uv_scale is not None:
        _apply_world_uv(obj, uv_scale)
    _set_smooth(obj)
    return obj


def add_tapered_leg(name, p0, p1, r0, r1, col, mat, segs=14):
    v0, v1 = Vector(p0), Vector(p1)
    dv = v1 - v0
    length = dv.length
    if length < 1e-5:
        return None
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=segs, radius1=r0, radius2=r1, depth=length)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    obj.location = (v0 + v1) * 0.5
    obj.rotation_euler = dv.to_track_quat("Z", "Y").to_euler()
    col.objects.link(obj)
    obj.data.materials.append(mat)
    _apply_world_uv(obj, 1.0)
    _set_smooth(obj)
    return obj


def add_pillow(name, center, size_xyz, rot_deg_xyz, col, mat):
    """Build a soft organic pinched cushion/pillow (subdivided inflated quad-sphere)."""
    sx, sy, sz = size_xyz
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.subdivide_edges(bm, edges=list(bm.edges), cuts=3, use_grid_fill=True)
    for v in bm.verts:
        x, y, z = v.co.x * 2.0, v.co.y * 2.0, v.co.z * 2.0
        r2 = min(1.0, (x * x + y * y) * 0.42)
        bulge = 1.0 + 0.22 * (1.0 - r2)
        pinch = 1.0 - 0.12 * (z * z)
        v.co.x = x * 0.5 * sx * pinch
        v.co.y = y * 0.5 * sy * pinch
        v.co.z = z * 0.5 * sz * bulge
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    obj.location = center
    obj.rotation_euler = tuple(math.radians(a) for a in rot_deg_xyz)
    col.objects.link(obj)
    obj.data.materials.append(mat)
    _apply_world_uv(obj, 1.2)
    _set_smooth(obj)
    return obj


def add_framed_art(name, center, facing_dir, width, height, slot_idx, col, art_mat, frame_mat, frame_w=0.020, depth=0.028):
    """
    Wall-mounted museum-grade gallery artwork mapped to one of 8 slots (0..7)
    in the 4096x2048 (4 cols x 2 rows) art_gallery_atlas.png:
      0=A0 Soulages Impasto, 1=A1 Nicholson 3D Relief, 2=A2 Kelly Botanical, 3=A3 Kazys Varnelis
      4=A4 Albers PROUN,     5=A5 Jazz '74,            6=A6 Rothko/Martin,   7=A7 Calder/Enzo Mari
    """
    c_idx = slot_idx % 4
    r_idx = slot_idx // 4  # 0 = top row (v 0.5..1.0), 1 = bottom row (v 0.0..0.5)
    u0 = c_idx * 0.25 + 0.006
    u1 = (c_idx + 1) * 0.25 - 0.006
    if r_idx == 0:
        v0, v1 = 0.512, 0.988
    else:
        v0, v1 = 0.012, 0.488

    cx, cy, cz = center
    hw, hh = width * 0.5, height * 0.5
    rot_map = {"+Y": 0.0, "-X": 90.0, "-Y": 180.0, "+X": -90.0}
    rot_m = Matrix.Rotation(math.radians(rot_map[facing_dir]), 3, "Z")

    def to_w(lx, ly, lz):
        v = rot_m @ Vector((lx, ly, lz))
        return (cx + v.x, cy + v.y, cz + v.z)

    bars = [
        ("Top",   (0.0, depth * 0.5, hh - frame_w * 0.5),  (width, depth, frame_w)),
        ("Bot",   (0.0, depth * 0.5, -hh + frame_w * 0.5), (width, depth, frame_w)),
        ("Left",  (-hw + frame_w * 0.5, depth * 0.5, 0.0), (frame_w, depth, height - 2 * frame_w)),
        ("Right", (hw - frame_w * 0.5, depth * 0.5, 0.0),  (frame_w, depth, height - 2 * frame_w)),
    ]
    for tag, loc_l, sz in bars:
        add_rotated_box(f"{name}_Fr{tag}", to_w(*loc_l), sz, (0.0, 0.0, rot_map[facing_dir]), col, frame_mat, bevel=0.002)

    cw = hw - frame_w * 0.85
    ch = hh - frame_w * 0.85
    cy_l = depth * 0.68
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.verify()
    p0 = bm.verts.new(to_w(cw, cy_l, -ch))
    p1 = bm.verts.new(to_w(-cw, cy_l, -ch))
    p2 = bm.verts.new(to_w(-cw, cy_l, ch))
    p3 = bm.verts.new(to_w(cw, cy_l, ch))
    f = bm.faces.new((p0, p1, p2, p3))
    for lp, uv in zip(f.loops, [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]):
        lp[uv_layer].uv = uv
    mesh = bpy.data.meshes.new(name + "_Canvas")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name + "_Canvas", mesh)
    col.objects.link(obj)
    obj.data.materials.append(art_mat)
    return obj


def add_ceramic_basin(name, x0, x1, y0, y1, z0, z1, col, ceramic_mat, drain_mat, wall_t=0.022):
    """Build a genuine hollow soft-rectangular countertop ceramic vessel basin with recessed bowl & steel drain."""
    z_floor_in = z0 + 0.028
    add_rbox(f"{name}_Base", x0 + 0.006, x1 - 0.006, y0 + 0.006, y1 - 0.006, z0, z_floor_in, col, ceramic_mat, bevel=0.012, segs=3, smooth=True)
    add_rbox(f"{name}_WallW", x0, x0 + wall_t, y0, y1, z0 + 0.008, z1, col, ceramic_mat, bevel=0.009, segs=3, smooth=True)
    add_rbox(f"{name}_WallE", x1 - wall_t, x1, y0, y1, z0 + 0.008, z1, col, ceramic_mat, bevel=0.009, segs=3, smooth=True)
    add_rbox(f"{name}_WallS", x0 + wall_t - 0.004, x1 - wall_t + 0.004, y0, y0 + wall_t, z0 + 0.008, z1, col, ceramic_mat, bevel=0.009, segs=3, smooth=True)
    add_rbox(f"{name}_WallN", x0 + wall_t - 0.004, x1 - wall_t + 0.004, y1 - wall_t, y1, z0 + 0.008, z1, col, ceramic_mat, bevel=0.009, segs=3, smooth=True)
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    add_cylinder(f"{name}_Drain", (cx, cy), z_floor_in - 0.002, z_floor_in + 0.005, 0.026, 0.026, col, drain_mat, segs=22)


def add_sheer_curtain(name, x0, x1, y_center, z0, z1, col, mat, pleats=7, amp=0.032):
    """Build a lightweight pleated sheer or heavy linen curtain panel catching daylight softly."""
    n_x = pleats * 6
    n_z = 8
    bm = bmesh.new()
    verts = []
    for iz in range(n_z + 1):
        tz = iz / n_z
        z = z0 + tz * (z1 - z0)
        row = []
        for ix in range(n_x + 1):
            tx = ix / n_x
            x = x0 + tx * (x1 - x0)
            wave = math.sin(tx * pleats * 2.0 * math.pi) * amp * (1.08 - 0.16 * tz)
            row.append(bm.verts.new((x, y_center + wave, z)))
        verts.append(row)
    for iz in range(n_z):
        for ix in range(n_x):
            bm.faces.new((verts[iz][ix], verts[iz][ix + 1], verts[iz + 1][ix + 1], verts[iz + 1][ix]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    col.objects.link(obj)
    obj.data.materials.append(mat)
    _set_smooth(obj)
    return obj


def add_potted_plant(name, center_xy, z_floor, pot_r, pot_h, tree_h, col, pot_mat, soil_mat, trunk_mat, leaf_mat, seed=1):
    """Build an architectural potted olive / ficus tree with organic branched foliage."""
    rng = random.Random(seed)
    cx, cy = center_xy
    add_cylinder(f"{name}_Pot", (cx, cy), z_floor, z_floor + pot_h, pot_r * 0.86, pot_r, col, pot_mat, segs=28, bevel_top=0.012)
    add_cylinder(f"{name}_Soil", (cx, cy), z_floor + pot_h - 0.04, z_floor + pot_h - 0.015, pot_r * 0.90, pot_r * 0.90, col, soil_mat, segs=20)
    z_soil = z_floor + pot_h - 0.02
    trunk_top = z_floor + tree_h * 0.52
    add_tapered_leg(f"{name}_TrunkMain", (cx, cy, z_soil), (cx + 0.02, cy - 0.01, trunk_top), 0.024, 0.014, col, trunk_mat, segs=12)

    bm = bmesh.new()
    branch_tips = []
    n_branches = 5 if tree_h > 1.2 else 3
    for b in range(n_branches):
        ang = (2.0 * math.pi * b / n_branches) + rng.uniform(-0.35, 0.35)
        spread = (0.18 if tree_h > 1.2 else 0.09) * rng.uniform(0.75, 1.25)
        z_start = z_soil + (trunk_top - z_soil) * rng.uniform(0.50, 0.95)
        z_tip = z_floor + tree_h * rng.uniform(0.68, 0.96)
        tx = cx + math.cos(ang) * spread
        ty = cy + math.sin(ang) * spread
        add_tapered_leg(f"{name}_Br{b}", (cx, cy, z_start), (tx, ty, z_tip), 0.012, 0.005, col, trunk_mat, segs=8)
        branch_tips.append((tx, ty, z_tip))

    branch_tips.append((cx, cy, z_floor + tree_h * 0.92))
    leaf_r_base = 0.055 if tree_h > 1.2 else 0.032
    for (tx, ty, tz) in branch_tips:
        n_cl = 12 if tree_h > 1.2 else 7
        for _ in range(n_cl):
            ox = tx + rng.uniform(-0.14, 0.14) * (1.0 if tree_h > 1.2 else 0.55)
            oy = ty + rng.uniform(-0.14, 0.14) * (1.0 if tree_h > 1.2 else 0.55)
            oz = tz + rng.uniform(-0.12, 0.12) * (1.0 if tree_h > 1.2 else 0.55)
            rx = leaf_r_base * rng.uniform(0.65, 1.35)
            ry = leaf_r_base * rng.uniform(0.55, 1.05)
            rz = leaf_r_base * rng.uniform(0.40, 0.85)
            mat_x = (
                Matrix.Translation((ox, oy, oz))
                @ Euler((rng.uniform(0, 3.14), rng.uniform(0, 3.14), rng.uniform(0, 3.14))).to_matrix().to_4x4()
                @ Matrix.Diagonal((rx, ry, rz, 1.0))
            )
            bmesh.ops.create_icosphere(bm, subdivisions=1, radius=1.0, matrix=mat_x)

    mesh = bpy.data.meshes.new(f"{name}_Foliage")
    bm.to_mesh(mesh)
    bm.free()
    f_obj = bpy.data.objects.new(f"{name}_Foliage", mesh)
    col.objects.link(f_obj)
    f_obj.data.materials.append(leaf_mat)
    _set_smooth(f_obj)
    return f_obj


def add_bauhaus_cantilever_stool(name, center_xy, z_floor, facing_deg, col, chrome_mat, leather_mat):
    """Build a Marcel Breuer / Mart Stam Ø22mm Tubular Chrome & Jet-Black Saddle-Leather Cantilever Counter Stool."""
    cx, cy = center_xy
    rot_m = Matrix.Rotation(math.radians(facing_deg), 3, "Z")

    def to_w(lx, ly, lz):
        v = rot_m @ Vector((lx, ly, lz))
        return (cx + v.x, cy + v.y, z_floor + lz)

    hw, hd = 0.20, 0.19
    sh = 0.645
    bh = 0.855
    r_tube = 0.011
    # Continuous bent tubular-chrome cantilever sled loop on Left & Right + front footrest bar
    for tag, sx in (("L", -hw), ("R", hw)):
        pts = [
            to_w(sx, -hd, 0.012),
            to_w(sx, hd, 0.012),
            to_w(sx, hd, sh - 0.018),
            to_w(sx, -hd, sh - 0.018),
            to_w(sx, -hd * 1.06, bh),
        ]
        l3i.add_tube_curve(f"{name}_Tube{tag}", pts, r_tube, col, chrome_mat, bevel_res=6)
    l3i.add_cylinder_segment(f"{name}_FootBar", to_w(-hw, hd, 0.22), to_w(hw, hd, 0.22), r_tube, col, chrome_mat, segments=12)
    l3i.add_cylinder_segment(f"{name}_BaseRear", to_w(-hw, -hd, 0.012), to_w(hw, -hd, 0.012), r_tube, col, chrome_mat, segments=12)
    # Taut thick Jet-Black Saddle-Leather seat & low architectural backrest strap
    add_rotated_box(f"{name}_Seat", to_w(0.0, 0.0, sh), (0.41, 0.38, 0.036), (0, 0, facing_deg), col, leather_mat, bevel=0.012, segs=3, smooth=True)
    add_rotated_box(f"{name}_Back", to_w(0.0, -hd * 1.04, bh - 0.055), (0.41, 0.028, 0.125), (6, 0, facing_deg), col, leather_mat, bevel=0.010, segs=2, smooth=True)


def add_wassily_chair(name, center_xy, z_floor, facing_deg, col, chrome_mat, leather_mat):
    """Build an iconic Marcel Breuer Wassily (B3) Tubular Mirror-Chrome & Jet-Black Belting-Leather Lounge Chair."""
    cx, cy = center_xy
    rot_m = Matrix.Rotation(math.radians(facing_deg), 3, "Z")

    def to_w(lx, ly, lz):
        v = rot_m @ Vector((lx, ly, lz))
        return (cx + v.x, cy + v.y, z_floor + lz)

    r_t = 0.011
    # Side chrome sled & armrest frames
    for tag, sx in (("L", -0.36), ("R", 0.36)):
        l3i.add_tube_curve(f"{name}_Sled{tag}", [
            to_w(sx, -0.34, 0.012), to_w(sx, 0.34, 0.012),
            to_w(sx, 0.34, 0.56), to_w(sx, -0.32, 0.56), to_w(sx, -0.34, 0.012),
        ], r_t, col, chrome_mat, bevel_res=6)
        # Inner seat/back upright cradle
        l3i.add_tube_curve(f"{name}_Inner{tag}", [
            to_w(sx * 0.74, 0.30, 0.39), to_w(sx * 0.74, -0.18, 0.28), to_w(sx * 0.74, -0.31, 0.73)
        ], r_t, col, chrome_mat, bevel_res=6)
    for tag, (y_b, z_b) in (("F", (0.34, 0.012)), ("B", (-0.34, 0.012)), ("Top", (-0.31, 0.73))):
        w_x = 0.36 if tag != "Top" else 0.266
        l3i.add_cylinder_segment(f"{name}_Cross{tag}", to_w(-w_x, y_b, z_b), to_w(w_x, y_b, z_b), r_t, col, chrome_mat, segments=12)

    # Taut black saddle-leather seat sling, reclined back straps & wide arm straps
    add_rotated_box(f"{name}_SeatLeather", to_w(0.0, 0.06, 0.335), (0.53, 0.48, 0.020), (-13, 0, facing_deg), col, leather_mat, bevel=0.006, smooth=True)
    add_rotated_box(f"{name}_BackLeather", to_w(0.0, -0.25, 0.54), (0.53, 0.022, 0.32), (17, 0, facing_deg), col, leather_mat, bevel=0.006, smooth=True)
    for tag, sx in (("L", -0.315), ("R", 0.315)):
        add_rotated_box(f"{name}_ArmStrap{tag}", to_w(sx, 0.02, 0.562), (0.095, 0.56, 0.016), (0, 0, facing_deg), col, leather_mat, bevel=0.005, smooth=True)


def add_stool_or_chair(name, center_xy, z_floor, facing_deg, seat_h, back_h, seat_w, seat_d, col, leg_mat, seat_mat, footrest=False):
    """Build a refined Alvar Aalto / Artek splayed-leg solid birch/oak study chair."""
    cx, cy = center_xy
    rot_m = Matrix.Rotation(math.radians(facing_deg), 3, "Z")

    def to_w(lx, ly, lz):
        v = rot_m @ Vector((lx, ly, lz))
        return (cx + v.x, cy + v.y, z_floor + lz)

    hw, hd = seat_w * 0.44, seat_d * 0.44
    splay = 1.12
    for tag, sx, sy in (("FL", -1, 1), ("FR", 1, 1), ("BL", -1, -1), ("BR", 1, -1)):
        add_tapered_leg(f"{name}_Leg{tag}", to_w(sx * hw * splay, sy * hd * splay, 0.0), to_w(sx * hw * 0.88, sy * hd * 0.88, seat_h - 0.02), 0.012, 0.017, col, leg_mat, segs=12)
    add_rotated_box(f"{name}_Seat", to_w(0.0, 0.0, seat_h), (seat_w, seat_d, 0.036), (0.0, 0.0, facing_deg), col, seat_mat, bevel=0.014, segs=3, smooth=True)
    if back_h > seat_h + 0.08:
        bh = back_h - seat_h
        for tag, sx in (("L", -1), ("R", 1)):
            add_tapered_leg(f"{name}_Post{tag}", to_w(sx * hw * 0.86, -hd * 0.88, seat_h - 0.01), to_w(sx * hw * 0.84, -hd * 1.04, back_h - 0.05), 0.013, 0.011, col, leg_mat, segs=10)
        add_rotated_box(f"{name}_Back", to_w(0.0, -hd * 1.01, seat_h + bh * 0.64), (seat_w * 0.94, 0.034, bh * 0.46), (8.0, 0.0, facing_deg), col, seat_mat, bevel=0.014, segs=3, smooth=True)


def add_books_row(name, start_xyz, axis, count, col, mats_list, seed=1, book_d=0.19, h_min=0.20, h_max=0.29, t_min=0.018, t_max=0.036):
    """Build a curated row of art monographs or vinyl LP record spines."""
    rng = random.Random(seed)
    x, y, z = start_xyz
    cur = 0.0
    for i in range(count):
        bt = rng.uniform(t_min, t_max)
        bh = rng.uniform(h_min, h_max)
        bd = book_d * rng.uniform(0.88, 1.02)
        m = mats_list[(i + rng.randint(0, 2)) % len(mats_list)]
        if axis == "X":
            add_rbox(f"{name}_{i}", x + cur, x + cur + bt - 0.0015, y, y + bd, z, z + bh, col, m, bevel=0.0015)
        else:
            add_rbox(f"{name}_{i}", x, x + bd, y + cur, y + cur + bt - 0.0015, z, z + bh, col, m, bevel=0.0015)
        cur += bt + 0.0015


def add_bed(name, x0, x1, y0, y1, z_floor, head_side, col, frame_mat, head_mat, sheet_mat, duvet_mat, throw_mat, pillow_mat, is_queen=True, omit_headboard=False):
    """Build an architectural bed with tailored layered bedding, zero coplanar overlap, and optional custom wainscot headboard."""
    leg_h = 0.13
    frame_z0, frame_z1 = z_floor + leg_h, z_floor + 0.33
    hb_t = 0.085 if (is_queen and not omit_headboard) else (0.010 if omit_headboard else 0.052)
    hb_h = 0.98 if is_queen else 0.58
    m_z0, m_z1 = frame_z1 - 0.03, z_floor + 0.52

    fx0 = (x0 + hb_t) if head_side == "-X" else x0
    fy0 = (y0 + hb_t) if head_side == "-Y" else y0
    add_rbox(f"{name}_Frame", fx0, x1, fy0, y1, frame_z0, frame_z1, col, frame_mat, bevel=0.012, segs=2, smooth=True)

    ins = 0.09
    for tag, lx, ly in (("A", fx0 + ins, fy0 + ins), ("B", x1 - ins, fy0 + ins), ("C", fx0 + ins, y1 - ins), ("D", x1 - ins, y1 - ins)):
        add_tapered_leg(f"{name}_Leg{tag}", (lx, ly, z_floor), (lx, ly, frame_z0 + 0.02), 0.016, 0.024, col, frame_mat, segs=12)

    if head_side == "-X":
        if not omit_headboard:
            add_rbox(f"{name}_Headboard", x0, x0 + hb_t - 0.003, y0 - 0.04, y1 + 0.04, z_floor + 0.04, z_floor + hb_h, col, head_mat, bevel=0.024, segs=3, smooth=True)
        mx0, mx1 = x0 + hb_t + 0.01, x1 - 0.03
        my0, my1 = y0 + 0.03, y1 - 0.03
        add_rbox(f"{name}_Mattress", mx0, mx1, my0, my1, m_z0, m_z1, col, sheet_mat, bevel=0.032, segs=3, smooth=True)
        dx0 = mx0 + (mx1 - mx0) * 0.27
        add_rbox(f"{name}_Duvet", dx0, mx1 + 0.024, my0 - 0.026, my1 + 0.026, m_z1 - 0.09, m_z1 + 0.042, col, duvet_mat, bevel=0.038, segs=3, smooth=True)
        add_rbox(f"{name}_DuvetFold", dx0 - 0.02, dx0 + 0.20, my0 - 0.030, my1 + 0.030, m_z1 - 0.04, m_z1 + 0.054, col, sheet_mat, bevel=0.022, segs=3, smooth=True)
        tx0, tx1 = mx0 + (mx1 - mx0) * 0.68, mx1 + 0.030
        add_rbox(f"{name}_ThrowTop", tx0, tx1, my0 - 0.032, my1 + 0.032, m_z1 + 0.032, m_z1 + 0.058, col, throw_mat, bevel=0.012, segs=3, smooth=True)
        add_rbox(f"{name}_ThrowDropS", tx0 + 0.01, tx1 - 0.01, my0 - 0.036, my0 - 0.010, m_z0 + 0.06, m_z1 + 0.048, col, throw_mat, bevel=0.010, segs=2, smooth=True)
        add_rbox(f"{name}_ThrowDropN", tx0 + 0.01, tx1 - 0.01, my1 + 0.010, my1 + 0.036, m_z0 + 0.06, m_z1 + 0.048, col, throw_mat, bevel=0.010, segs=2, smooth=True)
        add_rbox(f"{name}_ThrowDropF", tx1 - 0.026, tx1 + 0.004, my0 - 0.030, my1 + 0.030, m_z0 + 0.06, m_z1 + 0.048, col, throw_mat, bevel=0.010, segs=2, smooth=True)
        ym = 0.5 * (my0 + my1)
        for tag, py in (("L", ym - 0.36), ("R", ym + 0.36)):
            add_pillow(f"{name}_PilBack_{tag}", (mx0 + 0.16, py, m_z1 + 0.15), (0.16, 0.64, 0.42), (0, -24, 0), col, sheet_mat)
            add_pillow(f"{name}_PilAcc_{tag}",  (mx0 + 0.30, py, m_z1 + 0.11), (0.13, 0.44, 0.32), (0, -28, 0), col, pillow_mat)
    elif head_side == "-Y":
        add_rbox(f"{name}_Headboard", x0, x1, y0, y0 + hb_t - 0.003, z_floor + 0.04, z_floor + hb_h, col, head_mat, bevel=0.014, segs=3, smooth=True)
        mx0, mx1 = x0 + 0.025, x1 - 0.025
        my0, my1 = y0 + hb_t + 0.01, y1 - 0.025
        add_rbox(f"{name}_Mattress", mx0, mx1, my0, my1, m_z0, m_z1, col, sheet_mat, bevel=0.028, segs=3, smooth=True)
        dy0 = my0 + (my1 - my0) * 0.25
        add_rbox(f"{name}_Duvet", mx0 - 0.022, mx1 + 0.022, dy0, my1 + 0.022, m_z1 - 0.09, m_z1 + 0.040, col, duvet_mat, bevel=0.032, segs=3, smooth=True)
        add_rbox(f"{name}_DuvetFold", mx0 - 0.026, mx1 + 0.026, dy0 - 0.015, dy0 + 0.18, m_z1 - 0.04, m_z1 + 0.050, col, sheet_mat, bevel=0.018, segs=3, smooth=True)
        ty0, ty1 = my0 + (my1 - my0) * 0.72, my1 + 0.028
        add_rbox(f"{name}_ThrowTop", mx0 - 0.028, mx1 + 0.028, ty0, ty1, m_z1 + 0.032, m_z1 + 0.056, col, throw_mat, bevel=0.012, segs=3, smooth=True)
        add_rbox(f"{name}_ThrowDropL", mx0 - 0.032, mx0 - 0.008, ty0 + 0.01, ty1 - 0.01, m_z0 + 0.06, m_z1 + 0.046, col, throw_mat, bevel=0.008)
        add_rbox(f"{name}_ThrowDropR", mx1 + 0.008, mx1 + 0.032, ty0 + 0.01, ty1 - 0.01, m_z0 + 0.06, m_z1 + 0.046, col, throw_mat, bevel=0.008)
        xm = 0.5 * (mx0 + mx1)
        add_pillow(f"{name}_PilBack", (xm, my0 + 0.16, m_z1 + 0.14), (0.58, 0.15, 0.36), (22, 0, 0), col, sheet_mat)
        add_pillow(f"{name}_PilAcc",  (xm, my0 + 0.30, m_z1 + 0.10), (0.36, 0.12, 0.28), (26, 0, 0), col, pillow_mat)


def add_sloped_box_x(name, x0, x1, y0, y1, z_bot, z_top_y0, z_top_y1, col, mat, uv_scale=1.0):
    if (x1 - x0) <= 1e-4 or (y1 - y0) <= 1e-4 or max(z_top_y0, z_top_y1) <= z_bot + 1e-4:
        return None
    pts = [(y0, z_bot), (y1, z_bot), (y1, max(z_bot + 0.01, z_top_y1)), (y0, max(z_bot + 0.01, z_top_y0))]
    bm = bmesh.new()
    v0 = [bm.verts.new((x0, p[0], p[1])) for p in pts]
    v1 = [bm.verts.new((x1, p[0], p[1])) for p in pts]
    bm.faces.new(list(reversed(v0)))
    bm.faces.new(v1)
    for i in range(4):
        j = (i + 1) % 4
        bm.faces.new((v0[i], v0[j], v1[j], v1[i]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    col.objects.link(obj)
    obj.data.materials.append(mat)
    if uv_scale is not None:
        _apply_world_uv(obj, uv_scale)
    return obj


def add_sloped_box_y(name, x0, x1, y0, y1, z_bot, z_top_x0, z_top_x1, col, mat, uv_scale=1.0):
    if (x1 - x0) <= 1e-4 or (y1 - y0) <= 1e-4 or max(z_top_x0, z_top_x1) <= z_bot + 1e-4:
        return None
    pts = [(x0, z_bot), (x1, z_bot), (x1, max(z_bot + 0.01, z_top_x1)), (x0, max(z_bot + 0.01, z_top_x0))]
    bm = bmesh.new()
    v0 = [bm.verts.new((p[0], y0, p[1])) for p in pts]
    v1 = [bm.verts.new((p[0], y1, p[1])) for p in pts]
    bm.faces.new(list(reversed(v0)))
    bm.faces.new(v1)
    for i in range(4):
        j = (i + 1) % 4
        bm.faces.new((v0[i], v0[j], v1[j], v1[i]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    col.objects.link(obj)
    obj.data.materials.append(mat)
    if uv_scale is not None:
        _apply_world_uv(obj, uv_scale)
    return obj


def add_cognac_armchair_stool(name, center_xy, z_floor, facing_deg, col, leg_mat, leather_mat):
    """Build a Mondo.lt-inspired distressed Cognac Saddle-Leather shell barstool on slender matte black steel legs."""
    cx, cy = center_xy
    rot_m = Matrix.Rotation(math.radians(facing_deg), 3, "Z")

    def to_w(lx, ly, lz):
        v = rot_m @ Vector((lx, ly, lz))
        return (cx + v.x, cy + v.y, z_floor + lz)

    sh = 0.650
    hw, hd = 0.215, 0.205
    splay = 1.14
    for tag, sx, sy in (("FL", -1, 1), ("FR", 1, 1), ("BL", -1, -1), ("BR", 1, -1)):
        add_tapered_leg(f"{name}_Leg{tag}", to_w(sx * hw * splay, sy * hd * splay, 0.0), to_w(sx * hw * 0.88, sy * hd * 0.88, sh - 0.03), 0.0085, 0.0115, col, leg_mat, segs=12)
    l3i.add_cylinder_segment(f"{name}_FootF", to_w(-hw * 1.04, hd * 1.02, 0.22), to_w(hw * 1.04, hd * 1.02, 0.22), 0.0075, col, leg_mat, segments=12)
    l3i.add_cylinder_segment(f"{name}_FootB", to_w(-hw * 1.04, -hd * 1.02, 0.22), to_w(hw * 1.04, -hd * 1.02, 0.22), 0.0075, col, leg_mat, segments=12)
    l3i.add_cylinder_segment(f"{name}_FootL", to_w(-hw * 1.04, -hd * 1.02, 0.22), to_w(-hw * 1.04, hd * 1.02, 0.22), 0.0075, col, leg_mat, segments=12)
    l3i.add_cylinder_segment(f"{name}_FootR", to_w(hw * 1.04, -hd * 1.02, 0.22), to_w(hw * 1.04, hd * 1.02, 0.22), 0.0075, col, leg_mat, segments=12)

    add_rotated_box(f"{name}_Seat", to_w(0.0, 0.01, sh), (0.44, 0.41, 0.058), (-2, 0, facing_deg), col, leather_mat, bevel=0.022, segs=3, smooth=True)
    add_rotated_box(f"{name}_Back", to_w(0.0, -0.195, sh + 0.145), (0.44, 0.052, 0.245), (12, 0, facing_deg), col, leather_mat, bevel=0.020, segs=3, smooth=True)
    for tag, sx in (("L", -0.205), ("R", 0.205)):
        add_rotated_box(f"{name}_Arm{tag}", to_w(sx, -0.05, sh + 0.105), (0.048, 0.28, 0.115), (4, 0, facing_deg), col, leather_mat, bevel=0.018, segs=3, smooth=True)


def add_plush_boucle_barstool(name, center_xy, z_floor, facing_deg, col, leg_mat, fabric_mat, uv_scale=1.75):
    """Build a soft, curved modern upholstered counter stool (plush oval seat + enveloping horseshoe backrest)
    matching the muted burgundy wool-bouclé sofa on slender matte-black steel legs."""
    cx, cy = center_xy
    rot_m = Matrix.Rotation(math.radians(facing_deg), 3, "Z")

    def to_w(lx, ly, lz):
        v = rot_m @ Vector((lx, ly, lz))
        return (cx + v.x, cy + v.y, z_floor + lz)

    sh = 0.655
    hw, hd = 0.215, 0.205
    splay = 1.14
    # Slender splayed matte-black steel legs + crisp square footrest rail
    for tag, sx, sy in (("FL", -1, 1), ("FR", 1, 1), ("BL", -1, -1), ("BR", 1, -1)):
        add_tapered_leg(
            f"{name}_Leg{tag}", to_w(sx * hw * splay, sy * hd * splay, 0.0),
            to_w(sx * hw * 0.85, sy * hd * 0.85, sh - 0.065), 0.008, 0.011, col, leg_mat, segs=12
        )
    for tag, p0, p1 in (
        ("F", (-hw * 1.04, hd * 1.02, 0.22), (hw * 1.04, hd * 1.02, 0.22)),
        ("B", (-hw * 1.04, -hd * 1.02, 0.22), (hw * 1.04, -hd * 1.02, 0.22)),
        ("L", (-hw * 1.04, -hd * 1.02, 0.22), (-hw * 1.04, hd * 1.02, 0.22)),
        ("R", (hw * 1.04, -hd * 1.02, 0.22), (hw * 1.04, hd * 1.02, 0.22)),
    ):
        l3i.add_cylinder_segment(f"{name}_Foot{tag}", to_w(*p0), to_w(*p1), 0.0072, col, leg_mat, segments=12)

    # Discreet matte-black tubular rear supports cradling the curved backrest
    for tag, sx in (("L", -0.145), ("R", 0.145)):
        l3i.add_tube_curve(f"{name}_BackPost{tag}", [
            to_w(sx, -0.14, sh - 0.06), to_w(sx, -0.205, sh - 0.02), to_w(sx, -0.215, sh + 0.155),
        ], 0.0085, col, leg_mat, bevel_res=5)

    # 1) Plump, softly domed pill-oval upholstered seat cushion (46 x 42 x 8.8 cm)
    bm_s = bmesh.new()
    bmesh.ops.create_icosphere(bm_s, subdivisions=3, radius=1.0)
    for v in bm_s.verts:
        nx, ny, nz = v.co.x, v.co.y, v.co.z
        # Superellipsoid pillow shaping for plush round-edged seat (soft crown top, fuller waist)
        sx_e = (1.0 if nx >= 0 else -1.0) * (abs(nx) ** 0.78)
        sy_e = (1.0 if ny >= 0 else -1.0) * (abs(ny) ** 0.78)
        sz_e = (1.0 if nz >= 0 else -1.0) * (abs(nz) ** 0.68)
        lx = sx_e * 0.232
        ly = sy_e * 0.212 + 0.012
        lz = (sh - 0.022) + sz_e * 0.046
        v.co = Vector(to_w(lx, ly, lz))
    bmesh.ops.recalc_face_normals(bm_s, faces=bm_s.faces)
    m_s = bpy.data.meshes.new(f"{name}_SeatCush")
    bm_s.to_mesh(m_s)
    bm_s.free()
    o_s = bpy.data.objects.new(f"{name}_SeatCush", m_s)
    col.objects.link(o_s)
    o_s.data.materials.append(fabric_mat)
    _apply_world_uv(o_s, uv_scale)
    _set_smooth(o_s)

    # 2) Enveloping curved plump wrap-around horseshoe bolster backrest (seamless organic sweep!)
    n_arc = 28
    n_prof = 16
    bm_b = bmesh.new()
    rings = []
    # Arc sweeps around the back (-Y) from left side (-82 deg) to right side (+82 deg)
    for ia in range(n_arc + 1):
        t = ia / n_arc  # 0..1
        ang = math.radians(-82.0 + 164.0 * t)
        # Soft end-cap taper & gentle height arch (tallest at center back, tapering smoothly into low side arms)
        end_env = math.sin(math.pi * t) ** 0.36
        rad_t = 0.044 * (0.28 + 0.72 * end_env)   # plump cushion thickness (~8.8 cm at center)
        half_h = 0.108 * (0.30 + 0.70 * end_env)  # ~21.6 cm tall at center back, curving gently down at sides
        # Centerline along elliptical horseshoe wrapping behind & alongside the seat
        ca, sa = math.sin(ang), -math.cos(ang)  # ang=0 -> (0, -1) directly behind seat
        cx_a = ca * 0.228
        cy_a = sa * 0.198 + 0.016
        cz_a = sh + 0.148 + 0.012 * math.cos(ang)
        # Outward radial unit vector in XY + subtle 8-degree recline backward
        rx_v, ry_v = ca, sa
        ring = []
        for ip in range(n_prof):
            phi = 2.0 * math.pi * (ip / n_prof)
            # Plump superellipse cross-section
            cp, sp = math.cos(phi), math.sin(phi)
            dr = (1.0 if cp >= 0 else -1.0) * (abs(cp) ** 0.78) * rad_t
            dz = (1.0 if sp >= 0 else -1.0) * (abs(sp) ** 0.78) * half_h
            lx = cx_a + rx_v * (dr + dz * 0.12)
            ly = cy_a + ry_v * (dr + dz * 0.12)
            lz = cz_a + dz
            ring.append(bm_b.verts.new(to_w(lx, ly, lz)))
        rings.append(ring)

    for ia in range(n_arc):
        r0, r1 = rings[ia], rings[ia + 1]
        for ip in range(n_prof):
            ip2 = (ip + 1) % n_prof
            bm_b.faces.new((r0[ip], r1[ip], r1[ip2], r0[ip2]))
    bm_b.faces.new(list(reversed(rings[0])))
    bm_b.faces.new(rings[-1])
    bmesh.ops.recalc_face_normals(bm_b, faces=bm_b.faces)
    m_b = bpy.data.meshes.new(f"{name}_WrapBack")
    bm_b.to_mesh(m_b)
    bm_b.free()
    o_b = bpy.data.objects.new(f"{name}_WrapBack", m_b)
    col.objects.link(o_b)
    o_b.data.materials.append(fabric_mat)
    _apply_world_uv(o_b, uv_scale)
    _set_smooth(o_b)


def add_cognac_lounge_chair(name, center_xy, z_floor, facing_deg, col, wood_mat, leather_mat):
    """Build a free-standing Mid-Century Walnut & Distressed Cognac Saddle-Leather Lounge Chair (insp_034/063)."""
    cx, cy = center_xy
    rot_m = Matrix.Rotation(math.radians(facing_deg), 3, "Z")

    def to_w(lx, ly, lz):
        v = rot_m @ Vector((lx, ly, lz))
        return (cx + v.x, cy + v.y, z_floor + lz)

    hw, hd = 0.34, 0.33
    for tag, sx in (("L", -hw), ("R", hw)):
        add_tapered_leg(f"{name}_LegF{tag}", to_w(sx, hd * 0.94, 0.0), to_w(sx, hd * 0.88, 0.56), 0.015, 0.022, col, wood_mat, segs=12)
        add_tapered_leg(f"{name}_LegB{tag}", to_w(sx, -hd * 1.04, 0.0), to_w(sx, -hd * 0.88, 0.60), 0.015, 0.022, col, wood_mat, segs=12)
        add_rotated_box(f"{name}_Arm{tag}", to_w(sx, 0.0, 0.565), (0.068, 0.68, 0.028), (-2, 0, facing_deg), col, wood_mat, bevel=0.008, smooth=True)
        add_rotated_box(f"{name}_SideRail{tag}", to_w(sx, 0.0, 0.24), (0.028, 0.62, 0.044), (-5, 0, facing_deg), col, wood_mat, bevel=0.004)

    add_rotated_box(f"{name}_SeatDeck", to_w(0.0, 0.0, 0.275), (0.64, 0.62, 0.040), (-6, 0, facing_deg), col, wood_mat, bevel=0.006)
    add_rotated_box(f"{name}_SeatCush", to_w(0.0, 0.03, 0.355), (0.61, 0.61, 0.115), (-6, 0, facing_deg), col, leather_mat, bevel=0.032, segs=3, smooth=True)
    add_rotated_box(f"{name}_BackCush", to_w(0.0, -0.22, 0.575), (0.60, 0.115, 0.38), (18, 0, facing_deg), col, leather_mat, bevel=0.032, segs=3, smooth=True)


def add_architectural_wood_lounge_chair(name, center_xy, z_floor, facing_deg, col, wood_mat, cushion_mat, accent_mat=None):
    """Build a crisp Nordic/Italian sculptural solid-walnut lounge chair (Hans Wegner / Pierre Jeanneret style)
    with exposed A-frame wood arms, slatted wood backrest, and slim tailored firm cushions."""
    cx, cy = center_xy
    rot_m = Matrix.Rotation(math.radians(facing_deg), 3, "Z")

    def to_w(lx, ly, lz):
        v = rot_m @ Vector((lx, ly, lz))
        return (cx + v.x, cy + v.y, z_floor + lz)

    hw = 0.335
    # Exposed sculpted solid-walnut architectural side A-frames, tapered legs & wide paddle armrests
    for tag, sx in (("L", -hw), ("R", hw)):
        # Angled front & rear legs splaying cleanly to floor
        add_tapered_leg(f"{name}_LegF{tag}", to_w(sx, 0.31, 0.0),  to_w(sx, 0.25, 0.545), 0.014, 0.022, col, wood_mat, segs=14)
        add_tapered_leg(f"{name}_LegB{tag}", to_w(sx, -0.35, 0.0), to_w(sx, -0.25, 0.525), 0.014, 0.022, col, wood_mat, segs=14)
        # Sculpted gently sloping walnut paddle armrest cantilevering cleanly past front leg
        add_rotated_box(f"{name}_Arm{tag}", to_w(sx, 0.01, 0.548), (0.064, 0.66, 0.026), (-3.0, 0, facing_deg), col, wood_mat, bevel=0.007, smooth=True)
        # Exposed angled structural seat cradle rail + lower stretcher
        add_rotated_box(f"{name}_Rail{tag}", to_w(sx, -0.01, 0.285), (0.028, 0.60, 0.048), (-9.0, 0, facing_deg), col, wood_mat, bevel=0.004)
        add_rotated_box(f"{name}_BackPost{tag}", to_w(sx * 0.96, -0.295, 0.555), (0.030, 0.042, 0.44), (17.0, 0, facing_deg), col, wood_mat, bevel=0.005)

    # Exposed slatted walnut seat deck + top crest rail + 5 vertical architectural wood back slats
    add_rotated_box(f"{name}_FrontRail", to_w(0.0, 0.26, 0.335), (hw * 1.96, 0.034, 0.044), (-9.0, 0, facing_deg), col, wood_mat, bevel=0.004)
    add_rotated_box(f"{name}_BackRailBot", to_w(0.0, -0.24, 0.265), (hw * 1.96, 0.036, 0.044), (17.0, 0, facing_deg), col, wood_mat, bevel=0.004)
    add_rotated_box(f"{name}_CrestRail", to_w(0.0, -0.355, 0.745), (hw * 1.98, 0.034, 0.056), (17.0, 0, facing_deg), col, wood_mat, bevel=0.006)
    for si in range(5):
        sx_s = -0.22 + si * 0.11
        add_rotated_box(f"{name}_BackSlat_{si+1}", to_w(sx_s, -0.300, 0.515), (0.030, 0.016, 0.46), (17.0, 0, facing_deg), col, wood_mat, bevel=0.003)

    # Crisp, slim, tailored non-fluffy upholstered seat & backrest cushions
    add_rotated_box(f"{name}_SeatCush", to_w(0.0, 0.035, 0.375), (0.615, 0.585, 0.095), (-9.0, 0, facing_deg), col, cushion_mat, bevel=0.018, segs=3, smooth=True)
    add_rotated_box(f"{name}_BackCush", to_w(0.0, -0.215, 0.560), (0.605, 0.088, 0.395), (17.0, 0, facing_deg), col, cushion_mat, bevel=0.018, segs=3, smooth=True)
    if accent_mat is not None:
        # Slim tailored horizontal lumbar cushion tying directly to the burgundy sofa!
        add_pillow(f"{name}_Lumbar", to_w(0.0, -0.105, 0.475), (0.44, 0.105, 0.21), (18.0, 0, facing_deg), col, accent_mat)


def add_carol_moss_ottoman(name, center_xy, z_floor, col, wood_mat, fabric_mat):
    """Build the Carol Home (insp_058/059) 3-legged sculptural dark oak stool/ottoman in Olive-Moss flecked bouclé."""
    cx, cy = center_xy
    add_cylinder(f"{name}_Cushion", (cx, cy), z_floor + 0.295, z_floor + 0.435, 0.235, 0.230, col, fabric_mat, segs=32, bevel_top=0.045)
    add_cylinder(f"{name}_Plinth", (cx, cy), z_floor + 0.255, z_floor + 0.298, 0.215, 0.215, col, wood_mat, segs=28, bevel_top=0.006)
    for ti in range(3):
        ang = math.radians(ti * 120.0 + 30.0)
        lx, ly = cx + math.cos(ang) * 0.155, cy + math.sin(ang) * 0.155
        add_cylinder(f"{name}_Leg{ti+1}", (lx, ly), z_floor, z_floor + 0.265, 0.032, 0.038, col, wood_mat, segs=18)


def add_turned_floor_vessel(name, center_xy, z_floor, height, max_r, col, wood_mat):
    """Build a Carol Home (insp_058) sculptural turned walnut floor vessel / amphora with slender waist & neck."""
    cx, cy = center_xy
    profile = [
        (0.00, 0.44), (0.14, 0.72), (0.36, 0.98), (0.58, 0.94),
        (0.76, 0.62), (0.86, 0.34), (0.96, 0.38), (1.00, 0.42),
    ]
    n_seg = 28
    bm = bmesh.new()
    rings = []
    for zf, rf in profile:
        z = z_floor + zf * height
        r = rf * max_r
        ring = [bm.verts.new((cx + r * math.cos(2 * math.pi * k / n_seg), cy + r * math.sin(2 * math.pi * k / n_seg), z)) for k in range(n_seg)]
        rings.append(ring)
    for ri in range(len(rings) - 1):
        for k in range(n_seg):
            k2 = (k + 1) % n_seg
            bm.faces.new((rings[ri][k], rings[ri][k2], rings[ri + 1][k2], rings[ri + 1][k]))
    bm.faces.new(list(reversed(rings[0])))
    bm.faces.new(rings[-1])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    col.objects.link(obj)
    obj.data.materials.append(wood_mat)
    _apply_world_uv(obj, 1.4)
    _set_smooth(obj)
    return obj


def add_paper_lantern(name, center_xy, z_bot, z_top, radius, z_ceil, col, shade_mat, metal_mat, style="ellipsoid"):
    """
    Build a ribbed Washi / Akari / George Nelson Bubble Pendant with cylindrical [0..1] UVs
    so horizontal bamboo ribs wrap seamlessly around the illuminated shade.
    """
    cx, cy = center_xy
    h = z_top - z_bot
    n_u, n_v = 32, 18
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.verify()
    rings = []
    for iv in range(n_v + 1):
        tv = iv / n_v  # 0 (bottom) -> 1 (top)
        z = z_bot + tv * h
        if style == "saucer":
            prof = math.sin(math.pi * (0.08 + 0.84 * tv)) ** 0.72
        elif style == "cylinder":
            prof = 0.74 + 0.26 * math.sin(math.pi * tv)
        else:  # ellipsoid
            prof = math.sin(math.pi * (0.06 + 0.88 * tv)) ** 0.62
        r = max(0.022, radius * prof)
        ring = []
        for iu in range(n_u):
            ang = 2.0 * math.pi * (iu / n_u)
            ring.append(bm.verts.new((cx + r * math.cos(ang), cy + r * math.sin(ang), z)))
        rings.append((tv, ring))

    for iv in range(n_v):
        tv0, r0 = rings[iv]
        tv1, r1 = rings[iv + 1]
        for iu in range(n_u):
            iu2 = (iu + 1) % n_u
            u0 = iu / n_u
            u1 = (iu + 1) / n_u
            f = bm.faces.new((r0[iu], r0[iu2], r1[iu2], r1[iu]))
            for lp, uv in zip(f.loops, [(u0, tv0), (u1, tv0), (u1, tv1), (u0, tv1)]):
                lp[uv_layer].uv = uv
    bm.faces.new(list(reversed(rings[0][1])))
    bm.faces.new(rings[-1][1])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name + "_Shade")
    bm.to_mesh(mesh)
    bm.free()
    shade_obj = bpy.data.objects.new(name + "_Shade", mesh)
    col.objects.link(shade_obj)
    shade_obj.data.materials.append(shade_mat)
    _set_smooth(shade_obj)

    collar_r = max(0.026, radius * (0.28 if style != "cylinder" else 0.74))
    add_cylinder(f"{name}_CollarTop", (cx, cy), z_top - 0.010, z_top + 0.014, collar_r, collar_r * 0.75, col, metal_mat, segs=20)
    bot_r = min(0.024, collar_r * 0.35)
    add_cylinder(f"{name}_CollarBot", (cx, cy), z_bot - 0.004, z_bot + 0.005, bot_r * 0.8, bot_r, col, shade_mat, segs=18)
    if z_ceil is not None and z_ceil > z_top + 0.04:
        l3i.add_cylinder_segment(f"{name}_Cord", (cx, cy, z_top + 0.012), (cx, cy, z_ceil - 0.015), 0.0032, col, metal_mat, segments=10)
        add_cylinder(f"{name}_Canopy", (cx, cy), z_ceil - 0.020, z_ceil, 0.055, 0.055, col, metal_mat, segs=20)
    return shade_obj


def add_wooden_blinds(name, x0, x1, y_center, z_bot, z_top, col, wood_mat, cord_mat, slat_tilt_deg=24.0, cover_frac=0.60):
    """Build realistic horizontal 50 mm wooden venetian blinds (headrail, tilted slats, bottom rail, ladder cords)."""
    head_h = 0.042
    head_d = 0.054
    z_head0 = z_top - head_h
    add_rbox(f"{name}_Headrail", x0, x1, y_center - head_d * 0.5, y_center + head_d * 0.5, z_head0, z_top, col, wood_mat, bevel=0.002)

    avail_h = max(0.20, z_head0 - z_bot)
    drop_h = avail_h * cover_frac
    z_slat_bot = z_head0 - drop_h

    pitch = 0.044
    slat_d = 0.048
    slat_t = 0.0038
    n_slats = max(2, int(drop_h / pitch))
    tilt = math.radians(slat_tilt_deg)
    cos_t, sin_t = math.cos(tilt), math.sin(tilt)
    hy, hz = slat_d * 0.5, slat_t * 0.5
    sx0, sx1 = x0 + 0.003, x1 - 0.003

    bm = bmesh.new()
    for si in range(n_slats):
        cz = z_head0 - 0.026 - si * pitch
        if cz < z_slat_bot + 0.015:
            break
        corners_yz = [(-hy, -hz), (hy, -hz), (hy, hz), (-hy, hz)]
        rot_yz = [(y_center + cy * cos_t - cz_l * sin_t, cz + cy * sin_t + cz_l * cos_t) for cy, cz_l in corners_yz]
        v0 = bm.verts.new((sx0, rot_yz[0][0], rot_yz[0][1]))
        v1 = bm.verts.new((sx1, rot_yz[0][0], rot_yz[0][1]))
        v2 = bm.verts.new((sx1, rot_yz[1][0], rot_yz[1][1]))
        v3 = bm.verts.new((sx0, rot_yz[1][0], rot_yz[1][1]))
        v4 = bm.verts.new((sx0, rot_yz[2][0], rot_yz[2][1]))
        v5 = bm.verts.new((sx1, rot_yz[2][0], rot_yz[2][1]))
        v6 = bm.verts.new((sx1, rot_yz[3][0], rot_yz[3][1]))
        v7 = bm.verts.new((sx0, rot_yz[3][0], rot_yz[3][1]))
        bm.faces.new((v0, v1, v2, v3))
        bm.faces.new((v4, v5, v6, v7))
        bm.faces.new((v0, v3, v7, v4))
        bm.faces.new((v1, v5, v6, v2))
        bm.faces.new((v3, v2, v6, v7))
        bm.faces.new((v0, v4, v5, v1))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(f"{name}_Slats")
    bm.to_mesh(mesh)
    bm.free()
    slats_obj = bpy.data.objects.new(f"{name}_Slats", mesh)
    col.objects.link(slats_obj)
    slats_obj.data.materials.append(wood_mat)
    _apply_world_uv(slats_obj, 1.2)

    add_rbox(f"{name}_BotRail", sx0, sx1, y_center - 0.025, y_center + 0.025, z_slat_bot - 0.016, z_slat_bot + 0.002, col, wood_mat, bevel=0.002)

    span = x1 - x0
    n_cords = 3 if span > 1.25 else 2
    for ci in range(n_cords):
        frac = (0.16 + 0.68 * (ci / max(1, n_cords - 1)))
        cx = x0 + span * frac
        add_rbox(f"{name}_CordF_{ci+1}", cx - 0.0018, cx + 0.0018, y_center - 0.024, y_center - 0.021, z_slat_bot, z_head0, col, cord_mat, bevel=0.0)
        add_rbox(f"{name}_CordB_{ci+1}", cx - 0.0018, cx + 0.0018, y_center + 0.021, y_center + 0.024, z_slat_bot, z_head0, col, cord_mat, bevel=0.0)


def add_butter_sconce(name, wall_pos, facing_dir, col, chrome_mat, glass_mat):
    """Build the Zara Home (insp_028) Chrome Round Backplate + Butter-Cream Milk-Glass Sphere Wall Sconce."""
    wx, wy, wz = wall_pos
    dx = 1.0 if facing_dir == "+X" else (-1.0 if facing_dir == "-X" else 0.0)
    dy = 1.0 if facing_dir == "+Y" else (-1.0 if facing_dir == "-Y" else 0.0)
    l3i.add_cylinder_segment(f"{name}_Backplate", (wx, wy, wz), (wx + dx * 0.014, wy + dy * 0.014, wz), 0.058, col, chrome_mat, segments=26)
    l3i.add_cylinder_segment(f"{name}_Neck", (wx + dx * 0.012, wy + dy * 0.012, wz), (wx + dx * 0.068, wy + dy * 0.068, wz), 0.018, col, chrome_mat, segments=16)
    l3i.add_sphere(f"{name}_Globe", (wx + dx * 0.135, wy + dy * 0.135, wz), (0.072, 0.072, 0.072), col, glass_mat, u_seg=22, v_seg=14)


def add_collector_club_chair(name, center_xy, z_floor, facing_deg, col, oak_mat, fabric_mat, pillow_mat=None):
    """Build a low-slung Warm Walnut & Creamy Bouclé-Wool Collector's Club Chair (insp_001/063)."""
    cx, cy = center_xy
    rot_m = Matrix.Rotation(math.radians(facing_deg), 3, "Z")

    def to_w(lx, ly, lz):
        v = rot_m @ Vector((lx, ly, lz))
        return (cx + v.x, cy + v.y, z_floor + lz)

    # Exposed solid walnut architectural post-and-paddle-arm frame (H_top = 0.71 m -> spacious under 1.92 m ceiling!)
    for tag, sx in (("L", -0.35), ("R", 0.35)):
        add_rotated_box(f"{name}_LegF{tag}", to_w(sx, 0.28, 0.25), (0.044, 0.048, 0.50), (0, 0, facing_deg), col, oak_mat, bevel=0.006)
        add_rotated_box(f"{name}_LegB{tag}", to_w(sx, -0.30, 0.32), (0.044, 0.048, 0.64), (6, 0, facing_deg), col, oak_mat, bevel=0.006)
        # Wide sculpted solid walnut paddle armrest
        add_rotated_box(f"{name}_OakArm{tag}", to_w(sx, -0.01, 0.51), (0.095, 0.68, 0.032), (0, 0, facing_deg), col, oak_mat, bevel=0.008)
        add_rotated_box(f"{name}_Stretcher{tag}", to_w(sx, -0.01, 0.14), (0.032, 0.58, 0.036), (0, 0, facing_deg), col, oak_mat, bevel=0.004)
    add_rotated_box(f"{name}_SeatDeck", to_w(0.0, 0.0, 0.22), (0.68, 0.62, 0.045), (-3, 0, facing_deg), col, oak_mat, bevel=0.006)
    add_rotated_box(f"{name}_BackRail", to_w(0.0, -0.31, 0.56), (0.68, 0.036, 0.14), (10, 0, facing_deg), col, oak_mat, bevel=0.006)
    # Creamy Textured Bouclé-Wool cushions
    add_rotated_box(f"{name}_SeatCush", to_w(0.0, 0.03, 0.32), (0.63, 0.63, 0.145), (-4, 0, facing_deg), col, fabric_mat, bevel=0.040, segs=3, smooth=True)
    add_rotated_box(f"{name}_BackCush", to_w(0.0, -0.20, 0.53), (0.62, 0.15, 0.36), (16, 0, facing_deg), col, fabric_mat, bevel=0.042, segs=3, smooth=True)
    if pillow_mat is not None:
        add_pillow(f"{name}_Lumbar", to_w(0.05, -0.07, 0.48), (0.36, 0.11, 0.22), (20, 0, facing_deg - 8), col, pillow_mat)


# =============================================================================
# 2. LEVEL 1 — 1ST-FLOOR WC (1:1 FLUSH_WALL_V2 + ELLSWORTH KELLY BOTANICAL A2)
# =============================================================================
def build_l1_wc_interior(mats, cols, geom, add_box):
    col = cols["furn_l1"]
    Z0 = geom["Z_L1"]
    Z_H = 2.140
    Z_SOFFIT = Z_H - 0.195

    x0 = geom["L1_WC_X"] + geom["PART_T"] * 0.5
    x1 = geom["X_MAX"]
    y0 = geom["Y_BACK"]
    y1 = 1.900 - 0.001

    t_w = 0.004
    uv_k = 1.0 / 1.35
    add_box("Furn_WC1_Wall_Back",  x0, x1, y0, y0 + t_w, Z0, Z_H, col, mats["kendo_stone"], uv_scale=uv_k)
    add_box("Furn_WC1_Wall_North", x0, x1, y1 - t_w, y1, Z0, Z_H, col, mats["kendo_stone"], uv_scale=uv_k)
    add_box("Furn_WC1_Wall_East",  x1 - t_w, x1, y0 + t_w, y1 - t_w, Z0, Z_SOFFIT, col, mats["kendo_stone"], uv_scale=uv_k)
    add_box("Furn_WC1_Wall_W_A",   x0, x0 + t_w, y0 + t_w, 0.920, Z0, Z_H, col, mats["kendo_stone"], uv_scale=uv_k)
    add_box("Furn_WC1_Wall_W_B",   x0, x0 + t_w, 1.620, y1 - t_w, Z0, Z_H, col, mats["kendo_stone"], uv_scale=uv_k)
    add_box("Furn_WC1_Wall_W_Hdr", x0, x0 + t_w, 0.920, 1.620, 2.000, Z_H, col, mats["kendo_stone"], uv_scale=uv_k)

    cis_y1 = y0 + 0.240
    add_box("Furn_WC1_CisternWall", x0 + t_w, x1 - t_w, y0 + t_w, cis_y1, Z0, 1.200, col, mats["kendo_stone"], uv_scale=uv_k)
    cab_y1 = cis_y1
    add_box("Furn_WC1_UpCabBody", x0 + t_w, x1 - t_w, y0 + t_w, cab_y1 - 0.022, 1.202, Z_H - 0.004, col, mats["walnut_veneer"])
    cab_w = (x1 - x0 - 2 * t_w) / 3.0
    for di in range(3):
        dx0 = x0 + t_w + di * cab_w + 0.0025
        dx1 = x0 + t_w + (di + 1) * cab_w - 0.0025
        add_rbox(f"Furn_WC1_UpCabDoor_{di+1}", dx0, dx1, cab_y1 - 0.022, cab_y1, 1.204, Z_H - 0.006, col, mats["walnut_veneer"], bevel=0.003, uv_scale=(1.0 / 0.85, 1.0 / 1.15))

    wc_x = 4.62
    l3i.add_sphere("Furn_WC1_Bowl", (wc_x, cis_y1 + 0.27, 0.28), (0.18, 0.27, 0.155), col, mats["ceramic_white"], u_seg=28, v_seg=18)
    add_rbox("Furn_WC1_RearShroud", wc_x - 0.155, wc_x + 0.155, cis_y1, cis_y1 + 0.24, 0.19, 0.39, col, mats["ceramic_white"], bevel=0.035, segs=3, smooth=True)
    l3i.add_cylinder_segment("Furn_WC1_Rim", (wc_x, cis_y1 + 0.28, 0.39), (wc_x, cis_y1 + 0.28, 0.422), 0.18, col, mats["ceramic_white"], segments=32)
    l3i.add_cylinder_segment("Furn_WC1_SeatLid", (wc_x, cis_y1 + 0.28, 0.423), (wc_x, cis_y1 + 0.28, 0.440), 0.182, col, mats["ceramic_white"], segments=32)
    add_rbox("Furn_WC1_FlushPlate", wc_x - 0.11, wc_x + 0.11, cis_y1, cis_y1 + 0.010, 0.88, 1.03, col, mats["brushed_steel"], bevel=0.003)
    add_rbox("Furn_WC1_FlushBtn1",  wc_x - 0.088, wc_x - 0.004, cis_y1 + 0.009, cis_y1 + 0.014, 0.915, 0.995, col, mats["brushed_steel"], bevel=0.002)
    add_rbox("Furn_WC1_FlushBtn2",  wc_x + 0.004, wc_x + 0.088, cis_y1 + 0.009, cis_y1 + 0.014, 0.915, 0.995, col, mats["brushed_steel"], bevel=0.002)
    l3i.add_cylinder_segment("Furn_WC1_BidetMount", (wc_x - 0.29, cis_y1, 0.58), (wc_x - 0.29, cis_y1 + 0.055, 0.58), 0.018, col, mats["brushed_steel"], segments=16)
    l3i.add_cylinder_segment("Furn_WC1_BidetWand",  (wc_x - 0.25, cis_y1 + 0.05, 0.58), (wc_x - 0.25, cis_y1 + 0.05, 0.69), 0.012, col, mats["brushed_steel"], segments=14)
    l3i.add_tube_curve("Furn_WC1_BidetHose", [
        (wc_x - 0.29, cis_y1 + 0.045, 0.57), (wc_x - 0.29, cis_y1 + 0.065, 0.40),
        (wc_x - 0.26, cis_y1 + 0.065, 0.34), (wc_x - 0.25, cis_y1 + 0.052, 0.60),
    ], 0.005, col, mats["black_rubber"], bevel_res=5)

    vx0, vx1 = x1 - 0.360, x1 - t_w
    vy0, vy1 = cis_y1 + 0.002, y1 - t_w
    v_mid = 0.5 * (vy0 + vy1)
    add_box("Furn_WC1_VanityBox", vx0 + 0.025, vx1, vy0 + 0.005, vy1 - 0.005, 0.265, 0.818, col, mats["walnut_veneer"])
    for bi, (by0, by1) in enumerate(((vy0 + 0.002, v_mid - 0.003), (v_mid + 0.003, vy1 - 0.002))):
        add_rbox(f"Furn_WC1_VanDrwB_{bi}", vx0 + 0.005, vx0 + 0.028, by0, by1, 0.260, 0.532, col, mats["walnut_veneer"], bevel=0.003, uv_scale=(1.0 / 0.80, 1.0 / 1.10))
        add_rbox(f"Furn_WC1_VanDrwT_{bi}", vx0 + 0.005, vx0 + 0.028, by0, by1, 0.544, 0.816, col, mats["walnut_veneer"], bevel=0.003, uv_scale=(1.0 / 0.80, 1.0 / 1.10))
    add_rbox("Furn_WC1_StainlessTop", vx0 - 0.015, vx1, vy0, vy1, 0.818, 0.850, col, mats["raw_stainless_plate"], bevel=0.003, uv_scale=1.0 / 1.15)
    add_box("Furn_WC1_VanityLED", vx0 + 0.08, vx0 + 0.11, vy0 + 0.08, vy1 - 0.08, 0.256, 0.262, col, mats["led_warm_glow"])

    sink_y = 0.5 * (v_mid + vy1)
    add_ceramic_basin("Furn_WC1_Basin", vx0 + 0.02, vx1 - 0.04, sink_y - 0.24, sink_y + 0.24, 0.850, 0.958, col, mats["ceramic_white"], mats["brushed_steel"])
    l3i.add_cylinder_segment("Furn_WC1_FaucRosS", (vx1, sink_y, 1.08), (vx1 - 0.010, sink_y, 1.08), 0.024, col, mats["brushed_steel"], segments=18)
    l3i.add_tube_curve("Furn_WC1_FaucSpout", [(vx1, sink_y, 1.08), (vx1 - 0.16, sink_y, 1.08), (vx1 - 0.18, sink_y, 1.06), (vx1 - 0.18, sink_y, 1.035)], 0.009, col, mats["brushed_steel"], bevel_res=6)
    l3i.add_cylinder_segment("Furn_WC1_FaucRosM", (vx1, sink_y - 0.10, 1.08), (vx1 - 0.010, sink_y - 0.10, 1.08), 0.026, col, mats["brushed_steel"], segments=18)
    l3i.add_cylinder_segment("Furn_WC1_FaucMix",  (vx1 - 0.010, sink_y - 0.10, 1.08), (vx1 - 0.058, sink_y - 0.10, 1.08), 0.014, col, mats["brushed_steel"], segments=16)
    for si, sy_off in enumerate((-0.34, -0.43)):
        add_cylinder(f"Furn_WC1_Soap_{si}", (vx0 + 0.16, sink_y + sy_off), 0.850, 0.965, 0.030, 0.030, col, mats["amber_glass"], segs=18, bevel_top=0.004)
        add_cylinder(f"Furn_WC1_SoapCap_{si}", (vx0 + 0.16, sink_y + sy_off), 0.965, 0.995, 0.012, 0.012, col, mats["black_steel"], segs=12)

    add_box("Furn_WC1_Mirror", x1 - t_w - 0.008, x1 - t_w - 0.001, vy0 + 0.004, vy1 - 0.004, 1.202, 1.942, col, mats["mirror"])
    add_box("Furn_WC1_CoveLED", x1 - 0.155, x1 - 0.115, vy0 + 0.015, vy1 - 0.015, 1.940, 1.948, col, mats["led_warm_glow"])
    px, py = x1 - 0.24, 0.88
    l3i.add_cylinder_segment("Furn_WC1_PendCord", (px, py, 1.72), (px, py, Z_H), 0.004, col, mats["black_steel"], segments=10)
    add_cylinder("Furn_WC1_PendCap",  (px, py), 1.65, 1.73, 0.038, 0.038, col, mats["black_steel"], segs=20)
    add_cylinder("Furn_WC1_PendCore", (px, py), 1.44, 1.64, 0.014, 0.014, col, mats["led_warm_glow"], segs=16)
    add_cylinder("Furn_WC1_PendTube", (px, py), 1.38, 1.66, 0.040, 0.040, col, mats["smoked_glass"], segs=24)

    l3i.add_cylinder_segment("Furn_WC1_TPBar", (x0 + t_w, 0.62, 0.66), (x0 + 0.095, 0.62, 0.66), 0.008, col, mats["brushed_steel"], segments=12)
    add_cylinder("Furn_WC1_TPRoll", (x0 + 0.085, 0.62), 0.60, 0.72, 0.052, 0.052, col, mats["ceramic_white"], segs=20)


# =============================================================================
# 3. LEVEL 1 — ENTRY GALLERY, STAIR 1 MILLWORK & ARCHITECTURAL KITCHEN + ISLAND
# =============================================================================
def build_l1_entry_and_kitchen(mats, cols, geom, add_box):
    col = cols["furn_l1"]
    col_west = cols["cut_left"]
    Z0 = geom["Z_L1"]
    Z_LOW = 2.140
    Z_CEIL = 4.187

    # --- A. ENTRY HALLWAY GALLERY (Smoked Alpine Eucalyptus #5E7065 Unified Spine) ---
    # 1) Full-Span Floor-to-Ceiling Backlit Architectural Mirror Wall from Pilaster to Mezzanine Edge (Y = 0.402..3.348)
    #    Divided into 4 equal 73.3 cm vertical panels (3 mm dark hairline seams): Panel 1 (Y = 0.405..1.137) is a concealed
    #    push-to-open hinged mirror door hiding the flush electrical breaker box while keeping the rhythm 100% seamless!
    my0, my1 = 0.402, 3.348
    add_box("Furn_L1_EntryMirrorGlow",   0.002, 0.010, my0 + 0.012, my1 - 0.012, 0.025, 2.126, col_west, mats["led_warm_glow"])
    add_rbox("Furn_L1_EntryMirrorFrame", 0.008, 0.026, my0, my1, 0.014, 2.136, col_west, mats["black_steel"], bevel=0.003)
    n_mp = 4
    m_inner0, m_inner1 = my0 + 0.014, my1 - 0.014
    mp_gap = 0.004
    mp_w = (m_inner1 - m_inner0 - (n_mp - 1) * mp_gap) / n_mp
    for mpi in range(n_mp):
        py0 = m_inner0 + mpi * (mp_w + mp_gap)
        py1 = py0 + mp_w
        add_box(f"Furn_L1_EntryMirrorGlass_{mpi+1}", 0.024, 0.030, py0, py1, 0.028, 2.122, col_west, mats["mirror"])

    # 3) Entryway Open-Corner Console Cabinet + Cantilevered Diffuser Volume (X = 1.304..1.682, Y = 0.100..0.772, Z = 0..2.138)
    #    - Lower handleless magnetic push-to-open double doors (Z = 0.065..0.800) open WIDE on the -X face toward entry door & mirror!
    #    - Tall open wrap-around corner niche (Z = 0.824..1.542 = 71.8 cm tall, >2.4x taller!) open to BOTH -X mirror side & +Y hallway!
    #    - Upper cantilevered walnut diffuser box (Z = 1.542..2.138) wraps the real drywall HVAC bulkhead with matching round walnut diffuser.
    ax0, ax1, ay0, ay1 = 1.304, 1.558, 0.100, 0.772
    ay_sw = 0.240   # Back switch-backing drywall face (Y = 0.100..0.240)
    z_bot_top = 0.800
    z_niche_bot = 0.824
    z_niche_top = 1.542
    uv_alc = (1.0 / 0.85, 1.0 / 1.20)

    # Recessed black-steel plinth (clean flush base with zero gaps)
    add_box("Furn_L1_AlcPlinth", ax0 + 0.018, ax1, ay0, ay1 - 0.018, Z0, 0.065, col, mats["black_steel"])
    add_box("Furn_L1_AlcPlinthBack", ax0, ax0 + 0.018, ay0, ay_sw, Z0, 0.065, col, mats["black_steel"])

    # Back 14 cm walnut stile cladding the real switch-backing bump (Y = 0.100..0.240, flush on -X = 1.304)
    add_rbox("Furn_L1_AlcBackStile", ax0, ax0 + 0.020, ay0, ay_sw + 0.018, 0.065, z_niche_top, col, mats["eucalyptus_matte"], bevel=0.001, uv_scale=uv_alc)

    # Lower handleless push-to-open cabinet (Z = 0.065..0.800, opens WIDE on -X toward entry door & mirror!)
    add_box("Furn_L1_AlcBodyBot", ax0 + 0.024, ax1, ay_sw, ay1 - 0.022, 0.065, z_bot_top, col, mats["eucalyptus_matte"])
    # Dark shadow-gap backing behind handleless door seams so push-to-open reveals read crisply
    add_box("Furn_L1_AlcDoorShadow", ax0 + 0.020, ax0 + 0.024, ay_sw + 0.002, ay1 - 0.002, 0.065, z_bot_top, col, mats["black_steel"])
    # Clean smooth closed +Y end panel facing the hallway (no narrow drawers, no handles!)
    add_rbox("Furn_L1_AlcFrontSideBot", ax0 + 0.022, ax1, ay1 - 0.022, ay1, 0.065, z_bot_top, col, mats["eucalyptus_matte"], bevel=0.002, uv_scale=uv_alc)
    # Two wide handleless magnetic push-to-open doors on the -X face (Y = 0.244..0.772, 2 x 26.2 cm, ZERO handles!)
    d_mid = 0.5 * (ay_sw + 0.004 + ay1)
    for tag, dy0, dy1 in (("L", ay_sw + 0.004, d_mid - 0.002), ("R", d_mid + 0.002, ay1)):
        add_rbox(f"Furn_L1_AlcMagDoor_{tag}", ax0, ax0 + 0.022, dy0, dy1, 0.068, z_bot_top - 0.002, col, mats["eucalyptus_matte"], bevel=0.002, uv_scale=uv_alc)

    # Tall open wrap-around corner niche (Z = 0.824..1.542 = 71.8 cm clear height, OPEN toward -X mirror/door AND +Y hallway!)
    add_rbox("Furn_L1_AlcNicheFloor", ax0, ax1, ay_sw, ay1, z_bot_top, z_niche_bot, col, mats["walnut_veneer"], bevel=0.003)
    add_box("Furn_L1_AlcNicheBack",   ax0 + 0.020, ax1, ay_sw, ay_sw + 0.018, z_niche_bot, z_niche_top, col, mats["walnut_veneer"])
    add_box("Furn_L1_AlcNicheSideR",  ax1 - 0.018, ax1, ay_sw + 0.018, ay1, z_niche_bot, z_niche_top, col, mats["walnut_veneer"])
    add_box("Furn_L1_AlcNicheCeil",   ax0, ax1, ay_sw, ay1, z_niche_top, 1.560, col, mats["walnut_veneer"])
    add_box("Furn_L1_AlcNicheLED",    ax1 - 0.048, ax1 - 0.024, ay_sw + 0.045, ay1 - 0.040, z_niche_top - 0.006, z_niche_top, col, mats["led_warm_glow"])
    # Architectural styling showcasing the tall 72 cm open corner niche
    add_cylinder("Furn_L1_AlcTray", (1.425, 0.61), z_niche_bot, z_niche_bot + 0.026, 0.068, 0.078, col, mats["ceramic_matte"], segs=22)
    add_cylinder("Furn_L1_AlcVase", (1.430, 0.38), z_niche_bot, z_niche_bot + 0.285, 0.058, 0.042, col, mats["ceramic_oxblood"], segs=22, bevel_top=0.008)

    # Upper cantilevered diffuser volume (Z = 1.542..2.138) + continuous closet cheek (X = 1.558..1.682)
    add_rbox("Furn_L1_AlcUpperFront", ax0, ax1, ay1 - 0.022, ay1, z_niche_top, Z_LOW - 0.002, col, mats["eucalyptus_matte"], bevel=0.001, uv_scale=uv_alc)
    add_rbox("Furn_L1_AlcCheekFront", ax1, 1.682, ay1 - 0.022, ay1, Z0, Z_LOW - 0.002, col, mats["eucalyptus_matte"], bevel=0.001, uv_scale=uv_alc)
    add_rbox("Furn_L1_AlcCheekSide", 1.668, 1.682, ay0, ay1 - 0.022, Z0, Z_LOW - 0.002, col, mats["eucalyptus_matte"], bevel=0.001, uv_scale=uv_alc)
    add_panel_with_round_hole(
        "Furn_L1_AlcDiffPanel", ax0, ax0 + 0.018, ay0, ay1, z_niche_top, Z_LOW - 0.002,
        hole_cy=0.44, hole_cz=1.85, hole_r=0.083, col=col, mat=mats["eucalyptus_matte"]
    )

    # 4) Modern Bauhaus Tubular Mirror-Chrome & Jet-Black Leather Entry Bench (Wassily / Barcelona aesthetic!)
    bx0, bx1, by0, by1 = 1.820, 2.920, 1.540, 1.875
    b_cx = 0.5 * (bx0 + bx1)
    r_bt = 0.011
    # Continuous mirror-chrome tubular sled loops on left & right ends + front/back rails + slim lower shoe rails
    for tag, sx in (("L", bx0 + 0.028), ("R", bx1 - 0.028)):
        l3i.add_tube_curve(f"Furn_L1_BenchSled{tag}", [
            (sx, by0 + 0.018, Z0 + 0.012), (sx, by1 - 0.018, Z0 + 0.012),
            (sx, by1 - 0.018, 0.376), (sx, by0 + 0.018, 0.376), (sx, by0 + 0.018, Z0 + 0.012),
        ], r_bt, col, mats["chrome_steel"], bevel_res=6)
    for tag, sy in (("F", by0 + 0.018), ("B", by1 - 0.018)):
        l3i.add_cylinder_segment(f"Furn_L1_BenchTopBar{tag}", (bx0 + 0.028, sy, 0.376), (bx1 - 0.028, sy, 0.376), r_bt, col, mats["chrome_steel"], segments=12)
        l3i.add_cylinder_segment(f"Furn_L1_BenchBotBar{tag}", (bx0 + 0.028, sy, Z0 + 0.012), (bx1 - 0.028, sy, Z0 + 0.012), r_bt, col, mats["chrome_steel"], segments=12)
    # Minimalist dual chrome shoe-shelf tubes hovering cleanly at Z = 0.115
    for si, sy in enumerate((by0 + 0.095, by1 - 0.095)):
        l3i.add_cylinder_segment(f"Furn_L1_BenchShoeRail_{si+1}", (bx0 + 0.028, sy, 0.115), (bx1 - 0.028, sy, 0.115), 0.0085, col, mats["chrome_steel"], segments=10)
    # Taut black saddle-leather support straps spanning under the tufted cushion (echoes Wassily construction!)
    for si in range(4):
        sx_st = bx0 + 0.16 + si * 0.26
        add_rbox(f"Furn_L1_BenchStrap_{si+1}", sx_st - 0.026, sx_st + 0.026, by0 + 0.012, by1 - 0.012, 0.372, 0.390, col, mats["black_leather"], bevel=0.003)
    # Sleek low-profile 3-panel tufted jet-black architectural leather bench cushion
    add_sculpted_module(
        "Furn_L1_BenchCushion", bx0 + 0.012, bx1 - 0.012, by0 + 0.006, by1 - 0.006, 0.386, 0.452,
        col, mats["black_leather"], round_r=0.024, crown=0.012, seam_x=2, seam_y=0, seam_depth=0.008, uv_scale=1.6
    )

    # Framed Modernist Gallery Painting mounted cleanly on the spine wall above the entry bench (facing -Y into hallway!)
    add_framed_art(
        "Furn_L1_BenchArt", (b_cx, 1.898, 1.430), "-Y", 0.94, 0.72, 3,
        col, mats["art_atlas"], mats["black_steel"], frame_w=0.018, depth=0.026
    )
    # Slim minimalist matte-black picture light bar centered above the artwork
    add_rbox("Furn_L1_BenchArtLightMount", b_cx - 0.055, b_cx + 0.055, 1.884, 1.898, 1.835, 1.855, col, mats["black_steel"], bevel=0.002)
    l3i.add_cylinder_segment("Furn_L1_BenchArtLightArm", (b_cx, 1.888, 1.845), (b_cx, 1.760, 1.845), 0.0055, col, mats["black_steel"], segments=10)
    l3i.add_cylinder_segment("Furn_L1_BenchArtLightBar", (b_cx - 0.22, 1.760, 1.845), (b_cx + 0.22, 1.760, 1.845), 0.0085, col, mats["black_steel"], segments=12)
    add_box("Furn_L1_BenchArtLightLED", b_cx - 0.20, b_cx + 0.20, 1.755, 1.765, 1.835, 1.839, col, mats["led_warm_glow"])

    # --- A2. FULL-SLOPE UNDER-STAIR WARDROBE (Y = 3.65..6.15, 4 Sloped Doors Open Toward Island -X!) ---
    # Exact tread-underside slope (clears every Stair 1 tread cleanly with zero clipping!)
    def z_stair1_under(y_val):
        return min(Z_LOW - 0.002, 2.068 - (y_val - 3.330) * 0.70278)

    s1_y0, s1_y1 = 3.650, 6.150
    s1_x0, s1_x1 = 4.520, 5.520
    s1_z0 = z_stair1_under(s1_y0)
    s1_z1 = z_stair1_under(s1_y1)
    uv_w = (1.0 / 0.85, 1.0 / 1.20)

    # Recessed black-steel plinth + solid walnut carcass + dark shadow-gap reveal behind doors
    add_box("Furn_L1_Stair1CabPlinth", s1_x0 + 0.030, s1_x1, s1_y0 + 0.015, s1_y1 - 0.020, Z0, 0.075, col, mats["black_steel"])
    add_sloped_box_x("Furn_L1_Stair1CabBody", s1_x0 + 0.024, s1_x1, s1_y0, s1_y1, 0.075, s1_z0, s1_z1, col, mats["eucalyptus_matte"], uv_scale=uv_w)
    add_sloped_box_x("Furn_L1_Stair1Shadow",  s1_x0 + 0.020, s1_x0 + 0.024, s1_y0 + 0.004, s1_y1 - 0.004, 0.078, s1_z0 - 0.003, max(0.088, s1_z1), col, mats["black_steel"])
    # Smooth closed walnut end gable facing the L-kitchen (-Y at Y = 3.650)
    add_rbox("Furn_L1_Stair1EndGable", s1_x0, s1_x1, s1_y0, s1_y0 + 0.022, 0.075, s1_z0 - 0.003, col, mats["eucalyptus_matte"], bevel=0.002, uv_scale=uv_w)
    # 4 equal 50 cm sloped doors facing the freestanding island (-X, Y = 3.65..5.65, completely clear of the L-sofa!)
    door_edges = [3.650, 4.150, 4.650, 5.150, 5.650]
    for di in range(4):
        dy0 = door_edges[di] + 0.0025
        dy1 = door_edges[di + 1] - 0.0025
        add_sloped_box_x(
            f"Furn_L1_Stair1Door_{di+1}", s1_x0, s1_x0 + 0.020, dy0, dy1,
            0.078, z_stair1_under(dy0) - 0.004, z_stair1_under(dy1) - 0.004,
            col, mats["eucalyptus_matte"], uv_scale=uv_w
        )
    # Seamless closed triangular walnut tail behind sofa (Y = 5.65..6.15) so no door bangs into the sofa
    add_sloped_box_x(
        "Furn_L1_Stair1TailPanel", s1_x0, s1_x0 + 0.020, 5.6525, s1_y1 - 0.002,
        0.078, z_stair1_under(5.6525) - 0.004, max(0.088, z_stair1_under(s1_y1 - 0.002)),
        col, mats["eucalyptus_matte"], uv_scale=uv_w
    )
    # Handleless magnetic push-to-open doors (zero protruding handles; dark shadow-gap reveal behind 5 mm seams)

    # --- B. FLUSH-ALIGNED L-SHAPE KITCHEN (East Wall Furred 40 cm Forward to X = 5.14 -> L-Leg X = 4.52 FLUSH with Under-Stair Wardrobe!) ---
    ky0, ky1 = 2.002, 2.620
    lx0, lx1 = 4.520, 5.140   # 62.0 cm deep L-leg FLUSH at X = 4.520 with under-stair wardrobe (0 cm step/corner!)
    ly0, ly1 = ky1, 3.650     # 103.0 cm L-return from back counter front to under-stair wardrobe gable (Y = 3.650)
    counter_mat = mats["raw_stainless_plate"]
    uv_st = 1.0 / 1.15
    bs_mat = mats["burgundy_tile"]
    uv_bs = (1.0 / 0.64, 1.0 / 0.64)

    # Furred East wall backing behind the pulled-forward L-leg (X = 5.140..5.538, Y = 2.002..3.650, hides ducting & clears stair treads!)
    y_slope_start = 3.235
    add_box("Furn_L1_KitEastFurring_Flat", lx1, 5.538, ky0, y_slope_start, Z0, Z_LOW - 0.002, col, mats["plaster"])
    add_sloped_box_x(
        "Furn_L1_KitEastFurring_Slope", lx1, 5.538, y_slope_start, ly1,
        Z0, Z_LOW - 0.002, z_stair1_under(ly1), col, mats["plaster"]
    )

    # 1) Framed Counter-Depth Bosch 4-Door Stainless Fridge Portal (905 x 610+25 x 1835 mm) + Twin-Door Overhead Cabinet
    fx0, fx1 = 1.474, 2.379
    fy0, fy1 = 2.027, 2.637
    f_mid = 0.5 * (fx0 + fx1)
    add_box("Furn_L1_FridgeFeet",   fx0 + 0.04, fx1 - 0.04, fy0 + 0.04, fy1 - 0.05, Z0, 0.028, col, mats["black_steel"])
    add_rbox("Furn_L1_FridgeBody",  fx0, fx1, fy0, fy1 - 0.055, 0.028, 1.825, col, mats["brushed_steel"], bevel=0.004)
    for tag, dx0, dx1 in (("R", fx0 + 0.002, f_mid - 0.004), ("L", f_mid + 0.004, fx1 - 0.002)):
        add_rbox(f"Furn_L1_FridgeDoorBot_{tag}", dx0, dx1, fy1 - 0.055, fy1, 0.030, 0.712, col, mats["brushed_steel"], bevel=0.004)
        add_rbox(f"Furn_L1_FridgeDoorTop_{tag}", dx0, dx1, fy1 - 0.055, fy1, 0.728, 1.835, col, mats["brushed_steel"], bevel=0.004)
    add_box("Furn_L1_FridgeCenterRecess", f_mid - 0.026, f_mid + 0.026, fy1 - 0.014, fy1 + 0.001, 0.96, 1.66, col, mats["black_steel"])
    add_box("Furn_L1_FridgeMidGap",       fx0 + 0.004, fx1 - 0.004, fy1 - 0.052, fy1 - 0.006, 0.712, 0.728, col, mats["black_steel"])

    # Full-height 60 cm deep walnut portal cheek + twin-door overhead cabinet with center seam aligned to Bosch fridge split!
    fp_y1 = 2.602
    add_rbox("Furn_L1_FridgeCheekPanel", 2.408, 2.430, ky0, fp_y1, Z0, Z_LOW - 0.002, col, mats["cashmere_matte"], bevel=0.002, uv_scale=uv_w)
    add_box("Furn_L1_FridgeUpCarcass",   1.446, 2.408, ky0 + 0.050, fp_y1 - 0.024, 1.860, Z_LOW - 0.002, col, mats["cashmere_matte"])
    add_box("Furn_L1_FridgeUpShadow",    1.448, 2.406, fp_y1 - 0.024, fp_y1 - 0.020, 1.862, Z_LOW - 0.004, col, mats["black_steel"])
    for tag, ux0, ux1 in (("R", 1.446, f_mid - 0.002), ("L", f_mid + 0.002, 2.406)):
        add_rbox(f"Furn_L1_FridgeUpDoor_{tag}", ux0, ux1, fp_y1 - 0.020, fp_y1, 1.860, Z_LOW - 0.002, col, mats["cashmere_matte"], bevel=0.002, uv_scale=uv_w)

    # 2) Back-Wall Lower Base Cabinets (X = 2.430..4.470 = 204.0 cm: 60 cm Drawers + 60 cm DW + 60 cm Sink + 24 cm Corner Pull-Out + 5 cm Corner Filler!)
    bx_start, bx_straight_end = 2.430, 4.470
    sx0, sx1, sy0, sy1 = 3.660, 4.200, 2.130, 2.530  # Undermount brushed-steel sink centered at X = 3.930 (WC side, 32 cm off L-corner!)
    add_box("Furn_L1_KitPlinthBack", bx_start, lx1, ky0, ky1 - 0.055, Z0, 0.085, col, mats["black_steel"])
    # Split lower carcass around sink cutout so the brushed-steel sink basin stays 100% open & hollow!
    add_box("Furn_L1_KitLowCarcassBackW", bx_start, sx0 - 0.002, ky0, ky1 - 0.022, 0.085, 0.870, col, mats["walnut_veneer"])
    add_box("Furn_L1_KitLowCarcassBackE", sx1 + 0.002, lx1, ky0, ky1 - 0.022, 0.085, 0.870, col, mats["walnut_veneer"])
    add_box("Furn_L1_KitLowCarcassSinkBot", sx0 - 0.002, sx1 + 0.002, ky0, ky1 - 0.022, 0.085, 0.742, col, mats["walnut_veneer"])
    add_rbox("Furn_L1_KitCornerFillerBack", bx_straight_end, lx0, ky1 - 0.022, ky1, 0.088, 0.862, col, mats["walnut_veneer"], bevel=0.002, uv_scale=uv_w)
    back_bays = [
        ("Prep",   2.430, 3.030),  # 60 cm 2-Tier Prep Drawers beside fridge (zero plumbing behind drawers!)
        ("DW",     3.030, 3.630),  # 60 cm Integrated Dishwasher between drawers and sink
        ("Sink",   3.630, 4.230),  # 60 cm Undermount Sink (center X = 3.93, 32 cm off L-corner, directly adjacent to L1 WC X = 4.05+!)
        ("Corner", 4.230, 4.470),  # 24 cm Corner Pull-Out (towels/detergents + elbow breathing room off L-leg, sits on L1 WC wall!)
    ]
    for bi, (btag, bx_a, bx_b) in enumerate(back_bays):
        x_a, x_b = bx_a + 0.0025, bx_b - 0.0025
        if btag == "DW":
            add_rbox("Furn_L1_KitDWFront", x_a, x_b, ky1 - 0.022, ky1, 0.088, 0.862, col, mats["walnut_veneer"], bevel=0.003, uv_scale=uv_w)
            add_rbox("Furn_L1_KitDWLip",   x_a + 0.08, x_b - 0.08, ky1, ky1 + 0.012, 0.848, 0.860, col, mats["black_steel"], bevel=0.002)
        elif btag == "Corner":
            add_rbox("Furn_L1_KitCornerPullFront", x_a, x_b, ky1 - 0.022, ky1, 0.088, 0.862, col, mats["walnut_veneer"], bevel=0.003, uv_scale=uv_w)
            add_rbox("Furn_L1_KitCornerPullLip",   x_a + 0.04, x_b - 0.04, ky1, ky1 + 0.012, 0.848, 0.860, col, mats["black_steel"], bevel=0.002)
        else:
            add_rbox(f"Furn_L1_KitDrwB_{bi}", x_a, x_b, ky1 - 0.022, ky1, 0.088, 0.472, col, mats["walnut_veneer"], bevel=0.003, uv_scale=uv_w)
            add_rbox(f"Furn_L1_KitDrwT_{bi}", x_a, x_b, ky1 - 0.022, ky1, 0.482, 0.862, col, mats["walnut_veneer"], bevel=0.003, uv_scale=uv_w)
            add_rbox(f"Furn_L1_KitLipB_{bi}", x_a + 0.08, x_b - 0.08, ky1, ky1 + 0.012, 0.458, 0.470, col, mats["black_steel"], bevel=0.002)
            add_rbox(f"Furn_L1_KitLipT_{bi}", x_a + 0.08, x_b - 0.08, ky1, ky1 + 0.012, 0.848, 0.860, col, mats["black_steel"], bevel=0.002)

    # 2b) Flush L-Return Lower Base Cabinets (X = 4.520..5.140, Y = 2.620..3.650 — 100% FLUSH with Under-Stair Wardrobe X = 4.520!):
    #     18 cm corner clearance/tray pull-out + 60 cm Built-in Oven under Cooktop (Y = 2.80..3.40) + 25 cm spice/oil pull-out (Y = 3.40..3.65)!
    add_box("Furn_L1_KitPlinthL", lx0 + 0.055, lx1, ly0, ly1, Z0, 0.085, col, mats["black_steel"])
    add_box("Furn_L1_KitLowCarcassL", lx0 + 0.022, lx1, ly0, ly1, 0.085, 0.870, col, mats["walnut_veneer"])
    add_rbox("Furn_L1_KitCornerFillerL", lx0, lx0 + 0.022, ly0, 2.670, 0.088, 0.862, col, mats["walnut_veneer"], bevel=0.002, uv_scale=uv_w)
    add_rbox("Furn_L1_KitLTrayFront",    lx0, lx0 + 0.022, 2.673, 2.797, 0.088, 0.862, col, mats["walnut_veneer"], bevel=0.003, uv_scale=uv_w)
    add_rbox("Furn_L1_KitLTrayLip",      lx0 - 0.012, lx0, 2.695, 2.775, 0.848, 0.860, col, mats["black_steel"], bevel=0.002)
    # 60 cm Built-in Black Glass Oven directly underneath Cooktop & Overhead Hood (Y = 2.800..3.400)
    oy0, oy1 = 2.8025, 3.3975
    add_rbox("Furn_L1_KitOvenLowDrw", lx0, lx0 + 0.022, oy0, oy1, 0.088, 0.240, col, mats["walnut_veneer"], bevel=0.003, uv_scale=uv_w)
    add_rbox("Furn_L1_KitOvenLowLip", lx0 - 0.012, lx0, oy0 + 0.08, oy1 - 0.08, 0.226, 0.238, col, mats["black_steel"], bevel=0.002)
    add_box("Furn_L1_KitOvenBody",    lx0 + 0.015, lx1, oy0 + 0.004, oy1 - 0.004, 0.246, 0.860, col, mats["black_steel"])
    add_rbox("Furn_L1_OvenGlass",     lx0 - 0.004, lx0 + 0.018, oy0 + 0.008, oy1 - 0.008, 0.252, 0.852, col, mats["aeg_black_gloss"], bevel=0.004)
    l3i.add_cylinder_segment("Furn_L1_OvenHandle", (lx0 - 0.032, oy0 + 0.06, 0.785), (lx0 - 0.032, oy1 - 0.06, 0.785), 0.009, col, mats["black_steel"], segments=12)
    # 25 cm Oil/Spice Cargo Pull-Out beside Oven (Y = 3.403..3.647, ends FLUSH against under-stair wardrobe!)
    add_rbox("Furn_L1_KitLCargoFront", lx0, lx0 + 0.022, 3.4025, ly1 - 0.003, 0.088, 0.862, col, mats["walnut_veneer"], bevel=0.003, uv_scale=uv_w)
    add_rbox("Furn_L1_KitLCargoLip",   lx0 - 0.012, lx0, 3.445, ly1 - 0.045, 0.848, 0.860, col, mats["black_steel"], bevel=0.002)

    # 3) Continuous L-Shape 30 mm Brushed Stainless Steel Countertop + 3-Sided 64 cm Small Glazed Burgundy Tile Backsplash!
    sx0, sx1, sy0, sy1 = 3.660, 4.200, 2.130, 2.530  # Undermount brushed-steel sink centered at X = 3.930 (WC side, 32 cm off L-corner!)
    add_rbox("Furn_L1_KitCounterW", bx_start, sx0, ky0, ky1 + 0.015, 0.870, 0.900, col, counter_mat, bevel=0.002, uv_scale=uv_st)
    add_rbox("Furn_L1_KitCounterE", sx1, lx1, ky0, ky1 + 0.015, 0.870, 0.900, col, counter_mat, bevel=0.002, uv_scale=uv_st)
    add_rbox("Furn_L1_KitCounterB", sx0, sx1, ky0, sy0, 0.870, 0.900, col, counter_mat, bevel=0.002, uv_scale=uv_st)
    add_rbox("Furn_L1_KitCounterF", sx0, sx1, sy1, ky1 + 0.015, 0.870, 0.900, col, counter_mat, bevel=0.002, uv_scale=uv_st)
    add_rbox("Furn_L1_KitCounterL", lx0 - 0.015, lx1, ky1 + 0.015, ly1, 0.870, 0.900, col, counter_mat, bevel=0.002, uv_scale=uv_st)

    # 3-sided 8 mm glazed burgundy tile backsplash (8x8 cm square tiles, exact 8 full rows over Z = 0.900..1.540 = 64 cm!)
    z_up_bot = 1.540
    bs_t = 0.008
    bs_orig = (bx_start, ky0, 0.900)
    add_box("Furn_L1_KitBacksplashBack",  bx_start, lx1, ky0, ky0 + bs_t, 0.900, z_up_bot, col, bs_mat, uv_scale=uv_bs, uv_origin=bs_orig)
    add_box("Furn_L1_KitBacksplashEast",  lx1 - bs_t, lx1, ky0 + bs_t, ly1, 0.900, z_up_bot, col, bs_mat, uv_scale=uv_bs, uv_origin=bs_orig)
    add_box("Furn_L1_KitBacksplashGable", lx0, lx1 - bs_t, ly1 - bs_t, ly1, 0.900, z_up_bot, col, bs_mat, uv_scale=uv_bs, uv_origin=bs_orig)

    # 3b) Continuous L-Wrapped Handleless Upper Cabinet Band (Back Wall 4 x 59 cm + Extended L-Leg All the Way to Wardrobe with Built-in Hood!)
    uy1 = 2.352
    lux0 = lx1 - 0.350  # 4.790 (35 cm deep L-leg upper cabinet matching back-wall upper depth, recessed 27 cm from flush X = 4.520 plane!)
    n_up = 4
    up_w = (lux0 - bx_start) / n_up  # 4 x 59.0 cm clean symmetrical back doors meeting L-leg corner cleanly
    add_box("Furn_L1_KitUpCarcassBack", bx_start, lx1, ky0, uy1 - 0.024, z_up_bot, Z_LOW - 0.002, col, mats["cashmere_matte"])
    add_box("Furn_L1_KitUpShadowBack",  bx_start + 0.002, lux0 - 0.002, uy1 - 0.024, uy1 - 0.020, z_up_bot + 0.002, Z_LOW - 0.004, col, mats["black_steel"])
    for i in range(n_up):
        x_a = bx_start + i * up_w + 0.002
        x_b = (lux0 - 0.002 if i == n_up - 1 else bx_start + (i + 1) * up_w - 0.002)
        add_rbox(f"Furn_L1_KitUpDoor_{i}", x_a, x_b, uy1 - 0.020, uy1, z_up_bot, Z_LOW - 0.002, col, mats["cashmere_matte"], bevel=0.002, uv_scale=uv_w)

    # Extended L-Leg Upper Cabinet along Pulled-Forward Wall (X = 4.790..5.140, Y = 2.352..3.650) with Built-in Cooker Hood Over Cooktop!
    add_box("Furn_L1_KitUpCarcassL_Flat", lux0 + 0.024, lx1, uy1 - 0.024, y_slope_start, z_up_bot, Z_LOW - 0.002, col, mats["cashmere_matte"])
    add_sloped_box_x(
        "Furn_L1_KitUpCarcassL_Slope", lux0 + 0.024, lx1, y_slope_start, ly1,
        z_up_bot, Z_LOW - 0.002, z_stair1_under(ly1), col, mats["cashmere_matte"], uv_scale=uv_w
    )
    add_box("Furn_L1_KitUpShadowL_Flat", lux0 + 0.020, lux0 + 0.024, uy1 + 0.002, y_slope_start, z_up_bot + 0.002, Z_LOW - 0.004, col, mats["black_steel"])
    add_sloped_box_x(
        "Furn_L1_KitUpShadowL_Slope", lux0 + 0.020, lux0 + 0.024, y_slope_start, ly1 - 0.004,
        z_up_bot + 0.002, Z_LOW - 0.004, z_stair1_under(ly1) - 0.004, col, mats["black_steel"]
    )
    # 3 crisp handleless L-upper doors: 2 pure rectangles under mezzanine + 1 sloped trapezoid meeting the wardrobe flush at Y = 3.650!
    l_up_edges = [uy1, 2.800, y_slope_start, ly1]
    for li in range(3):
        dy0 = l_up_edges[li] + (0.000 if li == 0 else 0.002)
        dy1 = l_up_edges[li + 1] - 0.002
        if li < 2:
            add_rbox(f"Furn_L1_KitUpLDoor_{li}", lux0, lux0 + 0.020, dy0, dy1, z_up_bot, Z_LOW - 0.002, col, mats["cashmere_matte"], bevel=0.002, uv_scale=uv_w)
        else:
            add_sloped_box_x(
                f"Furn_L1_KitUpLDoor_{li}", lux0, lux0 + 0.020, dy0, dy1,
                z_up_bot, z_stair1_under(dy0), z_stair1_under(dy1), col, mats["cashmere_matte"], uv_scale=uv_w
            )
    # Recessed built-in 60 cm cooker hood flush in underside of L-upper cabinet directly over cooktop (Y = 2.80..3.40) + L-LED strip!
    add_box("Furn_L1_KitHoodFrame",  lux0 + 0.04, lx1 - 0.05, 2.81, 3.39, z_up_bot - 0.005, z_up_bot + 0.001, col, mats["brushed_steel"])
    add_box("Furn_L1_KitHoodFilter", lux0 + 0.07, lx1 - 0.08, 2.85, 3.35, z_up_bot - 0.007, z_up_bot - 0.004, col, mats["black_steel"])
    add_box("Furn_L1_KitUnderLED_Back", bx_start + 0.03, lx1 - 0.06, ky0 + 0.045, ky0 + 0.068, z_up_bot - 0.005, z_up_bot + 0.001, col, mats["led_warm_glow"])
    add_box("Furn_L1_KitUnderLED_L",    lx1 - 0.068, lx1 - 0.045, ky0 + 0.068, ly1 - 0.03, z_up_bot - 0.005, z_up_bot + 0.001, col, mats["led_warm_glow"])

    # 4) Brushed-Steel Sink (Back Wall Left/WC Side, X = 3.66..4.20) + Flush 60 cm Induction Cooktop on L-Leg (X = 4.57..5.07, Y = 2.80..3.40) + Styling
    st = 0.014
    for tag, bx0, bx1, by0, by1, bz0, bz1 in (
        ("Bot", sx0, sx1, sy0, sy1, 0.745, 0.765),
        ("W",   sx0, sx0 + st, sy0, sy1, 0.765, 0.896),
        ("E",   sx1 - st, sx1, sy0, sy1, 0.765, 0.896),
        ("B",   sx0 + st, sx1 - st, sy0, sy0 + st, 0.765, 0.896),
        ("F",   sx0 + st, sx1 - st, sy1 - st, sy1, 0.765, 0.896),
    ):
        add_box(f"Furn_L1_KitSink{tag}", bx0, bx1, by0, by1, bz0, bz1, col, mats["brushed_steel"])
    sink_cx = 0.5 * (sx0 + sx1)
    l3i.add_tube_curve("Furn_L1_KitFaucet", [
        (sink_cx, 2.07, 0.900), (sink_cx, 2.07, 1.23), (sink_cx, 2.14, 1.31), (sink_cx, 2.26, 1.30), (sink_cx, 2.30, 1.21)
    ], 0.012, col, mats["chrome_steel"], bevel_res=8)
    # Clean flush 60 cm Black-Glass Induction Cooktop directly underneath the built-in L-upper cooker hood (Y = 2.80..3.40)
    add_rbox("Furn_L1_KitCooktop", lx0 + 0.052, lx1 - 0.068, 2.800, 3.400, 0.899, 0.906, col, mats["aeg_black_gloss"], bevel=0.003)
    # Corner Espresso station + leaning walnut cutting board on prep zone + ceramic canisters
    add_rbox("Furn_L1_Espresso", 4.74, 5.02, 2.10, 2.40, 0.900, 1.22, col, mats["chrome_steel"], bevel=0.012)
    add_rotated_box("Furn_L1_CutBoard", (3.20, 2.08, 1.08), (0.30, 0.020, 0.36), (10.0, 0.0, 0.0), col, mats["walnut_veneer"], bevel=0.005)
    add_cylinder("Furn_L1_KitJar1", (2.66, 2.15), 0.900, 1.08, 0.052, 0.046, col, mats["ceramic_oxblood"], segs=18)
    add_cylinder("Furn_L1_KitJar2", (2.77, 2.14), 0.900, 1.03, 0.044, 0.040, col, mats["ceramic_matte"], segs=18)

    # --- C. FREESTANDING DOUBLE-WATERFALL BRUSHED STAINLESS STEEL ISLAND (194 x 90 cm, X = 1.58..3.52, Y = 3.70..4.60) + 3 BARSTOOLS ---
    #        Leaves a crisp 100 cm clear aisle to the unified flush East elevation (L-leg + under-stair wardrobe at X = 4.52)!
    ix0, ix1 = 1.580, 3.520
    iy0, iy1 = 3.700, 4.600
    wf_t = 0.050
    add_box("Furn_L1_IslPlinth", ix0 + wf_t, ix1 - wf_t, iy0 + 0.040, iy1 - 0.300, Z0, 0.082, col, mats["black_steel"])
    add_box("Furn_L1_IslBody",   ix0 + wf_t, ix1 - wf_t, iy0 + 0.022, iy1 - 0.280, 0.082, 0.850, col, mats["walnut_veneer"], uv_scale=(1.0 / 0.90, 1.0 / 0.90))
    n_isl_bays = 3
    ib_w = ((ix1 - wf_t) - (ix0 + wf_t)) / n_isl_bays
    for bi in range(n_isl_bays):
        bx_a = ix0 + wf_t + bi * ib_w + 0.0025
        bx_b = ix0 + wf_t + (bi + 1) * ib_w - 0.0025
        add_rbox(f"Furn_L1_IslDrwB_{bi}", bx_a, bx_b, iy0, iy0 + 0.022, 0.086, 0.464, col, mats["walnut_veneer"], bevel=0.003, uv_scale=uv_w)
        add_rbox(f"Furn_L1_IslDrwT_{bi}", bx_a, bx_b, iy0, iy0 + 0.022, 0.474, 0.844, col, mats["walnut_veneer"], bevel=0.003, uv_scale=uv_w)
        add_rbox(f"Furn_L1_IslLipB_{bi}", bx_a + 0.08, bx_b - 0.08, iy0 - 0.012, iy0, 0.450, 0.462, col, mats["black_steel"], bevel=0.002)
        add_rbox(f"Furn_L1_IslLipT_{bi}", bx_a + 0.08, bx_b - 0.08, iy0 - 0.012, iy0, 0.830, 0.842, col, mats["black_steel"], bevel=0.002)
    n_ribs = 34
    rx_span = (ix1 - wf_t - 0.008) - (ix0 + wf_t + 0.008)
    for ri in range(n_ribs):
        rx = ix0 + wf_t + 0.008 + (ri + 0.5) * (rx_span / n_ribs)
        add_box(f"Furn_L1_IslRib_{ri}", rx - 0.011, rx + 0.011, iy1 - 0.282, iy1 - 0.266, 0.086, 0.848, col, mats["walnut_veneer"])
    add_rbox("Furn_L1_IslTop",   ix0, ix1, iy0, iy1, 0.850, 0.902, col, counter_mat, bevel=0.004, uv_scale=uv_st)
    add_rbox("Furn_L1_IslSideW", ix0, ix0 + wf_t, iy0, iy1, Z0, 0.854, col, counter_mat, bevel=0.003, uv_scale=uv_st)
    add_rbox("Furn_L1_IslSideE", ix1 - wf_t, ix1, iy0, iy1, Z0, 0.854, col, counter_mat, bevel=0.003, uv_scale=uv_st)
    isl_cx = 0.5 * (ix0 + ix1)
    add_cylinder("Furn_L1_IslBowl", (isl_cx, 4.12), 0.902, 0.986, 0.088, 0.175, col, mats["ceramic_matte"], segs=28, bevel_top=0.010)

    # 3 Soft Curved Upholstered Counter Stools in Muted Burgundy Wool-Bouclé matching the L1 Sofa (61 cm pitch)
    for si, sx in enumerate((1.94, 2.55, 3.16)):
        add_plush_boucle_barstool(f"Furn_L1_Stool_{si+1}", (sx, 4.68), Z0, 180.0, col, mats["black_steel"], mats["burgundy_sofa"])

    # Staggered 3-Shape Sculptural Akari / Washi Rice-Paper Lantern Cluster suspended over freestanding island
    add_paper_lantern("Furn_L1_IslLanternSaucer",    (1.96, 4.24), 2.00, 2.22, 0.28,  Z_CEIL, col, mats["paper_lantern"], mats["black_steel"], style="saucer")
    add_paper_lantern("Furn_L1_IslLanternCylinder",  (2.56, 4.02), 2.18, 2.62, 0.165, Z_CEIL, col, mats["paper_lantern"], mats["black_steel"], style="cylinder")
    add_paper_lantern("Furn_L1_IslLanternEllipsoid", (3.10, 4.22), 1.92, 2.28, 0.21,  Z_CEIL, col, mats["paper_lantern"], mats["black_steel"], style="ellipsoid")


# =============================================================================
# 4. LEVEL 1 — DOUBLE-HEIGHT LIVING ROOM & 3.34m CHARLOTTE PERRIAND / BAUHAUS LIBRARY
# =============================================================================
def build_l1_living_room(mats, cols, geom, add_box):
    col = cols["furn_l1"]
    col_west = cols["cut_left"]
    Z0 = geom["Z_L1"]
    Z_HVAC = 3.340
    Z_CEIL = 4.187

    # 1) No rug in living room per user request.

    # 2) West wall (X = 0..0.46, Y = 4.95..8.24) intentionally left clean and empty per user request.

    # 3) HERO SOFA: Ultra-Modern Low-Slung Architectural Modular L-Sofa (Tufty-Time / Camaleonda Silhouette)
    #    Deep muted smoky-burgundy wool-bouclé, floating shadow-gap base, plump quilted modules, open South chaise!
    sofa_mat = mats["burgundy_sofa"]
    uv_sf = 1.75
    # Hidden recessed matte-black shadow glides (sofa floats cleanly 3.2 cm above microcement floor)
    add_box("Furn_L1_SofaGlideM", 2.95, 3.84, 5.75, 8.15, Z0, 0.034, col, mats["black_steel"])
    add_box("Furn_L1_SofaGlideC", 2.11, 2.95, 5.75, 6.42, Z0, 0.034, col, mats["black_steel"])

    # 3 Deep Monolithic Quilted Main Seat Modules (X = 2.86..3.63, Y = 5.66..8.24, Z = 0.032..0.415)
    mod_ys = [(5.660, 6.510), (6.525, 7.375), (7.390, 8.240)]
    for mi, (my0, my1) in enumerate(mod_ys):
        add_sculpted_module(
            f"Furn_L1_SofaSeatMod_{mi+1}", 2.860, 3.635, my0, my1, 0.032, 0.415,
            col, sofa_mat, round_r=0.072, crown=0.022, seam_x=1, seam_y=1, seam_depth=0.015, uv_scale=uv_sf
        )
    # Open Sculptural South Chaise / Ottoman Module (X = 2.02..2.845, Y = 5.66..6.51, open toward kitchen!)
    add_sculpted_module(
        "Furn_L1_SofaChaiseMod", 2.020, 2.845, 5.660, 6.510, 0.032, 0.415,
        col, sofa_mat, round_r=0.072, crown=0.022, seam_x=1, seam_y=1, seam_depth=0.015, uv_scale=uv_sf
    )

    # 3 Low Chunky Monolithic Backrest Modules aligned seamlessly with seat bays (X = 3.61..3.93, Z = 0.032..0.685)
    for bi, (my0, my1) in enumerate(mod_ys):
        add_sculpted_module(
            f"Furn_L1_SofaBackMod_{bi+1}", 3.610, 3.935, my0, my1, 0.032, 0.685,
            col, sofa_mat, round_r=0.078, crown=0.018, seam_y=1, seam_z=1, seam_depth=0.012, uv_scale=uv_sf
        )
    # Low Wide Sculptural North Armrest Module (Y = 7.93..8.24, Z = 0.032..0.565, leaves South chaise open!)
    add_sculpted_module(
        "Furn_L1_SofaArmN", 2.860, 3.630, 7.925, 8.240, 0.032, 0.565,
        col, sofa_mat, round_r=0.075, crown=0.016, seam_x=1, seam_depth=0.011, uv_scale=uv_sf
    )

    # Soft Relaxed Architectural Back Cushions + Cylindrical Chaise Bolster + 2 Minimalist Tonal Pillows
    for bi, by in enumerate((6.09, 6.95, 7.64)):
        add_pillow(f"Furn_L1_SofaBkCush_{bi+1}", (3.47, by, 0.585), (0.21, 0.72, 0.37), (0, 14, 0), col, sofa_mat)
    # Sculpted cylindrical bolster resting along the open South chaise edge
    l3i.add_cylinder_segment("Furn_L1_SofaBolsterS", (2.82, 5.83, 0.495), (3.42, 5.83, 0.495), 0.088, col, sofa_mat, segments=24)
    # Restrained gallery accent cushions (warm oatmeal bouclé + raw natural linen)
    add_pillow("Furn_L1_PillOatmeal", (3.32, 7.72, 0.555), (0.15, 0.44, 0.40), (-10, 20, 18), col, mats["boucle_oatmeal"])
    add_pillow("Furn_L1_PillLinen",   (3.35, 6.92, 0.535), (0.14, 0.46, 0.31), (4, 18, -10),  col, mats["linen_white"])

    # 4) Tubular Chrome & Smoked-Glass Coffee Table (shifted clear of South chaise!)
    tx0, tx1, ty0, ty1, tz_top = 1.66, 2.48, 6.84, 7.70, 0.335
    r_ct = 0.012
    for tag, sx in (("W", tx0 + 0.02), ("E", tx1 - 0.02)):
        l3i.add_tube_curve(f"Furn_L1_CTabFrame{tag}", [
            (sx, ty0 + 0.02, Z0 + 0.026), (sx, ty1 - 0.02, Z0 + 0.026),
            (sx, ty1 - 0.02, tz_top - 0.014), (sx, ty0 + 0.02, tz_top - 0.014), (sx, ty0 + 0.02, Z0 + 0.026),
        ], r_ct, col, mats["chrome_steel"], bevel_res=6)
    for tag, sy in (("S", ty0 + 0.02), ("N", ty1 - 0.02)):
        l3i.add_cylinder_segment(f"Furn_L1_CTabCrossTop{tag}", (tx0 + 0.02, sy, tz_top - 0.014), (tx1 - 0.02, sy, tz_top - 0.014), r_ct, col, mats["chrome_steel"], segments=12)
        l3i.add_cylinder_segment(f"Furn_L1_CTabCrossBot{tag}", (tx0 + 0.02, sy, Z0 + 0.026), (tx1 - 0.02, sy, Z0 + 0.026), r_ct, col, mats["chrome_steel"], segments=12)
    add_rbox("Furn_L1_CTabGlassTop", tx0, tx1, ty0, ty1, tz_top - 0.004, tz_top + 0.012, col, mats["smoked_glass"], bevel=0.003)
    add_rotated_box("Furn_L1_CTBook1", (1.94, 7.30, tz_top + 0.028), (0.32, 0.24, 0.032), (0, 0, 8),  col, mats["book_charcoal"], bevel=0.002)
    add_rotated_box("Furn_L1_CTBook2", (1.95, 7.29, tz_top + 0.058), (0.27, 0.21, 0.026), (0, 0, -4), col, mats["book_sand"], bevel=0.002)
    add_cylinder("Furn_L1_CTBowl", (2.20, 7.10), tz_top + 0.012, tz_top + 0.084, 0.068, 0.125, col, mats["ceramic_matte"], segs=26, bevel_top=0.008)

    # 4b) Sculptural Exposed Solid-Walnut Architectural Lounge Chair (Nordic/Italian wood-frame accent chair!)
    #     Placed in NW daylight corner angled toward coffee table & burgundy sofa, slim tailored cushions (non-fluffy).
    add_architectural_wood_lounge_chair(
        "Furn_L1_WoodLoungeChair", (1.12, 7.65), Z0, -121.0,
        col, mats["walnut_veneer"], mats["boucle_oatmeal"], accent_mat=mats["burgundy_sofa"]
    )

    # 5) Wooden Venetian Blinds mounted right against the double-height window (3 bays matching window mullions)
    w_span = geom["WIN_X1"] - geom["WIN_X0"]
    m1 = geom["WIN_X0"] + w_span / 3.0
    m2 = geom["WIN_X0"] + 2.0 * w_span / 3.0
    for bi, (bx0, bx1) in enumerate((
        (geom["WIN_X0"] + 0.012, m1 - 0.012),
        (m1 + 0.012, m2 - 0.012),
        (m2 + 0.012, geom["WIN_X1"] - 0.012),
    )):
        add_wooden_blinds(
            f"Furn_L1_Blinds_{bi+1}", bx0, bx1, 8.985, 0.695, 4.020,
            col, mats["walnut_veneer"], mats["black_steel"],
            slat_tilt_deg=24.0, cover_frac=0.58
        )


# =============================================================================
# 5. LEVEL 2 — MEZZANINE ATELIER & COLLECTOR'S LOUNGE (Z = 2.30..4.215 m)
# =============================================================================
def build_l2_mezzanine_lounge_and_desk(mats, cols, geom, add_box):
    col = cols["furn_l2"]
    col_west = cols["cut_left"]
    Z2 = 2.300
    Z_HVAC = 3.340
    Z_CEIL = 4.215

    # --- A. 6-DOOR BUILT-IN CABINET UNDER STAIR 2 (cleanly clears closed black stair risers!) ---
    def z_stair2_under(x_val):
        return min(Z_CEIL, 2.240 + (4.120 - x_val) * 0.66475)

    s2_x0, s2_x1 = 0.555, 3.680
    add_box("Furn_L2_Stair2CornerFill", 0.004, 0.555, 0.165, 1.102, Z2, Z_CEIL, col, mats["eucalyptus_matte"])
    add_box("Furn_L2_Stair2CabPlinth", s2_x0, s2_x1, 0.165, 1.065, Z2, Z2 + 0.065, col, mats["black_steel"])
    add_sloped_box_y("Furn_L2_Stair2CabBody", s2_x0, s2_x1, 0.165, 1.076, Z2 + 0.065, z_stair2_under(s2_x0), z_stair2_under(s2_x1), col, mats["eucalyptus_matte"])
    add_sloped_box_y("Furn_L2_Stair2Shadow",  s2_x0 + 0.004, s2_x1 - 0.004, 1.076, 1.080, Z2 + 0.068, z_stair2_under(s2_x0) - 0.003, z_stair2_under(s2_x1) - 0.003, col, mats["black_steel"])
    n_s2_doors = 6
    s2_dw = (s2_x1 - s2_x0) / n_s2_doors
    # Handleless magnetic push-to-open sloped doors (zero protruding handles; dark shadow-gap reveal behind 5 mm seams)
    for i in range(n_s2_doors):
        xa = s2_x0 + i * s2_dw + 0.0025
        xb = s2_x0 + (i + 1) * s2_dw - 0.0025
        za, zb = z_stair2_under(xa), z_stair2_under(xb)
        add_sloped_box_y(f"Furn_L2_Stair2Door_{i+1}", xa, xb, 1.080, 1.102, Z2 + 0.068, za, zb, col, mats["eucalyptus_matte"])

    # --- B. BUILT-IN UNDER-HVAC STORAGE WALL (Handleless Magnetic Push-to-Open Lower Doors + Full-Height Upper Panels) ---
    add_box("Furn_L2_HvacCabPlinth", 0.004, 0.533, 1.102, 3.290, Z2, Z2 + 0.065, col, mats["black_steel"])
    add_box("Furn_L2_HvacCabCore",   0.004, 0.547, 1.102, 3.290, Z2 + 0.065, Z_HVAC - 0.002, col, mats["eucalyptus_matte"])
    add_box("Furn_L2_HvacShadow",    0.547, 0.551, 1.106, 3.286, Z2 + 0.068, Z_HVAC - 0.004, col, mats["black_steel"])
    n_hvac_doors = 4
    hdw = (3.290 - 1.102) / n_hvac_doors
    for hi in range(n_hvac_doors):
        hya = 1.102 + hi * hdw + 0.0025
        hyb = 1.102 + (hi + 1) * hdw - 0.0025
        add_rbox(f"Furn_L2_HvacDoor_{hi+1}", 0.551, 0.573, hya, hyb, Z2 + 0.068, Z_HVAC - 0.003, col, mats["eucalyptus_matte"], bevel=0.002)
        add_rbox(f"Furn_L2_HvacUpperPanel_{hi+1}", 0.555, 0.573, hya, hyb, Z_HVAC + 0.002, Z_CEIL - 0.002, col, mats["eucalyptus_matte"], bevel=0.002)

    # --- C. SCULPTURAL CHARRED BLACK WOOD (SHOU SUGI BAN) & BRUSHED STAINLESS STEEL PLATE DESK (150 x 75 cm) ---
    #     Parallel to West storage wall (facing +X toward lounge): 93 cm behind desk for chair + West doors, 60 cm corridor along Stair 2!
    z_desk = Z2 + 0.745  # 3.045 m
    dx0, dx1 = 1.500, 2.250
    dy0, dy1 = 1.780, 3.280
    ym_desk = 0.5 * (dy0 + dy1)  # 2.53 m

    # 1) Thick 52 mm Solid Live-Edge Charred Black Wood Slab (flat usable top, subtle organic hand-hewn long edges along Y!)
    slab_t = 0.052
    z_slab0, z_slab1 = z_desk - slab_t, z_desk
    z_mid = z_slab1 - 0.023
    n_seg = 28
    bm_slab = bmesh.new()
    uv_slab = bm_slab.loops.layers.uv.verify()
    rings = []
    for i in range(n_seg + 1):
        t = i / n_seg
        yi = dy0 + (dy1 - dy0) * t
        w0 = 0.008 * math.sin(t * 2.1 * math.pi + 0.4) + 0.0045 * math.sin(t * 5.7 * math.pi + 1.2) + 0.0025 * math.sin(t * 11.3 * math.pi)
        w1 = 0.009 * math.sin(t * 1.9 * math.pi + 2.1) + 0.0045 * math.sin(t * 6.3 * math.pi + 0.5) + 0.0025 * math.sin(t * 12.1 * math.pi + 1.8)
        x0_t = dx0 + w0
        x1_t = dx1 + w1
        x0_m = x0_t - 0.006 - 0.0025 * math.sin(t * 15.0 * math.pi + 0.9)
        x1_m = x1_t + 0.006 + 0.0025 * math.sin(t * 17.0 * math.pi + 0.3)
        x0_b = x0_t + 0.011
        x1_b = x1_t - 0.011
        ring = [
            bm_slab.verts.new((x0_t, yi, z_slab1)),  # 0: W top
            bm_slab.verts.new((x1_t, yi, z_slab1)),  # 1: E top
            bm_slab.verts.new((x1_m, yi, z_mid)),    # 2: E live-edge ridge
            bm_slab.verts.new((x1_b, yi, z_slab0)),  # 3: E bottom taper
            bm_slab.verts.new((x0_b, yi, z_slab0)),  # 4: W bottom taper
            bm_slab.verts.new((x0_m, yi, z_mid)),    # 5: W live-edge ridge
        ]
        rings.append(ring)

    for i in range(n_seg):
        r0, r1 = rings[i], rings[i + 1]
        for k in range(6):
            kn = (k + 1) % 6
            f = bm_slab.faces.new((r0[k], r0[kn], r1[kn], r1[k]))
            f.smooth = k in (1, 2, 4, 5)
            for lp in f.loops:
                co = lp.vert.co
                if k in (0, 3):  # Top / Bottom — grain runs cleanly along Y (V)
                    lp[uv_slab].uv = ((co.x - dx0) / 0.85, (co.y - dy0) / 0.85)
                else:            # Live-edge sides — grain flows longitudinally along Y
                    lp[uv_slab].uv = ((co.z - z_slab0) / 0.45, (co.y - dy0) / 0.85)
    for end_idx in (0, n_seg):
        f_end = bm_slab.faces.new(rings[end_idx] if end_idx == n_seg else list(reversed(rings[end_idx])))
        for lp in f_end.loops:
            co = lp.vert.co
            lp[uv_slab].uv = ((co.x - dx0) / 0.55, (co.z - z_slab0) / 0.45)

    bmesh.ops.recalc_face_normals(bm_slab, faces=bm_slab.faces)
    m_slab = bpy.data.meshes.new("Furn_L2_DeskTop")
    bm_slab.to_mesh(m_slab)
    bm_slab.free()
    o_slab = bpy.data.objects.new("Furn_L2_DeskTop", m_slab)
    col.objects.link(o_slab)
    o_slab.data.materials.append(mats["charred_wood"])

    # 2) Twin Solid 12 mm Raw Brushed Stainless Steel Through-Tenon Plate Legs (inset 24 cm from ends, piercing cleanly through top!)
    leg_x0, leg_x1 = 1.615, 2.135  # 52 cm centered plate width across 75 cm slab (~70% photo ratio!)
    leg_t = 0.012
    for ltag, y_leg in (("N", dy0 + 0.240), ("S", dy1 - 0.240)):
        add_rbox(
            f"Furn_L2_DeskSteelPlate_{ltag}",
            leg_x0, leg_x1, y_leg - leg_t * 0.5, y_leg + leg_t * 0.5,
            Z2, z_desk + 0.002, col, mats["raw_stainless_plate"],
            bevel=0.0015, uv_scale=(1.0 / 0.65, 1.0 / 0.75)
        )

    # 3) Clean Minimalist Workstation (kept cleanly clear of BOTH gleaming stainless through-tenon lines at Y = 2.02 & Y = 3.04!)
    ym_mon = ym_desk
    add_rbox("Furn_L2_MonClamp", dx1 - 0.065, dx1 - 0.005, ym_mon - 0.05, ym_mon + 0.05, z_desk, z_desk + 0.024, col, mats["anodized_alum"], bevel=0.003)
    l3i.add_cylinder_segment("Furn_L2_MonArmPost", (dx1 - 0.035, ym_mon, z_desk + 0.02), (dx1 - 0.035, ym_mon, z_desk + 0.30), 0.016, col, mats["anodized_alum"], segments=16)
    l3i.add_cylinder_segment("Furn_L2_MonArmCant", (dx1 - 0.035, ym_mon, z_desk + 0.28), (dx1 - 0.125, ym_mon, z_desk + 0.31), 0.013, col, mats["anodized_alum"], segments=14)
    add_rbox("Furn_L2_MonCase", dx1 - 0.160, dx1 - 0.128, ym_mon - 0.405, ym_mon + 0.405, z_desk + 0.135, z_desk + 0.500, col, mats["black_steel"], bevel=0.006)
    bm = bmesh.new()
    uv_l = bm.loops.layers.uv.verify()
    sy0, sy1, sz0, sz1, sx_s = ym_mon - 0.392, ym_mon + 0.392, z_desk + 0.148, z_desk + 0.488, dx1 - 0.162
    f = bm.faces.new((bm.verts.new((sx_s, sy1, sz0)), bm.verts.new((sx_s, sy0, sz0)), bm.verts.new((sx_s, sy0, sz1)), bm.verts.new((sx_s, sy1, sz1))))
    for lp, uv in zip(f.loops, ((0, 0), (1, 0), (1, 1), (0, 1))):
        lp[uv_l].uv = uv
    m_scr = bpy.data.meshes.new("Furn_L2_MonScreen")
    bm.to_mesh(m_scr)
    bm.free()
    o_scr = bpy.data.objects.new("Furn_L2_MonScreen", m_scr)
    col.objects.link(o_scr)
    o_scr.data.materials.append(mats["monitor_screen"])

    # Closed brushed-aluminum MacBook Pro & espresso cup resting cleanly on the North cantilever (Y = 1.78..2.00, clear of Y = 2.02 steel line!)
    add_rbox("Furn_L2_LaptopClosed", 1.84, 2.14, 1.80, 2.00, z_desk, z_desk + 0.015, col, mats["anodized_alum"], bevel=0.003)
    add_cylinder("Furn_L2_Mug", (1.68, 1.90), z_desk, z_desk + 0.082, 0.034, 0.036, col, mats["ceramic_matte"], segs=20, bevel_top=0.003)

    add_rbox("Furn_L2_Keyboard", dx0 + 0.14, dx0 + 0.26, ym_mon - 0.17, ym_mon + 0.18, z_desk, z_desk + 0.011, col, mats["anodized_alum"], bevel=0.002)
    add_rbox("Furn_L2_KeyCaps",  dx0 + 0.15, dx0 + 0.25, ym_mon - 0.16, ym_mon + 0.17, z_desk + 0.010, z_desk + 0.016, col, mats["black_steel"], bevel=0.002)
    add_rbox("Furn_L2_Mouse",    dx0 + 0.15, dx0 + 0.25, ym_mon - 0.295, ym_mon - 0.23, z_desk, z_desk + 0.024, col, mats["anodized_alum"], bevel=0.012, segs=3, smooth=True)

    # Minimalist Brushed-Steel & Matte-Black Task Lamp on the South cantilever (Y = 3.16, clear of Y = 3.04 steel line!)
    kl_x, kl_y = 2.00, 3.16
    add_cylinder("Furn_L2_KaiserBase", (kl_x, kl_y), z_desk, z_desk + 0.020, 0.078, 0.074, col, mats["black_steel"], segs=24, bevel_top=0.005)
    l3i.add_tube_curve("Furn_L2_KaiserStem", [(kl_x, kl_y, z_desk + 0.018), (kl_x + 0.03, kl_y + 0.01, z_desk + 0.25), (kl_x - 0.07, kl_y - 0.05, z_desk + 0.40)], 0.007, col, mats["chrome_steel"], bevel_res=6)
    l3i.add_sphere("Furn_L2_KaiserDome", (kl_x - 0.08, kl_y - 0.06, z_desk + 0.38), (0.115, 0.115, 0.058), col, mats["black_steel"], u_seg=24, v_seg=14)
    add_cylinder("Furn_L2_KaiserGlow", (kl_x - 0.08, kl_y - 0.06), z_desk + 0.348, z_desk + 0.365, 0.078, 0.078, col, mats["sconce_glow"], segs=20)

    # Minimalist Black Saddle-Leather & Matte-Black Steel Swivel Desk Chair (Facing +X, Back to West Storage Wall!)
    oc_x, oc_y = 1.14, ym_mon
    for bi in range(5):
        a = math.radians(bi * 72.0 + 18.0)
        ex, ey = oc_x + math.cos(a) * 0.29, oc_y + math.sin(a) * 0.29
        l3i.add_cylinder_segment(f"Furn_L2_ChairStar{bi}", (oc_x, oc_y, Z2 + 0.080), (ex, ey, Z2 + 0.052), 0.014, col, mats["black_steel"], segments=10)
        add_cylinder(f"Furn_L2_ChairWheel{bi}", (ex, ey), Z2, Z2 + 0.050, 0.023, 0.023, col, mats["black_steel"], segs=12)
    add_cylinder("Furn_L2_ChairLift", (oc_x, oc_y), Z2 + 0.080, Z2 + 0.44, 0.022, 0.018, col, mats["black_steel"], segs=16)
    add_rbox("Furn_L2_ChairSeat", oc_x - 0.23, oc_x + 0.23, oc_y - 0.24, oc_y + 0.24, Z2 + 0.435, Z2 + 0.485, col, mats["black_leather"], bevel=0.018, segs=3, smooth=True)
    add_rotated_box("Furn_L2_ChairBack", (oc_x - 0.24, oc_y, Z2 + 0.72), (0.038, 0.46, 0.46), (0, -8, 0), col, mats["black_leather"], bevel=0.016, segs=3, smooth=True)
    for tag, sy in (("S", -1), ("N", 1)):
        l3i.add_tube_curve(f"Furn_L2_ChairLoopArm{tag}", [
            (oc_x + 0.14, oc_y + sy * 0.25, Z2 + 0.45),
            (oc_x + 0.14, oc_y + sy * 0.25, Z2 + 0.65),
            (oc_x - 0.20, oc_y + sy * 0.25, Z2 + 0.65),
            (oc_x - 0.23, oc_y + sy * 0.25, Z2 + 0.47),
        ], 0.010, col, mats["black_steel"], bevel_res=6)

    # --- D. MODERN 2-ARMCHAIR BLACK-LEATHER LOUNGE FACING WINDOW (+Y) + SMALL ROUND TABLE (X = 2.42..4.38, Y = 1.76..3.22) ---
    #     Keeps a crisp 60 cm unobstructed North corridor (Y = 1.18..1.78) from Stair 1 landing straight behind the desk!
    add_rug_box("Furn_L2_LoungeRug", 2.42, 4.38, 1.76, 3.22, Z2 + 0.001, Z2 + 0.013, col, mats["rug_l2_berber"])
    # Twin Marcel Breuer Wassily (B3) Tubular Mirror-Chrome & Jet-Black Saddle-Leather Lounge Chairs facing the loft window (+Y)
    add_wassily_chair("Furn_L2_Wassily1", (2.90, 2.20), Z2 + 0.013, -14.0, col, mats["chrome_steel"], mats["black_leather"])
    add_wassily_chair("Furn_L2_Wassily2", (3.94, 2.20), Z2 + 0.013,  14.0, col, mats["chrome_steel"], mats["black_leather"])

    # Small Round Bauhaus Tubular-Chrome & Smoked-Glass Lounge Side Table (Ø 50 cm, H = 44 cm) centered in front toward the window
    tx, ty, tr, th = 3.42, 2.90, 0.25, 0.44
    tz0 = Z2 + 0.013
    add_cylinder("Furn_L2_SideTabTop", (tx, ty), tz0 + th - 0.012, tz0 + th, tr, tr, col, mats["smoked_glass"], segs=36, bevel_top=0.002)
    # Continuous mirror-chrome ring rim + 3 crisp tubular legs + bottom stabilizer ring
    ring_segs = 32
    top_pts = [(tx + math.cos(2 * math.pi * k / ring_segs) * (tr + 0.006), ty + math.sin(2 * math.pi * k / ring_segs) * (tr + 0.006), tz0 + th - 0.016) for k in range(ring_segs + 1)]
    bot_pts = [(tx + math.cos(2 * math.pi * k / ring_segs) * (tr - 0.030), ty + math.sin(2 * math.pi * k / ring_segs) * (tr - 0.030), tz0 + 0.012) for k in range(ring_segs + 1)]
    l3i.add_tube_curve("Furn_L2_SideTabRimTop", top_pts, 0.009, col, mats["chrome_steel"], bevel_res=5)
    l3i.add_tube_curve("Furn_L2_SideTabRimBot", bot_pts, 0.009, col, mats["chrome_steel"], bevel_res=5)
    for li in range(3):
        ang = math.radians(li * 120.0 + 30.0)
        l3i.add_cylinder_segment(
            f"Furn_L2_SideTabLeg_{li+1}",
            (tx + math.cos(ang) * (tr - 0.030), ty + math.sin(ang) * (tr - 0.030), tz0 + 0.012),
            (tx + math.cos(ang) * (tr - 0.008), ty + math.sin(ang) * (tr - 0.008), tz0 + th - 0.016),
            0.009, col, mats["chrome_steel"], segments=10
        )
    # Minimal art monograph + ceramic coaster/cup on round table
    add_rotated_box("Furn_L2_SideTabBook1", (tx - 0.04, ty + 0.02, tz0 + th + 0.012), (0.24, 0.19, 0.022), (0, 0, 14), col, mats["book_charcoal"], bevel=0.002)
    add_rotated_box("Furn_L2_SideTabBook2", (tx - 0.03, ty + 0.01, tz0 + th + 0.032), (0.20, 0.15, 0.018), (0, 0, 6), col, mats["book_sand"], bevel=0.002)
    add_cylinder("Furn_L2_SideTabCup", (tx + 0.13, ty - 0.08), tz0 + th, tz0 + th + 0.068, 0.032, 0.035, col, mats["ceramic_matte"], segs=18, bevel_top=0.003)


# =============================================================================
# 6. LEVEL 3 — HALLWAY RUNNER & PARENTS' MASTER BEDROOM (11.67 m^2, UNTOUCHED #ECE4D5 WALLS)
# =============================================================================
def build_l3_parents_bedroom(mats, cols, geom, add_box):
    col = cols["furn_l3"]
    col_west = cols["cut_left"]
    Z3 = geom["Z_L3"]  # 4.440

    # --- A. LEVEL 3 GALLERY HALLWAY (No rug per user request) ---

    # --- B. PARENTS' MASTER BEDROOM (X = 0..2.786, Y = 4.496..8.685) ---
    # 1) 3-Door Handleless Push-to-Open Warm Walnut Wardrobe (unified with L1/L2 millwork spine!)
    wx0, wx1, wy0, wy1 = 0.004, 1.720, 4.502, 5.100
    uv_w3 = (1.0 / 0.85, 1.0 / 1.20)
    add_box("Furn_L3_Par_WardPlinth", wx0, wx1, wy0, wy1 - 0.04, Z3, Z3 + 0.06, col, mats["black_steel"])
    add_box("Furn_L3_Par_WardBox",    wx0, wx1, wy0, wy1 - 0.026, Z3 + 0.06, 6.700, col, mats["walnut_veneer"])
    add_box("Furn_L3_Par_WardShadow", wx0 + 0.002, wx1 - 0.002, wy1 - 0.026, wy1 - 0.022, Z3 + 0.062, 6.696, col, mats["black_steel"])
    dw = (wx1 - wx0) / 3.0
    for i in range(3):
        dx0 = wx0 + i * dw + 0.0025
        dx1 = wx0 + (i + 1) * dw - 0.0025
        add_rbox(f"Furn_L3_Par_WardDoor_{i+1}", dx0, dx1, wy1 - 0.022, wy1, Z3 + 0.062, 6.696, col, mats["walnut_veneer"], bevel=0.002, uv_scale=uv_w3)

    # 2) No rug in parents' bedroom per user request.

    # 3) Continuous Full-Width Vertical Fluted Roasted-Walnut Headboard Wainscot (Z = 4.44..5.52 < 6.12 cornice!)
    #    Leaves #ECE4D5 bedroom walls 100% untouched!
    add_box("Furn_L3_Par_WainscotBack", 0.005, 0.042, 5.32, 8.30, Z3, Z3 + 1.06, col_west, mats["walnut_veneer"])
    n_wr_full = 58
    for ri in range(n_wr_full):
        ry = 5.33 + (ri + 0.5) * ((8.29 - 5.33) / n_wr_full)
        add_box(f"Furn_L3_Par_WainRib_{ri}", 0.042, 0.058, ry - 0.012, ry + 0.012, Z3 + 0.04, Z3 + 1.06, col_west, mats["walnut_veneer"])
    # 95 mm Solid Walnut Architectural Top Picture Ledge (Z = 5.50..5.528) + Hidden Upward 2700K LED Wash!
    add_rbox("Furn_L3_Par_WainLedge", 0.005, 0.102, 5.30, 8.32, Z3 + 1.06, Z3 + 1.088, col_west, mats["walnut_veneer"], bevel=0.003)
    add_box("Furn_L3_Par_WainLED",    0.025, 0.055, 5.40, 8.22, Z3 + 1.088, Z3 + 1.094, col_west, mats["led_warm_glow"])

    # 4) Ultra-Modern Low Floating Platform Queen Bed in Muted Smoky Burgundy Wool-Bouclé (echoes L1 Sofa!)
    #    Recessed shadow base, plump rounded monolithic frame, airy warm oatmeal bouclé duvet & muted burgundy throw!
    bx0, bx1, by0, by1 = 0.068, 2.120, 5.950, 7.690
    add_box("Furn_L3_Par_BedGlide", bx0 + 0.12, bx1 - 0.14, by0 + 0.12, by1 - 0.12, Z3, Z3 + 0.045, col, mats["black_steel"])
    add_sculpted_module(
        "Furn_L3_Par_BedFrame", bx0, bx1, by0, by1, Z3 + 0.040, Z3 + 0.340,
        col, mats["burgundy_sofa"], round_r=0.062, crown=0.010, seam_x=0, seam_y=0, uv_scale=1.75
    )
    mx0, mx1, my0, my1 = bx0 + 0.055, bx1 - 0.065, by0 + 0.060, by1 - 0.060
    m_z0, m_z1 = Z3 + 0.310, Z3 + 0.525
    add_rbox("Furn_L3_Par_BedMattress", mx0, mx1, my0, my1, m_z0, m_z1, col, mats["linen_white"], bevel=0.032, segs=3, smooth=True)
    dx0_b = mx0 + (mx1 - mx0) * 0.27
    add_rbox("Furn_L3_Par_BedDuvet",     dx0_b, mx1 + 0.024, my0 - 0.028, my1 + 0.028, m_z1 - 0.09, m_z1 + 0.044, col, mats["boucle_oatmeal"], bevel=0.040, segs=3, smooth=True)
    add_rbox("Furn_L3_Par_BedDuvetFold", dx0_b - 0.02, dx0_b + 0.20, my0 - 0.032, my1 + 0.032, m_z1 - 0.04, m_z1 + 0.056, col, mats["linen_white"], bevel=0.022, segs=3, smooth=True)
    tx0_b, tx1_b = mx0 + (mx1 - mx0) * 0.68, mx1 + 0.030
    add_rbox("Furn_L3_Par_BedThrowTop",   tx0_b, tx1_b, my0 - 0.034, my1 + 0.034, m_z1 + 0.032, m_z1 + 0.058, col, mats["burgundy_sofa"], bevel=0.014, segs=3, smooth=True)
    add_rbox("Furn_L3_Par_BedThrowDropS", tx0_b + 0.01, tx1_b - 0.01, my0 - 0.038, my0 - 0.010, m_z0 + 0.05, m_z1 + 0.048, col, mats["burgundy_sofa"], bevel=0.010, segs=2, smooth=True)
    add_rbox("Furn_L3_Par_BedThrowDropN", tx0_b + 0.01, tx1_b - 0.01, my1 + 0.010, my1 + 0.038, m_z0 + 0.05, m_z1 + 0.048, col, mats["burgundy_sofa"], bevel=0.010, segs=2, smooth=True)
    add_rbox("Furn_L3_Par_BedThrowDropF", tx1_b - 0.026, tx1_b + 0.004, my0 - 0.032, my1 + 0.032, m_z0 + 0.05, m_z1 + 0.048, col, mats["burgundy_sofa"], bevel=0.010, segs=2, smooth=True)
    ym_b = 0.5 * (my0 + my1)
    for tag, py in (("L", ym_b - 0.36), ("R", ym_b + 0.36)):
        add_pillow(f"Furn_L3_Par_PilBack_{tag}", (mx0 + 0.16, py, m_z1 + 0.15), (0.16, 0.64, 0.42), (0, -24, 0), col, mats["linen_white"])
        add_pillow(f"Furn_L3_Par_PilAcc_{tag}",  (mx0 + 0.30, py, m_z1 + 0.11), (0.13, 0.44, 0.32), (0, -28, 0), col, mats["burgundy_sofa"])

    # 5) Cantilevered Handleless Walnut Nightstands + Brushed Stainless Steel Tops (echoes L1 Kitchen & WC!) + Chrome Globe Sconces!
    for tag, (ny0, ny1) in (("S", (5.38, 5.88)), ("N", (7.76, 8.26))):
        nym = 0.5 * (ny0 + ny1)
        add_rbox(f"Furn_L3_Par_Nightstand_{tag}", 0.058, 0.43, ny0, ny1, Z3 + 0.40, Z3 + 0.54, col, mats["walnut_veneer"], bevel=0.003, uv_scale=uv_w3)
        add_rbox(f"Furn_L3_Par_NSTopSteel_{tag}", 0.058, 0.435, ny0 - 0.004, ny1 + 0.004, Z3 + 0.54, Z3 + 0.562, col, mats["raw_stainless_plate"], bevel=0.002, uv_scale=1.0 / 0.85)
        add_butter_sconce(f"Furn_L3_Par_ZaraSc_{tag}", (0.058, nym, Z3 + 0.88), "+X", col, mats["chrome_steel"], mats["sconce_glow"])

    add_rbox("Furn_L3_Par_NSBook", 0.14, 0.35, 5.50, 5.74, Z3 + 0.562, Z3 + 0.592, col, mats["book_charcoal"], bevel=0.002)
    add_cylinder("Furn_L3_Par_NSVase", (0.25, 8.02), Z3 + 0.562, Z3 + 0.71, 0.038, 0.048, col, mats["ceramic_oxblood"], segs=18)

    # 6) East Partition Wall (X = 2.782): Full-Height Blackened-Steel Floor Mirror
    add_rbox("Furn_L3_Par_MirFrame", 2.752, 2.782, 5.26, 5.92, Z3 + 0.04, Z3 + 1.84, col, mats["black_steel"], bevel=0.004)
    add_box("Furn_L3_Par_MirGlass",  2.748, 2.755, 5.28, 5.90, Z3 + 0.06, Z3 + 1.82, col, mats["mirror"])

    # 7) Wooden Venetian Blinds mounted behind the precast concrete girder right against the window!
    off_mid_x = 0.5 * (geom["WIN_X0"] + geom["L3_SPLIT_X0"])
    for bi, (bx0, bx1) in enumerate((
        (geom["WIN_X0"] + 0.012, off_mid_x - 0.012),
        (off_mid_x + 0.012, geom["L3_SPLIT_X0"] - 0.012),
    )):
        add_wooden_blinds(
            f"Furn_L3_Par_Blinds_{bi+1}", bx0, bx1, 8.985, 5.095, 6.975,
            col, mats["walnut_veneer"], mats["black_steel"],
            slat_tilt_deg=24.0, cover_frac=0.68
        )


# =============================================================================
# 7. LEVEL 3 — 2 KIDS' ARCHITECTURAL ROOM (UNIFIED WALNUT, OATMEAL BOUCLE, BURGUNDY & CHROME)
# =============================================================================
def build_l3_kids_bedroom(mats, cols, geom, add_box):
    col = cols["furn_l3"]
    Z3 = geom["Z_L3"]  # 4.440
    x_w = geom["L3_SPLIT_X0"] + geom["PART_T"]  # 2.886
    x_e = geom["X_MAX"]                         # 5.538
    uv_wk = (1.0 / 0.85, 1.0 / 1.20)

    # 1) 3-Door Handleless Push-to-Open Roasted Walnut Wardrobe (matches all L1/L2/L3 built-in wardrobes!)
    add_box("Furn_L3_Kids_WardPlinth", 4.97, x_e - 0.004, 3.302, 4.840, Z3, Z3 + 0.06, col, mats["black_steel"])
    add_box("Furn_L3_Kids_WardBox",    4.956, x_e - 0.004, 3.302, 4.840, Z3 + 0.06, 6.700, col, mats["walnut_veneer"])
    add_box("Furn_L3_Kids_WardShadow", 4.952, 4.956, 3.304, 4.838, Z3 + 0.062, 6.696, col, mats["black_steel"])
    w_span = 4.840 - 3.302
    for i in range(3):
        dy0 = 3.302 + i * (w_span / 3.0) + 0.0025
        dy1 = 3.302 + (i + 1) * (w_span / 3.0) - 0.0025
        add_rbox(f"Furn_L3_Kids_WardDoor_{i+1}", 4.930, 4.952, dy0, dy1, Z3 + 0.062, 6.696, col, mats["walnut_veneer"], bevel=0.002, uv_scale=uv_wk)

    # 2) Low Architectural Walnut Book & Toy Bench w/ Brushed Stainless Top & Oatmeal/Burgundy Woven Bins
    add_box("Furn_L3_Kids_ToyPlinth", 3.76, 4.66, 8.36, 8.62, Z3, Z3 + 0.04, col, mats["black_steel"])
    add_rbox("Furn_L3_Kids_ToyBench", 3.74, 4.68, 8.34, 8.64, Z3 + 0.04, Z3 + 0.465, col, mats["walnut_veneer"], bevel=0.003, uv_scale=uv_wk)
    add_rbox("Furn_L3_Kids_ToyTop",   3.74, 4.68, 8.34, 8.64, Z3 + 0.465, Z3 + 0.482, col, mats["raw_stainless_plate"], bevel=0.002, uv_scale=1.0 / 0.90)
    add_rbox("Furn_L3_Kids_Bin1", 3.78, 4.18, 8.32, 8.60, Z3 + 0.05, Z3 + 0.24, col, mats["boucle_oatmeal"], bevel=0.010)
    add_rbox("Furn_L3_Kids_Bin2", 4.24, 4.64, 8.32, 8.60, Z3 + 0.05, Z3 + 0.24, col, mats["burgundy_sofa"], bevel=0.010)
    kid_books = [mats["book_charcoal"], mats["book_sand"], mats["book_terra"], mats["ceramic_oxblood"], mats["linen_white"]]
    add_books_row("Furn_L3_Kids_MontBooks", (3.82, 8.40, Z3 + 0.26), "X", 15, col, kid_books, seed=401, book_d=0.19, h_min=0.18, h_max=0.21)

    # 3) No rug in kids' bedroom per user request.

    # 4) Twin 90 x 195 cm Modern Roasted-Walnut Daybeds w/ Oatmeal Grid Duvets, Muted Burgundy Throws & Soft Oatmeal Wall Pads
    add_bed(
        "Furn_L3_Kids_Bed1", x_w + 0.006, 3.81, 5.05, 7.00, Z3, "-Y", col,
        frame_mat=mats["walnut_veneer"], head_mat=mats["walnut_veneer"],
        sheet_mat=mats["linen_white"], duvet_mat=mats["cotton_graph"],
        throw_mat=mats["burgundy_sofa"], pillow_mat=mats["burgundy_sofa"], is_queen=False
    )
    for pi in range(6):
        py_a = 5.10 + pi * 0.31 + 0.003
        add_rbox(f"Furn_L3_Kids_WallPad1_{pi}", x_w + 0.004, x_w + 0.052, py_a, py_a + 0.304, Z3 + 0.50, Z3 + 0.92, col, mats["boucle_oatmeal"], bevel=0.018, segs=3, smooth=True)

    add_bed(
        "Furn_L3_Kids_Bed2", 4.61, x_e - 0.006, 5.05, 7.00, Z3, "-Y", col,
        frame_mat=mats["walnut_veneer"], head_mat=mats["walnut_veneer"],
        sheet_mat=mats["linen_white"], duvet_mat=mats["cotton_graph"],
        throw_mat=mats["burgundy_sofa"], pillow_mat=mats["boucle_oatmeal"], is_queen=False
    )
    for pi in range(6):
        py_a = 5.10 + pi * 0.31 + 0.003
        add_rbox(f"Furn_L3_Kids_WallPad2_{pi}", x_e - 0.052, x_e - 0.004, py_a, py_a + 0.304, Z3 + 0.50, Z3 + 0.92, col, mats["boucle_oatmeal"], bevel=0.018, segs=3, smooth=True)

    # Mirror-Chrome & Warm Milk-Glass Wall Sconces
    add_butter_sconce("Furn_L3_Kids_ZaraSc1", (x_w + 0.004, 5.32, Z3 + 1.14), "+X", col, mats["chrome_steel"], mats["sconce_glow"])
    add_butter_sconce("Furn_L3_Kids_ZaraSc2", (x_e - 0.004, 5.32, Z3 + 1.14), "-X", col, mats["chrome_steel"], mats["sconce_glow"])

    # 5) Twin Symmetrical Modern Walnut & Mirror-Chrome Study Desks (Y = 7.22..8.54),
    #    Brushed Stainless Steel Magnetic Wall Panels + Bauhaus Matte-Black & Oxblood Desk Lamps!
    z_kd = Z3 + 0.720
    for tag, dx0, dx1, chair_x, facing_deg, shelf_x0, shelf_x1, lamp_x, lamp_mat, peg_x0, peg_x1 in (
        ("1W", x_w + 0.005, x_w + 0.565, x_w + 0.80,  90.0, x_w + 0.014, x_w + 0.23, x_w + 0.16, mats["black_steel"],     x_w + 0.004, x_w + 0.012),
        ("2E", x_e - 0.565, x_e - 0.005, x_e - 0.80, -90.0, x_e - 0.23,  x_e - 0.014, x_e - 0.16, mats["ceramic_oxblood"], x_e - 0.012, x_e - 0.004),
    ):
        add_rbox(f"Furn_L3_Kids_Desk{tag}_Top", dx0, dx1, 7.22, 8.54, z_kd - 0.030, z_kd, col, mats["walnut_veneer"], bevel=0.003, uv_scale=uv_wk)
        add_box(f"Furn_L3_Kids_Desk{tag}_Plinth", dx0 + 0.03, dx1 - 0.03, 7.26, 7.60, Z3, Z3 + 0.04, col, mats["black_steel"])
        add_rbox(f"Furn_L3_Kids_Desk{tag}_Drw", dx0 + 0.02, dx1 - 0.02, 7.24, 7.62, Z3 + 0.04, z_kd - 0.030, col, mats["walnut_veneer"], bevel=0.003, uv_scale=uv_wk)
        # Sleek Bauhaus tubular mirror-chrome outer sled frame supporting window end of desk
        l3i.add_tube_curve(f"Furn_L3_Kids_Desk{tag}_ChromeLeg", [
            (dx0 + 0.045, 8.48, z_kd - 0.030), (dx0 + 0.045, 8.48, Z3 + 0.012),
            (dx1 - 0.045, 8.48, Z3 + 0.012), (dx1 - 0.045, 8.48, z_kd - 0.030),
        ], 0.011, col, mats["chrome_steel"], bevel_res=5)
        add_stool_or_chair(
            f"Furn_L3_Kids_Chair{tag}", (chair_x, 8.04), Z3, facing_deg,
            seat_h=0.44, back_h=0.79, seat_w=0.42, seat_d=0.41,
            col=col, leg_mat=mats["chrome_steel"], seat_mat=mats["walnut_veneer"], footrest=False
        )
        add_rbox(f"Furn_L3_Kids_SteelBoard{tag}", peg_x0, peg_x1, 7.28, 8.42, Z3 + 0.86, Z3 + 1.54, col, mats["raw_stainless_plate"], bevel=0.002, uv_scale=1.0 / 0.85)
        add_rbox(f"Furn_L3_Kids_Shelf{tag}", shelf_x0, shelf_x1, 7.32, 8.30, Z3 + 1.24, Z3 + 1.268, col, mats["walnut_veneer"], bevel=0.003, uv_scale=uv_wk)
        add_books_row(f"Furn_L3_Kids_Books{tag}", (shelf_x0 + 0.02, 7.38, Z3 + 1.270), "Y", 10, col, kid_books, seed=30 + (1 if tag == "1W" else 7), book_d=0.17)
        add_cylinder(f"Furn_L3_Kids_Lamp{tag}Base", (lamp_x, 8.34), z_kd, z_kd + 0.022, 0.068, 0.055, col, lamp_mat, segs=20)
        add_cylinder(f"Furn_L3_Kids_Lamp{tag}Stem", (lamp_x, 8.34), z_kd + 0.020, z_kd + 0.25, 0.011, 0.010, col, mats["chrome_steel"], segs=14)
        l3i.add_sphere(f"Furn_L3_Kids_Lamp{tag}Glow", (lamp_x, 8.34, z_kd + 0.23), (0.065, 0.065, 0.045), col, mats["sconce_glow"], u_seg=18, v_seg=12)
        l3i.add_sphere(f"Furn_L3_Kids_Lamp{tag}Dome", (lamp_x, 8.34, z_kd + 0.27), (0.115, 0.115, 0.072), col, lamp_mat, u_seg=22, v_seg=14)

    # Warm Milk-Glass & Chrome Ambient Globe Lamp on Desk (no ceiling pendant in kids' bedroom per user request)
    add_cylinder("Furn_L3_Kids_GlobeBase", (x_e - 0.22, 7.42), z_kd, z_kd + 0.025, 0.055, 0.045, col, mats["chrome_steel"], segs=18)
    l3i.add_sphere("Furn_L3_Kids_GlobeSphere", (x_e - 0.22, 7.42, z_kd + 0.14), (0.095, 0.095, 0.095), col, mats["sconce_glow"], u_seg=20, v_seg=14)

    # 6) Wooden Venetian Blinds mounted behind the precast concrete girder right against the window (unified warm walnut!)
    bed_mid_x = 0.5 * (x_w + geom["WIN_X1"])
    for bi, (bx0, bx1) in enumerate((
        (x_w + 0.012, bed_mid_x - 0.012),
        (bed_mid_x + 0.012, geom["WIN_X1"] - 0.012),
    )):
        add_wooden_blinds(
            f"Furn_L3_Kids_Blinds_{bi+1}", bx0, bx1, 8.985, 5.095, 6.975,
            col, mats["walnut_veneer"], mats["black_steel"],
            slat_tilt_deg=24.0, cover_frac=0.68
        )


# =============================================================================
# 8. LEVEL 3 — BATHROOM VANITY & 122 CM SCULPTED WHITE INTEGRATED WASHBASIN
# =============================================================================
def add_sculpted_integrated_basin(name, x0, x1, y0, y1, z_rim, slab_t, bowl_cx, bowl_cy, bowl_rx, bowl_ry, bowl_depth, col, mat, gap_mat):
    """
    Build a seamless sculpted solid-surface countertop washbasin: crisp slim rectangular
    outer rim smoothly scooping into an elongated oval bowl with a matching circular drain cap.
    """
    nx, ny = 48, 24
    bm = bmesh.new()

    def top_z(x, y):
        dx = (x - bowl_cx) / bowl_rx
        dy = (y - bowl_cy) / bowl_ry
        r = math.sqrt(dx * dx + dy * dy)
        if r >= 1.0:
            return z_rim
        s = 0.5 * (1.0 + math.cos(math.pi * r))
        return z_rim - bowl_depth * (s ** 1.30)

    xs = [x0 + (x1 - x0) * (i / nx) for i in range(nx + 1)]
    ys = [y0 + (y1 - y0) * (j / ny) for j in range(ny + 1)]

    top_grid = []
    bot_grid = []
    z_bot_slab = z_rim - slab_t
    for j, y in enumerate(ys):
        t_row = []
        b_row = []
        for i, x in enumerate(xs):
            zt = top_z(x, y)
            zb = min(z_bot_slab, zt - 0.014)
            t_row.append(bm.verts.new((x, y, zt)))
            b_row.append(bm.verts.new((x, y, zb)))
        top_grid.append(t_row)
        bot_grid.append(b_row)

    for j in range(ny):
        for i in range(nx):
            bm.faces.new((top_grid[j][i], top_grid[j][i + 1], top_grid[j + 1][i + 1], top_grid[j + 1][i]))
            bm.faces.new((bot_grid[j][i], bot_grid[j + 1][i], bot_grid[j + 1][i + 1], bot_grid[j][i + 1]))

    # Perimeter outer edge walls
    for i in range(nx):
        bm.faces.new((top_grid[0][i], bot_grid[0][i], bot_grid[0][i + 1], top_grid[0][i + 1]))
        bm.faces.new((top_grid[ny][i + 1], bot_grid[ny][i + 1], bot_grid[ny][i], top_grid[ny][i]))
    for j in range(ny):
        bm.faces.new((top_grid[j + 1][0], bot_grid[j + 1][0], bot_grid[j][0], top_grid[j][0]))
        bm.faces.new((top_grid[j][nx], bot_grid[j][nx], bot_grid[j + 1][nx], top_grid[j + 1][nx]))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    col.objects.link(obj)
    obj.data.materials.append(mat)
    _set_smooth(obj)

    # Matching white circular pop-up drain cap + subtle dark drain shadow ring
    z_drain = z_rim - bowl_depth
    l3i.add_cylinder_segment(f"{name}_DrainGap", (bowl_cx, bowl_cy, z_drain - 0.002), (bowl_cx, bowl_cy, z_drain + 0.003), 0.036, col, gap_mat, segments=28)
    l3i.add_cylinder_segment(f"{name}_DrainCap", (bowl_cx, bowl_cy, z_drain + 0.002), (bowl_cx, bowl_cy, z_drain + 0.009), 0.031, col, mat, segments=28)
    return obj


def build_l3_bath_vanity(mats, cols, geom, add_box):
    col = cols["l3_bath"]
    Z3 = geom["Z_L3"]
    y_wall = geom["L3_BATH_Y1"] - 0.006
    vx0, vx1 = 3.095, 4.315  # Exact 122 cm (1.220 m) width!
    vy0, vy1 = 2.685, y_wall

    # Floating walnut vanity cabinet under the 122 cm white integrated basin (open top recess so sculpted bowl clears cleanly!)
    add_box("Furn_L3_Bath_VanBox",   vx0 + 0.006, vx1 - 0.006, vy0 + 0.022, vy1, Z3 + 0.285, Z3 + 0.715, col, mats["walnut_veneer"])
    add_box("Furn_L3_Bath_VanSideL", vx0 + 0.006, vx0 + 0.028, vy0 + 0.022, vy1, Z3 + 0.715, Z3 + 0.835, col, mats["walnut_veneer"])
    add_box("Furn_L3_Bath_VanSideR", vx1 - 0.028, vx1 - 0.006, vy0 + 0.022, vy1, Z3 + 0.715, Z3 + 0.835, col, mats["walnut_veneer"])
    add_rbox("Furn_L3_Bath_VanDrwB", vx0 + 0.002, vx1 - 0.002, vy0, vy0 + 0.024, Z3 + 0.280, Z3 + 0.552, col, mats["walnut_veneer"], bevel=0.003, uv_scale=(1.0 / 0.9, 1.0 / 0.9))
    add_rbox("Furn_L3_Bath_VanDrwT", vx0 + 0.002, vx1 - 0.002, vy0, vy0 + 0.024, Z3 + 0.562, Z3 + 0.835, col, mats["walnut_veneer"], bevel=0.003, uv_scale=(1.0 / 0.9, 1.0 / 0.9))
    add_box("Furn_L3_Bath_VanLED",   vx0 + 0.06, vx1 - 0.06, vy0 + 0.08, vy0 + 0.11, Z3 + 0.275, Z3 + 0.282, col, mats["led_warm_glow"])

    # 122 cm White Sculpted Integrated Countertop Washbasin (bowl centered at wall faucet X = 3.615!)
    add_sculpted_integrated_basin(
        "Furn_L3_Bath_Basin122", vx0, vx1, vy0 - 0.008, vy1,
        z_rim=Z3 + 0.855, slab_t=0.020,
        bowl_cx=3.615, bowl_cy=2.925, bowl_rx=0.335, bowl_ry=0.165, bowl_depth=0.115,
        col=col, mat=mats["ceramic_white"], gap_mat=mats["diffuser_gap"]
    )
    add_cylinder("Furn_L3_Bath_Soap", (4.18, 2.98), Z3 + 0.855, Z3 + 0.975, 0.032, 0.032, col, mats["amber_glass"], segs=18)
    add_cylinder("Furn_L3_Bath_SoapCap", (4.18, 2.98), Z3 + 0.975, Z3 + 1.005, 0.012, 0.012, col, mats["black_steel"], segs=12)

    add_rbox("Furn_L3_Bath_MirGlow", 3.175, 4.235, vy1 - 0.014, vy1 - 0.001, Z3 + 1.245, Z3 + 2.065, col, mats["led_warm_glow"], bevel=0.018)
    add_rbox("Furn_L3_Bath_Mirror",  3.180, 4.230, vy1 - 0.024, vy1 - 0.012, Z3 + 1.25, Z3 + 2.06, col, mats["mirror"], bevel=0.018, segs=3)


# =============================================================================
# 9. MASTER ENTRYPOINT CALLED BY build_loft_shell.py
# =============================================================================
def build_all_furniture(mats, cols, geom, add_box):
    build_l1_wc_interior(mats, cols, geom, add_box)
    build_l1_entry_and_kitchen(mats, cols, geom, add_box)
    build_l1_living_room(mats, cols, geom, add_box)
    build_l2_mezzanine_lounge_and_desk(mats, cols, geom, add_box)
    build_l3_parents_bedroom(mats, cols, geom, add_box)
    build_l3_kids_bedroom(mats, cols, geom, add_box)
    build_l3_bath_vanity(mats, cols, geom, add_box)
