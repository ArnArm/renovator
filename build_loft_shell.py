"""
Parametric 3-Level Post-Renovation Loft Architectural Shell Builder
===================================================================
Reconstructed from:
  1. Aligned 3-level Apple RoomPlan LiDAR scan (scan/full_loft_lidar.glb -> analysis/lidar_aligned.blend)
  2. Pre-renovation architectural blueprints (108.46 m^2 total)
  3. On-site architectural reference photos & material calibrations
  4. Verified 1st-floor WC Polycam scan dimensions

Coordinate system (1:1 aligned with analysis/lidar_aligned.blend):
  X: 0.000 (left party wall inner face) -> 5.538 (right party wall inner face)
  Y: 0.100 (back entry/corridor inner wall) -> 8.637 (window pier face) -> 9.052 (window glazing plane)
  Z: 0.000 (L1 floor) -> 2.140 (L1 under-mezz ceil) -> 2.300 (L2 floor) -> 4.220 (L2/L1 ceil)
     -> 4.440 (L3 floor) -> 7.066 (L3 coffered ceiling top)

Outputs:
  - scenes/loft_shell.blend          (full watertight 3-level architectural shell)
  - scenes/loft_shell.glb            (full 3D web/Blender GLB)
  - scenes/loft_shell_cutaway.usdz   (interactive cutaway USDZ for macOS Quick Look)
  - renders/*.png                    (Cycles Metal GPU verification renders)
"""

import math
import os
import sys
import bmesh
import bpy
from mathutils import Vector

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)
import level3_interior
import loft_furniture

SCENES_DIR = os.path.join(BASE_DIR, "scenes")
RENDERS_DIR = os.path.join(BASE_DIR, "renders")
TEX_DIR = os.path.join(BASE_DIR, "textures")
os.makedirs(SCENES_DIR, exist_ok=True)
os.makedirs(RENDERS_DIR, exist_ok=True)

# =============================================================================
# 1. VERIFIED PARAMETRIC ARCHITECTURAL CONSTANTS (meters)
# =============================================================================
X_MIN = 0.000          # Left party wall inner face
X_MAX = 5.538          # Right party wall inner face (LiDAR: 5.538 across F1, F2, F3)
OUTER_T = 0.200        # Structural outer/party wall thickness
PART_T = 0.100         # Interior drywall partition thickness (RoomPlan: 0.100, cadastral: 0.11)

Y_BACK = 0.100         # Back corridor/entry wall inner face (wall occupies 0.000..0.100)
Y_PIER = 8.637         # Front window structural pier inner face
Y_PARAPET = 8.685      # Solid plastered parapet wall face under all windows (LiDAR Wall_F1_4: 8.687)
SILL_OVERHANG = 0.030  # Exact 3 cm windowsill overhang past solid parapet wall (user confirmed!)
Y_WIN = 9.052          # Front window glazing inner plane (facade outer face: 9.252)
WIN_X0 = 0.662         # Clear window bay left reveal (aligned vertically across L1 & L3)
WIN_X1 = 5.053         # Clear window bay right reveal (aligned vertically across L1 & L3)

# HVAC / Ventilation ceiling bulkhead along left party wall
HVAC_X1 = 0.555        # 55.5 cm wide -> leaves exact ~10.7 cm pier strip before WIN_X0=0.662
HVAC_Y0 = 1.137        # Stops right where L2->L3 stairs & HRV unit sit (LiDAR Wall_F2_1: 1.137, IMG_6042)
HVAC_Y1 = Y_PIER       # Meets front left window pier cleanly at Y = 8.637
HVAC_Z0 = 3.340        # 88 cm tall drop (Z = 3.340..4.220) -> exact ~4 cm above L2 balustrade (3.30) & mid top window pane (IMG_6040/6042/6046)

# L1 Entry door & closet geometry (IMG_6041 + LiDAR Door_F1_1 [0.465..1.260], Wall_F1_8 [1.29..1.39] & Door_F1_0 [1.660..2.800])
ENTRY_DOOR_X0 = 0.460  # 38.5 cm flat wall pier + 7.5 cm pilaster from X=0 left wall (LiDAR: 0.465)
ENTRY_DOOR_X1 = 1.260  # 80 cm clear armored entry door reveal (LiDAR: 1.260)
DIFF_BOX_X0 = 1.320    # 6 cm flat wall strip between door reveal & diffuser bulkhead (exact IMG_6041!)
ENTRY_CLOSET_X0 = 1.560  # Closet cheek pillar starts after 24 cm recessed switch alcove (X = 1.32..1.56)
ENTRY_CLOSET_X1 = 1.680  # Sliding wardrobe doors start at X = 1.680 (LiDAR Door_F1_0: 1.660)
DIFF_BOX_Z0 = 1.560    # Entryway inverted-L drywall diffuser bulkhead bottom (Z = 1.560 .. 2.140)
DIFF_BOX_Y1 = 0.718    # Flush with closet cheek wall front face (seamless inverted-L per IMG_6041!)

# Vertical datum elevations
Z_L1 = 0.000           # Level 1 finished floor
Z_L1_LOW_CEIL = 2.140  # Under-mezzanine ceiling (exact cadastral & WC Polycam scan)
Z_L2 = 2.300           # Level 2 Mezzanine finished floor (16 cm steel deck; LiDAR stair base: 2.303)
Z_L2_CEIL = 4.220      # Level 2 & double-height living ceiling (L2 clear h = 1.92 m)
Z_L3 = 4.440           # Level 3 finished floor (22 cm structural slab; LiDAR: 4.434..4.455)
Z_L3_SOFFIT_BACK = 6.703  # L3 back hallway/laundry soffit (LiDAR: 6.703)
Z_L3_SOFFIT_WIN = 6.240   # L3 precast concrete window girder soffit (1.80 m clear above L3 floor)
Z_L3_CEIL_TOP = 7.066  # L3 precast coffered ceiling top (LiDAR: 7.066, clear h = 2.626 m)
Z_ROOF_TOP = 7.280     # Roof slab outer top

# Level 1 key planes (LiDAR + cadastral)
L1_HALL_X = 1.344      # Spine wall left edge / return nib outer X
L1_CLOSET_Y = 0.718    # Entry coat closet front plane (wall center)
L1_SPINE_Y = 1.949     # Under-mezzanine kitchen/hallway spine wall center (1.899..1.999)
L1_NIB_Y1 = 2.746      # Return nib end Y
L1_WC_X = 4.050        # WC partition wall center (4.000..4.100 -> WC interior X = 4.100..5.538 = 1.438 m)

# Level 2 mezzanine & stair planes
L2_DEPTH_Y = 3.350     # Mezzanine front edge Y (cadastral: 3.30 m from back)
L2_STAIR_OPEN_X = 4.440  # Mezzanine balustrade terminates here for L1->L2 stairs

# Level 3 post-renovation partition planes (exact LiDAR roomplan_objects.json)
L3_STAIR_X0 = 1.180    # Left edge of stairwell void & bathroom west wall W10 (1.180..1.280)
L3_STAIR_X1 = 4.269    # Right edge of stairwell void & laundry wall W4 (4.269..4.369)
L3_STAIR_Y1 = 1.220    # Front edge of stairwell/laundry wall W2/W15 (1.220..1.320)
L3_BATH_Y1 = 3.194     # Expanded bathroom north wall W1/W14 inner face (3.194..3.294)
L3_BATH_RIGHT_X = X_MAX - 0.240  # 5.298 m: furred drywall flush with 24 cm concrete cornice ledge (concealed WC cistern, flat floor-to-ceiling per IMG_5501!)
L3_SPLIT_X0 = 2.786    # New center dividing wall W8/W18 left face (2.786..2.886)
L3_OFFICE_Y0 = 4.396   # New Office south wall W13 hallway face (4.396..4.496)
L3_WIN_SOFFIT_Y = 8.088


# =============================================================================
# 2. SCENE, COLLECTION, MESH & MATERIAL HELPERS
# =============================================================================
def srgb(hex_str):
    h = hex_str.lstrip("#")
    vals = [int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4)]
    return tuple(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in vals)


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def make_collection(name, parent=None):
    col = bpy.data.collections.new(name)
    (parent or bpy.context.scene.collection).children.link(col)
    return col


def link_only(obj, col):
    for c in list(obj.users_collection):
        c.objects.unlink(obj)
    col.objects.link(obj)


def apply_world_box_uv(obj, scale=1.0, origin=(0.0, 0.0, 0.0), rot90=False):
    mesh = obj.data
    bm = bmesh.new()
    bm.from_mesh(mesh)
    uv_layer = bm.loops.layers.uv.verify()
    mw = obj.matrix_world
    su, sv = scale if isinstance(scale, (tuple, list)) else (scale, scale)
    ox, oy, oz = origin
    for f in bm.faces:
        n = (mw.to_3x3() @ f.normal).normalized()
        ax, ay, az = abs(n.x), abs(n.y), abs(n.z)
        for loop in f.loops:
            p = mw @ loop.vert.co
            px, py, pz = p.x - ox, p.y - oy, p.z - oz
            if az >= ax and az >= ay:
                u, v = (py * su, px * sv) if rot90 else (px * su, py * sv)
            elif ax >= ay:
                u, v = py * su, pz * sv
            else:
                u, v = px * su, pz * sv
            loop[uv_layer].uv = (u, v)
    bm.to_mesh(mesh)
    bm.free()


def add_box_bounds(name, x0, x1, y0, y1, z0, z1, col, mat=None, bevel=0.0, uv_scale=1.0, uv_origin=(0.0, 0.0, 0.0), uv_rot90=False):
    dx, dy, dz = x1 - x0, y1 - y0, z1 - z0
    if dx <= 1e-5 or dy <= 1e-5 or dz <= 1e-5:
        return None
    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    for v in bm.verts:
        v.co.x *= dx
        v.co.y *= dy
        v.co.z *= dz
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    obj.location = ((x0 + x1) * 0.5, (y0 + y1) * 0.5, (z0 + z1) * 0.5)
    col.objects.link(obj)
    if mat is not None:
        obj.data.materials.append(mat)
    if uv_scale is not None:
        apply_world_box_uv(obj, uv_scale, uv_origin, rot90=uv_rot90)
    if bevel > 0:
        mod = obj.modifiers.new("Bevel", "BEVEL")
        mod.width = bevel
        mod.segments = 2
        mod.limit_method = "ANGLE"
    return obj


def add_prism_extrude(name, pts_2d, axis, a0, a1, col, mat=None, uv_scale=1.0):
    """
    Extrude a closed 2D polygon along `axis` ('X', 'Y', or 'Z') from a0 to a1.
    - axis == 'X': pts_2d are (y, z)
    - axis == 'Y': pts_2d are (x, z)
    - axis == 'Z': pts_2d are (x, y)
    """
    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    n = len(pts_2d)

    def make_v(p, a):
        if axis == "X":
            return bm.verts.new((a, p[0], p[1]))
        elif axis == "Y":
            return bm.verts.new((p[0], a, p[1]))
        else:
            return bm.verts.new((p[0], p[1], a))

    v0 = [make_v(p, a0) for p in pts_2d]
    v1 = [make_v(p, a1) for p in pts_2d]
    bm.faces.new(list(reversed(v0)))
    bm.faces.new(v1)
    for i in range(n):
        j = (i + 1) % n
        bm.faces.new((v0[i], v0[j], v1[j], v1[i]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    col.objects.link(obj)
    if mat is not None:
        obj.data.materials.append(mat)
    if uv_scale is not None:
        apply_world_box_uv(obj, uv_scale)
    return obj


def add_flush_diffuser(name, center, axis, col, mats, radius=0.082, disc_mat=None):
    """Build a crisp flush circular plaster HVAC diffuser (slim recessed ring, matching IMG_6040/6041/6043)."""
    bm = bmesh.new()
    # Outer shallow recess ring
    bmesh.ops.create_cone(
        bm, cap_ends=True, cap_tris=False, segments=36,
        radius1=radius, radius2=radius, depth=0.006
    )
    mesh = bpy.data.meshes.new(name + "_Ring")
    bm.to_mesh(mesh)
    bm.free()
    ring_obj = bpy.data.objects.new(name + "_Ring", mesh)
    ring_obj.location = center
    if axis == "X":
        ring_obj.rotation_euler = (0.0, math.radians(90.0), 0.0)
    elif axis == "Y":
        ring_obj.rotation_euler = (math.radians(90.0), 0.0, 0.0)
    col.objects.link(ring_obj)
    ring_obj.data.materials.append(mats["diffuser_gap"])

    # Inner flush painted plaster disc (leaves a clean 5 mm dark shadow ring!)
    bm2 = bmesh.new()
    bmesh.ops.create_cone(
        bm2, cap_ends=True, cap_tris=False, segments=36,
        radius1=radius - 0.006, radius2=radius - 0.006, depth=0.008
    )
    mesh2 = bpy.data.meshes.new(name + "_Disc")
    bm2.to_mesh(mesh2)
    bm2.free()
    disc_obj = bpy.data.objects.new(name + "_Disc", mesh2)
    disc_obj.location = center
    if axis == "X":
        disc_obj.rotation_euler = (0.0, math.radians(90.0), 0.0)
    elif axis == "Y":
        disc_obj.rotation_euler = (math.radians(90.0), 0.0, 0.0)
    col.objects.link(disc_obj)
    disc_obj.data.materials.append(disc_mat if disc_mat is not None else mats["plaster"])
    apply_world_box_uv(disc_obj, (1.0 / 0.85, 1.0 / 1.20) if disc_mat is not None else 1.0)
    return ring_obj, disc_obj


def add_wall_with_opening(
    name, axis, w0, w1, s0, s1, z0, z1,
    op_s0, op_s1, op_h, col, mat, frame_mat=None, door_panel_mat=None,
    door_closed=False
):
    """
    Build a manifold wall with a rectangular door/portal opening (zero booleans).
    - axis == 'X': wall runs along X (s0..s1), thickness in Y (w0..w1)
    - axis == 'Y': wall runs along Y (s0..s1), thickness in X (w0..w1)
    """
    def box(tag, a0, a1, za, zb, m=mat):
        if axis == "X":
            return add_box_bounds(f"{name}_{tag}", a0, a1, w0, w1, za, zb, col, m)
        else:
            return add_box_bounds(f"{name}_{tag}", w0, w1, a0, a1, za, zb, col, m)

    if op_s0 > s0 + 1e-4:
        box("SegA", s0, op_s0, z0, z1)
    if s1 > op_s1 + 1e-4:
        box("SegB", op_s1, s1, z0, z1)
    if z1 > z0 + op_h + 1e-4:
        box("Header", op_s0, op_s1, z0 + op_h, z1)

    if frame_mat is not None:
        ft = 0.032
        fw0, fw1 = w0 - 0.012, w1 + 0.012
        uv_door = (1.0 / 0.90, 1.0 / 2.12)

        def fbox(tag, a0, a1, za, zb):
            if axis == "X":
                return add_box_bounds(f"{name}_Frame_{tag}", a0, a1, fw0, fw1, za, zb, col, frame_mat, bevel=0.002, uv_scale=uv_door)
            else:
                return add_box_bounds(f"{name}_Frame_{tag}", fw0, fw1, a0, a1, za, zb, col, frame_mat, bevel=0.002, uv_scale=uv_door)

        fbox("JambL", op_s0, op_s0 + ft, z0, z0 + op_h - ft)
        fbox("JambR", op_s1 - ft, op_s1, z0, z0 + op_h - ft)
        fbox("Head", op_s0, op_s1, z0 + op_h - ft, z0 + op_h)

        if door_closed and door_panel_mat is not None:
            mid = 0.5 * (w0 + w1)
            dp_t = 0.045
            if axis == "X":
                add_box_bounds(
                    f"{name}_DoorLeaf", op_s0 + ft, op_s1 - ft,
                    mid - dp_t * 0.5, mid + dp_t * 0.5, z0 + 0.005, z0 + op_h - ft,
                    col, door_panel_mat, bevel=0.002
                )
            else:
                add_box_bounds(
                    f"{name}_DoorLeaf", mid - dp_t * 0.5, mid + dp_t * 0.5,
                    op_s0 + ft, op_s1 - ft, z0 + 0.005, z0 + op_h - ft,
                    col, door_panel_mat, bevel=0.002
                )


# =============================================================================
# 3. MATERIALS (Matching Real Loft Photos)
# =============================================================================
def build_materials():
    mats = {}

    def make_principled(name, hex_col, rough=0.5, metallic=0.0, spec=0.5, bump_scale=0.0, bump_str=0.0):
        m = bpy.data.materials.new(name)
        m.use_nodes = True
        nt = m.node_tree
        bsdf = nt.nodes["Principled BSDF"]
        bsdf.inputs["Base Color"].default_value = (*srgb(hex_col), 1.0)
        bsdf.inputs["Roughness"].default_value = rough
        bsdf.inputs["Metallic"].default_value = metallic
        if "Specular IOR Level" in bsdf.inputs:
            bsdf.inputs["Specular IOR Level"].default_value = spec
        if bump_scale > 0 and bump_str > 0:
            tc = nt.nodes.new("ShaderNodeTexCoord")
            noise = nt.nodes.new("ShaderNodeTexNoise")
            noise.inputs["Scale"].default_value = bump_scale
            noise.inputs["Detail"].default_value = 6.0
            noise.inputs["Roughness"].default_value = 0.65
            bump = nt.nodes.new("ShaderNodeBump")
            bump.inputs["Strength"].default_value = bump_str
            bump.inputs["Distance"].default_value = 0.004
            nt.links.new(tc.outputs["Object"], noise.inputs["Vector"])
            nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
            nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
        return m

    def make_pbr_image_mat(name, prefix, normal_strength=0.65, spec=0.5, metallic=0.0, tex_scale=1.0):
        """Build an image-backed PBR material (exports 100% identically to Cycles AND glTF/Three.js!)."""
        m = bpy.data.materials.new(name)
        m.use_nodes = True
        nt = m.node_tree
        bsdf = nt.nodes["Principled BSDF"]
        bsdf.inputs["Metallic"].default_value = metallic
        if "Specular IOR Level" in bsdf.inputs:
            bsdf.inputs["Specular IOR Level"].default_value = spec
        tc = nt.nodes.new("ShaderNodeTexCoord")
        uv_out = tc.outputs["UV"]
        if abs(tex_scale - 1.0) > 1e-4:
            mp = nt.nodes.new("ShaderNodeMapping")
            mp.inputs["Scale"].default_value = (tex_scale, tex_scale, 1.0)
            nt.links.new(tc.outputs["UV"], mp.inputs["Vector"])
            uv_out = mp.outputs["Vector"]

        col_path = os.path.join(TEX_DIR, f"{prefix}_col.png")
        rough_path = os.path.join(TEX_DIR, f"{prefix}_rough.png")
        norm_path = os.path.join(TEX_DIR, f"{prefix}_norm.png")

        tex_col = nt.nodes.new("ShaderNodeTexImage")
        tex_col.image = bpy.data.images.load(col_path, check_existing=True)
        tex_col.image.colorspace_settings.name = "sRGB"
        nt.links.new(uv_out, tex_col.inputs["Vector"])
        nt.links.new(tex_col.outputs["Color"], bsdf.inputs["Base Color"])

        if os.path.exists(rough_path):
            tex_r = nt.nodes.new("ShaderNodeTexImage")
            tex_r.image = bpy.data.images.load(rough_path, check_existing=True)
            tex_r.image.colorspace_settings.name = "Non-Color"
            nt.links.new(uv_out, tex_r.inputs["Vector"])
            nt.links.new(tex_r.outputs["Color"], bsdf.inputs["Roughness"])

        if os.path.exists(norm_path) and normal_strength > 0:
            tex_n = nt.nodes.new("ShaderNodeTexImage")
            tex_n.image = bpy.data.images.load(norm_path, check_existing=True)
            tex_n.image.colorspace_settings.name = "Non-Color"
            nmap = nt.nodes.new("ShaderNodeNormalMap")
            nmap.inputs["Strength"].default_value = normal_strength
            nt.links.new(uv_out, tex_n.inputs["Vector"])
            nt.links.new(tex_n.outputs["Color"], nmap.inputs["Color"])
            nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])
        return m

    # Walls & concrete: L1/L2 wrapped in Cloudy Travertine-Putty Mineral Limewash (#D3C9BC) so white frames snap!
    mats["plaster"] = make_pbr_image_mat("Loft_Wall_Plaster", "limewash_travertine", normal_strength=0.38, spec=0.38, tex_scale=0.42)
    # L3 Bedroom / Office / Hallway warm creamy-ivory matte wall paint (100% untouched per real site photos bed1-bed4!)
    mats["l3_wall"] = make_principled("Loft_L3_Bedroom_Wall", "#ECE4D5", rough=0.84, bump_scale=32.0, bump_str=0.025)
    mats["concrete_ceil"] = make_principled("Precast_Concrete_Ceiling", "#E9E4D8", rough=0.84, bump_scale=36.0, bump_str=0.08)
    mats["outer_cut"] = make_principled("Structure_Section_Cap", "#C9C5BC", rough=0.88)

    # Seamless warm-mineral architectural grey microcement floor (L1 living/kitchen/hall + L2 mezzanine)
    mats["poured_floor"] = make_pbr_image_mat("Floor_Microcement_Grey", "microcement_grey", normal_strength=0.35, spec=0.52)

    # Photo-calibrated PBR image materials for Level 3 (100% identical in Cycles AND Three.js!)
    mats["oak_parquet"] = make_pbr_image_mat("Floor_Smoked_Oak_Parquet", "oak_parquet", normal_strength=0.28, spec=0.52)
    mats["cognac_sill"] = make_pbr_image_mat("Wood_Cognac_Windowsill", "cognac_sill", normal_strength=0.32, spec=0.55)
    mats["door_wood"] = make_pbr_image_mat("Door_Warm_Wood", "door_wood", normal_strength=0.22, spec=0.52)
    mats["bath_fluted"] = make_pbr_image_mat("Bath_Fluted_Stone_Tile", "bath_fluted", normal_strength=1.15, spec=0.45)
    mats["bath_smooth"] = make_pbr_image_mat("Bath_Smooth_Stone_Tile", "bath_smooth", normal_strength=0.45, spec=0.45)
    mats["bath_tile_l3"] = make_pbr_image_mat("Floor_L3_Bath_BrownTile", "bath_brown_tile", normal_strength=0.55, spec=0.52)
    mats["bath_limewash"] = make_pbr_image_mat("Bath_Limewash_W2", "bath_limewash", normal_strength=0.35, spec=0.35)
    mats["ayous_wood"] = make_pbr_image_mat("Ceiling_Ayous_Wood", "ayous_wood", normal_strength=0.45, spec=0.48)
    mats["ayous_shadow_back"] = make_principled("Ceiling_Ayous_ShadowBack", "#171616", rough=0.92, spec=0.15)

    # Dark grey bathroom tile (L1 WC)
    m_tile = bpy.data.materials.new("Floor_Bath_GreyTile")
    m_tile.use_nodes = True
    nt = m_tile.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    tc = nt.nodes.new("ShaderNodeTexCoord")
    brick = nt.nodes.new("ShaderNodeTexBrick")
    brick.offset = 0.0
    brick.inputs["Scale"].default_value = 1.0
    brick.inputs["Brick Width"].default_value = 0.45
    brick.inputs["Row Height"].default_value = 0.45
    brick.inputs["Mortar Size"].default_value = 0.004
    brick.inputs["Color1"].default_value = (*srgb("#5E5C58"), 1.0)
    brick.inputs["Color2"].default_value = (*srgb("#55534F"), 1.0)
    brick.inputs["Mortar"].default_value = (*srgb("#3C3B38"), 1.0)
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.06
    nt.links.new(tc.outputs["UV"], brick.inputs["Vector"])
    nt.links.new(brick.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(brick.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    bsdf.inputs["Roughness"].default_value = 0.52
    mats["bath_tile"] = m_tile

    # Structural black steel stairs + matte-black closed Valchromat risers + woven burgundy-charcoal vinyl treads
    mats["black_steel"] = make_principled("Steel_Black_Stairs", "#1A1B1E", rough=0.38, metallic=0.82)
    mats["stair_riser_black"] = make_principled("Stair_Riser_Valchromat_Black", "#16171A", rough=0.68, metallic=0.10, spec=0.36)
    mats["stair_woven_vinyl"] = make_pbr_image_mat("Stair_Woven_Vinyl_Burgundy", "stair_woven_vinyl", normal_strength=0.45, spec=0.48)
    # White PVC window frames & mezzanine steel trim
    mats["white_frame"] = make_principled("Frame_White_PVC", "#F2F1EC", rough=0.30)
    # Interior door frames: warm cream slightly creamier than L3 walls (#ECE4D5), while door leaves stay warm wood!
    mats["door_frame"] = make_principled("Door_Frame_Cream", "#E5D7C1", rough=0.40, spec=0.46)
    mats["entry_door"] = make_principled("Entry_Armored_Door_Grey", "#A4AAB0", rough=0.38, metallic=0.05)
    mats["entry_door_frame"] = make_principled("Entry_Door_Frame_DarkGrey", "#8C939A", rough=0.35, metallic=0.10)
    mats["closet_door"] = make_principled("Closet_Sliding_White", "#E9E7E0", rough=0.35)
    mats["aluminum"] = make_principled("Metal_Brushed_Alum", "#B8B9BC", rough=0.30, metallic=0.88)
    mats["diffuser_gap"] = make_principled("HVAC_Diffuser_ShadowGap", "#2D2E30", rough=0.85)

    # Sanitary, fixture & AEG appliance materials for Level 3 Bathroom
    mats["ceramic_white"] = make_principled("Ceramic_White_Glossy", "#F4F3EF", rough=0.09, spec=0.65)
    mats["brushed_steel"] = make_principled("Metal_Brushed_Steel", "#C4C3BE", rough=0.22, metallic=0.92)
    mats["flush_plate_taupe"] = make_principled("Bath_FlushPlate_Taupe", "#655A4F", rough=0.36, metallic=0.32)
    mats["black_rubber"] = make_principled("Rubber_Dark_Matte", "#1D1E21", rough=0.55)
    mats["aeg_white"] = make_principled("Appliance_White_Enamel", "#F0F0ED", rough=0.20, spec=0.55)
    mats["aeg_black_gloss"] = make_principled("Appliance_Black_Glass", "#121316", rough=0.08, spec=0.80)
    mats["aeg_dark_drum"] = make_principled("Appliance_Dark_Drum", "#2C2F34", rough=0.28, metallic=0.78)

    # Warm butter-cream opal glass globe (Zara Home insp_028! Controlled emission so specular gloss & form read cleanly!)
    m_sconce = bpy.data.materials.new("Light_Sconce_WarmGlow")
    m_sconce.use_nodes = True
    bsdf_sc = m_sconce.node_tree.nodes["Principled BSDF"]
    bsdf_sc.inputs["Base Color"].default_value = (*srgb("#EFE0B8"), 1.0)
    bsdf_sc.inputs["Roughness"].default_value = 0.22
    if "Specular IOR Level" in bsdf_sc.inputs:
        bsdf_sc.inputs["Specular IOR Level"].default_value = 0.62
    if "Emission Color" in bsdf_sc.inputs:
        bsdf_sc.inputs["Emission Color"].default_value = (*srgb("#FFE2A8"), 1.0)
        bsdf_sc.inputs["Emission Strength"].default_value = 1.95
    mats["sconce_glow"] = m_sconce

    # Clear tempered shower enclosure glass (slight subtle green-clear glass tint, zero TIR dark artifacts!)
    m_sh_glass = bpy.data.materials.new("Glass_Shower_Clear")
    m_sh_glass.use_nodes = True
    nt_s = m_sh_glass.node_tree
    nt_s.nodes.clear()
    out_s = nt_s.nodes.new("ShaderNodeOutputMaterial")
    mix_s = nt_s.nodes.new("ShaderNodeMixShader")
    tr_s = nt_s.nodes.new("ShaderNodeBsdfTransparent")
    tr_s.inputs["Color"].default_value = (0.93, 0.965, 0.96, 1.0)
    gl_s = nt_s.nodes.new("ShaderNodeBsdfGlossy")
    gl_s.inputs["Color"].default_value = (0.95, 0.99, 0.98, 1.0)
    gl_s.inputs["Roughness"].default_value = 0.03
    lp_s = nt_s.nodes.new("ShaderNodeLightPath")
    lw_s = nt_s.nodes.new("ShaderNodeLayerWeight")
    lw_s.inputs["Blend"].default_value = 0.28
    mp_s = nt_s.nodes.new("ShaderNodeMath")
    mp_s.operation = "POWER"
    mp_s.inputs[1].default_value = 2.6
    ms_s = nt_s.nodes.new("ShaderNodeMath")
    ms_s.operation = "MULTIPLY_ADD"
    ms_s.inputs[1].default_value = 0.14
    ms_s.inputs[2].default_value = 0.04
    msub_s = nt_s.nodes.new("ShaderNodeMath")
    msub_s.operation = "SUBTRACT"
    msub_s.inputs[0].default_value = 1.0
    mmul_s = nt_s.nodes.new("ShaderNodeMath")
    mmul_s.operation = "MULTIPLY"
    nt_s.links.new(lw_s.outputs["Facing"], mp_s.inputs[0])
    nt_s.links.new(mp_s.outputs["Value"], ms_s.inputs[0])
    nt_s.links.new(lp_s.outputs["Is Shadow Ray"], msub_s.inputs[1])
    nt_s.links.new(ms_s.outputs["Value"], mmul_s.inputs[0])
    nt_s.links.new(msub_s.outputs["Value"], mmul_s.inputs[1])
    nt_s.links.new(mmul_s.outputs["Value"], mix_s.inputs["Fac"])
    nt_s.links.new(tr_s.outputs["BSDF"], mix_s.inputs[1])
    nt_s.links.new(gl_s.outputs["BSDF"], mix_s.inputs[2])
    nt_s.links.new(mix_s.outputs["Shader"], out_s.inputs["Surface"])
    mats["shower_glass"] = m_sh_glass

    # Clear architectural glass (LayerWeight Facing avoids backface TIR black artifacts at steep angles!)
    m_glass = bpy.data.materials.new("Glass_Window_Clear")
    m_glass.use_nodes = True
    nt = m_glass.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    mix = nt.nodes.new("ShaderNodeMixShader")
    transp = nt.nodes.new("ShaderNodeBsdfTransparent")
    transp.inputs["Color"].default_value = (0.95, 0.975, 1.0, 1.0)
    glossy = nt.nodes.new("ShaderNodeBsdfGlossy")
    glossy.inputs["Color"].default_value = (0.95, 0.98, 1.0, 1.0)
    glossy.inputs["Roughness"].default_value = 0.04
    lp = nt.nodes.new("ShaderNodeLightPath")
    lw = nt.nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.25
    # Subtle reflection (2% head-on -> 12% grazing), zero Total Internal Reflection cutoff on backfaces
    math_pow = nt.nodes.new("ShaderNodeMath")
    math_pow.operation = "POWER"
    math_pow.inputs[1].default_value = 3.0
    math_scale = nt.nodes.new("ShaderNodeMath")
    math_scale.operation = "MULTIPLY_ADD"
    math_scale.inputs[1].default_value = 0.10
    math_scale.inputs[2].default_value = 0.02
    # Shadows pass straight through glass so real sunlight illuminates the loft!
    math_sub = nt.nodes.new("ShaderNodeMath")
    math_sub.operation = "SUBTRACT"
    math_sub.inputs[0].default_value = 1.0
    math_mul = nt.nodes.new("ShaderNodeMath")
    math_mul.operation = "MULTIPLY"
    nt.links.new(lw.outputs["Facing"], math_pow.inputs[0])
    nt.links.new(math_pow.outputs["Value"], math_scale.inputs[0])
    nt.links.new(lp.outputs["Is Shadow Ray"], math_sub.inputs[1])
    nt.links.new(math_scale.outputs["Value"], math_mul.inputs[0])
    nt.links.new(math_sub.outputs["Value"], math_mul.inputs[1])
    nt.links.new(math_mul.outputs["Value"], mix.inputs["Fac"])
    nt.links.new(transp.outputs["BSDF"], mix.inputs[1])
    nt.links.new(glossy.outputs["BSDF"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
    mats["clear_glass"] = m_glass

    # Frosted glass for 3-panel mezzanine balustrade (Photos 9, 11, 13)
    m_frost = bpy.data.materials.new("Glass_Mezzanine_Frosted")
    m_frost.use_nodes = True
    nt = m_frost.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*srgb("#E2E4E3"), 1.0)
    bsdf.inputs["Roughness"].default_value = 0.48
    if "Transmission Weight" in bsdf.inputs:
        bsdf.inputs["Transmission Weight"].default_value = 0.55
    bsdf.inputs["Alpha"].default_value = 0.78
    mats["frosted_glass"] = m_frost

    # Subtle reference ghost material (hidden by default)
    m_ref = make_principled("Ref_LiDAR_Fixture_Ghost", "#5B8FB9", rough=0.65)
    m_ref.node_tree.nodes["Principled BSDF"].inputs["Alpha"].default_value = 0.28
    mats["ref_ghost"] = m_ref

    # --- Full-Home Furnishing PBR Materials ---
    mats["verde_alpi"] = make_pbr_image_mat("Stone_Verde_Alpi", "verde_alpi", normal_strength=0.30, spec=0.58)
    mats["kendo_stone"] = make_pbr_image_mat("Stone_Kendo_Light", "kendo_stone", normal_strength=0.38, spec=0.44)
    mats["kitchen_grey_stone"] = make_pbr_image_mat("Stone_Kitchen_Grey", "kitchen_grey_stone", normal_strength=0.40, spec=0.48)
    mats["charred_wood"] = make_pbr_image_mat("Wood_Charred_ShouSugiBan", "charred_wood", normal_strength=0.65, spec=0.38)
    mats["raw_stainless_plate"] = make_pbr_image_mat("Metal_Raw_Stainless_Plate", "raw_stainless_plate", normal_strength=0.22, spec=0.65, metallic=0.94)
    mats["burgundy_tile"] = make_pbr_image_mat("Tile_Kitchen_Burgundy", "burgundy_tile", normal_strength=0.88, spec=0.72)
    mats["burgundy_sofa"] = make_pbr_image_mat("Fabric_Muted_Burgundy_Sofa", "burgundy_sofa", normal_strength=0.72, spec=0.16)
    mats["boucle_oatmeal"] = make_pbr_image_mat("Fabric_Boucle_Oatmeal", "boucle_oatmeal", normal_strength=0.65, spec=0.20)
    mats["walnut_veneer"] = make_pbr_image_mat("Wood_Walnut_Veneer", "walnut_veneer", normal_strength=0.22, spec=0.52)

    # Museum-Grade 8-Piece Fine-Art Gallery Atlas (4096x2048 A0..A7 + Impasto/Relief Normal Map!)
    m_art = bpy.data.materials.new("Art_Gallery_Atlas")
    m_art.use_nodes = True
    nt_a = m_art.node_tree
    bsdf_a = nt_a.nodes["Principled BSDF"]
    bsdf_a.inputs["Roughness"].default_value = 0.68
    if "Specular IOR Level" in bsdf_a.inputs:
        bsdf_a.inputs["Specular IOR Level"].default_value = 0.30
    tc_a = nt_a.nodes.new("ShaderNodeTexCoord")
    tex_a = nt_a.nodes.new("ShaderNodeTexImage")
    tex_a.image = bpy.data.images.load(os.path.join(TEX_DIR, "art_gallery_atlas.png"), check_existing=True)
    tex_a.image.colorspace_settings.name = "sRGB"
    nt_a.links.new(tc_a.outputs["UV"], tex_a.inputs["Vector"])
    nt_a.links.new(tex_a.outputs["Color"], bsdf_a.inputs["Base Color"])
    art_norm_p = os.path.join(TEX_DIR, "art_gallery_norm.png")
    if os.path.exists(art_norm_p):
        tex_an = nt_a.nodes.new("ShaderNodeTexImage")
        tex_an.image = bpy.data.images.load(art_norm_p, check_existing=True)
        tex_an.image.colorspace_settings.name = "Non-Color"
        nmap_a = nt_a.nodes.new("ShaderNodeNormalMap")
        nmap_a.inputs["Strength"].default_value = 0.55
        nt_a.links.new(tc_a.outputs["UV"], tex_an.inputs["Vector"])
        nt_a.links.new(tex_an.outputs["Color"], nmap_a.inputs["Color"])
        nt_a.links.new(nmap_a.outputs["Normal"], bsdf_a.inputs["Normal"])
    mats["art_atlas"] = m_art

    # Glowing 34" Ultrawide Architectural Workspace Monitor Screen (L2 Mezzanine Desk)
    m_mon = bpy.data.materials.new("Screen_Monitor_UI")
    m_mon.use_nodes = True
    nt_m = m_mon.node_tree
    bsdf_m = nt_m.nodes["Principled BSDF"]
    bsdf_m.inputs["Roughness"].default_value = 0.14
    tc_m = nt_m.nodes.new("ShaderNodeTexCoord")
    tex_m = nt_m.nodes.new("ShaderNodeTexImage")
    tex_m.image = bpy.data.images.load(os.path.join(TEX_DIR, "monitor_ui.png"), check_existing=True)
    tex_m.image.colorspace_settings.name = "sRGB"
    nt_m.links.new(tc_m.outputs["UV"], tex_m.inputs["Vector"])
    nt_m.links.new(tex_m.outputs["Color"], bsdf_m.inputs["Base Color"])
    if "Emission Color" in bsdf_m.inputs:
        nt_m.links.new(tex_m.outputs["Color"], bsdf_m.inputs["Emission Color"])
        bsdf_m.inputs["Emission Strength"].default_value = 0.90
    mats["monitor_screen"] = m_mon

    # Architectural mirror & warm 2700K indirect LED strip glow
    mats["mirror"] = make_principled("Mirror_Architectural", "#E8ECEC", rough=0.02, metallic=0.98, spec=0.80)
    m_led = bpy.data.materials.new("LED_Warm_2700K")
    m_led.use_nodes = True
    bsdf_l = m_led.node_tree.nodes["Principled BSDF"]
    bsdf_l.inputs["Base Color"].default_value = (*srgb("#FFE8C4"), 1.0)
    bsdf_l.inputs["Roughness"].default_value = 0.30
    if "Emission Color" in bsdf_l.inputs:
        bsdf_l.inputs["Emission Color"].default_value = (*srgb("#FFD9A8"), 1.0)
        bsdf_l.inputs["Emission Strength"].default_value = 4.5
    mats["led_warm_glow"] = m_led

    # Smoked-glass tubular pendant (1A WC) & sheer linen drapery (zero dark TIR!)
    m_smk = bpy.data.materials.new("Glass_Smoked_Pendant")
    m_smk.use_nodes = True
    bsdf_sm = m_smk.node_tree.nodes["Principled BSDF"]
    bsdf_sm.inputs["Base Color"].default_value = (*srgb("#2A221B"), 1.0)
    bsdf_sm.inputs["Roughness"].default_value = 0.08
    bsdf_sm.inputs["Alpha"].default_value = 0.42
    mats["smoked_glass"] = m_smk

    mats["amber_glass"] = make_principled("Glass_Amber_Dispenser", "#6B3414", rough=0.14, spec=0.68)

    # Sheer warm-linen curtains (transparent-diffuse mix so daylight passes smoothly through fabric!)
    m_sheer = bpy.data.materials.new("Fabric_Sheer_Linen")
    m_sheer.use_nodes = True
    nt_sh = m_sheer.node_tree
    nt_sh.nodes.clear()
    out_sh = nt_sh.nodes.new("ShaderNodeOutputMaterial")
    mix_sh = nt_sh.nodes.new("ShaderNodeMixShader")
    diff_sh = nt_sh.nodes.new("ShaderNodeBsdfDiffuse")
    diff_sh.inputs["Color"].default_value = (*srgb("#F2EDE4"), 1.0)
    diff_sh.inputs["Roughness"].default_value = 0.90
    trans_sh = nt_sh.nodes.new("ShaderNodeBsdfTransparent")
    trans_sh.inputs["Color"].default_value = (*srgb("#F5F1EA"), 1.0)
    lp_sh = nt_sh.nodes.new("ShaderNodeLightPath")
    mix_fac = nt_sh.nodes.new("ShaderNodeMix")
    mix_fac.data_type = "FLOAT"
    mix_fac.inputs[2].default_value = 0.46  # 46% transparent to camera rays (soft architectural sheer)
    mix_fac.inputs[3].default_value = 0.85  # 85% light transmission for shadow rays so rooms stay bright!
    nt_sh.links.new(lp_sh.outputs["Is Shadow Ray"], mix_fac.inputs["Factor"])
    nt_sh.links.new(mix_fac.outputs[0], mix_sh.inputs["Fac"])
    nt_sh.links.new(diff_sh.outputs["BSDF"], mix_sh.inputs[1])
    nt_sh.links.new(trans_sh.outputs["BSDF"], mix_sh.inputs[2])
    nt_sh.links.new(mix_sh.outputs["Shader"], out_sh.inputs["Surface"])
    mats["sheer_linen"] = m_sheer

    # --- Moodboard-Grounded Mid-Century Warm Walnut, Oxidized Bronze & Tactile Earth Palette ---
    # Unified Built-In Millwork Spine: Rich Crown-Cut Warm Walnut (walnut_veneer, matching insp_006/010/054/061!)
    mats["eucalyptus_matte"] = mats["walnut_veneer"]
    mats["cashmere_matte"] = mats["walnut_veneer"]
    mats["oxidized_bronze"] = make_pbr_image_mat("Slab_Oxidized_Bronze", "oxidized_bronze", normal_strength=0.45, spec=0.52)

    # Ribbed Washi / Akari / George Nelson Rice-Paper Lantern Material (insp_027, 033, 048, 053)
    m_lan = make_pbr_image_mat("Lantern_Washi_Paper", "paper_lantern", normal_strength=0.75, spec=0.16, tex_scale=1.0)
    nt_lan = m_lan.node_tree
    bsdf_lan = nt_lan.nodes["Principled BSDF"]
    for node_l in nt_lan.nodes:
        if node_l.type == "TEX_IMAGE" and node_l.image and "paper_lantern_col" in node_l.image.name:
            if "Emission Color" in bsdf_lan.inputs:
                nt_lan.links.new(node_l.outputs["Color"], bsdf_lan.inputs["Emission Color"])
                bsdf_lan.inputs["Emission Strength"].default_value = 0.55
            break
    mats["paper_lantern"] = m_lan

    # PBR Textiles, Dark Smoked Oak Joinery & Bespoke Moodboard Wool Rugs
    mats["chenille_terracotta"] = make_pbr_image_mat("Fabric_Espresso_Velvet", "chenille_terracotta", normal_strength=0.55, spec=0.24)
    mats["velvet_espresso"] = mats["chenille_terracotta"]
    mats["boucle_ochre"] = make_pbr_image_mat("Fabric_Moss_Boucle", "boucle_ochre", normal_strength=0.75, spec=0.20)
    mats["boucle_moss"] = mats["boucle_ochre"]
    mats["smoked_oak_cab"] = make_pbr_image_mat("Wood_Smoked_Oak_Joinery", "smoked_oak_cabinet", normal_strength=0.45, spec=0.46)
    mats["cotton_graph"] = make_pbr_image_mat("Fabric_Cotton_Graph", "cotton_graph", normal_strength=0.45, spec=0.18)
    mats["rug_l1_albers"] = make_pbr_image_mat("Rug_L1_Albers", "rug_l1_albers", normal_strength=0.72, spec=0.14)
    mats["rug_l2_berber"] = make_pbr_image_mat("Rug_L2_Berber", "rug_l2_berber", normal_strength=0.80, spec=0.12)
    mats["rug_l3_master"] = make_pbr_image_mat("Rug_L3_Master", "rug_l3_master", normal_strength=0.75, spec=0.14)
    mats["rug_l3_kids"]   = make_pbr_image_mat("Rug_L3_Kids", "rug_l3_kids", normal_strength=0.78, spec=0.14)

    # Bauhaus & Mid-Century Metals, Distressed Saddle Leathers, Ceramics & Textiles
    mats["chrome_steel"] = make_principled("Metal_Bauhaus_Chrome", "#D2D6D9", rough=0.14, metallic=0.96, spec=0.70)
    mats["anodized_alum"] = make_principled("Metal_Anodized_Alum", "#BFC3C6", rough=0.28, metallic=0.88, spec=0.55)
    mats["aged_brass"] = make_principled("Metal_Aged_Brass", "#B68E49", rough=0.28, metallic=0.90, spec=0.65)
    mats["black_leather"] = make_principled("Leather_Black_Saddle", "#1E1F22", rough=0.36, spec=0.52, bump_scale=55.0, bump_str=0.03)
    mats["cognac_leather"] = make_principled("Leather_Cognac_Saddle", "#6E3419", rough=0.44, spec=0.48, bump_scale=48.0, bump_str=0.04)
    mats["tobacco_nubuck"] = make_principled("Nubuck_Tobacco_Cognac", "#8D4D2E", rough=0.68, spec=0.26, bump_scale=65.0, bump_str=0.045)
    mats["velvet_clay_rose"] = make_principled("Velvet_Terracotta_Clay", "#8C4A38", rough=0.74, spec=0.22, bump_scale=75.0, bump_str=0.045)
    mats["charcoal_slat"] = make_principled("Wood_Charcoal_Acoustic", "#24211E", rough=0.78, spec=0.22)
    mats["lacquer_ochre"] = make_principled("Lacquer_Muted_Amber", "#A6773B", rough=0.40, spec=0.44)
    mats["vermilion_gloss"] = make_principled("Lacquer_Aged_Bronze", "#48362D", rough=0.32, spec=0.50)
    mats["lacquer_cobalt"] = make_principled("Lacquer_Dusty_Slate", "#4A6177", rough=0.36, spec=0.46)
    mats["lacquer_marigold"] = make_principled("Lacquer_Warm_Clay", "#A65E4A", rough=0.36, spec=0.46)
    mats["pegboard_chalk"] = make_principled("Metal_Pegboard_Chalk", "#EAE4D7", rough=0.50, spec=0.36)

    # Honey Oak & Calm Organic Bedroom Textiles (matching insp_005, 009, 055, 083!)
    mats["birch_honey"] = make_principled("Wood_Birch_Honey", "#C49A6C", rough=0.42, spec=0.44, bump_scale=26.0, bump_str=0.035)
    mats["eucalyptus_meadow"] = mats["birch_honey"]
    mats["oak_natural"] = mats["birch_honey"]
    mats["birch_cream"] = mats["pegboard_chalk"]
    mats["linen_moss_deep"] = make_principled("Linen_Rumpled_Oatmeal", "#EAE2D3", rough=0.86, spec=0.14, bump_scale=75.0, bump_str=0.05)
    mats["velvet_oxblood"] = make_principled("Velvet_Deep_Oxblood", "#5C2421", rough=0.78, spec=0.20, bump_scale=75.0, bump_str=0.05)
    mats["wool_flannel_olive"] = mats["velvet_clay_rose"]
    mats["drape_olive_umber"] = make_principled("Linen_Rust_Umber_Drape", "#6E352A", rough=0.86, spec=0.14)
    mats["wool_cobalt"] = make_principled("Wool_Dusty_Slate", "#4F6477", rough=0.84, spec=0.16, bump_scale=85.0, bump_str=0.06)
    mats["wool_poppy"] = make_principled("Wool_Dusty_Clay", "#A65E4A", rough=0.84, spec=0.16, bump_scale=85.0, bump_str=0.06)
    mats["wool_marigold"] = make_principled("Wool_Warm_Caramel", "#B58246", rough=0.84, spec=0.16, bump_scale=85.0, bump_str=0.06)
    mats["wool_indigo"] = make_principled("Wool_Deep_Taupe", "#4C443C", rough=0.85, spec=0.15)
    mats["rug_oatmeal"] = mats["rug_l1_albers"]
    mats["linen_white"] = make_principled("Linen_Raw_Flax", "#EAE2D4", rough=0.86, spec=0.15)
    mats["linen_sage"] = make_principled("Linen_Smoked_Olive", "#555B4D", rough=0.86, spec=0.14)
    mats["linen_terra"] = make_principled("Linen_Warm_Camel", "#A86E44", rough=0.86, spec=0.14)
    mats["felt_charcoal"] = make_principled("Fabric_Charcoal_Felt", "#252629", rough=0.88, spec=0.16)
    mats["ceramic_matte"] = make_principled("Ceramic_Stoneware_Chalk", "#E2DBD0", rough=0.56, spec=0.40)
    mats["ceramic_oxblood"] = make_principled("Ceramic_Glazed_DarkUmber", "#482921", rough=0.26, spec=0.60)
    mats["olive_foliage"] = make_principled("Foliage_Olive_Botanical", "#495D42", rough=0.56, spec=0.34)
    mats["soil_dark"] = make_principled("Soil_Planter_Dark", "#2A211A", rough=0.94)
    mats["book_sand"] = make_principled("Book_Sand", "#DDD3C2", rough=0.62)
    mats["book_charcoal"] = make_principled("Book_Charcoal", "#2A2826", rough=0.62)
    mats["book_terra"] = make_principled("Book_Rust", "#9B563E", rough=0.62)
    mats["book_sage"] = make_principled("Book_Olive", "#545E4C", rough=0.62)
    mats["book_cobalt"] = make_principled("Book_Slate", "#485E72", rough=0.62)
    mats["book_ochre"] = make_principled("Book_Amber", "#B48448", rough=0.62)

    return mats


# =============================================================================
# 4. STRUCTURAL SHELL, PILASTERS, L3 CORBEL LEDGES & RIBBED CONCRETE CEILING
# =============================================================================
def build_structure(mats, cols):
    col_struct = cols["struct"]
    col_left = cols["cut_left"]
    col_ceil = cols["cut_ceil"]

    # --- Party Walls (Left in cutaway collection, Right in main structure) ---
    # Left wall X = -OUTER_T .. 0.000
    add_box_bounds(
        "OuterWall_Left", -OUTER_T, X_MIN, 0.0, Y_WIN + OUTER_T,
        -0.18, Z_ROOF_TOP, col_left, mats["plaster"]
    )
    # Right wall X = X_MAX .. X_MAX + OUTER_T
    add_box_bounds(
        "OuterWall_Right", X_MAX, X_MAX + OUTER_T, 0.0, Y_WIN + OUTER_T,
        -0.18, Z_ROOF_TOP, col_struct, mats["plaster"]
    )

    # --- Back Corridor Wall (Y = -0.18 .. Y_BACK = 0.100, thick exterior wall for deep entry door reveal!) ---
    # Level 1 portion with recessed Main Entry Door opening (IMG_6041: X = 0.44 .. 1.28, H = 2.04)
    # Recessed door slab sits at Y = -0.06 m inside the thick 28 cm corridor wall!
    add_wall_with_opening(
        "BackWall_L1", "X", -0.18, Y_BACK, X_MIN, X_MAX, Z_L1, Z_L2,
        ENTRY_DOOR_X0, ENTRY_DOOR_X1, 2.040, col_struct, mats["plaster"],
        frame_mat=None, door_panel_mat=None, door_closed=False
    )
    # Recessed grey armored entry door frame, slab, door closer & stainless lever handle (exact IMG_6041!)
    # Non-overlapping frame joints (jambs stop at 2.040 - ed_ft so top corners have zero coplanar z-fighting!)
    ed_y = -0.050
    ed_ft = 0.042
    add_box_bounds("EntryDoor_Frame_L", ENTRY_DOOR_X0, ENTRY_DOOR_X0 + ed_ft, ed_y - 0.04, ed_y + 0.042, Z_L1 + 0.018, 2.040 - ed_ft, col_struct, mats["entry_door_frame"], bevel=0.002)
    add_box_bounds("EntryDoor_Frame_R", ENTRY_DOOR_X1 - ed_ft, ENTRY_DOOR_X1, ed_y - 0.04, ed_y + 0.042, Z_L1 + 0.018, 2.040 - ed_ft, col_struct, mats["entry_door_frame"], bevel=0.002)
    add_box_bounds("EntryDoor_Frame_T", ENTRY_DOOR_X0, ENTRY_DOOR_X1, ed_y - 0.04, ed_y + 0.042, 2.040 - ed_ft, 2.040, col_struct, mats["entry_door_frame"], bevel=0.002)
    add_box_bounds("EntryDoor_Threshold", ENTRY_DOOR_X0, ENTRY_DOOR_X1, ed_y - 0.04, ed_y + 0.048, Z_L1, Z_L1 + 0.018, col_struct, mats["aluminum"])
    add_box_bounds(
        "EntryDoor_Slab", ENTRY_DOOR_X0 + ed_ft + 0.002, ENTRY_DOOR_X1 - ed_ft - 0.002,
        ed_y - 0.032, ed_y + 0.024, Z_L1 + 0.020, 2.040 - ed_ft - 0.002, col_struct, mats["entry_door"], bevel=0.002
    )
    # Opaque corridor backing behind door so zero sky light leaks around the 2 mm shadow reveal
    add_box_bounds("EntryDoor_CorridorBack", ENTRY_DOOR_X0 - 0.02, ENTRY_DOOR_X1 + 0.02, -0.18, -0.12, Z_L1, 2.06, col_struct, mats["entry_door_frame"])
    # Door closer at top-left (closet side, +X) & lever handle + lock cylinders on right (mirror wall side, -X) per IMG_6041
    add_box_bounds("EntryDoor_Closer", ENTRY_DOOR_X1 - 0.27, ENTRY_DOOR_X1 - 0.07, ed_y + 0.024, ed_y + 0.074, 1.94, 1.992, col_struct, mats["aluminum"], bevel=0.002)
    add_box_bounds("EntryDoor_HandlePlate", ENTRY_DOOR_X0 + 0.06, ENTRY_DOOR_X0 + 0.105, ed_y + 0.024, ed_y + 0.038, 0.99, 1.035, col_struct, mats["aluminum"])
    add_box_bounds("EntryDoor_HandleLever", ENTRY_DOOR_X0 + 0.075, ENTRY_DOOR_X0 + 0.195, ed_y + 0.062, ed_y + 0.082, 1.005, 1.023, col_struct, mats["aluminum"], bevel=0.003)
    add_box_bounds("EntryDoor_Deadbolt", ENTRY_DOOR_X0 + 0.065, ENTRY_DOOR_X0 + 0.100, ed_y + 0.024, ed_y + 0.038, 1.33, 1.365, col_struct, mats["aluminum"])

    # Level 2 & 3 continuous back wall (no exterior doors on L2/L3)
    add_box_bounds(
        "BackWall_L2_L3", X_MIN, X_MAX, -0.18, Y_BACK,
        Z_L2, Z_ROOF_TOP, col_struct, mats["plaster"]
    )

    # --- Front Facade Window Piers (Left X = 0..0.662, Right X = 5.053..5.538) ---
    # Full height L1 -> Roof
    add_box_bounds(
        "FrontPier_Left", X_MIN, WIN_X0, Y_PIER, Y_WIN + OUTER_T,
        -0.18, Z_ROOF_TOP, col_struct, mats["plaster"]
    )
    add_box_bounds(
        "FrontPier_Right", WIN_X1, X_MAX, Y_PIER, Y_WIN + OUTER_T,
        -0.18, Z_ROOF_TOP, col_struct, mats["plaster"]
    )
    # Flush round HVAC diffuser on upper right front pier (visible in IMG_6040!)
    add_flush_diffuser("Diffuser_L1_RightPier", (5.29, Y_PIER - 0.001, 3.74), "Y", col_struct, mats, radius=0.078)

    # --- Front Facade Solid Parapet Walls & Spandrels (NO false deep caves under sills!) ---
    # 1) L1 Solid Parapet Wall underneath L1 cognac sill — FLUSH with front piers (Y = Y_PIER = 8.637, continuous wall!)
    add_box_bounds(
        "FrontSpandrel_L1_Parapet", WIN_X0, WIN_X1, Y_PIER, Y_WIN + OUTER_T,
        -0.18, 0.650, col_struct, mats["plaster"]
    )
    # 2) L1 Window Lintel + L2/L3 Floor Slab Edge (Y = Y_WIN -> exterior, Z = 4.020 .. Z_L3)
    add_box_bounds(
        "FrontSpandrel_L1_Lintel", WIN_X0, WIN_X1, Y_WIN - 0.02, Y_WIN + OUTER_T,
        4.020, Z_L3, col_struct, mats["plaster"]
    )
    # 3) L3 Solid Parapet Wall underneath L3 cognac sills (Y = Y_PARAPET 8.685 -> exterior, Z = Z_L3 .. 5.050)
    add_box_bounds(
        "FrontSpandrel_L3_Parapet", WIN_X0, WIN_X1, Y_PARAPET, Y_WIN + OUTER_T,
        Z_L3, 5.050, col_struct, mats["l3_wall"]
    )
    # 4) L3 Window Top Spandrel above tall pocket window (Z = 6.980 .. Z_ROOF_TOP, matching IMG_6044!)
    add_box_bounds(
        "FrontSpandrel_L3_Top", WIN_X0, WIN_X1, Y_WIN - 0.02, Y_WIN + OUTER_T,
        6.980, Z_ROOF_TOP, col_ceil, mats["l3_wall"]
    )
    # Warm creamy-ivory L3 paint liners strictly proud by 1 mm inside L3 rooms (ZERO coplanar z-fighting with outer walls/piers!)
    add_box_bounds("L3_WallSkin_Left", X_MIN + 0.001, X_MIN + 0.004, Y_BACK + 0.005, Y_PIER - 0.005, Z_L3, 6.122, col_left, mats["l3_wall"])
    add_box_bounds("L3_WallSkin_Right_Bedroom", X_MAX - 0.004, X_MAX - 0.001, L3_BATH_Y1 + PART_T + 0.001, Y_PIER - 0.005, Z_L3, 6.122, col_struct, mats["l3_wall"])
    add_box_bounds("L3_WallSkin_Right_Laundry", X_MAX - 0.004, X_MAX - 0.001, Y_BACK + 0.005, L3_STAIR_Y1 - 0.001, Z_L3, Z_L3_SOFFIT_BACK - 0.242, col_struct, mats["l3_wall"])
    add_box_bounds("L3_WallSkin_Back", X_MIN + 0.005, X_MAX - 0.005, Y_BACK + 0.001, Y_BACK + 0.004, Z_L3, Z_L3_SOFFIT_BACK - 0.242, col_struct, mats["l3_wall"])
    add_box_bounds("L3_WallSkin_FrontPierL", X_MIN + 0.005, WIN_X0 - 0.001, Y_PIER - 0.004, Y_PIER - 0.001, Z_L3, 6.140, col_struct, mats["l3_wall"])
    add_box_bounds("L3_WallSkin_FrontPierL_Rev", WIN_X0 + 0.001, WIN_X0 + 0.004, Y_PIER, Y_WIN - 0.030, Z_L3, Z_L3_CEIL_TOP - 0.006, col_struct, mats["l3_wall"])
    add_box_bounds("L3_WallSkin_FrontPierR", WIN_X1 + 0.001, X_MAX - 0.005, Y_PIER - 0.004, Y_PIER - 0.001, Z_L3, 6.140, col_struct, mats["l3_wall"])
    add_box_bounds("L3_WallSkin_FrontPierR_Rev", WIN_X1 - 0.004, WIN_X1 - 0.001, Y_PIER, Y_WIN - 0.030, Z_L3, Z_L3_CEIL_TOP - 0.006, col_struct, mats["l3_wall"])

    # --- L1 & L2 Left-Wall HVAC Ceiling Bulkhead ---
    # Runs continuously along X = 0.000 .. 0.555, Y = 1.137 (under L2->L3 stairs) .. 8.637 (window pier), Z = 3.340 .. 4.220!
    add_box_bounds(
        "L1_L2_HVAC_Bulkhead", X_MIN, HVAC_X1, HVAC_Y0, HVAC_Y1,
        HVAC_Z0, Z_L2_CEIL, col_left, mats["plaster"]
    )
    # Two flush round Ergovent plaster diffusers in upper third of the living-room +X face (IMG_6043, IMG_6045, IMG_6046!)
    add_flush_diffuser("Diffuser_L1_HVAC_Front", (HVAC_X1 + 0.001, 8.32, 3.96), "X", col_left, mats, radius=0.092)
    add_flush_diffuser("Diffuser_L1_HVAC_Mid", (HVAC_X1 + 0.001, 4.05, 3.96), "X", col_left, mats, radius=0.092)

    # --- Structural Column Pilasters + 45 deg Corbel Haunches (Photos 7, 8, 12, 14, 22-25) ---
    # L1 Front left pilaster rises vertically into underside of HVAC bulkhead at Z = HVAC_Z0 (exact IMG_6045!)
    add_box_bounds("Pilaster_L1_Left", X_MIN, X_MIN + 0.085, 8.280, Y_PIER, 0.000, HVAC_Z0, col_left, mats["plaster"])
    # L1 Front right pilaster keeps exposed top 45-deg corbel flare into ceiling (exact IMG_6040!)
    pil_pts_l1 = [
        (8.637, 0.000),
        (8.637, Z_L2_CEIL),
        (8.050, Z_L2_CEIL),
        (8.050, 3.880),
        (8.280, 3.650),
        (8.280, 0.000),
    ]
    add_prism_extrude("Pilaster_L1_Right", pil_pts_l1, "X", X_MAX - 0.085, X_MAX, col_struct, mats["plaster"])

    # L1/L2 Back pilasters near back wall (right side boxed behind L1 WC cistern per room_spec.md -> exposed on L2!)
    add_box_bounds("Pilaster_Back_Left", X_MIN, X_MIN + 0.075, Y_BACK, Y_BACK + 0.30, Z_L1, Z_L3, col_left, mats["plaster"])
    add_box_bounds("Pilaster_Back_Right", X_MAX - 0.075, X_MAX, Y_BACK, Y_BACK + 0.30, Z_L2, Z_L3, col_struct, mats["plaster"])

    # L3 Continuous 45-deg Precast Concrete Side-Wall Cornice Ledges (Photos 20, 22, 23, 24, 25!)
    # Left wall ledge (in cut_left so cutaway view opens completely!)
    ledge_left_xz = [
        (X_MIN, 6.120),
        (X_MIN + 0.240, 6.360),
        (X_MIN + 0.240, Z_L3_CEIL_TOP),
        (X_MIN, Z_L3_CEIL_TOP),
    ]
    add_prism_extrude("L3_CorniceLedge_Left", ledge_left_xz, "Y", Y_BACK, Y_PIER, col_left, mats["l3_wall"])

    # Right wall ledge: bedrooms keep the precast 45-deg cornice (Y = 3.29..8.64);
    # bathroom right wall is furred out flush to X = L3_BATH_RIGHT_X (5.298 m), completely flat floor-to-ceiling (user confirmed + IMG_5501!);
    # laundry niche (Y = 0.10..1.22) steps back to original party wall X_MAX (5.538 m) with 24 cm 45-deg chamfer on BOTH east AND south walls (Photo 4!)
    ledge_right_bed_xz = [
        (X_MAX, 6.120),
        (X_MAX, Z_L3_CEIL_TOP),
        (L3_BATH_RIGHT_X, Z_L3_CEIL_TOP),
        (L3_BATH_RIGHT_X, 6.360),
    ]
    add_prism_extrude("L3_CorniceLedge_Right_Bedroom", ledge_right_bed_xz, "Y", L3_BATH_Y1 + PART_T, Y_PIER, col_struct, mats["l3_wall"])
    ledge_right_laundry_xz = [
        (X_MAX, Z_L3_SOFFIT_BACK - 0.240),
        (X_MAX, Z_L3_SOFFIT_BACK),
        (L3_BATH_RIGHT_X, Z_L3_SOFFIT_BACK),
    ]
    add_prism_extrude("L3_CorniceLedge_Right_Laundry", ledge_right_laundry_xz, "Y", Y_BACK, L3_STAIR_Y1, col_struct, mats["l3_wall"])
    ledge_back_laundry_yz = [
        (Y_BACK, Z_L3_SOFFIT_BACK - 0.240),
        (Y_BACK, Z_L3_SOFFIT_BACK),
        (Y_BACK + 0.240, Z_L3_SOFFIT_BACK),
    ]
    add_prism_extrude("L3_CorniceLedge_Back_Laundry", ledge_back_laundry_yz, "X", L3_STAIR_X1 + PART_T, X_MAX - 0.002, col_struct, mats["l3_wall"])

    # L3 Front vertical pilasters beneath the sloped cornice (Photos 22, 23, 25)
    pil_pts_l3 = [
        (8.637, Z_L3),
        (8.637, 6.140),
        (8.100, 6.140),
        (8.280, 5.960),
        (8.280, Z_L3),
    ]
    add_prism_extrude("Pilaster_L3_Left", pil_pts_l3, "X", X_MIN, X_MIN + 0.085, col_left, mats["l3_wall"])
    add_prism_extrude("Pilaster_L3_Right", pil_pts_l3, "X", X_MAX - 0.085, X_MAX, col_struct, mats["l3_wall"])

    # --- L3 Precast Ribbed/Coffered Concrete Roof Ceiling (Photos 22-25 + Bathroom Photos 1-5 & IMG_5501!) ---
    # 1) Main structural roof slab above coffers (Z = 7.066 .. 7.280)
    add_box_bounds(
        "Roof_Slab_Main", -OUTER_T, X_MAX + OUTER_T, -0.10, Y_WIN + OUTER_T,
        Z_L3_CEIL_TOP, Z_ROOF_TOP, col_ceil, mats["concrete_ceil"]
    )
    # 2) Back soffit over stairwell & laundry (Y = 0.10 .. 1.27, Z = 6.703 .. 7.066)
    add_box_bounds(
        "L3_Ceiling_Soffit_Back", X_MIN, X_MAX, Y_BACK, 1.270,
        Z_L3_SOFFIT_BACK, Z_L3_CEIL_TOP, col_ceil, mats["concrete_ceil"]
    )
    # 3) Front L3 Precast Concrete Transverse Girder with RECESSED CEILING POCKET behind it!
    #    Drops low to Z = 6.240 (1.80 m clear above L3 floor, below 6.36 side cornice), blocking most of the upper pane from room (Photos 22, 23, 25, IMG_6044!)
    beam_yz = [
        (L3_WIN_SOFFIT_Y, Z_L3_CEIL_TOP),
        (8.560, Z_L3_CEIL_TOP),
        (8.510, Z_L3_SOFFIT_WIN),
        (8.160, Z_L3_SOFFIT_WIN),
        (L3_WIN_SOFFIT_Y, Z_L3_SOFFIT_WIN + 0.085),
    ]
    add_prism_extrude("L3_Ceiling_WindowConcreteBeam", beam_yz, "X", X_MIN, X_MAX, col_ceil, mats["concrete_ceil"])

    # 4) Deep Precast Concrete Beams spanning X (exact 1.50 m precast pi-slab spacing matching Photos 22, 24 & Bath Photos 1, 3, 5, IMG_5501!)
    #    Beam #1 at Y=2.220 runs directly above bathroom doorway right jamb & shower glass front edge with curved cove on +Y side!
    deep_beam_ys = [2.220, 3.720, 5.220, 6.720]
    beam_bot_z = 6.745
    for idx, by in enumerate(deep_beam_ys):
        if idx == 0:
            # Bathroom beam with smooth curved haunch/cove on its +Y (shower/tub) side (exact IMG_5501 & Photo 5!)
            b_yz = [
                (by - 0.088, Z_L3_CEIL_TOP),
                (by + 0.220, Z_L3_CEIL_TOP),
                (by + 0.145, Z_L3_CEIL_TOP - 0.045),
                (by + 0.095, Z_L3_CEIL_TOP - 0.125),
                (by + 0.072, beam_bot_z + 0.045),
                (by + 0.068, beam_bot_z),
                (by - 0.068, beam_bot_z),
            ]
            # Spans up to furred bath wall cleanly inside bathroom
            add_prism_extrude(
                f"L3_PrecastBeam_X_{idx+1}", b_yz, "X",
                X_MIN + 0.22, L3_BATH_RIGHT_X + 0.02, col_ceil, mats["concrete_ceil"]
            )
        else:
            b_yz = [
                (by - 0.095, Z_L3_CEIL_TOP),
                (by + 0.095, Z_L3_CEIL_TOP),
                (by + 0.065, beam_bot_z),
                (by - 0.065, beam_bot_z),
            ]
            add_prism_extrude(
                f"L3_PrecastBeam_X_{idx+1}", b_yz, "X",
                X_MIN + 0.22, X_MAX - 0.22, col_ceil, mats["concrete_ceil"]
            )

    # 5) Shallow Secondary Transverse Ribs running along Y inside each 1.50 m coffer bay (Photos 1-3, 22, 24!)
    sec_rib_xs = [1.420, 2.520, 3.620, 4.720]
    bay_edges = [1.270, 2.220, 3.720, 5.220, 6.720, L3_WIN_SOFFIT_Y]
    for b_idx in range(len(bay_edges) - 1):
        ya = bay_edges[b_idx] + (0.0 if b_idx == 0 else 0.075)
        yb = bay_edges[b_idx + 1] - (0.075 if b_idx < len(bay_edges) - 2 else 0.0)
        if yb - ya < 0.15:
            continue
        for rx_idx, rx in enumerate(sec_rib_xs):
            add_box_bounds(
                f"L3_SecondaryRib_B{b_idx+1}_R{rx_idx+1}",
                rx - 0.045, rx + 0.045, ya, yb,
                6.915, Z_L3_CEIL_TOP, col_ceil, mats["concrete_ceil"]
            )


# =============================================================================
# 5. LEVEL 1 — GROUND FLOOR (Entry, Coat Closet, WC, Kitchen/Living, Base Slab)
# =============================================================================
def build_level_1(mats, cols):
    col = cols["level1"]

    # Base foundation slab below Z = 0
    add_box_bounds("L1_BaseSlab", -OUTER_T, X_MAX + OUTER_T, -0.18, Y_WIN + OUTER_T, -0.18, -0.008, col, mats["outer_cut"])

    # Main L1 seamless warm-mineral grey microcement floor (stops cleanly at solid parapet wall Y_PARAPET = 8.685!)
    # Shared world-space 2.50 m scale -> continuous monolithic trowel pattern across living, reveal & entry!
    uv_mc = 1.0 / 2.50
    # 1) Living + Kitchen floor (stops cleanly at flush parapet/pier plane Y_PIER = 8.637!)
    add_box_bounds("L1_Floor_Living", X_MIN, X_MAX, L1_SPINE_Y - 0.05, Y_PIER, -0.008, Z_L1, col, mats["poured_floor"], uv_scale=uv_mc)
    # 2) Entry hallway, recessed entry reveal & closet area (X = 0 .. 4.05, Y = -0.06 .. 1.90)
    add_box_bounds("L1_Floor_EntryHall", X_MIN, L1_WC_X, Y_BACK, L1_SPINE_Y - 0.05, -0.008, Z_L1, col, mats["poured_floor"], uv_scale=uv_mc)
    add_box_bounds("L1_Floor_EntryDoorRecess", ENTRY_DOOR_X0, ENTRY_DOOR_X1, -0.08, Y_BACK, -0.008, Z_L1, col, mats["poured_floor"], uv_scale=uv_mc)
    # 3) 1st-floor WC floor (X = 4.05 .. 5.538, Y = 0.10 .. 1.90) — seamless mineral microcement matching flush_wall_v2!
    add_box_bounds("L1_Floor_WC", L1_WC_X, X_MAX, Y_BACK, L1_SPINE_Y - 0.05, -0.008, Z_L1, col, mats["poured_floor"], uv_scale=uv_mc)

    # Under-mezzanine spine wall separating Hallway/WC from Kitchen/Living (Y = 1.899..1.999)
    add_box_bounds(
        "L1_Wall_Spine", L1_HALL_X, X_MAX, L1_SPINE_Y - PART_T * 0.5, L1_SPINE_Y + PART_T * 0.5,
        Z_L1, Z_L1_LOW_CEIL, col, mats["plaster"]
    )
    # Return nib wall framing kitchen left side (X = 1.344..1.444, Y = 1.999..2.746)
    add_box_bounds(
        "L1_Wall_ReturnNib", L1_HALL_X, L1_HALL_X + PART_T, L1_SPINE_Y + PART_T * 0.5, L1_NIB_Y1,
        Z_L1, Z_L1_LOW_CEIL, col, mats["plaster"]
    )

    # Entry Recessed Alcove, Seamless Inverted-L Diffuser Bulkhead & Sliding Coat Closet (exact IMG_6041 + Photo 4!)
    # 1) Seamless inverted-L plaster bulkhead + closet cheek pillar at Y = 0.10 .. 0.758 (flush front face per IMG_6041!)
    inv_l_xz = [
        (ENTRY_CLOSET_X0, Z_L1),
        (ENTRY_CLOSET_X1, Z_L1),
        (ENTRY_CLOSET_X1, Z_L1_LOW_CEIL),
        (DIFF_BOX_X0, Z_L1_LOW_CEIL),
        (DIFF_BOX_X0, DIFF_BOX_Z0),
        (ENTRY_CLOSET_X0, DIFF_BOX_Z0),
    ]
    add_prism_extrude("L1_Entry_DiffuserClosetBulkhead", inv_l_xz, "Y", Y_BACK, L1_CLOSET_Y + 0.04, col, mats["plaster"])
    # 2) Shallow plastered wall backing inside lower switch alcove (protrudes ~14 cm forward of entry door wall per IMG_6041!)
    add_box_bounds(
        "L1_Entry_SwitchBacking", DIFF_BOX_X0, ENTRY_CLOSET_X0, Y_BACK, Y_BACK + 0.14,
        Z_L1, DIFF_BOX_Z0, col, mats["plaster"]
    )
    # Flush circular diffuser on the -X face of the monolithic walnut entry cabinet (same walnut wood plate!)
    add_flush_diffuser("Diffuser_L1_Entry", (DIFF_BOX_X0 - 0.013, 0.44, 1.85), "X", col, mats, radius=0.082, disc_mat=mats["eucalyptus_matte"])

    # 3) Built-in 4-door hinged coat closet (X = 1.682..4.000 = 231.8 cm, 4 x 58 cm flush doors, 2 interior compartments!)
    c_x0, c_x1 = ENTRY_CLOSET_X1 + 0.002, L1_WC_X - PART_T * 0.5
    c_mid = 0.5 * (c_x0 + c_x1)
    c_front_y = 0.772  # 100% flush with entry console walnut cheek panel (ay1 = 0.772)
    c_door_y0 = c_front_y - 0.022
    uv_cl = (1.0 / 0.85, 1.0 / 1.20)
    # Recessed black toe-kick plinth matching adjacent entry cabinet (Z = 0.000..0.065)
    add_box_bounds("L1_Closet_Plinth", c_x0, c_x1, Y_BACK, c_door_y0 - 0.022, Z_L1, 0.065, col, mats["black_steel"])
    # Interior carcass dividing closet cleanly into 2 equal bays (center full-height divider + shelves + hanging rods)
    add_box_bounds("L1_Closet_CarcassBot", c_x0, c_x1, Y_BACK, c_door_y0 - 0.004, 0.065, 0.085, col, mats["cashmere_matte"], uv_scale=uv_cl)
    add_box_bounds("L1_Closet_CarcassTop", c_x0, c_x1, Y_BACK, c_door_y0 - 0.004, Z_L1_LOW_CEIL - 0.022, Z_L1_LOW_CEIL - 0.002, col, mats["cashmere_matte"], uv_scale=uv_cl)
    add_box_bounds("L1_Closet_CarcassSideL", c_x0, c_x0 + 0.020, Y_BACK, c_door_y0 - 0.004, 0.085, Z_L1_LOW_CEIL - 0.022, col, mats["cashmere_matte"], uv_scale=uv_cl)
    add_box_bounds("L1_Closet_CarcassSideR", c_x1 - 0.020, c_x1, Y_BACK, c_door_y0 - 0.004, 0.085, Z_L1_LOW_CEIL - 0.022, col, mats["cashmere_matte"], uv_scale=uv_cl)
    add_box_bounds("L1_Closet_CenterDivider", c_mid - 0.011, c_mid + 0.011, Y_BACK, c_door_y0 - 0.004, 0.085, Z_L1_LOW_CEIL - 0.022, col, mats["cashmere_matte"], uv_scale=uv_cl)
    for bi, (bx0, bx1) in enumerate(((c_x0 + 0.020, c_mid - 0.011), (c_mid + 0.011, c_x1 - 0.020))):
        add_box_bounds(f"L1_Closet_TopShelf_{bi+1}", bx0, bx1, Y_BACK + 0.010, c_door_y0 - 0.020, 1.700, 1.722, col, mats["cashmere_matte"], uv_scale=uv_cl)
        add_box_bounds(f"L1_Closet_ShoeShelf_{bi+1}", bx0, bx1, Y_BACK + 0.010, c_door_y0 - 0.020, 0.290, 0.312, col, mats["cashmere_matte"], uv_scale=uv_cl)
        add_box_bounds(f"L1_Closet_HangRail_{bi+1}", bx0 + 0.010, bx1 - 0.010, 0.415, 0.435, 1.610, 1.632, col, mats["brushed_steel"])
    # Dark shadow-gap reveal behind hinged door seams
    add_box_bounds("L1_Closet_DoorShadow", c_x0 + 0.002, c_x1 - 0.002, c_door_y0 - 0.004, c_door_y0, 0.068, Z_L1_LOW_CEIL - 0.004, col, mats["black_steel"])
    # 4 equal 58 cm flush hinged handleless walnut doors (2 pairs opening the 2 interior compartments!)
    n_cl_doors = 4
    cl_dw = (c_x1 - c_x0) / n_cl_doors
    for i in range(n_cl_doors):
        dx0 = c_x0 + i * cl_dw + 0.0025
        dx1 = c_x0 + (i + 1) * cl_dw - 0.0025
        add_box_bounds(
            f"L1_Closet_Door_{i+1}", dx0, dx1, c_door_y0, c_front_y,
            0.068, Z_L1_LOW_CEIL - 0.003, col, mats["cashmere_matte"], bevel=0.002, uv_scale=uv_cl
        )

    # 1st-Floor WC Partition Wall (X = 4.00..4.10, Y = 0.10..1.899) with Door (Y = 0.92..1.62, H = 2.00)
    add_wall_with_opening(
        "L1_Wall_WC", "Y", L1_WC_X - PART_T * 0.5, L1_WC_X + PART_T * 0.5,
        Y_BACK, L1_SPINE_Y - PART_T * 0.5, Z_L1, Z_L1_LOW_CEIL,
        0.920, 1.620, 2.000, col, mats["plaster"], frame_mat=mats["door_frame"]
    )
    # WC Ceiling Soffit/Bulkhead along X = 5.373..5.538 (exact room_spec.md: 19.5 cm high x 16.5 cm deep)
    add_box_bounds(
        "L1_WC_Soffit", X_MAX - 0.165, X_MAX, Y_BACK, L1_SPINE_Y - PART_T * 0.5,
        Z_L1_LOW_CEIL - 0.195, Z_L1_LOW_CEIL, col, mats["plaster"]
    )


# =============================================================================
# 6. LEVEL 2 — MEZZANINE + L2->L3 FLOOR SLAB WITH STAIRWELL CUTOUT
# =============================================================================
def build_level_2(mats, cols):
    col = cols["level2"]

    # Mezzanine structural deck (Z = 2.140 .. 2.292) + seamless grey microcement floor top (2.292 .. 2.300)
    add_box_bounds("L2_Mezzanine_Slab", X_MIN, X_MAX, Y_BACK, L2_DEPTH_Y - 0.02, Z_L1_LOW_CEIL, Z_L2 - 0.008, col, mats["plaster"])
    add_box_bounds("L2_Mezzanine_Floor", X_MIN, X_MAX, Y_BACK, L2_DEPTH_Y - 0.02, Z_L2 - 0.008, Z_L2, col, mats["poured_floor"], uv_scale=1.0 / 2.50)
    # Black painted steel fascia beam along front edge of mezzanine (matching black steel stairs)
    add_box_bounds("L2_Mezzanine_SteelFascia", X_MIN, X_MAX, L2_DEPTH_Y - 0.04, L2_DEPTH_Y, Z_L1_LOW_CEIL - 0.01, Z_L2 + 0.015, col, mats["black_steel"], bevel=0.003)

    # 3-Panel Frosted Glass Mezzanine Balustrade with black steel frame (X = 0.00 .. 4.44, Y = 3.31..3.35, Z = 2.30..3.30)
    bal_h = 1.000
    rail_y0, rail_y1 = L2_DEPTH_Y - 0.055, L2_DEPTH_Y - 0.010
    # Top & bottom horizontal rails
    add_box_bounds("L2_Balustrade_TopRail", X_MIN, L2_STAIR_OPEN_X, rail_y0, rail_y1, Z_L2 + bal_h - 0.045, Z_L2 + bal_h, col, mats["black_steel"], bevel=0.002)
    add_box_bounds("L2_Balustrade_BotRail", X_MIN, L2_STAIR_OPEN_X, rail_y0, rail_y1, Z_L2, Z_L2 + 0.045, col, mats["black_steel"], bevel=0.002)
    # 4 vertical posts dividing into 3 equal frosted glass bays (stop cleanly between top/bottom rails -> zero z-fighting)
    n_panels = 3
    bay_w = L2_STAIR_OPEN_X / n_panels
    post_t = 0.045
    for i in range(n_panels + 1):
        px = X_MIN + i * bay_w
        px0 = max(X_MIN, px - post_t * 0.5)
        px1 = min(L2_STAIR_OPEN_X, px + post_t * 0.5)
        add_box_bounds(f"L2_Balustrade_Post_{i+1}", px0, px1, rail_y0, rail_y1, Z_L2 + 0.045, Z_L2 + bal_h - 0.045, col, mats["black_steel"], bevel=0.002)
    for i in range(n_panels):
        gx0 = X_MIN + i * bay_w + post_t * 0.5
        gx1 = X_MIN + (i + 1) * bay_w - post_t * 0.5
        gy_mid = 0.5 * (rail_y0 + rail_y1)
        add_box_bounds(f"L2_Balustrade_Glass_{i+1}", gx0, gx1, gy_mid - 0.006, gy_mid + 0.006, Z_L2 + 0.045, Z_L2 + bal_h - 0.045, col, mats["frosted_glass"])

    # L2 -> L3 Structural Ceiling/Floor Slab (Z = 4.220 .. 4.432) with exact Stairwell Cutout!
    # Cutout region: X = L3_STAIR_X0 (1.180) .. L3_STAIR_X1 (4.269), Y = Y_BACK (0.100) .. L3_STAIR_Y1 (1.220)
    z_slab0, z_slab1 = Z_L2_CEIL, Z_L3 - 0.008
    # 1) Main slab forward of stairwell (Y = 1.220 .. Y_PIER + window bay)
    add_box_bounds("L2_L3_Slab_Main", X_MIN, X_MAX, L3_STAIR_Y1, Y_PIER, z_slab0, z_slab1, col, mats["plaster"])
    add_box_bounds("L2_L3_Slab_WinBay", WIN_X0, WIN_X1, Y_PIER, Y_WIN, z_slab0, z_slab1, col, mats["plaster"])
    # 2) Left top stair landing slab (X = 0.000 .. 1.180, Y = 0.100 .. 1.220)
    add_box_bounds("L2_L3_Slab_LandingL", X_MIN, L3_STAIR_X0, Y_BACK, L3_STAIR_Y1, z_slab0, z_slab1, col, mats["plaster"])
    # 3) Right laundry floor slab (X = 4.269 .. 5.538, Y = 0.100 .. 1.220)
    add_box_bounds("L2_L3_Slab_LaundryR", L3_STAIR_X1, X_MAX, Y_BACK, L3_STAIR_Y1, z_slab0, z_slab1, col, mats["plaster"])
    # Flat seamless L2 mezzanine ceiling (Y = 0.10..3.35 stays white plaster; L1 double-height zone gets Thermo-Ayous slats!)


def build_l1_ayous_ceiling(mats, cols):
    """
    Build the Level 1 main living room Thermo-Ayous ("AYOS", doremus.lt) slatted wood ceiling:
      - Extent: ONLY from the window recess (Y = 9.015) back to the mezzanine start (Y = L2_DEPTH_Y = 3.350)
      - Direction: parallel to the front window (planks run along X, rows step along Y)
      - Exact plank width: 10.0 cm (0.100 m), exact gap between planks: 0.5 cm (0.005 m)
      - Varied staggered board lengths (1.15 .. 2.55 m) with crisp 2 mm beveled butt joints & edges
      - Clean architectural cutouts around left HVAC bulkhead (X=0.555), right pilaster corbel (X=5.453, Y>=8.05),
        and front window piers (Y>=8.637 -> trims cleanly into window recess X=0.662..5.053)
      - Single merged bmesh with randomized 8-strip Thermo-Ayous atlas UVs for 1-draw-call Three.js performance!
    """
    import random

    col = cols["level1"]
    z_ceil = Z_L2_CEIL          # 4.220
    z_back0 = z_ceil - 0.015    # 4.205 (1.5 cm dark recessed acoustic/batten shadow backing)
    z_plank0 = z_back0 - 0.018  # 4.187 (1.8 cm solid Thermo-Ayous plank thickness)
    z_plank1 = z_back0          # 4.205
    plank_w = 0.100             # 10.0 cm exact plank width
    gap_w = 0.005               # 0.5 cm exact gap between planks
    pitch = plank_w + gap_w     # 10.5 cm row pitch
    end_gap = 0.0012            # 1.2 mm precision-milled butt-joint reveal between varied-length boards
    chamfer = 0.0022            # 2.2 mm long-edge chamfer for crisp shadow-line catchlights
    end_chamfer = 0.0012        # 1.2 mm subtle end-joint micro-chamfer matching reference photo

    # 1) Recessed matte dark shadow backing behind the 0.5 cm gaps (3 non-overlapping clean zones!)
    add_box_bounds(
        "L1_Ceiling_Ayous_ShadowBack_Main",
        HVAC_X1 + 0.001, X_MAX - 0.001, L2_DEPTH_Y + 0.006, 8.050,
        z_back0, z_ceil - 0.0005, col, mats["ayous_shadow_back"]
    )
    add_box_bounds(
        "L1_Ceiling_Ayous_ShadowBack_PilNotch",
        HVAC_X1 + 0.001, X_MAX - 0.085 - 0.001, 8.050, Y_PIER - 0.001,
        z_back0, z_ceil - 0.0005, col, mats["ayous_shadow_back"]
    )
    add_box_bounds(
        "L1_Ceiling_Ayous_ShadowBack_WinBay",
        WIN_X0 + 0.001, WIN_X1 - 0.001, Y_PIER - 0.001, Y_WIN - 0.022,
        z_back0, z_ceil - 0.0005, col, mats["ayous_shadow_back"]
    )

    # 2) Clean vertical Thermo-Ayous edge closure strip along the mezzanine start line (Y = 3.350)
    #    so viewing from Level 2 Mezzanine shows a crisp 3.3 cm solid Ayous wood fascia return (no raw black edge!)
    add_box_bounds(
        "L1_Ceiling_Ayous_MezzEdge",
        HVAC_X1 + 0.0005, X_MAX - 0.0005, L2_DEPTH_Y, L2_DEPTH_Y + 0.014,
        z_back0, z_ceil - 0.0005, col, mats["ayous_wood"],
        uv_scale=(1.0 / 2.80, 1.0 / 0.80), uv_origin=(0.0, 0.0, 4.165)
    )

    # 3) Build all individual varied-length beveled Thermo-Ayous planks in one clean merged bmesh
    rng = random.Random(31207)
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.verify()
    n_strips = 8

    def add_beveled_board(x0, x1, y0, y1, z0, z1, strip_idx, u_off, flip_u, flip_v):
        if (x1 - x0) < 0.015 or (y1 - y0) < 0.015:
            return
        cx = min(end_chamfer, (x1 - x0) * 0.25)
        cy = min(chamfer, (y1 - y0) * 0.25)
        cz = min(chamfer, (z1 - z0) * 0.30)

        # Bottom chamfered face (4 verts at z0, inset by cx/cy)
        b0 = bm.verts.new((x0 + cx, y0 + cy, z0))
        b1 = bm.verts.new((x1 - cx, y0 + cy, z0))
        b2 = bm.verts.new((x1 - cx, y1 - cy, z0))
        b3 = bm.verts.new((x0 + cx, y1 - cy, z0))
        # Chamfer shoulder ring (4 verts at z0 + cz, full width)
        m0 = bm.verts.new((x0, y0, z0 + cz))
        m1 = bm.verts.new((x1, y0, z0 + cz))
        m2 = bm.verts.new((x1, y1, z0 + cz))
        m3 = bm.verts.new((x0, y1, z0 + cz))
        # Top ring (4 verts at z1)
        t0 = bm.verts.new((x0, y0, z1))
        t1 = bm.verts.new((x1, y0, z1))
        t2 = bm.verts.new((x1, y1, z1))
        t3 = bm.verts.new((x0, y1, z1))

        faces = [
            bm.faces.new((b0, b3, b2, b1)),  # room-facing underside (-Z)
            bm.faces.new((b0, b1, m1, m0)),  # south bottom bevel
            bm.faces.new((b1, b2, m2, m1)),  # east bottom bevel
            bm.faces.new((b2, b3, m3, m2)),  # north bottom bevel
            bm.faces.new((b3, b0, m0, m3)),  # west bottom bevel
            bm.faces.new((m0, m1, t1, t0)),  # south vertical edge
            bm.faces.new((m1, m2, t2, t1)),  # east vertical edge
            bm.faces.new((m2, m3, t3, t2)),  # north vertical edge
            bm.faces.new((m3, m0, t0, t3)),  # west vertical edge
            bm.faces.new((t0, t1, t2, t3)),  # top back face (+Z)
        ]

        # Map board cleanly into its dedicated horizontal Ayous atlas strip (zero cross-strip bleeding!)
        pad_v = 0.009
        v_lo = (strip_idx / n_strips) + pad_v
        v_hi = ((strip_idx + 1) / n_strips) - pad_v
        v_span = v_hi - v_lo
        u_scale = 1.0 / 2.80  # 2.80 m seamless grain repeat along X
        dy = max(y1 - y0, 1e-4)

        for f in faces:
            for lp in f.loops:
                p = lp.vert.co
                u_val = u_off + (p.x - x0) * u_scale
                if flip_u:
                    u_val = -u_val
                t_y = (p.y - y0) / dy
                if flip_v:
                    t_y = 1.0 - t_y
                v_val = v_lo + t_y * v_span
                lp[uv_layer].uv = (u_val, v_val)

    def pick_varied_splits(xa, xb, prev_joints):
        """Partition span [xa, xb] into realistic staggered varied board lengths (1.15 .. 2.55 m)."""
        total = xb - xa
        if total <= 2.35:
            return [(xa, xb)]
        for _ in range(40):
            joints = []
            cur = xa
            ok = True
            while (xb - cur) > 2.55:
                rem = xb - cur
                lo_len = 1.05 if cur > xa else 0.72
                hi_len = min(2.55, rem - 0.72)
                if hi_len <= lo_len:
                    ok = False
                    break
                seg = rng.uniform(lo_len, hi_len)
                jx = cur + seg
                if any(abs(jx - pj) < 0.42 for pj in prev_joints):
                    ok = False
                    break
                joints.append(jx)
                cur = jx
            if ok and len(joints) >= 1:
                pts = [xa] + joints + [xb]
                return [(pts[i], pts[i + 1]) for i in range(len(pts) - 1)]
        # Fallback deterministic stagger if tight constraint
        mid = xa + total * rng.uniform(0.36, 0.64)
        return [(xa, mid), (mid, xb)]

    def add_row_boards(y0, y1, xa, xb, prev_joints, prev_strips):
        segs = pick_varied_splits(xa, xb, prev_joints)
        row_joints = []
        row_strips = []
        last_strip = -1
        for i, (sx0, sx1) in enumerate(segs):
            bx0 = sx0 + (end_gap * 0.5 if i > 0 else 0.0005)
            bx1 = sx1 - (end_gap * 0.5 if i < len(segs) - 1 else 0.0005)
            if i < len(segs) - 1:
                row_joints.append(sx1)
            # Pick a board strip distinct from left neighbor & nearby previous-row board
            avoid = {last_strip}
            if prev_strips:
                avoid.add(prev_strips[min(i, len(prev_strips) - 1)])
            choices = [s for s in range(n_strips) if s not in avoid]
            s_idx = rng.choice(choices)
            last_strip = s_idx
            row_strips.append(s_idx)
            add_beveled_board(
                bx0, bx1, y0, y1, z_plank0, z_plank1,
                strip_idx=s_idx, u_off=rng.random(),
                flip_u=rng.random() > 0.5, flip_v=rng.random() > 0.5
            )
        return row_joints, row_strips

    prev_joints = []
    prev_strips = []
    y_cur = L2_DEPTH_Y  # Start row 0 EXACTLY flush with mezzanine front edge (Y = 3.350 m)!
    y_limit = Y_WIN - 0.025  # 9.027 m (stops cleanly in front of window lintel)

    while y_cur + 0.025 < y_limit:
        y0 = y_cur
        y1 = min(y_cur + plank_w, y_limit)

        if y1 <= 8.050:
            # Main open living ceiling bay: HVAC bulkhead (0.555) -> Right party wall (5.538)
            prev_joints, prev_strips = add_row_boards(y0, y1, HVAC_X1, X_MAX, prev_joints, prev_strips)
        elif y0 < 8.050 < y1:
            # Single row intersecting Pilaster_L1_Right front edge (Y = 8.050, X = 5.453..5.538)
            prev_joints, prev_strips = add_row_boards(y0, y1, HVAC_X1, X_MAX - 0.085, prev_joints, prev_strips)
            # Clean notched corner piece south of pilaster
            add_beveled_board(X_MAX - 0.085, X_MAX - 0.0005, y0, 8.0495, z_plank0, z_plank1, prev_strips[-1], rng.random(), False, False)
        elif y1 <= Y_PIER:
            # Between right pilaster front (8.050) and front window piers (8.637)
            prev_joints, prev_strips = add_row_boards(y0, y1, HVAC_X1, X_MAX - 0.085, prev_joints, prev_strips)
        elif y0 < Y_PIER < y1:
            # Single row straddling window pier line Y_PIER = 8.637:
            # Center section flows full 10 cm into window recess; pier strips notch cleanly at Y_PIER!
            prev_joints, prev_strips = add_row_boards(y0, y1, WIN_X0, WIN_X1, prev_joints, prev_strips)
            add_beveled_board(HVAC_X1 + 0.0005, WIN_X0 - 0.0005, y0, Y_PIER - 0.0005, z_plank0, z_plank1, prev_strips[0], rng.random(), False, False)
            add_beveled_board(WIN_X1 + 0.0005, X_MAX - 0.085 - 0.0005, y0, Y_PIER - 0.0005, z_plank0, z_plank1, prev_strips[-1], rng.random(), False, False)
        else:
            # Inside window reveal soffit (Y = 8.637 .. 9.027, X = WIN_X0 .. WIN_X1)
            prev_joints, prev_strips = add_row_boards(y0, y1, WIN_X0, WIN_X1, prev_joints, prev_strips)

        y_cur += pitch

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("L1_Ceiling_Ayous_Planks")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new("L1_Ceiling_Ayous_Planks", mesh)
    col.objects.link(obj)
    obj.data.materials.append(mats["ayous_wood"])
    return obj


# =============================================================================
# 7. LEVEL 3 — POST-RENOVATION TOP FLOOR (2 Bedrooms, Expanded Bath, Laundry, Hallway)
# =============================================================================
def build_level_3(mats, cols):
    col = cols["level3"]
    z0, z1 = Z_L3 - 0.008, Z_L3
    uv_oak = (1.0 / 1.48, 1.0 / 2.80)
    uv_brown = (1.0 / 1.20, 1.0 / 1.20)
    orig_brown = (4.350, 2.240, Z_L3)

    # --- L3 Floor Finishes (distinct materials per zone, zero overlap) ---
    # 1) Top landing + narrow hallway + distribution vestibule — SAME Smoked Brushed Oak Parquet as bedrooms (user confirmed A2 + Photo 3!)
    add_box_bounds("L3_Floor_Landing", X_MIN, L3_STAIR_X0, Y_BACK, L3_STAIR_Y1, z0, z1, col, mats["oak_parquet"], uv_scale=uv_oak)
    add_box_bounds("L3_Floor_Hallway", X_MIN, L3_STAIR_X0, L3_STAIR_Y1, L3_BATH_Y1 + PART_T, z0, z1, col, mats["oak_parquet"], uv_scale=uv_oak)
    add_box_bounds("L3_Floor_Vestibule", X_MIN, L3_SPLIT_X0, L3_BATH_Y1 + PART_T, L3_OFFICE_Y0, z0, z1, col, mats["oak_parquet"], uv_scale=uv_oak)

    # 2) Expanded 3rd-Floor Bathroom & Laundry Niche (120x60 cm dark brown tiles laid right-to-left along Y!)
    add_box_bounds("L3_Floor_Bathroom", L3_STAIR_X0, L3_BATH_RIGHT_X, L3_STAIR_Y1, L3_BATH_Y1 + PART_T, z0, z1, col, mats["bath_tile_l3"], uv_scale=uv_brown, uv_origin=orig_brown, uv_rot90=True)
    add_box_bounds("L3_Floor_Laundry", L3_STAIR_X1, X_MAX, Y_BACK, L3_STAIR_Y1, z0, z1, col, mats["bath_tile_l3"], uv_scale=uv_brown, uv_origin=orig_brown, uv_rot90=True)

    # 3) NEW Room 1 / Office (Left) — Brushed Smoked-Oak Parquet (stops cleanly at solid parapet Y_PARAPET!)
    add_box_bounds("L3_Floor_Office", X_MIN, L3_SPLIT_X0, L3_OFFICE_Y0, Y_PIER, z0, z1, col, mats["oak_parquet"], uv_scale=uv_oak)
    add_box_bounds("L3_Floor_Office_WinReveal", WIN_X0, L3_SPLIT_X0, Y_PIER, Y_PARAPET, z0, z1, col, mats["oak_parquet"], uv_scale=uv_oak)

    # 4) NEW Room 2 / Bedroom (Right) — Brushed Smoked-Oak Parquet!
    add_box_bounds("L3_Floor_Bedroom", L3_SPLIT_X0, X_MAX, L3_BATH_Y1 + PART_T, Y_PIER, z0, z1, col, mats["oak_parquet"], uv_scale=uv_oak)
    add_box_bounds("L3_Floor_Bedroom_WinReveal", L3_SPLIT_X0, WIN_X1, Y_PIER, Y_PARAPET, z0, z1, col, mats["oak_parquet"], uv_scale=uv_oak)

    # --- L3 Post-Renovation Interior Partition Walls (matching RoomPlan W1..W18 to < 1 cm!) ---
    # Top sits 4 mm below ceiling datum so cutaway top views have zero coplanar z-fighting with cornice ledges
    z_part_top = Z_L3_CEIL_TOP - 0.004
    # 1) W2: Stairwell south wall separating stairwell shaft from bathroom (Y = 1.220..1.320, X = 1.180..4.369)
    add_box_bounds(
        "L3_Wall_StairShaft_W2", L3_STAIR_X0, L3_STAIR_X1 + PART_T,
        L3_STAIR_Y1, L3_STAIR_Y1 + PART_T, Z_L3, z_part_top, col, mats["l3_wall"]
    )
    # 2) W4: Wall between Stairwell Shaft and Laundry Niche (X = 4.269..4.369, Y = 0.100..1.220)
    add_box_bounds(
        "L3_Wall_LaundryWest_W4", L3_STAIR_X1, L3_STAIR_X1 + PART_T,
        Y_BACK, L3_STAIR_Y1, Z_L3, Z_L3_SOFFIT_BACK - 0.004, col, mats["l3_wall"]
    )
    # 3) W15: Frameless plastered walk-in portal into Laundry Niche (NO door, NO wood frame, flush to furred bath wall per IMG_5501!)
    add_wall_with_opening(
        "L3_Wall_LaundryEntry_W15", "X", L3_STAIR_Y1, L3_STAIR_Y1 + PART_T,
        L3_STAIR_X1 + PART_T, L3_BATH_RIGHT_X, Z_L3, z_part_top,
        4.580, L3_BATH_RIGHT_X, 2.170, col, mats["l3_wall"], frame_mat=None
    )
    # Furred-out flat drywall wall in L3 Bathroom (X = 5.298..5.536, Y = 1.220..3.194) flush with 24 cm concrete cornice ledge!
    # Built as 5 non-overlapping blocks around the real 14 cm recessed horizontal shower niche (Y=2.28..3.08, Z=Z_L3+1.18..Z_L3+1.50)!
    ny0, ny1 = 2.280, 3.080
    nz0, nz1 = Z_L3 + 1.180, Z_L3 + 1.500
    nx_back = L3_BATH_RIGHT_X + 0.140
    add_box_bounds("L3_Wall_BathRight_Bot", L3_BATH_RIGHT_X, X_MAX - 0.002, L3_STAIR_Y1, L3_BATH_Y1, Z_L3, nz0, col, mats["l3_wall"])
    add_box_bounds("L3_Wall_BathRight_Top", L3_BATH_RIGHT_X, X_MAX - 0.002, L3_STAIR_Y1, L3_BATH_Y1, nz1, z_part_top, col, mats["l3_wall"])
    add_box_bounds("L3_Wall_BathRight_MidWC", L3_BATH_RIGHT_X, X_MAX - 0.002, L3_STAIR_Y1, ny0, nz0, nz1, col, mats["l3_wall"])
    add_box_bounds("L3_Wall_BathRight_MidN", L3_BATH_RIGHT_X, X_MAX - 0.002, ny1, L3_BATH_Y1, nz0, nz1, col, mats["l3_wall"])
    add_box_bounds("L3_Wall_BathRight_NicheBack", nx_back, X_MAX - 0.002, ny0, ny1, nz0, nz1, col, mats["l3_wall"])

    # Sleek black linear HVAC slot diffuser with slim flange on limewash header above laundry portal (IMG_5501 & Photo 4!)
    add_box_bounds(
        "Diffuser_L3_Bath_LinearFrame", 4.700, 5.190,
        L3_STAIR_Y1 + PART_T + 0.007, L3_STAIR_Y1 + PART_T + 0.011,
        Z_L3 + 2.238, Z_L3 + 2.274, col, mats["brushed_steel"]
    )
    add_box_bounds(
        "Diffuser_L3_Bath_LinearSlot", 4.712, 5.178,
        L3_STAIR_Y1 + PART_T + 0.009, L3_STAIR_Y1 + PART_T + 0.013,
        Z_L3 + 2.246, Z_L3 + 2.266, col, mats["diffuser_gap"]
    )
    # 4) W10: Bathroom West Wall along hallway (X = 1.180..1.280, Y = 1.320..3.294)
    add_wall_with_opening(
        "L3_Wall_BathWest_W10", "Y", L3_STAIR_X0, L3_STAIR_X0 + PART_T,
        L3_STAIR_Y1 + PART_T, L3_BATH_Y1 + PART_T, Z_L3, z_part_top,
        1.420, 2.220, 2.120, col, mats["l3_wall"], frame_mat=mats["door_frame"]
    )
    # 5) W1 + W14: Expanded Bathroom North Wall (+40 cm shifted to Y = 3.194..3.294, X = 1.280..5.538)
    add_box_bounds(
        "L3_Wall_BathNorth_W1_W14", L3_STAIR_X0 + PART_T, X_MAX - 0.002,
        L3_BATH_Y1, L3_BATH_Y1 + PART_T, Z_L3, z_part_top, col, mats["l3_wall"]
    )
    # 6) W13: NEW Office South Wall (Y = 4.396..4.496, X = 0.000..2.786)
    add_wall_with_opening(
        "L3_Wall_OfficeSouth_W13", "X", L3_OFFICE_Y0, L3_OFFICE_Y0 + PART_T,
        X_MIN + 0.002, L3_SPLIT_X0, Z_L3, z_part_top,
        1.850, 2.650, 2.120, col, mats["l3_wall"], frame_mat=mats["door_frame"]
    )
    # 7) W18: NEW Bedroom Vestibule Wall (X = 2.786..2.886, Y = 3.294..4.496)
    add_wall_with_opening(
        "L3_Wall_BedroomEntry_W18", "Y", L3_SPLIT_X0, L3_SPLIT_X0 + PART_T,
        L3_BATH_Y1 + PART_T, L3_OFFICE_Y0 + PART_T, Z_L3, z_part_top,
        3.450, 4.250, 2.120, col, mats["l3_wall"], frame_mat=mats["door_frame"]
    )
    # 8) W8: NEW Center Dividing Wall between Office & Bedroom (X = 2.786..2.886, Y = 4.496..9.052)
    add_box_bounds(
        "L3_Wall_CenterSplit_W8_Main", L3_SPLIT_X0, L3_SPLIT_X0 + PART_T,
        L3_OFFICE_Y0 + PART_T, Y_WIN, Z_L3, z_part_top, col, mats["l3_wall"]
    )


# =============================================================================
# 8. ICONIC BLACK CLOSED-PARALLELOGRAM STRUCTURAL STEEL STAIRCASES (L1->L2 & L2->L3)
# =============================================================================
def clip_poly_z_min(pts, z_min):
    """Clip a 2D polygon [(u, z), ...] to the half-plane z >= z_min (Sutherland-Hodgman)."""
    out = []
    n = len(pts)
    for i in range(n):
        a = pts[i]
        b = pts[(i + 1) % n]
        a_in = a[1] >= z_min
        b_in = b[1] >= z_min
        if a_in:
            out.append(a)
        if a_in != b_in:
            t = (z_min - a[1]) / (b[1] - a[1])
            out.append((a[0] + t * (b[0] - a[0]), z_min))
    return out


def add_tilted_rect_loop(name, p_bot, p_top, depth_h, bot_str_w, rail_w, extrude_axis, e0, e1, col, mat, z_floor=None):
    """
    Build the signature loft staircase outer structural frame:
    A 90-degree tilted closed rectangular steel tube loop enclosing ALL treads cleanly,
    with bottom corner cleanly seated flat on z_floor (exact geometry visible in Photos 8 & 12!).
    """
    vb = Vector((p_bot[0], p_bot[1]))
    vt = Vector((p_top[0], p_top[1]))
    d_vec = vt - vb
    L = d_vec.length
    t_dir = d_vec / L
    n_dir = Vector((-t_dir.y, t_dir.x))
    if n_dir.y < 0:
        n_dir = -n_dir

    o0 = vb
    o1 = vt
    o2 = vt + n_dir * depth_h
    o3 = vb + n_dir * depth_h

    i0 = o0 + t_dir * rail_w + n_dir * bot_str_w
    i1 = o1 - t_dir * rail_w + n_dir * bot_str_w
    i2 = o2 - t_dir * rail_w - n_dir * rail_w
    i3 = o3 + t_dir * rail_w - n_dir * rail_w

    bars = [
        ("BottomStringer", [o0, o1, i1, i0]),
        ("TopClosePost", [o1, o2, i2, i1]),
        ("TopHandrail", [o2, o3, i3, i2]),
        ("BotEndPost", [o3, o0, i0, i3]),
    ]
    for tag, quad in bars:
        pts = [(p.x, p.y) for p in quad]
        if z_floor is not None:
            pts = clip_poly_z_min(pts, z_floor)
        if len(pts) >= 3:
            add_prism_extrude(f"{name}_{tag}", pts, extrude_axis, e0, e1, col, mat)


def compute_enclosing_stringer_bounds(tread_corners_2d, u_bot, u_top, z_bot, z_top, rail_w=0.105):
    """Compute exact (p_bot, p_top, bot_str_w) so EVERY tread sits 100% inside the stringer & posts."""
    t_dir = Vector((u_top - u_bot, z_top - z_bot)).normalized()
    n_dir = Vector((-t_dir.y, t_dir.x))
    if n_dir.y < 0:
        n_dir = -n_dir
    ts = [Vector(c).dot(t_dir) for c in tread_corners_2d]
    ns = [Vector(c).dot(n_dir) for c in tread_corners_2d]
    # Place outer frame ends strictly outside all tread corners by rail_w + clearance!
    t0 = min(ts) - rail_w - 0.015
    t1 = max(ts) + rail_w + 0.015
    n0 = min(ns) - 0.012
    n1 = max(ns) + 0.012
    p_bot = t_dir * t0 + n_dir * n0
    p_top = t_dir * t1 + n_dir * n0
    return (p_bot.x, p_bot.y), (p_top.x, p_top.y), (n1 - n0)


def build_stairs(mats, cols):
    col = cols["stairs"]
    steel = mats["black_steel"]
    riser_mat = mats["stair_riser_black"]
    vinyl_mat = mats["stair_woven_vinyl"]
    riser_t = 0.016        # 16 mm matte-black Valchromat closed risers (mechanically fixed from rear)
    vinyl_t = 0.004        # ~3-4 mm Bolon/2tec2 woven architectural vinyl inlay on flat tread top
    nose_margin = 0.015    # 15 mm exposed black steel front nose (avoids bent front edge!)
    side_margin = 0.010    # 10 mm crisp black steel perimeter frame along both stringers
    uv_vinyl = 4.2         # 0.24 m repeat (~3.75 mm yarn pitch, authentic Bolon/2tec2 scale!)

    # -------------------------------------------------------------------------
    # STAIR 1: L1 -> L2 along Right Wall (X = 4.44 .. 5.52), ascending -Y (6.35 -> 3.35)
    # -------------------------------------------------------------------------
    s1_x0, s1_x1 = 4.440, 5.520
    s1_frame_t = 0.075
    s1_tx0 = s1_x0 + s1_frame_t - 0.005
    s1_tx1 = s1_x1 - 0.04
    y_bot, y_top = 6.350, L2_DEPTH_Y
    z_bot, z_top = Z_L1, Z_L2
    n_risers = 12
    n_treads = n_risers - 1
    rise = (z_top - z_bot) / n_risers
    going = (y_bot - y_top) / n_treads
    tread_d = going + 0.020
    tread_t = 0.036

    s1_corners = []
    for k in range(1, n_treads + 1):
        zk = z_bot + k * rise
        yf = y_bot - (k - 1) * going
        yb = yf - tread_d
        s1_corners.extend([(yf, zk), (yb, zk), (yf, zk - tread_t), (yb, zk - tread_t)])
        add_box_bounds(
            f"Stair1_Tread_{k:02d}", s1_tx0, s1_tx1,
            yb, yf, zk - tread_t, zk, col, steel, bevel=0.002
        )
        # Closed matte-black Valchromat riser below tread k (recessed 10 mm behind tread nose, zero gaps!)
        z_r0 = z_bot if k == 1 else (z_bot + (k - 1) * rise - 0.004)
        z_r1 = zk - tread_t + 0.003
        y_rf = yf - 0.010
        y_rb = y_rf - riser_t
        add_box_bounds(
            f"Stair1_Riser_{k:02d}", s1_tx0, s1_tx1,
            y_rb, y_rf, z_r0, z_r1, col, riser_mat
        )
        # Architectural woven vinyl tread pad (subtle dark smoked burgundy/charcoal Bolon weave)
        y_next_riser = (y_bot - k * going - 0.010) if k < n_treads else y_top
        add_box_bounds(
            f"Stair1_Vinyl_{k:02d}", s1_tx0 + side_margin, s1_tx1 - side_margin,
            y_next_riser + 0.001, yf - nose_margin, zk, zk + vinyl_t,
            col, vinyl_mat, bevel=0.0012, uv_scale=uv_vinyl
        )
    # Top riser (#12) sealing Stair 1 cleanly from Tread 11 up to Level 2 mezzanine deck
    add_box_bounds(
        "Stair1_Riser_12", s1_tx0, s1_tx1,
        y_top - riser_t, y_top, z_bot + n_treads * rise - 0.004, z_top - 0.002,
        col, riser_mat
    )

    p1_bot, p1_top, s1_str_w = compute_enclosing_stringer_bounds(s1_corners, y_bot, y_top, z_bot, z_top)
    add_tilted_rect_loop(
        "Stair1_OuterFrame",
        p_bot=p1_bot,
        p_top=p1_top,
        depth_h=0.96,
        bot_str_w=s1_str_w,
        rail_w=0.105,
        extrude_axis="X",
        e0=s1_x0,
        e1=s1_x0 + s1_frame_t,
        col=col,
        mat=steel,
        z_floor=z_bot,
    )
    v_b, v_t = Vector(p1_bot), Vector(p1_top)
    t_dir = (v_t - v_b).normalized()
    n_dir = Vector((-t_dir.y, t_dir.x))
    if n_dir.y < 0:
        n_dir = -n_dir
    wall_str = clip_poly_z_min([(p.x, p.y) for p in [v_b, v_t, v_t + n_dir * s1_str_w, v_b + n_dir * s1_str_w]], z_bot)
    add_prism_extrude("Stair1_WallStringer", wall_str, "X", s1_x1 - 0.045, s1_x1, col, steel)

    # -------------------------------------------------------------------------
    # STAIR 2: L2 -> L3 along Back Wall (Y = 0.12 .. 1.18), ascending -X (4.12 -> 1.18)
    # -------------------------------------------------------------------------
    s2_y0, s2_y1 = 0.120, 1.180
    s2_frame_t = 0.075
    s2_ty0 = s2_y0 + 0.04
    s2_ty1 = s2_y1 - s2_frame_t + 0.005
    x_bot, x_top = 4.120, L3_STAIR_X0
    z2_bot, z2_top = Z_L2, Z_L3
    n2_risers = 12
    n2_treads = n2_risers - 1
    rise2 = (z2_top - z2_bot) / n2_risers
    going2 = (x_bot - x_top) / n2_treads
    tread2_d = going2 + 0.020

    s2_corners = []
    for k in range(1, n2_treads + 1):
        zk = z2_bot + k * rise2
        xf = x_bot - (k - 1) * going2
        xb = xf - tread2_d
        s2_corners.extend([(xf, zk), (xb, zk), (xf, zk - tread_t), (xb, zk - tread_t)])
        add_box_bounds(
            f"Stair2_Tread_{k:02d}", xb, xf,
            s2_ty0, s2_ty1, zk - tread_t, zk, col, steel, bevel=0.002
        )
        # Closed matte-black Valchromat riser below tread k (hides L2 wardrobe & HVAC ducts 100%!)
        z_r0 = z2_bot if k == 1 else (z2_bot + (k - 1) * rise2 - 0.004)
        z_r1 = zk - tread_t + 0.003
        x_rf = xf - 0.010
        x_rb = x_rf - riser_t
        add_box_bounds(
            f"Stair2_Riser_{k:02d}", x_rb, x_rf,
            s2_ty0, s2_ty1, z_r0, z_r1, col, riser_mat
        )
        # Architectural woven vinyl tread pad (rotated 90° so weft runs across step width consistently!)
        x_next_riser = (x_bot - k * going2 - 0.010) if k < n2_treads else x_top
        add_box_bounds(
            f"Stair2_Vinyl_{k:02d}", x_next_riser + 0.001, xf - nose_margin,
            s2_ty0 + side_margin, s2_ty1 - side_margin, zk, zk + vinyl_t,
            col, vinyl_mat, bevel=0.0012, uv_scale=uv_vinyl, uv_rot90=True
        )
    # Top riser (#12) sealing Stair 2 cleanly right up to Level 3 oak parquet landing
    add_box_bounds(
        "Stair2_Riser_12", x_top - riser_t, x_top,
        s2_ty0, s2_ty1, z2_bot + n2_treads * rise2 - 0.004, z2_top - 0.002,
        col, riser_mat
    )

    p2_bot, p2_top, s2_str_w = compute_enclosing_stringer_bounds(s2_corners, x_bot, x_top, z2_bot, z2_top)
    add_tilted_rect_loop(
        "Stair2_OuterFrame",
        p_bot=p2_bot,
        p_top=p2_top,
        depth_h=0.94,
        bot_str_w=s2_str_w,
        rail_w=0.105,
        extrude_axis="Y",
        e0=s2_y1 - s2_frame_t,
        e1=s2_y1,
        col=col,
        mat=steel,
        z_floor=z2_bot,
    )
    v2_b, v2_t = Vector(p2_bot), Vector(p2_top)
    t2_dir = (v2_t - v2_b).normalized()
    n2_dir = Vector((-t2_dir.y, t2_dir.x))
    if n2_dir.y < 0:
        n2_dir = -n2_dir
    wall2_str = clip_poly_z_min([(p.x, p.y) for p in [v2_b, v2_t, v2_t + n2_dir * s2_str_w, v2_b + n2_dir * s2_str_w]], z2_bot)
    add_prism_extrude("Stair2_WallStringer", wall2_str, "Y", s2_y0, s2_y0 + 0.045, col, steel)


# =============================================================================
# 9. INDUSTRIAL MULTI-PANE WINDOWS & WARM COGNAC WOODEN WINDOWSILLS (Photos 1-5, 7, 8)
# =============================================================================
def build_window_grid(name, x0, x1, z0, z1, y_plane, col_xs, row_zs, col, frame_mat, glass_mat):
    """Build a crisp multi-pane white loft window frame + clear glass."""
    fd = 0.085  # frame depth
    fw = 0.070  # perimeter frame thickness
    mw = 0.062  # mullion width
    y0, y1 = y_plane - fd * 0.5, y_plane + fd * 0.5

    # Outer perimeter frame
    add_box_bounds(f"{name}_FrameB", x0, x1, y0, y1, z0, z0 + fw, col, frame_mat, bevel=0.002)
    add_box_bounds(f"{name}_FrameT", x0, x1, y0, y1, z1 - fw, z1, col, frame_mat, bevel=0.002)
    add_box_bounds(f"{name}_FrameL", x0, x0 + fw, y0, y1, z0 + fw, z1 - fw, col, frame_mat, bevel=0.002)
    add_box_bounds(f"{name}_FrameR", x1 - fw, x1, y0, y1, z0 + fw, z1 - fw, col, frame_mat, bevel=0.002)

    # Interior vertical mullions (slightly inset in Y by 1 mm so crossings have zero z-fighting!)
    for idx, mx in enumerate(col_xs):
        add_box_bounds(f"{name}_MullionV_{idx+1}", mx - mw * 0.5, mx + mw * 0.5, y0, y1, z0 + fw, z1 - fw, col, frame_mat, bevel=0.002)

    # Interior horizontal transoms (inset 2 mm in Y so they never coplanar-overlap vertical mullions)
    for idx, mz in enumerate(row_zs):
        add_box_bounds(f"{name}_TransomH_{idx+1}", x0 + fw, x1 - fw, y0 + 0.002, y1 - 0.002, mz - mw * 0.5, mz + mw * 0.5, col, frame_mat, bevel=0.002)

    # Single clean clear glazing sheet centered inside frame
    add_box_bounds(f"{name}_Glass", x0 + fw, x1 - fw, y_plane - 0.006, y_plane + 0.006, z0 + fw, z1 - fw, col, glass_mat)


def build_windows_and_sills(mats, cols):
    col = cols["windows"]

    # -------------------------------------------------------------------------
    # LEVEL 1: Full Double-Height 3x3 Loft Window + Warm Cognac Wooden Sill (Photo 5, 7, 8, 14)
    # -------------------------------------------------------------------------
    l1_w_z0, l1_w_z1 = 0.690, 4.020
    w_span = WIN_X1 - WIN_X0
    l1_mull_xs = [WIN_X0 + w_span / 3.0, WIN_X0 + 2.0 * w_span / 3.0]
    l1_trans_zs = [1.240, 2.740]  # Bottom low transom + tall middle + tall top (exact Photo 7/8/14!)
    build_window_grid(
        "Window_L1_DoubleHeight", WIN_X0, WIN_X1, l1_w_z0, l1_w_z1,
        Y_WIN + 0.02, l1_mull_xs, l1_trans_zs, col, mats["white_frame"], mats["clear_glass"]
    )
    # Warm cognac wooden windowsill (L1 parapet is flush at Y_PIER=8.637; sill overhangs 2.0 cm into room!)
    l1_sill_y0 = Y_PIER - 0.020  # 8.617 m
    sill_y0 = Y_PARAPET - SILL_OVERHANG  # 8.655 m (L3 sills)
    uv_sill = (1.0 / 1.20, 1.0 / 0.60)
    add_box_bounds(
        "Windowsill_L1_Cognac", WIN_X0, WIN_X1, l1_sill_y0, Y_WIN + 0.01,
        0.650, 0.690, col, mats["cognac_sill"], bevel=0.004, uv_scale=uv_sill
    )

    # -------------------------------------------------------------------------
    # LEVEL 3: Split Horizontal Ribbon Windows (Office Left + Bedroom Right) + Cognac Sills
    # -------------------------------------------------------------------------
    l3_w_z0, l3_w_z1 = 5.090, 6.980
    # Left Room (Office) Window: X = WIN_X0 (0.662) .. L3_SPLIT_X0 (2.786)
    off_mid_x = 0.5 * (WIN_X0 + L3_SPLIT_X0)
    build_window_grid(
        "Window_L3_Office", WIN_X0, L3_SPLIT_X0, l3_w_z0, l3_w_z1,
        Y_WIN + 0.02, [off_mid_x], [5.400, 6.280], col, mats["white_frame"], mats["clear_glass"]
    )
    add_box_bounds(
        "Windowsill_L3_Office_Cognac", WIN_X0, L3_SPLIT_X0, sill_y0, Y_WIN + 0.01,
        5.050, 5.090, col, mats["cognac_sill"], bevel=0.004, uv_scale=uv_sill
    )

    # Right Room (Bedroom) Window: X = L3_SPLIT_X0 + PART_T (2.886) .. WIN_X1 (5.053)
    bed_x0 = L3_SPLIT_X0 + PART_T
    bed_mid_x = 0.5 * (bed_x0 + WIN_X1)
    build_window_grid(
        "Window_L3_Bedroom", bed_x0, WIN_X1, l3_w_z0, l3_w_z1,
        Y_WIN + 0.02, [bed_mid_x], [5.400, 6.280], col, mats["white_frame"], mats["clear_glass"]
    )
    add_box_bounds(
        "Windowsill_L3_Bedroom_Cognac", bed_x0, WIN_X1, sill_y0, Y_WIN + 0.01,
        5.050, 5.090, col, mats["cognac_sill"], bevel=0.004, uv_scale=uv_sill
    )


# =============================================================================
# 10. OPTIONAL HIDDEN LIDAR FIXTURE REFERENCE GHOSTS (Toggleable in Blender Outliner)
# =============================================================================
def build_lidar_fixture_refs(mats, cols):
    col = cols["refs"]
    m = mats["ref_ghost"]
    refs = [
        ("Ref_L1_Kitchen_Fridge", 1.48, 2.42, 2.00, 2.75, 0.00, 1.99),
        ("Ref_L1_Kitchen_Counter", 3.54, 5.22, 2.00, 2.74, 0.00, 0.92),
        ("Ref_L3_Bathtub", 1.28, 3.13, 2.40, 3.19, Z_L3, Z_L3 + 0.62),
        ("Ref_L3_Bath_Vanity", 3.15, 4.42, 2.50, 3.15, Z_L3, Z_L3 + 0.88),
        ("Ref_L3_Toilet", 4.89, 5.49, 1.59, 1.97, Z_L3, Z_L3 + 0.85),
        ("Ref_L3_WasherDryer", 4.43, 4.97, 0.12, 0.79, Z_L3, Z_L3 + 1.44),
    ]
    for name, x0, x1, y0, y1, z0, z1 in refs:
        obj = add_box_bounds(name, x0, x1, y0, y1, z0, z1, col, m)
        obj.display_type = "WIRE"
        obj.hide_render = True
        obj.hide_viewport = True


# =============================================================================
# 11. LIGHTING & VERIFICATION CAMERAS
# =============================================================================
def setup_world_and_lights(cols):
    col = cols["lights"]
    scene = bpy.context.scene

    # Crisp overcast-sunny northern European daylight sky
    world = bpy.data.worlds.new("Loft_Daylight_World")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    sky = nt.nodes.new("ShaderNodeTexSky")
    sky.sky_type = "MULTIPLE_SCATTERING"
    sky.sun_disc = True
    sky.sun_elevation = math.radians(28.0)
    sky.sun_rotation = math.radians(155.0)  # Gentle oblique daylight pouring in from +Y window facade
    if hasattr(sky, "air_density"):
        sky.air_density = 1.2
    if hasattr(sky, "dust_density"):
        sky.dust_density = 1.4
    bg.inputs["Strength"].default_value = 0.32
    # Replace dark blue void below horizon (Z < 0) with clean overcast pale courtyard haze (avoids dark sea look in windows!)
    geom = nt.nodes.new("ShaderNodeNewGeometry")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    cmp = nt.nodes.new("ShaderNodeMapRange")
    cmp.inputs["From Min"].default_value = -0.02
    cmp.inputs["From Max"].default_value = 0.03
    cmp.clamp = True
    mix_sky = nt.nodes.new("ShaderNodeMix")
    mix_sky.data_type = "RGBA"
    mix_sky.inputs[6].default_value = (*srgb("#D8DFE6"), 1.0)  # Pale neutral overcast courtyard horizon
    nt.links.new(geom.outputs["Incoming"], sep.inputs["Vector"])
    # Incoming points from world toward surface -> invert Z (-Z > 0 means looking UP at sky)
    inv_z = nt.nodes.new("ShaderNodeMath")
    inv_z.operation = "MULTIPLY"
    inv_z.inputs[1].default_value = -1.0
    nt.links.new(sep.outputs["Z"], inv_z.inputs[0])
    nt.links.new(inv_z.outputs["Value"], cmp.inputs["Value"])
    nt.links.new(cmp.outputs["Result"], mix_sky.inputs["Factor"])
    nt.links.new(sky.outputs["Color"], mix_sky.inputs[7])
    nt.links.new(mix_sky.outputs[2], bg.inputs["Color"])
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])

    def add_area(name, loc, target, sx, sy, energy, color=(1.0, 0.96, 0.90)):
        ld = bpy.data.lights.new(name, type="AREA")
        ld.shape = "RECTANGLE"
        ld.size = sx
        ld.size_y = sy
        ld.energy = energy
        ld.color = color
        lo = bpy.data.objects.new(name, ld)
        lo.location = loc
        lo.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
        lo.visible_camera = False
        lo.visible_glossy = False
        col.objects.link(lo)
        return lo

    # Subtle architectural ceiling bounce lights (clean neutral-warm daylight fill so back zones read clearly)
    add_area("Light_L1_Living", (2.75, 5.80, 4.02), (2.75, 5.50, 0.0), 2.6, 2.2, 180, (1.0, 0.97, 0.92))
    # Gentle realistic neutral floor-to-ceiling daylight bounce so Thermo-Ayous tone & 0.5 cm shadow gaps stay true
    add_area("Light_L1_CeilingBounce", (2.85, 6.00, 1.85), (2.85, 6.00, 4.20), 3.2, 3.2, 42, (1.0, 0.98, 0.94))
    add_area("Light_L1_Kitchen", (3.10, 2.65, 2.08), (3.10, 2.65, 0.0), 2.4, 0.9, 65, (1.0, 0.94, 0.85))
    add_area("Light_L1_KitUnderCab", (4.10, 2.30, 1.44), (4.10, 2.30, 0.88), 2.4, 0.22, 32, (1.0, 0.90, 0.76))
    add_area("Light_L1_IslandPend", (2.55, 4.08, 2.34), (2.55, 4.08, 0.90), 1.45, 0.20, 42, (1.0, 0.92, 0.80))
    add_area("Light_L1_Hall", (0.70, 1.35, 2.08), (0.70, 1.35, 0.0), 0.7, 1.6, 40, (1.0, 0.94, 0.85))
    add_area("Light_L1_WC", (4.78, 1.05, 2.08), (4.85, 1.05, 0.0), 0.75, 0.85, 38, (1.0, 0.94, 0.85))
    add_area("Light_L1_WC_VanityCove", (5.16, 1.12, 1.90), (5.36, 1.12, 0.85), 0.22, 1.35, 28, (1.0, 0.89, 0.74))
    add_area("Light_L2_Mezz", (2.60, 1.95, 4.14), (2.60, 1.95, 2.30), 2.8, 1.6, 110, (1.0, 0.96, 0.88))
    add_area("Light_L3_Office", (1.40, 6.40, 6.68), (1.40, 6.40, 4.44), 1.6, 2.0, 115, (1.0, 0.98, 0.94))
    add_area("Light_L3_Bedroom", (4.20, 5.80, 6.68), (4.20, 5.80, 4.44), 1.6, 2.4, 130, (1.0, 0.98, 0.94))
    # Warm-neutral layered bathroom illumination matching Photos 1-5 & IMG_5501 (flute grazing + deep espresso floor + warm limewash!)
    add_area("Light_L3_Bath_Corridor", (3.20, 1.82, 6.66), (3.40, 1.85, 4.44), 2.2, 0.55, 44, (1.0, 0.94, 0.85))
    add_area("Light_L3_Bath_Shower", (4.82, 2.72, 6.66), (4.82, 2.72, 4.44), 0.70, 0.70, 38, (1.0, 0.95, 0.87))
    add_area("Light_L3_Bath_Vanity", (3.55, 2.70, 6.38), (3.55, 2.95, 5.15), 0.60, 0.40, 36, (1.0, 0.95, 0.86))
    add_area("Light_L3_Bath_TubSconce", (1.42, 2.79, 6.36), (2.40, 2.79, 5.20), 0.22, 0.22, 28, (1.0, 0.93, 0.80))
    add_area("Light_L3_Hall", (0.78, 3.40, 6.68), (0.78, 3.40, 4.44), 1.0, 1.4, 62, (1.0, 0.96, 0.90))
    add_area("Light_L3_Laundry", (4.95, 0.65, 6.62), (4.95, 0.65, 4.44), 0.7, 0.7, 20, (1.0, 0.94, 0.85))


def add_camera(name, loc, target, col, lens=20.0, ortho=False, ortho_scale=11.0):
    cd = bpy.data.cameras.new(name)
    if ortho:
        cd.type = "ORTHO"
        cd.ortho_scale = ortho_scale
    else:
        cd.lens = lens
    cd.clip_start = 0.05
    cd.clip_end = 100.0
    co = bpy.data.objects.new(name, cd)
    co.location = loc
    co.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    col.objects.link(co)
    return co


def build_cameras(cols):
    col = cols["cams"]
    return {
        # 1) Full 3-level dollhouse cutaway isometric (left wall & roof hidden during this shot!)
        "01_cutaway_3levels": add_camera(
            "Cam_01_Cutaway3Levels", (-9.2, 3.1, 7.6), (2.7, 4.6, 3.2), col, lens=34.0
        ),
        # 2) L1 Living room wide hero looking toward double-height window, 3.34m Bauhaus library, terracotta sofa, Wassily chair & Verde Alpi island!
        "02_L1_living_window": add_camera(
            "Cam_02_L1_LivingWindow", (0.95, 2.85, 1.55), (2.48, 7.55, 1.72), col, lens=16.0
        ),
        # 3) L1 Living looking back toward Mezzanine, Frosted Balustrade, Kitchen wall & Stairs (matches Photo 9!)
        "03_L1_mezzanine_back": add_camera(
            "Cam_03_L1_MezzBack", (2.80, 8.05, 1.55), (2.80, 2.30, 1.90), col, lens=17.5
        ),
        # 4) L2 Mezzanine view showing balustrade, L1->L2 stair arrival & L2->L3 stairs (matches Photo 11/12/13!)
        "04_L2_mezzanine": add_camera(
            "Cam_04_L2_Mezzanine", (4.85, 3.05, 3.45), (1.85, 0.85, 3.15), col, lens=17.0
        ),
        # 5) L3 Post-renovation top-down 3D architectural cutaway (ceiling hidden!)
        "05_L3_cutaway_top3d": add_camera(
            "Cam_05_L3_CutawayTop", (-2.6, -2.5, 13.8), (2.8, 4.7, 4.8), col, lens=32.0
        ),
        # 6) L3 New Bedroom (Right room) interior: oak parquet, cognac sill, split window, ribbed ceiling (Photos 22-25 + 3-4!)
        "06_L3_bedroom_interior": add_camera(
            "Cam_06_L3_Bedroom", (3.65, 3.60, 5.72), (4.25, 8.60, 5.75), col, lens=18.5
        ),
        # 7) L3 Expanded Bathroom looking EAST: glass shower, niche, WC, towel warmer, limewash W2 & laundry portal (matches Photo 1 & IMG_5501!)
        "07_L3_bathroom_expanded": add_camera(
            "Cam_07_L3_Bathroom", (1.92, 1.88, 5.82), (5.25, 2.02, 5.46), col, lens=17.5
        ),
        # 8) L3 New Office (Left room) interior: oak parquet, cognac sill, split window, sloped cornice, ribbed ceiling!
        "08_L3_office_interior": add_camera(
            "Cam_08_L3_Office", (1.95, 4.75, 5.72), (1.35, 8.60, 5.75), col, lens=18.0
        ),
        # 9) L1 Entry door + seamless inverted-L diffuser bulkhead + switch alcove + closet edge (matches IMG_6041!)
        "09_L1_entry_door_diffuser": add_camera(
            "Cam_09_L1_EntryDoor", (1.05, 1.85, 1.15), (1.02, 0.10, 1.12), col, lens=16.5
        ),
        # 10) L2 Mezzanine looking at left-wall HVAC bulkhead ending at L2->L3 stairs (matches IMG_6042!)
        "10_L2_hvac_bulkhead": add_camera(
            "Cam_10_L2_HVAC", (3.65, 2.55, 3.40), (0.35, 1.75, 3.20), col, lens=18.0
        ),
        # 11) L3 Window precast concrete beam & sunlit recessed pocket + tall window behind it
        "11_L3_window_beam_pocket": add_camera(
            "Cam_11_L3_BeamPocket", (4.85, 8.32, 5.45), (3.45, 8.92, 6.45), col, lens=15.5
        ),
        # 12) L3 Bathroom looking WEST: built-in tub, smooth stone apron, tub filler, glowing sconce, fluted tiles & inward door (matches Photo 3!)
        "12_L3_bath_tub_door": add_camera(
            "Cam_12_L3_BathTubDoor", (3.95, 1.98, 5.86), (1.32, 2.38, 5.38), col, lens=18.0
        ),
        # 13) L3 Bathroom looking NORTHEAST: vanity wall faucet/socket, glass shower, rain shower, niche, WC & AEG laundry (matches Photo 5!)
        "13_L3_bath_vanity_shower": add_camera(
            "Cam_13_L3_BathVanityShower", (2.68, 1.56, 5.92), (4.65, 2.48, 5.42), col, lens=16.5
        ),
        # 14) L3 Bedroom close-up material calibration shot: smoked oak parquet vs cognac sill vs ivory wall vs white PVC (matches Photos 1-4!)
        "14_L3_bedroom_materials": add_camera(
            "Cam_14_L3_BedMaterials", (3.15, 7.15, 5.90), (4.45, 8.85, 5.15), col, lens=24.0
        ),
        # 15) L3 Hallway & Vestibule: oak parquet continuity + inward-opening warm-wood Office & Bedroom doors
        "15_L3_hallway_doors": add_camera(
            "Cam_15_L3_HallDoors", (0.48, 3.38, 5.92), (2.45, 4.10, 5.48), col, lens=16.5
        ),
        # 16) L3 Bathroom Laundry Niche Portal: frameless opening, linear diffuser, dual 45-deg chamfers, pipe plinth & stacked AEG column (matches Photo 4!)
        "16_L3_bath_laundry_aeg": add_camera(
            "Cam_16_L3_LaundryAEG", (4.82, 2.18, 5.86), (4.86, 0.55, 5.80), col, lens=15.0
        ),
        # 17) L1 Thermo-Ayous Slatted Wood Ceiling hero detail: 10 cm varied-length boards, 0.5 cm gaps, HVAC junction & mezzanine edge!
        "17_L1_ayous_ceiling_detail": add_camera(
            "Cam_17_L1_AyousCeiling", (1.35, 4.30, 2.10), (3.40, 6.90, 4.18), col, lens=18.5
        ),
        # 18) L1 1st-Floor WC Interior Hero (1:1 flush_wall_v2: Verde Alpi top, walnut vanity, mirror+cove, smoked pendant, WC & upper cabinet!)
        "18_L1_wc_interior": add_camera(
            "Cam_18_L1_WCInterior", (4.06, 1.32, 1.34), (5.42, 0.88, 1.00), col, lens=14.0
        ),
        # 19) L1 Architectural Kitchen & Fluted-Walnut Island Hero (from sunlit living corner looking back toward island, stools & kitchen!)
        "19_L1_kitchen_island": add_camera(
            "Cam_19_L1_KitchenIsland", (0.68, 5.48, 1.48), (3.42, 2.48, 1.12), col, lens=17.5
        ),
        # 20) L2 Mezzanine Lounge & Computer Workstation Hero (clean foreground framing!)
        "20_L2_lounge_desk": add_camera(
            "Cam_20_L2_LoungeDesk", (5.02, 2.38, 3.42), (1.45, 2.22, 2.98), col, lens=16.0
        ),
        # 24) L1 Entry Hallway Hero (unobstructed view down hallway: bench, large backlit spine-wall artwork, unified walnut closet & diffuser alcove!)
        "24_L1_entry_gallery": add_camera(
            "Cam_24_L1_EntryGallery", (0.42, 1.18, 1.34), (2.55, 1.78, 1.20), col, lens=15.0
        ),
        # 21) L3 Parents' Bedroom (West, 11.67 m^2) Hero: Queen bed, nightstands, sconces, walnut headboard & oak parquet!
        "21_L3_parents_bedroom": add_camera(
            "Cam_21_L3_ParentsBed", (2.42, 5.18, 5.70), (0.85, 7.22, 5.36), col, lens=16.5
        ),
        # 22) L3 2 Kids' Bedroom (East, 14.30 m^2) Hero: double wardrobe, twin Scandinavian oak beds, twin sunlit study desks & cognac sill!
        "22_L3_kids_bedroom": add_camera(
            "Cam_22_L3_KidsBed", (3.42, 3.72, 5.68), (4.22, 7.80, 5.34), col, lens=16.0
        ),
        # 23) L1 Living Room Library & Vinyl Wall Hero (positioned inside X < 4.50 so Stair 1 stringer never clips bottom-left!)
        "23_L1_living_hero": add_camera(
            "Cam_23_L1_LivingHero", (4.46, 6.18, 1.44), (0.35, 6.72, 1.52), col, lens=16.5
        ),
        # 25) L1 Flush L-Kitchen Close-Up Hero: Verde Alpi marble countertop/island, brushed stainless backsplash, flush L-cooktop/oven/hood & handleless wardrobe!
        "25_L1_kitchen_closeup": add_camera(
            "Cam_25_L1_KitchenCloseup", (1.18, 4.18, 1.48), (4.05, 2.72, 1.14), col, lens=18.5
        ),
        # 26) L2 Sculptural Charred-Wood & Stainless-Steel Plate Desk Hero + Handleless Mezzanine Storage!
        "26_L2_desk_hero": add_camera(
            "Cam_26_L2_DeskHero", (3.05, 1.42, 3.46), (1.85, 2.55, 2.92), col, lens=20.0
        ),
    }


def set_collection_visibility(col, visible):
    col.hide_render = not visible
    col.hide_viewport = not visible
    for obj in col.objects:
        obj.hide_render = not visible
        obj.hide_viewport = not visible


# =============================================================================
# 12. MAIN BUILD, RENDER & EXPORT PIPELINE
# =============================================================================
def configure_cycles(samples=64, res_x=1280, res_y=854):
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    gpu_enabled = False
    for backend in ("METAL", "OPTIX", "CUDA", "HIP", "ONEAPI"):
        try:
            prefs.compute_device_type = backend
            prefs.get_devices()
            matching = [d for d in prefs.devices if d.type == backend]
            if matching:
                for d in prefs.devices:
                    d.use = d.type == backend
                gpu_enabled = True
                break
        except Exception:
            continue
    scene.cycles.device = "GPU" if gpu_enabled else "CPU"
    scene.cycles.samples = samples
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 8
    scene.cycles.diffuse_bounces = 4
    scene.cycles.glossy_bounces = 4
    scene.cycles.transmission_bounces = 6
    scene.cycles.transparent_max_bounces = 6
    scene.render.resolution_x = res_x
    scene.render.resolution_y = res_y
    scene.render.image_settings.file_format = "PNG"
    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - Medium High Contrast"
    except Exception:
        pass
    scene.view_settings.exposure = 0.05


def ensure_textures():
    """Auto-generate procedural PBR textures if textures/ is missing or incomplete."""
    required = ("charred_wood_col.png", "burgundy_tile_col.png", "burgundy_sofa_col.png", "stair_woven_vinyl_col.png")
    if all(os.path.exists(os.path.join(TEX_DIR, f)) for f in required):
        return
    import subprocess
    gen_script = os.path.join(BASE_DIR, "generate_textures.py")
    print("[INFO] textures/ missing or incomplete — running generate_textures.py ...")
    subprocess.run(["python3", gen_script], check=True)


def main():
    ensure_textures()
    skip_renders = "--no-render" in sys.argv
    fast_mode = "--fast" in sys.argv
    only_cams = None
    for arg in sys.argv:
        if arg.startswith("--only="):
            only_cams = set(arg.split("=", 1)[1].split(","))

    def want_cam(k):
        return (only_cams is None) or (k in only_cams)

    clear_scene()
    mats = build_materials()

    col_struct = make_collection("01_Structure_Outer")
    col_l1 = make_collection("02_Level1_Ground")
    col_l2 = make_collection("03_Level2_Mezzanine")
    col_l3 = make_collection("04_Level3_TopFloor")
    cols = {
        "struct": col_struct,
        "cut_left": make_collection("01a_Cutaway_LeftWall", col_struct),
        "cut_ceil": make_collection("01b_Cutaway_L3Ceiling", col_struct),
        "level1": col_l1,
        "furn_l1": make_collection("02a_Level1_Furniture", col_l1),
        "level2": col_l2,
        "furn_l2": make_collection("03a_Level2_Furniture", col_l2),
        "level3": col_l3,
        "l3_bath": make_collection("04a_Level3_Bathroom_Interior", col_l3),
        "furn_l3": make_collection("04b_Level3_Furniture", col_l3),
        "stairs": make_collection("05_Stairs"),
        "windows": make_collection("06_Windows_And_Sills"),
        "refs": make_collection("07_Ref_LiDAR_Fixtures_Hidden"),
        "lights": make_collection("08_Lighting"),
        "cams": make_collection("09_Cameras"),
    }

    geom = {
        "X_MIN": X_MIN, "X_MAX": X_MAX, "PART_T": PART_T,
        "Y_BACK": Y_BACK, "Y_WIN": Y_WIN, "WIN_X0": WIN_X0, "WIN_X1": WIN_X1,
        "Z_L1": Z_L1, "Z_L3": Z_L3, "Z_L3_CEIL_TOP": Z_L3_CEIL_TOP,
        "L1_WC_X": L1_WC_X, "L3_STAIR_X0": L3_STAIR_X0, "L3_STAIR_X1": L3_STAIR_X1,
        "L3_STAIR_Y1": L3_STAIR_Y1, "L3_BATH_Y1": L3_BATH_Y1,
        "L3_BATH_RIGHT_X": L3_BATH_RIGHT_X, "L3_SPLIT_X0": L3_SPLIT_X0,
        "L3_OFFICE_Y0": L3_OFFICE_Y0,
    }

    build_structure(mats, cols)
    build_level_1(mats, cols)
    build_level_2(mats, cols)
    build_l1_ayous_ceiling(mats, cols)
    build_level_3(mats, cols)
    level3_interior.build_l3_bathroom_interior(mats, cols, geom, add_box_bounds)
    level3_interior.build_interior_doors_and_hardware(mats, cols, geom, add_box_bounds)
    loft_furniture.build_all_furniture(mats, cols, geom, add_box_bounds)
    build_stairs(mats, cols)
    build_windows_and_sills(mats, cols)
    build_lidar_fixture_refs(mats, cols)
    setup_world_and_lights(cols)
    cams = build_cameras(cols)

    configure_cycles(samples=36 if fast_mode else 72, res_x=1200 if fast_mode else 1440, res_y=800 if fast_mode else 960)
    scene = bpy.context.scene
    scene.camera = cams["01_cutaway_3levels"]

    # Ensure full watertight shell is visible before saving master .blend & .glb
    set_collection_visibility(cols["cut_left"], True)
    set_collection_visibility(cols["cut_ceil"], True)

    # Pack all procedural PBR textures inside .blend so it is 100% self-contained!
    bpy.ops.file.pack_all()
    blend_path = os.path.join(SCENES_DIR, "loft_shell.blend")
    bpy.ops.wm.save_as_mainfile(filepath=blend_path, compress=True)
    print(f"[SAVED] {blend_path}")

    # Export web-optimized 3D GLB (JPEG-compressed PBR maps for fast Three.js loading!)
    glb_path = os.path.join(SCENES_DIR, "loft_shell.glb")
    bpy.ops.export_scene.gltf(
        filepath=glb_path,
        export_format="GLB",
        use_visible=True,
        export_materials="EXPORT",
        export_image_format="JPEG",
        export_jpeg_quality=90,
        export_cameras=False,
        export_lights=False,
    )
    print(f"[EXPORTED] {glb_path}")

    if not skip_renders:
        # Clean studio ground plane ONLY for external cutaway architectural diagrams (hidden for interior shots & exports)
        studio_mat = bpy.data.materials.new("Studio_Backdrop_Floor")
        studio_mat.use_nodes = True
        studio_mat.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (*srgb("#E3E7EC"), 1.0)
        studio_mat.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.90
        studio_floor = add_box_bounds("Studio_Ground_Temp", -40, 45, -40, 50, -0.22, -0.185, cols["lights"], studio_mat)

        # Shot 1: 3-level architectural dollhouse cutaway (hide left outer wall & L3 roof/ceiling)
        if want_cam("01_cutaway_3levels"):
            set_collection_visibility(cols["cut_left"], False)
            set_collection_visibility(cols["cut_ceil"], False)
            scene.camera = cams["01_cutaway_3levels"]
            scene.render.filepath = os.path.join(RENDERS_DIR, "01_cutaway_3levels.png")
            bpy.ops.render.render(write_still=True)

        # Shot 5: Level 3 top-down 3D architectural cutaway (keep left wall visible, hide L3 ceiling!)
        if want_cam("05_L3_cutaway_top3d"):
            set_collection_visibility(cols["cut_left"], True)
            set_collection_visibility(cols["cut_ceil"], False)
            scene.camera = cams["05_L3_cutaway_top3d"]
            scene.render.filepath = os.path.join(RENDERS_DIR, "05_L3_cutaway_top3d.png")
            bpy.ops.render.render(write_still=True)

        # Remove temp studio floor before interior views
        bpy.data.objects.remove(studio_floor, do_unlink=True)

        # Shots 2, 3, 4, 6..15: Full enclosed interior views (ALL walls, HVAC bulkhead & L3 ribbed ceiling ON!)
        set_collection_visibility(cols["cut_left"], True)
        set_collection_visibility(cols["cut_ceil"], True)
        for key in (
            "02_L1_living_window", "03_L1_mezzanine_back", "04_L2_mezzanine",
            "06_L3_bedroom_interior", "07_L3_bathroom_expanded", "08_L3_office_interior",
            "09_L1_entry_door_diffuser", "10_L2_hvac_bulkhead", "11_L3_window_beam_pocket",
            "12_L3_bath_tub_door", "13_L3_bath_vanity_shower", "14_L3_bedroom_materials",
            "15_L3_hallway_doors", "16_L3_bath_laundry_aeg", "17_L1_ayous_ceiling_detail",
            "18_L1_wc_interior", "19_L1_kitchen_island", "20_L2_lounge_desk",
            "21_L3_parents_bedroom", "22_L3_kids_bedroom", "23_L1_living_hero",
            "24_L1_entry_gallery", "25_L1_kitchen_closeup", "26_L2_desk_hero",
        ):
            if not want_cam(key):
                continue
            scene.camera = cams[key]
            scene.render.filepath = os.path.join(RENDERS_DIR, f"{key}.png")
            bpy.ops.render.render(write_still=True)

    # Export Interactive 3D Cutaway USDZ (remove left outer wall + L3 roof/ceiling so Quick Look orbits inside all 3 levels!)
    for c_key in ("cut_left", "cut_ceil", "refs", "lights", "cams"):
        for obj in list(cols[c_key].objects):
            bpy.data.objects.remove(obj, do_unlink=True)
    usdz_path = os.path.join(SCENES_DIR, "loft_shell_cutaway.usdz")
    bpy.ops.wm.usd_export(filepath=usdz_path, export_materials=True)
    print(f"[EXPORTED] {usdz_path}")


if __name__ == "__main__":
    main()
