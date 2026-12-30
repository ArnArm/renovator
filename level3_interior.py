"""
Level 3 Photorealistic Interior Architecture & Bathroom Builder
===========================================================================
Recreated 1:1 from post-renovation photos (IMG_5501 + 5 bathroom photos + 4 bedroom photos)
and aligned Apple RoomPlan LiDAR coordinates (scan/full_loft_lidar.glb):
  - Clutter-free architectural finishes & built-in sanitary fixtures ONLY
  - Vertical fluted & smooth mottled travertine-concrete tile split
  - Warm sand-greige limewash plaster on stairwell wall W2
  - Raised espresso-tiled walk-in shower + clear glass enclosure + niche + rain shower
  - Built-in alcove rectangular bathtub + smooth stone apron + wall tub filler + wall sconce
  - Vanity wall concealed faucet + double wall socket (as built, no temporary furniture)
  - Wall-hung rimless oval WC + matte taupe Geberit flush plate + bidet sprayer
  - Vertical 4-bar electric brushed-steel towel warmer + wall outlet on W2
  - Stacked AEG washer & dryer column cleanly recessed in frameless laundry niche
  - Interior warm-wood doors with exact user-specified swing directions (L3 inward toward wall,
    L1 WC outward toward wall) + L3 PVC window tilt-turn handles
"""

import math
import bmesh
import bpy
from mathutils import Matrix, Vector


def set_smooth(obj):
    mesh = obj.data
    if hasattr(mesh, "polygons"):
        for p in mesh.polygons:
            p.use_smooth = True


def add_cylinder_segment(name, p0, p1, radius, col, mat, segments=24):
    """Create a smooth cylinder connecting 3D points p0 -> p1."""
    v0, v1 = Vector(p0), Vector(p1)
    diff = v1 - v0
    length = diff.length
    if length < 1e-5:
        return None
    bm = bmesh.new()
    bmesh.ops.create_cone(
        bm, cap_ends=True, cap_tris=False, segments=segments,
        radius1=radius, radius2=radius, depth=length
    )
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    obj.location = (v0 + v1) * 0.5
    obj.rotation_euler = diff.normalized().to_track_quat("Z", "Y").to_euler()
    col.objects.link(obj)
    obj.data.materials.append(mat)
    set_smooth(obj)
    return obj


def add_tube_curve(name, points, radius, col, mat, bevel_res=6):
    """Build a buttery-smooth cylindrical NURBS hose/pipe mesh along 3D control points."""
    curve = bpy.data.curves.new(name + "_Crv", type="CURVE")
    curve.dimensions = "3D"
    curve.resolution_u = 20
    curve.bevel_depth = radius
    curve.bevel_resolution = bevel_res
    curve.use_fill_caps = True
    spline = curve.splines.new("NURBS")
    spline.points.add(len(points) - 1)
    for idx, pt in enumerate(points):
        spline.points[idx].co = (pt[0], pt[1], pt[2], 1.0)
    spline.order_u = min(3, len(points))
    spline.use_endpoint_u = True
    tmp_obj = bpy.data.objects.new(name + "_Tmp", curve)
    bpy.context.scene.collection.objects.link(tmp_obj)
    deps = bpy.context.evaluated_depsgraph_get()
    eval_obj = tmp_obj.evaluated_get(deps)
    mesh = bpy.data.meshes.new_from_object(eval_obj)
    bpy.data.objects.remove(tmp_obj, do_unlink=True)
    bpy.data.curves.remove(curve)
    obj = bpy.data.objects.new(name, mesh)
    col.objects.link(obj)
    obj.data.materials.append(mat)
    set_smooth(obj)
    return obj


def add_sphere(name, center, radii, col, mat, u_seg=28, v_seg=18):
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=u_seg, v_segments=v_seg, radius=1.0)
    for v in bm.verts:
        v.co.x *= radii[0]
        v.co.y *= radii[1]
        v.co.z *= radii[2]
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    obj.location = center
    col.objects.link(obj)
    obj.data.materials.append(mat)
    set_smooth(obj)
    return obj


def add_torus_ring(name, center, axis, major_r, minor_r, col, mat, maj_seg=40, min_seg=16):
    """Build a clean torus ring (for AEG porthole bezels, overflows, rosettes)."""
    bm = bmesh.new()
    rings = []
    for i in range(maj_seg):
        theta = (2.0 * math.pi * i) / maj_seg
        ct, st = math.cos(theta), math.sin(theta)
        ring = []
        for j in range(min_seg):
            phi = (2.0 * math.pi * j) / min_seg
            r = major_r + minor_r * math.cos(phi)
            x = r * ct
            y = r * st
            z = minor_r * math.sin(phi)
            ring.append(bm.verts.new((x, y, z)))
        rings.append(ring)
    for i in range(maj_seg):
        i2 = (i + 1) % maj_seg
        for j in range(min_seg):
            j2 = (j + 1) % min_seg
            bm.faces.new((rings[i][j], rings[i2][j], rings[i2][j2], rings[i][j2]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    obj.location = center
    if axis == "X":
        obj.rotation_euler = (0.0, math.radians(90.0), 0.0)
    elif axis == "Y":
        obj.rotation_euler = (math.radians(90.0), 0.0, 0.0)
    col.objects.link(obj)
    obj.data.materials.append(mat)
    set_smooth(obj)
    return obj


# =============================================================================
# 1. LEVEL 3 BATHROOM WALL CLADDING, NICHE & LAUNDRY DETAILING
# =============================================================================
def build_l3_bathroom_interior(mats, cols, geom, add_box):
    col = cols["l3_bath"]
    Z = geom["Z_L3"]
    z_top = geom["Z_L3_CEIL_TOP"] - 0.004
    x_west = geom["L3_STAIR_X0"] + geom["PART_T"]  # 1.280
    x_east = geom["L3_BATH_RIGHT_X"]               # 5.298
    y_south = geom["L3_STAIR_Y1"] + geom["PART_T"] # 1.320
    y_north = geom["L3_BATH_Y1"]                   # 3.194

    uv_tile = (1.0 / 1.20, 1.0 / 1.20)
    orig_tile = (0.0, 0.0, Z)
    uv_lime = (1.0 / 2.40, 1.0 / 2.40)
    orig_brown = (4.350, 2.240, Z)

    # -------------------------------------------------------------------------
    # A. BATHROOM WALL FINISHES (Exact 1:1 split from IMG_5501 & Photos 1-5)
    # -------------------------------------------------------------------------
    t_tile = 0.012  # 12 mm real rectified porcelain tile cladding
    t_lime = 0.008  # 8 mm decorative limewash plaster skim on W2

    # 1) East furred flat wall (X = 5.286..5.298):
    #    - Behind WC (Y = 1.320..2.240): Vertical Fluted Stone Tiles floor-to-ceiling (exact Photos 1 & 5!)
    #    - Inside Walk-In Shower (Y = 2.240..3.194): Smooth Mottled Stone Tiles around the recessed horizontal niche
    ny0, ny1 = 2.280, 3.080
    nz0, nz1 = Z + 1.180, Z + 1.500
    n_depth = 0.140  # 14 cm deep tiled recessed shampoo niche
    sh_split_y = 2.240
    # Fluted WC zone (Y = 1.320..2.240)
    add_box("Bath_Tile_East_WC_Fluted", x_east - t_tile, x_east, y_south, sh_split_y, Z, z_top, col, mats["bath_fluted"], uv_scale=uv_tile, uv_origin=orig_tile)
    # Fluted stone shower east wall split cleanly around recessed smooth-tiled niche (Y = 2.240..3.194)
    add_box("Bath_Tile_East_ShBot", x_east - t_tile, x_east, sh_split_y, y_north, Z, nz0, col, mats["bath_fluted"], uv_scale=uv_tile, uv_origin=orig_tile)
    add_box("Bath_Tile_East_ShTop", x_east - t_tile, x_east, sh_split_y, y_north, nz1, z_top, col, mats["bath_fluted"], uv_scale=uv_tile, uv_origin=orig_tile)
    add_box("Bath_Tile_East_ShMidS", x_east - t_tile, x_east, sh_split_y, ny0, nz0, nz1, col, mats["bath_fluted"], uv_scale=uv_tile, uv_origin=orig_tile)
    add_box("Bath_Tile_East_ShMidN", x_east - t_tile, x_east, ny1, y_north, nz0, nz1, col, mats["bath_fluted"], uv_scale=uv_tile, uv_origin=orig_tile)

    # Recessed Shower Niche Smooth Mottled Stone Lining (back + bottom + top + sides)
    nx_back = x_east + n_depth
    add_box("Bath_Niche_Back", nx_back - 0.012, nx_back, ny0, ny1, nz0, nz1, col, mats["bath_smooth"], uv_scale=uv_tile, uv_origin=orig_tile)
    add_box("Bath_Niche_Bot", x_east - t_tile, nx_back - 0.012, ny0, ny1, nz0, nz0 + 0.012, col, mats["bath_smooth"], uv_scale=uv_tile, uv_origin=orig_tile)
    add_box("Bath_Niche_Top", x_east - t_tile, nx_back - 0.012, ny0, ny1, nz1 - 0.012, nz1, col, mats["bath_smooth"], uv_scale=uv_tile, uv_origin=orig_tile)
    add_box("Bath_Niche_SideS", x_east - t_tile, nx_back - 0.012, ny0, ny0 + 0.012, nz0 + 0.012, nz1 - 0.012, col, mats["bath_smooth"], uv_scale=uv_tile, uv_origin=orig_tile)
    add_box("Bath_Niche_SideN", x_east - t_tile, nx_back - 0.012, ny1 - 0.012, ny1, nz0 + 0.012, nz1 - 0.012, col, mats["bath_smooth"], uv_scale=uv_tile, uv_origin=orig_tile)

    # 2) North long wall (Y = 3.182..3.194): Vertical Fluted Stone Tiles floor-to-ceiling
    add_box("Bath_Tile_North", x_west, x_east - t_tile, y_north - t_tile, y_north, Z, z_top, col, mats["bath_fluted"], uv_scale=uv_tile, uv_origin=orig_tile)

    # 3) West entrance wall (X = 1.280..1.292): Vertical Fluted Stone Tiles around doorway (Y=1.42..2.22, H=2.12)
    add_box("Bath_Tile_West_SouthJamb", x_west, x_west + t_tile, y_south, 1.420, Z, z_top, col, mats["bath_fluted"], uv_scale=uv_tile, uv_origin=orig_tile)
    add_box("Bath_Tile_West_TubWall", x_west, x_west + t_tile, 2.220, y_north - t_tile, Z, z_top, col, mats["bath_fluted"], uv_scale=uv_tile, uv_origin=orig_tile)
    add_box("Bath_Tile_West_DoorHead", x_west, x_west + t_tile, 1.420, 2.220, Z + 2.120, z_top, col, mats["bath_fluted"], uv_scale=uv_tile, uv_origin=orig_tile)

    # 4) South stairwell wall W2 (Y = 1.320..1.328) + Laundry portal header: Warm Sand-Greige Limewash Plaster!
    add_box("Bath_Limewash_W2_Main", x_west + t_tile, 4.580, y_south, y_south + t_lime, Z, z_top, col, mats["bath_limewash"], uv_scale=uv_lime, uv_origin=orig_tile)
    add_box("Bath_Limewash_W2_LaundryHead", 4.580, x_east - t_tile, y_south, y_south + t_lime, Z + 2.170, z_top, col, mats["bath_limewash"], uv_scale=uv_lime, uv_origin=orig_tile)

    # 5) Laundry Niche Low White Plastered Pipe Plinth (along east wall X = 5.34..5.536, exact Photo 4 & IMG_5501!)
    add_box("Bath_Laundry_PipePlinth", 5.340, geom["X_MAX"] - 0.002, geom["Y_BACK"], geom["L3_STAIR_Y1"], Z, Z + 0.165, col, mats["l3_wall"], bevel=0.003)

    # -------------------------------------------------------------------------
    # B. RAISED WALK-IN SHOWER TRAY, LINEAR DRAIN & GLASS ENCLOSURE (NE Corner)
    # -------------------------------------------------------------------------
    sh_x0 = 4.350
    sh_x1 = x_east - t_tile  # 5.286
    sh_y0 = 2.240
    sh_y1 = y_north - t_tile  # 3.182
    sh_z1 = Z + 0.105  # 10.5 cm raised tiled shower deck (exact IMG_5501!)

    # Raised espresso-tiled shower deck
    add_box("Bath_Shower_Tray", sh_x0, sh_x1, sh_y0, sh_y1, Z, sh_z1, col, mats["bath_tile_l3"], bevel=0.002, uv_scale=uv_tile, uv_origin=orig_brown)
    # Crisp dark brushed-metal L-trim along outer shower tray step corner
    add_box("Bath_Shower_TrimFront", sh_x0 - 0.005, sh_x1, sh_y0 - 0.005, sh_y0 + 0.006, sh_z1 - 0.012, sh_z1 + 0.002, col, mats["flush_plate_taupe"])
    add_box("Bath_Shower_TrimLeft", sh_x0 - 0.005, sh_x0 + 0.006, sh_y0 - 0.005, sh_y1, sh_z1 - 0.012, sh_z1 + 0.002, col, mats["flush_plate_taupe"])
    # Recessed brushed-steel linear slot drain along north shower wall (exact IMG_5501!)
    add_box("Bath_Shower_DrainFrame", sh_x0 + 0.065, sh_x1 - 0.065, sh_y1 - 0.088, sh_y1 - 0.036, sh_z1 - 0.002, sh_z1 + 0.003, col, mats["brushed_steel"])
    add_box("Bath_Shower_DrainSlotL", sh_x0 + 0.072, sh_x1 - 0.072, sh_y1 - 0.084, sh_y1 - 0.078, sh_z1 + 0.001, sh_z1 + 0.004, col, mats["diffuser_gap"])
    add_box("Bath_Shower_DrainSlotR", sh_x0 + 0.072, sh_x1 - 0.072, sh_y1 - 0.046, sh_y1 - 0.040, sh_z1 + 0.001, sh_z1 + 0.004, col, mats["diffuser_gap"])

    # L-Shaped Clear Tempered Glass Shower Enclosure (exact Photos 1 & 5!)
    gl_z0 = sh_z1 + 0.002
    gl_z1 = sh_z1 + 2.020  # Z = 6.565 (terminates cleanly just beneath precast ceiling beam at Y=2.22!)
    gl_x = sh_x0 + 0.022
    gl_y = sh_y0 + 0.022
    # Slim brushed-chrome perimeter U-channels & vertical corner post
    add_box("Bath_Shower_ChanWallN", gl_x - 0.012, gl_x + 0.012, sh_y1 - 0.022, sh_y1, gl_z0, gl_z1, col, mats["brushed_steel"], bevel=0.001)
    add_box("Bath_Shower_ChanFloorW", gl_x - 0.010, gl_x + 0.010, gl_y, sh_y1, gl_z0, gl_z0 + 0.020, col, mats["brushed_steel"])
    add_box("Bath_Shower_CornerPost", gl_x - 0.015, gl_x + 0.015, gl_y - 0.015, gl_y + 0.015, gl_z0, gl_z1 + 0.012, col, mats["brushed_steel"], bevel=0.002)
    add_box("Bath_Shower_DoorSillStrip", gl_x + 0.015, sh_x1, gl_y - 0.008, gl_y + 0.008, gl_z0, gl_z0 + 0.014, col, mats["brushed_steel"])
    # Top chrome stabilizer bar connecting corner post -> east wall above glass
    add_cylinder_segment("Bath_Shower_TopBar", (gl_x, gl_y, gl_z1 - 0.015), (sh_x1, gl_y, gl_z1 - 0.015), 0.008, col, mats["brushed_steel"], segments=16)
    # Fixed West Glass Panel
    add_box("Bath_Shower_GlassWest", gl_x - 0.004, gl_x + 0.004, gl_y + 0.015, sh_y1 - 0.018, gl_z0 + 0.018, gl_z1, col, mats["shower_glass"])
    # Hinged Front Glass Door (closed cleanly with subtle gap & chrome hinges on east wall)
    add_box("Bath_Shower_GlassDoor", gl_x + 0.018, sh_x1 - 0.008, gl_y - 0.004, gl_y + 0.004, gl_z0 + 0.016, gl_z1, col, mats["shower_glass"])
    for hz in (gl_z0 + 0.36, gl_z1 - 0.32):
        add_box(f"Bath_Shower_Hinge_{hz:.2f}", sh_x1 - 0.055, sh_x1, gl_y - 0.014, gl_y + 0.014, hz - 0.032, hz + 0.032, col, mats["brushed_steel"], bevel=0.002)
    # Sleek round brushed-chrome door knob handle on left side of glass door (Photo 5!)
    add_cylinder_segment("Bath_Shower_KnobStem", (gl_x + 0.075, gl_y - 0.032, Z + 1.02), (gl_x + 0.075, gl_y + 0.032, Z + 1.02), 0.010, col, mats["brushed_steel"], segments=20)
    add_cylinder_segment("Bath_Shower_KnobCapOut", (gl_x + 0.075, gl_y - 0.038, Z + 1.02), (gl_x + 0.075, gl_y - 0.026, Z + 1.02), 0.016, col, mats["brushed_steel"], segments=20)
    add_cylinder_segment("Bath_Shower_KnobCapIn", (gl_x + 0.075, gl_y + 0.026, Z + 1.02), (gl_x + 0.075, gl_y + 0.038, Z + 1.02), 0.016, col, mats["brushed_steel"], segments=20)

    # Overhead Brushed-Steel Rain Showerhead on L-arm from North Wall (Y = sh_y1, exact Photo 5 & IMG_5501!)
    rs_x = 4.820
    rs_z = Z + 2.220  # Z = 6.66
    add_cylinder_segment("Bath_Rain_WallPlate", (rs_x, sh_y1 - 0.008, rs_z), (rs_x, sh_y1, rs_z), 0.030, col, mats["brushed_steel"], segments=24)
    add_tube_curve("Bath_Rain_Arm", [
        (rs_x, sh_y1, rs_z),
        (rs_x, sh_y1 - 0.36, rs_z),
        (rs_x, sh_y1 - 0.40, rs_z - 0.02),
        (rs_x, sh_y1 - 0.41, rs_z - 0.09),
    ], 0.011, col, mats["brushed_steel"], bevel_res=8)
    add_cylinder_segment("Bath_Rain_HeadDisc", (rs_x, sh_y1 - 0.41, rs_z - 0.105), (rs_x, sh_y1 - 0.41, rs_z - 0.092), 0.145, col, mats["brushed_steel"], segments=36)

    # Concealed Wall Shower Mixer & Vertical Handheld Wand + Hose on North Wall (Y = sh_y1, exact IMG_5501 & Photo 5!)
    mx_x, mx_z = 4.780, Z + 1.080
    add_cylinder_segment("Bath_Shower_MixerRosette", (mx_x, sh_y1 - 0.010, mx_z), (mx_x, sh_y1, mx_z), 0.072, col, mats["brushed_steel"], segments=28)
    add_cylinder_segment("Bath_Shower_MixerBody", (mx_x, sh_y1 - 0.068, mx_z), (mx_x, sh_y1 - 0.010, mx_z), 0.022, col, mats["brushed_steel"], segments=20)
    add_cylinder_segment("Bath_Shower_MixerLever", (mx_x, sh_y1 - 0.060, mx_z), (mx_x + 0.090, sh_y1 - 0.068, mx_z - 0.015), 0.008, col, mats["brushed_steel"], segments=16)
    # Handheld wand resting vertically in cradle to right of mixer
    hw_x = mx_x + 0.130
    add_cylinder_segment("Bath_Shower_WandMount", (hw_x, sh_y1 - 0.055, mx_z), (hw_x, sh_y1, mx_z), 0.018, col, mats["brushed_steel"], segments=20)
    add_cylinder_segment("Bath_Shower_WandBody", (hw_x, sh_y1 - 0.060, mx_z - 0.04), (hw_x, sh_y1 - 0.060, mx_z + 0.18), 0.014, col, mats["brushed_steel"], segments=20)
    add_tube_curve("Bath_Shower_Hose", [
        (hw_x, sh_y1 - 0.055, mx_z - 0.04),
        (hw_x + 0.02, sh_y1 - 0.08, mx_z - 0.28),
        (hw_x + 0.04, sh_y1 - 0.09, mx_z - 0.56),
        (hw_x + 0.01, sh_y1 - 0.07, mx_z - 0.42),
        (hw_x - 0.01, sh_y1 - 0.03, mx_z - 0.04),
    ], 0.0065, col, mats["black_rubber"], bevel_res=6)

    # -------------------------------------------------------------------------
    # C. WALL-HUNG RIMLESS WHITE WC, MATTE TAUPE FLUSH PLATE & BIDET SPRAYER
    # -------------------------------------------------------------------------
    wc_y = 1.780
    wc_x_wall = x_east - t_tile  # 5.286
    wc_z_rim = Z + 0.420         # 42 cm standard rim height (4.860)

    # Sculpted curved Villeroy & Boch style oval wall-hung WC bowl (lofted smooth bmesh rings!)
    bm = bmesh.new()
    # Profile rings from Z = Z+0.12 (bottom curve) up to Z+0.42 (top flat rim), oriented extending -X from wall
    ring_specs = [
        # (z_off, x_len, y_half, y_back_half)
        (0.115, 0.26, 0.085, 0.105),
        (0.145, 0.36, 0.125, 0.145),
        (0.200, 0.45, 0.158, 0.168),
        (0.280, 0.51, 0.178, 0.178),
        (0.360, 0.53, 0.184, 0.182),
        (0.412, 0.535, 0.185, 0.182),
    ]
    n_seg = 36
    rings = []
    for z_off, x_len, y_half, y_back in ring_specs:
        ring = []
        for k in range(n_seg):
            ang = (2.0 * math.pi * k) / n_seg
            ca, sa = math.cos(ang), math.sin(ang)
            if ca >= 0:  # front rounded oval extending -X
                lx = -(x_len * 0.42 + x_len * 0.58 * ca)
                ly = y_half * sa
            else:        # back straight taper into wall at lx = 0
                t_b = -ca  # 0 at side -> 1 at back center
                lx = -x_len * 0.42 * (1.0 - t_b)
                ly = (y_half * (1.0 - t_b) + y_back * t_b) * sa
            ring.append(bm.verts.new((wc_x_wall + lx, wc_y + ly, Z + z_off)))
        rings.append(ring)
    for r_i in range(len(rings) - 1):
        for k in range(n_seg):
            k2 = (k + 1) % n_seg
            bm.faces.new((rings[r_i][k], rings[r_i][k2], rings[r_i + 1][k2], rings[r_i + 1][k]))
    bm.faces.new(list(reversed(rings[0])))
    bm.faces.new(rings[-1])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    wc_mesh = bpy.data.meshes.new("Bath_WC_Bowl")
    bm.to_mesh(wc_mesh)
    bm.free()
    wc_obj = bpy.data.objects.new("Bath_WC_Bowl", wc_mesh)
    col.objects.link(wc_obj)
    wc_obj.data.materials.append(mats["ceramic_white"])
    set_smooth(wc_obj)

    # Slim closed glossy white seat & lid resting cleanly on top of WC rim
    add_sphere("Bath_WC_SeatRing", (wc_x_wall - 0.255, wc_y, wc_z_rim + 0.006), (0.245, 0.178, 0.014), col, mats["ceramic_white"], u_seg=32, v_seg=12)
    add_sphere("Bath_WC_LidClosed", (wc_x_wall - 0.252, wc_y, wc_z_rim + 0.022), (0.242, 0.176, 0.012), col, mats["ceramic_white"], u_seg=32, v_seg=12)
    add_box("Bath_WC_HingeBar", wc_x_wall - 0.065, wc_x_wall, wc_y - 0.11, wc_y + 0.11, wc_z_rim - 0.004, wc_z_rim + 0.022, col, mats["ceramic_white"], bevel=0.004)

    # Matte Dark Taupe-Grey Rectangular Dual Flush Plate directly above WC (exact IMG_5501!)
    fp_z0, fp_z1 = Z + 1.020, Z + 1.185
    add_box("Bath_WC_FlushPlate", wc_x_wall - 0.011, wc_x_wall, wc_y - 0.122, wc_y + 0.122, fp_z0, fp_z1, col, mats["flush_plate_taupe"], bevel=0.002)
    add_box("Bath_WC_FlushBtnBig", wc_x_wall - 0.014, wc_x_wall - 0.010, wc_y - 0.095, wc_y + 0.012, fp_z0 + 0.042, fp_z1 - 0.042, col, mats["flush_plate_taupe"], bevel=0.001)
    add_box("Bath_WC_FlushBtnSmall", wc_x_wall - 0.014, wc_x_wall - 0.010, wc_y + 0.024, wc_y + 0.095, fp_z0 + 0.042, fp_z1 - 0.042, col, mats["flush_plate_taupe"], bevel=0.001)

    # Brushed-Steel Hygienic Bidet Sprayer + Hose left of WC (Y = 2.09, exact IMG_5501!)
    bd_y, bd_z = 2.090, Z + 0.640
    add_cylinder_segment("Bath_Bidet_WallMount", (wc_x_wall - 0.045, bd_y, bd_z), (wc_x_wall, bd_y, bd_z), 0.016, col, mats["brushed_steel"], segments=18)
    add_cylinder_segment("Bath_Bidet_Handle", (wc_x_wall - 0.048, bd_y, bd_z - 0.02), (wc_x_wall - 0.048, bd_y, bd_z + 0.105), 0.012, col, mats["brushed_steel"], segments=18)
    add_cylinder_segment("Bath_Bidet_Nozzle", (wc_x_wall - 0.072, bd_y, bd_z + 0.095), (wc_x_wall - 0.042, bd_y, bd_z + 0.095), 0.011, col, mats["brushed_steel"], segments=16)
    add_tube_curve("Bath_Bidet_Hose", [
        (wc_x_wall - 0.048, bd_y, bd_z - 0.02),
        (wc_x_wall - 0.065, bd_y + 0.01, bd_z - 0.26),
        (wc_x_wall - 0.055, bd_y - 0.01, bd_z - 0.45),
        (wc_x_wall - 0.032, bd_y - 0.02, bd_z - 0.25),
        (wc_x_wall - 0.020, bd_y, bd_z - 0.02),
    ], 0.006, col, mats["black_rubber"], bevel_res=6)

    # -------------------------------------------------------------------------
    # D. VERTICAL 4-BAR ELECTRIC BRUSHED-STEEL TOWEL WARMER + OUTLET ON W2
    # -------------------------------------------------------------------------
    tw_y = y_south + t_lime  # 1.328
    tw_xs = [4.100, 4.195, 4.290, 4.385]
    tw_z0, tw_z1 = Z + 0.640, Z + 1.940
    for idx, tx in enumerate(tw_xs):
        add_cylinder_segment(f"Bath_TowelWarmer_Bar_{idx+1}", (tx, tw_y + 0.068, tw_z0), (tx, tw_y + 0.068, tw_z1), 0.015, col, mats["brushed_steel"], segments=20)
        for sz in (tw_z0 + 0.12, tw_z1 - 0.12):
            add_cylinder_segment(f"Bath_TowelWarmer_Mount_{idx+1}_{sz:.2f}", (tx, tw_y, sz), (tx, tw_y + 0.068, sz), 0.009, col, mats["brushed_steel"], segments=14)
    # Cross bridge bars & bottom thermostat dial (exact IMG_5501!)
    for bz in (tw_z0 + 0.14, tw_z1 - 0.14):
        add_cylinder_segment(f"Bath_TowelWarmer_Cross_{bz:.2f}", (tw_xs[0], tw_y + 0.056, bz), (tw_xs[-1], tw_y + 0.056, bz), 0.010, col, mats["brushed_steel"], segments=16)
    add_cylinder_segment("Bath_TowelWarmer_Dial", (tw_xs[0], tw_y + 0.068, tw_z0 - 0.025), (tw_xs[0], tw_y + 0.068, tw_z0), 0.021, col, mats["brushed_steel"], segments=20)
    # Single white wall outlet below towel warmer
    add_box("Bath_W2_OutletFrame", 4.240, 4.322, tw_y, tw_y + 0.009, Z + 0.300, Z + 0.382, col, mats["ceramic_white"], bevel=0.002)
    add_cylinder_segment("Bath_W2_OutletRecess", (4.281, tw_y + 0.008, Z + 0.341), (4.281, tw_y + 0.011, Z + 0.341), 0.021, col, mats["white_frame"], segments=20)

    # -------------------------------------------------------------------------
    # E. BUILT-IN ALCOVE RECTANGULAR BATHTUB + SMOOTH STONE APRON + FILLER + SCONCE
    #    Exact Photo 3 (838cd680.jpg) + LiDAR bathtub_F3_0 (X=1.29..3.06, Y=2.40..3.18)
    # -------------------------------------------------------------------------
    tb_x0 = x_west + t_tile  # 1.292
    tb_x1 = 3.050            # 175.8 cm built-in alcove tub (matches Photo 3 & LiDAR!)
    tb_y0 = 2.400
    tb_y1 = y_north - t_tile # 3.182 (78.2 cm wide!)
    tb_z1 = Z + 0.585        # 58.5 cm rim height (exact Photo 3!)

    # Front & East end built-in smooth mottled stone tiled apron surround
    add_box("Bath_Tub_ApronFront", tb_x0, tb_x1, tb_y0, tb_y0 + 0.055, Z, tb_z1 - 0.022, col, mats["bath_smooth"], bevel=0.002, uv_scale=uv_tile, uv_origin=orig_tile)
    add_box("Bath_Tub_ApronEast", tb_x1 - 0.055, tb_x1, tb_y0 + 0.055, tb_y1, Z, tb_z1 - 0.022, col, mats["bath_smooth"], bevel=0.002, uv_scale=uv_tile, uv_origin=orig_tile)

    # Glossy White Acrylic Rectangular Bathtub Basin (clean rim + sloped hollow interior!)
    rim_t = 0.072
    rim_z0 = tb_z1 - 0.024
    # 4 crisp rim edges surrounding the open inner basin
    add_box("Bath_Tub_RimFront", tb_x0, tb_x1, tb_y0 - 0.004, tb_y0 + rim_t, rim_z0, tb_z1, col, mats["ceramic_white"], bevel=0.004)
    add_box("Bath_Tub_RimBack", tb_x0, tb_x1, tb_y1 - rim_t, tb_y1, rim_z0, tb_z1, col, mats["ceramic_white"], bevel=0.004)
    add_box("Bath_Tub_RimWest", tb_x0, tb_x0 + rim_t + 0.03, tb_y0 + rim_t, tb_y1 - rim_t, rim_z0, tb_z1, col, mats["ceramic_white"], bevel=0.004)
    add_box("Bath_Tub_RimEast", tb_x1 - rim_t - 0.03, tb_x1, tb_y0 + rim_t, tb_y1 - rim_t, rim_z0, tb_z1, col, mats["ceramic_white"], bevel=0.004)

    # Tapered ergonomic white acrylic inner tub shell (watertight under rim: ring 0 tucks cleanly beneath all 4 rim edges!)
    bm_t = bmesh.new()
    ix0, ix1 = tb_x0 + rim_t + 0.025, tb_x1 - rim_t - 0.025
    iy0, iy1 = tb_y0 + rim_t - 0.005, tb_y1 - rim_t + 0.005
    # (rx0, rx1, ry0, ry1, rz, corner_chamfer)
    t_rings = [
        (ix0 - 0.022, ix1 + 0.022, iy0 - 0.022, iy1 + 0.022, rim_z0 + 0.004, 0.004),
        (ix0 + 0.015, ix1 - 0.015, iy0 + 0.008, iy1 - 0.008, rim_z0 - 0.018, 0.038),
        (ix0 + 0.075, ix1 - 0.055, iy0 + 0.036, iy1 - 0.036, tb_z1 - 0.165, 0.068),
        (ix0 + 0.165, ix1 - 0.095, iy0 + 0.065, iy1 - 0.065, tb_z1 - 0.360, 0.078),
        (ix0 + 0.220, ix1 - 0.125, iy0 + 0.085, iy1 - 0.085, Z + 0.145,     0.082),
    ]
    tr_verts = []
    for rx0, rx1, ry0, ry1, rz, c in t_rings:
        pts = [
            (rx0 + c, ry0, rz), (rx1 - c, ry0, rz),
            (rx1, ry0 + c, rz), (rx1, ry1 - c, rz),
            (rx1 - c, ry1, rz), (rx0 + c, ry1, rz),
            (rx0, ry1 - c, rz), (rx0, ry0 + c, rz),
        ]
        tr_verts.append([bm_t.verts.new(p) for p in pts])
    for r_i in range(len(tr_verts) - 1):
        for k in range(8):
            k2 = (k + 1) % 8
            bm_t.faces.new((tr_verts[r_i][k], tr_verts[r_i + 1][k], tr_verts[r_i + 1][k2], tr_verts[r_i][k2]))
    bm_t.faces.new(tr_verts[-1])
    bmesh.ops.recalc_face_normals(bm_t, faces=bm_t.faces)
    tub_mesh = bpy.data.meshes.new("Bath_Tub_Basin")
    bm_t.to_mesh(tub_mesh)
    bm_t.free()
    tub_obj = bpy.data.objects.new("Bath_Tub_Basin", tub_mesh)
    col.objects.link(tub_obj)
    tub_obj.data.materials.append(mats["ceramic_white"])
    set_smooth(tub_obj)
    # Brushed-steel pop-up drain & overflow ring
    add_cylinder_segment("Bath_Tub_Drain", (0.5 * (tb_x0 + tb_x1) + 0.25, 0.5 * (tb_y0 + tb_y1), Z + 0.144), (0.5 * (tb_x0 + tb_x1) + 0.25, 0.5 * (tb_y0 + tb_y1), Z + 0.150), 0.032, col, mats["brushed_steel"], segments=24)
    add_torus_ring("Bath_Tub_Overflow", (0.5 * (tb_x0 + tb_x1) + 0.25, iy1 - 0.025, tb_z1 - 0.10), "Y", 0.022, 0.005, col, mats["brushed_steel"])

    # Concealed Wall-Mounted Brushed-Steel Tub Filler + Handheld Wand + Hose (exact Photo 3!)
    tf_x = 2.420
    tf_z = tb_z1 + 0.210  # ~21 cm above tub rim
    # Right rosette + single-lever mixer
    add_cylinder_segment("Bath_TubFaucet_MixRos", (tf_x + 0.14, tb_y1 - 0.010, tf_z), (tf_x + 0.14, tb_y1, tf_z), 0.032, col, mats["brushed_steel"], segments=22)
    add_cylinder_segment("Bath_TubFaucet_MixBody", (tf_x + 0.14, tb_y1 - 0.070, tf_z), (tf_x + 0.14, tb_y1 - 0.010, tf_z), 0.018, col, mats["brushed_steel"], segments=18)
    add_cylinder_segment("Bath_TubFaucet_MixLever", (tf_x + 0.14, tb_y1 - 0.062, tf_z), (tf_x + 0.20, tb_y1 - 0.068, tf_z + 0.04), 0.007, col, mats["brushed_steel"], segments=14)
    # Center cylindrical horizontal tub filler spout
    add_cylinder_segment("Bath_TubFaucet_SpoutRos", (tf_x, tb_y1 - 0.010, tf_z), (tf_x, tb_y1, tf_z), 0.030, col, mats["brushed_steel"], segments=22)
    add_cylinder_segment("Bath_TubFaucet_Spout", (tf_x, tb_y1 - 0.195, tf_z), (tf_x, tb_y1 - 0.010, tf_z), 0.013, col, mats["brushed_steel"], segments=20)
    # Left rosette + vertical cylindrical hand shower wand + curved black hose
    add_cylinder_segment("Bath_TubFaucet_WandRos", (tf_x - 0.13, tb_y1 - 0.010, tf_z), (tf_x - 0.13, tb_y1, tf_z), 0.028, col, mats["brushed_steel"], segments=22)
    add_cylinder_segment("Bath_TubFaucet_WandHold", (tf_x - 0.13, tb_y1 - 0.060, tf_z), (tf_x - 0.13, tb_y1 - 0.010, tf_z), 0.014, col, mats["brushed_steel"], segments=18)
    add_cylinder_segment("Bath_TubFaucet_Wand", (tf_x - 0.13, tb_y1 - 0.062, tf_z - 0.03), (tf_x - 0.13, tb_y1 - 0.062, tf_z + 0.18), 0.013, col, mats["brushed_steel"], segments=20)
    add_tube_curve("Bath_TubFaucet_Hose", [
        (tf_x - 0.13, tb_y1 - 0.062, tf_z - 0.03),
        (tf_x - 0.14, tb_y1 - 0.13, tb_z1 - 0.08),
        (tf_x - 0.10, tb_y1 - 0.16, tb_z1 - 0.24),
        (tf_x - 0.05, tb_y1 - 0.10, tb_z1 - 0.08),
        (tf_x - 0.08, tb_y1 - 0.03, tf_z - 0.02),
    ], 0.006, col, mats["black_rubber"], bevel_res=6)

    # Round Glowing Opal Glass Wall Sconce on West Fluted Wall above Bathtub (exact Photo 3!)
    sc_x, sc_y, sc_z = tb_x0 + 0.002, 2.790, Z + 1.920
    add_cylinder_segment("Bath_TubSconce_Base", (tb_x0, sc_y, sc_z), (tb_x0 + 0.024, sc_y, sc_z), 0.082, col, mats["white_frame"], segments=28)
    add_sphere("Bath_TubSconce_Globe", (tb_x0 + 0.036, sc_y, sc_z), (0.048, 0.078, 0.078), col, mats["sconce_glow"], u_seg=28, v_seg=18)

    # -------------------------------------------------------------------------
    # F. VANITY WALL CONCEALED FAUCET & DOUBLE SOCKET (Center North Wall, Photo 5!)
    #    Exact as currently built (zero temporary changing table / boxes!)
    # -------------------------------------------------------------------------
    vf_x, vf_z = 3.560, Z + 1.070
    # Mixer lever rosette (left) + curved slender wall spout (right)
    add_cylinder_segment("Bath_VanityFaucet_MixRos", (vf_x - 0.065, tb_y1 - 0.010, vf_z), (vf_x - 0.065, tb_y1, vf_z), 0.030, col, mats["brushed_steel"], segments=22)
    add_cylinder_segment("Bath_VanityFaucet_MixBody", (vf_x - 0.065, tb_y1 - 0.065, vf_z), (vf_x - 0.065, tb_y1 - 0.010, vf_z), 0.016, col, mats["brushed_steel"], segments=18)
    add_cylinder_segment("Bath_VanityFaucet_Lever", (vf_x - 0.065, tb_y1 - 0.058, vf_z), (vf_x - 0.015, tb_y1 - 0.064, vf_z + 0.035), 0.007, col, mats["brushed_steel"], segments=14)
    add_cylinder_segment("Bath_VanityFaucet_SpoutRos", (vf_x + 0.055, tb_y1 - 0.010, vf_z), (vf_x + 0.055, tb_y1, vf_z), 0.028, col, mats["brushed_steel"], segments=22)
    add_tube_curve("Bath_VanityFaucet_Spout", [
        (vf_x + 0.055, tb_y1, vf_z),
        (vf_x + 0.055, tb_y1 - 0.175, vf_z),
        (vf_x + 0.055, tb_y1 - 0.195, vf_z - 0.018),
        (vf_x + 0.055, tb_y1 - 0.198, vf_z - 0.042),
    ], 0.010, col, mats["brushed_steel"], bevel_res=8)
    # Double white wall electrical outlet to the right of faucet (exact Photo 5!)
    so_x, so_z = 3.920, Z + 1.135
    add_box("Bath_Vanity_DoubleSocket", so_x - 0.078, so_x + 0.078, tb_y1 - 0.010, tb_y1, so_z - 0.042, so_z + 0.042, col, mats["ceramic_white"], bevel=0.002)
    add_cylinder_segment("Bath_Vanity_SocketRec1", (so_x - 0.036, tb_y1 - 0.012, so_z), (so_x - 0.036, tb_y1 - 0.008, so_z), 0.020, col, mats["white_frame"], segments=18)
    add_cylinder_segment("Bath_Vanity_SocketRec2", (so_x + 0.036, tb_y1 - 0.012, so_z), (so_x + 0.036, tb_y1 - 0.008, so_z), 0.020, col, mats["white_frame"], segments=18)

    # -------------------------------------------------------------------------
    # G. STACKED AEG WASHER & DRYER COLUMN IN LAUNDRY NICHE (Photo 4 + LiDAR!)
    #    X = 4.38..4.98 (60 cm), Y = 0.14..0.76 (62 cm), facing +Y into bathroom
    # -------------------------------------------------------------------------
    ax0, ax1 = 4.380, 4.980
    ay0, ay1 = 0.140, 0.760
    ax_mid = 0.5 * (ax0 + ax1)

    def add_aeg_unit(tag, z_base, is_dryer=False):
        z_top_u = z_base + 0.850
        # Main white enameled cabinet body
        add_box(f"AEG_{tag}_Body", ax0, ax1, ay0, ay1, z_base + 0.012, z_top_u, col, mats["aeg_white"], bevel=0.005)
        # Recessed dark plinth shadow feet
        add_box(f"AEG_{tag}_Feet", ax0 + 0.025, ax1 - 0.025, ay0 + 0.02, ay1 - 0.025, z_base, z_base + 0.014, col, mats["black_steel"])
        # Signature AEG glossy black upper control fascia panel (top 14.5 cm)
        add_box(f"AEG_{tag}_Fascia", ax0 + 0.004, ax1 - 0.004, ay1 - 0.005, ay1 + 0.008, z_top_u - 0.145, z_top_u - 0.004, col, mats["aeg_black_gloss"], bevel=0.003)
        # Program selector rotary dial in center of fascia
        dial_mat = mats["brushed_steel"] if not is_dryer else mats["black_steel"]
        add_cylinder_segment(f"AEG_{tag}_Dial", (ax_mid, ay1 + 0.006, z_top_u - 0.075), (ax_mid, ay1 + 0.026, z_top_u - 0.075), 0.026, col, dial_mat, segments=24)
        # Large glossy black porthole bezel + recessed dark glass + metallic inner drum hint
        porthole_z = z_base + (0.445 if is_dryer else 0.425)
        add_torus_ring(f"AEG_{tag}_PortholeRim", (ax_mid, ay1 + 0.014, porthole_z), "Y", 0.210, 0.032, col, mats["aeg_black_gloss"], maj_seg=40, min_seg=14)
        add_cylinder_segment(f"AEG_{tag}_PortholeGlass", (ax_mid, ay1 - 0.015, porthole_z), (ax_mid, ay1 + 0.012, porthole_z), 0.184, col, mats["aeg_black_gloss"], segments=36)
        add_torus_ring(f"AEG_{tag}_InnerDrum", (ax_mid, ay1 + 0.006, porthole_z), "Y", 0.155, 0.008, col, mats["aeg_dark_drum"], maj_seg=32, min_seg=10)
        if is_dryer:
            # Signature lower front condenser ventilation grille on AEG dryer (Photo 4!)
            add_box(f"AEG_{tag}_VentGrille", ax0 + 0.055, ax1 - 0.055, ay1 - 0.004, ay1 + 0.004, z_base + 0.035, z_base + 0.105, col, mats["diffuser_gap"])

    add_aeg_unit("Washer", Z, is_dryer=False)
    add_box("AEG_StackingKit", ax0 + 0.012, ax1 - 0.012, ay0 + 0.02, ay1 - 0.012, Z + 0.850, Z + 0.880, col, mats["white_frame"])
    add_aeg_unit("Dryer", Z + 0.880, is_dryer=True)


# =============================================================================
# 2. INTERIOR WARM-WOOD DOORS (EXACT USER SWING DIRECTIONS!) & L3 WINDOW HANDLES
# =============================================================================
def add_hinged_door_leaf(
    name, hinge_xy, leaf_w, leaf_h, z0, closed_angle_deg, swing_deg,
    col, door_mat, metal_mat, apply_uv_fn
):
    """
    Create an architectural solid warm-wood door leaf pivoted cleanly around `hinge_xy`
    with vertical wood grain, cylindrical hinges, and minimalist brushed-steel lever handles.
      - closed_angle_deg: direction from hinge toward latch when closed (0=+X, 90=+Y, 180=-X, 270=-Y)
      - swing_deg: signed rotation from closed (+CCW, -CW)
    """
    leaf_t = 0.042
    ang = math.radians(closed_angle_deg + swing_deg)
    hx, hy = hinge_xy

    # Build door leaf in local coords: X = [0 .. leaf_w], Y = [-leaf_t/2 .. leaf_t/2], Z = [0.006 .. leaf_h]
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    for v in bm.verts:
        v.co.x = (v.co.x + 0.5) * leaf_w
        v.co.y = v.co.y * leaf_t
        v.co.z = (v.co.z + 0.5) * (leaf_h - 0.008) + 0.008
    mesh = bpy.data.meshes.new(name + "_Leaf")
    bm.to_mesh(mesh)
    bm.free()

    leaf = bpy.data.objects.new(name + "_Leaf", mesh)
    leaf.location = (hx, hy, z0)
    leaf.rotation_euler = (0.0, 0.0, ang)
    col.objects.link(leaf)
    leaf.data.materials.append(door_mat)
    # Apply local UV before transforming so vertical wood grain runs cleanly along door height Z!
    bm2 = bmesh.new()
    bm2.from_mesh(mesh)
    uv_layer = bm2.loops.layers.uv.verify()
    for f in bm2.faces:
        n = f.normal
        for lp in f.loops:
            p = lp.vert.co
            if abs(n.y) >= abs(n.x) and abs(n.y) >= abs(n.z):
                lp[uv_layer].uv = (p.x / 0.90, p.z / 2.12)
            elif abs(n.x) >= abs(n.z):
                lp[uv_layer].uv = (p.y / 0.90, p.z / 2.12)
            else:
                lp[uv_layer].uv = (p.x / 0.90, p.y / 0.90)
    bm2.to_mesh(mesh)
    bm2.free()
    mod = leaf.modifiers.new("Bevel", "BEVEL")
    mod.width = 0.0025
    mod.segments = 2
    mod.limit_method = "ANGLE"

    # Helper to transform local door coords -> world coords
    rot_m = Matrix.Rotation(ang, 3, "Z")
    def to_w(lx, ly, lz):
        v = rot_m @ Vector((lx, ly, lz))
        return (hx + v.x, hy + v.y, z0 + v.z)

    # 3 subtle cylindrical brushed-steel barrel hinges along hinge edge
    for hz in (0.24, leaf_h * 0.50, leaf_h - 0.24):
        add_cylinder_segment(f"{name}_Hinge_{hz:.2f}", to_w(0.0, 0.0, hz - 0.04), to_w(0.0, 0.0, hz + 0.04), 0.0085, col, metal_mat, segments=14)

    # Brushed-steel architectural lever handles + round escutcheons on BOTH sides of door
    lx_h = leaf_w - 0.068
    lz_h = 1.030
    for side in (-1.0, 1.0):
        tag = "A" if side > 0 else "B"
        y_face = side * (leaf_t * 0.5)
        add_cylinder_segment(f"{name}_Rosette_{tag}", to_w(lx_h, y_face, lz_h), to_w(lx_h, y_face + side * 0.009, lz_h), 0.025, col, metal_mat, segments=20)
        add_cylinder_segment(f"{name}_Stem_{tag}", to_w(lx_h, y_face + side * 0.008, lz_h), to_w(lx_h, y_face + side * 0.056, lz_h), 0.0085, col, metal_mat, segments=14)
        add_cylinder_segment(f"{name}_Lever_{tag}", to_w(lx_h + 0.006, y_face + side * 0.054, lz_h), to_w(lx_h - 0.112, y_face + side * 0.054, lz_h), 0.009, col, metal_mat, segments=16)


def build_interior_doors_and_hardware(mats, cols, geom, add_box):
    """
    Build all 4 interior warm-wood doors opening in the EXACT directions specified by the user:
      - Level 3 (3A): ALL open INWARD into the room/bathroom toward the adjacent wall!
      - Level 1 (1A WC): Opens OUTWARD into hallway toward the adjacent spine wall!
    Opened at ~78 deg so every doorway stays 100% walkable in the 3D browser walkthrough
    while clearly showcasing both the warm-wood door color and exact swing geometry.
    """
    col_l3 = cols["level3"]
    col_l1 = cols["level1"]
    Z3 = geom["Z_L3"]
    frame_ft = 0.032

    # 1) L3 Bathroom Door (W10: X = 1.18..1.28, opening Y = 1.42..2.22, H = 2.12)
    #    Opens INWARD (+X) into bathroom toward W2 stairwell wall (Y = 1.32) -> hinge at (1.28, 1.42+ft), closed=+Y (90°), swings CW (-78°) -> +X!
    add_hinged_door_leaf(
        "L3_Door_Bathroom",
        hinge_xy=(geom["L3_STAIR_X0"] + geom["PART_T"] + 0.005, 1.420 + frame_ft),
        leaf_w=0.800 - 2 * frame_ft, leaf_h=2.120 - frame_ft, z0=Z3,
        closed_angle_deg=90.0, swing_deg=-82.0,
        col=col_l3, door_mat=mats["door_wood"], metal_mat=mats["brushed_steel"], apply_uv_fn=None
    )

    # 2) L3 Office / Room 1 Door (W13: Y = 4.396..4.496, opening X = 1.85..2.65, H = 2.12)
    #    Opens INWARD (+Y) into Office toward center split wall W8 (X = 2.786) -> hinge at (2.65-ft, 4.496), closed=-X (180°), swings CW (-78°) -> +Y!
    add_hinged_door_leaf(
        "L3_Door_Office",
        hinge_xy=(2.650 - frame_ft, geom["L3_OFFICE_Y0"] + geom["PART_T"] + 0.005),
        leaf_w=0.800 - 2 * frame_ft, leaf_h=2.120 - frame_ft, z0=Z3,
        closed_angle_deg=180.0, swing_deg=-82.0,
        col=col_l3, door_mat=mats["door_wood"], metal_mat=mats["brushed_steel"], apply_uv_fn=None
    )

    # 3) L3 Bedroom / Room 2 Door (W18: X = 2.786..2.886, opening Y = 3.45..4.25, H = 2.12)
    #    Opens INWARD (+X) into Bedroom toward bathroom north wall W1/W14 (Y = 3.294) -> hinge at (2.886, 3.45+ft), closed=+Y (90°), swings CW (-78°) -> +X!
    add_hinged_door_leaf(
        "L3_Door_Bedroom",
        hinge_xy=(geom["L3_SPLIT_X0"] + geom["PART_T"] + 0.005, 3.450 + frame_ft),
        leaf_w=0.800 - 2 * frame_ft, leaf_h=2.120 - frame_ft, z0=Z3,
        closed_angle_deg=90.0, swing_deg=-82.0,
        col=col_l3, door_mat=mats["door_wood"], metal_mat=mats["brushed_steel"], apply_uv_fn=None
    )

    # 4) L1 WC Door (L1_Wall_WC: X = 4.00..4.10, opening Y = 0.92..1.62, H = 2.00)
    #    Opens OUTWARD (-X) into entry hallway toward spine wall (Y = 1.90) -> hinge at (4.00, 1.62-ft), closed=-Y (270°), swings CW (-78°) -> -X!
    add_hinged_door_leaf(
        "L1_Door_WC",
        hinge_xy=(geom["L1_WC_X"] - geom["PART_T"] * 0.5 - 0.005, 1.620 - frame_ft),
        leaf_w=0.700 - 2 * frame_ft, leaf_h=2.000 - frame_ft, z0=geom["Z_L1"],
        closed_angle_deg=270.0, swing_deg=-82.0,
        col=col_l1, door_mat=mats["door_wood"], metal_mat=mats["brushed_steel"], apply_uv_fn=None
    )

    # Subtle crisp white PVC tilt-turn window handles on L3 Office & Bedroom right casements (Photos 2, 3, 4!)
    col_win = cols["windows"]
    y_frame_in = geom["Y_WIN"] + 0.02 - 0.0425
    off_mid_x = 0.5 * (geom["WIN_X0"] + geom["L3_SPLIT_X0"])
    bed_mid_x = 0.5 * (geom["L3_SPLIT_X0"] + geom["PART_T"] + geom["WIN_X1"])
    for tag, hx in (("Office", off_mid_x + 0.048), ("Bedroom", bed_mid_x + 0.048)):
        hz = 5.740
        add_box(f"WinHandle_{tag}_Base", hx - 0.014, hx + 0.014, y_frame_in - 0.015, y_frame_in + 0.002, hz - 0.032, hz + 0.032, col_win, mats["white_frame"], bevel=0.003)
        add_box(f"WinHandle_{tag}_Neck", hx - 0.008, hx + 0.008, y_frame_in - 0.056, y_frame_in - 0.014, hz - 0.008, hz + 0.008, col_win, mats["white_frame"], bevel=0.002)
        add_box(f"WinHandle_{tag}_Grip", hx - 0.009, hx + 0.009, y_frame_in - 0.064, y_frame_in - 0.046, hz - 0.125, hz + 0.008, col_win, mats["white_frame"], bevel=0.003)
