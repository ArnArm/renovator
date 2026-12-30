"""
Quantitative LiDAR Verification & Dimensioned 2D Architectural Plans
================================================================================
- Compares every reconstructed wall/floor/stair plane against aligned RoomPlan LiDAR
- Computes net floor areas (m^2) per room vs. cadastral 108.46 m^2
- Generates:
    1. renders/plan_architectural_3levels.png  (Dimensioned L1, L2, L3 plans + Y-Z vertical section)
    2. renders/verify_lidar_overlay.png        (1:1 Blender model vs. raw full_loft_lidar.glb LiDAR overlay)
"""

import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ANALYSIS_DIR = os.path.join(BASE_DIR, "analysis")
RENDERS_DIR = os.path.join(BASE_DIR, "renders")
os.makedirs(RENDERS_DIR, exist_ok=True)

# Exact constants matching build_loft_shell.py
X_MIN, X_MAX = 0.000, 5.538
PART_T = 0.100
Y_BACK, Y_PIER, Y_PARAPET, Y_WIN = 0.100, 8.637, 8.685, 9.052
SILL_OVERHANG = 0.030
WIN_X0, WIN_X1 = 0.662, 5.053

HVAC_X1, HVAC_Y0, HVAC_Y1, HVAC_Z0 = 0.555, 1.137, Y_PIER, 3.340
ENTRY_DOOR_X0, ENTRY_DOOR_X1 = 0.460, 1.260
DIFF_BOX_X0 = 1.320
ENTRY_CLOSET_X0, ENTRY_CLOSET_X1 = 1.560, 1.680
DIFF_BOX_Z0, DIFF_BOX_Y1 = 1.560, 0.718

Z_L1, Z_L1_LOW_CEIL = 0.000, 2.140
Z_L2, Z_L2_CEIL = 2.300, 4.220
Z_L3, Z_L3_SOFFIT_BACK, Z_L3_SOFFIT_WIN, Z_L3_CEIL_TOP = 4.440, 6.703, 6.240, 7.066

L1_HALL_X = 1.344
L1_CLOSET_Y = 0.718
L1_SPINE_Y = 1.949
L1_NIB_Y1 = 2.746
L1_WC_X = 4.050

L2_DEPTH_Y = 3.350
L2_STAIR_OPEN_X = 4.440

L3_STAIR_X0 = 1.180
L3_STAIR_X1 = 4.269
L3_STAIR_Y1 = 1.220
L3_BATH_Y1 = 3.194
L3_SPLIT_X0 = 2.786
L3_OFFICE_Y0 = 4.396
L3_WIN_SOFFIT_Y = 8.088
L3_WIN_BEAM_Y1 = 8.560


def rect(ax, x0, x1, y0, y1, **kw):
    r = patches.Rectangle((x0, y0), x1 - x0, y1 - y0, **kw)
    ax.add_patch(r)
    return r


def draw_perimeter_shell(ax, lw_col="#232528", show_sill=True):
    # Outer walls
    t = 0.16
    rect(ax, X_MIN - t, X_MIN, 0.0, Y_WIN + t, facecolor=lw_col, edgecolor="none", zorder=4)
    rect(ax, X_MAX, X_MAX + t, 0.0, Y_WIN + t, facecolor=lw_col, edgecolor="none", zorder=4)
    rect(ax, X_MIN - t, X_MAX + t, -0.08, Y_BACK, facecolor=lw_col, edgecolor="none", zorder=4)
    # Front piers
    rect(ax, X_MIN, WIN_X0, Y_PIER, Y_WIN + t, facecolor=lw_col, edgecolor="none", zorder=4)
    rect(ax, WIN_X1, X_MAX, Y_PIER, Y_WIN + t, facecolor=lw_col, edgecolor="none", zorder=4)
    if show_sill:
        # Solid plastered parapet wall behind 3 cm cognac windowsill overhang
        rect(ax, WIN_X0, WIN_X1, Y_PARAPET, Y_WIN, facecolor="#DCD8CF", edgecolor="#6E6A63", lw=0.7, zorder=4)
        rect(ax, WIN_X0, WIN_X1, Y_PARAPET - SILL_OVERHANG, Y_WIN - 0.01,
             facecolor="#A65E32", edgecolor="#6B3718", alpha=0.65, lw=0.8, zorder=5)
    # Window glazing bar
    rect(ax, WIN_X0, WIN_X1, Y_WIN - 0.02, Y_WIN + 0.10, facecolor="#4B9CD3", edgecolor="#1E4D7B", lw=1.0, zorder=6)


def draw_door_symbol(ax, axis, fixed, s0, s1, swing_dir=1, hinge="s0", col="#9A5328"):
    """Draw a clean architectural door swing arc + leaf with explicit hinge end ('s0' or 's1')."""
    w = s1 - s0
    if axis == "X":
        rect(ax, s0, s1, fixed - 0.06, fixed + 0.06, facecolor="#FAF8F3", edgecolor="none", zorder=6)
        hx = s0 if hinge == "s0" else s1
        ax.plot([hx, hx], [fixed, fixed + swing_dir * w], color=col, lw=1.5, zorder=7)
        if hinge == "s0":
            t1, t2 = (0, 90) if swing_dir > 0 else (270, 360)
        else:
            t1, t2 = (90, 180) if swing_dir > 0 else (180, 270)
        arc = patches.Arc((hx, fixed), 2 * w, 2 * w, angle=0, theta1=t1, theta2=t2,
                          color=col, lw=0.9, ls="--", zorder=7)
        ax.add_patch(arc)
    else:
        rect(ax, fixed - 0.06, fixed + 0.06, s0, s1, facecolor="#FAF8F3", edgecolor="none", zorder=6)
        hy = s0 if hinge == "s0" else s1
        ax.plot([fixed, fixed + swing_dir * w], [hy, hy], color=col, lw=1.5, zorder=7)
        if hinge == "s0":
            t1, t2 = (0, 90) if swing_dir > 0 else (90, 180)
        else:
            t1, t2 = (270, 360) if swing_dir > 0 else (180, 270)
        arc = patches.Arc((fixed, hy), 2 * w, 2 * w, angle=0, theta1=t1, theta2=t2,
                          color=col, lw=0.9, ls="--", zorder=7)
        ax.add_patch(arc)


def setup_plan_axes(ax, title):
    ax.set_aspect("equal")
    ax.set_xlim(-0.55, X_MAX + 0.55)
    ax.set_ylim(-0.45, Y_WIN + 0.65)
    ax.set_title(title, fontsize=10.2, fontweight="bold", pad=10, color="#1D1F22")
    ax.set_xlabel("X plotis (m)", fontsize=9, color="#444")
    ax.set_ylabel("Y gylis (m)", fontsize=9, color="#444")
    ax.grid(True, linestyle=":", linewidth=0.5, color="#CCCCCC", zorder=0)
    ax.set_facecolor("#FFFFFF")


def draw_dim(ax, p0, p1, label, offset=(0, 0), fontsize=8, color="#333333"):
    x0, y0 = p0[0] + offset[0], p0[1] + offset[1]
    x1, y1 = p1[0] + offset[0], p1[1] + offset[1]
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="<->", color=color, lw=0.9), zorder=9)
    mx, my = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    rot = 90 if abs(x1 - x0) < 0.05 else 0
    ax.text(mx, my, label, fontsize=fontsize, fontweight="bold", color=color,
            ha="center", va="center", rotation=rot,
            bbox=dict(boxstyle="round,pad=0.14", fc="#FFFFFF", ec="none", alpha=0.88), zorder=10)


def compute_areas():
    # Exact net clear floor areas (m^2) — solid parapets sit at Y_PARAPET = 8.685
    l1_wc = (X_MAX - (L1_WC_X + PART_T * 0.5)) * ((L1_SPINE_Y - PART_T * 0.5) - Y_BACK)
    l1_living_gross = (X_MAX * (Y_PIER - Y_BACK)) + ((WIN_X1 - WIN_X0) * (Y_PARAPET - Y_PIER))
    l1_walls = (X_MAX - L1_HALL_X) * PART_T + (L1_NIB_Y1 - L1_SPINE_Y) * PART_T + (L1_SPINE_Y - Y_BACK) * PART_T + (L1_CLOSET_Y - Y_BACK) * PART_T
    l1_main = l1_living_gross - (1.538 * 1.85) - l1_walls

    l2_gross = X_MAX * (L2_DEPTH_Y - Y_BACK)
    l2_stair_foot = (4.12 - 1.18) * 1.06 * 0.60  # usable area minus lower stair footprint
    l2_net = l2_gross - l2_stair_foot

    l3_office = (L3_SPLIT_X0 * (Y_PIER - (L3_OFFICE_Y0 + PART_T))) + ((L3_SPLIT_X0 - WIN_X0) * (Y_PARAPET - Y_PIER))
    l3_bedroom = ((X_MAX - (L3_SPLIT_X0 + PART_T)) * (Y_PIER - (L3_BATH_Y1 + PART_T))) + ((WIN_X1 - (L3_SPLIT_X0 + PART_T)) * (Y_PARAPET - Y_PIER))
    l3_bath = ((X_MAX - 0.24) - (L3_STAIR_X0 + PART_T)) * (L3_BATH_Y1 - (L3_STAIR_Y1 + PART_T))
    l3_laundry = (X_MAX - (L3_STAIR_X1 + PART_T)) * (L3_STAIR_Y1 - Y_BACK)
    l3_hall = (L3_STAIR_X0 * (L3_BATH_Y1 + PART_T - Y_BACK)) + (L3_SPLIT_X0 * (L3_OFFICE_Y0 - (L3_BATH_Y1 + PART_T)))

    return {
        "L1_Main": l1_main,
        "L1_WC": l1_wc,
        "L1_Total": l1_main + l1_wc,
        "L2_Mezzanine": l2_net,
        "L2_GrossSlab": l2_gross,
        "L3_Office": l3_office,
        "L3_Bedroom": l3_bedroom,
        "L3_Bathroom": l3_bath,
        "L3_Laundry": l3_laundry,
        "L3_Hallway": l3_hall,
        "L3_Total": l3_office + l3_bedroom + l3_bath + l3_laundry + l3_hall,
        "Grand_Total": (l1_main + l1_wc) + l2_net + (l3_office + l3_bedroom + l3_bath + l3_laundry + l3_hall),
    }


def verify_against_lidar():
    with open(os.path.join(ANALYSIS_DIR, "roomplan_objects.json")) as f:
        objs = {o["name"]: o for o in json.load(f)}

    checks = [
        ("X_MIN (Left party wall inner)", objs["Wall_F3_11"]["x1"], X_MIN),
        ("X_MAX (Right party wall inner)", objs["Wall_F3_5"]["x0"], X_MAX),
        ("Y_BACK (Back corridor wall inner)", objs["Wall_F3_16"]["y1"], Y_BACK),
        ("Y_PIER (Window pier inner face)", objs["Wall_F1_1"]["y0"], Y_PIER),
        ("Y_PARAPET (Solid parapet under sill)", 0.5 * (objs["Wall_F1_4"]["y0"] + objs["Wall_F1_4"]["y1"]), Y_PARAPET),
        ("Y_WIN (Window glazing plane)", objs["Wall_F3_12"]["y0"], Y_WIN),
        ("WIN_X0 (Left window reveal)", 0.5 * (objs["Wall_F3_0"]["x0"] + objs["Wall_F3_0"]["x1"]), WIN_X0),
        ("WIN_X1 (Right window reveal)", objs["Wall_F3_6"]["x0"], WIN_X1),
        ("HVAC_Y0 (Bulkhead stop at L2 stairs)", objs["Wall_F2_1"]["y0"], HVAC_Y0),
        ("L1 Entry door X0 (Door_F1_1)", objs["Door_F1_1"]["x0"], ENTRY_DOOR_X0),
        ("L1 Entry door X1 (Door_F1_1)", objs["Door_F1_1"]["x1"], ENTRY_DOOR_X1),
        ("L1 Closet doors start (Door_F1_0)", objs["Door_F1_0"]["x0"], ENTRY_CLOSET_X1),
        ("L1 Spine Wall Y center", 0.5 * (objs["Wall_F1_14"]["y0"] + objs["Wall_F1_14"]["y1"]), L1_SPINE_Y),
        ("L1 WC Wall X center", 0.5 * (objs["Wall_F1_16"]["x0"] + objs["Wall_F1_16"]["x1"]), L1_WC_X),
        ("L1 Return Nib end Y", objs["Wall_F1_17"]["y1"], L1_NIB_Y1),
        ("L2 Stair base Z vs L2 floor", objs["stairs13_F2_0"]["z0"], Z_L2),
        ("L3 Floor Z (Hall/Bath)", objs["Floor_F3_Bathroom"]["z1"], Z_L3),
        ("L3 Floor Z (Bedroom/Office)", objs["Floor_F3_Bedroom"]["z1"], Z_L3),
        ("L3 Ceiling top Z (Coffers)", objs["Ceiling_F3_Bedroom_2"]["z1"], Z_L3_CEIL_TOP),
        ("L3 Back soffit Z", objs["Ceiling_F3_Laundry"]["z1"], Z_L3_SOFFIT_BACK),
        ("L3 Window girder soffit Z", objs["Ceiling_F3_Bedroom_0"]["z1"], Z_L3_SOFFIT_WIN),
        ("L3 Center split wall W8 X0", objs["Wall_F3_8"]["x0"], L3_SPLIT_X0),
        ("L3 Office wall W13 Y0", objs["Wall_F3_13"]["y0"], L3_OFFICE_Y0),
        ("L3 Expanded bath wall W1/W14 Y0", objs["Wall_F3_14"]["y0"], L3_BATH_Y1),
        ("L3 Bath west wall W10 X0", objs["Wall_F3_10"]["x0"], L3_STAIR_X0),
        ("L3 Stair shaft wall W2 Y0", objs["Wall_F3_2"]["y0"], L3_STAIR_Y1),
        ("L3 Laundry wall W4 X0", objs["Wall_F3_4"]["x0"], L3_STAIR_X1),
    ]
    print("=" * 78)
    print("QUANTITATIVE ALIGNMENT CHECK: BLENDER MODEL vs. ALIGNED LIDAR (full_loft_lidar.glb)")
    print("=" * 78)
    errs = []
    for label, lidar_v, model_v in checks:
        err_cm = (model_v - lidar_v) * 100.0
        errs.append(abs(err_cm))
        print(f"  {label:38s}  LiDAR={lidar_v:6.3f}m  Model={model_v:6.3f}m  Diff={err_cm:+5.2f} cm")
    print("-" * 78)
    print(f"  Mean absolute alignment error: {sum(errs)/len(errs):.2f} cm | Max error: {max(errs):.2f} cm")
    print("=" * 78)
    return objs


def plot_architectural_sheets(areas):
    fig = plt.figure(figsize=(22, 11.2), dpi=180, facecolor="#FFFFFF")
    gs = fig.add_gridspec(1, 4, width_ratios=[1.0, 1.0, 1.0, 1.05], wspace=0.28)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[0, 2])
    ax4 = fig.add_subplot(gs[0, 3])

    # ---------- LEVEL 1 ----------
    setup_plan_axes(ax1, f"LEVEL 1 — GROUND FLOOR (Z = 0.00 m)\nNet area: ~{areas['L1_Total']:.1f} m² (blueprint: 46.66 m²)")
    rect(ax1, X_MIN, X_MAX, Y_BACK, Y_PIER, facecolor="#F5EFE0", edgecolor="none", zorder=1)
    rect(ax1, WIN_X0, WIN_X1, Y_PIER, Y_PARAPET, facecolor="#F5EFE0", edgecolor="none", zorder=1)
    rect(ax1, L1_WC_X, X_MAX, Y_BACK, L1_SPINE_Y, facecolor="#D9D7D2", edgecolor="none", zorder=2)
    # Overhead left-wall HVAC ceiling bulkhead (dashed projection)
    rect(ax1, X_MIN, HVAC_X1, HVAC_Y0, HVAC_Y1, facecolor="#DCE9F5", edgecolor="#2E6B9E",
         alpha=0.55, ls="--", lw=1.1, zorder=3)
    ax1.text(0.28, 5.40, "HVAC bulkhead (55.5×88 cm, h=3.34–4.22)", fontsize=6.5, fontweight="bold",
             color="#1E527D", rotation=90, ha="center", va="center", zorder=7)
    # Mezzanine overhang dashed line
    ax1.plot([X_MIN, X_MAX], [L2_DEPTH_Y, L2_DEPTH_Y], color="#8A7E66", ls="--", lw=1.2, zorder=3)
    ax1.text(2.25, L2_DEPTH_Y + 0.12, "Mezzanine edge (h = 2.14 m below)", fontsize=7.2, color="#7A6E56", ha="center")
    # Partition walls
    wcol = "#2E3136"
    rect(ax1, L1_HALL_X, X_MAX, L1_SPINE_Y - 0.05, L1_SPINE_Y + 0.05, facecolor=wcol, zorder=5)
    rect(ax1, L1_HALL_X, L1_HALL_X + PART_T, L1_SPINE_Y + 0.05, L1_NIB_Y1, facecolor=wcol, zorder=5)
    rect(ax1, L1_WC_X - 0.05, L1_WC_X + 0.05, Y_BACK, L1_SPINE_Y - 0.05, facecolor=wcol, zorder=5)
    # Shifted closet cheek wall + seamless inverted-L diffuser bulkhead above light-switch alcove
    rect(ax1, ENTRY_CLOSET_X0, ENTRY_CLOSET_X1, Y_BACK, L1_CLOSET_Y + 0.04, facecolor=wcol, zorder=5)
    rect(ax1, DIFF_BOX_X0, ENTRY_CLOSET_X0, Y_BACK, DIFF_BOX_Y1 + 0.04,
         facecolor="#DCE9F5", edgecolor="#2E6B9E", alpha=0.78, ls="--", lw=1.0, zorder=4)
    ax1.text(1.44, 1.05, "Diffuser\nbox", fontsize=6.4, fontweight="bold", color="#1E527D", ha="center", va="center",
             bbox=dict(fc="#F5EFE0", ec="none", alpha=0.85, pad=0.4), zorder=7)
    # 4-door built-in coat closet (X = 1.68..4.00)
    rect(ax1, ENTRY_CLOSET_X1, L1_WC_X - 0.05, Y_BACK, L1_CLOSET_Y, facecolor="#E8E4D9", edgecolor="#666", lw=0.8, hatch="///", zorder=3)
    ax1.text(2.84, 0.40, "Coat Closet (4-door)", fontsize=7.3, ha="center", va="center", color="#333",
             bbox=dict(fc="#FFFFFF", ec="none", alpha=0.85, pad=0.8), zorder=6)
    # Stairs L1 -> L2
    rect(ax1, 4.44, 5.52, L2_DEPTH_Y, 6.35, facecolor="#EAECEF", edgecolor="#1E1E1E", lw=1.3, zorder=4)
    for k in range(1, 12):
        yk = 6.35 - k * (3.00 / 11.0)
        ax1.plot([4.44, 5.52], [yk, yk], color="#333", lw=0.7, zorder=5)
    ax1.annotate("", xy=(4.98, 3.55), xytext=(4.98, 6.15), arrowprops=dict(arrowstyle="->", color="#B02A1E", lw=1.6), zorder=6)
    ax1.text(4.98, 4.85, "To L2\n(12 risers)", fontsize=7.5, fontweight="bold", ha="center", va="center",
             color="#B02A1E", bbox=dict(fc="#FFF", ec="none", alpha=0.85, pad=0.8), zorder=7)
    # Doors
    draw_perimeter_shell(ax1, show_sill=True)
    draw_door_symbol(ax1, "X", 0.05, ENTRY_DOOR_X0, ENTRY_DOOR_X1, swing_dir=1, hinge="s0")
    draw_door_symbol(ax1, "Y", L1_WC_X, 0.92, 1.62, swing_dir=-1, hinge="s1")
    # Labels & Dims
    ax1.text(2.60, 5.85, f"Living + Kitchen\n+ Entry Hall\n~{areas['L1_Main']:.1f} m²\n(h = 4.22 m / 2.14 m)",
             fontsize=8.8, fontweight="bold", ha="center", va="center", color="#222")
    ax1.text(4.82, 1.00, f"WC\n{areas['L1_WC']:.2f} m²\n1.44×1.80", fontsize=7.8, fontweight="bold", ha="center", va="center", color="#222")
    ax1.text(3.25, 2.35, "Kitchen bay (under mezzanine)", fontsize=7.5, style="italic", ha="center", color="#555")
    ax1.text(2.86, 8.86, "3×3 Window + parapet + 3 cm wood sill", fontsize=7.0, ha="center", color="#18426B",
             bbox=dict(fc="#FFF", ec="none", alpha=0.88, pad=0.6), zorder=8)
    draw_dim(ax1, (0, 0), (X_MAX, 0), f"{X_MAX:.2f} m", offset=(0, -0.32))
    draw_dim(ax1, (0, Y_BACK), (0, Y_WIN), f"{Y_WIN-Y_BACK:.2f} m", offset=(-0.38, 0))

    # ---------- LEVEL 2 ----------
    setup_plan_axes(ax2, f"LEVEL 2 — MEZZANINE (Z = 2.30 m)\nNet area: ~{areas['L2_Mezzanine']:.1f} m² (blueprint: 16.12 m²)")
    # Double-height void
    rect(ax2, X_MIN, X_MAX, L2_DEPTH_Y, Y_PIER, facecolor="#F7F8FA", edgecolor="#CBD2D9", hatch="...", zorder=1)
    rect(ax2, WIN_X0, WIN_X1, Y_PIER, Y_WIN, facecolor="#F7F8FA", edgecolor="none", zorder=1)
    ax2.text(2.85, 6.20, "OPEN DOUBLE-HEIGHT\nLIVING VOLUME\n(h = 4.22 m)", fontsize=9, fontweight="bold", ha="center", va="center", color="#6B7785")
    # Mezzanine slab
    rect(ax2, X_MIN, X_MAX, Y_BACK, L2_DEPTH_Y, facecolor="#F5EFE0", edgecolor="#222", lw=1.2, zorder=2)
    # Left-wall HVAC ceiling bulkhead terminating at L2->L3 stairs (Y=1.137)
    rect(ax2, X_MIN, HVAC_X1, HVAC_Y0, HVAC_Y1, facecolor="#DCE9F5", edgecolor="#2E6B9E",
         alpha=0.72, ls="--", lw=1.2, zorder=5)
    ax2.text(0.28, 4.95, "HVAC bulkhead (55.5×88 cm)", fontsize=6.7, fontweight="bold",
             color="#1E527D", rotation=90, ha="center", va="center", zorder=7)
    # Frosted glass balustrade
    rect(ax2, X_MIN, L2_STAIR_OPEN_X, L2_DEPTH_Y - 0.06, L2_DEPTH_Y, facecolor="#B8D4E3", edgecolor="#2A5470", lw=1.2, zorder=6)
    ax2.text(2.65, L2_DEPTH_Y + 0.19, "Frosted glass balustrade (4.44 m)", fontsize=7.3, fontweight="bold", color="#2A5470", ha="center",
             bbox=dict(fc="#FFFFFF", ec="none", alpha=0.82, pad=0.5), zorder=7)
    # Arriving L1->L2 stairs (ghosted below)
    rect(ax2, 4.44, 5.52, L2_DEPTH_Y, 6.35, facecolor="#EFEFEF", edgecolor="#888", ls="--", lw=1.0, zorder=3)
    ax2.text(4.98, 4.85, "Stairs from L1\n(down)", fontsize=6.8, ha="center", va="center", color="#555",
             bbox=dict(fc="#EFEFEF", ec="none", alpha=0.88, pad=0.4), zorder=7)
    # Ascending L2->L3 stairs
    rect(ax2, L3_STAIR_X0, 4.12, 0.12, 1.18, facecolor="#EAECEF", edgecolor="#1E1E1E", lw=1.3, zorder=4)
    for k in range(1, 12):
        xk = 4.12 - k * ((4.12 - L3_STAIR_X0) / 11.0)
        ax2.plot([xk, xk], [0.12, 1.18], color="#333", lw=0.7, zorder=5)
    ax2.annotate("", xy=(1.35, 0.65), xytext=(3.95, 0.65), arrowprops=dict(arrowstyle="->", color="#B02A1E", lw=1.6), zorder=6)
    ax2.text(2.65, 0.65, "To L3 (12 risers)", fontsize=7.5, fontweight="bold", ha="center", va="center",
             color="#B02A1E", bbox=dict(fc="#FFF", ec="none", alpha=0.85, pad=0.8), zorder=7)
    draw_perimeter_shell(ax2, show_sill=False)
    ax2.text(2.90, 2.25, f"Mezzanine (h = 1.92 m)\n5.54 × 3.25 m\n~{areas['L2_Mezzanine']:.1f} m²", fontsize=9, fontweight="bold", ha="center", va="center", color="#222")
    draw_dim(ax2, (X_MAX, Y_BACK), (X_MAX, L2_DEPTH_Y), f"{L2_DEPTH_Y-Y_BACK:.2f} m", offset=(0.35, 0))
    draw_dim(ax2, (0, 0), (X_MAX, 0), f"{X_MAX:.2f} m", offset=(0, -0.32))

    # ---------- LEVEL 3 (POST-RENOVATION) ----------
    setup_plan_axes(ax3, f"LEVEL 3 — POST-RENOVATION (Z = 4.44 m)\nNet area: ~{areas['L3_Total']:.1f} m² (2 bedrooms + expanded bath)")
    # Floor fills (stopping cleanly at Y_PARAPET; L3 hallway shares same smoked oak parquet as bedrooms!)
    rect(ax3, X_MIN, L3_STAIR_X0, Y_BACK, L3_BATH_Y1 + PART_T, facecolor="#E7D3BC", edgecolor="none", zorder=1)
    rect(ax3, X_MIN, L3_SPLIT_X0, L3_BATH_Y1 + PART_T, L3_OFFICE_Y0, facecolor="#E7D3BC", edgecolor="none", zorder=1)
    rect(ax3, L3_STAIR_X0, X_MAX, L3_STAIR_Y1, L3_BATH_Y1 + PART_T, facecolor="#D2C7BE", edgecolor="none", zorder=1)
    rect(ax3, L3_STAIR_X1, X_MAX, Y_BACK, L3_STAIR_Y1, facecolor="#C8BDB4", edgecolor="none", zorder=1)
    rect(ax3, X_MIN, L3_SPLIT_X0, L3_OFFICE_Y0, Y_PIER, facecolor="#E7D3BC", edgecolor="none", zorder=1)
    rect(ax3, WIN_X0, L3_SPLIT_X0, Y_PIER, Y_PARAPET, facecolor="#E7D3BC", edgecolor="none", zorder=1)
    rect(ax3, L3_SPLIT_X0, X_MAX, L3_BATH_Y1 + PART_T, Y_PIER, facecolor="#E2C8AE", edgecolor="none", zorder=1)
    rect(ax3, L3_SPLIT_X0, WIN_X1, Y_PIER, Y_PARAPET, facecolor="#E2C8AE", edgecolor="none", zorder=1)
    # Stairwell void
    rect(ax3, L3_STAIR_X0, L3_STAIR_X1, Y_BACK, L3_STAIR_Y1, facecolor="#EAECEF", edgecolor="#444", lw=1.1, zorder=2)
    for k in range(1, 12):
        xk = 4.12 - k * ((4.12 - L3_STAIR_X0) / 11.0)
        ax3.plot([xk, xk], [0.12, 1.18], color="#666", lw=0.6, zorder=3)
    ax3.text(2.72, 0.65, "Stairwell down to L2", fontsize=7.5, ha="center", va="center", color="#444",
             bbox=dict(fc="#FFF", ec="none", alpha=0.85, pad=0.8), zorder=4)
    # Post-renovation partition walls (furred flat right wall X=5.30..5.54 in bath; frameless laundry portal X=4.58..5.30 per IMG_5501!)
    rect(ax3, L3_STAIR_X0, 4.58, L3_STAIR_Y1, L3_STAIR_Y1 + PART_T, facecolor=wcol, zorder=5)
    ax3.plot([4.58, X_MAX - 0.24], [L3_STAIR_Y1 + 0.05, L3_STAIR_Y1 + 0.05], color="#7A7D82", ls="--", lw=1.0, zorder=5)
    rect(ax3, X_MAX - 0.24, X_MAX, L3_STAIR_Y1, L3_BATH_Y1 + PART_T, facecolor="#9E2A2B", zorder=5)  # furred flat WC drywall wall
    rect(ax3, L3_STAIR_X1, L3_STAIR_X1 + PART_T, Y_BACK, L3_STAIR_Y1, facecolor=wcol, zorder=5)
    rect(ax3, L3_STAIR_X0, L3_STAIR_X0 + PART_T, L3_STAIR_Y1, L3_BATH_Y1 + PART_T, facecolor=wcol, zorder=5)
    rect(ax3, L3_STAIR_X0, X_MAX, L3_BATH_Y1, L3_BATH_Y1 + PART_T, facecolor="#9E2A2B", zorder=5)  # highlight moved bath wall
    rect(ax3, X_MIN, L3_SPLIT_X0 + PART_T, L3_OFFICE_Y0, L3_OFFICE_Y0 + PART_T, facecolor="#9E2A2B", zorder=5)  # new wall
    rect(ax3, L3_SPLIT_X0, L3_SPLIT_X0 + PART_T, L3_BATH_Y1 + PART_T, Y_WIN, facecolor="#9E2A2B", zorder=5)  # new wall
    # Door symbols (exact user swing directions: ALL L3 doors inward toward adjacent wall; NO door at laundry!)
    draw_perimeter_shell(ax3, show_sill=True)
    draw_door_symbol(ax3, "Y", L3_STAIR_X0 + 0.05, 1.42, 2.22, swing_dir=1, hinge="s0")
    draw_door_symbol(ax3, "X", L3_OFFICE_Y0 + 0.05, 1.85, 2.65, swing_dir=1, hinge="s1")
    draw_door_symbol(ax3, "Y", L3_SPLIT_X0 + 0.05, 3.45, 4.25, swing_dir=1, hinge="s0")
    # Free-standing concrete window girder overhead projection
    rect(ax3, X_MIN, X_MAX, L3_WIN_SOFFIT_Y, L3_WIN_BEAM_Y1, facecolor="#A8B0B8", edgecolor="#555E66",
         alpha=0.35, ls="--", lw=1.0, zorder=4)
    ax3.text(1.42, 8.35, "Concrete beam", fontsize=6.7, fontweight="bold", color="#3A424A", ha="center", va="center", zorder=7)
    ax3.text(4.15, 8.35, "Concrete beam + window pocket", fontsize=6.7, fontweight="bold", color="#3A424A", ha="center", va="center", zorder=7)
    # Room labels
    ax3.text(1.38, 6.35, f"Parents' Bedroom\n2.79 × 4.19 m\n{areas['L3_Office']:.1f} m²\n(oak parquet)", fontsize=8.4, fontweight="bold", ha="center", va="center", color="#2B1E14")
    ax3.text(4.21, 5.85, f"Kids' Bedroom\n2.65 × 5.39 m\n{areas['L3_Bedroom']:.1f} m²\n(oak parquet)", fontsize=8.4, fontweight="bold", ha="center", va="center", color="#2B1E14")
    ax3.text(3.25, 2.25, f"Expanded Bath (+40 cm)\n4.02 × 1.87 m | {areas['L3_Bathroom']:.1f} m²", fontsize=8.0, fontweight="bold", ha="center", va="center", color="#222")
    ax3.text(4.95, 0.65, f"Laundry\n{areas['L3_Laundry']:.1f} m²", fontsize=7.5, fontweight="bold", ha="center", va="center", color="#222")
    ax3.text(1.30, 3.85, f"Hall\n{areas['L3_Hallway']:.1f} m²", fontsize=7.8, fontweight="bold", ha="center", va="center", color="#333")
    ax3.text(2.77, -0.32, "Red walls = new / relocated post-renovation partitions", fontsize=7.2, color="#9E2A2B", ha="center", fontweight="bold")
    draw_dim(ax3, (X_MIN, 7.55), (L3_SPLIT_X0, 7.55), "2.79 m", fontsize=7.5)
    draw_dim(ax3, (L3_SPLIT_X0 + PART_T, 7.55), (X_MAX, 7.55), "2.65 m", fontsize=7.5)
    draw_dim(ax3, (X_MAX, L3_BATH_Y1 + PART_T), (X_MAX, Y_PARAPET), "5.39 m", offset=(0.35, 0), fontsize=7.5)
    draw_dim(ax3, (X_MIN, L3_OFFICE_Y0 + PART_T), (X_MIN, Y_PARAPET), "4.19 m", offset=(-0.36, 0), fontsize=7.5)

    # ---------- LONGITUDINAL SECTION (Y-Z) ----------
    ax4.set_aspect("equal")
    ax4.set_xlim(-0.5, 9.85)
    ax4.set_ylim(-0.6, 8.45)
    ax4.set_title("LONGITUDINAL SECTION (Y–Z)\nElevations, slabs & window girder", fontsize=10.2, fontweight="bold", pad=10, color="#1D1F22")
    ax4.set_xlabel("Y depth from entry wall to windows (m)", fontsize=9, color="#444")
    ax4.set_ylabel("Z elevation (m)", fontsize=9, color="#444")
    ax4.grid(True, linestyle=":", linewidth=0.5, color="#CCCCCC", zorder=0)

    # Concrete structure slabs
    scol = "#3A3D42"
    rect(ax4, -0.1, Y_WIN + 0.2, -0.18, Z_L1, facecolor=scol, zorder=4)  # L1 floor
    rect(ax4, Y_BACK, L2_DEPTH_Y, Z_L1_LOW_CEIL, Z_L2, facecolor=scol, zorder=4)  # L2 Mezzanine
    rect(ax4, Y_BACK, Y_WIN, Z_L2_CEIL, Z_L3, facecolor=scol, zorder=4)  # L2->L3 slab
    rect(ax4, -0.1, Y_WIN + 0.2, Z_L3_CEIL_TOP, 7.28, facecolor=scol, zorder=4)  # Roof slab
    rect(ax4, -0.1, Y_BACK, -0.18, 7.28, facecolor=scol, zorder=4)  # Back wall
    # Solid plastered parapets under L1 & L3 windows (NO deep hollow caves!) + 3 cm cognac sills
    rect(ax4, Y_PARAPET, Y_WIN + 0.2, -0.18, 0.635, facecolor=scol, zorder=4)
    rect(ax4, Y_PARAPET - SILL_OVERHANG, Y_WIN, 0.635, 0.680, facecolor="#A65E32", edgecolor="#6B3718", lw=0.7, zorder=6)
    rect(ax4, Y_WIN, Y_WIN + 0.2, 4.02, 5.055, facecolor=scol, zorder=4)
    rect(ax4, Y_PARAPET, Y_WIN + 0.2, Z_L3, 5.055, facecolor=scol, zorder=4)
    rect(ax4, Y_PARAPET - SILL_OVERHANG, Y_WIN, 5.055, 5.100, facecolor="#A65E32", edgecolor="#6B3718", lw=0.7, zorder=6)
    # Upper spandrel above tall L3 glazing (which rises to 6.98 behind concrete girder!)
    rect(ax4, Y_WIN, Y_WIN + 0.2, 6.98, 7.28, facecolor=scol, zorder=4)
    rect(ax4, Y_WIN + 0.02, Y_WIN + 0.14, 0.67, 4.02, facecolor="#4B9CD3", zorder=5)  # L1 double-height window
    rect(ax4, Y_WIN + 0.02, Y_WIN + 0.14, 5.09, 6.98, facecolor="#4B9CD3", zorder=5)  # L3 tall window behind beam!
    # Left-wall HVAC ceiling bulkhead projected in section
    rect(ax4, HVAC_Y0, HVAC_Y1, HVAC_Z0, Z_L2_CEIL, facecolor="#DCE9F5", edgecolor="#2E6B9E",
         alpha=0.65, ls="--", lw=1.1, zorder=3)
    ax4.text(5.75, 3.78, "HVAC bulkhead (h=3.34–4.22)", fontsize=6.7, fontweight="bold",
             color="#1E527D", ha="center", va="center",
             bbox=dict(fc="#DCE9F5", ec="none", alpha=0.88, pad=0.3), zorder=6)
    # L3 Back soffit, free-standing concrete window girder + sunlit ceiling pocket behind it!
    rect(ax4, Y_BACK, 1.27, Z_L3_SOFFIT_BACK, Z_L3_CEIL_TOP, facecolor="#9AA0A6", zorder=3)
    beam_poly = patches.Polygon([
        (L3_WIN_SOFFIT_Y, Z_L3_CEIL_TOP),
        (L3_WIN_SOFFIT_Y, Z_L3_SOFFIT_WIN + 0.085),
        (8.16, Z_L3_SOFFIT_WIN),
        (8.51, Z_L3_SOFFIT_WIN),
        (L3_WIN_BEAM_Y1, Z_L3_CEIL_TOP),
    ], closed=True, facecolor="#8C939A", edgecolor="#40454A", lw=0.9, zorder=4)
    ax4.add_patch(beam_poly)
    ax4.annotate("Pocket + glazing\nbehind beam", xy=(8.80, 6.84), xytext=(6.65, 7.72),
                 fontsize=6.8, fontweight="bold", color="#18426B", ha="center",
                 arrowprops=dict(arrowstyle="->", color="#18426B", lw=1.0), zorder=8)
    for by in [2.22, 3.72, 5.22, 6.72]:
        rect(ax4, by - 0.07, by + 0.07, 6.745, Z_L3_CEIL_TOP, facecolor="#767C82", zorder=3)
    # Key interior walls & balustrade in section
    rect(ax4, L1_SPINE_Y - 0.05, L1_SPINE_Y + 0.05, Z_L1, Z_L1_LOW_CEIL, facecolor="#7A7D82", zorder=3)
    rect(ax4, L2_DEPTH_Y - 0.05, L2_DEPTH_Y, Z_L2, Z_L2 + 1.0, facecolor="#9EC5DB", edgecolor="#2A5470", lw=1.0, zorder=5)
    rect(ax4, L3_STAIR_Y1, L3_STAIR_Y1 + PART_T, Z_L3, Z_L3_CEIL_TOP, facecolor="#7A7D82", zorder=3)
    rect(ax4, L3_BATH_Y1, L3_BATH_Y1 + PART_T, Z_L3, Z_L3_CEIL_TOP, facecolor="#9E2A2B", zorder=3)
    rect(ax4, L3_OFFICE_Y0, L3_OFFICE_Y0 + PART_T, Z_L3, Z_L3_CEIL_TOP, facecolor="#9E2A2B", ls="--", alpha=0.55, zorder=2)
    # Stair 1 silhouette
    ax4.plot([6.35, L2_DEPTH_Y], [Z_L1, Z_L2], color="#111", lw=3.0, zorder=6)
    ax4.plot([6.35, L2_DEPTH_Y], [Z_L1 + 0.90, Z_L2 + 0.90], color="#111", lw=1.8, zorder=6)
    # Height callouts
    draw_dim(ax4, (2.65, Z_L1), (2.65, Z_L1_LOW_CEIL), "2.14 m", fontsize=7.4)
    draw_dim(ax4, (2.25, Z_L2), (2.25, Z_L2_CEIL), "1.92 m", fontsize=7.4)
    draw_dim(ax4, (7.75, Z_L1), (7.75, Z_L2_CEIL), "4.22 m", fontsize=7.6)
    draw_dim(ax4, (5.05, Z_L3), (5.05, Z_L3_CEIL_TOP), "2.63 m", fontsize=7.6)
    draw_dim(ax4, (8.34, Z_L3), (8.34, Z_L3_SOFFIT_WIN), "1.80 m", fontsize=7.0)
    for zval, zlbl in [(0.0, "+0.00"), (2.30, "+2.30"), (4.44, "+4.44"), (7.07, "+7.07")]:
        ax4.text(9.35, zval, zlbl, fontsize=7.5, fontweight="bold", va="center", color="#1A4E80")
    ax4.text(5.45, 0.65, "L1 Living", fontsize=7.8, fontweight="bold", color="#333", ha="center")
    ax4.text(1.05, 3.00, "L2\nMezzanine", fontsize=7.4, fontweight="bold", color="#333", ha="center")
    ax4.text(2.15, 5.55, "L3 Bath", fontsize=7.6, fontweight="bold", color="#333", ha="center")
    ax4.text(6.85, 5.55, "L3 Bedrooms\n(coffered ceiling)", fontsize=7.6, fontweight="bold", color="#333", ha="center")

    fig.suptitle(
        f"3-LEVEL INDUSTRIAL LOFT — POST-RENOVATION ARCHITECTURAL PLANS  |  NET AREA: ~{areas['Grand_Total']:.1f} m² (blueprint: 108.46 m²)",
        fontsize=14, fontweight="bold", y=0.98, color="#15171A"
    )
    out_path = os.path.join(RENDERS_DIR, "plan_architectural_3levels.png")
    fig.savefig(out_path, bbox_inches="tight", dpi=180)
    plt.close(fig)
    print(f"[SAVED] {out_path}")


def plot_lidar_overlay(objs):
    fig, (ax1, ax3) = plt.subplots(1, 2, figsize=(16.5, 9.8), dpi=160, facecolor="#FFFFFF")
    fig.subplots_adjust(wspace=0.22)

    def draw_raw_lidar(ax, floor_tag):
        for name, o in objs.items():
            if f"_{floor_tag}_" not in name:
                continue
            if name.startswith("Wall_"):
                rect(ax, o["x0"], o["x1"], o["y0"], o["y1"],
                     facecolor="#5BC0DE", edgecolor="#1B7E9E", alpha=0.55, lw=0.8, zorder=2)
            elif name.startswith("Window_"):
                rect(ax, o["x0"], o["x1"], o["y0"] - 0.06, o["y1"] + 0.06,
                     facecolor="#1E88E5", edgecolor="#0D47A1", alpha=0.65, lw=1.0, zorder=3)
            elif any(name.startswith(p) for p in ("stairs", "bathtub", "toilet", "washer", "sink", "refrigerator")):
                rect(ax, o["x0"], o["x1"], o["y0"], o["y1"],
                     facecolor="#D9EDF7", edgecolor="#5B8FB9", alpha=0.45, ls="--", lw=0.9, zorder=1)
                ax.text(0.5 * (o["x0"] + o["x1"]), 0.5 * (o["y0"] + o["y1"]),
                        name.split(f"_{floor_tag}")[0], fontsize=6.5, ha="center", va="center", color="#2B5B84", zorder=3)

    # F1 Overlay
    setup_plan_axes(ax1, "VERIFICATION — LEVEL 1 (+ L2 HVAC Bulkhead)\nCyan = raw RoomPlan LiDAR  |  Red = Parametric Blender Model")
    draw_raw_lidar(ax1, "F1")
    # Also plot F2 HVAC bulkhead LiDAR trace (Wall_F2_1) in teal
    w_f2 = objs["Wall_F2_1"]
    rect(ax1, w_f2["x0"], w_f2["x1"], w_f2["y0"], w_f2["y1"],
         facecolor="#26A69A", edgecolor="#00695C", alpha=0.50, lw=0.9, zorder=2)
    # Overlay Blender F1 walls + parapet + HVAC bulkhead + diffuser box as crisp red outlines
    b_l1 = [
        (-0.20, 0.0, 0.0, Y_WIN + 0.2), (X_MAX, X_MAX + 0.2, 0.0, Y_WIN + 0.2),
        (0.0, X_MAX, 0.0, Y_BACK), (0.0, WIN_X0, Y_PIER, Y_WIN), (WIN_X1, X_MAX, Y_PIER, Y_WIN),
        (WIN_X0, WIN_X1, Y_PARAPET, Y_WIN),
        (0.0, HVAC_X1, HVAC_Y0, HVAC_Y1),
        (L1_HALL_X, X_MAX, L1_SPINE_Y - 0.05, L1_SPINE_Y + 0.05),
        (L1_HALL_X, L1_HALL_X + PART_T, L1_SPINE_Y + 0.05, L1_NIB_Y1),
        (L1_WC_X - 0.05, L1_WC_X + 0.05, Y_BACK, L1_SPINE_Y - 0.05),
        (ENTRY_CLOSET_X0, ENTRY_CLOSET_X1, Y_BACK, L1_CLOSET_Y + 0.04),
        (DIFF_BOX_X0, ENTRY_CLOSET_X0, Y_BACK, DIFF_BOX_Y1 + 0.04),
        (4.44, 5.52, L2_DEPTH_Y, 6.35),
    ]
    for x0, x1, y0, y1 in b_l1:
        rect(ax1, x0, x1, y0, y1, facecolor="none", edgecolor="#D32F2F", lw=1.7, zorder=6)

    # F3 Overlay
    setup_plan_axes(ax3, "VERIFICATION — LEVEL 3 (POST-RENOVATION)\nCyan = raw RoomPlan LiDAR  |  Red = Parametric Blender Model")
    draw_raw_lidar(ax3, "F3")
    b_l3 = [
        (-0.20, 0.0, 0.0, Y_WIN + 0.2), (X_MAX, X_MAX + 0.2, 0.0, Y_WIN + 0.2),
        (0.0, X_MAX, 0.0, Y_BACK), (0.0, WIN_X0, Y_PIER, Y_WIN), (WIN_X1, X_MAX, Y_PIER, Y_WIN),
        (WIN_X0, WIN_X1, Y_PARAPET, Y_WIN),
        (L3_STAIR_X0, X_MAX, L3_STAIR_Y1, L3_STAIR_Y1 + PART_T),
        (L3_STAIR_X1, L3_STAIR_X1 + PART_T, Y_BACK, L3_STAIR_Y1),
        (L3_STAIR_X0, L3_STAIR_X0 + PART_T, L3_STAIR_Y1, L3_BATH_Y1 + PART_T),
        (L3_STAIR_X0, X_MAX, L3_BATH_Y1, L3_BATH_Y1 + PART_T),
        (X_MIN, L3_SPLIT_X0, L3_OFFICE_Y0, L3_OFFICE_Y0 + PART_T),
        (L3_SPLIT_X0, L3_SPLIT_X0 + PART_T, L3_BATH_Y1 + PART_T, Y_WIN),
    ]
    for x0, x1, y0, y1 in b_l3:
        rect(ax3, x0, x1, y0, y1, facecolor="none", edgecolor="#D32F2F", lw=1.7, zorder=6)

    out_path = os.path.join(RENDERS_DIR, "verify_lidar_overlay.png")
    fig.savefig(out_path, bbox_inches="tight", dpi=160)
    plt.close(fig)
    print(f"[SAVED] {out_path}")


if __name__ == "__main__":
    areas = compute_areas()
    print("\nNET FLOOR AREAS (m^2):")
    for k, v in areas.items():
        print(f"  {k:18s}: {v:6.2f} m^2")
    objs = verify_against_lidar()
    plot_architectural_sheets(areas)
    plot_lidar_overlay(objs)
