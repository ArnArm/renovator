import json
import math
import os
import bpy
import numpy as np
from mathutils import Matrix, Vector

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GLB_PATH = os.path.join(BASE_DIR, "scan", "full_loft_lidar.glb")
OUT_DIR = os.path.join(BASE_DIR, "analysis")
os.makedirs(OUT_DIR, exist_ok=True)


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def main():
    clear_scene()
    bpy.ops.import_scene.gltf(filepath=GLB_PATH)

    mesh_objs = [o for o in bpy.data.objects if o.type == "MESH"]
    print(f"Imported {len(mesh_objs)} mesh objects:")
    all_verts = []
    all_face_centers = []
    all_face_normals = []
    all_face_areas = []

    depsgraph = bpy.context.evaluated_depsgraph_get()
    for o in mesh_objs:
        eo = o.evaluated_get(depsgraph)
        me = eo.to_mesh()
        mw = o.matrix_world
        rot = mw.to_3x3()
        n_v = len(me.vertices)
        n_p = len(me.polygons)
        print(f"  - {o.name}: {n_v} verts, {n_p} polys, loc={tuple(round(x, 3) for x in o.location)}")
        if n_v == 0:
            eo.to_mesh_clear()
            continue
        verts = np.array([tuple(mw @ v.co) for v in me.vertices], dtype=np.float32)
        all_verts.append(verts)
        fc = np.array([tuple(mw @ p.center) for p in me.polygons], dtype=np.float32)
        fn = np.array([tuple((rot @ p.normal).normalized()) for p in me.polygons], dtype=np.float32)
        fa = np.array([p.area for p in me.polygons], dtype=np.float32)
        all_face_centers.append(fc)
        all_face_normals.append(fn)
        all_face_areas.append(fa)
        eo.to_mesh_clear()

    V = np.vstack(all_verts)
    FC = np.vstack(all_face_centers)
    FN = np.vstack(all_face_normals)
    FA = np.concatenate(all_face_areas)

    print(f"Total vertices: {len(V)}, faces: {len(FC)}")
    print(f"Raw bounds: X=[{V[:,0].min():.3f}, {V[:,0].max():.3f}] (span {V[:,0].max()-V[:,0].min():.3f}), "
          f"Y=[{V[:,1].min():.3f}, {V[:,1].max():.3f}] (span {V[:,1].max()-V[:,1].min():.3f}), "
          f"Z=[{V[:,2].min():.3f}, {V[:,2].max():.3f}] (span {V[:,2].max()-V[:,2].min():.3f})")

    # 1. Find dominant wall yaw angle around Z using vertical wall face normals (|nz| < 0.2)
    wall_mask = np.abs(FN[:, 2]) < 0.18
    wn = FN[wall_mask]
    wa = FA[wall_mask]
    angles = np.degrees(np.arctan2(wn[:, 1], wn[:, 0])) % 90.0
    hist, edges = np.histogram(angles, bins=900, range=(0.0, 90.0), weights=wa)
    best_idx = int(np.argmax(hist))
    best_deg = 0.5 * (edges[best_idx] + edges[best_idx + 1])
    # Refine around best_deg (+/- 1.5 deg) with circular mean
    delta = ((angles - best_deg + 45.0) % 90.0) - 45.0
    near = np.abs(delta) < 2.0
    yaw_deg = float(best_deg + np.sum(delta[near] * wa[near]) / np.sum(wa[near]))
    print(f"Dominant wall angle mod 90 deg = {yaw_deg:.4f} deg (rotate by {-yaw_deg:.4f} deg)")

    # Rotate vertices & face centers/normals around Z by -yaw_deg
    rad = math.radians(-yaw_deg)
    c, s = math.cos(rad), math.sin(rad)
    Rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    Vr = V @ Rz.T
    FCr = FC @ Rz.T
    FNr = FN @ Rz.T

    # Check which horizontal axis is longer (8.91 m length vs 5.63 m width)
    span_x = float(Vr[:, 0].max() - Vr[:, 0].min())
    span_y = float(Vr[:, 1].max() - Vr[:, 1].min())
    print(f"Aligned spans before 90-deg swap: X={span_x:.3f} m, Y={span_y:.3f} m")
    extra_rot = 0.0
    if span_x > span_y:
        # Rotate +90 deg so X = width (~5.6-5.8 m), Y = length (~8.9-9.1 m) matching blueprints!
        extra_rot = 90.0
        rad2 = math.radians(extra_rot)
        c2, s2 = math.cos(rad2), math.sin(rad2)
        R2 = np.array([[c2, -s2, 0.0], [s2, c2, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
        Vr = Vr @ R2.T
        FCr = FCr @ R2.T
        FNr = FNr @ R2.T

    total_yaw = -yaw_deg + extra_rot

    # 2. Find exact horizontal floor & ceiling Z peaks (|nz| > 0.90)
    up_mask = FNr[:, 2] > 0.90     # Floors (normal pointing +Z)
    dn_mask = FNr[:, 2] < -0.90    # Ceilings (normal pointing -Z)

    zmin, zmax = float(Vr[:, 2].min()), float(Vr[:, 2].max())
    bins = np.arange(math.floor(zmin * 100) / 100.0, math.ceil(zmax * 100) / 100.0 + 0.01, 0.01)

    up_hist, z_edges = np.histogram(FCr[up_mask, 2], bins=bins, weights=FA[up_mask])
    dn_hist, _ = np.histogram(FCr[dn_mask, 2], bins=bins, weights=FA[dn_mask])

    def find_peaks(h, edges, min_area=0.4, merge_dist=0.12):
        zc = 0.5 * (edges[:-1] + edges[1:])
        peaks = []
        order = np.argsort(h)[::-1]
        for idx in order:
            if h[idx] < min_area:
                break
            zval = float(zc[idx])
            if any(abs(zval - p["z"]) < merge_dist for p in peaks):
                continue
            # Local weighted average within +/- 4 cm
            m = np.abs(zc - zval) <= 0.04
            z_avg = float(np.sum(zc[m] * h[m]) / np.sum(h[m]))
            area_sum = float(np.sum(h[m]))
            peaks.append({"z": round(z_avg, 4), "area_m2": round(area_sum, 2)})
        peaks.sort(key=lambda p: p["z"])
        return peaks

    floor_peaks = find_peaks(up_hist, z_edges, min_area=0.35, merge_dist=0.18)
    ceil_peaks = find_peaks(dn_hist, z_edges, min_area=0.35, merge_dist=0.18)

    # Shift Z so lowest major floor (Level 1 floor) = 0.000 m!
    l1_floor_z = floor_peaks[0]["z"] if floor_peaks else float(Vr[:, 2].min())
    Vr[:, 2] -= l1_floor_z
    FCr[:, 2] -= l1_floor_z
    for p in floor_peaks:
        p["z"] = round(p["z"] - l1_floor_z, 4)
    for p in ceil_peaks:
        p["z"] = round(p["z"] - l1_floor_z, 4)

    # Shift XY so min interior wall is near 0
    x_p1, x_p99 = float(np.percentile(Vr[:, 0], 1)), float(np.percentile(Vr[:, 0], 99))
    y_p1, y_p99 = float(np.percentile(Vr[:, 1], 1)), float(np.percentile(Vr[:, 1], 99))
    Vr[:, 0] -= x_p1
    FCr[:, 0] -= x_p1
    Vr[:, 1] -= y_p1
    FCr[:, 1] -= y_p1

    print("\n=== FLOOR ELEVATION PEAKS (L1 Floor = 0.000 m) ===")
    for p in floor_peaks:
        print(f"  Floor Z = {p['z']:+.4f} m  (area ~ {p['area_m2']:.2f} m^2)")
    print("\n=== CEILING ELEVATION PEAKS ===")
    for p in ceil_peaks:
        print(f"  Ceil  Z = {p['z']:+.4f} m  (area ~ {p['area_m2']:.2f} m^2)")

    print(f"\nNormalized Bounds: X=[{Vr[:,0].min():.3f}, {Vr[:,0].max():.3f}] (p1..p99={x_p99-x_p1:.3f}m), "
          f"Y=[{Vr[:,1].min():.3f}, {Vr[:,1].max():.3f}] (p1..p99={y_p99-y_p1:.3f}m), "
          f"Z=[{Vr[:,2].min():.3f}, {Vr[:,2].max():.3f}]")

    # Save aligned compact point/face summary for fast matplotlib slicing & architectural wall-plane fitting
    np.savez_compressed(
        os.path.join(OUT_DIR, "lidar_aligned.npz"),
        FC=FCr.astype(np.float32),
        FN=FNr.astype(np.float32),
        FA=FA.astype(np.float32),
        V=Vr.astype(np.float32),
    )

    meta = {
        "total_yaw_deg": total_yaw,
        "l1_floor_z_raw": l1_floor_z,
        "x_shift": x_p1,
        "y_shift": y_p1,
        "bounds": {
            "x": [float(Vr[:, 0].min()), float(Vr[:, 0].max())],
            "y": [float(Vr[:, 1].min()), float(Vr[:, 1].max())],
            "z": [float(Vr[:, 2].min()), float(Vr[:, 2].max())],
        },
        "floor_peaks": floor_peaks,
        "ceil_peaks": ceil_peaks,
    }
    with open(os.path.join(OUT_DIR, "lidar_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    # Also apply this exact alignment transform to the imported Blender scene and save an aligned reference .blend!
    root_empty = bpy.data.objects.new("LiDAR_Aligned_Root", None)
    bpy.context.scene.collection.objects.link(root_empty)
    top_objs = [o for o in bpy.data.objects if o.parent is None and o != root_empty]
    for o in top_objs:
        o.parent = root_empty
    root_empty.rotation_euler = (0.0, 0.0, math.radians(total_yaw))
    bpy.context.view_layer.update()
    # Translate after rotation
    root_empty.location = (-x_p1, -y_p1, -l1_floor_z)
    bpy.context.view_layer.update()
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(OUT_DIR, "lidar_aligned.blend"))
    print("ANALYSIS_STAGE1_DONE")


if __name__ == "__main__":
    main()
