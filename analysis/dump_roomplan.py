import json
import os
import bpy
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BLEND_PATH = os.path.join(BASE_DIR, "analysis", "lidar_aligned.blend")
OUT_DIR = os.path.join(BASE_DIR, "analysis")


def main():
    bpy.ops.wm.open_mainfile(filepath=BLEND_PATH)
    deps = bpy.context.evaluated_depsgraph_get()
    items = []
    for o in sorted(bpy.data.objects, key=lambda x: x.name):
        if o.type != "MESH":
            continue
        eo = o.evaluated_get(deps)
        me = eo.to_mesh()
        mw = o.matrix_world
        pts = np.array([tuple(mw @ v.co) for v in me.vertices], dtype=np.float64)
        eo.to_mesh_clear()
        if len(pts) == 0:
            continue
        xmin, ymin, zmin = pts.min(axis=0)
        xmax, ymax, zmax = pts.max(axis=0)
        items.append({
            "name": o.name,
            "x0": round(float(xmin), 4), "x1": round(float(xmax), 4), "dx": round(float(xmax - xmin), 4),
            "y0": round(float(ymin), 4), "y1": round(float(ymax), 4), "dy": round(float(ymax - ymin), 4),
            "z0": round(float(zmin), 4), "z1": round(float(zmax), 4), "dz": round(float(zmax - zmin), 4),
            "n_verts": len(pts),
        })

    with open(os.path.join(OUT_DIR, "roomplan_objects.json"), "w") as f:
        json.dump(items, f, indent=2)

    # Print grouped by floor tag
    for tag in ("F1", "F2", "F3", "OTHER"):
        print(f"\n================ {tag} ================")
        for it in items:
            nm = it["name"]
            if tag == "OTHER":
                if any(f"_{t}_" in nm or nm.endswith(f"_{t}") for t in ("F1", "F2", "F3")):
                    continue
            else:
                if f"_{tag}_" not in nm and not nm.endswith(f"_{tag}"):
                    continue
            print(f"{nm:32s} | X:[{it['x0']:6.3f}, {it['x1']:6.3f}] ({it['dx']:5.3f}) "
                  f"| Y:[{it['y0']:6.3f}, {it['y1']:6.3f}] ({it['dy']:5.3f}) "
                  f"| Z:[{it['z0']:6.3f}, {it['z1']:6.3f}] ({it['dz']:5.3f})")


if __name__ == "__main__":
    main()
