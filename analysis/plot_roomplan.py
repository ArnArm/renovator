import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(BASE_DIR, "roomplan_objects.json")) as f:
    items = json.load(f)


def plot_floor(tag, filename):
    fig, ax = plt.subplots(figsize=(10, 14), dpi=150)
    ax.set_aspect("equal")
    ax.set_xlim(-0.5, 6.2)
    ax.set_ylim(-0.5, 9.6)
    ax.grid(True, which="both", linestyle=":", alpha=0.4)
    ax.set_xticks([i * 0.5 for i in range(-1, 13)])
    ax.set_yticks([i * 0.5 for i in range(-1, 20)])
    ax.set_xlabel("X (m) — Width across loft (5.63 m cadastral)")
    ax.set_ylabel("Y (m) — Depth from back/entry wall (0) to window wall (~9.0 m)")
    ax.set_title(f"RoomPlan LiDAR Diagnostic Map — {tag}", fontsize=14, fontweight="bold")

    floor_items = [it for it in items if f"_{tag}_" in it["name"] or it["name"].endswith(f"_{tag}")]

    # 1. Floors
    for it in floor_items:
        nm = it["name"]
        if nm.startswith("Floor_"):
            r = patches.Rectangle((it["x0"], it["y0"]), it["dx"], it["dy"],
                                  facecolor="#EFE8DC", edgecolor="#C4B69F", alpha=0.55, lw=1.0)
            ax.add_patch(r)
            cx, cy = (it["x0"] + it["x1"]) / 2, (it["y0"] + it["y1"]) / 2
            ax.text(cx, cy, f"{nm}\n{it['dx']:.2f}x{it['dy']:.2f}\nZ={it['z1']:.2f}",
                    ha="center", va="center", fontsize=6.5, color="#6B5B45", alpha=0.85)

    # 2. Furniture/fixtures (soft colored outlines for orientation)
    for it in floor_items:
        nm = it["name"]
        if any(nm.startswith(p) for p in ("Wall_", "Floor_", "Ceiling_", "Joint_", "Door_", "Window_", "Opening_")):
            continue
        r = patches.Rectangle((it["x0"], it["y0"]), it["dx"], it["dy"],
                              facecolor="#D6E6F2", edgecolor="#3B6E96", alpha=0.65, lw=1.0)
        ax.add_patch(r)
        cx, cy = (it["x0"] + it["x1"]) / 2, (it["y0"] + it["y1"]) / 2
        short = nm.replace(f"_{tag}_", "_")
        ax.text(cx, cy, f"{short}\n{it['dx']:.2f}x{it['dy']:.2f}", ha="center", va="center", fontsize=6, color="#1C3F5E")

    # 3. Walls
    for it in floor_items:
        nm = it["name"]
        if nm.startswith("Wall_"):
            r = patches.Rectangle((it["x0"], it["y0"]), max(it["dx"], 0.04), max(it["dy"], 0.04),
                                  facecolor="#222222", edgecolor="#000000", alpha=0.9, lw=0.8)
            ax.add_patch(r)
            cx, cy = (it["x0"] + it["x1"]) / 2, (it["y0"] + it["y1"]) / 2
            wid = nm.replace(f"Wall_{tag}_", "W")
            ax.text(cx, cy, f"{wid}\n({it['x0']:.2f},{it['y0']:.2f})", ha="center", va="center",
                    fontsize=5.5, color="#FFFFFF", bbox=dict(boxstyle="round,pad=0.12", fc="#222222", ec="none", alpha=0.75))

    # 4. Doors & Openings
    for it in floor_items:
        nm = it["name"]
        if nm.startswith("Door_") or nm.startswith("Opening_"):
            dx = max(it["dx"], 0.14)
            dy = max(it["dy"], 0.14)
            x0 = it["x0"] - (dx - it["dx"]) / 2
            y0 = it["y0"] - (dy - it["dy"]) / 2
            col = "#E06A2B" if nm.startswith("Door_") else "#2B9E5C"
            r = patches.Rectangle((x0, y0), dx, dy, facecolor=col, edgecolor="#000000", alpha=0.85, lw=1.0)
            ax.add_patch(r)
            cx, cy = (it["x0"] + it["x1"]) / 2, (it["y0"] + it["y1"]) / 2
            ax.text(cx, cy, f"{nm.replace(f'_{tag}_','_')}\n{max(it['dx'],it['dy']):.2f}m Z:{it['z0']:.2f}-{it['z1']:.2f}",
                    ha="center", va="center", fontsize=6, color="#FFFFFF", fontweight="bold")

    # 5. Windows
    for it in floor_items:
        nm = it["name"]
        if nm.startswith("Window_"):
            dx = max(it["dx"], 0.16)
            dy = max(it["dy"], 0.16)
            x0 = it["x0"] - (dx - it["dx"]) / 2
            y0 = it["y0"] - (dy - it["dy"]) / 2
            r = patches.Rectangle((x0, y0), dx, dy, facecolor="#2B88E0", edgecolor="#002B5C", alpha=0.85, lw=1.2)
            ax.add_patch(r)
            cx, cy = (it["x0"] + it["x1"]) / 2, (it["y0"] + it["y1"]) / 2
            ax.text(cx, cy, f"{nm}\nW={max(it['dx'],it['dy']):.2f}m\nZ:{it['z0']:.2f}-{it['z1']:.2f}",
                    ha="center", va="center", fontsize=6.5, color="#FFFFFF", fontweight="bold")

    out = os.path.join(BASE_DIR, filename)
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    plt.close(fig)
    print("Saved", out)


for t, fn in (("F1", "diag_F1.png"), ("F2", "diag_F2.png"), ("F3", "diag_F3.png")):
    plot_floor(t, fn)
