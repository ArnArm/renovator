# Renovator — Code-First AI Interior Renovation Workflow

A complete, reproducible **LiDAR → Parametric Blender Python → Photoreal Cycles GPU → Interactive 1:1 Three.js Walkthrough** workflow, demonstrated on a real **3-level ~108 m² industrial loft renovation**.

Instead of clicking around in GUI 3D tools or generating hallucinated AI pictures that ignore real wall dimensions, every wall, stair riser, beam, material, and furniture piece is defined as **readable Python code in exact meters** — verifiable quantitatively against raw iPhone LiDAR and walkable live in the browser at 180 cm human scale.

![Double-Height Living Room & Kitchen](renders/02_L1_living_window.jpg)

| 3-Level Dollhouse Cutaway | Kitchen & Brushed Stainless Island | Dimensioned 2D Plans & Section |
| :---: | :---: | :---: |
| ![3-Level Cutaway](renders/01_cutaway_3levels.jpg) | ![Kitchen & Island](renders/19_L1_kitchen_island.jpg) | ![2D Plans](renders/plan_architectural_3levels.png) |

---

## Table of Contents

1. [Quick Start (30 Seconds)](#1-quick-start-30-seconds)
2. [Repository Layout](#2-repository-layout)
3. [Why Code-First Renovation Design?](#3-why-code-first-renovation-design)
4. [The 6-Stage End-to-End Workflow](#4-the-6-stage-end-to-end-workflow)
   - [Stage 1 — Reality Capture & Ground-Truth Spec](#stage-1--reality-capture--ground-truth-spec)
   - [Stage 2 — Automatic LiDAR Alignment & Diagnostics](#stage-2--automatic-lidar-alignment--diagnostics)
   - [Stage 3 — Parametric Blender Python Architecture](#stage-3--parametric-blender-python-architecture)
   - [Stage 4 — Photo-Calibrated Procedural PBR Textures](#stage-4--photo-calibrated-procedural-pbr-textures)
   - [Stage 5 — Fast Two-Speed Cycles GPU Iteration & Asset Compression](#stage-5--fast-two-speed-cycles-gpu-iteration--asset-compression)
   - [Stage 6 — Zero-Build Interactive 1:1 Three.js Walkthrough](#stage-6--zero-build-interactive-11-threejs-walkthrough)
5. [Setup & Rebuild Commands](#5-setup--rebuild-commands)
6. [AI Collaboration & Prompting Playbook](#6-ai-collaboration--prompting-playbook)
7. [Common Pitfalls & Battle-Tested Fixes](#7-common-pitfalls--battle-tested-fixes)
8. [Room Specification Template](#8-room-specification-template)
9. [License](#9-license)

---

## 1. Quick Start (30 Seconds)

You only need **Python 3** (no Node.js, no bundler, no Blender required) to view the renders and walk through the full 3-level loft in your browser:

```bash
git clone git@github.com:ArnArm/renovator.git
cd renovator
python3 serve.py
```

Your browser opens automatically at **`http://127.0.0.1:8312/`**:
- **Visualizations Gallery (`index.html`):** Browse all 18 freshly rendered views across Level 1, Level 2 Mezzanine, Level 3, cutaway diagrams, and 2D plans, with fullscreen lightbox navigation.
- **Interactive 1:1 3D Walkthrough (`walkthrough/index.html`):** Click **Enter 3D Walkthrough →** to walk all three floors at real 180 cm human scale (`1.68 m` eye height).

### Walkthrough Controls

| Input | Action |
| --- | --- |
| `W A S D` or Arrow Keys | Walk (with wall collision and automatic stair climbing across all 3 levels) |
| Mouse (click scene) or Drag | Look around 360° |
| `Shift` / `C` | Walk faster / Crouch |
| `1` – `8` | Instant teleport to Living, Kitchen, Powder WC, Mezzanine, L3 Hall, Master Bed, Kids' Room, or L3 Bath |
| `R` | Toggle `Realism` post-processing (GTAO contact shadows + Bloom + SMAA) vs. `Fast` mode |
| `V` | Cycle Field of View (`Natural 96°` / `Wide 108°` / `Classic 84°`) |
| `M` | Toggle 1:1 furniture scale reference guides |
| `F` | Toggle Walk / Fly mode (`Q` / `E` vertical movement in Fly mode) |
| `L` | Toggle Daylight / Golden Hour sun |
| `Esc` | Release pointer lock |

> **Why `python3 serve.py` instead of opening `index.html` directly?** Browsers block `fetch()` / Three.js `GLTFLoader` requests over `file://` due to CORS. `serve.py` is a zero-dependency 50-line static HTTP server that sets `Cache-Control: no-store` (so every Blender rebuild refreshes immediately) and registers `model/gltf-binary` and `model/vnd.usdz+zip` MIME types.

---

## 2. Repository Layout

```text
renovator/
├── README.md                        # Complete workflow, architecture, setup, and AI playbook
├── serve.py                         # Zero-dependency local HTTP server (no-cache + GLB/USDZ MIME types)
├── index.html                       # Visualizations gallery + 3D walkthrough launcher
├── walkthrough/
│   └── index.html                   # Zero-build Three.js 1:1 first-person walkthrough app
├── scenes/
│   ├── loft_shell.blend             # Self-contained Blender scene (Zstd-compressed, all PBR maps packed)
│   ├── loft_shell.glb               # Web-optimized JPEG-compressed GLB (~12 MB) for Three.js
│   └── loft_shell_cutaway.usdz      # Cutaway 3D model for macOS Quick Look & iOS AR
├── renders/                         # 16 Cycles GPU renders + 2 verified 2D architectural plans
├── analysis/
│   ├── analyze_lidar.py             # Auto-aligns a raw RoomPlan scan to cardinal X/Y/Z axes via normal histograms
│   ├── dump_roomplan.py             # Extracts named RoomPlan walls, openings, and fixtures to JSON
│   ├── plot_roomplan.py             # Generates F1/F2/F3 diagnostic maps (diag_F1..F3.png)
│   ├── lidar_meta.json              # Extracted rotation angle & floor/ceiling Z elevations
│   └── roomplan_objects.json        # Structured JSON inventory of extracted walls & fixtures
├── build_loft_shell.py              # Master parametric shell builder, lights, cameras & export pipeline
├── loft_furniture.py                # Modular interior furniture, kitchen, cabinetry & lighting module
├── level3_interior.py               # Level 3 bathroom tile splits, fixtures, laundry & interior doors
├── generate_textures.py             # Seamless NumPy + Pillow procedural PBR texture synthesizer
└── verify_and_plot_plans.py         # Automated LiDAR residual audit + 2D architectural plan plotter
```

---

## 3. Why Code-First Renovation Design?

1. **Single source of truth in exact meters.** Every structural dimension (`X_MAX = 5.538`, `Z_L2 = 2.300`, `L1_SPINE_Y = 1.949`) is a named constant shared by the Blender shell, furniture placement, 2D floor plans, and the Three.js collision map.
2. **Quantitatively verifiable against reality.** Running `python3 verify_and_plot_plans.py` compares the parametric model directly against the raw iPhone LiDAR scan and prints exact centimeter residuals (**1.54 cm mean alignment error** across 27 structural checkpoints).
3. **10-second AI iteration loop.** Changing a kitchen backsplash from stainless to handcrafted 8×8 cm glazed burgundy tiles, swapping an espresso sofa for a low-slung burgundy modular sectional, or testing a charred-wood studio desk takes one script edit and an ~8-second `--no-render` rebuild — immediately walkable in the browser before committing to slow renders or real-world contractors.
4. **Zero broken visual hallucinations.** Unlike image-to-image AI diffusion tools, walls never drift, doors never open through toilets, ceiling beams stay at exact clearance (`1.80 m` under the L3 concrete girder), and lighting reflects true window openings.

---

## 4. The 6-Stage End-to-End Workflow

```text
[1. iPhone LiDAR + Photos]
          │
          ▼
[2. Cardinal Alignment & Diagnostics]  ──► analysis/analyze_lidar.py + plot_roomplan.py
          │
          ▼
[3. Parametric Architectural Shell]    ──► build_loft_shell.py + level3_interior.py + loft_furniture.py
          │
          ▼
[4. Photo-Calibrated Procedural PBR]   ──► generate_textures.py (NumPy + Pillow Albedo/Rough/Normal)
          │
          ▼
[5. Two-Speed Cycles GPU + Exports]    ──► --no-render (8s)  |  --fast --only=... (15s)  |  Hero 72 spp
          │
          ▼
[6. 1:1 Browser Walkthrough & AR]      ──► walkthrough/index.html + scenes/loft_shell.{glb,usdz}
```

### Stage 1 — Reality Capture & Ground-Truth Spec

Start with real geometry before writing a single line of 3D code:

- **Full multi-level apartments / lofts:** Scan with **Apple RoomPlan** (via iPhone Pro LiDAR apps such as 3D Scanner App / Canvas / Polycam Room Mode) and export as `.glb` into `scan/full_loft_lidar.glb` (gitignored by default to keep raw scan data private). RoomPlan outputs labeled semantic primitives (`Wall_F1_*`, `Door_*`, `Window_*`, `stairs*`, `bathtub*`), which makes automated extraction trivial.
- **Tight rooms & exact MEP rough-ins (bathrooms, kitchens):** Use **Polycam LiDAR Mesh** + a laser tape measure for millimeter-critical plumbing centers (WC drain center, supply valves, soffit clearances, electrical outlets).
- **Reference photos for material calibration:** Shoot evenly lit daylight photos of existing finishes you are keeping (e.g., oak parquet, window sills, slatted ceilings, concrete beams) so procedural textures can be white-balanced and calibrated accurately.
- **Ground-Truth Spec (`room_spec.md`):** Before designing, lock every immovable constraint (outer shell dimensions, door clear widths & swing directions, pipe shafts, ceiling heights, HVAC bulkheads) in a short markdown spec (see the [template in Section 8](#8-room-specification-template)).

### Stage 2 — Automatic LiDAR Alignment & Diagnostics

Raw iPhone LiDAR scans are arbitrarily rotated around Z and offset from the origin. Never eyeball alignment manually:

1. **Auto-align (`analysis/analyze_lidar.py`):**
   - Computes surface normals across all vertical faces and builds a circular histogram of wall azimuths modulo 90° to find the exact dominant wall rotation angle.
   - Rotates the scan so walls snap cleanly to world `+X` and `+Y`, translates the back-left interior corner to `(0, 0, 0)`, and extracts floor/ceiling `Z` height peaks from horizontal-face histograms.
   - Saves `analysis/lidar_aligned.blend`, `analysis/lidar_aligned.npz`, and `analysis/lidar_meta.json`.
2. **Extract semantic objects (`analysis/dump_roomplan.py` & `plot_roomplan.py`):**
   - Dumps axis-aligned bounding boxes of every RoomPlan wall, door, window, stair, and fixture to `analysis/roomplan_objects.json`.
   - Plots orthographic floor-by-floor diagnostic maps (`analysis/diag_F1.png`, `diag_F2.png`, `diag_F3.png`) so you can read coordinates straight off a grid.
3. **Verify your parametric model quantitatively (`verify_and_plot_plans.py`):**
   - Overlays your Blender model constants (red) directly on top of raw RoomPlan walls (cyan) in `renders/verify_lidar_overlay.png` and prints per-wall centimeter deltas.

![LiDAR Verification Overlay](renders/verify_lidar_overlay.png)

### Stage 3 — Parametric Blender Python Architecture

Split the Blender build cleanly by responsibility so an AI coding agent (or human) can modify furniture or finishes without ever risking structural walls:

- **`build_loft_shell.py`:** Structural envelope, slabs, HVAC bulkheads, concrete window girders, stairs, windows/sills, materials dictionary, lighting, cameras, and `.blend` / `.glb` / `.usdz` export pipeline.
- **`level3_interior.py`:** Fixed architectural interiors — bathroom tile splits (fluted vs. smooth stone), glass shower enclosure, built-in tub, recessed niche, laundry portal, and interior doors with hardware.
- **`loft_furniture.py`:** Moveable & bespoke interior design — L-shaped brushed stainless kitchen, freestanding waterfall island, modular burgundy L-sofa, sculpted walnut lounge chair, entry coat closet & Bauhaus bench, charred-wood mezzanine studio desk, L3 wardrobes, beds, rugs, and framed art.

**Key engineering practices inside these scripts:**
- **Box-projected world-space UVs (`uv_scale`):** Every `add_box_bounds()` call assigns world-scale UV coordinates in meters. A `0.60 × 1.20 m` tile or `8 × 8 cm` ceramic grid renders at the exact real-world size on both a `4 m` wall and a `20 cm` column nib — zero UV stretching.
- **Cutaway collections:** Left outer wall (`01a_Cutaway_LeftWall`) and top roof slab (`01b_Cutaway_L3Ceiling`) live in dedicated Blender collections so the script can toggle them off for architectural dollhouse cutaways (`01_cutaway_3levels.jpg`, `loft_shell_cutaway.usdz`) and toggle them back on for watertight interior renders and the walkthrough GLB.
- **Named geometry dict (`geom`):** Shared coordinates are passed into `level3_interior` and `loft_furniture` so furniture automatically hugs walls and clears door swings without hardcoded magic numbers scattered across files.

### Stage 4 — Photo-Calibrated Procedural PBR Textures

External 4K texture downloads break portability, bloat Git repos, and look subtly wrong under AgX tone mapping. Instead, **`generate_textures.py`** synthesizes all seamless PBR maps (`Albedo`, `Roughness`, `Normal`) deterministically in ~6 seconds using **NumPy + Pillow**:

- Tileable multi-octave fBm noise (`tileable_fbm`) for seamless wood grain, concrete trowel variation, mineral plaster, and ceramic kiln variation.
- Sobel height-to-normal conversion (`save_normal_from_height`) for crisp real-time WebGL and Cycles micro-relief.
- Examples in this project:
  - `oak_parquet` — 2048×2048 satin-oiled smoked oak planks (`18.5 cm` pitch, micro-beveled seams).
  - `burgundy_tile` — 1024×1024 handcrafted `8 × 8 cm` glazed burgundy ceramic tiles with pillowed rims, pooled glaze edges, per-tile kiln variation, and recessed matte grout.
  - `burgundy_sofa` — 1024×1024 muted smoky-burgundy architectural wool-bouclé basket weave.
  - `ayous_ceiling` — 8-strip knot-free thermo-ayous board atlas.
  - `stair_woven_vinyl` — 1024×1024 architectural 2×2 basketweave burgundy-charcoal woven vinyl treads (Bolon / 2tec2 style), paired with closed matte-black Valchromat stair risers.
  - `charred_wood` & `raw_stainless_plate` — Shou-Sugi-Ban charred desk slab and brushed raw stainless steel.
  - `cognac_sill`, `door_wood` & `walnut_veneer` — Dark roasted cherry-mahogany window sills and a unified photo-matched golden-amber wood veneer shared across interior doors, kitchen cabinetry, and built-in wardrobes.

Because `build_loft_shell.py` calls `ensure_textures()` automatically, `textures/` is gitignored and recreated on demand whenever you rebuild — while `scenes/loft_shell.blend` packs all maps internally so it opens cleanly on any machine immediately.

### Stage 5 — Fast Two-Speed Cycles GPU Iteration & Asset Compression

Never render 16 full-quality views after a small tweak. Always work in two speeds:

1. **Fast structural / layout check (~8 seconds):**
   ```bash
   blender --background --python build_loft_shell.py -- --no-render
   ```
   Rebuilds `.blend`, `.glb`, and `.usdz` without invoking Cycles. Hit refresh in your browser walkthrough to inspect geometry, proportions, sightlines, and clearances immediately.
2. **Targeted single-camera draft (~10–15 seconds per view):**
   ```bash
   blender --background --python build_loft_shell.py -- --fast --only=19_L1_kitchen_island,23_L1_living_hero
   ```
   Renders only the affected cameras at `1200×800`, 36 samples with Cycles OpenImageDenoise + AgX tone mapping.
3. **Final hero renders (72 samples, `1440×960`):**
   ```bash
   blender --background --python build_loft_shell.py -- --only=23_L1_living_hero,19_L1_kitchen_island,25_L1_kitchen_closeup
   ```
   Auto-detects GPU acceleration cross-platform: `METAL` (Apple Silicon) → `OPTIX` / `CUDA` (NVIDIA) → `HIP` (AMD) → `ONEAPI` (Intel) → `CPU` fallback.

**Keeping 3D assets lightweight in Git (no Git LFS required):**
- **`loft_shell.blend`:** Packed with Zstd compression (`bpy.ops.wm.save_as_mainfile(..., compress=True)`) — stays under 50 MB even with ~90 procedural PBR maps embedded.
- **`loft_shell.glb`:** Exported with `export_image_format="JPEG", export_jpeg_quality=90`. Blender's default `AUTO` setting re-encodes procedural maps as uncompressed PNGs (`~45 MB`), whereas JPEG quality 90 cuts the GLB to **`~12 MB`** (~4× faster browser load, visually indistinguishable in WebGL).
- **`renders/*.jpg`:** Converted from raw PNGs to progressive `q=92` JPEGs (`~150–250 KB` each instead of `~2 MB`), keeping the gallery snappy.

### Stage 6 — Zero-Build Interactive 1:1 Three.js Walkthrough

`walkthrough/index.html` is a single self-contained HTML file loading Three.js ES modules from CDN via an import map — **zero `npm install`, zero build step**.

What makes a walkthrough actually useful for real renovation decisions (not just a gimmick):
- **True human scale (`PERSON_HEIGHT = 1.80 m`, `EYE_HEIGHT = 1.68 m`):** Immediately reveals whether a mezzanine feels claustrophobic (`1.92 m` clear height) or whether an L3 concrete beam (`1.80 m` clearance) blocks window views.
- **Continuous stair elevation solver:** Automatically interpolates feet `Z` up both flights (`L1 → L2` and `L2 → L3`) while enforcing wall AABB collision boxes so you feel true hallway widths and kitchen island clearances (`90+ cm` walkways).
- **Photoreal real-time rendering pipeline (`Realism` mode, toggleable with `R`):**
  - `THREE.AgXToneMapping` + a custom `PMREMGenerator` architectural reflection probe so brushed stainless steel and chrome reflect realistically without milky glare on wood or tiles.
  - HDR `EffectComposer` (`HalfFloatType`) combining `GTAOPass` (real-time Ground-Truth Ambient Occlusion contact shadows with sky, clear glass, and walk ramps excluded), restrained `UnrealBloomPass` (gentle glow strictly on emissive Akari lanterns & LEDs), `OutputPass`, and `SMAAPass` anti-aliasing.
  - Live `L` lighting mood toggle between northern daylight and warm golden-hour sun, plus 7 carefully spaced anti-hotspot interior fill lights.
- **60 FPS performance engineering:** Static loft meshes are batched by material via `mergeGeometries()` to slash WebGL draw calls, 2K sun shadow maps are baked statically (`shadowMap.autoUpdate = false`, updating only on load or mood change), and the HUD status bar displays live FPS alongside an instant `R` toggle between `Realism` and `Fast` mode.
- **Instant room teleports (`1`–`8`) & FOV cycling (`V`):** Compare natural human FOV (`96°`) against camera-like narrow FOV (`84°`) to avoid the wide-angle distortion trap common in real-estate renders.

---

## 5. Setup & Rebuild Commands

### Viewing Only (Gallery + 3D Walkthrough)
- **Requirements:** Python 3.8+ and any modern WebGL browser (Chrome, Dia, Safari, Firefox, Edge).
- **Run:**
  ```bash
  python3 serve.py
  ```
  Optional flags: `--port 8080`, `--host 0.0.0.0` (view on your phone/iPad over local Wi-Fi), `--no-open`.

### Editing & Rebuilding 3D Scenes / Renders
- **Requirements:**
  - **Blender 4.2+** (tested on **Blender 5.3.0**). Ensure `blender` is on your `PATH`:
    - macOS Homebrew: `brew install --cask blender`
    - Linux: install from [blender.org](https://www.blender.org/download/) or package manager
    - Windows: add `C:\Program Files\Blender Foundation\Blender X.Y` to `PATH`
  - **Python packages** (for procedural textures and 2D architectural plans):
    ```bash
    pip install numpy pillow matplotlib
    ```

### Common Commands

```bash
# 1. Fast rebuild of .blend, .glb, and cutaway .usdz (~8 seconds, auto-generates textures/ if missing)
blender --background --python build_loft_shell.py -- --no-render

# 2. Fast draft Cycles render of specific cameras (~10-15 seconds per camera)
blender --background --python build_loft_shell.py -- --fast --only=23_L1_living_hero,19_L1_kitchen_island

# 3. Full-quality Cycles GPU render of specific cameras (1440x960, 72 samples)
blender --background --python build_loft_shell.py -- --only=23_L1_living_hero,19_L1_kitchen_island

# 4. Regenerate procedural PBR textures manually
python3 generate_textures.py

# 5. Run quantitative LiDAR alignment audit & regenerate 2D architectural plans
python3 verify_and_plot_plans.py

# 6. Run LiDAR alignment on your own RoomPlan scan (place your scan at scan/full_loft_lidar.glb first)
blender --background --python analysis/analyze_lidar.py
blender --background --python analysis/dump_roomplan.py
python3 analysis/plot_roomplan.py
```

---

## 6. AI Collaboration & Prompting Playbook

This entire loft was designed iteratively with an AI coding agent (Antigravity / Claude / Gemini) editing the Python scripts, running Blender headless, visually inspecting every rendered PNG with vision tools, and self-correcting before reporting back.

### Effective Prompt Patterns

- **1. Lock geometry before styling:**
  > *"Align `scan/full_loft_lidar.glb` to cardinal X/Y axes, dump all RoomPlan walls/openings to JSON, and build a bare gray parametric shell first. Run a quantitative overlay verification against the raw scan before adding any furniture or textures."*
- **2. Describe materials with physical references & exact dimensions:**
  > *"Make the mezzanine studio desk from a 52 mm charred live-edge timber slab pierced by raw brushed stainless steel plate legs, proportioned cleanly for the mezzanine bay."*
- **3. Request fast-loop verification first:**
  > *"Replace the espresso L-sofa with a low-slung modular smoky-burgundy wool-bouclé sectional (Tufty-Time / Camaleonda silhouette) and update the kitchen backsplash to 8×8 cm glazed burgundy tiles. Rebuild with `--no-render` first, then render only `23_L1_living_hero` and `25_L1_kitchen_closeup` at `--fast` and inspect both images for clipping or floating parts."*
- **4. Use reference photos for silhouette, not literal cloning:**
  > *"Match the proportions and joinery of this reference photo, adapted to our exact 1.94 m island length and 90 cm walkway clearance."*
- **5. Keep a tight visual self-critique loop:**
  Always ask the agent to **read the rendered PNGs** after every significant edit and explicitly check:
  1. Geometry intersections / clipping (e.g., chair legs piercing rugs, cabinet doors hitting pipes, floating pillows).
  2. Material scale & sheen (tile joints realistic, wood grain direction right, no plastic over-gloss).
  3. Lighting balance (interior readable without blowing out windows, shadow-gap LEDs warm not neon).
  4. Real-world usability (door clearances, ergonomic desk/counter heights, child safety on stairs/railings).

---

## 7. Common Pitfalls & Battle-Tested Fixes

| Pitfall | Root Cause | Battle-Tested Fix |
| --- | --- | --- |
| **35–45 MB bloated `.glb` files** | Blender's default `export_image_format="AUTO"` re-encodes textures as uncompressed PNGs | Export with `export_image_format="JPEG", export_jpeg_quality=90` (~4× smaller, instant Three.js load). |
| **Procedural materials turn pure white in Three.js** | Blender's glTF exporter drops `ColorRamp` (`VALTORGB`), `Mix`, and `Hue/Sat` shader nodes feeding `Base Color` | Bake color-calibrated `Albedo`, `Roughness`, and `Normal` maps directly into PNGs via `generate_textures.py` so Blender uses direct `Image Texture → Principled BSDF` nodes that export 1:1 to glTF. |
| **Stretched textures on narrow walls/trims** | Default Blender cube UVs stretch textures across non-uniformly scaled boxes | Assign world-space box-projected UVs (`uv_scale` in meters) inside every `add_box_bounds()` helper. |
| **Stale 3D model after rebuild** | Browser caches `.glb` aggressively on localhost | Serve via `serve.py` which injects `Cache-Control: no-store, must-revalidate`. |
| **Unrealistic room proportions in screenshots** | Default 18–20 mm wide-angle architectural lenses exaggerate small rooms by 30%+ | Always judge proportions in the 1:1 Three.js walkthrough at `1.68 m` eye height and `Natural` FOV (`V` key) before approving layouts. |
| **Hardcoded Apple Metal crashes on NVIDIA/Linux/Windows** | Setting `prefs.compute_device_type = "METAL"` unconditionally | Auto-probe `("METAL", "OPTIX", "CUDA", "HIP", "ONEAPI")` and gracefully fall back to `CPU`. |

---

## 8. Room Specification Template

When starting a new room or apartment, create a `room_spec.md` before writing Blender geometry:

```markdown
# Room Specification — [Project / Room Name]

## 1. Hard Structural Envelope (Immovable)
- Interior footprint: `W = X.XXX m` (X axis) × `D = Y.YYY m` (Y axis)
- Finished ceiling height: `H = Z.ZZZ m`
- Slabs / soffits / structural beams: [exact X, Y, Z bounds in meters]
- Window openings: [sill height, head height, reveal depth, mullion grid]

## 2. Doorways & Clearances
- Entry door: position `[X0..X1]`, clear width `0.80 m`, height `2.04 m`, swings `[inward/outward, left/right hinge]`
- Minimum walkway clearance: `>= 0.90 m` around kitchen islands and beds

## 3. Fixed MEP & Plumbing Rough-Ins
- Water supply / drain centers: `(X, Y, Z)` in meters
- Concealed cistern / manifold / HVAC bulkhead bounds: `[X0..X1, Y0..Y1, Z0..Z1]`
- Electrical switches & outlets: wall, distance from corner, mounting height

## 4. Existing Finishes to Preserve
- Floor: [e.g., satin-oiled smoked oak parquet, 18.5 cm planks running along Y]
- Ceiling: [e.g., thermo-ayous slats / exposed precast concrete]
- Window sills / interior doors: [wood species & stain tone]

## 5. Design Brief & Material Palette
- Primary surfaces: [e.g., 30 mm brushed stainless steel, 8×8 cm glazed burgundy ceramic]
- Cabinetry: [e.g., handleless roasted walnut veneer]
- Soft furnishings: [e.g., muted smoky-burgundy wool-bouclé modular L-sofa]
```

---

## 9. License

MIT License — see [LICENSE](LICENSE). Feel free to fork, adapt the parametric scripts for your own LiDAR scans, and share improvements.
