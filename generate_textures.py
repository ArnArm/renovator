"""
Photo-Calibrated Seamless PBR Texture Generator for the 3-Level Loft
====================================================================
Generates seamless high-resolution Albedo, Roughness, and Normal maps calibrated
against white-balanced architectural reference photos so BOTH Cycles GPU
renders and the Three.js glTF browser walkthrough display consistent finishes.

Outputs in textures/:
  - oak_parquet_{col,rough,bump}.png     (2048x2048 -> 1.48 x 2.20 m; 8 x 18.5 cm planks along V/Y)
  - cognac_sill_{col,rough,bump}.png     (1024x1024 -> 1.20 x 0.60 m; warm oiled cognac grain along U/X)
  - door_wood_{col,rough,bump}.png       (1024x1024 -> 0.90 x 2.12 m; warmer-brown chestnut wood along V/Z)
  - bath_fluted_{col,rough,bump}.png     (2048x2048 -> 1.20 x 1.20 m; 60x120 vertical fluted travertine stone)
  - bath_smooth_{col,rough,bump}.png     (1024x1024 -> 1.20 x 1.20 m; matching smooth travertine stone)
  - bath_brown_tile_{col,rough,bump}.png (1024x1024 -> 1.20 x 1.20 m; 60x120 dark espresso-bronze matte tile)
  - bath_limewash_{col,rough,bump}.png   (1024x1024 -> 2.40 x 2.40 m; warm sand-greige limewash plaster)
  - texture_swatch_check.jpg             (visual contact sheet for side-by-side audit)
"""

import os
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TEX_DIR = os.path.join(BASE_DIR, "textures")
os.makedirs(TEX_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# Fast Tileable Value / FBM Noise Helpers (periodic in [0, 1) x [0, 1))
# ---------------------------------------------------------------------------
def tileable_noise(h, w, gh, gw, rng):
    """Bilinearly interpolated smooth periodic noise on a (gh x gw) lattice."""
    grid = rng.random((gh, gw), dtype=np.float32)
    ys = np.linspace(0, gh, h, endpoint=False, dtype=np.float32)
    xs = np.linspace(0, gw, w, endpoint=False, dtype=np.float32)
    y0 = np.floor(ys).astype(np.int32) % gh
    x0 = np.floor(xs).astype(np.int32) % gw
    y1 = (y0 + 1) % gh
    x1 = (x0 + 1) % gw
    fy = ys - np.floor(ys)
    fx = xs - np.floor(xs)
    # Quintic smoothstep for zero grid artifacts
    fy = fy * fy * fy * (fy * (fy * 6 - 15) + 10)
    fx = fx * fx * fx * (fx * (fx * 6 - 15) + 10)
    fy = fy[:, None]
    fx = fx[None, :]
    v00 = grid[y0[:, None], x0[None, :]]
    v10 = grid[y0[:, None], x1[None, :]]
    v01 = grid[y1[:, None], x0[None, :]]
    v11 = grid[y1[:, None], x1[None, :]]
    return (v00 * (1 - fx) + v10 * fx) * (1 - fy) + (v01 * (1 - fx) + v11 * fx) * fy


def tileable_fbm(h, w, base_gh, base_gw, octaves=4, persistence=0.52, seed=0):
    rng = np.random.default_rng(seed)
    acc = np.zeros((h, w), dtype=np.float32)
    amp = 1.0
    norm = 0.0
    for o in range(octaves):
        gh = max(2, min(h // 2, int(base_gh * (2 ** o))))
        gw = max(2, min(w // 2, int(base_gw * (2 ** o))))
        acc += amp * tileable_noise(h, w, gh, gw, rng)
        norm += amp
        amp *= persistence
    return acc / max(norm, 1e-6)


def save_normal_from_height(name, height_f32, strength=2.5):
    """Compute a tileable OpenGL tangent-space RGB normal map (+X right, +Y up, +Z out) from height."""
    # Periodic central differences (wraps seamlessly across texture borders!)
    gx = (np.roll(height_f32, -1, axis=1) - np.roll(height_f32, 1, axis=1)) * 0.5 * strength
    gy = (np.roll(height_f32, -1, axis=0) - np.roll(height_f32, 1, axis=0)) * 0.5 * strength
    # Note: image row 0 is top (V=1 in OpenGL/glTF), so +V is -row -> ny = +gy, nx = -gx
    nx = -gx
    ny = gy
    nz = np.ones_like(height_f32, dtype=np.float32)
    inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-8)
    rgb = np.stack([(nx * inv_len) * 0.5 + 0.5, (ny * inv_len) * 0.5 + 0.5, (nz * inv_len) * 0.5 + 0.5], axis=-1)
    save_rgb(name, rgb)


def save_rgb(name, arr_f32):
    arr = np.clip(arr_f32 * 255.0, 0, 255).astype(np.uint8)
    path = os.path.join(TEX_DIR, name)
    Image.fromarray(arr).save(path, optimize=True)
    return path


def save_gray(name, arr_f32):
    arr = np.clip(arr_f32 * 255.0, 0, 255).astype(np.uint8)
    path = os.path.join(TEX_DIR, name)
    Image.fromarray(arr).save(path, optimize=True)
    return path


def hex_rgb(h):
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4)], dtype=np.float32)


# ---------------------------------------------------------------------------
# 1. SMOKED BRUSHED OAK PARQUET (L3 Bedrooms + Hallway)
#    Calibrated from on-site floor finish reference photos
#    Key traits: neutral-cool smoked taupe-brown oak, 18.5 cm wide planks along V (Y),
#    rich dark cathedral grain arches, brushed fine pores, small knots, crisp V-bevels.
# ---------------------------------------------------------------------------
def build_oak_parquet():
    sz = 2048
    n_planks = 8  # 8 x 18.5 cm = 1.48 m width; V = 2.20 m length
    pw = sz // n_planks
    rng = np.random.default_rng(31201)

    col = np.zeros((sz, sz, 3), dtype=np.float32)
    rough = np.full((sz, sz), 0.48, dtype=np.float32)
    bump = np.full((sz, sz), 0.65, dtype=np.float32)

    # Slightly warmer, silkier satin-oiled smoked oak palette
    c_light = hex_rgb("#86705C")   # subtly warm brushed earlywood
    c_mid   = hex_rgb("#6B5644")   # primary warm-taupe oiled oak body
    c_dark  = hex_rgb("#49392C")   # smooth refined latewood rings
    c_pore  = hex_rgb("#34271D")   # soft filled fine wood pores
    c_bevel = hex_rgb("#2A1F17")   # subtle micro-bevel plank seam

    # Precompute tileable fine pore field along V (Y)
    fine_pores = tileable_fbm(sz, sz, base_gh=20, base_gw=240, octaves=3, persistence=0.55, seed=101)
    med_warp = tileable_fbm(sz, sz, base_gh=6, base_gw=24, octaves=4, persistence=0.52, seed=102)

    joint_fracs = [0.18, 0.64, 0.37, 0.83, 0.11, 0.54, 0.77, 0.29]

    for i in range(n_planks):
        x0 = i * pw
        x1 = (i + 1) * pw if i < n_planks - 1 else sz
        w_p = x1 - x0
        jy = int(joint_fracs[i] * sz)

        # Two boards vertically per plank column (wrapping seamlessly at top/bottom)
        # Assign each continuous board segment a consistent tone & grain pattern
        board_segs = [
            (0, jy, rng.uniform(-0.075, 0.065), rng.uniform(0.0, 10.0), rng.uniform(-0.35, 0.35), rng.uniform(6.5, 11.5)),
            (jy, sz, rng.uniform(-0.075, 0.065), rng.uniform(0.0, 10.0), rng.uniform(-0.35, 0.35), rng.uniform(6.5, 11.5)),
        ]

        # Make board wrapping across y=0/sz share the exact same board params so V tiles 100% seamlessly!
        # That means seg 0 (0..jy) and seg 1 (jy..sz) are the TWO halves of a board split at jy,
        # so wrap-around across y=0 has ZERO seam!
        # Wait: if we have 1 butt joint per column at jy, then y in [0, jy) continues from [jy, sz) ONLY if
        # there is a second joint OR if [0, jy) and [jy, sz) share tone across y=0!
        # Solution: 2 butt joints per column? Even cleaner: 1 continuous plank per 2.20 m column
        # with butt joint at jy (so top of [0, jy) wraps seamlessly into bottom of [jy, sz) -> wait no,
        # y=0 touches y=sz-1! So [0, jy) and [jy, sz) are DIFFERENT planks ONLY if y=0 has a joint OR
        # there are TWO joints jy1, jy2 where [0, jy1) and [jy2, sz) belong to the SAME plank!).
        jy1 = int(joint_fracs[i] * sz * 0.48 + sz * 0.04)
        jy2 = int(jy1 + sz * rng.uniform(0.46, 0.56)) % sz
        if jy2 < jy1:
            jy1, jy2 = jy2, jy1

        p_outer = (rng.uniform(-0.048, 0.048), rng.uniform(0, 20), rng.uniform(-0.45, 0.45), rng.uniform(4.2, 7.2), rng.uniform(0.32, 0.65))
        p_inner = (rng.uniform(-0.048, 0.048), rng.uniform(0, 20), rng.uniform(-0.45, 0.45), rng.uniform(4.2, 7.2), rng.uniform(0.32, 0.65))

        yy = np.linspace(0.0, 1.0, sz, endpoint=False, dtype=np.float32)[:, None]
        xx = np.linspace(-0.5, 0.5, w_p, dtype=np.float32)[None, :]

        # Periodic y-coord for smooth cathedral arches along plank
        def render_plank_field(params, y_mask):
            tone_shift, ph, cx_off, ring_freq, arch_scale = params
            # Use periodic sin/cos in Y so plank seamlessly wraps y=0 <-> y=1!
            y_per = np.sin(2.0 * np.pi * yy + ph) * 0.48 + np.cos(4.0 * np.pi * yy + ph * 1.7) * 0.12
            warp = (med_warp[:, x0:x1] - 0.5) * 0.24
            # Cathedral grain: elongated radial arches (authentic wide European oak planks!)
            dx = (xx - cx_off) * 1.9 + warp * 0.45
            dy = y_per * arch_scale
            r = np.sqrt(dx * dx + dy * dy * 0.35) + warp * 0.32
            rings = 0.5 + 0.5 * np.sin(r * ring_freq * 2.0 * np.pi)
            # Soft natural oak grain bands (subtle, not zebra-striped!)
            rings_sharp = np.power(np.clip(rings, 0, 1), 1.35)

            # Fine brushed vertical wood fibers
            pores = fine_pores[:, x0:x1]
            pore_mask = np.clip((pores - 0.54) * 3.4, 0.0, 1.0)

            # Base plank color mixing earlywood -> mid -> dark latewood (smoother satin look!)
            rs = rings_sharp[..., None]
            base = c_mid * (1.0 - rs * 0.24) + c_light * (rs * 0.24)
            base = base * (1.0 - (1.0 - rs) * 0.20) + c_dark * ((1.0 - rs) * 0.20)
            base = base * (1.0 - pore_mask[..., None] * 0.16) + c_pore * (pore_mask[..., None] * 0.16)

            # Subtle plank-to-plank warm oak tone variation
            shift_vec = np.array([1.0, 0.96, 0.91], dtype=np.float32) * (tone_shift * 0.72)
            base = np.clip(base + shift_vec, 0.04, 0.92)

            # Smooth satin oiled parquet sheen with minimal surface roughness contrast
            ray = np.clip((pores - 0.72) * 2.5, 0.0, 1.0)
            r_map = np.clip(0.35 + pore_mask * 0.08 + (1.0 - rings_sharp) * 0.03 - ray * 0.03, 0.28, 0.48)
            b_map = np.clip(0.68 + rings_sharp * 0.06 - pore_mask * 0.11, 0.45, 0.80)

            # Apply onto masked rows
            col[y_mask, x0:x1] = base[y_mask]
            rough[y_mask, x0:x1] = r_map[y_mask]
            bump[y_mask, x0:x1] = b_map[y_mask]

        m_inner = np.zeros(sz, dtype=bool)
        m_inner[jy1:jy2] = True
        render_plank_field(p_outer, ~m_inner)
        render_plank_field(p_inner, m_inner)

        # Add 1-2 realistic small dark oak knots per plank column (matches bed2/bed4!)
        for _ in range(rng.integers(1, 3)):
            ky = int(rng.integers(40, sz - 40))
            kx = int(x0 + rng.integers(int(w_p * 0.18), int(w_p * 0.82)))
            kr_x = rng.uniform(7.0, 13.0)
            kr_y = kr_x * rng.uniform(1.6, 2.5)
            y_lo, y_hi = max(0, int(ky - kr_y * 2)), min(sz, int(ky + kr_y * 2))
            x_lo, x_hi = max(x0 + 4, int(kx - kr_x * 2)), min(x1 - 4, int(kx + kr_x * 2))
            if y_hi > y_lo and x_hi > x_lo:
                gy, gx = np.mgrid[y_lo:y_hi, x_lo:x_hi]
                d = np.sqrt(((gx - kx) / kr_x) ** 2 + ((gy - ky) / kr_y) ** 2)
                km = np.clip(1.0 - d, 0.0, 1.0) ** 1.4
                col[y_lo:y_hi, x_lo:x_hi] = (
                    col[y_lo:y_hi, x_lo:x_hi] * (1.0 - km[..., None] * 0.38)
                    + c_pore * (km[..., None] * 0.38)
                )
                bump[y_lo:y_hi, x_lo:x_hi] = np.clip(bump[y_lo:y_hi, x_lo:x_hi] - km * 0.10, 0.35, 0.85)

        # Soft micro V-bevel along plank long edges (left/right edges of column)
        for dx_edge, w_fac in [(0, 0.58), (1, 0.32), (2, 0.12)]:
            col[:, x0 + dx_edge] = col[:, x0 + dx_edge] * (1 - w_fac) + c_bevel * w_fac
            col[:, x1 - 1 - dx_edge] = col[:, x1 - 1 - dx_edge] * (1 - w_fac) + c_bevel * w_fac
            bump[:, x0 + dx_edge] *= (1.0 - w_fac * 0.42)
            bump[:, x1 - 1 - dx_edge] *= (1.0 - w_fac * 0.42)
            rough[:, x0 + dx_edge] = np.clip(rough[:, x0 + dx_edge] + w_fac * 0.16, 0, 0.78)
            rough[:, x1 - 1 - dx_edge] = np.clip(rough[:, x1 - 1 - dx_edge] + w_fac * 0.16, 0, 0.78)

        # Butt end-joints at jy1 & jy2
        for jy_pos in (jy1, jy2):
            for dy_edge, w_fac in [(0, 0.55), (1, 0.25), (-1, 0.25)]:
                yy_idx = (jy_pos + dy_edge) % sz
                col[yy_idx, x0:x1] = col[yy_idx, x0:x1] * (1 - w_fac) + c_bevel * w_fac
                bump[yy_idx, x0:x1] *= (1.0 - w_fac * 0.40)
                rough[yy_idx, x0:x1] = np.clip(rough[yy_idx, x0:x1] + w_fac * 0.16, 0, 0.78)

    save_rgb("oak_parquet_col.png", col)
    save_gray("oak_parquet_rough.png", rough)
    save_normal_from_height("oak_parquet_norm.png", bump, strength=1.3)
    print("[TEX] oak_parquet_{col,rough,norm}.png")
    return col


# ---------------------------------------------------------------------------
# 2. WARM OILED COGNAC HARDWOOD WINDOWSILLS
#    Calibrated from on-site window sill finish reference photos
#    Key traits: rich warm amber-cognac/oiled cherry, fine straight + gentle
#    cathedral grain running horizontally along U (X), satin-oiled sheen (0.28).
# ---------------------------------------------------------------------------
def build_cognac_sill():
    sz = 1024
    c_light = hex_rgb("#8C4332")   # warm oiled cherry-mahogany highlight (deeper reddish-brown, not orange)
    c_mid   = hex_rgb("#6E2F23")   # rich dark roasted cherry wood body
    c_dark  = hex_rgb("#4B1D15")   # deep cherry-brown grain streaks
    c_pore  = hex_rgb("#32120D")   # fine dark oiled wood pores

    # Grain runs along U (horizontal X axis of windowsill)
    warp = tileable_fbm(sz, sz, base_gh=28, base_gw=4, octaves=4, persistence=0.52, seed=201)
    fine = tileable_fbm(sz, sz, base_gh=180, base_gw=12, octaves=3, persistence=0.55, seed=202)
    broad = tileable_fbm(sz, sz, base_gh=6, base_gw=3, octaves=3, persistence=0.5, seed=203)

    yy = np.linspace(0.0, 1.0, sz, endpoint=False, dtype=np.float32)[:, None]
    xx = np.linspace(0.0, 1.0, sz, endpoint=False, dtype=np.float32)[None, :]

    # Straight fine-grain oiled hardwood (matches real cognac windowsill in bed1/bed2!)
    phase = yy * 34.0 + (warp - 0.5) * 1.65 + np.sin(2.0 * np.pi * xx) * 0.25
    rings = 0.5 + 0.5 * np.sin(phase * 2.0 * np.pi)
    rings_s = np.power(rings, 1.25)

    pores = np.clip((fine - 0.52) * 3.0, 0.0, 1.0)
    # Subtle warm oiled finish variation with silky linear wood fibers
    rs = rings_s[..., None]
    col = c_mid * (1.0 - rs * 0.20) + c_light * (rs * 0.20)
    col = col * (1.0 - (1.0 - rs) * 0.20) + c_dark * ((1.0 - rs) * 0.20)
    col = col * (1.0 - pores[..., None] * 0.22) + c_pore * (pores[..., None] * 0.22)
    col = np.clip(col * (0.95 + broad[..., None] * 0.10), 0.05, 0.95)

    rough = np.clip(0.26 + pores * 0.10 + (1.0 - rings_s) * 0.04, 0.20, 0.42)
    bump = np.clip(0.65 + rings_s * 0.10 - pores * 0.18, 0.30, 0.85)

    save_rgb("cognac_sill_col.png", col)
    save_gray("cognac_sill_rough.png", rough)
    save_normal_from_height("cognac_sill_norm.png", bump, strength=1.4)
    print("[TEX] cognac_sill_{col,rough,norm}.png")
    return col


# ---------------------------------------------------------------------------
# 3. INTERIOR WARM ROASTED-CHESTNUT WOOD DOORS (slightly browner than sills!)
#    Design note: Interior doors matched to warm golden-amber veneer.
# ---------------------------------------------------------------------------
def _build_loft_amber_veneer(prefix, seed_offset=0):
    """
    Photo-calibrated real loft door veneer (IMG_6096/6097/6098):
    Rich warm golden-caramel / amber quarter-sawn satin veneer with organic
    fine straight fibers (zero periodic striping), unified across all interior
    doors, kitchen cabinetry, island, and built-in wardrobes.
    """
    sz = 1024
    c_light = hex_rgb("#9C5A21")
    c_mid   = hex_rgb("#824717")
    c_dark  = hex_rgb("#5E300D")
    c_pore  = hex_rgb("#401E07")

    # Organic straight vertical veneer grain (anisotropic multi-octave FBM, no periodic sine bars!)
    bands   = tileable_fbm(sz, sz, base_gh=1, base_gw=7,   octaves=3, persistence=0.50, seed=304 + seed_offset)
    streaks = tileable_fbm(sz, sz, base_gh=3, base_gw=48,  octaves=4, persistence=0.55, seed=301 + seed_offset)
    fibers  = tileable_fbm(sz, sz, base_gh=7, base_gw=180, octaves=4, persistence=0.58, seed=302 + seed_offset)
    micro   = tileable_fbm(sz, sz, base_gh=22, base_gw=320, octaves=3, persistence=0.55, seed=303 + seed_offset)

    # Organic fine straight fibers and delicate open veneer micro-pores
    hi_f  = np.clip((streaks * 0.55 + fibers * 0.45 - 0.48) * 2.2, 0.0, 1.0)
    dk_f  = np.clip((0.52 - (streaks * 0.55 + fibers * 0.45)) * 2.2, 0.0, 1.0)
    pores = np.clip((0.37 - micro) * 3.8, 0.0, 1.0) ** 1.35

    col = np.broadcast_to(c_mid, (sz, sz, 3)).copy()
    # Soft vertical sliced-veneer book-matched tonal ribbons (±7% like IMG_6097/6098)
    col = col * (0.93 + bands[..., None] * 0.14)
    col = col * (1.0 - hi_f[..., None] * 0.34) + c_light * (hi_f[..., None] * 0.34)
    col = col * (1.0 - dk_f[..., None] * 0.34) + c_dark * (dk_f[..., None] * 0.34)
    col = col * (1.0 - pores[..., None] * 0.24) + c_pore * (pores[..., None] * 0.24)
    col = np.clip(col, 0.04, 0.92)

    # Smooth silky satin lacquer finish matching IMG_6096/6097 specular reflection
    rough = np.clip(0.30 + pores * 0.13 + dk_f * 0.04, 0.24, 0.45)
    bump  = np.clip(0.62 + (fibers - 0.5) * 0.10 - pores * 0.16, 0.32, 0.80)

    save_rgb(f"{prefix}_col.png", col)
    save_gray(f"{prefix}_rough.png", rough)
    save_normal_from_height(f"{prefix}_norm.png", bump, strength=0.90)
    print(f"[TEX] {prefix}_{{col,rough,norm}}.png")
    return col


def build_door_wood():
    return _build_loft_amber_veneer("door_wood", seed_offset=0)


# ---------------------------------------------------------------------------
# 4 & 5. L3 BATHROOM VERTICAL FLUTED & SMOOTH MOTTLED TRAVERTINE-CONCRETE TILES
#    Photo refs: IMG_5501_upright.jpg + bath3_tub + bath5_shower
#    60x120 cm rectified stone tiles; world span 1.20 x 1.20 m (2 tiles across U, 1 tall V).
#    Fluted version: 80 crisp vertical flutes across 1.20 m (= 1.50 cm flute pitch!).
# ---------------------------------------------------------------------------
def build_bath_stone_tiles():
    sz = 2048
    # White-balanced mottled warm-grey travertine-concrete stone palette (calibrated to IMG_5501!)
    c_hi    = hex_rgb("#C4BCB0")
    c_mid   = hex_rgb("#AAA093")
    c_vein  = hex_rgb("#847A6C")
    c_dark  = hex_rgb("#665D51")
    c_grout = hex_rgb("#797166")

    # Organic cloudy travertine/concrete stone base (seamless 1.20 x 1.20 m)
    cloud1 = tileable_fbm(sz, sz, base_gh=5, base_gw=5, octaves=5, persistence=0.56, seed=401)
    cloud2 = tileable_fbm(sz, sz, base_gh=12, base_gw=10, octaves=4, persistence=0.58, seed=402)
    speck  = tileable_fbm(sz, sz, base_gh=64, base_gw=64, octaves=3, persistence=0.60, seed=403)
    # Travertine horizontal/organic mineral streaks
    streak = tileable_fbm(sz, sz, base_gh=18, base_gw=5, octaves=4, persistence=0.54, seed=404)

    mottle = np.clip(cloud1 * 0.48 + cloud2 * 0.32 + streak * 0.20, 0.0, 1.0)
    # Enhance realistic weathered travertine/concrete mineral blotches visible in IMG_5501!
    dark_patch = np.clip((0.48 - mottle) * 3.0, 0.0, 1.0)
    light_patch = np.clip((mottle - 0.51) * 2.6, 0.0, 1.0)
    pinhole = np.clip((speck - 0.74) * 4.8, 0.0, 1.0)

    stone_col = np.broadcast_to(c_mid, (sz, sz, 3)).copy()
    stone_col = stone_col * (1.0 - light_patch[..., None] * 0.72) + c_hi * (light_patch[..., None] * 0.72)
    stone_col = stone_col * (1.0 - dark_patch[..., None] * 0.80) + c_vein * (dark_patch[..., None] * 0.80)
    stone_col = stone_col * (1.0 - pinhole[..., None] * 0.52) + c_dark * (pinhole[..., None] * 0.52)

    # Slight tile-to-tile tone offset between left 60 cm tile and right 60 cm tile
    half = sz // 2
    stone_col[:, half:] = np.clip(stone_col[:, half:] * 0.985, 0.0, 1.0)

    # Rectified hair-thin grout lines (60 cm vertical at 0 & half, 120 cm horizontal at 0)
    grout_mask = np.zeros((sz, sz), dtype=np.float32)
    for gx in (0, 1, half, half + 1):
        grout_mask[:, gx] = 0.85
    for gy in (0, 1, 2):
        grout_mask[gy, :] = 0.85

    # --- A) SMOOTH STONE TILE (1024x1024 for bathtub apron & shower niche interior) ---
    sm_col = stone_col * (1.0 - grout_mask[..., None] * 0.72) + c_grout * (grout_mask[..., None] * 0.72)
    sm_rough = np.clip(0.46 + dark_patch * 0.14 + pinhole * 0.18 + grout_mask * 0.35, 0.34, 0.88)
    sm_bump = np.clip(0.68 + light_patch * 0.08 - pinhole * 0.25 - grout_mask * 0.45, 0.15, 0.88)

    def save_down2(name, arr):
        im = Image.fromarray(np.clip(arr * 255, 0, 255).astype(np.uint8)).resize((1024, 1024), Image.LANCZOS)
        im.save(os.path.join(TEX_DIR, name), optimize=True)

    save_down2("bath_smooth_col.png", sm_col)
    save_down2("bath_smooth_rough.png", sm_rough)
    sm_bump_1k = np.array(Image.fromarray(np.clip(sm_bump * 255, 0, 255).astype(np.uint8)).resize((1024, 1024), Image.LANCZOS), dtype=np.float32) / 255.0
    save_normal_from_height("bath_smooth_norm.png", sm_bump_1k, strength=2.2)
    print("[TEX] bath_smooth_{col,rough,norm}.png")

    # --- B) VERTICAL FLUTED / RIBBED STONE TILE (2048x2048, 80 flutes per 1.20 m = 1.5 cm pitch!) ---
    n_flutes = 80
    xx = np.linspace(0.0, n_flutes, sz, endpoint=False, dtype=np.float32)
    # Crisp scalloped fluted profile: flat/slightly rounded ridges separated by deep narrow grooves
    # Exact match to IMG_5501 ribbed porcelain tile!
    u_local = xx - np.floor(xx)  # [0, 1) within each flute
    # Rounded ridge peak + crisp recessed valley
    flute_h = np.power(np.sin(np.pi * u_local), 0.58)
    flute_h_2d = flute_h[None, :]

    # Ambient occlusion darkening inside flute valleys (makes ribs read super cleanly even at medium distance!)
    ao = 0.78 + 0.26 * flute_h_2d
    fl_col = np.clip(stone_col * ao[..., None], 0.0, 0.96)
    fl_col = fl_col * (1.0 - grout_mask[..., None] * 0.72) + c_grout * (grout_mask[..., None] * 0.72)

    fl_rough = np.clip(0.44 + (1.0 - flute_h_2d) * 0.22 + dark_patch * 0.12 + grout_mask * 0.30, 0.35, 0.88)
    fl_bump = np.clip(0.18 + flute_h_2d * 0.74 - pinhole * 0.10 - grout_mask * 0.20, 0.02, 0.98)

    save_rgb("bath_fluted_col.png", fl_col)
    save_gray("bath_fluted_rough.png", fl_rough)
    save_normal_from_height("bath_fluted_norm.png", fl_bump, strength=6.5)
    print("[TEX] bath_fluted_{col,rough,norm}.png")
    return fl_col, sm_col


# ---------------------------------------------------------------------------
# 6. L3 BATHROOM LARGE-FORMAT DARK ESPRESSO-BRONZE MATTE FLOOR TILES
#    Photo refs: IMG_5501_upright.jpg + bath1 + bath3_tub + bath5_shower
#    World tile: 1.20 x 1.20 m -> 2 large 120x60 cm tiles (grout at 60 cm along V, 120 cm along U)
# ---------------------------------------------------------------------------
def build_bath_brown_tile():
    sz = 1024
    # White-balanced deep dark roasted espresso-bronze porcelain (exact IMG_5501 & Photo 1!)
    c_hi    = hex_rgb("#473222")   # subtle warm bronze mineral sheen
    c_mid   = hex_rgb("#382619")   # primary dark espresso-chocolate tile
    c_dark  = hex_rgb("#2B1C12")   # deeper cocoa-umber mineral variation
    c_grout = hex_rgb("#1E140C")   # thin rectified matching dark brown grout

    c1 = tileable_fbm(sz, sz, base_gh=5, base_gw=5, octaves=4, persistence=0.55, seed=501)
    c2 = tileable_fbm(sz, sz, base_gh=16, base_gw=16, octaves=4, persistence=0.58, seed=502)
    fine = tileable_fbm(sz, sz, base_gh=48, base_gw=48, octaves=3, persistence=0.55, seed=503)

    mix = np.clip(c1 * 0.58 + c2 * 0.30 + fine * 0.12, 0.0, 1.0)
    hi_m = np.clip((mix - 0.52) * 2.2, 0.0, 1.0)
    lo_m = np.clip((0.48 - mix) * 2.2, 0.0, 1.0)

    col = np.broadcast_to(c_mid, (sz, sz, 3)).copy()
    col = col * (1.0 - hi_m[..., None] * 0.55) + c_hi * (hi_m[..., None] * 0.55)
    col = col * (1.0 - lo_m[..., None] * 0.55) + c_dark * (lo_m[..., None] * 0.55)

    # 60x60 or 60x120 rectified tile layout (IMG_5501 shows 60x120 / 60x60 grid -> use 60x120 with subtle 60 cm step)
    half = sz // 2
    col[half:, :] = np.clip(col[half:, :] * 0.96, 0.0, 1.0)
    grout = np.zeros((sz, sz), dtype=np.float32)
    for g in (0, 1, half, half + 1):
        grout[g, :] = 0.90
    for g in (0, 1):
        grout[:, g] = 0.90

    col = col * (1.0 - grout[..., None] * 0.80) + c_grout * (grout[..., None] * 0.80)
    rough = np.clip(0.38 + lo_m * 0.10 + (fine - 0.5) * 0.08 + grout * 0.42, 0.30, 0.88)
    bump = np.clip(0.68 + (fine - 0.5) * 0.10 - grout * 0.48, 0.15, 0.85)

    save_rgb("bath_brown_tile_col.png", col)
    save_gray("bath_brown_tile_rough.png", rough)
    save_normal_from_height("bath_brown_tile_norm.png", bump, strength=2.2)
    print("[TEX] bath_brown_tile_{col,rough,norm}.png")
    return col


# ---------------------------------------------------------------------------
# 7. L3 BATHROOM STAIRWELL WALL W2 WARM SAND-GREIGE LIMEWASH / MICROCEMENT
#    Calibrated from on-site bathroom tile reference photos
#    Cloudy organic trowel-worked mineral plaster in warm beige-sand (#D7C9B6)
# ---------------------------------------------------------------------------
def build_bath_limewash():
    sz = 1024
    c_hi  = hex_rgb("#DDD0C0")
    c_mid = hex_rgb("#C4B29D")
    c_lo  = hex_rgb("#A38E77")

    # Multi-scale organic trowel sweeps & cloudy limewash blooms (matches Photo 1 & Photo 2!)
    sw1 = tileable_fbm(sz, sz, base_gh=4, base_gw=4, octaves=5, persistence=0.60, seed=601)
    sw2 = tileable_fbm(sz, sz, base_gh=10, base_gw=8, octaves=4, persistence=0.62, seed=602)
    grain = tileable_fbm(sz, sz, base_gh=64, base_gw=64, octaves=3, persistence=0.58, seed=603)

    m = np.clip(sw1 * 0.55 + sw2 * 0.35 + grain * 0.10, 0.0, 1.0)
    hi_m = np.clip((m - 0.50) * 2.5, 0.0, 1.0)
    lo_m = np.clip((0.50 - m) * 2.5, 0.0, 1.0)

    col = np.broadcast_to(c_mid, (sz, sz, 3)).copy()
    col = col * (1.0 - hi_m[..., None] * 0.80) + c_hi * (hi_m[..., None] * 0.80)
    col = col * (1.0 - lo_m[..., None] * 0.80) + c_lo * (lo_m[..., None] * 0.80)

    rough = np.clip(0.72 + lo_m * 0.12 + (grain - 0.5) * 0.09, 0.60, 0.88)
    bump = np.clip(0.55 + (sw2 - 0.5) * 0.28 + (grain - 0.5) * 0.20, 0.15, 0.88)

    save_rgb("bath_limewash_col.png", col)
    save_gray("bath_limewash_rough.png", rough)
    save_normal_from_height("bath_limewash_norm.png", bump, strength=2.4)
    print("[TEX] bath_limewash_{col,rough,norm}.png")
    return col


# ---------------------------------------------------------------------------
# 8. L1 LIVING ROOM CEILING — THERMO-AYOUS ("AYOS", doremus.lt) 8-STRIP ATLAS
#    Calibrated from thermo-ayous ceiling board reference photos
#    8 distinct knot-free horizontal board strips stacked along V (256 px each)
#    with authentic silky straight Thermo-Ayous ribbon grain & caramel-chestnut tones!
# ---------------------------------------------------------------------------
def build_ayous_wood():
    H, W = 2048, 2048
    n_strips = 8
    sh = H // n_strips  # 256 px per board strip

    # Calibrated directly against neutral daylight zones of user's doremus.lt AYOS reference photo
    # (target rendered Cycles AgX tone: #845336 in shade .. #9B6744 in lit zones, cohesive caramel-chestnut!)
    strip_hexes = [
        "#73482C",  # rich roasted Thermo-Ayous chestnut
        "#7E5134",  # primary balanced AYOS caramel-brown
        "#794D31",  # warm toasted Ayous
        "#855739",  # slightly lighter honey-caramel board
        "#6E4429",  # deeper roasted walnut-Ayous
        "#7B4F32",  # balanced mid caramel-chestnut
        "#754A2E",  # warm cinnamon-brown Ayous
        "#885A3B",  # subtle golden-caramel accent board
    ]

    col = np.zeros((H, W, 3), dtype=np.float32)
    rough = np.zeros((H, W), dtype=np.float32)
    bump = np.zeros((H, W), dtype=np.float32)

    u = np.linspace(0.0, 1.0, W, endpoint=False, dtype=np.float32)
    v_strip = np.linspace(0.0, 1.0, sh, endpoint=False, dtype=np.float32)
    UU, VV = np.meshgrid(u, v_strip)

    for s in range(n_strips):
        r0, r1 = s * sh, (s + 1) * sh
        base = hex_rgb(strip_hexes[s])
        dark_pore = np.clip(base * np.array([0.60, 0.55, 0.50], dtype=np.float32), 0.0, 1.0)
        light_ribbon = np.clip(base * np.array([1.11, 1.11, 1.10], dtype=np.float32), 0.0, 1.0)

        # Gentle longitudinal tonal drift along plank length (tileable in U!)
        drift = tileable_fbm(sh, W, base_gh=2, base_gw=3, octaves=3, persistence=0.5, seed=800 + s * 11)
        # Signature silky straight Thermo-Ayous interlocked ribbon bands (very low vertical freq, stretched horizontally!)
        wobble = tileable_fbm(sh, W, base_gh=4, base_gw=2, octaves=3, persistence=0.5, seed=810 + s * 11)
        ribbon_freq = 5.0 + (s % 3) * 1.5
        ribbon = 0.5 + 0.5 * np.sin((VV * ribbon_freq + wobble * 0.65 + s * 0.37) * 2.0 * np.pi)
        # Fine straight wood fibers & subtle elongated vascular pores (knot-free!)
        fibers = tileable_fbm(sh, W, base_gh=28, base_gw=4, octaves=4, persistence=0.58, seed=820 + s * 11)
        pores = tileable_fbm(sh, W, base_gh=96, base_gw=12, octaves=3, persistence=0.62, seed=830 + s * 11)
        pore_mask = np.clip((0.36 - pores) * 4.0, 0.0, 1.0) ** 1.4

        # Combine into authentic warm knotless Thermo-Ayous albedo
        c_s = np.broadcast_to(base, (sh, W, 3)).copy()
        c_s = c_s * (0.94 + drift[..., None] * 0.12)
        c_s = c_s * (1.0 - ribbon[..., None] * 0.18) + light_ribbon * (ribbon[..., None] * 0.18)
        c_s = c_s * (0.95 + fibers[..., None] * 0.10)
        c_s = c_s * (1.0 - pore_mask[..., None] * 0.42) + dark_pore * (pore_mask[..., None] * 0.42)

        # Natural satin-matte oiled thermo-wood roughness (slight sheen variation across ribbon bands)
        r_s = np.clip(0.45 + (1.0 - ribbon) * 0.08 + pore_mask * 0.16 + (fibers - 0.5) * 0.06, 0.36, 0.72)
        # Fine silky wood-fiber & micro-pore height map
        b_s = np.clip(0.62 + (fibers - 0.5) * 0.16 - pore_mask * 0.34, 0.15, 0.88)

        col[r0:r1] = np.clip(c_s, 0.0, 1.0)
        rough[r0:r1] = r_s
        bump[r0:r1] = b_s

    save_rgb("ayous_wood_col.png", col)
    save_gray("ayous_wood_rough.png", rough)
    save_normal_from_height("ayous_wood_norm.png", bump, strength=1.5)
    print("[TEX] ayous_wood_{col,rough,norm}.png")
    return col


# ---------------------------------------------------------------------------
# 9. L1 & L2 MEZZANINE FLOOR — SEAMLESS WARM MINERAL GREY MICROCEMENT (2048x2048)
#    Architectural concrete-stone grey (NCS S 2502-Y / S 3002-Y family) tuned to
#    harmonize with warm Thermo-Ayous ceiling, warm ivory walls & black steel stairs.
#    Domain-warped curved trowel sweeps, subtle mineral mottling & satin-matte sealer.
# ---------------------------------------------------------------------------
def build_microcement_grey():
    sz = 2048
    # Balanced architectural stone-grey (NCS S 3502-Y / Topciment "Gris Piedra / Concrete Medium-Light")
    # Clean neutral mineral pigment with ultra-subtle 3-pt warmth so warm Ayous ceiling bounce keeps it
    # pure refined architectural grey (never blue/cold, never beige/putty!).
    c_mid = hex_rgb("#7F7E7B")  # Core architectural concrete stone grey
    c_hi  = hex_rgb("#989793")  # Lighter mineral quartz trowel cloud
    c_lo  = hex_rgb("#62615E")  # Deeper hand-burnished steel-trowel pass

    # Domain-warp coordinates for realistic curved hand-trowel arcs (100% tileable!)
    wx = tileable_fbm(sz, sz, base_gh=3, base_gw=3, octaves=3, persistence=0.55, seed=901) - 0.5
    wy = tileable_fbm(sz, sz, base_gh=3, base_gw=3, octaves=3, persistence=0.55, seed=902) - 0.5

    base_sw1 = tileable_fbm(sz, sz, base_gh=3, base_gw=4, octaves=4, persistence=0.58, seed=903)
    base_sw2 = tileable_fbm(sz, sz, base_gh=7, base_gw=6, octaves=4, persistence=0.62, seed=904)
    base_arc = tileable_fbm(sz, sz, base_gh=11, base_gw=9, octaves=3, persistence=0.60, seed=906)
    grain    = tileable_fbm(sz, sz, base_gh=96, base_gw=96, octaves=3, persistence=0.58, seed=905)

    # Advect trowel clouds smoothly with periodic wrap
    yy, xx = np.mgrid[0:sz, 0:sz]
    sx = (xx + np.round(wx * 260).astype(np.int32)) % sz
    sy = (yy + np.round(wy * 260).astype(np.int32)) % sz
    sw1 = base_sw1[sy, sx]

    sx2 = (xx + np.round(wx * 150).astype(np.int32)) % sz
    sy2 = (yy + np.round(wy * 150).astype(np.int32)) % sz
    sw2 = base_sw2[sy2, sx2]
    arc = base_arc[sy2, sx2]

    # Distinct organic steel-trowel burnish arcs & mineral cloud edges
    trowel_band = np.abs(arc - 0.50)
    burnish = np.clip((0.16 - trowel_band) * 4.8, 0.0, 1.0) * 0.55

    m = np.clip(sw1 * 0.50 + sw2 * 0.36 + grain * 0.14 - burnish * 0.16, 0.0, 1.0)
    hi_m = np.clip((m - 0.48) * 2.5, 0.0, 1.0)
    lo_m = np.clip((0.52 - m) * 2.5, 0.0, 1.0)

    col = np.broadcast_to(c_mid, (sz, sz, 3)).copy()
    col = col * (1.0 - hi_m[..., None] * 0.88) + c_hi * (hi_m[..., None] * 0.88)
    col = col * (1.0 - lo_m[..., None] * 0.90) + c_lo * (lo_m[..., None] * 0.90)
    # Fine quartz mineral cement speckle
    col = np.clip(col * (0.965 + grain[..., None] * 0.07), 0.0, 1.0)

    # Polyurethane matte-satin floor sealer: burnished trowel arcs smoother (0.30), matte mineral clouds drier (0.50)
    rough = np.clip(0.41 + hi_m * 0.09 - lo_m * 0.06 - burnish * 0.09 + (grain - 0.5) * 0.06, 0.28, 0.54)
    # Organic hand-trowel relief (flat underfoot, catches subtle grazing daylight from the 4.4 m window)
    bump = np.clip(0.54 + (sw2 - 0.5) * 0.28 - burnish * 0.20 + (grain - 0.5) * 0.16, 0.16, 0.88)

    save_rgb("microcement_grey_col.png", col)
    save_gray("microcement_grey_rough.png", rough)
    save_normal_from_height("microcement_grey_norm.png", bump, strength=1.8)
    print("[TEX] microcement_grey_{col,rough,norm}.png")
    return col


# ---------------------------------------------------------------------------
# 10. HONED VERDE ALPI MARBLE (1024x1024) — 1A WC Countertop & Living Accent
#     Matches flush_wall_v2 deep alpine forest-green serpentine + pale-sage/white veining!
# ---------------------------------------------------------------------------
def build_verde_alpi():
    sz = 1024
    c_deep = hex_rgb("#0E2018")
    c_mid  = hex_rgb("#1B382B")
    c_sage = hex_rgb("#4A6B5A")
    c_vein = hex_rgb("#DCE3DC")

    wx = tileable_fbm(sz, sz, base_gh=3, base_gw=3, octaves=4, persistence=0.58, seed=1001) - 0.5
    wy = tileable_fbm(sz, sz, base_gh=3, base_gw=3, octaves=4, persistence=0.58, seed=1002) - 0.5
    yy, xx = np.mgrid[0:sz, 0:sz]
    sx = (xx + np.round(wx * 210).astype(np.int32)) % sz
    sy = (yy + np.round(wy * 210).astype(np.int32)) % sz

    base_n = tileable_fbm(sz, sz, base_gh=4, base_gw=4, octaves=5, persistence=0.62, seed=1003)[sy, sx]
    v1_raw = tileable_fbm(sz, sz, base_gh=5, base_gw=3, octaves=5, persistence=0.60, seed=1004)[sy, sx]
    v2_raw = tileable_fbm(sz, sz, base_gh=10, base_gw=8, octaves=4, persistence=0.62, seed=1005)[sy, sx]

    # Smooth continuous brecciated calcite & pale sage veins (zero contour banding!)
    vein1 = np.exp(-((v1_raw - 0.50) / 0.022) ** 2) * 0.82
    vein2 = np.exp(-((v2_raw - 0.48) / 0.015) ** 2) * 0.62
    sage_m = np.clip((base_n - 0.52) * 2.2, 0.0, 1.0)
    deep_m = np.clip((0.48 - base_n) * 2.2, 0.0, 1.0)

    col = np.broadcast_to(c_mid, (sz, sz, 3)).copy()
    col = col * (1.0 - deep_m[..., None] * 0.72) + c_deep * (deep_m[..., None] * 0.72)
    col = col * (1.0 - sage_m[..., None] * 0.48) + c_sage * (sage_m[..., None] * 0.48)
    v_tot = np.clip(vein1 + vein2, 0.0, 0.88)
    col = col * (1.0 - v_tot[..., None]) + c_vein * v_tot[..., None]

    rough = np.clip(0.24 + sage_m * 0.06 + v_tot * 0.04, 0.18, 0.40)
    bump = np.clip(0.54 - v_tot * 0.08 + (base_n - 0.5) * 0.06, 0.30, 0.78)

    save_rgb("verde_alpi_col.png", col)
    save_gray("verde_alpi_rough.png", rough)
    save_normal_from_height("verde_alpi_norm.png", bump, strength=1.2)
    print("[TEX] verde_alpi_{col,rough,norm}.png")
    return col


# ---------------------------------------------------------------------------
# 11. KENDO LIGHT WARM LIMESTONE / TRAVERTINE (1024x1024)
#     1A WC walls (flush_wall_v2), Kitchen stone backsplash/counter, Coffee table!
# ---------------------------------------------------------------------------
def build_kendo_stone():
    sz = 1024
    c_mid = hex_rgb("#DDD4C5")
    c_hi  = hex_rgb("#E8E1D5")
    c_lo  = hex_rgb("#C4B9A6")

    wx = tileable_fbm(sz, sz, base_gh=3, base_gw=3, octaves=3, persistence=0.52, seed=1101) - 0.5
    wy = tileable_fbm(sz, sz, base_gh=3, base_gw=3, octaves=3, persistence=0.52, seed=1102) - 0.5
    yy, xx = np.mgrid[0:sz, 0:sz]
    sx = (xx + np.round(wx * 120).astype(np.int32)) % sz
    sy = (yy + np.round(wy * 120).astype(np.int32)) % sz

    cloud = tileable_fbm(sz, sz, base_gh=5, base_gw=5, octaves=5, persistence=0.60, seed=1103)[sy, sx]
    foss  = tileable_fbm(sz, sz, base_gh=18, base_gw=18, octaves=4, persistence=0.62, seed=1104)
    grain = tileable_fbm(sz, sz, base_gh=64, base_gw=64, octaves=3, persistence=0.55, seed=1105)

    m = np.clip(cloud * 0.58 + foss * 0.28 + grain * 0.14, 0.0, 1.0)
    hi_m = np.clip((m - 0.52) * 2.4, 0.0, 1.0)
    lo_m = np.clip((0.48 - m) * 2.4, 0.0, 1.0)

    col = np.broadcast_to(c_mid, (sz, sz, 3)).copy()
    col = col * (1.0 - hi_m[..., None] * 0.72) + c_hi * (hi_m[..., None] * 0.72)
    col = col * (1.0 - lo_m[..., None] * 0.65) + c_lo * (lo_m[..., None] * 0.65)

    rough = np.clip(0.56 + lo_m * 0.14 + (grain - 0.5) * 0.08, 0.42, 0.76)
    bump = np.clip(0.56 + (foss - 0.5) * 0.22 + (grain - 0.5) * 0.14, 0.20, 0.85)

    save_rgb("kendo_stone_col.png", col)
    save_gray("kendo_stone_rough.png", rough)
    save_normal_from_height("kendo_stone_norm.png", bump, strength=1.5)
    print("[TEX] kendo_stone_{col,rough,norm}.png")
    return col


# ---------------------------------------------------------------------------
# 11b. HONED ARCHITECTURAL GREY STONE (1024x1024)
#      Kitchen L-countertop, 3-sided backsplash & freestanding island waterfall
#      Harmonizes directly with brushed stainless steel Bosch fridge & microcement
# ---------------------------------------------------------------------------
def build_kitchen_grey_stone():
    sz = 1024
    c_mid  = hex_rgb("#82878C")
    c_hi   = hex_rgb("#9BA0A5")
    c_lo   = hex_rgb("#656A6F")
    c_vein = hex_rgb("#B6BAC0")

    wx = tileable_fbm(sz, sz, base_gh=3, base_gw=3, octaves=3, persistence=0.52, seed=1161) - 0.5
    wy = tileable_fbm(sz, sz, base_gh=3, base_gw=3, octaves=3, persistence=0.52, seed=1162) - 0.5
    yy, xx = np.mgrid[0:sz, 0:sz]
    sx = (xx + np.round(wx * 135).astype(np.int32)) % sz
    sy = (yy + np.round(wy * 135).astype(np.int32)) % sz

    cloud = tileable_fbm(sz, sz, base_gh=5, base_gw=5, octaves=5, persistence=0.60, seed=1163)[sy, sx]
    mineral = tileable_fbm(sz, sz, base_gh=18, base_gw=18, octaves=4, persistence=0.62, seed=1164)
    grain = tileable_fbm(sz, sz, base_gh=64, base_gw=64, octaves=3, persistence=0.55, seed=1165)

    # Subtle diagonal Pietra-Grey mineral hairline veining
    v_field = tileable_fbm(sz, sz, base_gh=4, base_gw=4, octaves=4, persistence=0.55, seed=1166)
    diag = (xx / sz * 1.0 + yy / sz * 0.5 + (v_field - 0.5) * 0.72) * 2.0 * np.pi
    vein = np.clip(1.0 - np.abs(np.sin(diag)) * 18.0, 0.0, 1.0) ** 2.2 * 0.28

    m = np.clip(cloud * 0.56 + mineral * 0.30 + grain * 0.14, 0.0, 1.0)
    hi_m = np.clip((m - 0.52) * 2.3, 0.0, 1.0)
    lo_m = np.clip((0.48 - m) * 2.3, 0.0, 1.0)

    col = np.broadcast_to(c_mid, (sz, sz, 3)).copy()
    col = col * (1.0 - hi_m[..., None] * 0.70) + c_hi * (hi_m[..., None] * 0.70)
    col = col * (1.0 - lo_m[..., None] * 0.65) + c_lo * (lo_m[..., None] * 0.65)
    col = col * (1.0 - vein[..., None]) + c_vein * vein[..., None]

    rough = np.clip(0.46 + lo_m * 0.12 + (grain - 0.5) * 0.07 - vein * 0.08, 0.34, 0.66)
    bump = np.clip(0.55 + (mineral - 0.5) * 0.20 + (grain - 0.5) * 0.14, 0.22, 0.85)

    save_rgb("kitchen_grey_stone_col.png", col)
    save_gray("kitchen_grey_stone_rough.png", rough)
    save_normal_from_height("kitchen_grey_stone_norm.png", bump, strength=1.4)
    print("[TEX] kitchen_grey_stone_{col,rough,norm}.png")
    return col


# ---------------------------------------------------------------------------
# 12. WARM OATMEAL BOUCLE TEXTILE (1024x1024)
#     L1 L-Sofa, L2 Lounge Loveseat, Bar Stools, Master Headboard & Soft Rugs
# ---------------------------------------------------------------------------
def build_boucle_oatmeal():
    sz = 1024
    c_mid = hex_rgb("#DDD5C8")
    c_hi  = hex_rgb("#ECE6DC")
    c_lo  = hex_rgb("#BFB4A3")

    # Fine looped bouclé nub texture + subtle woven warp/weft
    y = np.linspace(0, 1, sz, endpoint=False, dtype=np.float32)
    x = np.linspace(0, 1, sz, endpoint=False, dtype=np.float32)
    XX, YY = np.meshgrid(x, y)
    weave = 0.5 + 0.25 * np.sin(XX * 220 * 2 * np.pi) + 0.25 * np.sin(YY * 220 * 2 * np.pi)
    nubs = tileable_fbm(sz, sz, base_gh=96, base_gw=96, octaves=4, persistence=0.68, seed=1201)
    soft = tileable_fbm(sz, sz, base_gh=8, base_gw=8, octaves=3, persistence=0.55, seed=1202)

    m = np.clip(nubs * 0.62 + weave * 0.24 + soft * 0.14, 0.0, 1.0)
    hi_m = np.clip((m - 0.50) * 2.4, 0.0, 1.0)
    lo_m = np.clip((0.50 - m) * 2.4, 0.0, 1.0)

    col = np.broadcast_to(c_mid, (sz, sz, 3)).copy()
    col = col * (1.0 - hi_m[..., None] * 0.72) + c_hi * (hi_m[..., None] * 0.72)
    col = col * (1.0 - lo_m[..., None] * 0.75) + c_lo * (lo_m[..., None] * 0.75)

    rough = np.clip(0.86 + lo_m * 0.10 - hi_m * 0.05, 0.76, 0.96)
    bump = np.clip(0.50 + (nubs - 0.5) * 0.55 + (weave - 0.5) * 0.25, 0.08, 0.94)

    save_rgb("boucle_oatmeal_col.png", col)
    save_gray("boucle_oatmeal_rough.png", rough)
    save_normal_from_height("boucle_oatmeal_norm.png", bump, strength=2.6)
    print("[TEX] boucle_oatmeal_{col,rough,norm}.png")
    return col


# ---------------------------------------------------------------------------
# 13. WARM ROASTED WALNUT CABINETRY VENEER (1024x1024, vertical cathedral grain)
#     Matches flush_wall_v2 WC cabinetry + harmonizes with Thermo-Ayous ceiling!
# ---------------------------------------------------------------------------
def build_walnut_veneer():
    # Exact photo-matched golden-amber door veneer applied to all kitchen cabinetry & wardrobes
    return _build_loft_amber_veneer("walnut_veneer", seed_offset=41)


# ---------------------------------------------------------------------------
# 13b. CHARRED BLACK WOOD / SHOU SUGI BAN (1024x1024) — L2 Sculptural Desk Slab
#      Deep satin-matte burnt timber (#1B1B1D) with raised charcoal grain & fissures
# ---------------------------------------------------------------------------
def build_charred_wood():
    sz = 1024
    c_mid  = hex_rgb("#1D1D1F")
    c_hi   = hex_rgb("#313235")   # brushed latewood grain ridges catching light
    c_dark = hex_rgb("#0E0E10")   # deep charred earlywood grooves & pores

    y = np.linspace(0, 1, sz, endpoint=False, dtype=np.float32)
    x = np.linspace(0, 1, sz, endpoint=False, dtype=np.float32)
    XX, YY = np.meshgrid(x, y)

    wobble = tileable_fbm(sz, sz, base_gh=2, base_gw=5, octaves=4, persistence=0.54, seed=1361)
    # Pronounced longitudinal wood grain along Y (V)
    grain  = 0.5 + 0.5 * np.sin((XX * 11.0 + np.sin(YY * 2.0 * np.pi) * 0.28 + wobble * 1.55) * 2.0 * np.pi)
    fibers = tileable_fbm(sz, sz, base_gh=6, base_gw=96, octaves=4, persistence=0.62, seed=1362)
    char_c = tileable_fbm(sz, sz, base_gh=28, base_gw=18, octaves=3, persistence=0.58, seed=1363)
    drift  = tileable_fbm(sz, sz, base_gh=3, base_gw=6, octaves=3, persistence=0.50, seed=1364)

    ridge = np.clip((grain - 0.35) * 1.55, 0.0, 1.0) ** 1.15
    pore  = np.clip((0.36 - fibers) * 3.6, 0.0, 1.0) ** 1.35

    col = np.broadcast_to(c_mid, (sz, sz, 3)).copy()
    col = col * (0.86 + drift[..., None] * 0.28)
    col = col * (1.0 - ridge[..., None] * 0.58) + c_hi * (ridge[..., None] * 0.58)
    col = col * (1.0 - pore[..., None] * 0.65) + c_dark * (pore[..., None] * 0.65)

    rough = np.clip(0.56 - ridge * 0.16 + pore * 0.24 + (char_c - 0.5) * 0.10, 0.34, 0.84)
    bump  = np.clip(0.52 + ridge * 0.26 + (fibers - 0.5) * 0.20 - pore * 0.34 + (char_c - 0.5) * 0.10, 0.08, 0.94)

    save_rgb("charred_wood_col.png", col)
    save_gray("charred_wood_rough.png", rough)
    save_normal_from_height("charred_wood_norm.png", bump, strength=2.4)
    print("[TEX] charred_wood_{col,rough,norm}.png")
    return col


# ---------------------------------------------------------------------------
# 13c. RAW BRUSHED STAINLESS STEEL PLATE (1024x1024) — L2 Desk Through-Tenon Legs
#      Satin architectural stainless (#B6B9BC) with vertical brushed mill-patina streaks
# ---------------------------------------------------------------------------
def build_raw_stainless_plate():
    sz = 1024
    c_mid  = hex_rgb("#B4B7BA")
    c_hi   = hex_rgb("#CFD2D5")
    c_dark = hex_rgb("#8F9398")

    # Strong vertical brush lines + subtle horizontal mill-plate clouding
    streak = tileable_fbm(sz, sz, base_gh=4, base_gw=128, octaves=4, persistence=0.60, seed=1371)
    patina = tileable_fbm(sz, sz, base_gh=5, base_gw=5, octaves=4, persistence=0.56, seed=1372)
    fine   = tileable_fbm(sz, sz, base_gh=12, base_gw=256, octaves=3, persistence=0.55, seed=1373)

    m = np.clip(patina * 0.55 + streak * 0.30 + fine * 0.15, 0.0, 1.0)
    hi_m = np.clip((m - 0.50) * 2.2, 0.0, 1.0)
    lo_m = np.clip((0.50 - m) * 2.2, 0.0, 1.0)

    col = np.broadcast_to(c_mid, (sz, sz, 3)).copy()
    col = col * (1.0 - hi_m[..., None] * 0.65) + c_hi * (hi_m[..., None] * 0.65)
    col = col * (1.0 - lo_m[..., None] * 0.65) + c_dark * (lo_m[..., None] * 0.65)

    rough = np.clip(0.28 + lo_m * 0.10 + (fine - 0.5) * 0.08, 0.20, 0.44)
    bump  = np.clip(0.50 + (streak - 0.5) * 0.22 + (fine - 0.5) * 0.16, 0.20, 0.80)

    save_rgb("raw_stainless_plate_col.png", col)
    save_gray("raw_stainless_plate_rough.png", rough)
    save_normal_from_height("raw_stainless_plate_norm.png", bump, strength=0.65)
    print("[TEX] raw_stainless_plate_{col,rough,norm}.png")
    return col


# ---------------------------------------------------------------------------
# 13d. SMALL HANDCRAFTED GLAZED BURGUNDY CERAMIC TILES (1024x1024 -> 0.64 x 0.64 m)
#      8 x 8 square artisanal tiles (8.0 x 8.0 cm each) with kiln shade variation,
#      subtle undulating glassy glaze, pooled edges, and matte dark-burgundy grout.
# ---------------------------------------------------------------------------
def build_burgundy_tile():
    sz = 1024
    n_tiles = 8
    tw = sz // n_tiles  # 128 px per 8 cm tile
    grout_half = 2      # 4 px (~2.5 mm) architectural narrow grout joint
    rng = np.random.default_rng(31288)

    # Subtly deepened, restrained architectural burgundy / oxblood glazed ceramic palette
    c_mid   = hex_rgb("#481922")
    c_hi    = hex_rgb("#5E242F")
    c_deep  = hex_rgb("#2B0E14")
    c_grout = hex_rgb("#241A1C")

    col   = np.zeros((sz, sz, 3), dtype=np.float32)
    rough = np.full((sz, sz), 0.16, dtype=np.float32)
    bump  = np.full((sz, sz), 0.72, dtype=np.float32)

    glaze_cloud = tileable_fbm(sz, sz, base_gh=10, base_gw=10, octaves=4, persistence=0.54, seed=1381)
    glaze_fine  = tileable_fbm(sz, sz, base_gh=36, base_gw=36, octaves=3, persistence=0.56, seed=1382)
    grout_grain = tileable_fbm(sz, sz, base_gh=96, base_gw=96, octaves=3, persistence=0.60, seed=1383)

    # Local coordinates inside a single tile cell [0, 1] x [0, 1]
    t_lin = np.linspace(0.0, 1.0, tw, endpoint=False, dtype=np.float32) + (0.5 / tw)
    tx, ty = np.meshgrid(t_lin, t_lin)
    # Distance to nearest tile border (0 at edge, 0.5 at center)
    edge_d = np.minimum(np.minimum(tx, 1.0 - tx), np.minimum(ty, 1.0 - ty))
    # Smooth pillowed profile: slightly rounded ceramic rim dropping into grout channel
    inner_m = np.clip((edge_d - (grout_half / tw)) / 0.055, 0.0, 1.0)
    pillow  = inner_m * inner_m * (3.0 - 2.0 * inner_m)
    # Glaze pooling ring just inside the rounded tile edge
    pool_ring = np.exp(-((edge_d - 0.085) / 0.045) ** 2) * pillow
    # Slight highlight catch on the very rim where glaze thins slightly
    rim_thin  = np.exp(-((edge_d - 0.032) / 0.018) ** 2) * pillow

    # Grout mask inside tile cell
    g_px_x = np.minimum(np.arange(tw), tw - 1 - np.arange(tw))
    g_px_y = np.minimum(np.arange(tw), tw - 1 - np.arange(tw))
    gx_m, gy_m = np.meshgrid(g_px_x, g_px_y)
    g_dist = np.minimum(gx_m, gy_m).astype(np.float32)
    grout_mask = np.clip((grout_half + 0.6 - g_dist) / 1.2, 0.0, 1.0)

    for r in range(n_tiles):
        y0, y1 = r * tw, (r + 1) * tw
        for c in range(n_tiles):
            x0, x1 = c * tw, (c + 1) * tw

            # Per-tile artisanal kiln variation (tone + subtle warm/deep plum shift + wave angle)
            tone_v = rng.uniform(-0.14, 0.14)
            warm_v = rng.uniform(-0.04, 0.05)
            ph_x   = rng.uniform(0.0, 2.0 * np.pi)
            ph_y   = rng.uniform(0.0, 2.0 * np.pi)
            tilt_x = rng.uniform(-0.035, 0.035)
            tilt_y = rng.uniform(-0.035, 0.035)

            gc = glaze_cloud[y0:y1, x0:x1]
            gf = glaze_fine[y0:y1, x0:x1]

            # Handcrafted organic surface ripple (unique per tile so reflections shimmer!)
            wave = (
                0.5 * np.sin(tx * 2.0 * np.pi + ph_x) * np.cos(ty * 1.5 * np.pi + ph_y)
                + 0.35 * (gc - 0.5)
                + (tx - 0.5) * tilt_x * 6.0
                + (ty - 0.5) * tilt_y * 6.0
            )

            # Glaze color composition
            t_col = np.broadcast_to(c_mid, (tw, tw, 3)).copy()
            hi_fac = np.clip((gc - 0.45) * 1.6 + max(0.0, tone_v) * 1.4 + rim_thin * 0.38, 0.0, 0.85)
            lo_fac = np.clip((0.50 - gc) * 1.5 + max(0.0, -tone_v) * 1.4 + pool_ring * 0.42, 0.0, 0.85)
            t_col = t_col * (1.0 - hi_fac[..., None] * 0.58) + c_hi * (hi_fac[..., None] * 0.58)
            t_col = t_col * (1.0 - lo_fac[..., None] * 0.62) + c_deep * (lo_fac[..., None] * 0.62)
            t_col[..., 0] = np.clip(t_col[..., 0] + warm_v * 0.35, 0.02, 0.95)
            t_col[..., 2] = np.clip(t_col[..., 2] - warm_v * 0.20, 0.02, 0.95)

            # Glossy ceramic roughness & organic undulating height
            t_rough = np.clip(0.13 + (gf - 0.5) * 0.07 + pool_ring * 0.04, 0.09, 0.24)
            t_bump  = np.clip(0.74 + pillow * 0.14 + wave * 0.065 + (gf - 0.5) * 0.025, 0.22, 0.96)

            # Blend recessed matte grout cleanly around tile perimeter
            gg = grout_grain[y0:y1, x0:x1]
            g_col = c_grout * (0.88 + gg[..., None] * 0.24)
            gm = grout_mask[..., None]
            col[y0:y1, x0:x1]   = t_col * (1.0 - gm) + g_col * gm
            rough[y0:y1, x0:x1] = t_rough * (1.0 - grout_mask) + (0.86 + (gg - 0.5) * 0.08) * grout_mask
            bump[y0:y1, x0:x1]  = t_bump * (1.0 - grout_mask) + (0.14 + gg * 0.06) * grout_mask

    save_rgb("burgundy_tile_col.png", col)
    save_gray("burgundy_tile_rough.png", rough)
    save_normal_from_height("burgundy_tile_norm.png", bump, strength=2.4)
    print("[TEX] burgundy_tile_{col,rough,norm}.png (8x8 cm glazed burgundy ceramic)")
    return col


# ---------------------------------------------------------------------------
# 13e. MUTED SMOKY BURGUNDY ARCHITECTURAL WOOL-BOUCLE (1024x1024) — L1 Modern Sofa
#      Calm, understated, low-saturation matte wool melange (#4D3136) designed to
#      converse softly with the glossier kitchen burgundy tiles without competing.
# ---------------------------------------------------------------------------
def build_burgundy_sofa():
    sz = 1024
    c_mid   = hex_rgb("#4E3035")   # muted smoky dusty burgundy (low saturation)
    c_hi    = hex_rgb("#66444A")   # soft heathered rose-plum wool nubs
    c_dark  = hex_rgb("#321D21")   # deep charcoal-oxblood weave pores
    c_ash   = hex_rgb("#5A494B")   # subtle warm taupe-ash melange thread

    y = np.linspace(0, 1, sz, endpoint=False, dtype=np.float32)
    x = np.linspace(0, 1, sz, endpoint=False, dtype=np.float32)
    XX, YY = np.meshgrid(x, y)

    # Fine heavy architectural wool basket-weave + organic bouclé slub texture
    weave_u = 0.5 + 0.5 * np.sin(XX * 260 * 2 * np.pi)
    weave_v = 0.5 + 0.5 * np.sin(YY * 260 * 2 * np.pi)
    weave   = weave_u * 0.5 + weave_v * 0.5
    nubs    = tileable_fbm(sz, sz, base_gh=84, base_gw=84, octaves=4, persistence=0.66, seed=1391)
    melange = tileable_fbm(sz, sz, base_gh=32, base_gw=32, octaves=3, persistence=0.58, seed=1392)
    cloud   = tileable_fbm(sz, sz, base_gh=6,  base_gw=6,  octaves=3, persistence=0.52, seed=1393)

    m = np.clip(nubs * 0.54 + weave * 0.24 + melange * 0.14 + cloud * 0.08, 0.0, 1.0)
    hi_m = np.clip((m - 0.50) * 2.3, 0.0, 1.0)
    lo_m = np.clip((0.50 - m) * 2.4, 0.0, 1.0)
    ash_m = np.clip((melange - 0.56) * 2.2, 0.0, 1.0) * 0.34

    col = np.broadcast_to(c_mid, (sz, sz, 3)).copy()
    col = col * (1.0 - hi_m[..., None] * 0.65) + c_hi * (hi_m[..., None] * 0.65)
    col = col * (1.0 - lo_m[..., None] * 0.72) + c_dark * (lo_m[..., None] * 0.72)
    col = col * (1.0 - ash_m[..., None]) + c_ash * ash_m[..., None]

    # Dead-matte heavy wool upholstery (zero glossy velvet sheen!)
    rough = np.clip(0.87 + lo_m * 0.08 - hi_m * 0.04, 0.80, 0.96)
    bump  = np.clip(0.50 + (nubs - 0.5) * 0.52 + (weave - 0.5) * 0.26, 0.08, 0.94)

    save_rgb("burgundy_sofa_col.png", col)
    save_gray("burgundy_sofa_rough.png", rough)
    save_normal_from_height("burgundy_sofa_norm.png", bump, strength=2.4)
    print("[TEX] burgundy_sofa_{col,rough,norm}.png (muted smoky burgundy wool-boucle)")
    return col


# ---------------------------------------------------------------------------
# 14d. ARCHITECTURAL WOVEN VINYL STAIR TREAD (Bolon / 2tec2 style, 1024x1024)
#      Charcoal-espresso warp interlaced with very lightly muted smoky burgundy
#      weft yarns (2x2 architectural flat basketweave, satin PVC sheen).
# ---------------------------------------------------------------------------
def build_stair_woven_vinyl():
    sz = 1024
    # Warp (along tread depth): architectural deep warm charcoal-oxblood
    c_warp_hi   = hex_rgb("#312427")
    c_warp_mid  = hex_rgb("#241B1D")
    c_warp_dark = hex_rgb("#161012")
    # Weft (across tread width): very subtly smoky muted dark burgundy (harmonizes with sofa & tiles!)
    c_weft_hi   = hex_rgb("#4F2B31")
    c_weft_mid  = hex_rgb("#3D1F24")
    c_weft_dark = hex_rgb("#261316")

    # 64 crisp woven vinyl ribbons across 0.40 m tile (~6.25 mm yarn pitch -> 2x2 basketweave)
    n_yarns = 64
    y = np.linspace(0.0, n_yarns, sz, endpoint=False, dtype=np.float32)
    x = np.linspace(0.0, n_yarns, sz, endpoint=False, dtype=np.float32)
    XX, YY = np.meshgrid(x, y)

    ix = np.floor(XX).astype(np.int32)
    iy = np.floor(YY).astype(np.int32)
    fx = XX - ix  # 0..1 across each warp ribbon
    fy = YY - iy  # 0..1 across each weft ribbon

    # 2x2 architectural twill-basketweave mask: 1 = weft (subtle burgundy) on top, 0 = warp (charcoal) on top
    weft_top = (((ix // 2) + (iy // 2)) % 2 == 0)

    # Smooth rounded PVC yarn cross-section profile + subtle dip where yarn passes under
    warp_arch = np.sin(np.pi * fx) ** 0.55
    weft_arch = np.sin(np.pi * fy) ** 0.55
    warp_dip = 0.72 + 0.28 * np.sin(np.pi * ((((iy % 2) + fy) / 2.0)))
    weft_dip = 0.72 + 0.28 * np.sin(np.pi * ((((ix % 2) + fx) / 2.0)))

    # Subtle per-yarn tonal micro-variation (like real multi-filament Bolon yarns)
    rng = np.random.default_rng(1440)
    warp_var = (0.92 + 0.16 * rng.random(n_yarns).astype(np.float32))[ix % n_yarns]
    weft_var = (0.90 + 0.20 * rng.random(n_yarns).astype(np.float32))[iy % n_yarns]
    micro = tileable_fbm(sz, sz, base_gh=28, base_gw=28, octaves=3, persistence=0.5, seed=1441)

    # Narrow dark inter-yarn crevice gaps
    gap_x = np.clip((np.minimum(fx, 1.0 - fx) / 0.08), 0.0, 1.0)
    gap_y = np.clip((np.minimum(fy, 1.0 - fy) / 0.08), 0.0, 1.0)

    # Compute warp and weft colors
    w_t = np.clip(warp_arch * warp_dip, 0.0, 1.0)[..., None]
    warp_col = c_warp_dark * (1.0 - w_t) + (c_warp_mid * 0.55 + c_warp_hi * 0.45) * w_t
    warp_col = warp_col * warp_var[..., None] * (0.72 + 0.28 * gap_x[..., None])

    f_t = np.clip(weft_arch * weft_dip, 0.0, 1.0)[..., None]
    weft_col = c_weft_dark * (1.0 - f_t) + (c_weft_mid * 0.55 + c_weft_hi * 0.45) * f_t
    weft_col = weft_col * weft_var[..., None] * (0.72 + 0.28 * gap_y[..., None])

    mask = weft_top[..., None]
    col = np.where(mask, weft_col, warp_col)
    col = np.clip(col * (0.94 + micro[..., None] * 0.12), 0.02, 0.85)

    # Height & satin-matte woven vinyl roughness (silky extruded PVC crowns, matte crevices)
    h_warp = (0.28 + 0.62 * warp_arch * warp_dip) * (0.55 + 0.45 * gap_x)
    h_weft = (0.28 + 0.62 * weft_arch * weft_dip) * (0.55 + 0.45 * gap_y)
    height = np.where(weft_top, h_weft, h_warp)
    height = np.clip(height + (micro - 0.5) * 0.06, 0.05, 0.96)

    rough = np.clip(0.64 - height * 0.24 + (micro - 0.5) * 0.06, 0.36, 0.72)

    save_rgb("stair_woven_vinyl_col.png", col)
    save_gray("stair_woven_vinyl_rough.png", rough)
    save_normal_from_height("stair_woven_vinyl_norm.png", height, strength=1.8)
    print("[TEX] stair_woven_vinyl_{col,rough,norm}.png")
    return col


# ---------------------------------------------------------------------------
# 14. SOFT CHALK-TRAVERTINE MINERAL LIMEWASH (1024x1024) — L1 & L2 Walls + HVAC
#     Airy warm plaster (#DDD5C7 ± #CFC5B5..#EAE3D7) inspired by insp_006, 014, 039, 053.
# ---------------------------------------------------------------------------
def build_limewash_travertine():
    sz = 1024
    c_mid = hex_rgb("#DDD5C7")
    c_hi  = hex_rgb("#EAE3D7")
    c_lo  = hex_rgb("#CFC5B5")

    wx = tileable_fbm(sz, sz, base_gh=3, base_gw=3, octaves=3, persistence=0.55, seed=1411) - 0.5
    wy = tileable_fbm(sz, sz, base_gh=3, base_gw=3, octaves=3, persistence=0.55, seed=1412) - 0.5
    yy, xx = np.mgrid[0:sz, 0:sz]
    sx = (xx + np.round(wx * 165).astype(np.int32)) % sz
    sy = (yy + np.round(wy * 165).astype(np.int32)) % sz

    sw1 = tileable_fbm(sz, sz, base_gh=4, base_gw=4, octaves=5, persistence=0.60, seed=1413)[sy, sx]
    sw2 = tileable_fbm(sz, sz, base_gh=9, base_gw=8, octaves=4, persistence=0.60, seed=1414)
    grain = tileable_fbm(sz, sz, base_gh=72, base_gw=72, octaves=3, persistence=0.58, seed=1415)

    m = np.clip(sw1 * 0.54 + sw2 * 0.34 + grain * 0.12, 0.0, 1.0)
    hi_m = np.clip((m - 0.50) * 2.2, 0.0, 1.0)
    lo_m = np.clip((0.50 - m) * 2.2, 0.0, 1.0)

    col = np.broadcast_to(c_mid, (sz, sz, 3)).copy()
    col = col * (1.0 - hi_m[..., None] * 0.72) + c_hi * (hi_m[..., None] * 0.72)
    col = col * (1.0 - lo_m[..., None] * 0.72) + c_lo * (lo_m[..., None] * 0.72)

    rough = np.clip(0.84 + lo_m * 0.07 - hi_m * 0.04 + (grain - 0.5) * 0.05, 0.74, 0.94)
    bump = np.clip(0.54 + (sw2 - 0.5) * 0.22 + (grain - 0.5) * 0.14, 0.20, 0.86)

    save_rgb("limewash_travertine_col.png", col)
    save_gray("limewash_travertine_rough.png", rough)
    save_normal_from_height("limewash_travertine_norm.png", bump, strength=1.5)
    print("[TEX] limewash_travertine_{col,rough,norm}.png")
    return col


# ---------------------------------------------------------------------------
# 15. AGED OXIDIZED BRONZE / CORTEN PATINA SLAB (1024x1024) — Kitchen Backsplash
#     Directly calibrated to user showroom photos insp_013 & insp_061 (is.in.materials)!
# ---------------------------------------------------------------------------
def build_oxidized_bronze():
    sz = 1024
    c_mid  = hex_rgb("#6B4631")
    c_hi   = hex_rgb("#8B5E3F")
    c_dark = hex_rgb("#3C271B")

    wx = tileable_fbm(sz, sz, base_gh=4, base_gw=4, octaves=4, persistence=0.58, seed=1501) - 0.5
    wy = tileable_fbm(sz, sz, base_gh=4, base_gw=4, octaves=4, persistence=0.58, seed=1502) - 0.5
    yy, xx = np.mgrid[0:sz, 0:sz]
    sx = (xx + np.round(wx * 180).astype(np.int32)) % sz
    sy = (yy + np.round(wy * 180).astype(np.int32)) % sz

    cloud = tileable_fbm(sz, sz, base_gh=5, base_gw=5, octaves=5, persistence=0.62, seed=1503)[sy, sx]
    bloom = tileable_fbm(sz, sz, base_gh=14, base_gw=14, octaves=4, persistence=0.62, seed=1504)[sy, sx]
    grain = tileable_fbm(sz, sz, base_gh=64, base_gw=64, octaves=3, persistence=0.58, seed=1505)

    m = np.clip(cloud * 0.52 + bloom * 0.34 + grain * 0.14, 0.0, 1.0)
    hi_m = np.clip((m - 0.50) * 2.5, 0.0, 1.0)
    lo_m = np.clip((0.50 - m) * 2.5, 0.0, 1.0)

    col = np.broadcast_to(c_mid, (sz, sz, 3)).copy()
    col = col * (1.0 - hi_m[..., None] * 0.78) + c_hi * (hi_m[..., None] * 0.78)
    col = col * (1.0 - lo_m[..., None] * 0.80) + c_dark * (lo_m[..., None] * 0.80)

    rough = np.clip(0.46 + lo_m * 0.18 - hi_m * 0.08 + (grain - 0.5) * 0.08, 0.32, 0.74)
    bump  = np.clip(0.52 + (bloom - 0.5) * 0.28 + (grain - 0.5) * 0.20, 0.15, 0.88)

    save_rgb("oxidized_bronze_col.png", col)
    save_gray("oxidized_bronze_rough.png", rough)
    save_normal_from_height("oxidized_bronze_norm.png", bump, strength=2.0)
    print("[TEX] oxidized_bronze_{col,rough,norm}.png")
    return col


# ---------------------------------------------------------------------------
# 16. DEEP ESPRESSO VELVET (#38261F) — L1 Maralunga/Atelier Sofa (insp_027, 053)
#     & CAROL HOME MOSS-CHARCOAL BOUCLE (#545646) — Accent Ottoman/Lounge (insp_058, 059)
# ---------------------------------------------------------------------------
def build_espresso_and_moss_textiles():
    sz = 1024
    # A) Espresso Mohair-Velvet
    c_mid = hex_rgb("#3B2820")
    c_hi  = hex_rgb("#513A2F")
    c_lo  = hex_rgb("#241712")
    nap = tileable_fbm(sz, sz, base_gh=6, base_gw=6, octaves=4, persistence=0.58, seed=1511)
    fine = tileable_fbm(sz, sz, base_gh=96, base_gw=96, octaves=3, persistence=0.64, seed=1512)
    m = np.clip(nap * 0.65 + fine * 0.35, 0.0, 1.0)
    col = np.broadcast_to(c_mid, (sz, sz, 3)).copy()
    col = col * (1.0 - np.clip((m - 0.5) * 2.2, 0, 1)[..., None] * 0.65) + c_hi * (np.clip((m - 0.5) * 2.2, 0, 1)[..., None] * 0.65)
    col = col * (1.0 - np.clip((0.5 - m) * 2.2, 0, 1)[..., None] * 0.65) + c_lo * (np.clip((0.5 - m) * 2.2, 0, 1)[..., None] * 0.65)
    rough = np.clip(0.72 + (0.5 - nap) * 0.14, 0.58, 0.88)
    bump  = np.clip(0.50 + (fine - 0.5) * 0.38 + (nap - 0.5) * 0.24, 0.12, 0.90)
    save_rgb("chenille_terracotta_col.png", col)
    save_gray("chenille_terracotta_rough.png", rough)
    save_normal_from_height("chenille_terracotta_norm.png", bump, strength=2.2)
    print("[TEX] chenille_terracotta (Espresso Velvet)_{col,rough,norm}.png")

    # B) Carol Home Olive-Moss Heavy Flecked Boucle (insp_058, 059!)
    c_mid2 = hex_rgb("#5A5A4A")
    c_hi2  = hex_rgb("#7A7966")
    c_lo2  = hex_rgb("#35362C")
    nubs = tileable_fbm(sz, sz, base_gh=96, base_gw=96, octaves=4, persistence=0.68, seed=1601)
    soft = tileable_fbm(sz, sz, base_gh=8, base_gw=8, octaves=3, persistence=0.52, seed=1602)
    m2 = np.clip(nubs * 0.72 + soft * 0.28, 0.0, 1.0)
    hi_m2 = np.clip((m2 - 0.50) * 2.5, 0.0, 1.0)
    lo_m2 = np.clip((0.50 - m2) * 2.5, 0.0, 1.0)
    col2 = np.broadcast_to(c_mid2, (sz, sz, 3)).copy()
    col2 = col2 * (1.0 - hi_m2[..., None] * 0.75) + c_hi2 * (hi_m2[..., None] * 0.75)
    col2 = col2 * (1.0 - lo_m2[..., None] * 0.75) + c_lo2 * (lo_m2[..., None] * 0.75)
    r2 = np.clip(0.88 + lo_m2 * 0.08 - hi_m2 * 0.05, 0.78, 0.96)
    b2 = np.clip(0.50 + (nubs - 0.5) * 0.60, 0.06, 0.95)
    save_rgb("boucle_ochre_col.png", col2)
    save_gray("boucle_ochre_rough.png", r2)
    save_normal_from_height("boucle_ochre_norm.png", b2, strength=3.0)
    print("[TEX] boucle_ochre (Carol Home Moss Boucle)_{col,rough,norm}.png")
    return col, col2


# ---------------------------------------------------------------------------
# 16b. RIBBED AKARI / GEORGE NELSON WASHI PAPER LANTERN TEXTURE (512x512)
#      Reproduces horizontal bamboo ribs & warm translucent paper (insp_027, 033, 048, 053)!
# ---------------------------------------------------------------------------
def build_paper_lantern():
    sz = 512
    yy = np.linspace(0.0, 1.0, sz, endpoint=False, dtype=np.float32)[:, None]
    fibers = tileable_fbm(sz, sz, base_gh=28, base_gw=28, octaves=4, persistence=0.62, seed=1650)
    # 18 crisp horizontal bamboo wire ribs along V
    rib_v = np.abs(np.sin(yy * 18.0 * np.pi))
    rib_line = np.exp(-((1.0 - rib_v) / 0.045) ** 2)  # zero? wait: sin==0 gives trough at integers!
    rib_mask = np.exp(-(rib_v / 0.09) ** 2)

    c_paper = hex_rgb("#F4ECE0")
    c_rib   = hex_rgb("#B5A087")
    col = np.broadcast_to(c_paper, (sz, sz, 3)).copy() * (0.95 + fibers[..., None] * 0.08)
    col = col * (1.0 - rib_mask[..., None] * 0.55) + c_rib * (rib_mask[..., None] * 0.55)

    rough = np.clip(0.82 + fibers * 0.10, 0.72, 0.94)
    bump  = np.clip(0.48 + rib_mask * 0.40 + (fibers - 0.5) * 0.15, 0.15, 0.95)
    save_rgb("paper_lantern_col.png", np.clip(col, 0.0, 1.0))
    save_gray("paper_lantern_rough.png", rough)
    save_normal_from_height("paper_lantern_norm.png", bump, strength=2.2)
    print("[TEX] paper_lantern_{col,rough,norm}.png")
    return col


# ---------------------------------------------------------------------------
# 17. DARK SMOKED OAK JOINERY VENEER (#43342B) & KIDS MUTED OATMEAL WINDOWPANE LINEN
# ---------------------------------------------------------------------------
def build_smoked_oak_and_graph_cotton():
    sz = 1024
    c_mid  = hex_rgb("#43342B")
    c_hi   = hex_rgb("#59463A")
    c_dark = hex_rgb("#261C16")
    y = np.linspace(0, 1, sz, endpoint=False, dtype=np.float32)
    x = np.linspace(0, 1, sz, endpoint=False, dtype=np.float32)
    XX, YY = np.meshgrid(x, y)
    wob = tileable_fbm(sz, sz, base_gh=2, base_gw=5, octaves=4, persistence=0.52, seed=1701)
    cath = 0.5 + 0.5 * np.sin((XX * 8.0 + np.sin(YY * 2.0 * np.pi) * 0.30 + wob * 1.35) * 2.0 * np.pi)
    fib  = tileable_fbm(sz, sz, base_gh=4, base_gw=84, octaves=4, persistence=0.60, seed=1702)
    pore = np.clip((0.36 - fib) * 3.8, 0.0, 1.0) ** 1.3

    col_o = np.broadcast_to(c_mid, (sz, sz, 3)).copy()
    col_o = col_o * (1.0 - cath[..., None] * 0.28) + c_hi * (cath[..., None] * 0.28)
    col_o = col_o * (1.0 - pore[..., None] * 0.48) + c_dark * (pore[..., None] * 0.48)
    r_o = np.clip(0.44 + pore * 0.18 + (1.0 - cath) * 0.06, 0.34, 0.70)
    b_o = np.clip(0.58 + (fib - 0.5) * 0.18 - pore * 0.32, 0.15, 0.88)
    save_rgb("smoked_oak_cabinet_col.png", col_o)
    save_gray("smoked_oak_cabinet_rough.png", r_o)
    save_normal_from_height("smoked_oak_cabinet_norm.png", b_o, strength=1.5)
    print("[TEX] smoked_oak_cabinet_{col,rough,norm}.png")

    # Warm Rumpled Oatmeal Linen with Subtle Soft Taupe Windowpane Check (kids room serenity!)
    c_base = hex_rgb("#EBE3D5")
    c_line = hex_rgb("#9B8F7E")
    linen_f = tileable_fbm(sz, sz, base_gh=96, base_gw=96, octaves=3, persistence=0.60, seed=1711)
    fold_f  = tileable_fbm(sz, sz, base_gh=4, base_gw=4, octaves=3, persistence=0.52, seed=1712)
    col_c = np.broadcast_to(c_base, (sz, sz, 3)).copy() * (0.95 + fold_f[..., None] * 0.08)
    n_cells = 10
    gx = np.abs((XX * n_cells) - np.round(XX * n_cells))
    gy = np.abs((YY * n_cells) - np.round(YY * n_cells))
    line_m = np.clip((0.015 - np.minimum(gx, gy)) * 90.0, 0.0, 1.0) * 0.42
    col_c = col_c * (1.0 - line_m[..., None]) + c_line * line_m[..., None]
    r_c = np.clip(0.86 + (linen_f - 0.5) * 0.08, 0.76, 0.94)
    b_c = np.clip(0.52 + (linen_f - 0.5) * 0.26 + (fold_f - 0.5) * 0.24, 0.14, 0.90)
    save_rgb("cotton_graph_col.png", np.clip(col_c, 0.0, 1.0))
    save_gray("cotton_graph_rough.png", r_c)
    save_normal_from_height("cotton_graph_norm.png", b_c, strength=1.8)
    print("[TEX] cotton_graph_{col,rough,norm}.png")
    return col_o, col_c


# ---------------------------------------------------------------------------
# 18. FOUR BESPOKE MOODBOARD WOOL RUGS (1024x1024 bounded [0..1]x[0..1] UVs)
#     1) rug_l1_albers : Faded Vintage Botanical/Heriz Oatmeal, Sage & Burgundy (insp_006, 054)
#     2) rug_l2_berber : Warm Textured Natural Oatmeal/Camel Jute-Wool Grid (insp_015, 053, 073)
#     3) rug_l3_master : Soft Slate-Mist & Creamy Oatmeal Organic Sculpted Wool (insp_083)
#     4) rug_l3_kids   : Warm Oatmeal Wool w/ Dusty Clay, Vintage Slate & Caramel Blocks
# ---------------------------------------------------------------------------
def build_bespoke_rugs():
    sz = 1024
    y = np.linspace(0, 1, sz, endpoint=False, dtype=np.float32)
    x = np.linspace(0, 1, sz, endpoint=False, dtype=np.float32)
    XX, YY = np.meshgrid(x, y)

    flatweave_rib = 0.5 + 0.5 * np.sin(YY * 280 * 2.0 * np.pi)
    wool_tuft = tileable_fbm(sz, sz, base_gh=110, base_gw=110, octaves=4, persistence=0.68, seed=1801)
    wool_cloud = tileable_fbm(sz, sz, base_gh=8, base_gw=8, octaves=3, persistence=0.55, seed=1802)

    def finalize_rug(prefix, img_pil, is_tufted=False):
        arr = np.asarray(img_pil, dtype=np.float32) / 255.0
        abrash = 0.91 + wool_cloud[..., None] * 0.16
        yarn = (wool_tuft - 0.5) * (0.11 if is_tufted else 0.07) + (flatweave_rib - 0.5) * (0.03 if is_tufted else 0.06)
        col = np.clip(arr * abrash + yarn[..., None], 0.04, 0.96)
        rough = np.clip(0.90 + (0.5 - wool_tuft) * 0.08, 0.80, 0.98)
        bump = np.clip(0.50 + (wool_tuft - 0.5) * (0.62 if is_tufted else 0.36) + (flatweave_rib - 0.5) * (0.15 if is_tufted else 0.34), 0.06, 0.96)
        save_rgb(f"{prefix}_col.png", col)
        save_gray(f"{prefix}_rough.png", rough)
        save_normal_from_height(f"{prefix}_norm.png", bump, strength=2.8 if is_tufted else 2.2)
        print(f"[TEX] {prefix}_{{col,rough,norm}}.png")
        return col

    # 1) L1 Living: Soft Faded Antique Oatmeal & Sage-Olive Aubusson/Heriz Carpet (insp_006 + 054!)
    im1 = Image.new("RGB", (sz, sz), (214, 204, 188))
    d1 = ImageDraw.Draw(im1)
    # Bordered antique faded olive-sage & burgundy-rust frame with organic softened edges
    d1.rectangle([38, 38, sz - 38, sz - 38], outline=(104, 114, 100), width=42)
    d1.rectangle([92, 92, sz - 92, sz - 92], outline=(128, 72, 54), width=12)
    # Center muted vintage medallion & soft corner vine motifs
    d1.polygon([(512, 230), (690, 512), (512, 794), (334, 512)], fill=(196, 184, 166), outline=(128, 72, 54))
    d1.ellipse([435, 435, 589, 589], fill=(104, 114, 100))
    for cx_c, cy_c in ((185, 185), (839, 185), (185, 839), (839, 839)):
        d1.ellipse([cx_c - 48, cy_c - 48, cx_c + 48, cy_c + 48], fill=(154, 104, 82))
    im1 = im1.filter(ImageFilter.GaussianBlur(radius=3.0))  # Soft time-worn vintage dye patina!
    r1 = finalize_rug("rug_l1_albers", im1, is_tufted=False)

    # 2) L2 Mezzanine: Textured Raw Oatmeal Wool Grid (insp_015, 053, 073)
    im2 = Image.new("RGB", (sz, sz), (218, 209, 193))
    d2 = ImageDraw.Draw(im2)
    rng2 = np.random.default_rng(1822)
    def hand_line(p0, p1, col_l, w=9):
        pts = []
        steps = 18
        for s in range(steps + 1):
            t = s / steps
            jx = rng2.uniform(-4.0, 4.0) if 0 < s < steps else 0.0
            jy = rng2.uniform(-4.0, 4.0) if 0 < s < steps else 0.0
            pts.append((p0[0] * (1 - t) + p1[0] * t + jx, p0[1] * (1 - t) + p1[1] * t + jy))
        d2.line(pts, fill=col_l, width=w, joint="curve")
    for gx in (180, 512, 844):
        hand_line((gx, 44), (gx, sz - 44), (72, 62, 54), w=8)
    for gy in (170, 512, 854):
        hand_line((44, gy), (sz - 44, gy), (72, 62, 54), w=8)
    d2.rectangle([20, 20, sz - 20, sz - 20], outline=(72, 62, 54), width=10)
    r2 = finalize_rug("rug_l2_berber", im2, is_tufted=True)

    # 3) L3 Master & Hallway: Dusty Slate-Mist & Creamy Oatmeal Organic Sculpted Wool (insp_083!)
    im3 = Image.new("RGB", (sz, sz), (222, 214, 201))
    d3 = ImageDraw.Draw(im3)
    d3.rounded_rectangle([70, 70, sz - 70, sz - 70], radius=120, fill=(138, 151, 162))
    d3.rounded_rectangle([180, 200, sz - 180, sz - 200], radius=90, fill=(222, 214, 201))
    im3 = im3.filter(ImageFilter.GaussianBlur(radius=2.5))
    r3 = finalize_rug("rug_l3_master", im3, is_tufted=True)

    # 4) L3 2-Kids' Room: Warm Oatmeal Tufted Wool w/ Earthy Dusty Clay, Slate-Blue & Camel Shapes
    im4 = Image.new("RGB", (sz, sz), (226, 218, 204))
    d4 = ImageDraw.Draw(im4)
    d4.rounded_rectangle([95, 110, 440, 380], radius=45, fill=(96, 118, 138))      # Dusty vintage slate-blue
    d4.rectangle([545, 490, 905, 720], fill=(166, 94, 74))                          # Dusty clay-terracotta
    d4.pieslice([545, 320, 905, 660], 180, 360, fill=(166, 94, 74))
    d4.rounded_rectangle([135, 680, 375, 895], radius=32, fill=(192, 146, 82))      # Warm honey-ochre
    d4.line([(72, 560), (475, 560)], fill=(78, 70, 62), width=8)
    im4 = im4.filter(ImageFilter.GaussianBlur(radius=1.5))
    r4 = finalize_rug("rug_l3_kids", im4, is_tufted=True)
    return r1, r2, r3, r4


# ---------------------------------------------------------------------------
# 19. CURATED EDITORIAL FINE-ART GALLERY ATLAS (4096x2048, 4 cols x 2 rows)
#     Directly inspired by insp_009, 014, 031, 039, 045, 053, 060, 064, 085!
#     ZERO harsh flag-stripes or flat MS-Paint vector circles!
# ---------------------------------------------------------------------------
def build_art_gallery_atlas():
    W, H = 4096, 2048
    cell = 1024
    img = Image.new("RGB", (W, H), (235, 229, 218))
    bump_img = Image.new("L", (W, H), 128)
    draw = ImageDraw.Draw(img)
    bdraw = ImageDraw.Draw(bump_img)

    # Smooth organic procedural noise overlay helper per artwork cell
    def paint_wash_cell(ox, oy, base_hex, wash_hex1, wash_hex2, seed):
        sub_n = tileable_fbm(cell, cell, base_gh=5, base_gw=5, octaves=5, persistence=0.62, seed=seed)
        arr = np.broadcast_to(hex_rgb(base_hex), (cell, cell, 3)).copy()
        m1 = np.clip((sub_n - 0.48) * 2.4, 0.0, 1.0)[..., None]
        m2 = np.clip((0.52 - sub_n) * 2.4, 0.0, 1.0)[..., None]
        arr = arr * (1.0 - m1 * 0.72) + hex_rgb(wash_hex1) * (m1 * 0.72)
        arr = arr * (1.0 - m2 * 0.72) + hex_rgb(wash_hex2) * (m2 * 0.72)
        return Image.fromarray(np.clip(arr * 255, 0, 255).astype(np.uint8))

    # --- A0 (col 0, row 0): Expressive Earth, Burnt-Umber & Ochre Impasto Abstraction (L1 Entry Hero, insp_014, 064) ---
    a0 = paint_wash_cell(0, 0, "#CFC3B0", "#DFD5C5", "#B39B7D", 2001)
    d0 = ImageDraw.Draw(a0)
    d0.polygon([(90, 560), (540, 420), (620, 880), (120, 920)], fill=(142, 74, 48))
    d0.polygon([(380, 140), (880, 190), (820, 620), (460, 540)], fill=(184, 140, 74))
    d0.polygon([(140, 180), (480, 120), (440, 440), (180, 480)], fill=(58, 52, 46))
    a0 = a0.filter(ImageFilter.GaussianBlur(radius=14))
    d0s = ImageDraw.Draw(a0)
    # Expressive charcoal calligraphic strokes (insp_085, 053 feel!)
    d0s.line([(160, 320), (420, 280), (740, 450), (580, 760), (840, 830)], fill=(38, 34, 31), width=16, joint="curve")
    d0s.arc([240, 260, 720, 740], 110, 330, fill=(38, 34, 31), width=10)
    img.paste(a0, (0, 0))
    bdraw.rectangle([40, 40, cell - 40, cell - 40], fill=158)

    # --- A1 (col 1, row 0): Quiet Minimalist Timber & Plaster Monochrome Relief (L1 Breaker Box) ---
    a1 = paint_wash_cell(cell, 0, "#DCD3C4", "#E6DFD3", "#C5B8A5", 2002)
    d1 = ImageDraw.Draw(a1)
    d1.rectangle([140, 130, 560, 880], fill=(104, 70, 47))   # Warm walnut block
    d1.rectangle([480, 250, 880, 670], fill=(236, 229, 217)) # Chalk plaster block
    d1.rectangle([300, 610, 720, 680], fill=(66, 62, 57))    # Dark umber bar
    d1.ellipse([540, 320, 820, 600], outline=(42, 38, 34), width=5)
    img.paste(a1, (cell, 0))
    bdraw.rectangle([cell + 140, 130, cell + 560, 880], fill=190)

    # --- A2 (col 2, row 0): Botanical Sage-Green & Linen Study (1A WC — untouched match!) ---
    ox = 2 * cell
    draw.rectangle([ox, 0, ox + cell, cell], fill=(236, 230, 218))
    draw.rectangle([ox + 115, 105, ox + cell - 115, cell - 115], fill=(243, 237, 226), outline=(210, 203, 190), width=3)
    draw.polygon([(ox + 512, 785), (ox + 260, 575), (ox + 245, 310), (ox + 485, 225), (ox + 530, 490)], fill=(29, 56, 45))
    draw.polygon([(ox + 528, 690), (ox + 780, 510), (ox + 765, 250), (ox + 555, 325)], fill=(29, 56, 45))
    draw.line([(ox + 515, 845), (ox + 512, 200)], fill=(26, 26, 26), width=10)

    # --- A3 (col 3, row 0): Organic Monochrome Abstract on Linen (L2 East Wall & Living TV, insp_053!) ---
    a3 = paint_wash_cell(3 * cell, 0, "#E2D9C9", "#EDE7DC", "#C8BAA5", 2004)
    d3 = ImageDraw.Draw(a3)
    d3.pieslice([120, 140, 620, 640], 180, 360, fill=(44, 41, 38))
    d3.rectangle([120, 390, 620, 660], fill=(44, 41, 38))
    d3.pieslice([440, 420, 910, 890], 0, 180, fill=(78, 72, 65))
    d3.ellipse([540, 190, 860, 510], fill=(154, 108, 76))
    a3 = a3.filter(ImageFilter.GaussianBlur(radius=6))
    img.paste(a3, (3 * cell, 0))

    # --- A4 (col 0, row 1): Minimalist Earthy Clay & Charcoal Graphic Print (L2 Desk Upper) ---
    a4 = paint_wash_cell(0, cell, "#E5DDD0", "#EEE8DD", "#D2C6B4", 2005)
    d4 = ImageDraw.Draw(a4)
    d4.rounded_rectangle([140, 180, 880, 840], radius=24, fill=(138, 79, 56))
    d4.rounded_rectangle([280, 300, 740, 720], radius=16, fill=(232, 224, 210))
    d4.line([(200, 512), (824, 512)], fill=(42, 39, 36), width=8)
    a4 = a4.filter(ImageFilter.GaussianBlur(radius=3))
    img.paste(a4, (0, cell))

    # --- A5 (col 1, row 1): Muted Vintage Expressive Sketch on Cream Rag Paper (L1 Vinyl Sleeve / L2 Desk) ---
    a5 = paint_wash_cell(cell, cell, "#E6DEC9", "#EFE9D9", "#CFC2AA", 2006)
    d5 = ImageDraw.Draw(a5)
    d5.ellipse([220, 260, 760, 800], outline=(42, 38, 34), width=10)
    d5.pieslice([300, 340, 680, 720], 90, 270, fill=(138, 72, 49))
    d5.line([(160, 200), (860, 200)], fill=(42, 38, 34), width=8)
    img.paste(a5, (cell, cell))

    # --- A6 (col 2, row 1): Moody Deep Plum-Indigo & Raw Earth Minimalist Canvas (insp_009 milestudio_!) ---
    a6 = paint_wash_cell(2 * cell, cell, "#5A4B5C", "#716274", "#362C3B", 2007)
    d6 = ImageDraw.Draw(a6)
    # Concentric soft moody plum-indigo Rothko square matching insp_009 Parents' headboard painting!
    d6.rectangle([155, 165, cell - 155, cell - 165], fill=(46, 39, 58))
    a6 = a6.filter(ImageFilter.GaussianBlur(radius=24))
    # Soft off-white border mat around deep plum canvas
    framed_a6 = Image.new("RGB", (cell, cell), (235, 228, 216))
    framed_a6.paste(a6.crop((80, 80, cell - 80, cell - 80)), (80, 80))
    img.paste(framed_a6, (2 * cell, cell))

    # --- A7 (col 3, row 1): Warm Playful Folk Botanical & Sun Silkscreen (L3 2-Kids Room, insp_031, 086!) ---
    a7 = paint_wash_cell(3 * cell, cell, "#EAE2D2", "#F2ECE0", "#D6CAB6", 2008)
    d7 = ImageDraw.Draw(a7)
    d7.ellipse([640, 190, 840, 390], fill=(196, 138, 66))   # Warm amber sun
    d7.polygon([(210, 830), (350, 340), (490, 830)], fill=(86, 108, 92))     # Soft sage pine
    d7.polygon([(470, 830), (620, 440), (770, 830)], fill=(166, 84, 62))     # Dusty clay hill
    d7.ellipse([180, 220, 350, 390], fill=(82, 108, 132))                    # Dusty slate moon
    d7.line([(160, 830), (860, 830)], fill=(48, 44, 40), width=8)
    a7 = a7.filter(ImageFilter.GaussianBlur(radius=2))
    img.paste(a7, (3 * cell, cell))

    arr = np.asarray(img, dtype=np.float32) / 255.0
    canvas_weave = tileable_fbm(H, W, base_gh=180, base_gw=360, octaves=3, persistence=0.60, seed=1901)
    paper_cloud  = tileable_fbm(H, W, base_gh=16, base_gw=32, octaves=3, persistence=0.52, seed=1902)
    arr = np.clip(arr * (0.95 + canvas_weave[..., None] * 0.07 + paper_cloud[..., None] * 0.04), 0.0, 1.0)
    save_rgb("art_gallery_atlas.png", arr)

    bump_arr = np.asarray(bump_img, dtype=np.float32) / 255.0
    bump_arr = np.clip(bump_arr * 0.78 + canvas_weave * 0.22, 0.02, 0.98)
    save_normal_from_height("art_gallery_norm.png", bump_arr, strength=2.0)
    print("[TEX] art_gallery_atlas.png + art_gallery_norm.png (4096x2048, 8 works A0..A7)")
    return arr


# ---------------------------------------------------------------------------
# 20. DARK ARCHITECTURAL MONITOR UI SCREEN (1024x512) — L2 Mezzanine Workstation
# ---------------------------------------------------------------------------
def build_monitor_ui():
    W, H = 1024, 512
    img = Image.new("RGB", (W, H), (22, 25, 31))
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, W, 24], fill=(16, 18, 23))
    draw.rectangle([16, 40, 210, H - 24], fill=(28, 32, 40), outline=(44, 50, 62), width=2)
    for idx in range(11):
        y = 64 + idx * 32
        w_line = 75 + ((idx * 37) % 85)
        col_l = (118, 142, 178) if idx % 3 == 0 else (76, 86, 104)
        draw.rectangle([34, y, 34 + w_line, y + 10], fill=col_l)
    draw.rectangle([228, 40, 680, H - 24], fill=(25, 29, 36), outline=(44, 50, 62), width=2)
    draw.rectangle([285, 95, 625, 415], outline=(104, 152, 204), width=3)
    draw.line([(455, 95), (455, 415)], fill=(104, 152, 204), width=2)
    draw.line([(285, 255), (625, 255)], fill=(104, 152, 204), width=2)
    draw.rectangle([310, 125, 430, 225], fill=(42, 54, 68), outline=(140, 188, 225), width=2)
    draw.rectangle([485, 285, 595, 385], fill=(64, 52, 42), outline=(218, 148, 96), width=2)
    draw.rectangle([698, 40, W - 16, H - 24], fill=(28, 32, 40), outline=(44, 50, 62), width=2)
    palette = [(214, 142, 92), (124, 184, 146), (138, 168, 214), (170, 176, 188)]
    for idx in range(16):
        y = 64 + idx * 24
        indent = (idx % 4) * 16
        draw.rectangle([718 + indent, y, 718 + indent + 90 + ((idx * 53) % 130), y + 8], fill=palette[idx % 4])
    out = os.path.join(TEX_DIR, "monitor_ui.png")
    img.save(out)
    print("[TEX] monitor_ui.png")
    return np.asarray(img, dtype=np.float32) / 255.0


def build_contact_sheet(swatches):
    """Create a labeled contact sheet to visually inspect all PBR albedo textures together."""
    tile = 340
    pad = 20
    cols_n = 4
    rows_n = (len(swatches) + cols_n - 1) // cols_n
    W = cols_n * tile + (cols_n + 1) * pad
    H = rows_n * (tile + 34) + (rows_n + 1) * pad
    sheet = Image.new("RGB", (W, H), (30, 32, 36))
    draw = ImageDraw.Draw(sheet)

    for idx, (label, arr) in enumerate(swatches):
        r = idx // cols_n
        c = idx % cols_n
        x0 = pad + c * (tile + pad)
        y0 = pad + r * (tile + 34 + pad)
        im = Image.fromarray(np.clip(arr * 255, 0, 255).astype(np.uint8)).resize((tile, tile), Image.LANCZOS)
        sheet.paste(im, (x0, y0))
        draw.text((x0 + 4, y0 + tile + 8), label, fill=(238, 236, 230))

    out = os.path.join(TEX_DIR, "texture_swatch_check.jpg")
    sheet.save(out, quality=92)
    print(f"[SAVED] {out}")


if __name__ == "__main__":
    import sys
    only_new = "--only-new" in sys.argv
    only_desk = "--only-desk" in sys.argv
    only_burgundy = "--only-burgundy" in sys.argv
    only_sofa = "--only-sofa" in sys.argv
    only_sill = "--only-sill" in sys.argv
    only_parquet = "--only-parquet" in sys.argv
    only_wood = "--only-wood" in sys.argv
    only_stairs = "--only-stairs" in sys.argv
    if only_stairs:
        build_stair_woven_vinyl()
    elif only_wood:
        build_door_wood()
        build_walnut_veneer()
    elif only_parquet:
        build_oak_parquet()
    elif only_sill:
        build_cognac_sill()
    elif only_sofa:
        build_burgundy_sofa()
    elif only_burgundy:
        build_burgundy_tile()
    elif only_desk:
        build_charred_wood()
        build_raw_stainless_plate()
    elif only_new:
        build_walnut_veneer()
        build_verde_alpi()
        build_limewash_travertine()
        build_oxidized_bronze()
        build_espresso_and_moss_textiles()
        build_paper_lantern()
        build_smoked_oak_and_graph_cotton()
        build_bespoke_rugs()
        build_art_gallery_atlas()
    else:
        oak = build_oak_parquet()
        sill = build_cognac_sill()
        door = build_door_wood()
        fluted, smooth = build_bath_stone_tiles()
        brown = build_bath_brown_tile()
        lime = build_bath_limewash()
        ayous = build_ayous_wood()
        mc_grey = build_microcement_grey()
        verde = build_verde_alpi()
        kendo = build_kendo_stone()
        build_kitchen_grey_stone()
        build_charred_wood()
        build_raw_stainless_plate()
        build_burgundy_tile()
        build_burgundy_sofa()
        build_stair_woven_vinyl()
        boucle = build_boucle_oatmeal()
        walnut = build_walnut_veneer()
        lw_trav = build_limewash_travertine()
        ox_brz = build_oxidized_bronze()
        esp_vel, moss_b = build_espresso_and_moss_textiles()
        lantern = build_paper_lantern()
        sm_oak, g_cot = build_smoked_oak_and_graph_cotton()
        r1, r2, r3, r4 = build_bespoke_rugs()
        art = build_art_gallery_atlas()
        mon = build_monitor_ui()
        build_contact_sheet([
            ("1. Smoked Oak Parquet", oak),
            ("2. Cognac Windowsill", sill),
            ("3. Warm Walnut Veneer", walnut),
            ("4. Oxidized Bronze Slab", ox_brz),
            ("5. Chalk Limewash", lw_trav),
            ("6. Grey Microcement", mc_grey),
            ("7. Espresso Velvet", esp_vel),
            ("8. Moss Flecked Boucle", moss_b),
            ("9. Oatmeal Boucle", boucle),
            ("10. Washi Paper Lantern", lantern),
            ("11. Smoked Oak Joinery", sm_oak),
            ("12. L1 Faded Heriz Rug", r1),
            ("13. L2 Oatmeal Grid Rug", r2),
            ("14. L3 Slate/Oat Rug", r3),
            ("15. L3 Kids Earth Rug", r4),
            ("16. Verde Alpi Marble", verde),
        ])
