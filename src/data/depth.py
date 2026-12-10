"""Sensor-depth preprocessing for Nutrition5k overhead scans (proposal §3.6).

Owner: P1.  Used by: EDA.ipynb (stats + export), dataset.py (on-the-fly fallback), P3 (M2/M3), P5 (§8.3 masks).

Pipeline
    raw uint16 PNG --/10000--> depth (m) --fill holes--> table depth from border median
    --> height = clip(table - depth, 0, 0.15) / 0.15 --> resize 224x224 (no crop, D6) --> float16 .npy
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

DEPTH_SCALE = 10000.0      # raw units per metre
HEIGHT_CLIP_M = 0.15       # heights above 15 cm are clipped
BORDER_FRAC = 0.05         # outer 5% of the image is assumed to be table
IMAGE_SIZE = 224

# Food segmentation (E16, §8.3). The plate sits on a scale ~35-60 mm above the table border, so
# "height above table" marks the whole plate as food. Instead we fit a plane to the plate surface
# and call a pixel food when it rises FOOD_HEIGHT_M above that plane.
SUPPORT_MIN_M = 0.015      # pixels > 15 mm above the table = scale / plate / food ("support")
FOOD_HEIGHT_M = 0.008      # > 8 mm above the fitted plate plane counts as food
PLANE_KEEP_M = 0.005       # plane refit keeps points < 5 mm above the current plane (drops food)
PLANE_ITERS = 5
EDGE_ERODE_PX = 30         # ignore the outer band of the support region (plate rims, scale edge)


def read_depth_raw(path) -> np.ndarray:
    """Read a 16-bit depth PNG. Raises ValueError if the file is not 16-bit."""
    with Image.open(path) as im:
        im.load()
        raw = np.asarray(im)
    if raw.dtype != np.uint16:
        if raw.max() <= 255:
            raise ValueError(f"depth is not 16-bit: {path}")
        raw = raw.astype(np.uint16)
    if raw.ndim == 3:
        raw = raw[..., 0]
    return raw


def raw_to_metres(raw: np.ndarray) -> np.ndarray:
    """uint16 -> float32 metres; 0-valued pixels (holes) become NaN."""
    d = raw.astype(np.float32) / DEPTH_SCALE
    d[raw == 0] = np.nan
    return d


def table_depth(depth_m: np.ndarray, border_frac: float = BORDER_FRAC) -> float:
    """Median of the non-hole depth values in the outer border (§3.6 step 3)."""
    h, w = depth_m.shape
    bh, bw = max(1, int(h * border_frac)), max(1, int(w * border_frac))
    border = np.concatenate([depth_m[:bh].ravel(), depth_m[-bh:].ravel(),
                             depth_m[:, :bw].ravel(), depth_m[:, -bw:].ravel()])
    return float(np.nanmedian(border)) if np.isfinite(border).any() else float("nan")


def fill_holes(depth_m: np.ndarray, method: str = "nearest") -> np.ndarray:
    """Fill NaN holes (§3.6 step 2). 'nearest' = value of the closest valid pixel;
    'median' = nearest fill followed by a 5x5 median filter on the filled pixels only."""
    holes = ~np.isfinite(depth_m)
    if not holes.any():
        return depth_m.copy()
    if holes.all():
        return np.full_like(depth_m, np.nan)
    from scipy import ndimage
    idx = ndimage.distance_transform_edt(holes, return_distances=False, return_indices=True)
    out = depth_m[tuple(idx)]
    if method == "median":
        med = ndimage.median_filter(out, size=5)
        out = np.where(holes, med, out)
    return out.astype(np.float32)


def depth_to_height(raw: np.ndarray, table_m: float | None = None, fill: bool = False,
                    clip_m: float = HEIGHT_CLIP_M):
    """raw uint16 -> (height above table in metres, table depth). Holes stay NaN unless fill=True."""
    d = raw_to_metres(raw)
    if table_m is None:
        table_m = table_depth(d)
    if fill:
        d = fill_holes(d)
    h = np.clip(table_m - d, 0, clip_m)
    return h.astype(np.float32), table_m


def resize_float(arr: np.ndarray, size: int = IMAGE_SIZE) -> np.ndarray:
    """Bilinear resize of a float map to size x size (aspect ratio is NOT kept, matching D6 for RGB)."""
    return np.asarray(Image.fromarray(arr.astype(np.float32), mode="F").resize((size, size), Image.BILINEAR),
                      dtype=np.float32)


def height_map(raw: np.ndarray, size: int = IMAGE_SIZE) -> np.ndarray:
    """The model input of §3.6: hole-filled, normalised height in [0, 1], size x size, float32."""
    h, _ = depth_to_height(raw, fill=True)
    h = np.nan_to_num(h, nan=0.0) / HEIGHT_CLIP_M
    return np.clip(resize_float(h, size), 0, 1)


def height_above_plate(raw: np.ndarray):
    """Height of every pixel above the plate surface, plus the region where food can be.

    1. support = pixels > SUPPORT_MIN_M above the table (scale + plate + food), cleaned and
       eroded by EDGE_ERODE_PX so plate rims / scale edges are ignored;
    2. fit a plane z = a*x + b*y + c to the support pixels, then refit PLANE_ITERS times keeping
       only points < PLANE_KEEP_M above the plane, so food is pushed out and the plane settles
       on the plate surface (also absorbs a tilted plate / camera).
    Returns (height above plate in metres, NaN at holes; eroded support mask). If there is too
    little support (no plate found) the height is all-NaN and the mask all-False."""
    from scipy import ndimage
    h, _ = depth_to_height(raw, fill=False, clip_m=1.0)
    sup = np.isfinite(h) & (h > SUPPORT_MIN_M)
    sup = ndimage.binary_fill_holes(ndimage.binary_opening(sup, iterations=3))
    fit = sup & np.isfinite(h)
    if fit.sum() < 500:
        return np.full_like(h, np.nan), np.zeros_like(sup)
    H, W = h.shape
    yy, xx = np.mgrid[0:H, 0:W]
    x, y, z = xx[fit].astype(np.float64), yy[fit].astype(np.float64), h[fit].astype(np.float64)
    keep = np.ones_like(z, bool)
    for _ in range(PLANE_ITERS):
        coef, *_ = np.linalg.lstsq(np.c_[x[keep], y[keep], np.ones(keep.sum())], z[keep], rcond=None)
        keep = z - (coef[0] * x + coef[1] * y + coef[2]) < PLANE_KEEP_M
        if keep.sum() < 100:
            break
    plane = coef[0] * xx + coef[1] * yy + coef[2]
    region = ndimage.binary_erosion(sup, iterations=EDGE_ERODE_PX) if EDGE_ERODE_PX else sup
    return (h - plane).astype(np.float32), region


def depth_stats(raw: np.ndarray) -> dict:
    """Per-image quality stats used by the manifest (R7, E15, E16).

    food_area_ratio   fraction of image pixels that are food (> FOOD_HEIGHT_M above the plate plane)
    food_volume_mm    mean over the image of height above plate on food pixels (mm) — a volume
                      proxy: area ratio x mean food thickness
    food_height_mm    99.5th pct of food height above the plate (0 if no food pixels)
    max_height_mm     99.5th pct of height above the TABLE (incl. scale + plate) — checks the 15 cm clip"""
    h, tbl = depth_to_height(raw, fill=False)
    r, region = height_above_plate(raw)
    food = region & (np.nan_to_num(r, nan=-1.0) > FOOD_HEIGHT_M)
    nan = float("nan")
    ok = bool(region.any())
    return {
        "depth_hole_ratio": float((raw == 0).mean()),
        "table_depth_m": float(tbl),
        "food_area_ratio": float(food.mean()) if ok else nan,
        "food_volume_mm": float(np.where(food, r, 0).mean() * 1000) if ok else nan,
        "food_height_mm": (float(np.percentile(r[food], 99.5) * 1000) if food.any() else 0.0) if ok else nan,
        "max_height_mm": float(np.nanpercentile(h, 99.5) * 1000) if np.isfinite(h).any() else nan,
    }


def export_height(raw_path, out_path, size: int = IMAGE_SIZE) -> None:
    """Write the §3.6 height map as float16 .npy."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_path, height_map(read_depth_raw(raw_path), size).astype(np.float16))


def food_mask(raw: np.ndarray, size: int | None = None, dilate: int = 3) -> np.ndarray:
    """Binary food mask (> FOOD_HEIGHT_M above the plate plane, dilated) for the §8.3 background test."""
    from scipy import ndimage
    r, region = height_above_plate(raw)
    m = region & (np.nan_to_num(r, nan=-1.0) > FOOD_HEIGHT_M)
    if dilate:
        m = ndimage.binary_dilation(m, iterations=dilate)
    if size:
        m = np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize((size, size), Image.NEAREST)) > 127
    return m
