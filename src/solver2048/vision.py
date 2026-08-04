"""
Vision: read the monobank 2048 board from a phone screenshot.

Strategy (no OCR / no system deps, just numpy+PIL):
  * The board is a fixed 4x4 grid at known cell centers (calibrated once from a
    screenshot; see GRID below). Auto-refine is available but the app UI does
    not move, so hardcoded geometry is reliable.
  * Empty vs occupied: mean brightness at the cell center.
  * Tile value: a perceptual hash of the digit shape (downscaled+thresholded
    crop). The rendered number is pixel-stable per value, so the same value
    always yields the same hash. The hash->value map is learned online and
    persisted to config.json. A never-before-seen value (each of 8,16,...,4096
    appears at most once as a "new" tile) is flagged as UnknownTile so it can
    be identified once by looking at the saved crop, then cached forever.
"""

from __future__ import annotations

import json
import os

import numpy as np
from PIL import Image

PACKAGE_CONFIG_PATH = os.path.join(os.path.dirname(__file__), "config.json")
PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
CONFIG_PATH = os.environ.get(
    "SOLVER2048_CONFIG", os.path.join(PROJECT_DIR, ".local", "config.json")
)

# Calibrated on 1080x2400 screenshots of com.ftband.monogame.Game2028Activity.
GRID = {
    "cx": [198, 414, 630, 846],  # column centers (x)
    "cy": [903, 1125, 1347, 1569],  # row centers (y)
    "cell": 216,  # cell pitch (px)
    "empty_bright_max": 60,  # center brightness below this => empty cell
    # digit crop half-extents around a cell center (< half cell pitch so we
    # never capture a neighbouring tile's digit)
    "crop_hx": 105,
    "crop_hy": 100,
    # perceptual-hash grid
    "phash_w": 20,
    "phash_h": 12,
    "max_hamming": 26,  # accept a template match within this bit distance
    # score region (x0,y0,x1,y1) — "Рахунок" number, refined in calibrate step
    "score_box": [70, 400, 470, 500],
}


class UnknownTile(Exception):
    def __init__(self, row, col, crop_img, sig):
        self.row = row
        self.col = col
        self.crop_img = crop_img
        self.sig = sig
        super().__init__(f"unknown tile at r{row}c{col} aspect={sig[0]}")


def load_config():
    path = CONFIG_PATH if os.path.exists(CONFIG_PATH) else PACKAGE_CONFIG_PATH
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {"grid": GRID, "templates": []}


def save_config(cfg):
    os.makedirs(os.path.dirname(CONFIG_PATH), exist_ok=True)
    with open(CONFIG_PATH, "w") as f:
        json.dump(cfg, f, indent=2)


def _to_np(image):
    if isinstance(image, Image.Image):
        return np.asarray(image.convert("RGB")).astype(np.int32)
    return image.astype(np.int32)


def _cell_center_brightness(arr, cx, cy, r=22):
    patch = arr[cy - r : cy + r, cx - r : cx + r]
    return float(patch.mean())


def _digit_signature(arr, cx, cy, grid, clean_components=False):
    """Translation/scale-invariant signature of the digit shape at a cell.

    Isolate the bright (white) digit pixels, crop tightly to their bounding box,
    resize to a fixed grid and threshold to a bit pattern. Normalizing by the
    digit's own bbox makes the signature invariant to small centering errors.
    Returns (aspect, bits_int, nbits). Matching is by Hamming distance (see
    `_match_value`) so sub-pixel anti-aliasing jitter of a few bits is tolerated
    while different digits (which differ in dozens of bits) stay distinct.
    """
    hx, hy = grid["crop_hx"], grid["crop_hy"]
    crop = arr[cy - hy : cy + hy, cx - hx : cx + hx]
    # Isolate the WHITE digit via the per-pixel min channel: white text has a
    # high min(R,G,B) (~230+), while every tile background colour (grey, orange,
    # blue, ...) has a low min channel. A brightness threshold would wrongly
    # include bright backgrounds (orange/yellow tiles), so use whiteness.
    whiteness = crop.min(axis=2)
    thr = max(150.0, whiteness.max() * 0.6)
    mask = whiteness > thr
    if clean_components:
        mask = _remove_small_components(mask)
    ys, xs = np.where(mask)
    w, h = grid["phash_w"], grid["phash_h"]
    if len(xs) < 8:  # essentially no digit
        return (0, 0, w * h)
    x0, x1 = xs.min(), xs.max()
    y0, y1 = ys.min(), ys.max()
    bw, bh = int(x1 - x0 + 1), int(y1 - y0 + 1)
    aspect = round(bw / bh * 4)  # quantized aspect -> digit count signal
    box = mask[y0 : y1 + 1, x0 : x1 + 1].astype(np.uint8) * 255
    img = Image.fromarray(box).resize((w, h), Image.BILINEAR)
    small = np.asarray(img).astype(np.float32)
    bits = (small > 127).astype(np.uint8).flatten()
    val = 0
    for b in bits:
        val = (val << 1) | int(b)
    return (aspect, val, w * h)


def _remove_small_components(mask):
    """Discard isolated H.264 speckles before computing the digit bbox.

    Screenrecord compression occasionally turns a few shadow pixels near the
    crop edge white. A single such pixel can greatly enlarge the tight bbox and
    destroy the otherwise stable perceptual hash. Real glyph components contain
    hundreds of connected pixels; observed compression artifacts contain 1–20.
    """
    height, width = mask.shape
    seen = np.zeros(mask.shape, dtype=np.bool_)
    components = []
    for y, x in zip(*np.where(mask)):
        if seen[y, x]:
            continue
        seen[y, x] = True
        stack = [(int(y), int(x))]
        component = []
        while stack:
            cy, cx = stack.pop()
            component.append((cy, cx))
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dx == 0 and dy == 0:
                        continue
                    ny, nx = cy + dy, cx + dx
                    if 0 <= ny < height and 0 <= nx < width and mask[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True
                        stack.append((ny, nx))
        components.append(component)
    if not components:
        return mask
    min_size = max(8, int(max(map(len, components)) * 0.05))
    cleaned = np.zeros(mask.shape, dtype=np.bool_)
    for component in components:
        if len(component) >= min_size:
            ys, xs = zip(*component)
            cleaned[ys, xs] = True
    return cleaned


def _match_value(sig, templates, max_hamming):
    """Return the value of the closest template within max_hamming, else None."""
    aspect, bits, _nbits = sig
    best_val = None
    best_dist = max_hamming + 1
    for t in templates:
        if abs(t["aspect"] - aspect) > 2:
            continue
        dist = (int(t["bits"], 16) ^ bits).bit_count()
        if dist < best_dist:
            best_dist = dist
            best_val = t["value"]
    return best_val if best_dist <= max_hamming else None


def add_template(cfg, value, sig):
    aspect, bits, _ = sig
    cfg.setdefault("templates", []).append(
        {"value": int(value), "aspect": int(aspect), "bits": format(bits, "x")}
    )


# Quantized-aspect buckets per digit count (measured: 1-digit~3, 2-digit~6,
# 3-digit~9, 4-digit~12). Used to sanity-check an auto-seeded value.
_ASPECT_BUCKETS = {1: (2, 4), 2: (5, 7), 3: (8, 10), 4: (11, 15)}


def aspect_matches_value(value, aspect):
    lo, hi = _ASPECT_BUCKETS.get(len(str(int(value))), (0, 99))
    return lo <= aspect <= hi


def _crop_image(arr, cx, cy, grid):
    hx, hy = grid["crop_hx"], grid["crop_hy"]
    crop = arr[cy - hy : cy + hy, cx - hx : cx + hx].astype(np.uint8)
    return Image.fromarray(crop)


def read_board(image, cfg=None, learn=True):
    """Return a 4x4 list of tile values (0 = empty).

    Raises UnknownTile if an occupied cell's digit hash is not in the map.
    """
    board, unknowns = read_board_annotated(image, cfg)
    if unknowns:
        r, c, sig, crop = unknowns[0]
        raise UnknownTile(r, c, crop, sig)
    return board


def read_board_annotated(image, cfg=None):
    """Like read_board but collects unknown cells instead of raising.

    Returns (board, unknowns) where board has 0 for empty/unknown cells and
    unknowns is a list of (row, col, sig, crop_img). Lets the caller auto-seed
    a genuinely new tile value (see main.capture_and_read)."""
    cfg = cfg or load_config()
    grid = cfg.get("grid", GRID)
    templates = cfg.get("templates", [])
    max_ham = grid.get("max_hamming", 26)
    arr = _to_np(image)

    board = [[0] * 4 for _ in range(4)]
    unknowns = []
    for r in range(4):
        cy = grid["cy"][r]
        for c in range(4):
            cx = grid["cx"][c]
            bright = _cell_center_brightness(arr, cx, cy)
            if bright < grid["empty_bright_max"]:
                continue
            sig = _digit_signature(arr, cx, cy, grid)
            value = _match_value(sig, templates, max_ham)
            if value is None:
                # The common path is the cheap raw hash. Only pay for connected
                # component cleanup when compression speckles made it unknown.
                cleaned_sig = _digit_signature(arr, cx, cy, grid, clean_components=True)
                cleaned_value = _match_value(cleaned_sig, templates, max_ham)
                if cleaned_value is not None:
                    sig, value = cleaned_sig, cleaned_value
            if value is not None:
                board[r][c] = value
            else:
                unknowns.append((r, c, sig, _crop_image(arr, cx, cy, grid)))
    return board, unknowns


def read_all_crops(image, cfg=None):
    """Debug helper: return {(r,c): (brightness, sig, PIL crop)} for every cell."""
    cfg = cfg or load_config()
    grid = cfg.get("grid", GRID)
    arr = _to_np(image)
    out = {}
    for r in range(4):
        cy = grid["cy"][r]
        for c in range(4):
            cx = grid["cx"][c]
            bright = _cell_center_brightness(arr, cx, cy)
            sig = _digit_signature(arr, cx, cy, grid)
            out[(r, c)] = (round(bright, 1), sig, _crop_image(arr, cx, cy, grid))
    return out


def hamming(sig_a, sig_b):
    return (sig_a[1] ^ sig_b[1]).bit_count()


if __name__ == "__main__":
    import sys

    path = sys.argv[1] if len(sys.argv) > 1 else "screen/Screenshot_20260712-135627.png"
    img = Image.open(path)
    cfg = load_config()
    crops = read_all_crops(img, cfg)
    print(f"{path}  ({img.size})")
    occupied = []
    for r in range(4):
        line = []
        for c in range(4):
            b, sig, _ = crops[(r, c)]
            is_occ = b >= cfg.get("grid", GRID)["empty_bright_max"]
            line.append(f"{'#' if is_occ else '.'}{b:>5.0f}")
            if is_occ:
                occupied.append(((r, c), sig))
        print("  ".join(line))
    print("\noccupied signatures:")
    for (r, c), sig in occupied:
        print(f"  r{r}c{c}: aspect={sig[0]} bits={sig[1]:x}")
    if len(occupied) >= 2:
        print("\npairwise Hamming distances:")
        for i in range(len(occupied)):
            for j in range(i + 1, len(occupied)):
                d = hamming(occupied[i][1], occupied[j][1])
                print(f"  {occupied[i][0]} vs {occupied[j][0]}: {d}")
