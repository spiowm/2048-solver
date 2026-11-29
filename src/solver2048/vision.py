"""Read 2048 tiles from a screenshot using calibrated cells and digit templates."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
from PIL import Image

PACKAGE_CONFIG_PATH = Path(__file__).with_name("config.json")
GRID = {
    "cx": [198, 414, 630, 846],
    "cy": [903, 1125, 1347, 1569],
    "empty_bright_max": 60,
    "crop_hx": 105,
    "crop_hy": 100,
    "phash_w": 20,
    "phash_h": 12,
    "max_hamming": 26,
}
GRID_BY_SIZE = {
    "1080x2400": {},
    "1080x2340": {"cx": [215, 431, 648, 864], "cy": [883, 1099, 1316, 1532]},
}


class VisionError(ValueError):
    pass


class UnknownTile(Exception):
    def __init__(self, row, col, crop_img, sig):
        self.row = row
        self.col = col
        self.crop_img = crop_img
        self.sig = sig
        super().__init__(f"unknown tile at r{row}c{col} aspect={sig[0]}")


def config_path():
    return Path(os.environ.get("SOLVER2048_CONFIG", ".local/config.json")).expanduser()


def load_config():
    path = config_path()
    if not path.is_file():
        path = PACKAGE_CONFIG_PATH
    return json.loads(path.read_text(encoding="utf-8"))


def save_config(cfg):
    path = config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")


def grid_for(size, cfg):
    width, height = size
    key = f"{width}x{height}"
    profiles = cfg.get("grid_by_size", {})
    if key not in GRID_BY_SIZE and key not in profiles:
        raise VisionError(
            f"No grid for {key}. Run solver2048 calibrate with the first and last tile centers."
        )
    grid = {**GRID, **cfg.get("grid", {}), **GRID_BY_SIZE.get(key, {}), **profiles.get(key, {})}
    for axis, limit, radius in (
        ("cx", width, max(grid["crop_hx"], grid.get("brightness_radius", 22))),
        ("cy", height, max(grid["crop_hy"], grid.get("brightness_radius", 22))),
    ):
        centers = grid[axis]
        if (
            len(centers) != 4
            or centers != sorted(set(centers))
            or radius < 1
            or centers[0] < radius
            or centers[-1] + radius > limit
        ):
            raise VisionError(f"The calibrated grid does not fit the {key} screenshot.")
    return grid


def calibrate(cfg, size, first, last):
    width, height = size
    distance_x = last[0] - first[0]
    distance_y = last[1] - first[1]
    if min(distance_x, distance_y) < 12:
        raise VisionError("Use the centers of the top-left and bottom-right cells, in that order.")
    grid = {
        "cx": [round(first[0] + i * distance_x / 3) for i in range(4)],
        "cy": [round(first[1] + i * distance_y / 3) for i in range(4)],
        "crop_hx": max(1, round(distance_x / 3 * 0.46)),
        "crop_hy": max(1, round(distance_y / 3 * 0.46)),
        "brightness_radius": max(1, round(min(distance_x, distance_y) / 3 * 0.10)),
    }
    key = f"{width}x{height}"
    profiles = {**cfg.get("grid_by_size", {}), key: grid}
    grid_for(size, {**cfg, "grid_by_size": profiles})
    cfg["grid_by_size"] = profiles


def _to_np(image):
    if isinstance(image, Image.Image):
        return np.asarray(image.convert("RGB")).astype(np.int32)
    return image.astype(np.int32)


def _cell_center_brightness(arr, cx, cy, r=22):
    patch = arr[cy - r : cy + r, cx - r : cx + r]
    return float(patch.mean())


def _digit_signature(arr, cx, cy, grid):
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


# Typical digit widths, used to reject an implausible template label.
_ASPECT_BUCKETS = {1: (2, 4), 2: (5, 7), 3: (8, 10), 4: (11, 15)}


def aspect_matches_value(value, aspect):
    lo, hi = _ASPECT_BUCKETS.get(len(str(int(value))), (0, 99))
    return lo <= aspect <= hi


def _crop_image(arr, cx, cy, grid):
    hx, hy = grid["crop_hx"], grid["crop_hy"]
    crop = arr[cy - hy : cy + hy, cx - hx : cx + hx].astype(np.uint8)
    return Image.fromarray(crop)


def read_board(image, cfg=None):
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
    unknowns is a list of (row, col, signature, crop_image).
    """
    cfg = load_config() if cfg is None else cfg
    arr = _to_np(image)
    grid = grid_for((arr.shape[1], arr.shape[0]), cfg)
    templates = cfg.get("templates", [])
    max_ham = grid["max_hamming"]
    radius = grid.get("brightness_radius", 22)

    board = [[0] * 4 for _ in range(4)]
    unknowns = []
    for r in range(4):
        cy = grid["cy"][r]
        for c in range(4):
            cx = grid["cx"][c]
            bright = _cell_center_brightness(arr, cx, cy, radius)
            if bright < grid["empty_bright_max"]:
                continue
            sig = _digit_signature(arr, cx, cy, grid)
            value = _match_value(sig, templates, max_ham)
            if value is not None:
                board[r][c] = value
            else:
                unknowns.append((r, c, sig, _crop_image(arr, cx, cy, grid)))
    return board, unknowns
