"""Command-line tools for inspecting a 2048 board and choosing one move."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

from PIL import Image

from . import adb, solver, vision

DIRECTIONS = {name: direction for direction, name in solver.DIR_NAMES.items()}
SWIPE_VECTORS = {"up": (0, -1), "down": (0, 1), "left": (-1, 0), "right": (1, 0)}


def _capture(image_path):
    if image_path is None:
        return adb.Device().screencap()
    with Image.open(image_path) as image:
        return image.convert("RGB")


def _read(image):
    cfg = vision.load_config()
    try:
        board = vision.read_board(image, cfg)
    except vision.UnknownTile as tile:
        pending = vision.config_path().with_suffix(".pending.json")
        crop = pending.with_suffix(".png")
        pending.parent.mkdir(parents=True, exist_ok=True)
        tile.crop_img.save(crop)
        pending.write_text(json.dumps({"aspect": tile.sig[0], "bits": format(tile.sig[1], "x")}))
        raise vision.VisionError(
            f"Unknown tile at row {tile.row + 1}, column {tile.col + 1}. "
            f"Inspect {crop}. If it contains a clear tile, run solver2048 seed VALUE."
        ) from tile
    if not any(any(row) for row in board):
        raise vision.VisionError("The board is empty. Open a game or check the grid calibration.")
    return board, cfg


def _print_board(board):
    for row in board:
        print(" ".join(f"{value:>5}" for value in row))


def _read_command(args):
    board, _ = _read(_capture(args.image))
    _print_board(board)


def _native_moves(board, args):
    command = [args.native_bin, "serve", "--nn", str(args.weights), "--depth", str(args.depth)]
    try:
        result = subprocess.run(
            command,
            input=f"{board:016x}\n",
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
    except FileNotFoundError as exc:
        raise ValueError(
            f"Rust engine not found at {args.native_bin}. Build it or use --native-bin."
        ) from exc
    except subprocess.TimeoutExpired as exc:
        raise ValueError("The Rust engine timed out.") from exc
    if result.returncode:
        raise ValueError(
            result.stderr.strip() or f"The Rust engine exited with {result.returncode}."
        )
    ranked = [int(direction) for direction in result.stdout.split()]
    if ranked == [-1]:
        return []
    if not ranked or not all(direction in solver.DIR_NAMES for direction in ranked):
        raise ValueError("The Rust engine returned an invalid move list.")
    return ranked


def _suggest_command(args):
    board, _ = _read(_capture(args.image))
    _print_board(board)
    bitboard = solver.board_from_values(board)
    if solver.contains_2048(bitboard):
        print("The game has ended with 2048.")
        return
    if args.weights is None:
        moves = [direction for direction, _ in solver.ranked_moves(bitboard)]
    else:
        moves = _native_moves(bitboard, args)
    if moves:
        print("Ranked moves:", ", ".join(solver.DIR_NAMES[direction] for direction in moves))
    else:
        print("No legal moves.")


def _swipe_command(args):
    device = adb.Device()
    image = device.screencap()
    board, cfg = _read(image)
    bitboard = solver.board_from_values(board)
    if solver.contains_2048(bitboard):
        raise vision.VisionError("The game has already ended with 2048.")
    if solver.execute_move(bitboard, DIRECTIONS[args.direction]) == bitboard:
        raise vision.VisionError(f"Swiping {args.direction} would leave the board unchanged.")
    grid = vision.grid_for(image.size, cfg)
    left, right = grid["cx"][0], grid["cx"][-1]
    top, bottom = grid["cy"][0], grid["cy"][-1]
    cx, cy = (left + right) // 2, (top + bottom) // 2
    span = min(right - left, bottom - top) // 2
    dx, dy = SWIPE_VECTORS[args.direction]
    device.swipe(cx - dx * span, cy - dy * span, cx + dx * span, cy + dy * span)
    print(f"Swiped {args.direction}.")


def _seed_command(args):
    pending = vision.config_path().with_suffix(".pending.json")
    if not pending.is_file():
        raise ValueError("No pending tile. Run solver2048 read first.")
    tile = json.loads(pending.read_text())
    bits = int(tile["bits"], 16)
    if not bits or not vision.aspect_matches_value(args.value, tile["aspect"]):
        raise ValueError("The saved crop does not match that tile value. Capture a clearer frame.")
    cfg = vision.load_config()
    vision.add_template(cfg, args.value, (tile["aspect"], bits, None))
    vision.save_config(cfg)
    pending.unlink()
    pending.with_suffix(".png").unlink(missing_ok=True)
    print(f"Saved template for {args.value} to {vision.config_path()}.")


def _calibrate_command(args):
    image = _capture(args.image)
    cfg = vision.load_config()
    vision.calibrate(cfg, image.size, args.first, args.last)
    vision.save_config(cfg)
    width, height = image.size
    print(
        f"Saved the {width}x{height} grid to {vision.config_path()}. Check it with solver2048 read."
    )


def _tile_value(text):
    value = int(text)
    if value < 2 or value > 2048 or value & (value - 1):
        raise argparse.ArgumentTypeError("expected a power of two from 2 to 2048")
    return value


def _search_depth(text):
    depth = int(text)
    if depth < 1:
        raise argparse.ArgumentTypeError("expected a positive depth")
    return depth


def _add_image_option(parser):
    parser.add_argument("--image", type=Path, help="use a saved screenshot instead of ADB")


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="solver2048",
        description="Inspect a 2048 board, rank moves, or send one chosen swipe on Android.",
        epilog="ADB_SERIAL selects a device. SOLVER2048_CONFIG sets the local vision config path.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    read = commands.add_parser("read", help="print the board")
    _add_image_option(read)
    read.set_defaults(handler=_read_command)

    suggest = commands.add_parser("suggest", help="rank moves for the current board")
    _add_image_option(suggest)
    suggest.add_argument("--weights", type=Path, help="use the Rust engine with this checkpoint")
    suggest.add_argument(
        "--native-bin",
        default=os.environ.get("NATIVE_BIN", "native/target/release/solver2048"),
        help="path to the Rust executable (default: %(default)s)",
    )
    suggest.add_argument(
        "--depth", type=_search_depth, default=3, help="Rust search depth (default: 3)"
    )
    suggest.set_defaults(handler=_suggest_command)

    swipe = commands.add_parser("swipe", help="send one manually selected swipe")
    swipe.add_argument("direction", choices=DIRECTIONS)
    swipe.set_defaults(handler=_swipe_command)

    seed = commands.add_parser("seed", help="label the last unknown tile")
    seed.add_argument("value", type=_tile_value)
    seed.set_defaults(handler=_seed_command)

    calibrate = commands.add_parser("calibrate", help="save tile centers for a display size")
    _add_image_option(calibrate)
    calibrate.add_argument(
        "--first", nargs=2, type=int, metavar=("X", "Y"), required=True, help="top-left cell center"
    )
    calibrate.add_argument(
        "--last",
        nargs=2,
        type=int,
        metavar=("X", "Y"),
        required=True,
        help="bottom-right cell center",
    )
    calibrate.set_defaults(handler=_calibrate_command)

    args = parser.parse_args(argv)
    try:
        args.handler(args)
    except (adb.ADBError, OSError, ValueError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
