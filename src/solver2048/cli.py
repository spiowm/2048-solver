"""
Main game loop: drive the monobank 2048 game on the phone with the expectimax
solver until the game ends (or hits the ~50k score ceiling).

Loop: screencap -> read_board -> ranked_moves -> swipe -> wait -> re-read ->
verify the board changed. If a move doesn't register, fall back to the next
ranked move. Unknown tiles (a never-seen value) stop the run so they can be
identified once and cached (see `seed` subcommand).

Usage:
    solver2048 play        # play until game over / ceiling
    solver2048 seed 8      # label the last pending unknown crop as value 8
    solver2048 read        # one-shot: capture + print the current board
    solver2048 swipe up    # send a single swipe (for tuning)
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time

from . import adb, solver, vision

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
RUN_DIR = os.path.join(PROJECT_DIR, "run")
CROP_DIR = os.path.join(RUN_DIR, "crops")
PENDING_PATH = os.path.join(RUN_DIR, "pending.json")
LOG_PATH = os.path.join(RUN_DIR, "play.log")
TRACE_PATH = os.path.join(RUN_DIR, "moves.jsonl")

# Swipe geometry, derived from the calibrated grid (board center + amplitude).
BOARD_CX = 522
BOARD_CY = 1236
SWIPE_AMP = 300
SWIPE_DURATION_MS = 60
ANIM_WAIT_S = float(os.environ.get("ANIM_WAIT_S", "0.15"))

DIR_VEC = {
    solver.UP: (0, 1, 0, -1),
    solver.DOWN: (0, -1, 0, 1),
    solver.LEFT: (1, 0, -1, 0),
    solver.RIGHT: (-1, 0, 1, 0),
}

# Native n-tuple move server (stronger + faster than the Python solver).
NATIVE_BIN = os.environ.get(
    "NATIVE_BIN",
    os.path.join(PROJECT_DIR, "native", "target", "release", "solver2048"),
)
NN_WEIGHTS = os.environ.get("NN_WEIGHTS", os.path.join(PROJECT_DIR, ".local", "weights.bin"))
NN_DEPTH = int(os.environ.get("NN_DEPTH", "3"))
KNOWN_RNG_STATE = os.environ.get("KNOWN_RNG_STATE")
KNOWN_RNG_REMAINING = int(os.environ.get("KNOWN_RNG_REMAINING", "0"))
KNOWN_SEARCH_DEPTH = int(os.environ.get("KNOWN_SEARCH_DEPTH", "10"))
BATCH_POS_ENV = os.environ.get("BATCH_POS")
RNG_CRACKER = os.environ.get("RNG_CRACKER", os.path.join(PROJECT_DIR, "tools", "crack_rng"))
KNOWN_BLIND_VERIFY_EVERY = int(os.environ.get("KNOWN_BLIND_VERIFY_EVERY", "0"))

# Deliberate game-ending threshold: est + final-merge points must clear this to
# guarantee actual score > 50,400 (leaderboard #1 is 50,360) after the spawned-4
# correction (actual = est - 4 * #4spawns ≈ est - 0.4*moves).
CASHOUT_THRESHOLD = int(os.environ.get("CASHOUT_THRESHOLD", "51400"))


class NativeMoveServer:
    """Persistent `solver2048 serve` process: query ranked move dirs per board.

    Loads the 48MB n-tuple weights once; per move we send the board hex and read
    a space-separated best-first list of directions (0=up,1=down,2=left,3=right).
    """

    def __init__(self, weights=NN_WEIGHTS, depth=NN_DEPTH):
        import subprocess

        self.proc = subprocess.Popen(
            [NATIVE_BIN, "serve", "--nn", weights, "--depth", str(depth)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )

    def ranked(self, bit, rng_state=None, rng_remaining=0):
        if rng_state is not None and rng_remaining > 0:
            self.proc.stdin.write(f"{bit:016x} {rng_state} {rng_remaining} {KNOWN_SEARCH_DEPTH}\n")
        else:
            self.proc.stdin.write(f"{bit:016x}\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline().strip()
        dirs = [int(x) for x in line.split()] if line else []
        return [d for d in dirs if d >= 0]

    def close(self):
        try:
            self.proc.stdin.write("quit\n")
            self.proc.stdin.flush()
            self.proc.wait(timeout=3)
        except (BrokenPipeError, OSError, subprocess.TimeoutExpired):
            self.proc.kill()


def _ensure_dirs():
    os.makedirs(CROP_DIR, exist_ok=True)


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG_PATH, "a") as f:
        f.write(line + "\n")


def trace(event, **fields):
    """Append a replayable, machine-readable event for every live action."""
    record = {"ts": time.time(), "event": event, **fields}
    with open(TRACE_PATH, "a") as f:
        f.write(json.dumps(record, separators=(",", ":")) + "\n")


def do_swipe(dev, direction):
    sx, sy, ex, ey = DIR_VEC[direction]
    x1 = BOARD_CX + sx * SWIPE_AMP
    y1 = BOARD_CY + sy * SWIPE_AMP
    x2 = BOARD_CX + ex * SWIPE_AMP
    y2 = BOARD_CY + ey * SWIPE_AMP
    dev.swipe(x1, y1, x2, y2, SWIPE_DURATION_MS)


def boards_equal(a, b):
    return a == b


def spawn_constraint(predicted, actual):
    """Return (empty_count, row-major spawn index, 2|4), or None."""
    empties = [(r, c) for r in range(4) for c in range(4) if predicted[r][c] == 0]
    spawned = [(r, c, actual[r][c]) for r, c in empties if actual[r][c] in (2, 4)]
    if len(spawned) != 1:
        return None
    r, c, value = spawned[0]
    return len(empties), empties.index((r, c)), value


def crack_rng(observations):
    """Recover the unique Mulberry32 state after observed batch spawns."""
    if not os.path.isfile(RNG_CRACKER):
        return None
    payload = "".join(f"{q} {index} {value}\n" for q, index, value in observations)
    try:
        proc = subprocess.run(
            [RNG_CRACKER],
            input=payload,
            text=True,
            capture_output=True,
            timeout=20,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    match = re.search(
        r"matches=(\d+) state_before=(\d+) state_after=(\d+)",
        proc.stdout,
    )
    if not match or int(match.group(1)) != 1:
        return None
    return int(match.group(3))


def known_spawn(bit, state):
    """Apply the exact next Monobank spawn and return (board, state_after)."""
    mask = 0xFFFFFFFF

    def draw(current, maximum):
        current = (current + 0x6D2B79F5) & mask
        s = current
        value = ((s ^ (s >> 15)) * (s | 1)) & mask
        value ^= (value + (((value ^ (value >> 7)) * (value | 61)) & mask)) & mask
        return current, ((value ^ (value >> 14)) & mask) % maximum

    empties = [i for i in range(16) if ((bit >> (4 * i)) & 0xF) == 0]
    state, index = draw(state, len(empties))
    state, value_roll = draw(state, 10000)
    exponent = 1 if value_roll < 9000 else 2
    return bit | (exponent << (4 * empties[index])), state


def matches_predicted_spawn(board, predicted):
    """True iff board is exact afterstate + one random 2/4 spawn."""
    spawns = 0
    for r in range(4):
        for c in range(4):
            actual, expected = board[r][c], predicted[r][c]
            if expected:
                if actual != expected:
                    return False
            elif actual:
                if actual not in (2, 4):
                    return False
                spawns += 1
    return spawns == 1


def capture_and_read(
    dev, cfg, game_max=0, predicted=None, retries=12, retry_delay=0.25, force_png=False
):
    """Screencap + read_board with retries.

    The animated cat above the board intermittently drapes a paw over top-row
    tiles, occluding a digit. Because the cat moves, a fresh capture a moment
    later is usually clear -> retry. A genuinely new tile value stays unknown
    across every retry (stable signature), so only then do we stop for seeding.
    Returns (board, image) on success, or (None, image) after persisting the
    pending crop for one-time identification.
    """
    if os.environ.get("ADB_FAST_STREAM") == "1" and not force_png:
        # ScreenStream already blocks until a newer 15-fps frame is available.
        # The PNG path needs 250 ms between expensive captures; adding that
        # delay here merely skips several useful live frames per retry.
        retry_delay = min(retry_delay, 0.03)
        # The cat can cover a newly spawned tile longer than the old 12-frame
        # window. In particular, if a 4 spawns on a predicted-empty cell we
        # must wait until its digit is visible instead of assuming the usual 2.
        # Sixty live frames are still only a few seconds and preserve exactness.
        if predicted is not None:
            retries = max(retries, 60)
    last = None
    for _ in range(retries):
        img = dev.screencap(force_png=force_png)
        board, unknowns = vision.read_board_annotated(img, cfg)
        if not unknowns:
            if predicted is None or matches_predicted_spawn(board, predicted):
                return board, img
            # Stale, mid-animation, or compression-misclassified frame. The
            # exact game transition invariant is stronger than tile OCR.
            last = (board, unknowns, img)
            time.sleep(retry_delay)
            continue
        last = (board, unknowns, img)
        time.sleep(retry_delay)

    if last is None:
        return None, None
    board, unknowns, img = last

    if not unknowns and predicted is not None:
        log(
            f"no valid predicted+spawn frame across {retries} frames -> "
            "stopping before state corruption"
        )
        trace("transition_validation_failed", predicted=predicted, observed=board)
        return None, img

    # More unknowns than the cat paw can cover (<=2 top-row cells) means a bad
    # frame: screen off, a secure/overlay window, or a mid-cascade animation
    # that never settled. Do NOT fill from predicted (that would corrupt state);
    # stop cleanly so the run can be resumed from a real read.
    if len(unknowns) > 2:
        _ensure_dirs()
        img.save(os.path.join(RUN_DIR, f"badframe_{int(time.time())}.png"))
        log(
            f"{len(unknowns)} unknown cells across {retries} frames -> bad frame "
            f"(screen off / overlay). Stopping without corrupting state."
        )
        return None, None

    # Primary resolution: the predicted post-move board. execute_move computes
    # every non-spawn cell exactly (incl. newly merged high values), so an
    # occluded tile (cat paw over the top row) is filled from `predicted`. When
    # the crop is a clean digit (aspect matches the known value) we also seed a
    # template for it -- labelled by the exact predicted value, and the aspect
    # check ensures we never seed the cat paw. Only the random 2/4 spawn is not
    # in predicted.
    # Only trust `predicted` if the move actually registered: every readable
    # non-empty cell must agree with predicted (the spawn sits on a predicted-
    # empty cell). Otherwise the swipe failed / desynced and predicted is wrong.
    consistent = predicted is not None and all(
        board[r][c] == predicted[r][c]
        for r in range(4)
        for c in range(4)
        if board[r][c] > 0 and predicted[r][c] > 0
    )

    if consistent:
        seeded = False
        unresolved = []
        for r, c, sig, crop in unknowns:
            v = predicted[r][c]
            if v > 0:
                board[r][c] = v
                if vision.aspect_matches_value(v, sig[0]):
                    vision.add_template(cfg, v, sig)
                    seeded = True
                    _ensure_dirs()
                    crop.save(os.path.join(CROP_DIR, f"seen_{v}_{int(time.time())}.png"))
                    log(f"seeded {v} from predicted at r{r}c{c} (aspect={sig[0]})")
            else:
                unresolved.append((r, c, sig, crop))
        if seeded:
            vision.save_config(cfg)
        if not unresolved:
            if matches_predicted_spawn(board, predicted):
                return board, img
            log("resolved occlusion failed predicted+spawn validation")
            return None, img
        # Remaining unknowns sit where predicted is empty: an occluded 2/4 spawn.
        # Assume 2 (90% of spawns); a wrong guess self-corrects on the next read.
        for r, c, sig, crop in unresolved:
            board[r][c] = 2
            log(f"occluded spawn at r{r}c{c} -> assumed 2")
        if matches_predicted_spawn(board, predicted):
            return board, img
        log("assumed occluded spawn failed predicted+spawn validation")
        return None, img

    # No predicted board (initial read only): a stable single unknown is the new
    # game maximum, value = 2x the running max, aspect-checked against a misread.
    known = [v for row in board for v in row if v > 0]
    # Mid-game fast-stream starts have no trustworthy predicted state and H.264
    # plus the cat can make (say) an existing 128 look like a never-seen 32.
    # Never infer a new maximum in that situation. A fresh 2+2/4 board already
    # has templates and needs no auto-seeding; later live reads have `predicted`.
    if len(unknowns) == 1 and known and os.environ.get("ADB_FAST_STREAM") != "1":
        r, c, sig, crop = unknowns[0]
        new_val = 2 * max(max(known), game_max)
        if vision.aspect_matches_value(new_val, sig[0]):
            vision.add_template(cfg, new_val, sig)
            vision.save_config(cfg)
            _ensure_dirs()
            crop.save(os.path.join(CROP_DIR, f"seen_{new_val}_{int(time.time())}.png"))
            board[r][c] = new_val
            log(
                f"AUTO-SEEDED new tile {new_val} at r{r}c{c} "
                f"(2x max({max(known)},{game_max}); aspect={sig[0]})"
            )
            return board, img
        log(f"unknown r{r}c{c} rejected auto-seed (candidate={new_val}, aspect={sig[0]}) -> manual")

    # Ambiguous / guard failed -> stop for manual seeding.
    r, c, sig, crop = unknowns[0]
    _ensure_dirs()
    crop_path = os.path.join(CROP_DIR, f"pending_r{r}c{c}_{int(time.time())}.png")
    crop.save(crop_path)
    import json

    with open(PENDING_PATH, "w") as f:
        json.dump(
            {"row": r, "col": c, "crop": crop_path, "aspect": sig[0], "bits": format(sig[1], "x")},
            f,
        )
    log(
        f"UNKNOWN TILE (stable, ambiguous) at r{r}c{c} -> {crop_path}. "
        "Identify it, then run:  solver2048 seed <value>"
    )
    return None, img


def cmd_seed(value):
    import json

    with open(PENDING_PATH) as f:
        pend = json.load(f)
    cfg = vision.load_config()
    sig = (pend["aspect"], int(pend["bits"], 16), None)
    vision.add_template(cfg, int(value), sig)
    vision.save_config(cfg)
    os.remove(PENDING_PATH)
    log(
        f"seeded value {value} (aspect={pend['aspect']}). templates now: "
        f"{sorted(t['value'] for t in cfg['templates'])}"
    )


def cmd_read():
    dev = adb.Device()
    dev.ensure_connected()
    cfg = vision.load_config()
    board, _ = capture_and_read(dev, cfg, force_png=os.environ.get("ADB_FAST_STREAM") == "1")
    if board is None:
        return
    for row in board:
        print(" ".join(f"{v:>5}" for v in row))
    print("max tile:", max(max(r) for r in board))


def cmd_swipe(direction_name):
    name_to_dir = {"up": solver.UP, "down": solver.DOWN, "left": solver.LEFT, "right": solver.RIGHT}
    dev = adb.Device()
    dev.ensure_connected()
    do_swipe(dev, name_to_dir[direction_name])
    print("swiped", direction_name)


def cmd_play(use_native=False):
    _ensure_dirs()
    dev = adb.Device()
    dev.ensure_connected()
    cfg = vision.load_config()

    server = NativeMoveServer() if use_native else None
    log(f"solver = {'native n-tuple (serve)' if server else 'python linear'}")

    known_state = int(KNOWN_RNG_STATE) if KNOWN_RNG_STATE is not None else None
    known_remaining = KNOWN_RNG_REMAINING
    if BATCH_POS_ENV is not None:
        batch_pos = int(BATCH_POS_ENV) % 30
    elif known_state is not None and known_remaining > 0:
        batch_pos = (30 - known_remaining) % 30
    else:
        batch_pos = None
    rng_observations = []

    def ranked_dirs(b):
        if server:
            return server.ranked(b, known_state, known_remaining)
        return [d for d, _v in solver.ranked_moves(b)]

    # Establish an exact initial state with lossless PNG. Subsequent reads may
    # use the low-latency H.264 stream: their board is validated against the
    # exact predicted afterstate plus one 2/4 spawn.
    board, _ = capture_and_read(dev, cfg, force_png=os.environ.get("ADB_FAST_STREAM") == "1")
    if board is None:
        return
    bit = solver.board_from_values(board)
    moves = 0
    stuck = 0
    game_max = solver.max_tile(bit)
    t0 = time.time()
    run_id = f"{int(t0)}-{os.getpid()}"
    log(f"start. board max={game_max} score_est={solver.total_score_estimate(bit)}")
    trace(
        "start",
        run_id=run_id,
        board=f"{bit:016x}",
        values=board,
        score_est=solver.total_score_estimate(bit),
        game_max=game_max,
    )

    adb_errors = 0
    img = None
    while True:
        try:
            # --- CASH-OUT: score is monotonic, so the only risk is dying in a
            # bad configuration. If some swipe ENDS the game (forms 2048) and
            # its merge points push the total over the target with margin for
            # spawned 4s (actual = est - 4*#4spawns), take it immediately: a
            # guaranteed >50k beats an uncertain continuation.
            best_end_dir, best_end_pts = -1, 0
            for d in (solver.UP, solver.DOWN, solver.LEFT, solver.RIGHT):
                nb = solver.execute_move(bit, d)
                if nb != bit and solver.contains_2048(nb):
                    pts = solver.move_score(bit, d)
                    if pts > best_end_pts:
                        best_end_dir, best_end_pts = d, pts
            est = solver.total_score_estimate(bit)
            if best_end_dir >= 0:
                total = est + best_end_pts
                if total >= CASHOUT_THRESHOLD:
                    log(
                        f"CASH-OUT! dir={solver.DIR_NAMES[best_end_dir]} "
                        f"pts={best_end_pts} est={est} -> ~{total}"
                    )
                    trace(
                        "cashout",
                        run_id=run_id,
                        move=moves,
                        board=f"{bit:016x}",
                        direction=best_end_dir,
                        direction_name=solver.DIR_NAMES[best_end_dir],
                        merge_points=best_end_pts,
                        score_est=est,
                        projected_total=total,
                    )
                    do_swipe(dev, best_end_dir)
                    time.sleep(1.5)
                    _ensure_dirs()
                    try:
                        dev.screencap().save(
                            os.path.join(RUN_DIR, f"cashout_{int(time.time())}.png")
                        )
                    except adb.ADBError:
                        pass
                    log(
                        f"DONE (cash-out). moves={moves} final≈{total} "
                        f"tiles={solver.tile_counts(bit)}\n{solver.board_ascii(bit)}"
                    )
                    break
                elif total >= 47000 and moves % 20 == 0:
                    log(
                        f"cash-out armed: pts={best_end_pts} would total ~{total} "
                        f"(waiting for {CASHOUT_THRESHOLD})"
                    )

            ranked = ranked_dirs(bit)
            if not ranked:
                log("no moves available -> game over")
                trace("no_moves", run_id=run_id, move=moves, board=f"{bit:016x}", score_est=est)
                break

            moved = False
            for direction in ranked:
                before_bit = bit
                predicted_bit = solver.execute_move(bit, direction)
                predicted = solver.board_to_values(predicted_bit)
                merge_points = solver.move_score(bit, direction)
                trace(
                    "swipe",
                    run_id=run_id,
                    move=moves + 1,
                    board_before=f"{before_bit:016x}",
                    values_before=solver.board_to_values(before_bit),
                    ranked=ranked,
                    direction=direction,
                    direction_name=solver.DIR_NAMES[direction],
                    merge_points=merge_points,
                    predicted=f"{predicted_bit:016x}",
                    predicted_values=predicted,
                    score_est_before=solver.total_score_estimate(before_bit),
                )
                do_swipe(dev, direction)
                blind_expected_bit = None
                blind_step = (
                    known_state is not None and known_remaining > 0 and KNOWN_BLIND_VERIFY_EVERY > 0
                )
                verify_blind = (
                    not blind_step
                    or known_remaining <= 1
                    or known_remaining % KNOWN_BLIND_VERIFY_EVERY == 0
                )
                if blind_step:
                    blind_expected_bit, _ = known_spawn(predicted_bit, known_state)
                if blind_step and not verify_blind:
                    time.sleep(max(ANIM_WAIT_S, 0.22))
                    new_board = solver.board_to_values(blind_expected_bit)
                    img = None
                    trace(
                        "known_blind_transition",
                        run_id=run_id,
                        move=moves + 1,
                        board_after=f"{blind_expected_bit:016x}",
                        values_after=new_board,
                        rng_state=known_state,
                        rng_remaining=known_remaining,
                    )
                else:
                    time.sleep(ANIM_WAIT_S)
                    new_board, img = capture_and_read(dev, cfg, game_max, predicted)
                if new_board is None:
                    # bad frame / unknown tile: game likely ended (2048 overlay)
                    log(
                        f"stopped after move {moves}. last board "
                        f"score_est={solver.total_score_estimate(bit)} "
                        f"tiles={solver.tile_counts(bit)}\n{solver.board_ascii(bit)}"
                    )
                    trace(
                        "unreadable_after_swipe",
                        run_id=run_id,
                        move=moves + 1,
                        board_before=f"{before_bit:016x}",
                        values_before=solver.board_to_values(before_bit),
                        direction=direction,
                        direction_name=solver.DIR_NAMES[direction],
                        predicted=f"{predicted_bit:016x}",
                        predicted_values=predicted,
                        creates_2048=solver.contains_2048(predicted_bit),
                        score_est_before=solver.total_score_estimate(before_bit),
                    )
                    if server:
                        server.close()
                    return
                new_bit = solver.board_from_values(new_board)
                if (
                    blind_expected_bit is not None
                    and verify_blind
                    and new_bit != blind_expected_bit
                ):
                    log("known RNG verification mismatch -> stopping before state corruption")
                    trace(
                        "known_rng_desync",
                        run_id=run_id,
                        move=moves + 1,
                        expected=f"{blind_expected_bit:016x}",
                        observed=f"{new_bit:016x}",
                    )
                    if server:
                        server.close()
                    return
                # A persistent video stream may still have pre-swipe frames in
                # its decoder queue. Do not fire a different fallback swipe
                # merely because the first observed frame is unchanged: wait
                # for several newer frame sequence numbers first.
                if boards_equal(new_bit, bit) and os.environ.get("ADB_FAST_STREAM") == "1":
                    for verify_try in range(6):
                        time.sleep(0.08)
                        newer_board, img = capture_and_read(
                            dev, cfg, game_max, predicted, retries=2, retry_delay=0.05
                        )
                        if newer_board is None:
                            break
                        newer_bit = solver.board_from_values(newer_board)
                        if not boards_equal(newer_bit, bit):
                            new_board, new_bit = newer_board, newer_bit
                            trace(
                                "delayed_frame",
                                run_id=run_id,
                                move=moves + 1,
                                verify_try=verify_try + 1,
                                board_after=f"{new_bit:016x}",
                            )
                            break
                if not boards_equal(new_bit, bit):
                    constraint = spawn_constraint(predicted, new_board)
                    bit = new_bit
                    game_max = max(game_max, solver.max_tile(bit))
                    moved = True
                    moves += 1
                    used_known_rng = known_state is not None and known_remaining > 0
                    if used_known_rng:
                        # Two Mulberry32 calls are consumed by every accepted
                        # move regardless of the chosen empty count/value.
                        known_state = (known_state + 2 * 0x6D2B79F5) & 0xFFFFFFFF
                        known_remaining -= 1
                        trace(
                            "known_rng_advanced",
                            run_id=run_id,
                            move=moves,
                            rng_state=known_state,
                            rng_remaining=known_remaining,
                        )
                    if batch_pos is not None:
                        batch_pos = (batch_pos + 1) % 30
                        if batch_pos == 0:
                            # The accepted move consumed the last spawn of this
                            # seed. The next move starts a fresh 30-move batch.
                            rng_observations.clear()
                            if known_remaining == 0:
                                known_state = None
                        elif not used_known_rng and constraint is not None:
                            rng_observations.append(constraint)
                            if known_state is None and len(rng_observations) == 16:
                                log("recovering exact batch RNG from 16 spawns...")
                                recovered = crack_rng(rng_observations)
                                if recovered is not None:
                                    known_state = recovered
                                    known_remaining = 30 - batch_pos
                                    log(
                                        "RNG recovered: "
                                        f"state={known_state} "
                                        f"remaining={known_remaining}"
                                    )
                                    trace(
                                        "known_rng_recovered",
                                        run_id=run_id,
                                        move=moves,
                                        rng_state=known_state,
                                        rng_remaining=known_remaining,
                                        batch_pos=batch_pos,
                                    )
                                else:
                                    log("RNG recovery was not unique; continuing normal search")
                    stuck = 0
                    trace(
                        "move_result",
                        run_id=run_id,
                        move=moves,
                        board_before=f"{before_bit:016x}",
                        board_after=f"{bit:016x}",
                        values_after=new_board,
                        direction=direction,
                        direction_name=solver.DIR_NAMES[direction],
                        merge_points=merge_points,
                        score_est_after=solver.total_score_estimate(bit),
                        max_tile=solver.max_tile(bit),
                    )
                    if moves % 25 == 0:
                        log(
                            f"move {moves}: dir={solver.DIR_NAMES[direction]} "
                            f"max={solver.max_tile(bit)} "
                            f"score_est={solver.total_score_estimate(bit)} "
                            f"elapsed={time.time() - t0:.0f}s"
                        )
                    break
                else:
                    log(f"move {solver.DIR_NAMES[direction]} did not register, trying next")
                    trace(
                        "swipe_not_registered",
                        run_id=run_id,
                        move=moves + 1,
                        board=f"{bit:016x}",
                        direction=direction,
                        direction_name=solver.DIR_NAMES[direction],
                    )

            adb_errors = 0
            if not moved:
                stuck += 1
                log(f"no ranked move changed the board (stuck={stuck})")
                if stuck >= 3:
                    log("stuck 3x -> likely game over or overlay. Saving screen.")
                    _ensure_dirs()
                    if img is not None:
                        img.save(os.path.join(RUN_DIR, f"stuck_{int(time.time())}.png"))
                    break
                time.sleep(0.5)
        except adb.ADBError as e:
            adb_errors += 1
            log(f"ADB error ({adb_errors}): {e}. Reconnecting...")
            if adb_errors >= 10:
                log("too many ADB errors -> aborting.")
                break
            try:
                dev.reconnect()
                dev.ensure_connected()
            except adb.ADBError:
                pass
            time.sleep(2.0)

    if server:
        server.close()
    log(
        f"DONE. moves={moves} max_tile={solver.max_tile(bit)} "
        f"score_est={solver.total_score_estimate(bit)} time={time.time() - t0:.0f}s "
        f"tiles={solver.tile_counts(bit)}\n{solver.board_ascii(bit)}"
    )
    trace(
        "done",
        run_id=run_id,
        moves=moves,
        board=f"{bit:016x}",
        values=solver.board_to_values(bit),
        max_tile=solver.max_tile(bit),
        score_est=solver.total_score_estimate(bit),
        elapsed=time.time() - t0,
    )


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "play"
    if cmd == "play":
        cmd_play(use_native="nn" in sys.argv[2:])
    elif cmd == "seed":
        cmd_seed(sys.argv[2])
    elif cmd == "read":
        cmd_read()
    elif cmd == "swipe":
        cmd_swipe(sys.argv[2])
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
