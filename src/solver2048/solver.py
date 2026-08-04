"""
2048 solver: bitboard model + expectimax search (nneonneo-style heuristic).

Board representation
--------------------
A board is a 64-bit int holding 16 nibbles (4 bits each). Each nibble stores
the *exponent* of the tile: 0 = empty, k = tile value 2**k. Row 0 (top) lives
in the low 16 bits, cells within a row go low->high = left->right.

The public API used by the game loop is:

    best_move(board) -> 0|1|2|3 (UP, DOWN, LEFT, RIGHT) or -1 if no move

plus helpers to convert to/from a 4x4 list of tile *values* (0, 2, 4, ...).

The module is self-contained and also runs headless self-play games (see
`__main__`) so the solver can be verified without a phone.
"""

from __future__ import annotations

import random

# Move directions
UP, DOWN, LEFT, RIGHT = 0, 1, 2, 3
DIR_NAMES = {UP: "up", DOWN: "down", LEFT: "left", RIGHT: "right"}

ROW_MASK = 0xFFFF
MAX_EXP = 15  # 2**15 = 32768; a nibble caps here

# In the monobank variant the game ENDS the moment a 2048 tile is formed, so the
# score is maximized by hoarding as many 1024/512 tiles as possible and NEVER
# completing a 2048 until forced. 2048 = exponent 11 = death.
DEATH_EXP = 11  # forming this (2048) ends the game

# ---------------------------------------------------------------------------
# Heuristic weights (nneonneo base, retuned for "hoard high tiles, avoid 2048")
# ---------------------------------------------------------------------------
SCORE_LOST_PENALTY = 200000.0
SCORE_MONOTONICITY_POWER = 4.0
SCORE_MONOTONICITY_WEIGHT = 47.0
SCORE_SUM_POWER = 3.5
SCORE_SUM_WEIGHT = 11.0
SCORE_MERGES_WEIGHT = 650.0  # tuned (native coord-ascent): 700 -> 650
SCORE_EMPTY_WEIGHT = 300.0  # tuned (native coord-ascent): 270 -> 300, median ~30k
# Reward for "banked" score content of high tiles (encourages building 512/1024
# instead of stalling). value_score(exp) = (exp-1)*2**exp; scaled down.
SCORE_CONTENT_WEIGHT = 4.0
# Huge penalty for a 2048 tile: the game is over, all future scoring lost.
SCORE_2048_PENALTY = 4_000_000.0
# Penalty for two adjacent 1024 tiles: a single swipe could merge them into a
# game-ending 2048. Discouraging this spreads the 1024s out so we can hoard
# many of them (the key to a high score) instead of being forced to merge.
SCORE_ADJ_MAX_WEIGHT = 60000.0
HOARD_EXP = 10  # 1024 -- the tile we hoard and must keep apart

# Extended hoarding features (formulas mirror native/src/heuristic.rs). Kept at 0:
# hand-guessed weights REGRESSED live play (~13k, early gridlock) -- these need
# LEARNED weights (n-tuple TD), not manual tuning. See native/NTUPLE_TD_SPEC.md.
SCORE_CORNER_BONUS = 0.0  # 1024 in a row's corner cell (pos 0/3)
SCORE_EDGE_BONUS = 0.0  # 1024 in a row's inner cell (pos 1/2)
SCORE_SEP_BONUS = 0.0  # 1024 not adjacent to another 1024 (spread out)
SCORE_LANE_BONUS = 0.0  # cells with 0 < exp < 1024 (build lane material)
SCORE_HIGH_PAIR_PENALTY = 0.0  # adjacent tiles both >= 512 (chain-merge risk)

# Expectimax tuning
CPROB_THRESH_BASE = 0.0008  # stop expanding chance nodes below this probability
CACHE_DEPTH_LIMIT = 15
MAX_SEARCH_DEPTH = 6  # hard cap on adaptive depth (pure-Python speed vs strength)


# ---------------------------------------------------------------------------
# Row-level primitives
# ---------------------------------------------------------------------------
def _unpack_row(row):
    return [(row >> (4 * i)) & 0xF for i in range(4)]


def _pack_row(cells):
    return (
        (cells[0] & 0xF)
        | ((cells[1] & 0xF) << 4)
        | ((cells[2] & 0xF) << 8)
        | ((cells[3] & 0xF) << 12)
    )


def _reverse_row(row):
    return (
        ((row & 0x000F) << 12)
        | ((row & 0x00F0) << 4)
        | ((row & 0x0F00) >> 4)
        | ((row & 0xF000) >> 12)
    )


def _merge_line_left(cells):
    """Slide+merge a list of 4 exponents to the left. Returns (new_cells, gained_score)."""
    tiles = [c for c in cells if c != 0]
    result = []
    score = 0
    i = 0
    while i < len(tiles):
        if i + 1 < len(tiles) and tiles[i] == tiles[i + 1]:
            merged = min(tiles[i] + 1, MAX_EXP)
            result.append(merged)
            score += 1 << merged  # points gained == value of the new tile
            i += 2
        else:
            result.append(tiles[i])
            i += 1
    while len(result) < 4:
        result.append(0)
    return result, score


# Precomputed per-row tables (65536 entries each)
_row_left_table = [0] * 65536
_row_right_table = [0] * 65536
_score_left_table = [0] * 65536
_score_right_table = [0] * 65536
_heur_table = [0.0] * 65536


def _build_tables():
    for row in range(65536):
        cells = _unpack_row(row)
        merged, gained = _merge_line_left(cells)
        left = _pack_row(merged)
        _row_left_table[row] = left
        _score_left_table[row] = gained
        # right move == reverse, move-left, reverse
        rev = _reverse_row(row)
        rmerged, rgained = _merge_line_left(_unpack_row(rev))
        _row_right_table[row] = _reverse_row(_pack_row(rmerged))
        _score_right_table[row] = rgained

        # ---- heuristic for this row ----
        _heur_table[row] = _row_heuristic(cells)


def _row_heuristic(cells):
    line = cells
    empty = sum(1 for c in line if c == 0)

    tile_sum = sum((c**SCORE_SUM_POWER) for c in line if c != 0)

    merges = 0
    prev = 0
    counter = 0
    for c in line:
        if c != 0:
            if prev == c:
                counter += 1
            elif counter > 0:
                merges += 1 + counter
                counter = 0
            prev = c
    if counter > 0:
        merges += 1 + counter

    # monotonicity: penalty for the "worse" of increasing/decreasing directions
    mono_left = 0.0
    mono_right = 0.0
    for i in range(3):
        a, b = line[i], line[i + 1]
        if a > b:
            mono_left += (a**SCORE_MONOTONICITY_POWER) - (b**SCORE_MONOTONICITY_POWER)
        else:
            mono_right += (b**SCORE_MONOTONICITY_POWER) - (a**SCORE_MONOTONICITY_POWER)

    # banked score content of this row's tiles (encourage building high tiles)
    content = sum((c - 1) * (1 << c) for c in line if 2 <= c < DEATH_EXP)

    # any 2048+ tile means the game is over -> massive penalty
    death = sum(SCORE_2048_PENALTY for c in line if c >= DEATH_EXP)

    # adjacent 1024 tiles risk a forced game-ending merge -> penalize (spread them)
    adj_max = sum(1 for i in range(3) if line[i] == line[i + 1] == HOARD_EXP)

    # extended hoarding features (mirror native/src/heuristic.rs)
    corner = (line[0] == HOARD_EXP) + (line[3] == HOARD_EXP) if SCORE_CORNER_BONUS else 0
    edge = (line[1] == HOARD_EXP) + (line[2] == HOARD_EXP) if SCORE_EDGE_BONUS else 0
    sep = 0
    if SCORE_SEP_BONUS:
        for i in range(4):
            if line[i] == HOARD_EXP:
                left = i > 0 and line[i - 1] == HOARD_EXP
                right = i < 3 and line[i + 1] == HOARD_EXP
                if not left and not right:
                    sep += 1
    lane = sum(1 for c in line if 0 < c < HOARD_EXP) if SCORE_LANE_BONUS else 0
    high_pair = 0
    if SCORE_HIGH_PAIR_PENALTY:
        for i in range(3):
            v1, v2 = line[i], line[i + 1]
            if v1 >= 9 and v2 >= 9:
                high_pair += 10 if (v1 >= 10 and v2 >= 10) else (5 if (v1 >= 10 or v2 >= 10) else 1)

    return (
        SCORE_LOST_PENALTY
        + SCORE_EMPTY_WEIGHT * empty
        + SCORE_MERGES_WEIGHT * merges
        + SCORE_CONTENT_WEIGHT * content
        - SCORE_MONOTONICITY_WEIGHT * min(mono_left, mono_right)
        - SCORE_SUM_WEIGHT * tile_sum
        - SCORE_ADJ_MAX_WEIGHT * adj_max
        - death
        + SCORE_CORNER_BONUS * corner
        + SCORE_EDGE_BONUS * edge
        + SCORE_SEP_BONUS * sep
        + SCORE_LANE_BONUS * lane
        - SCORE_HIGH_PAIR_PENALTY * high_pair
    )


_build_tables()


# ---------------------------------------------------------------------------
# Board-level primitives
# ---------------------------------------------------------------------------
def transpose(x):
    """Transpose the 4x4 nibble board."""
    a1 = x & 0xF0F00F0FF0F00F0F
    a2 = x & 0x0000F0F00000F0F0
    a3 = x & 0x0F0F00000F0F0000
    a = a1 | (a2 << 12) | (a3 >> 12)
    b1 = a & 0xFF00FF0000FF00FF
    b2 = a & 0x00FF00FF00000000
    b3 = a & 0x00000000FF00FF00
    return b1 | (b2 >> 24) | (b3 << 24)


def _apply_row_table(board, table):
    return (
        table[board & ROW_MASK]
        | (table[(board >> 16) & ROW_MASK] << 16)
        | (table[(board >> 32) & ROW_MASK] << 32)
        | (table[(board >> 48) & ROW_MASK] << 48)
    )


def move_left(board):
    return _apply_row_table(board, _row_left_table)


def move_right(board):
    return _apply_row_table(board, _row_right_table)


def move_up(board):
    return transpose(move_left(transpose(board)))


def move_down(board):
    return transpose(move_right(transpose(board)))


_MOVES = {UP: move_up, DOWN: move_down, LEFT: move_left, RIGHT: move_right}


def execute_move(board, direction):
    return _MOVES[direction](board)


def move_score(board, direction):
    """Points gained by making `direction` (0 if the move does nothing)."""
    if direction in (LEFT, RIGHT):
        table = _score_left_table if direction == LEFT else _score_right_table
        b = board
    else:
        table = _score_left_table if direction == UP else _score_right_table
        b = transpose(board)
    return (
        table[b & ROW_MASK]
        + table[(b >> 16) & ROW_MASK]
        + table[(b >> 32) & ROW_MASK]
        + table[(b >> 48) & ROW_MASK]
    )


def count_empty(board):
    n = 0
    b = board
    for _ in range(16):
        if (b & 0xF) == 0:
            n += 1
        b >>= 4
    return n


def contains_2048(board):
    """True if any tile is 2048 or higher (exp >= DEATH_EXP) -> game over."""
    b = board
    for _ in range(16):
        if (b & 0xF) >= DEATH_EXP:
            return True
        b >>= 4
    return False


def count_distinct_tiles(board):
    seen = 0
    b = board
    for _ in range(16):
        v = b & 0xF
        if v:
            seen |= 1 << v
        b >>= 4
    return seen.bit_count()


def board_heuristic(board):
    t = transpose(board)
    h = _heur_table
    return (
        h[board & ROW_MASK]
        + h[(board >> 16) & ROW_MASK]
        + h[(board >> 32) & ROW_MASK]
        + h[(board >> 48) & ROW_MASK]
        + h[t & ROW_MASK]
        + h[(t >> 16) & ROW_MASK]
        + h[(t >> 32) & ROW_MASK]
        + h[(t >> 48) & ROW_MASK]
    )


# ---------------------------------------------------------------------------
# Expectimax
# ---------------------------------------------------------------------------
class _Search:
    def __init__(self):
        self.trans_table = {}
        self.cprob_thresh = CPROB_THRESH_BASE
        self.max_depth = 0

    def _max_node(self, board, cprob, depth):
        best = 0.0
        chance = self._chance_node
        b_up = move_up(board)
        if b_up != board:
            best = chance(b_up, cprob, depth)
        b_down = move_down(board)
        if b_down != board:
            v = chance(b_down, cprob, depth)
            best = max(best, v)
        b_left = move_left(board)
        if b_left != board:
            v = chance(b_left, cprob, depth)
            best = max(best, v)
        b_right = move_right(board)
        if b_right != board:
            v = chance(b_right, cprob, depth)
            best = max(best, v)
        return best

    def _chance_node(self, board, cprob, depth):
        if cprob < self.cprob_thresh or depth >= self.max_depth:
            return board_heuristic(board)

        cached = self.trans_table.get(board)
        if cached is not None and cached[0] <= depth:
            return cached[1]

        num_empty = count_empty(board)
        if num_empty == 0:
            return board_heuristic(board)
        cprob /= num_empty

        max_node = self._max_node
        cp9 = cprob * 0.9
        cp1 = cprob * 0.1
        total = 0.0
        pos = 0
        tmp = board
        while tmp or pos < 16:
            if (tmp & 0xF) == 0:
                shift = 4 * pos
                total += 0.9 * max_node(board | (1 << shift), cp9, depth + 1)
                total += 0.1 * max_node(board | (2 << shift), cp1, depth + 1)
            tmp >>= 4
            pos += 1
            if pos >= 16:
                break
        value = total / num_empty

        self.trans_table[board] = (depth, value)
        return value


def _adaptive_depth(board):
    return min(max(3, count_distinct_tiles(board) - 2), MAX_SEARCH_DEPTH)


def ranked_moves(board):
    """Return valid moves as a list of (direction, value), best first.

    Moves that form a 2048 tile (game over) are excluded unless every valid move
    forms one -- i.e. we only complete a 2048 when forced, to keep hoarding.
    """
    search = _Search()
    search.max_depth = _adaptive_depth(board)
    scored = []
    forced = []
    for direction in (UP, DOWN, LEFT, RIGHT):
        newboard = execute_move(board, direction)
        if newboard == board:
            continue
        search.trans_table.clear()
        val = search._chance_node(newboard, 1.0, 0)
        if contains_2048(newboard):
            forced.append((direction, val))
        else:
            scored.append((direction, val))
    chosen = scored if scored else forced
    chosen.sort(key=lambda x: x[1], reverse=True)
    return chosen


def best_move(board):
    """Return the best direction (0..3) for `board`, or -1 if no move changes it."""
    ranked = ranked_moves(board)
    return ranked[0][0] if ranked else -1


# ---------------------------------------------------------------------------
# Conversions between bitboard and 4x4 value grids
# ---------------------------------------------------------------------------
def board_from_values(grid):
    """grid: 4x4 of tile values (0,2,4,...) -> 64-bit board."""
    board = 0
    for r in range(4):
        for c in range(4):
            v = grid[r][c]
            exp = 0 if v == 0 else v.bit_length() - 1
            board |= (exp & 0xF) << (4 * (4 * r + c))
    return board


def board_to_values(board):
    grid = [[0] * 4 for _ in range(4)]
    for r in range(4):
        for c in range(4):
            exp = (board >> (4 * (4 * r + c))) & 0xF
            grid[r][c] = 0 if exp == 0 else (1 << exp)
    return grid


def max_tile(board):
    m = 0
    b = board
    for _ in range(16):
        m = max(m, b & 0xF)
        b >>= 4
    return 1 << m if m else 0


def tile_counts(board):
    """Return {value: count} of non-empty tiles (diagnostics for hoarding)."""
    counts = {}
    grid = board_to_values(board)
    for row in grid:
        for v in row:
            if v:
                counts[v] = counts.get(v, 0) + 1
    return dict(sorted(counts.items()))


def board_ascii(board):
    """Human-readable 4x4 grid for logs."""
    grid = board_to_values(board)
    return "\n".join(" ".join(f"{v:>5}" if v else "    ." for v in row) for row in grid)


def total_score_estimate(board):
    """Score reconstruction: sum over tiles of value*(exp-1). Approximates the
    in-game score reachable with that board (exact for merge-only play)."""
    b = board
    s = 0
    for _ in range(16):
        exp = b & 0xF
        if exp >= 2:
            s += (exp - 1) * (1 << exp)
        b >>= 4
    return s


# ---------------------------------------------------------------------------
# Headless simulator (for verification without a phone)
# ---------------------------------------------------------------------------
def _insert_random_tile(board, rng):
    empties = [i for i in range(16) if ((board >> (4 * i)) & 0xF) == 0]
    if not empties:
        return board
    pos = rng.choice(empties)
    exp = 1 if rng.random() < 0.9 else 2
    return board | (exp << (4 * pos))


def any_move_available(board):
    return any(execute_move(board, d) != board for d in (UP, DOWN, LEFT, RIGHT))


def play_one_game(rng=None, verbose=False):
    """Self-play a full game under the monobank rule: forming a 2048 tile ENDS
    the game (the 2048 merge still scores). Returns final score / max / moves."""
    rng = rng or random.Random()
    board = 0
    board = _insert_random_tile(board, rng)
    board = _insert_random_tile(board, rng)
    score = 0
    moves = 0
    ended_by_2048 = False
    while True:
        direction = best_move(board)
        if direction == -1:
            break
        score += move_score(board, direction)
        board = execute_move(board, direction)
        moves += 1
        if contains_2048(board):  # 2048 formed -> game over
            ended_by_2048 = True
            break
        board = _insert_random_tile(board, rng)
        if verbose and moves % 100 == 0:
            print(f"  move {moves}: score={score} max={max_tile(board)}")
    return {
        "score": score,
        "max_tile": max_tile(board),
        "moves": moves,
        "ended_by_2048": ended_by_2048,
        "final_board": board,
        "n1024": tile_counts(board).get(1024, 0),
        "n512": tile_counts(board).get(512, 0),
    }


if __name__ == "__main__":
    import sys
    import time

    n_games = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    rng = random.Random(12345)
    results = []
    t0 = time.time()
    for g in range(n_games):
        res = play_one_game(rng)
        results.append(res)
        print(
            f"game {g + 1:>3}: score={res['score']:>7}  "
            f"max_tile={res['max_tile']:>6}  moves={res['moves']:>5}"
        )
    dt = time.time() - t0

    scores = [r["score"] for r in results]
    by2048 = sum(1 for r in results if r["ended_by_2048"])
    reach_50k = sum(1 for s in scores if s >= 50000)
    for g, res in enumerate(results):
        print(
            f"game {g + 1:>3}: score={res['score']:>7}  max={res['max_tile']:>5}  "
            f"moves={res['moves']:>5}  1024x{res['n1024']} 512x{res['n512']}  "
            f"{'2048!' if res['ended_by_2048'] else 'stuck'}"
        )
    print("-" * 56)
    print(f"games={n_games}  time={dt:.1f}s  ({dt / n_games:.2f}s/game)")
    print(f"SCORE: min={min(scores)} avg={sum(scores) // len(scores)} max={max(scores)}")
    print(f"score >= 50000: {reach_50k}/{n_games}   ended by 2048: {by2048}/{n_games}")
    n1024s = [r["n1024"] for r in results]
    print(
        f"#1024 at death: avg={sum(n1024s) / len(n1024s):.1f} max={max(n1024s)}  (need ~5 for 50k)"
    )
    print("worst final board (fewest 1024s):")
    print(board_ascii(min(results, key=lambda r: r["n1024"])["final_board"]))
    print("best final board (most 1024s):")
    print(board_ascii(max(results, key=lambda r: r["n1024"])["final_board"]))
