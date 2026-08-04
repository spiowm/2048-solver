/// Board representation and move primitives.
///
/// Board = 64-bit u64, 16 nibbles. Nibble = tile exponent (0=empty, k=2^k).
/// Row 0 = low 16 bits; within a row, low nibble = leftmost cell.
use crate::heuristic::Tables;

pub const ROW_MASK: u64 = 0xFFFF;
pub const DEATH_EXP: u8 = 11; // 2048 = 2^11

/// Transpose a 4×4 nibble board (mirror of solver.py transpose).
#[inline]
pub fn transpose(x: u64) -> u64 {
    let a1 = x & 0xF0F00F0FF0F00F0F_u64;
    let a2 = x & 0x0000F0F00000F0F0_u64;
    let a3 = x & 0x0F0F00000F0F0000_u64;
    let a = a1 | (a2 << 12) | (a3 >> 12);
    let b1 = a & 0xFF00FF0000FF00FF_u64;
    let b2 = a & 0x00FF00FF00000000_u64;
    let b3 = a & 0x00000000FF00FF00_u64;
    b1 | (b2 >> 24) | (b3 << 24)
}

/// Reverse the 4 nibbles in a 16-bit row.
#[inline]
pub fn reverse_row(row: u16) -> u16 {
    let r = row as u32;
    (((r & 0x000F) << 12) | ((r & 0x00F0) << 4) | ((r & 0x0F00) >> 4) | ((r & 0xF000) >> 12)) as u16
}

/// Merge a row (4 nibbles packed into u16) to the left.
/// Returns (new_row, score_gained).
pub fn merge_left(row: u16) -> (u16, u32) {
    let c0 = (row & 0xF) as u8;
    let c1 = ((row >> 4) & 0xF) as u8;
    let c2 = ((row >> 8) & 0xF) as u8;
    let c3 = ((row >> 12) & 0xF) as u8;
    let cells = [c0, c1, c2, c3];

    // Slide non-zero left
    let mut tiles = [0u8; 4];
    let mut n = 0usize;
    for &c in &cells {
        if c != 0 {
            tiles[n] = c;
            n += 1;
        }
    }

    let mut result = [0u8; 4];
    let mut score = 0u32;
    let mut ri = 0usize;
    let mut i = 0usize;
    while i < n {
        if i + 1 < n && tiles[i] == tiles[i + 1] {
            let merged = (tiles[i] + 1).min(15);
            result[ri] = merged;
            score += 1u32 << merged;
            i += 2;
        } else {
            result[ri] = tiles[i];
            i += 1;
        }
        ri += 1;
    }

    let packed = (result[0] as u16)
        | ((result[1] as u16) << 4)
        | ((result[2] as u16) << 8)
        | ((result[3] as u16) << 12);
    (packed, score)
}

/// Apply a precomputed row table to all 4 rows of the board.
#[inline]
pub fn apply_row_table(board: u64, table: &[u16; 65536]) -> u64 {
    let r0 = table[(board & ROW_MASK) as usize] as u64;
    let r1 = (table[((board >> 16) & ROW_MASK) as usize] as u64) << 16;
    let r2 = (table[((board >> 32) & ROW_MASK) as usize] as u64) << 32;
    let r3 = (table[((board >> 48) & ROW_MASK) as usize] as u64) << 48;
    r0 | r1 | r2 | r3
}

/// Apply a precomputed score table to sum scores from all 4 rows.
#[inline]
pub fn apply_score_table(board: u64, table: &[u32; 65536]) -> u32 {
    table[(board & ROW_MASK) as usize]
        + table[((board >> 16) & ROW_MASK) as usize]
        + table[((board >> 32) & ROW_MASK) as usize]
        + table[((board >> 48) & ROW_MASK) as usize]
}

#[inline]
pub fn move_left(board: u64, tables: &Tables) -> u64 {
    apply_row_table(board, &tables.row_left)
}

#[inline]
pub fn move_right(board: u64, tables: &Tables) -> u64 {
    apply_row_table(board, &tables.row_right)
}

#[inline]
pub fn move_up(board: u64, tables: &Tables) -> u64 {
    transpose(apply_row_table(transpose(board), &tables.row_left))
}

#[inline]
pub fn move_down(board: u64, tables: &Tables) -> u64 {
    transpose(apply_row_table(transpose(board), &tables.row_right))
}

/// Execute a move (0=UP, 1=DOWN, 2=LEFT, 3=RIGHT).
#[inline]
pub fn execute_move(board: u64, dir: u8, tables: &Tables) -> u64 {
    match dir {
        0 => move_up(board, tables),
        1 => move_down(board, tables),
        2 => move_left(board, tables),
        3 => move_right(board, tables),
        _ => board,
    }
}

/// Score gained by a move.
#[inline]
pub fn move_score(board: u64, dir: u8, tables: &Tables) -> u32 {
    match dir {
        0 => apply_score_table(transpose(board), &tables.score_left),
        1 => apply_score_table(transpose(board), &tables.score_right),
        2 => apply_score_table(board, &tables.score_left),
        3 => apply_score_table(board, &tables.score_right),
        _ => 0,
    }
}

/// Count empty cells (nibbles == 0).
#[inline]
pub fn count_empty(board: u64) -> u32 {
    let mut n = 0u32;
    let mut b = board;
    for _ in 0..16 {
        if (b & 0xF) == 0 {
            n += 1;
        }
        b >>= 4;
    }
    n
}

/// Check if any tile is >= DEATH_EXP (2048+).
#[inline]
pub fn contains_2048(board: u64) -> bool {
    let mut b = board;
    for _ in 0..16 {
        if (b & 0xF) as u8 >= DEATH_EXP {
            return true;
        }
        b >>= 4;
    }
    false
}

/// Compute the board heuristic: sum of per-row heuristic over 4 rows + 4 columns.
#[inline]
pub fn board_heuristic(board: u64, tables: &Tables) -> f64 {
    let t = transpose(board);
    let h = &tables.heur;
    h[(board & ROW_MASK) as usize]
        + h[((board >> 16) & ROW_MASK) as usize]
        + h[((board >> 32) & ROW_MASK) as usize]
        + h[((board >> 48) & ROW_MASK) as usize]
        + h[(t & ROW_MASK) as usize]
        + h[((t >> 16) & ROW_MASK) as usize]
        + h[((t >> 32) & ROW_MASK) as usize]
        + h[((t >> 48) & ROW_MASK) as usize]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merge_pairs_only_once() {
        let (row, score) = merge_left(0x1111);
        assert_eq!(row, 0x0022);
        assert_eq!(score, 8);
    }

    #[test]
    fn transpose_is_its_own_inverse() {
        let board = 0x1234_5678_9abc_def0;
        assert_eq!(transpose(transpose(board)), board);
    }

    #[test]
    fn detects_terminal_tile() {
        assert!(contains_2048(0x0000_0000_0000_000b));
        assert!(!contains_2048(0xaaaa_0000_0000_0000));
    }
}
