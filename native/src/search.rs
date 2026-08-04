/// Expectimax search — mirror of solver.py _Search class.
/// Optimized with a flat hash transposition table with generation counters.
use crate::board;
use crate::heuristic::Tables;
use std::collections::HashMap;

const CPROB_THRESH_BASE: f64 = 0.0008;
const MAX_SEARCH_DEPTH: u32 = 8;

/// Adaptive depth based on empty tiles and threat level.
#[inline]
fn adaptive_depth(b: u64) -> u32 {
    let empty = board::count_empty(b);
    let mut depth = if empty >= 8 {
        3
    } else if empty >= 5 {
        4
    } else if empty >= 2 {
        5
    } else {
        6
    };

    let mut num_1024 = 0;
    let mut num_512 = 0;
    for i in 0..16 {
        let val = (b >> (i * 4)) & 0xF;
        if val >= 10 {
            num_1024 += 1;
        } else if val == 9 {
            num_512 += 1;
        }
    }

    // Boost depth when near game-over conditions
    if num_1024 >= 2 {
        depth += 2; // VERY HIGH THREAT
    } else if num_1024 >= 1 && num_512 >= 1 {
        depth += 1; // HIGH THREAT
    } else if num_1024 >= 1 {
        depth += 1; // MODERATE THREAT
    }

    depth.min(MAX_SEARCH_DEPTH)
}

/// Flat hash transposition table entry.
#[derive(Clone, Copy)]
struct TTEntry {
    key: u64,
    gen: u32,
    depth: u32,
    value: f64,
}

const TT_BITS: u32 = 16; // 64K entries — small enough to mostly stay in L2 cache
const TT_SIZE: usize = 1 << TT_BITS;
const TT_MASK: usize = TT_SIZE - 1;

use crate::ntuple::NTupleNetwork;

struct Search<'a> {
    tables: &'a Tables,
    nn: Option<&'a NTupleNetwork>,
    tt: Vec<TTEntry>,
    gen: u32,
    cprob_thresh: f64,
    max_depth: u32,
}

impl<'a> Search<'a> {
    fn new(tables: &'a Tables, nn: Option<&'a NTupleNetwork>, max_depth: u32) -> Self {
        Search {
            tables,
            nn,
            tt: vec![
                TTEntry {
                    key: 0,
                    gen: 0,
                    depth: 0,
                    value: 0.0
                };
                TT_SIZE
            ],
            gen: 1,
            cprob_thresh: CPROB_THRESH_BASE,
            max_depth,
        }
    }

    /// Increment generation counter to invalidate all entries.
    #[inline]
    fn new_generation(&mut self) {
        self.gen += 1;
    }

    #[inline]
    fn tt_probe(&self, key: u64) -> Option<(u32, f64)> {
        let idx = (key as usize ^ (key >> 32) as usize) & TT_MASK;
        let e = unsafe { self.tt.get_unchecked(idx) };
        if e.key == key && e.gen == self.gen {
            Some((e.depth, e.value))
        } else {
            None
        }
    }

    #[inline]
    fn tt_store(&mut self, key: u64, depth: u32, value: f64) {
        let idx = (key as usize ^ (key >> 32) as usize) & TT_MASK;
        let e = unsafe { self.tt.get_unchecked_mut(idx) };
        e.key = key;
        e.gen = self.gen;
        e.depth = depth;
        e.value = value;
    }

    #[inline]
    fn max_node(&mut self, b: u64, cprob: f64, depth: u32) -> f64 {
        let mut best_safe = f64::NEG_INFINITY;
        let mut best_terminal = f64::NEG_INFINITY;
        let t = self.tables;

        // The n-tuple value is trained with target r + V(next afterstate), so
        // every inner player node must include its immediate merge reward too.
        // Also mirror the root policy: a 2048-producing move ends this variant
        // and is considered only when every legal move produces 2048.
        for dir in 0..4u8 {
            let nb = board::execute_move(b, dir, t);
            if nb == b {
                continue;
            }
            let reward = board::move_score(b, dir, t) as f64;
            if board::contains_2048(nb) {
                best_terminal = best_terminal.max(reward);
            } else {
                let v = reward + self.chance_node(nb, cprob, depth);
                best_safe = best_safe.max(v);
            }
        }
        if best_safe.is_finite() {
            best_safe
        } else if best_terminal.is_finite() {
            best_terminal
        } else {
            0.0
        }
    }

    fn chance_node(&mut self, b: u64, cprob: f64, depth: u32) -> f64 {
        if cprob < self.cprob_thresh || depth >= self.max_depth {
            if let Some(nn) = self.nn {
                return nn.evaluate(b) as f64;
            } else {
                return board::board_heuristic(b, self.tables);
            }
        }

        if let Some((cd, cv)) = self.tt_probe(b) {
            if cd <= depth {
                return cv;
            }
        }

        let num_empty = board::count_empty(b);
        if num_empty == 0 {
            if let Some(nn) = self.nn {
                return nn.evaluate(b) as f64;
            } else {
                return board::board_heuristic(b, self.tables);
            }
        }

        let cp = cprob / num_empty as f64;
        let cp9 = cp * 0.9;
        let cp1 = cp * 0.1;

        let mut total = 0.0f64;
        let mut pos = 0u32;
        let mut tmp = b;
        loop {
            if (tmp & 0xF) == 0 {
                let shift = 4 * pos;
                total += 0.9 * self.max_node(b | (1u64 << shift), cp9, depth + 1);
                total += 0.1 * self.max_node(b | (2u64 << shift), cp1, depth + 1);
            }
            tmp >>= 4;
            pos += 1;
            if pos >= 16 {
                break;
            }
        }
        let value = total / num_empty as f64;
        self.tt_store(b, depth, value);
        value
    }
}

/// Return ranked moves: Vec<(direction, value, creates_2048)>.
/// Non-2048 moves preferred; 2048-creating moves only when forced.
pub fn ranked_moves(
    b: u64,
    tables: &Tables,
    nn: Option<&NTupleNetwork>,
    depth: Option<u32>,
) -> Vec<(u8, f64, bool)> {
    let mut max_depth = depth.unwrap_or_else(|| adaptive_depth(b));
    max_depth = max_depth.min(MAX_SEARCH_DEPTH);
    let mut scored: Vec<(u8, f64, bool)> = Vec::new();
    let mut forced: Vec<(u8, f64, bool)> = Vec::new();
    let mut search = Search::new(tables, nn, max_depth);

    for dir in 0..4u8 {
        let nb = board::execute_move(b, dir, tables);
        if nb == b {
            continue;
        }
        if board::contains_2048(nb) {
            // Forced (game will end): rank by the MERGE POINTS this move scores,
            // not by the terminal value (~0 for all 2048 boards). This grabs the
            // highest-scoring final swipe — e.g. one that merges several 1024
            // pairs at once (each 1024+1024 = +2048).
            let merge_pts = board::move_score(b, dir, tables) as f64;
            forced.push((dir, merge_pts, true));
        } else {
            search.new_generation();
            let val = board::move_score(b, dir, tables) as f64 + search.chance_node(nb, 1.0, 0);
            scored.push((dir, val, false));
        }
    }

    let chosen = if !scored.is_empty() {
        &mut scored
    } else {
        &mut forced
    };
    chosen.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    chosen.clone()
}

/// Rank moves using the exact Monobank batch PRNG instead of chance nodes.
///
/// `rng_state` is the Mulberry32/FNV-derived state immediately before the next
/// spawn and `known_spawns` is the number of moves remaining in this 30-move
/// server batch. The state advances twice for every valid move: once for the
/// empty-cell index and once for the 2-vs-4 roll.
pub fn ranked_moves_known(
    b: u64,
    tables: &Tables,
    nn: Option<&NTupleNetwork>,
    rng_state: u32,
    known_spawns: u8,
    depth: u8,
) -> Vec<(u8, f64, bool)> {
    let mut memo = HashMap::new();
    let mut safe = Vec::new();
    let mut forced = Vec::new();
    for dir in 0..4u8 {
        let after = board::execute_move(b, dir, tables);
        if after == b {
            continue;
        }
        let reward = board::move_score(b, dir, tables) as f64;
        if board::contains_2048(after) {
            forced.push((dir, reward, true));
            continue;
        }
        let value = if depth <= 1 || known_spawns == 0 {
            reward + leaf_value(after, tables, nn)
        } else {
            let (spawned, next_state) = insert_known_tile(after, rng_state);
            reward
                + known_player_value(
                    spawned,
                    next_state,
                    known_spawns - 1,
                    depth - 1,
                    tables,
                    nn,
                    &mut memo,
                )
        };
        safe.push((dir, value, false));
    }
    let chosen = if safe.is_empty() {
        &mut forced
    } else {
        &mut safe
    };
    chosen.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    chosen.clone()
}

fn known_player_value(
    b: u64,
    rng_state: u32,
    known_spawns: u8,
    depth: u8,
    tables: &Tables,
    nn: Option<&NTupleNetwork>,
    memo: &mut HashMap<(u64, u32, u8, u8), f64>,
) -> f64 {
    let key = (b, rng_state, known_spawns, depth);
    if let Some(value) = memo.get(&key) {
        return *value;
    }
    let mut best_safe = f64::NEG_INFINITY;
    let mut best_terminal = f64::NEG_INFINITY;
    for dir in 0..4u8 {
        let after = board::execute_move(b, dir, tables);
        if after == b {
            continue;
        }
        let reward = board::move_score(b, dir, tables) as f64;
        if board::contains_2048(after) {
            best_terminal = best_terminal.max(reward);
            continue;
        }
        let value = if depth <= 1 || known_spawns == 0 {
            reward + leaf_value(after, tables, nn)
        } else {
            let (spawned, next_state) = insert_known_tile(after, rng_state);
            reward
                + known_player_value(
                    spawned,
                    next_state,
                    known_spawns - 1,
                    depth - 1,
                    tables,
                    nn,
                    memo,
                )
        };
        best_safe = best_safe.max(value);
    }
    let value = if best_safe.is_finite() {
        best_safe
    } else if best_terminal.is_finite() {
        best_terminal
    } else {
        0.0
    };
    memo.insert(key, value);
    value
}

#[inline]
fn leaf_value(b: u64, tables: &Tables, nn: Option<&NTupleNetwork>) -> f64 {
    nn.map_or_else(
        || board::board_heuristic(b, tables),
        |net| net.evaluate(b) as f64,
    )
}

#[inline]
fn monobank_rng(state: &mut u32, max: u32) -> u32 {
    *state = state.wrapping_add(0x6D2B79F5);
    let s = *state;
    let mut r = (s ^ (s >> 15)).wrapping_mul(s | 1);
    r ^= r.wrapping_add((r ^ (r >> 7)).wrapping_mul(r | 61));
    (r ^ (r >> 14)) % max
}

#[inline]
pub fn insert_known_tile(b: u64, mut state: u32) -> (u64, u32) {
    let mut empties = [0u8; 16];
    let mut count = 0usize;
    for pos in 0..16u8 {
        if ((b >> (4 * pos)) & 0xF) == 0 {
            empties[count] = pos;
            count += 1;
        }
    }
    if count == 0 {
        return (b, state);
    }
    let pos = empties[monobank_rng(&mut state, count as u32) as usize];
    let exp = if monobank_rng(&mut state, 10000) < 9000 {
        1u64
    } else {
        2u64
    };
    (b | (exp << (4 * pos)), state)
}

/// Return the best move direction (0..3) or None if no valid move.
pub fn best_move(
    b: u64,
    tables: &Tables,
    nn: Option<&NTupleNetwork>,
    depth: Option<u32>,
) -> Option<u8> {
    let moves = ranked_moves(b, tables, nn, depth);
    moves.first().map(|m| m.0)
}
