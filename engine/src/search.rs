use crate::heuristic::Tables;
/// Expectimax search — mirror of solver.py _Search class.
/// Optimized with a flat hash transposition table with generation counters.
use crate::{a4, board};
use std::collections::HashMap;
use std::sync::OnceLock;

const CPROB_THRESH_BASE: f64 = 0.0008;
const MAX_SEARCH_DEPTH: u32 = 8;

/// Runtime options (env): CASHOUT=1 lets terminal (2048-forming) moves compete by
/// their merge reward at every max node; LATE_DEPTH=d uses depth d when the board
/// has >= LATE_MIN1024 (default 3) tiles of 1024; CPROB overrides the cutoff.
pub struct SearchOpts {
    pub cashout: bool,
    pub late_depth: Option<u32>,
    pub late_min1024: u32,
    pub cprob: f64,
}

/// Hand-made potential of the two-row checkerboard hoard (best of 8 orientations).
/// Canonical slots: 1024 at (3,0),(3,2),(2,1),(2,3); 512 at (3,1),(3,3),(2,0),(2,2).
pub fn grid_potential(b: u64) -> f64 {
    const A: [usize; 4] = [12, 14, 9, 11];
    const BS: [usize; 4] = [13, 15, 8, 10];
    let p1 = 4000.0;
    let p2 = 4000.0;
    let p3 = 1500.0;
    let mut cells = [0u8; 16];
    let mut n1024 = 0;
    for (p, c) in cells.iter_mut().enumerate() {
        *c = ((b >> (4 * p)) & 0xF) as u8;
        if *c == 10 {
            n1024 += 1;
        }
    }
    if n1024 == 0 {
        return 0.0;
    }
    let mut best = f64::NEG_INFINITY;
    for sym in 0..8 {
        let at = |p: usize| -> u8 {
            // canonical cell p maps to board cell sym(p)
            let (r, c) = (p / 4, p % 4);
            let (r2, mut c2) = match sym % 4 {
                0 => (r, c),
                1 => (c, 3 - r),
                2 => (3 - r, 3 - c),
                _ => (3 - c, r),
            };
            if sym >= 4 {
                c2 = 3 - c2;
            }
            cells[r2 * 4 + c2]
        };
        let mut s = 0.0;
        let mut in_a = 0;
        for &p in &A {
            if at(p) == 10 {
                s += p1;
                in_a += 1;
            }
        }
        for &p in &BS {
            match at(p) {
                9 => s += p3,
                8 => s += 0.4 * p3,
                _ => {}
            }
        }
        s -= p2 * (n1024 - in_a) as f64;
        if s > best {
            best = s;
        }
    }
    best
}

/// Best orientation of the two-row band: (A slots holding 1024, B slots holding >=256).
pub fn band_status(b: u64) -> (u32, u32) {
    const A: [usize; 4] = [12, 14, 9, 11];
    const BS: [usize; 4] = [13, 15, 8, 10];
    let mut best = (0u32, 0u32);
    for sym in 0..8 {
        let at = |p: usize| -> u64 {
            let (r, c) = (p / 4, p % 4);
            let (r2, mut c2) = match sym % 4 {
                0 => (r, c),
                1 => (c, 3 - r),
                2 => (3 - r, 3 - c),
                _ => (3 - c, r),
            };
            if sym >= 4 {
                c2 = 3 - c2;
            }
            (b >> (4 * (r2 * 4 + c2))) & 0xF
        };
        let a = A.iter().filter(|&&p| at(p) == 10).count() as u32;
        let bb = if a == 0 {
            0
        } else {
            BS.iter().filter(|&&p| at(p) >= 8 && at(p) <= 9).count() as u32
        };
        if (a, bb) > best {
            best = (a, bb);
        }
    }
    best
}

/// Band potential v2: stronger B-slot values and a penalty for a floor B slot
/// that is walled in (A on both sides and A above) while still below 512, since
/// such a separator can never grow and the band can never be completed.
pub fn grid_potential_v2(b: u64) -> f64 {
    const A: [usize; 4] = [12, 14, 9, 11];
    const BS: [usize; 4] = [13, 15, 8, 10];
    let mut cells = [0u8; 16];
    let mut n1024 = 0;
    for (p, c) in cells.iter_mut().enumerate() {
        *c = ((b >> (4 * p)) & 0xF) as u8;
        if *c == 10 {
            n1024 += 1;
        }
    }
    if n1024 == 0 {
        return 0.0;
    }
    let bval = |e: u8| -> f64 {
        match e {
            9 => 2500.0,
            8 => 1200.0,
            7 => 500.0,
            6 => 200.0,
            _ => 0.0,
        }
    };
    let mut best = f64::NEG_INFINITY;
    for sym in 0..8 {
        let at = |p: usize| -> u8 {
            let (r, c) = (p / 4, p % 4);
            let (r2, mut c2) = match sym % 4 {
                0 => (r, c),
                1 => (c, 3 - r),
                2 => (3 - r, 3 - c),
                _ => (3 - c, r),
            };
            if sym >= 4 {
                c2 = 3 - c2;
            }
            cells[r2 * 4 + c2]
        };
        let mut s = 0.0;
        let mut in_a = 0;
        for &p in &A {
            if at(p) == 10 {
                s += 4000.0;
                in_a += 1;
            }
        }
        if in_a == 0 {
            continue;
        }
        for &p in &BS {
            s += bval(at(p));
        }
        // floor B slots: (3,1) walled by (3,0),(3,2),(2,1); (3,3) by (3,2),(2,3) and the edge
        if at(13) < 9 && at(12) == 10 && at(14) == 10 && at(9) == 10 {
            s -= 5000.0;
        }
        if at(15) < 9 && at(14) == 10 && at(11) == 10 {
            s -= 5000.0;
        }
        s -= 4000.0 * (n1024 - in_a) as f64;
        if s > best {
            best = s;
        }
    }
    if best.is_finite() {
        best
    } else {
        -4000.0 * n1024 as f64
    }
}

pub fn grid_v2() -> bool {
    use std::sync::OnceLock;
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| std::env::var("GRID_V2").map(|v| v == "1").unwrap_or(false))
}

thread_local! {
    /// Grid potential weight for the current thread. The late model sets its own; otherwise
    /// GRID_LAMBDA applies.
    static LAMBDA_OVERRIDE: std::cell::Cell<Option<f64>> = const { std::cell::Cell::new(None) };
}

pub fn grid_lambda() -> f64 {
    use std::sync::OnceLock;
    if let Some(l) = LAMBDA_OVERRIDE.with(|c| c.get()) {
        return l;
    }
    static L: OnceLock<f64> = OnceLock::new();
    *L.get_or_init(|| {
        std::env::var("GRID_LAMBDA")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0.0)
    })
}

/// Second model for the endgame. It takes over once the grid holds SWITCH_A tiles of 1024
/// in the A slots and SWITCH_B tiles of 256 or 512 in the B slots (3 and 3 by default), and
/// stays active for the rest of the game.
/// Env: LATE_NN (weights path), LATE_DEPTH_NN (search depth, default 1), LATE_LAMBDA
/// (grid potential weight, default 1).
pub struct LateModel {
    pub nn: NTupleNetwork,
    pub depth: Option<u32>,
    pub lambda: f64,
    pub switch: (u32, u32),
}

pub fn late_model() -> Option<&'static LateModel> {
    use std::sync::OnceLock;
    static B: OnceLock<Option<LateModel>> = OnceLock::new();
    B.get_or_init(|| {
        let path = std::env::var("LATE_NN").ok()?;
        let num = |k: &str, d: f64| {
            std::env::var(k)
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(d)
        };
        let nn = NTupleNetwork::load(&path).expect("failed to load LATE_NN");
        eprintln!("late model: {path}");
        Some(LateModel {
            nn,
            depth: Some(num("LATE_DEPTH_NN", 1.0) as u32),
            lambda: num("LATE_LAMBDA", 1.0),
            switch: (num("SWITCH_A", 3.0) as u32, num("SWITCH_B", 3.0) as u32),
        })
    })
    .as_ref()
}

/// Decides when to release, that is, to play the final merges. Compares the score of the
/// best `rel_h`-move sequence with the value of continuing, minus the grid potential bonus
/// (lambda * potential). Without that correction continuing always looks better and the
/// solver walks into a dead end without cashing in. Returns the release ranking or None.
#[allow(clippy::too_many_arguments)]
pub fn release_override(
    b: u64,
    ranked: &[(u8, f64, bool)],
    tables: &Tables,
    nn: Option<&NTupleNetwork>,
    lambda: f64,
    releasing: &mut bool,
) -> Option<Vec<(u8, f64, bool)>> {
    static P: OnceLock<(u8, u32, f64, bool)> = OnceLock::new();
    let (rel_h, rel_min, margin, rel_adj) = *P.get_or_init(|| {
        let num = |k: &str, d: f64| {
            std::env::var(k)
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(d)
        };
        (
            num("RELEASE_H", 0.0) as u8,
            num("RELEASE_MIN1024", 4.0) as u32,
            num("RELEASE_MARGIN", 0.0),
            std::env::var("RELEASE_ADJ").is_ok(),
        )
    });
    if rel_h == 0 || ranked.is_empty() || !(*releasing || count1024(b) >= rel_min) {
        return None;
    }

    let rr = Release::new(tables, nn, 0.0).ranked(b, rel_h);
    if rr.is_empty() {
        return None;
    }
    // RELEASE_ADJ=1 also subtracts the potential bonus here. It lowered the share of
    // 50k+ games on the four-1024 test positions, so it is off by default.
    let bonus = if lambda != 0.0 && rel_adj {
        lambda
            * if grid_v2() {
                grid_potential_v2(b)
            } else {
                grid_potential(b)
            }
    } else {
        0.0
    };
    let cont = if ranked[0].2 {
        f64::NEG_INFINITY
    } else {
        ranked[0].1 - bonus
    };
    let a4 = a4::options();
    let rescue = a4.release_risk.is_some_and(|risk| {
        rr[0].1 >= 4096.0
            && !ranked[0].2
            && count1024(b) >= 4
            && a4::jam_risk(board::execute_move(b, ranked[0].0, tables), tables) >= risk
    });
    let target_reached = a4
        .release_target
        .is_some_and(|target| count1024(b) >= 4 && a4::estimated_score(b) + rr[0].1 > target);
    if *releasing || rescue || target_reached || rr[0].1 > cont + margin {
        *releasing = true;
        Some(rr)
    } else {
        None
    }
}

/// Grid potential weight used for the latest ranking (the late model has its own).
pub fn current_lambda(switched: bool) -> f64 {
    match late_model() {
        Some(l) if switched => l.lambda,
        _ => grid_lambda(),
    }
}

/// Update sticky `switched` flag when the late model threshold is reached.
pub fn update_switched(b: u64, switched: &mut bool) {
    if let Some(late) = late_model() {
        if !*switched && band_status(b) >= late.switch {
            *switched = true;
        }
    }
}

/// Target exact score for immediate win-crossing override (`CROSS_TARGET`, default 0 = off).
pub fn cross_target() -> u64 {
    static T: OnceLock<u64> = OnceLock::new();
    *T.get_or_init(|| {
        std::env::var("CROSS_TARGET")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(0)
    })
}

/// If exact score is still below `CROSS_TARGET` and some legal swipe immediately
/// brings `exact_score + move_score >= target`, return ranked moves with crossing
/// swipes first (highest merge points first; tie-break non-2048 first, then dir),
/// followed by remaining legal moves for fallback safety.
pub fn cross_target_override(
    b: u64,
    exact_score: u64,
    tables: &Tables,
) -> Option<Vec<(u8, f64, bool)>> {
    cross_target_override_with_target(b, exact_score, tables, cross_target())
}

pub fn cross_target_override_with_target(
    b: u64,
    exact_score: u64,
    tables: &Tables,
    target: u64,
) -> Option<Vec<(u8, f64, bool)>> {
    if target == 0 || exact_score >= target {
        return None;
    }
    let mut crossing: Vec<(u8, f64, bool)> = Vec::new();
    let mut other: Vec<(u8, f64, bool)> = Vec::new();
    for dir in 0..4u8 {
        let after = board::execute_move(b, dir, tables);
        if after == b {
            continue;
        }
        let pts = board::move_score(b, dir, tables);
        let term = board::contains_2048(after);
        if exact_score.saturating_add(pts as u64) >= target {
            crossing.push((dir, pts as f64, term));
        } else {
            other.push((dir, pts as f64, term));
        }
    }
    if crossing.is_empty() {
        return None;
    }
    crossing.sort_by(|x, y| {
        y.1.partial_cmp(&x.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| x.2.cmp(&y.2))
            .then_with(|| x.0.cmp(&y.0))
    });
    other.sort_by(|x, y| {
        y.1.partial_cmp(&x.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| x.0.cmp(&y.0))
    });
    crossing.extend(other);
    Some(crossing)
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum BandGuardAction {
    Off,
    Veto,
    Penalty(f64),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BandGuardScope {
    Both,
    Early,
    Late,
}

#[derive(Debug, Clone, Copy)]
pub struct BandGuardOpts {
    pub action: BandGuardAction,
    pub scope: BandGuardScope,
    pub include_512: bool,
    pub min_1024: u32,
    pub slot_mode: bool,
}

pub fn band_guard_opts() -> &'static BandGuardOpts {
    static O: OnceLock<BandGuardOpts> = OnceLock::new();
    O.get_or_init(|| {
        let action = match std::env::var("BAND_GUARD").ok().as_deref().map(str::trim) {
            Some(s) if s.eq_ignore_ascii_case("veto") => BandGuardAction::Veto,
            Some(s) => match s.parse::<f64>() {
                Ok(p) if p.is_finite() && p > 0.0 => BandGuardAction::Penalty(p),
                _ => BandGuardAction::Off,
            },
            None => BandGuardAction::Off,
        };
        let scope = match std::env::var("BAND_GUARD_SCOPE")
            .ok()
            .as_deref()
            .map(str::trim)
        {
            Some(s) if s.eq_ignore_ascii_case("early") => BandGuardScope::Early,
            Some(s) if s.eq_ignore_ascii_case("late") => BandGuardScope::Late,
            _ => BandGuardScope::Both,
        };
        let include_512 = std::env::var("BAND_GUARD_512").is_ok_and(|v| v.trim() == "1");
        let min_1024 = std::env::var("BAND_GUARD_MIN1024")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
            .unwrap_or(1);
        let slot_mode = std::env::var("BAND_GUARD_MODE")
            .ok()
            .is_some_and(|v| v.trim().eq_ignore_ascii_case("slot"));
        BandGuardOpts {
            action,
            scope,
            include_512,
            min_1024,
            slot_mode,
        }
    })
}

// Four band halves (two-row / two-column sides): 0=Bottom, 1=Top, 2=Left, 3=Right.
const HALF_CELLS: [[usize; 8]; 4] = [
    [8, 9, 10, 11, 12, 13, 14, 15], // Bottom (rows 2-3)
    [0, 1, 2, 3, 4, 5, 6, 7],       // Top (rows 0-1)
    [0, 1, 4, 5, 8, 9, 12, 13],     // Left (cols 0-1)
    [2, 3, 6, 7, 10, 11, 14, 15],   // Right (cols 2-3)
];
const HALF_A_SLOTS: [[[usize; 4]; 2]; 4] = [
    [[12, 14, 9, 11], [13, 15, 8, 10]], // Bottom
    [[0, 2, 5, 7], [1, 3, 4, 6]],       // Top
    [[0, 8, 5, 13], [4, 12, 1, 9]],     // Left
    [[3, 11, 6, 14], [7, 15, 2, 10]],   // Right
];
// Direction that slides tiles OUT of each half: Bottom->UP(0), Top->DOWN(1), Left->RIGHT(3), Right->LEFT(2).
const AWAY_DIR: [u8; 4] = [0, 1, 3, 2];
// 4 lines along AWAY_DIR[h], ordered [dest_outer, dest_inner, band_inner, band_outer].
// Indices 2..=3 belong to half h; indices 0..=1 lie outside half h.
const AWAY_LINES: [[[usize; 4]; 4]; 4] = [
    [[0, 4, 8, 12], [1, 5, 9, 13], [2, 6, 10, 14], [3, 7, 11, 15]], // Bottom, UP
    [[12, 8, 4, 0], [13, 9, 5, 1], [14, 10, 6, 2], [15, 11, 7, 3]], // Top, DOWN
    [[3, 2, 1, 0], [7, 6, 5, 4], [11, 10, 9, 8], [15, 14, 13, 12]], // Left, RIGHT
    [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11], [12, 13, 14, 15]], // Right, LEFT
];

#[inline]
fn is_adj_1024(cells: &[u8; 16], p: usize) -> bool {
    let (r, c) = (p / 4, p % 4);
    (r > 0 && cells[(r - 1) * 4 + c] == 10)
        || (r < 3 && cells[(r + 1) * 4 + c] == 10)
        || (c > 0 && cells[r * 4 + (c - 1)] == 10)
        || (c < 3 && cells[r * 4 + (c + 1)] == 10)
}

/// Symmetry-invariant dominant band half (0=Bottom, 1=Top, 2=Left, 3=Right).
/// Returns None if no 1024 is present or if two halves are strictly tied across all criteria.
pub fn dominant_band_half(cells: &[u8; 16]) -> Option<usize> {
    let mut best_key = (0u32, 0u32, 0u32, 0u32, 0u32, 0u32);
    let mut best_h = 0usize;
    let mut tied = false;
    for h in 0..4 {
        let mut n10 = 0u32;
        let mut n9_adj = 0u32;
        let mut n9 = 0u32;
        let mut hi_mass = 0u32;
        let mut all_mass = 0u32;
        for &p in &HALF_CELLS[h] {
            let e = cells[p];
            if e == 10 {
                n10 += 1;
            } else if e == 9 {
                n9 += 1;
                if is_adj_1024(cells, p) {
                    n9_adj += 1;
                }
            }
            if e >= 6 {
                hi_mass += 1u32 << e;
            }
            if e > 0 {
                all_mass += 1u32 << e;
            }
        }
        let a0 = HALF_A_SLOTS[h][0]
            .iter()
            .filter(|&&p| cells[p] == 10)
            .count() as u32;
        let a1 = HALF_A_SLOTS[h][1]
            .iter()
            .filter(|&&p| cells[p] == 10)
            .count() as u32;
        let a_slots = a0.max(a1);
        let key = (n10, a_slots, n9_adj, n9, hi_mass, all_mass);
        if key > best_key {
            best_key = key;
            best_h = h;
            tied = false;
        } else if key == best_key && best_key.0 > 0 {
            tied = true;
        }
    }
    if best_key.0 == 0 || tied {
        None
    } else {
        Some(best_h)
    }
}

/// True iff non-terminal legal move `dir` removes a 1024 (or, when `include_512`,
/// a 512 adjacent to a 1024) from the dominant two-row/two-column band half
/// (or reduces best-orientation A-slot 1024 count in `slot_mode`).
pub fn band_guard_move_violates(
    b: u64,
    dir: u8,
    tables: &Tables,
    include_512: bool,
    min_1024: u32,
    slot_mode: bool,
) -> bool {
    if count1024(b) < min_1024 {
        return false;
    }
    if slot_mode {
        let after = board::execute_move(b, dir, tables);
        return band_status(after).0 < band_status(b).0;
    }
    let cells: [u8; 16] = std::array::from_fn(|p| ((b >> (4 * p)) & 0xF) as u8);
    let Some(h) = dominant_band_half(&cells) else {
        return false;
    };
    if dir != AWAY_DIR[h] {
        return false;
    }
    for line in &AWAY_LINES[h] {
        let mut tiles = [(0u8, 0usize, 0usize); 4];
        let mut n = 0usize;
        for (idx, &p) in line.iter().enumerate() {
            let e = cells[p];
            if e != 0 {
                tiles[n] = (e, idx, p);
                n += 1;
            }
        }
        let mut i = 0usize;
        let mut out_idx = 0usize;
        while i < n {
            if i + 1 < n && tiles[i].0 == tiles[i + 1].0 {
                let v = tiles[i].0;
                if out_idx < 2 && include_512 && v == 9 {
                    let from_band_adj = (tiles[i].1 >= 2 && is_adj_1024(&cells, tiles[i].2))
                        || (tiles[i + 1].1 >= 2 && is_adj_1024(&cells, tiles[i + 1].2));
                    if from_band_adj {
                        return true;
                    }
                }
                i += 2;
            } else {
                let (v, orig_idx, p) = tiles[i];
                if orig_idx >= 2 && out_idx < 2 {
                    if v == 10 {
                        return true;
                    }
                    if include_512 && v == 9 && is_adj_1024(&cells, p) {
                        return true;
                    }
                }
                i += 1;
            }
            out_idx += 1;
        }
    }
    false
}

pub fn apply_band_guard(b: u64, ranked: &mut [(u8, f64, bool)], tables: &Tables, switched: bool) {
    apply_band_guard_with_opts(b, ranked, tables, switched, *band_guard_opts());
}

pub fn apply_band_guard_with_opts(
    b: u64,
    ranked: &mut [(u8, f64, bool)],
    tables: &Tables,
    switched: bool,
    opts: BandGuardOpts,
) {
    if opts.action == BandGuardAction::Off || ranked.len() <= 1 {
        return;
    }
    match opts.scope {
        BandGuardScope::Both => {}
        BandGuardScope::Early if !switched => {}
        BandGuardScope::Late if switched => {}
        _ => return,
    }
    // Never interfere when all moves are forced 2048.
    if ranked.iter().all(|m| m.2) {
        return;
    }
    let mut violates = [false; 4];
    let mut any_viol = false;
    let mut any_safe = false;
    for (i, m) in ranked.iter().enumerate() {
        if m.2 {
            continue;
        }
        let v = band_guard_move_violates(
            b,
            m.0,
            tables,
            opts.include_512,
            opts.min_1024,
            opts.slot_mode,
        );
        violates[i] = v;
        if v {
            any_viol = true;
        } else {
            any_safe = true;
        }
    }
    if !any_viol || !any_safe {
        return;
    }
    match opts.action {
        BandGuardAction::Off => {}
        BandGuardAction::Veto => {
            let mut safe = Vec::with_capacity(ranked.len());
            let mut bad = Vec::with_capacity(ranked.len());
            let mut term = Vec::with_capacity(ranked.len());
            for (i, &m) in ranked.iter().enumerate() {
                if m.2 {
                    term.push(m);
                } else if violates[i] {
                    bad.push(m);
                } else {
                    safe.push(m);
                }
            }
            for (idx, m) in safe.into_iter().chain(bad).chain(term).enumerate() {
                ranked[idx] = m;
            }
        }
        BandGuardAction::Penalty(p) => {
            for (i, m) in ranked.iter_mut().enumerate() {
                if !m.2 && violates[i] {
                    m.1 -= p;
                }
            }
            ranked.sort_by(|x, y| {
                x.2.cmp(&y.2)
                    .then_with(|| y.1.partial_cmp(&x.1).unwrap_or(std::cmp::Ordering::Equal))
            });
        }
    }
}

/// Ranks moves with the main or the late model. `switched` is sticky: once the late model
/// takes over, the search never goes back.
pub fn ranked_moves_two_stage(
    b: u64,
    tables: &Tables,
    nn: Option<&NTupleNetwork>,
    depth: Option<u32>,
    switched: &mut bool,
) -> Vec<(u8, f64, bool)> {
    let mut r = if let Some(late) = late_model() {
        if !*switched && band_status(b) >= late.switch {
            *switched = true;
        }
        if *switched {
            LAMBDA_OVERRIDE.with(|c| c.set(Some(late.lambda)));
            let res = ranked_moves(b, tables, Some(&late.nn), late.depth);
            LAMBDA_OVERRIDE.with(|c| c.set(None));
            res
        } else {
            ranked_moves(b, tables, nn, depth)
        }
    } else {
        ranked_moves(b, tables, nn, depth)
    };
    apply_band_guard(b, &mut r, tables, *switched);
    r
}

#[inline]
pub fn nn_leaf(nn: &NTupleNetwork, b: u64) -> f64 {
    nn_leaf_with_lambda(nn, b, grid_lambda())
}

#[inline]
fn nn_leaf_with_lambda(nn: &NTupleNetwork, b: u64, l: f64) -> f64 {
    let v = nn.evaluate(b) as f64;
    if l != 0.0 && !board::contains_2048(b) {
        let g = if grid_v2() {
            grid_potential_v2(b)
        } else {
            grid_potential(b)
        };
        v + l * g
    } else {
        v
    }
}

pub fn opts() -> &'static SearchOpts {
    use std::sync::OnceLock;
    static O: OnceLock<SearchOpts> = OnceLock::new();
    O.get_or_init(|| SearchOpts {
        cashout: std::env::var("CASHOUT").map(|v| v == "1").unwrap_or(false),
        late_depth: std::env::var("LATE_DEPTH")
            .ok()
            .and_then(|v| v.parse().ok()),
        late_min1024: std::env::var("LATE_MIN1024")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(3),
        cprob: std::env::var("CPROB")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(CPROB_THRESH_BASE),
    })
}

fn count1024(b: u64) -> u32 {
    let mut n = 0;
    let mut t = b;
    for _ in 0..16 {
        if t & 0xF == 10 {
            n += 1;
        }
        t >>= 4;
    }
    n
}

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

struct ThreadTT {
    entries: Vec<TTEntry>,
    gen: u32,
}

thread_local! {
    static SEARCH_TT: std::cell::RefCell<ThreadTT> = std::cell::RefCell::new(ThreadTT {
        entries: vec![
            TTEntry {
                key: 0,
                gen: 0,
                depth: 0,
                value: 0.0,
            };
            TT_SIZE
        ],
        gen: 0,
    });
}

struct Search<'a> {
    tables: &'a Tables,
    nn: Option<&'a NTupleNetwork>,
    tt: &'a mut [TTEntry],
    gen: &'a mut u32,
    cprob_thresh: f64,
    max_depth: u32,
    a4: bool,
}

impl<'a> Search<'a> {
    fn new(
        tables: &'a Tables,
        nn: Option<&'a NTupleNetwork>,
        tt: &'a mut ThreadTT,
        max_depth: u32,
        a4: bool,
    ) -> Self {
        Search {
            tables,
            nn,
            tt: &mut tt.entries,
            gen: &mut tt.gen,
            cprob_thresh: opts().cprob,
            max_depth,
            a4,
        }
    }

    #[inline]
    fn leaf(&self, b: u64) -> f64 {
        eval_leaf(b, self.tables, self.nn, self.a4)
    }

    /// Increment generation counter to invalidate all entries without reallocating.
    #[inline]
    fn new_generation(&mut self) {
        if *self.gen == u32::MAX {
            for e in self.tt.iter_mut() {
                e.gen = 0;
            }
            *self.gen = 1;
        } else {
            *self.gen += 1;
        }
    }

    #[inline]
    fn tt_probe(&self, key: u64) -> Option<(u32, f64)> {
        let idx = (key as usize ^ (key >> 32) as usize) & TT_MASK;
        let e = unsafe { self.tt.get_unchecked(idx) };
        if e.key == key && e.gen == *self.gen {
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
        e.gen = *self.gen;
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
        if opts().cashout && best_terminal.is_finite() {
            return best_safe.max(best_terminal);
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
            return self.leaf(b);
        }

        if let Some((cd, cv)) = self.tt_probe(b) {
            if cd <= depth {
                return cv;
            }
        }

        let num_empty = board::count_empty(b);
        if num_empty == 0 {
            return self.leaf(b);
        }

        let cp = cprob / num_empty as f64;
        let cp9 = cp * 0.9;
        let cp1 = cp * 0.1;

        let mut total = 0.0f64;
        let mut x = b;
        x |= x >> 2;
        x |= x >> 1;
        let mut empty_bits = (!x) & 0x1111_1111_1111_1111;
        while empty_bits != 0 {
            let shift = empty_bits.trailing_zeros();
            empty_bits &= empty_bits - 1;
            total += 0.9 * self.max_node(b | (1u64 << shift), cp9, depth + 1);
            total += 0.1 * self.max_node(b | (2u64 << shift), cp1, depth + 1);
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
    if let Some(ld) = opts().late_depth {
        if count1024(b) >= opts().late_min1024 {
            max_depth = ld;
        }
    }
    let in_a4 = nn.is_some() && a4::active(b);
    if in_a4 {
        max_depth = a4::options().depth.unwrap_or(max_depth);
    }
    max_depth = max_depth.min(MAX_SEARCH_DEPTH);
    let mut scored: Vec<(u8, f64, bool)> = Vec::new();
    let mut forced: Vec<(u8, f64, bool)> = Vec::new();
    SEARCH_TT.with(|cell| {
        let mut tt = cell.borrow_mut();
        let mut search = Search::new(tables, nn, &mut tt, max_depth, in_a4);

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
    });

    if opts().cashout && !forced.is_empty() && !scored.is_empty() {
        scored.extend(forced.iter().cloned());
    }
    let chosen = if !scored.is_empty() {
        &mut scored
    } else {
        &mut forced
    };
    chosen.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    if let Some(&(preferred, _, false)) = chosen.first() {
        if let Some(dir) = a4::deposit_move(b, tables, preferred) {
            if let Some(index) = chosen.iter().position(|m| m.0 == dir) {
                chosen[..=index].rotate_right(1);
            }
        }
    }
    chosen.clone()
}

#[derive(Clone, Copy)]
struct LeafEntry {
    key: u64,
    val: f64,
}

const LEAF_BITS: u32 = 15; // 32K entries = 512 KB per thread
const LEAF_SIZE: usize = 1 << LEAF_BITS;

struct ThreadLeafCache {
    tag: u64,
    entries: Vec<LeafEntry>,
}

thread_local! {
    static LEAF_CACHE: std::cell::RefCell<ThreadLeafCache> = std::cell::RefCell::new(ThreadLeafCache {
        tag: 0,
        entries: vec![LeafEntry { key: 0, val: 0.0 }; LEAF_SIZE],
    });
}

#[inline]
fn eval_leaf_uncached(b: u64, tables: &Tables, nn: Option<&NTupleNetwork>, in_a4: bool) -> f64 {
    let Some(nn) = nn else {
        return board::board_heuristic(b, tables);
    };
    if in_a4 {
        let opts = a4::options();
        let lambda = opts.lambda.unwrap_or_else(grid_lambda);
        let feed = if opts.feed == 0.0 {
            0.0
        } else {
            opts.feed * a4::feed_value(b)
        };
        nn_leaf_with_lambda(nn, b, lambda) + feed
    } else {
        nn_leaf(nn, b)
    }
}

#[inline]
fn eval_leaf(b: u64, tables: &Tables, nn: Option<&NTupleNetwork>, in_a4: bool) -> f64 {
    if b == 0 || nn.is_none() {
        return eval_leaf_uncached(b, tables, nn, in_a4);
    }
    let nn_ptr = nn.unwrap() as *const NTupleNetwork as usize as u64;
    let lambda = if in_a4 {
        a4::options().lambda.unwrap_or_else(grid_lambda)
    } else {
        grid_lambda()
    };
    let tag = nn_ptr ^ lambda.to_bits().rotate_left(7) ^ u64::from(in_a4);
    LEAF_CACHE.with(|cell| {
        let mut cache = cell.borrow_mut();
        if cache.tag != tag {
            for e in cache.entries.iter_mut() {
                e.key = 0;
            }
            cache.tag = tag;
        }
        let idx = (b.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> (64 - LEAF_BITS)) as usize;
        let e = unsafe { cache.entries.get_unchecked(idx) };
        if e.key == b {
            return e.val;
        }
        let v = eval_leaf_uncached(b, tables, nn, in_a4);
        let e = unsafe { cache.entries.get_unchecked_mut(idx) };
        e.key = b;
        e.val = v;
        v
    })
}

#[inline]
pub fn best_move(
    b: u64,
    tables: &Tables,
    nn: Option<&NTupleNetwork>,
    depth: Option<u32>,
) -> Option<u8> {
    let moves = ranked_moves(b, tables, nn, depth);
    moves.first().map(|m| m.0)
}

/// Finite-horizon "release" value: exact expectimax over `h` player moves where
/// every move is allowed (2048-forming moves end the game with their reward) and
/// the leaf after `h` moves is worth `leaf_scale * V(afterstate)` (0 = only count
/// points collected inside the horizon).
pub struct Release<'a> {
    tables: &'a Tables,
    nn: Option<&'a NTupleNetwork>,
    leaf_scale: f64,
    memo: HashMap<(u64, u8), f64>,
}

impl<'a> Release<'a> {
    pub fn new(tables: &'a Tables, nn: Option<&'a NTupleNetwork>, leaf_scale: f64) -> Self {
        Release {
            tables,
            nn,
            leaf_scale,
            memo: HashMap::new(),
        }
    }

    /// Value of a player node (board after spawn) with `h` moves left.
    pub fn player(&mut self, b: u64, h: u8) -> f64 {
        if h == 0 {
            return 0.0;
        }
        let mut best = 0.0f64; // no legal move -> game over, nothing more
        for dir in 0..4u8 {
            let a = board::execute_move(b, dir, self.tables);
            if a == b {
                continue;
            }
            let r = board::move_score(b, dir, self.tables) as f64;
            let v = if board::contains_2048(a) {
                r
            } else {
                r + self.after(a, h - 1)
            };
            if v > best {
                best = v;
            }
        }
        best
    }

    /// Value of an afterstate with `h` moves left (expectation over the spawn).
    pub fn after(&mut self, a: u64, h: u8) -> f64 {
        if h == 0 {
            return if self.leaf_scale != 0.0 {
                self.leaf_scale * self.nn.map_or(0.0, |n| n.evaluate(a) as f64)
            } else {
                0.0
            };
        }
        if let Some(v) = self.memo.get(&(a, h)) {
            return *v;
        }
        let mut total = 0.0;
        let mut n = 0u32;
        for pos in 0..16u32 {
            if (a >> (4 * pos)) & 0xF != 0 {
                continue;
            }
            n += 1;
            total += 0.9 * self.player(a | (1u64 << (4 * pos)), h);
            total += 0.1 * self.player(a | (2u64 << (4 * pos)), h);
        }
        let v = if n == 0 { 0.0 } else { total / n as f64 };
        self.memo.insert((a, h), v);
        v
    }

    /// Ranked root moves by release value.
    pub fn ranked(&mut self, b: u64, h: u8) -> Vec<(u8, f64, bool)> {
        let mut out = Vec::new();
        for dir in 0..4u8 {
            let a = board::execute_move(b, dir, self.tables);
            if a == b {
                continue;
            }
            let r = board::move_score(b, dir, self.tables) as f64;
            let term = board::contains_2048(a);
            let v = if term { r } else { r + self.after(a, h - 1) };
            out.push((dir, v, term));
        }
        out.sort_by(|x, y| {
            y.1.partial_cmp(&x.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| y.2.cmp(&x.2))
        });
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::heuristic::Weights;

    #[test]
    fn cross_target_picks_highest_crossing_swipe_and_stops_once_crossed() {
        let tables = Tables::new(&Weights::default());
        // Row 2: 1024 1024 0 0, Row 3: 0 1024 1024 0 -> LEFT/RIGHT = +4096, UP/DOWN = +2048.
        let b: u64 = 0x0aa0_00aa_0000_0000;
        let res =
            cross_target_override_with_target(b, 47000, &tables, 50829).expect("should cross");
        assert!(
            res[0].0 == 2 || res[0].0 == 3,
            "expected LEFT/RIGHT (+4096), got {:?}",
            res
        );
        assert_eq!(res[0].1, 4096.0);
        // Once exact_score already >= target, override must not fire.
        assert!(cross_target_override_with_target(b, 50832, &tables, 50829).is_none());
        // Below reach: +4096 from 46000 = 50096 < 50829 -> None.
        assert!(cross_target_override_with_target(b, 46000, &tables, 50829).is_none());
    }

    #[test]
    fn band_guard_detects_away_lift_across_symmetries() {
        let tables = Tables::new(&Weights::default());
        // Famous m1460 board (Bottom band: rows 2-3, away = UP=0):
        //   .    .    .    .
        //   .    2    4   16
        //   2  128 1024  128
        // 1024 512  256  128
        let b_bot: u64 = 0x789a_7a71_4210_0000;
        assert!(band_guard_move_violates(b_bot, 0, &tables, false, 1, false));
        assert!(!band_guard_move_violates(
            b_bot, 1, &tables, false, 1, false
        ));
        assert!(!band_guard_move_violates(
            b_bot, 2, &tables, false, 1, false
        ));
        assert!(!band_guard_move_violates(
            b_bot, 3, &tables, false, 1, false
        ));

        // Right-band board ([6] m1989: cols 2-3, away = LEFT=2):
        //   0    0    0 1024
        //   0    0    4  512
        //   0    2  256 1024
        //   4   16 1024  512
        let b_right: u64 = 0x9a42_a810_9200_a000;
        assert!(band_guard_move_violates(
            b_right, 2, &tables, false, 1, false
        ));
        assert!(!band_guard_move_violates(
            b_right, 0, &tables, false, 1, false
        ));

        // Veto demotes UP below LEFT on b_bot.
        let mut ranked = vec![
            (0u8, 10000.0, false),
            (2u8, 9500.0, false),
            (1u8, 9000.0, false),
        ];
        apply_band_guard_with_opts(
            b_bot,
            &mut ranked,
            &tables,
            false,
            BandGuardOpts {
                action: BandGuardAction::Veto,
                scope: BandGuardScope::Both,
                include_512: false,
                min_1024: 1,
                slot_mode: false,
            },
        );
        assert_eq!(ranked[0].0, 2);
        assert_eq!(ranked[2].0, 0);

        // Penalty 1000 swaps UP (10000-1000=9000) below LEFT (9500), penalty 200 keeps UP (9800 > 9500).
        let mut r2 = vec![(0u8, 10000.0, false), (2u8, 9500.0, false)];
        apply_band_guard_with_opts(
            b_bot,
            &mut r2,
            &tables,
            false,
            BandGuardOpts {
                action: BandGuardAction::Penalty(1000.0),
                scope: BandGuardScope::Early,
                include_512: false,
                min_1024: 1,
                slot_mode: false,
            },
        );
        assert_eq!(r2[0].0, 2);

        // 512 adjacent to 1024 lifted out into row 1 while 1024 shifts to row 2 (stays in band):
        //   2    0    0    0
        //   0    0    0    0
        // 512    4    0    0
        // 1024 512  256  128
        let b_512: u64 = 0x789a_0029_0000_0001;
        assert!(!band_guard_move_violates(
            b_512, 0, &tables, false, 1, false
        ));
        assert!(band_guard_move_violates(b_512, 0, &tables, true, 1, false));
    }
}
