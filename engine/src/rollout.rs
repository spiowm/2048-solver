//! Compare late-game moves by the fraction of simulated continuations that
//! reach the target score. Every candidate uses the same set of local seeds.
use crate::board;
use crate::heuristic::Tables;
use crate::ntuple::NTupleNetwork;
use crate::search;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use std::sync::OnceLock;

pub struct RolloutOpts {
    pub k: u32,
    pub min1024: u32,
    pub min_score: u64,
    pub target: u64,
    pub margin: u32,
    pub threads: usize,
}

pub fn opts() -> &'static RolloutOpts {
    static O: OnceLock<RolloutOpts> = OnceLock::new();
    O.get_or_init(|| {
        let num = |k: &str, d: u64| {
            std::env::var(k)
                .ok()
                .and_then(|v| v.trim().parse::<u64>().ok())
                .unwrap_or(d)
        };
        RolloutOpts {
            k: num("ROLLOUT_K", 0) as u32,
            min1024: num("ROLLOUT_MIN1024", 4) as u32,
            min_score: num("ROLLOUT_MIN_SCORE", 45000),
            target: num("ROLLOUT_TARGET", 50829),
            margin: num("ROLLOUT_MARGIN", 2) as u32,
            threads: num("ROLLOUT_THREADS", 0) as usize,
        }
    })
}

fn pool() -> Option<&'static rayon::ThreadPool> {
    static P: OnceLock<Option<rayon::ThreadPool>> = OnceLock::new();
    P.get_or_init(|| {
        let t = opts().threads;
        if t == 0 {
            None
        } else {
            Some(
                rayon::ThreadPoolBuilder::new()
                    .num_threads(t)
                    .build()
                    .expect("rollout pool"),
            )
        }
    })
    .as_ref()
}

fn count1024(b: u64) -> u32 {
    (0..16).filter(|&q| (b >> (4 * q)) & 0xF == 10).count() as u32
}

/// Baseline policy shared by the game and its simulated continuations.
pub fn policy_step(
    b: u64,
    score: u64,
    tables: &Tables,
    nn: Option<&NTupleNetwork>,
    depth: Option<u32>,
    switched: &mut bool,
    releasing: &mut bool,
) -> Option<u8> {
    if let Some(cr) = search::cross_target_override(b, score, tables) {
        search::update_switched(b, switched);
        return Some(cr[0].0);
    }
    let ranked = search::ranked_moves_two_stage(b, tables, nn, depth, switched);
    if ranked.is_empty() {
        return None;
    }
    let mut d = ranked[0].0;
    let lam = search::current_lambda(*switched);
    if let Some(rr) = search::release_override(b, &ranked, tables, nn, lam, releasing) {
        d = rr[0].0;
    }
    Some(d)
}

/// Simulate continuations only while the target is still in reach and play continues.
pub fn gate(b: u64, score: u64, releasing: bool) -> bool {
    let o = opts();
    o.k > 0 && !releasing && count1024(b) >= o.min1024 && score >= o.min_score && score < o.target
}

fn mix(mut x: u64) -> u64 {
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51afd7ed558ccd);
    x ^= x >> 33;
    x = x.wrapping_mul(0xc4ceb9fe1a85ec53);
    x ^ (x >> 33)
}

#[allow(clippy::too_many_arguments)]
fn one_rollout(
    after: u64,
    score: u64,
    seed: u64,
    tables: &Tables,
    nn: Option<&NTupleNetwork>,
    depth: Option<u32>,
    switched: bool,
    releasing: bool,
) -> u64 {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut board = crate::game::insert_random_tile(after, &mut rng);
    let mut score = score;
    let (mut sw, mut rel) = (switched, releasing);
    while let Some(d) = policy_step(board, score, tables, nn, depth, &mut sw, &mut rel) {
        score += board::move_score(board, d, tables) as u64;
        board = board::execute_move(board, d, tables);
        if board::contains_2048(board) {
            break;
        }
        board = crate::game::insert_random_tile(board, &mut rng);
    }
    score
}

/// Count target-reaching continuations for each legal move.
#[allow(clippy::too_many_arguments)]
pub fn move_wins(
    b: u64,
    score: u64,
    tables: &Tables,
    nn: Option<&NTupleNetwork>,
    depth: Option<u32>,
    switched: bool,
    releasing: bool,
) -> [Option<u32>; 4] {
    let o = opts();
    let base = mix(b ^ mix(score.wrapping_add(0x9E3779B97F4A7C15)));
    let mut legal: Vec<(u8, u64, u64)> = Vec::new();
    let mut out = [None; 4];
    for a in 0..4u8 {
        let after = board::execute_move(b, a, tables);
        if after == b {
            continue;
        }
        let pts = board::move_score(b, a, tables) as u64;
        if board::contains_2048(after) {
            out[a as usize] = Some(if score + pts >= o.target { o.k } else { 0 });
        } else {
            legal.push((a, after, score + pts));
        }
    }
    let jobs: Vec<(usize, u32)> = (0..legal.len())
        .flat_map(|j| (0..o.k).map(move |r| (j, r)))
        .collect();
    let run = || -> Vec<u32> {
        let wins: Vec<(usize, bool)> = jobs
            .par_iter()
            .map(|&(j, r)| {
                let (_, after, s) = legal[j];
                let seed = mix(base ^ (r as u64 + 1).wrapping_mul(0xA24BAED4963EE407));
                (
                    j,
                    one_rollout(after, s, seed, tables, nn, depth, switched, releasing) >= o.target,
                )
            })
            .collect();
        let mut c = vec![0u32; legal.len()];
        for (j, w) in wins {
            c[j] += w as u32;
        }
        c
    };
    let counts = match pool() {
        Some(p) => p.install(run),
        None => run(),
    };
    for (j, &(a, _, _)) in legal.iter().enumerate() {
        out[a as usize] = Some(counts[j]);
    }
    out
}

/// Switch only when the improvement meets the configured margin.
#[allow(clippy::too_many_arguments)]
pub fn choose(
    b: u64,
    score: u64,
    pol: u8,
    tables: &Tables,
    nn: Option<&NTupleNetwork>,
    depth: Option<u32>,
    switched: bool,
    releasing: bool,
) -> u8 {
    let w = move_wins(b, score, tables, nn, depth, switched, releasing);
    let margin = opts().margin;
    let pw = match w[pol as usize] {
        Some(x) => x,
        None => return pol,
    };
    let mut best = pol;
    let mut bw = pw;
    for a in 0..4u8 {
        if let Some(x) = w[a as usize] {
            if a != pol && x.saturating_sub(pw) >= margin && x > bw {
                best = a;
                bw = x;
            }
        }
    }
    best
}
