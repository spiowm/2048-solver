use crate::board;
use crate::heuristic::{Tables, Weights};
use crate::ntuple::NTupleNetwork;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

// This monobank variant terminates at the first 2048. A negative terminal
// target propagates the opportunity cost of losing the build lane much more
// clearly through an approximate value function than the mathematically exact
// but weak zero target. We optimize the high-score tail, not average short-run
// merge reward.
const TERMINAL_TARGET: f32 = 0.0;
const SURVIVAL_MODE: bool = false;
const SCORE_TO_MOVES_SCALE: f32 = 0.05;

/// Parallel (Hogwild) afterstate TD(0) training. All worker threads share one
/// NTupleNetwork and update it lock-free; the main thread periodically evaluates
/// and checkpoints.
pub fn train(moves_to_train: u64, alpha: f32, out: &str, resume: Option<String>, eval_every: u32) {
    let resumed = resume.is_some();
    let net = if let Some(path) = resume {
        println!("Resuming from {}", path);
        NTupleNetwork::load(&path).unwrap_or_else(|_| {
            println!("Failed to load weights, creating new.");
            NTupleNetwork::new()
        })
    } else {
        println!("Starting fresh training");
        NTupleNetwork::new()
    };
    if SURVIVAL_MODE && resumed {
        println!(
            "Scaling score-value initialization by {} for survival training",
            SCORE_TO_MOVES_SCALE
        );
        net.scale(SCORE_TO_MOVES_SCALE);
    }
    let net = Arc::new(net);
    let tables = Arc::new(Tables::new(&Weights::default()));

    let n_threads = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    println!("Training on {} threads (Hogwild)", n_threads);

    let moves_done = Arc::new(AtomicU64::new(0));
    let games_done = Arc::new(AtomicU64::new(0));
    let stop = Arc::new(AtomicBool::new(false));
    let start = Instant::now();

    let mut handles = Vec::new();
    for t in 0..n_threads {
        let net = net.clone();
        let tables = tables.clone();
        let moves_done = moves_done.clone();
        let games_done = games_done.clone();
        let stop = stop.clone();
        handles.push(thread::spawn(move || {
            let mut rng = ChaCha8Rng::seed_from_u64(12345 + t as u64 * 99_999_989);
            while !stop.load(Ordering::Relaxed) {
                let m = play_and_train_one_game(&net, &tables, &mut rng, alpha);
                moves_done.fetch_add(m, Ordering::Relaxed);
                games_done.fetch_add(1, Ordering::Relaxed);
            }
        }));
    }

    // Main thread: monitor, evaluate, checkpoint.
    let mut last_eval_games = 0u64;
    let mut eval_rng = ChaCha8Rng::seed_from_u64(777);
    loop {
        thread::sleep(Duration::from_millis(300));
        let md = moves_done.load(Ordering::Relaxed);
        let gd = games_done.load(Ordering::Relaxed);

        if gd - last_eval_games >= eval_every as u64 {
            let elapsed = start.elapsed().as_secs_f32();
            let mut scores = Vec::with_capacity(30);
            for _ in 0..30 {
                scores.push(eval_game(&net, &tables, &mut eval_rng));
            }
            scores.sort_unstable();
            let median = scores[15];
            println!(
                "Games: {}, Moves: {}, Speed: {:.0} moves/s, Median Score: {}",
                gd,
                md,
                md as f32 / elapsed,
                median
            );
            net.save(out).expect("Failed to save checkpoint");
            last_eval_games = gd;
        }

        if md >= moves_to_train {
            stop.store(true, Ordering::Relaxed);
            break;
        }
    }

    for h in handles {
        h.join().unwrap();
    }
    net.save(out).expect("Failed to save final weights");
    println!("Training complete.");
}

/// Play one greedy self-play game, applying afterstate TD updates. Returns the
/// number of moves played.
fn play_and_train_one_game(
    net: &NTupleNetwork,
    tables: &Tables,
    rng: &mut ChaCha8Rng,
    alpha: f32,
) -> u64 {
    let mut b = crate::game::insert_random_tile(0, rng);
    b = crate::game::insert_random_tile(b, rng);
    let (mut moves, entries) = train_from_state(net, tables, rng, alpha, b, true);

    // Carousel shaping: replay scarce late-game tails. Stage 1 gets one extra
    // trajectory and stage 2 gets three; this makes late tables learn at a rate
    // comparable to the early table instead of seeing only a tiny episode tail.
    if let Some(s) = entries[0] {
        moves += train_from_state(net, tables, rng, alpha, s, false).0;
    }
    if let Some(s) = entries[1] {
        for _ in 0..3 {
            moves += train_from_state(net, tables, rng, alpha, s, false).0;
        }
    }
    moves
}

fn train_from_state(
    net: &NTupleNetwork,
    tables: &Tables,
    rng: &mut ChaCha8Rng,
    alpha: f32,
    mut b: u64,
    collect_entries: bool,
) -> (u64, [Option<u64>; 2]) {
    let mut moves = 0u64;
    let mut entries = [None, None];
    let mut last_afterstate: Option<u64> = None;

    loop {
        if board::contains_2048(b) {
            break;
        }

        let mut best_val = f32::NEG_INFINITY;
        let mut best_afterstate = b;
        let mut best_reward = 0.0f32;
        let mut valid_moves = 0;

        for dir in 0..4 {
            let after = board::execute_move(b, dir, tables);
            if after != b {
                let r = board::move_score(b, dir, tables) as f32;
                let learning_reward = if SURVIVAL_MODE { 1.0 } else { r };
                let score_tiebreak = if SURVIVAL_MODE {
                    SCORE_TO_MOVES_SCALE * r
                } else {
                    0.0
                };
                let mut val = learning_reward + score_tiebreak + net.evaluate(after);
                if board::contains_2048(after) {
                    val = -1e9 + learning_reward; // only if forced
                }
                if val > best_val {
                    best_val = val;
                    best_afterstate = after;
                    best_reward = learning_reward;
                }
                valid_moves += 1;
            }
        }

        if valid_moves == 0 {
            if let Some(prev) = last_afterstate {
                net.update(prev, TERMINAL_TARGET, alpha);
            }
            break;
        }
        // Standard afterstate TD(0): the preceding afterstate learns the
        // immediate reward of this move plus the value of its new afterstate.
        // This is the stable objective used by the strong baseline; carousel
        // replay below only changes which late states are sampled more often.
        let target = best_reward + net.evaluate(best_afterstate);
        if let Some(prev) = last_afterstate {
            net.update(prev, target, alpha);
        }
        last_afterstate = Some(best_afterstate);
        moves += 1;
        b = best_afterstate;
        b = crate::game::insert_random_tile(b, rng);
        if collect_entries {
            let mut n1024 = 0;
            let mut tmp = b;
            for _ in 0..16 {
                if (tmp & 0xF) == 10 {
                    n1024 += 1;
                }
                tmp >>= 4;
            }
            if n1024 >= 2 && entries[0].is_none() {
                entries[0] = Some(b);
            }
            if n1024 >= 3 && entries[1].is_none() {
                entries[1] = Some(b);
            }
        }
    }
    (moves, entries)
}

fn eval_game(net: &NTupleNetwork, tables: &Tables, rng: &mut ChaCha8Rng) -> u32 {
    let mut b = crate::game::insert_random_tile(0, rng);
    b = crate::game::insert_random_tile(b, rng);
    let mut score = 0u32;

    loop {
        if board::contains_2048(b) {
            break;
        }
        let mut best_val = f32::NEG_INFINITY;
        let mut best_afterstate = b;
        let mut best_reward = 0u32;
        let mut valid_moves = 0;

        for dir in 0..4 {
            let after = board::execute_move(b, dir, tables);
            if after != b {
                let r = board::move_score(b, dir, tables);
                let learning_reward = if SURVIVAL_MODE { 1.0 } else { r as f32 };
                let score_tiebreak = if SURVIVAL_MODE {
                    SCORE_TO_MOVES_SCALE * r as f32
                } else {
                    0.0
                };
                let mut val = learning_reward + score_tiebreak + net.evaluate(after);
                if board::contains_2048(after) {
                    val = -1e9 + learning_reward;
                }
                if val > best_val {
                    best_val = val;
                    best_afterstate = after;
                    best_reward = r;
                }
                valid_moves += 1;
            }
        }

        if valid_moves == 0 {
            break;
        }
        score += best_reward;
        b = best_afterstate;
        b = crate::game::insert_random_tile(b, rng);
    }
    score
}
