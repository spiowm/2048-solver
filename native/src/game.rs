/// Self-play game loop and statistics reporting.
use crate::board;
use crate::heuristic::{Tables, Weights};
use crate::rollout;
use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;

type GameRng = ChaCha8Rng;

#[derive(Debug, Clone)]
pub struct GameResult {
    pub score: u64,
    pub max_tile: u32,
    pub moves: u32,
    pub ended_by_2048: bool,
}

/// Insert a random tile (2 with prob 0.9, 4 with prob 0.1) into a random empty cell.
pub fn insert_random_tile(board: u64, rng: &mut GameRng) -> u64 {
    // Collect empty positions
    let mut empties = [0u8; 16];
    let mut n = 0;
    let mut b = board;
    for i in 0..16u8 {
        if (b & 0xF) == 0 {
            empties[n] = i;
            n += 1;
        }
        b >>= 4;
    }
    if n == 0 {
        return board;
    }
    let pos = empties[rng.gen_range(0..n)];
    let exp: u64 = if rng.gen::<f64>() < 0.9 { 1 } else { 2 };
    board | (exp << (4 * pos))
}

/// Count tiles with a particular exponent in the packed board.
pub fn count_exp(mut board: u64, exponent: u64) -> u32 {
    let mut count = 0;
    for _ in 0..16 {
        count += u32::from(board & 0xF == exponent);
        board >>= 4;
    }
    count
}

/// Play one complete game with locally generated spawns.
pub fn play_one_game(
    tables: &Tables,
    rng: &mut GameRng,
    nn: Option<&crate::ntuple::NTupleNetwork>,
    depth: Option<u32>,
) -> GameResult {
    let mut board = 0u64;
    board = insert_random_tile(board, rng);
    board = insert_random_tile(board, rng);
    let mut score = 0u64;
    let mut moves = 0u32;
    let mut ended_by_2048 = false;

    let mut late = false;
    let mut finishing = false;

    while let Some(mut dir) =
        rollout::policy_step(board, score, tables, nn, depth, &mut late, &mut finishing)
    {
        if rollout::gate(board, score, finishing) {
            dir = rollout::choose(board, score, dir, tables, nn, depth, late, finishing);
        }
        score += board::move_score(board, dir, tables) as u64;
        board = board::execute_move(board, dir, tables);
        moves += 1;
        if board::contains_2048(board) {
            ended_by_2048 = true;
            break;
        }
        board = insert_random_tile(board, rng);
    }

    let max_exp = {
        let mut mx = 0u32;
        let mut b = board;
        for _ in 0..16 {
            mx = mx.max((b & 0xF) as u32);
            b >>= 4;
        }
        mx
    };
    let max_tile = if max_exp == 0 { 0 } else { 1u32 << max_exp };

    GameResult {
        score,
        max_tile,
        moves,
        ended_by_2048,
    }
}

/// Run N games in parallel and print statistics.
pub fn run_selfplay(
    n_games: u32,
    seed: u64,
    weights: &Weights,
    threads: usize,
    nn_path: Option<String>,
    depth: Option<u32>,
) {
    let tables = Tables::new(weights);
    let net = nn_path.map(|p| crate::ntuple::NTupleNetwork::load(&p).expect("Failed to load nn"));
    let start = std::time::Instant::now();

    let results = run_games_parallel(n_games, seed, &tables, threads, net.as_ref(), depth);

    let elapsed = start.elapsed().as_secs_f64();
    for (i, r) in results.iter().enumerate() {
        let tag = if r.ended_by_2048 { "2048!" } else { "stuck" };
        println!(
            "game {:>3}: score={:>7}  max_tile={:>5}  moves={:>5}  {}",
            i + 1,
            r.score,
            r.max_tile,
            r.moves,
            tag
        );
    }
    print_stats(&results, n_games, elapsed);
}

/// Run games in parallel across threads. Each thread gets a unique sub-seed.
pub fn run_games_parallel(
    n_games: u32,
    seed: u64,
    tables: &Tables,
    threads: usize,
    nn: Option<&crate::ntuple::NTupleNetwork>,
    depth: Option<u32>,
) -> Vec<GameResult> {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads.max(1))
        .build()
        .expect("failed to build self-play thread pool");

    pool.install(|| {
        (0..n_games as usize)
            .into_par_iter()
            .map(|i| {
                let game_seed = seed
                    .wrapping_add(i as u64)
                    .wrapping_mul(6364136223846793005);
                let mut rng = GameRng::seed_from_u64(game_seed);
                play_one_game(tables, &mut rng, nn, depth)
            })
            .collect()
    })
}

pub fn print_stats(results: &[GameResult], n_games: u32, elapsed: f64) {
    let mut scores: Vec<u64> = results.iter().map(|r| r.score).collect();
    scores.sort();
    let n = scores.len();
    let min = scores[0];
    let max = scores[n - 1];
    let mean = scores.iter().sum::<u64>() / n as u64;
    let median = if n.is_multiple_of(2) {
        (scores[n / 2 - 1] + scores[n / 2]) / 2
    } else {
        scores[n / 2]
    };
    let by2048 = results.iter().filter(|r| r.ended_by_2048).count();
    let reach_50k = scores.iter().filter(|&&s| s >= 50000).count();

    println!("------------------------------------------------------");
    println!(
        "games={}  time={:.1}s  ({:.3}s/game)",
        n_games,
        elapsed,
        elapsed / n_games as f64
    );
    println!(
        "SCORE: min={} mean={} median={} max={}",
        min, mean, median, max
    );
    println!(
        "score >= 50000: {}/{}  ended by 2048: {}/{}",
        reach_50k, n, by2048, n
    );
}

/// Run games and return median score (for tuning).
pub fn eval_median_score(n_games: u32, seed: u64, weights: &Weights, threads: usize) -> u64 {
    let tables = Tables::new(weights);
    let results = run_games_parallel(n_games, seed, &tables, threads, None, None);
    let mut scores: Vec<u64> = results.iter().map(|r| r.score).collect();
    scores.sort();
    let n = scores.len();
    if n.is_multiple_of(2) {
        (scores[n / 2 - 1] + scores[n / 2]) / 2
    } else {
        scores[n / 2]
    }
}
