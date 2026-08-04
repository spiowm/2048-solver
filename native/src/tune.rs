/// Heuristic weight tuning via coordinate ascent and random search.
use crate::game;
use crate::heuristic::Weights;

/// Weight names and their reasonable search ranges (min, max, step).
const TUNABLE_WEIGHTS: &[(&str, f64, f64, f64)] = &[
    ("empty_weight", 50.0, 800.0, 30.0),
    ("merges_weight", 200.0, 1500.0, 50.0),
    ("mono_weight", 10.0, 200.0, 5.0),
    ("sum_weight", 2.0, 50.0, 2.0),
    ("content_weight", 0.0, 20.0, 1.0),
    ("adj_max_weight", 10000.0, 200000.0, 5000.0),
    ("penalty_2048", 1000000.0, 10000000.0, 500000.0),
    ("lost_penalty", 50000.0, 500000.0, 25000.0),
    ("mono_power", 2.0, 6.0, 0.5),
    ("sum_power", 2.0, 5.0, 0.25),
    // Extended features
    ("corner_bonus", 0.0, 50000.0, 5000.0),
    ("edge_bonus", 0.0, 30000.0, 3000.0),
    ("sep_bonus", 0.0, 50000.0, 5000.0),
    ("lane_bonus", 0.0, 5000.0, 500.0),
    ("high_pair_penalty", 0.0, 100000.0, 10000.0),
];

pub fn run_tune(games_per_eval: u32, seed: u64, method: &str, iters: u32, threads: usize) {
    match method {
        "coord" => coordinate_ascent(games_per_eval, seed, iters, threads),
        "random" => random_search(games_per_eval, seed, iters, threads),
        _ => {
            eprintln!("Unknown method '{}'. Use 'coord' or 'random'.", method);
            std::process::exit(1);
        }
    }
}

fn coordinate_ascent(games_per_eval: u32, seed: u64, iters: u32, threads: usize) {
    let mut best_w = Weights::default();
    let mut best_score = crate::game::eval_median_score(games_per_eval, seed, &best_w, threads);
    println!("Baseline median score: {}", best_score);
    println!("Baseline weights: {}", best_w.to_string_compact());
    println!();

    for iter in 0..iters {
        let mut improved = false;
        for &(name, lo, hi, step) in TUNABLE_WEIGHTS {
            let orig_val = best_w.get(name);

            // Try increasing
            let up = (orig_val + step).min(hi);
            if (up - orig_val).abs() > 1e-9 {
                let mut w_try = best_w.clone();
                w_try.set(name, up);
                let s = game::eval_median_score(games_per_eval, seed, &w_try, threads);
                if s > best_score {
                    println!(
                        "  iter={} {}={:.2} -> {:.2}: median {} -> {} ✓",
                        iter, name, orig_val, up, best_score, s
                    );
                    best_score = s;
                    best_w = w_try;
                    improved = true;
                    continue; // move on to next weight
                }
            }

            // Try decreasing
            let down = (orig_val - step).max(lo);
            if (down - orig_val).abs() > 1e-9 {
                let mut w_try = best_w.clone();
                w_try.set(name, down);
                let s = game::eval_median_score(games_per_eval, seed, &w_try, threads);
                if s > best_score {
                    println!(
                        "  iter={} {}={:.2} -> {:.2}: median {} -> {} ✓",
                        iter, name, orig_val, down, best_score, s
                    );
                    best_score = s;
                    best_w = w_try;
                    improved = true;
                }
            }
        }
        println!("--- iter {} done. best median={} ---", iter, best_score);
        if !improved {
            println!("No improvement in this round, stopping early.");
            break;
        }
    }

    println!();
    println!("===== BEST WEIGHTS =====");
    println!("{}", best_w.to_string_compact());
    println!("Median score: {}", best_score);
}

fn random_search(games_per_eval: u32, seed: u64, iters: u32, threads: usize) {
    use rand::Rng;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut best_w = Weights::default();
    let mut best_score = game::eval_median_score(games_per_eval, seed, &best_w, threads);
    println!("Baseline median score: {}", best_score);

    for iter in 0..iters {
        let mut w_try = best_w.clone();
        // Perturb 1-3 random weights
        let n_perturb = rng.gen_range(1..=3);
        for _ in 0..n_perturb {
            let idx = rng.gen_range(0..TUNABLE_WEIGHTS.len());
            let (name, lo, hi, _step) = TUNABLE_WEIGHTS[idx];
            let v = rng.gen_range(lo..=hi);
            w_try.set(name, v);
        }

        let s = game::eval_median_score(games_per_eval, seed, &w_try, threads);
        if s > best_score {
            println!("iter {}: NEW BEST median={} (was {})", iter, s, best_score);
            best_score = s;
            best_w = w_try;
        } else if iter % 20 == 0 {
            println!("iter {}: best median={}", iter, best_score);
        }
    }

    println!();
    println!("===== BEST WEIGHTS =====");
    println!("{}", best_w.to_string_compact());
    println!("Median score: {}", best_score);
}
