mod a4;
mod board;
mod game;
mod heuristic;
mod ntuple;
mod rollout;
mod search;
mod train;
mod tune;

use clap::{Parser, Subcommand};
use heuristic::Weights;

#[derive(Parser)]
#[command(
    name = "solver2048",
    about = "Offline solver for 2048 with a first-2048 finish"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Run self-play games and report score statistics
    Selfplay {
        /// Number of games to play
        #[arg(long, default_value_t = 100, value_parser = clap::value_parser!(u32).range(1..))]
        games: u32,
        /// Base seed; the same seed replays the same set of games
        #[arg(long, default_value_t = 12345)]
        seed: u64,
        /// Heuristic overrides as name=value pairs, comma separated
        #[arg(long)]
        weights: Option<String>,
        /// Worker threads, 0 uses every core
        #[arg(long, default_value_t = 0)]
        threads: usize,
        /// N-tuple model weights; without it the built-in heuristic plays
        #[arg(long)]
        nn: Option<String>,
        /// Search depth; adaptive when omitted
        #[arg(long)]
        depth: Option<u32>,
        /// Switch to this model on a dense endgame board and use the tuned endgame profile
        #[arg(long, requires = "nn")]
        late_nn: Option<String>,
    },
    /// Train N-Tuple network using TD(0)
    Train {
        #[arg(long)]
        moves: u64,
        #[arg(long, default_value_t = 0.01)]
        alpha: f32,
        #[arg(long)]
        out: String,
        #[arg(long)]
        resume: Option<String>,
        #[arg(long, default_value_t = 500)]
        eval_every: u32,
    },
    /// Tune the hand-built board heuristic
    Tune {
        #[arg(long, default_value_t = 60)]
        games_per_eval: u32,
        #[arg(long, default_value_t = 12345)]
        seed: u64,
        #[arg(long, default_value = "coord")]
        method: String,
        #[arg(long, default_value_t = 200)]
        iters: u32,
        #[arg(long, default_value_t = 0)]
        threads: usize,
    },
    /// Dump heuristic value and ranked moves for a given board
    Dump {
        #[arg(long)]
        board: String,
    },
    /// Return the best move direction for a given board
    Bestmove {
        #[arg(long)]
        board: String,
        #[arg(long)]
        nn: String,
        #[arg(long)]
        depth: Option<u32>,
    },
    /// Read one hex board per line and print directions in ranked order.
    Serve {
        #[arg(long)]
        nn: String,
        #[arg(long)]
        depth: Option<u32>,
    },
}

/// Endgame settings behind the two-model results in docs/benchmark.md.
const ENDGAME_PROFILE: [(&str, &str); 8] = [
    ("A4_FEED", "3"),
    ("BAND_GUARD", "1250"),
    ("RELEASE_H", "4"),
    ("A4_RELEASE_TARGET", "52200"),
    ("CROSS_TARGET", "52152"),
    ("ROLLOUT_K", "128"),
    ("ROLLOUT_MIN_SCORE", "42000"),
    ("ROLLOUT_TARGET", "52050"),
];

/// Engine options are read from the environment on first use, so the profile is applied
/// before any search or worker thread starts. Variables that are already set win, which
/// keeps single settings open to experiments.
fn use_endgame_profile(late_nn: &str) {
    std::env::set_var("LATE_NN", late_nn);
    for (key, value) in ENDGAME_PROFILE {
        if std::env::var_os(key).is_none() {
            std::env::set_var(key, value);
        }
    }
}

fn parse_weights(base: Weights, s: &str) -> Weights {
    let mut w = base;
    for pair in s.split(',') {
        let pair = pair.trim();
        if pair.is_empty() {
            continue;
        }
        let mut kv = pair.splitn(2, '=');
        let k = kv.next().unwrap().trim();
        let v: f64 = kv
            .next()
            .expect("missing =value")
            .trim()
            .parse()
            .expect("bad number");
        match k {
            "lost_penalty" => w.lost_penalty = v,
            "mono_power" => w.mono_power = v,
            "mono_weight" => w.mono_weight = v,
            "sum_power" => w.sum_power = v,
            "sum_weight" => w.sum_weight = v,
            "merges_weight" => w.merges_weight = v,
            "empty_weight" => w.empty_weight = v,
            "content_weight" => w.content_weight = v,
            "penalty_2048" => w.penalty_2048 = v,
            "adj_max_weight" => w.adj_max_weight = v,
            "hoard_exp" => w.hoard_exp = v as u8,
            "corner_bonus" => w.corner_bonus = v,
            "edge_bonus" => w.edge_bonus = v,
            "sep_bonus" => w.sep_bonus = v,
            "lane_bonus" => w.lane_bonus = v,
            "high_pair_penalty" => w.high_pair_penalty = v,
            other => eprintln!("warning: unknown weight '{other}', ignoring"),
        }
    }
    w
}

fn main() {
    let cli = Cli::parse();

    match cli.command {
        Commands::Selfplay {
            games,
            seed,
            weights,
            threads,
            nn,
            depth,
            late_nn,
        } => {
            if let Some(path) = late_nn.as_deref() {
                use_endgame_profile(path);
            }
            let w = if let Some(ref s) = weights {
                parse_weights(Weights::default(), s)
            } else {
                Weights::default()
            };
            let t = if threads == 0 { num_cpus() } else { threads };
            game::run_selfplay(games, seed, &w, t, nn, depth);
        }
        Commands::Train {
            moves,
            alpha,
            out,
            resume,
            eval_every,
        } => {
            train::train(moves, alpha, &out, resume, eval_every);
        }
        Commands::Tune {
            games_per_eval,
            seed,
            method,
            iters,
            threads,
        } => {
            let t = if threads == 0 { num_cpus() } else { threads };
            tune::run_tune(games_per_eval, seed, &method, iters, t);
        }
        Commands::Dump { board } => {
            let board_val =
                u64::from_str_radix(board.trim_start_matches("0x"), 16).expect("invalid hex board");
            let w = Weights::default();
            let tables = heuristic::Tables::new(&w);
            dump_board(board_val, &tables);
        }
        Commands::Bestmove { board, nn, depth } => {
            let board_val =
                u64::from_str_radix(board.trim_start_matches("0x"), 16).expect("invalid hex board");
            let w = Weights::default();
            let tables = heuristic::Tables::new(&w);
            let net = ntuple::NTupleNetwork::load(&nn).expect("Failed to load nn");

            let best = search::best_move(board_val, &tables, Some(&net), depth);
            if let Some(dir) = best {
                println!("{}", dir);
            } else {
                println!("-1");
            }
        }
        Commands::Serve { nn, depth } => {
            use std::io::{self, BufRead, Write};
            let tables = heuristic::Tables::new(&Weights::default());
            let net = ntuple::NTupleNetwork::load(&nn).expect("Failed to load nn");
            let stdin = io::stdin();
            let mut out = io::stdout();
            eprintln!("serve ready (nn={}, depth={:?})", nn, depth);
            for line in stdin.lock().lines() {
                let line = match line {
                    Ok(l) => l,
                    Err(_) => break,
                };
                let s = line.trim();
                if s.is_empty() {
                    continue;
                }
                if s == "quit" {
                    break;
                }
                let board_val = match u64::from_str_radix(s.trim_start_matches("0x"), 16) {
                    Ok(v) => v,
                    Err(_) => {
                        writeln!(out, "-1").ok();
                        out.flush().ok();
                        continue;
                    }
                };
                let ranked = search::ranked_moves(board_val, &tables, Some(&net), depth);
                if ranked.is_empty() {
                    writeln!(out, "-1").ok();
                } else {
                    let dirs: Vec<String> = ranked.iter().map(|m| m.0.to_string()).collect();
                    writeln!(out, "{}", dirs.join(" ")).ok();
                }
                out.flush().ok();
            }
        }
    }
}

fn num_cpus() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
}

fn dump_board(b: u64, tables: &heuristic::Tables) {
    println!("Board: 0x{:016x}", b);
    // Print the board
    for r in 0..4 {
        let row = (b >> (16 * r)) & 0xFFFF;
        for c in 0..4 {
            let exp = (row >> (4 * c)) & 0xF;
            let val = if exp == 0 { 0u32 } else { 1u32 << exp };
            print!("{:>6}", val);
        }
        println!();
    }
    let hval = board::board_heuristic(b, tables);
    println!("Heuristic value: {:.2}", hval);

    // Ranked moves
    let moves = search::ranked_moves(b, tables, None, None);
    println!("Ranked moves:");
    let dir_names = ["UP", "DOWN", "LEFT", "RIGHT"];
    for (dir, val, creates_2048) in &moves {
        let tag = if *creates_2048 {
            " [creates 2048!]"
        } else {
            ""
        };
        println!("  {} : {:.2}{}", dir_names[*dir as usize], val, tag);
    }
}
