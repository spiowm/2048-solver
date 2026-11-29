use crate::heuristic::Tables;
use crate::{board, game};
use std::sync::OnceLock;

pub struct Options {
    pub depth: Option<u32>,
    pub lambda: Option<f64>,
    pub feed: f64,
    pub release_risk: Option<f64>,
    pub release_target: Option<f64>,
    pub deposit: bool,
}

pub fn options() -> &'static Options {
    static OPTIONS: OnceLock<Options> = OnceLock::new();
    OPTIONS.get_or_init(|| {
        let number = |name| {
            std::env::var(name)
                .ok()
                .and_then(|value| value.parse::<f64>().ok())
                .filter(|value| value.is_finite())
        };
        Options {
            depth: std::env::var("A4_DEPTH")
                .ok()
                .and_then(|value| value.parse().ok()),
            lambda: number("A4_LAMBDA"),
            feed: number("A4_FEED").unwrap_or(0.0),
            release_risk: number("A4_RELEASE_RISK").filter(|&risk| risk > 0.0 && risk <= 1.0),
            release_target: number("A4_RELEASE_TARGET").filter(|&target| target > 0.0),
            deposit: std::env::var("A4_DEPOSIT").is_ok_and(|value| value == "1"),
        }
    })
}

pub fn active(b: u64) -> bool {
    let opts = options();
    (opts.depth.is_some() || opts.lambda.is_some() || opts.feed != 0.0)
        && game::count_exp(b, 10) >= 4
}

const fn frames() -> [[usize; 16]; 8] {
    let mut maps = [[0; 16]; 8];
    let mut sym = 0;
    while sym < 8 {
        let mut p = 0;
        while p < 16 {
            let (r, c) = (p / 4, p % 4);
            let (r, c) = match sym % 4 {
                0 => (r, c),
                1 => (c, 3 - r),
                2 => (3 - r, 3 - c),
                _ => (3 - c, r),
            };
            maps[sym][p] = 4 * r + if sym >= 4 { 3 - c } else { c };
            p += 1;
        }
        sym += 1;
    }
    maps
}

const FRAMES: [[usize; 16]; 8] = frames();
const A: [usize; 4] = [9, 11, 12, 14];
const B: [usize; 4] = [8, 10, 13, 15];

fn exact_separators(b: u64) -> Option<u32> {
    FRAMES
        .iter()
        .filter_map(|frame| {
            let at = |p: usize| (b >> (4 * frame[p])) & 15;
            A.iter()
                .all(|&p| at(p) == 10)
                .then(|| B.iter().filter(|&&p| at(p) == 9).count() as u32)
        })
        .max()
}

/// Prefer a nonterminal swipe that fills another 512 slot within two swipes.
/// The second swipe may adapt to the actual spawn; every resulting board is verified.
pub fn deposit_move(b: u64, tables: &Tables, preferred: u8) -> Option<u8> {
    if !options().deposit {
        return None;
    }
    find_deposit(b, tables, preferred)
}

fn find_deposit(b: u64, tables: &Tables, preferred: u8) -> Option<u8> {
    if game::count_exp(b, 10) != 4 {
        return None;
    }
    let stock = game::count_exp(b, 8) + 2 * game::count_exp(b, 9);
    if stock < 6 {
        return None;
    }
    let placed = exact_separators(b)?;
    if !(2..=3).contains(&placed) || stock < 2 * (placed + 1) {
        return None;
    }
    let complete =
        |after| !board::contains_2048(after) && exact_separators(after).is_some_and(|n| n > placed);
    if complete(board::execute_move(b, preferred, tables)) {
        return Some(preferred);
    }
    if let Some(dir) = (0..4).find(|&dir| complete(board::execute_move(b, dir, tables))) {
        return Some(dir);
    }
    let mut best = None;
    let mut best_probability = 0.75;
    for dir in 0..4 {
        let after = board::execute_move(b, dir, tables);
        if after == b || board::contains_2048(after) {
            continue;
        }
        let can_finish = |child| {
            u8::from((0..4).any(|next| complete(board::execute_move(child, next, tables)))) as f64
        };
        let probability = expected_spawn(after, can_finish);
        if probability > best_probability
            || (probability == best_probability && (best.is_none() || dir == preferred))
        {
            best = Some(dir);
            best_probability = probability;
        }
    }
    best
}

fn mass(exp: u8) -> f64 {
    if exp == 0 {
        0.0
    } else {
        f64::from(1u16 << exp)
    }
}

/// Score the lip separators and the first feeder each column can use.
pub fn feed_value(b: u64) -> f64 {
    let cells: [u8; 16] = std::array::from_fn(|p| ((b >> (4 * p)) & 15) as u8);
    FRAMES.iter().fold(0.0f64, |best, frame| {
        let at = |p: usize| cells[frame[p]];
        if !A.iter().all(|&p| at(p) == 10) {
            return best;
        }
        let mut value = 0.0;
        for p in [8, 10] {
            let lip = at(p);
            if lip > 9 {
                continue;
            }
            let middle = at(p - 4);
            let feeder = if middle == 0 { at(p - 8) } else { middle };
            value += 2.0 * mass(lip);
            if feeder <= 9 && (lip == 0 || feeder == lip && lip < 9) {
                value += mass(feeder);
            }
        }
        best.max(value)
    })
}

fn expected_spawn(b: u64, value: impl Fn(u64) -> f64) -> f64 {
    let empty = board::count_empty(b);
    if empty == 0 {
        return value(b);
    }
    let mut total = 0.0;
    for p in (0..64).step_by(4) {
        if b >> p & 15 == 0 {
            total += 0.9 * value(b | (1 << p)) + 0.1 * value(b | (2 << p));
        }
    }
    total / f64::from(empty)
}

/// Probability that the next spawn leaves no legal swipe at all.
pub fn jam_risk(b: u64, tables: &Tables) -> f64 {
    if board::count_empty(b) > 1 {
        return 0.0;
    }
    expected_spawn(b, |player| {
        u8::from((0..4).all(|dir| board::execute_move(player, dir, tables) == player)) as f64
    })
}

/// Estimate the current game score from the board when the caller has no score.
/// A spawn contributes 2.2 mass on average and one in ten spawns costs 4 points.
pub fn estimated_score(b: u64) -> f64 {
    let mut mass = 0u32;
    let mut score = 0u32;
    for shift in (0..64).step_by(4) {
        let exponent = ((b >> shift) & 15) as u32;
        if exponent > 0 {
            let tile = 1u32 << exponent;
            mass += tile;
            score += (exponent - 1) * tile;
        }
    }
    f64::from(score) - f64::from(mass) * (4.0 / 22.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::heuristic::Weights;

    #[test]
    fn feed_checks_the_first_tile_above_the_lip() {
        let tables = Tables::new(&Weights::default());
        let open = 0x9a9a_a1a8_0028_0000;
        let blocked = 0x9a9a_a1a8_0002_0008;
        assert_eq!(feed_value(open) - feed_value(blocked), 256.0);
        assert_eq!(find_deposit(open, &tables, 2), Some(1));
    }

    #[test]
    fn deposit_can_realign_a_feeder_before_the_spawn() {
        let tables = Tables::new(&Weights::default());
        let feeder_to_the_right = 0x9a9a_a1a8_0000_0080;
        let feeder_screened_by_small_tile = 0x9a9a_a1a8_0000_0801;
        assert_eq!(find_deposit(feeder_to_the_right, &tables, 1), Some(2));
        assert_eq!(
            find_deposit(feeder_screened_by_small_tile, &tables, 1),
            None
        );
    }
}
