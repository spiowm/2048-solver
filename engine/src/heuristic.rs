/// Heuristic weights and precomputed tables.
///
/// Mirror of solver.py's _row_heuristic + table building.
use crate::board;

/// All tuneable weights for the heuristic.
#[derive(Debug, Clone)]
pub struct Weights {
    pub lost_penalty: f64,
    pub mono_power: f64,
    pub mono_weight: f64,
    pub sum_power: f64,
    pub sum_weight: f64,
    pub merges_weight: f64,
    pub empty_weight: f64,
    pub content_weight: f64,
    pub penalty_2048: f64,
    pub adj_max_weight: f64,
    pub hoard_exp: u8,
    // Extended heuristic features (beyond baseline)
    pub corner_bonus: f64,      // bonus for hoard_exp tiles in corners
    pub edge_bonus: f64,        // bonus for hoard_exp tiles on edges (non-corner)
    pub sep_bonus: f64,         // bonus for hoard_exp tiles being separated (non-adjacent)
    pub lane_bonus: f64,        // bonus for low-tile "build lane" (cells < hoard_exp)
    pub high_pair_penalty: f64, // penalty for pairs of tiles with exp >= 9 adjacent
}

impl Default for Weights {
    fn default() -> Self {
        Self {
            lost_penalty: 200000.0,
            mono_power: 4.0,
            mono_weight: 47.0,
            sum_power: 3.5,
            sum_weight: 11.0,
            merges_weight: 650.0,
            empty_weight: 2000.0,
            content_weight: 4.0,
            penalty_2048: 4_000_000.0,
            adj_max_weight: 60000.0,
            hoard_exp: 10,
            // extended features disabled by default
            corner_bonus: 100000.0,
            edge_bonus: -50000.0,
            sep_bonus: 0.0,
            lane_bonus: 0.0,
            high_pair_penalty: 100000.0,
        }
    }
}

impl Weights {
    /// Format weights as a key=value string for reproducibility.
    pub fn to_string_compact(&self) -> String {
        format!(
            "lost_penalty={},mono_power={},mono_weight={},sum_power={},sum_weight={},\
             merges_weight={},empty_weight={},content_weight={},penalty_2048={},\
             adj_max_weight={},hoard_exp={},corner_bonus={},edge_bonus={},\
             sep_bonus={},lane_bonus={},high_pair_penalty={}",
            self.lost_penalty,
            self.mono_power,
            self.mono_weight,
            self.sum_power,
            self.sum_weight,
            self.merges_weight,
            self.empty_weight,
            self.content_weight,
            self.penalty_2048,
            self.adj_max_weight,
            self.hoard_exp,
            self.corner_bonus,
            self.edge_bonus,
            self.sep_bonus,
            self.lane_bonus,
            self.high_pair_penalty,
        )
    }

    /// Get a weight by name (for tuning).
    pub fn get(&self, name: &str) -> f64 {
        match name {
            "lost_penalty" => self.lost_penalty,
            "mono_power" => self.mono_power,
            "mono_weight" => self.mono_weight,
            "sum_power" => self.sum_power,
            "sum_weight" => self.sum_weight,
            "merges_weight" => self.merges_weight,
            "empty_weight" => self.empty_weight,
            "content_weight" => self.content_weight,
            "penalty_2048" => self.penalty_2048,
            "adj_max_weight" => self.adj_max_weight,
            "hoard_exp" => self.hoard_exp as f64,
            "corner_bonus" => self.corner_bonus,
            "edge_bonus" => self.edge_bonus,
            "sep_bonus" => self.sep_bonus,
            "lane_bonus" => self.lane_bonus,
            "high_pair_penalty" => self.high_pair_penalty,
            _ => 0.0,
        }
    }

    /// Set a weight by name (for tuning).
    pub fn set(&mut self, name: &str, v: f64) {
        match name {
            "lost_penalty" => self.lost_penalty = v,
            "mono_power" => self.mono_power = v,
            "mono_weight" => self.mono_weight = v,
            "sum_power" => self.sum_power = v,
            "sum_weight" => self.sum_weight = v,
            "merges_weight" => self.merges_weight = v,
            "empty_weight" => self.empty_weight = v,
            "content_weight" => self.content_weight = v,
            "penalty_2048" => self.penalty_2048 = v,
            "adj_max_weight" => self.adj_max_weight = v,
            "hoard_exp" => self.hoard_exp = v as u8,
            "corner_bonus" => self.corner_bonus = v,
            "edge_bonus" => self.edge_bonus = v,
            "sep_bonus" => self.sep_bonus = v,
            "lane_bonus" => self.lane_bonus = v,
            "high_pair_penalty" => self.high_pair_penalty = v,
            _ => {}
        }
    }
}

/// Precomputed tables for fast board operations.
pub struct Tables {
    pub row_left: Box<[u16; 65536]>,
    pub row_right: Box<[u16; 65536]>,
    pub score_left: Box<[u32; 65536]>,
    pub score_right: Box<[u32; 65536]>,
    pub heur: Box<[f64; 65536]>,
}

impl Tables {
    pub fn new(w: &Weights) -> Self {
        let mut row_left = vec![0u16; 65536].into_boxed_slice();
        let mut row_right = vec![0u16; 65536].into_boxed_slice();
        let mut score_left = vec![0u32; 65536].into_boxed_slice();
        let mut score_right = vec![0u32; 65536].into_boxed_slice();
        let mut heur = vec![0.0f64; 65536].into_boxed_slice();

        for row in 0..=65535u16 {
            let (left, gained) = board::merge_left(row);
            row_left[row as usize] = left;
            score_left[row as usize] = gained;

            let rev = board::reverse_row(row);
            let (rev_left, rgained) = board::merge_left(rev);
            row_right[row as usize] = board::reverse_row(rev_left);
            score_right[row as usize] = rgained;

            heur[row as usize] = row_heuristic(row, w);
        }

        // Safety: we've filled exactly 65536 entries
        Tables {
            row_left: unsafe { Box::from_raw(Box::into_raw(row_left) as *mut [u16; 65536]) },
            row_right: unsafe { Box::from_raw(Box::into_raw(row_right) as *mut [u16; 65536]) },
            score_left: unsafe { Box::from_raw(Box::into_raw(score_left) as *mut [u32; 65536]) },
            score_right: unsafe { Box::from_raw(Box::into_raw(score_right) as *mut [u32; 65536]) },
            heur: unsafe { Box::from_raw(Box::into_raw(heur) as *mut [f64; 65536]) },
        }
    }
}

/// Compute the heuristic for a single row (mirror of solver.py _row_heuristic).
fn row_heuristic(row: u16, w: &Weights) -> f64 {
    let c0 = (row & 0xF) as f64;
    let c1 = ((row >> 4) & 0xF) as f64;
    let c2 = ((row >> 8) & 0xF) as f64;
    let c3 = ((row >> 12) & 0xF) as f64;
    let line = [c0, c1, c2, c3];
    let line_u8 = [c0 as u8, c1 as u8, c2 as u8, c3 as u8];

    // empty count
    let empty = line.iter().filter(|&&c| c == 0.0).count() as f64;

    // tile_sum: sum of c^sum_power for non-zero
    let tile_sum: f64 = line
        .iter()
        .filter(|&&c| c != 0.0)
        .map(|&c| c.powf(w.sum_power))
        .sum();

    // merges: run-length of adjacent equal non-zero tiles (mirrors solver.py)
    let merges = {
        let mut m = 0.0f64;
        let mut prev = 0.0f64;
        let mut counter = 0.0f64;
        for &c in &line {
            if c != 0.0 {
                if prev == c {
                    counter += 1.0;
                } else if counter > 0.0 {
                    m += 1.0 + counter;
                    counter = 0.0;
                }
                prev = c;
            }
        }
        if counter > 0.0 {
            m += 1.0 + counter;
        }
        m
    };

    // monotonicity: penalty for the worse direction
    let mut mono_left = 0.0f64;
    let mut mono_right = 0.0f64;
    for i in 0..3 {
        let a = line[i];
        let b = line[i + 1];
        if a > b {
            mono_left += a.powf(w.mono_power) - b.powf(w.mono_power);
        } else {
            mono_right += b.powf(w.mono_power) - a.powf(w.mono_power);
        }
    }
    let mono = mono_left.min(mono_right);

    // banked score content
    let content: f64 = line_u8
        .iter()
        .filter(|&&c| (2..board::DEATH_EXP).contains(&c))
        .map(|&c| ((c as f64) - 1.0) * ((1u64 << c) as f64))
        .sum();

    // death penalty: any tile >= 11
    let death = line_u8.iter().filter(|&&c| c >= board::DEATH_EXP).count() as f64;

    // adjacent hoard tiles penalty
    let adj_max = (0..3)
        .filter(|&i| line_u8[i] == w.hoard_exp && line_u8[i + 1] == w.hoard_exp)
        .count() as f64;

    // --- Extended features ---
    // Corner bonus: hoard_exp in position 0 or 3
    let corner = if w.corner_bonus != 0.0 {
        let mut cb = 0.0;
        if line_u8[0] == w.hoard_exp {
            cb += 1.0;
        }
        if line_u8[3] == w.hoard_exp {
            cb += 1.0;
        }
        cb
    } else {
        0.0
    };

    // Edge bonus: hoard_exp in position 1 or 2 (non-corner edge cells in a row)
    let edge = if w.edge_bonus != 0.0 {
        let mut eb = 0.0;
        if line_u8[1] == w.hoard_exp {
            eb += 1.0;
        }
        if line_u8[2] == w.hoard_exp {
            eb += 1.0;
        }
        eb
    } else {
        0.0
    };

    // Separation bonus: count of hoard_exp tiles that are NOT adjacent to another hoard_exp
    let sep = if w.sep_bonus != 0.0 {
        let mut s = 0.0;
        for i in 0..4 {
            if line_u8[i] == w.hoard_exp {
                let adj_left = i > 0 && line_u8[i - 1] == w.hoard_exp;
                let adj_right = i < 3 && line_u8[i + 1] == w.hoard_exp;
                if !adj_left && !adj_right {
                    s += 1.0;
                }
            }
        }
        s
    } else {
        0.0
    };

    // Lane bonus: count of cells with 0 < exp < hoard_exp (building material)
    let lane = if w.lane_bonus != 0.0 {
        line_u8
            .iter()
            .filter(|&&c| c > 0 && c < w.hoard_exp)
            .count() as f64
    } else {
        0.0
    };

    // High pair penalty: adjacent 1024s
    let high_pair = if w.high_pair_penalty != 0.0 {
        let mut hp = 0.0;
        for i in 0..3 {
            let v1 = line_u8[i];
            let v2 = line_u8[i + 1];
            if v1 >= 10 && v2 >= 10 {
                hp += 1.0;
            }
        }
        hp
    } else {
        0.0
    };

    w.lost_penalty + w.empty_weight * empty + w.merges_weight * merges + w.content_weight * content
        - w.mono_weight * mono
        - w.sum_weight * tile_sum
        - w.adj_max_weight * adj_max
        - w.penalty_2048 * death
        + w.corner_bonus * corner
        + w.edge_bonus * edge
        + w.sep_bonus * sep
        + w.lane_bonus * lane
        - w.high_pair_penalty * high_pair
}
