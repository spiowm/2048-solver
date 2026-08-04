use crate::board;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::sync::atomic::{AtomicU32, Ordering};

const ALPHABET_SIZE: usize = 12; // 0..=11 (11 is 2048)
const TUPLE_SIZE: usize = 6;
const NUM_TUPLES: usize = 12;
const NUM_STAGES: usize = 1;
const LUT_SIZE: usize = 2_985_984; // 12^6
const GLOBAL_BASE: usize = 17; // exact counts 0..16
const GLOBAL_LUT_SIZE: usize = 83_521; // 17^4: counts of 128/256/512/1024

// 12 base 6-tuple shapes (indices 0..15, row-major), each sampled over all 8
// board symmetries. More/diverse patterns = more capacity to represent the
// hoarding structure (5 spread 1024s + build lane) than 8 tuples.
const SHAPES: [[usize; TUPLE_SIZE]; NUM_TUPLES] = [
    [0, 1, 2, 3, 4, 5],     // 2x3 top rows partial
    [0, 1, 2, 4, 5, 6],     // 2x3 block TL
    [0, 1, 2, 3, 4, 8],     // L-shape
    [0, 1, 2, 3, 5, 6],     // T-like shape
    [4, 5, 6, 7, 8, 9],     // 2x3 middle band
    [1, 2, 5, 6, 9, 10],    // central column block
    [0, 1, 4, 5, 8, 9],     // 3x2 left block
    [0, 4, 5, 8, 9, 12],    // left staircase
    [5, 6, 9, 10, 13, 14],  // central-lower block
    [2, 3, 6, 7, 10, 11],   // right 2x3 block
    [8, 9, 10, 12, 13, 14], // bottom band
    [0, 1, 2, 6, 10, 14],   // top row + right column L
];

/// LUTs are AtomicU32 holding f32 bits so many threads can do lock-free
/// (Hogwild) TD updates: `update` takes &self and races are tolerated.
pub struct NTupleNetwork {
    luts: Vec<Vec<AtomicU32>>,
    // Temporal-Coherence state (training only; not saved): per-weight accumulated
    // signed change E and absolute change A. Effective step = |E|/A (auto-anneals:
    // consistently-moving weights keep learning, oscillating ones are damped).
    e_luts: Vec<Vec<AtomicU32>>,
    a_luts: Vec<Vec<AtomicU32>>,
    global_luts: Vec<Vec<AtomicU32>>,
    global_e_luts: Vec<Vec<AtomicU32>>,
    global_a_luts: Vec<Vec<AtomicU32>>,
    tuple_indices: [[[usize; TUPLE_SIZE]; 8]; NUM_TUPLES],
}

#[inline]
fn new_lut(init: f32) -> Vec<AtomicU32> {
    let bits = init.to_bits();
    (0..LUT_SIZE).map(|_| AtomicU32::new(bits)).collect()
}

#[inline]
fn new_global_lut(init: f32) -> Vec<AtomicU32> {
    let bits = init.to_bits();
    (0..GLOBAL_LUT_SIZE).map(|_| AtomicU32::new(bits)).collect()
}

impl NTupleNetwork {
    /// Rescale an existing value function while preserving its learned board
    /// geometry.  Used when converting score-to-go weights into moves-to-go
    /// initialization for survival training.
    pub fn scale(&self, factor: f32) {
        for lut in &self.luts {
            for cell in lut {
                let old = f32::from_bits(cell.load(Ordering::Relaxed));
                cell.store((old * factor).to_bits(), Ordering::Relaxed);
            }
        }
        for lut in &self.global_luts {
            for cell in lut {
                let old = f32::from_bits(cell.load(Ordering::Relaxed));
                cell.store((old * factor).to_bits(), Ordering::Relaxed);
            }
        }
    }

    pub fn new() -> Self {
        let n = NUM_STAGES * NUM_TUPLES;
        // Optimistic initialization encourages trajectories into rare unseen
        // late-game geometries instead of prematurely converging to the common
        // four-1024 terminal strategy.
        let optimistic = 200_000.0 / (NUM_TUPLES as f32 * 8.0);
        let luts = (0..n).map(|_| new_lut(optimistic)).collect();
        let e_luts = (0..n).map(|_| new_lut(0.0)).collect();
        let a_luts = (0..n).map(|_| new_lut(0.0)).collect();
        let global_luts = (0..NUM_STAGES).map(|_| new_global_lut(0.0)).collect();
        let global_e_luts = (0..NUM_STAGES).map(|_| new_global_lut(0.0)).collect();
        let global_a_luts = (0..NUM_STAGES).map(|_| new_global_lut(0.0)).collect();
        let mut tuple_indices = [[[0; TUPLE_SIZE]; 8]; NUM_TUPLES];
        for (i, shape) in SHAPES.iter().enumerate() {
            for (sym, indices) in tuple_indices[i].iter_mut().enumerate() {
                *indices = Self::apply_symmetry(shape, sym);
            }
        }
        Self {
            luts,
            e_luts,
            a_luts,
            global_luts,
            global_e_luts,
            global_a_luts,
            tuple_indices,
        }
    }

    pub fn load(path: &str) -> std::io::Result<Self> {
        let net = Self::new();
        let f = File::open(path)?;
        let len = f.metadata()?.len() as usize;
        let single_stage_bytes = NUM_TUPLES * LUT_SIZE * 4;
        let multi_stage_bytes = NUM_STAGES * single_stage_bytes;
        let global_bytes = NUM_STAGES * GLOBAL_LUT_SIZE * 4;
        if len != single_stage_bytes
            && len != multi_stage_bytes
            && len != multi_stage_bytes + global_bytes
        {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("unexpected weights size {len}"),
            ));
        }
        let mut reader = BufReader::new(f);
        let luts_to_read = if len == single_stage_bytes {
            NUM_TUPLES
        } else {
            NUM_STAGES * NUM_TUPLES
        };
        for lut in net.luts.iter().take(luts_to_read) {
            let mut bytes = vec![0u8; LUT_SIZE * 4];
            reader.read_exact(&mut bytes)?;
            for (i, chunk) in bytes.chunks_exact(4).enumerate() {
                let bits = u32::from_le_bytes(chunk.try_into().unwrap());
                lut[i].store(bits, Ordering::Relaxed);
            }
        }
        if len == multi_stage_bytes + global_bytes {
            for lut in &net.global_luts {
                let mut bytes = vec![0u8; GLOBAL_LUT_SIZE * 4];
                reader.read_exact(&mut bytes)?;
                for (i, chunk) in bytes.chunks_exact(4).enumerate() {
                    lut[i].store(
                        u32::from_le_bytes(chunk.try_into().unwrap()),
                        Ordering::Relaxed,
                    );
                }
            }
        }
        Ok(net)
    }

    pub fn save(&self, path: &str) -> std::io::Result<()> {
        let f = File::create(path)?;
        let mut writer = BufWriter::new(f);
        for lut in &self.luts {
            for cell in lut {
                writer.write_all(&cell.load(Ordering::Relaxed).to_le_bytes())?;
            }
        }
        for lut in &self.global_luts {
            for cell in lut {
                writer.write_all(&cell.load(Ordering::Relaxed).to_le_bytes())?;
            }
        }
        writer.flush()?;
        Ok(())
    }

    /// Evaluate an afterstate board. Terminal (has 2048) => V = 0.
    #[inline]
    pub fn evaluate(&self, b: u64) -> f32 {
        if board::contains_2048(b) {
            return 0.0;
        }
        let mut cells = [0usize; 16];
        let mut tmp = b;
        for cell in &mut cells {
            *cell = ((tmp & 0xF) as usize).min(11);
            tmp >>= 4;
        }
        let stage = Self::stage(b);
        let offset = stage * NUM_TUPLES;
        let mut v = 0.0f32;
        for i in 0..NUM_TUPLES {
            for sym in 0..8 {
                let idx = self.index(&cells, &self.tuple_indices[i][sym]);
                v += f32::from_bits(self.luts[offset + i][idx].load(Ordering::Relaxed));
            }
        }
        let global_idx = Self::global_index(b);
        v += f32::from_bits(self.global_luts[stage][global_idx].load(Ordering::Relaxed));
        v
    }

    /// Lock-free (Hogwild) TD update toward `target`. Takes &self so many
    /// threads can update the shared table concurrently; lost updates are fine.
    #[inline]
    pub fn update(&self, b: u64, target: f32, alpha: f32) {
        if board::contains_2048(b) {
            return;
        }
        let current_v = self.evaluate(b);
        // normalized per-weight signed update (V = sum of active weights)
        let base = (target - current_v) / (NUM_TUPLES as f32 * 8.0 + 1.0);

        let mut cells = [0usize; 16];
        let mut tmp = b;
        for cell in &mut cells {
            *cell = ((tmp & 0xF) as usize).min(11);
            tmp >>= 4;
        }
        let offset = Self::stage(b) * NUM_TUPLES;
        for i in 0..NUM_TUPLES {
            for sym in 0..8 {
                let idx = self.index(&cells, &self.tuple_indices[i][sym]);
                let lut = offset + i;
                let e = f32::from_bits(self.e_luts[lut][idx].load(Ordering::Relaxed));
                let a = f32::from_bits(self.a_luts[lut][idx].load(Ordering::Relaxed));
                let beta = if a > 0.0 { (e.abs() / a).min(1.0) } else { 1.0 };
                let w = &self.luts[lut][idx];
                let old = f32::from_bits(w.load(Ordering::Relaxed));
                w.store((old + alpha * beta * base).to_bits(), Ordering::Relaxed);
                self.e_luts[lut][idx].store((e + base).to_bits(), Ordering::Relaxed);
                self.a_luts[lut][idx].store((a + base.abs()).to_bits(), Ordering::Relaxed);
            }
        }
        let stage = Self::stage(b);
        let idx = Self::global_index(b);
        let e = f32::from_bits(self.global_e_luts[stage][idx].load(Ordering::Relaxed));
        let a = f32::from_bits(self.global_a_luts[stage][idx].load(Ordering::Relaxed));
        let beta = if a > 0.0 { (e.abs() / a).min(1.0) } else { 1.0 };
        let w = &self.global_luts[stage][idx];
        let old = f32::from_bits(w.load(Ordering::Relaxed));
        w.store((old + alpha * beta * base).to_bits(), Ordering::Relaxed);
        self.global_e_luts[stage][idx].store((e + base).to_bits(), Ordering::Relaxed);
        self.global_a_luts[stage][idx].store((a + base.abs()).to_bits(), Ordering::Relaxed);
    }

    #[inline]
    fn global_index(mut b: u64) -> usize {
        let mut counts = [0usize; 4];
        for _ in 0..16 {
            let exp = (b & 0xF) as usize;
            if (7..=10).contains(&exp) {
                counts[exp - 7] += 1;
            }
            b >>= 4;
        }
        counts[0] + GLOBAL_BASE * (counts[1] + GLOBAL_BASE * (counts[2] + GLOBAL_BASE * counts[3]))
    }

    #[inline]
    fn stage(b: u64) -> usize {
        let _ = b;
        0
    }

    #[inline]
    fn index(&self, cells: &[usize; 16], indices: &[usize; TUPLE_SIZE]) -> usize {
        let mut idx = 0;
        let mut mult = 1;
        for &pos in indices {
            idx += cells[pos] * mult;
            mult *= ALPHABET_SIZE;
        }
        idx
    }

    fn apply_symmetry(shape: &[usize; TUPLE_SIZE], sym: usize) -> [usize; TUPLE_SIZE] {
        let mut res = [0; TUPLE_SIZE];
        for (i, &pos) in shape.iter().enumerate() {
            let r = pos / 4;
            let c = pos % 4;
            let rot = sym % 4;
            let (r2, mut c2) = match rot {
                0 => (r, c),
                1 => (c, 3 - r),
                2 => (3 - r, 3 - c),
                3 => (3 - c, r),
                _ => unreachable!(),
            };
            if sym >= 4 {
                c2 = 3 - c2;
            }
            res[i] = r2 * 4 + c2;
        }
        res
    }
}
