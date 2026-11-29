//! Afterstate n-tuple value network for the monobank 2048 variant.
//!
//! Generalized layout (format "NT2"): any set of 6-cell shapes evaluated over the
//! 8 board symmetries, optional stages keyed by the number of 1024 tiles, a
//! global LUT over exact counts of 128/256/512/1024, and optional global layout
//! LUTs over the 16-bit position masks of 1024 tiles and of tiles >= 512.
//! The headerless v1 file (12 fixed shapes, one stage, counts LUT) still loads.
use crate::board;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::sync::atomic::{AtomicU32, Ordering};

const ALPHABET: usize = 12; // exponents 0..=11 (11 = 2048, terminal)
const TUPLE: usize = 6;
const LUT_SIZE: usize = 2_985_984; // 12^6
const COUNT_BASE: usize = 17;
const COUNT_LUT: usize = 83_521; // 17^4
const MASK_LUT: usize = 65_536;
const MAGIC: &[u8; 4] = b"NT2\x01";

/// v1 shapes (row-major cell indices). Several are symmetric duplicates.
pub const V1_SHAPES: [[usize; TUPLE]; 12] = [
    [0, 1, 2, 3, 4, 5],
    [0, 1, 2, 4, 5, 6],
    [0, 1, 2, 3, 4, 8],
    [0, 1, 2, 3, 5, 6],
    [4, 5, 6, 7, 8, 9],
    [1, 2, 5, 6, 9, 10],
    [0, 1, 4, 5, 8, 9],
    [0, 4, 5, 8, 9, 12],
    [5, 6, 9, 10, 13, 14],
    [2, 3, 6, 7, 10, 11],
    [8, 9, 10, 12, 13, 14],
    [0, 1, 2, 6, 10, 14],
];

#[derive(Clone, Debug)]
pub struct NetConfig {
    pub shapes: Vec<[usize; TUPLE]>,
    pub stages: usize,
    pub masks: bool,
}

impl NetConfig {
    pub fn v1() -> Self {
        NetConfig {
            shapes: V1_SHAPES.to_vec(),
            stages: 1,
            masks: false,
        }
    }
    #[cfg(test)]
    /// Unique v1 shapes (duplicates under the 8 symmetries removed).
    pub fn dedup(stages: usize, masks: bool) -> Self {
        NetConfig {
            shapes: unique_shapes(&V1_SHAPES),
            stages,
            masks,
        }
    }
    fn tables_per_stage(&self) -> usize {
        self.shapes.len() + 1 + if self.masks { 2 } else { 0 }
    }
}

struct Table {
    w: Vec<AtomicU32>,
}

impl Table {
    fn new(size: usize, init: f32) -> Self {
        let bits = init.to_bits();
        Table {
            w: (0..size).map(|_| AtomicU32::new(bits)).collect(),
        }
    }
    #[inline]
    fn get(&self, i: usize) -> f32 {
        f32::from_bits(unsafe { self.w.get_unchecked(i) }.load(Ordering::Relaxed))
    }
}

pub struct NTupleNetwork {
    pub cfg: NetConfig,
    tables: Vec<Table>,
    tuple_idx: Vec<[[usize; TUPLE]; 8]>,
    sym_cells: [[usize; 16]; 8],
}

fn sym_cell(pos: usize, sym: usize) -> usize {
    let (r, c) = (pos / 4, pos % 4);
    let (r2, mut c2) = match sym % 4 {
        0 => (r, c),
        1 => (c, 3 - r),
        2 => (3 - r, 3 - c),
        _ => (3 - c, r),
    };
    if sym >= 4 {
        c2 = 3 - c2;
    }
    r2 * 4 + c2
}

fn apply_sym(shape: &[usize; TUPLE], sym: usize) -> [usize; TUPLE] {
    let mut out = [0; TUPLE];
    for (i, &p) in shape.iter().enumerate() {
        out[i] = sym_cell(p, sym);
    }
    out
}

#[cfg(test)]
fn sorted(s: &[usize; TUPLE]) -> [usize; TUPLE] {
    let mut x = *s;
    x.sort_unstable();
    x
}

/// Find (sym, perm) with shape_j[m] = sym(shape_i[perm[m]]), if shape_j is a
/// symmetric image of shape_i.
#[cfg(test)]
fn equivalence(si: &[usize; TUPLE], sj: &[usize; TUPLE]) -> Option<(usize, [usize; TUPLE])> {
    for sym in 0..8 {
        let img = apply_sym(si, sym);
        if sorted(&img) == sorted(sj) {
            let mut perm = [0; TUPLE];
            for m in 0..TUPLE {
                perm[m] = img.iter().position(|&x| x == sj[m]).unwrap();
            }
            return Some((sym, perm));
        }
    }
    None
}

#[cfg(test)]
fn unique_shapes(shapes: &[[usize; TUPLE]]) -> Vec<[usize; TUPLE]> {
    let mut out: Vec<[usize; TUPLE]> = Vec::new();
    for s in shapes {
        if !out.iter().any(|u| equivalence(u, s).is_some()) {
            out.push(*s);
        }
    }
    out
}

impl NTupleNetwork {
    pub fn with_config(cfg: NetConfig, opt_init_total: f32) -> Self {
        let n_active = (cfg.shapes.len() * 8) as f32;
        let tuple_init = opt_init_total / n_active.max(1.0);
        let mut tables = Vec::new();
        for _ in 0..cfg.stages {
            for _ in 0..cfg.shapes.len() {
                tables.push(Table::new(LUT_SIZE, tuple_init));
            }
            tables.push(Table::new(COUNT_LUT, 0.0));
            if cfg.masks {
                tables.push(Table::new(MASK_LUT, 0.0));
                tables.push(Table::new(MASK_LUT, 0.0));
            }
        }
        let tuple_idx = cfg
            .shapes
            .iter()
            .map(|s| {
                let mut t = [[0; TUPLE]; 8];
                for (sym, slot) in t.iter_mut().enumerate() {
                    *slot = apply_sym(s, sym);
                }
                t
            })
            .collect();
        let mut sym_cells = [[0usize; 16]; 8];
        for (sym, row) in sym_cells.iter_mut().enumerate() {
            for (p, v) in row.iter_mut().enumerate() {
                *v = sym_cell(p, sym);
            }
        }
        NTupleNetwork {
            cfg,
            tables,
            tuple_idx,
            sym_cells,
        }
    }

    /// v1-compatible fresh network (12 shapes, optimistic 200k).
    pub fn new() -> Self {
        Self::with_config(NetConfig::v1(), 200_000.0)
    }

    pub fn scale(&self, factor: f32) {
        for t in &self.tables {
            for cell in &t.w {
                let old = f32::from_bits(cell.load(Ordering::Relaxed));
                cell.store((old * factor).to_bits(), Ordering::Relaxed);
            }
        }
    }

    pub fn load(path: &str) -> std::io::Result<Self> {
        let mut f = BufReader::new(File::open(path)?);
        let len = f.get_ref().metadata()?.len();
        let mut head = [0u8; 4];
        f.read_exact(&mut head)?;
        if &head == MAGIC {
            let mut u = [0u8; 4];
            f.read_exact(&mut u)?;
            let n = u32::from_le_bytes(u) as usize;
            let invalid = |message| std::io::Error::new(std::io::ErrorKind::InvalidData, message);
            if !(1..=V1_SHAPES.len()).contains(&n) {
                return Err(invalid("unsupported number of n-tuple shapes"));
            }
            let mut shapes = Vec::with_capacity(n);
            for _ in 0..n {
                let mut s = [0u8; TUPLE];
                f.read_exact(&mut s)?;
                if s.iter().any(|&position| position >= 16) {
                    return Err(invalid("n-tuple cell position is outside the board"));
                }
                let mut sh = [0usize; TUPLE];
                for k in 0..TUPLE {
                    sh[k] = s[k] as usize;
                }
                shapes.push(sh);
            }
            f.read_exact(&mut u)?;
            let stages = u32::from_le_bytes(u) as usize;
            f.read_exact(&mut u)?;
            let mask_flag = u32::from_le_bytes(u);
            if !(1..=16).contains(&stages) || mask_flag > 1 {
                return Err(invalid("invalid n-tuple stage layout"));
            }
            let masks = mask_flag == 1;
            let values = n * LUT_SIZE + COUNT_LUT + usize::from(masks) * 2 * MASK_LUT;
            let header_bytes = 16 + n * TUPLE;
            if len != header_bytes as u64 + (values as u64) * (stages as u64) * 4 {
                return Err(invalid("n-tuple checkpoint size does not match its header"));
            }
            let net = Self::with_config(
                NetConfig {
                    shapes,
                    stages,
                    masks,
                },
                0.0,
            );
            for t in &net.tables {
                read_table(&mut f, &t.w)?;
            }
            return Ok(net);
        }
        // v1 headerless: 12 tuple LUTs [+ counts LUT]
        let tuple_count = V1_SHAPES.len();
        let v1_tuples = (tuple_count * LUT_SIZE * 4) as u64;
        if len != v1_tuples && len != v1_tuples + (COUNT_LUT * 4) as u64 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("unexpected weights size {len}"),
            ));
        }
        drop(f);
        let mut f = BufReader::new(File::open(path)?);
        let net = Self::with_config(NetConfig::v1(), 0.0);
        for table in &net.tables[..tuple_count] {
            read_table(&mut f, &table.w)?;
        }
        if len > v1_tuples {
            read_table(&mut f, &net.tables[tuple_count].w)?;
        }
        Ok(net)
    }

    pub fn save(&self, path: &str) -> std::io::Result<()> {
        let tmp = format!("{path}.tmp");
        {
            let mut w = BufWriter::new(File::create(&tmp)?);
            w.write_all(MAGIC)?;
            w.write_all(&(self.cfg.shapes.len() as u32).to_le_bytes())?;
            for s in &self.cfg.shapes {
                let b: Vec<u8> = s.iter().map(|&x| x as u8).collect();
                w.write_all(&b)?;
            }
            w.write_all(&(self.cfg.stages as u32).to_le_bytes())?;
            w.write_all(&(self.cfg.masks as u32).to_le_bytes())?;
            for t in &self.tables {
                for c in &t.w {
                    w.write_all(&c.load(Ordering::Relaxed).to_le_bytes())?;
                }
            }
            w.flush()?;
        }
        std::fs::rename(tmp, path)
    }

    /// Active (table, index) features of an afterstate. Returns count.
    #[inline]
    fn features(&self, b: u64, out: &mut [(usize, usize); 128]) -> usize {
        let mut cells = [0usize; 16];
        let mut tmp = b;
        let mut m1024: u32 = 0;
        let mut m512: u32 = 0;
        let mut counts = [0usize; 4];
        for (p, cell) in cells.iter_mut().enumerate() {
            let e = ((tmp & 0xF) as usize).min(11);
            *cell = e;
            if (7..=10).contains(&e) {
                counts[e - 7] += 1;
            }
            if e == 10 {
                m1024 |= 1 << p;
            }
            if e >= 9 {
                m512 |= 1 << p;
            }
            tmp >>= 4;
        }
        let stage = if self.cfg.stages <= 1 {
            0
        } else {
            counts[3].saturating_sub(1).min(self.cfg.stages - 1)
        };
        let base = stage * self.cfg.tables_per_stage();
        let mut n = 0;
        for (i, syms) in self.tuple_idx.iter().enumerate() {
            for t in syms.iter() {
                let mut idx = 0;
                let mut mult = 1;
                for &p in t {
                    idx += cells[p] * mult;
                    mult *= ALPHABET;
                }
                out[n] = (base + i, idx);
                n += 1;
            }
        }
        let nt = self.cfg.shapes.len();
        out[n] = (
            base + nt,
            counts[0]
                + COUNT_BASE * (counts[1] + COUNT_BASE * (counts[2] + COUNT_BASE * counts[3])),
        );
        n += 1;
        if self.cfg.masks {
            for sc in &self.sym_cells {
                let mut a = 0usize;
                let mut c = 0usize;
                for (p, &dst) in sc.iter().enumerate() {
                    if m1024 >> p & 1 == 1 {
                        a |= 1 << dst;
                    }
                    if m512 >> p & 1 == 1 {
                        c |= 1 << dst;
                    }
                }
                out[n] = (base + nt + 1, a);
                out[n + 1] = (base + nt + 2, c);
                n += 2;
            }
        }
        n
    }

    /// Afterstate value. Terminal (contains 2048) => 0.
    /// Bit-identical to summing `self.features(b)` in exact order, with unrolled
    /// index arithmetic and x86_64 prefetching to overlap DRAM latency.
    #[inline]
    pub fn evaluate(&self, b: u64) -> f32 {
        if board::contains_2048(b) {
            return 0.0;
        }
        let nt = self.cfg.shapes.len();
        if nt > 16 {
            let mut f = [(0usize, 0usize); 128];
            let n = self.features(b, &mut f);
            let mut v = 0.0f32;
            for &(t, i) in &f[..n] {
                v += self.tables[t].get(i);
            }
            return v;
        }
        let mut cells = [0usize; 16];
        let mut tmp = b;
        let mut counts = [0usize; 4];
        let mut m1024: u32 = 0;
        let mut m512: u32 = 0;
        if self.cfg.masks {
            for (p, cell) in cells.iter_mut().enumerate() {
                let e = ((tmp & 0xF) as usize).min(ALPHABET - 1);
                *cell = e;
                if (7..=10).contains(&e) {
                    counts[e - 7] += 1;
                }
                if e == 10 {
                    m1024 |= 1 << p;
                }
                if e >= 9 {
                    m512 |= 1 << p;
                }
                tmp >>= 4;
            }
        } else {
            for cell in &mut cells {
                let e = ((tmp & 0xF) as usize).min(ALPHABET - 1);
                *cell = e;
                if (7..=10).contains(&e) {
                    counts[e - 7] += 1;
                }
                tmp >>= 4;
            }
        }
        let stage = if self.cfg.stages <= 1 {
            0
        } else {
            counts[3].saturating_sub(1).min(self.cfg.stages - 1)
        };
        let base = stage * self.cfg.tables_per_stage();

        // Precompute all tuple indices to allow DRAM prefetching across shapes.
        let mut idxs = [0usize; 128];
        let mut k = 0usize;
        for syms in &self.tuple_idx {
            for t in syms {
                idxs[k] = cells[t[0]]
                    + ALPHABET
                        * (cells[t[1]]
                            + ALPHABET
                                * (cells[t[2]]
                                    + ALPHABET
                                        * (cells[t[3]]
                                            + ALPHABET * (cells[t[4]] + ALPHABET * cells[t[5]]))));
                k += 1;
            }
        }
        let total = k;

        #[cfg(target_arch = "x86_64")]
        unsafe {
            use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
            let lead = 12usize.min(total);
            for j in 0..lead {
                let tab = self.tables.get_unchecked(base + (j >> 3));
                let ptr = tab.w.as_ptr().add(*idxs.get_unchecked(j)) as *const i8;
                _mm_prefetch(ptr, _MM_HINT_T0);
            }
        }

        let mut v = 0.0f32;
        for j in 0..total {
            #[cfg(target_arch = "x86_64")]
            if j + 12 < total {
                unsafe {
                    use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
                    let pj = j + 12;
                    let ptab = self.tables.get_unchecked(base + (pj >> 3));
                    let ptr = ptab.w.as_ptr().add(*idxs.get_unchecked(pj)) as *const i8;
                    _mm_prefetch(ptr, _MM_HINT_T0);
                }
            }
            let tab = unsafe { self.tables.get_unchecked(base + (j >> 3)) };
            v += tab.get(unsafe { *idxs.get_unchecked(j) });
        }

        let cidx = counts[0]
            + COUNT_BASE * (counts[1] + COUNT_BASE * (counts[2] + COUNT_BASE * counts[3]));
        v += self.tables[base + nt].get(cidx);

        if self.cfg.masks {
            let ta = &self.tables[base + nt + 1];
            let tc = &self.tables[base + nt + 2];
            for sc in &self.sym_cells {
                let mut a = 0usize;
                let mut c = 0usize;
                for (p, &dst) in sc.iter().enumerate() {
                    if m1024 >> p & 1 == 1 {
                        a |= 1 << dst;
                    }
                    if m512 >> p & 1 == 1 {
                        c |= 1 << dst;
                    }
                }
                v += ta.get(a);
                v += tc.get(c);
            }
        }
        v
    }

    /// Lock-free (Hogwild) TD update toward `target`.
    #[inline]
    pub fn update(&self, b: u64, target: f32, alpha: f32) {
        if board::contains_2048(b) {
            return;
        }
        let mut f = [(0usize, 0usize); 128];
        let n = self.features(b, &mut f);
        let mut v = 0.0f32;
        for &(t, i) in &f[..n] {
            v += self.tables[t].get(i);
        }
        let delta = alpha * ((target - v) / n as f32);
        for &(t, i) in &f[..n] {
            let tab = &self.tables[t];
            let old = tab.get(i);
            tab.w[i].store((old + delta).to_bits(), Ordering::Relaxed);
        }
    }
}

fn read_table<R: Read>(r: &mut R, w: &[AtomicU32]) -> std::io::Result<()> {
    let mut buf = vec![0u8; w.len() * 4];
    r.read_exact(&mut buf)?;
    for (i, ch) in buf.chunks_exact(4).enumerate() {
        w[i].store(
            u32::from_le_bytes(ch.try_into().unwrap()),
            Ordering::Relaxed,
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn v1_has_seven_unique_shapes() {
        assert_eq!(unique_shapes(&V1_SHAPES).len(), 7);
    }

    #[test]
    fn fast_evaluate_matches_features_bit_exact() {
        use rand::{Rng, SeedableRng};
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(42);
        for (stages, masks) in [(1, false), (4, true)] {
            let cfg = if masks {
                NetConfig::dedup(stages, true)
            } else {
                NetConfig::v1()
            };
            let net = NTupleNetwork::with_config(cfg, 0.0);
            // Populate random non-zero weights on visited entries.
            let mut boards = Vec::new();
            for _ in 0..256 {
                let mut b = 0u64;
                for p in 0..16 {
                    let e: u64 = if rng.gen::<f32>() < 0.25 {
                        0
                    } else {
                        rng.gen_range(1..=10)
                    };
                    b |= e << (4 * p);
                }
                boards.push(b);
                let mut f = [(0usize, 0usize); 128];
                let n = net.features(b, &mut f);
                for &(t, i) in &f[..n] {
                    let val: f32 = rng.gen_range(-500.0..500.0);
                    net.tables[t].w[i].store(val.to_bits(), Ordering::Relaxed);
                }
            }
            for &b in &boards {
                let mut f = [(0usize, 0usize); 128];
                let n = net.features(b, &mut f);
                let mut ref_v = 0.0f32;
                for &(t, i) in &f[..n] {
                    ref_v += net.tables[t].get(i);
                }
                assert_eq!(net.evaluate(b).to_bits(), ref_v.to_bits());
            }
        }
    }
}
