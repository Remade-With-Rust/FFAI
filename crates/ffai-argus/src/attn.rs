//! Attention on keys and values that lie in the kernel's own order.
//!
//! `softmax(q @ K^T) @ V` as two gemm calls packs K and V again on every call.
//! A decode step pays that for the whole history to use it for one token, and a
//! prompt pays it once a block of rows. Here the KV cache *is* the packed form:
//! a head's keys lie 32 to a panel, so that one vector holds the same dimension
//! of eight keys, and its values as rows, which is how `p @ V` reads them.
//! Appending a position writes one lane of a panel and one row.
//!
//! A block of query rows is taken through all three steps at once, so its scores
//! stay in the L2 cache and nothing the size of `rows x keys` is ever made.
//!
//! Causality is in how far each row looks ([`Seen`]): past the diagonal nothing
//! is multiplied but the corner of a register tile. The attention scale is in q's
//! weights, and the softmax's divide is done on the output, 64 floats a row.

use std::mem::MaybeUninit;

use crate::kern::{Aligned, Block, WIDE, depth, product};
use crate::par::prelude::*;
use crate::rows::Exp;
use crate::text::rope_row;

/// Rows of a register tile in [`product`].
const TILE: usize = 3;
/// Most query rows in a block: whole register tiles.
const MOST_ROWS: usize = 63;
/// Most floats of scores in a block.
const MOST_SCORES: usize = 48 * 1024;

/// Head widths the kernel has a stride for.
pub const fn takes(hd: usize) -> bool {
    hd == 32 || hd == 64
}

/// Can `heads` query heads share `kv_heads` caches here? In equal runs, and a
/// step makes a block of each run ([`Kv::attend_one`]).
pub const fn shares(heads: usize, kv_heads: usize) -> bool {
    kv_heads > 0 && heads.is_multiple_of(kv_heads) && heads / kv_heads <= MOST_ROWS
}

/// One head's keys, in panels, and values, in rows.
#[derive(Clone, Copy)]
struct Head<'a> {
    keys: &'a [f32],
    values: &'a [f32],
    hd: usize,
}

/// How many keys, from the first one on, each query row of a block looks at:
/// row `r` sees `first + r * step`.
#[derive(Clone, Copy)]
struct Seen {
    first: usize,
    step: usize,
}

impl Seen {
    const fn by(self, row: usize) -> usize {
        self.first + row * self.step
    }
}

/// Attention of the query rows `q` (`hd` floats each) over one head, written to
/// rows of `hd` floats every `ds` in `dst`: all of each row, and nothing between
/// them.
///
/// `rows` is the number of query rows in the whole product this block is a part
/// of: it decides the order of the sums, so that the split into blocks does not.
///
/// # Safety
/// The features [`product`] needs ([`crate::kern::have_fma`]).
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma"))]
#[allow(unsafe_code, clippy::too_many_arguments)]
unsafe fn attend_block(
    head: Head<'_>,
    q: &[f32],
    seen: Seen,
    rows: usize,
    scores: &mut [MaybeUninit<f32>],
    dst: &mut [MaybeUninit<f32>],
    ds: usize,
) {
    let hd = head.hd;
    let m = q.len() / hd;
    if m == 0 {
        return;
    }
    let keys = seen.by(m - 1);
    let wide = keys.next_multiple_of(WIDE);
    assert!(
        takes(hd)
            && m <= MOST_ROWS
            && q.len() == m * hd
            && seen.first > 0
            && head.keys.len() >= wide * hd
            && head.values.len() >= keys * hd
            && scores.len() >= m * wide
            && dst.len() >= (m - 1) * ds + hd,
        "attention of {m} rows over {keys} keys of {hd}"
    );
    let at = scores.as_mut_ptr().cast::<f32>();
    let o_at = dst.as_mut_ptr().cast::<f32>();
    // Do some rows see less than others? A decode step's and a picture's do not,
    // and are done after one product each way.
    let masked = seen.first < keys;
    let score = |top: usize, from: usize, outs: usize| {
        // SAFETY: rows `[top, m)` of `hd` at `q`, whole panels of `hd * 32` for
        // keys `[from, from + outs)`, and rows of `wide` floats at `scores`
        // (asserted).
        unsafe {
            let b = Block { panel: WIDE * hd, ins: hd, outs, depth: hd };
            let (q, k) = (q.as_ptr().add(top * hd), head.keys.as_ptr().add(from * hd));
            product::<WIDE>(&b, m - top, q, hd, k, at.add(top * wide + from), wide, false);
        }
    };
    // The panels the first row looks into go under all the rows. Each one after
    // that starts at the register tile of the first row that looks into it.
    let all = seen.first.next_multiple_of(WIDE);
    score(0, 0, all);
    if masked {
        for from in (all..wide).step_by(WIDE) {
            score((from + 1 - seen.first) / TILE * TILE, from, WIDE);
        }
    }
    let exp = Exp::new();
    let mut sums = [0f32; MOST_ROWS];
    for (r, sum) in sums[..m].iter_mut().enumerate() {
        // SAFETY: the keys row `r` sees and the rest of a vector, in the panels
        // whose scores for this row were written just above.
        let row = unsafe { std::slice::from_raw_parts_mut(at.add(r * wide), seen.by(r).next_multiple_of(8)) };
        *sum = exp.softmax_row(row, seen.by(r));
        if masked {
            // The rows of a register tile are multiplied as far as its last one
            // sees.
            for past in seen.by(r)..seen.by((r / TILE * TILE + TILE).min(m) - 1) {
                // SAFETY: below `keys`, inside row `r`.
                unsafe {
                    at.add(r * wide + past).write(0.0);
                }
            }
        }
    }
    // Keys that all rows see, as many whole cuts of the depth as there are, go
    // under all the rows; the rest go under a tile at a time, up to its diagonal.
    // The cuts fall where they would with no such split.
    let cut = depth(rows, keys);
    let common = if masked { seen.first / cut * cut } else { keys };
    // Rows `[top, top + n)` under keys `[from, to)`. One loop for both kinds, so
    // that the product is written, and built in, once.
    let (mut top, mut n, mut from, mut to) = (0, m, 0, common);
    let mut next = 0;
    loop {
        if to > from {
            let b = Block { panel: WIDE, ins: to - from, outs: hd, depth: cut };
            // SAFETY: rows `[top, top + n)` of probabilities, every `wide`, for
            // keys `[from, to)`, which the loop above wrote; those keys' rows of
            // `hd` values; and as many rows of `hd` floats every `ds` (asserted).
            // A row of values is `hd / 32` panels side by side.
            unsafe {
                let (p, v) = (at.add(top * wide + from), head.values.as_ptr().add(from * hd));
                let o = o_at.add(top * ds);
                if hd == 64 {
                    product::<64>(&b, n, p, wide, v, o, ds, from > 0);
                } else {
                    product::<32>(&b, n, p, wide, v, o, ds, from > 0);
                }
            }
        }
        if !masked || next >= m {
            break;
        }
        (top, n, from) = (next, TILE.min(m - next), common);
        to = seen.by(top + n - 1);
        next += TILE;
    }
    for (o, sum) in dst.chunks_mut(ds).zip(&sums[..m]) {
        // A row's largest score adds exp(0), so its sum is at least 1.
        let inv = 1.0 / sum;
        // SAFETY: the `hd` floats of an output row, just written.
        let o = unsafe { std::slice::from_raw_parts_mut(o[..hd].as_mut_ptr().cast::<f32>(), hd) };
        for x in o {
            *x *= inv;
        }
    }
}

/// Query rows a task, for `rows` of them over up to `keys` keys.
fn block_rows(rows: usize, keys: usize, threads: usize) -> usize {
    let most = (MOST_SCORES / keys.next_multiple_of(WIDE)).clamp(TILE, MOST_ROWS) / TILE * TILE;
    match threads {
        1 => most,
        n => rows.div_ceil(2 * n).next_multiple_of(TILE).min(most),
    }
}

/// `RoPE`'s cos and sin tables, `hd / 2` floats a position.
#[derive(Clone, Copy)]
pub struct Turns<'a> {
    pub cos: &'a [f32],
    pub sin: &'a [f32],
}

/// What [`Kv::attend_one`] writes on its way. `scores` stays empty: only its
/// room is used.
#[derive(Default)]
pub struct Scratch {
    q: Vec<f32>,
    scores: Vec<f32>,
}

/// One layer's KV cache.
pub struct Kv {
    heads: usize,
    hd: usize,
    cap: usize,
    keys: Aligned,
    values: Aligned,
}

impl Kv {
    /// Room for `cap` positions, and no fewer.
    pub(crate) fn new(heads: usize, hd: usize, cap: usize) -> Self {
        let cap = cap.next_multiple_of(WIDE);
        let zeroed = || Aligned::zeroed(heads * cap * hd);
        Self { heads, hd, cap, keys: zeroed(), values: zeroed() }
    }

    pub(crate) const fn cap(&self) -> usize {
        self.cap
    }

    /// The same `live` positions with room for `cap`.
    pub(crate) fn grown(&self, live: usize, cap: usize) -> Self {
        let mut new = Self::new(self.heads, self.hd, cap);
        let live = live.next_multiple_of(WIDE) * self.hd;
        for h in 0..self.heads {
            let (from, to) = (h * self.cap * self.hd, h * new.cap * self.hd);
            new.keys[to..to + live].copy_from_slice(&self.keys[from..from + live]);
            new.values[to..to + live].copy_from_slice(&self.values[from..from + live]);
        }
        new
    }

    fn head(&self, h: usize) -> Head<'_> {
        let all = h * self.cap * self.hd..(h + 1) * self.cap * self.hd;
        Head { keys: &self.keys[all.clone()], values: &self.values[all], hd: self.hd }
    }

    /// Positions `pos` on, from rows of `wide` floats whose keys start at column
    /// `at` and whose values come right after them.
    pub(crate) fn append(&mut self, rows: &[f32], wide: usize, at: usize, pos: usize, turns: Turns<'_>) {
        let (heads, hd, cap) = (self.heads, self.hd, self.cap);
        assert!(pos + rows.len() / wide <= cap && at + 2 * heads * hd <= wide, "no room at {pos} of {cap}");
        let mut key = [0f32; 64];
        let key = &mut key[..hd];
        for (t, row) in (pos..).zip(rows.chunks_exact(wide)) {
            let (k, v) = row[at..at + 2 * heads * hd].split_at(heads * hd);
            for (h, (k, v)) in k.chunks_exact(hd).zip(v.chunks_exact(hd)).enumerate() {
                let head = h * cap * hd;
                rope_row(key, k, turns.cos, turns.sin, t, hd);
                let panel = &mut self.keys[head + t / WIDE * WIDE * hd..][..WIDE * hd];
                for (to, &x) in panel[t % WIDE..].iter_mut().step_by(WIDE).zip(&*key) {
                    *to = x;
                }
                self.values[head + t * hd..][..hd].copy_from_slice(v);
            }
        }
    }

    /// Causal attention for the positions `pos` on, whose `heads` queries start
    /// the rows of `wide` floats; the cache already holds their own keys.
    /// Returns rows of `heads * hd`.
    ///
    /// Query heads share the cache's in equal runs (GQA).
    pub(crate) fn attend(&self, rows: &[f32], wide: usize, heads: usize, pos: usize, turns: Turns<'_>) -> Vec<f32> {
        let (seq, hidden) = (rows.len() / wide, heads * self.hd);
        let reps = heads / self.heads;
        assert!(
            crate::kern::have_fma() && pos + seq <= self.cap && hidden <= wide && reps * self.heads == heads,
            "{heads} heads at {pos}+{seq} of {}",
            self.cap
        );
        let mut out = Vec::with_capacity(seq * hidden);
        self.attend_into(rows, wide, heads, pos, turns, &mut out.spare_capacity_mut()[..seq * hidden]);
        // SAFETY: each block below writes `hd` floats a row and head, and the
        // blocks are all rows and all heads.
        #[allow(unsafe_code)]
        unsafe {
            out.set_len(seq * hidden);
        }
        out
    }

    /// [`Kv::attend`] for one position, into the `heads * hd` floats of `out`: all
    /// of them are written.
    pub(crate) fn attend_one(
        &self,
        row: &[f32],
        heads: usize,
        pos: usize,
        turns: Turns<'_>,
        scratch: &mut Scratch,
        out: &mut [MaybeUninit<f32>],
    ) {
        let (hd, reps) = (self.hd, heads / self.heads);
        assert!(
            crate::kern::have_fma()
                && pos < self.cap
                && reps * self.heads == heads
                && out.len() == heads * hd
                && row.len() >= out.len(),
            "{heads} heads at {pos} of {}",
            self.cap
        );
        // One row a head: the heads that share keys make a block of them.
        let Scratch { q, scores } = scratch;
        q.resize(heads * hd, 0.0);
        for (q, x) in q.chunks_exact_mut(hd).zip(row.chunks_exact(hd)) {
            rope_row(q, x, turns.cos, turns.sin, pos, hd);
        }
        scores.reserve(reps * (pos + 1).next_multiple_of(WIDE));
        for (g, (o, q)) in out.chunks_mut(reps * hd).zip(q.chunks(reps * hd)).enumerate() {
            let seen = Seen { first: pos + 1, step: 0 };
            // SAFETY: the features are there (asserted).
            #[allow(unsafe_code)]
            unsafe {
                attend_block(self.head(g), q, seen, reps, scores.spare_capacity_mut(), o, hd);
            }
        }
    }

    /// [`Kv::attend`], its shapes checked, into `out`: every element is written.
    fn attend_into(
        &self,
        rows: &[f32],
        wide: usize,
        heads: usize,
        pos: usize,
        turns: Turns<'_>,
        out: &mut [MaybeUninit<f32>],
    ) {
        let (hd, seq, hidden) = (self.hd, rows.len() / wide, heads * self.hd);
        let reps = heads / self.heads;
        let keys = (pos + seq).next_multiple_of(WIDE);
        if seq == 1 {
            self.attend_one(rows, heads, pos, turns, &mut Scratch::default(), out);
            return;
        }
        let m = block_rows(seq, keys, crate::par::current_num_threads());
        out.par_chunks_mut(m * hidden).enumerate().for_each_init(
            || (vec![0f32; m * hd], Vec::<f32>::with_capacity(m * keys)),
            |(q, scores), (i, o)| {
                let from = i * m;
                let len = o.len() / hidden;
                for h in 0..heads {
                    for (t, q) in (from..from + len).zip(q.chunks_exact_mut(hd)) {
                        rope_row(q, &rows[t * wide + h * hd..][..hd], turns.cos, turns.sin, pos + t, hd);
                    }
                    let (q, seen) = (&q[..len * hd], Seen { first: pos + from + 1, step: 1 });
                    let (scores, o) = (scores.spare_capacity_mut(), &mut o[h * hd..]);
                    // SAFETY: the features are there (asserted).
                    #[allow(unsafe_code)]
                    unsafe {
                        attend_block(self.head(h / reps), q, seen, seq, scores, o, hidden);
                    }
                }
            },
        );
    }
}

/// Floats still to be written.
type Room<'a> = &'a mut [MaybeUninit<f32>];

/// `len` floats to be written, from a cache line on.
fn room(buf: &mut Vec<f32>, len: usize) -> Room<'_> {
    buf.reserve(len + 16);
    let spare = buf.spare_capacity_mut();
    let from = spare.as_ptr().align_offset(64).min(16);
    &mut spare[from..from + len]
}

/// `o = x + bias`, for rows of `bias.len()` floats every `wide` in `x`.
///
/// # Safety
/// AVX2 and FMA, on x86-64.
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma"))]
#[allow(unsafe_code)]
unsafe fn rows_plus(o: &mut [MaybeUninit<f32>], x: &[f32], wide: usize, bias: &[f32]) {
    for (o, x) in o.chunks_exact_mut(bias.len()).zip(x.chunks(wide)) {
        for ((o, &x), &c) in o.iter_mut().zip(x).zip(bias) {
            o.write(x + c);
        }
    }
}

/// Rows of `bias.len()` floats every `wide` in `x`, plus `bias`, as key panels:
/// what [`Kv::append`] does for a row, for all of a tile's.
///
/// # Safety
/// AVX2 and FMA, on x86-64.
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma"))]
#[allow(unsafe_code)]
unsafe fn keys_plus(o: &mut [MaybeUninit<f32>], x: &[f32], wide: usize, bias: &[f32]) {
    let hd = bias.len();
    for (panel, x) in o.chunks_exact_mut(WIDE * hd).zip(x.chunks(WIDE * wide)) {
        #[cfg(target_arch = "x86_64")]
        if x.len() > (WIDE - 1) * wide && hd.is_multiple_of(8) {
            assert!(x.len() >= (WIDE - 1) * wide + hd, "a short row of keys");
            for (lane, at) in (0..WIDE).step_by(8).flat_map(|l| (0..hd).step_by(8).map(move |d| (l, d))) {
                // SAFETY: rows `[lane, lane + 8)` hold `[at, at + 8)` (asserted),
                // and so does `bias`; the panel has 32 floats for each of the
                // dimensions `[at, at + 8)`.
                unsafe {
                    let x = x.as_ptr().add(lane * wide + at);
                    let o = panel.as_mut_ptr().add(at * WIDE + lane).cast();
                    transpose_plus(o, x, wide, bias.as_ptr().add(at));
                }
            }
            continue;
        }
        for (d, o) in panel.chunks_exact_mut(WIDE).enumerate() {
            for (lane, o) in o.iter_mut().enumerate() {
                o.write(x.get(lane * wide + d).map_or(0.0, |x| x + bias[d]));
            }
        }
    }
}

/// Eight floats of eight rows, every `xs`, plus the same eight of `bias`, to the
/// columns of eight vectors, 32 floats apart.
///
/// # Safety
/// AVX2; everything named readable, and writable at `o`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
#[allow(unsafe_code)]
unsafe fn transpose_plus(o: *mut f32, x: *const f32, xs: usize, bias: *const f32) {
    use std::arch::x86_64::{
        _mm256_add_ps, _mm256_loadu_ps, _mm256_permute2f128_ps, _mm256_shuffle_ps, _mm256_storeu_ps,
        _mm256_unpackhi_ps, _mm256_unpacklo_ps,
    };
    // SAFETY: as the caller promised.
    unsafe {
        let c = _mm256_loadu_ps(bias);
        let row = |r: usize| _mm256_add_ps(_mm256_loadu_ps(x.add(r * xs)), c);
        // Pairs of rows, then fours, then the two halves of the register.
        let two = |r: usize| {
            let (a, b) = (row(r), row(r + 1));
            (_mm256_unpacklo_ps(a, b), _mm256_unpackhi_ps(a, b))
        };
        let four = |r: usize| {
            let ((a, b), (c, d)) = (two(r), two(r + 2));
            [
                _mm256_shuffle_ps::<0x44>(a, c),
                _mm256_shuffle_ps::<0xEE>(a, c),
                _mm256_shuffle_ps::<0x44>(b, d),
                _mm256_shuffle_ps::<0xEE>(b, d),
            ]
        };
        let (top, low) = (four(0), four(4));
        for (d, (&a, &b)) in top.iter().zip(&low).enumerate() {
            _mm256_storeu_ps(o.add(d * WIDE), _mm256_permute2f128_ps::<0x20>(a, b));
            _mm256_storeu_ps(o.add((d + 4) * WIDE), _mm256_permute2f128_ps::<0x31>(a, b));
        }
    }
}

/// Attention in which every row sees every key, for items of `seq` rows of
/// `[q | k | v]`, `heads * hd` floats each, to all of which `bias` is still to be
/// added. Returns the items' rows of `heads * hd`.
///
/// The heads' keys and values go into the kernel's order once an item. Rows of q
/// are made, scored and used a block at a time, so the `heads * seq * seq` scores
/// (50 MB for a tile) are never all there.
///
/// Shared out over the pool wherever there is one, as [`crate::kern::Panels`]
/// shares out the linear layers around it: a tower whose elementwise kernels have
/// stood down for the tile loop still takes the idle cores for its products.
pub fn attend_all(x: &[f32], bias: &[f32], seq: usize, heads: usize, hd: usize) -> Vec<f32> {
    let hidden = heads * hd;
    let wide = 3 * hidden;
    assert!(
        crate::kern::have_fma() && takes(hd) && bias.len() == wide && x.len().is_multiple_of(seq * wide),
        "{} floats for items of {seq}x3x{heads}x{hd}",
        x.len()
    );
    let threads = crate::par::current_num_threads();
    let parallel = threads > 1;
    let keys = seq.next_multiple_of(WIDE);
    let m = block_rows(seq, keys, threads);
    let len = x.len() / 3;
    let mut out = Vec::with_capacity(len);
    let (mut keys_buf, mut values_buf) = (Vec::new(), Vec::new());
    for (x, out) in x.chunks_exact(seq * wide).zip(out.spare_capacity_mut()[..len].chunks_exact_mut(seq * hidden)) {
        let (all_keys, all_values) = (room(&mut keys_buf, heads * keys * hd), room(&mut values_buf, heads * seq * hd));
        let pack = |(h, (k, v)): (usize, (Room<'_>, Room<'_>))| {
            let (ka, va) = (hidden + h * hd, 2 * hidden + h * hd);
            // SAFETY: the features are there (asserted).
            #[allow(unsafe_code)]
            unsafe {
                keys_plus(k, &x[ka..], wide, &bias[ka..ka + hd]);
                rows_plus(v, &x[va..], wide, &bias[va..va + hd]);
            }
        };
        if parallel {
            all_keys.par_chunks_mut(keys * hd).zip(all_values.par_chunks_mut(seq * hd)).enumerate().for_each(pack);
        } else {
            all_keys.chunks_mut(keys * hd).zip(all_values.chunks_mut(seq * hd)).enumerate().for_each(pack);
        }
        // SAFETY: every head's chunk of both was just written whole.
        #[allow(unsafe_code)]
        let (all_keys, all_values) = unsafe {
            let floats = |s: &[MaybeUninit<f32>]| std::slice::from_raw_parts(s.as_ptr().cast::<f32>(), s.len());
            (floats(all_keys), floats(all_values))
        };
        let scratch = || (Vec::<f32>::with_capacity(m * hd), Vec::<f32>::with_capacity(m * keys));
        let block = |(q, scores): &mut (Vec<f32>, Vec<f32>), (i, o): (usize, &mut [MaybeUninit<f32>])| {
            let len = o.len() / hidden;
            for (h, bias) in bias[..hidden].chunks_exact(hd).enumerate() {
                let head = Head {
                    keys: &all_keys[h * keys * hd..(h + 1) * keys * hd],
                    values: &all_values[h * seq * hd..(h + 1) * seq * hd],
                    hd,
                };
                // SAFETY: the features are there (asserted); `rows_plus` writes
                // all of the `len * hd` floats that are then read.
                #[allow(unsafe_code)]
                unsafe {
                    let q = &mut q.spare_capacity_mut()[..len * hd];
                    rows_plus(q, &x[i * m * wide + h * hd..], wide, bias);
                    let q = std::slice::from_raw_parts(q.as_ptr().cast::<f32>(), len * hd);
                    let seen = Seen { first: seq, step: 0 };
                    attend_block(head, q, seen, seq, scores.spare_capacity_mut(), &mut o[h * hd..], hidden);
                }
            }
        };
        if parallel {
            out.par_chunks_mut(m * hidden).enumerate().for_each_init(scratch, block);
        } else {
            let mut own = scratch();
            out.chunks_mut(m * hidden).enumerate().for_each(|task| block(&mut own, task));
        }
    }
    // SAFETY: a block writes `hd` floats for each of its rows and heads, and the
    // blocks are all the rows of all the items.
    #[allow(unsafe_code)]
    unsafe {
        out.set_len(len);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kern::tests::{bits, in_pool, noise};

    /// The same attention in f64, one score at a time.
    fn plain(q: &[f32], k: &[f32], v: &[f32], hd: usize, keys: usize) -> Vec<f64> {
        let s: Vec<f64> = (0..keys)
            .map(|j| q.iter().zip(&k[j * hd..]).map(|(&a, &b)| f64::from(a) * f64::from(b)).sum())
            .collect();
        let max = s.iter().fold(f64::MIN, |m, &x| m.max(x));
        let p: Vec<f64> = s.iter().map(|x| (x - max).exp()).collect();
        let sum: f64 = p.iter().sum();
        (0..hd).map(|d| (0..keys).map(|j| p[j] * f64::from(v[j * hd + d])).sum::<f64>() / sum).collect()
    }

    #[test]
    fn a_tiles_attention_matches_the_plain_sums() {
        if !crate::kern::have_fma() {
            return;
        }
        // Whole panels of keys, and a last one of a single key; two items.
        for (hd, seq, items) in [(64, 64, 1), (32, 33, 2), (64, 200, 1)] {
            let (heads, hidden) = (3, 3 * hd);
            let x: Vec<f32> = noise(items * seq * 3 * hidden, 5).iter().map(|x| x * 0.5).collect();
            let bias = noise(3 * hidden, 8);
            let run = || attend_all(&x, &bias, seq, heads, hd);
            let got = in_pool(1, run);
            for threads in [3, 8] {
                assert!(bits(&in_pool(threads, run)) == bits(&got), "{hd}x{seq}: {threads} threads change nothing");
            }
            assert_eq!(got.len(), items * seq * hidden);
            let sums: Vec<f32> = x.chunks(3 * hidden).flat_map(|r| r.iter().zip(&bias).map(|(a, b)| a + b)).collect();
            for (n, item) in sums.chunks(seq * 3 * hidden).enumerate() {
                let rows = |at: usize| -> Vec<f32> {
                    item.chunks(3 * hidden).flat_map(|r| r[at..at + hd].to_vec()).collect()
                };
                for h in 0..heads {
                    let (q, k, v) = (rows(h * hd), rows(hidden + h * hd), rows(2 * hidden + h * hd));
                    for t in 0..seq {
                        let want = plain(&q[t * hd..][..hd], &k, &v, hd, seq);
                        let got = &got[(n * seq + t) * hidden + h * hd..][..hd];
                        for (d, (&a, b)) in got.iter().zip(want).enumerate() {
                            assert!((f64::from(a) - b).abs() < 1e-5, "{hd}: head {h}, row {t}, {d}: {a} for {b}");
                        }
                    }
                }
            }
        }
    }

    /// A prompt's logits must not depend on the machine's cores. They decide how
    /// many rows a block has, and with that which keys go under all its rows and
    /// which under a tile: the cuts in a row's sum have to fall where they would
    /// anyway.
    #[test]
    fn causal_blocks_of_any_size_give_the_same_bits() {
        if !crate::kern::have_fma() {
            return;
        }
        let (rows, before) = (400, 45);
        for hd in [32, 64] {
            let (heads, kv_heads) = (4, 2);
            let wide = (heads + 2 * kv_heads) * hd;
            let (cos, sin): (Vec<f32>, Vec<f32>) = noise(512 * hd / 2, 23).iter().map(|a| (a.cos(), a.sin())).unzip();
            let turns = Turns { cos: &cos, sin: &sin };
            let x: Vec<f32> = noise((before + rows) * wide, 29).iter().map(|x| x * 0.5).collect();
            let mut kv = Kv::new(kv_heads, hd, before + rows);
            kv.append(&x, wide, heads * hd, 0, turns);
            // From the first position, and on top of a cache that is in use.
            for pos in [0, before] {
                let x = &x[pos * wide..][..rows * wide];
                let sizes = [1, 5, 8, 20].map(|threads| block_rows(rows, pos + rows, threads));
                assert!(sizes.is_sorted_by(|a, b| a > b), "four sizes of block, not {sizes:?}");
                let run = || kv.attend(x, wide, heads, pos, turns);
                let one = bits(&in_pool(1, run));
                for threads in [5, 8, 20] {
                    let got = bits(&in_pool(threads, run));
                    let off = got.iter().zip(&one).position(|(a, b)| a != b);
                    assert_eq!(off, None, "{hd} wide, from {pos}, {threads} threads: float that differs");
                }
            }
        }
    }

    #[test]
    fn attention_matches_the_plain_sums() {
        if !crate::kern::have_fma() {
            return;
        }
        for hd in [32, 64] {
            let (heads, kv_heads) = (6, 2);
            let wide = (heads + 2 * kv_heads) * hd;
            let half = 512 * hd / 2;
            let turn = noise(half, 21);
            let (cos, sin): (Vec<f32>, Vec<f32>) = turn.iter().map(|a| (a.cos(), a.sin())).unzip();
            let turns = Turns { cos: &cos, sin: &sin };
            let mut kv = Kv::new(kv_heads, hd, 40);
            // Every row so far, to work the answers out from.
            let mut all: Vec<f32> = Vec::new();
            let mut pos = 0;
            for len in [33, 1, 1, 130, 1, 2, 64] {
                let rows: Vec<f32> = noise(len * wide, 1 + pos as u32).iter().map(|x| x * 0.5).collect();
                if kv.cap() < pos + len {
                    kv = kv.grown(pos, pos + len + 7);
                }
                kv.append(&rows, wide, heads * hd, pos, turns);
                all.extend(&rows);
                let got = kv.attend(&rows, wide, heads, pos, turns);
                assert_eq!(got.len(), len * heads * hd);
                let turned = |t: usize, at: usize| {
                    let mut o = vec![0f32; hd];
                    rope_row(&mut o, &all[t * wide + at..][..hd], &cos, &sin, t, hd);
                    o
                };
                for h in 0..heads {
                    let g = heads + h / (heads / kv_heads);
                    let k: Vec<f32> = (0..pos + len).flat_map(|t| turned(t, g * hd)).collect();
                    let v: Vec<f32> =
                        (0..pos + len).flat_map(|t| all[t * wide + (g + kv_heads) * hd..][..hd].to_vec()).collect();
                    for t in pos..pos + len {
                        let want = plain(&turned(t, h * hd), &k, &v, hd, t + 1);
                        let got = &got[(t - pos) * heads * hd + h * hd..][..hd];
                        for (d, (&a, b)) in got.iter().zip(want).enumerate() {
                            assert!((f64::from(a) - b).abs() < 2e-6, "{hd}: head {h}, row {t}, {d}: {a} for {b}");
                        }
                    }
                }
                pos += len;
            }
        }
    }
}
