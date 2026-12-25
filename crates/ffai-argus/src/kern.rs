//! Matrix products of our own, for the shapes the two towers multiply by.
//!
//! A tower multiplies an activation of a few rows (one, when decoding) by the
//! same weights again and again. gemm is a general product: it copies the
//! weights into its own order on every call, and its 16x6 microkernel takes
//! strides on both sides, so a step of 12 multiply-adds costs it 29
//! instructions. Here the weights are put in the kernel's order once, at load,
//! 32 outputs to a panel, and a step of 12 costs 23.
//!
//! Three activation rows meet a panel at a time: 12 sums in registers, three
//! broadcasts and one weight vector make the sixteen. The panel is cut to
//! [`DEPTH`] inputs, so what is read once per three rows stays in the L1 cache.
//!
//! x86-64 with AVX2 and FMA only: [`have_fma`] says no anywhere else, and every
//! caller then keeps the gemm path it had. gemm has NEON kernels of its own.

use crate::par::prelude::*;
use std::mem::MaybeUninit;

/// Outputs to a panel: four vectors.
pub const WIDE: usize = 32;
/// Activation rows to a register tile.
const ROWS: usize = 3;
/// Most rows to take through all the panels at once: more of them would not
/// keep their part of the activation in the L2 cache.
const MOST_ROWS: usize = 32 * ROWS;
/// Inputs a panel is cut to: 24 KB of weights.
const DEPTH: usize = 192;
/// Multiply-adds below which a product is not worth sharing out; gemm's own
/// limit is near it.
const SERIAL_BELOW: usize = 1 << 19;

/// Do this machine's vectors run the kernels here? Probed once.
#[allow(clippy::missing_const_for_fn)]
pub fn have_fma() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        static YES: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *YES.get_or_init(|| {
            std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        })
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Floats that start on a cache line, so no vector load crosses one.
pub struct Aligned {
    buf: Vec<f32>,
    from: usize,
    len: usize,
}

impl Aligned {
    pub(crate) fn zeroed(len: usize) -> Self {
        let buf = vec![0f32; len + 16];
        let from = buf.as_ptr().align_offset(64).min(16);
        Self { buf, from, len }
    }
}

impl std::ops::Deref for Aligned {
    type Target = [f32];
    fn deref(&self) -> &[f32] {
        &self.buf[self.from..self.from + self.len]
    }
}

impl std::ops::DerefMut for Aligned {
    fn deref_mut(&mut self) -> &mut [f32] {
        &mut self.buf[self.from..self.from + self.len]
    }
}

/// A `(outs, ins)` weight in the order the kernel reads it: for each 32 outputs
/// and each input, the 32 weights between them. The last panel is filled up
/// with zeros.
pub struct Panels {
    ins: usize,
    outs: usize,
    data: Aligned,
}

impl Panels {
    /// From the row-major `(outs, ins)` weight a checkpoint holds.
    pub(crate) fn new(w: &[f32], outs: usize, ins: usize) -> Self {
        assert!(w.len() == outs * ins && ins > 0, "a weight of {} for {outs}x{ins}", w.len());
        let mut data = Aligned::zeroed(outs.div_ceil(WIDE) * WIDE * ins);
        for (o, row) in w.chunks_exact(ins).enumerate() {
            let panel = &mut data[o / WIDE * WIDE * ins..];
            for (to, &v) in panel[o % WIDE..].iter_mut().step_by(WIDE).zip(row) {
                *to = v;
            }
        }
        Self { ins, outs, data }
    }

    pub(crate) const fn ins(&self) -> usize {
        self.ins
    }

    pub(crate) const fn outs(&self) -> usize {
        self.outs
    }

    /// `x @ w^T`: as many rows of `outs` as `x` has rows of `ins`.
    pub(crate) fn mul(&self, x: &[f32]) -> Vec<f32> {
        self.mul_some(x, 0, self.outs)
    }

    /// Outputs `[from, from + n)` alone. Both ends are a panel's, or the last.
    pub(crate) fn mul_some(&self, x: &[f32], from: usize, n: usize) -> Vec<f32> {
        let len = x.len() / self.ins * n;
        let mut out = Vec::with_capacity(len);
        self.write(x, from, n, &mut out.spare_capacity_mut()[..len], false);
        // SAFETY: `write` fills every element of the `len` it is handed.
        #[allow(unsafe_code)]
        unsafe {
            out.set_len(len);
        }
        out
    }

    /// [`Panels::mul`] over floats that are there already.
    pub(crate) fn mul_to(&self, x: &[f32], dst: &mut [f32]) {
        // SAFETY: `write` stores nothing but floats.
        #[allow(unsafe_code)]
        let dst = unsafe { as_room(dst) };
        self.write(x, 0, self.outs, dst, false);
    }

    /// `dst += x @ w^T`.
    pub(crate) fn mul_add(&self, x: &[f32], dst: &mut [f32]) {
        // SAFETY: `write` stores nothing but floats.
        #[allow(unsafe_code)]
        let dst = unsafe { as_room(dst) };
        self.write(x, 0, self.outs, dst, true);
    }

    /// Writes every element of `dst`, and reads none unless `add`, for which all
    /// of it must hold floats.
    fn write(&self, x: &[f32], from: usize, n: usize, dst: &mut [MaybeUninit<f32>], add: bool) {
        let rows = x.len() / self.ins;
        assert!(
            x.len() == rows * self.ins
                && dst.len() == rows * n
                && from.is_multiple_of(WIDE)
                && from + n <= self.outs
                && (n.is_multiple_of(WIDE) || from + n == self.outs),
            "{} floats by outputs {from}+{n} of {}x{} into {}",
            x.len(),
            self.outs,
            self.ins,
            dst.len()
        );
        assert!(have_fma(), "panels are only read with AVX2 and FMA");
        if rows == 0 || n == 0 {
            return;
        }
        // Outputs `[at, at + n)`, `at` on a panel, for some of the rows.
        let part = |x: &[f32], at: usize, n: usize, dst: &mut [MaybeUninit<f32>]| {
            let b = Block { panel: self.ins * WIDE, ins: self.ins, outs: n, depth: depth(rows, self.ins) };
            let w = &self.data[at * self.ins..];
            // SAFETY: both features are there (asserted), `w` holds
            // `n.div_ceil(32)` panels of `ins * 32`, `x` rows of `ins` and
            // `dst` as many rows of `n`.
            #[allow(unsafe_code)]
            unsafe {
                let dst = dst.as_mut_ptr().cast();
                product::<WIDE>(&b, x.len() / self.ins, x.as_ptr(), self.ins, w.as_ptr(), dst, n, add);
            }
        };
        let threads = crate::par::current_num_threads();
        if threads == 1 || rows * n * self.ins < SERIAL_BELOW {
            for (d, x) in dst.chunks_mut(MOST_ROWS * n).zip(x.chunks(MOST_ROWS * self.ins)) {
                part(x, from, n, d);
            }
        } else if rows == 1 {
            // One row of a large weight waits for memory, so the panels are
            // shared out, in pairs.
            let share = n.div_ceil(threads).next_multiple_of(2 * WIDE);
            dst.par_chunks_mut(share).enumerate().for_each(|(i, d)| part(x, from + i * share, d.len(), d));
        } else {
            let share = task_rows(rows, threads);
            dst.par_chunks_mut(share * n)
                .zip(x.par_chunks(share * self.ins))
                .for_each(|(d, x)| part(x, from, n, d));
        }
    }
}

/// Floats, for a kernel that takes room for them and leaves floats in it.
///
/// # Safety
/// Store nothing there but initialised floats: `floats` holds what was stored
/// once the borrow is over.
#[allow(unsafe_code)]
pub const unsafe fn as_room(floats: &mut [f32]) -> &mut [MaybeUninit<f32>] {
    // SAFETY: the same memory under a type of the same layout that asks less of
    // it; what is stored there is the caller's promise.
    unsafe {
        &mut *(std::ptr::from_mut(floats) as *mut [MaybeUninit<f32>])
    }
}

/// Rows a task: two tasks a thread, whole register tiles, and no more than
/// [`MOST_ROWS`].
fn task_rows(rows: usize, threads: usize) -> usize {
    rows.div_ceil(2 * threads).next_multiple_of(ROWS).min(MOST_ROWS)
}

/// The shape of one product: `outs` outputs from `ins` inputs, a panel of
/// weights every `panel` floats, `depth` inputs at a time ([`depth`]).
pub struct Block {
    pub panel: usize,
    pub ins: usize,
    pub outs: usize,
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    pub depth: usize,
}

/// Inputs to take at a time under `rows` rows in all. A panel that is read once
/// has nothing to gain from being cut.
///
/// Every sum is added up in an order that this alone decides, so it goes by the
/// rows of the whole product and never by one task's share of them.
pub const fn depth(rows: usize, ins: usize) -> usize {
    if rows <= ROWS { ins } else { DEPTH }
}

/// `dst = x @ w`, `m` rows, or `dst += x @ w`. Weights for one input are `STEP`
/// floats after those for the one before.
///
/// # Safety
/// AVX2 and FMA; `m` rows of `ins` floats every `xs` at `x`; for each panel of
/// `outs`, the last one whole, 32 readable floats every `STEP`, `ins` times, from
/// `w` plus as many times `panel` on; `m` rows of `outs` writable floats every
/// `ds` at `dst`, initialised if `add`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(unsafe_code, clippy::too_many_arguments)]
pub unsafe fn product<const STEP: usize>(
    b: &Block,
    m: usize,
    x: *const f32,
    xs: usize,
    w: *const f32,
    dst: *mut f32,
    ds: usize,
    add: bool,
) {
    let whole = b.outs / WIDE;
    if m == 1 && b.depth >= b.ins {
        // SAFETY: panels `p` and `p + 1` exist, as do their outputs.
        unsafe {
            for p in (0..whole / 2).map(|i| 2 * i) {
                row64::<STEP>(b.ins, x, w.add(p * b.panel), w.add((p + 1) * b.panel), dst.add(p * WIDE), add);
            }
            if whole % 2 == 1 {
                let p = whole - 1;
                tile::<1, STEP>(b.ins, x, xs, w.add(p * b.panel), dst.add(p * WIDE), ds, add);
            }
        }
    } else {
        for from in (0..b.ins).step_by(b.depth) {
            let depth = b.depth.min(b.ins - from);
            let add = add || from > 0;
            for p in 0..whole {
                // SAFETY: panel `p`, inputs `[from, from + depth)`, all `m`
                // rows: inside what the caller promised.
                unsafe {
                    strips::<STEP>(m, depth, x.add(from), xs, w.add(p * b.panel + from * STEP), dst.add(p * WIDE), ds, add);
                }
            }
        }
    }
    let left = b.outs % WIDE;
    if left > 0 {
        let mut sums = [0f32; WIDE];
        for r in 0..m {
            // SAFETY: the last panel is filled up with zeros, so it can be read
            // whole; only the `left` real outputs reach `dst`. Not cut to
            // `depth`: a panel this narrow is not where the time goes.
            unsafe {
                tile::<1, STEP>(b.ins, x.add(r * xs), xs, w.add(whole * b.panel), sums.as_mut_ptr(), WIDE, false);
                for (i, &s) in sums[..left].iter().enumerate() {
                    let d = dst.add(r * ds + whole * WIDE + i);
                    d.write(if add { d.read() + s } else { s });
                }
            }
        }
    }
}

/// `product`, one element at a time: its oracle, and what lets its callers be
/// built where it is not.
///
/// # Safety
/// As `product`, but for the features.
#[cfg(any(test, not(target_arch = "x86_64")))]
#[allow(unsafe_code, clippy::too_many_arguments)]
pub unsafe fn plain_product<const STEP: usize>(
    b: &Block,
    m: usize,
    x: *const f32,
    xs: usize,
    w: *const f32,
    dst: *mut f32,
    ds: usize,
    add: bool,
) {
    for (r, o) in (0..m).flat_map(|r| (0..b.outs).map(move |o| (r, o))) {
        // SAFETY: element `(r, o)` of a product the caller vouches for.
        unsafe {
            let d = dst.add(r * ds + o);
            let w = w.add(o / WIDE * b.panel + o % WIDE);
            let start = if add { d.read() } else { 0.0 };
            d.write((0..b.ins).fold(start, |sum, i| sum + *x.add(r * xs + i) * *w.add(i * STEP)));
        }
    }
}

#[cfg(not(target_arch = "x86_64"))]
pub use plain_product as product;

/// One panel under `m` rows, three at a time.
///
/// # Safety
/// As [`product`], for one panel.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
#[allow(unsafe_code, clippy::too_many_arguments)]
unsafe fn strips<const STEP: usize>(
    m: usize,
    depth: usize,
    x: *const f32,
    xs: usize,
    w: *const f32,
    dst: *mut f32,
    ds: usize,
    add: bool,
) {
    let mut r = 0;
    // SAFETY: rows `[r, r + R)` are below `m`.
    unsafe {
        while r + ROWS <= m {
            tile::<ROWS, STEP>(depth, x.add(r * xs), xs, w, dst.add(r * ds), ds, add);
            r += ROWS;
        }
        match m - r {
            2 => tile::<2, STEP>(depth, x.add(r * xs), xs, w, dst.add(r * ds), ds, add),
            1 => tile::<1, STEP>(depth, x.add(r * xs), xs, w, dst.add(r * ds), ds, add),
            _ => {}
        }
    }
}

/// `R` rows by one panel, `R` up to 3: `4 * R` sums stay in registers over the
/// whole depth.
///
/// Three rows need all sixteen registers, and their loop takes one input a turn
/// for that reason. Unrolled by four, the compiler moves the loads of one input
/// up among the products of the one before, runs out of registers and keeps one
/// of the sums on the stack. Every input then waits for a store and a load: as
/// many instructions, and about twice the time.
///
/// # Safety
/// AVX2 and FMA; `R` rows of `depth` floats every `xs` at `x`; 32 floats every
/// `STEP` at `w`, `depth` times; `R` rows of 32 floats every `ds` at `dst`,
/// initialised if `add`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
#[allow(unsafe_code)]
unsafe fn tile<const R: usize, const STEP: usize>(
    depth: usize,
    mut x: *const f32,
    xs: usize,
    mut w: *const f32,
    dst: *mut f32,
    ds: usize,
    add: bool,
) {
    use std::arch::x86_64::{
        _mm256_add_ps, _mm256_broadcast_ss, _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_setzero_ps, _mm256_storeu_ps,
    };
    const { assert!(R >= 1 && R <= ROWS) };
    let z = _mm256_setzero_ps();
    let (mut a0, mut a1, mut a2, mut a3) = (z, z, z, z);
    let (mut b0, mut b1, mut b2, mut b3) = (z, z, z, z);
    let (mut c0, mut c1, mut c2, mut c3) = (z, z, z, z);
    // Input `$i` from here: one weight vector at a time under all the rows.
    macro_rules! input {
        ($i:literal) => {{
            let p = x.add($i);
            let xa = _mm256_broadcast_ss(&*p);
            let xb = if R > 1 { _mm256_broadcast_ss(&*p.add(xs)) } else { xa };
            let xc = if R > 2 { _mm256_broadcast_ss(&*p.add(2 * xs)) } else { xa };
            input!(@ w.add($i * STEP), xa, xb, xc, a0, b0, c0);
            input!(@ w.add($i * STEP + 8), xa, xb, xc, a1, b1, c1);
            input!(@ w.add($i * STEP + 16), xa, xb, xc, a2, b2, c2);
            input!(@ w.add($i * STEP + 24), xa, xb, xc, a3, b3, c3);
        }};
        (@ $w:expr, $xa:ident, $xb:ident, $xc:ident, $a:ident, $b:ident, $c:ident) => {
            let v = _mm256_loadu_ps($w);
            $a = _mm256_fmadd_ps($xa, v, $a);
            if R > 1 {
                $b = _mm256_fmadd_ps($xb, v, $b);
            }
            if R > 2 {
                $c = _mm256_fmadd_ps($xc, v, $c);
            }
        };
    }
    let fours = if R < ROWS { depth / 4 } else { 0 };
    // SAFETY: `depth` inputs are read, four and then one at a time, and the
    // pointers move on by what was read. A panel can start inside a row of
    // `STEP` floats, and then `w` ends past that row's end, which may be the end
    // of the allocation: it wraps, and is not read from there.
    unsafe {
        for _ in 0..fours {
            input!(0);
            input!(1);
            input!(2);
            input!(3);
            x = x.add(4);
            w = w.wrapping_add(4 * STEP);
        }
        for _ in 4 * fours..depth {
            input!(0);
            x = x.add(1);
            w = w.wrapping_add(STEP);
        }
    }
    // SAFETY: the `R` rows of 32 floats the caller promised.
    unsafe {
        for (r, sums) in [[a0, a1, a2, a3], [b0, b1, b2, b3], [c0, c1, c2, c3]].into_iter().enumerate().take(R) {
            for (i, s) in sums.into_iter().enumerate() {
                let d = dst.add(r * ds + 8 * i);
                _mm256_storeu_ps(d, if add { _mm256_add_ps(_mm256_loadu_ps(d), s) } else { s });
            }
        }
    }
}

/// One row by two panels: eight sums, as many as two multiply-adds a cycle with
/// a latency of four keep busy. One row alone would wait on its four.
///
/// # Safety
/// AVX2 and FMA; `depth` floats at `x`; 32 floats every `STEP` at `w` and `w2`,
/// `depth` times; 64 floats at `dst`, initialised if `add`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
#[allow(unsafe_code)]
unsafe fn row64<const STEP: usize>(
    depth: usize,
    mut x: *const f32,
    mut w: *const f32,
    mut w2: *const f32,
    dst: *mut f32,
    add: bool,
) {
    use std::arch::x86_64::{
        _mm256_add_ps, _mm256_broadcast_ss, _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_setzero_ps, _mm256_storeu_ps,
    };
    let z = _mm256_setzero_ps();
    let (mut a0, mut a1, mut a2, mut a3) = (z, z, z, z);
    let (mut b0, mut b1, mut b2, mut b3) = (z, z, z, z);
    macro_rules! input {
        ($i:literal) => {{
            let v = _mm256_broadcast_ss(&*x.add($i));
            let (p, q) = (w.add($i * STEP), w2.add($i * STEP));
            a0 = _mm256_fmadd_ps(v, _mm256_loadu_ps(p), a0);
            a1 = _mm256_fmadd_ps(v, _mm256_loadu_ps(p.add(8)), a1);
            a2 = _mm256_fmadd_ps(v, _mm256_loadu_ps(p.add(16)), a2);
            a3 = _mm256_fmadd_ps(v, _mm256_loadu_ps(p.add(24)), a3);
            b0 = _mm256_fmadd_ps(v, _mm256_loadu_ps(q), b0);
            b1 = _mm256_fmadd_ps(v, _mm256_loadu_ps(q.add(8)), b1);
            b2 = _mm256_fmadd_ps(v, _mm256_loadu_ps(q.add(16)), b2);
            b3 = _mm256_fmadd_ps(v, _mm256_loadu_ps(q.add(24)), b3);
        }};
    }
    // SAFETY: `depth` inputs are read, eight and then one at a time, and the
    // pointers move on by what was read. `w` and `w2` wrap as in [`tile`].
    unsafe {
        for _ in 0..depth / 8 {
            input!(0);
            input!(1);
            input!(2);
            input!(3);
            input!(4);
            input!(5);
            input!(6);
            input!(7);
            (x, w, w2) = (x.add(8), w.wrapping_add(8 * STEP), w2.wrapping_add(8 * STEP));
        }
        for _ in 0..depth % 8 {
            input!(0);
            (x, w, w2) = (x.add(1), w.wrapping_add(STEP), w2.wrapping_add(STEP));
        }
    }
    // SAFETY: the 64 floats the caller promised.
    unsafe {
        for (i, s) in [a0, a1, a2, a3, b0, b1, b2, b3].into_iter().enumerate() {
            let d = dst.add(8 * i);
            _mm256_storeu_ps(d, if add { _mm256_add_ps(_mm256_loadu_ps(d), s) } else { s });
        }
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;

    /// Floats in [-1, 1) that repeat nowhere near a panel.
    pub fn noise(n: usize, mut s: u32) -> Vec<f32> {
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                (s >> 8) as f32 / (1 << 23) as f32 - 1.0
            })
            .collect()
    }

    pub fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    /// `f` on a pool of so many threads. The global one may well have one, and
    /// then a test of sharing out would compare the serial path with itself.
    pub fn in_pool<R: Send>(threads: usize, f: impl FnOnce() -> R + Send) -> R {
        rayon::ThreadPoolBuilder::new().num_threads(threads).build().expect("a pool").install(f)
    }

    /// `x @ w^T` in f64, one element at a time, and the sum of its magnitudes.
    fn plain(x: &[f32], w: &[f32], ins: usize) -> Vec<(f64, f64)> {
        let dot = |a: &[f32], b: &[f32]| {
            a.iter().zip(b).fold((0.0, 0.0), |(s, m), (&a, &b)| {
                let p = f64::from(a) * f64::from(b);
                (s + p, m + p.abs())
            })
        };
        x.chunks(ins).flat_map(|x| w.chunks(ins).map(move |w| dot(x, w))).collect()
    }

    fn close(got: &[f32], want: &[(f64, f64)], what: &str) {
        assert_eq!(got.len(), want.len(), "{what}");
        for (i, (&g, &(w, size))) in got.iter().zip(want).enumerate() {
            assert!((f64::from(g) - w).abs() <= 1e-6 * (size + 1.0), "{what}, element {i}: {g} for {w}");
        }
    }

    #[test]
    fn panels_match_the_plain_product() {
        if !have_fma() {
            return;
        }
        // Depths around the unrolling and the cut, outputs around a panel and a
        // pair of them, every number of rows a tile can be left with.
        for ins in [1, 3, 4, 7, 8, 17, 191, 192, 193, 400] {
            for outs in [1, 31, 32, 33, 64, 95, 96, 100] {
                let w = noise(outs * ins, 7);
                let p = Panels::new(&w, outs, ins);
                for rows in [1, 2, 3, 4, 5, 7] {
                    let x = noise(rows * ins, 99);
                    let want = plain(&x, &w, ins);
                    let what = format!("{rows}x{ins} by {outs}");
                    close(&p.mul(&x), &want, &what);
                    let mut sum = vec![2.0; rows * outs];
                    p.mul_add(&x, &mut sum);
                    let plus: Vec<_> = want.iter().map(|&(v, m)| (v + 2.0, m + 2.0)).collect();
                    close(&sum, &plus, &format!("{what}, added"));
                }
            }
        }
    }

    #[test]
    fn some_outputs_are_that_part_of_the_product() {
        if !have_fma() {
            return;
        }
        let (rows, ins, outs) = (5, 40, 130);
        let (x, w) = (noise(rows * ins, 3), noise(outs * ins, 5));
        let p = Panels::new(&w, outs, ins);
        let whole = p.mul(&x);
        for (from, n) in [(0, 32), (32, 64), (96, 34), (128, 2)] {
            let want: Vec<f32> = whole.chunks(outs).flat_map(|r| r[from..from + n].to_vec()).collect();
            assert_eq!(p.mul_some(&x, from, n), want, "{from}+{n}");
        }
    }

    /// How far from the true sum `n` products and a start may end up in f32, if
    /// `size` is the sum of their magnitudes.
    ///
    /// Rounding moves a value by at most `u = 2^-24` of itself, and no term is
    /// rounded more than `n + 1` times, so the sum is off by at most
    /// `(1 + u)^(n + 1) - 1` of `size`, which is below `k / (1 - k)` for
    /// `k = (n + 1) * u`. One element at a time those are its product and at most
    /// `n` sums; fused, at most `n` steps and the start; in `c` cuts of `d` inputs,
    /// `d` steps and `c` sums, which are no more than `n + 1` either.
    fn bound(n: usize, size: f64) -> f64 {
        let k = (n + 1) as f64 * f64::from(f32::EPSILON) / 2.0;
        k / (1.0 - k) * size
    }

    #[test]
    fn a_product_with_strides_matches_the_plain_one() {
        if !have_fma() {
            return;
        }
        // Rows of 64 outputs, as attention reads its values: two panels side by
        // side, one input every 64 floats, and rows apart on both sides.
        let (xs, ds) = (230, 70);
        for (m, ins) in [(1, 9), (1, 200), (3, 200), (5, 193), (7, 64)] {
            let (x, w) = (noise(m * xs, 17), noise(ins * 64, 19));
            // Input `i` of row `r` by the weight that input `j` has for output `o`.
            let term = |r: usize, i: usize, j: usize, o: usize| f64::from(x[r * xs + i]) * f64::from(w[j * 64 + o]);
            // What the output should be, and how far off f32 may be. The sum in f64
            // is off by 2^-29 of that.
            let exact = |r: usize, o: usize, start: f64| {
                let terms = (0..ins).map(|i| term(r, i, i, o));
                let (sum, size) = terms.fold((start, start), |(s, m), p| (s + p, m + p.abs()));
                (sum, bound(ins, size))
            };
            for add in [false, true] {
                let mut out = [vec![0.5f32; m * ds], vec![0.5f32; m * ds]];
                let b = Block { panel: WIDE, ins, outs: 64, depth: depth(m, ins) };
                let [a, p] = &mut out;
                // SAFETY: the buffers were made for this shape; the features
                // were asked for above.
                #[allow(unsafe_code)]
                unsafe {
                    product::<64>(&b, m, x.as_ptr(), xs, w.as_ptr(), a.as_mut_ptr(), ds, add);
                    plain_product::<64>(&b, m, x.as_ptr(), xs, w.as_ptr(), p.as_mut_ptr(), ds, add);
                }
                for (who, out) in ["kernel", "oracle"].iter().zip(&out) {
                    for (r, row) in out.chunks(ds).enumerate() {
                        for (o, &got) in row[..64].iter().enumerate() {
                            let (want, off) = exact(r, o, if add { 0.5 } else { 0.0 });
                            assert!(
                                (f64::from(got) - want).abs() <= off,
                                "{who}, {m}x{ins}, add {add}, row {r}, {o}: {got} for {want}, give or take {off}"
                            );
                        }
                        assert!(row[64..].iter().all(|v| v.to_bits() == 0.5f32.to_bits()), "{who}: between the rows");
                    }
                }
            }
            // And a wrong kernel is further off than that. With any one input left
            // out, taken twice, or multiplied by the weights of the next, every vector
            // of outputs has one that is off by more than twice the bound, which
            // rounding cannot bring back inside it.
            for i in 0..ins {
                let next = (i + 1) % ins;
                for from in (0..64).step_by(8) {
                    let shows = |wrong: &dyn Fn(usize, usize) -> f64| {
                        (0..m).any(|r| (from..from + 8).any(|o| wrong(r, o).abs() > 2.0 * exact(r, o, 0.5).1))
                    };
                    let shifted = |r, o| term(r, i, next, o) - term(r, i, i, o);
                    assert!(shows(&|r, o| term(r, i, i, o)), "{m}x{ins}: input {i} dropped or repeated, at {from}");
                    assert!(shows(&shifted), "{m}x{ins}: input {i} shifted, at {from}");
                }
            }
        }
    }

    #[test]
    fn sharing_a_product_out_changes_no_bit() {
        if !have_fma() {
            return;
        }
        // Once by rows, and once a single row by outputs.
        for (rows, ins, outs) in [(163, 200, 96), (1, 700, 1000)] {
            let (x, w) = (noise(rows * ins, 11), noise(outs * ins, 13));
            let p = Panels::new(&w, outs, ins);
            assert!(rows * ins * outs >= SERIAL_BELOW, "{rows}x{ins} by {outs} is never shared out");
            let alone = in_pool(1, || p.mul(&x));
            for threads in [2, 5, 7] {
                let shared = in_pool(threads, || p.mul(&x));
                assert_eq!(bits(&shared), bits(&alone), "{rows}x{ins} by {outs}, {threads} threads");
            }
        }
    }
}
