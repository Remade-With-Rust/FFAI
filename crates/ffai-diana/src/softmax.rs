//! Softmax over the last axis as ONE pass per row, for the attention scores.
//!
//! # Why (measured)
//!
//! `candle_nn::ops::softmax` is five tensor ops — `max_keepdim`,
//! `broadcast_sub`, `exp`, `sum_keepdim`, `broadcast_div` — each a fresh
//! allocation and a full traversal of the `(heads, n, n)` score matrix, with
//! candle's generic strided index arithmetic on the broadcasts. The
//! exponentials themselves are the irreducible part (`expf`, 15 instructions
//! each); the four extra traversals and four intermediates are not.
//!
//! # How close to candle
//!
//! Per row: `m = max`, `e_i = exp(x_i - m)`, `s = Σ e_i` in index order,
//! `y_i = e_i / s`. That is candle's composition: the same subtraction, the
//! same sequential f32 sum (this crate is built for the x86-64 baseline, where
//! candle's `vec_sum` is the plain in-order loop), the same division. The
//! exponential is not candle's: the default is the polynomial of
//! `ffai_core::fastmath`, a few 1e-6 relative from libm, so the result is
//! close and not equal. `FFAI_DIANA_SOFTMAX_LIBM=1` uses libm and then every
//! output bit matches; the test checks whichever arm is on.

use candle_core::{Result, Tensor};

/// `FFAI_DIANA_SOFTMAX_LIBM=1` keeps libm's `expf` in the softmax — the
/// bit-exact-to-candle arm, for A/B against the polynomial.
fn libm_exp() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("FFAI_DIANA_SOFTMAX_LIBM").is_ok_and(|v| v == "1"))
}

/// Divide a row by its sum, added in index order.
#[inline]
fn normalize(o: &mut [f32]) {
    let mut s = 0f32;
    for &d in o.iter() {
        s += d;
    }
    for d in o.iter_mut() {
        *d /= s;
    }
}

/// `out[i] = exp(row[i] - m)` with [`ffai_core::fastmath::exp`], eight lanes at
/// a time and to the same bits.
///
/// Every step is the scalar form's, in its order: separate multiplies and
/// adds, never a fused one, which would round once where the scalar rounds
/// twice. The rounding trick leaves the integer in the low mantissa bits of
/// `z`, where the scalar converts to an integer first. The rounding constant
/// carries 126 on top, so one shift makes those bits the exponent field of
/// `2^(n - 1)`, and the polynomial, its constants doubled, brings the factor
/// two back; doubling scales every step exactly. The clamp keeps `n` in
/// `-125..=125`, so the field is valid.
///
/// aarch64 and wasm32 keep the scalar loop, which vectorizes from source.
///
/// # Safety
///
/// The CPU has AVX2. The lengths are asserted.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(unsafe_code)]
unsafe fn exp_sub_row_avx2(row: &[f32], m: f32, out: &mut [f32]) {
    #[allow(clippy::wildcard_imports)]
    use std::arch::x86_64::*;
    // Derived as `fastmath` derives them, for the same bits.
    const L1: f32 = std::f32::consts::LN_2;
    const L2: f32 = L1 * L1 / 2.0;
    const L3: f32 = L1 * L1 * L1 / 6.0;
    const L4: f32 = L1 * L1 * L1 * L1 / 24.0;
    const L5: f32 = L1 * L1 * L1 * L1 * L1 / 120.0;
    const MAGIC: f32 = 12_582_912.0 + 126.0;

    let n = row.len();
    assert_eq!(n, out.len(), "softmax: row lengths differ");
    if n < 8 {
        for (d, &v) in out.iter_mut().zip(row) {
            *d = ffai_core::fastmath::exp(v - m);
        }
        return;
    }
    let mut step = |i: usize| {
        // SAFETY: every use has `i + 8 <= n`, the length of both slices.
        let x = unsafe { _mm256_loadu_ps(row.as_ptr().add(i)) };
        let t = _mm256_mul_ps(_mm256_sub_ps(x, _mm256_set1_ps(m)), _mm256_set1_ps(std::f32::consts::LOG2_E));
        // `t` second in both: a NaN passes through, as it does in `clamp`.
        let t = _mm256_min_ps(_mm256_set1_ps(125.0), _mm256_max_ps(_mm256_set1_ps(-125.0), t));
        let z = _mm256_add_ps(t, _mm256_set1_ps(MAGIC));
        let f = _mm256_sub_ps(t, _mm256_sub_ps(z, _mm256_set1_ps(MAGIC)));
        let mut p = _mm256_add_ps(_mm256_set1_ps(2.0 * L4), _mm256_mul_ps(f, _mm256_set1_ps(2.0 * L5)));
        p = _mm256_add_ps(_mm256_set1_ps(2.0 * L3), _mm256_mul_ps(f, p));
        p = _mm256_add_ps(_mm256_set1_ps(2.0 * L2), _mm256_mul_ps(f, p));
        p = _mm256_add_ps(_mm256_set1_ps(2.0 * L1), _mm256_mul_ps(f, p));
        p = _mm256_add_ps(_mm256_set1_ps(2.0), _mm256_mul_ps(f, p));
        let scale = _mm256_slli_epi32::<23>(_mm256_castps_si256(z));
        let y = _mm256_mul_ps(p, _mm256_castsi256_ps(scale));
        // SAFETY: as the load; `out` is borrowed mutably, so apart from `row`.
        unsafe { _mm256_storeu_ps(out.as_mut_ptr().add(i), y) };
    };
    let mut i = 0;
    while i + 8 <= n {
        step(i);
        i += 8;
    }
    if i < n {
        // The last eight again, from `row`: the overlap rewrites equal values.
        step(n - 8);
    }
}

/// The largest score of a row that is not empty; NaN only where the first
/// score is NaN, as nothing is greater than that.
fn row_max(row: &[f32]) -> f32 {
    let mut m = row[0];
    for &v in &row[1..] {
        m = if v > m { v } else { m };
    }
    m
}

/// [`row_max`] sixteen scores at a time, for rows of sixteen and more.
///
/// `_mm256_max_ps(v, m)` is `if v > m { v } else { m }`, NaN included. Every
/// lane starts at the first score, so a NaN there stays in all of them. Of two
/// zeros of different sign the result may be the other one; `v - m` then
/// differs in the sign of a zero at most, and `exp` gives 1 for both.
///
/// aarch64 and wasm32 use the scalar loop.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(unsafe_code)]
fn row_max_avx2(row: &[f32]) -> f32 {
    use std::arch::x86_64::{_mm256_loadu_ps, _mm256_max_ps, _mm256_set1_ps, _mm256_storeu_ps};

    let n = row.len();
    if n < 16 {
        return row_max(row);
    }
    let first = _mm256_set1_ps(row[0]);
    let (mut a, mut b) = (first, first);
    let mut take = |i: usize| {
        // SAFETY: every use has `i + 16 <= n`.
        let (v, w) = unsafe { (_mm256_loadu_ps(row.as_ptr().add(i)), _mm256_loadu_ps(row.as_ptr().add(i + 8))) };
        a = _mm256_max_ps(v, a);
        b = _mm256_max_ps(w, b);
    };
    let mut i = 0;
    while i + 16 <= n {
        take(i);
        i += 16;
    }
    if i < n {
        // The last sixteen again: a score counted twice changes no maximum.
        take(n - 16);
    }
    let mut lanes = [0f32; 8];
    // SAFETY: `lanes` is eight floats.
    unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), _mm256_max_ps(b, a)) };
    row_max(&lanes)
}

/// `softmax(x, D::Minus1)` for a contiguous f32 tensor of rank >= 1.
pub fn softmax_last(x: &Tensor) -> Result<Tensor> {
    let dims = x.dims();
    let n = *dims.last().unwrap_or(&0);
    if n == 0 {
        return candle_nn::ops::softmax(x, candle_core::D::Minus1);
    }
    let libm = libm_exp();
    #[cfg(target_arch = "x86_64")]
    let avx2 = !libm && crate::silu::avx2_enabled();
    crate::cpuop::SliceOp::new("ffai-softmax-last", move |xs, l| {
        // Four passes per row, like candle's four elementwise ops — because
        // the single-pass `push` form MEASURED SLOWER (+3.8 M Ir): the
        // subtract and the divide vectorize when they are their own loops
        // over a sized buffer, and `exp` is a libm call either way. What this
        // removes is the four intermediates and candle's strided-broadcast
        // index arithmetic, not the arithmetic.
        // SAFETY: `n` is the last dimension, so the rows cover the buffer, and
        // every arm below writes a whole row of `o` before it reads it.
        #[allow(unsafe_code)]
        let mut out = unsafe { crate::cpuop::uninit_f32(xs.len()) };
        for (row, o) in xs.chunks_exact(n).zip(out.chunks_exact_mut(n)) {
            #[cfg(target_arch = "x86_64")]
            if avx2 {
                // SAFETY: `avx2_enabled()` verified AVX2 at runtime.
                #[allow(unsafe_code)]
                unsafe {
                    exp_sub_row_avx2(row, row_max_avx2(row), o);
                }
                normalize(o);
                continue;
            }
            let m = row_max(row);
            for (d, &v) in o.iter_mut().zip(row) {
                *d = v - m;
            }
            if libm {
                for d in o.iter_mut() {
                    *d = d.exp();
                }
            } else {
                // The same range-reduced polynomial `SiLU` already runs on
                // every activation in this graph (`ffai_core::fastmath::exp`,
                // ~1e-7 relative), on the attention scores. This is the one
                // step in this module that CHANGES bits — priced against the
                // full-graph oracle (`tests/oracles.rs`), not assumed.
                for d in o.iter_mut() {
                    *d = ffai_core::fastmath::exp(*d);
                }
            }
            normalize(o);
        }
        Ok((out, l.shape().clone()))
    })
    .run(x)
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{Device, D};

    /// Every 257th `f32` bit pattern, special values, and every tail.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn exp_row_avx2_matches_scalar() {
        if !crate::silu_avx2::available() {
            return;
        }
        let check = |row: &[f32], m: f32| {
            let mut got = vec![0f32; row.len()];
            // SAFETY: AVX2 checked above.
            #[allow(unsafe_code)]
            unsafe {
                exp_sub_row_avx2(row, m, &mut got);
            }
            for (&v, &g) in row.iter().zip(&got) {
                let w = ffai_core::fastmath::exp(v - m);
                assert!(g.to_bits() == w.to_bits() || (g.is_nan() && w.is_nan()), "exp({v:e} - {m:e}): {g:e} vs {w:e}");
            }
        };
        let mut row = vec![0f32; 4096];
        let mut at = 0u64;
        while u32::try_from(at).is_ok() {
            for d in &mut row {
                *d = f32::from_bits((at & u64::from(u32::MAX)) as u32);
                at += 257;
            }
            check(&row, 0.0);
        }
        // Around the ties of the rounding.
        let ties: Vec<f32> = (-126..=126)
            .flat_map(|k| {
                let x = (k as f32 + 0.5) / std::f32::consts::LOG2_E;
                (0..17u32).map(move |ulp| f32::from_bits(x.to_bits() - 8 + ulp))
            })
            .collect();
        check(&ties, 0.0);
        // The range softmax sees: differences from the row's maximum.
        for len in (1..=40).chain([300, 1201]) {
            let row: Vec<f32> = (0..len).map(|i| ((i * 7919) % 2003) as f32 * 0.013 - 20.0).collect();
            check(&row, 6.02);
        }
        check(&[f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0, -0.0, 1.0, -1.0, 87.0, 88.5], 0.0);
    }

    /// Rows of every length modulo a vector, the maximum in every place, NaN
    /// in front and behind: the scalar rule, but for the sign of a zero.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn row_max_avx2_matches_scalar() {
        if !crate::silu_avx2::available() {
            return;
        }
        let check = |row: &[f32]| {
            // SAFETY: AVX2 checked above.
            #[allow(unsafe_code)]
            let got = unsafe { row_max_avx2(row) };
            let want = row_max(row);
            assert!(got == want || (got.is_nan() && want.is_nan()), "{row:?}: {got} vs {want}");
        };
        for n in (1..=50usize).chain([280, 1201]) {
            let mut row: Vec<f32> = (0..n).map(|i| ((i * 7919) % 2003) as f32 * 0.013 - 20.0).collect();
            check(&row);
            for at in 0..n {
                let was = row[at];
                for v in [40.0, f32::INFINITY, f32::NAN, f32::NEG_INFINITY, 0.0, -0.0] {
                    row[at] = v;
                    check(&row);
                }
                row[at] = was;
            }
        }
        check(&[f32::NEG_INFINITY; 20]);
        check(&[-0.0; 17]);
    }

    #[test]
    fn matches_candle_bit_for_bit() {
        let dev = Device::Cpu;
        for &(h, r, c) in &[(2usize, 280usize, 280usize), (1, 3, 5), (3, 1, 1), (1, 7, 33)] {
            let x = (Tensor::randn(0f32, 1.0, (1, h, r, c), &dev).unwrap() * 3.0).unwrap();
            let want = candle_nn::ops::softmax(&x, D::Minus1).unwrap();
            let got = softmax_last(&x).unwrap();
            if !libm_exp() {
                // Polynomial arm: tolerance, not bits — the oracle prices it.
                let (g, w) = (
                    got.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
                    want.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
                );
                let worst = g.iter().zip(&w).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                assert!(worst < 2e-6, "h={h} {r}x{c}: worst abs diff {worst:e}");
                continue;
            }
            assert_eq!(got.dims(), want.dims());
            let (g, w) = (
                got.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
                want.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
            );
            for (i, (a, b)) in g.iter().zip(&w).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "h={h} {r}x{c} element {i}: {a} vs {b}");
            }
        }
    }
}
