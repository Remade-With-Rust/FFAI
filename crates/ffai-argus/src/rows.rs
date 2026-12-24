//! Row kernels of the two towers that `ffai_core::fastmath` has no form of.
//!
//! Each has its scalar twin there or beside it. An entry point asks once a row
//! whether AVX2 and FMA are present ([`crate::kern::have_fma`], a load and a
//! test), or takes the answer from the caller it is built into.

use ffai_core::fastmath;

/// `o[i] = silu(gate[i]) * up[i]`.
///
/// `fastmath::silu_mul_into` copies the gate into `o` and then walks `o` again in
/// place. The AVX2 row reads both inputs and writes the product, once, with the
/// same arithmetic and so the same bits. Without AVX2 and FMA the shared one
/// runs; it has no NEON form either.
pub(crate) fn silu_mul(o: &mut [f32], gate: &[f32], up: &[f32]) {
    assert!(o.len() == gate.len() && gate.len() == up.len(), "rows of different lengths");
    #[cfg(target_arch = "x86_64")]
    if crate::kern::have_fma() {
        // SAFETY: AVX2 and FMA are there, the lengths are equal.
        #[allow(unsafe_code)]
        unsafe {
            silu_mul_avx2(o, gate, up);
        }
        return;
    }
    fastmath::silu_mul_into(o, gate, up);
}

/// # Safety
/// AVX2 and FMA; three slices of one length.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(unsafe_code)]
unsafe fn silu_mul_avx2(o: &mut [f32], gate: &[f32], up: &[f32]) {
    use std::arch::x86_64::{
        _mm256_add_epi32, _mm256_add_ps, _mm256_castsi256_ps, _mm256_cvtps_epi32, _mm256_div_ps, _mm256_fmadd_ps,
        _mm256_loadu_ps, _mm256_max_ps, _mm256_min_ps, _mm256_mul_ps, _mm256_set1_epi32, _mm256_set1_ps,
        _mm256_slli_epi32, _mm256_storeu_ps, _mm256_sub_ps,
    };
    const L1: f32 = std::f32::consts::LN_2;
    const L2: f32 = L1 * L1 / 2.0;
    const L3: f32 = L1 * L1 * L1 / 6.0;
    const L4: f32 = L1 * L1 * L1 * L1 / 24.0;
    const L5: f32 = L1 * L1 * L1 * L1 * L1 / 120.0;
    // Adding this leaves a float's nearest whole number in its low bits.
    let magic = _mm256_set1_ps(12_582_912.0);
    let one = _mm256_set1_ps(1.0);
    let nlog2e = _mm256_set1_ps(-std::f32::consts::LOG2_E);
    let (lo, hi) = (_mm256_set1_ps(-125.0), _mm256_set1_ps(125.0));
    let (c1, c2, c3) = (_mm256_set1_ps(L1), _mm256_set1_ps(L2), _mm256_set1_ps(L3));
    let (c4, c5) = (_mm256_set1_ps(L4), _mm256_set1_ps(L5));
    let bias = _mm256_set1_epi32(127);
    let whole = o.len() / 8;
    for i in 0..whole {
        // SAFETY: `8 * i + 8 <= len` of all three.
        unsafe {
            let x = _mm256_loadu_ps(gate.as_ptr().add(8 * i));
            let u = _mm256_loadu_ps(up.as_ptr().add(8 * i));
            // `exp(-x)` as `2^(-x * log2(e))`: the whole part to the exponent,
            // the rest to a polynomial.
            let t = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(x, nlog2e), lo), hi);
            let r = _mm256_sub_ps(_mm256_add_ps(t, magic), magic);
            let f = _mm256_sub_ps(t, r);
            let p = _mm256_fmadd_ps(f, c5, c4);
            let p = _mm256_fmadd_ps(f, p, c3);
            let p = _mm256_fmadd_ps(f, p, c2);
            let p = _mm256_fmadd_ps(f, p, c1);
            let p = _mm256_fmadd_ps(f, p, one);
            let e = _mm256_slli_epi32::<23>(_mm256_add_epi32(_mm256_cvtps_epi32(r), bias));
            let e = _mm256_mul_ps(p, _mm256_castsi256_ps(e));
            let y = _mm256_div_ps(x, _mm256_add_ps(one, e));
            _mm256_storeu_ps(o.as_mut_ptr().add(8 * i), _mm256_mul_ps(y, u));
        }
    }
    for i in 8 * whole..o.len() {
        o[i] = fastmath::silu(gate[i]) * up[i];
    }
}

/// The two walks of a softmax row, `max` and `exp(x - max)` with its sum, with
/// their constants held for a whole block of rows.
///
/// `fastmath::row_kernels` hands both out as functions: two calls a row, each
/// with a dozen constants to load and eight lanes to add up through memory. For
/// a decode step's row of a couple of hundred keys that is a good part of it.
#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
pub(crate) struct Exp {
    log2e: Vector,
    magic: Vector,
    lo: Vector,
    c: [Vector; 6],
}

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::__m256 as Vector;

#[cfg(target_arch = "x86_64")]
impl Exp {
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    pub(crate) fn new() -> Self {
        use std::arch::x86_64::_mm256_set1_ps;
        const L: f32 = std::f32::consts::LN_2;
        Self {
            log2e: _mm256_set1_ps(std::f32::consts::LOG2_E),
            magic: _mm256_set1_ps(12_582_912.0),
            lo: _mm256_set1_ps(-125.0),
            c: [
                _mm256_set1_ps(1.0),
                _mm256_set1_ps(L),
                _mm256_set1_ps(L * L / 2.0),
                _mm256_set1_ps(L * L * L / 6.0),
                _mm256_set1_ps(L * L * L * L / 24.0),
                _mm256_set1_ps(L * L * L * L * L / 120.0),
            ],
        }
    }

    /// `exp(x - max(row))` in place; returns the sum. The same bits as the two
    /// functions of `row_kernels`.
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    #[allow(unsafe_code)]
    pub(crate) fn softmax_row(&self, row: &mut [f32]) -> f32 {
        use std::arch::x86_64::{
            _mm256_add_epi32, _mm256_add_ps, _mm256_castps256_ps128, _mm256_castsi256_ps, _mm256_cvtps_epi32,
            _mm256_extractf128_ps, _mm256_loadu_ps, _mm256_max_ps, _mm256_mul_ps, _mm256_set1_epi32,
            _mm256_set1_ps, _mm256_setzero_ps, _mm256_slli_epi32, _mm256_storeu_ps, _mm256_sub_ps, _mm_add_ss,
            _mm_cvtss_f32, _mm_hadd_ps, _mm_max_ps, _mm_max_ss, _mm_movehdup_ps, _mm_movehl_ps,
        };
        let (n, p) = (row.len(), row.as_mut_ptr());
        let whole = n / 8;
        let mut top = _mm256_set1_ps(f32::NEG_INFINITY);
        for i in 0..whole {
            // SAFETY: `8 * i + 8 <= n`.
            top = unsafe { _mm256_max_ps(top, _mm256_loadu_ps(p.add(8 * i))) };
        }
        let m = _mm_max_ps(_mm256_castps256_ps128(top), _mm256_extractf128_ps::<1>(top));
        let m = _mm_max_ps(m, _mm_movehl_ps(m, m));
        let mut max = _mm_cvtss_f32(_mm_max_ss(m, _mm_movehdup_ps(m)));
        for x in &row[8 * whole..] {
            max = max.max(*x);
        }

        let vmax = _mm256_set1_ps(max);
        let bias = _mm256_set1_epi32(127);
        let mut acc = _mm256_setzero_ps();
        for i in 0..whole {
            // SAFETY: as above.
            unsafe {
                let x = _mm256_loadu_ps(p.add(8 * i));
                // Only a lower clamp: no element is over the maximum.
                let t = _mm256_max_ps(_mm256_mul_ps(_mm256_sub_ps(x, vmax), self.log2e), self.lo);
                let r = _mm256_sub_ps(_mm256_add_ps(t, self.magic), self.magic);
                let f = _mm256_sub_ps(t, r);
                let y = self.poly(f);
                let e = _mm256_slli_epi32::<23>(_mm256_add_epi32(_mm256_cvtps_epi32(r), bias));
                let y = _mm256_mul_ps(y, _mm256_castsi256_ps(e));
                _mm256_storeu_ps(p.add(8 * i), y);
                acc = _mm256_add_ps(acc, y);
            }
        }
        // Neighbours, then pairs, then halves: the order the lanes were added
        // up in before.
        let h = _mm_hadd_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps::<1>(acc));
        let h = _mm_hadd_ps(h, h);
        let mut sum = _mm_cvtss_f32(_mm_add_ss(h, _mm_movehdup_ps(h)));
        for x in &mut row[8 * whole..] {
            *x = fastmath::exp(*x - max);
            sum += *x;
        }
        sum
    }

    /// `2^f` for `f` in `[-0.5, 0.5]`.
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn poly(&self, f: Vector) -> Vector {
        use std::arch::x86_64::_mm256_fmadd_ps;
        let c = &self.c;
        let y = _mm256_fmadd_ps(f, c[5], c[4]);
        let y = _mm256_fmadd_ps(f, y, c[3]);
        let y = _mm256_fmadd_ps(f, y, c[2]);
        let y = _mm256_fmadd_ps(f, y, c[1]);
        _mm256_fmadd_ps(f, y, c[0])
    }
}

/// The shared kernels, where [`crate::attn`] is built but never entered.
#[cfg(not(target_arch = "x86_64"))]
#[derive(Clone, Copy)]
pub(crate) struct Exp(fastmath::RowKernels);

#[cfg(not(target_arch = "x86_64"))]
impl Exp {
    pub(crate) fn new() -> Self {
        Self(fastmath::row_kernels())
    }

    pub(crate) fn softmax_row(&self, row: &mut [f32]) -> f32 {
        let max = (self.0.max)(row);
        (self.0.exp_sub_rowmax_sum)(row, max)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Activations over the range the towers see, and well past the clamp.
    fn activations(n: usize) -> Vec<f32> {
        let mut v: Vec<f32> = (0..n).map(|i| (i as f32 * 0.37).sin() * (i % 23) as f32).collect();
        for (x, edge) in v.iter_mut().zip([0.0, -0.0, 90.0, -90.0, 300.0, -300.0, 1e-6]) {
            *x = edge;
        }
        v
    }

    /// Scores as attention makes them, and rows with an element far below.
    fn scores(n: usize) -> Vec<f32> {
        (0..n).map(|i| if i % 41 == 40 { -400.0 } else { (i as f32 * 0.029).sin() * 40.0 }).collect()
    }

    #[test]
    fn softmax_rows_are_the_shared_ones() {
        if !crate::kern::have_fma() {
            return;
        }
        let rk = fastmath::row_kernels();
        for n in (1..70).chain([255, 1024, 1143]) {
            let (mut got, mut want) = (scores(n), scores(n));
            // SAFETY: AVX2 and FMA were asked for above.
            #[allow(unsafe_code)]
            let sum = unsafe { Exp::new().softmax_row(&mut got) };
            let max = (rk.max)(&want);
            assert_eq!(sum.to_bits(), (rk.exp_sub_rowmax_sum)(&mut want, max).to_bits(), "{n}: the sum");
            for (i, (a, b)) in got.iter().zip(&want).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "{n} long, element {i}: {a} for {b}");
            }
        }
    }

    #[test]
    fn silu_mul_is_the_shared_one_in_one_walk() {
        for n in [0, 1, 7, 8, 9, 64, 1536, 1541] {
            let (g, u) = (activations(n), activations(n + 11));
            let (mut got, mut want) = (vec![9f32; n], vec![0f32; n]);
            silu_mul(&mut got, &g, &u[11..]);
            fastmath::silu_mul_into(&mut want, &g, &u[11..]);
            for (i, (a, b)) in got.iter().zip(&want).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "{n} long, element {i}: {a} for {b}");
            }
        }
    }
}
