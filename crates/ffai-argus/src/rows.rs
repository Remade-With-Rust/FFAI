//! Row kernels of the two towers that `ffai_core::fastmath` has no form of.
//!
//! Each has its scalar twin there or beside it. An entry point asks once a row
//! whether AVX2 and FMA are present ([`crate::kern::have_fma`], a load and a
//! test), or takes the answer from the caller it is built into.

use ffai_core::fastmath;

/// `o[i] = silu(gate[i]) * up[i]`.
///
/// One walk over the three rows, where `fastmath::silu_mul_into` copies the gate
/// into `o` and then walks `o` again. Without AVX2 and FMA the shared one runs; it
/// has no NEON form either.
pub fn silu_mul(o: &mut [f32], gate: &[f32], up: &[f32]) {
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

/// `o[i] = gelu_tanh(x[i] + bias[i])`, and `fastmath::gelu_tanh_bias_into` without
/// AVX2 and FMA.
pub fn gelu_plus(o: &mut [f32], x: &[f32], bias: &[f32]) {
    assert!(o.len() == x.len() && x.len() == bias.len(), "rows of different lengths");
    #[cfg(target_arch = "x86_64")]
    if crate::kern::have_fma() {
        // SAFETY: AVX2 and FMA are there, the lengths are equal.
        #[allow(unsafe_code)]
        unsafe {
            gelu_plus_avx2(o, x, bias);
        }
        return;
    }
    fastmath::gelu_tanh_bias_into(o, x, bias);
}

/// `silu(x) = x / (1 + 2^(-x * log2(e)))`.
///
/// # Safety
/// AVX2 and FMA; three slices of one length.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(unsafe_code)]
unsafe fn silu_mul_avx2(o: &mut [f32], gate: &[f32], up: &[f32]) {
    use std::arch::x86_64::{_mm256_loadu_ps, _mm256_mul_ps, _mm256_set1_ps, _mm256_storeu_ps};
    let exp = Exp::new();
    let hi = _mm256_set1_ps(125.0);
    let by = _mm256_set1_ps(-std::f32::consts::LOG2_E);
    macro_rules! vector {
        ($i:expr) => {
            let x = _mm256_loadu_ps(gate.as_ptr().add(8 * $i));
            let y = exp.gated(x, _mm256_mul_ps(x, by), hi);
            let y = _mm256_mul_ps(y, _mm256_loadu_ps(up.as_ptr().add(8 * $i)));
            _mm256_storeu_ps(o.as_mut_ptr().add(8 * $i), y);
        };
    }
    let whole = o.len() / 8;
    // SAFETY: vectors `[0, whole)` of all three.
    unsafe {
        for i in 0..whole / 2 {
            vector!(2 * i);
            vector!(2 * i + 1);
        }
        if whole % 2 == 1 {
            vector!(whole - 1);
        }
    }
    for i in 8 * whole..o.len() {
        o[i] = fastmath::silu(gate[i]) * up[i];
    }
}

/// `gelu(x) = x / (1 + exp(-2 z))`, `z = sqrt(2/pi) * x * (1 + 0.044715 x^2)`. The
/// constant factors are folded into the two of `x * (a + b x^2)`.
///
/// # Safety
/// AVX2 and FMA; three slices of one length.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(unsafe_code)]
unsafe fn gelu_plus_avx2(o: &mut [f32], x: &[f32], bias: &[f32]) {
    use std::arch::x86_64::{
        _mm256_add_ps, _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_mul_ps, _mm256_set1_ps, _mm256_storeu_ps,
    };
    const A: f32 = -2.0 * std::f32::consts::LOG2_E * 0.797_884_6;
    let exp = Exp::new();
    let hi = _mm256_set1_ps(125.0);
    let (a, b) = (_mm256_set1_ps(A), _mm256_set1_ps(A * 0.044_715));
    macro_rules! vector {
        ($i:expr) => {
            let v = _mm256_add_ps(_mm256_loadu_ps(x.as_ptr().add(8 * $i)), _mm256_loadu_ps(bias.as_ptr().add(8 * $i)));
            let t = _mm256_mul_ps(v, _mm256_fmadd_ps(_mm256_mul_ps(v, v), b, a));
            _mm256_storeu_ps(o.as_mut_ptr().add(8 * $i), exp.gated(v, t, hi));
        };
    }
    let whole = o.len() / 8;
    // SAFETY: vectors `[0, whole)` of all three.
    unsafe {
        for i in 0..whole / 2 {
            vector!(2 * i);
            vector!(2 * i + 1);
        }
        if whole % 2 == 1 {
            vector!(whole - 1);
        }
    }
    for i in 8 * whole..o.len() {
        o[i] = fastmath::gelu_tanh(x[i] + bias[i]);
    }
}

/// `2^t` and its constants, and the two walks of a softmax row, `max` and
/// `exp(x - max)` with its sum, for a whole block of rows.
///
/// `fastmath::row_kernels` hands both out as functions: two calls a row, each
/// with a dozen constants to load, eight lanes to add up through memory, and the
/// row's last few elements one at a time.
#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
pub struct Exp {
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

    /// `exp(x - max)` in place for the first `live` floats of `row`, `max` their
    /// maximum; returns the sum. `row` is whole vectors: what the last one holds
    /// past `live` becomes zero.
    ///
    /// `(x - max) * log2(e)` is one fused step, and its whole part reaches the
    /// exponent from the low bits of `t + magic`: no conversion, no bias, no
    /// second multiply ([`Exp::two_to`]).
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    #[allow(unsafe_code)]
    pub(crate) fn softmax_row(&self, row: &mut [f32], live: usize) -> f32 {
        use std::arch::x86_64::{
            _mm256_add_ps, _mm256_and_ps, _mm256_blendv_ps, _mm256_castps256_ps128, _mm256_castsi256_ps,
            _mm256_extractf128_ps, _mm256_fmsub_ps, _mm256_loadu_ps, _mm256_loadu_si256, _mm256_max_ps, _mm256_mul_ps,
            _mm256_set1_ps, _mm256_setzero_ps, _mm256_storeu_ps, _mm_add_ss, _mm_cvtss_f32, _mm_hadd_ps, _mm_max_ps, _mm_max_ss,
            _mm_movehdup_ps, _mm_movehl_ps,
        };
        const LANES: [i32; 16] = [-1, -1, -1, -1, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0];
        assert!(row.len() == live.next_multiple_of(8), "a row of {live} in {}", row.len());
        let p = row.as_mut_ptr();
        let (whole, left) = (live / 8, live % 8);
        // SAFETY: eight lanes from `8 - left` on, below 16.
        let lanes = unsafe { _mm256_castsi256_ps(_mm256_loadu_si256(LANES.as_ptr().add(8 - left).cast())) };
        let floor = _mm256_set1_ps(f32::NEG_INFINITY);
        // Four maxima side by side: one would wait on itself at every vector.
        let (mut top, mut b, mut c, mut d) = (floor, floor, floor, floor);
        // SAFETY: vectors `[0, whole)`.
        unsafe {
            for i in 0..whole / 8 {
                let at = p.add(64 * i);
                top = _mm256_max_ps(top, _mm256_loadu_ps(at));
                b = _mm256_max_ps(b, _mm256_loadu_ps(at.add(8)));
                c = _mm256_max_ps(c, _mm256_loadu_ps(at.add(16)));
                d = _mm256_max_ps(d, _mm256_loadu_ps(at.add(24)));
                top = _mm256_max_ps(top, _mm256_loadu_ps(at.add(32)));
                b = _mm256_max_ps(b, _mm256_loadu_ps(at.add(40)));
                c = _mm256_max_ps(c, _mm256_loadu_ps(at.add(48)));
                d = _mm256_max_ps(d, _mm256_loadu_ps(at.add(56)));
            }
            for i in whole / 8 * 8..whole {
                top = _mm256_max_ps(top, _mm256_loadu_ps(p.add(8 * i)));
            }
        }
        top = _mm256_max_ps(_mm256_max_ps(top, b), _mm256_max_ps(c, d));
        if left > 0 {
            // SAFETY: the last vector of `row`.
            top = unsafe { _mm256_max_ps(top, _mm256_blendv_ps(floor, _mm256_loadu_ps(p.add(8 * whole)), lanes)) };
        }
        let m = _mm_max_ps(_mm256_castps256_ps128(top), _mm256_extractf128_ps::<1>(top));
        let m = _mm_max_ps(m, _mm_movehl_ps(m, m));
        let max = _mm256_set1_ps(_mm_cvtss_f32(_mm_max_ss(m, _mm_movehdup_ps(m))));

        // Rounded once for the whole row: a factor common to it, which the
        // division by the sum takes out again.
        let max = _mm256_mul_ps(max, self.log2e);
        // Only a lower clamp: no element is over the maximum.
        let exp = |x: Vector| self.two_to(_mm256_max_ps(_mm256_fmsub_ps(x, self.log2e, max), self.lo));
        let mut acc = _mm256_setzero_ps();
        macro_rules! vector {
            ($i:expr) => {
                let at = p.add(8 * $i);
                let y = exp(_mm256_loadu_ps(at));
                _mm256_storeu_ps(at, y);
                acc = _mm256_add_ps(acc, y);
            };
        }
        // SAFETY: vectors `[0, whole)`, and the last one of `row`.
        unsafe {
            for i in 0..whole / 4 {
                vector!(4 * i);
                vector!(4 * i + 1);
                vector!(4 * i + 2);
                vector!(4 * i + 3);
            }
            for i in whole / 4 * 4..whole {
                vector!(i);
            }
            if left > 0 {
                let at = p.add(8 * whole);
                let y = _mm256_and_ps(exp(_mm256_loadu_ps(at)), lanes);
                _mm256_storeu_ps(at, y);
                acc = _mm256_add_ps(acc, y);
            }
        }
        let h = _mm_hadd_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps::<1>(acc));
        let h = _mm_hadd_ps(h, h);
        _mm_cvtss_f32(_mm_add_ss(h, _mm_movehdup_ps(h)))
    }

    /// `x / (1 + 2^t)`: SiLU and GELU, whichever `t` it is. `hi` is 125.
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn gated(&self, x: Vector, t: Vector, hi: Vector) -> Vector {
        use std::arch::x86_64::{_mm256_add_ps, _mm256_div_ps, _mm256_max_ps, _mm256_min_ps};
        let e = self.two_to(_mm256_min_ps(_mm256_max_ps(t, self.lo), hi));
        _mm256_div_ps(x, _mm256_add_ps(self.c[0], e))
    }

    /// `2^t` for `t` in `[-125, 125]`.
    ///
    /// The whole part reaches the exponent from the low bits of `t + magic`: no
    /// conversion, no bias, no second multiply. Adding `n << 23` to the bits of
    /// the polynomial is the multiply by `2^n`, whose result is in range: the
    /// polynomial is between 0.7 and 1.42.
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn two_to(&self, t: Vector) -> Vector {
        use std::arch::x86_64::{
            _mm256_add_epi32, _mm256_add_ps, _mm256_castps_si256, _mm256_castsi256_ps, _mm256_slli_epi32, _mm256_sub_ps,
        };
        let whole = _mm256_add_ps(t, self.magic);
        let y = self.poly(_mm256_sub_ps(t, _mm256_sub_ps(whole, self.magic)));
        let n = _mm256_slli_epi32::<23>(_mm256_castps_si256(whole));
        _mm256_castsi256_ps(_mm256_add_epi32(_mm256_castps_si256(y), n))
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
pub struct Exp(fastmath::RowKernels);

#[cfg(not(target_arch = "x86_64"))]
impl Exp {
    pub(crate) fn new() -> Self {
        Self(fastmath::row_kernels())
    }

    pub(crate) fn softmax_row(&self, row: &mut [f32], live: usize) -> f32 {
        let (row, past) = row.split_at_mut(live);
        past.fill(0.0);
        let max = (self.0.max)(row);
        (self.0.exp_sub_rowmax_sum)(row, max)
    }
}

/// [`crate::text::rms_row`] with AVX2 and FMA: `o = i / sqrt(mean(i^2) + eps) * w`.
///
/// Four sums of squares, a fused step each, where the scalar row keeps one of
/// eight lanes and multiplies and adds apart. The sums associate differently, so
/// this is float-close to the scalar row and not bit-identical. aarch64 and
/// wasm32 keep the scalar row, whose lanes their compilers widen.
///
/// # Safety
/// AVX2 and FMA; three slices of one length.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(unsafe_code)]
pub unsafe fn rms(o: &mut [f32], i: &[f32], w: &[f32], eps: f64) {
    use std::arch::x86_64::{_mm256_fmadd_ps, _mm256_loadu_ps};
    let n = i.len();
    assert!(o.len() == n && w.len() == n, "rows of different lengths");
    let mut acc = [std::arch::x86_64::_mm256_setzero_ps(); 4];
    for b in 0..n / 32 {
        for (l, acc) in acc.iter_mut().enumerate() {
            // SAFETY: `32 * b + 32 <= n`.
            let x = unsafe { _mm256_loadu_ps(i.as_ptr().add(32 * b + 8 * l)) };
            *acc = _mm256_fmadd_ps(x, x, *acc);
        }
    }
    let tail: f32 = i[n / 32 * 32..].iter().map(|x| x * x).sum();
    let scale = rms_scale(add_up(acc) + tail, n, eps);
    // SAFETY: the lengths are equal.
    unsafe {
        scale_row(o, i, w, scale);
    }
}

/// `s = x + y` and `o = rms(s)`, the squares added up as the sums are written.
///
/// # Safety
/// AVX2 and FMA; five slices of one length.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(unsafe_code)]
pub unsafe fn add_rms(s: &mut [f32], o: &mut [f32], x: &[f32], y: &[f32], w: &[f32], eps: f64) {
    use std::arch::x86_64::{_mm256_add_ps, _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_storeu_ps};
    let n = s.len();
    assert!(o.len() == n && x.len() == n && y.len() == n && w.len() == n, "rows of different lengths");
    let mut acc = [std::arch::x86_64::_mm256_setzero_ps(); 4];
    for b in 0..n / 32 {
        for (l, acc) in acc.iter_mut().enumerate() {
            let at = 32 * b + 8 * l;
            // SAFETY: `32 * b + 32 <= n`.
            unsafe {
                let v = _mm256_add_ps(_mm256_loadu_ps(x.as_ptr().add(at)), _mm256_loadu_ps(y.as_ptr().add(at)));
                _mm256_storeu_ps(s.as_mut_ptr().add(at), v);
                *acc = _mm256_fmadd_ps(v, v, *acc);
            }
        }
    }
    let mut tail = 0f32;
    for i in n / 32 * 32..n {
        s[i] = x[i] + y[i];
        tail += s[i] * s[i];
    }
    let scale = rms_scale(add_up(acc) + tail, n, eps);
    // SAFETY: the lengths are equal.
    unsafe {
        scale_row(o, s, w, scale);
    }
}

/// `1 / sqrt(sum / n + eps)`, the way the scalar row works it out.
#[cfg(target_arch = "x86_64")]
fn rms_scale(sum: f32, n: usize, eps: f64) -> f32 {
    (1.0 / (f64::from(sum) / n as f64 + eps).sqrt()) as f32
}

/// The sum of 32 lanes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
fn add_up(acc: [Vector; 4]) -> f32 {
    use std::arch::x86_64::{
        _mm_add_ps, _mm_add_ss, _mm_cvtss_f32, _mm_movehdup_ps, _mm_movehl_ps, _mm256_add_ps, _mm256_castps256_ps128,
        _mm256_extractf128_ps,
    };
    let v = _mm256_add_ps(_mm256_add_ps(acc[0], acc[1]), _mm256_add_ps(acc[2], acc[3]));
    let h = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
    let h = _mm_add_ps(h, _mm_movehl_ps(h, h));
    _mm_cvtss_f32(_mm_add_ss(h, _mm_movehdup_ps(h)))
}

/// `o = i * scale * w`.
///
/// # Safety
/// AVX2; three slices of one length.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
#[allow(unsafe_code)]
unsafe fn scale_row(o: &mut [f32], i: &[f32], w: &[f32], scale: f32) {
    use std::arch::x86_64::{_mm256_loadu_ps, _mm256_mul_ps, _mm256_set1_ps, _mm256_storeu_ps};
    let n = o.len();
    let by = _mm256_set1_ps(scale);
    for b in 0..n / 32 {
        for l in 0..4 {
            let at = 32 * b + 8 * l;
            // SAFETY: `32 * b + 32 <= n`, the length of all three.
            unsafe {
                let v = _mm256_mul_ps(_mm256_loadu_ps(i.as_ptr().add(at)), by);
                _mm256_storeu_ps(o.as_mut_ptr().add(at), _mm256_mul_ps(v, _mm256_loadu_ps(w.as_ptr().add(at))));
            }
        }
    }
    for j in n / 32 * 32..n {
        o[j] = i[j] * scale * w[j];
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
    fn softmax_rows_match_the_scalar_ones() {
        if cfg!(target_arch = "x86_64") && !crate::kern::have_fma() {
            return;
        }
        for n in (1..70).chain([255, 1024, 1143]) {
            let x = scores(n);
            let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let want: Vec<f32> = x.iter().map(|x| fastmath::exp(x - max)).collect();
            // Past the row, a score that would be the largest.
            let mut got = x;
            got.resize(n.next_multiple_of(8), 1e3);
            // SAFETY: AVX2 and FMA were asked for above. Elsewhere it is a safe function.
            #[allow(unsafe_code, unused_unsafe)]
            let sum = unsafe { Exp::new().softmax_row(&mut got, n) };
            assert!(got[n..].iter().all(|&x| x == 0.0), "{n}: zeros after the row");
            // As the caller uses them: divided by the row's sum.
            let total: f64 = want.iter().map(|&x| f64::from(x)).sum();
            for (i, (&a, &b)) in got.iter().zip(&want).enumerate() {
                let (a, b) = (f64::from(a) / f64::from(sum), f64::from(b) / total);
                // The scores go to 40, whose last bit is 4e-6.
                assert!((a - b).abs() <= 2e-5 * b, "{n} long, element {i}: {a} for {b}");
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn rms_rows_match_the_scalar_ones() {
        if !crate::kern::have_fma() {
            return;
        }
        for n in [1, 8, 31, 32, 33, 576, 581] {
            let (x, y, w) = (activations(n), activations(n + 5), activations(n + 9));
            let (y, w) = (&y[5..], &w[9..]);
            let close = |got: &[f32], want: &[f32], what: &str| {
                for (i, (a, b)) in got.iter().zip(want).enumerate() {
                    assert!((a - b).abs() <= 2e-6 * b.abs(), "{what}, {n} long, element {i}: {a} for {b}");
                }
            };
            let (mut got, mut want) = (vec![9f32; n], vec![0f32; n]);
            crate::text::rms_row(&mut want, &x, w, 1e-5);
            // SAFETY: AVX2 and FMA were asked for above; the lengths are equal.
            #[allow(unsafe_code)]
            unsafe {
                rms(&mut got, &x, w, 1e-5);
            }
            close(&got, &want, "rms");
            let (mut s, mut plain) = (vec![9f32; n], vec![0f32; n]);
            crate::text::add_rms_row(&mut plain, &mut want, &x, y, w, 1e-5);
            // SAFETY: as above.
            #[allow(unsafe_code)]
            unsafe {
                add_rms(&mut s, &mut got, &x, y, w, 1e-5);
            }
            assert_eq!(s, plain, "{n} long: the sum itself is exact");
            close(&got, &want, "add_rms");
        }
    }

    #[test]
    fn silu_and_gelu_match_the_scalar_ones() {
        for n in [0, 1, 7, 8, 9, 64, 1536, 1541, 3072] {
            let (x, y) = (activations(n), activations(n + 11));
            let y = &y[11..];
            // Far below zero both are near zero, where only the size of the
            // input says what is close.
            let close = |got: f32, want: f32, x: f32, what: &str| {
                let far = 8e-6 * want.abs().max(1e-3 * x.abs());
                assert!((got - want).abs() <= far, "{what}, {n} long, at {x}: {got} for {want}");
            };
            let mut o = vec![9f32; n];
            silu_mul(&mut o, &x, y);
            for ((&o, &x), &y) in o.iter().zip(&x).zip(y) {
                close(o, fastmath::silu(x) * y, x * y, "silu");
            }
            // A bias of the size the tower has.
            let bias: Vec<f32> = y.iter().map(|y| y * 0.05).collect();
            gelu_plus(&mut o, &x, &bias);
            for ((&o, &x), &b) in o.iter().zip(&x).zip(&bias) {
                close(o, fastmath::gelu_tanh(x + b), x + b, "gelu");
            }
        }
    }
}
