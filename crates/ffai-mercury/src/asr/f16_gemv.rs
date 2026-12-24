//! # MEASURED AND REVERTED — this kernel LOSES
//!
//! **3/21 paired rounds, z = -3.3, ratio 0.946x.** Decoder 0.175 -> 0.200 s.
//! It is slower than candle's f32 path, and slower still than the candle f16
//! matmul it was written to beat (which measured 1.056x on the same harness).
//!
//! The reasoning above is sound and the kernel is correct; the arithmetic just
//! does not clear the overhead. Per call it marshals the activation out with
//! `to_vec1()` and builds a result `Tensor::from_vec` — the same glue that
//! cost ~12 ms/layer in the attention kernel until `CustomOp3` removed it —
//! and it pays rayon fork-join on as few as 384 output rows. At **2x** traffic
//! saving that overhead is not covered.
//!
//! The int8 kernel in [`super::vocab_int8`] has the SAME structure and DOES
//! win (1.093x) because it saves **4x**, which is enough to cover the same
//! glue. So the dividing line is not "hand kernel vs framework" — it is
//! whether the traffic saved exceeds the marshalling paid, and 2x does not.
//!
//! Retained, not deleted: routed through `CustomOp1` to read candle's storage
//! directly rather than copying, this becomes worth re-testing. That is the
//! change that took the attention kernel from losing to winning.

//! AVX2 + F16C GEMV: **f16 bytes, f32 arithmetic.**
//!
//! Storing the decoder's single-row weights as f16 (`QLinear::Half`) matched
//! the reference's precision and won 1.056x — but that was only about half the
//! traffic saving the precision makes available. Two costs ate the rest:
//!
//!   1. candle's f16 matmul runs below its f32 FLOP rate (421 vs 615 GFLOP/s
//!      measured on square shapes), so halving the bytes bought less than it
//!      should on a path that is not purely bandwidth-bound;
//!   2. the activation had to be converted to f16 on every call, and the
//!      result converted back.
//!
//! This kernel avoids both. `_mm256_cvtph_ps` widens 8 f16 weights to f32 in
//! one instruction as they stream, so the multiply-accumulate happens in f32
//! against an f32 activation that is never converted. We pay f16's memory
//! traffic and keep f32's arithmetic — strictly better than either arm above,
//! and the reason ggml stores f16 and computes f32 rather than doing f16 math.
//!
//! Contrast with the int8 kernel in [`super::vocab_int8`]: int8 halves the
//! traffic again (8.3 vs 16.5 MB/token) and measured faster still (1.093x),
//! but its error compounds through the residual stream and it failed the
//! corpus quality gate at 8.39 % WER. f16 keeps ~3 decimal digits.

// `_mm_loadu_si128` is the UNALIGNED load - the `u` is the whole point - so
// casting a *const u16 to *const __m128i for it is correct, not a latent
// misalignment. clippy cannot see the consumer.
#![allow(clippy::cast_ptr_alignment)]

use ffai_core::candle::{
    CpuStorage, CustomOp1, DType, Device, Layout, Result as CandleResult, Shape, Tensor,
};

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::{
    __m128i, _MM_FROUND_TO_NEAREST_INT, _mm_add_ps, _mm_add_ss, _mm_cvtss_f32, _mm_loadu_si128,
    _mm_movehl_ps, _mm_shuffle_ps, _mm_storeu_si128, _mm256_add_ps, _mm256_castps256_ps128,
    _mm256_cvtph_ps, _mm256_cvtps_ph, _mm256_extractf128_ps, _mm256_fmadd_ps, _mm256_loadu_ps,
    _mm256_setzero_ps,
};

/// `t.to_dtype(DType::F16)`, the same bits, eight elements at a time where the
/// CPU has F16C.
///
/// candle converts through `f16::from_f32`, which checks the CPU's features
/// and makes a call for every element: the larger part of building the
/// cross-attention cache once per window. Off x86-64 this is candle's
/// conversion; aarch64 without `fp16` has no baseline instruction for it.
pub fn to_f16(t: &Tensor) -> CandleResult<Tensor> {
    #[cfg(target_arch = "x86_64")]
    if have_f16c()
        && t.dtype() == DType::F32
        && t.is_contiguous()
        && matches!(t.device(), Device::Cpu)
    {
        let half = crate::buf::with_f32(t, |src| {
            crate::buf::filled_f16(src.len(), |dst| {
                // SAFETY: `have_f16c()` covers the kernel's features, and the
                // two slices are the same length. It writes every element.
                #[allow(unsafe_code)]
                unsafe {
                    narrow_f16c(src, dst);
                }
            })
        })?;
        return Tensor::from_vec(half, t.shape(), t.device());
    }
    t.to_dtype(DType::F16)
}

/// `dst[i] = f16::from_f32(src[i])`, rounding to nearest even as it does.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,f16c")]
#[allow(unsafe_code)]
// SAFETY: caller must ensure avx+f16c and `dst.len() == src.len()`.
unsafe fn narrow_f16c(src: &[f32], dst: &mut [half::f16]) {
    let whole = src.len() - src.len() % 8;
    // SAFETY: every load and store is of eight elements at `i + 8 <= whole`,
    // inside both slices. `f16` is `repr(transparent)` over `u16`.
    unsafe {
        let mut i = 0;
        while i < whole {
            let h =
                _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(_mm256_loadu_ps(src.as_ptr().add(i)));
            _mm_storeu_si128(dst.as_mut_ptr().add(i).cast::<__m128i>(), h);
            i += 8;
        }
    }
    for (d, &s) in dst[whole..].iter_mut().zip(&src[whole..]) {
        *d = half::f16::from_f32(s);
    }
}

/// f16 weights in (out, in) row-major — the layout `QLinear` already stores,
/// so no transpose is needed.
pub struct F16Gemv {
    // Arc because `apply_op1` requires a 'static op, so the op cannot borrow
    // the weights. A refcount bump per call, not a copy.
    w: std::sync::Arc<Vec<u16>>,
    out_dim: usize,
    in_dim: usize,
}

#[cfg(target_arch = "x86_64")]
fn have_f16c() -> bool {
    use std::sync::OnceLock;
    static OK: OnceLock<bool> = OnceLock::new();
    *OK.get_or_init(|| {
        is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
            && is_x86_feature_detected!("f16c")
    })
}

#[cfg(not(target_arch = "x86_64"))]
fn have_f16c() -> bool {
    false
}

impl F16Gemv {
    /// `weight` is (out, in). Returns `None` when this machine or shape is not
    /// one the kernel serves.
    pub fn new(weight: &Tensor) -> CandleResult<Option<Self>> {
        if !have_f16c() || !matches!(weight.device(), Device::Cpu) {
            return Ok(None);
        }
        let (out_dim, in_dim) = match weight.dims2() {
            Ok(d) => d,
            Err(_) => return Ok(None),
        };
        // The kernel steps 8 lanes; every Whisper dimension is a multiple of
        // 8, but do not assume it.
        if in_dim % 8 != 0 {
            return Ok(None);
        }
        let half = weight
            .to_dtype(DType::F16)?
            .flatten_all()?
            .to_vec1::<half::f16>()?;
        let w = std::sync::Arc::new(
            half.into_iter()
                .map(half::f16::to_bits)
                .collect::<Vec<u16>>(),
        );
        Ok(Some(Self { w, out_dim, in_dim }))
    }

    /// `x` is (1, in) f32 → (1, out) f32. The activation is never converted.
    ///
    /// Delivered as `CustomOp1` so the kernel reads candle's own storage —
    /// the first version copied the activation out with `to_vec1()` and
    /// rebuilt the result with `Tensor::from_vec` on every call.
    ///
    /// And SERIAL: at these shapes the per-call work is 4.6-18.4 us, while a
    /// rayon fork-join costs ~10-20 us. Parallelism was costing more than the
    /// arithmetic it split.
    pub fn forward(&self, x: &Tensor) -> CandleResult<Tensor> {
        x.apply_op1(F16GemvOp {
            w: self.w.clone(),
            in_dim: self.in_dim,
            out_dim: self.out_dim,
            bias: None,
            dims: None,
        })
    }

    /// The single-row projection as ONE op: bias added by the kernel as each
    /// output lands, and the result emitted at the caller's rank (`dims` with
    /// the last axis replaced by `out`), so the surrounding `reshape` pair and
    /// `broadcast_add` pass disappear. `x` must be contiguous with exactly
    /// `in` elements. Arithmetic is identical to `forward` + `broadcast_add`:
    /// the same f32 dot, then the same f32 add.
    pub fn forward_fused(
        &self,
        x: &Tensor,
        bias: Option<&std::sync::Arc<Vec<f32>>>,
        dims: &[usize],
    ) -> CandleResult<Tensor> {
        let mut out_dims = dims.to_vec();
        if let Some(last) = out_dims.last_mut() {
            *last = self.out_dim;
        }
        x.apply_op1(F16GemvOp {
            w: self.w.clone(),
            in_dim: self.in_dim,
            out_dim: self.out_dim,
            bias: bias.cloned(),
            dims: Some(out_dims),
        })
    }
}

struct F16GemvOp {
    w: std::sync::Arc<Vec<u16>>,
    in_dim: usize,
    out_dim: usize,
    /// Folded bias (`forward_fused`), or none.
    bias: Option<std::sync::Arc<Vec<f32>>>,
    /// Output shape override (`forward_fused`), or `(1, out)`.
    dims: Option<Vec<usize>>,
}

impl CustomOp1 for F16GemvOp {
    fn name(&self) -> &'static str {
        "f16-gemv"
    }

    fn cpu_fwd(&self, s: &CpuStorage, l: &Layout) -> CandleResult<(CpuStorage, Shape)> {
        let xf = match s {
            CpuStorage::F32(v) => v,
            _ => ffai_core::candle::bail!("f16-gemv: f32 activations only"),
        };
        if !l.is_contiguous() {
            ffai_core::candle::bail!("f16-gemv: contiguous only")
        }
        let (d, o) = (self.in_dim, self.out_dim);
        let x = &xf[l.start_offset()..l.start_offset() + d];
        let bias = self.bias.as_ref().map(|b| b.as_slice());
        if let Some(b) = bias
            && b.len() != o
        {
            ffai_core::candle::bail!("f16-gemv: bias has {} rows, weight {o}", b.len());
        }
        let mut out = vec![0f32; o];
        // SAFETY: avx2+fma+f16c - the op is only constructed when `have_f16c()` passes
        // (see the guard above), so this call cannot be reached on a CPU without them.
        unsafe {
            rows_f16(&self.w, x, bias, &mut out);
        }
        let shape = match &self.dims {
            Some(dims) => Shape::from_dims(dims),
            None => Shape::from_dims(&[1, o]),
        };
        Ok((CpuStorage::F32(out), shape))
    }
}

/// Every row of the product, bias added as it lands.
///
/// The loop over the rows lives in here, with the features of the kernel, so
/// that the kernel is part of it and not a call (and a `vzeroupper`) per row.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
fn rows_f16(w: &[u16], x: &[f32], bias: Option<&[f32]>, out: &mut [f32]) {
    let d = x.len();
    let rows = w.chunks_exact(d).zip(out);
    match bias {
        None => {
            for (row, slot) in rows {
                // SAFETY: `row` holds `d` weights; the features are this
                // function's own.
                *slot = unsafe { dot_f16(row.as_ptr(), x, d) };
            }
        }
        Some(bias) => {
            for ((row, slot), &b) in rows.zip(bias) {
                // SAFETY: as above.
                *slot = unsafe { dot_f16(row.as_ptr(), x, d) } + b;
            }
        }
    }
}

/// Widen f16 weights to f32 as they stream and accumulate in f32.
///
/// Two accumulator chains so the dependent adds overlap; the horizontal
/// reduction happens once per output row, amortized over `d` contractions.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
// SAFETY: caller must ensure avx2+fma+f16c, and that `w` points at `d` readable
// f16 values. `rows_f16` slices a single weight row for each call.
unsafe fn dot_f16(w: *const u16, x: &[f32], d: usize) -> f32 {
    unsafe {
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let xp = x.as_ptr();
        let mut k = 0;
        while k + 16 <= d {
            let w0 = _mm256_cvtph_ps(_mm_loadu_si128(w.add(k).cast::<__m128i>()));
            acc0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xp.add(k)), acc0);
            let w1 = _mm256_cvtph_ps(_mm_loadu_si128(w.add(k + 8).cast::<__m128i>()));
            acc1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xp.add(k + 8)), acc1);
            k += 16;
        }
        while k + 8 <= d {
            let w0 = _mm256_cvtph_ps(_mm_loadu_si128(w.add(k).cast::<__m128i>()));
            acc0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xp.add(k)), acc0);
            k += 8;
        }
        let acc = _mm256_add_ps(acc0, acc1);
        let s = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
        let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        let s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
        _mm_cvtss_f32(s)
    }
}

#[cfg(not(target_arch = "x86_64"))]
// SAFETY: non-x86 stub. It is `unsafe fn` only to match the signature of the
// x86 kernel it stands in for, and its body is `unreachable!` - the runtime
// feature check that guards every call site can never pass on this target,
// so there is no reachable code here to be unsound.
unsafe fn rows_f16(_w: &[u16], _x: &[f32], _bias: Option<&[f32]>, _out: &mut [f32]) {
    unreachable!("guarded by have_f16c()")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Must agree with an f32 matmul to f16's own precision.
    #[test]
    fn matches_f32_matmul() -> CandleResult<()> {
        let dev = Device::Cpu;
        let (out_dim, in_dim) = (1536usize, 384usize);
        let w = Tensor::randn(0f32, 1., (out_dim, in_dim), &dev)?;
        let x = Tensor::randn(0f32, 1., (1, in_dim), &dev)?;

        let Some(k) = F16Gemv::new(&w)? else {
            return Ok(());
        };
        let ours: Vec<f32> = k.forward(&x)?.flatten_all()?.to_vec1()?;
        let want: Vec<f32> = x.matmul(&w.t()?)?.flatten_all()?.to_vec1()?;

        let scale = want.iter().fold(0f32, |m, &v| m.max(v.abs()));
        let err = ours
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max)
            / scale;
        // f16 has ~11 bits of mantissa; over a 384-term sum this is the
        // expected band.
        assert!(err < 5e-3, "relative error {err:e} exceeds f16's band");
        Ok(())
    }

    /// The kernel written out: two chains of eight fused sums each, added up
    /// pairwise at the end, then the bias. Lengths with and without the odd
    /// block of eight.
    #[test]
    fn rows_match_scalar_bitwise() -> CandleResult<()> {
        let dev = Device::Cpu;
        for in_dim in [8usize, 16, 24, 384] {
            let out_dim = 13usize;
            let w = Tensor::randn(0f32, 1., (out_dim, in_dim), &dev)?;
            let x = Tensor::randn(0f32, 1., (1, in_dim), &dev)?;
            let bias: Vec<f32> = (0..out_dim).map(|i| (i as f32 * 0.7).sin()).collect();
            let Some(k) = F16Gemv::new(&w)? else {
                return Ok(());
            };
            let (xv, bias) = (
                x.flatten_all()?.to_vec1::<f32>()?,
                std::sync::Arc::new(bias),
            );
            let plain: Vec<f32> = k.forward(&x)?.flatten_all()?.to_vec1()?;
            let fused: Vec<f32> = k
                .forward_fused(&x, Some(&bias), &[1, 1, in_dim])?
                .flatten_all()?
                .to_vec1()?;
            for i in 0..out_dim {
                let row = &k.w[i * in_dim..(i + 1) * in_dim];
                let mut acc = [[0f32; 8]; 2];
                for (at, (&w, &x)) in row.iter().zip(&xv).enumerate() {
                    // The last block of eight alone goes to the first chain.
                    let chain = at / 8 % 2;
                    let sum = &mut acc[chain][at % 8];
                    *sum = half::f16::from_bits(w).to_f32().mul_add(x, *sum);
                }
                let eight: [f32; 8] = std::array::from_fn(|l| acc[0][l] + acc[1][l]);
                let four: [f32; 4] = std::array::from_fn(|l| eight[l] + eight[l + 4]);
                let want = (four[0] + four[2]) + (four[1] + four[3]);
                assert_eq!(plain[i].to_bits(), want.to_bits(), "{in_dim} row {i}");
                assert_eq!(fused[i].to_bits(), (want + bias[i]).to_bits());
            }
        }
        Ok(())
    }

    #[test]
    fn to_f16_matches_scalar() -> CandleResult<()> {
        // Every f16 as an f32, the midpoints between neighbours (ties to
        // even), the overflow edge, f32 subnormals, and an odd length.
        let mut x: Vec<f32> = Vec::new();
        for b in (0..=u16::MAX).step_by(7) {
            let (a, next) = (half::f16::from_bits(b), half::f16::from_bits(b | 1));
            if a.is_finite() && next.is_finite() {
                x.push(a.to_f32());
                x.push((a.to_f32() + next.to_f32()) * 0.5);
                x.push(a.to_f32() * 1.000_1);
            }
        }
        x.extend([65_519.9, 65_520.0, -1e30, 1e-42, -0.0, f32::INFINITY]);
        while x.len().is_multiple_of(8) {
            x.push(0.1);
        }
        let want: Vec<u16> = x
            .iter()
            .map(|&v| half::f16::from_f32(v).to_bits())
            .collect();
        let n = x.len();
        let t = Tensor::from_vec(x, (1, n), &Device::Cpu)?;
        let got: Vec<u16> = to_f16(&t)?
            .flatten_all()?
            .to_vec1::<half::f16>()?
            .into_iter()
            .map(half::f16::to_bits)
            .collect();
        assert_eq!(got, want);
        // A strided view takes candle's path.
        let s = Tensor::randn(0f32, 1., (9, 5), &Device::Cpu)?.t()?;
        let (a, b) = (to_f16(&s)?, s.to_dtype(DType::F16)?);
        assert_eq!(a.to_vec2::<half::f16>()?, b.to_vec2::<half::f16>()?);
        Ok(())
    }

    #[test]
    fn declines_shapes_it_cannot_serve() -> CandleResult<()> {
        let dev = Device::Cpu;
        let w = Tensor::randn(0f32, 1., (16usize, 12usize), &dev)?;
        assert!(F16Gemv::new(&w)?.is_none());
        Ok(())
    }
}
