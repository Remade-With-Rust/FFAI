//! Layer norm over the last axis, eight rows at a time.
//!
//! candle's kernel sums each row (and its squares) into one f32, one element
//! after the other. A float sum may not be reordered, so that loop is scalar on
//! every CPU. Rows are independent, though: with eight rows turned into eight
//! lanes, each lane adds its own row in the original order, and the result is
//! the same bits.
//!
//! x86-64 with AVX2 only. Everywhere else (aarch64 and wasm32 included),
//! [`forward`] is candle's own `LayerNorm::forward`, which is also the oracle.

use candle_nn::{LayerNorm, Module};
use ffai_core::candle::{Result as CandleResult, Tensor};

/// `ln.forward(x)`, the same bits, for an f32 CPU tensor through the lanes and
/// for anything else through candle.
pub fn forward(ln: &LayerNorm, x: &Tensor) -> CandleResult<Tensor> {
    #[cfg(target_arch = "x86_64")]
    if let Some(y) = lanes(ln, x)? {
        return Ok(y);
    }
    ln.forward(x)
}

/// The AVX2 path, or `None` where it does not apply.
#[cfg(target_arch = "x86_64")]
fn lanes(ln: &LayerNorm, x: &Tensor) -> CandleResult<Option<Tensor>> {
    use crate::par::prelude::*;
    use ffai_core::candle::{DType, Device};

    let (Some(beta), Some(&d)) = (ln.bias(), x.dims().last()) else {
        return Ok(None);
    };
    let alpha = ln.weight();
    let served = is_x86_feature_detected!("avx2")
        && ln.remove_mean()
        && d > 0
        && matches!(x.device(), Device::Cpu)
        && alpha.dims() == [d]
        && beta.dims() == [d]
        && [x, alpha, beta]
            .iter()
            .all(|t| t.dtype() == DType::F32 && t.is_contiguous());
    if !served {
        return Ok(None);
    }
    // candle narrows its f64 epsilon the same way.
    #[allow(clippy::cast_possible_truncation)]
    let eps = ln.eps() as f32;
    let out = crate::buf::with_f32(alpha, |a| {
        crate::buf::with_f32(beta, |b| {
            crate::buf::with_f32(x, |src| {
                // `src` is whole rows, and `rows_avx2` writes every element of
                // every row it is given.
                crate::buf::filled_f32(src.len(), |dst| {
                    dst.par_chunks_mut(LANES * d)
                        .zip(src.par_chunks(LANES * d))
                        .for_each(|(o, s)| {
                            // SAFETY: avx2 was probed above; `o` and `s` are
                            // the same whole number of rows of `d`, and `a`
                            // and `b` hold `d` elements.
                            #[allow(unsafe_code)]
                            unsafe {
                                rows_avx2(s, o, a, b, eps);
                            }
                        });
                })
            })
        })
    })???;
    Tensor::from_vec(out, x.shape(), x.device()).map(Some)
}

/// Rows per pass.
#[cfg(target_arch = "x86_64")]
const LANES: usize = 8;

/// candle's second pass over a row: centre, scale, shift.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn write_row(src: &[f32], dst: &mut [f32], alpha: &[f32], beta: &[f32], mean: f32, inv: f32) {
    for ((o, &s), (&a, &b)) in dst.iter_mut().zip(src).zip(alpha.iter().zip(beta)) {
        *o = (s - mean) * inv * a + b;
    }
}

/// candle's arithmetic for one row, for the rows that do not fill eight lanes.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn one_row(src: &[f32], dst: &mut [f32], alpha: &[f32], beta: &[f32], eps: f32) {
    let (mut sum, mut sum2) = (0f32, 0f32);
    for &v in src {
        sum += v;
        sum2 += v * v;
    }
    let n = src.len() as f32;
    let mean = sum / n;
    // E[x^2] - E[x]^2. The square has a name because clippy takes `mean * mean`
    // beside `sum2 / n` for a slip.
    let mean_squared = mean * mean;
    let var = sum2 / n - mean_squared;
    write_row(src, dst, alpha, beta, mean, (var + eps).sqrt().recip());
}

/// Up to [`LANES`] rows of `alpha.len()` elements.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(unsafe_code, clippy::wildcard_imports)]
// SAFETY: caller must ensure avx2, that `src` and `dst` are the same whole
// number of rows (at most `LANES`) of `alpha.len()` elements, and that `beta`
// is as long as `alpha`.
unsafe fn rows_avx2(src: &[f32], dst: &mut [f32], alpha: &[f32], beta: &[f32], eps: f32) {
    use std::arch::x86_64::*;
    let d = alpha.len();
    if src.len() != LANES * d {
        for (s, o) in src.chunks_exact(d).zip(dst.chunks_exact_mut(d)) {
            one_row(s, o, alpha, beta, eps);
        }
        return;
    }
    let (mut mean, mut inv) = ([0f32; LANES], [0f32; LANES]);
    // SAFETY: `src` holds `LANES * d` floats (checked above); the block loop
    // reads eight at `r * d + c` with `r < LANES` and `c + 8 <= d`. The stores
    // are into arrays of eight.
    unsafe {
        let p = src.as_ptr();
        let (mut sum, mut sum2) = (_mm256_setzero_ps(), _mm256_setzero_ps());
        let mut add = |col: __m256| {
            sum = _mm256_add_ps(sum, col);
            sum2 = _mm256_add_ps(sum2, _mm256_mul_ps(col, col));
        };
        let mut c = 0;
        while c + 8 <= d {
            let row = |r: usize| _mm256_loadu_ps(p.add(r * d + c));
            // An 8 x 8 transpose: `col[i]` is element `c + i` of every row.
            let (r0, r1, r2, r3) = (row(0), row(1), row(2), row(3));
            let (r4, r5, r6, r7) = (row(4), row(5), row(6), row(7));
            let (t0, t1) = (_mm256_unpacklo_ps(r0, r1), _mm256_unpackhi_ps(r0, r1));
            let (t2, t3) = (_mm256_unpacklo_ps(r2, r3), _mm256_unpackhi_ps(r2, r3));
            let (t4, t5) = (_mm256_unpacklo_ps(r4, r5), _mm256_unpackhi_ps(r4, r5));
            let (t6, t7) = (_mm256_unpacklo_ps(r6, r7), _mm256_unpackhi_ps(r6, r7));
            let s0 = _mm256_shuffle_ps::<0x44>(t0, t2);
            let s1 = _mm256_shuffle_ps::<0xee>(t0, t2);
            let s2 = _mm256_shuffle_ps::<0x44>(t1, t3);
            let s3 = _mm256_shuffle_ps::<0xee>(t1, t3);
            let s4 = _mm256_shuffle_ps::<0x44>(t4, t6);
            let s5 = _mm256_shuffle_ps::<0xee>(t4, t6);
            let s6 = _mm256_shuffle_ps::<0x44>(t5, t7);
            let s7 = _mm256_shuffle_ps::<0xee>(t5, t7);
            add(_mm256_permute2f128_ps::<0x20>(s0, s4));
            add(_mm256_permute2f128_ps::<0x20>(s1, s5));
            add(_mm256_permute2f128_ps::<0x20>(s2, s6));
            add(_mm256_permute2f128_ps::<0x20>(s3, s7));
            add(_mm256_permute2f128_ps::<0x31>(s0, s4));
            add(_mm256_permute2f128_ps::<0x31>(s1, s5));
            add(_mm256_permute2f128_ps::<0x31>(s2, s6));
            add(_mm256_permute2f128_ps::<0x31>(s3, s7));
            c += 8;
        }
        while c < d {
            let at = |r: usize| src[r * d + c];
            add(_mm256_setr_ps(
                at(0),
                at(1),
                at(2),
                at(3),
                at(4),
                at(5),
                at(6),
                at(7),
            ));
            c += 1;
        }
        let n = _mm256_set1_ps(d as f32);
        let m = _mm256_div_ps(sum, n);
        let var = _mm256_sub_ps(_mm256_div_ps(sum2, n), _mm256_mul_ps(m, m));
        let std = _mm256_sqrt_ps(_mm256_add_ps(var, _mm256_set1_ps(eps)));
        _mm256_storeu_ps(mean.as_mut_ptr(), m);
        _mm256_storeu_ps(inv.as_mut_ptr(), _mm256_div_ps(_mm256_set1_ps(1.0), std));
    }
    for (r, (s, o)) in src.chunks_exact(d).zip(dst.chunks_exact_mut(d)).enumerate() {
        write_row(s, o, alpha, beta, mean[r], inv[r]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ffai_core::candle::Device;

    #[test]
    fn lanes_match_candle_bitwise() -> CandleResult<()> {
        let dev = Device::Cpu;
        let bits = |t: &Tensor| -> CandleResult<Vec<u32>> {
            Ok(t.flatten_all()?
                .to_vec1::<f32>()?
                .into_iter()
                .map(f32::to_bits)
                .collect())
        };
        // Widths with and without a tail of columns, row counts with and
        // without a tail of rows.
        for (rows, d) in [(16usize, 384usize), (99, 768), (9, 13), (3, 512), (8, 8)] {
            let ln = LayerNorm::new(
                Tensor::randn(1f32, 0.2, d, &dev)?,
                Tensor::randn(0f32, 0.2, d, &dev)?,
                1e-5,
            );
            let x = Tensor::randn(0.3f32, 2.0, (1, rows, d), &dev)?;
            let (got, want) = (forward(&ln, &x)?, ln.forward(&x)?);
            assert_eq!(got.dims(), want.dims());
            assert_eq!(bits(&got)?, bits(&want)?, "{rows} x {d}");
            // A constant row has a variance of zero, or a hair to either side.
            let flat = (Tensor::ones((1, rows, d), x.dtype(), &dev)? * 0.1)?;
            assert_eq!(bits(&forward(&ln, &flat)?)?, bits(&ln.forward(&flat)?)?);
            // A strided view goes to candle and still comes out right.
            let turned = Tensor::randn(0f32, 1.0, (1, d, rows), &dev)?.transpose(1, 2)?;
            assert_eq!(bits(&forward(&ln, &turned)?)?, bits(&ln.forward(&turned)?)?);
        }
        Ok(())
    }
}
