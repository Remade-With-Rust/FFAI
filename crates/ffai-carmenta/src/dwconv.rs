//! Depthwise convolution, because candle's CPU backend has none.
//!
//! # Why this exists
//!
//! `Tensor::conv2d` with `groups > 1` does `chunk(groups, 1)`, one
//! `conv2d_single_group` per group, then `cat` (candle-core 0.11
//! `conv.rs:262`). A depthwise layer has `groups == channels`, so SVTR's
//! 480-channel depthwise runs **480 separate single-channel convolutions**,
//! each through the full im2col machinery, plus 480 allocations and a 480-way
//! concatenation. ffai-diana measured the same mechanism at 72.9x slower per
//! FLOP than the dense convolution beside it (`ffai-diana/src/dwconv.rs`).
//!
//! SVTR has 14 depthwise layers per forward and runs one forward per text
//! line; PdfCraft measured recognition at ~300 ms a line, 97 % of the page.
//!
//! # What this does instead
//!
//! A direct stencil, parallel over `(batch, channel)` planes. On AVX2 and FMA,
//! 3 and 5 wide kernels with a horizontal stride of one, most of the layers,
//! hold a run of output pixels in registers over all of its taps
//! ([`plane_tiled`]). Everything else (a horizontal stride of two, other
//! widths, rows under eight pixels, other CPUs) goes one AXPY per tap over the
//! output row. Any kernel size, independent strides and paddings per axis
//! (SVTR uses `(2, 1)` and `(1, 2)`), so the callers no longer compute a
//! stride-1 output and throw half of it away.
//!
//! # Correctness
//!
//! On AVX2+FMA hardware the result is BIT-IDENTICAL to candle's grouped path:
//! see [`plane_fma`]. Elsewhere it is the same products summed in the same
//! order with a separate multiply and add, so it agrees to a tolerance.
//! `tests::matches_candle_grouped` holds both against candle on every shape
//! the two models use.

use std::mem::MaybeUninit;

use candle_core::{CpuStorage, CustomOp2, Layout, Result, Shape, Tensor};

use crate::par::prelude::*;

struct DwOp {
    stride: (usize, usize),
    pad: (usize, usize),
}

/// Output length of a strided, padded, valid convolution along one axis.
fn out_len(n: usize, k: usize, s: usize, p: usize) -> usize {
    (n + 2 * p).saturating_sub(k) / s + 1
}

/// One output plane. `inp` is one `h x w` input plane, `wt` its `kh x kw`
/// kernel, `out` the `ho x wo` result, which must arrive cleared. `madd(w, x, acc)` is the
/// accumulation step: see [`plane_fma`] for why it is a parameter.
/// `axpy2(out, src, w)` is the same step over a whole row at stride 2,
/// `out[i] = madd(w, src[2 * i], out[i])`.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn plane_with(
    inp: &[f32],
    h: usize,
    w: usize,
    wt: &[f32],
    kh: usize,
    kw: usize,
    (sh, sw): (usize, usize),
    (ph, pw): (usize, usize),
    out: &mut [f32],
    wo: usize,
    madd: impl Fn(f32, f32, f32) -> f32,
    axpy2: impl Fn(&mut [f32], &[f32], f32),
) {
    for (oy, orow) in out.chunks_exact_mut(wo).enumerate() {
        for ky in 0..kh {
            // iy = oy*sh + ky - ph, skipped when it falls in the zero padding.
            let Some(iy) = (oy * sh + ky).checked_sub(ph) else { continue };
            if iy >= h {
                continue;
            }
            let irow = &inp[iy * w..(iy + 1) * w];
            for kx in 0..kw {
                let wv = wt[ky * kw + kx];
                // Valid ox: 0 <= ox*sw + kx - pw < w.
                let lo = pw.saturating_sub(kx).div_ceil(sw);
                let hi = if w + pw > kx { (w + pw - kx - 1) / sw + 1 } else { 0 };
                let hi = hi.min(wo);
                if lo >= hi {
                    continue;
                }
                if sw == 1 {
                    // Contiguous on both sides: the loop the compiler vectorises.
                    let src = &irow[lo + kx - pw..hi + kx - pw];
                    for (o, &v) in orow[lo..hi].iter_mut().zip(src) {
                        *o = madd(wv, v, *o);
                    }
                } else if sw == 2 {
                    // Every downsampling layer: the source is every other
                    // sample from the first valid one on.
                    axpy2(&mut orow[lo..hi], &irow[lo * 2 + kx - pw..], wv);
                } else {
                    for ox in lo..hi {
                        orow[ox] = madd(wv, irow[ox * sw + kx - pw], orow[ox]);
                    }
                }
            }
        }
    }
}

/// The portable plane: a separate multiply and add per tap.
#[allow(clippy::too_many_arguments)]
fn plane(
    inp: &[f32],
    h: usize,
    w: usize,
    wt: &[f32],
    kh: usize,
    kw: usize,
    stride: (usize, usize),
    pad: (usize, usize),
    out: &mut [MaybeUninit<f32>],
    wo: usize,
) {
    plane_with(
        inp,
        h,
        w,
        wt,
        kh,
        kw,
        stride,
        pad,
        crate::uninit::filled(out, 0.0),
        wo,
        |w, x, acc| acc + w * x,
        |o, s, w| {
            for (o, &v) in o.iter_mut().zip(s.iter().step_by(2)) {
                *o += w * v;
            }
        },
    );
}

/// The same plane accumulated with FUSED multiply-adds, which is what makes it
/// agree with candle bit for bit rather than to a tolerance.
///
/// Candle's grouped path im2cols each channel and hands the `kh * kw` taps to
/// gemm, whose microkernel accumulates `acc = fma(a, b, acc)` over them in
/// `(ky, kx)` order from zero. This walks the taps in that same order with the
/// same fused step. Where gemm adds `w * 0` for a tap in the padding, the
/// row-at-a-time form below skips the tap; [`plane_tiled`], which takes the
/// stride-1 kernels 3 and 5 wide, skips the rows above and below the image and
/// adds `w * 0` at the sides. For finite weights either leaves the accumulator
/// as it is, up to the sign of a zero. `mul_add` is a libm call unless the
/// function is compiled with FMA, hence the target feature.
///
/// # Safety
/// The CPU must support AVX2 and FMA (checked by the caller).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
#[allow(unsafe_code)]
unsafe fn plane_fma(
    inp: &[f32],
    h: usize,
    w: usize,
    wt: &[f32],
    kh: usize,
    kw: usize,
    stride: (usize, usize),
    pad: (usize, usize),
    out: &mut [MaybeUninit<f32>],
    wo: usize,
) {
    // Every layer that keeps its width, unless the image is a few pixels wide.
    if stride.1 == 1 && wo >= 8 {
        match kw {
            3 => return plane_tiled::<3>(inp, h, w, wt, stride.0, pad, out, wo),
            5 => return plane_tiled::<5>(inp, h, w, wt, stride.0, pad, out, wo),
            _ => {}
        }
    }
    plane_with(
        inp,
        h,
        w,
        wt,
        kh,
        kw,
        stride,
        pad,
        crate::uninit::filled(out, 0.0),
        wo,
        |w, x, acc| w.mul_add(x, acc),
        |o, s, w| axpy2_fma(o, s, w),
    );
}

/// [`plane_fma`] for a horizontal stride of one, with the output in registers.
///
/// The row-at-a-time form loads and stores the output row once per tap, and
/// sets up a loop for it: 25 times a row for a 5x5 kernel, on rows that are 23
/// to 46 pixels wide in the detector's deep half. Here a run of output pixels
/// stays in registers while all of its taps are added, so a tap costs one
/// broadcast and one fused step per eight pixels.
///
/// Rows are read from a copy of the plane with its side padding in place, so
/// the columns at the edges take the same path as the others. There the kernel
/// adds `w * 0`, as candle's own matrix does, which for a finite weight leaves
/// a sum as it is, up to the sign of a zero. The taps come in the same
/// `(ky, kx)` order with the same fused step: the same bits. aarch64 and wasm32
/// keep the portable loop.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
fn plane_tiled<const KW: usize>(
    inp: &[f32],
    h: usize,
    w: usize,
    wt: &[f32],
    sh: usize,
    (ph, pw): (usize, usize),
    out: &mut [MaybeUninit<f32>],
    wo: usize,
) {
    let wide = w + 2 * pw;
    let mut padded = vec![0f32; h * wide];
    for (row, src) in padded.chunks_exact_mut(wide).zip(inp.chunks_exact(w)) {
        row[pw..pw + w].copy_from_slice(src);
    }
    let (taps, _) = wt.as_chunks::<KW>();
    for (oy, orow) in out.chunks_exact_mut(wo).enumerate() {
        // Kernel row `ky` reads image row `top + ky - ph`; the rows of the
        // kernel that fall above or below the image are left out.
        let top = oy * sh;
        let first = ph.saturating_sub(top).min(taps.len());
        let end = (h + ph).saturating_sub(top).clamp(first, taps.len());
        let src = padded.get((top + first).saturating_sub(ph) * wide..).unwrap_or_default();
        row_tiled(src, wide, &taps[first..end], orow);
    }
}

/// One output row: `out[x]` is the sum over the taps of `taps[ky][kx] *
/// src[ky * stride + x + kx]`, added in that order. `out` holds at least eight;
/// every element of it is written and none is read.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(unsafe_code)]
fn row_tiled<const KW: usize>(src: &[f32], stride: usize, taps: &[[f32; KW]], out: &mut [MaybeUninit<f32>]) {
    let n = out.len();
    assert!(n >= 8, "a row of {n} is shorter than a vector");
    // With as much padding as the kernel is high, a row can lie wholly outside
    // the image. It has no taps, and `src` may be empty: no pointer into it may
    // be formed, not even one that is never read.
    let Some(above) = taps.len().checked_sub(1) else {
        out.fill(MaybeUninit::new(0.0));
        return;
    };
    assert!(src.len() >= above * stride + n + KW - 1, "the last tap reads past the plane");
    let mut x = 0;
    while x < n {
        // The tile covers `len` pixels in `len / 8` vectors, rounded up: the
        // last one ends with the tile and may overlap the one before it, which
        // computes some pixels twice, to the same value. A rest shorter than
        // a vector is one vector that starts further left.
        let (at, len) = match n - x {
            rest @ 0..8 => (x + rest - 8, 8),
            rest => (x, rest.min(64)),
        };
        // SAFETY: `at + len <= n`, and the assertions above put pixel `n - 1`
        // of `out` and everything its taps read inside the two slices. The
        // tile touches `[0, len)` of `out` and, for each tap, `len` floats
        // from the tap's offset on.
        unsafe {
            let (s, o) = (src.as_ptr().add(at), out.as_mut_ptr().cast::<f32>().add(at));
            match len.div_ceil(8) {
                1 => tile::<KW, 1>(s, stride, taps, o, len - 8),
                2 => tile::<KW, 2>(s, stride, taps, o, len - 8),
                3 => tile::<KW, 3>(s, stride, taps, o, len - 8),
                4 => tile::<KW, 4>(s, stride, taps, o, len - 8),
                5 => tile::<KW, 5>(s, stride, taps, o, len - 8),
                6 => tile::<KW, 6>(s, stride, taps, o, len - 8),
                7 => tile::<KW, 7>(s, stride, taps, o, len - 8),
                _ => tile::<KW, 8>(s, stride, taps, o, len - 8),
            }
        }
        x = at + len;
    }
}

/// `T` vectors of an output row, held in registers over every tap: at columns
/// 0, 8, 16, ... and the last one at `last`.
///
/// # Safety
/// The CPU must support AVX2 and FMA. For every tap `(ky, kx)` the floats
/// `src[ky * stride + kx ..][.. last + 8]` must be readable, `out[.. last + 8]`
/// must be writable, and `last` must be at least `8 * (T - 1) - 7`, so that no
/// column is left out.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
#[allow(unsafe_code)]
unsafe fn tile<const KW: usize, const T: usize>(
    src: *const f32,
    stride: usize,
    taps: &[[f32; KW]],
    out: *mut f32,
    last: usize,
) {
    use std::arch::x86_64::*;
    let column = |k: usize| if k + 1 == T { last } else { 8 * k };
    let mut acc = [_mm256_setzero_ps(); T];
    for (ky, row) in taps.iter().enumerate() {
        for (kx, &w) in row.iter().enumerate() {
            let w = _mm256_set1_ps(w);
            for (k, acc) in acc.iter_mut().enumerate() {
                // SAFETY: the caller's contract covers `last + 8` floats from
                // each tap's offset, and every column is at most `last`.
                let x = unsafe { _mm256_loadu_ps(src.add(ky * stride + kx + column(k))) };
                *acc = _mm256_fmadd_ps(w, x, *acc);
            }
        }
    }
    for (k, acc) in acc.iter().enumerate() {
        // SAFETY: as above, for `out`.
        unsafe { _mm256_storeu_ps(out.add(column(k)), *acc) };
    }
}

/// `out[i] = fma(w, src[2 * i], out[i])`: the row step of a stride-2 layer.
///
/// The compiler will not vectorise that loop by itself (the load has a gap of
/// one), so the even samples are picked out of two overlapping loads: `src[2i..]`
/// gives lanes 0 and 2 of each half, `src[2i + 7..]` lanes 1 and 3, and one
/// `vpermpd` puts the pairs in order. The second load starts at `+7`, not
/// `+8`, so eight outputs touch exactly the fifteen samples they span and the
/// last block of a row needs no slack behind it.
///
/// One fused step per output, as in the scalar loop, so the bits are the same.
/// aarch64 and wasm32 keep the portable loop.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
#[allow(unsafe_code)]
fn axpy2_fma(out: &mut [f32], src: &[f32], w: f32) {
    use std::arch::x86_64::*;
    let n = out.len();
    if n == 0 {
        return;
    }
    assert!(src.len() >= 2 * n - 1, "stride-2 row: {} samples for {n} outputs", src.len());
    let vw = _mm256_set1_ps(w);
    let (op, sp) = (out.as_mut_ptr(), src.as_ptr());
    let step = |i: usize| {
        // SAFETY: called with `i + 8 <= n` only. The loads end at `2 * i + 14`,
        // which is at most `2 * n - 2` and so inside `src` by the assertion
        // above; the read and write of `out[i..i + 8]` are inside `out`.
        unsafe {
            let a = _mm256_loadu_ps(sp.add(2 * i));
            let b = _mm256_loadu_ps(sp.add(2 * i + 7));
            let pairs = _mm256_shuffle_ps::<0b11_01_10_00>(a, b);
            let x = _mm256_castpd_ps(_mm256_permute4x64_pd::<0b11_01_10_00>(_mm256_castps_pd(pairs)));
            _mm256_storeu_ps(op.add(i), _mm256_fmadd_ps(vw, x, _mm256_loadu_ps(op.add(i))));
        }
    };
    let mut i = 0;
    while i + 16 <= n {
        step(i);
        step(i + 8);
        i += 16;
    }
    if i + 8 <= n {
        step(i);
        i += 8;
    }
    // A row of whole blocks ends one sample short of `2 * i`: nothing is left.
    let rest = src.get(2 * i..).unwrap_or_default();
    for (o, &v) in out[i..].iter_mut().zip(rest.iter().step_by(2)) {
        *o = w.mul_add(v, *o);
    }
}

fn has_fma() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *V.get_or_init(|| {
            std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        })
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

impl CustomOp2 for DwOp {
    fn name(&self) -> &'static str {
        "ffai-carmenta-dwconv"
    }

    fn cpu_fwd(
        &self,
        s1: &CpuStorage,
        l1: &Layout,
        s2: &CpuStorage,
        l2: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        let (CpuStorage::F32(inp), CpuStorage::F32(wt)) = (s1, s2) else {
            candle_core::bail!("ffai-carmenta-dwconv: f32 only")
        };
        let (n, c, h, w) = l1.shape().dims4()?;
        let (wc, one, kh, kw) = l2.shape().dims4()?;
        if wc != c || one != 1 {
            candle_core::bail!(
                "ffai-carmenta-dwconv: weight {:?} is not depthwise for {c} channels",
                l2.shape()
            );
        }
        let inp = match l1.contiguous_offsets() {
            Some((o, e)) => &inp[o..e],
            None => candle_core::bail!("ffai-carmenta-dwconv: non-contiguous input"),
        };
        let wt = match l2.contiguous_offsets() {
            Some((o, e)) => &wt[o..e],
            None => candle_core::bail!("ffai-carmenta-dwconv: non-contiguous weight"),
        };
        let (sh, sw) = self.stride;
        let (ph, pw) = self.pad;
        if h + 2 * ph < kh || w + 2 * pw < kw || sh == 0 || sw == 0 {
            candle_core::bail!("ffai-carmenta-dwconv: kernel larger than padded input");
        }
        let (ho, wo) = (out_len(h, kh, sh, ph), out_len(w, kw, sw, pw));
        let fma = has_fma();
        // SAFETY: the planes split the whole buffer, and each arm writes its
        // whole plane: the row tiles cover every column of every row, and the
        // others clear the plane before they add into it.
        #[allow(unsafe_code)]
        let out = unsafe {
            crate::uninit::vec_filled_by(n * c * ho * wo, |out| {
                out.par_chunks_mut(ho * wo).enumerate().for_each(|(i, o)| {
                    let ch = i % c;
                    let x = &inp[i * h * w..(i + 1) * h * w];
                    let k = &wt[ch * kh * kw..(ch + 1) * kh * kw];
                    #[cfg(target_arch = "x86_64")]
                    if fma {
                        // SAFETY (inside the block above): `has_fma` confirmed
                        // AVX2 and FMA at run time.
                        plane_fma(x, h, w, k, kh, kw, self.stride, self.pad, o, wo);
                        return;
                    }
                    let _ = fma;
                    plane(x, h, w, k, kh, kw, self.stride, self.pad, o, wo);
                });
            })
        };
        Ok((CpuStorage::F32(out), (n, c, ho, wo).into()))
    }
}

/// Depthwise convolution of `x` `(n, c, h, w)` with `weight` `(c, 1, kh, kw)`,
/// zero padding `pad = (ph, pw)` on both sides of each axis and per-axis
/// `stride`. No bias; callers add their own.
pub fn depthwise(
    x: &Tensor,
    weight: &Tensor,
    stride: (usize, usize),
    pad: (usize, usize),
) -> Result<Tensor> {
    let x = x.contiguous()?;
    let weight = weight.contiguous()?;
    x.apply_op2_no_bwd(&weight, &DwOp { stride, pad })
}

/// Whether a conv with this weight and group count is one [`depthwise`]
/// handles: one group per channel, one input channel per group, f32, CPU.
/// `FFAI_DWCONV=0` sends every call back to candle's grouped path, so the
/// two arms stay one environment variable apart for an A/B.
#[must_use]
pub fn applies(x: &Tensor, weight: &Tensor, groups: usize) -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let off = *OFF.get_or_init(|| std::env::var("FFAI_DWCONV").as_deref() == Ok("0"));
    !off && groups > 1
        && weight.dims4().is_ok_and(|(oc, icg, _, _)| oc == groups && icg == 1)
        && x.dims4().is_ok_and(|(_, c, _, _)| c == groups)
        && x.dtype() == candle_core::DType::F32
        && x.device().is_cpu()
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;

    /// Candle's grouped conv with SVTR's emulation of asymmetric stride and
    /// padding: pad, stride-1 conv, keep every `stride`-th row and column.
    fn reference(x: &Tensor, w: &Tensor, stride: (usize, usize), pad: (usize, usize)) -> Tensor {
        let c = x.dim(1).unwrap();
        let xp = x.pad_with_zeros(2, pad.0, pad.0).unwrap().pad_with_zeros(3, pad.1, pad.1).unwrap();
        let y = xp.conv2d(w, 0, 1, 1, c).unwrap();
        let pick = |y: Tensor, dim: usize, s: usize| {
            if s == 1 {
                return y;
            }
            let n = y.dim(dim).unwrap().div_ceil(s);
            let idx: Vec<u32> = (0..n).map(|i| (i * s) as u32).collect();
            y.index_select(&Tensor::from_vec(idx, n, y.device()).unwrap(), dim).unwrap()
        };
        pick(pick(y, 2, stride.0), 3, stride.1)
    }

    /// The stride-2 row step against its scalar loop, to the bit, at every
    /// length across three blocks and with no sample behind the last one.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn axpy2_matches_scalar() {
        if !has_fma() {
            return;
        }
        for n in 0..52usize {
            let src: Vec<f32> =
                (0..(2 * n).saturating_sub(1)).map(|i| ((i * 37 + 5) % 97) as f32 / 31.0 - 1.4).collect();
            let start: Vec<f32> = (0..n).map(|i| ((i * 53) % 89) as f32 / 17.0 - 2.5).collect();
            let w = 0.371_234_5f32;
            let want: Vec<u32> =
                start.iter().enumerate().map(|(i, &o)| w.mul_add(src[2 * i], o).to_bits()).collect();
            let mut got = start;
            // SAFETY: `has_fma` confirmed AVX2 and FMA.
            #[allow(unsafe_code)]
            unsafe { axpy2_fma(&mut got, &src, w) };
            assert_eq!(got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), want, "n = {n}");
        }
    }

    /// The register tiles against the portable loop with the same fused step,
    /// to the bit: every width over a tile and a half, so that the last vector
    /// overlaps by every amount, both kernels, both vertical strides, images
    /// lower than the kernel, and rows wholly in the padding.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn tiles_match_scalar() {
        if !has_fma() {
            return;
        }
        for w in 8..110usize {
            for (k, pad) in [(3usize, (1usize, 1usize)), (5, (2, 2)), (3, (0, 0)), (5, (1, 2)), (3, (4, 1))] {
                for (h, sh) in [(1usize, 1usize), (2, 1), (7, 1), (6, 2)] {
                    if h + 2 * pad.0 < k || w + 2 * pad.1 < k + 7 {
                        continue;
                    }
                    let (ho, wo) = (out_len(h, k, sh, pad.0), out_len(w, k, 1, pad.1));
                    let inp: Vec<f32> =
                        (0..h * w).map(|i| ((i * 37 + w) % 97) as f32 / 31.0 - 1.4).collect();
                    let wt: Vec<f32> =
                        (0..k * k).map(|i| ((i * 53 + 7) % 89) as f32 / 41.0 - 1.1).collect();
                    let mut want = vec![0f32; ho * wo];
                    plane_with(
                        &inp,
                        h,
                        w,
                        &wt,
                        k,
                        k,
                        (sh, 1),
                        pad,
                        &mut want,
                        wo,
                        |w, x, acc| w.mul_add(x, acc),
                        |_, _, _| unreachable!("stride 1"),
                    );
                    // A NaN left in the output would show.
                    let mut got = vec![MaybeUninit::new(f32::NAN); ho * wo];
                    // SAFETY: `has_fma` confirmed AVX2 and FMA.
                    #[allow(unsafe_code)]
                    unsafe { plane_fma(&inp, h, w, &wt, k, k, (sh, 1), pad, &mut got, wo) };
                    // SAFETY: initialised three lines up.
                    #[allow(unsafe_code)]
                    let got = unsafe { got.assume_init_ref() };
                    let bits = |v: &[f32]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
                    assert_eq!(bits(got), bits(&want), "{h}x{w} k{k} pad {pad:?} stride {sh}");
                }
            }
        }
    }

    /// A row without taps is zeros, and `src` may be empty. That no pointer
    /// leaves `src` shows only when this runs under Miri.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn a_row_without_taps_is_zeros() {
        if !has_fma() {
            return;
        }
        // Two tiles, so the second one starts at pixel 64.
        let mut out = [MaybeUninit::new(f32::NAN); 100];
        // SAFETY: `has_fma` confirmed AVX2 and FMA.
        #[allow(unsafe_code)]
        unsafe { row_tiled::<3>(&[], 102, &[], &mut out) };
        // SAFETY: initialised above.
        #[allow(unsafe_code)]
        let out = unsafe { out.assume_init_ref() };
        assert!(out.iter().all(|v| v.to_bits() == 0));
    }

    #[test]
    fn matches_candle_grouped() {
        let d = Device::Cpu;
        // (n, c, h, w, k, stride, pad): every depthwise shape in SVTR and
        // MobileDet, plus odd sizes and a batch.
        let cases = [
            (1, 16, 24, 161, 3, (1, 1), (1, 1)),
            (1, 64, 24, 161, 3, (2, 1), (1, 1)),
            (1, 128, 12, 161, 3, (1, 2), (1, 1)),
            (1, 240, 12, 81, 5, (1, 1), (2, 2)),
            (1, 240, 12, 81, 5, (2, 1), (2, 2)),
            (1, 480, 6, 81, 5, (2, 1), (2, 2)),
            (1, 32, 37, 53, 3, (2, 2), (1, 1)),
            // The detector's four downsampling layers, and the widths around a
            // whole number of eight-lane blocks.
            (1, 32, 28, 368, 3, (2, 2), (1, 1)),
            (1, 192, 14, 46, 5, (2, 2), (2, 2)),
            (1, 4, 9, 31, 3, (2, 2), (1, 1)),
            (1, 4, 9, 32, 5, (1, 2), (2, 2)),
            (1, 4, 9, 33, 5, (2, 2), (2, 2)),
            (1, 4, 7, 2, 3, (2, 2), (1, 1)),
            (1, 192, 19, 23, 5, (1, 1), (2, 2)),
            (3, 48, 9, 17, 3, (1, 1), (1, 1)),
            (2, 8, 5, 4, 5, (1, 1), (2, 2)),
        ];
        for (n, c, h, w, k, stride, pad) in cases {
            let x = Tensor::randn(0f32, 1.0, (n, c, h, w), &d).unwrap();
            let wt = Tensor::randn(0f32, 1.0, (c, 1, k, k), &d).unwrap();
            let got = depthwise(&x, &wt, stride, pad).unwrap();
            let want = reference(&x, &wt, stride, pad);
            assert_eq!(got.dims(), want.dims(), "shape for {:?}", (n, c, h, w, k, stride, pad));
            let diff = (got.clone() - &want).unwrap().abs().unwrap().max_all().unwrap();
            let diff = diff.to_scalar::<f32>().unwrap();
            assert!(diff < 1e-4, "max abs diff {diff} for {:?}", (n, c, h, w, k, stride, pad));
            if has_fma() {
                let (gv, wv) = (got.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
                              want.flatten_all().unwrap().to_vec1::<f32>().unwrap());
                assert!(gv == wv, "FMA arm not bit-identical (max {diff}) for {:?}",
                        (n, c, h, w, k, stride, pad));
            }
        }
    }
}
