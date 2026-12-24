//! Candle's tiled convolution with the copies around its matmul done by row.
//!
//! `Tensor::conv2d` cuts the output into tiles of 512 pixels, gathers the
//! input patch of each pixel into a column matrix, multiplies and scatters the
//! product back. The multiply is good and stays; what surrounds it is not. The
//! whole input is first re-laid as NHWC one element at a time, each tap of
//! each patch is then fetched on its own through two sign tests and two
//! bounds checks, and the result goes back one element at a time.
//!
//! None of that is needed when the output is walked by ROW. For one tap and
//! one input channel, the values of a run of output pixels are a run of input
//! pixels, shifted; the padding is what sticks out at either end. So a row of
//! the column matrix is a few `memcpy`s straight from the NCHW input, and a
//! row of the product goes back as one.
//!
//! ## Correctness
//!
//! The matrices are candle's, element for element: the same tiles, the same
//! `(ky, kx, channel)` order of the rows, zeros where the patch falls outside.
//! They go to the same `matmul`, so the output is BIT-IDENTICAL, which
//! `tests::matches_candle_conv` asserts. `FFAI_IM2COL=0` sends every call back
//! to candle's own path.

use std::mem::MaybeUninit;
use std::ops::Range;

use candle_core::backend::BackendStorage;
use candle_core::{CpuStorage, CustomOp2, Layout, Result, Shape, Tensor};
use candle_nn::{Conv2d, Module};

use crate::par::prelude::*;

/// Output pixels per tile. Candle's own figure, and part of the contract: a
/// different tile is a different `gemm` call, which may round differently.
const TILE: usize = 512;

struct TiledConv {
    pad: usize,
    dilation: usize,
}

/// One convolution's sizes, all in pixels.
struct Geometry {
    c_in: usize,
    h: usize,
    w: usize,
    kh: usize,
    kw: usize,
    pad: usize,
    dilation: usize,
    out_w: usize,
}

/// One stretch of a row of the column matrix: `left` zeros, `len` input pixels
/// from `src` on (an offset into one channel's plane), `right` zeros.
struct Span {
    left: usize,
    src: usize,
    len: usize,
    right: usize,
}

impl Geometry {
    /// What tap `(ky, kx)` reads for the output pixels `tile`, in order. The
    /// lengths of the spans add up to `tile.len()`.
    fn spans(&self, tile: &Range<usize>, ky: usize, kx: usize, spans: &mut Vec<Span>) {
        spans.clear();
        let shift = kx * self.dilation;
        let mut at = tile.start;
        while at < tile.end {
            let (y, x) = (at / self.out_w, at % self.out_w);
            let end = self.out_w.min(x + tile.end - at);
            at += end - x;
            // The part of `x..end` whose source column is inside the image.
            let lo = self.pad.saturating_sub(shift).clamp(x, end);
            let hi = (self.w + self.pad).saturating_sub(shift).clamp(lo, end);
            let row = (y + ky * self.dilation).checked_sub(self.pad).filter(|&iy| iy < self.h);
            let Some(iy) = row.filter(|_| hi > lo) else {
                spans.push(Span { left: end - x, src: 0, len: 0, right: 0 });
                continue;
            };
            let src = iy * self.w + lo + shift - self.pad;
            // Where the shift is nil, whole rows follow one another in the
            // input as they do in the tile: one copy for all of them.
            if let Some(last) = spans.last_mut()
                && last.right == 0
                && last.len > 0
                && lo == x
                && last.src + last.len == src
            {
                last.len += hi - lo;
                last.right = end - hi;
            } else {
                spans.push(Span { left: lo - x, src, len: hi - lo, right: end - hi });
            }
        }
    }

    /// Writes the column matrix of `tile`, `(kh * kw * c_in, tile.len())`, all
    /// of `out`.
    fn columns(&self, inp: &[f32], tile: &Range<usize>, out: &mut [MaybeUninit<f32>]) {
        let plane = self.h * self.w;
        let mut rows = out.chunks_exact_mut(tile.len());
        let mut spans = Vec::new();
        for ky in 0..self.kh {
            for kx in 0..self.kw {
                self.spans(tile, ky, kx, &mut spans);
                for (src, row) in inp.chunks_exact(plane).zip(&mut rows) {
                    let mut at = 0;
                    for s in &spans {
                        zero(&mut row[at..at + s.left]);
                        at += s.left;
                        row[at..at + s.len].write_copy_of_slice(&src[s.src..s.src + s.len]);
                        at += s.len;
                        zero(&mut row[at..at + s.right]);
                        at += s.right;
                    }
                }
            }
        }
    }
}

/// Zeros for the padding. It is nearly always no pixel or one, and a fill of
/// unknown length is a call to `memset`.
#[inline]
fn zero(out: &mut [MaybeUninit<f32>]) {
    match out {
        [] => {}
        [one] => {
            one.write(0.0);
        }
        many => many.fill(MaybeUninit::new(0.0)),
    }
}

/// Where the tiles write their share of the output.
struct OutPtr(*mut f32);
// SAFETY: the pointer is only used through `OutPtr::put`, whose callers write
// ranges that no two threads share.
#[allow(unsafe_code)]
unsafe impl Send for OutPtr {}
// SAFETY: as above.
#[allow(unsafe_code)]
unsafe impl Sync for OutPtr {}

impl OutPtr {
    /// Copies `src` to `at` elements past the start.
    ///
    /// # Safety
    /// `at + src.len()` must be within the allocation, and no other thread may
    /// touch that range meanwhile.
    #[allow(unsafe_code)]
    unsafe fn put(&self, at: usize, src: &[f32]) {
        // SAFETY: the caller's contract; `src` is a live slice elsewhere.
        unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), self.0.add(at), src.len()) };
    }
}

impl CustomOp2 for TiledConv {
    fn name(&self) -> &'static str {
        "ffai-carmenta-tiled-conv"
    }

    fn cpu_fwd(
        &self,
        s1: &CpuStorage,
        l1: &Layout,
        s2: &CpuStorage,
        l2: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        let (CpuStorage::F32(inp), CpuStorage::F32(wt)) = (s1, s2) else {
            candle_core::bail!("ffai-carmenta-tiled-conv: f32 only")
        };
        let (Some((i0, i1)), Some((w0, w1))) = (l1.contiguous_offsets(), l2.contiguous_offsets())
        else {
            candle_core::bail!("ffai-carmenta-tiled-conv: non-contiguous operand")
        };
        let (inp, wt) = (&inp[i0..i1], &wt[w0..w1]);
        let (b, c_in, h, w) = l1.shape().dims4()?;
        let (c_out, wc, kh, kw) = l2.shape().dims4()?;
        let (pad, dilation) = (self.pad, self.dilation);
        let (reach_h, reach_w) = (dilation * (kh - 1), dilation * (kw - 1));
        if b != 1 || wc != c_in || inp.is_empty() || h + 2 * pad <= reach_h || w + 2 * pad <= reach_w {
            candle_core::bail!("ffai-carmenta-tiled-conv: {:?} with {:?}", l1.shape(), l2.shape())
        }
        let (out_h, out_w) = (h + 2 * pad - reach_h, w + 2 * pad - reach_w);
        let g = Geometry { c_in, h, w, kh, kw, pad, dilation, out_w };

        // `(c_out, ky, kx, c_in)`: the order of the column matrix's rows.
        let taps = kh * kw;
        let depth = g.c_in * taps;
        let mut k = Vec::with_capacity(c_out * depth);
        for filter in wt.chunks_exact(depth) {
            for tap in 0..taps {
                k.extend(filter.chunks_exact(taps).map(|c| c[tap]));
            }
        }
        let k = CpuStorage::F32(k);
        let k_l = Layout::contiguous((c_out, depth));

        let px = out_h * out_w;
        let mut out: Vec<f32> = Vec::with_capacity(c_out * px);
        let dst = OutPtr(out.as_mut_ptr());
        (0..px.div_ceil(TILE)).into_par_iter().try_for_each(|t| -> Result<()> {
            let tile = t * TILE..((t + 1) * TILE).min(px);
            let n = tile.len();
            // SAFETY: `columns` writes every row of the matrix, and the spans
            // of a row add up to its length.
            #[allow(unsafe_code)]
            let cols = unsafe {
                crate::uninit::vec_filled_by(depth * n, |m| g.columns(inp, &tile, m))
            };
            let y = k.matmul(
                &CpuStorage::F32(cols),
                (1, c_out, n, depth),
                &k_l,
                &Layout::contiguous((depth, n)),
            )?;
            let y = y.as_slice::<f32>()?;
            assert_eq!(y.len(), c_out * n);
            for (co, row) in y.chunks_exact(n).enumerate() {
                // SAFETY: `co < c_out` and `tile.end <= px`, so the range ends
                // within the `c_out * px` reserved; tiles are disjoint ranges
                // of pixels, so no other tile writes it.
                #[allow(unsafe_code)]
                unsafe { dst.put(co * px + tile.start, row) };
            }
            Ok(())
        })?;
        // SAFETY: every tile succeeded, and together they wrote pixels
        // `0..px` of each of the `c_out` planes.
        #[allow(unsafe_code)]
        unsafe { out.set_len(c_out * px) };
        Ok((CpuStorage::F32(out), (1, c_out, out_h, out_w).into()))
    }
}

/// `conv.forward(x)`, through the row copies above when they apply: batch 1,
/// stride 1, one group, a kernel larger than 1x1, f32 on the CPU. Candle's
/// path otherwise, 1x1 included (it has its own there).
pub fn apply(x: &Tensor, conv: &Conv2d) -> Result<Tensor> {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let off = *OFF.get_or_init(|| std::env::var("FFAI_IM2COL").as_deref() == Ok("0"));
    let cfg = conv.config();
    let (_, _, kh, kw) = conv.weight().dims4()?;
    let ok = !off
        && cfg.stride == 1
        && cfg.groups == 1
        && (kh, kw) != (1, 1)
        && x.dims4().is_ok_and(|d| d.0 == 1)
        && x.dtype() == candle_core::DType::F32
        && x.device().is_cpu();
    if !ok {
        return conv.forward(x);
    }
    let op = TiledConv { pad: cfg.padding, dilation: cfg.dilation };
    let y = x.contiguous()?.apply_op2_no_bwd(&conv.weight().contiguous()?, &op)?;
    match conv.bias() {
        Some(b) => y.broadcast_add(&b.reshape((1, b.elem_count(), 1, 1))?),
        None => Ok(y),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;
    use candle_nn::Conv2dConfig;

    /// Every shape family CRAFT and the CRNN use, plus tiles that start and
    /// end inside a row, and images smaller than the padding's reach.
    #[test]
    fn matches_candle_conv() {
        let d = Device::Cpu;
        // (c_in, c_out, k, pad, dilation, h, w)
        let cases = [
            (3, 16, 3, 1, 1, 48, 144),
            (24, 32, 3, 1, 1, 24, 72),
            (64, 48, 3, 1, 1, 6, 18),
            (32, 40, 3, 6, 6, 3, 9),
            (32, 40, 3, 6, 6, 20, 31),
            (32, 32, 2, 0, 1, 3, 70),
            (5, 7, 3, 1, 1, 37, 53),
            (4, 6, 3, 1, 1, 1, 1),
            (4, 6, 3, 1, 1, 2, 600),
            (2, 3, 5, 2, 1, 40, 40),
        ];
        for (c_in, c_out, k, padding, dilation, h, w) in cases {
            for bias in [false, true] {
                let x = Tensor::randn(0f32, 1.0, (1, c_in, h, w), &d).unwrap();
                let wt = Tensor::randn(0f32, 1.0, (c_out, c_in, k, k), &d).unwrap();
                let b = bias.then(|| Tensor::randn(0f32, 1.0, c_out, &d).unwrap());
                let cfg = Conv2dConfig { padding, dilation, ..Default::default() };
                let conv = Conv2d::new(wt, b, cfg);
                let (got, want) = (apply(&x, &conv).unwrap(), conv.forward(&x).unwrap());
                assert_eq!(got.dims(), want.dims());
                let bits = |t: &Tensor| -> Vec<u32> {
                    t.flatten_all().unwrap().to_vec1::<f32>().unwrap().iter().map(|v| v.to_bits()).collect()
                };
                assert!(
                    bits(&got) == bits(&want),
                    "{c_in}->{c_out} k{k} p{padding} d{dilation} {h}x{w} bias {bias}"
                );
            }
        }
    }
}
