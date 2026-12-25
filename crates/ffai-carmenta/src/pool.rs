//! Max pooling by row, for the three windows the crate's networks use.
//!
//! Candle's `max_pool2d` is a four-deep scalar loop that computes and checks
//! the index of every tap, twice for a tap that raises the maximum. Walked by
//! output row the taps are fixed offsets into one, two or three input rows,
//! and the comparison is an elementwise one the compiler puts in lanes.
//!
//! The result is BIT-IDENTICAL: the taps are compared in candle's order with
//! candle's own test, `if largest < x`, so ties, signed zeros and NaNs come out
//! the same. `tests::matches_candle_pool` asserts it.

use std::mem::MaybeUninit;

use candle_core::{CpuStorage, CustomOp1, Layout, Result, Shape, Tensor};

/// A window this module has a row loop for; see [`max_pool`].
#[derive(Clone, Copy, Debug)]
enum Window {
    /// 2x2, stride 2.
    Square2,
    /// 2x1, stride (2, 1): halves the height only.
    Tall2,
    /// 3x3, stride 1.
    Square3,
}

impl Window {
    fn of(kernel: (usize, usize), stride: (usize, usize)) -> Option<Self> {
        match (kernel, stride) {
            ((2, 2), (2, 2)) => Some(Self::Square2),
            ((2, 1), (2, 1)) => Some(Self::Tall2),
            ((3, 3), (1, 1)) => Some(Self::Square3),
            _ => None,
        }
    }

    /// `(rows read, rows advanced, output width)` for an input `w` wide.
    fn rows(self, w: usize) -> (usize, usize, usize) {
        match self {
            Self::Square2 => (2, 2, w / 2),
            Self::Tall2 => (2, 2, w),
            Self::Square3 => (3, 1, w - 2),
        }
    }
}

/// Candle's comparison, operand for operand.
#[inline(always)]
fn larger(largest: f32, x: f32) -> f32 {
    if largest < x { x } else { largest }
}

/// Writes one output row from the input rows starting at `src`, `w` apart.
/// All of `out` is written.
#[inline(always)]
fn pool_row(win: Window, src: &[f32], w: usize, out: &mut [MaybeUninit<f32>]) {
    let n = out.len();
    let (r0, r1) = (&src[..w], &src[w..][..w]);
    match win {
        Window::Square2 => {
            let (a, b) = (&r0.as_chunks::<2>().0[..n], &r1.as_chunks::<2>().0[..n]);
            for ((o, a), b) in out.iter_mut().zip(a).zip(b) {
                o.write(larger(larger(larger(a[0], a[1]), b[0]), b[1]));
            }
        }
        Window::Tall2 => {
            for ((o, &a), &b) in out.iter_mut().zip(&r0[..n]).zip(&r1[..n]) {
                o.write(larger(a, b));
            }
        }
        Window::Square3 => {
            let r2 = &src[2 * w..][..w];
            let (a0, a1, a2) = (&r0[..n], &r0[1..][..n], &r0[2..][..n]);
            let (b0, b1, b2) = (&r1[..n], &r1[1..][..n], &r1[2..][..n]);
            let (c0, c1, c2) = (&r2[..n], &r2[1..][..n], &r2[2..][..n]);
            for (i, o) in out.iter_mut().enumerate() {
                let m = larger(larger(a0[i], a1[i]), a2[i]);
                let m = larger(larger(larger(m, b0[i]), b1[i]), b2[i]);
                o.write(larger(larger(larger(m, c0[i]), c1[i]), c2[i]));
            }
        }
    }
}

/// Every output row of every plane, in order. All of `out` is written.
#[inline(always)]
fn pool_planes(win: Window, inp: &[f32], h: usize, w: usize, out: &mut [MaybeUninit<f32>]) {
    let (read, step, out_w) = win.rows(w);
    let out_h = (h - read) / step + 1;
    for (plane, out) in inp.chunks_exact(h * w).zip(out.chunks_exact_mut(out_h * out_w)) {
        for (y, orow) in out.chunks_exact_mut(out_w).enumerate() {
            pool_row(win, &plane[y * step * w..][..read * w], w, orow);
        }
    }
}

/// The same loops compiled for eight lanes. No arithmetic is involved, so the
/// two builds cannot differ; other targets use their own baseline lanes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn pool_planes_avx2(win: Window, inp: &[f32], h: usize, w: usize, out: &mut [MaybeUninit<f32>]) {
    pool_planes(win, inp, h, w, out);
}

struct MaxPool(Window);

impl CustomOp1 for MaxPool {
    fn name(&self) -> &'static str {
        "ffai-carmenta-max-pool"
    }

    fn cpu_fwd(&self, st: &CpuStorage, l: &Layout) -> Result<(CpuStorage, Shape)> {
        let CpuStorage::F32(inp) = st else {
            candle_core::bail!("ffai-carmenta-max-pool: f32 only")
        };
        let Some((o0, o1)) = l.contiguous_offsets() else {
            candle_core::bail!("ffai-carmenta-max-pool: non-contiguous input")
        };
        let inp = &inp[o0..o1];
        let (b, c, h, w) = l.shape().dims4()?;
        let (read, step, out_w) = self.0.rows(w);
        let out_h = (h - read) / step + 1;
        // SAFETY: `pool_planes` writes every row of every plane of the output,
        // whose length is `b * c * out_h * out_w`.
        #[allow(unsafe_code)]
        let out = unsafe {
            crate::uninit::vec_filled_by(b * c * out_h * out_w, |out| {
                #[cfg(target_arch = "x86_64")]
                if std::arch::is_x86_feature_detected!("avx2") {
                    // SAFETY (this call is inside the block above): AVX2 was
                    // detected on the line before.
                    pool_planes_avx2(self.0, inp, h, w, out);
                    return;
                }
                pool_planes(self.0, inp, h, w, out);
            })
        };
        Ok((CpuStorage::F32(out), (b, c, out_h, out_w).into()))
    }
}

/// `x.max_pool2d_with_stride(kernel, stride)`, by row for the windows above
/// and through candle for any other.
pub fn max_pool(x: &Tensor, kernel: (usize, usize), stride: (usize, usize)) -> Result<Tensor> {
    let (_, _, h, w) = x.dims4()?;
    match Window::of(kernel, stride) {
        Some(win)
            if h >= kernel.0
                && w >= kernel.1
                && x.elem_count() > 0
                && x.dtype() == candle_core::DType::F32
                && x.device().is_cpu() =>
        {
            x.contiguous()?.apply_op1_no_bwd(&MaxPool(win))
        }
        _ => x.max_pool2d_with_stride(kernel, stride),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;

    #[test]
    fn matches_candle_pool() {
        let d = Device::Cpu;
        let windows = [((2, 2), (2, 2)), ((2, 1), (2, 1)), ((3, 3), (1, 1)), ((3, 2), (3, 2))];
        for (kernel, stride) in windows {
            for (b, c, h, w) in [(1, 5, 12, 40), (1, 3, 7, 23), (2, 2, 3, 3), (1, 1, 3, 65), (1, 4, 9, 18)] {
                // Ties, both zeros and the odd NaN, not just distinct values.
                let v: Vec<f32> = (0..b * c * h * w)
                    .map(|i| match (i * 2_654_435_761) >> 7 & 15 {
                        0 => 0.0,
                        1 => -0.0,
                        2 => f32::NAN,
                        k => (k as f32 - 9.0) * 0.5,
                    })
                    .collect();
                let x = Tensor::from_vec(v, (b, c, h, w), &d).unwrap();
                let got = max_pool(&x, kernel, stride).unwrap();
                let want = x.max_pool2d_with_stride(kernel, stride).unwrap();
                assert_eq!(got.dims(), want.dims());
                let bits = |t: &Tensor| -> Vec<u32> {
                    t.flatten_all().unwrap().to_vec1::<f32>().unwrap().iter().map(|v| v.to_bits()).collect()
                };
                assert_eq!(bits(&got), bits(&want), "{kernel:?} {stride:?} on {h}x{w}");
            }
        }
    }
}
