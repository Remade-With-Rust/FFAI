//! The mean over the height of a feature map, by row.
//!
//! Candle has a fast loop for a reduction over the LAST dimensions. Over the
//! height it takes the general one, which finds the output element of every
//! input element with a division and a remainder and then adds to it in
//! memory. A row of the map belongs to a row of the output, so whole rows are
//! added instead, in lanes.
//!
//! The rows are added top to bottom, as candle meets them, and scaled by its
//! own factor, so the result is BIT-IDENTICAL (`tests::matches_candle`).

use std::mem::MaybeUninit;

use candle_core::{CpuStorage, CustomOp1, Layout, Result, Shape, Tensor};

struct MeanHeight;

impl CustomOp1 for MeanHeight {
    fn name(&self) -> &'static str {
        "ffai-carmenta-mean-height"
    }

    fn cpu_fwd(&self, st: &CpuStorage, l: &Layout) -> Result<(CpuStorage, Shape)> {
        let CpuStorage::F32(inp) = st else {
            candle_core::bail!("ffai-carmenta-mean-height: f32 only")
        };
        let Some((o0, o1)) = l.contiguous_offsets() else {
            candle_core::bail!("ffai-carmenta-mean-height: non-contiguous input")
        };
        let (b, c, h, w) = l.shape().dims4()?;
        if h == 0 || w == 0 {
            candle_core::bail!("ffai-carmenta-mean-height: empty map {:?}", l.shape())
        }
        // SAFETY: the output has one row per plane of the input, and
        // `mean_rows` writes all of the row it is given.
        #[allow(unsafe_code)]
        let out = unsafe {
            crate::uninit::vec_filled_by(b * c * w, |out| {
                for (out, plane) in out.chunks_exact_mut(w).zip(inp[o0..o1].chunks_exact(h * w)) {
                    mean_rows(plane, out);
                }
            })
        };
        Ok((CpuStorage::F32(out), (b, c, 1, w).into()))
    }
}

/// `out[x]` is the mean of column `x` of `plane`, whose rows are as long as
/// `out`. All of `out` is written.
fn mean_rows(plane: &[f32], out: &mut [MaybeUninit<f32>]) {
    let w = out.len();
    let scale = (1.0 / (plane.len() / w) as f64) as f32;
    // Candle starts each sum from zero. Starting from the first row differs
    // only where every value is a negative zero, and the `+ 0.0` that ends its
    // scaling makes that a positive one again.
    let out = out.write_copy_of_slice(&plane[..w]);
    for row in plane[w..].chunks_exact(w) {
        for (o, &x) in out.iter_mut().zip(row) {
            *o += x;
        }
    }
    for o in out {
        *o = *o * scale + 0.0;
    }
}

/// `x.mean_keepdim(2)` of a `(b, c, h, w)` map.
pub fn mean_height(x: &Tensor) -> Result<Tensor> {
    let (_, _, h, w) = x.dims4()?;
    if h > 0 && w > 0 && x.dtype() == candle_core::DType::F32 && x.device().is_cpu() {
        return x.contiguous()?.apply_op1_no_bwd(&MeanHeight);
    }
    x.mean_keepdim(2)
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;

    #[test]
    fn matches_candle() {
        for (b, c, h, w) in [(1, 5, 12, 80), (2, 3, 3, 61), (1, 4, 1, 9), (3, 1, 7, 1), (1, 2, 6, 7)] {
            let v: Vec<f32> = (0..b * c * h * w)
                .map(|i| match i * 7919 % 13 {
                    0 => -0.0,
                    k => (i * 37 % 101) as f32 * 0.173 - k as f32,
                })
                .collect();
            for v in [v, vec![-0.0; b * c * h * w]] {
                let x = Tensor::from_vec(v, (b, c, h, w), &Device::Cpu).unwrap();
                let (got, want) = (mean_height(&x).unwrap(), x.mean_keepdim(2).unwrap());
                assert_eq!(got.dims(), want.dims());
                let bits = |t: &Tensor| -> Vec<u32> {
                    t.flatten_all().unwrap().to_vec1::<f32>().unwrap().iter().map(|v| v.to_bits()).collect()
                };
                assert_eq!(bits(&got), bits(&want), "{b}x{c}x{h}x{w}");
            }
        }
    }
}
