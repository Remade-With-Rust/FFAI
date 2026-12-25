//! The two primitives the depth head needs and the detect graph never did.
//!
//! Both are gated against fixtures dumped from `PyTorch` itself
//! (`corpora/refs/fixtures/diana_depth_ops.json`), not against a reading of
//! the documentation. That distinction earned its place elsewhere in this
//! crate: an FMA that passed a 1e-6 unit test still breached a full-graph
//! oracle, because the unit test and the graph disagreed about what "the same
//! function" meant.

use candle_core::{Result, Tensor};

/// Bilinear upsample by exactly 2, with `PyTorch`'s `align_corners=True`.
///
/// # Why this convention and not the other one
///
/// Ultralytics' `Depth.forward` says it plainly: *"`align_corners=True` is baked
/// into the released depth weights."* It is therefore not a free choice, and
/// the two conventions differ in a way that will not fail loudly.
///
/// * `align_corners=True` maps output pixel `i` to input coordinate
///   `i * (in - 1) / (out - 1)` — the corner SAMPLES are pinned, so the first
///   and last output pixels equal the first and last input pixels exactly.
/// * The half-pixel convention used by most resize code maps `i` to
///   `(i + 0.5) * in / out - 0.5`, which pins the corner AREAS instead.
///
/// At `scale_factor = 2` and an input width of 4 the two disagree by up to
/// half an input pixel, and the depth head applies this twice — once per
/// pyramid level — so the error compounds before anything downstream can
/// notice. A depth map shifted by a pixel still looks like a depth map.
///
/// With `out = 2 * in`, the factor is `(in - 1) / (2 * in - 1)`, which is NOT
/// 0.5 — that is the whole subtlety, and it is why this is a named function
/// with a fixture rather than three lines inline.
pub fn bilinear2x_align_corners(x: &Tensor) -> Result<Tensor> {
    let (n, c, h, w) = x.dims4()?;
    let (oh, ow) = (h * 2, w * 2);
    let xs = x.flatten_all()?.to_vec1::<f32>()?;
    // SAFETY: the loops below write every row of every plane.
    #[allow(unsafe_code)]
    let mut out = unsafe { crate::cpuop::uninit_f32(n * c * oh * ow) };

    // Corner-pinned scale. Guard the degenerate 1-pixel axis, where the
    // formula divides by zero and every output must simply repeat the input.
    let sy = if oh > 1 { (h as f32 - 1.0) / (oh as f32 - 1.0) } else { 0.0 };
    let sx = if ow > 1 { (w as f32 - 1.0) / (ow as f32 - 1.0) } else { 0.0 };

    // The two source columns and their weights depend on `ox` alone, so they
    // are worked out once and not for every row of every channel.
    let columns: Vec<Column> = (0..ow)
        .map(|ox| {
            let (x0u, tx) = ffai_core::fastmath::floor_frac_nonneg(ox as f32 * sx);
            let x0 = (x0u as usize).min(w - 1);
            Column { x0, x1: (x0 + 1).min(w - 1), near: 1.0 - tx, far: tx }
        })
        .collect();

    // The two source rows an output row mixes, already interpolated along x.
    // They are neighbours, so their parity tells which slot holds which, and a
    // row stays there for every output row that reads it.
    let mut lerped = [vec![0f32; ow], vec![0f32; ow]];
    for plane in 0..n * c {
        let src = &xs[plane * h * w..(plane + 1) * h * w];
        let dst = &mut out[plane * oh * ow..(plane + 1) * oh * ow];
        let mut held = [usize::MAX; 2];
        for oy in 0..oh {
            let fy = oy as f32 * sy;
            let (y0u, ty) = ffai_core::fastmath::floor_frac_nonneg(fy);
            // `.min(h - 1)` is a no-op on the VALUE — `fy <= h - 1` because
            // `sy` is corner-pinned — but the compiler cannot derive that from
            // the float arithmetic, and it is the fact bounds-check elimination
            // needs. It also closes a real hole: if `oy * sy` lands a hair above
            // `h - 1` in f32, the old code indexed out of bounds and panicked.
            let y0 = (y0u as usize).min(h - 1);
            let y1 = (y0 + 1).min(h - 1);
            for y in [y0, y1] {
                if held[y % 2] != y {
                    held[y % 2] = y;
                    let row = &src[y * w..][..w];
                    for (d, k) in lerped[y % 2].iter_mut().zip(&columns) {
                        // SAFETY: `x0` and `x1` were limited to `w - 1` when
                        // the table was built, and the row is `w` long.
                        #[allow(unsafe_code)]
                        let (a, b) = unsafe { (*row.get_unchecked(k.x0), *row.get_unchecked(k.x1)) };
                        *d = a * k.near + b * k.far;
                    }
                }
            }
            let (top, bot) = (&lerped[y0 % 2], &lerped[y1 % 2]);
            let drow = &mut dst[oy * ow..][..ow];
            for ((d, &top), &bot) in drow.iter_mut().zip(top).zip(bot) {
                *d = top * (1.0 - ty) + bot * ty;
            }
        }
    }
    Tensor::from_vec(out, (n, c, oh, ow), x.device())
}

/// Where one output column of the upsample reads, and with what weights.
struct Column {
    x0: usize,
    x1: usize,
    near: f32,
    far: f32,
}

/// `ConvTranspose2d` with `kernel = stride = 2`, `padding = 0`.
///
/// The easy half of this module. Because stride equals kernel size the output
/// tiles never overlap, so there is no accumulation and no scatter: each input
/// pixel contributes exactly one 2x2 output block, and each output pixel is
/// touched exactly once. That makes it a gather —
///
/// ```text
/// out[oc][2*y + ky][2*x + kx] = bias[oc] + sum_ic in[ic][y][x] * w[ic][oc][ky][kx]
/// ```
///
/// — which is a plain reduction over input channels, not the general
/// transposed-convolution accumulation.
///
/// Weight layout is `PyTorch`'s for this op: `[in_channels, out_channels, kh,
/// kw]`, with `in` FIRST. That is transposed relative to `Conv2d`'s
/// `[out, in, kh, kw]` and is exactly the kind of thing that produces a
/// plausible-looking wrong answer, so the fixture below pins it.
pub fn convtranspose2x(x: &Tensor, weight: &Tensor, bias: Option<&Tensor>) -> Result<Tensor> {
    let (n, c_in, h, w) = x.dims4()?;
    let (wc_in, c_out, kh, kw) = weight.dims4()?;
    debug_assert_eq!(wc_in, c_in, "convtranspose2x: weight is [in, out, kh, kw]");
    debug_assert!(kh == 2 && kw == 2, "convtranspose2x implements k=2 s=2 only");

    let xs = x.flatten_all()?.to_vec1::<f32>()?;
    let ws = weight.flatten_all()?.to_vec1::<f32>()?;
    let bs = match bias {
        Some(b) => b.flatten_all()?.to_vec1::<f32>()?,
        None => vec![0f32; c_out],
    };
    let (oh, ow) = (h * 2, w * 2);
    let dims = (n, c_in, c_out, h, w);
    #[cfg(target_arch = "x86_64")]
    if crate::silu::avx2_enabled() {
        // SAFETY: `avx2_enabled()` verified AVX2 at runtime.
        #[allow(unsafe_code)]
        let out = unsafe { convtranspose2x_tiles(&xs, &ws, &bs, dims) };
        return Tensor::from_vec(out, (n, c_out, oh, ow), x.device());
    }
    Tensor::from_vec(convtranspose2x_rows(&xs, &ws, &bs, dims), (n, c_out, oh, ow), x.device())
}

/// Input columns in one tile of [`convtranspose2x_tiles`].
#[cfg(target_arch = "x86_64")]
const TILE: usize = 16;

/// [`convtranspose2x_rows`] in tiles of [`TILE`] input columns, whose four
/// times two accumulator registers never leave the CPU while the input
/// channels pass.
///
/// The input rows of a tile are packed side by side first: every output
/// channel reads them, and in the tensor they lie one whole plane apart. A
/// last tile that would run over the row starts early instead; the columns it
/// repeats get the same values again. Each element is `bias + sum_ic in[ic] *
/// w[ic]`, `ic` ascending, a multiply and an add that each round, as in the
/// row form.
///
/// aarch64 and wasm32 keep the row form, which vectorizes from source.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(unsafe_code)]
fn convtranspose2x_tiles(
    xs: &[f32],
    ws: &[f32],
    bs: &[f32],
    (n, c_in, c_out, h, w): (usize, usize, usize, usize, usize),
) -> Vec<f32> {
    let (hw, ow) = (h * w, w * 2);
    // SAFETY: the tiles cover every column of every row of every output
    // channel, and each writes all of its elements.
    let mut out = unsafe { crate::cpuop::uninit_f32(n * c_out * hw * 4) };
    if out.is_empty() {
        return out;
    }
    // The kernels of one output channel next to each other, in the order the
    // tile reads them.
    let ws = &ws[..c_in * c_out * 4];
    let mut taps = Vec::with_capacity(c_in * c_out);
    for oc in 0..c_out {
        taps.extend((0..c_in).map(|ic| {
            let k = &ws[(ic * c_out + oc) * 4..][..4];
            [k[0], k[1], k[2], k[3]]
        }));
    }
    let mut panel = vec![[0f32; TILE]; c_in];
    for (b, dst) in out.chunks_exact_mut(c_out * hw * 4).enumerate() {
        let planes = &xs[b * c_in * hw..][..c_in * hw];
        for y in 0..h {
            for x in (0..w).step_by(TILE) {
                let x = x.min(w.saturating_sub(TILE));
                for (ic, p) in panel.iter_mut().enumerate() {
                    let row = &planes[ic * hw + y * w..][..w];
                    match row[x..].first_chunk() {
                        Some(whole) => *p = *whole,
                        // Narrower than a tile: the zeros behind it are not read back.
                        None => p[..w].copy_from_slice(row),
                    }
                }
                for oc in 0..c_out {
                    let (top, bottom) = dst[oc * hw * 4 + 2 * y * ow..][..2 * ow].split_at_mut(ow);
                    let (top, bottom) = (&mut top[2 * x..], &mut bottom[2 * x..]);
                    let k = &taps[oc * c_in..][..c_in];
                    if let (Some(top), Some(bottom)) = (top.first_chunk_mut(), bottom.first_chunk_mut()) {
                        tile_avx2(&panel, k, bs[oc], top, bottom);
                    } else {
                        let (mut t, mut u) = ([0f32; 2 * TILE], [0f32; 2 * TILE]);
                        tile_avx2(&panel, k, bs[oc], &mut t, &mut u);
                        top.copy_from_slice(&t[..ow]);
                        bottom.copy_from_slice(&u[..ow]);
                    }
                }
            }
        }
    }
    out
}

/// One tile of one output channel: `TILE` columns of all the input channels
/// in `panel`, their kernels in `taps`, and the two output rows.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(unsafe_code)]
fn tile_avx2(panel: &[[f32; TILE]], taps: &[[f32; 4]], bias: f32, top: &mut [f32; 2 * TILE], bottom: &mut [f32; 2 * TILE]) {
    #[allow(clippy::wildcard_imports)]
    use std::arch::x86_64::*;

    let start = _mm256_set1_ps(bias);
    let (mut a0, mut a1, mut a2, mut a3) = ([start; 2], [start; 2], [start; 2], [start; 2]);
    for (p, k) in panel.iter().zip(taps) {
        // SAFETY: the two loads cover the 16 floats of `p`.
        let v = unsafe { [_mm256_loadu_ps(p.as_ptr()), _mm256_loadu_ps(p.as_ptr().add(8))] };
        let add = |a: &mut [__m256; 2], k: f32| {
            let k = _mm256_set1_ps(k);
            a[0] = _mm256_add_ps(a[0], _mm256_mul_ps(v[0], k));
            a[1] = _mm256_add_ps(a[1], _mm256_mul_ps(v[1], k));
        };
        add(&mut a0, k[0]);
        add(&mut a1, k[1]);
        add(&mut a2, k[2]);
        add(&mut a3, k[3]);
    }
    // `dst = [a[0], b[0], a[1], b[1], ..]`: the unpacks pair within each half
    // of a register, the permutes put the halves in order.
    let interleave = |dst: &mut [f32; 2 * TILE], a: [__m256; 2], b: [__m256; 2]| {
        for i in 0..2 {
            let (lo, hi) = (_mm256_unpacklo_ps(a[i], b[i]), _mm256_unpackhi_ps(a[i], b[i]));
            // SAFETY: `i < 2`, so the two stores end at `16 * i + 16 <= 32`,
            // the length of `dst`.
            unsafe {
                _mm256_storeu_ps(dst.as_mut_ptr().add(16 * i), _mm256_permute2f128_ps::<0x20>(lo, hi));
                _mm256_storeu_ps(dst.as_mut_ptr().add(16 * i + 8), _mm256_permute2f128_ps::<0x31>(lo, hi));
            }
        }
    };
    interleave(top, a0, a1);
    interleave(bottom, a2, a3);
}

/// [`convtranspose2x`] over plain slices, whole rows at a time.
///
/// The four sums of a 2x2 tile are independent, and each is `bias + sum_ic
/// in[ic] * w[ic]` with `ic` ascending. Written per pixel, the channel loop is
/// innermost: every step strides one whole plane, checks its bounds, and adds
/// to four scalars the compiler cannot lane. Here one input ROW is added to
/// four accumulator rows per channel, so every step is contiguous and
/// elementwise. Each output element still starts at the bias and takes the
/// same products in the same channel order, so the bits do not move
/// (`rows_match_the_per_pixel_form`).
///
/// The accumulators are one row long, not one plane: they stay in L1 while
/// `c_in` rows stream past them.
fn convtranspose2x_rows(
    xs: &[f32],
    ws: &[f32],
    bs: &[f32],
    (n, c_in, c_out, h, w): (usize, usize, usize, usize, usize),
) -> Vec<f32> {
    let (hw, ow) = (h * w, w * 2);
    let mut out = vec![0f32; n * c_out * hw * 4];
    let mut acc = vec![0f32; 4 * w];
    for b in 0..n {
        let planes = &xs[b * c_in * hw..(b + 1) * c_in * hw];
        for oc in 0..c_out {
            let at = (b * c_out + oc) * hw * 4;
            let dst = &mut out[at..at + hw * 4];
            for y in 0..h {
                acc.fill(bs[oc]);
                let (a01, a23) = acc.split_at_mut(2 * w);
                let (a0, a1) = a01.split_at_mut(w);
                let (a2, a3) = a23.split_at_mut(w);
                for ic in 0..c_in {
                    let row = &planes[ic * hw + y * w..][..w];
                    let k = &ws[(ic * c_out + oc) * 4..][..4];
                    add_scaled4(row, [k[0], k[1], k[2], k[3]], a0, a1, a2, a3);
                }
                let (top, bottom) = dst[2 * y * ow..][..2 * ow].split_at_mut(ow);
                interleave_pairs(top, a0, a1);
                interleave_pairs(bottom, a2, a3);
            }
        }
    }
    out
}

/// `a_t[i] += row[i] * k[t]` for the four taps `t` of one 2x2 kernel.
///
/// The accumulators arrive as separate `&mut` parameters because that is what
/// tells the compiler they cannot overlap each other or the row.
fn add_scaled4(row: &[f32], k: [f32; 4], a0: &mut [f32], a1: &mut [f32], a2: &mut [f32], a3: &mut [f32]) {
    let n = row.len();
    let (a0, a1, a2, a3) = (&mut a0[..n], &mut a1[..n], &mut a2[..n], &mut a3[..n]);
    for i in 0..n {
        let v = row[i];
        a0[i] += v * k[0];
        a1[i] += v * k[1];
        a2[i] += v * k[2];
        a3[i] += v * k[3];
    }
}

/// `dst = [a[0], b[0], a[1], b[1], ..]`.
fn interleave_pairs(dst: &mut [f32], a: &[f32], b: &[f32]) {
    for (d, (&p, &q)) in dst.chunks_exact_mut(2).zip(a.iter().zip(b)) {
        d[0] = p;
        d[1] = q;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;

    fn fixture() -> serde_json::Value {
        let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(|p| p.parent())
            .unwrap()
            .join("corpora/refs/fixtures/diana_depth_ops.json");
        serde_json::from_str(&std::fs::read_to_string(p).expect("depth op fixture")).unwrap()
    }

    fn floats(v: &serde_json::Value) -> Vec<f32> {
        v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap() as f32).collect()
    }

    fn dims(v: &serde_json::Value) -> (usize, usize, usize, usize) {
        let d: Vec<usize> = v.as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
        (d[0], d[1], d[2], d[3])
    }

    #[test]
    fn bilinear_matches_pytorch_align_corners() {
        let f = fixture();
        let b = &f["bilinear"];
        let x = Tensor::from_vec(floats(&b["input"]), dims(&b["in_shape"]), &Device::Cpu).unwrap();
        let got = bilinear2x_align_corners(&x).unwrap();
        assert_eq!(got.dims4().unwrap(), dims(&b["out_shape"]));
        let g = got.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let e = floats(&b["expect"]);
        for (i, (a, b)) in g.iter().zip(&e).enumerate() {
            assert!(
                (a - b).abs() < 1e-6,
                "bilinear diverges at {i}: {a} vs {b} — check align_corners, \
                 the scale is (in-1)/(out-1), NOT 0.5"
            );
        }
    }

    #[test]
    fn convtranspose_matches_pytorch() {
        let f = fixture();
        let c = &f["convtranspose"];
        let x = Tensor::from_vec(floats(&c["input"]), dims(&c["in_shape"]), &Device::Cpu).unwrap();
        let w = Tensor::from_vec(floats(&c["weight"]), dims(&c["weight_shape"]), &Device::Cpu).unwrap();
        let bias = floats(&c["bias"]);
        let bt = Tensor::from_vec(bias.clone(), (bias.len(),), &Device::Cpu).unwrap();
        let got = convtranspose2x(&x, &w, Some(&bt)).unwrap();
        assert_eq!(got.dims4().unwrap(), dims(&c["out_shape"]));
        let g = got.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let e = floats(&c["expect"]);
        for (i, (a, b)) in g.iter().zip(&e).enumerate() {
            assert!(
                (a - b).abs() < 1e-5,
                "convtranspose diverges at {i}: {a} vs {b} — weight layout is \
                 [in, out, kh, kw], transposed from Conv2d's"
            );
        }
    }

    /// A 1-pixel axis divides by zero in the corner-pinned formula. PyTorch
    /// returns the input value everywhere; so must we.
    #[test]
    fn bilinear_handles_degenerate_axis() {
        let x = Tensor::from_vec(vec![3.5f32, -1.25], (1, 2, 1, 1), &Device::Cpu).unwrap();
        let got = bilinear2x_align_corners(&x).unwrap();
        assert_eq!(got.dims4().unwrap(), (1, 2, 2, 2));
        let g = got.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        assert_eq!(&g[..4], &[3.5, 3.5, 3.5, 3.5]);
        assert_eq!(&g[4..], &[-1.25, -1.25, -1.25, -1.25]);
    }

    /// The upsample with every column worked out in place: the oracle of the
    /// column table.
    fn bilinear2x_scalar(xs: &[f32], (n, c, h, w): (usize, usize, usize, usize)) -> Vec<f32> {
        let (oh, ow) = (h * 2, w * 2);
        let sy = (h as f32 - 1.0) / (oh as f32 - 1.0);
        let sx = (w as f32 - 1.0) / (ow as f32 - 1.0);
        let mut out = Vec::with_capacity(n * c * oh * ow);
        for plane in 0..n * c {
            let at = |y: usize, x: usize| xs[(plane * h + y) * w + x];
            for oy in 0..oh {
                let (y0, ty) = ffai_core::fastmath::floor_frac_nonneg(oy as f32 * sy);
                let y0 = (y0 as usize).min(h - 1);
                let y1 = (y0 + 1).min(h - 1);
                for ox in 0..ow {
                    let (x0, tx) = ffai_core::fastmath::floor_frac_nonneg(ox as f32 * sx);
                    let x0 = (x0 as usize).min(w - 1);
                    let x1 = (x0 + 1).min(w - 1);
                    let top = at(y0, x0) * (1.0 - tx) + at(y0, x1) * tx;
                    let bot = at(y1, x0) * (1.0 - tx) + at(y1, x1) * tx;
                    out.push(top * (1.0 - ty) + bot * ty);
                }
            }
        }
        out
    }

    #[test]
    fn bilinear_matches_the_per_pixel_form() {
        for dims in [(1usize, 3usize, 15usize, 20usize), (1, 2, 30, 40), (2, 2, 7, 5), (1, 1, 1, 9), (1, 1, 9, 1), (1, 1, 1, 1)] {
            let (n, c, h, w) = dims;
            let xs = noise(n * c * h * w, 3);
            let x = Tensor::from_vec(xs.clone(), dims, &Device::Cpu).unwrap();
            let got = bilinear2x_align_corners(&x).unwrap().flatten_all().unwrap().to_vec1::<f32>().unwrap();
            assert_same_bits(&got, &bilinear2x_scalar(&xs, dims), &format!("{dims:?}"));
        }
    }

    /// The per-pixel form the row form replaced, kept as its oracle.
    fn convtranspose2x_scalar(
        xs: &[f32],
        ws: &[f32],
        bs: &[f32],
        (n, c_in, c_out, h, w): (usize, usize, usize, usize, usize),
    ) -> Vec<f32> {
        let (oh, ow) = (h * 2, w * 2);
        let mut out = vec![0f32; n * c_out * oh * ow];
        for b in 0..n {
            for oc in 0..c_out {
                let dst = &mut out[((b * c_out) + oc) * oh * ow..((b * c_out) + oc + 1) * oh * ow];
                for y in 0..h {
                    for x in 0..w {
                        let mut acc = [bs[oc]; 4];
                        for ic in 0..c_in {
                            let v = xs[((b * c_in) + ic) * h * w + y * w + x];
                            for (t, a) in acc.iter_mut().enumerate() {
                                *a += v * ws[(ic * c_out + oc) * 4 + t];
                            }
                        }
                        for (t, a) in acc.iter().enumerate() {
                            dst[(2 * y + t / 2) * ow + 2 * x + t % 2] = *a;
                        }
                    }
                }
            }
        }
        out
    }

    /// Values with no structure a wrong index could hide behind.
    fn noise(n: usize, mut seed: u32) -> Vec<f32> {
        (0..n)
            .map(|_| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (seed >> 8) as f32 / 8_388_608.0 - 1.0
            })
            .collect()
    }

    fn assert_same_bits(got: &[f32], want: &[f32], what: &str) {
        assert_eq!(got.len(), want.len(), "{what}: length");
        for (i, (a, b)) in got.iter().zip(want).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "{what} element {i}: {a} vs {b}");
        }
    }

    /// Same products, same order: equal to the bit, at widths with and without
    /// a vector remainder.
    #[test]
    fn rows_match_the_per_pixel_form() {
        for &(n, c_in, c_out, h, w) in &[
            (1, 16, 16, 7, 10),
            (1, 5, 3, 3, 1),
            (2, 3, 4, 2, 13),
            (1, 1, 1, 1, 1),
            (1, 32, 8, 4, 40),
            (1, 7, 2, 5, 19),
            (2, 4, 3, 2, 16),
            (1, 3, 5, 3, 17),
        ] {
            let xs = noise(n * c_in * h * w, 7);
            let ws = noise(c_in * c_out * 4, 11);
            let bs = noise(c_out, 13);
            let dims = (n, c_in, c_out, h, w);
            let want = convtranspose2x_scalar(&xs, &ws, &bs, dims);
            assert_same_bits(&convtranspose2x_rows(&xs, &ws, &bs, dims), &want, &format!("rows {dims:?}"));
            #[cfg(target_arch = "x86_64")]
            if crate::silu_avx2::available() {
                // SAFETY: AVX2 checked above.
                #[allow(unsafe_code)]
                let got = unsafe { convtranspose2x_tiles(&xs, &ws, &bs, dims) };
                assert_same_bits(&got, &want, &format!("tiles {dims:?}"));
            }
        }
    }
}
