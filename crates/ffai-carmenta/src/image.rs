//! Image preprocessing for the det+rec core: grayscale conversion, bilinear
//! resize, CRAFT normalization, CRNN crop preparation. All pure CPU-side
//! math on `f32` buffers; tensors are built at the boundary.

use core::sync::atomic::{AtomicUsize, Ordering};

use candle_core::{Device, Result as CandleResult, Tensor};
use ffai_core::error::{Error, Result};
use ffai_core::types::{ImageBuffer, PixelFormat};

/// The number of pixels `img` claims, once its buffer is known to hold them.
///
/// Every reader below indexes the buffer by width and height, so a buffer that
/// is too short is refused here, as an error, before one of them panics on it.
/// The product is taken in 64 bits: a `u32` one wraps for the largest images.
/// An image without pixels is refused too: a resize has nothing to sample.
pub fn checked_pixels(img: &ImageBuffer) -> Result<usize> {
    let data = &img.data;
    let bpp = match img.format {
        PixelFormat::Gray8 => 1,
        PixelFormat::Rgb8 => 3,
        PixelFormat::Rgba8 => 4,
    };
    let pixels = u64::from(img.width) * u64::from(img.height);
    if pixels == 0 {
        return Err(Error::Other(format!("a {}x{} image has no pixels", img.width, img.height)));
    }
    if ((data.len() / bpp) as u64) < pixels {
        return Err(Error::Other(format!(
            "a {}x{} {:?} image needs {pixels} pixels and its buffer holds {}",
            img.width,
            img.height,
            img.format,
            data.len() / bpp
        )));
    }
    Ok(pixels as usize)
}

/// Grayscale plane (0..255 f32) from any supported pixel format, ITU-R 601
/// luma coefficients — the same conversion cv2's BGR2GRAY applies in the
/// reference pipeline.
///
/// An image without pixels, or whose buffer is shorter than its size claims, is
/// an error (see [`checked_pixels`]).
pub fn to_gray_f32(img: &ImageBuffer) -> Result<Vec<f32>> {
    let data = &img.data;
    let n = checked_pixels(img)?;
    // By index: walking `chunks_exact(3)` instead was counted at 2 % more
    // instructions for this loop, which the compiler widens either way.
    Ok(match img.format {
        PixelFormat::Gray8 => data[..n].iter().map(|&p| f32::from(p)).collect(),
        PixelFormat::Rgb8 => (0..n).map(|i| luma(data[3 * i], data[3 * i + 1], data[3 * i + 2])).collect(),
        PixelFormat::Rgba8 => (0..n).map(|i| luma(data[4 * i], data[4 * i + 1], data[4 * i + 2])).collect(),
    })
}

/// ITU-R 601 luma of one pixel, 0..255.
#[inline(always)]
pub(crate) fn luma(r: u8, g: u8, b: u8) -> f32 {
    0.299 * f32::from(r) + 0.587 * f32::from(g) + 0.114 * f32::from(b)
}

/// Bilinear resize of a single-channel plane, `align_corners=false` semantics
/// (the PyTorch/OpenCV default this whole lineage was trained under).
#[must_use] 
pub fn resize_bilinear(src: &[f32], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<f32> {
    if sw == dw && sh == dh {
        return src.to_vec();
    }
    let sx = sw as f32 / dw as f32;
    let sy = sh as f32 / dh as f32;
    let mut out = vec![0f32; dw * dh];
    for oy in 0..dh {
        let fy = ((oy as f32 + 0.5) * sy - 0.5).max(0.0);
        let (fy_i, wy) = ffai_core::fastmath::floor_frac_nonneg(fy);
        let y0 = (fy_i as usize).min(sh - 1);
        let y1 = (y0 + 1).min(sh - 1);
        // Row slices of EXACTLY `sw`, taken once per output row. `x0` and `x1`
        // are both `.min(sw - 1)`, so against a slice whose length the compiler
        // knows is `sw` the index is provably in range and the per-pixel
        // `panic_bounds_check` goes away. Same elements, same order: `row0[x]`
        // IS `src[y0 * sw + x]`.
        let row0 = &src[y0 * sw..][..sw];
        let row1 = &src[y1 * sw..][..sw];
        let drow = &mut out[oy * dw..][..dw];
        for ox in 0..dw {
            let fx = ((ox as f32 + 0.5) * sx - 0.5).max(0.0);
            let (fx_i, wx) = ffai_core::fastmath::floor_frac_nonneg(fx);
            let x0 = (fx_i as usize).min(sw - 1);
            let x1 = (x0 + 1).min(sw - 1);
            let top = row0[x0] * (1.0 - wx) + row0[x1] * wx;
            let bot = row1[x0] * (1.0 - wx) + row1[x1] * wx;
            drow[ox] = top * (1.0 - wy) + bot * wy;
        }
    }
    out
}

/// Where each output column of a bilinear resize from `sw` to `dw` columns
/// reads: the left of its two neighbouring source columns, and the fraction
/// between them.
///
/// It depends on the column alone, so one table serves every row and channel.
fn bilinear_columns(sw: usize, dw: usize) -> (Vec<u32>, Vec<f32>) {
    let sx = sw as f32 / dw as f32;
    (0..dw)
        .map(|ox| {
            let fx = ((ox as f32 + 0.5) * sx - 0.5).max(0.0);
            let (fx_i, wx) = ffai_core::fastmath::floor_frac_nonneg(fx);
            (fx_i.min(sw as u32 - 1), wx)
        })
        .unzip()
}

/// One channel of an interleaved `u8` row as `f32`, with its last value
/// repeated once behind it: `out` is one longer than the row has pixels.
///
/// The repeat is the edge rule of the resize. The right neighbour of the last
/// column is that column itself, and with the copy in place it is simply the
/// next element, as it is for every other column.
fn widen_channel(src: &[u8], bpp: usize, c: usize, out: &mut [f32]) {
    let n = out.len() - 1;
    debug_assert_eq!(src.len(), n * bpp);
    #[cfg_attr(not(target_arch = "x86_64"), allow(unused_mut))]
    let mut done = 0;
    #[cfg(target_arch = "x86_64")]
    if (1..=4).contains(&bpp) && c < bpp && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 was just detected.
        #[allow(unsafe_code)]
        unsafe {
            done = widen_channel_avx2(src, bpp, c, out);
        }
    }
    for (o, p) in out[done..n].iter_mut().zip(src[done * bpp..].chunks_exact(bpp)) {
        *o = f32::from(p[c]);
    }
    out[n] = out[n - 1];
}

/// Eight pixels a step while whole 16-byte loads fit; returns how many pixels
/// were written. A byte shuffle picks the channel out of four pixels and
/// zero-extends it in the same instruction. `u8 -> f32` is exact.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(unsafe_code)]
fn widen_channel_avx2(src: &[u8], bpp: usize, c: usize, out: &mut [f32]) -> usize {
    use std::arch::x86_64::*;
    assert!((1..=4).contains(&bpp) && c < bpp);
    let pick: [i8; 16] =
        std::array::from_fn(|i| if i % 4 == 0 { (c + i / 4 * bpp) as i8 } else { -1 });
    // SAFETY: `pick` is sixteen bytes.
    let pick = _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(pick.as_ptr().cast()) });
    let mut i = 0;
    while i + 8 <= out.len() && (i + 4) * bpp + 16 <= src.len() {
        // SAFETY: the loop condition bounds the second, higher load by the end
        // of `src` and the store by the end of `out`.
        unsafe {
            let p = src.as_ptr().add(i * bpp);
            let px = _mm256_inserti128_si256::<1>(
                _mm256_castsi128_si256(_mm_loadu_si128(p.cast())),
                _mm_loadu_si128(p.add(4 * bpp).cast()),
            );
            let v = _mm256_cvtepi32_ps(_mm256_shuffle_epi8(px, pick));
            _mm256_storeu_ps(out.as_mut_ptr().add(i), v);
        }
        i += 8;
    }
    i
}

/// One output row of a bilinear resize from its two source rows, each padded
/// by [`widen_channel`]'s repeat. The scalar form, and the oracle of the lanes.
fn bilinear_row(row0: &[f32], row1: &[f32], left: &[u32], wx: &[f32], wy: f32, out: &mut [f32]) {
    for ((d, &x), &wx) in out.iter_mut().zip(left).zip(wx) {
        let x = x as usize;
        let top = row0[x] * (1.0 - wx) + row0[x + 1] * wx;
        let bot = row1[x] * (1.0 - wx) + row1[x + 1] * wx;
        *d = top * (1.0 - wy) + bot * wy;
    }
}

/// [`bilinear_row`] eight columns a step; returns how many it wrote.
///
/// The two neighbours of a column are adjacent, so one 8-byte load fetches
/// both and a shuffle sorts the lefts from the rights: eight loads a row, and
/// no gather, which would take four and is slow on several cores. Products
/// and sums are the scalar ones, unfused, in the same order: the same bits.
/// aarch64 and wasm32 keep the scalar row.
///
/// # Safety
/// The CPU must support AVX2, and every entry of `left` must be below the last
/// index of both rows. (`left`, `wx` and `out` may have any lengths.)
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(unsafe_code)]
unsafe fn bilinear_row_avx2(
    row0: &[f32],
    row1: &[f32],
    left: &[u32],
    wx: &[f32],
    wy: f32,
    out: &mut [f32],
) -> usize {
    use std::arch::x86_64::*;
    let one = _mm256_set1_ps(1.0);
    let (vwy, vwy1) = (_mm256_set1_ps(wy), _mm256_set1_ps(1.0 - wy));
    // `(left values, right values)` of the eight columns `x`.
    let neighbours = |row: &[f32], x: &[u32; 8]| {
        let two = |i: usize| {
            // SAFETY: the caller's contract puts every entry of `left` below
            // the row's last index, so element `x` and the one after it are
            // both inside.
            let at = |i: usize| unsafe {
                row.as_ptr().add(x[i] as usize).cast::<f64>().read_unaligned()
            };
            _mm_castpd_ps(_mm_set_pd(at(i + 1), at(i)))
        };
        let (a, b) = (_mm256_set_m128(two(4), two(0)), _mm256_set_m128(two(6), two(2)));
        (_mm256_shuffle_ps::<0b10_00_10_00>(a, b), _mm256_shuffle_ps::<0b11_01_11_01>(a, b))
    };
    let mut done = 0;
    let blocks = left.as_chunks::<8>().0.iter().zip(wx.as_chunks::<8>().0);
    for ((x, wx), out) in blocks.zip(out.as_chunks_mut::<8>().0) {
        debug_assert!(x.iter().all(|&x| (x as usize) + 1 < row0.len().min(row1.len())));
        // SAFETY: `wx` is eight floats.
        let w = unsafe { _mm256_loadu_ps(wx.as_ptr()) };
        let w1 = _mm256_sub_ps(one, w);
        let mix = |row: &[f32]| {
            let (l, r) = neighbours(row, x);
            _mm256_add_ps(_mm256_mul_ps(l, w1), _mm256_mul_ps(r, w))
        };
        let (top, bot) = (mix(row0), mix(row1));
        let v = _mm256_add_ps(_mm256_mul_ps(top, vwy1), _mm256_mul_ps(bot, vwy));
        // SAFETY: `out` is eight floats.
        unsafe { _mm256_storeu_ps(out.as_mut_ptr(), v) };
        done += 8;
    }
    done
}

/// Bilinear resize that samples ONE CHANNEL of an interleaved `u8` image
/// directly, without materialising an `f32` plane of the source first.
///
/// Arithmetically identical to `resize_bilinear(&plane, ..)` where
/// `plane[i] = f32::from(src[i * bpp + c])`: `u8 -> f32` is exact, and the same
/// four taps are combined by the same operations in the same order — the
/// `resize_u8_matches_plane_path` test asserts that bit for bit rather than
/// trusting the argument.
///
/// What it saves is the plane. `mobiledet_input` built one per channel, three
/// times per page, at SOURCE resolution — `w * h * 4` bytes that existed only
/// to hold a cast. On a 1240x1754 page that is 8.7 MB of peak apiece, and peak
/// is the whole budget on wasm32, where linear memory only ever grows.
#[must_use]
pub fn resize_bilinear_u8(
    src: &[u8],
    bpp: usize,
    c: usize,
    sw: usize,
    sh: usize,
    dw: usize,
    dh: usize,
) -> Vec<f32> {
    let sy = sh as f32 / dh as f32;
    assert!(c < bpp, "channel {c} is outside a {bpp}-byte pixel");
    let (left, wx) = bilinear_columns(sw, dw);
    // What the unchecked loads of the vector row rely on: with the repeated
    // last value, `x` and `x + 1` are both inside a widened row.
    assert!(left.iter().all(|&x| (x as usize) < sw));
    #[cfg(target_arch = "x86_64")]
    let lanes = std::arch::is_x86_feature_detected!("avx2");
    // The two source rows in use, widened to `f32` once each: neighbouring
    // output rows read the same ones, and an output pixel reads four samples
    // where a source pixel is converted once.
    let mut rows = [vec![0f32; sw + 1], vec![0f32; sw + 1]];
    let mut have = [usize::MAX; 2];
    let load = |y: usize, row: &mut [f32]| {
        widen_channel(&src[y * sw * bpp..][..sw * bpp], bpp, c, row);
    };
    let mut out = vec![0f32; dw * dh];
    for oy in 0..dh {
        let fy = ((oy as f32 + 0.5) * sy - 0.5).max(0.0);
        let (fy_i, wy) = ffai_core::fastmath::floor_frac_nonneg(fy);
        let y0 = (fy_i as usize).min(sh - 1);
        let y1 = (y0 + 1).min(sh - 1);
        if have[0] != y0 {
            if have[1] == y0 {
                rows.swap(0, 1);
                have.swap(0, 1);
            } else {
                load(y0, &mut rows[0]);
                have[0] = y0;
            }
        }
        if y1 != y0 && have[1] != y1 {
            load(y1, &mut rows[1]);
            have[1] = y1;
        }
        let (row0, row1) = (&rows[0], if y1 == y0 { &rows[0] } else { &rows[1] });
        let drow = &mut out[oy * dw..][..dw];
        #[cfg_attr(not(target_arch = "x86_64"), allow(unused_mut))]
        let mut done = 0;
        #[cfg(target_arch = "x86_64")]
        if lanes {
            // SAFETY: AVX2 was detected above, and every entry of `left` is
            // below `sw`, the last index of both rows.
            #[allow(unsafe_code)]
            unsafe {
                done = bilinear_row_avx2(row0, row1, &left, &wx, wy, drow);
            }
        }
        bilinear_row(row0, row1, &left[done..], &wx[done..], wy, &mut drow[done..]);
    }
    out
}

/// Catmull-Rom bicubic resize of a single-channel plane (a = -0.5), the
/// sharpness class of the reference stack's Lanczos crop resizing. Used on
/// the recognition path only; detection keeps bilinear, matching its own
/// reference preprocessing.
#[must_use] 
pub fn resize_bicubic(src: &[f32], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<f32> {
    if sw == dw && sh == dh {
        return src.to_vec();
    }
    fn kernel(x: f32) -> f32 {
        const A: f32 = -0.5;
        let x = x.abs();
        if x < 1.0 {
            (A + 2.0) * x * x * x - (A + 3.0) * x * x + 1.0
        } else if x < 2.0 {
            A * x * x * x - 5.0 * A * x * x + 8.0 * A * x - 4.0 * A
        } else {
            0.0
        }
    }
    let sx = sw as f32 / dw as f32;
    let sy = sh as f32 / dh as f32;
    let clamp = |v: i64, n: usize| v.clamp(0, n as i64 - 1) as usize;
    // Where a column samples and with what weights is the same in every row:
    // worked out once, not `dh` times.
    let columns: Vec<(usize, [f32; 4])> = (0..dw)
        .map(|ox| {
            let fx = (ox as f32 + 0.5) * sx - 0.5;
            let x0 = i64::from(ffai_core::fastmath::floor_i32(fx));
            let wx = std::array::from_fn(|k| kernel(fx - (x0 - 1 + k as i64) as f32));
            // As a column of `wide`, below. `fx > -0.5` always, so the first
            // tap is at -2 or right of it.
            (((x0 - 1).clamp(-2, sw as i64) + 2) as usize, wx)
        })
        .collect();
    // Each source row between copies of its end pixels, so that the four taps
    // of any column are neighbours and no tap needs a clamp of its own.
    let stride = sw + 6;
    let mut wide = Vec::with_capacity(sh * stride);
    for row in src[..sw * sh].chunks_exact(sw) {
        wide.extend_from_slice(&[row[0]; 2]);
        wide.extend_from_slice(row);
        wide.extend_from_slice(&[row[sw - 1]; 4]);
    }
    let mut out = vec![0f32; dw * dh];
    for (oy, drow) in out.chunks_exact_mut(dw).enumerate() {
        let fy = (oy as f32 + 0.5) * sy - 0.5;
        let y0 = i64::from(ffai_core::fastmath::floor_i32(fy));
        let wy: [f32; 4] = std::array::from_fn(|k| kernel(fy - (y0 - 1 + k as i64) as f32));
        let rows: [&[f32]; 4] =
            std::array::from_fn(|k| &wide[clamp(y0 - 1 + k as i64, sh) * stride..][..stride]);
        for (d, (at, wx)) in drow.iter_mut().zip(&columns) {
            let mut acc = 0f32;
            for (row, wyv) in rows.iter().zip(&wy) {
                for (v, wxv) in row[*at..][..4].iter().zip(wx) {
                    acc += v * wyv * wxv;
                }
            }
            *d = acc;
        }
    }
    out
}

/// CRAFT input from a grayscale plane: optional scale (canvas 2560, mag 1.0 —
/// `EasyOCR`'s detect defaults), pad to multiples of 32 with black, replicate
/// grey to RGB, normalize per channel with `ImageNet` mean/std.
///
/// Returns the (1,3,H,W) tensor and the scale that maps ORIGINAL image
/// coordinates to tensor coordinates (boxes divide by it on the way back).
pub fn craft_input(gray: &[f32], w: usize, h: usize, device: &Device) -> Result<(Tensor, f32)> {
    let long_side = w.max(h) as f32;
    craft_input_scaled(gray, w, h, det_effective_scale(long_side), device)
}

/// `craft_input` with the scale supplied explicitly. Oracles use this: a
/// stage oracle must test the NET against its pinned fixture, never the
/// scaling POLICY — adaptive scaling silently re-scaled the 640x640 fixture
/// to 2x and the oracle caught it, which is the whole point of having one.
pub fn craft_input_scaled(
    gray: &[f32],
    w: usize,
    h: usize,
    requested: f32,
    device: &Device,
) -> Result<(Tensor, f32)> {
    const CANVAS: f32 = 2560.0;
    if w == 0 || h == 0 {
        return Err(Error::Other(format!("a {w}x{h} plane has no pixels")));
    }
    let long_side = w.max(h) as f32;
    let scale = requested.min(CANVAS / long_side);

    let (rw, rh) = (((w as f32 * scale) as usize).max(1), ((h as f32 * scale) as usize).max(1));
    let resized = resize_bilinear(gray, w, h, rw, rh);
    let (cw, ch) = (rw.div_ceil(32) * 32, rh.div_ceil(32) * 32);

    // ImageNet mean/std per channel, applied to the grey value replicated to
    // R=G=B; padding is black (0), normalized like any other pixel — exactly
    // what the reference does (pads raw, then normalizes the whole canvas).
    const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
    const STD: [f32; 3] = [0.229, 0.224, 0.225];
    let mut chw = vec![0f32; 3 * cw * ch];
    for (c, plane) in chw.chunks_exact_mut(cw * ch).enumerate() {
        let (mean, std) = (MEAN[c], STD[c]);
        let pad = (0.0 - mean) / std;
        plane.fill(pad);
        for y in 0..rh {
            for x in 0..rw {
                plane[y * cw + x] = (resized[y * rw + x] / 255.0 - mean) / std;
            }
        }
    }
    let t = Tensor::from_vec(chw, (1, 3, ch, cw), device).map_err(candle_err)?;
    Ok((t, scale))
}

/// CRNN input from a grayscale plane crop: resize to height 64 preserving
/// aspect, normalize (x/255 - 0.5)/0.5. Returns (1,1,64,W).
pub fn crnn_input(
    gray: &[f32],
    img_w: usize,
    img_h: usize,
    x0: usize,
    y0: usize,
    x1: usize,
    y1: usize,
    device: &Device,
) -> Result<Tensor> {
    let (x1, y1) = (x1.min(img_w), y1.min(img_h));
    if x1 <= x0 + 1 || y1 <= y0 + 1 {
        return Err(Error::Other("degenerate crop".into()));
    }
    let (cw, ch) = (x1 - x0, y1 - y0);
    let mut crop = vec![0f32; cw * ch];
    for y in 0..ch {
        crop[y * cw..(y + 1) * cw].copy_from_slice(&gray[(y0 + y) * img_w + x0..(y0 + y) * img_w + x1]);
    }
    crnn_input_patch(&crop, cw, ch, device)
}

/// Is this crop LIGHT INK ON DARK PAPER — white text in a coloured pill, a
/// reversed-out heading, a dark callout box?
///
/// Ink is the MINORITY of the pixels: a line of text covers far less area than
/// the space around it. So split at the mean and ask which side is smaller —
/// if the light pixels are the minority, they are the ink, and the crop is
/// inverted relative to the printed-document convention the CRNN was trained
/// on.
///
/// Mean rather than Otsu on purpose: this decides a binary flip, the two classes
/// are far apart whenever the question is live, and the mean costs one pass
/// where Otsu costs a histogram. §8.145 measured Otsu separability at 0.882 on
/// exactly these crops — they are cleanly bimodal, which is what makes the cheap
/// split safe.
#[must_use] 
pub fn is_reversed(crop: &[f32], w: usize, h: usize) -> bool {
    if crop.len() < w * h || w < 3 || h < 3 {
        return false;
    }
    // The BORDER is the background: a line box surrounds its text, so the top
    // and bottom rows and the left and right columns are paper almost by
    // construction. Compare that ring against the interior and the polarity
    // falls out — dark ring with a lighter middle means light ink on dark paper.
    //
    // NOT a pixel majority, which was the first cut and was wrong: a tightly
    // cropped BOLD heading is legitimately more than half ink, so the majority
    // rule inverted ordinary dark-on-light text and destroyed it. §8.149 measured
    // that at +0.397 pp on control pages from polarity alone — a step that cannot
    // change how MUCH is read, only what, which is what proved it was misfiring
    // rather than over-reaching.
    let mut ring = 0.0f32;
    let mut nring = 0usize;
    for x in 0..w {
        ring += crop[x] + crop[(h - 1) * w + x];
        nring += 2;
    }
    for y in 1..h - 1 {
        ring += crop[y * w] + crop[y * w + w - 1];
        nring += 2;
    }
    let ring = ring / nring as f32;
    let all = crop.iter().sum::<f32>() / crop.len() as f32;
    // Require a real margin: a crop whose border and interior agree has no
    // decidable polarity, and guessing on it is how the majority rule went wrong.
    ring + 16.0 < all
}

/// The `k`-th smallest value of `v`, which is what `v[k]` holds after a sort by
/// `total_cmp`. Reorders `v`.
pub(crate) fn nth_smallest(v: &mut [f32], k: usize) -> f32 {
    *v.select_nth_unstable_by(k, f32::total_cmp).1
}

/// The grey level a fiftieth of the crop lies below, and the one a fiftieth
/// lies above.
fn spread_2_98(mut v: Vec<f32>) -> (f32, f32) {
    let (lo, hi) = (v.len() / 50, v.len() - 1 - v.len() / 50);
    let top = nth_smallest(&mut v, hi);
    // Everything before `hi` is no larger than it, so the low one is in there
    // (or is the same element, in a crop of one or two pixels).
    let low = if lo < hi { nth_smallest(&mut v[..hi], lo) } else { top };
    (low, top)
}

/// The CRNN tensor for an already-extracted patch (straight or straightened).
pub fn crnn_input_patch(crop: &[f32], cw: usize, ch: usize, device: &Device) -> Result<Tensor> {
    if cw == 0 || ch == 0 {
        return Err(Error::Other("degenerate crop".into()));
    }
    // POLARITY (§8.146). The recognizer is trained on dark ink over light paper;
    // a reversed heading is a different image to it, not a stylistic variant.
    // §8.145 measured those crops at mean confidence 0.916 against 0.972
    // upright on the coloured-heading pages, and 0.781 against 0.948 elsewhere,
    // producing 'Let" $ Spell' for "Let's Spell" and single-letter garbage.
    //
    // Gated because it is a change to every crop's preprocessing and the gate is
    // how it gets measured before it becomes the default — the same shape as
    // FFAI_BODY_ONLY and FFAI_REC_LANG.
    // CONTRAST (§8.146). Separability is not the same as dynamic range, and
    // Otsu is scale-invariant so it cannot tell them apart: red-on-orange
    // separates perfectly (eta 0.88) and still lands at ink 0.45 / paper 0.65,
    // a mid-grey mush, where the training distribution is ink 0.1 / paper 0.9.
    // §8.145 measured 6.2 % of crops on the coloured-heading pages below a 0.35
    // span against 1.6 % elsewhere, and those crops read at 0.888 / 0.709 mean
    // confidence against 0.975 / 0.959 for the rest.
    //
    // Stretching to the full range is a no-op on a crop that already spans it,
    // so the gate covers both steps and neither needs its own threshold.
    // ON BY DEFAULT (§8.151). `FFAI_CROP_NORM=0` disables it, and the disabled
    // path is byte-identical to the pre-§8.146 engine, so it stays the oracle.
    //
    // The corpus number is +0.016 pp macro — marginally the WRONG side — and it
    // ships anyway on a judgement recorded rather than assumed: 15 pages improve
    // and 4 worsen, and none of the four is a crop-norm failure. `omni-0085`
    // recovers "brings us together" from `dn` and LOSES 9.3 pp because our
    // emitted order is reversed; scored in ground-truth order the same page gains
    // 18.7 pp and the corpus figure becomes -0.095 pp (§8.150).
    //
    // So this is a correctness fix whose measurement is gated by a different
    // defect. Polarity inversion in particular is not a tuning choice — a
    // reversed crop is a wrong image to a model trained on dark ink over light
    // paper, whatever the aggregate says today.
    let norm = std::env::var("FFAI_CROP_NORM").as_deref() != Ok("0");
    let owned: Vec<f32>;
    let crop = if norm {
        let flipped: Vec<f32> = if is_reversed(crop, cw, ch) {
            crop.iter().map(|&p| 255.0 - p).collect()
        } else {
            crop.to_vec()
        };
        // Percentile anchors, not min/max: a single dust speck or blown
        // highlight would otherwise set the whole scale.
        let (lo, hi) = spread_2_98(flipped.clone());
        // Stretch ONLY a crop that is actually compressed (§8.149).
        //
        // The first cut stretched every crop, and a crop already spanning
        // 10..250 still scales by 1.06 — so all 26 631 crops moved when the 6 %
        // with a real problem were the target. §8.148 measured the cost of that:
        // -0.573 pp on the pages it was aimed at, +0.184 pp everywhere else.
        //
        // `FFAI_CROP_NORM_SPAN` is the trigger, as a fraction of full range.
        // Above it the crop is left EXACTLY alone, so the flag cannot perturb a
        // page that never had a contrast problem.
        //
        // A crop with no real range is blank or nearly so; stretching that
        // amplifies sensor noise into glyph-shaped garbage, hence the floor.
        let trigger = std::env::var("FFAI_CROP_NORM_SPAN")
            .ok()
            .and_then(|v| v.parse::<f32>().ok())
            .unwrap_or(0.35)
            * 255.0;
        let span = hi - lo;
        owned = if span > 24.0 && span < trigger {
            let scale = 255.0 / span;
            flipped.iter().map(|&p| ((p - lo) * scale).clamp(0.0, 255.0)).collect()
        } else {
            flipped
        };
        &owned[..]
    } else {
        crop
    };
    let out_w = ((cw as f32 * 64.0 / ch as f32).round() as usize).max(8);
    // Bicubic, not bilinear: recognition crops UPSCALE (~25 px lines to
    // h=64), and bilinear smears single-dot glyphs — measured as a
    // systematic '.'->':' / '.'->'' confusion on the train split. The
    // reference stack resizes crops with PIL Lanczos; Catmull-Rom is the
    // same sharpness class.
    let resized = resize_bicubic(&crop, cw, ch, out_w, 64);
    let norm: Vec<f32> = resized.iter().map(|&p| (p / 255.0 - 0.5) / 0.5).collect();
    Tensor::from_vec(norm, (1, 1, 64, out_w), device).map_err(candle_err)
}

/// Detection scale (default 1.0 = native resolution, the reference's
/// `mag_ratio`). `FFAI_DET_SCALE` overrides for the speed campaign's sweeps:
/// the profiler puts CRAFT's forward at 62-89% of recognition time and VGG
/// cost is ~linear in pixels, so half scale is ~4x less detection work.
/// Recognition always crops from the ORIGINAL image, so this trades
/// detection recall only — gated on corpus CER like every knob.
fn det_scale() -> f32 {
    use std::sync::OnceLock;
    static SCALE: OnceLock<f32> = OnceLock::new();
    *SCALE.get_or_init(|| {
        std::env::var("FFAI_DET_SCALE").ok().and_then(|v| v.parse().ok()).unwrap_or(1.0)
    })
}

/// ADAPTIVE detection scale (the CORD spike fix): normalize the long side
/// toward a target so small photos get magnified above CRAFT's measured
/// ~8px glyph floor (7 of the 13 worst per-clip spikes were 576x864
/// receipts with ~10px text) and camera-resolution monsters get capped
/// (10.5s / 7.8GB class). `FFAI_DET_TARGET=0` disables (fixed-scale
/// behaviour); `FFAI_DET_SCALE` still multiplies on top for sweeps.
fn det_target() -> f32 {
    use std::sync::OnceLock;
    static T: OnceLock<f32> = OnceLock::new();
    *T.get_or_init(|| {
        std::env::var("FFAI_DET_TARGET").ok().and_then(|v| v.parse().ok()).unwrap_or(1536.0)
    })
}

pub(crate) fn det_effective_scale(long_side: f32) -> f32 {
    let base = det_scale();
    let t = det_target();
    if t <= 0.0 {
        return base;
    }
    base * (t / long_side).clamp(0.375, 2.0)
}

/// Horizontal ink extent of a single-line strip: columns whose maximum
/// deviation from the strip's median level exceeds a small threshold, padded
/// by one strip-height each side (context for the recognizer). Falls back to
/// the full width when nothing exceeds the threshold.
#[must_use] 
pub fn ink_extent(gray: &[f32], w: usize, h: usize) -> (usize, usize) {
    let mut sample: Vec<f32> = gray.iter().copied().step_by(97).collect();
    sample.sort_by(f32::total_cmp);
    let median = sample.get(sample.len() / 2).copied().unwrap_or(128.0);
    const DEV: f32 = 25.0;
    let mut first = None;
    let mut last = None;
    for x in 0..w {
        let ink = (0..h).any(|y| (gray[y * w + x] - median).abs() > DEV);
        if ink {
            if first.is_none() {
                first = Some(x);
            }
            last = Some(x);
        }
    }
    match (first, last) {
        (Some(a), Some(b)) => {
            let pad = 2 * h; // two strip-heights of context each side
            (a.saturating_sub(pad), (b + 1 + pad).min(w))
        }
        _ => (0, w),
    }
}

/// Word x-ranges within a single-line band of the ORIGINAL image, by ink
/// column projection: a run of ink-free columns wider than 30% of the band
/// height is a word gap. Replaces map-space splitting for word-level
/// recognizers — CRAFT's region/affinity maps are per-character gaussians
/// whose dips cut words mid-glyph (measured: "October" -> "Oo"+"ccober" on
/// region-only, truncations like "Exa[ctly]" on region|affinity), while
/// image-space gaps at this rendering are unambiguous.
#[must_use] 
pub fn split_ink_words(
    gray: &[f32],
    img_w: usize,
    y0: usize,
    y1: usize,
    x0: usize,
    x1: usize,
) -> Vec<(usize, usize)> {
    let h = y1.saturating_sub(y0).max(1);
    let min_gap = ((h as f32) * 0.30).max(2.0) as usize;
    let mut sample: Vec<f32> = (y0..y1)
        .flat_map(|y| gray[y * img_w + x0..y * img_w + x1].iter().copied())
        .step_by(53)
        .collect();
    sample.sort_by(f32::total_cmp);
    let median = sample.get(sample.len() / 2).copied().unwrap_or(128.0);
    const DEV: f32 = 25.0;
    let ink: Vec<bool> = (x0..x1)
        .map(|x| (y0..y1).any(|y| (gray[y * img_w + x] - median).abs() > DEV))
        .collect();
    let mut words = Vec::new();
    let (mut start, mut gap) = (None::<usize>, 0usize);
    for (i, &on) in ink.iter().enumerate() {
        if on {
            if start.is_none() {
                start = Some(i);
            }
            gap = 0;
        } else if let Some(st) = start {
            gap += 1;
            if gap >= min_gap {
                words.push((x0 + st, x0 + i + 1 - gap));
                start = None;
                gap = 0;
            }
        }
    }
    if let Some(st) = start {
        words.push((x0 + st, x0 + ink.len() - gap.min(ink.len())));
    }
    words
}

/// CRAFT input from the FULL-COLOR frame. The gray path (above) replicates
/// luma to three channels — correct for grayscale sources, but on real
/// photographs it ERASES chroma contrast: red-on-white or stamped text can
/// be near-isoluminant, its region scores collapse, and no threshold
/// recovers it (measured: 63% coverage vs paddle on CORD, bit-identical
/// across threshold sweeps — the threshold-insensitivity was the tell).
/// Same scale/pad/normalize contract as `craft_input`.
pub fn craft_input_color(img: &ImageBuffer, device: &Device) -> Result<(Tensor, f32)> {
    checked_pixels(img)?;
    let (w, h) = (img.width as usize, img.height as usize);
    let bpp = img.format.bytes_per_pixel();
    if bpp == 1 {
        let gray = to_gray_f32(img)?;
        return craft_input(&gray, w, h, device);
    }
    const CANVAS: f32 = 2560.0;
    let long_side = w.max(h) as f32;
    let scale = det_effective_scale(long_side).min(CANVAS / long_side);
    let (rw, rh) = (((w as f32 * scale) as usize).max(1), ((h as f32 * scale) as usize).max(1));
    let (cw, ch) = (rw.div_ceil(32) * 32, rh.div_ceil(32) * 32);
    const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
    const STD: [f32; 3] = [0.229, 0.224, 0.225];
    let mut chw = vec![0f32; 3 * cw * ch];
    for c in 0..3 {
        // Same fused sampling as `mobiledet_input`, and identical for the same
        // reason: the source plane existed only to hold a `u8 -> f32` cast.
        let resized = resize_bilinear_u8(&img.data, bpp, c, w, h, rw, rh);
        let (mean, std) = (MEAN[c], STD[c]);
        let dst = &mut chw[c * cw * ch..(c + 1) * cw * ch];
        dst.fill((0.0 - mean) / std);
        for y in 0..rh {
            for x in 0..rw {
                dst[y * cw + x] = (resized[y * rw + x] / 255.0 - mean) / std;
            }
        }
    }
    let t = Tensor::from_vec(chw, (1, 3, ch, cw), device).map_err(candle_err)?;
    Ok((t, scale))
}

/// Programmatic override for [`det_max_short`], for targets with no environment.
///
/// `std::env::var` returns `Err` on `wasm32-unknown-unknown` — every `FFAI_*`
/// switch in this crate is therefore unreachable in a browser, defaulted ON or
/// OFF by the ABSENCE of an environment rather than by a choice. A browser is
/// also the caller that most needs this particular knob, so it gets a setter.
/// Zero means "unset — read the environment".
static DET_MAX_SHORT: AtomicUsize = AtomicUsize::new(0);

/// Set the detector's short-side ceiling in pixels; 0 restores the default.
///
/// Process-global, like the environment variable it stands in for. Takes
/// precedence over `FFAI_DET_MAX_SHORT` when non-zero.
pub fn set_det_max_short(px: usize) {
    DET_MAX_SHORT.store(px, Ordering::Relaxed);
}

/// Ceiling on the LONG side (`FFAI_DET_MAX_SIDE`, default 4000) — the
/// reference's `max_side_limit`.
fn det_max_side() -> usize {
    std::env::var("FFAI_DET_MAX_SIDE").ok().and_then(|v| v.parse().ok()).unwrap_or(4000)
}

/// Ceiling on the SHORT side (`FFAI_DET_MAX_SHORT`), the mirror of
/// `min_side`'s floor. `usize::MAX` disables it.
///
/// The caller clamps this up to the `min_side` actually in force, so the floor
/// and the ceiling can never cross: a ceiling below the floor yields the floor,
/// not an image scaled twice in opposite directions.
fn det_max_short() -> usize {
    match DET_MAX_SHORT.load(Ordering::Relaxed) {
        0 => std::env::var("FFAI_DET_MAX_SHORT")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(DET_MAX_SHORT_DEFAULT),
        v => v,
    }
}

/// The default short-side ceiling: **1280**, set by the corpus and not by a page.
///
/// One document page measured word-for-word identical at 736 and ~16 % faster,
/// which is what opened this question. `examples/det_scale_sweep.rs` then ran
/// the two corpora where the ceiling actually fires — receipts (`carmenta-cord`,
/// short side 960-2376) and document scans (`carmenta-doc`, all 1700) — against
/// `mobiledet-crnn`, and the page did not generalise. HOLDOUT mean CER delta,
/// against the uncapped arm, with the worst single-clip regression beside it:
///
/// | cap | cord ΔCER | worst clip | doc ΔCER | worst clip |
/// |---|---:|---:|---:|---:|
/// | 736 | **+0.0033** | +0.1928 | **+0.0395** | +0.2920 |
/// | 960 | -0.0157 | +0.0377 | -0.0011 | **+0.2628** |
/// | **1280** | **-0.0065** | **+0.0189** | **-0.0195** | **+0.0869** |
///
/// **736 is the old failure, reproduced smaller.** It loses on BOTH corpora and
/// takes one clip with it: `cord-039` is 2304x4096 and lands at 736x1308, close
/// to the 544x960 that once merged a whole receipt into a single 1903x1781 blob.
/// `cord-016` is 2376x4224 — literally the receipt the section below is written
/// about. 960 wins the receipt mean but still carries a +0.26 page on documents.
///
/// **1280 is the only arm that improves both corpora with no badly-regressing
/// clip**, which is this crate's gate rather than a preference — a corpus mean
/// absorbs one destroyed page, and one destroyed page is what this knob has
/// produced before.
///
/// What it is worth: 1.5x on receipts and 1.3x on documents, and on wasm32,
/// where linear memory only grows, it is a memory bound rather than a speed
/// knob — a 3000x4000 phone photo reaches the detector at 1280x1706 instead of
/// 3000x4000, 5.5x less area. An A4 page at 150 dpi (short side 1240) is BELOW
/// this ceiling and is deliberately untouched; a browser that needs the
/// headroom more than the accuracy sets [`set_det_max_short`] lower and can
/// read the cost of doing so off the table above.
///
/// `carmenta-capture` is unaffected by construction: all 108 clips are 620x200,
/// short side 200, so the FLOOR fires and the ceiling never can. The LIVE record
/// is untouched.
///
/// # A cap by page type: refuted (2026-10-30)
///
/// After the depthwise work made detection cheap enough that the cap matters
/// again (one 300 dpi page, one thread: detection 0.88 s at 1280, 0.47 s at
/// 960, 0.28 s at 736), PdfCraft asked for a lower cap on RENDERED pages,
/// where 736 had looked neutral (0.15 -> 0.18 % CER). Measured with
/// mobiledet-svtr, 1280 vs 736:
///
/// * the page-type signal does not exist: `content::classify` puts all 32
///   `carmenta-doc` scans in `Rendered`, beside 40 of PdfCraft's 42 rendered
///   pages — and on those scans 736 is worse on 14 of 32, better on none, by
///   up to +18.4 pp (doc-007);
/// * on rendered pages it is not neutral either: PdfCraft's ruled table
///   0.00 -> 32.70 %, its capitals page 24.1 -> 31.0 %; OmniDocBench is a wash
///   (65 pages worse, 67 better);
/// * text size does not rescue it: with the median word height scaled to the
///   736 input as the signal, the scan regressions sit at 9.1-11.9 px while
///   neutral pages sit at 8.7 px. No threshold separates them.
///
/// So 1280 stays, for every page. [`set_det_max_short`] remains for callers
/// trading accuracy for speed knowingly.
pub const DET_MAX_SHORT_DEFAULT: usize = 1280;

/// Largest factor the floor may scale an image UP by (`FFAI_DET_MAX_UP`;
/// unset or 0 = no cap). See [`DET_MAX_UP_DEFAULT`].
fn det_max_up() -> f32 {
    static V: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("FFAI_DET_MAX_UP")
            .ok()
            .and_then(|s| s.parse::<f32>().ok())
            .map_or(DET_MAX_UP_DEFAULT, |v| if v > 0.0 { v } else { f32::INFINITY })
    })
}

/// Default cap on the floor's upscale factor: **4x**.
///
/// The floor ([`mobiledet_input`]'s `min_side`, 736) exists for SMALL text —
/// receipts with ~10 px glyphs need enlarging before DBNet sees them. Applied
/// to a small IMAGE of normal-sized text it over-enlarges instead: PdfCraft's
/// 344x108 "HELLO WORLD" (28 px glyphs) reached the detector 6.8x larger, the
/// box scores sank to 0.41-0.64 against the 0.6 threshold, and the final `O`
/// fell out of its box (`HELL` + `WORLO`; ocrs read it whole). At 3x or 4x it
/// is one box at 0.91 and reads `HELLO`.
///
/// Inert elsewhere, measured: `carmenta-form`'s 240 single-line clips (short
/// side 150, 4.9x before) read identically, 0.407 % CER either way;
/// `carmenta-capture` (620x200, 3.68x) is under the cap by construction, so
/// the LIVE record is untouched.
pub const DET_MAX_UP_DEFAULT: f32 = 4.0;

/// Input for PP-OCRv5 mobile-det, reproducing `DetResizeForTest`'s policy.
///
/// Returns the tensor and the per-axis scale from source to network pixels,
/// which the postprocess needs to map boxes back. The axes scale
/// independently — paddle resizes straight to the /32-rounded size rather than
/// resizing proportionally and padding, so `sx != sy` in general.
///
/// ## The policy had a floor and no ceiling
///
/// `min_side` brings a SMALL image up. Nothing brought a LARGE one down except
/// `max_side`, and `max_side` only watches the LONG side — so a 3000x4000 phone
/// photo sits exactly at the 4000 cap and reaches the detector at 12 MP, every
/// pixel of it above the ~736 short side the network works at. `max_short`
/// (`FFAI_DET_MAX_SHORT`, or [`set_det_max_short`] where there is no
/// environment) is the missing ceiling, and floor and ceiling now bound the
/// SAME quantity: the short side lands in `[min_side, max_short]`.
///
/// **It defaults to 1280, and the section below is why it is not 736.** The
/// aggressive form of this idea — cap the LONG side, as `PaddleOCR`'s own
/// `limit_type='max', limit_side_len=960` does — is the arm that destroyed a
/// receipt here, and a 736 short-side ceiling reproduces that failure at
/// smaller magnitude on both gated corpora. [`DET_MAX_SHORT_DEFAULT`] carries
/// the table that chose 1280 instead.
///
/// ## The policy is a MINIMUM side, not a maximum, and that is the whole ball game
///
/// The obvious reading of `inference.yml` — "`resize_long`: 960", so scale the
/// long side to 960 — is wrong, and wrong by a factor of 17 in pixel count.
/// The reference resizes only to bring the SHORT side UP to `min_side`, leaves
/// larger images alone, and then caps the long side at `max_side`. A 2376x4224
/// receipt therefore reaches the detector at 2240x4000, not 544x960.
///
/// Measured, not inferred: the reference logs
/// `Resized image size (2376x4224) exceeds max_side_limit of 4000`, which can
/// only happen if the ratio was still 1.0 when the cap was applied. Running our
/// port at 544x960 merged an entire receipt into one 1903x1781 blob — and so
/// did paddle's own postprocess on paddle's own probability map at that size.
/// The detector was never the problem; the input was.
///
/// One faithful oddity, deliberate: channels are **BGR**. `PaddleOCR` decodes BGR
/// and then normalizes with `ImageNet`'s *RGB* statistics, so mean 0.485 lands on
/// the blue channel. It looks like a bug and is not one — it is what these
/// weights were trained against.
pub fn mobiledet_input(
    img: &ImageBuffer,
    min_side: usize,
    device: &Device,
) -> Result<(Tensor, f32, f32)> {
    const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
    const STD: [f32; 3] = [0.229, 0.224, 0.225];

    checked_pixels(img)?;
    let (w, h) = (img.width as usize, img.height as usize);
    let max_side = det_max_side();

    // A shape-aware floor was tried here — a smaller `min_side` for band STRIPS
    // (aspect > 4) than for pages — on the theory that LIVE's 1280x45 bands were
    // what a page-shaped floor mishandles. It measured INERT: LIVE stayed at
    // 1.83 % while a global lower floor reaches 1.62 %, which locates the effect
    // in the full-frame calibration call, not in the strips. Reverted rather
    // than kept as a plausible-looking knob that buys nothing. See §8.20.
    let short = w.min(h) as f32;
    let max_short = det_max_short().max(min_side);
    let ratio = if (short as usize) < min_side {
        (min_side as f32 / short).min(det_max_up())
    } else if (short as usize) > max_short {
        // The CEILING, and the one this policy was missing — see the section
        // below. Exclusive with the floor: `max_short` is clamped up to
        // `min_side` above, so at most one of these arms can fire.
        max_short as f32 / short
    } else {
        1.0
    };
    let (mut rw, mut rh) = ((w as f32 * ratio).trunc(), (h as f32 * ratio).trunc());
    if rw.max(rh) > max_side as f32 {
        let cap = max_side as f32 / rw.max(rh);
        rw = (rw * cap).trunc();
        rh = (rh * cap).trunc();
    }
    let round32 = |v: f32| (((v / 32.0).round() as usize) * 32).max(32);
    let (cw, ch) = (round32(rw), round32(rh));

    let bpp = img.format.bytes_per_pixel();
    let mut chw = vec![0f32; 3 * cw * ch];
    let mut resized = Vec::new();
    for c in 0..3 {
        // Tensor channel 0 is blue. A grey source has one plane for all three,
        // so it is resized once and only the normalisation differs.
        if bpp != 1 || c == 0 {
            let src_c = if bpp == 1 { 0 } else { 2 - c };
            resized = resize_bilinear_u8(&img.data, bpp, src_c, w, h, cw, ch);
        }
        let (mean, std) = (MEAN[c], STD[c]);
        let dst = &mut chw[c * cw * ch..(c + 1) * cw * ch];
        for (d, &s) in dst.iter_mut().zip(&resized) {
            *d = (s / 255.0 - mean) / std;
        }
    }
    let t = Tensor::from_vec(chw, (1, 3, ch, cw), device).map_err(candle_err)?;
    Ok((t, cw as f32 / w as f32, ch as f32 / h as f32))
}

#[must_use] 
pub fn candle_err(e: candle_core::Error) -> Error {
    Error::Other(format!("candle: {e}"))
}

/// Bridge candle results into ffai results at the module boundary.
pub fn ok<T>(r: CandleResult<T>) -> Result<T> {
    r.map_err(candle_err)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The column table and the padded rows against the resize written out per
    /// pixel, to the bit.
    #[test]
    fn bicubic_matches_the_per_pixel_form() {
        /// The resize as it was: position and weights worked out per pixel,
        /// and a clamp on every tap.
        fn per_pixel(src: &[f32], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<f32> {
            fn kernel(x: f32) -> f32 {
                const A: f32 = -0.5;
                let x = x.abs();
                if x < 1.0 {
                    (A + 2.0) * x * x * x - (A + 3.0) * x * x + 1.0
                } else if x < 2.0 {
                    A * x * x * x - 5.0 * A * x * x + 8.0 * A * x - 4.0 * A
                } else {
                    0.0
                }
            }
            let (sx, sy) = (sw as f32 / dw as f32, sh as f32 / dh as f32);
            let tap = |f: f32, k: i64| f.floor() as i64 - 1 + k;
            let clamp = |v: i64, n: usize| v.clamp(0, n as i64 - 1) as usize;
            let mut out = Vec::new();
            for oy in 0..dh {
                let fy = (oy as f32 + 0.5) * sy - 0.5;
                for ox in 0..dw {
                    let fx = (ox as f32 + 0.5) * sx - 0.5;
                    let mut acc = 0f32;
                    for ky in 0..4 {
                        for kx in 0..4 {
                            acc += src[clamp(tap(fy, ky), sh) * sw + clamp(tap(fx, kx), sw)]
                                * kernel(fy - tap(fy, ky) as f32)
                                * kernel(fx - tap(fx, kx) as f32);
                        }
                    }
                    out.push(acc);
                }
            }
            out
        }
        for (sw, sh, dw, dh) in
            [(1, 1, 8, 64), (2, 3, 9, 64), (37, 21, 113, 64), (150, 90, 107, 64), (400, 64, 31, 64), (5, 200, 8, 64)]
        {
            let src: Vec<f32> = (0..sw * sh).map(|i| ((i * 7919) % 256) as f32).collect();
            let (got, want) = (resize_bicubic(&src, sw, sh, dw, dh), per_pixel(&src, sw, sh, dw, dh));
            assert_eq!(got.len(), want.len());
            for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                assert_eq!(g.to_bits(), w.to_bits(), "{sw}x{sh} -> {dw}x{dh}, pixel {i}");
            }
        }
    }

    #[test]
    fn the_spread_is_the_sorted_crops() {
        for n in [1usize, 2, 3, 49, 50, 51, 100, 101, 4096] {
            let v: Vec<f32> = (0..n).map(|i| ((i * 7919) % 256) as f32 * 0.7).collect();
            let mut s = v.clone();
            s.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let (lo, hi) = spread_2_98(v);
            assert_eq!(lo.to_bits(), s[n / 50].to_bits(), "{n}");
            assert_eq!(hi.to_bits(), s[n - 1 - n / 50].to_bits(), "{n}");
        }
    }

    #[test]
    fn gray_matches_the_indexed_loop() {
        let (w, h) = (13u32, 7u32);
        let n = (w * h) as usize;
        for (format, bpp) in [(PixelFormat::Rgb8, 3), (PixelFormat::Rgba8, 4)] {
            // One spare byte: a longer buffer than the size claims is legal.
            let data: Vec<u8> = (0..=n * bpp).map(|i| (i * 167 + i / 5) as u8).collect();
            let img = ImageBuffer { width: w, height: h, format, data: data.clone() };
            let got = to_gray_f32(&img).unwrap();
            assert_eq!(got.len(), n);
            for (i, g) in got.iter().enumerate() {
                let want = 0.299 * f32::from(data[bpp * i])
                    + 0.587 * f32::from(data[bpp * i + 1])
                    + 0.114 * f32::from(data[bpp * i + 2]);
                assert_eq!(g.to_bits(), want.to_bits(), "{format:?} pixel {i}");
            }
        }
    }

    /// A size the buffer does not back is an error in every format, also when
    /// the number of pixels does not fit 32 bits (this one wraps to zero).
    #[test]
    fn gray_refuses_a_size_the_buffer_does_not_back() {
        for format in [PixelFormat::Gray8, PixelFormat::Rgb8, PixelFormat::Rgba8] {
            for (width, height) in [(1 << 16, 1 << 16), (4, 4)] {
                let img = ImageBuffer { width, height, format, data: vec![7; 12] };
                assert!(to_gray_f32(&img).is_err(), "{width}x{height} {format:?}");
            }
            let img = ImageBuffer { width: 3, height: 1, format, data: vec![7; 12] };
            assert!(to_gray_f32(&img).is_ok(), "3x1 {format:?}");
        }
    }

    /// Bytes behind the last pixel are not pixels: the plane is as large as the
    /// image in every format, and the ink of a line is found where it is.
    #[test]
    fn spare_bytes_are_not_in_the_gray_plane() {
        // Black on white, columns 90..95 of 200, and more black behind the end.
        let (w, h) = (200usize, 8usize);
        let line: Vec<u8> = (0..w * h).map(|i| if (90..95).contains(&(i % w)) { 0 } else { 255 }).collect();
        for (format, bpp) in [(PixelFormat::Gray8, 1), (PixelFormat::Rgb8, 3), (PixelFormat::Rgba8, 4)] {
            let mut data: Vec<u8> = line.iter().flat_map(|&p| std::iter::repeat_n(p, bpp)).collect();
            data.resize(data.len() + 9000, 0);
            let img = ImageBuffer { width: w as u32, height: h as u32, format, data };
            let gray = to_gray_f32(&img).unwrap();
            assert_eq!(gray.len(), w * h, "{format:?}");
            assert_eq!(ink_extent(&gray, w, h), (74, 111), "{format:?}");
        }
    }

    /// Both detector inputs refuse a buffer shorter than the size claims.
    #[test]
    fn detector_inputs_refuse_a_size_the_buffer_does_not_back() {
        for format in [PixelFormat::Gray8, PixelFormat::Rgb8, PixelFormat::Rgba8] {
            let img = ImageBuffer { width: 4, height: 4, format, data: vec![7; 12] };
            assert!(craft_input_color(&img, &Device::Cpu).is_err(), "{format:?}");
            assert!(mobiledet_input(&img, 32, &Device::Cpu).is_err(), "{format:?}");
        }
    }

    /// No network's input can be made of an image without pixels.
    #[test]
    fn an_image_without_pixels_is_an_error() {
        let d = Device::Cpu;
        for (width, height) in [(0u32, 0u32), (100, 0), (0, 100)] {
            for format in [PixelFormat::Gray8, PixelFormat::Rgb8, PixelFormat::Rgba8] {
                let img = ImageBuffer { width, height, format, data: vec![] };
                assert!(checked_pixels(&img).is_err(), "{width}x{height} {format:?}");
                assert!(mobiledet_input(&img, 32, &d).is_err(), "{width}x{height} {format:?}");
                assert!(craft_input_color(&img, &d).is_err(), "{width}x{height} {format:?}");
            }
            let (w, h) = (width as usize, height as usize);
            assert!(craft_input(&[], w, h, &d).is_err(), "{w}x{h}");
            assert!(crnn_input_patch(&[], w, h, &d).is_err(), "{w}x{h}");
            assert!(crate::parseq::parseq_input(&[], w, h, &d).is_err(), "{w}x{h}");
        }
    }

    /// A grey page reaches the detector exactly as the same page stored as RGB
    /// does, though its plane is resized once and not three times.
    #[test]
    fn a_grey_page_is_the_rgb_page_with_equal_channels() {
        let (w, h) = (61u32, 47u32);
        let gray: Vec<u8> = (0..w * h).map(|i| ((i * 73 + i / 7) % 253) as u8).collect();
        let rgb: Vec<u8> = gray.iter().flat_map(|&p| [p; 3]).collect();
        let input = |format, data| {
            let img = ImageBuffer { width: w, height: h, format, data };
            let (t, sx, sy) = mobiledet_input(&img, 96, &Device::Cpu).unwrap();
            let v = t.flatten_all().unwrap().to_vec1::<f32>().unwrap();
            (t.dims().to_vec(), sx, sy, v.iter().map(|v| v.to_bits()).collect::<Vec<_>>())
        };
        let (a, b) = (input(PixelFormat::Gray8, gray), input(PixelFormat::Rgb8, rgb));
        assert!(a == b);
        // The three channels differ by their normalisation, so none is missing.
        let n = a.3.len() / 3;
        assert!(a.3[..n] != a.3[n..2 * n] && a.3[n..2 * n] != a.3[2 * n..]);
    }

    /// `resize_bilinear_u8` must be BIT-identical to materialising the plane
    /// and calling `resize_bilinear` — the claim its doc comment makes, and the
    /// only reason it is allowed to replace that path silently.
    ///
    /// Exercised over up, down and identity scaling, and over all three source
    /// formats, because the plane path differed per format only in the stride.
    #[test]
    fn resize_u8_matches_plane_path() {
        let (sw, sh) = (37usize, 23usize);
        for bpp in [1usize, 3, 4] {
            let src: Vec<u8> =
                (0..sw * sh * bpp).map(|i| ((i * 37 + i / 11) % 251) as u8).collect();
            for c in 0..bpp {
                let plane: Vec<f32> =
                    (0..sw * sh).map(|i| f32::from(src[i * bpp + c])).collect();
                for (dw, dh) in [(64usize, 96usize), (16, 8), (sw, sh), (53, 31), (7, 5), (300, 23)] {
                    let want = resize_bilinear(&plane, sw, sh, dw, dh);
                    let got = resize_bilinear_u8(&src, bpp, c, sw, sh, dw, dh);
                    assert_eq!(want, got, "bpp {bpp} channel {c} -> {dw}x{dh}");
                }
            }
        }
    }

    /// The same comparison on images only a few pixels wide or high, where the
    /// clamped edges are most of what is read.
    #[test]
    fn resize_u8_matches_plane_path_on_slivers() {
        for (sw, sh) in [(1usize, 1usize), (1, 9), (2, 3), (9, 1), (8, 2)] {
            for bpp in [1usize, 3, 4] {
                let src: Vec<u8> = (0..sw * sh * bpp).map(|i| (i * 91 % 256) as u8).collect();
                let c = bpp - 1;
                let plane: Vec<f32> = (0..sw * sh).map(|i| f32::from(src[i * bpp + c])).collect();
                for (dw, dh) in [(33usize, 17usize), (8, 1), (1, 1)] {
                    let want = resize_bilinear(&plane, sw, sh, dw, dh);
                    let got = resize_bilinear_u8(&src, bpp, c, sw, sh, dw, dh);
                    assert_eq!(want, got, "{sw}x{sh}x{bpp} -> {dw}x{dh}");
                }
            }
        }
    }

    /// The row helpers' lanes against their scalar forms, to the bit.
    #[test]
    fn bilinear_row_and_widen_match_scalar() {
        let n = 61usize;
        for bpp in 1..=4usize {
            let src: Vec<u8> = (0..n * bpp).map(|i| (i * 173 % 256) as u8).collect();
            for c in 0..bpp {
                let mut got = vec![-1f32; n + 1];
                widen_channel(&src, bpp, c, &mut got);
                let mut want: Vec<f32> = src.chunks_exact(bpp).map(|p| f32::from(p[c])).collect();
                want.push(want[n - 1]);
                assert_eq!(got, want, "bpp {bpp} channel {c}");
            }
        }
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            let row = |k: usize| -> Vec<f32> { (0..=n).map(|i| (i * k % 256) as f32).collect() };
            let (row0, row1) = (row(37), row(91));
            let (left, wx) = bilinear_columns(n, 100);
            assert!(left.iter().all(|&x| (x as usize) < n));
            let mut want = vec![0f32; 100];
            bilinear_row(&row0, &row1, &left, &wx, 0.300_1, &mut want);
            let mut got = vec![0f32; 100];
            // SAFETY: AVX2 was detected and the table was checked above.
            #[allow(unsafe_code)]
            let done = unsafe { bilinear_row_avx2(&row0, &row1, &left, &wx, 0.300_1, &mut got) };
            assert_eq!(done, 96);
            for (g, w) in got[..done].iter().zip(&want) {
                assert_eq!(g.to_bits(), w.to_bits());
            }
        }
    }

    /// The ceiling scales a large image DOWN, the floor scales a small one UP,
    /// and they never both fire — the property the `else if` depends on.
    #[test]
    fn short_side_ceiling_bounds_the_short_side() {
        let dev = Device::Cpu;
        let make = |w: u32, h: u32| ImageBuffer {
            data: vec![128u8; (w * h * 3) as usize],
            width: w,
            height: h,
            format: PixelFormat::Rgb8,
        };
        // The default ceiling (1280) fires on a phone photo: 12 MP of detector
        // input becomes 2.2 MP, aspect preserved.
        let (t, _, _) = mobiledet_input(&make(3000, 4000), 736, &dev).unwrap();
        assert_eq!(t.dims4().unwrap(), (1, 3, 1696, 1280));
        // An A4 page at 150 dpi sits BELOW the ceiling and is untouched.
        let (t, _, _) = mobiledet_input(&make(1240, 1754), 736, &dev).unwrap();
        assert_eq!(t.dims4().unwrap(), (1, 3, 1760, 1248));
        // Disabling it restores the uncapped policy.
        set_det_max_short(usize::MAX);
        let (t, _, _) = mobiledet_input(&make(3000, 4000), 736, &dev).unwrap();
        assert_eq!(t.dims4().unwrap(), (1, 3, 4000, 3008));

        set_det_max_short(736);
        // Ceiling fires: short side 3000 -> 736, aspect preserved.
        let (t, _, _) = mobiledet_input(&make(3000, 4000), 736, &dev).unwrap();
        let (_, _, ch, cw) = t.dims4().unwrap();
        assert_eq!((cw, ch), (736, 992), "short side capped, aspect kept");
        // Floor still fires for a small image, unchanged by the ceiling.
        let (t, _, _) = mobiledet_input(&make(300, 400), 736, &dev).unwrap();
        assert_eq!(t.dims4().unwrap(), (1, 3, 992, 736));
        // A ceiling BELOW the floor is clamped to the floor, not applied twice.
        set_det_max_short(64);
        let (t, _, _) = mobiledet_input(&make(300, 400), 736, &dev).unwrap();
        assert_eq!(t.dims4().unwrap(), (1, 3, 992, 736));
        set_det_max_short(0);
    }

    /// The BORDER is the background, not the pixel majority — the distinction
    /// that cost +0.397 pp on control pages before it was found (§8.149).
    #[test]
    fn reversed_polarity_detection() {
        // 10x10, light paper with a dark glyph in the middle.
        let mut normal = vec![240.0f32; 100];
        for y in 3..7 { for x in 3..7 { normal[y * 10 + x] = 20.0; } }
        assert!(!is_reversed(&normal, 10, 10));

        // The SAME polarity with MORE ink than paper — a bold glyph. A pixel
        // majority calls this reversed and destroys it; the border does not.
        let mut bold = vec![240.0f32; 100];
        for y in 1..9 { for x in 1..9 { bold[y * 10 + x] = 20.0; } }
        assert!(bold.iter().filter(|&&v| v < 128.0).count() * 2 > bold.len());
        assert!(!is_reversed(&bold, 10, 10));

        // Genuinely reversed: dark border, light glyph.
        let mut rev = vec![20.0f32; 100];
        for y in 3..7 { for x in 3..7 { rev[y * 10 + x] = 240.0; } }
        assert!(is_reversed(&rev, 10, 10));

        // Degenerate input must not panic or claim a polarity.
        assert!(!is_reversed(&[], 0, 0));
        assert!(!is_reversed(&[128.0; 100], 10, 10));
    }

}
