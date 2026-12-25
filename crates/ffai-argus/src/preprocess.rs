//! Image -> `pixel_values`: the content path between a decoded file and the
//! vision tower.
//!
//! Steps 3 and 4 deliberately fed the tower the reference's own
//! `pixel_values`, so that a tensor mismatch could be attributed to the tower
//! rather than to a resize. This module is the brick they isolated out, and it
//! gets its own gate for the same reason.
//!
//! # The spec, pinned from `preprocessor_config.json`
//!
//! | step | value |
//! |---|---|
//! | convert to RGB | `do_convert_rgb: true` |
//! | resize longest edge | **2048** |
//! | resample filter | **`1` = LANCZOS** |
//! | split into tiles | `max_image_size.longest_edge: 512` |
//! | plus a global thumbnail | -> **17** tiles for a square image |
//! | rescale | `1/255` |
//! | normalize | mean 0.5, std 0.5 -> `[-1, 1]` |
//!
//! That arithmetic is what produces 17 tiles: the image is scaled UP to
//! 2048x2048, cut into sixteen 512x512 tiles, and a thumbnail is appended.
//!
//! # Why Lanczos is written out rather than substituted
//!
//! The tree already has `carmenta::image::resize_bilinear` and a Catmull-Rom
//! `resize_bicubic`, each chosen for a measured reason in its own path. Neither
//! is this one. Substituting a different filter changes every `pixel_values`
//! and therefore every tensor downstream — silently, because the output is
//! still a plausible image. So the filter the reference declares is the filter
//! implemented, and it is gated against the reference's own tensor.
//!
//! The convention matters as much as the kernel. PIL's resampler, which is
//! what `resample: 1` means here:
//!
//! * maps output pixel `i` to input centre `(i + 0.5) * scale`, where
//!   `scale = in / out` — a HALF-PIXEL-CENTRED mapping. Using `i * scale`
//!   instead shifts the whole image by half a pixel and is the classic
//!   off-by-half that survives visual inspection;
//! * widens the kernel when DOWNSCALING (`filter_scale = max(1, scale)`) so
//!   the filter low-passes rather than aliases, and leaves it at 1 when
//!   upscaling;
//! * normalises the weights to sum to 1, so brightness is preserved;
//! * resamples horizontally then vertically — separable, and it is what makes
//!   the cost `O(w*h*support)` instead of `O(w*h*support^2)`.

use crate::par::prelude::*;

/// Lanczos-3 kernel: `sinc(x) * sinc(x/3)`, zero outside `|x| < 3`.
#[must_use]
pub fn lanczos3(x: f32) -> f32 {
    const A: f32 = 3.0;
    if x == 0.0 {
        return 1.0;
    }
    let ax = x.abs();
    if ax >= A {
        return 0.0;
    }
    let px = std::f32::consts::PI * x;
    // sinc(x) * sinc(x/a), written as the product of two normalised sincs.
    (px.sin() / px) * ((px / A).sin() / (px / A))
}

/// Precomputed weights for one output axis.
struct Taps {
    /// For each output index: the first input index its window touches.
    starts: Vec<usize>,
    /// Flattened weights, `width` per output index.
    weights: Vec<f32>,
    width: usize,
}

/// Build the resampling taps for one axis, PIL-style.
fn build_taps(src: usize, dst: usize) -> Taps {
    let scale = src as f32 / dst as f32;
    // Widen the kernel only when shrinking. Upscaling keeps support 3.
    let filter_scale = if scale < 1.0 { 1.0 } else { scale };
    let support = 3.0 * filter_scale;
    let width = (support.ceil() as usize) * 2 + 1;

    let mut starts = Vec::with_capacity(dst);
    let mut weights = vec![0.0f32; dst * width];
    for i in 0..dst {
        // HALF-PIXEL CENTRED — see the module docs. `i * scale` here is the
        // half-pixel shift that looks fine and is wrong.
        let center = (i as f32 + 0.5) * scale;
        let xmin = ((center - support + 0.5).floor().max(0.0)) as usize;
        let xmax = (((center + support + 0.5).floor()) as usize).min(src);
        let n = xmax.saturating_sub(xmin);
        let row = &mut weights[i * width..i * width + width];
        let mut sum = 0.0f32;
        for (k, slot) in row.iter_mut().take(n.min(width)).enumerate() {
            let x = (xmin + k) as f32 - center + 0.5;
            let w = lanczos3(x / filter_scale);
            *slot = w;
            sum += w;
        }
        // Normalise so the filter preserves brightness. A kernel that sums to
        // 0.98 darkens the image by 2 % everywhere, which no visual check
        // catches and every tensor comparison does.
        if sum != 0.0 {
            for w in row.iter_mut().take(n.min(width)) {
                *w /= sum;
            }
        }
        starts.push(xmin);
    }
    Taps {
        starts,
        weights,
        width,
    }
}

/// Separable Lanczos resize of an interleaved `channels`-plane image.
///
/// Input and output are `f32` in whatever units the caller uses; this does no
/// rescaling of its own, so it can be applied before or after normalisation
/// without changing meaning.
#[must_use]
pub fn resize_lanczos(
    src: &[f32],
    sw: usize,
    sh: usize,
    dw: usize,
    dh: usize,
    channels: usize,
) -> Vec<f32> {
    if sw == dw && sh == dh {
        return src.to_vec();
    }
    // Horizontal pass: (sh, sw) -> (sh, dw).
    let hx = build_taps(sw, dw);
    let mut mid = vec![0.0f32; sh * dw * channels];
    for y in 0..sh {
        for x in 0..dw {
            let start = hx.starts[x];
            let row = &hx.weights[x * hx.width..x * hx.width + hx.width];
            for c in 0..channels {
                let mut acc = 0.0f32;
                for (k, &w) in row.iter().enumerate() {
                    if w == 0.0 {
                        continue;
                    }
                    let sx = (start + k).min(sw - 1);
                    acc += w * src[(y * sw + sx) * channels + c];
                }
                mid[(y * dw + x) * channels + c] = acc;
            }
        }
    }
    // Vertical pass: (sh, dw) -> (dh, dw).
    let vy = build_taps(sh, dh);
    let mut out = vec![0.0f32; dh * dw * channels];
    for y in 0..dh {
        let start = vy.starts[y];
        let row = &vy.weights[y * vy.width..y * vy.width + vy.width];
        for x in 0..dw {
            for c in 0..channels {
                let mut acc = 0.0f32;
                for (k, &w) in row.iter().enumerate() {
                    if w == 0.0 {
                        continue;
                    }
                    let sy = (start + k).min(sh - 1);
                    acc += w * mid[(sy * dw + x) * channels + c];
                }
                out[(y * dw + x) * channels + c] = acc;
            }
        }
    }
    out
}

/// The tile grid a given image size produces, before the thumbnail.
///
/// Returned as `(rows, cols)` so the caller can build the `<row_r_col_c>`
/// markers — the prompt assembly and the pixel tiling MUST agree, and deriving
/// both from one function is what keeps them agreeing.
#[must_use]
pub const fn tile_grid(width: usize, height: usize, max_edge: usize) -> (usize, usize) {
    if width <= max_edge && height <= max_edge {
        return (0, 0);
    }
    (height.div_ceil(max_edge), width.div_ceil(max_edge))
}

/// Longest-edge resize target, preserving aspect ratio.
#[must_use]
pub fn fit_longest_edge(width: usize, height: usize, longest: usize) -> (usize, usize) {
    if width.max(height) == longest {
        return (width, height);
    }
    let scale = longest as f32 / width.max(height) as f32;
    (
        ((width as f32 * scale).round() as usize).max(1),
        ((height as f32 * scale).round() as usize).max(1),
    )
}

/// Rescale to `[0,1]` then normalize to `[-1,1]`, matching
/// `rescale_factor 1/255` with mean and std 0.5.
#[must_use]
pub fn normalize_u8(pixels: &[u8]) -> Vec<f32> {
    // (x/255 - 0.5) / 0.5 == x/127.5 - 1. Written as the fused form because
    // the two-step version rounds twice in f32 for no benefit.
    pixels.iter().map(|&v| f32::from(v) / 127.5 - 1.0).collect()
}


/// PIL's PRECISION_BITS: `32 - 8 - 2`. Coefficients are held as `i32` scaled
/// by `1 << 22`, which leaves room for a u8 sample times a full kernel without
/// overflowing i32.
const PRECISION_BITS: i32 = 32 - 8 - 2;

/// Quantise one axis' normalised f64 weights to PIL's fixed-point form.
///
/// PIL rounds AWAY FROM ZERO (`+0.5` for positives, `-0.5` for negatives)
/// rather than using `round()`'s banker-ish behaviour on ties. Lanczos weights
/// are frequently negative — that is what makes it sharpen — so the negative
/// branch is not a formality.
fn quantise(w: f64) -> i32 {
    let scaled = w * f64::from(1 << PRECISION_BITS);
    if w < 0.0 {
        (scaled - 0.5) as i32
    } else {
        (scaled + 0.5) as i32
    }
}

/// One output position's window: `n` source samples from `start`, where its
/// weights begin in [`FixedTaps::k`], and which of the distinct rows they are.
struct Win {
    start: usize,
    n: usize,
    at: usize,
    /// Read when the table is packed for AVX2, so by nothing elsewhere.
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    row: usize,
}

/// Taps in PIL's fixed-point form, computed in f64 then quantised.
///
/// The row kernels read windows and weights unchecked, on two facts that
/// [`build_fixed_taps`] checks once for the whole table: every window ends
/// inside `src` samples, and every row of weights inside `k`.
struct FixedTaps {
    wins: Vec<Win>,
    /// The DISTINCT rows of weights, one after the other.
    k: Vec<i32>,
    src: usize,
}

impl FixedTaps {
    /// The weights of one window.
    fn weights(&self, w: &Win) -> &[i32] {
        &self.k[w.at..w.at + w.n]
    }
}

const fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

fn build_fixed_taps(src: usize, dst: usize) -> FixedTaps {
    // f64 throughout, matching PIL: the coefficients are computed and
    // NORMALISED in double, and only then quantised. Normalising after
    // quantisation would make the weights sum to slightly off 1<<22 and tint
    // the whole image.
    let scale = src as f64 / dst as f64;
    let filter_scale = if scale < 1.0 { 1.0 } else { scale };
    let support = 3.0 * filter_scale;
    let ksize = (support.ceil() as usize) * 2 + 1;

    let mut wins = Vec::with_capacity(dst);
    let mut k: Vec<i32> = Vec::new();
    let inv = 1.0 / filter_scale;
    // Output positions `period` apart sit on the source grid the same way and
    // take the same weights, `src / gcd` samples further on. That is exact in
    // f64 when `period` is a power of two: the scale and every centre are then
    // whole multiples of `1 / (2 * period)`, and none of them is rounded. With
    // any other period the rounding differs from one repeat to the next, and so
    // may a weight, so those tables are computed in full.
    let period = dst / gcd(src, dst).max(1);
    let mut seen: Vec<Option<(usize, usize)>> =
        vec![None; if period.is_power_of_two() { period } else { 0 }];
    let mut rows = 0;
    // One output position's weights before they are quantised.
    let mut scratch = vec![0.0f64; ksize];

    for xx in 0..dst {
        let center = (xx as f64 + 0.5) * scale;
        let (lo, hi) = (center - support + 0.5, center + support + 0.5);
        // `(int)(v + 0.5)` in C truncates toward zero; both values are
        // non-negative here after the clamp, so this matches.
        let xmin = (lo as isize).max(0) as usize;
        let xmax = ((hi as isize).max(0) as usize).min(src);
        // Never past `ksize`: a window is `2 * support` wide and `ksize` is odd.
        let n = xmax.saturating_sub(xmin).min(ksize);

        // A window cut off at an edge is like no other.
        let whole = lo >= 0.0 && hi as usize <= src;
        let repeat = seen.get_mut(xx % period).filter(|_| whole);
        if let Some(Some((at, row))) = repeat.as_deref() {
            wins.push(Win {
                start: xmin,
                n,
                at: *at,
                row: *row,
            });
            continue;
        }

        let w = &mut scratch[..n];
        let mut ww = 0.0f64;
        for (x, slot) in w.iter_mut().enumerate() {
            let v = lanczos3_f64(((x + xmin) as f64 - center + 0.5) * inv);
            *slot = v;
            ww += v;
        }
        if ww != 0.0 {
            for slot in w.iter_mut() {
                *slot /= ww;
            }
        }
        let at = k.len();
        k.extend(w.iter().map(|&v| quantise(v)));
        if let Some(slot) = repeat {
            *slot = Some((at, rows));
        }
        wins.push(Win {
            start: xmin,
            n,
            at,
            row: rows,
        });
        rows += 1;
    }
    assert!(
        wins.iter().all(|w| w.start + w.n <= src && w.at + w.n <= k.len()),
        "a resampling window outside its image"
    );
    FixedTaps { wins, k, src }
}

/// f64 Lanczos-3, for coefficient computation.
fn lanczos3_f64(x: f64) -> f64 {
    const A: f64 = 3.0;
    if x == 0.0 {
        return 1.0;
    }
    if x.abs() >= A {
        return 0.0;
    }
    let px = std::f64::consts::PI * x;
    (px.sin() / px) * ((px / A).sin() / (px / A))
}

/// `clamp(acc >> PRECISION_BITS, 0, 255)` — PIL's `clip8`, which is a lookup
/// table over the same arithmetic.
const fn clip8(acc: i32) -> u8 {
    let v = acc >> PRECISION_BITS;
    if v <= 0 {
        0
    } else if v >= 255 {
        255
    } else {
        v as u8
    }
}

/// **PIL-faithful** Lanczos resize on `u8` samples.
///
/// This is the one the content path uses. The `f32` [`resize_lanczos`] above
/// remains as the readable scalar twin and as the thing that proves the
/// CONVENTIONS (half-pixel centres, kernel widening, weight normalisation) —
/// but it is not what the reference computes, and the difference is not
/// academic: it left a residual of exactly one quantisation level, which
/// **flipped a generated token at step 5**.
///
/// Three details carry that difference, and each is invisible in a
/// floating-point idealisation:
///
/// 1. **Coefficients are quantised to `i32` at `1 << 22`** after being
///    normalised in `f64`.
/// 2. **Accumulation is integer**, seeded with `1 << (PRECISION_BITS - 1)` so
///    the final shift rounds instead of truncating.
/// 3. **The intermediate is `u8`.** PIL runs the horizontal pass into an
///    8-bit image and then resamples THAT vertically — so the round-off
///    happens twice, on purpose. Keeping f32 between the passes is "more
///    accurate" and produces a different picture.
#[must_use]
pub fn resize_lanczos_u8(
    src: &[u8],
    sw: usize,
    sh: usize,
    dw: usize,
    dh: usize,
    channels: usize,
) -> Vec<u8> {
    if sw == dw && sh == dh {
        return src.to_vec();
    }
    let tx = (sw != dw).then(|| build_fixed_taps(sw, dw));
    // Horizontal: (sh, sw) -> (sh, dw), quantised to u8.
    let mid: Vec<u8> = if let Some(t) = &tx {
        #[cfg(target_arch = "x86_64")]
        let packed = (channels == 3 && have_avx2()).then(|| PackedTaps::new(t));
        let mut out = vec![0u8; sh * dw * channels];
        // One task per output row. Rows share only immutable inputs, so this
        // is bit-identical to the serial loop — the arithmetic within a row is
        // untouched and rows never interact.
        out.par_chunks_mut(dw * channels)
            .enumerate()
            .for_each_init(Vec::<u8>::new, |tail, (y, orow)| {
                let srow = &src[y * sw * channels..(y + 1) * sw * channels];
                #[cfg(target_arch = "x86_64")]
                if let Some(packed) = &packed {
                    // SAFETY: made only when `have_avx2()` answered yes.
                    #[allow(unsafe_code)]
                    unsafe {
                        horizontal_rgb_avx2(tail, orow, srow, packed);
                    }
                    return;
                }
                let _ = tail;
                horizontal_row(orow, srow, t, channels);
            });
        out
    } else {
        src.to_vec()
    };
    if sh == dh {
        return mid;
    }
    // Vertical: (sh, dw) -> (dh, dw), on the u8 intermediate.
    let own;
    let t = match &tx {
        // A square image scales the same way along both axes: one table.
        Some(tx) if (sw, dw) == (sh, dh) => tx,
        _ => {
            own = build_fixed_taps(sh, dh);
            &own
        }
    };
    let wide = dw * channels;
    let avx2 = have_avx2();
    // Going down by an odd whole number, some samples sit exactly on the kernel's
    // zeros: 5 taps of 18 from 1536 to 512. By an even one they fall between them,
    // and most tables have no zero: their rows are not asked.
    #[cfg(target_arch = "x86_64")]
    let zeros = t.k.contains(&0);
    // Consumed only by the x86_64 arm below.
    #[cfg(not(target_arch = "x86_64"))]
    let _ = avx2;
    let mut out = vec![0u8; dh * wide];
    // Tap loop OUTSIDE, row loop inside: for one output row, each tap is a
    // contiguous source row scaled by one weight and added into an i32
    // accumulator row -- an AXPY the compiler widens. The per-sample form it
    // replaces walked the taps down a column (`mid[((start + kk) * dw + x) *
    // channels + c]`), recomputing a strided index and a bounds check per MAC,
    // and could not vectorise. Integer arithmetic, and PIL's precision budget
    // means no partial sum overflows, so the reordering is byte-identical.
    out.par_chunks_mut(wide)
        .enumerate()
        .for_each_init(
            // The plain row keeps its sums here, the AVX2 one its tap list.
            || (vec![0i32; if avx2 { 0 } else { wide }], Vec::<(usize, i32)>::new()),
            |(acc, rows), (y, orow)| {
                let win = &t.wins[y];
                let (start, row) = (win.start, t.weights(win));
                #[cfg(target_arch = "x86_64")]
                if avx2 {
                    // SAFETY: `avx2` was probed by `have_avx2()` above.
                    #[allow(unsafe_code)]
                    unsafe {
                        vertical_row_avx2(rows, orow, &mid, start, row, zeros, wide);
                    }
                    return;
                }
                let _ = rows;
                vertical_row(acc, orow, &mid, start, row, wide);
            },
        );
    out
}

/// One output row of the vertical pass: `orow = clip8(seed + SUM_k w_k * src_k)`
/// where `src_k` is input row `start + k`, `wide` samples long.
#[inline(always)]
fn vertical_row(acc: &mut [i32], orow: &mut [u8], mid: &[u8], start: usize, taps: &[i32], wide: usize) {
    let seed = 1 << (PRECISION_BITS - 1);
    // A tap that weighs nothing adds nothing.
    let mut taps = taps.iter().enumerate().filter(|&(_, &w)| w != 0);
    // The first tap starts the sum, so the accumulator is never filled first.
    if let Some((kk, &w)) = taps.next() {
        let src = &mid[(start + kk) * wide..(start + kk + 1) * wide];
        for (a, &s) in acc.iter_mut().zip(src) {
            *a = seed + i32::from(s) * w;
        }
    } else {
        acc.fill(seed);
    }
    for (kk, &w) in taps {
        let src = &mid[(start + kk) * wide..(start + kk + 1) * wide];
        for (a, &s) in acc.iter_mut().zip(src) {
            *a += i32::from(s) * w;
        }
    }
    for (o, &a) in orow.iter_mut().zip(acc.iter()) {
        *o = clip8(a);
    }
}

/// One output row of the horizontal pass, from one input row `srow`.
///
/// The RGB case -- every image this crate preprocesses, since `to_rgb8` runs
/// first -- reads each tap's three samples from one window slice and keeps the
/// three accumulators side by side: one weight load feeds three MACs, and no
/// per-tap index (`(y * sw + start + kk) * channels + c`) or bounds check is
/// recomputed. Same products, same order per channel: byte-identical.
#[inline(always)]
fn horizontal_row(orow: &mut [u8], srow: &[u8], t: &FixedTaps, channels: usize) {
    let seed: i32 = 1 << (PRECISION_BITS - 1);
    if channels == 3 {
        assert!(srow.len() >= t.src * 3, "a source row shorter than its table");
        for (w, o) in t.wins.iter().zip(orow.chunks_exact_mut(3)) {
            // SAFETY: `start + n <= src` and `at + n <= k.len()` for every
            // window of a table (checked where it is built, and the fields are
            // private to this module), and `srow` holds `src` pixels (above).
            #[allow(unsafe_code)]
            let (win, taps) = unsafe {
                (
                    srow.get_unchecked(w.start * 3..(w.start + w.n) * 3),
                    t.k.get_unchecked(w.at..w.at + w.n),
                )
            };
            let (mut r, mut g, mut b) = (seed, seed, seed);
            for (px, &w) in win.chunks_exact(3).zip(taps) {
                r += i32::from(px[0]) * w;
                g += i32::from(px[1]) * w;
                b += i32::from(px[2]) * w;
            }
            o[0] = clip8(r);
            o[1] = clip8(g);
            o[2] = clip8(b);
        }
        return;
    }
    for (win, o) in t.wins.iter().zip(orow.chunks_exact_mut(channels)) {
        let taps = t.weights(win);
        for (c, o) in o.iter_mut().enumerate() {
            let mut acc = seed;
            for (kk, &w) in taps.iter().enumerate() {
                acc += i32::from(srow[(win.start + kk) * channels + c]) * w;
            }
            *o = clip8(acc);
        }
    }
}

/// [`vertical_row`] with AVX2: the same integers, so the same bytes.
///
/// 64 samples of the output row sit in eight registers while every tap is added
/// to them, and leave as 64 bytes: no sum is ever stored. The shift and the two
/// saturating packs are [`clip8`] for every `i32`. `rows` is
/// scratch: where each tap's source row begins, and its weight. With `zeros`,
/// taps that weigh nothing are looked for and left out.
///
/// aarch64 and wasm32 run [`vertical_row`], whose loop their baseline vectors
/// already widen.
///
/// # Safety
/// The caller must have verified `avx2`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(unsafe_code)]
unsafe fn vertical_row_avx2(
    rows: &mut Vec<(usize, i32)>,
    orow: &mut [u8],
    mid: &[u8],
    start: usize,
    taps: &[i32],
    zeros: bool,
    wide: usize,
) {
    use std::arch::x86_64::{
        _mm_loadl_epi64, _mm_storel_epi64, _mm256_add_epi32, _mm256_castsi256_si128,
        _mm256_cvtepu8_epi32, _mm256_mullo_epi32, _mm256_packs_epi32, _mm256_packus_epi16,
        _mm256_permutevar8x32_epi32, _mm256_set1_epi32, _mm256_setr_epi32, _mm256_srai_epi32,
        _mm256_storeu_si256,
    };
    rows.clear();
    let taps = taps.iter().enumerate().map(|(kk, &w)| ((start + kk) * wide, w));
    if zeros {
        rows.extend(taps.filter(|&(_, w)| w != 0));
    } else {
        rows.extend(taps);
    }
    assert!(
        orow.len() == wide && rows.iter().all(|&(at, _)| at + wide <= mid.len()),
        "a tap outside the image"
    );

    let seed = 1 << (PRECISION_BITS - 1);
    // `$sum += $w * the eight samples $at bytes into this tap's tile`.
    macro_rules! add {
        ($sum:ident, $p:expr, $at:expr, $w:expr) => {
            // SAFETY: the caller's tile keeps `$at + 8` samples inside the row.
            let s = unsafe { _mm256_cvtepu8_epi32(_mm_loadl_epi64($p.add($at).cast())) };
            $sum = _mm256_add_epi32($sum, _mm256_mullo_epi32(s, $w));
        };
    }
    // Four registers of sums to 32 bytes in order: the packs work within each
    // 128-bit half, so the fours of bytes come out as 0 2 4 6 1 3 5 7.
    let order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    macro_rules! bytes {
        ($a:expr, $b:expr, $c:expr, $d:expr) => {{
            let ab = _mm256_packs_epi32(
                _mm256_srai_epi32::<PRECISION_BITS>($a),
                _mm256_srai_epi32::<PRECISION_BITS>($b),
            );
            let cd = _mm256_packs_epi32(
                _mm256_srai_epi32::<PRECISION_BITS>($c),
                _mm256_srai_epi32::<PRECISION_BITS>($d),
            );
            _mm256_permutevar8x32_epi32(_mm256_packus_epi16(ab, cd), order)
        }};
    }
    let mut x = 0;
    while x + 64 <= wide {
        let s = _mm256_set1_epi32(seed);
        let (mut a, mut b, mut c, mut d) = (s, s, s, s);
        let (mut e, mut f, mut g, mut h) = (s, s, s, s);
        for &(at, w) in rows.iter() {
            // SAFETY: `at + wide <= mid.len()` (asserted) and `x + 64 <= wide`.
            let p = unsafe { mid.as_ptr().add(at + x) };
            let w = _mm256_set1_epi32(w);
            add!(a, p, 0, w);
            add!(b, p, 8, w);
            add!(c, p, 16, w);
            add!(d, p, 24, w);
            add!(e, p, 32, w);
            add!(f, p, 40, w);
            add!(g, p, 48, w);
            add!(h, p, 56, w);
        }
        // SAFETY: `x + 64 <= wide == orow.len()`.
        unsafe {
            let o = orow.as_mut_ptr().add(x);
            _mm256_storeu_si256(o.cast(), bytes!(a, b, c, d));
            _mm256_storeu_si256(o.add(32).cast(), bytes!(e, f, g, h));
        }
        x += 64;
    }
    while x + 8 <= wide {
        let mut a = _mm256_set1_epi32(seed);
        for &(at, w) in rows.iter() {
            // SAFETY: as above, with `x + 8 <= wide`.
            let p = unsafe { mid.as_ptr().add(at + x) };
            add!(a, p, 0, _mm256_set1_epi32(w));
        }
        // SAFETY: `x + 8 <= wide == orow.len()`; the eight bytes come first.
        unsafe {
            let o = orow.as_mut_ptr().add(x);
            _mm_storel_epi64(o.cast(), _mm256_castsi256_si128(bytes!(a, a, a, a)));
        }
        x += 8;
    }
    for (x, o) in orow.iter_mut().enumerate().skip(x) {
        *o = clip8(rows.iter().fold(seed, |a, &(at, w)| a + i32::from(mid[at + x]) * w));
    }
}

/// A [`FixedTaps`] table laid out for [`horizontal_rgb_avx2`].
///
/// Weights go four to a block. Two samples and two weights meet in one
/// multiply-and-add of 16-bit words, and a 22-bit weight does not fit one, so a
/// block holds the low 12 bits of its four weights and then what is above them.
/// Every row has the same number of blocks, filled up with zero weights.
#[cfg(target_arch = "x86_64")]
struct PackedTaps {
    /// Per output pixel: the byte its window starts at, and its first block.
    at: Vec<(usize, usize)>,
    /// `[low; 16], [high; 16]`: the first half of each is weights 0 and 1 four
    /// times over (R, G, B and an unused pair), the second weights 2 and 3.
    blocks: Vec<[i16; 32]>,
    /// Blocks a row.
    per_row: usize,
    /// Source pixels a row.
    src: usize,
    /// How many pixels, from the left, only read inside the source row.
    inside: usize,
}

#[cfg(target_arch = "x86_64")]
impl PackedTaps {
    fn new(t: &FixedTaps) -> Self {
        let most = t.wins.iter().map(|w| w.n).max().unwrap_or(0);
        let per_row = most.div_ceil(4).max(1);
        let mut blocks: Vec<[i16; 32]> = Vec::new();
        for w in &t.wins {
            // The rows are numbered in the order they first appear.
            if w.row * per_row == blocks.len() {
                blocks.resize(blocks.len() + per_row, [0; 32]);
                for (i, &k) in t.weights(w).iter().enumerate() {
                    let block = &mut blocks[w.row * per_row + i / 4];
                    for channel in 0..4 {
                        let word = i % 4 / 2 * 8 + channel * 2 + i % 2;
                        block[word] = (k & 0xFFF) as i16;
                        block[16 + word] = (k >> 12) as i16;
                    }
                }
            }
        }
        let at: Vec<_> = t.wins.iter().map(|w| (w.start * 3, w.row * per_row)).collect();
        assert!(
            at.iter().all(|&(byte, block)| byte <= t.src * 3 && block + per_row <= blocks.len()),
            "a packed window without its weights"
        );
        // The windows move right with the pixels. The last pixel is never
        // counted: a store there would run one byte past the row.
        let reach = per_row * 12 + 4;
        let inside = at.partition_point(|&(byte, _)| byte + reach <= t.src * 3);
        Self {
            inside: inside.min(at.len().saturating_sub(1)),
            at,
            blocks,
            per_row,
            src: t.src,
        }
    }
}

/// [`horizontal_row`] for RGB with AVX2: the same sums modulo 2^32, and the
/// true sum fits an `i32`, so the same bytes.
///
/// One 16-byte load holds four source pixels. A shuffle pairs neighbouring
/// samples of each channel, and one multiply-and-add takes the low and one the
/// high part of four weights: 12 products a step where the plain loop makes one
/// at a time. Windows near the right edge read a copy of the row's end with
/// zeros behind it (`tail`, scratch).
///
/// aarch64 and wasm32 run [`horizontal_row`]. A NEON twin would be `vld3` and
/// `vmlal`, and is not written yet.
///
/// # Safety
/// The caller must have verified `avx2`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(unsafe_code)]
unsafe fn horizontal_rgb_avx2(tail: &mut Vec<u8>, orow: &mut [u8], srow: &[u8], t: &PackedTaps) {
    // SAFETY: AVX2 is this function's own contract.
    unsafe {
        match t.per_row {
            // Every upscale: six taps.
            2 => rgb_row_avx2::<2>(tail, orow, srow, t),
            // The thumbnail, from 1536 and from 2048.
            5 => rgb_row_avx2::<5>(tail, orow, srow, t),
            6 => rgb_row_avx2::<6>(tail, orow, srow, t),
            _ => rgb_row_avx2::<0>(tail, orow, srow, t),
        }
    }
}

/// The body of [`horizontal_rgb_avx2`] for `N` blocks a row, 0 for any number.
///
/// # Safety
/// The caller must have verified `avx2`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(unsafe_code)]
unsafe fn rgb_row_avx2<const N: usize>(
    tail: &mut Vec<u8>,
    orow: &mut [u8],
    srow: &[u8],
    t: &PackedTaps,
) {
    let n = if N == 0 { t.per_row } else { N };
    assert!(n == t.per_row && srow.len() == t.src * 3 && orow.len() == t.at.len() * 3);
    let (inside, rest) = t.at.split_at(t.inside);
    for (i, &(byte, block)) in inside.iter().enumerate() {
        // SAFETY: an inside pixel reads `n * 12 + 4` bytes from `byte`, which
        // end in the row, and its `n` blocks exist (both checked when the table
        // was packed). The last output pixel is never an inside one, so the
        // fourth byte stored lands on the next pixel, which is written later.
        unsafe {
            let px = rgb_pixel_avx2::<N>(srow.as_ptr().add(byte), t.blocks.as_ptr().add(block), n);
            orow.as_mut_ptr().add(i * 3).cast::<i32>().write_unaligned(px);
        }
    }
    // A pixel that is not inside starts at most `4 * n + 1` pixels from the end.
    let from = t.src.saturating_sub(4 * n + 2) * 3;
    tail.clear();
    tail.extend_from_slice(&srow[from..]);
    tail.resize(srow.len() - from + n * 12 + 4, 0);
    for (o, &(byte, block)) in orow[t.inside * 3..].chunks_exact_mut(3).zip(rest) {
        let window = &tail[byte - from..][..n * 12 + 4];
        // SAFETY: the window was just sliced to what the kernel reads, and the
        // blocks exist as above.
        let px = unsafe { rgb_pixel_avx2::<N>(window.as_ptr(), t.blocks.as_ptr().add(block), n) };
        o.copy_from_slice(&px.to_le_bytes()[..3]);
    }
}

/// One output pixel as `R, G, B, 0`, from `n` blocks of four taps (`N` of them,
/// unless `N` is 0).
///
/// # Safety
/// The caller must have verified `avx2`, `n * 12 + 4` bytes must be readable at
/// `src` and `n` blocks at `blocks`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
#[allow(unsafe_code)]
unsafe fn rgb_pixel_avx2<const N: usize>(
    src: *const u8,
    blocks: *const [i16; 32],
    n: usize,
) -> i32 {
    use std::arch::x86_64::{
        _mm_add_epi32, _mm_cvtsi128_si32, _mm_loadu_si128, _mm_packs_epi32, _mm_packus_epi16,
        _mm_srai_epi32, _mm256_add_epi32, _mm256_broadcastsi128_si256, _mm256_castsi256_si128,
        _mm256_extracti128_si256, _mm256_loadu_si256, _mm256_madd_epi16, _mm256_setr_epi8,
        _mm256_setr_epi32, _mm256_setzero_si256, _mm256_shuffle_epi8, _mm256_slli_epi32,
    };
    const SEED: i32 = 1 << (PRECISION_BITS - 1);
    // R0 R1 G0 G1 B0 B1 and R2 R3 G2 G3 B2 B3, each widened to 16 bits.
    let pairs = _mm256_setr_epi8(
        0, -1, 3, -1, 1, -1, 4, -1, 2, -1, 5, -1, -1, -1, -1, -1, //
        6, -1, 9, -1, 7, -1, 10, -1, 8, -1, 11, -1, -1, -1, -1, -1,
    );
    let n = if N == 0 { n } else { N };
    let mut low = _mm256_setr_epi32(SEED, SEED, SEED, 0, 0, 0, 0, 0);
    let mut high = _mm256_setzero_si256();
    for i in 0..n {
        // SAFETY: 16 bytes at `12 * i` end at `12 * n + 4` for the last block,
        // and block `i < n` is readable.
        let (s, lo, hi) = unsafe {
            let k = blocks.add(i).cast::<i16>();
            (
                _mm256_broadcastsi128_si256(_mm_loadu_si128(src.add(12 * i).cast())),
                _mm256_loadu_si256(k.cast()),
                _mm256_loadu_si256(k.add(16).cast()),
            )
        };
        let s = _mm256_shuffle_epi8(s, pairs);
        low = _mm256_add_epi32(low, _mm256_madd_epi16(s, lo));
        high = _mm256_add_epi32(high, _mm256_madd_epi16(s, hi));
    }
    let sum = _mm256_add_epi32(low, _mm256_slli_epi32::<12>(high));
    let sum = _mm_add_epi32(_mm256_castsi256_si128(sum), _mm256_extracti128_si256::<1>(sum));
    // The shift and the saturating packs are `clip8`.
    let px = _mm_srai_epi32::<PRECISION_BITS>(sum);
    let px = _mm_packs_epi32(px, px);
    _mm_cvtsi128_si32(_mm_packus_epi16(px, px))
}

/// RGBA to RGB, the alpha byte dropped.
pub(crate) fn drop_alpha(rgba: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(rgba.len() / 4 * 3);
    #[cfg(target_arch = "x86_64")]
    if have_avx2() {
        // SAFETY: AVX2 is there.
        #[allow(unsafe_code)]
        unsafe {
            drop_alpha_avx2(rgba, &mut out);
        }
    }
    drop_alpha_from(rgba, &mut out);
    out
}

/// The pixels of `rgba` that `out` does not have yet.
fn drop_alpha_from(rgba: &[u8], out: &mut Vec<u8>) {
    for p in rgba[out.len() / 3 * 4..].chunks_exact(4) {
        out.extend_from_slice(&p[..3]);
    }
}

/// [`drop_alpha_from`] with AVX2, eight pixels a trip, as far as whole 32-byte
/// stores fit: a trip writes 24 bytes that count and eight that the next one
/// writes over. The last pixels are left to the scalar loop.
///
/// aarch64 and wasm32 run the scalar loop. A NEON twin is `vld4` and `vst3`,
/// and is not written yet.
///
/// # Safety
/// The caller must have verified `avx2`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(unsafe_code)]
unsafe fn drop_alpha_avx2(rgba: &[u8], out: &mut Vec<u8>) {
    use std::arch::x86_64::{
        _mm256_loadu_si256, _mm256_permutevar8x32_epi32, _mm256_setr_epi8, _mm256_setr_epi32, _mm256_shuffle_epi8,
        _mm256_storeu_si256,
    };
    let bytes = rgba.len() / 4 * 3;
    out.clear();
    out.reserve(bytes);
    let trips = if bytes < 32 { 0 } else { (bytes - 32) / 24 + 1 };
    // Twelve bytes at the bottom of each half, then the halves joined.
    let pick = _mm256_setr_epi8(
        0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, -1, -1, -1, -1, //
        0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, -1, -1, -1, -1,
    );
    let join = _mm256_setr_epi32(0, 1, 2, 4, 5, 6, 7, 7);
    for i in 0..trips {
        // SAFETY: trip `i` stores `[24 * i, 24 * i + 32)`, inside the reserved
        // `bytes`, and loads `[32 * i, 32 * i + 32)`: `24 * i + 24 <= bytes`
        // makes that `4 / 3 * bytes` at most, the whole pixels of `rgba`.
        unsafe {
            let px = _mm256_loadu_si256(rgba.as_ptr().add(32 * i).cast());
            let px = _mm256_permutevar8x32_epi32(_mm256_shuffle_epi8(px, pick), join);
            _mm256_storeu_si256(out.as_mut_ptr().add(24 * i).cast(), px);
        }
    }
    // SAFETY: the trips wrote the first `24 * trips` bytes.
    unsafe {
        out.set_len(24 * trips);
    }
}

/// One row of interleaved RGB, as long as `r`, to its three planes, normalised.
///
/// `v / 127.5 - 1` is [`normalize_u8`]'s own expression, so the floats are the
/// same. `row` may go on past the pixels wanted.
fn planes_row(row: &[u8], r: &mut [f32], g: &mut [f32], b: &mut [f32]) {
    for (((px, r), g), b) in row.chunks_exact(3).zip(r).zip(g).zip(b) {
        *r = f32::from(px[0]) / 127.5 - 1.0;
        *g = f32::from(px[1]) / 127.5 - 1.0;
        *b = f32::from(px[2]) / 127.5 - 1.0;
    }
}

/// [`planes_row`] with AVX2: the same divide and subtract, so the same bits.
///
/// Eight pixels a trip. A permute puts four of them into each half of the
/// register, and one shuffle a channel then picks its bytes out as eight 32-bit
/// integers. The load reads eight bytes too many, so the last pixels of the
/// image go through [`planes_row`].
///
/// aarch64 and wasm32 run [`planes_row`]. A NEON twin would start with `vld3`,
/// and is not written yet.
///
/// # Safety
/// The caller must have verified `avx2`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(unsafe_code)]
unsafe fn planes_row_avx2(row: &[u8], r: &mut [f32], g: &mut [f32], b: &mut [f32]) {
    use std::arch::x86_64::{
        _mm256_cvtepi32_ps, _mm256_div_ps, _mm256_loadu_si256, _mm256_permutevar8x32_epi32,
        _mm256_set1_ps, _mm256_setr_epi8, _mm256_setr_epi32, _mm256_shuffle_epi8, _mm256_storeu_ps,
        _mm256_sub_ps,
    };
    let n = r.len();
    assert!(g.len() == n && b.len() == n && row.len() >= n * 3, "planes of different lengths");
    let trips = if row.len() < 32 { 0 } else { (n / 8).min((row.len() - 32) / 24 + 1) };
    let halves = _mm256_setr_epi32(0, 1, 2, 2, 3, 4, 5, 5);
    // The byte of this channel in each of a half's four pixels, zeros above it.
    macro_rules! channel {
        ($c:literal) => {
            _mm256_setr_epi8(
                $c, -1, -1, -1, $c + 3, -1, -1, -1, $c + 6, -1, -1, -1, $c + 9, -1, -1, -1, //
                $c, -1, -1, -1, $c + 3, -1, -1, -1, $c + 6, -1, -1, -1, $c + 9, -1, -1, -1,
            )
        };
    }
    let (cr, cg, cb) = (channel!(0), channel!(1), channel!(2));
    let (half, one) = (_mm256_set1_ps(127.5), _mm256_set1_ps(1.0));
    for i in 0..trips {
        // SAFETY: `trips` keeps `24 * i + 32` bytes inside `row` and
        // `8 * i + 8` floats inside each plane (lengths asserted above).
        unsafe {
            let px = _mm256_loadu_si256(row.as_ptr().add(24 * i).cast());
            let px = _mm256_permutevar8x32_epi32(px, halves);
            for (plane, pick) in [(r.as_mut_ptr(), cr), (g.as_mut_ptr(), cg), (b.as_mut_ptr(), cb)] {
                let v = _mm256_cvtepi32_ps(_mm256_shuffle_epi8(px, pick));
                _mm256_storeu_ps(plane.add(8 * i), _mm256_sub_ps(_mm256_div_ps(v, half), one));
            }
        }
    }
    let at = trips * 8;
    planes_row(&row[at * 3..], &mut r[at..], &mut g[at..], &mut b[at..]);
}

/// AVX2 present? Always `false` off x86_64, where the plain kernels are the
/// only ones (NEON and simd128 are those targets' baselines, so the plain build
/// already uses them).
#[allow(clippy::missing_const_for_fn)]
fn have_avx2() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx2")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// The vision encoder wants both dimensions to be exact multiples of the tile
/// size, so the split is a clean grid rather than a grid plus an odd remainder.
///
/// This is `Idefics3ImageProcessor.resize_for_vision_encoder`, and its
/// asymmetry is deliberate: the LONGER edge is rounded up first, the shorter
/// edge is derived from the aspect ratio and THEN rounded up. Rounding both
/// independently would distort a non-square image differently at each size.
#[must_use]
pub fn vision_encoder_size(width: usize, height: usize, tile: usize) -> (usize, usize) {
    let aspect = width as f64 / height as f64;
    if width >= height {
        let w = width.div_ceil(tile) * tile;
        let h = ((w as f64 / aspect) as usize).div_ceil(tile) * tile;
        (w, h.max(tile))
    } else {
        let h = height.div_ceil(tile) * tile;
        let w = ((h as f64 * aspect) as usize).div_ceil(tile) * tile;
        (w.max(tile), h)
    }
}

/// One image, preprocessed into what the tower and the prompt both need.
///
/// `rows`/`cols` are carried alongside the pixels precisely because the prompt
/// assembly must emit `<row_r_col_c>` markers that agree with this tiling. Two
/// independent derivations of the same grid is how they silently disagree.
pub struct Preprocessed {
    /// `(tiles, 3, tile, tile)` planar CHW, normalized to `[-1, 1]`.
    pub pixel_values: Vec<f32>,
    pub tiles: usize,
    pub rows: usize,
    pub cols: usize,
    pub tile: usize,
}

/// The size an image is resized to before tiling — step 2 of the content path.
///
/// Reported rather than recomputed by callers because the two-step rule is not
/// guessable from the output: the longest edge goes to 2048 FIRST, and only
/// then is each edge rounded up to a tile multiple. A viewer told "17 tiles"
/// and shown a 512x512 source has no way to see where the 2048 came from.
#[must_use]
pub fn resized_size(width: usize, height: usize) -> (usize, usize) {
    let (aw, ah) = fit_longest_edge(width, height, 2048);
    vision_encoder_size(aw, ah, 512)
}

/// The tile geometry an image WOULD get, without touching a pixel.
///
/// Returns `(tiles, rows, cols)`. Every step here is arithmetic on two
/// integers, so it costs nothing — which is the point: the caller can price a
/// prompt before committing to the resizes and the vision tower that would
/// produce it. Finding out a prompt is too long *after* running the tower over
/// two hundred frames is four minutes to learn something derivable up front.
#[must_use]
pub fn tile_geometry(width: usize, height: usize, split: bool) -> (usize, usize, usize) {
    const LONGEST: usize = 2048;
    const TILE: usize = 512;
    let (aw, ah) = fit_longest_edge(width, height, LONGEST);
    let (bw, bh) = vision_encoder_size(aw, ah, TILE);
    let (rows, cols) = if split { tile_grid(bw, bh, TILE) } else { (0, 0) };
    (rows * cols + 1, rows, cols)
}

/// Decoded RGB8 -> `pixel_values`, the whole Idefics3 content path.
///
/// The ORDER is the part worth stating, because it is not the obvious one and
/// each step changes the pixels:
///
/// 1. resize so the longest edge is `longest` (2048) — this UPSCALES a small
///    image, which is why a 512x512 input yields 17 tiles rather than 1;
/// 2. resize again so both edges are multiples of `tile` — usually a no-op
///    after step 1 for common aspect ratios, and never one for odd ones;
/// 3. cut the exact `rows x cols` grid of tiles;
/// 4. append a global thumbnail, which is the step-2 image resized DOWN to one
///    tile — **not** the original. That distinction was found the expensive
///    way: assuming the original left a residual of exactly one quantisation
///    level, which is too small to look wrong and too large to be noise.
///
/// Rescale/normalize come last, on `u8`, so every resize happens in the domain
/// PIL resizes in.
#[must_use]
pub fn preprocess_rgb8(rgb: &[u8], width: usize, height: usize) -> Preprocessed {
    preprocess_rgb8_opts(rgb, width, height, true)
}

/// The same path, with tile splitting optional.
///
/// # Why video turns splitting OFF
///
/// Splitting is what makes a still image legible: seventeen 512x512 tiles at
/// 64 tokens each is **1088 image tokens**, and the model reads fine print
/// because it sees the page at 2048px. For video that arithmetic inverts. The
/// text tower's `max_position_embeddings` is **8192**, so a split frame caps a
/// window at seven frames before the prompt does not fit at all — and seven
/// frames is not a window, it is a slideshow with a memory problem.
///
/// Unsplit, a frame is ONE tile: **64 tokens**. The same 8192 positions then
/// hold a hundred frames. Sixteen frames of temporal context beats one frame
/// of fine print when the question is "what happens in this clip", and the
/// reference implementations make the same trade for the same reason.
///
/// The unsplit tile is **exactly the global thumbnail the split path already
/// produces** — the same two resizes, the same final 512x512 — rather than a
/// second, subtly different route to a small image. That matters: the
/// thumbnail is gated bit-exactly against the reference (§16), so the video
/// path inherits that gate instead of needing its own.
#[must_use]
pub fn preprocess_rgb8_opts(
    rgb: &[u8],
    width: usize,
    height: usize,
    split: bool,
) -> Preprocessed {
    const LONGEST: usize = 2048;
    const TILE: usize = 512;

    let (aw, ah) = fit_longest_edge(width, height, LONGEST);
    // An identity resize is BORROWED. `resize_lanczos_u8` returns a copy when
    // the size does not change, and for a square image step 2 never changes
    // it (2048x2048 is already a tile multiple): a 12.6 MB `to_vec` per image
    // to produce bytes identical to its input.
    let a: std::borrow::Cow<'_, [u8]> = if (aw, ah) == (width, height) {
        std::borrow::Cow::Borrowed(rgb)
    } else {
        std::borrow::Cow::Owned(resize_lanczos_u8(rgb, width, height, aw, ah, 3))
    };
    let (bw, bh) = vision_encoder_size(aw, ah, TILE);
    let b: std::borrow::Cow<'_, [u8]> = if (bw, bh) == (aw, ah) {
        std::borrow::Cow::Borrowed(&a)
    } else {
        std::borrow::Cow::Owned(resize_lanczos_u8(&a, aw, ah, bw, bh, 3))
    };

    let (rows, cols) = if split {
        tile_grid(bw, bh, TILE)
    } else {
        // rows = cols = 0 is the shape `PromptLayout::image_block` already
        // encodes as "thumbnail only, no grid" — so the prompt and the pixels
        // agree here for the same reason they agree in the split case: one
        // derivation, used by both.
        (0, 0)
    };
    let per = TILE * TILE * 3;
    let tiles = rows * cols + 1;
    let mut pixel_values = vec![0.0f32; tiles * per];
    let avx2 = have_avx2();
    // Consumed only by the x86_64 arm below.
    #[cfg(not(target_arch = "x86_64"))]
    let _ = avx2;

    // `src` holds `TILE` rows of `TILE` RGB pixels, row `y` starting at
    // `y * stride` bytes.
    let mut write_tile = |idx: usize, src: &[u8], stride: usize| {
        // Interleaved HWC -> planar CHW (the tower's layout), normalised on
        // the way: each pixel is read once and its three planes written.
        let base = idx * per;
        let (r, rest) = pixel_values[base..base + per].split_at_mut(TILE * TILE);
        let (g, bl) = rest.split_at_mut(TILE * TILE);
        for y in 0..TILE {
            let row = &src[y * stride..];
            let o = y * TILE..(y + 1) * TILE;
            let (r, g, bl) = (&mut r[o.clone()], &mut g[o.clone()], &mut bl[o]);
            #[cfg(target_arch = "x86_64")]
            if avx2 {
                // SAFETY: `avx2` was probed by `have_avx2()` above.
                #[allow(unsafe_code)]
                unsafe {
                    planes_row_avx2(row, r, g, bl);
                }
                continue;
            }
            planes_row(row, r, g, bl);
        }
    };

    // Each grid tile is read in place from `b` at its row stride — the
    // `tile_buf` this replaces copied every tile's rows out first.
    for r in 0..rows {
        for c in 0..cols {
            let s = (r * TILE * bw + c * TILE) * 3;
            write_tile(r * cols + c, &b[s..], bw * 3);
        }
    }
    // The thumbnail is LAST, matching the prompt's `<global-img>` placement
    // after every `<row_r_col_c>` block.
    let thumb = resize_lanczos_u8(&b, bw, bh, TILE, TILE, 3);
    write_tile(rows * cols, &thumb, TILE * 3);

    Preprocessed {
        pixel_values,
        tiles,
        rows,
        cols,
        tile: TILE,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_kernel_is_one_at_zero_and_zero_at_the_integers() {
        assert!((lanczos3(0.0) - 1.0).abs() < 1e-6);
        // sinc has zeros at every non-zero integer inside the support.
        for k in [1.0f32, 2.0] {
            assert!(lanczos3(k).abs() < 1e-5, "lanczos3({k}) should vanish");
            assert!(lanczos3(-k).abs() < 1e-5);
        }
        // …and nothing outside the support.
        assert_eq!(lanczos3(3.0), 0.0);
        assert_eq!(lanczos3(4.5), 0.0);
    }

    #[test]
    fn weights_sum_to_one_at_every_output_position() {
        // Brightness preservation, the property a visual check cannot see.
        for (src, dst) in [(512, 2048), (2048, 512), (300, 512), (512, 300)] {
            let t = build_taps(src, dst);
            for i in 0..dst {
                let s: f32 = t.weights[i * t.width..(i + 1) * t.width].iter().sum();
                assert!(
                    (s - 1.0).abs() < 1e-4,
                    "{src}->{dst} position {i} sums to {s}"
                );
            }
        }
    }

    #[test]
    fn a_constant_image_survives_resizing_unchanged() {
        // The strongest cheap invariant: normalised weights times a constant
        // must give that constant back, at any scale, in both directions.
        for (sw, sh, dw, dh) in [(16, 16, 64, 64), (64, 64, 16, 16), (10, 20, 33, 7)] {
            let src = vec![0.37f32; sw * sh * 3];
            let out = resize_lanczos(&src, sw, sh, dw, dh, 3);
            assert_eq!(out.len(), dw * dh * 3);
            let worst = out.iter().map(|v| (v - 0.37).abs()).fold(0.0f32, f32::max);
            assert!(worst < 1e-4, "{sw}x{sh}->{dw}x{dh} drifted by {worst}");
        }
    }

    #[test]
    fn an_identity_resize_is_a_copy() {
        let src: Vec<f32> = (0..48).map(|i| i as f32).collect();
        assert_eq!(resize_lanczos(&src, 4, 4, 4, 4, 3), src);
    }

    #[test]
    fn the_grid_is_what_produced_seventeen_tiles() {
        // 512 -> upscaled to 2048 -> 4x4, plus the thumbnail = 17.
        assert_eq!(fit_longest_edge(512, 512, 2048), (2048, 2048));
        assert_eq!(tile_grid(2048, 2048, 512), (4, 4));
        assert_eq!(4 * 4 + 1, 17);
        // A small image is thumbnail-only, which the prompt assembly encodes
        // as rows = cols = 0.
        assert_eq!(tile_grid(400, 300, 512), (0, 0));
    }

    #[test]
    fn normalisation_lands_on_minus_one_to_one() {
        let v = normalize_u8(&[0, 255, 128]);
        assert!((v[0] + 1.0).abs() < 1e-6);
        assert!((v[1] - 1.0).abs() < 1e-6);
        assert!(v[2].abs() < 0.01);
    }

    #[test]
    fn the_fixed_point_kernel_preserves_a_constant_image() {
        // The integer path has two extra ways to drift that the f32 twin does
        // not: the coefficients are rounded to i32, and the accumulator is
        // shifted. A constant image catches both — the quantised weights must
        // still sum to 1<<22 closely enough that the shift lands on the same
        // level.
        for (sw, sh, dw, dh) in [(16, 16, 64, 64), (64, 64, 16, 16), (10, 20, 33, 7)] {
            let src = vec![97u8; sw * sh * 3];
            let out = resize_lanczos_u8(&src, sw, sh, dw, dh, 3);
            assert_eq!(out.len(), dw * dh * 3);
            let worst = out.iter().map(|&v| i32::from(v) - 97).map(i32::abs).max();
            assert_eq!(worst, Some(0), "{sw}x{sh}->{dw}x{dh} drifted off 97");
        }
    }

    /// The oracle of [`build_fixed_taps`]: PIL's `precompute_coeffs`, one full
    /// row at a time. `(first source sample, weights)` per output position.
    fn plain_taps(src: usize, dst: usize) -> Vec<(usize, Vec<i32>)> {
        let scale = src as f64 / dst as f64;
        let filter_scale = scale.max(1.0);
        let support = 3.0 * filter_scale;
        (0..dst)
            .map(|xx| {
                let center = (xx as f64 + 0.5) * scale;
                let xmin = ((center - support + 0.5) as isize).max(0) as usize;
                let xmax = (((center + support + 0.5) as isize).max(0) as usize).min(src);
                let w: Vec<f64> = (0..xmax.saturating_sub(xmin))
                    .map(|x| lanczos3_f64(((x + xmin) as f64 - center + 0.5) * (1.0 / filter_scale)))
                    .collect();
                let ww: f64 = w.iter().sum();
                (xmin, w.iter().map(|v| quantise(if ww == 0.0 { *v } else { v / ww })).collect())
            })
            .collect()
    }

    /// The oracle of [`resize_lanczos_u8`]: one sample at a time, one weight at
    /// a time, both passes through a `u8` image.
    fn plain_resize(src: &[u8], sw: usize, sh: usize, dw: usize, dh: usize, ch: usize) -> Vec<u8> {
        let seed = 1i32 << (PRECISION_BITS - 1);
        let mut mid = src.to_vec();
        if sw != dw {
            let taps = plain_taps(sw, dw);
            mid = (0..sh * dw * ch)
                .map(|i| {
                    let (y, x, c) = (i / (dw * ch), i / ch % dw, i % ch);
                    let (start, w) = &taps[x];
                    let at = |k: usize| i32::from(src[(y * sw + start + k) * ch + c]);
                    clip8(w.iter().enumerate().fold(seed, |a, (k, w)| a + at(k) * w))
                })
                .collect();
        }
        if sh == dh {
            return mid;
        }
        let taps = plain_taps(sh, dh);
        (0..dh * dw * ch)
            .map(|i| {
                let (y, x) = (i / (dw * ch), i % (dw * ch));
                let (start, w) = &taps[y];
                let at = |k: usize| i32::from(mid[(start + k) * dw * ch + x]);
                clip8(w.iter().enumerate().fold(seed, |a, (k, w)| a + at(k) * w))
            })
            .collect()
    }

    /// Noise with whole rows of black and white, so that the weights overshoot
    /// both ends of a byte.
    fn noise(n: usize) -> Vec<u8> {
        let mut s = 0x2545_f491_u32;
        (0..n)
            .map(|i| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                match (i / 97) % 4 {
                    0 => 255 * (s >> 31) as u8,
                    1 => if s >> 24 < 200 { 255 } else { 0 },
                    _ => (s >> 24) as u8,
                }
            })
            .collect()
    }

    /// Scales of every kind: powers of two, repeating patterns of weights and
    /// ones that never repeat, windows wider than the source.
    const SCALES: [(usize, usize); 17] = [
        (512, 2048),
        (640, 2048),
        (1920, 2048),
        (2048, 512),
        (1536, 512),
        (1152, 1536),
        (1080, 1152),
        (300, 512),
        (512, 300),
        (513, 511),
        (3, 2048),
        (1, 7),
        (7, 1),
        (100, 512),
        (2731, 2048),
        (5000, 2048),
        (24, 32),
    ];

    #[test]
    fn the_weight_tables_match_the_plain_ones() {
        for (src, dst) in SCALES {
            let (t, plain) = (build_fixed_taps(src, dst), plain_taps(src, dst));
            assert_eq!(t.wins.len(), dst);
            for (x, (win, (start, w))) in t.wins.iter().zip(&plain).enumerate() {
                let got = (win.start, t.weights(win));
                assert_eq!(got, (*start, &w[..]), "{src}->{dst} position {x}");
            }
        }
    }

    #[test]
    fn repeated_weights_are_kept_once() {
        let rows = |src, dst| {
            let t = build_fixed_taps(src, dst);
            let mut at: Vec<usize> = t.wins.iter().map(|w| w.at).collect();
            at.sort_unstable();
            at.dedup();
            at.len()
        };
        // 512 -> 2048 repeats every 4 positions, and a window is cut off at
        // the first and last 10 of them.
        assert_eq!(rows(512, 2048), 4 + 10 + 10);
        assert_eq!(rows(1152, 1536), 4 + 3 + 3);
        // A period of 3 is not a power of two, and 512 -> 300 does not repeat
        // before its end: every row is its own.
        assert_eq!(rows(1536, 1152), 1152);
        assert_eq!(rows(512, 300), 300);
    }

    #[test]
    fn a_scale_of_three_has_taps_that_weigh_nothing() {
        let t = build_fixed_taps(1536, 512);
        let w = t.weights(&t.wins[256]);
        assert_eq!((w.len(), w.iter().filter(|&&w| w == 0).count()), (18, 5));
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn the_avx2_rgb_row_matches_scalar() {
        if !have_avx2() {
            return;
        }
        // Every scale, plus sources around the width of one and two loads.
        let small = (1..=20).flat_map(|src| [(src, 9), (src, 1), (src, 64)]);
        for (src, dst) in SCALES.into_iter().chain(small) {
            let t = build_fixed_taps(src, dst);
            let row = noise(src * 3);
            let mut want = vec![0; dst * 3];
            horizontal_row(&mut want, &row, &t, 3);
            // Three bytes behind the row must be left alone.
            let mut got = vec![0xA5; dst * 3 + 3];
            // SAFETY: AVX2 was probed above.
            #[allow(unsafe_code)]
            unsafe {
                let (packed, out) = (PackedTaps::new(&t), &mut got[..dst * 3]);
                horizontal_rgb_avx2(&mut Vec::new(), out, &row, &packed);
            }
            want.extend([0xA5; 3]);
            assert_eq!(got, want, "{src} -> {dst}");
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn the_avx2_vertical_row_matches_scalar() {
        if !have_avx2() {
            return;
        }
        let (mut rows, taps) = (Vec::new(), [90_000, -400_000, 0, 5_000_000, 0, -495_696]);
        for wide in [1, 7, 8, 9, 63, 64, 65, 72, 127, 128, 191, 200] {
            let mid = noise(wide * 9);
            for n in 0..=taps.len() {
                for start in 0..=9 - n {
                    let (mut acc, mut want, mut got) =
                        (vec![7; wide], vec![0; wide], vec![0; wide]);
                    vertical_row(&mut acc, &mut want, &mid, start, &taps[..n], wide);
                    // The zeros among the taps make no difference, found or not.
                    for zeros in [true, false] {
                        got.fill(0);
                        // SAFETY: AVX2 was probed above.
                        #[allow(unsafe_code)]
                        unsafe {
                            vertical_row_avx2(&mut rows, &mut got, &mid, start, &taps[..n], zeros, wide);
                        }
                        assert_eq!(got, want, "{wide} samples, {n} taps from row {start}, zeros {zeros}");
                    }
                }
            }
        }
    }

    #[test]
    fn the_fixed_point_resize_matches_the_plain_one() {
        // Widths around the vector steps, heights that upscale, downscale and
        // stay, and channel counts other than three.
        for (sw, sh, dw, dh) in [
            (16, 16, 64, 64),
            (64, 64, 16, 16),
            (48, 36, 64, 48),
            (30, 40, 40, 30),
            (10, 20, 33, 7),
            (7, 9, 128, 9),
            (31, 50, 31, 12),
            (3, 3, 85, 5),
            (1, 1, 5, 9),
            (90, 45, 1, 1),
            (129, 7, 22, 21),
            (96, 96, 32, 32),
        ] {
            for ch in [1, 3, 4] {
                let src = noise(sw * sh * ch);
                assert_eq!(
                    resize_lanczos_u8(&src, sw, sh, dw, dh, ch),
                    plain_resize(&src, sw, sh, dw, dh, ch),
                    "{sw}x{sh}->{dw}x{dh}, {ch} channels"
                );
            }
        }
    }

    #[test]
    fn quantisation_rounds_away_from_zero_in_both_directions() {
        // Lanczos weights go negative — that is what makes it sharpen — so the
        // negative branch is load-bearing, not a formality. `as i32` alone
        // truncates toward zero and would bias every negative lobe upward.
        let unit = f64::from(1 << PRECISION_BITS);
        assert_eq!(quantise(1.0), 1 << PRECISION_BITS);
        assert_eq!(quantise(-1.0), -(1 << PRECISION_BITS));
        assert_eq!(quantise(0.5 / unit), 1);
        assert_eq!(quantise(-0.5 / unit), -1);
    }

    #[test]
    fn clip8_clamps_rather_than_wrapping() {
        // A sharpening kernel overshoots at edges: the accumulator genuinely
        // goes below 0 and above 255. Wrapping there turns a bright edge into
        // a black one, which is very visible and very hard to attribute.
        assert_eq!(clip8(-5 << PRECISION_BITS), 0);
        assert_eq!(clip8(300 << PRECISION_BITS), 255);
        assert_eq!(clip8(128 << PRECISION_BITS), 128);
        // The `1 << (PRECISION_BITS - 1)` seed makes the shift ROUND.
        assert_eq!(clip8((1 << PRECISION_BITS) - 1 + (1 << (PRECISION_BITS - 1))), 1);
    }

    #[test]
    fn an_identity_resize_is_a_copy_in_the_fixed_point_path_too() {
        let src: Vec<u8> = (0..48).map(|i| i as u8).collect();
        assert_eq!(resize_lanczos_u8(&src, 4, 4, 4, 4, 3), src);
    }

    #[test]
    fn the_vision_encoder_size_rounds_the_long_edge_first() {
        // Both edges land on a multiple of the tile, and the LONG edge is the
        // one rounded first — rounding them independently distorts a
        // non-square image differently at each size.
        assert_eq!(vision_encoder_size(2048, 2048, 512), (2048, 2048));
        assert_eq!(vision_encoder_size(2048, 1536, 512), (2048, 1536));
        for (w, h) in [(2048, 1153), (1000, 700), (513, 511), (100, 3000)] {
            let (a, b) = vision_encoder_size(w, h, 512);
            assert_eq!(a % 512, 0, "{w}x{h} -> {a}x{b}: width not a tile multiple");
            assert_eq!(b % 512, 0, "{w}x{h} -> {a}x{b}: height not a tile multiple");
            assert!(a >= 512 && b >= 512, "{w}x{h} -> {a}x{b}: degenerate");
        }
    }

    #[test]
    fn dropping_alpha_matches_scalar() {
        for n in (0..70).chain([255, 256, 1001]) {
            let rgba = noise(4 * n);
            let mut want = Vec::new();
            drop_alpha_from(&rgba, &mut want);
            assert_eq!(want.len(), 3 * n);
            assert!(want.chunks(3).zip(rgba.chunks(4)).all(|(w, p)| w == &p[..3]));
            assert_eq!(drop_alpha(&rgba), want, "{n} pixels");
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn the_avx2_planes_row_matches_scalar() {
        if !have_avx2() {
            return;
        }
        // Every byte value in every channel, rows that end with the image, and
        // rows with 1 to 9 bytes of the next one behind them.
        let bytes: Vec<u8> = (0..3 * 520).map(|i| (i * 89 % 256) as u8).collect();
        for n in (0..40).chain([255, 256, 511, 512]) {
            for behind in 0..10 {
                let row = &bytes[..n * 3 + behind];
                let mut want = vec![[9f32; 520]; 3];
                let mut got = want.clone();
                let [r, g, b] = &mut want[..] else { unreachable!() };
                planes_row(row, &mut r[..n], &mut g[..n], &mut b[..n]);
                let [r, g, b] = &mut got[..] else { unreachable!() };
                // SAFETY: AVX2 was probed above.
                #[allow(unsafe_code)]
                unsafe {
                    planes_row_avx2(row, &mut r[..n], &mut g[..n], &mut b[..n]);
                }
                let bits = |p: &[[f32; 520]]| p.iter().flatten().map(|v| v.to_bits()).collect::<Vec<_>>();
                assert_eq!(bits(&got), bits(&want), "{n} pixels, {behind} bytes behind");
            }
        }
        let norm = normalize_u8(&bytes[..1536]);
        let mut p = vec![[0f32; 512]; 3];
        let [r, g, b] = &mut p[..] else { unreachable!() };
        planes_row(&bytes, r, g, b);
        assert!(norm.iter().enumerate().all(|(i, v)| v.to_bits() == p[i % 3][i / 3].to_bits()));
    }

    #[test]
    fn preprocessing_fills_every_tile_it_promises() {
        // The tile count, the buffer length and the grid must agree. A tile
        // left at its zeroed initial value is mid-gray after normalisation —
        // a plausible-looking image the tower would happily caption.
        let (w, h) = (300usize, 700usize);
        let px: Vec<u8> = (0..w * h * 3).map(|i| (i % 251) as u8).collect();
        let out = preprocess_rgb8(&px, w, h);
        assert_eq!(out.pixel_values.len(), out.tiles * 3 * out.tile * out.tile);
        assert_eq!(out.tiles, out.rows * out.cols + 1);
        let per = 3 * out.tile * out.tile;
        for t in 0..out.tiles {
            let tile = &out.pixel_values[t * per..(t + 1) * per];
            assert!(
                tile.iter().any(|&v| v.abs() > 1e-6),
                "tile {t} is entirely zero — an unfilled buffer, not an image"
            );
        }
    }
}
