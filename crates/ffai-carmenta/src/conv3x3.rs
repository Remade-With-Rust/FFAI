//! A non-materialising 3x3 convolution for the CRNN backbone (§8.101).
//!
//! §8.100 measured the backbone at **84 % of the whole document pipeline** and
//! 29.7 GFLOP/s against ~112 GFLOP/s of single-core AVX2 peak. The mechanism is
//! candle's tiled im2col: per tile it allocates and zeroes a `k_size x 512`
//! buffer — 4.7 MB for the 256->256 layer — fills it with a scalar strided
//! gather, gemms, and scatters back. im2col expands the input **9x** for a 3x3
//! kernel, so the layer writes 28.5 MB per line against 2.28 GFLOP of
//! arithmetic, and these shapes yield only 2-3 tiles of internal parallelism.
//!
//! This kernel never builds that buffer. It reads each input element from its
//! natural position and accumulates into an output tile held in **registers**
//! across the entire `c_in * 9` contraction.
//!
//! ## What the shape of the loop had to become (four measured attempts)
//!
//! | form | vs candle |
//! |---|---:|
//! | direct, `Vec` allocated per output tile | 0.41x |
//! | no allocation, CO-blocked, per-row AXPY | 0.57x |
//! | register tile indexed by a runtime channel counter | **0.21x** |
//! | padded common stride, one long AXPY per tap | 0.67x |
//! | **AVX2, 4 channels x 24 columns held in ymm** | **1.65x** |
//!
//! Three lessons are baked into the code below. The per-tile `Vec` cost more
//! than the arithmetic. `dp[i].add(x)` with a runtime `i` is a POINTER GATHER,
//! which vetoes vectorization outright — it was the slowest form of all. And an
//! accumulator that lives in memory pays a load AND a store per FMA, capping the
//! loop at L1 port throughput (~28 GFLOP/s) rather than the two FMA units; only
//! moving the tile into registers passed candle.
//!
//! The 24-column tile is deliberate: twelve accumulators + three input vectors +
//! one broadcast is sixteen ymm registers exactly, lifting the ratio from 8 FMAs
//! per 6 memory ops (16-column tile, 1.20x) to 12 per 7 (**1.65x**).
//!
//! ## Correctness
//!
//! Judged against an **f64 reference**, not against candle — both are f32
//! reassociations of the same 2304-term contraction, so "differs from candle"
//! says nothing about which is right. Normalised by the tensor's own scale:
//! ours 9.2e-7..2.2e-6, candle 6.8e-7..1.5e-6. Both at f32 epsilon, three orders
//! inside the 1e-5 gate.
//!
//! The scalar path is the oracle and the fallback on any non-AVX2 CPU.

use std::mem::MaybeUninit;

use candle_core::{CpuStorage, CustomOp2, Layout, Result, Shape, Tensor};
use candle_nn::Conv2d;

/// Zero-pad `inp` (NCHW, batch 1) to `c_in x (h+3) x (w+2)`.
///
/// The padding is what lets every `(ky, kx)` tap be a fixed offset into one
/// contiguous run: output element `(oy, ox)` reads
/// `in_p[(oy+ky)*sw + (ox+kx)] = in_p[oy*sw + ox + (ky*sw + kx)]`. The extra
/// third row is slack so the last tile's `+2*sw+2` lookahead stays in bounds.
///
/// A REUSED thread-local buffer was tried here and is **slower** (§8.103):
/// 0.969x, 5/20 paired rounds, z = -2.24. A large `vec![0f32; n]` is served by
/// zero-filled OS pages, so the zeroing this was meant to save is already free,
/// while re-zeroing the borders by hand costs real work on every call. The
/// oracle also caught the subtler trap: zeroing a reused buffer only when it
/// GROWS is wrong, because a later narrower call has a smaller stride and its
/// padding positions still hold the previous call's interior.
///
/// So the buffer is a fresh one, and what is written into it here is each
/// position ONCE: the image row, and zeros in the border only. The free zero
/// pages above are what the first call of a process gets; the later ones get a
/// block that was just freed, which `vec![0f32; n]` clears by hand.
fn pad(inp: &[f32], c_in: usize, h: usize, w: usize) -> Vec<f32> {
    let sw = w + 2;
    let zero = MaybeUninit::new(0f32);
    let inp = &inp[..c_in * h * w];
    // SAFETY: a plane is `sw + 1` zeros, `h` rows of `w` samples and two zeros,
    // and zeros to its end; the loop writes the three parts one after another,
    // for each of the `c_in` planes that make up the buffer.
    #[allow(unsafe_code)]
    unsafe {
        crate::uninit::vec_filled_by(c_in * (h + 3) * sw, |out| {
            for (c, plane) in out.chunks_exact_mut((h + 3) * sw).enumerate() {
                let (above, rest) = plane.split_at_mut(sw + 1);
                above.fill(zero);
                let (rows, below) = rest.split_at_mut(h * sw);
                for (y, row) in rows.chunks_exact_mut(sw).enumerate() {
                    row[..w].write_copy_of_slice(&inp[(c * h + y) * w..][..w]);
                    row[w] = zero;
                    row[w + 1] = zero;
                }
                below.fill(zero);
            }
        })
    }
}

/// Scalar oracle. Correct on every CPU; the AVX2 twin is checked against it.
/// A wasm32 build always has its own twin, so only its tests would use this.
#[cfg(any(test, not(target_arch = "wasm32")))]
pub(crate) fn conv3x3_scalar(
    in_p: &[f32],
    w: &[f32],
    c_in: usize,
    c_out: usize,
    h: usize,
    wd: usize,
    out: &mut [MaybeUninit<f32>],
) {
    let sw = wd + 2;
    let plane_p = (h + 3) * sw;
    for co in 0..c_out {
        for y in 0..h {
            for x in 0..wd {
                let mut acc = 0f32;
                for ci in 0..c_in {
                    for tap in 0..9usize {
                        let off = ci * plane_p + (y + tap / 3) * sw + x + tap % 3;
                        acc += w[(co * c_in + ci) * 9 + tap] * in_p[off];
                    }
                }
                out[co * h * wd + y * wd + x] = MaybeUninit::new(acc);
            }
        }
    }
}

/// AVX2 twin: 4 output channels x 24 columns held in ymm across the whole
/// contraction.
///
/// # Safety
/// `in_p` must be the `c_in x (h+3) x (wd+2)` padded input from [`pad`], `w`
/// must hold `c_out * c_in * 9`, and `out` `c_out * h * wd`, all of which is
/// written. Every vector load
/// reads at most `tile + 24 + 2*sw + 2 <= plane_p`, which [`pad`]'s extra row
/// guarantees; the `< 24` remainder of the flattened plane takes the scalar
/// tail. Requires AVX2 + FMA, checked by the caller.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(unsafe_code)]
pub(crate) unsafe fn conv3x3_avx2(
    in_p: &[f32],
    w: &[f32],
    c_in: usize,
    c_out: usize,
    h: usize,
    wd: usize,
    out: &mut [MaybeUninit<f32>],
) { unsafe {
    const CO: usize = 4;
    // One look at the input serves every block of output channels, so it is
    // taken only where there are enough of them to pay for it.
    let live = if c_out >= 64 { live_windows(in_p, c_in, h, wd) } else { None };
    let none = Live::default();
    for co0 in (0..c_out).step_by(CO) {
        // The block's width is a compile-time constant: with a runtime count
        // every tap asks, channel by channel, whether there is another one.
        match (c_out - co0, &live) {
            (1, _) => block_avx2::<1, false>(in_p, w, c_in, co0, h, wd, &none, out),
            (2, _) => block_avx2::<2, false>(in_p, w, c_in, co0, h, wd, &none, out),
            (3, _) => block_avx2::<3, false>(in_p, w, c_in, co0, h, wd, &none, out),
            (_, None) => block_avx2::<CO, false>(in_p, w, c_in, co0, h, wd, &none, out),
            (_, Some(live)) => block_avx2::<CO, true>(in_p, w, c_in, co0, h, wd, live, out),
        }
    }
}}

/// The parts of a padded input that are not all zero, as the tiles read it.
///
/// A tile reads three rows of 26 samples from each input channel, one row for
/// three taps. Behind a `ReLU` many of those rows are zero from end to end
/// (about one in five over the CRNN's layers, on its fixture line), and for a
/// finite weight `acc + w * 0` is `acc`, up to the sign of a zero: their nine
/// fused steps per output channel have nothing to add. An infinite or NaN
/// weight would turn the sum into a NaN in the plain walk and does not here.
#[cfg(target_arch = "x86_64")]
#[derive(Default)]
struct Live {
    /// Tile by tile, each in the order of the taps.
    windows: Vec<Window>,
    /// Where each tile's share of `windows` ends.
    ends: Vec<usize>,
}

/// One row of a tile's input that has something in it.
#[cfg(target_arch = "x86_64")]
struct Window {
    /// Its first sample in the padded input.
    at: u32,
    /// Its first tap in one filter, `ci * 9 + ky * 3`.
    tap: u32,
}

/// Finds them, or `None` when so few rows are empty that skipping them would
/// not pay for walking a list.
///
/// # Safety
/// `in_p` as for [`conv3x3_avx2`]; the CPU must support AVX2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(unsafe_code)]
unsafe fn live_windows(in_p: &[f32], c_in: usize, h: usize, wd: usize) -> Option<Live> {
    use std::arch::x86_64::*;
    let sw = wd + 2;
    let plane_p = (h + 3) * sw;
    let tiles = h * sw / 24;
    let all = tiles * c_in * 3;
    if u32::try_from(in_p.len().max(c_in * 9)).is_err() {
        return None;
    }
    let mut live = Live { windows: Vec::with_capacity(all), ends: Vec::with_capacity(tiles) };
    for tile in 0..tiles {
        for ci in 0..c_in {
            for ky in 0..3 {
                let at = ci * plane_p + tile * 24 + ky * sw;
                // SAFETY: a tile ends at or before `h * sw`, so 26 samples from
                // `at` end at or before `(h + 2) * sw + 2` of channel `ci`,
                // inside its `(h + 3) * sw`.
                let any = unsafe {
                    let p = in_p.as_ptr().add(at).cast::<__m256i>();
                    let (a, b) = (_mm256_loadu_si256(p), _mm256_loadu_si256(p.add(1)));
                    let (c, d) = (_mm256_loadu_si256(p.add(2)), _mm256_loadu_si256(p.byte_add(18 * 4)));
                    _mm256_or_si256(_mm256_or_si256(a, b), _mm256_or_si256(c, d))
                };
                // By their bits: a -0.0 counts as something, which is safe.
                if _mm256_testz_si256(any, any) == 0 {
                    live.windows.push(Window { at: at as u32, tap: (ci * 9 + ky * 3) as u32 });
                }
            }
        }
        live.ends.push(live.windows.len());
    }
    (live.windows.len() * 10 < all * 9).then_some(live)
}

/// `CO` output channels, from `co0` on, over the whole plane. With `LIVE` the
/// tiles read the rows listed in `live` and no others.
///
/// # Safety
/// [`conv3x3_avx2`]'s contract, `co0 + CO <= c_out`, and with `LIVE`, `live` is
/// what [`live_windows`] found in this very input.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(unsafe_code)]
#[allow(clippy::too_many_arguments)]
unsafe fn block_avx2<const CO: usize, const LIVE: bool>(
    in_p: &[f32],
    w: &[f32],
    c_in: usize,
    co0: usize,
    h: usize,
    wd: usize,
    live: &Live,
    out: &mut [MaybeUninit<f32>],
) { unsafe {
    use std::arch::x86_64::*;
    let sw = wd + 2;
    let n = h * sw;
    let plane_p = (h + 3) * sw;
    let n_vec = n / 24 * 24;

    // TILE BLOCKING WAS TRIED HERE AND IS NOT KEPT (§8.102). With `co0`
    // outermost each of the `c_out/CO` channel blocks re-reads the whole input
    // — 153 MB for the 256->256 layer — so hoisting a block of tiles above the
    // channel loop to make each region resident looked like the obvious next
    // win. Measured: neutral single-threaded (1.44x vs 1.43x) because the input
    // fits L2 on one core anyway, and neutral on all cores too — 12/24 paired
    // rounds, z = 0.00. The bandwidth story that motivated it was wrong.

    for tile in (0..n_vec).step_by(24) {
        let mut a: [[__m256; 3]; CO] = [[_mm256_setzero_ps(); 3]; CO];
        // One tap: 24 samples from `at` on, times weight `tap` of each filter.
        macro_rules! step {
            ($at:expr, $tap:expr) => {
                let ptr = in_p.as_ptr().add($at);
                let v0 = _mm256_loadu_ps(ptr);
                let v1 = _mm256_loadu_ps(ptr.add(8));
                let v2 = _mm256_loadu_ps(ptr.add(16));
                for (i, ai) in a.iter_mut().enumerate() {
                    let wb = _mm256_set1_ps(*w.get_unchecked((co0 + i) * c_in * 9 + $tap));
                    ai[0] = _mm256_fmadd_ps(wb, v0, ai[0]);
                    ai[1] = _mm256_fmadd_ps(wb, v1, ai[1]);
                    ai[2] = _mm256_fmadd_ps(wb, v2, ai[2]);
                }
            };
        }
        if LIVE {
            let t = tile / 24;
            let start = if t == 0 { 0 } else { live.ends[t - 1] };
            for window in &live.windows[start..live.ends[t]] {
                let (at, tap) = (window.at as usize, window.tap as usize);
                for kx in 0..3usize {
                    step!(at + kx, tap + kx);
                }
            }
        } else {
            for ci in 0..c_in {
                let base = ci * plane_p + tile;
                for tap in 0..9usize {
                    step!(base + (tap / 3) * sw + tap % 3, ci * 9 + tap);
                }
            }
        }
        // Where the tile starts, once for all its channels. `y < h` holds for
        // every position below `n`.
        let (y0, x0) = (tile / sw, tile % sw);
        for (i, ai) in a.iter().enumerate() {
            let plane = out.as_mut_ptr().cast::<f32>().add((co0 + i) * h * wd);
            if x0 + 24 <= wd {
                // The tile lies inside one image row: three stores.
                let row = plane.add(y0 * wd + x0);
                _mm256_storeu_ps(row, ai[0]);
                _mm256_storeu_ps(row.add(8), ai[1]);
                _mm256_storeu_ps(row.add(16), ai[2]);
                continue;
            }
            // It runs over the end of one or more rows. The two padded columns
            // accumulate garbage by design; they are simply not written back.
            let mut tmp = [0f32; 24];
            _mm256_storeu_ps(tmp.as_mut_ptr(), ai[0]);
            _mm256_storeu_ps(tmp.as_mut_ptr().add(8), ai[1]);
            _mm256_storeu_ps(tmp.as_mut_ptr().add(16), ai[2]);
            let (mut row, mut x) = (y0 * wd, x0);
            for t in tmp {
                if x < wd {
                    *plane.add(row + x) = t;
                }
                x += 1;
                if x == sw {
                    x = 0;
                    row += wd;
                }
            }
        }
    }
    for pos in n_vec..n {
        let (y, x) = (pos / sw, pos % sw);
        if x >= wd || y >= h {
            continue;
        }
        for i in 0..CO {
            let mut acc = 0f32;
            for ci in 0..c_in {
                for tap in 0..9usize {
                    let off = ci * plane_p + pos + (tap / 3) * sw + tap % 3;
                    acc += w[((co0 + i) * c_in + ci) * 9 + tap] * in_p[off];
                }
            }
            out[(co0 + i) * h * wd + y * wd + x] = MaybeUninit::new(acc);
        }
    }
}}

/// Which arm of this kernel to run.
///
/// `FFAI_CONV3X3=0` is handled in [`apply`] and takes candle's path instead;
/// this picks between OUR two arms once that decision is made.
///
/// `scalar` exists for one reason: **wasm32 has no AVX2**, so the browser build
/// runs `conv3x3_scalar`, and every scalar form of this kernel measured BELOW
/// candle during bring-up (0.21x-0.67x, §8.101) while only the vectorised one
/// passed it at 1.65x. Whether the shipped scalar arm is above or below candle
/// is the single number that decides what a wasm build should default to, and
/// without a switch it cannot be measured on hardware that has AVX2. Diana
/// carries the same instrument as `FFAI_DIANA_NO_AVX2`.
#[cfg(target_arch = "x86_64")]
fn force_scalar() -> bool {
    std::env::var("FFAI_CONV3X3").as_deref() == Ok("scalar")
}

/// The wasm SIMD128 twin — Step 2 of `docs/finished/carmenta-wasm-plan.md`.
///
/// **Why this exists when the AVX2 kernel could not simply be `cfg`-ed wider.**
/// A browser build has no AVX2, so it fell to [`conv3x3_scalar`], and measured
/// interleaved on a 620x200 capture that arm is 1.74x the shipped one and
/// 1.91x candle's im2col. Scalar loses; the kernel only ever won *because it
/// was vectorised*.
///
/// **Why it can be built at all.** `candle-core` 0.11 does not compile with
/// `-C target-feature=+simd128` (`CurrentCpuF16` is not defined on the wasm
/// path), so the global flag is unavailable and the Diana plan concluded
/// kernel ports must wait for the upstream fix. They do not: a function-level
/// `#[target_feature(enable = "simd128")]` emits real `f32x4` instructions with
/// the flag off — verified by disassembly — so OUR kernels vectorise while
/// candle stays scalar.
///
/// **The tile is not the AVX2 tile translated.** SIMD128 is 4 lanes, not 8, so
/// 24 columns would need 6 vectors per output channel and 24 accumulators —
/// well past the sixteen registers the underlying ISA has, and a spill per
/// FMA. What carries across is the AVX2 kernel's REGISTER BUDGET, which is
/// what its comment is really about: twelve accumulators, three input vectors,
/// one broadcast, sixteen total. At 4 lanes that is `CO = 4` channels x 12
/// columns instead of x 24.
///
/// **No FMA.** Base wasm SIMD has no fused multiply-add — that is the
/// `relaxed-simd` proposal, which is not universally shipped. `mul` then `add`
/// is two ops where AVX2 spends one, and it also means this twin reassociates
/// differently from the AVX2 one. Both are checked against the same f64
/// reference rather than against each other, for the reason the module header
/// gives: "differs from candle" says nothing about which is right.
#[cfg(target_arch = "wasm32")]
#[target_feature(enable = "simd128")]
#[allow(unsafe_code)]
pub(crate) unsafe fn conv3x3_simd128(
    in_p: &[f32],
    w: &[f32],
    c_in: usize,
    c_out: usize,
    h: usize,
    wd: usize,
    out: &mut [MaybeUninit<f32>],
) { unsafe {
    use core::arch::wasm32::*;
    const CO: usize = 4;
    /// Three `v128` of four lanes — the same twelve-accumulator budget the
    /// AVX2 twin holds in ymm, at half the width.
    const TILE: usize = 12;
    let sw = wd + 2;
    let n = h * sw;
    let plane_p = (h + 3) * sw;
    let n_vec = n / TILE * TILE;

    for co0 in (0..c_out).step_by(CO) {
        let co_n = CO.min(c_out - co0);
        for tile in (0..n_vec).step_by(TILE) {
            let mut a: [[v128; 3]; CO] = [[f32x4_splat(0.0); 3]; CO];
            for ci in 0..c_in {
                let base = ci * plane_p + tile;
                for tap in 0..9usize {
                    let ptr = in_p.as_ptr().add(base + (tap / 3) * sw + tap % 3);
                    // Unaligned by construction: the tap offset is
                    // `ky*sw + kx`, and `sw` is the padded width, so no
                    // alignment can be assumed. `v128_load` is unaligned on
                    // wasm, unlike its x86 counterpart's split.
                    let v0 = v128_load(ptr.cast());
                    let v1 = v128_load(ptr.add(4).cast());
                    let v2 = v128_load(ptr.add(8).cast());
                    for (i, ai) in a.iter_mut().enumerate().take(co_n) {
                        let wb = f32x4_splat(*w.get_unchecked(((co0 + i) * c_in + ci) * 9 + tap));
                        ai[0] = f32x4_add(ai[0], f32x4_mul(wb, v0));
                        ai[1] = f32x4_add(ai[1], f32x4_mul(wb, v1));
                        ai[2] = f32x4_add(ai[2], f32x4_mul(wb, v2));
                    }
                }
            }
            let mut tmp = [0f32; TILE];
            for (i, ai) in a.iter().enumerate().take(co_n) {
                v128_store(tmp.as_mut_ptr().cast(), ai[0]);
                v128_store(tmp.as_mut_ptr().add(4).cast(), ai[1]);
                v128_store(tmp.as_mut_ptr().add(8).cast(), ai[2]);
                for (k, t) in tmp.iter().enumerate() {
                    let pos = tile + k;
                    let (y, x) = (pos / sw, pos % sw);
                    // The two padded columns accumulate garbage by design; they
                    // are simply not written back.
                    if x < wd && y < h {
                        *out.get_unchecked_mut((co0 + i) * h * wd + y * wd + x) = MaybeUninit::new(*t);
                    }
                }
            }
        }
        for pos in n_vec..n {
            let (y, x) = (pos / sw, pos % sw);
            if x >= wd || y >= h {
                continue;
            }
            for i in 0..co_n {
                let mut acc = 0f32;
                for ci in 0..c_in {
                    for tap in 0..9usize {
                        let off = ci * plane_p + pos + (tap / 3) * sw + tap % 3;
                        acc += w[((co0 + i) * c_in + ci) * 9 + tap] * in_p[off];
                    }
                }
                out[(co0 + i) * h * wd + y * wd + x] = MaybeUninit::new(acc);
            }
        }
    }
}}

struct Conv3x3Op;

impl CustomOp2 for Conv3x3Op {
    fn name(&self) -> &'static str {
        "ffai-conv3x3"
    }

    fn cpu_fwd(
        &self,
        s1: &CpuStorage,
        l1: &Layout,
        s2: &CpuStorage,
        l2: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        let (CpuStorage::F32(inp), CpuStorage::F32(wt)) = (s1, s2) else {
            candle_core::bail!("ffai-conv3x3: f32 only")
        };
        let (_, c_in, h, w) = l1.shape().dims4()?;
        let (c_out, _, _, _) = l2.shape().dims4()?;
        let inp = match l1.contiguous_offsets() {
            Some((o, e)) => &inp[o..e],
            None => candle_core::bail!("ffai-conv3x3: non-contiguous input"),
        };
        let wt = match l2.contiguous_offsets() {
            Some((o, e)) => &wt[o..e],
            None => candle_core::bail!("ffai-conv3x3: non-contiguous weight"),
        };
        let in_p = pad(inp, c_in, h, w);
        // SAFETY: every arm walks the `h * sw` positions of each output
        // channel, in tiles and a tail, and writes the ones that are not
        // padding: all `h * w` of them.
        #[allow(unsafe_code)]
        let out = unsafe {
            crate::uninit::vec_filled_by(c_out * h * w, |out| {
                run(&in_p, wt, (c_in, c_out, h, w), out);
            })
        };
        Ok((CpuStorage::F32(out), (1, c_out, h, w).into()))
    }
}

/// The arm this machine gets. `in_p` is [`pad`]'s output for `(c_in, h, w)`,
/// `wt` the `c_out x c_in x 3 x 3` weight, and `out` holds `c_out * h * w`,
/// all of which is written.
fn run(
    in_p: &[f32],
    wt: &[f32],
    (c_in, c_out, h, w): (usize, usize, usize, usize),
    out: &mut [MaybeUninit<f32>],
) {
    // The kernels index these without checks.
    assert!(
        in_p.len() == c_in * (h + 3) * (w + 2)
            && wt.len() == c_out * c_in * 9
            && out.len() == c_out * h * w,
        "conv3x3: buffers do not fit {c_in}x{h}x{w} -> {c_out}"
    );
    #[cfg(target_arch = "x86_64")]
    if !force_scalar()
        && std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("fma")
    {
        // SAFETY: the lengths were just checked, and so was the CPU.
        #[allow(unsafe_code)]
        unsafe { conv3x3_avx2(in_p, wt, c_in, c_out, h, w, out) };
        return;
    }
    // Unconditional, unlike the x86 arm's runtime check. wasm validates a whole
    // module ahead of time, so a `v128` instruction anywhere makes the MODULE
    // require SIMD — there is no `is_wasm_feature_detected!` and no per-call
    // dispatch. SIMD128 is therefore a baseline requirement of a Carmenta wasm
    // build, which every browser has shipped since Safari 16.4 (March 2023); a
    // non-SIMD fallback would have to be a second module, not a second branch.
    //
    // SAFETY: the lengths were just checked.
    #[cfg(target_arch = "wasm32")]
    #[allow(unsafe_code)]
    unsafe { conv3x3_simd128(in_p, wt, c_in, c_out, h, w, out) };
    #[cfg(not(target_arch = "wasm32"))]
    conv3x3_scalar(in_p, wt, c_in, c_out, h, w, out);
}

/// Apply `conv`, using the register-tiled kernel when its preconditions hold and
/// falling back to candle otherwise.
///
/// Guarded on exactly what the kernel assumes: 3x3, stride 1, padding 1,
/// dilation 1, one group, batch 1, f32, CPU. Anything else — including the
/// backbone's final 2x2 valid conv — takes candle's path unchanged.
pub fn apply(x: &Tensor, conv: &Conv2d) -> Result<Tensor> {
    let cfg = conv.config();
    let wt = conv.weight();
    let dims = wt.dims4()?;
    let ok = cfg.stride == 1
        && cfg.padding == 1
        && cfg.dilation == 1
        && cfg.groups == 1
        && dims.2 == 3
        && dims.3 == 3
        && x.dims4().is_ok_and(|d| d.0 == 1)
        && x.dtype() == candle_core::DType::F32
        && x.device().is_cpu()
        && std::env::var("FFAI_CONV3X3").as_deref() != Ok("0")
        // Not on wasm32, and this is a MEASURED default rather than a
        // concession (Step 0, docs/finished/carmenta-wasm-plan.md).
        //
        // The kernel only beats candle when it is VECTORISED: §8.101 measured
        // every scalar form below candle and only the AVX2 one above it. wasm
        // has no AVX2, so `cpu_fwd` falls to `conv3x3_scalar` — and a browser
        // has no environment, so `FFAI_CONV3X3=0` cannot be used to escape it.
        //
        // Interleaved min-of-4 on a 620x200 capture, single-threaded:
        //
        //   ours-avx2 (shipped)   3040 ms   1.00x
        //   ours-scalar (wasm)    5282 ms   1.74x   <- what wasm would take
        //   candle im2col         2771 ms   0.91x
        //
        // The scalar arm is 1.91x candle's — so from Step 0 until the SIMD128
        // twin existed, wasm was sent to candle here.
        //
        // `wasm-candle-conv` restores that, and is how the A/B is re-run:
        // wasm cannot switch arms at RUN time (no environment, and a module
        // validates its SIMD ahead of time), so the two arms are two builds.
        // The default is the measured winner.
        && !cfg!(all(target_arch = "wasm32", feature = "wasm-candle-conv"));
    if !ok {
        return conv.forward_no_bias_check(x);
    }
    let out = x.apply_op2_no_bwd(wt, &Conv3x3Op)?;
    match conv.bias() {
        Some(b) => out.broadcast_add(&b.reshape((1, b.elem_count(), 1, 1))?),
        None => Ok(out),
    }
}

/// candle's `Conv2d::forward` with the bias handled the same way, so the
/// fallback path and the kernel path agree on shape handling.
trait ForwardNoBiasCheck {
    fn forward_no_bias_check(&self, x: &Tensor) -> Result<Tensor>;
}

impl ForwardNoBiasCheck for Conv2d {
    fn forward_no_bias_check(&self, x: &Tensor) -> Result<Tensor> {
        candle_nn::Module::forward(self, x)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Skipping the empty rows of the input against adding their zeros: the
    /// same bits, on inputs with empty rows, corners, channels, one lone value
    /// in a row, and a -0.0.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn live_windows_match_the_whole_input() {
        if !(std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")) {
            return;
        }
        for (ci, co, h, w) in [(8usize, 64usize, 16usize, 61usize), (5, 66, 3, 22), (6, 64, 8, 120)] {
            let mut inp = vec![0f32; ci * h * w];
            for (i, v) in inp.iter_mut().enumerate() {
                let (c, y, x) = (i / (h * w), i / w % h, i % w);
                if c % 3 == 0 && (y + x / 17) % 4 == 0 {
                    *v = ((i * 37) % 251) as f32 / 97.0;
                }
            }
            inp[h * w + w / 2] = 1.5;
            inp[2 * h * w + 3] = -0.0;
            let wt: Vec<f32> = (0..co * ci * 9).map(|i| ((i * 53) % 197) as f32 / 197.0 - 0.5).collect();
            let in_p = pad(&inp, ci, h, w);
            let mut got = vec![MaybeUninit::new(f32::NAN); co * h * w];
            let mut want = got.clone();
            // SAFETY: the CPU was checked, `pad` made the input for these
            // sizes, and both outputs are initialised.
            #[allow(unsafe_code)]
            let (got, want) = unsafe {
                let live = live_windows(&in_p, ci, h, w).expect("most of this input is empty");
                assert!(!live.windows.is_empty() && live.ends.len() == h * (w + 2) / 24);
                conv3x3_avx2(&in_p, &wt, ci, co, h, w, &mut got);
                for co0 in (0..co).step_by(4) {
                    let none = Live::default();
                    if co - co0 >= 4 {
                        block_avx2::<4, false>(&in_p, &wt, ci, co0, h, w, &none, &mut want);
                    } else {
                        block_avx2::<2, false>(&in_p, &wt, ci, co0, h, w, &none, &mut want);
                    }
                }
                (got.assume_init_ref(), want.assume_init_ref())
            };
            let bits = |v: &[f32]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(got), bits(want), "{ci}x{h}x{w} -> {co}");
            // An input with no empty row has no list.
            let full = pad(&vec![1.0; ci * h * w], ci, h, w);
            // SAFETY: as above.
            #[allow(unsafe_code)]
            let live = unsafe { live_windows(&full, ci, h, w) };
            assert!(live.is_none() || h < 8, "{ci}x{h}x{w}");
        }
    }

    /// The AVX2 twin must match the scalar oracle within f32 reassociation, on
    /// every backbone shape plus awkward widths that exercise the `< 24` tail.
    #[test]
    fn avx2_matches_scalar() {
        #[cfg(target_arch = "x86_64")]
        {
            if !(std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma"))
            {
                return;
            }
            for (ci, co, h, w) in
                // The last three end on a block of one, two and three channels.
                [
                    (32, 64, 32, 181),
                    (64, 128, 16, 90),
                    (256, 256, 8, 90),
                    (3, 8, 5, 7),
                    (1, 4, 2, 3),
                    (5, 9, 6, 31),
                    (4, 6, 9, 22),
                    (2, 3, 4, 50),
                ]
            {
                let inp: Vec<f32> =
                    (0..ci * h * w).map(|i| ((i * 37 % 251) as f32 / 251.0) - 0.5).collect();
                let wt: Vec<f32> =
                    (0..co * ci * 9).map(|i| ((i * 53 % 197) as f32 / 197.0) - 0.5).collect();
                let in_p = pad(&inp, ci, h, w);
                // The input padded the plain way: cleared, then the rows.
                let sw = w + 2;
                let mut plain = vec![0f32; ci * (h + 3) * sw];
                for c in 0..ci {
                    for y in 0..h {
                        plain[(c * (h + 3) + y + 1) * sw + 1..][..w]
                            .copy_from_slice(&inp[(c * h + y) * w..][..w]);
                    }
                }
                assert_eq!(in_p, plain, "pad {ci}x{h}x{w}");
                // NaN stands for "not written": it would fail the comparison.
                let mut a = vec![MaybeUninit::new(f32::NAN); co * h * w];
                let mut b = a.clone();
                conv3x3_scalar(&in_p, &wt, ci, co, h, w, &mut a);
                // SAFETY: shapes match `pad`'s output exactly, and both outputs
                // are initialised.
                #[allow(unsafe_code)]
                let (a, b) = unsafe {
                    conv3x3_avx2(&in_p, &wt, ci, co, h, w, &mut b);
                    (a.assume_init_ref(), b.assume_init_ref())
                };
                assert!(a.iter().chain(b).all(|v| v.is_finite()), "shape {ci}x{co}x{h}x{w}: a hole");
                let scale = a.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-9);
                let err = a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs())) / scale;
                assert!(err < 1e-5, "shape {ci}x{co}x{h}x{w}: rel err {err:e}");
            }
        }
    }
}
