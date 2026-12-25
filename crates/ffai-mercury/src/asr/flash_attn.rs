//! Fused ("flash") attention for the encoder shape, AVX2 + FMA.
//!
//! Encoder attention was ~67 % of the encoder and the single largest remaining
//! item in the speed gap. The three-op path (`q@kᵀ` → softmax → `@v`)
//! materializes a 54 MB score matrix per layer and runs at ~88 GFLOP/s; this
//! kernel never materializes it and measures **331 GFLOP/s, 3.75× faster,
//! 21/21 paired rounds (z = +4.6)**, output matching to 6.9e-7.
//!
//! Two earlier attempts are worth recording because the difference between
//! them *is* the optimization:
//!
//! | attempt | GFLOP/s |
//! |---|---:|
//! | naive dot products | 46 |
//! | contraction-outermost AXPY | 73 |
//! | **AVX2 register tiling + vectorized `exp`** | **331** |
//!
//! The first lost because a dot product ends in a horizontal reduction. The
//! second still moved the score tile through memory once per contraction step.
//! This one keeps a 6×16 output tile (4×16 where the rows do not divide by six)
//! in registers across the whole 64-step contraction, and replaces the scalar
//! `exp` — 13.5 M of them per 30 s window, enough to rival the rest of the
//! kernel — with a vectorized one.
//!
//! Applies only where all of these hold, falling back to the three-op path
//! otherwise: CPU, f32, no mask, `head_dim` 64 (every Whisper size), a query
//! sequence long enough to amortize the tiling, and AVX2+FMA present.

// `_mm_loadu_si128` is the UNALIGNED load - the `u` is the whole point - so
// casting a *const u16 to *const __m128i for it is correct, not a latent
// misalignment. clippy cannot see the consumer.
#![allow(clippy::cast_ptr_alignment)]

use crate::par::prelude::*;
use ffai_core::candle::{
    CpuStorage, CustomOp3, DType, Device, Layout, Result as CandleResult, Shape, Tensor,
};

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::{
    __m128i, __m256, _MM_FROUND_NO_EXC, _MM_FROUND_TO_NEAREST_INT, _mm_add_ps, _mm_add_ss,
    _mm_cvtss_f32, _mm_loadu_si128, _mm_max_ps, _mm_max_ss, _mm_movehl_ps, _mm_shuffle_ps,
    _mm256_add_epi32, _mm256_add_ps, _mm256_castps256_ps128, _mm256_castsi256_ps, _mm256_cvtph_ps,
    _mm256_cvtps_epi32, _mm256_extractf128_ps, _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_max_ps,
    _mm256_mul_ps, _mm256_round_ps, _mm256_set1_epi32, _mm256_set1_ps, _mm256_setzero_ps,
    _mm256_slli_epi32, _mm256_storeu_ps, _mm256_sub_ps,
};

const BQ: usize = 64;
const BK: usize = 256;
pub(crate) const HD: usize = 64;

/// Below this query length the three-op path wins — there is not enough work
/// per tile to amortize packing, and the decoder's single-row queries have no
/// reuse to exploit at all.
const MIN_SEQ: usize = 256;

/// Minimum cached keys before the decode-shape kernel takes over.
///
/// Decoder self-attention moves only ~138 KB per call but costs 274 us —
/// **2 % of memory bandwidth, so ~98 % of it is framework dispatch**. The
/// traffic argument that justifies the cross-attention threshold does not
/// apply here; the case for fusing is collapsing op count, which pays at far
/// smaller key counts. Tunable so the crossover is measured, not guessed.
#[inline]
fn min_decode_keys() -> usize {
    super::knobs::DECODE_MIN_KEYS.get_usize()
}

/// `FFAI_PAR_HEADS=on` fans the decode-shape heads across cores.
#[inline]
fn par_heads() -> bool {
    super::knobs::PAR_HEADS.get()
}

#[cfg(target_arch = "x86_64")]
fn have_f16c() -> bool {
    use std::sync::OnceLock;
    static OK: OnceLock<bool> = OnceLock::new();
    *OK.get_or_init(|| is_x86_feature_detected!("f16c"))
}

#[cfg(not(target_arch = "x86_64"))]
fn have_f16c() -> bool {
    false
}

#[cfg(target_arch = "x86_64")]
fn have_avx2() -> bool {
    use std::sync::OnceLock;
    static OK: OnceLock<bool> = OnceLock::new();
    *OK.get_or_init(|| is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma"))
}

#[cfg(not(target_arch = "x86_64"))]
fn have_avx2() -> bool {
    false
}

/// Whether the fused kernel can serve this K/V pair at the decode shape.
///
/// Callers use this to decide the cache dtype *before* building it: keeping
/// the cache f32 is only right if the kernel will actually read it.
#[must_use]
pub fn serves(kt: &Tensor, v: &Tensor) -> bool {
    if !have_avx2() || !matches!(kt.device(), Device::Cpu) {
        return false;
    }
    match (kt.dims4(), v.dims4()) {
        (Ok((1, h1, HD, keys)), Ok((1, h2, k2, HD))) => {
            // The floor must be the one the CONSUMER will apply, or this
            // predicate promises a kernel that then declines.
            //
            // It used to be `keys >= MIN_SEQ` alone while `attend_prepared`
            // gates the decode shape on `min_decode_keys()`. Two predicates
            // for one decision: callers use `serves` to choose the cache dtype
            // (f16) AND to leave q in f32, so raising `FFAI_DECODE_MIN_KEYS`
            // above the key count left an f16 cache being read by the f32
            // three-op fallback — `dtype mismatch in matmul, lhs: F32,
            // rhs: F16`. At the shipped default (8) both floors pass at 1500
            // keys, so this was invisible in production and fatal to the
            // escape hatch: the A/B that produced the fused self-attention
            // kernel's 24/25, z = +4.6 could no longer be re-run.
            //
            // A toggle that looks available but panics is worse than none.
            h1 == h2 && keys == k2 && keys >= MIN_SEQ.max(min_decode_keys())
        }
        _ => false,
    }
}

/// Whether the decode-shape kernel exists on this machine at all.
#[inline]
pub(crate) fn decode_kernel_available() -> bool {
    have_avx2()
}

/// The key count below which the decode shape takes the three-op path — the
/// same floor `attend` applies, exposed so a caller holding its own K/V
/// layout routes identically.
#[inline]
pub(crate) fn decode_floor() -> usize {
    min_decode_keys()
}

/// One decode-shape head straight out of a flat, kernel-layout K/V cache.
///
/// `kt` is a `[HD][kstride]` block whose first `keys` columns are live, `v`
/// is `[keys][HD]` contiguous, `q` and `out` are one head (HD floats), and
/// `scratch` holds at least `keys` floats. This is the body `attend` runs
/// through `CustomOp3` at `qlen == 1`, minus the dispatch: the self-attention
/// decoder keeps its cache in exactly this layout (`text_decoder::FlatKv`) so
/// nothing has to be concatenated, split, transposed or made contiguous
/// before the kernel can read it. Arithmetic is identical to the op path —
/// the stride only changes addresses.
///
/// Returns `false` (and writes nothing) when the kernel is unavailable here.
pub(crate) fn decode_head(
    q: &[f32],
    kt: &[f32],
    kstride: usize,
    v: &[f32],
    out: &mut [f32],
    keys: usize,
    scratch: &mut [f32],
) -> bool {
    if !have_avx2() || keys == 0 {
        return false;
    }
    // The kernel's length contract, checked once per head rather than trusted.
    assert!(
        keys <= kstride,
        "flat K/V: {keys} live keys exceed the row stride {kstride}"
    );
    assert!(q.len() >= HD && out.len() >= HD && scratch.len() >= keys);
    assert!(kt.len() >= (HD - 1) * kstride + keys && v.len() >= keys * HD);
    #[cfg(target_arch = "x86_64")]
    // SAFETY: avx2+fma checked by `have_avx2()` above; every slice extent the
    // kernel dereferences was asserted just above.
    unsafe {
        xattn_head(q, kt, v, out, keys, scratch, kstride);
    }
    true
}

/// Encoder attention returning (1, seq, heads*HD) — already merged.
///
/// Saves the caller a `transpose(1,2) + flatten_from(2)`, which is a strided
/// copy of 2.3 MB per layer measured at 13 ms in context across the encoder.
pub fn attend_merged(q: &Tensor, kt: &Tensor, v: &Tensor) -> CandleResult<Option<Tensor>> {
    let (b, heads, qlen, hd) = match q.dims4() {
        Ok(d) => d,
        Err(_) => return Ok(None),
    };
    if b != 1 || hd != HD || !have_avx2() || !matches!(q.device(), Device::Cpu) {
        return Ok(None);
    }
    if q.dtype() != DType::F32 || kt.dtype() != DType::F32 || v.dtype() != DType::F32 {
        return Ok(None);
    }
    let keys = match kt.dims4() {
        Ok((1, h, d, k)) if h == heads && d == HD => k,
        _ => return Ok(None),
    };
    if v.dims4()? != (1, heads, keys, HD) || qlen != keys || keys < MIN_SEQ {
        return Ok(None);
    }
    Ok(Some(q.apply_op3(
        kt,
        v,
        MergedAttnOp {
            heads,
            seq: keys,
            unsplit: false,
        },
    )?))
}

/// [`attend_merged`] for q and v that were never split into heads: `q` and
/// `v` are `(1, seq, heads*HD)` — the projection outputs as they come — and
/// `kt` is `(1, heads, HD, seq)` as before. Head `h` of q is the column band
/// `[h*HD, (h+1)*HD)` of every row, read with a row stride of `heads*HD`; v
/// likewise. Same kernel, same arithmetic, two fewer 2.3 MB copies per layer.
pub fn attend_merged_unsplit(q: &Tensor, kt: &Tensor, v: &Tensor) -> CandleResult<Option<Tensor>> {
    let (b, seq, width) = match q.dims3() {
        Ok(d) => d,
        Err(_) => return Ok(None),
    };
    if b != 1 || !have_avx2() || !matches!(q.device(), Device::Cpu) {
        return Ok(None);
    }
    if q.dtype() != DType::F32 || kt.dtype() != DType::F32 || v.dtype() != DType::F32 {
        return Ok(None);
    }
    let heads = match kt.dims4() {
        Ok((1, h, d, k)) if d == HD && k == seq && h * HD == width => h,
        _ => return Ok(None),
    };
    if v.dims3()? != (1, seq, width) || seq < MIN_SEQ {
        return Ok(None);
    }
    if !q.is_contiguous() || !v.is_contiguous() {
        return Ok(None);
    }
    Ok(Some(q.apply_op3(
        kt,
        v,
        MergedAttnOp {
            heads,
            seq,
            unsplit: true,
        },
    )?))
}

struct MergedAttnOp {
    heads: usize,
    seq: usize,
    /// q and v arrive as `(1, seq, heads*HD)` rather than head-split.
    unsplit: bool,
}

impl CustomOp3 for MergedAttnOp {
    fn name(&self) -> &'static str {
        "flash-attn-merged"
    }

    fn cpu_fwd(
        &self,
        s1: &CpuStorage,
        l1: &Layout,
        s2: &CpuStorage,
        l2: &Layout,
        s3: &CpuStorage,
        l3: &Layout,
    ) -> CandleResult<(CpuStorage, Shape)> {
        let (q, kt, v) = match (s1, s2, s3) {
            (CpuStorage::F32(a), CpuStorage::F32(b), CpuStorage::F32(c)) => (a, b, c),
            _ => ffai_core::candle::bail!("flash-attn-merged: f32 only"),
        };
        if !l1.is_contiguous() || !l2.is_contiguous() || !l3.is_contiguous() {
            ffai_core::candle::bail!("flash-attn-merged: contiguous only")
        }
        let (heads, seq) = (self.heads, self.seq);
        let n = heads * seq * HD;
        let q = &q[l1.start_offset()..l1.start_offset() + n];
        let kt = &kt[l2.start_offset()..l2.start_offset() + n];
        let v = &v[l3.start_offset()..l3.start_offset() + n];

        let width = heads * HD;
        // Every (row, column) of `out` is written by exactly one head below
        // (vein 5): no zero pass over the 2.3 MB.
        let unsplit = self.unsplit;
        let out = crate::buf::filled_f32(seq * width, |out| {
            // Heads write disjoint COLUMN BANDS of the same rows, so the output
            // cannot be handed out by `par_chunks_mut`, and one `&mut` slice per
            // head would span the bands of the others. Each head gets a raw
            // pointer to its band instead and touches only
            // `[.. + h*HD .. + h*HD+HD]` of every row, so no two threads ever
            // write the same element.
            let base = out.as_mut_ptr() as usize;
            (0..heads).into_par_iter().for_each(|h| {
                let per = seq * HD;
                let r = h * per..(h + 1) * per;
                // SAFETY: `h < heads`, so the band starts inside `out` and its
                // last row ends at `(seq - 1) * width + (h + 1) * HD`, at most
                // the `seq * width` elements `out` holds. Bands of different
                // heads share no element, and `out` is not used in between. The
                // operands hold `heads * seq * HD` elements each (sliced above),
                // and both callers of this op decline without avx2+fma.
                unsafe {
                    let band = (base as *mut f32).add(h * HD);
                    if unsplit {
                        // Head h of q / v: column band h*HD.. of every row, row
                        // stride `width`.
                        flash_head_strided_io(
                            &q[h * HD..],
                            width,
                            &kt[r],
                            &v[h * HD..],
                            width,
                            band,
                            seq,
                            width,
                        );
                    } else {
                        flash_head_strided(&q[r.clone()], &kt[r.clone()], &v[r], band, seq, width);
                    }
                }
            });
        });
        Ok((CpuStorage::F32(out), Shape::from_dims(&[1, seq, width])))
    }
}

/// Fused attention, or `Ok(None)` when this shape is not one the kernel serves.
///
/// `q` is (1, heads, seq, 64); `kt` is (1, heads, 64, seq) — already
/// transposed, which is what the caller's prepared path produces; `v` is
/// (1, heads, seq, 64). Whisper folds 1/sqrt(d) into q and k before this
/// point, so no scaling happens here.
pub fn attend(q: &Tensor, kt: &Tensor, v: &Tensor, masked: bool) -> CandleResult<Option<Tensor>> {
    if masked || !have_avx2() || !matches!(q.device(), Device::Cpu) || q.dtype() != DType::F32 {
        return Ok(None);
    }
    // K/V may be f16 (decode shape only); q always stays f32 so the
    // accumulation keeps full precision.
    let kv_half = kt.dtype() == DType::F16;
    if kv_half && (v.dtype() != DType::F16 || !have_f16c()) {
        return Ok(None);
    }
    if !kv_half && (kt.dtype() != DType::F32 || v.dtype() != DType::F32) {
        return Ok(None);
    }
    let (b, heads, qlen, hd) = match q.dims4() {
        Ok(d) => d,
        Err(_) => return Ok(None),
    };
    if b != 1 || hd != HD {
        return Ok(None);
    }
    let keys = match kt.dims4() {
        Ok((1, h, d, k)) if h == heads && d == HD => k,
        _ => return Ok(None),
    };
    if v.dims4()? != (1, heads, keys, HD) {
        return Ok(None);
    }
    let floor = if qlen == 1 {
        min_decode_keys()
    } else {
        MIN_SEQ
    };
    if keys < floor {
        return Ok(None);
    }
    // Two shapes, two kernels. The encoder tiles 64 query rows and holds a
    // 6x16 register block, 4x16 to fill up; the decoder has ONE query row, so
    // there is no reuse to tile and the right kernel is a streaming one instead.
    match qlen {
        1 => {}
        n if n == keys => {}
        _ => return Ok(None),
    }

    let out = q.apply_op3(kt, v, FlashAttnOp { heads, qlen, keys })?;
    Ok(Some(out))
}

struct FlashAttnOp {
    heads: usize,
    qlen: usize,
    keys: usize,
}

impl CustomOp3 for FlashAttnOp {
    fn name(&self) -> &'static str {
        "flash-attn"
    }

    fn cpu_fwd(
        &self,
        s1: &CpuStorage,
        l1: &Layout,
        s2: &CpuStorage,
        l2: &Layout,
        s3: &CpuStorage,
        l3: &Layout,
    ) -> CandleResult<(CpuStorage, Shape)> {
        // f16 K/V is served at the decode shape only: the cache is read in
        // full every token, so halving it pays there. The encoder shape reads
        // its K/V once per pass and would gain nothing for the precision.
        if let (CpuStorage::F32(q), CpuStorage::F16(kt), CpuStorage::F16(v)) = (s1, s2, s3)
            && self.qlen == 1
            && l1.is_contiguous()
            && l2.is_contiguous()
            && l3.is_contiguous()
        {
            let (heads, keys) = (self.heads, self.keys);
            let q = &q[l1.start_offset()..l1.start_offset() + heads * HD];
            // SAFETY: reinterpreting candle's F16 storage as the u16 bit pattern the kernel
            // consumes. `half::f16` is repr(transparent) over u16, so the cast is
            // layout-compatible and not a reinterpretation of unrelated types. The length
            // heads*HD*keys is exactly this tensor's element count, and `l2.is_contiguous()`
            // was checked above, so start_offset + that length stays inside the allocation.
            let ktb: &[u16] = unsafe {
                std::slice::from_raw_parts(
                    kt.as_ptr().add(l2.start_offset()).cast::<u16>(),
                    heads * HD * keys,
                )
            };
            // SAFETY: as for `ktb` above - repr(transparent) f16 -> u16 over a contiguous
            // tensor whose length was checked, offset by its own start_offset.
            let vb: &[u16] = unsafe {
                std::slice::from_raw_parts(
                    v.as_ptr().add(l3.start_offset()).cast::<u16>(),
                    heads * keys * HD,
                )
            };
            let mut out = vec![0f32; heads * HD];
            if par_heads() {
                let mut scratch = vec![0f32; heads * keys];
                out.par_chunks_mut(HD)
                    .zip(scratch.par_chunks_mut(keys))
                    .enumerate()
                    // SAFETY: two obligations. (1) avx2+fma+f16c: `have_avx2()` and `have_f16c()`
                    // were both checked at the top of this function, which is the only path here.
                    // (2) Aliasing: `par_chunks_mut(HD)` hands each task a distinct output chunk and
                    // `scratch.par_chunks_mut(keys)` a distinct scratch row, so no two tasks write
                    // the same element.
                    .for_each(|(h, (o, sc))| unsafe {
                        xattn_head_f16(
                            &q[h * HD..(h + 1) * HD],
                            &ktb[h * HD * keys..(h + 1) * HD * keys],
                            &vb[h * keys * HD..(h + 1) * keys * HD],
                            o,
                            keys,
                            sc,
                        );
                    });
            } else {
                let mut scratch = vec![0f32; keys];
                for h in 0..heads {
                    // SAFETY: same feature guard as the parallel arm above. This branch is serial,
                    // so the `&mut out[..]` slices are exclusive by the borrow checker rather than
                    // by argument.
                    unsafe {
                        xattn_head_f16(
                            &q[h * HD..(h + 1) * HD],
                            &ktb[h * HD * keys..(h + 1) * keys * HD / HD * HD],
                            &vb[h * keys * HD..(h + 1) * keys * HD],
                            &mut out[h * HD..(h + 1) * HD],
                            keys,
                            &mut scratch,
                        );
                    }
                }
            }
            return Ok((CpuStorage::F32(out), Shape::from_dims(&[1, heads, 1, HD])));
        }
        let (q, kt, v) = match (s1, s2, s3) {
            (CpuStorage::F32(a), CpuStorage::F32(b), CpuStorage::F32(c)) => (a, b, c),
            _ => ffai_core::candle::bail!("flash-attn: f32 only"),
        };
        if !l1.is_contiguous() || !l2.is_contiguous() || !l3.is_contiguous() {
            ffai_core::candle::bail!("flash-attn: contiguous operands only")
        }
        let (heads, qlen, keys) = (self.heads, self.qlen, self.keys);
        let q = &q[l1.start_offset()..l1.start_offset() + heads * qlen * HD];
        let kt = &kt[l2.start_offset()..l2.start_offset() + heads * HD * keys];
        let v = &v[l3.start_offset()..l3.start_offset() + heads * keys * HD];

        let mut out = vec![0f32; heads * qlen * HD];
        if qlen == 1 {
            // Decode step: one streaming pass per head, heads SERIAL.
            //
            // MEASURED AND REVERTED: rayon across the 6 heads. The stage got
            // faster — cross-attn 0.073 -> 0.064 s, 1.14x — and the pipeline
            // got SLOWER: 0.355 -> 0.364 s total, 7/21 paired rounds,
            // z = -1.5. Each head streams ~512 KB, so there is real work to
            // split, but the fork-join contends with the rest of the pipeline
            // and gives back more than the stage wins.
            //
            // This is the chain-level rule with a fresh data point: an
            // optimization is applied to an op and paid for by its
            // NEIGHBOURS. A stage-level win is not a result until the level
            // above confirms it.
            let mut scratch = vec![0f32; keys];
            for h in 0..heads {
                // SAFETY: `have_avx2()` was checked at the top of this function. Serial loop, so
                // each `&mut out[h*HD..]` borrow is exclusive; `scratch` is reused across heads
                // and fully overwritten by the callee before it is read.
                unsafe {
                    xattn_head(
                        &q[h * HD..(h + 1) * HD],
                        &kt[h * HD * keys..(h + 1) * HD * keys],
                        &v[h * keys * HD..(h + 1) * keys * HD],
                        &mut out[h * HD..(h + 1) * HD],
                        keys,
                        &mut scratch,
                        keys,
                    );
                }
            }
        } else {
            let per_head = keys * HD;
            out.par_chunks_mut(per_head).enumerate().for_each(|(h, o)| {
                let r = h * per_head..(h + 1) * per_head;
                flash_head(&q[r.clone()], &kt[r.clone()], &v[r], o, keys);
            });
        }

        Ok((
            CpuStorage::F32(out),
            Shape::from_dims(&[1, heads, qlen, HD]),
        ))
    }
}

#[cfg(target_arch = "x86_64")]
fn flash_head(q: &[f32], kt: &[f32], v: &[f32], out: &mut [f32], seq: usize) {
    assert!(out.len() >= seq * HD, "flash-attn: output too short");
    // SAFETY: rows of `HD` at a stride of `HD` are the first `seq * HD` elements
    // of `out`, which is exclusive here and long enough by the line above. The
    // caller passes one head of operands whose shapes `attend` has checked, and
    // `attend` declines without avx2+fma.
    unsafe {
        flash_head_strided(q, kt, v, out.as_mut_ptr(), seq, HD);
    }
}

/// `out_stride` is the distance between consecutive query rows in `out`.
///
/// With `HD` the head writes a contiguous (seq, HD) block, which the caller
/// then has to transpose into (seq, heads*HD) — measured at 13 ms in context
/// across the encoder, 7x what a standalone probe suggested. With
/// `heads * HD` the head writes straight into its own column band of the
/// merged buffer and the transpose disappears: the kernel was already storing
/// element by element, so a different offset costs nothing.
///
/// `out` is a raw pointer because the bands of the heads interleave: a slice
/// from the first to the last row of one would cover the others.
#[cfg(target_arch = "x86_64")]
// SAFETY: avx2+fma required. `q` and `v` must hold `seq` rows of `HD`, and `kt`
// `HD` rows of `seq`: the tiles read them without bounds checks. For every row
// below `seq`, the `HD` elements at `out + row * out_stride` must be writable,
// and nothing else may touch them during the call.
unsafe fn flash_head_strided(
    q: &[f32],
    kt: &[f32],
    v: &[f32],
    out: *mut f32,
    seq: usize,
    out_stride: usize,
) {
    // SAFETY: the same contract, passed on.
    unsafe {
        flash_head_strided_io(q, HD, kt, v, HD, out, seq, out_stride);
    }
}

/// [`flash_head_strided`] with explicit row strides on q and v as well, so a
/// head can be read straight out of the unsplit `(seq, heads*HD)` projection
/// (`q_stride == v_stride == heads*HD`) instead of a head-split copy. The
/// kernels only ever index rows by `row * stride + d`, so the arithmetic is
/// the same to the bit; only the addresses change.
#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
// SAFETY: what `flash_head_strided` asks, with the rows of `q` and `v` at
// `q_stride` and `v_stride`.
unsafe fn flash_head_strided_io(
    q: &[f32],
    q_stride: usize,
    kt: &[f32],
    v: &[f32],
    v_stride: usize,
    out: *mut f32,
    seq: usize,
    out_stride: usize,
) {
    let mut scores = vec![0f32; BQ * BK];
    let mut acc = vec![0f32; BQ * HD];
    let mut run_max = vec![0f32; BQ];
    let mut run_sum = vec![0f32; BQ];

    for q0 in (0..seq).step_by(BQ) {
        let rows = BQ.min(seq - q0);
        acc[..rows * HD].fill(0.0);
        run_max[..rows].fill(f32::NEG_INFINITY);
        run_sum[..rows].fill(0.0);
        let qblock = &q[q0 * q_stride..];

        for k0 in (0..seq).step_by(BK) {
            let cols = BK.min(seq - k0);
            // SAFETY: every callee here (`scores_tile`, `softmax_row`, `accum_pv`) is
            // avx2+fma-gated, and this function is only reached once `have_avx2()` has
            // passed. Slice bounds: `rows`/`cols` are clamped to the block size against
            // `seq` immediately above, so no tile read crosses the end of `q`/`kt`;
            // the strided q/v views extend to the end of their buffers, and the last
            // row read is `(rows-1)*stride + HD <= len` by the callers' geometry.
            unsafe {
                scores_tile(qblock, q_stride, kt, &mut scores, rows, k0, cols, seq);
                for i in 0..rows {
                    let (new_max, correction, block_sum) =
                        softmax_row(&mut scores[i * BK..(i + 1) * BK], cols, run_max[i]);
                    run_sum[i] = run_sum[i].mul_add(correction, block_sum);
                    run_max[i] = new_max;
                    // Exact compare on purpose: 1.0 means softmax produced no
                    // rescale, so the whole accumulator pass is skipped. A near-1.0
                    // value simply does the (harmless) multiply.
                    #[allow(clippy::float_cmp)]
                    if correction != 1.0 {
                        for x in &mut acc[i * HD..(i + 1) * HD] {
                            *x *= correction;
                        }
                    }
                }
                accum_pv(&scores, v, v_stride, &mut acc, rows, k0, cols);
            }
        }

        for i in 0..rows {
            let inv = 1.0 / run_sum[i];
            // SAFETY: `q0 + i < seq`, so these `HD` elements are writable and
            // this call's alone by the contract. The slice covers this row's
            // part of the band and nothing of another head's.
            let row = unsafe { std::slice::from_raw_parts_mut(out.add((q0 + i) * out_stride), HD) };
            for (o, &a) in row.iter_mut().zip(&acc[i * HD..(i + 1) * HD]) {
                *o = a * inv;
            }
        }
    }
}

#[cfg(not(target_arch = "x86_64"))]
// SAFETY: non-x86 stub. It is `unsafe fn` only to match the signature of the
// x86 kernel it stands in for, and its body is `unreachable!` - the runtime
// feature check that guards every call site can never pass on this target,
// so there is no reachable code here to be unsound.
unsafe fn xattn_head(
    _q: &[f32],
    _k: &[f32],
    _v: &[f32],
    _o: &mut [f32],
    _n: usize,
    _s: &mut [f32],
    _kstride: usize,
) {
    unreachable!("guarded by have_avx2()")
}

#[cfg(not(target_arch = "x86_64"))]
fn flash_head(_q: &[f32], _kt: &[f32], _v: &[f32], _out: &mut [f32], _seq: usize) {
    unreachable!("guarded by have_avx2()")
}

// The two stubs below were MISSING, and mercury therefore did not compile at
// all on any non-x86_64 target. Nothing caught it: every developer box and every
// CI job was x86_64 until the release matrix built for aarch64-apple-darwin.
//
// Same contract as the stubs above - the runtime feature check that guards each
// call site can never pass here, so no reachable code exists to be unsound.
#[cfg(not(target_arch = "x86_64"))]
// SAFETY: non-x86 stub, `unsafe fn` only to match the kernel it stands in for.
unsafe fn flash_head_strided(
    _q: &[f32],
    _kt: &[f32],
    _v: &[f32],
    _out: *mut f32,
    _seq: usize,
    _out_stride: usize,
) {
    unreachable!("guarded by have_avx2()")
}

// Stub for the unsplit-operand kernel (vein 14): `MergedAttnOp` names it on
// every target, and `attend_merged_unsplit` only returns `Some` behind
// `have_avx2()`, so this body is unreachable off x86_64. The
// `tests/veins_reachability.rs` gate asserts the kernel declines on non-AVX2
// machines.
#[cfg(not(target_arch = "x86_64"))]
#[allow(clippy::too_many_arguments)]
// SAFETY: non-x86 stub, `unsafe fn` only to match the kernel it stands in for.
unsafe fn flash_head_strided_io(
    _q: &[f32],
    _q_stride: usize,
    _kt: &[f32],
    _v: &[f32],
    _v_stride: usize,
    _out: *mut f32,
    _seq: usize,
    _out_stride: usize,
) {
    unreachable!("guarded by have_avx2()")
}

#[cfg(not(target_arch = "x86_64"))]
// SAFETY: non-x86 stub, `unsafe fn` only to match the kernel it stands in for.
unsafe fn xattn_head_f16(
    _q: &[f32],
    _kt: &[u16],
    _v: &[u16],
    _out: &mut [f32],
    _keys: usize,
    _s: &mut [f32],
) {
    unreachable!("guarded by have_f16c()")
}

// ---------------------------------------------------------------------------
// AVX2 kernels
// ---------------------------------------------------------------------------

/// `exp` to ~1e-7 relative: `exp(x) = 2^(x·log2e)`, integer part written
/// straight into the f32 exponent field, fractional part by a degree-5
/// minimax polynomial on [-0.5, 0.5].
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
// SAFETY: caller must ensure avx2+fma are available. Every call site is
// dominated by a `have_avx2()` check; the non-x86 build replaces this with an
// `unreachable!` stub.
unsafe fn exp256(x: __m256) -> __m256 {
    let x = _mm256_max_ps(x, _mm256_set1_ps(-87.0));
    let t = _mm256_mul_ps(x, _mm256_set1_ps(std::f32::consts::LOG2_E));
    let k = _mm256_round_ps(t, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    let f = _mm256_sub_ps(t, k);

    let mut p = _mm256_set1_ps(0.001_333_355_8);
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(0.009_618_129));
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(0.055_504_11));
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(0.240_226_5));
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(0.693_147_2));
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(1.0));

    let ki = _mm256_cvtps_epi32(k);
    let pow2k = _mm256_castsi256_ps(_mm256_slli_epi32(
        _mm256_add_epi32(ki, _mm256_set1_epi32(127)),
        23,
    ));
    _mm256_mul_ps(p, pow2k)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
// SAFETY: avx2+fma required; see `exp256`. Pure register shuffle - no memory
// access, so feature availability is the only obligation.
unsafe fn hmax256(v: __m256) -> f32 {
    let m = _mm_max_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    let m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    let m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 1));
    _mm_cvtss_f32(m)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
// SAFETY: avx2+fma required; see `exp256`. Pure register reduction.
unsafe fn hsum256(v: __m256) -> f32 {
    let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    let s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    _mm_cvtss_f32(s)
}

/// One head. `q` is HD floats (already scaled); `kt` is (HD, keys) head-dim
/// major; `v` is (keys, HD). `out` is HD floats.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
// SAFETY: avx2+fma required. Caller must also pass `q`/`kt`/`v` of at least
// `keys`-derived length and an `out` of HD elements; the strided callers above
// slice exactly those extents.
unsafe fn xattn_head(
    q: &[f32],
    kt: &[f32],
    v: &[f32],
    out: &mut [f32],
    keys: usize,
    s: &mut [f32],
    kstride: usize,
) {
    // SAFETY: whole-body wrapper inserted by the edition-2024
    // `unsafe_op_in_unsafe_fn` migration. This block adds no new obligation:
    // the contract is stated on the `unsafe fn` signature above.
    unsafe {
        // ---- scores = q @ K, contraction outermost so the inner loop is an AXPY
        // over keys with no horizontal reduction ----
        s[..keys].fill(0.0);
        for t in 0..HD {
            let qv = _mm256_set1_ps(*q.get_unchecked(t));
            let krow = kt.as_ptr().add(t * kstride);
            let sp = s.as_mut_ptr();
            let mut j = 0;
            while j + 8 <= keys {
                let acc =
                    _mm256_fmadd_ps(qv, _mm256_loadu_ps(krow.add(j)), _mm256_loadu_ps(sp.add(j)));
                _mm256_storeu_ps(sp.add(j), acc);
                j += 8;
            }
            let qs = *q.get_unchecked(t);
            for jj in j..keys {
                *s.get_unchecked_mut(jj) += qs * *krow.add(jj);
            }
        }

        // ---- softmax over the whole key axis ----
        let mut vmax = _mm256_set1_ps(f32::NEG_INFINITY);
        let mut j = 0;
        while j + 8 <= keys {
            vmax = _mm256_max_ps(vmax, _mm256_loadu_ps(s.as_ptr().add(j)));
            j += 8;
        }
        let mut mx = if keys >= 8 {
            hmax256(vmax)
        } else {
            f32::NEG_INFINITY
        };
        for &x in &s[j..keys] {
            mx = mx.max(x);
        }
        let vmx = _mm256_set1_ps(mx);
        let mut vsum = _mm256_setzero_ps();
        let mut j = 0;
        while j + 8 <= keys {
            let p = exp256(_mm256_sub_ps(_mm256_loadu_ps(s.as_ptr().add(j)), vmx));
            _mm256_storeu_ps(s.as_mut_ptr().add(j), p);
            vsum = _mm256_add_ps(vsum, p);
            j += 8;
        }
        let mut sum = if keys >= 8 { hsum256(vsum) } else { 0.0 };
        for x in &mut s[j..keys] {
            *x = ffai_core::fastmath::exp(*x - mx);
            sum += *x;
        }
        let inv = 1.0 / sum;

        // ---- out = weights @ V, AXPY over HD (8 vectors), V read once ----
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut a2 = _mm256_setzero_ps();
        let mut a3 = _mm256_setzero_ps();
        let mut a4 = _mm256_setzero_ps();
        let mut a5 = _mm256_setzero_ps();
        let mut a6 = _mm256_setzero_ps();
        let mut a7 = _mm256_setzero_ps();
        for jj in 0..keys {
            let w = _mm256_set1_ps(*s.get_unchecked(jj) * inv);
            let vp = v.as_ptr().add(jj * HD);
            a0 = _mm256_fmadd_ps(w, _mm256_loadu_ps(vp), a0);
            a1 = _mm256_fmadd_ps(w, _mm256_loadu_ps(vp.add(8)), a1);
            a2 = _mm256_fmadd_ps(w, _mm256_loadu_ps(vp.add(16)), a2);
            a3 = _mm256_fmadd_ps(w, _mm256_loadu_ps(vp.add(24)), a3);
            a4 = _mm256_fmadd_ps(w, _mm256_loadu_ps(vp.add(32)), a4);
            a5 = _mm256_fmadd_ps(w, _mm256_loadu_ps(vp.add(40)), a5);
            a6 = _mm256_fmadd_ps(w, _mm256_loadu_ps(vp.add(48)), a6);
            a7 = _mm256_fmadd_ps(w, _mm256_loadu_ps(vp.add(56)), a7);
        }
        let op = out.as_mut_ptr();
        _mm256_storeu_ps(op, a0);
        _mm256_storeu_ps(op.add(8), a1);
        _mm256_storeu_ps(op.add(16), a2);
        _mm256_storeu_ps(op.add(24), a3);
        _mm256_storeu_ps(op.add(32), a4);
        _mm256_storeu_ps(op.add(40), a5);
        _mm256_storeu_ps(op.add(48), a6);
        _mm256_storeu_ps(op.add(56), a7);
    }
}

/// Decode-shape head with an **f16 K/V cache**, widened on the fly.
///
/// The cross-attention cache is read in full on every generated token —
/// 18.4 MB per token at f32 across the stack, which after the decoder weights
/// went to f16 is the largest remaining per-token read in decode. Storing it
/// f16 halves that to 9.2 MB; `_mm256_cvtph_ps` widens 8 values per
/// instruction as they stream, so the accumulation still happens in f32.
///
/// This is the same trick that took the f16 GEMV from 0.946x to 1.144x: pay
/// f16's traffic, keep f32's arithmetic. NOT f16 arithmetic — an earlier
/// attempt at an f16 K/V chain (§6.16) lost precisely because the softmax
/// between the two matmuls ran 82 % slower in half precision.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
// SAFETY: avx2+fma+f16c required (this variant widens f16 K/V in-register).
// Length contract as for `xattn_head`, with `kt`/`v` in f16 bit patterns.
unsafe fn xattn_head_f16(
    q: &[f32],
    kt: &[u16],
    v: &[u16],
    out: &mut [f32],
    keys: usize,
    s: &mut [f32],
) {
    // SAFETY: whole-body wrapper inserted by the edition-2024
    // `unsafe_op_in_unsafe_fn` migration. This block adds no new obligation:
    // the contract is stated on the `unsafe fn` signature above.
    unsafe {
        s[..keys].fill(0.0);
        for t in 0..HD {
            let qv = _mm256_set1_ps(*q.get_unchecked(t));
            let krow = kt.as_ptr().add(t * keys);
            let sp = s.as_mut_ptr();
            let mut j = 0;
            while j + 8 <= keys {
                let kf = _mm256_cvtph_ps(_mm_loadu_si128(krow.add(j).cast::<__m128i>()));
                _mm256_storeu_ps(
                    sp.add(j),
                    _mm256_fmadd_ps(qv, kf, _mm256_loadu_ps(sp.add(j))),
                );
                j += 8;
            }
            let qs = *q.get_unchecked(t);
            for jj in j..keys {
                *s.get_unchecked_mut(jj) += qs * f32::from(half::f16::from_bits(*krow.add(jj)));
            }
        }

        let mut vmax = _mm256_set1_ps(f32::NEG_INFINITY);
        let mut j = 0;
        while j + 8 <= keys {
            vmax = _mm256_max_ps(vmax, _mm256_loadu_ps(s.as_ptr().add(j)));
            j += 8;
        }
        let mut mx = if keys >= 8 {
            hmax256(vmax)
        } else {
            f32::NEG_INFINITY
        };
        for &x in &s[j..keys] {
            mx = mx.max(x);
        }
        let vmx = _mm256_set1_ps(mx);
        let mut vsum = _mm256_setzero_ps();
        let mut j = 0;
        while j + 8 <= keys {
            let p = exp256(_mm256_sub_ps(_mm256_loadu_ps(s.as_ptr().add(j)), vmx));
            _mm256_storeu_ps(s.as_mut_ptr().add(j), p);
            vsum = _mm256_add_ps(vsum, p);
            j += 8;
        }
        let mut sum = if keys >= 8 { hsum256(vsum) } else { 0.0 };
        for x in &mut s[j..keys] {
            *x = ffai_core::fastmath::exp(*x - mx);
            sum += *x;
        }
        let inv = 1.0 / sum;

        let mut a: [__m256; 8] = [_mm256_setzero_ps(); 8];
        for jj in 0..keys {
            let w = _mm256_set1_ps(*s.get_unchecked(jj) * inv);
            let vp = v.as_ptr().add(jj * HD);
            for (c, acc) in a.iter_mut().enumerate() {
                let vf = _mm256_cvtph_ps(_mm_loadu_si128(vp.add(c * 8).cast::<__m128i>()));
                *acc = _mm256_fmadd_ps(w, vf, *acc);
            }
        }
        for (c, acc) in a.iter().enumerate() {
            _mm256_storeu_ps(out.as_mut_ptr().add(c * 8), *acc);
        }
    }
}

/// How many rows of a block of `rows` the tiles take, and how many of the tiles
/// are the small ones: `(whole, fours)`.
///
/// Rows past the last multiple of four are left to the scalar loops, whose
/// product and sum are not fused, so that count is part of the result's bits.
/// The tiles inside it are not: a tile of six rows fills the registers (twelve
/// sums, two loads, one broadcast), and one or two of four make up what six does
/// not divide.
#[cfg(target_arch = "x86_64")]
const fn tile_rows(rows: usize) -> (usize, usize) {
    let whole = rows / 4 * 4;
    (whole, (6 - whole % 6) % 6 / 2)
}

/// Defines the two kernels of a tile of so many rows by 16 columns. Every row
/// names its number and its two sums, which stay in registers all the way.
#[cfg(target_arch = "x86_64")]
macro_rules! tile_kernels {
    ($scores:ident, $accum:ident, $($m:literal $lo:ident $hi:ident),*) => {
        /// `scores[m][0..16] = Σ_t q[m][t] · k[t][0..16]`.
        #[target_feature(enable = "avx2,fma")]
        #[inline]
        // SAFETY: avx2+fma required. `q` must hold the rows at `q_stride`, `HD`
        // floats each, `k` 16 floats at every multiple of `k_stride` up to
        // `HD - 1`, and `scores` 16 floats at every row's multiple of `BK`.
        unsafe fn $scores(
            q: *const f32,
            q_stride: usize,
            k: *const f32,
            k_stride: usize,
            scores: *mut f32,
        ) {
            // SAFETY: all offsets are the ones the contract above names.
            unsafe {
                $(let (mut $lo, mut $hi) = (_mm256_setzero_ps(), _mm256_setzero_ps());)*
                for t in 0..HD {
                    let kp = k.add(t * k_stride);
                    let (k0, k1) = (_mm256_loadu_ps(kp), _mm256_loadu_ps(kp.add(8)));
                    $(
                        let one = _mm256_set1_ps(*q.add($m * q_stride + t));
                        $lo = _mm256_fmadd_ps(one, k0, $lo);
                        $hi = _mm256_fmadd_ps(one, k1, $hi);
                    )*
                }
                $(
                    _mm256_storeu_ps(scores.add($m * BK), $lo);
                    _mm256_storeu_ps(scores.add($m * BK + 8), $hi);
                )*
            }
        }

        /// `acc[m][0..16] += Σ_j p[m][j] · v[j][0..16]`.
        #[target_feature(enable = "avx2,fma")]
        #[inline]
        // SAFETY: avx2+fma required. `p` must hold `cols` floats at every row's
        // multiple of `BK`, `v` 16 floats at every multiple of `v_stride` below
        // `cols`, and `acc` 16 floats at every row's multiple of `HD`.
        unsafe fn $accum(
            p: *const f32,
            v: *const f32,
            v_stride: usize,
            cols: usize,
            acc: *mut f32,
        ) {
            // SAFETY: all offsets are the ones the contract above names.
            unsafe {
                $(
                    let mut $lo = _mm256_loadu_ps(acc.add($m * HD));
                    let mut $hi = _mm256_loadu_ps(acc.add($m * HD + 8));
                )*
                for j in 0..cols {
                    let vp = v.add(j * v_stride);
                    let (v0, v1) = (_mm256_loadu_ps(vp), _mm256_loadu_ps(vp.add(8)));
                    $(
                        let one = _mm256_set1_ps(*p.add($m * BK + j));
                        $lo = _mm256_fmadd_ps(one, v0, $lo);
                        $hi = _mm256_fmadd_ps(one, v1, $hi);
                    )*
                }
                $(
                    _mm256_storeu_ps(acc.add($m * HD), $lo);
                    _mm256_storeu_ps(acc.add($m * HD + 8), $hi);
                )*
            }
        }
    };
}
#[cfg(target_arch = "x86_64")]
tile_kernels!(scores_4x16, accum_4x16, 0 a0 b0, 1 a1 b1, 2 a2 b2, 3 a3 b3);
#[cfg(target_arch = "x86_64")]
tile_kernels!(scores_6x16, accum_6x16, 0 a0 b0, 1 a1 b1, 2 a2 b2, 3 a3 b3, 4 a4 b4, 5 a5 b5);

/// `S = Q_block @ K_block`, in tiles of 6 (or 4) query rows × 16 key columns
/// held in registers across the whole 64-step contraction. Each pair of K loads
/// feeds 12 FMAs.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
// SAFETY: avx2+fma required. `rows`/`cols` must not exceed the caller's tile
// bounds - the flash loop clamps both against `seq` before calling.
unsafe fn scores_tile(
    qs: &[f32],
    q_stride: usize,
    kt: &[f32],
    scores: &mut [f32],
    rows: usize,
    k0: usize,
    cols: usize,
    seq: usize,
) {
    let (whole, fours) = tile_rows(rows);
    let wide = cols / 16 * 16;
    // SAFETY: rows below `rows` and columns below `cols` exist in all three
    // operands (the contract above); the tiles stop at `whole` and `wide`.
    unsafe {
        let mut i0 = 0;
        while i0 < whole {
            let tall = i0 >= 4 * fours;
            for j0 in (0..wide).step_by(16) {
                let q = qs.as_ptr().add(i0 * q_stride);
                let k = kt.as_ptr().add(k0 + j0);
                let s = scores.as_mut_ptr().add(i0 * BK + j0);
                if tall {
                    scores_6x16(q, q_stride, k, seq, s);
                } else {
                    scores_4x16(q, q_stride, k, seq, s);
                }
            }
            i0 += if tall { 6 } else { 4 };
        }
        for i in 0..rows {
            let from = if i < whole { wide } else { 0 };
            for j in from..cols {
                let mut a = 0f32;
                for t in 0..HD {
                    a += qs.get_unchecked(i * q_stride + t) * kt.get_unchecked(t * seq + k0 + j);
                }
                *scores.get_unchecked_mut(i * BK + j) = a;
            }
        }
    }
}

/// `acc += P_block @ V_block`, in tiles of 6 (or 4) rows × 16 head-dims in
/// registers.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
// SAFETY: avx2+fma required. `scores` must hold `rows*BK` elements and `acc`
// `rows*HD`; both are allocated at those sizes by the flash loop.
unsafe fn accum_pv(
    scores: &[f32],
    v: &[f32],
    v_stride: usize,
    acc: &mut [f32],
    rows: usize,
    k0: usize,
    cols: usize,
) {
    let (whole, fours) = tile_rows(rows);
    // SAFETY: rows below `rows` and columns below `cols` exist in all three
    // operands (the contract above); the tiles stop at `whole`, and `HD` is a
    // multiple of 16.
    unsafe {
        let mut i0 = 0;
        while i0 < whole {
            let tall = i0 >= 4 * fours;
            for d0 in (0..HD).step_by(16) {
                let p = scores.as_ptr().add(i0 * BK);
                let vp = v.as_ptr().add(k0 * v_stride + d0);
                let a = acc.as_mut_ptr().add(i0 * HD + d0);
                if tall {
                    accum_6x16(p, vp, v_stride, cols, a);
                } else {
                    accum_4x16(p, vp, v_stride, cols, a);
                }
            }
            i0 += if tall { 6 } else { 4 };
        }
        for i in whole..rows {
            for j in 0..cols {
                let p = *scores.get_unchecked(i * BK + j);
                for d in 0..HD {
                    *acc.get_unchecked_mut(i * HD + d) +=
                        p * v.get_unchecked((k0 + j) * v_stride + d);
                }
            }
        }
    }
}

/// Online softmax over one score row → (new running max, correction, sum).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
// SAFETY: avx2+fma required. `row` must hold at least `cols` elements; the
// caller slices it to exactly BK and passes `cols <= BK`.
unsafe fn softmax_row(row: &mut [f32], cols: usize, run_max: f32) -> (f32, f32, f32) {
    // SAFETY: whole-body wrapper inserted by the edition-2024
    // `unsafe_op_in_unsafe_fn` migration. This block adds no new obligation:
    // the contract is stated on the `unsafe fn` signature above.
    unsafe {
        let mut vmax = _mm256_set1_ps(f32::NEG_INFINITY);
        let mut j = 0;
        while j + 8 <= cols {
            vmax = _mm256_max_ps(vmax, _mm256_loadu_ps(row.as_ptr().add(j)));
            j += 8;
        }
        let mut block_max = if cols >= 8 {
            hmax256(vmax)
        } else {
            f32::NEG_INFINITY
        };
        for &s in &row[j..cols] {
            block_max = block_max.max(s);
        }

        let new_max = run_max.max(block_max);
        let correction = if run_max.is_finite() {
            ffai_core::fastmath::exp(run_max - new_max)
        } else {
            0.0
        };

        let vnm = _mm256_set1_ps(new_max);
        let mut vsum = _mm256_setzero_ps();
        let mut j = 0;
        while j + 8 <= cols {
            let p = exp256(_mm256_sub_ps(_mm256_loadu_ps(row.as_ptr().add(j)), vnm));
            _mm256_storeu_ps(row.as_mut_ptr().add(j), p);
            vsum = _mm256_add_ps(vsum, p);
            j += 8;
        }
        let mut block_sum = if cols >= 8 { hsum256(vsum) } else { 0.0 };
        for s in &mut row[j..cols] {
            *s = ffai_core::fastmath::exp(*s - new_max);
            block_sum += *s;
        }
        (new_max, correction, block_sum)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The kernel must agree with the three-op path it replaces.
    #[test]
    fn matches_three_op_path() -> CandleResult<()> {
        let dev = Device::Cpu;
        let (h, seq) = (4usize, 512usize);
        let q = Tensor::randn(0f32, 1., (1, h, seq, HD), &dev)?.contiguous()?;
        let k = Tensor::randn(0f32, 1., (1, h, HD, seq), &dev)?.contiguous()?;
        let v = Tensor::randn(0f32, 1., (1, h, seq, HD), &dev)?.contiguous()?;

        let Some(ours) = attend(&q, &k, &v, false)? else {
            return Ok(()); // no AVX2 here; nothing to check
        };
        let want = candle_nn::ops::softmax_last_dim(&q.matmul(&k)?)?.matmul(&v)?;

        let d: f32 = (ours - want)?.abs()?.max_all()?.to_scalar()?;
        assert!(d < 1e-4, "max |delta| {d:e} exceeds tolerance");
        Ok(())
    }

    /// Shapes the kernel does not serve must decline, not produce garbage.
    #[test]
    fn declines_unsupported_shapes() -> CandleResult<()> {
        let dev = Device::Cpu;
        // Short query sequence (the decoder's case).
        let q = Tensor::randn(0f32, 1., (1, 4, 1, HD), &dev)?;
        let k = Tensor::randn(0f32, 1., (1, 4, HD, 1), &dev)?;
        let v = Tensor::randn(0f32, 1., (1, 4, 1, HD), &dev)?;
        assert!(attend(&q, &k, &v, false)?.is_none());

        // Masked attention.
        let q = Tensor::randn(0f32, 1., (1, 4, 512, HD), &dev)?;
        let k = Tensor::randn(0f32, 1., (1, 4, HD, 512), &dev)?;
        let v = Tensor::randn(0f32, 1., (1, 4, 512, HD), &dev)?;
        assert!(attend(&q, &k, &v, true)?.is_none());
        Ok(())
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod veins_tests {
    //! Vein 1 and vein 14 kernel entry points against the op path they
    //! replace, to the bit: the stride is the only thing that changed.
    use super::*;

    fn lcg(seed: &mut u64) -> f32 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*seed >> 40) as f32 / (1u64 << 24) as f32) - 0.5
    }

    /// The tiles written element by element: one fused chain per element where
    /// the tiles run, product and sum apart in the rows and columns left over.
    /// Block sizes with every mix of tiles, and strided operands.
    #[test]
    fn tiles_match_scalar_bitwise() {
        if !have_avx2() {
            return;
        }
        for rows in 0..=BQ {
            let (whole, fours) = tile_rows(rows);
            assert_eq!(whole, rows / 4 * 4);
            assert!(whole >= 4 * fours && (whole - 4 * fours).is_multiple_of(6));
        }
        let mut seed = 11u64;
        let (seq, k0, q_stride, v_stride) = (300usize, 16usize, HD + 6, HD + 2);
        let mut random = |n: usize| -> Vec<f32> { (0..n).map(|_| lcg(&mut seed)).collect() };
        let (q, kt) = (random(BQ * q_stride), random(HD * seq));
        let (v, start) = (random(seq * v_stride), random(BQ * HD));
        for rows in [1usize, 3, 4, 6, 8, 11, 12, 16, 20, 30, 63, 64] {
            for cols in [1usize, 15, 16, 33, 256] {
                let (whole, wide) = (rows / 4 * 4, cols / 16 * 16);
                let mut scores = vec![f32::NAN; BQ * BK];
                // SAFETY: the features were probed above; the operands hold
                // `BQ >= rows` rows and `seq >= k0 + cols` keys.
                #[allow(unsafe_code)]
                unsafe {
                    scores_tile(&q, q_stride, &kt, &mut scores, rows, k0, cols, seq);
                }
                for i in 0..rows {
                    for j in 0..cols {
                        let mut want = 0f32;
                        for t in 0..HD {
                            let (a, b) = (q[i * q_stride + t], kt[t * seq + k0 + j]);
                            want = if i < whole && j < wide {
                                a.mul_add(b, want)
                            } else {
                                want + a * b
                            };
                        }
                        let got = scores[i * BK + j];
                        assert_eq!(got.to_bits(), want.to_bits(), "{rows}x{cols} at {i},{j}");
                    }
                }

                let mut acc = start.clone();
                // SAFETY: as above; `acc` holds `BQ` rows of `HD`.
                #[allow(unsafe_code)]
                unsafe {
                    accum_pv(&scores, &v, v_stride, &mut acc, rows, k0, cols);
                }
                for (at, (got, &first)) in acc.iter().zip(&start).enumerate() {
                    let (i, d) = (at / HD, at % HD);
                    let mut want = first;
                    for j in 0..if i < rows { cols } else { 0 } {
                        let (p, x) = (scores[i * BK + j], v[(k0 + j) * v_stride + d]);
                        want = if i < whole {
                            p.mul_add(x, want)
                        } else {
                            want + p * x
                        };
                    }
                    assert_eq!(got.to_bits(), want.to_bits(), "{rows}x{cols} acc {i},{d}");
                }
            }
        }
    }

    #[test]
    fn decode_head_reads_a_strided_flat_cache_like_the_op_reads_a_tight_one() {
        if !have_avx2() {
            return;
        }
        let (heads, keys, cap) = (6usize, 37usize, 100usize);
        let mut seed = 7u64;
        let q: Vec<f32> = (0..heads * HD).map(|_| lcg(&mut seed)).collect();
        // Flat cache: K [heads][HD][cap] with `keys` live columns, V [heads][cap][HD].
        let mut kflat = vec![0f32; heads * HD * cap];
        let mut vflat = vec![0f32; heads * cap * HD];
        for h in 0..heads {
            for t in 0..HD {
                for j in 0..keys {
                    kflat[h * HD * cap + t * cap + j] = lcg(&mut seed);
                }
            }
            for j in 0..keys {
                for d in 0..HD {
                    vflat[h * cap * HD + j * HD + d] = lcg(&mut seed);
                }
            }
        }
        // The tight operands the op path consumes.
        let mut kt = Vec::with_capacity(heads * HD * keys);
        let mut v = Vec::with_capacity(heads * keys * HD);
        for h in 0..heads {
            for t in 0..HD {
                kt.extend_from_slice(&kflat[h * HD * cap + t * cap..h * HD * cap + t * cap + keys]);
            }
            v.extend_from_slice(&vflat[h * cap * HD..h * cap * HD + keys * HD]);
        }
        let dev = Device::Cpu;
        let qt = Tensor::from_vec(q.clone(), (1, heads, 1, HD), &dev).unwrap();
        let ktt = Tensor::from_vec(kt, (1, heads, HD, keys), &dev).unwrap();
        let vt = Tensor::from_vec(v, (1, heads, keys, HD), &dev).unwrap();
        let want: Vec<f32> = attend(&qt, &ktt, &vt, false)
            .unwrap()
            .expect("op path serves this shape")
            .flatten_all()
            .unwrap()
            .to_vec1()
            .unwrap();

        let mut got = vec![0f32; heads * HD];
        let mut scratch = vec![0f32; cap];
        for h in 0..heads {
            assert!(decode_head(
                &q[h * HD..(h + 1) * HD],
                &kflat[h * HD * cap..(h + 1) * HD * cap],
                cap,
                &vflat[h * cap * HD..h * cap * HD + keys * HD],
                &mut got[h * HD..(h + 1) * HD],
                keys,
                &mut scratch,
            ));
        }
        for (i, (a, b)) in got.iter().zip(&want).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "element {i}: {a} vs {b}");
        }
    }

    /// The claim the parallel heads rest on: a head writes every element of its
    /// own column band and none outside it.
    #[test]
    fn a_head_writes_its_own_band_and_no_other() {
        if !have_avx2() {
            return;
        }
        let (heads, seq) = (3usize, 256usize);
        let width = heads * HD;
        let mut seed = 5u64;
        let mut random = |n: usize| -> Vec<f32> { (0..n).map(|_| lcg(&mut seed)).collect() };
        let (q, kt, v) = (random(seq * HD), random(HD * seq), random(seq * HD));
        for head in 0..heads {
            let mut out = vec![f32::NAN; seq * width];
            // SAFETY: the band lies inside `out`, `HD` elements in each of `seq`
            // rows of `width`, and `out` is exclusive here. The operands are one
            // head of `seq` rows, and avx2+fma was probed at the top.
            #[allow(unsafe_code)]
            unsafe {
                let band = out.as_mut_ptr().add(head * HD);
                flash_head_strided(&q, &kt, &v, band, seq, width);
            }
            for (i, x) in out.iter().enumerate() {
                let inside = i % width / HD == head;
                assert_eq!(!x.is_nan(), inside, "head {head}, element {i}");
            }
        }
    }

    #[test]
    fn unsplit_merged_attention_matches_the_split_operand_path_bitwise() {
        if !have_avx2() {
            return;
        }
        let (heads, seq) = (6usize, 300usize);
        let width = heads * HD;
        let mut seed = 11u64;
        let dev = Device::Cpu;
        let q = Tensor::from_vec(
            (0..seq * width)
                .map(|_| lcg(&mut seed))
                .collect::<Vec<f32>>(),
            (1, seq, width),
            &dev,
        )
        .unwrap();
        let v = Tensor::from_vec(
            (0..seq * width)
                .map(|_| lcg(&mut seed))
                .collect::<Vec<f32>>(),
            (1, seq, width),
            &dev,
        )
        .unwrap();
        let kt = Tensor::from_vec(
            (0..heads * HD * seq)
                .map(|_| lcg(&mut seed))
                .collect::<Vec<f32>>(),
            (1, heads, HD, seq),
            &dev,
        )
        .unwrap();
        let split = |t: &Tensor| {
            t.reshape((1, seq, heads, HD))
                .unwrap()
                .transpose(1, 2)
                .unwrap()
                .contiguous()
                .unwrap()
        };
        let want: Vec<f32> = attend_merged(&split(&q), &kt, &split(&v))
            .unwrap()
            .expect("split path serves")
            .flatten_all()
            .unwrap()
            .to_vec1()
            .unwrap();
        let got: Vec<f32> = attend_merged_unsplit(&q, &kt, &v)
            .unwrap()
            .expect("unsplit path serves")
            .flatten_all()
            .unwrap()
            .to_vec1()
            .unwrap();
        assert_eq!(got.len(), want.len());
        for (i, (a, b)) in got.iter().zip(&want).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "element {i}: {a} vs {b}");
        }
    }
}
