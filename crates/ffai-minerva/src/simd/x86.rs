//! x86-64 twins: `ssse3` (SSE2 plus `pmaddubsw` / `pshufb`) and `avx2` (plus `f16c`).
//!
//! Every function here is `unsafe` for one reason: it must only run on a CPU with its
//! `target_feature`s, which `super::Isa` guarantees. Every pointer read is inside a bound the
//! safe entry point in `super` asserted, restated at each kernel.

use std::arch::x86_64::*;

use super::{act_scale, quant_one};
use crate::numerics::{self as num, LANES, exp_consts as E};

// ---------------------------------------------------------------------------------------------
// helpers (SSE2: baseline on x86-64, declared so the intrinsics are callable)

#[target_feature(enable = "sse2")]
#[inline]
fn hsum_epi32(v: __m128i) -> i32 {
    let s = _mm_add_epi32(v, _mm_shuffle_epi32::<0b01_00_11_10>(v));
    let s = _mm_add_epi32(s, _mm_shuffle_epi32::<0b10_11_00_01>(s));
    _mm_cvtsi128_si32(s)
}

/// The canonical reduction's last three steps on lanes `[0..4)` already holding
/// `a[j] + a[j+8]` + `a[j+4] + a[j+12]` folded as `num::reduce16` folds them.
#[target_feature(enable = "sse2")]
#[inline]
fn reduce4_canon(s: __m128) -> f32 {
    let t = _mm_add_ps(s, _mm_movehl_ps(s, s));
    _mm_cvtss_f32(_mm_add_ss(t, _mm_shuffle_ps::<0b01>(t, t)))
}

/// Four `f16` (low 16 bits of each `u32` lane) to `f32`, exactly: the exponent rebiased, a
/// subnormal half renormalised by one exact `f32` subtraction, Inf/NaN kept.
#[target_feature(enable = "sse2")]
#[inline]
fn h2f4(h: __m128i) -> __m128 {
    let me = _mm_slli_epi32::<13>(_mm_and_si128(h, _mm_set1_epi32(0x7fff)));
    let e = _mm_and_si128(me, _mm_set1_epi32(0x0f80_0000));
    let mut o = _mm_add_epi32(me, _mm_set1_epi32(0x3800_0000));
    let infnan = _mm_cmpeq_epi32(e, _mm_set1_epi32(0x0f80_0000));
    o = _mm_add_epi32(o, _mm_and_si128(infnan, _mm_set1_epi32(0x3800_0000)));
    let denorm = _mm_cmpeq_epi32(e, _mm_setzero_si128());
    let od = _mm_castps_si128(_mm_sub_ps(
        _mm_castsi128_ps(_mm_add_epi32(o, _mm_set1_epi32(0x0080_0000))),
        _mm_set1_ps(f32::from_bits(0x3880_0000)),
    ));
    o = _mm_or_si128(_mm_and_si128(denorm, od), _mm_andnot_si128(denorm, o));
    _mm_castsi128_ps(_mm_or_si128(
        o,
        _mm_slli_epi32::<16>(_mm_and_si128(h, _mm_set1_epi32(0x8000))),
    ))
}

/// Eight `f16` at `p` to two `f32x4`.
///
/// # Safety
/// `p` must be readable for 16 bytes.
#[target_feature(enable = "sse2")]
#[inline]
unsafe fn load8h(p: *const u8) -> (__m128, __m128) {
    // SAFETY: the caller guarantees 16 readable bytes.
    let h = unsafe { _mm_loadu_si128(p.cast()) };
    let z = _mm_setzero_si128();
    (
        h2f4(_mm_unpacklo_epi16(h, z)),
        h2f4(_mm_unpackhi_epi16(h, z)),
    )
}

/// Four `f32` to `f16` bits (in the low half of each `u32` lane), round to nearest even
/// (ryg's `float_to_half_fast3_rtne`, branch-free).
#[target_feature(enable = "sse2")]
#[inline]
fn f2h4(v: __m128) -> __m128i {
    let x0 = _mm_castps_si128(v);
    let sign = _mm_and_si128(x0, _mm_set1_epi32(i32::MIN));
    let x = _mm_xor_si128(x0, sign);
    let big = _mm_cmpgt_epi32(x, _mm_set1_epi32(0x477f_ffff));
    let nan = _mm_cmpgt_epi32(x, _mm_set1_epi32(0x7f80_0000));
    let o_big = _mm_or_si128(
        _mm_and_si128(nan, _mm_set1_epi32(0x7e00)),
        _mm_andnot_si128(nan, _mm_set1_epi32(0x7c00)),
    );
    let small = _mm_cmplt_epi32(x, _mm_set1_epi32(0x3880_0000));
    let magic = _mm_set1_epi32(0x3f00_0000);
    let o_small = _mm_sub_epi32(
        _mm_castps_si128(_mm_add_ps(_mm_castsi128_ps(x), _mm_castsi128_ps(magic))),
        magic,
    );
    let odd = _mm_and_si128(_mm_srli_epi32::<13>(x), _mm_set1_epi32(1));
    #[expect(
        clippy::cast_possible_wrap,
        reason = "a bit pattern: (15 - 127) << 23, plus 0xfff"
    )]
    let rebias = _mm_set1_epi32(0xc800_0fff_u32 as i32);
    let o_norm = _mm_srli_epi32::<13>(_mm_add_epi32(_mm_add_epi32(x, rebias), odd));
    let o = _mm_or_si128(_mm_and_si128(big, o_big), _mm_andnot_si128(big, o_norm));
    let o = _mm_or_si128(_mm_and_si128(small, o_small), _mm_andnot_si128(small, o));
    _mm_or_si128(o, _mm_srli_epi32::<16>(sign))
}

/// The low 16 bits of each `u32` lane of `a` then `b`, as eight `u16`.
#[target_feature(enable = "ssse3")]
#[inline]
fn pack_lo16(a: __m128i, b: __m128i) -> __m128i {
    let m = _mm_setr_epi8(0, 1, 4, 5, 8, 9, 12, 13, -1, -1, -1, -1, -1, -1, -1, -1);
    _mm_unpacklo_epi64(_mm_shuffle_epi8(a, m), _mm_shuffle_epi8(b, m))
}

/// The tail of a 16-lane dot product: lanes stored, the rest added in the oracle's order, the
/// canonical reduction.
///
/// # Safety
/// `row` must be readable for `2 * x.len()` bytes.
unsafe fn finish_dot(acc: [f32; LANES], row: *const u8, x: &[f32], from: usize) -> f32 {
    let mut acc = acc;
    let t = num::f16_table();
    for (j, i) in (from..x.len()).enumerate() {
        // SAFETY: `i < x.len()`, so bytes `2i, 2i+1` are inside the row.
        let h = unsafe { u16::from_le_bytes([*row.add(2 * i), *row.add(2 * i + 1)]) };
        acc[j] += t[usize::from(h)] * x[i];
    }
    num::reduce16(acc)
}

#[target_feature(enable = "sse2")]
#[inline]
fn exp4(v: __m128) -> __m128 {
    let x = _mm_min_ps(_mm_max_ps(v, _mm_set1_ps(E::LO)), _mm_set1_ps(E::HI));
    let ni = _mm_cvtps_epi32(_mm_mul_ps(x, _mm_set1_ps(E::LOG2E)));
    let n = _mm_cvtepi32_ps(ni);
    let r = _mm_sub_ps(x, _mm_mul_ps(n, _mm_set1_ps(E::C1)));
    let r = _mm_sub_ps(r, _mm_mul_ps(n, _mm_set1_ps(E::C2)));
    let mut p = _mm_set1_ps(E::P[0]);
    for &c in &E::P[1..] {
        p = _mm_add_ps(_mm_mul_ps(p, r), _mm_set1_ps(c));
    }
    let y = _mm_mul_ps(p, _mm_mul_ps(r, r));
    let y = _mm_add_ps(y, r);
    let y = _mm_add_ps(y, _mm_set1_ps(1.0));
    let scale = _mm_slli_epi32::<23>(_mm_add_epi32(ni, _mm_set1_epi32(127)));
    _mm_mul_ps(y, _mm_castsi128_ps(scale))
}

#[target_feature(enable = "avx2,fma")]
#[inline]
fn exp8(v: __m256) -> __m256 {
    // Softmax is the only caller and feeds `x - max <= 0`, so the upper clamp (88) never acts:
    // dropped. `max(v, LO)` still maps a NaN to LO, as the oracle's `x.max(LO).min(HI)` does.
    let x = _mm256_max_ps(v, _mm256_set1_ps(E::LO));
    let n = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(_mm256_mul_ps(
        x,
        _mm256_set1_ps(E::LOG2E),
    ));
    // `n * C1` is exact (C1 has 9 significant bits, |n| <= 127), so the fused form rounds once,
    // exactly as `x - n * C1` does. (Not so for C2: that step stays a multiply then a subtract.)
    let r = _mm256_fnmadd_ps(n, _mm256_set1_ps(E::C1), x);
    let r = _mm256_sub_ps(r, _mm256_mul_ps(n, _mm256_set1_ps(E::C2)));
    let mut p = _mm256_set1_ps(E::P[0]);
    for &c in &E::P[1..] {
        p = _mm256_add_ps(_mm256_mul_ps(p, r), _mm256_set1_ps(c));
    }
    let y = _mm256_mul_ps(p, _mm256_mul_ps(r, r));
    let y = _mm256_add_ps(y, r);
    let y = _mm256_add_ps(y, _mm256_set1_ps(1.0));
    let scale = _mm256_slli_epi32::<23>(_mm256_add_epi32(
        _mm256_cvtps_epi32(n),
        _mm256_set1_epi32(127),
    ));
    _mm256_mul_ps(y, _mm256_castsi256_ps(scale))
}

// ---------------------------------------------------------------------------------------------
// I2_S GEMV: codes 0/1/2 times int8 activations by `pmaddubsw` (a pair is at most 2·2·128 =
// 512, or 768 for an invalid code 3; four pairs per 16-bit lane per block stay under 3,072),
// widened to i32 by `pmaddwd` (once a block in the SSSE3 twin, once a batch of blocks in the AVX2
// one, which also keeps half the codes at 4 times their value), then `Σ code·a − Σ a = Σ trit·a`.

/// # Safety
/// SSSE3; `codes.len() == y.len() * a.len() / 4`, `a.len() % 128 == 0`.
#[target_feature(enable = "ssse3")]
pub(super) unsafe fn gemv_ssse3(codes: &[u8], a: &[i8], a_sum: i32, y: &mut [i32]) {
    let cols = a.len();
    let rpc = cols / 4;
    let mask = _mm_set1_epi8(3);
    let ones = _mm_set1_epi16(1);
    for (r, out) in y.iter_mut().enumerate() {
        // SAFETY: row `r < y.len()` spans `rpc` bytes inside `codes`; block `b` reads bytes
        // `32b..32b+32` of it and activations `128b..128b+128`, all in bounds.
        unsafe {
            let row = codes.as_ptr().add(r * rpc);
            let mut acc = _mm_setzero_si128();
            for b in 0..cols / 128 {
                let c0 = _mm_loadu_si128(row.add(b * 32).cast());
                let c1 = _mm_loadu_si128(row.add(b * 32 + 16).cast());
                let ab = a.as_ptr().add(b * 128);
                let mut s = _mm_setzero_si128();
                macro_rules! group {
                    ($sh:literal, $g:literal) => {
                        let q0 = _mm_and_si128(_mm_srli_epi16::<$sh>(c0), mask);
                        let q1 = _mm_and_si128(_mm_srli_epi16::<$sh>(c1), mask);
                        s = _mm_add_epi16(
                            s,
                            _mm_maddubs_epi16(q0, _mm_loadu_si128(ab.add($g * 32).cast())),
                        );
                        s = _mm_add_epi16(
                            s,
                            _mm_maddubs_epi16(q1, _mm_loadu_si128(ab.add($g * 32 + 16).cast())),
                        );
                    };
                }
                group!(6, 0);
                group!(4, 1);
                group!(2, 2);
                group!(0, 3);
                acc = _mm_add_epi32(acc, _mm_madd_epi16(s, ones));
            }
            *out = hsum_epi32(acc) - a_sum;
        }
    }
}

/// Blocks [`gemv_avx2`] sums in i16 before widening. Its weight-4 lanes hold codes times 4 (0, 4
/// or 8; code 3 is refused at load): a block adds two pairs of at most 2 x 8 x 128, so eight stay
/// inside -32,768 (activations of -128) and 32,512 (of 127).
const GEMV_BATCH: usize = 8;

/// The codes are split from their byte by one shift a block, not three: with `t = c >> 4`,
/// `c & 3` and `t & 3` are two groups' codes, `c & 12` and `t & 12` the other two's times 4. Each
/// kind has its own i16 lanes; the second's are exact multiples of 4, divided once a batch. Eight
/// blocks a trip, so the widening and the loop's step are paid once for eight. Four rows' lanes
/// are added up together, as a GEMM tile's are.
///
/// # Safety
/// AVX2; `codes.len() == y.len() * a.len() / 4`, `a.len() % 128 == 0`, every code <= 2.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn gemv_avx2(codes: &[u8], a: &[i8], a_sum: i32, y: &mut [i32]) {
    let cols = a.len();
    let rpc = cols / 4;
    let blocks = cols / 128;
    let (m1, m4) = (_mm256_set1_epi8(3), _mm256_set1_epi8(12));
    let ones = _mm256_set1_epi16(1);
    // One row's eight i32 lanes.
    let lanes = |r: usize| {
        // SAFETY: as `gemv_ssse3`: every read is inside row `r` and the activations (`sum!`
        // takes blocks below `blocks` only).
        unsafe {
            let row = codes.as_ptr().add(r * rpc);
            macro_rules! sum {
                ($s1:ident, $s4:ident, $($b:expr),+) => {$(
                    let c = _mm256_loadu_si256(row.add($b * 32).cast());
                    let t = _mm256_srli_epi16::<4>(c);
                    let ab = a.as_ptr().add($b * 128);
                    sum!($s4 += t & m4, ab);
                    sum!($s1 += t & m1, ab.add(32));
                    sum!($s4 += c & m4, ab.add(64));
                    sum!($s1 += c & m1, ab.add(96));
                )+};
                ($s:ident += $c:ident & $m:ident, $a:expr) => {
                    let p = _mm256_maddubs_epi16(
                        _mm256_and_si256($c, $m),
                        _mm256_loadu_si256($a.cast()),
                    );
                    $s = _mm256_add_epi16($s, p);
                };
            }
            // A batch's two kinds of lanes, brought to one weight (at most 16,384) and widened.
            let widen = |s1: __m256i, s4: __m256i| {
                _mm256_madd_epi16(_mm256_add_epi16(s1, _mm256_srai_epi16::<2>(s4)), ones)
            };
            let mut acc = _mm256_setzero_si256();
            let mut b = 0;
            while b + GEMV_BATCH <= blocks {
                let (mut s1, mut s4) = (_mm256_setzero_si256(), _mm256_setzero_si256());
                sum!(s1, s4, b, b + 1, b + 2, b + 3, b + 4, b + 5, b + 6, b + 7);
                acc = _mm256_add_epi32(acc, widen(s1, s4));
                b += GEMV_BATCH;
            }
            if b < blocks {
                let (mut s1, mut s4) = (_mm256_setzero_si256(), _mm256_setzero_si256());
                if b + 4 <= blocks {
                    sum!(s1, s4, b, b + 1, b + 2, b + 3);
                    b += 4;
                }
                while b < blocks {
                    sum!(s1, s4, b);
                    b += 1;
                }
                acc = _mm256_add_epi32(acc, widen(s1, s4));
            }
            acc
        }
    };
    let a_sum = _mm_set1_epi32(a_sum);
    let mut r = 0;
    for out in y.chunks_mut(4) {
        let mut acc = [_mm256_setzero_si256(); 4];
        for acc in &mut acc[..out.len()] {
            *acc = lanes(r);
            r += 1;
        }
        let v = _mm_sub_epi32(_mm256_castsi256_si128(hsum_tile(acc)), a_sum);
        if let Ok(out) = <&mut [i32; 4]>::try_from(&mut *out) {
            // SAFETY: `out` is 16 writable bytes.
            unsafe { _mm_storeu_si128(out.as_mut_ptr().cast(), v) };
        } else {
            let mut four = [0i32; 4];
            // SAFETY: `four` is 16 writable bytes.
            unsafe { _mm_storeu_si128(four.as_mut_ptr().cast(), v) };
            out.copy_from_slice(&four[..out.len()]);
        }
    }
}

/// The i32 lanes' exact sum.
#[target_feature(enable = "sse2")]
fn lanes_i64(v: __m128i) -> i64 {
    let mut l = [0i32; 4];
    // SAFETY: `l` is 16 writable bytes.
    unsafe { _mm_storeu_si128(l.as_mut_ptr().cast(), v) };
    l.into_iter().map(i64::from).sum()
}

/// int8 x int16 mat-vec: the weights sign-extended to `i16`, `pmaddwd` (pairs into i32). Whether
/// the rows have a tail is asked once; a head's do not.
///
/// # Safety
/// SSSE3; `q.len() == y.len() * a.len()`, `a.len() <= I16_MAX_COLS`, `|a| <= I16_ACT_MAX`.
#[target_feature(enable = "ssse3")]
pub(super) unsafe fn i8i16_matvec_ssse3(q: &[i8], a: &[i16], y: &mut [i64]) {
    let n = a.len();
    let tail = !n.is_multiple_of(16);
    for (r, out) in y.iter_mut().enumerate() {
        let row = &q[r * n..(r + 1) * n];
        let mut acc = _mm_setzero_si128();
        for i in 0..n / 16 {
            // SAFETY: elements `16i..16i+16` of the row and of `a`.
            unsafe {
                let w = _mm_loadu_si128(row.as_ptr().add(16 * i).cast());
                let wl = _mm_srai_epi16::<8>(_mm_unpacklo_epi8(w, w));
                let wh = _mm_srai_epi16::<8>(_mm_unpackhi_epi8(w, w));
                let p = a.as_ptr().add(16 * i);
                let d0 = _mm_madd_epi16(wl, _mm_loadu_si128(p.cast()));
                let d1 = _mm_madd_epi16(wh, _mm_loadu_si128(p.add(8).cast()));
                acc = _mm_add_epi32(acc, _mm_add_epi32(d0, d1));
            }
        }
        *out = lanes_i64(acc);
        if tail {
            *out += super::i8i16_tail(row, a, n / 16 * 16);
        }
    }
}

/// # Safety
/// AVX2; as [`i8i16_matvec_ssse3`].
#[target_feature(enable = "avx2")]
pub(super) unsafe fn i8i16_matvec_avx2(q: &[i8], a: &[i16], y: &mut [i64]) {
    let n = a.len();
    let tail = !n.is_multiple_of(16);
    for (r, out) in y.iter_mut().enumerate() {
        let row = &q[r * n..(r + 1) * n];
        let mut acc = _mm256_setzero_si256();
        for i in 0..n / 16 {
            // SAFETY: elements `16i..16i+16` of the row and of `a`.
            unsafe {
                let w = _mm256_cvtepi8_epi16(_mm_loadu_si128(row.as_ptr().add(16 * i).cast()));
                let v = _mm256_loadu_si256(a.as_ptr().add(16 * i).cast());
                acc = _mm256_add_epi32(acc, _mm256_madd_epi16(w, v));
            }
        }
        *out =
            lanes_i64(_mm256_castsi256_si128(acc)) + lanes_i64(_mm256_extracti128_si256::<1>(acc));
        if tail {
            *out += super::i8i16_tail(row, a, n / 16 * 16);
        }
    }
}

/// `vpdpwssd` does the multiply, the pair sum and the accumulate; four chains.
///
/// # Safety
/// AVX2 + AVX-VNNI; as [`i8i16_matvec_ssse3`].
#[target_feature(enable = "avx2,avxvnni")]
pub(super) unsafe fn i8i16_matvec_vnni(q: &[i8], a: &[i16], y: &mut [i64]) {
    let n = a.len();
    let tail = !n.is_multiple_of(16);
    for (r, out) in y.iter_mut().enumerate() {
        let row = &q[r * n..(r + 1) * n];
        let mut acc = [_mm256_setzero_si256(); 4];
        for i in 0..n / 16 {
            // SAFETY: elements `16i..16i+16` of the row and of `a`.
            unsafe {
                let w = _mm256_cvtepi8_epi16(_mm_loadu_si128(row.as_ptr().add(16 * i).cast()));
                let v = _mm256_loadu_si256(a.as_ptr().add(16 * i).cast());
                acc[i % 4] = _mm256_dpwssd_avx_epi32(acc[i % 4], w, v);
            }
        }
        let mut sum = 0;
        for v in acc {
            sum += lanes_i64(_mm256_castsi256_si128(v));
            sum += lanes_i64(_mm256_extracti128_si256::<1>(v));
        }
        if tail {
            sum += super::i8i16_tail(row, a, n / 16 * 16);
        }
        *out = sum;
    }
}

// ---------------------------------------------------------------------------------------------
// I2_S GEMM (prefill): each 32-byte code block unpacked once, applied to a tile of `T` tokens
// held in `T` i32 accumulators. Codes are <= 2 (refused at load otherwise), so a block's four
// `pmaddubsw` sums stay under 4·512 = 2,048 per i16 lane before the `pmaddwd` widen.

/// The tokens after the last whole tile, as one tile of exactly that many (a product with that
/// constant width for each count listed; nothing for a count of 0): every code block is unpacked
/// once for all of them, not once a token.
macro_rules! tail_tile {
    ($left:expr, [$($t:literal)*], $tile:ident $args:tt) => {
        match $left {
            $($t => $tile::<$t> $args,)*
            _ => {}
        }
    };
}

/// AVX-VNNI GEMV: `vpdpbusd` (unsigned codes <= 2 times signed activations, four products summed
/// straight into each i32 lane, no saturating step) replaces `pmaddubsw` + `paddw` + `pmaddwd` +
/// `paddd`. No code is shifted into place: each of a byte's four codes is multiplied where it
/// lies, at 1, 4, 16 or 64 times its value, into an accumulator of its own, whose lanes (at most
/// 4 x 128 x 128 a block) are exact multiples of that weight, divided once a row.
///
/// # Safety
/// AVX2 + AVX-VNNI; shapes and codes as [`gemv_avx2`].
#[target_feature(enable = "avx2,avxvnni")]
pub(super) unsafe fn gemv_vnni(codes: &[u8], a: &[i8], a_sum: i32, y: &mut [i32]) {
    let cols = a.len();
    let rpc = cols / 4;
    // The groups in activation order: bits 7-6 (weight 64), 5-4, 3-2, 1-0.
    let masks = [
        _mm256_set1_epi8(-64),
        _mm256_set1_epi8(48),
        _mm256_set1_epi8(12),
        _mm256_set1_epi8(3),
    ];
    let total = |v: [__m256i; 4]| {
        let v = _mm256_add_epi32(
            _mm256_add_epi32(_mm256_srai_epi32::<6>(v[0]), _mm256_srai_epi32::<4>(v[1])),
            _mm256_add_epi32(_mm256_srai_epi32::<2>(v[2]), v[3]),
        );
        hsum_epi32(_mm_add_epi32(
            _mm256_castsi256_si128(v),
            _mm256_extracti128_si256::<1>(v),
        ))
    };
    // Rows in pairs: the four activation vectors of a block are loaded once for both rows.
    // Exact integers: any grouping is equal.
    let mut r = 0;
    while r + 2 <= y.len() {
        // SAFETY: rows `r` and `r + 1` span `rpc` bytes inside `codes`; block `b` reads their
        // bytes `32b..32b+32` and activations `128b..128b+128`.
        unsafe {
            let (r0, r1) = (
                codes.as_ptr().add(r * rpc),
                codes.as_ptr().add((r + 1) * rpc),
            );
            let mut acc0 = [_mm256_setzero_si256(); 4];
            let mut acc1 = [_mm256_setzero_si256(); 4];
            for b in 0..cols / 128 {
                let c0 = _mm256_loadu_si256(r0.add(b * 32).cast());
                let c1 = _mm256_loadu_si256(r1.add(b * 32).cast());
                let ab = a.as_ptr().add(b * 128);
                for g in 0..4 {
                    let v = _mm256_loadu_si256(ab.add(g * 32).cast());
                    let q0 = _mm256_and_si256(c0, masks[g]);
                    let q1 = _mm256_and_si256(c1, masks[g]);
                    acc0[g] = _mm256_dpbusd_avx_epi32(acc0[g], q0, v);
                    acc1[g] = _mm256_dpbusd_avx_epi32(acc1[g], q1, v);
                }
            }
            y[r] = total(acc0) - a_sum;
            y[r + 1] = total(acc1) - a_sum;
        }
        r += 2;
    }
    if r < y.len() {
        // SAFETY: as above, for the last row.
        unsafe {
            let row = codes.as_ptr().add(r * rpc);
            let mut acc = [_mm256_setzero_si256(); 4];
            for b in 0..cols / 128 {
                let c = _mm256_loadu_si256(row.add(b * 32).cast());
                let ab = a.as_ptr().add(b * 128);
                for g in 0..4 {
                    let v = _mm256_loadu_si256(ab.add(g * 32).cast());
                    acc[g] = _mm256_dpbusd_avx_epi32(acc[g], _mm256_and_si256(c, masks[g]), v);
                }
            }
            y[r] = total(acc) - a_sum;
        }
    }
}

/// Lane `t` is the sum of `acc[t]`'s eight, for `T <= 8` tokens (the other lanes 0): three
/// levels of pairwise adds shared by the tile, where a token at a time needs three shuffles and
/// three adds each. Wrapping `i32`, so any order gives the same.
#[target_feature(enable = "avx2")]
#[inline]
fn hsum_tile<const T: usize>(acc: [__m256i; T]) -> __m256i {
    let zero = _mm256_setzero_si256();
    let at = |t: usize| if t < T { acc[t] } else { zero };
    let pair = |t: usize| {
        if t < T {
            _mm256_hadd_epi32(at(t), at(t + 1))
        } else {
            zero
        }
    };
    // Four tokens' sums in each 128-bit half, a half a half of the accumulators.
    let low = _mm256_hadd_epi32(pair(0), pair(2));
    if T <= 4 {
        let s = _mm_add_epi32(
            _mm256_castsi256_si128(low),
            _mm256_extracti128_si256::<1>(low),
        );
        return _mm256_zextsi128_si256(s);
    }
    let high = _mm256_hadd_epi32(pair(4), pair(6));
    _mm256_add_epi32(
        _mm256_permute2x128_si256::<0x20>(low, high),
        _mm256_permute2x128_si256::<0x31>(low, high),
    )
}

/// `T <= 8` tokens' activation sums, the other lanes 0.
///
/// # Safety
/// AVX2; `sums` readable for `T` values.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn load_sums<const T: usize>(sums: *const i32) -> __m256i {
    let mut all = [0i32; 8];
    // SAFETY: `T <= 8` values from the caller's pointer, then 32 bytes of `all`.
    unsafe {
        std::ptr::copy_nonoverlapping(sums, all.as_mut_ptr(), T);
        _mm256_loadu_si256(all.as_ptr().cast())
    }
}

/// The first `T <= 8` lanes of `v` to `y`, and nothing past them (the next tile's or the next
/// row's results lie there).
///
/// # Safety
/// AVX2; `y` writable for `T` values.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn store_tile<const T: usize>(y: *mut i32, v: __m256i) {
    // SAFETY: 8, 4 or `T` values are written; the last from an array of 8.
    unsafe {
        if T == 8 {
            _mm256_storeu_si256(y.cast(), v);
        } else if T == 4 {
            _mm_storeu_si128(y.cast(), _mm256_castsi256_si128(v));
        } else {
            let mut all = [0i32; 8];
            _mm256_storeu_si256(all.as_mut_ptr().cast(), v);
            std::ptr::copy_nonoverlapping(all.as_ptr(), y, T);
        }
    }
}

/// # Safety
/// AVX2 + AVX-VNNI; as [`gemm_tile_ssse3`], and `sums` readable for `T` values.
#[target_feature(enable = "avx2,avxvnni")]
#[inline]
unsafe fn gemm_tile_vnni<const T: usize>(
    row: *const u8,
    a: *const i8,
    cols: usize,
    sums: *const i32,
    out: &mut [i32],
) {
    let mask = _mm256_set1_epi8(3);
    let mut acc = [_mm256_setzero_si256(); T];
    for b in 0..cols / 128 {
        // SAFETY: block `b` is inside the row and inside every token's activations.
        unsafe {
            let c = _mm256_loadu_si256(row.add(b * 32).cast());
            let q0 = _mm256_and_si256(_mm256_srli_epi16::<6>(c), mask);
            let q1 = _mm256_and_si256(_mm256_srli_epi16::<4>(c), mask);
            let q2 = _mm256_and_si256(_mm256_srli_epi16::<2>(c), mask);
            let q3 = _mm256_and_si256(c, mask);
            for (t, acc) in acc.iter_mut().enumerate() {
                let ab = a.add(t * cols + b * 128);
                let mut v = _mm256_dpbusd_avx_epi32(*acc, q0, _mm256_loadu_si256(ab.cast()));
                v = _mm256_dpbusd_avx_epi32(v, q1, _mm256_loadu_si256(ab.add(32).cast()));
                v = _mm256_dpbusd_avx_epi32(v, q2, _mm256_loadu_si256(ab.add(64).cast()));
                *acc = _mm256_dpbusd_avx_epi32(v, q3, _mm256_loadu_si256(ab.add(96).cast()));
            }
        }
    }
    assert!(out.len() >= T);
    // SAFETY: `T` values fit in `out`; the caller's `sums` hold `T`.
    unsafe {
        let v = _mm256_sub_epi32(hsum_tile(acc), load_sums::<T>(sums));
        store_tile::<T>(out.as_mut_ptr(), v);
    }
}

/// Two rows by `T` tokens: each activation load feeds two `vpdpbusd` (one a row) and each
/// unpacked code vector `T`, against one a load in the 1-row tile (V1: the 1-row tile is
/// load-bound). 2 x 4 holds 8 accumulators, 2 code and 2 unpacked vectors, one activation and
/// the mask in 16 `ymm`.
///
/// Runs down `pairs` pairs of rows: pair `p`'s two rows of tokens go to `y + 2pm` and
/// `y + (2p + 1)m`.
///
/// # Safety
/// AVX2 + AVX-VNNI; `codes` readable for `2 pairs` rows of `cols / 4` bytes, `a` for `T` tokens
/// of `cols`, `sums` for their activation sums; `y + rm .. y + rm + T` writable for every row `r`.
#[target_feature(enable = "avx2,avxvnni")]
unsafe fn gemm_tile_vnni_2r<const T: usize>(
    codes: *const u8,
    pairs: usize,
    a: *const i8,
    cols: usize,
    m: usize,
    sums: *const i32,
    y: *mut i32,
) {
    let mask = _mm256_set1_epi8(3);
    // SAFETY: the caller vouches for `T` sums.
    let sums = unsafe { load_sums::<T>(sums) };
    for p in 0..pairs {
        // SAFETY: both rows and both outputs are inside what the caller vouches for.
        let (r0, r1, o0, o1) = unsafe {
            let (r0, o0) = (codes.add(2 * p * (cols / 4)), y.add(2 * p * m));
            (r0, r0.add(cols / 4), o0, o0.add(m))
        };
        let mut acc0 = [_mm256_setzero_si256(); T];
        let mut acc1 = [_mm256_setzero_si256(); T];
        for b in 0..cols / 128 {
            // SAFETY: block `b` is inside both rows and inside every token's activations.
            unsafe {
                let c0 = _mm256_loadu_si256(r0.add(b * 32).cast());
                let c1 = _mm256_loadu_si256(r1.add(b * 32).cast());
                macro_rules! group {
                    ($sh:literal, $g:literal) => {
                        let q0 = _mm256_and_si256(_mm256_srli_epi16::<$sh>(c0), mask);
                        let q1 = _mm256_and_si256(_mm256_srli_epi16::<$sh>(c1), mask);
                        for t in 0..T {
                            let v = _mm256_loadu_si256(a.add(t * cols + b * 128 + $g * 32).cast());
                            acc0[t] = _mm256_dpbusd_avx_epi32(acc0[t], q0, v);
                            acc1[t] = _mm256_dpbusd_avx_epi32(acc1[t], q1, v);
                        }
                    };
                }
                group!(6, 0);
                group!(4, 1);
                group!(2, 2);
                group!(0, 3);
            }
        }
        // SAFETY: the caller's outputs hold `T` tokens a row.
        unsafe {
            store_tile::<T>(o0, _mm256_sub_epi32(hsum_tile(acc0), sums));
            store_tile::<T>(o1, _mm256_sub_epi32(hsum_tile(acc1), sums));
        }
    }
}

/// Tiles outside, rows inside, as [`gemm_avx2`]; the rows in pairs, an odd last row alone.
///
/// # Safety
/// AVX2 + AVX-VNNI; shapes as [`gemm_avx2`].
#[target_feature(enable = "avx2,avxvnni")]
pub(super) unsafe fn gemm_vnni(
    codes: &[u8],
    cols: usize,
    m: usize,
    a: &[i8],
    a_sums: &[i32],
    y: &mut [i32],
) {
    if y.is_empty() {
        return;
    }
    let rpc = cols / 4;
    let rows = y.len() / m;
    let pairs = rows / 2;
    let (cp, ap, sp, yp) = (codes.as_ptr(), a.as_ptr(), a_sums.as_ptr(), y.as_mut_ptr());
    // SAFETY: every pair of rows and every tile's tokens are inside the slices; tokens
    // `t..t + T`, `t + T <= m`, of rows below `2 * pairs` are what a tile writes.
    unsafe {
        let mut t = 0;
        while t + 4 <= m {
            gemm_tile_vnni_2r::<4>(cp, pairs, ap.add(t * cols), cols, m, sp.add(t), yp.add(t));
            t += 4;
        }
        let (at, st, yt) = (ap.add(t * cols), sp.add(t), yp.add(t));
        tail_tile!(m - t, [1 2 3], gemm_tile_vnni_2r(cp, pairs, at, cols, m, st, yt));
    }
    if rows % 2 == 1 {
        let yr = &mut y[(rows - 1) * m..];
        // SAFETY: the last row and every tile's tokens are inside the slices.
        unsafe {
            let row = cp.add((rows - 1) * rpc);
            let mut t = 0;
            while t + GEMM_TILE <= m {
                gemm_tile_vnni::<GEMM_TILE>(
                    row,
                    ap.add(t * cols),
                    cols,
                    sp.add(t),
                    &mut yr[t..t + GEMM_TILE],
                );
                t += GEMM_TILE;
            }
            let (at, st, yt) = (ap.add(t * cols), sp.add(t), &mut yr[t..]);
            tail_tile!(m - t, [1 2 3 4 5 6 7], gemm_tile_vnni(row, at, cols, st, yt));
        }
    }
}

/// Blocks an AVX2 / SSSE3 product sums in i16 before widening: with codes <= 2 a block adds at
/// most 4 x 512 = 2,048 to a lane, and 15 x 2,048 = 30,720 < 32,767.
const I16_BLOCKS: usize = 15;

/// Tokens a GEMM tile holds.
const GEMM_TILE: usize = 8;

/// `T` tokens down `rows` rows: row `r`'s go to `y + rm`.
///
/// # Safety
/// AVX2; `codes` readable for `rows` rows of `cols / 4` bytes, `a` for `T` tokens of `cols`, a
/// whole number of 128-weight blocks and at least one, `sums` for their activation sums;
/// `y + rm .. y + rm + T` writable for every row `r`.
#[target_feature(enable = "avx2")]
unsafe fn gemm_tile_avx2<const T: usize>(
    codes: *const u8,
    rows: usize,
    a: *const i8,
    cols: usize,
    m: usize,
    sums: *const i32,
    y: *mut i32,
) {
    let mask = _mm256_set1_epi8(3);
    let ones = _mm256_set1_epi16(1);
    // SAFETY: the caller vouches for `T` sums.
    let sums = unsafe { load_sums::<T>(sums) };
    let blocks = cols / 128;
    for r in 0..rows {
        // SAFETY: row `r` and its `T` outputs are inside what the caller vouches for.
        let (row, out) = unsafe { (codes.add(r * (cols / 4)), y.add(r * m)) };
        // Block `$b`'s four products a token, onto that token's i16 lanes; with `first`, begun
        // from the block's own first product instead of added to a zero.
        macro_rules! block {
            ($s:ident, $b:expr, $first:literal) => {
                // SAFETY: block `$b` is inside the row and inside every token's activations.
                unsafe {
                    let c = _mm256_loadu_si256(row.add($b * 32).cast());
                    let q0 = _mm256_and_si256(_mm256_srli_epi16::<6>(c), mask);
                    let q1 = _mm256_and_si256(_mm256_srli_epi16::<4>(c), mask);
                    let q2 = _mm256_and_si256(_mm256_srli_epi16::<2>(c), mask);
                    let q3 = _mm256_and_si256(c, mask);
                    for (t, s) in $s.iter_mut().enumerate() {
                        let ab = a.add(t * cols + $b * 128);
                        let p = _mm256_maddubs_epi16(q0, _mm256_loadu_si256(ab.cast()));
                        *s = if $first { p } else { _mm256_add_epi16(*s, p) };
                        for (g, q) in [(1, q1), (2, q2), (3, q3)] {
                            let v = _mm256_loadu_si256(ab.add(g * 32).cast());
                            *s = _mm256_add_epi16(*s, _mm256_maddubs_epi16(q, v));
                        }
                    }
                }
            };
        }
        // Up to I16_BLOCKS blocks summed in i16, then widened.
        macro_rules! batch {
            ($b0:expr) => {{
                let mut s = [_mm256_setzero_si256(); T];
                block!(s, $b0, true);
                for b in $b0 + 1..($b0 + I16_BLOCKS).min(blocks) {
                    block!(s, b, false);
                }
                for s in &mut s {
                    *s = _mm256_madd_epi16(*s, ones);
                }
                s
            }};
        }
        // `cols` is at least one block, so the first batch is never empty.
        let mut acc = batch!(0);
        let mut b0 = I16_BLOCKS;
        while b0 < blocks {
            for (acc, s) in acc.iter_mut().zip(batch!(b0)) {
                *acc = _mm256_add_epi32(*acc, s);
            }
            b0 += I16_BLOCKS;
        }
        // SAFETY: the caller's outputs hold `T` tokens a row.
        unsafe { store_tile::<T>(out, _mm256_sub_epi32(hsum_tile(acc), sums)) };
    }
}

/// Tiles outside, rows inside: a tile's tokens (20 KB at 2,560 columns) stay in the first cache
/// while it runs down the caller's rows (64 at a time, 40 KB of codes), and it is set up once for
/// all of them, not once a row.
///
/// # Safety
/// AVX2; `codes` whole rows of `cols / 4` bytes, `a` `m · cols`, `a_sums` `m`, `y` `rows · m`.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn gemm_avx2(
    codes: &[u8],
    cols: usize,
    m: usize,
    a: &[i8],
    a_sums: &[i32],
    y: &mut [i32],
) {
    if y.is_empty() || cols < 128 {
        return;
    }
    let rows = y.len() / m;
    let (cp, ap, sp, yp) = (codes.as_ptr(), a.as_ptr(), a_sums.as_ptr(), y.as_mut_ptr());
    // SAFETY: the rows and every tile's tokens are inside the slices (asserted by the caller);
    // a tile writes tokens `t..t + T`, `t + T <= m`, of each row.
    unsafe {
        let mut t = 0;
        while t + GEMM_TILE <= m {
            gemm_tile_avx2::<GEMM_TILE>(cp, rows, ap.add(t * cols), cols, m, sp.add(t), yp.add(t));
            t += GEMM_TILE;
        }
        let (at, st, yt) = (ap.add(t * cols), sp.add(t), yp.add(t));
        tail_tile!(m - t, [1 2 3 4 5 6 7], gemm_tile_avx2(cp, rows, at, cols, m, st, yt));
    }
}

/// # Safety
/// SSSE3; `row` readable for `cols / 4` bytes, `a` for `T` tokens of `cols`.
#[target_feature(enable = "ssse3")]
#[inline]
unsafe fn gemm_tile_ssse3<const T: usize>(
    row: *const u8,
    a: *const i8,
    cols: usize,
    out: &mut [i32],
) {
    let mask = _mm_set1_epi8(3);
    let ones = _mm_set1_epi16(1);
    let mut acc = [_mm_setzero_si128(); T];
    for b in 0..cols / 128 {
        // SAFETY: block `b` is inside the row and inside every token's activations.
        unsafe {
            let c0 = _mm_loadu_si128(row.add(b * 32).cast());
            let c1 = _mm_loadu_si128(row.add(b * 32 + 16).cast());
            let q = [
                _mm_and_si128(_mm_srli_epi16::<6>(c0), mask),
                _mm_and_si128(_mm_srli_epi16::<6>(c1), mask),
                _mm_and_si128(_mm_srli_epi16::<4>(c0), mask),
                _mm_and_si128(_mm_srli_epi16::<4>(c1), mask),
                _mm_and_si128(_mm_srli_epi16::<2>(c0), mask),
                _mm_and_si128(_mm_srli_epi16::<2>(c1), mask),
                _mm_and_si128(c0, mask),
                _mm_and_si128(c1, mask),
            ];
            for (t, acc) in acc.iter_mut().enumerate() {
                let ab = a.add(t * cols + b * 128);
                let mut s = _mm_setzero_si128();
                for (k, &qk) in q.iter().enumerate() {
                    s = _mm_add_epi16(
                        s,
                        _mm_maddubs_epi16(qk, _mm_loadu_si128(ab.add(16 * k).cast())),
                    );
                }
                *acc = _mm_add_epi32(*acc, _mm_madd_epi16(s, ones));
            }
        }
    }
    for (o, v) in out.iter_mut().zip(acc) {
        *o = hsum_epi32(v);
    }
}

/// # Safety
/// SSSE3; shapes as [`gemm_avx2`].
#[target_feature(enable = "ssse3")]
pub(super) unsafe fn gemm_ssse3(
    codes: &[u8],
    cols: usize,
    m: usize,
    a: &[i8],
    a_sums: &[i32],
    y: &mut [i32],
) {
    let rpc = cols / 4;
    for (r, yr) in y.chunks_exact_mut(m).enumerate() {
        // SAFETY: as `gemm_avx2`.
        unsafe {
            let row = codes.as_ptr().add(r * rpc);
            let mut t = 0;
            while t + GEMM_TILE <= m {
                gemm_tile_ssse3::<GEMM_TILE>(
                    row,
                    a.as_ptr().add(t * cols),
                    cols,
                    &mut yr[t..t + GEMM_TILE],
                );
                t += GEMM_TILE;
            }
            let (at, yt) = (a.as_ptr().add(t * cols), &mut yr[t..]);
            tail_tile!(m - t, [1 2 3 4 5 6 7], gemm_tile_ssse3(row, at, cols, yt));
        }
        for (o, &s) in yr.iter_mut().zip(a_sums) {
            *o -= s;
        }
    }
}

// ---------------------------------------------------------------------------------------------
// int8 x f32 mat-vec (the head screen) in the canonical 16-lane order.

/// Sixteen int8 at `p` sign-extended to four `f32x4` (SSE2: unpack with itself, shift down).
///
/// # Safety
/// `p` readable for 16 bytes.
#[target_feature(enable = "sse2")]
#[inline]
unsafe fn load16_i8_f32(p: *const i8) -> [__m128; 4] {
    // SAFETY: the caller guarantees 16 readable bytes.
    let v = unsafe { _mm_loadu_si128(p.cast()) };
    let lo16 = _mm_srai_epi16::<8>(_mm_unpacklo_epi8(v, v));
    let hi16 = _mm_srai_epi16::<8>(_mm_unpackhi_epi8(v, v));
    let w = |h: __m128i, low: bool| {
        let u = if low {
            _mm_unpacklo_epi16(h, h)
        } else {
            _mm_unpackhi_epi16(h, h)
        };
        _mm_cvtepi32_ps(_mm_srai_epi32::<16>(u))
    };
    [w(lo16, true), w(lo16, false), w(hi16, true), w(hi16, false)]
}

/// # Safety
/// SSSE3; `q.len() == out.len() * x.len()`.
#[target_feature(enable = "ssse3")]
pub(super) unsafe fn i8f_matvec_ssse3(q: &[i8], x: &[f32], out: &mut [f32]) {
    let n = x.len();
    let n16 = n / LANES;
    for (r, o) in out.iter_mut().enumerate() {
        let row = &q[r * n..(r + 1) * n];
        // SAFETY: chunk `i < n16` reads row bytes and `x` floats `16i..16i+16`.
        unsafe {
            let (mut a0, mut a1, mut a2, mut a3) = (
                _mm_setzero_ps(),
                _mm_setzero_ps(),
                _mm_setzero_ps(),
                _mm_setzero_ps(),
            );
            for i in 0..n16 {
                let [w0, w1, w2, w3] = load16_i8_f32(row.as_ptr().add(16 * i));
                let xp = x.as_ptr().add(16 * i);
                a0 = _mm_add_ps(a0, _mm_mul_ps(w0, _mm_loadu_ps(xp)));
                a1 = _mm_add_ps(a1, _mm_mul_ps(w1, _mm_loadu_ps(xp.add(4))));
                a2 = _mm_add_ps(a2, _mm_mul_ps(w2, _mm_loadu_ps(xp.add(8))));
                a3 = _mm_add_ps(a3, _mm_mul_ps(w3, _mm_loadu_ps(xp.add(12))));
            }
            if n.is_multiple_of(LANES) {
                *o = reduce4_canon(_mm_add_ps(_mm_add_ps(a0, a2), _mm_add_ps(a1, a3)));
            } else {
                let mut acc = [0f32; LANES];
                _mm_storeu_ps(acc.as_mut_ptr(), a0);
                _mm_storeu_ps(acc.as_mut_ptr().add(4), a1);
                _mm_storeu_ps(acc.as_mut_ptr().add(8), a2);
                _mm_storeu_ps(acc.as_mut_ptr().add(12), a3);
                *o = super::i8f_finish(acc, row, x, n16 * LANES);
            }
        }
    }
}

/// # Safety
/// AVX2; `q.len() == out.len() * x.len()`.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn i8f_matvec_avx2(q: &[i8], x: &[f32], out: &mut [f32]) {
    let n = x.len();
    let n16 = n / LANES;
    for (r, o) in out.iter_mut().enumerate() {
        let row = &q[r * n..(r + 1) * n];
        // SAFETY: chunk `i < n16` reads row bytes and `x` floats `16i..16i+16`.
        unsafe {
            let (mut lo, mut hi) = (_mm256_setzero_ps(), _mm256_setzero_ps());
            for i in 0..n16 {
                // Two 8-byte loads, each sign-extended straight from memory (a 16-byte load
                // then a byte shift made LLVM rebuild the high half with an extra broadcast).
                let p = row.as_ptr().add(16 * i);
                let w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(p.cast())));
                let w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(p.add(8).cast())));
                let xp = x.as_ptr().add(16 * i);
                lo = _mm256_add_ps(lo, _mm256_mul_ps(w0, _mm256_loadu_ps(xp)));
                hi = _mm256_add_ps(hi, _mm256_mul_ps(w1, _mm256_loadu_ps(xp.add(8))));
            }
            if n.is_multiple_of(LANES) {
                let v = _mm256_add_ps(lo, hi);
                *o = reduce4_canon(_mm_add_ps(
                    _mm256_castps256_ps128(v),
                    _mm256_extractf128_ps::<1>(v),
                ));
            } else {
                let mut acc = [0f32; LANES];
                _mm256_storeu_ps(acc.as_mut_ptr(), lo);
                _mm256_storeu_ps(acc.as_mut_ptr().add(8), hi);
                *o = super::i8f_finish(acc, row, x, n16 * LANES);
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// f16 matrix-vector in the canonical 16-lane order.

/// # Safety
/// SSSE3; rows `r < out.len()` at `base + r·row_bytes` readable for `2 * x.len()` bytes.
#[target_feature(enable = "ssse3")]
pub(super) unsafe fn f16_matvec_ssse3(
    base: *const u8,
    row_bytes: usize,
    x: &[f32],
    out: &mut [f32],
) {
    let n16 = x.len() / LANES;
    for (r, o) in out.iter_mut().enumerate() {
        // SAFETY: chunk `i < n16` reads bytes `32i..32i+32` of row `r` and `x[16i..16i+16]`.
        unsafe {
            let row = base.add(r * row_bytes);
            let (mut a0, mut a1, mut a2, mut a3) = (
                _mm_setzero_ps(),
                _mm_setzero_ps(),
                _mm_setzero_ps(),
                _mm_setzero_ps(),
            );
            for i in 0..n16 {
                let p = row.add(32 * i);
                let (h0, h1) = load8h(p);
                let (h2, h3) = load8h(p.add(16));
                let xp = x.as_ptr().add(16 * i);
                a0 = _mm_add_ps(a0, _mm_mul_ps(h0, _mm_loadu_ps(xp)));
                a1 = _mm_add_ps(a1, _mm_mul_ps(h1, _mm_loadu_ps(xp.add(4))));
                a2 = _mm_add_ps(a2, _mm_mul_ps(h2, _mm_loadu_ps(xp.add(8))));
                a3 = _mm_add_ps(a3, _mm_mul_ps(h3, _mm_loadu_ps(xp.add(12))));
            }
            if x.len().is_multiple_of(LANES) {
                *o = reduce4_canon(_mm_add_ps(_mm_add_ps(a0, a2), _mm_add_ps(a1, a3)));
            } else {
                let mut acc = [0f32; LANES];
                _mm_storeu_ps(acc.as_mut_ptr(), a0);
                _mm_storeu_ps(acc.as_mut_ptr().add(4), a1);
                _mm_storeu_ps(acc.as_mut_ptr().add(8), a2);
                _mm_storeu_ps(acc.as_mut_ptr().add(12), a3);
                *o = finish_dot(acc, row, x, n16 * LANES);
            }
        }
    }
}

/// # Safety
/// AVX2 + F16C; rows as [`f16_matvec_ssse3`].
#[target_feature(enable = "avx2,f16c")]
pub(super) unsafe fn f16_matvec_avx2(
    base: *const u8,
    row_bytes: usize,
    x: &[f32],
    out: &mut [f32],
) {
    let n16 = x.len() / LANES;
    for (r, o) in out.iter_mut().enumerate() {
        // SAFETY: as `f16_matvec_ssse3`.
        unsafe {
            let row = base.add(r * row_bytes);
            let (mut lo, mut hi) = (_mm256_setzero_ps(), _mm256_setzero_ps());
            for i in 0..n16 {
                let h = _mm256_loadu_si256(row.add(32 * i).cast());
                let xp = x.as_ptr().add(16 * i);
                lo = _mm256_add_ps(
                    lo,
                    _mm256_mul_ps(
                        _mm256_cvtph_ps(_mm256_castsi256_si128(h)),
                        _mm256_loadu_ps(xp),
                    ),
                );
                hi = _mm256_add_ps(
                    hi,
                    _mm256_mul_ps(
                        _mm256_cvtph_ps(_mm256_extracti128_si256::<1>(h)),
                        _mm256_loadu_ps(xp.add(8)),
                    ),
                );
            }
            if x.len().is_multiple_of(LANES) {
                let v = _mm256_add_ps(lo, hi);
                *o = reduce4_canon(_mm_add_ps(
                    _mm256_castps256_ps128(v),
                    _mm256_extractf128_ps::<1>(v),
                ));
            } else {
                let mut acc = [0f32; LANES];
                _mm256_storeu_ps(acc.as_mut_ptr(), lo);
                _mm256_storeu_ps(acc.as_mut_ptr().add(8), hi);
                *o = finish_dot(acc, row, x, n16 * LANES);
            }
        }
    }
}

/// Four heads' scores against one KV head: each K row's 16-element chunk is widened once and
/// multiplied into all four heads' own accumulators (each head's lanes in the canonical order),
/// then each head reduced canonically.
///
/// # Safety
/// AVX2 + F16C; `len % 16 == 0`; rows `t < n` at `base + t·stride` readable for `len` values;
/// `x` four heads of `len`; `out[j·out_stride + t]` in bounds for `j < 4`, `t < n`.
#[target_feature(enable = "avx2,f16c")]
pub(super) unsafe fn f16_matvec_group4_avx2(
    base: *const u16,
    stride: usize,
    len: usize,
    x: &[f32],
    n: usize,
    out: &mut [f32],
    out_stride: usize,
) {
    for t in 0..n {
        // SAFETY: chunk `i < len/16` of row `t` and of each head's query are in bounds.
        unsafe {
            let row = base.add(t * stride).cast::<u8>();
            let mut lo = [_mm256_setzero_ps(); 4];
            let mut hi = [_mm256_setzero_ps(); 4];
            for i in 0..len / LANES {
                let h = _mm256_loadu_si256(row.add(32 * i).cast());
                let k0 = _mm256_cvtph_ps(_mm256_castsi256_si128(h));
                let k1 = _mm256_cvtph_ps(_mm256_extracti128_si256::<1>(h));
                for j in 0..4 {
                    let xp = x.as_ptr().add(j * len + 16 * i);
                    lo[j] = _mm256_add_ps(lo[j], _mm256_mul_ps(k0, _mm256_loadu_ps(xp)));
                    hi[j] = _mm256_add_ps(hi[j], _mm256_mul_ps(k1, _mm256_loadu_ps(xp.add(8))));
                }
            }
            for j in 0..4 {
                let v = _mm256_add_ps(lo[j], hi[j]);
                out[j * out_stride + t] = reduce4_canon(_mm_add_ps(
                    _mm256_castps256_ps128(v),
                    _mm256_extractf128_ps::<1>(v),
                ));
            }
        }
    }
}

/// Four heads' value sums over one KV head: each V row's 16-element slice is widened once and
/// accumulated into all four heads (each element's sum in `t` order, as the per-head kernel).
///
/// # Safety
/// AVX2 + F16C; `len % 16 == 0`; rows `t < n` at `base + t·stride` readable for `len` values;
/// `p[j·p_stride + t]` in bounds; `out` four heads of `len`.
#[target_feature(enable = "avx2,f16c")]
pub(super) unsafe fn weighted_sum_group4_avx2(
    p: &[f32],
    p_stride: usize,
    n: usize,
    base: *const u16,
    stride: usize,
    out: &mut [f32],
    len: usize,
) {
    for blk in 0..len / 16 {
        // SAFETY: values `16·blk..16·blk+16` of each row and of each head's output are in bounds.
        unsafe {
            let mut lo = [_mm256_setzero_ps(); 4];
            let mut hi = [_mm256_setzero_ps(); 4];
            for t in 0..n {
                let h = _mm256_loadu_si256(base.add(t * stride + 16 * blk).cast());
                let v0 = _mm256_cvtph_ps(_mm256_castsi256_si128(h));
                let v1 = _mm256_cvtph_ps(_mm256_extracti128_si256::<1>(h));
                for j in 0..4 {
                    let pv = _mm256_set1_ps(*p.get_unchecked(j * p_stride + t));
                    lo[j] = _mm256_add_ps(lo[j], _mm256_mul_ps(pv, v0));
                    hi[j] = _mm256_add_ps(hi[j], _mm256_mul_ps(pv, v1));
                }
            }
            for j in 0..4 {
                let o = out.as_mut_ptr().add(j * len + 16 * blk);
                _mm256_storeu_ps(o, lo[j]);
                _mm256_storeu_ps(o.add(8), hi[j]);
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Attention values: out[d] = Σ_t p[t]·v_t[d], lanes across d, t sequential per lane.

fn weighted_tail(p: &[f32], base: *const u16, stride: usize, out: &mut [f32], from: usize) {
    let t16 = num::f16_table();
    for (d, o) in out.iter_mut().enumerate().skip(from) {
        let mut acc = 0f32;
        for (t, &pt) in p.iter().enumerate() {
            // SAFETY: the entry point asserted every row `t` spans `out.len()` values.
            acc += pt * t16[usize::from(unsafe { *base.add(t * stride + d) })];
        }
        *o = acc;
    }
}

/// # Safety
/// SSSE3; rows `t < p.len()` at `base + t·stride` readable for `out.len()` values.
#[target_feature(enable = "ssse3")]
pub(super) unsafe fn weighted_sum_ssse3(
    p: &[f32],
    base: *const u16,
    stride: usize,
    out: &mut [f32],
) {
    let n16 = out.len() / 16;
    for blk in 0..n16 {
        // SAFETY: values `16·blk..16·blk+16` of each row are inside it; `out` likewise.
        unsafe {
            let (mut a0, mut a1, mut a2, mut a3) = (
                _mm_setzero_ps(),
                _mm_setzero_ps(),
                _mm_setzero_ps(),
                _mm_setzero_ps(),
            );
            for (t, &pt) in p.iter().enumerate() {
                let q = base.add(t * stride + 16 * blk).cast::<u8>();
                let pv = _mm_set1_ps(pt);
                let (h0, h1) = load8h(q);
                let (h2, h3) = load8h(q.add(16));
                a0 = _mm_add_ps(a0, _mm_mul_ps(pv, h0));
                a1 = _mm_add_ps(a1, _mm_mul_ps(pv, h1));
                a2 = _mm_add_ps(a2, _mm_mul_ps(pv, h2));
                a3 = _mm_add_ps(a3, _mm_mul_ps(pv, h3));
            }
            let o = out.as_mut_ptr().add(16 * blk);
            _mm_storeu_ps(o, a0);
            _mm_storeu_ps(o.add(4), a1);
            _mm_storeu_ps(o.add(8), a2);
            _mm_storeu_ps(o.add(12), a3);
        }
    }
    weighted_tail(p, base, stride, out, n16 * 16);
}

/// # Safety
/// AVX2 + F16C; rows as [`weighted_sum_ssse3`].
#[target_feature(enable = "avx2,f16c")]
pub(super) unsafe fn weighted_sum_avx2(
    p: &[f32],
    base: *const u16,
    stride: usize,
    out: &mut [f32],
) {
    let n32 = out.len() / 32;
    for blk in 0..n32 {
        // SAFETY: values `32·blk..32·blk+32` of each row are inside it; `out` likewise.
        unsafe {
            let (mut a0, mut a1, mut a2, mut a3) = (
                _mm256_setzero_ps(),
                _mm256_setzero_ps(),
                _mm256_setzero_ps(),
                _mm256_setzero_ps(),
            );
            for (t, &pt) in p.iter().enumerate() {
                let q = base.add(t * stride + 32 * blk);
                let pv = _mm256_set1_ps(pt);
                let h01 = _mm256_loadu_si256(q.cast());
                let h23 = _mm256_loadu_si256(q.add(16).cast());
                a0 = _mm256_add_ps(
                    a0,
                    _mm256_mul_ps(pv, _mm256_cvtph_ps(_mm256_castsi256_si128(h01))),
                );
                a1 = _mm256_add_ps(
                    a1,
                    _mm256_mul_ps(pv, _mm256_cvtph_ps(_mm256_extracti128_si256::<1>(h01))),
                );
                a2 = _mm256_add_ps(
                    a2,
                    _mm256_mul_ps(pv, _mm256_cvtph_ps(_mm256_castsi256_si128(h23))),
                );
                a3 = _mm256_add_ps(
                    a3,
                    _mm256_mul_ps(pv, _mm256_cvtph_ps(_mm256_extracti128_si256::<1>(h23))),
                );
            }
            let o = out.as_mut_ptr().add(32 * blk);
            _mm256_storeu_ps(o, a0);
            _mm256_storeu_ps(o.add(8), a1);
            _mm256_storeu_ps(o.add(16), a2);
            _mm256_storeu_ps(o.add(24), a3);
        }
    }
    weighted_tail(p, base, stride, out, n32 * 32);
}

// ---------------------------------------------------------------------------------------------
// Activation quantisation.

/// # Safety
/// SSSE3; equal lengths.
#[target_feature(enable = "ssse3")]
pub(super) unsafe fn act_quant_ssse3(x: &[f32], out: &mut [i8]) -> (f32, i32) {
    let n = x.len();
    let abs = _mm_castsi128_ps(_mm_set1_epi32(0x7fff_ffff));
    let mut m = _mm_setzero_ps();
    for i in 0..n / 4 {
        // SAFETY: `4i + 4 <= n`. `max(v, m)` returns `m` for a NaN `v`, as the oracle's fold.
        m = _mm_max_ps(
            _mm_and_ps(unsafe { _mm_loadu_ps(x.as_ptr().add(4 * i)) }, abs),
            m,
        );
    }
    let mut lanes = [0f32; 4];
    // SAFETY: four floats into a four-float array.
    unsafe { _mm_storeu_ps(lanes.as_mut_ptr(), m) };
    let amax = lanes
        .iter()
        .chain(x[n / 4 * 4..].iter())
        .fold(0f32, |a, v| a.max(v.abs()));
    let s = act_scale(amax);
    let sv = _mm_set1_ps(s);
    let q = |v: __m128| {
        let v = _mm_mul_ps(v, sv);
        let v = _mm_and_ps(v, _mm_cmpord_ps(v, v));
        // No clamp: |x·s| <= 127·(1 + 2u) because s = 127 / max|x| (or |x| < 1e-5 under the
        // floor), so the round-to-nearest-even conversion lands in -127..=127 and the clamp the
        // oracle applies never acts. A NaN is zeroed first (the oracle maps it to 0).
        _mm_cvtps_epi32(v)
    };
    // The codes' sum rides along: the i32 lanes are already in -128..=127, so the saturating
    // packs store exactly them.
    let mut acc = _mm_setzero_si128();
    for i in 0..n / 16 {
        // SAFETY: `16i + 16 <= n` for both slices.
        unsafe {
            let p = x.as_ptr().add(16 * i);
            let (q0, q1) = (q(_mm_loadu_ps(p)), q(_mm_loadu_ps(p.add(4))));
            let (q2, q3) = (q(_mm_loadu_ps(p.add(8))), q(_mm_loadu_ps(p.add(12))));
            acc = _mm_add_epi32(
                acc,
                _mm_add_epi32(_mm_add_epi32(q0, q1), _mm_add_epi32(q2, q3)),
            );
            let a = _mm_packs_epi32(q0, q1);
            let b = _mm_packs_epi32(q2, q3);
            _mm_storeu_si128(out.as_mut_ptr().add(16 * i).cast(), _mm_packs_epi16(a, b));
        }
    }
    let mut sum = hsum_epi32(acc);
    for i in n / 16 * 16..n {
        out[i] = quant_one(x[i], s);
        sum += i32::from(out[i]);
    }
    (s, sum)
}

/// # Safety
/// AVX2; equal lengths.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn act_quant_avx2(x: &[f32], out: &mut [i8]) -> (f32, i32) {
    let n = x.len();
    let abs = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff));
    let mut m = _mm256_setzero_ps();
    for i in 0..n / 8 {
        // SAFETY: `8i + 8 <= n`.
        m = _mm256_max_ps(
            _mm256_and_ps(unsafe { _mm256_loadu_ps(x.as_ptr().add(8 * i)) }, abs),
            m,
        );
    }
    let mut lanes = [0f32; 8];
    // SAFETY: eight floats into an eight-float array.
    unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), m) };
    let amax = lanes
        .iter()
        .chain(x[n / 8 * 8..].iter())
        .fold(0f32, |a, v| a.max(v.abs()));
    let s = act_scale(amax);
    let sv = _mm256_set1_ps(s);
    let q = |v: __m256| {
        let v = _mm256_mul_ps(v, sv);
        let v = _mm256_and_ps(v, _mm256_cmp_ps::<_CMP_ORD_Q>(v, v));
        // No clamp: |x·s| <= 127·(1 + 2u) because s = 127 / max|x| (or |x| < 1e-5 under the
        // floor), so the round-to-nearest-even conversion lands in -127..=127 and the clamp the
        // oracle applies never acts. A NaN is zeroed first (the oracle maps it to 0).
        // `cvtps2dq` rounds to nearest even itself (MXCSR default), so no separate round.
        _mm256_cvtps_epi32(v)
    };
    let order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    // The codes' sum rides along: the i32 lanes are already in -128..=127, so the saturating
    // packs store exactly them.
    let mut acc = _mm256_setzero_si256();
    for i in 0..n / 32 {
        // SAFETY: `32i + 32 <= n` for both slices.
        unsafe {
            let p = x.as_ptr().add(32 * i);
            let (q0, q1) = (q(_mm256_loadu_ps(p)), q(_mm256_loadu_ps(p.add(8))));
            let (q2, q3) = (q(_mm256_loadu_ps(p.add(16))), q(_mm256_loadu_ps(p.add(24))));
            acc = _mm256_add_epi32(
                acc,
                _mm256_add_epi32(_mm256_add_epi32(q0, q1), _mm256_add_epi32(q2, q3)),
            );
            let a = _mm256_packs_epi32(q0, q1);
            let b = _mm256_packs_epi32(q2, q3);
            // The packs work within 128-bit lanes; this puts the 4-byte groups back in order.
            let v = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(a, b), order);
            _mm256_storeu_si256(out.as_mut_ptr().add(32 * i).cast(), v);
        }
    }
    let mut sum = hsum_epi32(_mm_add_epi32(
        _mm256_castsi256_si128(acc),
        _mm256_extracti128_si256::<1>(acc),
    ));
    for i in n / 32 * 32..n {
        out[i] = quant_one(x[i], s);
        sum += i32::from(out[i]);
    }
    (s, sum)
}

// ---------------------------------------------------------------------------------------------
// RMS norm and softmax: f64 sums in the canonical 4-lane order.

/// # Safety
/// SSSE3; equal lengths.
#[target_feature(enable = "ssse3")]
pub(super) unsafe fn rms_norm_ssse3(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len();
    let (mut a01, mut a23) = (_mm_setzero_pd(), _mm_setzero_pd());
    for i in 0..n / 4 {
        // SAFETY: `4i + 4 <= n`.
        let v = unsafe { _mm_loadu_ps(x.as_ptr().add(4 * i)) };
        let (lo, hi) = (_mm_cvtps_pd(v), _mm_cvtps_pd(_mm_movehl_ps(v, v)));
        a01 = _mm_add_pd(a01, _mm_mul_pd(lo, lo));
        a23 = _mm_add_pd(a23, _mm_mul_pd(hi, hi));
    }
    let mut acc = [0f64; 4];
    // SAFETY: two doubles into each half of a four-double array.
    unsafe {
        _mm_storeu_pd(acc.as_mut_ptr(), a01);
        _mm_storeu_pd(acc.as_mut_ptr().add(2), a23);
    }
    for (j, &v) in x[n / 4 * 4..].iter().enumerate() {
        acc[j] += f64::from(v) * f64::from(v);
    }
    let sv = _mm_set1_ps(num::rms_scale(num::reduce4_f64(acc), n, eps));
    for i in 0..n / 4 {
        // SAFETY: `4i + 4 <= n` for all three slices.
        unsafe {
            let v = _mm_mul_ps(
                _mm_mul_ps(_mm_loadu_ps(x.as_ptr().add(4 * i)), sv),
                _mm_loadu_ps(w.as_ptr().add(4 * i)),
            );
            _mm_storeu_ps(out.as_mut_ptr().add(4 * i), v);
        }
    }
    let s = _mm_cvtss_f32(sv);
    for i in n / 4 * 4..n {
        out[i] = (x[i] * s) * w[i];
    }
}

/// # Safety
/// AVX2 + FMA; equal lengths.
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn rms_norm_avx2(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len();
    let mut a = _mm256_setzero_pd();
    for i in 0..n / 4 {
        // SAFETY: `4i + 4 <= n`.
        let v = _mm256_cvtps_pd(unsafe { _mm_loadu_ps(x.as_ptr().add(4 * i)) });
        // f32 squared is exact in f64 (48 of 53 bits), so the fused multiply-add rounds exactly as
        // `acc + v * v` (the oracle's order and bits).
        a = _mm256_fmadd_pd(v, v, a);
    }
    let mut acc = [0f64; 4];
    // SAFETY: four doubles into a four-double array.
    unsafe { _mm256_storeu_pd(acc.as_mut_ptr(), a) };
    for (j, &v) in x[n / 4 * 4..].iter().enumerate() {
        acc[j] += f64::from(v) * f64::from(v);
    }
    let s = num::rms_scale(num::reduce4_f64(acc), n, eps);
    let sv = _mm256_set1_ps(s);
    for i in 0..n / 8 {
        // SAFETY: `8i + 8 <= n` for all three slices.
        unsafe {
            let v = _mm256_mul_ps(
                _mm256_mul_ps(_mm256_loadu_ps(x.as_ptr().add(8 * i)), sv),
                _mm256_loadu_ps(w.as_ptr().add(8 * i)),
            );
            _mm256_storeu_ps(out.as_mut_ptr().add(8 * i), v);
        }
    }
    for i in n / 8 * 8..n {
        out[i] = (x[i] * s) * w[i];
    }
}

fn hmax_tail(lanes: &[f32], rest: &[f32]) -> f32 {
    lanes
        .iter()
        .chain(rest)
        .copied()
        .fold(f32::NEG_INFINITY, f32::max)
}

/// # Safety
/// SSSE3.
#[target_feature(enable = "ssse3")]
pub(super) unsafe fn softmax_ssse3(x: &mut [f32], scale: f32) {
    let n = x.len();
    let sc = _mm_set1_ps(scale);
    let mut m = _mm_set1_ps(f32::NEG_INFINITY);
    for i in 0..n / 4 {
        // SAFETY: `4i + 4 <= n`.
        unsafe {
            let p = x.as_mut_ptr().add(4 * i);
            let v = _mm_mul_ps(_mm_loadu_ps(p), sc);
            _mm_storeu_ps(p, v);
            m = _mm_max_ps(v, m);
        }
    }
    for v in &mut x[n / 4 * 4..] {
        *v *= scale;
    }
    let mut lanes = [0f32; 4];
    // SAFETY: four floats into a four-float array.
    unsafe { _mm_storeu_ps(lanes.as_mut_ptr(), m) };
    let max = hmax_tail(&lanes, &x[n / 4 * 4..]);
    let mv = _mm_set1_ps(max);
    let (mut a01, mut a23) = (_mm_setzero_pd(), _mm_setzero_pd());
    for i in 0..n / 4 {
        // SAFETY: `4i + 4 <= n`.
        unsafe {
            let p = x.as_mut_ptr().add(4 * i);
            let e = exp4(_mm_sub_ps(_mm_loadu_ps(p), mv));
            _mm_storeu_ps(p, e);
            a01 = _mm_add_pd(a01, _mm_cvtps_pd(e));
            a23 = _mm_add_pd(a23, _mm_cvtps_pd(_mm_movehl_ps(e, e)));
        }
    }
    let mut acc = [0f64; 4];
    // SAFETY: two doubles into each half of a four-double array.
    unsafe {
        _mm_storeu_pd(acc.as_mut_ptr(), a01);
        _mm_storeu_pd(acc.as_mut_ptr().add(2), a23);
    }
    for (j, v) in x[n / 4 * 4..].iter_mut().enumerate() {
        *v = num::exp_canon(*v - max);
        acc[j] += f64::from(*v);
    }
    #[expect(
        clippy::cast_possible_truncation,
        reason = "the oracle scales by an f32"
    )]
    let inv = (1.0 / num::reduce4_f64(acc)) as f32;
    let iv = _mm_set1_ps(inv);
    for i in 0..n / 4 {
        // SAFETY: `4i + 4 <= n`.
        unsafe {
            let p = x.as_mut_ptr().add(4 * i);
            _mm_storeu_ps(p, _mm_mul_ps(_mm_loadu_ps(p), iv));
        }
    }
    for v in &mut x[n / 4 * 4..] {
        *v *= inv;
    }
}

/// # Safety
/// AVX2 + FMA.
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn softmax_avx2(x: &mut [f32], scale: f32) {
    let n = x.len();
    let sc = _mm256_set1_ps(scale);
    let mut m = _mm256_set1_ps(f32::NEG_INFINITY);
    for i in 0..n / 8 {
        // SAFETY: `8i + 8 <= n`.
        unsafe {
            let p = x.as_mut_ptr().add(8 * i);
            let v = _mm256_mul_ps(_mm256_loadu_ps(p), sc);
            _mm256_storeu_ps(p, v);
            m = _mm256_max_ps(v, m);
        }
    }
    for v in &mut x[n / 8 * 8..] {
        *v *= scale;
    }
    let mut lanes = [0f32; 8];
    // SAFETY: eight floats into an eight-float array.
    unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), m) };
    let max = hmax_tail(&lanes, &x[n / 8 * 8..]);
    let mv = _mm256_set1_ps(max);
    let mut a = _mm256_setzero_pd();
    for i in 0..n / 8 {
        // SAFETY: `8i + 8 <= n`.
        unsafe {
            let p = x.as_mut_ptr().add(8 * i);
            let e = exp8(_mm256_sub_ps(_mm256_loadu_ps(p), mv));
            _mm256_storeu_ps(p, e);
            // Elements 8i..8i+4 then 8i+4..8i+8 into lanes 0..4: each lane's sequence is the
            // oracle's.
            a = _mm256_add_pd(a, _mm256_cvtps_pd(_mm256_castps256_ps128(e)));
            a = _mm256_add_pd(a, _mm256_cvtps_pd(_mm256_extractf128_ps::<1>(e)));
        }
    }
    let mut acc = [0f64; 4];
    // SAFETY: four doubles into a four-double array.
    unsafe { _mm256_storeu_pd(acc.as_mut_ptr(), a) };
    for (j, v) in x[n / 8 * 8..].iter_mut().enumerate() {
        *v = num::exp_canon(*v - max);
        acc[j % 4] += f64::from(*v);
    }
    #[expect(
        clippy::cast_possible_truncation,
        reason = "the oracle scales by an f32"
    )]
    let inv = (1.0 / num::reduce4_f64(acc)) as f32;
    let iv = _mm256_set1_ps(inv);
    for i in 0..n / 8 {
        // SAFETY: `8i + 8 <= n`.
        unsafe {
            let p = x.as_mut_ptr().add(8 * i);
            _mm256_storeu_ps(p, _mm256_mul_ps(_mm256_loadu_ps(p), iv));
        }
    }
    for v in &mut x[n / 8 * 8..] {
        *v *= inv;
    }
}

// ---------------------------------------------------------------------------------------------
// f16 conversions.

/// # Safety
/// SSSE3; `src.len() == 2 * dst.len()`.
#[target_feature(enable = "ssse3")]
pub(super) unsafe fn h2f_ssse3(src: &[u8], dst: &mut [f32]) {
    let n = dst.len();
    for i in 0..n / 8 {
        // SAFETY: bytes `16i..16i+16` and floats `8i..8i+8` are in bounds.
        unsafe {
            let (a, b) = load8h(src.as_ptr().add(16 * i));
            _mm_storeu_ps(dst.as_mut_ptr().add(8 * i), a);
            _mm_storeu_ps(dst.as_mut_ptr().add(8 * i + 4), b);
        }
    }
    let t = num::f16_table();
    for i in n / 8 * 8..n {
        dst[i] = t[usize::from(u16::from_le_bytes([src[2 * i], src[2 * i + 1]]))];
    }
}

/// Whether no 2-bit code in `codes` is 3 (both its bits set): `c & c >> 1` leaves that at each
/// code's low bit; the shift's strays from the byte above land on high bits, masked off once at
/// the end. Four vectors a trip, no exit inside: a loaded model's codes are nearly always good.
///
/// # Safety
/// AVX2.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn codes_valid_avx2(codes: &[u8]) -> bool {
    let (chunks, tail) = codes.as_chunks::<128>();
    let mut bad = _mm256_setzero_si256();
    for c in chunks {
        let pairs = |i: usize| {
            // SAFETY: bytes `32i..32i+32` of a 128-byte chunk, `i < 4`.
            let v = unsafe { _mm256_loadu_si256(c.as_ptr().add(32 * i).cast()) };
            _mm256_and_si256(v, _mm256_srli_epi16::<1>(v))
        };
        let (a, b) = (
            _mm256_or_si256(pairs(0), pairs(1)),
            _mm256_or_si256(pairs(2), pairs(3)),
        );
        bad = _mm256_or_si256(bad, _mm256_or_si256(a, b));
    }
    _mm256_testz_si256(bad, _mm256_set1_epi8(0x55)) == 1
        && rusty_ternary::i2s::check_codes(tail).is_ok()
}

/// # Safety
/// AVX2 + F16C; `src.len() == 2 * dst.len()`.
#[target_feature(enable = "avx2,f16c")]
pub(super) unsafe fn h2f_avx2(src: &[u8], dst: &mut [f32]) {
    let n = dst.len();
    for i in 0..n / 8 {
        // SAFETY: bytes `16i..16i+16` and floats `8i..8i+8` are in bounds.
        unsafe {
            let h = _mm_loadu_si128(src.as_ptr().add(16 * i).cast());
            _mm256_storeu_ps(dst.as_mut_ptr().add(8 * i), _mm256_cvtph_ps(h));
        }
    }
    let t = num::f16_table();
    for i in n / 8 * 8..n {
        dst[i] = t[usize::from(u16::from_le_bytes([src[2 * i], src[2 * i + 1]]))];
    }
}

/// # Safety
/// SSSE3; equal lengths.
#[target_feature(enable = "ssse3")]
pub(super) unsafe fn f2h_ssse3(src: &[f32], dst: &mut [u16]) {
    let n = src.len();
    for i in 0..n / 8 {
        // SAFETY: floats `8i..8i+8` and halves `8i..8i+8` are in bounds.
        unsafe {
            let p = src.as_ptr().add(8 * i);
            let v = pack_lo16(f2h4(_mm_loadu_ps(p)), f2h4(_mm_loadu_ps(p.add(4))));
            _mm_storeu_si128(dst.as_mut_ptr().add(8 * i).cast(), v);
        }
    }
    for i in n / 8 * 8..n {
        dst[i] = num::to_f16_bits(src[i]);
    }
}

/// # Safety
/// AVX2 + F16C; equal lengths.
#[target_feature(enable = "avx2,f16c")]
pub(super) unsafe fn f2h_avx2(src: &[f32], dst: &mut [u16]) {
    let n = src.len();
    for i in 0..n / 8 {
        // SAFETY: floats `8i..8i+8` and halves `8i..8i+8` are in bounds.
        unsafe {
            let h = _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(_mm256_loadu_ps(
                src.as_ptr().add(8 * i),
            ));
            _mm_storeu_si128(dst.as_mut_ptr().add(8 * i).cast(), h);
        }
    }
    for i in n / 8 * 8..n {
        dst[i] = num::to_f16_bits(src[i]);
    }
}

/// # Safety
/// SSSE3.
#[target_feature(enable = "ssse3")]
pub(super) unsafe fn round_f16_ssse3(x: &mut [f32]) {
    let n = x.len();
    for i in 0..n / 4 {
        // SAFETY: `4i + 4 <= n`.
        unsafe {
            let p = x.as_mut_ptr().add(4 * i);
            _mm_storeu_ps(p, h2f4(f2h4(_mm_loadu_ps(p))));
        }
    }
    for v in &mut x[n / 4 * 4..] {
        *v = num::round_f16(*v);
    }
}

/// # Safety
/// AVX2 + F16C.
#[target_feature(enable = "avx2,f16c")]
pub(super) unsafe fn round_f16_avx2(x: &mut [f32]) {
    let n = x.len();
    for i in 0..n / 8 {
        // SAFETY: `8i + 8 <= n`.
        unsafe {
            let p = x.as_mut_ptr().add(8 * i);
            let h = _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(_mm256_loadu_ps(p));
            _mm256_storeu_ps(p, _mm256_cvtph_ps(h));
        }
    }
    for v in &mut x[n / 8 * 8..] {
        *v = num::round_f16(*v);
    }
}

// ---------------------------------------------------------------------------------------------
// Elementwise.

/// # Safety
/// SSSE3; equal lengths.
#[target_feature(enable = "ssse3")]
pub(super) unsafe fn finish_ssse3(sum: &[i32], act: f32, w: f32, out: &mut [f32]) {
    let n = sum.len();
    let (av, wv) = (_mm_set1_ps(act), _mm_set1_ps(w));
    for i in 0..n / 4 {
        // SAFETY: `4i + 4 <= n` for both slices.
        unsafe {
            let f = _mm_cvtepi32_ps(_mm_loadu_si128(sum.as_ptr().add(4 * i).cast()));
            _mm_storeu_ps(
                out.as_mut_ptr().add(4 * i),
                _mm_mul_ps(_mm_div_ps(f, av), wv),
            );
        }
    }
    num::finish_rows(&sum[n / 4 * 4..], act, w, &mut out[n / 4 * 4..]);
}

/// # Safety
/// AVX2; equal lengths.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn finish_avx2(sum: &[i32], act: f32, w: f32, out: &mut [f32]) {
    let n = sum.len();
    let (av, wv) = (_mm256_set1_ps(act), _mm256_set1_ps(w));
    for i in 0..n / 8 {
        // SAFETY: `8i + 8 <= n` for both slices.
        unsafe {
            let f = _mm256_cvtepi32_ps(_mm256_loadu_si256(sum.as_ptr().add(8 * i).cast()));
            _mm256_storeu_ps(
                out.as_mut_ptr().add(8 * i),
                _mm256_mul_ps(_mm256_div_ps(f, av), wv),
            );
        }
    }
    num::finish_rows(&sum[n / 8 * 8..], act, w, &mut out[n / 8 * 8..]);
}

/// Eight rows by up to eight tokens at a time: the sums of a tile are converted, divided and
/// multiplied a row a vector (the oracle's three operations, each token its own divisor), then
/// turned over, so each token's eight floats go out in one store. A tile of fewer tokens loads only
/// its own sums and stores only its own floats.
///
/// # Safety
/// AVX2; `sums` readable for `rows` rows `m` apart of `acts.len()` values, `out` writable for
/// `acts.len()` runs of `rows` values `stride` apart.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn finish_tokens_avx2(
    sums: *const i32,
    m: usize,
    rows: usize,
    acts: &[f32],
    w: f32,
    out: *mut f32,
    stride: usize,
) {
    let wv = _mm256_set1_ps(w);
    let (whole, rest) = acts.as_chunks::<8>();
    // The lanes past the last token: a divisor of 1 over a sum of 0, never stored.
    let mut last = [1f32; 8];
    last[..rest.len()].copy_from_slice(rest);
    let mut on = [0i32; 8];
    on[..rest.len()].fill(-1);
    // SAFETY: 32 bytes of each array.
    let (last, on) = unsafe {
        (
            _mm256_loadu_ps(last.as_ptr()),
            _mm256_loadu_si256(on.as_ptr().cast()),
        )
    };
    for r in (0..rows).step_by(8) {
        macro_rules! tile {
            ($t0:expr, $n:expr, $act:expr, $load:expr) => {
                // SAFETY: rows `r..r + 8` of `$n` tokens from `$t0` on, inside what the caller
                // vouches for: `$load` reads no other sum, and only `$n` columns are stored.
                unsafe {
                    let act = $act;
                    let row = |i: usize| {
                        let s = $load(sums.add((r + i) * m + $t0));
                        _mm256_mul_ps(_mm256_div_ps(_mm256_cvtepi32_ps(s), act), wv)
                    };
                    let (a0, a1, a2, a3) = (row(0), row(1), row(2), row(3));
                    let (a4, a5, a6, a7) = (row(4), row(5), row(6), row(7));
                    let pairs = |a, b| (_mm256_unpacklo_ps(a, b), _mm256_unpackhi_ps(a, b));
                    let fours = |a, b| {
                        (
                            _mm256_shuffle_ps::<0x44>(a, b),
                            _mm256_shuffle_ps::<0xee>(a, b),
                        )
                    };
                    let ((l0, h0), (l1, h1)) = (pairs(a0, a1), pairs(a2, a3));
                    let ((l2, h2), (l3, h3)) = (pairs(a4, a5), pairs(a6, a7));
                    let ((c0, c1), (c2, c3)) = (fours(l0, l1), fours(h0, h1));
                    let ((d0, d1), (d2, d3)) = (fours(l2, l3), fours(h2, h3));
                    let cols = [
                        _mm256_permute2f128_ps::<0x20>(c0, d0),
                        _mm256_permute2f128_ps::<0x20>(c1, d1),
                        _mm256_permute2f128_ps::<0x20>(c2, d2),
                        _mm256_permute2f128_ps::<0x20>(c3, d3),
                        _mm256_permute2f128_ps::<0x31>(c0, d0),
                        _mm256_permute2f128_ps::<0x31>(c1, d1),
                        _mm256_permute2f128_ps::<0x31>(c2, d2),
                        _mm256_permute2f128_ps::<0x31>(c3, d3),
                    ];
                    for (t, &c) in cols.iter().enumerate().take($n) {
                        _mm256_storeu_ps(out.add(($t0 + t) * stride + r), c);
                    }
                }
            };
        }
        if r + 8 > rows {
            // The rows after the last eight, one value at a time.
            for r in r..rows {
                for (t, &act) in acts.iter().enumerate() {
                    // SAFETY: row `r < rows`, token `t < acts.len()`.
                    unsafe {
                        *out.add(t * stride + r) =
                            rusty_ternary::kernel::finish(*sums.add(r * m + t), act, w);
                    }
                }
            }
            break;
        }
        for (k, act) in whole.iter().enumerate() {
            tile!(8 * k, 8, _mm256_loadu_ps(act.as_ptr()), |p: *const i32| {
                _mm256_loadu_si256(p.cast())
            });
        }
        if !rest.is_empty() {
            tile!(8 * whole.len(), rest.len(), last, |p: *const i32| {
                _mm256_maskload_epi32(p, on)
            });
        }
    }
}

/// # Safety
/// SSSE3; equal lengths.
#[target_feature(enable = "ssse3")]
pub(super) unsafe fn relu2_mul_ssse3(g: &mut [f32], u: &[f32]) {
    let n = g.len();
    for i in 0..n / 4 {
        // SAFETY: `4i + 4 <= n` for both slices. `max(g, 0)` returns 0 for a NaN or a -0 `g`,
        // as the oracle's `g > 0 ? g : 0`.
        unsafe {
            let p = g.as_mut_ptr().add(4 * i);
            let r = _mm_max_ps(_mm_loadu_ps(p), _mm_setzero_ps());
            _mm_storeu_ps(
                p,
                _mm_mul_ps(_mm_mul_ps(r, r), _mm_loadu_ps(u.as_ptr().add(4 * i))),
            );
        }
    }
    num::relu2_mul(&mut g[n / 4 * 4..], &u[n / 4 * 4..]);
}

/// # Safety
/// AVX2; equal lengths.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn relu2_mul_avx2(g: &mut [f32], u: &[f32]) {
    let n = g.len();
    for i in 0..n / 8 {
        // SAFETY: as `relu2_mul_ssse3`.
        unsafe {
            let p = g.as_mut_ptr().add(8 * i);
            let r = _mm256_max_ps(_mm256_loadu_ps(p), _mm256_setzero_ps());
            _mm256_storeu_ps(
                p,
                _mm256_mul_ps(_mm256_mul_ps(r, r), _mm256_loadu_ps(u.as_ptr().add(8 * i))),
            );
        }
    }
    num::relu2_mul(&mut g[n / 8 * 8..], &u[n / 8 * 8..]);
}

/// # Safety
/// SSSE3; equal lengths.
#[target_feature(enable = "ssse3")]
pub(super) unsafe fn add_assign_ssse3(x: &mut [f32], y: &[f32]) {
    let n = x.len();
    for i in 0..n / 4 {
        // SAFETY: `4i + 4 <= n` for both slices.
        unsafe {
            let p = x.as_mut_ptr().add(4 * i);
            _mm_storeu_ps(
                p,
                _mm_add_ps(_mm_loadu_ps(p), _mm_loadu_ps(y.as_ptr().add(4 * i))),
            );
        }
    }
    num::add_assign(&mut x[n / 4 * 4..], &y[n / 4 * 4..]);
}

/// # Safety
/// AVX2; equal lengths.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn add_assign_avx2(x: &mut [f32], y: &[f32]) {
    let n = x.len();
    for i in 0..n / 8 {
        // SAFETY: `8i + 8 <= n` for both slices.
        unsafe {
            let p = x.as_mut_ptr().add(8 * i);
            _mm256_storeu_ps(
                p,
                _mm256_add_ps(_mm256_loadu_ps(p), _mm256_loadu_ps(y.as_ptr().add(8 * i))),
            );
        }
    }
    num::add_assign(&mut x[n / 8 * 8..], &y[n / 8 * 8..]);
}

/// # Safety
/// SSSE3; `x.len() == 2 * cos.len() == 2 * sin.len()`.
#[target_feature(enable = "ssse3")]
pub(super) unsafe fn rope_ssse3(x: &mut [f32], cos: &[f32], sin: &[f32]) {
    let half = cos.len();
    let (lo, hi) = x.split_at_mut(half);
    for i in 0..half / 4 {
        // SAFETY: `4i + 4 <= half` for all four slices.
        unsafe {
            let (pl, ph) = (lo.as_mut_ptr().add(4 * i), hi.as_mut_ptr().add(4 * i));
            let (x0, x1) = (_mm_loadu_ps(pl), _mm_loadu_ps(ph));
            let (c, s) = (
                _mm_loadu_ps(cos.as_ptr().add(4 * i)),
                _mm_loadu_ps(sin.as_ptr().add(4 * i)),
            );
            _mm_storeu_ps(pl, _mm_sub_ps(_mm_mul_ps(x0, c), _mm_mul_ps(x1, s)));
            _mm_storeu_ps(ph, _mm_add_ps(_mm_mul_ps(x0, s), _mm_mul_ps(x1, c)));
        }
    }
    for i in half / 4 * 4..half {
        let (x0, x1) = (lo[i], hi[i]);
        lo[i] = x0 * cos[i] - x1 * sin[i];
        hi[i] = x0 * sin[i] + x1 * cos[i];
    }
}

/// # Safety
/// AVX2; lengths as [`rope_ssse3`].
#[target_feature(enable = "avx2")]
pub(super) unsafe fn rope_avx2(x: &mut [f32], cos: &[f32], sin: &[f32]) {
    let half = cos.len();
    let (lo, hi) = x.split_at_mut(half);
    for i in 0..half / 8 {
        // SAFETY: `8i + 8 <= half` for all four slices.
        unsafe {
            let (pl, ph) = (lo.as_mut_ptr().add(8 * i), hi.as_mut_ptr().add(8 * i));
            let (x0, x1) = (_mm256_loadu_ps(pl), _mm256_loadu_ps(ph));
            let (c, s) = (
                _mm256_loadu_ps(cos.as_ptr().add(8 * i)),
                _mm256_loadu_ps(sin.as_ptr().add(8 * i)),
            );
            _mm256_storeu_ps(
                pl,
                _mm256_sub_ps(_mm256_mul_ps(x0, c), _mm256_mul_ps(x1, s)),
            );
            _mm256_storeu_ps(
                ph,
                _mm256_add_ps(_mm256_mul_ps(x0, s), _mm256_mul_ps(x1, c)),
            );
        }
    }
    for i in half / 8 * 8..half {
        let (x0, x1) = (lo[i], hi[i]);
        lo[i] = x0 * cos[i] - x1 * sin[i];
        hi[i] = x0 * sin[i] + x1 * cos[i];
    }
}

// ---------------------------------------------------------------------------------------------
// The head's `int8` copy.

/// The whole eights of [`super::row_codes`]; returns how many elements that is.
///
/// Where the product is exact in `f64` it is fused with its add, which then rounds once, as the
/// oracle's does: `s k` has 24 + 7 bits, `v²` 48 and `k²` 14. `e²` may not be exact, so it is
/// multiplied, then added.
///
/// # Safety
/// AVX2 + FMA; `q.len() == w.len()`.
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn row_codes_avx2(
    w: &[f32],
    s: f32,
    q: &mut [i8],
    sums: &mut [[f64; 8]; 3],
) -> usize {
    let (sv, sd) = (_mm256_set1_ps(s), _mm256_set1_pd(f64::from(s)));
    let round = _mm256_set1_ps(num::ROUND);
    // Each 32-bit lane's low byte to the front of its half, then the two halves' together.
    let bytes = _mm256_set1_epi32(0x0c08_0400);
    let halves = _mm256_setr_epi32(0, 4, 0, 4, 0, 4, 0, 4);
    let zero = _mm256_setzero_pd();
    let (mut e2, mut w2, mut q2) = ([zero; 2], [zero; 2], [zero; 2]);
    let n = w.len() / 8;
    for i in 0..n {
        // SAFETY: elements `8i..8i + 8` of both slices, `i < n`.
        let v = unsafe { _mm256_loadu_ps(w.as_ptr().add(8 * i)) };
        let m = _mm256_add_ps(_mm256_div_ps(v, sv), round);
        let k = _mm256_sub_ps(m, round);
        let c = _mm256_shuffle_epi8(_mm256_castps_si256(m), bytes);
        let c = _mm256_castsi256_si128(_mm256_permutevar8x32_epi32(c, halves));
        // SAFETY: as above, 8 bytes.
        unsafe { _mm_storel_epi64(q.as_mut_ptr().add(8 * i).cast(), c) };
        let wide = |x| {
            [
                _mm256_cvtps_pd(_mm256_castps256_ps128(x)),
                _mm256_cvtps_pd(_mm256_extractf128_ps::<1>(x)),
            ]
        };
        let (v, k) = (wide(v), wide(k));
        for h in 0..2 {
            let e = _mm256_fnmadd_pd(sd, k[h], v[h]);
            e2[h] = _mm256_add_pd(e2[h], _mm256_mul_pd(e, e));
            w2[h] = _mm256_fmadd_pd(v[h], v[h], w2[h]);
            q2[h] = _mm256_fmadd_pd(k[h], k[h], q2[h]);
        }
    }
    for (out, v) in sums.iter_mut().zip([e2, w2, q2]) {
        // SAFETY: `out` is 64 writable bytes, four `f64` for each half.
        unsafe {
            _mm256_storeu_pd(out.as_mut_ptr(), v[0]);
            _mm256_storeu_pd(out.as_mut_ptr().add(4), v[1]);
        }
    }
    8 * n
}

// ---------------------------------------------------------------------------------------------
// `libm::exp` (FreeBSD's), four at a time.

/// Each of the four values' `libm::exp(v - max)`: `libm`'s own operations in its own order, with
/// its three ranges of the argument told apart by masks where it branches on the high word. `None`
/// when one of the arguments is outside `-708.39..=-2^-28` (the largest logit itself, a NaN, an
/// underflow). `k ln2_hi` is exact, so it is fused with its subtraction; nothing else is.
#[target_feature(enable = "avx2,fma")]
#[inline]
pub(super) fn libm_exp4(four: &[f32; 4], max: f64) -> Option<[f64; 4]> {
    let set = |v: f64| _mm256_set1_pd(v);
    // `libm`'s bounds on the high word of `|x|`, as values of `x`.
    let at = |hi: u32| set(-f64::from_bits(u64::from(hi) << 32));
    let (low, high) = (at(0x4086_232b), at(0x3e30_0001));
    let (half_ln2, three_half_ln2) = (at(0x3fd6_2e43), at(0x3ff0_a2b2));
    let (inv_ln2, half) = (set(std::f64::consts::LOG2_E), set(-0.5));
    let ln2_hi = set(f64::from_bits(0x3fe6_2e42_fee0_0000));
    let ln2_lo = set(f64::from_bits(0x3dea_39ef_3579_3c76));
    let p = [
        0x3e66_3769_72be_a4d0u64,
        0xbebb_bd41_c5d2_6bf1,
        0x3f11_566a_af25_de2c,
        0xbf66_c16c_16be_bd93,
        0x3fc5_5555_5555_553e,
    ]
    .map(|b| set(f64::from_bits(b)));
    let (one, two, minus_one) = (set(1.0), set(2.0), set(-1.0));
    // `1.5 * 2^52 + 1023`: `k` plus it holds `2^k`'s exponent field in its low bits.
    let bias = set(6_755_399_441_056_767.0);
    // SAFETY: `four` is 16 readable bytes.
    let v = unsafe { _mm_loadu_ps(four.as_ptr()) };
    let x = _mm256_sub_pd(_mm256_cvtps_pd(v), set(max));
    let inside = _mm256_and_pd(
        _mm256_cmp_pd::<_CMP_GT_OQ>(x, low),
        _mm256_cmp_pd::<_CMP_LE_OQ>(x, high),
    );
    if _mm256_movemask_pd(inside) != 0b1111 {
        return None;
    }
    // k: 0 down to `-ln2 / 2`, -1 down to `-3 ln2 / 2`, then rounded.
    let near = _mm256_and_pd(_mm256_cmp_pd::<_CMP_LE_OQ>(x, half_ln2), minus_one);
    let far = _mm256_round_pd::<{ _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC }>(_mm256_add_pd(
        _mm256_mul_pd(inv_ln2, x),
        half,
    ));
    let is_far = _mm256_cmp_pd::<_CMP_LE_OQ>(x, three_half_ln2);
    let k = _mm256_blendv_pd(near, far, is_far);
    let hi = _mm256_fnmadd_pd(k, ln2_hi, x);
    let lo = _mm256_mul_pd(k, ln2_lo);
    let r = _mm256_sub_pd(hi, lo);
    let xx = _mm256_mul_pd(r, r);
    let mut c = p[0];
    for &p in &p[1..] {
        c = _mm256_add_pd(p, _mm256_mul_pd(xx, c));
    }
    let c = _mm256_sub_pd(r, _mm256_mul_pd(xx, c));
    let q = _mm256_div_pd(_mm256_mul_pd(r, c), _mm256_sub_pd(two, c));
    let y = _mm256_add_pd(one, _mm256_add_pd(_mm256_sub_pd(q, lo), hi));
    let scale = _mm256_slli_epi64::<52>(_mm256_castpd_si256(_mm256_add_pd(k, bias)));
    let mut e = [0f64; 4];
    // SAFETY: `e` is 32 writable bytes.
    unsafe { _mm256_storeu_pd(e.as_mut_ptr(), _mm256_mul_pd(y, _mm256_castsi256_pd(scale))) };
    Some(e)
}

/// [`super::sum_exp`]: four of [`libm_exp4`] a step, added in the logits' order; a four it does not
/// take goes to `libm`.
///
/// # Safety
/// AVX2 + FMA.
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn sum_exp_avx2(l: &[f32], max: f64) -> f64 {
    let (fours, rest) = l.as_chunks::<4>();
    let mut z = 0.0;
    for four in fours {
        z = if let Some(e) = libm_exp4(four, max) {
            e.iter().fold(z, |z, &e| z + e)
        } else {
            super::sum_exp_scalar(z, four, max)
        };
    }
    super::sum_exp_scalar(z, rest, max)
}
