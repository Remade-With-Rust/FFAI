//! `x86_64` bodies of the Winograd plane transforms (`winograd.rs`).
//!
//! The portable transforms combine four source slices into four destination
//! slices per call. The compiler vectorizes that, but behind an alias check
//! of every destination against every source, a length minimum over eight
//! slices and a scalar remainder, repeated for each of the eight calls of a
//! tile row that is only 10 to 80 floats long. Here the bounds are proven once
//! for the whole plane by the caller, and each call is only its vector loop.
//!
//! Every lane does the scalar form's additions and subtractions in the scalar
//! form's order, so the results are the same to the bit. A remainder is
//! covered by one more vector that ends at the last element and overlaps the
//! one before it: source and destination never overlap, so writing an element
//! twice writes the same value twice.
//!
//! aarch64 and wasm32 use the portable transforms, which vectorize there from
//! the same source.

/// The addressing of one plane's forward transform.
#[derive(Clone, Copy)]
pub struct Forward {
    /// Odd samples of each source row behind one zero: `h` rows of `tw + 1`,
    /// then one row of zeros.
    pub odd: *const f32,
    /// Even samples of each source row, zero padded; same shape as `odd`.
    pub even: *const f32,
    /// Scratch of `16 * tw` floats.
    pub tmp: *mut f32,
    /// First of the sixteen `th * tw` output planes, `stride` floats apart.
    pub out: *mut f32,
    pub stride: usize,
    pub h: usize,
    pub th: usize,
    pub tw: usize,
}

/// The addressing of one plane's inverse transform.
#[derive(Clone, Copy)]
pub struct Inverse {
    /// First of the sixteen `th * tw` input planes, `stride` floats apart.
    pub m: *const f32,
    pub stride: usize,
    /// Scratch of `10 * tw` floats.
    pub tmp: *mut f32,
    /// The `h * w` output plane.
    pub out: *mut f32,
    pub h: usize,
    pub w: usize,
    pub th: usize,
    pub tw: usize,
}

macro_rules! plane_transforms {
    ($module:ident, $feature:literal, $lanes:literal, $load:ident, $store:ident, $add:ident, $sub:ident, $interleave:item) => {
        pub mod $module {
            #![allow(unsafe_code)]
            use super::{Forward, Inverse};
            #[allow(clippy::wildcard_imports)]
            use std::arch::x86_64::*;

            const LANES: usize = $lanes;

            /// Two registers of `y0` and `y1` to `y0[0], y1[0], y0[1], ..`.
            $interleave

            /// `o = (d0 - d2, d1 + d2, d2 - d1, d1 - d3)` over `n` elements.
            ///
            /// # Safety
            ///
            /// Every pointer is valid for `n` floats and no `o` overlaps a `d`
            /// or another `o`.
            #[inline]
            #[target_feature(enable = $feature)]
            unsafe fn forward_row(n: usize, d: [*const f32; 4], o: [*mut f32; 4]) {
                let step = |x: usize| {
                    // SAFETY: every use has `x + LANES <= n`.
                    unsafe {
                        let (d0, d1) = ($load(d[0].add(x)), $load(d[1].add(x)));
                        let (d2, d3) = ($load(d[2].add(x)), $load(d[3].add(x)));
                        $store(o[0].add(x), $sub(d0, d2));
                        $store(o[1].add(x), $add(d1, d2));
                        $store(o[2].add(x), $sub(d2, d1));
                        $store(o[3].add(x), $sub(d1, d3));
                    }
                };
                let mut x = 0;
                while x + LANES <= n {
                    step(x);
                    x += LANES;
                }
                if x < n {
                    if n >= LANES {
                        step(n - LANES);
                    } else {
                        for x in 0..n {
                            // SAFETY: `x < n`.
                            unsafe {
                                let (d0, d1) = (*d[0].add(x), *d[1].add(x));
                                let (d2, d3) = (*d[2].add(x), *d[3].add(x));
                                *o[0].add(x) = d0 - d2;
                                *o[1].add(x) = d1 + d2;
                                *o[2].add(x) = d2 - d1;
                                *o[3].add(x) = d1 - d3;
                            }
                        }
                    }
                }
            }

            /// `o = (m0 + m1 + m2, m1 - m2 - m3)` over `n` elements.
            ///
            /// # Safety
            ///
            /// As [`forward_row`].
            #[inline]
            #[target_feature(enable = $feature)]
            unsafe fn inverse_row(n: usize, m: [*const f32; 4], o: [*mut f32; 2]) {
                let step = |x: usize| {
                    // SAFETY: every use has `x + LANES <= n`.
                    unsafe {
                        let (m1, m2) = ($load(m[1].add(x)), $load(m[2].add(x)));
                        let a = $add($add($load(m[0].add(x)), m1), m2);
                        let b = $sub($sub(m1, m2), $load(m[3].add(x)));
                        $store(o[0].add(x), a);
                        $store(o[1].add(x), b);
                    }
                };
                let mut x = 0;
                while x + LANES <= n {
                    step(x);
                    x += LANES;
                }
                if x < n {
                    if n >= LANES {
                        step(n - LANES);
                    } else {
                        for x in 0..n {
                            // SAFETY: `x < n`.
                            unsafe {
                                let (m0, m1) = (*m[0].add(x), *m[1].add(x));
                                let (m2, m3) = (*m[2].add(x), *m[3].add(x));
                                *o[0].add(x) = m0 + m1 + m2;
                                *o[1].add(x) = m1 - m2 - m3;
                            }
                        }
                    }
                }
            }

            /// `row[2x] = y0[x]`, `row[2x + 1] = y1[x]` for `2x + 1 < w`, and
            /// the lone last `y0` of an odd `w`.
            ///
            /// # Safety
            ///
            /// `y0` is valid for `w.div_ceil(2)` floats, `y1` for `w / 2`,
            /// `row` for `w`, and `row` overlaps neither.
            #[inline]
            #[target_feature(enable = $feature)]
            unsafe fn interleave_row(w: usize, y0: *const f32, y1: *const f32, row: *mut f32) {
                let n = w / 2;
                let step = |x: usize| {
                    // SAFETY: every use has `x + LANES <= n`, so the two
                    // stores end at `2 * n <= w`.
                    unsafe {
                        let (lo, hi) = interleave($load(y0.add(x)), $load(y1.add(x)));
                        $store(row.add(2 * x), lo);
                        $store(row.add(2 * x + LANES), hi);
                    }
                };
                let mut x = 0;
                while x + LANES <= n {
                    step(x);
                    x += LANES;
                }
                if x < n {
                    if n >= LANES {
                        step(n - LANES);
                    } else {
                        for x in 0..n {
                            // SAFETY: `x < n`, so `2 * x + 1 < w`.
                            unsafe {
                                *row.add(2 * x) = *y0.add(x);
                                *row.add(2 * x + 1) = *y1.add(x);
                            }
                        }
                    }
                }
                if w % 2 == 1 {
                    // SAFETY: `y0` holds `n + 1` floats when `w` is odd.
                    unsafe { *row.add(w - 1) = *y0.add(n) }
                }
            }

            /// `V[k * 4 + l][ty][tx]` of one input plane.
            ///
            /// # Safety
            ///
            /// The fields of [`Forward`] address what their documentation says,
            /// `th == h.div_ceil(2)`, the scratch and the output overlap
            /// nothing else, and the CPU has the feature of this module.
            #[target_feature(enable = $feature)]
            pub unsafe fn forward(p: &Forward) {
                let (h, tw, s) = (p.h, p.tw, p.stride);
                for ty in 0..p.th {
                    // SAFETY: source rows `2 * ty - 1 ..= 2 * ty + 2` that lie
                    // outside `0..h` read the row of zeros at index `h`. Column
                    // offsets 0 and 1 leave `tw` floats in a row of `tw + 1`.
                    // The scratch holds sixteen rows of `tw`; the output row is
                    // `ty < th` of a `th * tw` plane.
                    unsafe {
                        let at = |r: usize, base: *const f32| {
                            // Row `2 * ty + r - 1`; above the image it wraps
                            // to a huge index and is out of range as well.
                            let sy = (2 * ty + r).wrapping_sub(1);
                            base.add(if sy < h { sy } else { h } * (tw + 1))
                        };
                        let odd = [at(0, p.odd), at(1, p.odd), at(2, p.odd), at(3, p.odd)];
                        let even = [at(0, p.even), at(1, p.even), at(2, p.even), at(3, p.even)];
                        // Rows combined, per tile column `c`: `tmp[k][c]`.
                        for c in 0..4 {
                            let (src, off) = (if c % 2 == 0 { &odd } else { &even }, c / 2);
                            forward_row(
                                tw,
                                [src[0].add(off), src[1].add(off), src[2].add(off), src[3].add(off)],
                                [
                                    p.tmp.add(c * tw),
                                    p.tmp.add((4 + c) * tw),
                                    p.tmp.add((8 + c) * tw),
                                    p.tmp.add((12 + c) * tw),
                                ],
                            );
                        }
                        // Columns combined, per row `k`.
                        for k in 0..4 {
                            let t = p.tmp.add(k * 4 * tw).cast_const();
                            let o = p.out.add(k * 4 * s + ty * tw);
                            forward_row(
                                tw,
                                [t, t.add(tw), t.add(2 * tw), t.add(3 * tw)],
                                [o, o.add(s), o.add(2 * s), o.add(3 * s)],
                            );
                        }
                    }
                }
            }

            /// The `h x w` output plane of sixteen product planes.
            ///
            /// # Safety
            ///
            /// The fields of [`Inverse`] address what their documentation says,
            /// `th == h.div_ceil(2)`, `tw == w.div_ceil(2)`, the scratch and
            /// the output overlap nothing else, and the CPU has the feature of
            /// this module.
            #[target_feature(enable = $feature)]
            pub unsafe fn inverse(p: &Inverse) {
                let (tw, s) = (p.tw, p.stride);
                for ty in 0..p.th {
                    // SAFETY: input row `ty < th` of each plane; the scratch
                    // holds ten rows of `tw`; output rows are
                    // written only below `h`.
                    unsafe {
                        for c in 0..4 {
                            let m = p.m.add(c * s + ty * tw);
                            inverse_row(
                                tw,
                                [m, m.add(4 * s), m.add(8 * s), m.add(12 * s)],
                                [p.tmp.add(c * tw), p.tmp.add((4 + c) * tw)],
                            );
                        }
                        // The second row of the last tile row may not exist.
                        for r in 0..(p.h - 2 * ty).min(2) {
                            let t = p.tmp.add(r * 4 * tw).cast_const();
                            let (y0, y1) = (p.tmp.add(8 * tw), p.tmp.add(9 * tw));
                            inverse_row(tw, [t, t.add(tw), t.add(2 * tw), t.add(3 * tw)], [y0, y1]);
                            interleave_row(p.w, y0, y1, p.out.add((2 * ty + r) * p.w));
                        }
                    }
                }
            }
        }
    };
}

plane_transforms!(
    sse2,
    "sse2",
    4,
    _mm_loadu_ps,
    _mm_storeu_ps,
    _mm_add_ps,
    _mm_sub_ps,
    #[inline]
    #[target_feature(enable = "sse2")]
    fn interleave(y0: __m128, y1: __m128) -> (__m128, __m128) {
        (_mm_unpacklo_ps(y0, y1), _mm_unpackhi_ps(y0, y1))
    }
);

plane_transforms!(
    avx2,
    "avx2",
    8,
    _mm256_loadu_ps,
    _mm256_storeu_ps,
    _mm256_add_ps,
    _mm256_sub_ps,
    #[inline]
    #[target_feature(enable = "avx2")]
    fn interleave(y0: __m256, y1: __m256) -> (__m256, __m256) {
        // The unpacks work inside each half of a register.
        let (a, b) = (_mm256_unpacklo_ps(y0, y1), _mm256_unpackhi_ps(y0, y1));
        (_mm256_permute2f128_ps::<0x20>(a, b), _mm256_permute2f128_ps::<0x31>(a, b))
    }
);

/// Narrowest plane the AVX2 transforms take: from here on both the tile row
/// (`w.div_ceil(2)`) and the pairs of an output row (`w / 2`) fill a register.
pub const AVX2_MIN_WIDTH: usize = 16;

/// `e[i] = row[2 * i]`, `o[i] = row[2 * i + 1]` for `i < n`.
///
/// # Safety
///
/// `row` is valid for `2 * n` floats, `e` and `o` for `n`, neither overlaps
/// anything else, `n >= 8`, and the CPU has AVX2.
#[allow(unsafe_code)]
#[target_feature(enable = "avx2")]
pub unsafe fn split_pairs_avx2(n: usize, row: *const f32, e: *mut f32, o: *mut f32) {
    use std::arch::x86_64::{
        _mm256_castpd_ps, _mm256_castps_pd, _mm256_loadu_ps, _mm256_permute4x64_pd, _mm256_shuffle_ps, _mm256_storeu_ps,
    };
    let step = |i: usize| {
        // SAFETY: every use has `i + 8 <= n`.
        unsafe {
            let (a, b) = (_mm256_loadu_ps(row.add(2 * i)), _mm256_loadu_ps(row.add(2 * i + 8)));
            // Pairs of `a` and `b` alternate by half register; put them back.
            let ev = _mm256_castps_pd(_mm256_shuffle_ps::<0x88>(a, b));
            let od = _mm256_castps_pd(_mm256_shuffle_ps::<0xdd>(a, b));
            _mm256_storeu_ps(e.add(i), _mm256_castpd_ps(_mm256_permute4x64_pd::<0xd8>(ev)));
            _mm256_storeu_ps(o.add(i), _mm256_castpd_ps(_mm256_permute4x64_pd::<0xd8>(od)));
        }
    };
    let mut i = 0;
    while i + 8 <= n {
        step(i);
        i += 8;
    }
    if i < n {
        step(n - 8);
    }
}
