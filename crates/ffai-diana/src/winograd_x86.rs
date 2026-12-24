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

            /// Four output rows of the forward transform, `tw` tiles long.
            ///
            /// The four columns of a tile are `odd[x], even[x], odd[x + 1],
            /// even[x + 1]`. `a` and `b` are the `(odd, even)` halves of two
            /// source rows; `t = a - b` (`a + b` without `SUB`) is one row of
            /// tiles combined over their rows, and the result is
            /// `o = (t0 - t2, t1 + t2, t2 - t1, t1 - t3)`.
            ///
            /// # Safety
            ///
            /// `a` and `b` are valid for `tw + 1` floats, `o` for `tw`, and no
            /// `o` overlaps a source or another `o`.
            #[inline]
            #[target_feature(enable = $feature)]
            unsafe fn forward_row<const SUB: bool>(tw: usize, a: [*const f32; 2], b: [*const f32; 2], o: [*mut f32; 4]) {
                if tw < LANES {
                    for x in 0..tw {
                        // SAFETY: `x < tw`, and a column reads at most one
                        // float further.
                        unsafe {
                            let column = |c: usize| {
                                let (p, q) = (*a[c % 2].add(x + c / 2), *b[c % 2].add(x + c / 2));
                                if SUB { p - q } else { p + q }
                            };
                            let (t0, t1, t2, t3) = (column(0), column(1), column(2), column(3));
                            *o[0].add(x) = t0 - t2;
                            *o[1].add(x) = t1 + t2;
                            *o[2].add(x) = t2 - t1;
                            *o[3].add(x) = t1 - t3;
                        }
                    }
                    return;
                }
                let step = |x: usize| {
                    // SAFETY: every use has `x + LANES <= tw`, and a column
                    // reads at most one float further.
                    unsafe {
                        let column = |c: usize| {
                            let (p, q) = ($load(a[c % 2].add(x + c / 2)), $load(b[c % 2].add(x + c / 2)));
                            if SUB { $sub(p, q) } else { $add(p, q) }
                        };
                        let (t0, t1, t2, t3) = (column(0), column(1), column(2), column(3));
                        $store(o[0].add(x), $sub(t0, t2));
                        $store(o[1].add(x), $add(t1, t2));
                        $store(o[2].add(x), $sub(t2, t1));
                        $store(o[3].add(x), $sub(t1, t3));
                    }
                };
                let mut x = 0;
                while x + LANES <= tw {
                    step(x);
                    x += LANES;
                }
                if x < tw {
                    step(tw - LANES);
                }
            }

            /// One output row of the inverse transform, `w` floats long.
            ///
            /// Plane `k * 4 + c` holds `m[k][c]` of every tile. For the first
            /// row of a tile the columns are `t = m0 + m1 + m2` over `k`, for
            /// the `SECOND` `t = m1 - m2 - m3`; two neighbours of the row are
            /// `t0 + t1 + t2` and `t1 - t2 - t3`.
            ///
            /// # Safety
            ///
            /// `m + p * s` is valid for `w.div_ceil(2)` floats for all sixteen
            /// `p`, `row` for `w`, and `row` overlaps none of them.
            #[inline]
            #[target_feature(enable = $feature)]
            unsafe fn inverse_row<const SECOND: bool>(w: usize, m: *const f32, s: usize, row: *mut f32) {
                let n = w / 2;
                let pair = |x: usize| {
                    // SAFETY: every use has `x < w.div_ceil(2)`.
                    unsafe {
                        let column = |c: usize| {
                            let at = |k: usize| *m.add((4 * k + c) * s + x);
                            if SECOND { at(1) - at(2) - at(3) } else { at(0) + at(1) + at(2) }
                        };
                        let (t0, t1, t2, t3) = (column(0), column(1), column(2), column(3));
                        (t0 + t1 + t2, t1 - t2 - t3)
                    }
                };
                if n < LANES {
                    for x in 0..n {
                        let (y0, y1) = pair(x);
                        // SAFETY: `x < n`, so `2 * x + 1 < w`.
                        unsafe {
                            *row.add(2 * x) = y0;
                            *row.add(2 * x + 1) = y1;
                        }
                    }
                } else {
                    let step = |x: usize| {
                        // SAFETY: every use has `x + LANES <= n`, so the loads
                        // stay in their plane rows and the two stores end at
                        // `2 * n <= w`.
                        unsafe {
                            let column = |c: usize| {
                                let at = |k: usize| $load(m.add((4 * k + c) * s + x));
                                if SECOND { $sub($sub(at(1), at(2)), at(3)) } else { $add($add(at(0), at(1)), at(2)) }
                            };
                            let (t0, t1, t2, t3) = (column(0), column(1), column(2), column(3));
                            let (lo, hi) = interleave($add($add(t0, t1), t2), $sub($sub(t1, t2), t3));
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
                        step(n - LANES);
                    }
                }
                if w % 2 == 1 {
                    // The right half of the last tile lies outside the image.
                    // SAFETY: `n` is the last tile of an odd `w`.
                    unsafe { *row.add(w - 1) = pair(n).0 }
                }
            }

            /// `V[k * 4 + l][ty][tx]` of one input plane.
            ///
            /// # Safety
            ///
            /// The fields of [`Forward`] address what their documentation says,
            /// `th == h.div_ceil(2)`, the output overlaps nothing else, and
            /// the CPU has the feature of this module.
            #[target_feature(enable = $feature)]
            pub unsafe fn forward(p: &Forward) {
                let (h, tw, s) = (p.h, p.tw, p.stride);
                for ty in 0..p.th {
                    // SAFETY: source rows `2 * ty - 1 ..= 2 * ty + 2` that lie
                    // outside `0..h` read the row of zeros at index `h`. Column
                    // offsets 0 and 1 leave `tw` floats in a row of `tw + 1`.
                    // The output row is `ty < th` of a `th * tw` plane.
                    unsafe {
                        let at = |r: usize, base: *const f32| {
                            // Row `2 * ty + r - 1`; above the image it wraps
                            // to a huge index and is out of range as well.
                            let sy = (2 * ty + r).wrapping_sub(1);
                            base.add(if sy < h { sy } else { h } * (tw + 1))
                        };
                        let odd = [at(0, p.odd), at(1, p.odd), at(2, p.odd), at(3, p.odd)];
                        let even = [at(0, p.even), at(1, p.even), at(2, p.even), at(3, p.even)];
                        let row = |r: usize| [odd[r], even[r]];
                        let out = |k: usize| {
                            let o = p.out.add(k * 4 * s + ty * tw);
                            [o, o.add(s), o.add(2 * s), o.add(3 * s)]
                        };
                        forward_row::<true>(tw, row(0), row(2), out(0));
                        forward_row::<false>(tw, row(1), row(2), out(1));
                        forward_row::<true>(tw, row(2), row(1), out(2));
                        forward_row::<true>(tw, row(1), row(3), out(3));
                    }
                }
            }

            /// The `h x w` output plane of sixteen product planes.
            ///
            /// # Safety
            ///
            /// The fields of [`Inverse`] address what their documentation says,
            /// `th == h.div_ceil(2)`, `tw == w.div_ceil(2)`, the output
            /// overlaps nothing else, and the CPU has the feature of this
            /// module.
            #[target_feature(enable = $feature)]
            pub unsafe fn inverse(p: &Inverse) {
                let (tw, s) = (p.tw, p.stride);
                for ty in 0..p.th {
                    // SAFETY: input row `ty < th` of each plane; output rows
                    // are written only below `h`.
                    unsafe {
                        let m = p.m.add(ty * tw);
                        inverse_row::<false>(p.w, m, s, p.out.add(2 * ty * p.w));
                        // The second row of the last tile row may not exist.
                        if 2 * ty + 1 < p.h {
                            inverse_row::<true>(p.w, m, s, p.out.add((2 * ty + 1) * p.w));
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

/// Splits the `h` rows of a plane into padded halves of `w.div_ceil(2) + 1`
/// floats each: `odd = [0, row[1], row[3], ..]`, `even = [row[0], row[2], ..]`,
/// zero from the end of the data on.
///
/// # Safety
///
/// `plane` is valid for `h * w` floats, `even` and `odd` for `h` rows of
/// `w.div_ceil(2) + 1`, neither overlaps anything else, `w >= 16`, and the CPU
/// has AVX2.
#[allow(unsafe_code)]
#[target_feature(enable = "avx2")]
pub unsafe fn split_plane_avx2(h: usize, w: usize, plane: *const f32, even: *mut f32, odd: *mut f32) {
    let (half, pw) = (w / 2, w.div_ceil(2) + 1);
    for y in 0..h {
        // SAFETY: row `y < h` of each buffer. The pairs take `half` floats of
        // `e` and `1..=half` of `o`; the rest of a half is `half` for an even
        // `w` (`pw == half + 1`), `half` and `half + 1` for an odd one.
        unsafe {
            let (row, e, o) = (plane.add(y * w), even.add(y * pw), odd.add(y * pw));
            split_pairs_avx2(half, row, e, o.add(1));
            *o = 0.0;
            if w % 2 == 1 {
                *e.add(half) = *row.add(w - 1);
                *e.add(half + 1) = 0.0;
                *o.add(half + 1) = 0.0;
            } else {
                *e.add(half) = 0.0;
            }
        }
    }
}

/// `e[i] = row[2 * i]`, `o[i] = row[2 * i + 1]` for `i < n`.
///
/// # Safety
///
/// `row` is valid for `2 * n` floats, `e` and `o` for `n`, neither overlaps
/// anything else, `n >= 8`, and the CPU has AVX2.
#[inline]
#[allow(unsafe_code)]
#[target_feature(enable = "avx2")]
unsafe fn split_pairs_avx2(n: usize, row: *const f32, e: *mut f32, o: *mut f32) {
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
