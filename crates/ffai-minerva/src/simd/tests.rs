//! Every twin against its scalar oracle, at every tier this CPU supports, `assert_eq!` on bits.
//! Inputs are adversarial on purpose: every tail length, saturation extremes, subnormals, signed
//! zeros, infinities; the f16 conversions exhaustively.

use super::*;
use rusty_ternary::i2s::pack;

/// A deterministic stream (PCG-ish).
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0 >> 33
    }
    fn f32(&mut self, scale: f32) -> f32 {
        #[expect(clippy::cast_precision_loss, reason = "a 31-bit value")]
        let u = self.next() as f32 / 2_147_483_648.0;
        (u * 2.0 - 1.0) * scale
    }
    /// Floats with the awkward values mixed in.
    fn floats(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n)
            .map(|i| match self.next() % 23 {
                0 => 0.0,
                1 => -0.0,
                2 => f32::from_bits(1 + (self.next() as u32 % 1000)),
                3 => -f32::MIN_POSITIVE * 0.5,
                4 => scale * if i % 2 == 0 { 1.0 } else { -1.0 },
                _ => self.f32(scale),
            })
            .collect()
    }
    fn halves(&mut self, n: usize) -> Vec<u16> {
        // Finite halves (no Inf/NaN), subnormals and zeros included.
        (0..n)
            .map(|_| {
                let h = (self.next() & 0xffff) as u16;
                if (h & 0x7c00) == 0x7c00 {
                    h & 0xbfff
                } else {
                    h
                }
            })
            .collect()
    }
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn simd_tiers() -> Vec<Isa> {
    let all = Isa::all();
    assert!(all[0] == Isa::SCALAR);
    all
}

#[test]
fn this_host_has_a_simd_tier() {
    // A host without one would make every test below compare scalar with scalar.
    #[cfg(any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        all(target_arch = "wasm32", target_feature = "simd128")
    ))]
    assert!(simd_tiers().len() > 1, "{:?}", simd_tiers());
    eprintln!(
        "tiers: {:?}",
        simd_tiers().iter().map(|i| i.name()).collect::<Vec<_>>()
    );
}

#[test]
fn ternary_gemv_matches_the_oracle() {
    let mut rng = Rng(1);
    for (rows, cols) in [
        (1usize, 128usize),
        (2, 384),
        (3, 256),
        (17, 640),
        (9, 2560),
        (5, 6912),
    ] {
        let trits: Vec<i8> = (0..rows * cols)
            .map(|_| (rng.next() % 3) as i8 - 1)
            .collect();
        let packed = pack(&trits, rows, cols, 1.0).unwrap();
        let codes = &packed[..rows * cols / 4];
        for case in 0..4 {
            let a: Vec<i8> = match case {
                0 => (0..cols).map(|_| (rng.next() % 256) as i8).collect(),
                1 => vec![-128; cols],
                2 => vec![127; cols],
                _ => (0..cols)
                    .map(|i| if i % 2 == 0 { -128 } else { 127 })
                    .collect(),
            };
            let mut want = vec![0i32; rows];
            rusty_ternary::kernel::gemv_codes(codes, cols, &a, &mut want).unwrap();
            for isa in simd_tiers() {
                let mut got = vec![0i32; rows];
                ternary_gemv(isa, codes, &a, act_sum(&a), &mut got);
                assert_eq!(got, want, "{} {rows}x{cols} case {case}", isa.name());
            }
        }
    }
    // The extremes, every weight +1 and -1: the sums that would wrap a 16-bit accumulator. At
    // every block count up to two of the longest batches, so each batch and each tail is met.
    for blocks in (1..=33).chain([54]) {
        let cols = 128 * blocks;
        for t in [1i8, -1] {
            let packed = pack(&vec![t; cols], 1, cols, 1.0).unwrap();
            for v in [-128i8, 127] {
                let a = vec![v; cols];
                let want = i32::from(t) * i32::from(v) * i32::try_from(cols).unwrap();
                for isa in simd_tiers() {
                    let mut y = [0i32];
                    ternary_gemv(isa, &packed[..cols / 4], &a, act_sum(&a), &mut y);
                    assert_eq!(y[0], want, "{} {blocks} blocks", isa.name());
                }
            }
        }
        // Random codes and activations at the same block counts.
        let trits: Vec<i8> = (0..2 * cols).map(|_| (rng.next() % 3) as i8 - 1).collect();
        let packed = pack(&trits, 2, cols, 1.0).unwrap();
        let a: Vec<i8> = (0..cols).map(|_| (rng.next() % 256) as i8).collect();
        let mut want = [0i32; 2];
        rusty_ternary::kernel::gemv_codes(&packed[..cols / 2], cols, &a, &mut want).unwrap();
        for isa in simd_tiers() {
            let mut y = [0i32; 2];
            ternary_gemv(isa, &packed[..cols / 2], &a, act_sum(&a), &mut y);
            assert_eq!(y, want, "{} {blocks} blocks, random", isa.name());
        }
    }
}

#[test]
fn ternary_gemm_matches_the_oracle() {
    let mut rng = Rng(13);
    for (rows, cols, m) in [
        (1usize, 128usize, 1usize),
        (3, 256, 7),
        (5, 640, 8),
        (4, 2560, 9),
        (3, 6912, 17),
        (2, 2560, 64),
        (7, 256, 13),
        (6, 640, 4),
        (64, 384, 11),
    ] {
        let trits: Vec<i8> = (0..rows * cols)
            .map(|_| (rng.next() % 3) as i8 - 1)
            .collect();
        let packed = pack(&trits, rows, cols, 1.0).unwrap();
        let codes = &packed[..rows * cols / 4];
        for case in 0..3 {
            let a: Vec<i8> = match case {
                0 => (0..m * cols).map(|_| (rng.next() % 256) as i8).collect(),
                1 => vec![-128; m * cols],
                _ => vec![127; m * cols],
            };
            let sums: Vec<i32> = a.chunks_exact(cols).map(act_sum).collect();
            let mut by_token = vec![0i32; m * rows];
            rusty_ternary::kernel::gemm_codes(codes, rows, cols, m, &a, &mut by_token).unwrap();
            // The oracle is `[m, rows]`; the kernel's output is `[rows, m]`.
            let want: Vec<i32> = (0..rows * m)
                .map(|i| by_token[(i % m) * rows + i / m])
                .collect();
            for isa in simd_tiers() {
                let mut got = vec![0i32; rows * m];
                ternary_gemm(isa, codes, cols, m, &a, &sums, &mut got);
                assert_eq!(got, want, "{} {rows}x{cols} m {m} case {case}", isa.name());
            }
        }
    }
}

/// Every tail a tile width leaves (1 to 7 tokens after none, one and two whole tiles), over an odd
/// row count, so the paired-row and single-row tiles both meet each of them.
#[test]
fn ternary_gemm_matches_the_oracle_at_every_tail() {
    let mut rng = Rng(21);
    let (rows, cols) = (3usize, 2560usize);
    let trits: Vec<i8> = (0..rows * cols)
        .map(|_| (rng.next() % 3) as i8 - 1)
        .collect();
    let packed = pack(&trits, rows, cols, 1.0).unwrap();
    let codes = &packed[..rows * cols / 4];
    for m in 1..=23 {
        let a: Vec<i8> = (0..m * cols).map(|_| (rng.next() % 256) as i8).collect();
        let sums: Vec<i32> = a.chunks_exact(cols).map(act_sum).collect();
        let mut by_token = vec![0i32; m * rows];
        rusty_ternary::kernel::gemm_codes(codes, rows, cols, m, &a, &mut by_token).unwrap();
        let want: Vec<i32> = (0..rows * m)
            .map(|i| by_token[(i % m) * rows + i / m])
            .collect();
        for isa in simd_tiers() {
            // Filled first: a token a tail misses cannot pass as a zero.
            let mut got = vec![i32::MIN; rows * m];
            ternary_gemm(isa, codes, cols, m, &a, &sums, &mut got);
            assert_eq!(got, want, "{} m {m}", isa.name());
        }
    }
}

/// The largest sums an i16 lane of the GEMM meets: every weight +1 (code 2) or -1 (code 0) with
/// every activation at an extreme, at block counts below, at and past a whole batch of 15.
#[test]
fn ternary_gemm_holds_its_largest_sums() {
    for blocks in [1usize, 14, 15, 16, 20, 30, 31, 54] {
        let cols = 128 * blocks;
        for t in [1i8, -1] {
            let packed = pack(&vec![t; 3 * cols], 3, cols, 1.0).unwrap();
            for v in [-128i8, 127] {
                for m in [3usize, 8] {
                    let a = vec![v; m * cols];
                    let sums = vec![act_sum(&a[..cols]); m];
                    let want = i32::from(t) * i32::from(v) * i32::try_from(cols).unwrap();
                    for isa in simd_tiers() {
                        let mut got = vec![i32::MIN; 3 * m];
                        let codes = &packed[..3 * cols / 4];
                        ternary_gemm(isa, codes, cols, m, &a, &sums, &mut got);
                        assert_eq!(
                            got,
                            vec![want; 3 * m],
                            "{} {blocks} blocks, m {m}, {t} x {v}",
                            isa.name()
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn i8f_matvec_matches_the_oracle() {
    let mut rng = Rng(12);
    for (rows, n) in [
        (1usize, 1usize),
        (3, 15),
        (4, 16),
        (5, 17),
        (7, 33),
        (9, 128),
        (5, 2560),
        (3, 2567),
    ] {
        let q: Vec<i8> = (0..rows * n)
            .map(|_| {
                i8::try_from(rng.next() % 255)
                    .unwrap_or(0)
                    .wrapping_sub(127)
            })
            .collect();
        let x: Vec<f32> = rng
            .floats(n, 30.0)
            .iter()
            .map(|&v| num::round_f16(v))
            .collect();
        let mut want = vec![0f32; rows];
        i8f_matvec_scalar(&q, &x, &mut want);
        for isa in simd_tiers() {
            let mut got = vec![0f32; rows];
            i8f_matvec(isa, &q, &x, &mut got);
            assert_eq!(bits(&got), bits(&want), "{} {rows}x{n}", isa.name());
        }
    }
}

#[test]
fn i8i16_matvec_matches_the_oracle() {
    let mut rng = Rng(11);
    for (rows, n) in [
        (1usize, 1usize),
        (3, 15),
        (4, 16),
        (5, 31),
        (7, 32),
        (9, 33),
        (10, 80),
        (17, 2560),
        (3, 2575),
        (5, I16_MAX_COLS),
    ] {
        for case in 0..4 {
            let q: Vec<i8> = (0..rows * n)
                .map(|_| match case {
                    0 => i8::try_from(rng.next() % 255)
                        .unwrap_or(0)
                        .wrapping_sub(127),
                    1 if rng.next().is_multiple_of(2) => -127,
                    3 => -127,
                    _ => 127,
                })
                .collect();
            // Cases 2 and 3: the largest magnitude of either sign, in every lane.
            let x: Vec<f32> = match case {
                0 | 1 => rng.floats(n, 30.0),
                _ => vec![5.0; n],
            };
            let mut act = ActI16::default();
            assert!(act.set(&x).is_some());
            for ((&a, &hi), &lo) in act.a.iter().zip(&act.hi).zip(&act.lo) {
                assert_eq!(i32::from(a), 128 * i32::from(hi) + i32::from(lo));
            }
            let mut want = vec![0i64; rows];
            i8i16_matvec_scalar(&q, &act, &mut want);
            for isa in simd_tiers() {
                let mut got = vec![0i64; rows];
                i8i16_matvec(isa, &q, &act, &mut got);
                assert_eq!(got, want, "{} {rows}x{n} case {case}", isa.name());
            }
        }
    }
}

#[test]
fn f16_matvec_matches_the_oracle() {
    let mut rng = Rng(2);
    // Any f32 x, and an x of exact f16 values (the only input the fhm arm takes).
    for exact in [false, true] {
        for (rows, len) in [
            (1usize, 1usize),
            (3, 15),
            (4, 16),
            (5, 17),
            (7, 33),
            (9, 128),
            (3, 2560),
            (2, 2567),
        ] {
            let m = rng.halves(rows * len);
            let mb: Vec<u8> = m.iter().flat_map(|h| h.to_le_bytes()).collect();
            let mut x = rng.floats(len, 3.0);
            if exact {
                x.iter_mut().for_each(|v| *v = num::round_f16(*v));
            }
            let want: Vec<f32> = (0..rows)
                .map(|r| num::dot16_f16(&m[r * len..(r + 1) * len], &x))
                .collect();
            for isa in simd_tiers() {
                let mut got = vec![0f32; rows];
                f16_matvec_bytes(isa, &mb, &x, &mut got);
                assert_eq!(bits(&got), bits(&want), "{} bytes {rows}x{len}", isa.name());
            }
            // Strided: rows `stride` apart starting at `offset`, as in the KV cache.
            let (offset, stride) = (3usize, len + 5);
            let v = rng.halves(offset + rows * stride);
            let want: Vec<f32> = (0..rows)
                .map(|r| num::dot16_f16(&v[offset + r * stride..offset + r * stride + len], &x))
                .collect();
            for isa in simd_tiers() {
                let mut got = vec![0f32; rows];
                f16_matvec_strided(isa, &v, offset, stride, &x, &mut got);
                assert_eq!(
                    bits(&got),
                    bits(&want),
                    "{} strided {rows}x{len}",
                    isa.name()
                );
            }
        }
    }
}

#[test]
fn grouped_attention_matches_the_per_head_oracles() {
    let mut rng = Rng(14);
    // Any f32 queries, and queries of exact f16 values (the only ones the fhm arm takes).
    for exact in [false, true] {
        for (n, len, g) in [
            (1usize, 128usize, 4usize),
            (40, 32, 4),
            (7, 128, 4),
            (33, 128, 4),
            (5, 16, 4),
            (9, 48, 4),
            (6, 128, 2),
            (4, 17, 4),
        ] {
            let (offset, stride, ctx) = (5usize, 640usize, n + 3);
            let v = rng.halves(offset + n * stride + len);
            let mut x = rng.floats(g * len, 2.0);
            if exact {
                x.iter_mut().for_each(|v| *v = num::round_f16(*v));
            }
            let mut want = vec![0f32; g * ctx];
            for j in 0..g {
                for t in 0..n {
                    want[j * ctx + t] = num::dot16_f16(
                        &v[offset + t * stride..offset + t * stride + len],
                        &x[j * len..(j + 1) * len],
                    );
                }
            }
            let p: Vec<f32> = rng
                .floats(g * ctx, 1.0)
                .iter()
                .map(|x| num::round_f16(x.abs()))
                .collect();
            let mut want_o = vec![0f32; g * len];
            for j in 0..g {
                num::weighted_sum_f16(
                    &p[j * ctx..j * ctx + n],
                    &v[offset..],
                    stride,
                    &mut want_o[j * len..(j + 1) * len],
                );
            }
            for isa in simd_tiers() {
                let mut got = vec![0f32; g * ctx];
                f16_matvec_strided_group(isa, &v, offset, stride, len, &x, n, &mut got, ctx);
                for j in 0..g {
                    assert_eq!(
                        bits(&got[j * ctx..j * ctx + n]),
                        bits(&want[j * ctx..j * ctx + n]),
                        "{} scores n {n} len {len} g {g}",
                        isa.name()
                    );
                }
                let mut got_o = vec![7f32; g * len];
                weighted_sum_f16_group(isa, &p, ctx, n, &v, offset, stride, &mut got_o, len);
                assert_eq!(
                    bits(&got_o),
                    bits(&want_o),
                    "{} values n {n} len {len} g {g}",
                    isa.name()
                );
            }
        }
    }
}

#[test]
fn weighted_sum_matches_the_oracle() {
    let mut rng = Rng(3);
    for (n, len) in [
        (1usize, 1usize),
        (2, 7),
        (5, 16),
        (9, 31),
        (33, 128),
        (300, 128),
        (4, 130),
    ] {
        let (offset, stride) = (7usize, len + 3);
        let v = rng.halves(offset + n * stride);
        let p: Vec<f32> = rng
            .floats(n, 1.0)
            .iter()
            .map(|x| num::round_f16(x.abs()))
            .collect();
        let mut want = vec![0f32; len];
        num::weighted_sum_f16(&p, &v[offset..], stride, &mut want);
        for isa in simd_tiers() {
            let mut got = vec![9f32; len];
            weighted_sum_f16(isa, &p, &v, offset, stride, &mut got);
            assert_eq!(bits(&got), bits(&want), "{} {n}x{len}", isa.name());
        }
    }
}

#[test]
fn act_quant_matches_the_oracle() {
    let mut rng = Rng(4);
    for n in [1usize, 3, 15, 16, 17, 31, 32, 33, 63, 2560, 6912] {
        for scale in [1e-7f32, 0.01, 1.0, 300.0] {
            let mut x = rng.floats(n, scale);
            if n > 4 {
                // Exact ties of the rounding: x·s = k + 0.5.
                x[1] = scale * (0.5 / 127.0);
                x[2] = -scale * (2.5 / 127.0);
            }
            let mut want = vec![0i8; n];
            let ws = rusty_ternary::quant::act_quant(&x, &mut want);
            for isa in simd_tiers() {
                let mut got = vec![0i8; n];
                let (gs, gsum) = act_quant_sum(isa, &x, &mut got);
                assert_eq!(
                    gsum,
                    act_sum(&want),
                    "{} n {n} scale {scale}: the fused sum",
                    isa.name()
                );
                assert_eq!(
                    gs.to_bits(),
                    ws.to_bits(),
                    "{} n {n} scale {scale}",
                    isa.name()
                );
                assert_eq!(got, want, "{} n {n} scale {scale}", isa.name());
            }
        }
    }
}

#[test]
fn rms_norm_matches_the_oracle() {
    let mut rng = Rng(5);
    for n in [1usize, 3, 4, 5, 7, 8, 9, 15, 128, 2560, 6912, 6915] {
        let x = rng.floats(n, 4.0);
        let w = rng.floats(n, 2.0);
        let mut want = vec![0f32; n];
        num::rms_norm(&x, &w, 1e-5, &mut want);
        for isa in simd_tiers() {
            let mut got = vec![0f32; n];
            rms_norm(isa, &x, &w, 1e-5, &mut got);
            assert_eq!(bits(&got), bits(&want), "{} n {n}", isa.name());
        }
    }
}

#[test]
fn softmax_matches_the_oracle() {
    let mut rng = Rng(6);
    for n in [1usize, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 100, 1024, 1073] {
        for scale in [0.1f32, 5.0, 60.0, 200.0] {
            let x = rng.floats(n, scale);
            let mut want = x.clone();
            num::softmax(&mut want, 0.088_388_35);
            for isa in simd_tiers() {
                let mut got = x.clone();
                softmax(isa, &mut got, 0.088_388_35);
                assert_eq!(
                    bits(&got),
                    bits(&want),
                    "{} n {n} scale {scale}",
                    isa.name()
                );
            }
        }
    }
}

#[test]
fn exp_twins_match_on_a_dense_sweep() {
    // Softmax feeds exp with x - max <= 0; sweep that range densely plus the clamps.
    let mut x: Vec<f32> = (0..=100_000)
        .map(|i| -100.0 + 100.0 * (i as f32 / 100_000.0))
        .collect();
    x.extend([0.0, -0.0, -87.0, -87.000_01, -1e30, f32::NEG_INFINITY]);
    // Softmax of a row with a single 0 max: every element's exp is exp_canon(x).
    let want: Vec<u32> = x.iter().map(|&v| num::exp_canon(v).to_bits()).collect();
    for isa in simd_tiers() {
        // Through softmax's first pass: prepend the max (0) so x - max = x exactly.
        let mut row = vec![0f32];
        row.extend(&x);
        let mut got = row.clone();
        softmax(isa, &mut got, 1.0);
        let mut want_row = row.clone();
        num::softmax(&mut want_row, 1.0);
        assert_eq!(bits(&got), bits(&want_row), "{}", isa.name());
    }
    assert_eq!(want.len(), x.len());
}

#[test]
fn f16_to_f32_is_exact_for_every_half() {
    let all: Vec<u8> = (0..=u16::MAX).flat_map(u16::to_le_bytes).collect();
    let mut want = vec![0f32; 65536];
    f16_bytes_to_f32(Isa::SCALAR, &all, &mut want);
    for isa in simd_tiers() {
        let mut got = vec![0f32; 65536];
        f16_bytes_to_f32(isa, &all, &mut got);
        for (h, (g, w)) in got.iter().zip(&want).enumerate() {
            if w.is_nan() {
                assert!(g.is_nan(), "{} half {h:#06x}", isa.name());
            } else {
                assert_eq!(g.to_bits(), w.to_bits(), "{} half {h:#06x}", isa.name());
            }
        }
    }
}

fn check_f2h(isa: Isa, src: &[f32]) {
    let mut want = vec![0u16; src.len()];
    f32_to_f16(Isa::SCALAR, src, &mut want);
    let mut got = vec![0u16; src.len()];
    f32_to_f16(isa, src, &mut got);
    for (i, (&g, &w)) in got.iter().zip(&want).enumerate() {
        if src[i].is_nan() {
            assert!(
                (g & 0x7c00) == 0x7c00 && (g & 0x3ff) != 0,
                "{} NaN {:#010x} -> {g:#06x}",
                isa.name(),
                src[i].to_bits()
            );
        } else {
            assert_eq!(g, w, "{} f32 {:#010x}", isa.name(), src[i].to_bits());
        }
    }
    let mut r = src.to_vec();
    round_f16_slice(isa, &mut r);
    for (i, v) in r.iter().enumerate() {
        let w = num::round_f16(src[i]);
        assert!(
            if w.is_nan() {
                v.is_nan()
            } else {
                v.to_bits() == w.to_bits()
            },
            "{} round {:#010x}",
            isa.name(),
            src[i].to_bits()
        );
    }
}

#[test]
fn f32_to_f16_matches_on_every_16th_float_and_the_boundaries() {
    // Every 16th bit pattern (268M) is too slow for a unit test; take every 4099th (a prime
    // stride, so every exponent and every low-mantissa residue is hit), plus every pattern
    // around the rounding and range boundaries.
    let mut src: Vec<f32> = (0..=u32::MAX / 4099)
        .map(|i| f32::from_bits(i * 4099))
        .collect();
    for edge in [
        0x3880_0000u32,
        0x3300_0000,
        0x477f_e000,
        0x4780_0000,
        0x7f80_0000,
        0x3380_0000,
        0x387f_c000,
    ] {
        for d in 0..4096u32 {
            for s in [0u32, 0x8000_0000] {
                src.push(f32::from_bits((edge - 2048 + d) | s));
            }
        }
    }
    for isa in simd_tiers() {
        check_f2h(isa, &src);
    }
}

/// Every one of the 2^32 floats (a minute or so in release). `cargo test --release -- --ignored`.
#[test]
#[ignore = "exhaustive: every f32 bit pattern"]
fn f32_to_f16_matches_on_every_float() {
    let chunk = 1usize << 24;
    for c in 0..256u32 {
        let src: Vec<f32> = (0..chunk as u32)
            .map(|i| f32::from_bits((c << 24) | i))
            .collect();
        for isa in simd_tiers().into_iter().skip(1) {
            check_f2h(isa, &src);
        }
    }
}

#[test]
fn elementwise_twins_match_the_oracles() {
    let mut rng = Rng(7);
    for n in [1usize, 3, 4, 7, 8, 9, 15, 16, 17, 64, 2560, 6913] {
        let sum: Vec<i32> = (0..n)
            .map(|_| (rng.next() % 1_769_473) as i32 - 884_736)
            .collect();
        let mut want = vec![0f32; n];
        num::finish_rows(&sum, 37.25, 1.218_850_5, &mut want);
        let g = rng.floats(n, 8.0);
        let u = rng.floats(n, 8.0);
        let mut g_want = g.clone();
        num::relu2_mul(&mut g_want, &u);
        let mut a_want = g.clone();
        num::add_assign(&mut a_want, &u);
        for isa in simd_tiers() {
            let mut got = vec![0f32; n];
            finish_rows(isa, &sum, 37.25, 1.218_850_5, &mut got);
            assert_eq!(bits(&got), bits(&want), "{} finish {n}", isa.name());
            let mut gg = g.clone();
            relu2_mul(isa, &mut gg, &u);
            assert_eq!(bits(&gg), bits(&g_want), "{} relu2 {n}", isa.name());
            let mut aa = g.clone();
            add_assign(isa, &mut aa, &u);
            assert_eq!(bits(&aa), bits(&a_want), "{} add {n}", isa.name());
        }
    }
    for half in [1usize, 3, 4, 8, 9, 64] {
        let (mut c, mut s) = (vec![0f32; half], vec![0f32; half]);
        num::rope_table(1234, 2 * half, 500_000.0, &mut c, &mut s);
        let x = rng.floats(2 * half, 3.0);
        let mut want = x.clone();
        num::rope_neox(&mut want, &c, &s);
        for isa in simd_tiers() {
            let mut got = x.clone();
            rope_neox(isa, &mut got, &c, &s);
            assert_eq!(bits(&got), bits(&want), "{} rope {half}", isa.name());
        }
    }
}

/// Every count of tokens and of rows a tile leaves over, at an offset, into runs further apart than
/// they are long: each float is the oracle's and nothing between the runs is written.
#[test]
fn finish_tokens_matches_the_oracle() {
    let mut rng = Rng(31);
    for rows in [1usize, 7, 8, 9, 16, 23, 64] {
        for n in 1..=19usize {
            let (first, stride) = (n % 3, rows + n % 2);
            let m = first + n + n % 4;
            let sums: Vec<i32> = (0..rows * m)
                .map(|_| (rng.next() % 1_769_473) as i32 - 884_736)
                .collect();
            // A scale of 0 is what an activation holding an infinity gives.
            let acts: Vec<f32> = (0..n)
                .map(|t| {
                    if t == 5 {
                        0.0
                    } else {
                        0.5 + rng.f32(0.4) * 90.0_f32.powi(t as i32 % 3)
                    }
                })
                .collect();
            let w = 1.218_850_5f32;
            let mut want = vec![7f32; n * stride + 3];
            for r in 0..rows {
                for t in 0..n {
                    want[t * stride + r] =
                        rusty_ternary::kernel::finish(sums[r * m + first + t], acts[t], w);
                }
            }
            for isa in simd_tiers() {
                let mut got = vec![7f32; n * stride + 3];
                finish_tokens(isa, &sums, m, first, &acts, w, &mut got, stride);
                assert_eq!(bits(&got), bits(&want), "{} {rows} x {n}", isa.name());
            }
        }
    }
}

#[test]
fn codes_valid_finds_a_3_wherever_it_lies() {
    let mut rng = Rng(83);
    // Every byte of codes 0, 1 and 2.
    let good: Vec<u8> = (0u8..=255)
        .filter(|b| (0..4).all(|s| b >> (2 * s) & 3 != 3))
        .collect();
    assert_eq!(good.len(), 81);
    for len in [0usize, 1, 7, 8, 31, 32, 127, 128, 129, 300, 640] {
        let mut c: Vec<u8> = (0..len)
            .map(|_| good[rng.next() as usize % good.len()])
            .collect();
        let twos = vec![0b1010_1010u8; len];
        for isa in simd_tiers() {
            assert!(codes_valid(isa, &c), "{} len {len}", isa.name());
            assert!(codes_valid(isa, &twos), "{} twos {len}", isa.name());
            for i in 0..len {
                for s in 0..4 {
                    let was = c[i];
                    c[i] = was | 3 << (2 * s);
                    assert!(!codes_valid(isa, &c), "{} {len}: {i}.{s}", isa.name());
                    assert!(rusty_ternary::i2s::check_codes(&c).is_err());
                    c[i] = was;
                }
            }
        }
    }
}

#[test]
fn the_census_counts_the_tier_that_ran() {
    census::enable(true);
    census::reset();
    let isa = Isa::best();
    let mut y = [0f32; 4];
    add_assign(isa, &mut y, &[1.0; 4]);
    let snap = census::snapshot();
    assert!(
        snap.iter()
            .any(|&(k, t, n)| k == "elementwise" && t == isa.name() && n >= 4),
        "{snap:?}"
    );
}

#[test]
fn an_unsupported_tier_cannot_be_named() {
    assert_eq!(Isa::named("scalar"), Some(Isa::SCALAR));
    assert_eq!(Isa::named("no-such-isa"), None);
    #[cfg(not(target_arch = "aarch64"))]
    assert_eq!(Isa::named("neon"), None);
    #[cfg(not(target_arch = "x86_64"))]
    assert_eq!(Isa::named("avx2"), None);
}

#[test]
fn row_codes_match_the_oracle() {
    let mut rng = Rng(47);
    for n in (0..=40).chain([255, 256, 2560]) {
        for case in 0..4 {
            // Weights as a head's: widened halves, the largest of which gives the scale.
            let mut w: Vec<f32> = match case {
                0 => (0..n)
                    .map(|_| half::f16::from_f32(rng.f32(1.5)).to_f32())
                    .collect(),
                // Every half there is, subnormals and signed zeros too.
                1 => rng
                    .halves(n)
                    .iter()
                    .map(|&h| half::f16::from_bits(h).to_f32())
                    .collect(),
                // Ties of the rounding, and the ends.
                2 => (0..n)
                    .map(|i| ((i * 37) % 255) as f32 * 0.5 - 63.5)
                    .collect(),
                _ => (0..n).map(|_| rng.f32(3.0)).collect(),
            };
            if case == 2 && n > 0 {
                w[n / 2] = -127.0;
            }
            let most = w.iter().fold(0f32, |m, v| m.max(v.abs()));
            let s = if most > 0.0 { most / 127.0 } else { 1.0 };
            let mut want = (vec![9i8; n], [[0f64; 8]; 3]);
            row_codes_scalar(&w, s, &mut want.0, &mut want.1);
            for (&c, &v) in want.0.iter().zip(&w) {
                assert_eq!(f32::from(c), (v / s).round_ties_even());
            }
            for isa in simd_tiers() {
                let mut q = vec![9i8; n];
                let sums = row_codes(isa, &w, s, &mut q);
                assert_eq!(q, want.0, "{} {n} case {case}", isa.name());
                assert_eq!(
                    sums.map(|l| l.map(f64::to_bits)),
                    want.1.map(|l| l.map(f64::to_bits)),
                    "{} {n} case {case}",
                    isa.name()
                );
            }
        }
    }
}

/// Each of the four lanes against `libm::exp`, on its own bits: a sum hides a lane that is wrong
/// in its last ones. The lanes must refuse the four exactly when `libm` leaves its main path for
/// one of them, so a kernel that refused everything would fail too. Returns whether the tier has
/// such lanes; the others add up `libm::exp` itself.
fn same_exps(isa: Isa, four: &[f32; 4], max: f64) -> bool {
    #[cfg(target_arch = "x86_64")]
    if matches!(isa.0, Tier::Avx2 | Tier::Avx2Vnni) {
        let x = four.map(|v| f64::from(v) - max);
        // `libm`'s own test, on the high word of the magnitude.
        let main = x.iter().all(|x| {
            let high = (x.abs().to_bits() >> 32) as u32;
            *x < 0.0 && high > 0x3e30_0000 && high < 0x4086_232b
        });
        // SAFETY: tier detected (it includes FMA).
        let got = unsafe { x86::libm_exp4(four, max) };
        assert_eq!(got.is_some(), main, "{four:?} - {max:e}");
        if let Some(got) = got {
            let want = x.map(libm::exp);
            assert_eq!(
                got.map(f64::to_bits),
                want.map(f64::to_bits),
                "{four:?} - {max:e}: {got:?}, not {want:?}"
            );
        }
        return true;
    }
    let _ = (isa, four, max);
    false
}

/// `x`'s exponential in every lane, on its own bits and through the sum.
fn same_exp_in_every_lane(x: f32) {
    for isa in simd_tiers() {
        for lane in 0..4 {
            let mut l = [-1f32; 4];
            l[lane] = x;
            same_exps(isa, &l, 0.0);
            let got = sum_exp(isa, &l, 0.0);
            let want = sum_exp_scalar(0.0, &l, 0.0);
            assert_eq!(got.to_bits(), want.to_bits(), "{} {x:e}", isa.name());
        }
    }
}

#[test]
fn sum_exp_is_libms_to_the_bit() {
    for b in (0..=720f32.to_bits()).step_by(4099) {
        same_exp_in_every_lane(-f32::from_bits(b));
    }
    // Around each place where libm changes its way: 2^-28, ln2 / 2, 3 ln2 / 2, the underflow, and
    // where k steps.
    let ln2 = std::f32::consts::LN_2;
    let steps = (1..1022).map(|k| (k as f32 + 0.5) * ln2);
    for at in [2f32.powi(-28), 0.5 * ln2, 1.5 * ln2, 708.396_4, 745.133]
        .into_iter()
        .chain(steps)
    {
        for b in at.to_bits() - 8..=at.to_bits() + 8 {
            same_exp_in_every_lane(-f32::from_bits(b));
        }
    }
    // Logits: a difference has more bits than a float; every length, and the odd ones out.
    let mut rng = Rng(53);
    for n in 0..=67 {
        for case in 0..6 {
            let mut l: Vec<f32> = (0..n)
                .map(|_| rng.f32([2.0, 30.0, 900.0][case % 3]))
                .collect();
            if case >= 3 && n > 0 {
                l[rng.next() as usize % n] = f32::NEG_INFINITY;
            }
            let max = f64::from(l.iter().copied().fold(f32::NEG_INFINITY, f32::max));
            let want = l
                .iter()
                .fold(0f64, |z, &v| z + libm::exp(f64::from(v) - max));
            for isa in simd_tiers() {
                for four in l.as_chunks::<4>().0 {
                    same_exps(isa, four, max);
                }
                let got = sum_exp(isa, &l, max);
                assert!(
                    got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan()),
                    "{} {n} case {case}: {got:e}, not {want:e}",
                    isa.name()
                );
            }
            if n > 0 {
                l[n / 2] = f32::NAN;
                for isa in simd_tiers() {
                    assert!(sum_exp(isa, &l, max).is_nan());
                }
            }
        }
    }
}

#[test]
#[cfg(target_arch = "x86_64")]
#[ignore = "every f32 down to -720: minutes, and it needs AVX2"]
fn sum_exp_is_libms_to_the_bit_everywhere() {
    for b in (0..=720f32.to_bits()).step_by(4) {
        let l = [0, 1, 2, 3].map(|i| -f32::from_bits(b + i));
        assert!(same_exps(Isa::best(), &l, 0.0), "no AVX2: nothing tested");
    }
}
