//! Winograd F(2x2, 3x3) for the stride-1 dense 3x3 convolutions — vein 1.
//!
//! # The arithmetic
//!
//! A 2x2 output tile of a 3x3 convolution needs a 4x4 input tile. Winograd's
//! minimal filtering computes it with 16 multiplies per (c_out, c_in) instead
//! of 36: transform the input tile (`V = Bᵀ d B`), the filter once (`U = G g
//! Gᵀ`, cached), multiply element-wise across channels — which, over all
//! tiles, is 16 ordinary GEMMs `U[ξ] (Co x Ci) @ V[ξ] (Ci x T)` — and
//! transform back (`Y = Aᵀ M A`). The GEMM work drops by 2.25x; the
//! transforms are adds and a handful of halvings.
//!
//! ```text
//! Bᵀ = [ 1  0 -1  0 ]    G = [ 1    0    0  ]    Aᵀ = [ 1  1  1  0 ]
//!      [ 0  1  1  0 ]        [ 1/2  1/2  1/2]         [ 0  1 -1 -1 ]
//!      [ 0 -1  1  0 ]        [ 1/2 -1/2  1/2]
//!      [ 0  1  0 -1 ]        [ 0    0    1  ]
//! ```
//!
//! # What this changes
//!
//! The RESULT. The sums are reassociated and the filter is pre-scaled by one
//! half, so the output differs from the im2col+GEMM path in the last bits —
//! F(2x2, 3x3) has the mildest constants of the family and the error is a few
//! ulp, but it is not zero. This is the one vein in the campaign whose gate is
//! the full-graph oracle's tolerance (`tests/oracles.rs`), not byte identity.
//! `FFAI_DIANA_NO_WINOGRAD=1` restores the GEMM path for A/B.
//!
//! # Where it pays
//!
//! The transforms cost ~10 instructions per input element per channel and
//! ~8 per output element per channel, independent of the other channel count,
//! while the GEMM saving scales with `Ci * Co`. So there is a width below
//! which the transforms cost more than the GEMM saves, and convolutions
//! narrower than [`MIN_CHANNELS`] stay on the GEMM path. The first version,
//! which gathered its tiles one scalar at a time, broke even only at 64.

use candle_core::{Result, Tensor};

/// `FFAI_DIANA_NO_WINOGRAD=1` restores the im2col + GEMM path.
pub fn enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("FFAI_DIANA_NO_WINOGRAD").is_none())
}

/// Smallest `min(c_in, c_out)` the transform overhead is paid back at.
pub const MIN_CHANNELS: usize = 16;

/// Whether this convolution takes the Winograd path.
#[must_use]
pub fn applies(c_in: usize, c_out: usize, stride: usize) -> bool {
    enabled() && stride == 1 && c_in.min(c_out) >= MIN_CHANNELS
}

/// 3x3, stride 1, padding 1 via F(2x2, 3x3). `x: (1, Ci, H, W)`, `weight:
/// (Co, Ci, 3, 3)`. Returns `(1, Co, H, W)` with bias and `SiLU` applied by
/// the shared in-place epilogue.
pub fn conv3x3_winograd(x: &Tensor, weight: &Tensor, bias: Option<&Tensor>, act: bool, res: Option<&Tensor>) -> Result<Tensor> {
    let (n, _, h, w) = x.dims4()?;
    let c_out = weight.dim(0)?;
    let avx2 = crate::silu::avx2_enabled();
    let m = products(x, weight, avx2)?;
    // Y: (Co, H*W)
    let y = crate::cpuop::SliceOp::new("ffai-winograd-out", move |ms, _| {
        // SAFETY: `output_transform` writes every (co, oy, ox).
        #[allow(unsafe_code)]
        let mut out = unsafe { crate::cpuop::uninit_f32(c_out * h * w) };
        output_transform(ms, c_out, h, w, &mut out, avx2);
        Ok((out, (c_out, h * w).into()))
    })
    .run(&m)?;
    let bias_v = match bias {
        Some(b) => Some(crate::cpuop::bias_vec(b)?),
        None => None,
    };
    let y = match res {
        Some(r) => crate::epilogue::apply_residual(y, bias_v, h * w, act, &r.reshape((c_out, h * w))?)?,
        None => crate::epilogue::apply(y, bias_v, h * w, act)?,
    };
    y.reshape((n, c_out, h, w))
}

/// The raw convolution (no bias, no activation) written into channels
/// `c0 .. c0 + Co` of `dst`, a contiguous `(C, H*W)` buffer that `x` may be
/// another part of.
pub(crate) fn conv3x3_winograd_into(x: &Tensor, weight: &Tensor, dst: &Tensor, c0: usize) -> Result<()> {
    let (_, _, h, w) = x.dims4()?;
    let c_out = weight.dim(0)?;
    let avx2 = crate::silu::avx2_enabled();
    let m = products(x, weight, avx2)?;
    dst.inplace_op2(&m, &OutputInto { c0, c_out, h, w, avx2 })
}

struct OutputInto {
    c0: usize,
    c_out: usize,
    h: usize,
    w: usize,
    avx2: bool,
}

impl candle_core::InplaceOp2 for OutputInto {
    fn name(&self) -> &'static str {
        "ffai-winograd-out-into"
    }

    fn cpu_fwd(
        &self,
        s1: &mut candle_core::CpuStorage,
        l1: &candle_core::Layout,
        s2: &candle_core::CpuStorage,
        l2: &candle_core::Layout,
    ) -> Result<()> {
        let ms = crate::cpuop::contiguous_f32(s2, l2)?;
        let candle_core::CpuStorage::F32(buf) = s1 else {
            candle_core::bail!("winograd output: expected f32 storage");
        };
        let Some((lo, hi)) = l1.contiguous_offsets() else {
            candle_core::bail!("winograd output: non-contiguous destination");
        };
        let Self { c0, c_out, h, w, avx2 } = *self;
        let hw = h * w;
        let Some(slot) = buf[lo..hi].get_mut(c0 * hw..(c0 + c_out) * hw) else {
            candle_core::bail!("winograd output: channels {c0}+{c_out} of {hw} outside {} elements", hi - lo);
        };
        output_transform(ms, c_out, h, w, slot, avx2);
        Ok(())
    }
}

/// `M (16, Co, T)`: transform the input, multiply by the cached filter.
fn products(x: &Tensor, weight: &Tensor, avx2: bool) -> Result<Tensor> {
    let (n, c_in, h, w) = x.dims4()?;
    debug_assert_eq!(n, 1, "batch 1 is the only shape this engine runs");
    let c_out = weight.dim(0)?;
    let t = h.div_ceil(2) * w.div_ceil(2);

    // V: (16, Ci, T)
    let v = crate::profile::timed(|p| &p.im2col, || {
        crate::cpuop::SliceOp::new("ffai-winograd-in", move |xs, _| {
            Ok((input_transform(xs, c_in, h, w, avx2), (16, c_in, t).into()))
        })
        .run(x)
    })?;
    // U: (16, Co, Ci), once per weight.
    let u = filter_cached(weight, c_out, c_in)?;
    // M: (16, Co, T) — sixteen GEMMs in one batched call.
    crate::profile::timed(|p| &p.gemm, || crate::cpuop::matmul2_batched(&u, &v))
}

/// Split one source row into padded halves of `w.div_ceil(2) + 1` floats:
/// `o = [0, row[1], row[3], ..]` and `e = [row[0], row[2], ..]`, zero from the
/// end of the data on.
///
/// `avx2` asks for the vector form; the caller has checked the CPU for it.
fn split_row(row: &[f32], e: &mut [f32], o: &mut [f32], avx2: bool) {
    let w = row.len();
    // Only the PAD cells are zeroed; the data cells are written by the
    // split. Both rows were zero-filled in full and then overwritten
    // — two constant fills of the input per convolution.
    let half = w / 2;
    {
        let (ed, od) = (&mut e[..half], &mut o[1..=half]);
        #[cfg(target_arch = "x86_64")]
        if avx2 && half >= 8 {
            // SAFETY: `row` holds `2 * half` floats, both halves `half`; the
            // caller checked AVX2.
            #[allow(unsafe_code)]
            unsafe {
                crate::winograd_x86::split_pairs_avx2(half, row.as_ptr(), ed.as_mut_ptr(), od.as_mut_ptr());
            }
            split_row_ends(row, e, o);
            return;
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = avx2;
        for ((ed, od), pair) in ed.iter_mut().zip(od.iter_mut()).zip(row.chunks_exact(2)) {
            *ed = pair[0];
            *od = pair[1];
        }
    }
    split_row_ends(row, e, o);
}

/// The cells of a split row that hold no pair: the pads, and the last sample
/// of an odd width.
#[inline]
fn split_row_ends(row: &[f32], e: &mut [f32], o: &mut [f32]) {
    let w = row.len();
    let half = w / 2;
    o[0] = 0.0;
    o[half + 1..].fill(0.0);
    if w % 2 == 1 {
        e[half] = row[w - 1];
        e[half + 1..].fill(0.0);
    } else {
        e[half..].fill(0.0);
    }
}

/// `V[ξ][ci][tile] = (Bᵀ d B)[ξ]` for every channel and 4x4 input tile (zero
/// padded by one on every side), laid out `(16, Ci, T)`. `avx2` says the CPU
/// has it.
#[cfg(target_arch = "x86_64")]
fn input_transform(xs: &[f32], c_in: usize, h: usize, w: usize, avx2: bool) -> Vec<f32> {
    use crate::winograd_x86::{self, sse2, Forward};
    let avx2 = avx2 && w >= winograd_x86::AVX2_MIN_WIDTH;
    let (th, tw) = (h.div_ceil(2), w.div_ceil(2));
    let t = th * tw;
    let n = 16 * c_in * t;
    // SAFETY: `forward` writes all sixteen planes of every channel.
    #[allow(unsafe_code)]
    let mut v = unsafe { crate::cpuop::uninit_f32(n) };
    if n == 0 {
        return v;
    }
    let pw = tw + 1;
    // The last row stays zero: it stands for the rows above and below.
    let mut odd = vec![0f32; (h + 1) * pw];
    let mut even = vec![0f32; (h + 1) * pw];
    let mut tmp = vec![0f32; 16 * tw];
    let out = v.as_mut_ptr();
    for (ci, plane) in xs[..c_in * h * w].chunks_exact(h * w).enumerate() {
        for ((row, e), o) in plane.chunks_exact(w).zip(even.chunks_exact_mut(pw)).zip(odd.chunks_exact_mut(pw)) {
            split_row(row, e, o, avx2);
        }
        // SAFETY: `odd`, `even` and `tmp` are sized just above as `Forward`
        // asks; output plane `k` of channel `ci` is `k * c_in * t + ci * t ..`
        // `+ t`, inside `v` for `k < 16`; SSE2 is part of `x86_64`
        // and `avx2` was checked by the caller.
        #[allow(unsafe_code)]
        unsafe {
            let p = Forward {
                odd: odd.as_ptr(),
                even: even.as_ptr(),
                tmp: tmp.as_mut_ptr(),
                out: out.add(ci * t),
                stride: c_in * t,
                h,
                th,
                tw,
            };
            if avx2 {
                winograd_x86::avx2::forward(&p);
            } else {
                sse2::forward(&p);
            }
        }
    }
    v
}

/// `Y = Aᵀ M A` per (co, tile), written over the whole of `out: (Co, H, W)`.
/// `avx2` says the CPU has it.
#[cfg(target_arch = "x86_64")]
fn output_transform(ms: &[f32], c_out: usize, h: usize, w: usize, out: &mut [f32], avx2: bool) {
    use crate::winograd_x86::{self, sse2, Inverse};
    let avx2 = avx2 && w >= winograd_x86::AVX2_MIN_WIDTH;
    let (th, tw) = (h.div_ceil(2), w.div_ceil(2));
    let t = th * tw;
    let ms = &ms[..16 * c_out * t];
    let out = &mut out[..c_out * h * w];
    if out.is_empty() {
        return;
    }
    let mut tmp = vec![0f32; 10 * tw];
    for (co, plane) in out.chunks_exact_mut(h * w).enumerate() {
        // SAFETY: input plane `k` of channel `co` is `k * c_out * t + co * t ..`
        // `+ t`, inside `ms` for `k < 16`; `tmp` is sized just above; `plane`
        // is exactly `h * w`; SSE2 is part of `x86_64` and `avx2` was checked
        // by the caller.
        #[allow(unsafe_code)]
        unsafe {
            let p = Inverse {
                m: ms.as_ptr().add(co * t),
                stride: c_out * t,
                tmp: tmp.as_mut_ptr(),
                out: plane.as_mut_ptr(),
                h,
                w,
                th,
                tw,
            };
            if avx2 {
                winograd_x86::avx2::inverse(&p);
            } else {
                sse2::inverse(&p);
            }
        }
    }
}

#[cfg(not(target_arch = "x86_64"))]
fn input_transform(xs: &[f32], c_in: usize, h: usize, w: usize, _avx2: bool) -> Vec<f32> {
    input_transform_portable(xs, c_in, h, w)
}

#[cfg(not(target_arch = "x86_64"))]
fn output_transform(ms: &[f32], c_out: usize, h: usize, w: usize, out: &mut [f32], _avx2: bool) {
    output_transform_portable(ms, c_out, h, w, out);
}

/// The forward transform in safe Rust: the only form off `x86_64`, and the
/// oracle of the vector form there.
///
/// Structure-of-arrays over the tiles of one tile row: with each source row
/// split into its even and odd samples, the four columns of every tile are
/// four CONTIGUOUS slices over `tx` (`d[r][0] = odd[tx-1]`, `d[r][1] =
/// even[tx]`, `d[r][2] = odd[tx]`, `d[r][3] = even[tx+1]`), so the whole
/// transform is 32 slice-wide adds per tile row and vectorizes. The first
/// version gathered 4x4 scalars per tile through `Option` rows and measured
/// slower than the GEMM it displaced.
#[cfg(any(test, not(target_arch = "x86_64")))]
fn input_transform_portable(xs: &[f32], c_in: usize, h: usize, w: usize) -> Vec<f32> {
    let (th, tw) = (h.div_ceil(2), w.div_ceil(2));
    let t = th * tw;
    let hw = h * w;
    // SAFETY: every (k, l, ci, ty, tx) entry is written by the loops below.
    #[allow(unsafe_code)]
    let mut v = unsafe { crate::cpuop::uninit_f32(16 * c_in * t) };
    // Per source row, padded so every tap of every tile is in bounds:
    // odd_p = [0, row[1], row[3], ...], even_p = [row[0], row[2], ..., 0].
    // Both `tw + 1` long; `tw + 1 >= ceil(w/2) + 1` covers `tx + 1 <= tw`.
    let pw = tw + 1;
    let mut odd_p = vec![0f32; h * pw];
    let mut even_p = vec![0f32; h * pw];
    let zero = vec![0f32; pw];
    let mut tmp = vec![0f32; 16 * tw];
    for ci in 0..c_in {
        let plane = &xs[ci * hw..(ci + 1) * hw];
        for (y, row) in plane.chunks_exact(w).enumerate() {
            let (o, e) = (&mut odd_p[y * pw..(y + 1) * pw], &mut even_p[y * pw..(y + 1) * pw]);
            split_row(row, e, o, false);
        }
        for ty in 0..th {
            // The four source rows of this tile row, resolved ONCE: the odd
            // and even split of each, or the zero row above/below the image.
            let mut od: [&[f32]; 4] = [&zero; 4];
            let mut ev: [&[f32]; 4] = [&zero; 4];
            for r in 0..4 {
                let sy = 2 * ty as isize + r as isize - 1;
                if sy >= 0 && (sy as usize) < h {
                    let sy = sy as usize;
                    od[r] = &odd_p[sy * pw..(sy + 1) * pw];
                    ev[r] = &even_p[sy * pw..(sy + 1) * pw];
                }
            }
            // d[r][c] over tx: c = 0 -> odd[0..tw], 1 -> even[0..tw],
            // 2 -> odd[1..tw+1], 3 -> even[1..tw+1].
            let d = |r: usize, c: usize| -> &[f32] {
                let (src, off) = (if c % 2 == 0 { od[r] } else { ev[r] }, c / 2);
                &src[off..off + tw]
            };
            // Sixteen disjoint scratch rows, split once.
            let mut tk: [&mut [f32]; 16] = {
                let mut rest: &mut [f32] = &mut tmp[..16 * tw];
                let mut out: [&mut [f32]; 16] = [
                    &mut [], &mut [], &mut [], &mut [], &mut [], &mut [], &mut [], &mut [],
                    &mut [], &mut [], &mut [], &mut [], &mut [], &mut [], &mut [], &mut [],
                ];
                for slot in &mut out {
                    let (head, tail) = rest.split_at_mut(tw);
                    *slot = head;
                    rest = tail;
                }
                out
            };
            // tmp[k][c] = (Bᵀ d)[k][c]: rows combined, per column c.
            for c in 0..4 {
                let (d0, d1, d2, d3) = (d(0, c), d(1, c), d(2, c), d(3, c));
                // tk[k * 4 + c] for k in 0..4 — four disjoint rows of the
                // scratch, reached through one split of the slice array.
                let (lo, hi) = tk.split_at_mut(8);
                let (q0, q1) = lo.split_at_mut(4);
                let (q2, q3) = hi.split_at_mut(4);
                let (t0, t1, t2, t3) = (&mut *q0[c], &mut *q1[c], &mut *q2[c], &mut *q3[c]);
                for (((t0, t1), (t2, t3)), ((d0, d1), (d2, d3))) in t0
                    .iter_mut()
                    .zip(t1.iter_mut())
                    .zip(t2.iter_mut().zip(t3.iter_mut()))
                    .zip(d0.iter().zip(d1).zip(d2.iter().zip(d3)))
                {
                    *t0 = d0 - d2;
                    *t1 = d1 + d2;
                    *t2 = d2 - d1;
                    *t3 = d1 - d3;
                }
            }
            // V[k][l] = (tmp B)[k][l]: columns combined, per row k.
            let s = c_in * t;
            let base = ci * t + ty * tw;
            for k in 0..4 {
                let (c0, c1, c2, c3) = (&*tk[k * 4], &*tk[k * 4 + 1], &*tk[k * 4 + 2], &*tk[k * 4 + 3]);
                let (o0, rest) = v[(k * 4) * s + base..].split_at_mut(s);
                let (o1, rest) = rest.split_at_mut(s);
                let (o2, o3) = rest.split_at_mut(s);
                for (((o0, o1), (o2, o3)), ((c0, c1), (c2, c3))) in o0[..tw]
                    .iter_mut()
                    .zip(o1[..tw].iter_mut())
                    .zip(o2[..tw].iter_mut().zip(o3[..tw].iter_mut()))
                    .zip(c0.iter().zip(c1).zip(c2.iter().zip(c3)))
                {
                    *o0 = c0 - c2;
                    *o1 = c1 + c2;
                    *o2 = c2 - c1;
                    *o3 = c1 - c3;
                }
            }
        }
    }
    v
}

/// The inverse transform in safe Rust; same role as
/// [`input_transform_portable`].
///
/// Same structure-of-arrays: for one (co, ty) the sixteen `M[ξ]` are
/// contiguous slices over `tx`, the 2x2 results are four slices, and each
/// output row is the interleave of two of them.
#[cfg(any(test, not(target_arch = "x86_64")))]
fn output_transform_portable(ms: &[f32], c_out: usize, h: usize, w: usize, out: &mut [f32]) {
    let (th, tw) = (h.div_ceil(2), w.div_ceil(2));
    let t = th * tw;
    let hw = h * w;
    let s = c_out * t;
    let mut tmp = vec![0f32; 8 * tw];
    let mut y = vec![0f32; 4 * tw];
    for co in 0..c_out {
        let o = &mut out[co * hw..(co + 1) * hw];
        for ty in 0..th {
            let base = co * t + ty * tw;
            let m = |k: usize, c: usize| -> &[f32] { &ms[(k * 4 + c) * s + base..(k * 4 + c) * s + base + tw] };
            // tmp[r][c] = (Aᵀ m)[r][c]
            for c in 0..4 {
                let (m0, m1, m2, m3) = (m(0, c), m(1, c), m(2, c), m(3, c));
                let (a, b) = tmp.split_at_mut(4 * tw);
                let (a, b) = (&mut a[c * tw..(c + 1) * tw], &mut b[c * tw..(c + 1) * tw]);
                for x in 0..tw {
                    a[x] = m0[x] + m1[x] + m2[x];
                    b[x] = m1[x] - m2[x] - m3[x];
                }
            }
            // y[r][l] = (tmp A)[r][l]
            for r in 0..2 {
                let tr = &tmp[r * 4 * tw..(r + 1) * 4 * tw];
                let (c0, c1, c2, c3) = (&tr[..tw], &tr[tw..2 * tw], &tr[2 * tw..3 * tw], &tr[3 * tw..4 * tw]);
                let (y0, y1) = y[r * 2 * tw..(r + 1) * 2 * tw].split_at_mut(tw);
                for x in 0..tw {
                    y0[x] = c0[x] + c1[x] + c2[x];
                    y1[x] = c1[x] - c2[x] - c3[x];
                }
            }
            // Interleave into the two output rows (the second may not exist
            // for odd `h`; the last column may not for odd `w`).
            for r in 0..2 {
                let oy = 2 * ty + r;
                if oy >= h {
                    break;
                }
                let row = &mut o[oy * w..(oy + 1) * w];
                let (y0, y1) = (&y[r * 2 * tw..r * 2 * tw + tw], &y[r * 2 * tw + tw..(r + 1) * 2 * tw]);
                let full = w / 2;
                for (x, pair) in row.chunks_exact_mut(2).enumerate().take(full) {
                    pair[0] = y0[x];
                    pair[1] = y1[x];
                }
                if w % 2 == 1 {
                    row[w - 1] = y0[full];
                }
            }
        }
    }
}

/// `U = G g Gᵀ` for every (co, ci), laid out `(16, Co, Ci)`, cached per weight.
fn filter_cached(weight: &Tensor, c_out: usize, c_in: usize) -> Result<Tensor> {
    use std::collections::HashMap;
    use std::sync::Mutex;
    static CACHE: Mutex<Option<HashMap<candle_core::TensorId, Tensor>>> = Mutex::new(None);

    let key = weight.id();
    let mut g = CACHE.lock().unwrap();
    let map = g.get_or_insert_with(HashMap::new);
    if let Some(t) = map.get(&key) {
        return Ok(t.clone());
    }
    let ws = crate::cpuop::bias_vec(weight)?;
    let mut u = vec![0f32; 16 * c_out * c_in];
    let s = c_out * c_in;
    for co in 0..c_out {
        for ci in 0..c_in {
            let g9 = &ws[(co * c_in + ci) * 9..(co * c_in + ci) * 9 + 9];
            let gm = [[g9[0], g9[1], g9[2]], [g9[3], g9[4], g9[5]], [g9[6], g9[7], g9[8]]];
            // tmp = G g (4x3)
            let mut tmp = [[0f32; 3]; 4];
            for c in 0..3 {
                tmp[0][c] = gm[0][c];
                tmp[1][c] = 0.5 * (gm[0][c] + gm[1][c] + gm[2][c]);
                tmp[2][c] = 0.5 * (gm[0][c] - gm[1][c] + gm[2][c]);
                tmp[3][c] = gm[2][c];
            }
            // u = tmp Gᵀ (4x4)
            for r in 0..4 {
                let (a, b, c) = (tmp[r][0], tmp[r][1], tmp[r][2]);
                let row = [a, 0.5 * (a + b + c), 0.5 * (a - b + c), c];
                for (col, &val) in row.iter().enumerate() {
                    u[(r * 4 + col) * s + co * c_in + ci] = val;
                }
            }
        }
    }
    let t = Tensor::from_vec(u, (16, c_out, c_in), weight.device())?;
    map.insert(key, t.clone());
    Ok(t)
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;

    /// Uniform noise in `-2..2` with some signed zeros, from a fixed seed.
    fn noise(n: usize, seed: u32) -> Vec<f32> {
        let mut s = seed | 1;
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                match s % 11 {
                    0 => 0.0,
                    1 => -0.0,
                    _ => (s >> 8) as f32 / (1u32 << 22) as f32 - 2.0,
                }
            })
            .collect()
    }

    /// The planes every transform must agree on: each remainder of a vector
    /// in both directions, widths below one vector, odd and even sizes, and
    /// the shapes the models use.
    fn plane_sizes() -> Vec<(usize, usize)> {
        let mut v: Vec<(usize, usize)> = (1..=40).map(|w| (1 + w % 5, w)).collect();
        v.extend((1..=9).map(|h| (h, 10)));
        v.extend([(15, 20), (30, 40), (15, 27), (20, 80)]);
        v
    }

    #[test]
    fn transforms_match_scalar() {
        for (i, (h, w)) in plane_sizes().into_iter().enumerate() {
            let c = 1 + i % 3;
            let xs = noise(c * h * w, 1 + i as u32);
            let ms = noise(16 * c * h.div_ceil(2) * w.div_ceil(2), 1000 + i as u32);
            let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            let forward = bits(&input_transform_portable(&xs, c, h, w));
            let mut want = vec![f32::NAN; c * h * w];
            output_transform_portable(&ms, c, h, w, &mut want);
            // Without AVX2 the second round repeats the first.
            for avx2 in [false, crate::silu_avx2::available()] {
                assert_eq!(bits(&input_transform(&xs, c, h, w, avx2)), forward, "forward {c}x{h}x{w} avx2={avx2}");
                let mut got = vec![f32::NAN; c * h * w];
                output_transform(&ms, c, h, w, &mut got, avx2);
                assert_eq!(bits(&got), bits(&want), "inverse {c}x{h}x{w} avx2={avx2}");
            }
        }
    }

    /// The GEMM path is the oracle: Winograd must agree to a tolerance that
    /// is tight for f32 reassociation and loose for nothing else.
    #[test]
    fn matches_the_gemm_path_within_tolerance() {
        let dev = Device::Cpu;
        for &(c_in, c_out, h, w) in &[
            (16, 16, 12, 17),
            (16, 32, 20, 33),
            (96, 128, 9, 11),
            (128, 96, 8, 8),
            (100, 100, 1, 1),
            (96, 96, 3, 2),
        ] {
            let x = Tensor::randn(0f32, 1.0, (1, c_in, h, w), &dev).unwrap();
            let wt = (Tensor::randn(0f32, 1.0, (c_out, c_in, 3, 3), &dev).unwrap() * 0.1).unwrap();
            let b = Tensor::randn(0f32, 1.0, c_out, &dev).unwrap();
            for act in [false, true] {
                let want = crate::conv3x3::conv3x3_gemm(&x, &wt, Some(&b), 1, act).unwrap();
                let got = conv3x3_winograd(&x, &wt, Some(&b), act, None).unwrap();
                assert_eq!(got.dims(), want.dims());
                let (g, wv) = (
                    got.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
                    want.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
                );
                let mut worst = 0f32;
                for (a, b) in g.iter().zip(&wv) {
                    worst = worst.max((a - b).abs() / b.abs().max(1.0));
                }
                assert!(worst < 2e-5, "ci={c_in} co={c_out} {h}x{w} act={act}: worst rel diff {worst:e}");
            }
        }
    }
}
