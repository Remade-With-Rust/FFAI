//! PP-OCRv5 mobile text detection on candle — `DBNet` head over a PP-LCNetV3
//! backbone and an RSEFPN neck (Apache-2.0, plan §7.1 audit).
//!
//! Why this exists alongside CRAFT: CRAFT is a VGG16 that emits character
//! heatmaps we then have to reconstruct into word boxes, and §8.13 measured
//! that reconstruction as a 16-point CER cause with median `IoU` 0.537 against
//! ground truth. `DBNet` emits the regions directly, from 4.7 MB of weights.
//! One brick, both open fronts.
//!
//! ## The weights are pre-fused, and that is load-bearing
//!
//! PP-LCNetV3 trains every convolution as a sum of parallel branches (an
//! identity `BatchNorm`, an optional 1x1, and four kxk convs, each with its own
//! BN) scaled by a learnable affine. All of it is linear, so
//! `tools/carmenta_mobiledet_fuse.py` collapses it offline — 905 tensors to
//! 168 — and this module only ever sees plain convolutions. Nothing here knows
//! what a rep branch is.
//!
//! ## Three things measurement decided, and reading could not
//!
//! The det variant of PP-LCNetV3 is not vendored in any package on this box,
//! and the two sources that describe its parts disagree. Rather than pick the
//! plausible reading, `tools/carmenta_mobiledet_ref.py` searched the space
//! against paddle's own exported program:
//!
//! - the backbone's squeeze-excitation uses paddle's **1/6** hardsigmoid slope;
//! - the neck's squeeze-excitation uses `PaddleOCR`'s **0.2**;
//! - `RSELayer` applies its residual shortcut.
//!
//! They genuinely differ between backbone and neck. The uniform reading that
//! the source text suggests ("0.2 everywhere") costs 0.55 of logit error —
//! enough to degrade every box while still looking like a working detector.
//!
//! A fourth trap is handled in the fusion rather than here: `LearnableRepLayer`
//! builds its post-activation unconditionally but applies it only when
//! stride != 2, so the checkpoint carries parameters for stride-2 layers that
//! must never be used. The fused file simply omits them, which is why
//! [`RepConv`] can decide by presence instead of by rule.
//!
//! Oracle: `tests/oracles.rs` (`mobiledet_probability_map_matches_paddle`)
//! checks the probability map against paddle's exported program on a pinned
//! page.

use candle_core::{Result, Tensor, D};
use candle_nn::{
    conv2d, conv2d_no_bias, conv_transpose2d, Conv2d, Conv2dConfig, ConvTranspose2d,
    ConvTranspose2dConfig, Module, VarBuilder,
};

/// Squeeze-excitation hardsigmoid slopes — measured, not read. See module docs.
const BACKBONE_SE_SLOPE: f64 = 1.0 / 6.0;
const NECK_SE_SLOPE: f64 = 0.2;

/// `(name, depthwise kernel, stride, in, out)` for the 14 backbone blocks.
///
/// The strides are not a guess either: a rep layer carries an identity branch
/// iff `in == out && stride == 1`, and a depthwise conv always has `in == out`,
/// so the 19 identity branches in the checkpoint pin every depthwise stride
/// exactly. Stages 3/4/5/6 downsample at index 0, giving taps at 1/4, 1/8,
/// 1/16 and 1/32.
const BLOCKS: [(&str, usize, usize, usize, usize); 14] = [
    ("blocks2.0", 3, 1, 16, 32),
    ("blocks3.0", 3, 2, 32, 48),
    ("blocks3.1", 3, 1, 48, 48),
    ("blocks4.0", 3, 2, 48, 96),
    ("blocks4.1", 3, 1, 96, 96),
    ("blocks5.0", 3, 2, 96, 192),
    ("blocks5.1", 5, 1, 192, 192),
    ("blocks5.2", 5, 1, 192, 192),
    ("blocks5.3", 5, 1, 192, 192),
    ("blocks5.4", 5, 1, 192, 192),
    ("blocks6.0", 5, 2, 192, 384),
    ("blocks6.1", 5, 1, 384, 384),
    ("blocks6.2", 5, 1, 384, 384),
    ("blocks6.3", 5, 1, 384, 384),
];

/// Which block output feeds which neck level, and the tap's output width.
const TAPS: [(&str, usize, usize); 4] =
    [("blocks3.1", 48, 12), ("blocks4.1", 96, 18), ("blocks5.4", 192, 42), ("blocks6.3", 384, 360)];

fn hardswish(x: &Tensor) -> Result<Tensor> {
    x.mul(&x.affine(1.0, 3.0)?.clamp(0.0, 6.0)?.affine(1.0 / 6.0, 0.0)?)
}

fn hardsigmoid(x: &Tensor, slope: f64) -> Result<Tensor> {
    x.affine(slope, 0.5)?.clamp(0.0, 1.0)
}

/// A fused rep layer: one convolution, then hardswish and a scalar affine —
/// but only when the fused file carried that affine, which it does exactly
/// when the original layer had stride 1.
struct RepConv {
    conv: Conv2d,
    act: Option<(f64, f64)>,
}

impl RepConv {
    fn new(vb: &VarBuilder, name: &str, cin: usize, cout: usize, k: usize, stride: usize, groups: usize) -> Result<Self> {
        let vb = vb.pp(name);
        let cfg = Conv2dConfig { padding: k / 2, stride, groups, ..Default::default() };
        let act = if vb.contains_tensor("act.lab.scale") {
            let s = f64::from(vb.get(1, "act.lab.scale")?.to_vec1::<f32>()?[0]);
            let b = f64::from(vb.get(1, "act.lab.bias")?.to_vec1::<f32>()?[0]);
            Some((s, b))
        } else {
            None
        };
        Ok(Self { conv: conv2d(cin, cout, k, cfg, vb)?, act })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let cfg = self.conv.config();
        let w = self.conv.weight();
        let y = if crate::dwconv::applies(x, w, cfg.groups) {
            // The 14 `dw_conv`s: candle runs a grouped conv as one
            // convolution per channel (see `dwconv`).
            let p = cfg.padding;
            crate::dwconv::depthwise(x, w, (cfg.stride, cfg.stride), (p, p))?
        } else if fast() && is_pointwise(w, cfg) {
            pointwise(x, w)?
        } else {
            let y = self.conv.forward(x)?;
            return match self.act {
                Some((s, b)) => hardswish(&y)?.affine(s, b),
                None => Ok(y),
            };
        };
        if !fast() {
            let y = match self.conv.bias() {
                Some(b) => y.broadcast_add(&b.reshape((1, b.elem_count(), 1, 1))?)?,
                None => y,
            };
            return match self.act {
                Some((s, b)) => hardswish(&y)?.affine(s, b),
                None => Ok(y),
            };
        }
        let bias = match self.conv.bias() {
            Some(b) => b.to_vec1::<f32>()?,
            None => Vec::new(),
        };
        y.contiguous()?.apply_op1_no_bwd(&RepEpilogue { bias, act: self.act })
    }
}

/// `FFAI_MDET_FAST=0` sends the detector back through candle's own ops — 1x1
/// convs, 3x3 convs, transposed convs and the unfused activation chain — so
/// every fast path below stays one variable away from its oracle.
fn fast() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("FFAI_MDET_FAST").as_deref() != Ok("0"))
}

fn is_pointwise(w: &Tensor, cfg: &Conv2dConfig) -> bool {
    w.dims4().is_ok_and(|(_, _, kh, kw)| (kh, kw) == (1, 1))
        && cfg.stride == 1
        && cfg.padding == 0
        && cfg.groups == 1
        && cfg.dilation == 1
}

/// A 1x1 conv in NCHW is `(oc, ic) x (ic, h*w)`: no im2col copy and no layout
/// permute, both of which candle's conv path builds. No bias.
fn pointwise(x: &Tensor, w: &Tensor) -> Result<Tensor> {
    let (oc, ic, _, _) = w.dims4()?;
    let (n, _, h, wd) = x.dims4()?;
    w.reshape((oc, ic))?
        .broadcast_matmul(&x.reshape((n, ic, h * wd))?)?
        .reshape((n, oc, h, wd))
}

/// A conv layer through the fastest path that applies: 1x1 as a matmul, 3x3
/// through `conv3x3`'s register-tiled kernel (which falls back to candle for
/// any shape it does not cover).
fn conv_fast(conv: &Conv2d, x: &Tensor) -> Result<Tensor> {
    if !fast() {
        return conv.forward(x);
    }
    if is_pointwise(conv.weight(), conv.config()) {
        let y = pointwise(x, conv.weight())?;
        return match conv.bias() {
            Some(b) => y.broadcast_add(&b.reshape((1, b.elem_count(), 1, 1))?),
            None => Ok(y),
        };
    }
    crate::conv3x3::apply(x, conv)
}

/// A transposed conv whose kernel equals its stride (DBHead's two, k = s = 2)
/// tiles its output without overlap: each input pixel writes its own
/// `kh x kw` block. That is one matmul, `(oc*kh*kw, ic) x (ic, h*w)`, and an
/// interleave, where candle's conv-transpose walks every tap with a dot
/// product per output pixel.
struct TiledTranspose {
    conv: ConvTranspose2d,
    /// The weight as the matmul's `(oc*kh*kw, ic)` left side, laid out once at
    /// load; `None` when the layer does not tile and candle runs it.
    matrix: Option<Tensor>,
}

impl TiledTranspose {
    fn new(conv: ConvTranspose2d) -> Result<Self> {
        let cfg = conv.config();
        let w = conv.weight();
        let (ic, oc, kh, kw) = w.dims4()?;
        let tiles = cfg.padding == 0
            && cfg.output_padding == 0
            && cfg.dilation == 1
            && kh == cfg.stride
            && kw == cfg.stride;
        let matrix = if tiles {
            Some(w.permute((1, 2, 3, 0))?.reshape((oc * kh * kw, ic))?)
        } else {
            None
        };
        Ok(Self { conv, matrix })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let Some(matrix) = self.matrix.as_ref().filter(|_| fast()) else {
            return self.conv.forward(x);
        };
        let (ic, oc, kh, kw) = self.conv.weight().dims4()?;
        let (n, _, h, wd) = x.dims4()?;
        let y = matrix.broadcast_matmul(&x.reshape((n, ic, h * wd))?)?; // (n, oc*kh*kw, h*w)
        let y = y.contiguous()?.apply_op1_no_bwd(&Interleave { oc, kh, kw, h, w: wd })?;
        match self.conv.bias() {
            Some(b) => y.broadcast_add(&b.reshape((1, oc, 1, 1))?),
            None => Ok(y),
        }
    }
}

/// `(n, oc*kh*kw, h*w)` to `(n, oc, h*kh, w*kw)`: sub-map `(ky, kx)` of a
/// channel holds the pixels at `(y*kh + ky, x*kw + kx)` of the output.
///
/// The same rearrangement as a six-axis permute and a reshape, which candle
/// copies one element at a time through a strided index because no axis of the
/// permuted layout is contiguous. Walked by output row instead, each row is
/// `kw` source rows laced together.
struct Interleave {
    oc: usize,
    kh: usize,
    kw: usize,
    h: usize,
    w: usize,
}

impl candle_core::CustomOp1 for Interleave {
    fn name(&self) -> &'static str {
        "ffai-mobiledet-interleave"
    }

    fn cpu_fwd(
        &self,
        st: &candle_core::CpuStorage,
        l: &candle_core::Layout,
    ) -> Result<(candle_core::CpuStorage, candle_core::Shape)> {
        let candle_core::CpuStorage::F32(inp) = st else {
            candle_core::bail!("ffai-mobiledet-interleave: f32 only")
        };
        let Some((o0, o1)) = l.contiguous_offsets() else {
            candle_core::bail!("ffai-mobiledet-interleave: non-contiguous input")
        };
        let inp = &inp[o0..o1];
        let &Self { oc, kh, kw, h, w } = self;
        let (n, maps, px) = l.shape().dims3()?;
        if maps != oc * kh * kw || px != h * w || inp.is_empty() {
            candle_core::bail!("ffai-mobiledet-interleave: {:?} is not {oc} channels of {kh}x{kw} maps of {h}x{w}", l.shape())
        }
        // SAFETY: the rows of `w * kw` partition the output (its length is
        // `n * oc * kh * kw * h * w`), and `interleave_row` writes all of the
        // row it is given.
        #[allow(unsafe_code)]
        let out = unsafe {
            crate::uninit::vec_filled_by(inp.len(), |out| {
                for (i, orow) in out.chunks_exact_mut(w * kw).enumerate() {
                    // Row `i` is row `y*kh + ky` of plane `i / (h*kh)`.
                    let (plane, oy) = (i / (h * kh), i % (h * kh));
                    let (y, ky) = (oy / kh, oy % kh);
                    let first = (plane * kh + ky) * kw * px + y * w;
                    interleave_row(orow, &inp[first..], px, kw);
                }
            })
        };
        Ok((candle_core::CpuStorage::F32(out), (n, oc, h * kh, w * kw).into()))
    }
}

/// Lace `kw` source rows, `gap` apart in `src`, into `out` (all of it).
fn interleave_row(out: &mut [std::mem::MaybeUninit<f32>], src: &[f32], gap: usize, kw: usize) {
    use std::mem::MaybeUninit;
    let w = out.len() / kw;
    if kw == 2 {
        // Both of the detector's layers: a plain two-way lace, which the
        // baseline instruction set unpacks four pixels at a time.
        let (a, b) = (&src[..w], &src[gap..][..w]);
        let (pairs, _) = out.as_chunks_mut::<2>();
        for ((o, &a), &b) in pairs.iter_mut().zip(a).zip(b) {
            *o = [MaybeUninit::new(a), MaybeUninit::new(b)];
        }
        return;
    }
    for (x, o) in out.iter_mut().enumerate() {
        o.write(src[(x % kw) * gap + x / kw]);
    }
}

/// Bias, then (when the layer has one) hardswish and the scalar affine, in one
/// pass where candle's chain is up to seven full passes over the activation.
/// The arithmetic is candle's, operation for operation (`affine(m, a)` is
/// `v * m + a` with both cast to f32, `clamp` is maximum-then-minimum), so the
/// result is bit-identical.
struct RepEpilogue {
    bias: Vec<f32>,
    act: Option<(f64, f64)>,
}

impl candle_core::CustomOp1 for RepEpilogue {
    fn name(&self) -> &'static str {
        "ffai-mobiledet-epilogue"
    }

    fn cpu_fwd(
        &self,
        st: &candle_core::CpuStorage,
        l: &candle_core::Layout,
    ) -> Result<(candle_core::CpuStorage, candle_core::Shape)> {
        use crate::par::prelude::*;
        let candle_core::CpuStorage::F32(inp) = st else {
            candle_core::bail!("ffai-mobiledet-epilogue: f32 only")
        };
        let Some((o0, o1)) = l.contiguous_offsets() else {
            candle_core::bail!("ffai-mobiledet-epilogue: non-contiguous input")
        };
        let inp = &inp[o0..o1];
        let (_, c, h, w) = l.shape().dims4()?;
        if !self.bias.is_empty() && self.bias.len() != c {
            candle_core::bail!("ffai-mobiledet-epilogue: bias length {} for {c} channels", self.bias.len())
        }
        let act = self.act.map(|(s, a)| (s as f32, a as f32));
        let plane = (h * w).max(1);
        #[cfg(target_arch = "x86_64")]
        let avx2 = std::arch::is_x86_feature_detected!("avx2");
        let pass = |out: &mut [std::mem::MaybeUninit<f32>]| {
            out.par_chunks_mut(plane).zip(inp.par_chunks(plane)).enumerate().for_each(|(i, (o, x))| {
                let bias = self.bias.get(i % c).copied();
                #[cfg(target_arch = "x86_64")]
                if avx2 {
                    // SAFETY: AVX2 was detected above.
                    #[allow(unsafe_code)]
                    unsafe { rep_plane_avx2(bias, act, x, o) };
                    return;
                }
                rep_plane(bias, act, x, o);
            });
        };
        // SAFETY: the output has the input's length, both are cut into the same
        // planes, and `rep_plane` writes the whole of its plane.
        #[allow(unsafe_code)]
        let out = unsafe { crate::uninit::vec_filled_by(inp.len(), pass) };
        Ok((candle_core::CpuStorage::F32(out), l.shape().clone()))
    }
}

/// One plane of [`RepEpilogue`]. `out` is as long as `x` and all of it is
/// written.
#[inline(always)]
fn rep_plane(
    bias: Option<f32>,
    act: Option<(f32, f32)>,
    x: &[f32],
    out: &mut [std::mem::MaybeUninit<f32>],
) {
    let sixth = (1.0f64 / 6.0) as f32;
    match (bias, act) {
        (b, Some((s, a))) => {
            for (o, &x) in out.iter_mut().zip(x) {
                let v = match b {
                    Some(b) => x + b,
                    None => x,
                };
                let t = v * 1.0 + 3.0;
                let t = if t < 0.0 { 0.0 } else { t };
                let t = if t > 6.0 { 6.0 } else { t };
                let hs = v * (t * sixth + 0.0);
                o.write(hs * s + a);
            }
        }
        (Some(b), None) => {
            for (o, &x) in out.iter_mut().zip(x) {
                o.write(x + b);
            }
        }
        (None, None) => {
            out.write_copy_of_slice(x);
        }
    }
}

/// The same loop compiled for eight lanes. FMA stays off, and Rust fuses
/// nothing by itself, so every operation rounds as it does at the baseline and
/// the bits cannot differ. aarch64 and wasm32 use their baseline lanes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn rep_plane_avx2(
    bias: Option<f32>,
    act: Option<(f32, f32)>,
    x: &[f32],
    out: &mut [std::mem::MaybeUninit<f32>],
) {
    rep_plane(bias, act, x, out);
}

/// Squeeze-excitation: global average, two 1x1s with `ReLU` between, hardsigmoid,
/// then a channel-wise rescale of the input.
struct Se {
    conv1: Conv2d,
    conv2: Conv2d,
    slope: f64,
}

impl Se {
    fn new(vb: &VarBuilder, name: &str, ch: usize, reduced: usize, slope: f64) -> Result<Self> {
        let vb = vb.pp(name);
        let cfg = Conv2dConfig::default();
        Ok(Self {
            conv1: conv2d(ch, reduced, 1, cfg, vb.pp("conv1"))?,
            conv2: conv2d(reduced, ch, 1, cfg, vb.pp("conv2"))?,
            slope,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let w = x.mean_keepdim(D::Minus1)?.mean_keepdim(D::Minus2)?;
        let w = conv_fast(&self.conv2, &conv_fast(&self.conv1, &w)?.relu()?)?;
        x.broadcast_mul(&hardsigmoid(&w, self.slope)?)
    }
}

/// One depthwise-separable block: depthwise, optional SE, pointwise.
struct Block {
    dw: RepConv,
    se: Option<Se>,
    pw: RepConv,
}

/// `RSELayer` — a bias-free convolution followed by `x + se(x)`.
struct RseLayer {
    conv: Conv2d,
    se: Se,
}

impl RseLayer {
    fn new(vb: &VarBuilder, name: &str, cin: usize, cout: usize, k: usize) -> Result<Self> {
        let vb = vb.pp(name);
        let cfg = Conv2dConfig { padding: k / 2, ..Default::default() };
        Ok(Self {
            conv: conv2d_no_bias(cin, cout, k, cfg, vb.pp("in_conv"))?,
            se: Se::new(&vb, "se_block", cout, cout / 4, NECK_SE_SLOPE)?,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let x = conv_fast(&self.conv, x)?;
        &x + self.se.forward(&x)?
    }
}

/// `lat + upsample_nearest(low)`: one step down the neck's top-down path.
///
/// Every level is exactly twice the one below it (the input is a multiple of
/// 32), so the upsample is each value twice, on two rows. Candle writes that
/// out through two index tables, one checked element at a time, and adds it in
/// a second pass; here each value goes straight into its four sums. One
/// addition of the same two numbers either way.
fn add_upsampled(lat: &Tensor, low: &Tensor) -> Result<Tensor> {
    let ((n, c, h, w), (ln, lc, lh, lw)) = (lat.dims4()?, low.dims4()?);
    if fast() && (n, c, h, w) == (ln, lc, 2 * lh, 2 * lw) && lat.elem_count() > 0 {
        return lat.contiguous()?.apply_op2_no_bwd(&low.contiguous()?, &AddDoubled);
    }
    lat + low.upsample_nearest2d(h, w)?
}

struct AddDoubled;

impl candle_core::CustomOp2 for AddDoubled {
    fn name(&self) -> &'static str {
        "ffai-mobiledet-add-doubled"
    }

    fn cpu_fwd(
        &self,
        s1: &candle_core::CpuStorage,
        l1: &candle_core::Layout,
        s2: &candle_core::CpuStorage,
        l2: &candle_core::Layout,
    ) -> Result<(candle_core::CpuStorage, candle_core::Shape)> {
        let (candle_core::CpuStorage::F32(lat), candle_core::CpuStorage::F32(low)) = (s1, s2) else {
            candle_core::bail!("ffai-mobiledet-add-doubled: f32 only")
        };
        let (Some((a0, a1)), Some((b0, b1))) = (l1.contiguous_offsets(), l2.contiguous_offsets())
        else {
            candle_core::bail!("ffai-mobiledet-add-doubled: non-contiguous input")
        };
        let (lat, low) = (&lat[a0..a1], &low[b0..b1]);
        let (_, _, _, w) = l1.shape().dims4()?;
        if lat.len() != 4 * low.len() || w % 2 != 0 || w == 0 || lat.len() % (2 * w) != 0 {
            candle_core::bail!("ffai-mobiledet-add-doubled: {:?} is not twice {:?}", l1.shape(), l2.shape())
        }
        // SAFETY: `lat` is a whole number of row pairs (tested above) and
        // `low` has a row for each, so `add_doubled` writes both rows of every
        // pair.
        #[allow(unsafe_code)]
        let out = unsafe {
            crate::uninit::vec_filled_by(lat.len(), |out| {
                #[cfg(target_arch = "x86_64")]
                if std::arch::is_x86_feature_detected!("avx2") {
                    // SAFETY (inside the block above): AVX2 was just detected.
                    add_doubled_avx2(lat, low, w, out);
                    return;
                }
                add_doubled(lat, low, w, out);
            })
        };
        Ok((candle_core::CpuStorage::F32(out), l1.shape().clone()))
    }
}

/// Rows `2y` and `2y + 1` of the `w`-wide `lat`, each plus row `y` of `low`
/// with every value doubled. Writes all of `out`.
#[inline(always)]
fn add_doubled(lat: &[f32], low: &[f32], w: usize, out: &mut [std::mem::MaybeUninit<f32>]) {
    use std::mem::MaybeUninit;
    let pairs = lat.chunks_exact(2 * w).zip(out.chunks_exact_mut(2 * w));
    for (low, (lat, out)) in low.chunks_exact(w / 2).zip(pairs) {
        for (lat, out) in lat.chunks_exact(w).zip(out.chunks_exact_mut(w)) {
            let ((lat, _), (out, _)) = (lat.as_chunks::<2>(), out.as_chunks_mut::<2>());
            for ((o, l), &u) in out.iter_mut().zip(lat).zip(low) {
                *o = [MaybeUninit::new(l[0] + u), MaybeUninit::new(l[1] + u)];
            }
        }
    }
}

/// The same loop compiled for eight lanes: one addition an element, so the
/// bits cannot differ. Other targets use their baseline lanes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn add_doubled_avx2(lat: &[f32], low: &[f32], w: usize, out: &mut [std::mem::MaybeUninit<f32>]) {
    add_doubled(lat, low, w, out);
}

pub struct MobileDet {
    stem: Conv2d,
    blocks: Vec<Block>,
    taps: Vec<Conv2d>,
    ins: Vec<RseLayer>,
    inp: Vec<RseLayer>,
    head1: Conv2d,
    head2: TiledTranspose,
    head3: TiledTranspose,
}

impl MobileDet {
    pub fn new(vb: VarBuilder) -> Result<Self> {
        let bb = vb.pp("backbone");
        let stem = conv2d(3, 16, 3, Conv2dConfig { padding: 1, stride: 2, ..Default::default() }, bb.pp("conv1"))?;

        let mut blocks = Vec::with_capacity(BLOCKS.len());
        for &(name, k, stride, cin, cout) in &BLOCKS {
            let vbb = bb.pp(name);
            // The depthwise conv keeps the block's input width; only the
            // pointwise conv changes it.
            let dw = RepConv::new(&vbb, "dw_conv", cin, cin, k, stride, cin)?;
            let se = if vbb.contains_tensor("se.conv1.weight") {
                Some(Se::new(&vbb, "se", cin, cin / 4, BACKBONE_SE_SLOPE)?)
            } else {
                None
            };
            let pw = RepConv::new(&vbb, "pw_conv", cin, cout, 1, 1, 1)?;
            blocks.push(Block { dw, se, pw });
        }

        let mut taps = Vec::with_capacity(4);
        let mut ins = Vec::with_capacity(4);
        let mut inp = Vec::with_capacity(4);
        for (i, &(_, cin, cout)) in TAPS.iter().enumerate() {
            taps.push(conv2d(cin, cout, 1, Conv2dConfig::default(), bb.pp(format!("layer_list.{i}")))?);
            ins.push(RseLayer::new(&vb.pp("neck"), &format!("ins_conv.{i}"), cout, 96, 1)?);
            inp.push(RseLayer::new(&vb.pp("neck"), &format!("inp_conv.{i}"), 96, 24, 3)?);
        }

        // DBHead, `binarize` branch only — `thresh` is training-only and the
        // fused file does not carry it. The two transposed convolutions have
        // kernel == stride == 2, so they tile the 1/4 map back to full
        // resolution without overlap.
        let hb = vb.pp("head").pp("binarize");
        let tcfg = ConvTranspose2dConfig { stride: 2, ..Default::default() };
        Ok(Self {
            stem,
            blocks,
            taps,
            ins,
            inp,
            head1: conv2d(96, 24, 3, Conv2dConfig { padding: 1, ..Default::default() }, hb.pp("conv1"))?,
            head2: TiledTranspose::new(conv_transpose2d(24, 24, 2, tcfg, hb.pp("conv2"))?)?,
            head3: TiledTranspose::new(conv_transpose2d(24, 1, 2, tcfg, hb.pp("conv3"))?)?,
        })
    }

    /// `[1, 3, H, W]` normalised input -> `[1, 1, H, W]` text probability map.
    ///
    /// `H` and `W` must be multiples of 32: the backbone downsamples five times
    /// and the neck's top-down adds require the levels to line up exactly.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (_, _, h, w) = x.dims4()?;
        if h % 32 != 0 || w % 32 != 0 {
            candle_core::bail!("mobiledet input must be a multiple of 32, got {h}x{w}");
        }

        let mut cur = self.stem.forward(x)?;
        let mut feats: Vec<Tensor> = Vec::with_capacity(4);
        for (i, blk) in self.blocks.iter().enumerate() {
            cur = blk.dw.forward(&cur)?;
            if let Some(se) = &blk.se {
                cur = se.forward(&cur)?;
            }
            cur = blk.pw.forward(&cur)?;
            if let Some(t) = TAPS.iter().position(|&(n, _, _)| n == BLOCKS[i].0) {
                feats.push(conv_fast(&self.taps[t], &cur)?);
            }
        }

        // RSEFPN: lateral 1x1s, top-down nearest-neighbour adds, per-level 3x3,
        // then every level lifted to 1/4 and concatenated into 96 channels.
        let lat = feats
            .iter()
            .enumerate()
            .map(|(i, f)| self.ins[i].forward(f))
            .collect::<Result<Vec<_>>>()?;
        let mut outs = vec![lat[3].clone()];
        for i in (0..3).rev() {
            outs.push(add_upsampled(&lat[i], outs.last().unwrap())?);
        }
        outs.reverse(); // outs[i] is now neck level i

        let (_, _, ph, pw) = outs[0].dims4()?;
        let fused = Tensor::cat(
            &[
                self.inp[3].forward(&outs[3])?.upsample_nearest2d(ph, pw)?,
                self.inp[2].forward(&outs[2])?.upsample_nearest2d(ph, pw)?,
                self.inp[1].forward(&outs[1])?.upsample_nearest2d(ph, pw)?,
                self.inp[0].forward(&outs[0])?,
            ],
            1,
        )?;

        let y = conv_fast(&self.head1, &fused)?.relu()?;
        let y = self.head2.forward(&y)?.relu()?;
        probabilities(self.head3.forward(&y)?)
    }
}

/// The map's sigmoid, in place, with the workspace's polynomial `exp` in lanes
/// where candle calls libm for every pixel.
///
/// NOT bit-identical: the polynomial is good to about 4e-6 of a value. The two
/// things that read the map are a threshold at 0.3 and a mean compared with
/// 0.6, and the map itself is held to the reference within 5e-3
/// (`tests/oracles.rs`, `mobiledet_probability_map_matches_paddle`).
struct Sigmoid;

impl candle_core::InplaceOp1 for Sigmoid {
    fn name(&self) -> &'static str {
        "ffai-mobiledet-sigmoid"
    }

    fn cpu_fwd(&self, s: &mut candle_core::CpuStorage, l: &candle_core::Layout) -> Result<()> {
        let candle_core::CpuStorage::F32(data) = s else {
            candle_core::bail!("ffai-mobiledet-sigmoid: f32 only")
        };
        let Some((start, end)) = l.contiguous_offsets() else {
            candle_core::bail!("ffai-mobiledet-sigmoid: non-contiguous input")
        };
        let map = &mut data[start..end];
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 was just detected.
            #[allow(unsafe_code)]
            unsafe { sigmoid_avx2(map) };
            return Ok(());
        }
        sigmoid(map);
        Ok(())
    }
}

/// [`Sigmoid`] on the tensor the last layer has just made and nobody else
/// holds.
fn probabilities(logits: Tensor) -> Result<Tensor> {
    if !(logits.device().is_cpu() && logits.dtype() == candle_core::DType::F32 && logits.is_contiguous()) {
        return candle_nn::ops::sigmoid(&logits);
    }
    logits.inplace_op1(&Sigmoid)?;
    Ok(logits)
}

#[inline(always)]
fn sigmoid(map: &mut [f32]) {
    for v in map {
        *v = ffai_core::fastmath::sigmoid(*v);
    }
}

/// The same loop compiled for eight lanes, without FMA, so with the same bits.
/// aarch64 and wasm32 use their baseline lanes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn sigmoid_avx2(map: &mut [f32]) {
    sigmoid(map);
}

// ---------------------------------------------------------------------------
// DB postprocess
// ---------------------------------------------------------------------------

/// `inference.yml`, pinned: these are the reference's own values.
pub const BIN_THRESHOLD: f32 = 0.3;
pub const BOX_THRESHOLD: f32 = 0.6;

/// How far to unclip, per RECOGNIZER — which is where a gate did say otherwise.
///
/// The reference's single 1.5 is right for a line reader and badly wrong for a
/// word reader, and the split is not subtle. Swept on the CORD train split:
/// CRNN runs 70.3 / 47.4 / 41.6 / 37.0 / **32.0** / 31.8 / 32.6 / 35.2 % across
/// 0.0 -> 2.8, so its optimum sits at the reference value (1.9 is 0.26 pp
/// better, inside the noise of 15 clips, and not worth moving a default for).
/// `PARSeq` runs 45.6 / 32.8 / **32.3** / 36.5 / 41.3 / 45.4 % — optimum at
/// **0.8**, and 9 points better than the reference default.
///
/// The mechanism is the crop each recognizer consumes. CRNN reads a whole line
/// and wants generous context around it; `PARSeq` reads WORDS recovered from an
/// ink-gap projection inside that box, and a loose box fills the gaps with
/// background until the projection can no longer find them.
///
/// Confirmed on a second corpus class rather than assumed to generalise: on
/// frames, `PARSeq` reads 1.83 % at 0.8 against 5.42 % at 1.5.
pub const UNCLIP_LINE: f32 = 1.5;
pub const UNCLIP_WORD: f32 = 0.8;
const MIN_SIDE: f32 = 3.0;

fn env_f32(key: &str, default: f32) -> f32 {
    std::env::var(key).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

/// The binarised map inside a frame of clear cells, one byte a cell.
///
/// The frame is what the flood fill's range tests were for: no pixel's
/// neighbourhood leaves the array and a step over an edge lands on a cell that
/// is never set, so each neighbour is a fixed distance away and needs no test
/// of its own.
struct Mask {
    cells: Vec<u8>,
    /// Cells per row, the frame's two included.
    stride: usize,
}

impl Mask {
    /// Marks the cells of a `w`-wide map that are above `threshold`.
    fn above(prob: &[f32], w: usize, threshold: f32) -> Self {
        let stride = w + 2;
        let rows = prob.len().checked_div(w).unwrap_or(0);
        // One byte of slack, so that the four-byte read of a neighbour row in
        // `take_blob` stays inside for the last pixel of the map too.
        let mut cells = vec![0u8; (rows + 2) * stride + 1];
        if w > 0 {
            for (row, src) in cells[stride..].chunks_exact_mut(stride).zip(prob.chunks_exact(w)) {
                for (m, &p) in row[1..=w].iter_mut().zip(src) {
                    *m = u8::from(p > threshold);
                }
            }
        }
        Self { cells, stride }
    }

    /// The next set cell at or after `from`, in raster order.
    ///
    /// A page is mostly paper, and a blob is cleared as soon as its first cell
    /// is found, so nearly everything this reads is zero: it is skipped 32
    /// cells at a time, and only a block that holds something is looked at
    /// cell by cell.
    fn next_set(&self, from: usize) -> Option<usize> {
        let mut rest = self.cells.get(from..)?;
        while let Some((block, after)) = rest.split_first_chunk::<32>() {
            let (words, _) = block.as_chunks::<8>();
            if words.iter().fold(0, |any, w| any | u64::from_ne_bytes(*w)) != 0 {
                break;
            }
            rest = after;
        }
        let at = self.cells.len() - rest.len();
        rest.iter().position(|&c| c != 0).map(|i| at + i)
    }

    /// Clears the 8-connected blob that contains `start` and records the first
    /// and last column it reaches in each row it covers, `rows[0]` being
    /// `start`'s own row.
    ///
    /// `start` must be the blob's first cell in raster order, which is what
    /// [`Self::next_set`] finds: then no cell of the blob lies above it, and
    /// because a step moves down one row at most, a new row is always the next
    /// one.
    ///
    /// 8-connectivity, matching `cv2.findContours`' notion of a foreground
    /// blob; 4-connectivity splits diagonal strokes into separate words.
    fn take_blob(&mut self, start: usize, stack: &mut Vec<(u32, u32)>, rows: &mut Vec<(u32, u32)>) {
        let Self { cells, stride } = self;
        let stride = *stride;
        rows.clear();
        // Each entry is a cell and the row it is in, counted from `start`'s.
        stack.push((start as u32, 0));
        cells[start] = 0;
        let origin = start - start % stride;
        while let Some((cell, row)) = stack.pop() {
            let at = cell as usize;
            // The frame is column 0, so the map's column is one less.
            let x = (at - origin - row as usize * stride) as u32 - 1;
            if let Some((first, last)) = rows.get_mut(row as usize) {
                *first = (*first).min(x);
                *last = (*last).max(x);
            } else {
                rows.push((x, x));
            }
            // The three cells above, beside and below, each read as one word:
            // nearly every one of them is already clear.
            for (i, left) in [at - stride - 1, at - 1, at + stride - 1].into_iter().enumerate() {
                let near: &mut [u8; 4] =
                    (&mut cells[left..left + 4]).try_into().expect("four bytes");
                // The mask is the three cells, which a count of trailing zeros
                // would say less plainly.
                #[allow(clippy::verbose_bit_mask)]
                let clear = u32::from_le_bytes(*near) & 0x00FF_FFFF == 0;
                if clear {
                    continue;
                }
                for (k, c) in near[..3].iter_mut().enumerate() {
                    if *c != 0 {
                        *c = 0;
                        // `row` cannot be 0 here with `i` 0: nothing above
                        // `start`'s row is connected to it.
                        stack.push(((left + k) as u32, (row + i as u32).wrapping_sub(1)));
                    }
                }
            }
        }
    }

    /// The map row that cell `at` is in.
    fn row_of(&self, at: usize) -> usize {
        at / self.stride - 1
    }
}

/// The end pixels of every row of a blob, for [`convex_hull`].
///
/// They are all the hull can use. A pixel strictly between two others of its
/// row is not a vertex, and the hull starts at the leftmost pixel, topmost
/// first, which ends its row too. So the hull of these is the hull of the
/// whole blob, vertex for vertex, and it sorts two points a row instead of
/// every pixel. (The cross products are exact on both sides: map coordinates
/// are integers below 4096.)
fn row_ends(rows: &[(u32, u32)], top: usize) -> Vec<(f32, f32)> {
    let mut p = Vec::with_capacity(rows.len() * 2);
    for (i, &(first, last)) in rows.iter().enumerate() {
        let y = (top + i) as f32;
        p.push((first as f32, y));
        if last != first {
            p.push((last as f32, y));
        }
    }
    p
}

/// Andrew's monotone chain, counter-clockwise, no collinear points.
fn convex_hull(mut p: Vec<(f32, f32)>) -> Vec<(f32, f32)> {
    if p.len() < 3 {
        return p;
    }
    p.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    p.dedup();
    let cross = |o: (f32, f32), a: (f32, f32), b: (f32, f32)| {
        (a.0 - o.0) * (b.1 - o.1) - (a.1 - o.1) * (b.0 - o.0)
    };
    if p.len() < 3 {
        return p;
    }
    let mut hull: Vec<(f32, f32)> = Vec::with_capacity(p.len() * 2);
    for &pt in &p {
        while hull.len() >= 2 && cross(hull[hull.len() - 2], hull[hull.len() - 1], pt) <= 0.0 {
            hull.pop();
        }
        hull.push(pt);
    }
    // The upper chain may not eat into the lower one, so its floor is the
    // lower hull's length plus one.
    let floor = hull.len() + 1;
    for &pt in p.iter().rev().skip(1) {
        while hull.len() >= floor && cross(hull[hull.len() - 2], hull[hull.len() - 1], pt) <= 0.0 {
            hull.pop();
        }
        hull.push(pt);
    }
    hull.pop(); // the closing point repeats p[0]
    hull
}

/// A rotated rectangle as an origin-projected interval pair on an orthonormal
/// basis — the form rotating calipers produces and the form unclipping wants,
/// since growing the rectangle is just widening both intervals.
#[derive(Clone, Copy)]
struct RotRect {
    u: (f32, f32),
    lo_u: f32,
    hi_u: f32,
    lo_v: f32,
    hi_v: f32,
}

impl RotRect {
    fn dims(&self) -> (f32, f32) {
        (self.hi_u - self.lo_u, self.hi_v - self.lo_v)
    }

    /// The four corners, in the winding order `get_mini_boxes` produces.
    fn corners(&self) -> [(f32, f32); 4] {
        let (ux, uy) = self.u;
        let pt = |su: f32, sv: f32| (su * ux + sv * -uy, su * uy + sv * ux);
        [
            pt(self.lo_u, self.lo_v),
            pt(self.hi_u, self.lo_v),
            pt(self.hi_u, self.hi_v),
            pt(self.lo_u, self.hi_v),
        ]
    }

    /// Axis-aligned bounds of the four corners.
    fn aabb(&self) -> (f32, f32, f32, f32) {
        let (ux, uy) = self.u;
        let (mut x0, mut y0, mut x1, mut y1) = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
        for &su in &[self.lo_u, self.hi_u] {
            for &sv in &[self.lo_v, self.hi_v] {
                let (x, y) = (su * ux + sv * -uy, su * uy + sv * ux);
                x0 = x0.min(x);
                y0 = y0.min(y);
                x1 = x1.max(x);
                y1 = y1.max(y);
            }
        }
        (x0, y0, x1, y1)
    }
}

/// Minimum-area enclosing rectangle by rotating calipers: the optimal rectangle
/// always has a side flush with a hull edge, so testing every edge suffices.
fn min_area_rect(hull: &[(f32, f32)]) -> Option<RotRect> {
    if hull.len() < 2 {
        return None;
    }
    let mut best: Option<(f32, RotRect)> = None;
    for i in 0..hull.len() {
        let (a, b) = (hull[i], hull[(i + 1) % hull.len()]);
        let (dx, dy) = (b.0 - a.0, b.1 - a.1);
        let len = (dx * dx + dy * dy).sqrt();
        if len < 1e-6 {
            continue;
        }
        let u = (dx / len, dy / len);
        let (mut lo_u, mut hi_u, mut lo_v, mut hi_v) = (f32::MAX, f32::MIN, f32::MAX, f32::MIN);
        for &(px, py) in hull {
            let pu = px * u.0 + py * u.1;
            let pv = px * -u.1 + py * u.0;
            lo_u = lo_u.min(pu);
            hi_u = hi_u.max(pu);
            lo_v = lo_v.min(pv);
            hi_v = hi_v.max(pv);
        }
        let r = RotRect { u, lo_u, hi_u, lo_v, hi_v };
        let (w, h) = r.dims();
        if best.is_none() || w * h < best.unwrap().0 {
            best = Some((w * h, r));
        }
    }
    best.map(|(_, r)| r)
}

/// Mean probability inside a quadrilateral — the reference's `box_score_fast`,
/// reproduced including the part that looks like an accident.
///
/// Paddle shifts the corners to the crop's origin and then **truncates them to
/// int32** before `cv2.fillPoly`, so the polygon that gets rasterised is not
/// the polygon that was measured. Testing exact float containment instead is
/// more accurate and measurably wrong for our purpose: it scored two fixture
/// boxes 0.06 HIGH, and since this score gates acceptance at 0.6, running high
/// means admitting boxes the reference rejects. Fidelity to the threshold's
/// calibration beats fidelity to geometry.
///
/// ## Known residual, measured and bounded
///
/// Fed cv2's OWN rectangles, this agrees to 0.0000 on axis-aligned quads —
/// identical pixel counts — and runs up to **+0.047** high on rotated ones.
/// The cause is isolated: `cv2.fillPoly` rasterises edges in 16-bit fixed point
/// via its own edge-collection walk, and on a quad rotated a fraction of a
/// degree that claims one more row than any scanline rule reproduces. Matching
/// it exactly means reimplementing that walk.
///
/// Left alone deliberately. The bias is one-directional (we accept slightly
/// more), it only reaches boxes whose true score lands in [0.553, 0.6], and it
/// vanishes for the axis-aligned text that dominates these corpora — §8.8
/// measured deskew at 0.1 pp. Whether it costs anything is a question for
/// end-to-end CER, not for a scoring microbenchmark.
fn box_score_fast(prob: &[f32], w: usize, h: usize, quad: &[(f32, f32); 4]) -> f32 {
    let (mut x0, mut y0, mut x1, mut y1) = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
    for &(x, y) in quad {
        x0 = x0.min(x);
        y0 = y0.min(y);
        x1 = x1.max(x);
        y1 = y1.max(y);
    }
    let xmin = (x0.floor().max(0.0) as usize).min(w - 1);
    let xmax = (x1.ceil().max(0.0) as usize).min(w - 1);
    let ymin = (y0.floor().max(0.0) as usize).min(h - 1);
    let ymax = (y1.ceil().max(0.0) as usize).min(h - 1);

    // Corners relative to the crop, truncated toward zero exactly as
    // `astype(np.int32)` does.
    let p: Vec<(f32, f32)> = quad
        .iter()
        .map(|&(x, y)| ((x - xmin as f32).trunc(), (y - ymin as f32).trunc()))
        .collect();

    // The quad is convex, so each scanline meets it in exactly one interval and
    // min/max over the crossings is the whole answer — no pair matching. The
    // rule is CLOSED in y: a half-open rule drops the extreme rows, which cost
    // ~6% of the covered pixels and scored every box high.
    let (mut sum, mut n) = (0f64, 0usize);
    for row in 0..=(ymax - ymin) {
        let yf = row as f32;
        let (mut lo, mut hi) = (f32::MAX, f32::MIN);
        for i in 0..4 {
            let (ax, ay) = p[i];
            let (bx, by) = p[(i + 1) % 4];
            if yf < ay.min(by) || yf > ay.max(by) {
                continue;
            }
            if (ay - by).abs() < f32::EPSILON {
                lo = lo.min(ax).min(bx);
                hi = hi.max(ax).max(bx);
            } else {
                let x = ax + (yf - ay) / (by - ay) * (bx - ax);
                lo = lo.min(x);
                hi = hi.max(x);
            }
        }
        if hi < lo {
            continue;
        }
        let c0 = lo.round().max(0.0) as usize;
        let c1 = (hi.round().max(0.0) as usize).min(xmax - xmin);
        for col in c0..=c1 {
            sum += f64::from(prob[(ymin + row) * w + xmin + col]);
            n += 1;
        }
    }
    if n == 0 {
        0.0
    } else {
        (sum / n as f64) as f32
    }
}

/// The page's text skew in degrees, read from the probability map's own text
/// regions: positive when lines fall to the right (clockwise on screen, y
/// down). `None` when the map holds too little line-shaped text to say.
///
/// Each 8-connected region above the binarisation threshold gets the same
/// minimum-area rectangle [`boxes_from_probability`] fits. A region at least
/// [`SKEW_MIN_ASPECT`] times longer than it is tall is a text line (or a long
/// word), and its long axis is the direction the text runs; the estimate is
/// the median of those directions weighted by length, so a page's long lines
/// outvote its stray marks. It is reported only when [`SKEW_AGREE`] of that
/// weight sits within a degree of the median: a page whose regions disagree
/// (a collage, a rotated table beside upright prose) is left as it is.
///
/// This is the measurement §8.8 did not need: on its corpora deskew moved CER
/// by 0.1 pp. PdfCraft's rendered pages measured 93.3 % CER at 2 degrees and
/// 98.8 % at 5, because an axis-aligned crop of a long tilted line takes in
/// the lines above and below it.
#[must_use]
///
/// `sx` and `sy` are the map's scale against the image per axis (the same
/// pair [`boxes_from_probability`] takes): the detector input is rounded to
/// multiples of 32, so the two can differ slightly, and an angle is measured
/// in IMAGE pixels.
pub fn skew_degrees(prob: &[f32], w: usize, h: usize, sx: f32, sy: f32) -> Option<f32> {
    let bin_thr = env_f32("FFAI_DB_BIN", BIN_THRESHOLD);
    let mut mask = Mask::above(&prob[..w * h], w, bin_thr);
    let mut stack = Vec::new();
    let mut rows: Vec<(u32, u32)> = Vec::new();
    // (angle in degrees, weight = long side in map pixels)
    let mut votes: Vec<(f32, f32)> = Vec::new();
    let mut from = 0;
    while let Some(start) = mask.next_set(from) {
        from = start + 1;
        mask.take_blob(start, &mut stack, &mut rows);
        let Some(rect) = min_area_rect(&convex_hull(row_ends(&rows, mask.row_of(start)))) else { continue };
        let (rw, rh) = rect.dims();
        let (long, short) = (rw.max(rh), rw.min(rh));
        if short < MIN_SIDE || long < SKEW_MIN_ASPECT * short {
            continue;
        }
        // Direction of the long side, folded into (-90, 90] degrees.
        let (ux, uy) = rect.u;
        let (dx, dy) = if rw >= rh { (ux, uy) } else { (-uy, ux) };
        let (dx, dy) = (dx / sx, dy / sy);
        let mut a = dy.atan2(dx).to_degrees();
        if a > 90.0 {
            a -= 180.0;
        } else if a <= -90.0 {
            a += 180.0;
        }
        // Text running vertically is the orientation stage's business.
        if a.abs() <= SKEW_MAX_DEGREES {
            votes.push((a, long));
        }
    }
    let total: f32 = votes.iter().map(|v| v.1).sum();
    if votes.len() < 3 || total <= 0.0 {
        return None;
    }
    votes.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut acc = 0.0;
    let median = votes
        .iter()
        .find(|v| {
            acc += v.1;
            acc >= total / 2.0
        })
        .map_or(0.0, |v| v.0);
    let agree: f32 = votes.iter().filter(|v| (v.0 - median).abs() <= 1.0).map(|v| v.1).sum();
    (agree >= SKEW_AGREE * total).then_some(median)
}

/// A region this many times longer than tall votes on the skew.
const SKEW_MIN_ASPECT: f32 = 4.0;
/// Share of the vote weight that must agree with the median to within a degree.
const SKEW_AGREE: f32 = 0.6;
/// Widest skew [`skew_degrees`] looks for, either way.
pub const SKEW_MAX_DEGREES: f32 = 20.0;

/// Probability map -> word boxes in SOURCE image coordinates.
///
/// This is `PaddleOCR`'s `DBPostProcess`, with one deliberate deviation recorded
/// rather than hidden: the reference emits rotated quadrilaterals and we emit
/// their axis-aligned bounds, because everything downstream — line grouping and
/// crop extraction — is axis-aligned. §8.8 measured deskew at 0.1 pp on its
/// corpora; a skewed page is now straightened BEFORE this runs instead (see
/// [`skew_degrees`] and `OcrOptions::deskew`), so the boxes stay axis-aligned.
/// The rotated rect is still computed, because its area and perimeter drive
/// the unclip.
///
/// The unclip is not optional. DB is trained against *shrunk* polygons, so a
/// raw thresholded region is systematically tighter than the text it covers —
/// the same tightness §8.13 measured as a 16-point CER cause with CRAFT. The
/// expansion is what makes these boxes crop-ready.
#[must_use] 
pub fn boxes_from_probability(
    prob: &[f32],
    w: usize,
    h: usize,
    sx: f32,
    sy: f32,
    unclip: f32,
) -> Vec<crate::boxes::DetBox> {
    let bin_thr = env_f32("FFAI_DB_BIN", BIN_THRESHOLD);
    let box_thr = env_f32("FFAI_DB_BOX", BOX_THRESHOLD);
    let ratio = env_f32("FFAI_DB_UNCLIP", unclip);

    let mut mask = Mask::above(&prob[..w * h], w, bin_thr);
    let mut out = Vec::new();
    let mut stack = Vec::new();
    let mut rows: Vec<(u32, u32)> = Vec::new();

    let mut from = 0;
    while let Some(start) = mask.next_set(from) {
        from = start + 1;
        mask.take_blob(start, &mut stack, &mut rows);

        let Some(rect) = min_area_rect(&convex_hull(row_ends(&rows, mask.row_of(start)))) else { continue };
        let (rw, rh) = rect.dims();
        if rw.min(rh) < MIN_SIDE {
            continue;
        }

        // box_score_fast, scored BEFORE unclipping — expanding first would drag
        // background into the mean and reject real text.
        let score = box_score_fast(prob, w, h, &rect.corners());
        if score < box_thr {
            continue;
        }

        // Unclip by the Vatti offset the reference uses: distance =
        // area * ratio / perimeter, applied outward on every side.
        let d = rw * rh * ratio / (2.0 * (rw + rh)).max(1e-6);
        let grown = RotRect {
            lo_u: rect.lo_u - d,
            hi_u: rect.hi_u + d,
            lo_v: rect.lo_v - d,
            hi_v: rect.hi_v + d,
            ..rect
        };
        let (gw, gh) = grown.dims();
        if gw.min(gh) < MIN_SIDE + 2.0 {
            continue;
        }

        let (gx0, gy0, gx1, gy1) = grown.aabb();
        let (x0, y0) = ((gx0 / sx).round().max(0.0) as usize, (gy0 / sy).round().max(0.0) as usize);
        let x1 = ((gx1 / sx).round().max(0.0) as usize).min((w as f32 / sx).round() as usize);
        let y1 = ((gy1 / sy).round().max(0.0) as usize).min((h as f32 / sy).round() as usize);
        if x1 > x0 && y1 > y0 {
            out.push(crate::boxes::DetBox { x0, y0, x1, y1, score });
        }
    }
    split_internal_gutters(out, prob, w, h, sx, sy, bin_thr)
}

/// Split a detected line that bridges a column gutter.
///
/// §8.85: on `omni-0069` one component spanned both columns, so its text came
/// out interleaved — `"...Knowledge   except that the range is 0..."`, left
/// column then right column inside a SINGLE line. No reordering can recover
/// that, and worse, the merged box spans 77 % of the page, so `is_spanning`
/// fires and `xy_cut_pernode` abandons the column grid for the whole page.
/// Three such lines out of ninety cost 56.3 pp there, and 20 lines of 26 671
/// across the holdout carry 17 % of ALL ordering damage.
///
/// The gutter is visible in the evidence we already have: a column of the
/// probability map with no text in it, running the full height of the box.
/// Unclip dilation (`UNCLIP_LINE` = 1.5) is what closes that gap in the MASK,
/// but the underlying map still shows it — so the split is read from the map
/// rather than guessed from geometry.
///
/// **The evidence is not in the box and not in the map — it is in the PAGE.**
/// Two rules were built and refuted on `omni-0069` first:
///
/// * *a gutter is a wide gap*: it is 9 map columns against a 30-row box, well
///   under a line height, so any absolute rule keyed to line height rejects it;
/// * *a gutter is the outlier gap on its line*: the widest interior run is 9 and
///   the SECOND widest is 8 — a word space of nearly the same size, so dominance
///   does not separate them either.
///
/// And the probability map cannot arbitrate: at the true gutter the merged boxes
/// read max probability **1.000**. `DBNet` hallucinates ink across the columns,
/// which is why the component bridged in the first place. A map-based split
/// looks principled and is searching evidence that is not there.
///
/// What does separate them is that a word space falls at a random x on each
/// line while a column gutter sits at the SAME x on every line of the page. So
/// the gutter is established from the COVERAGE PROFILE of all boxes — columns
/// crossed by almost no line — and any box straddling one is split there.
///
/// **Measured, and REFUSED as written — but the diagnosis is confirmed.** On
/// holdout the split is BIMODAL: `omni-0069` goes 70.26 % -> **1.92 %**, its
/// entire failure being this one defect, while `omni-0140` goes 13.03 % ->
/// 69.26 %. Net +2.56 pp, 13 pages better and 100 worse.
///
/// The obvious repair — tighten `FFAI_GUTTER_COV` so only clean gutters split —
/// was swept on TRAIN (holdout would have contaminated every number in
/// §8.68-§8.85) and does not exist:
///
/// | `FFAI_GUTTER_COV` | train CER | pages |
/// |---|---:|---|
/// | off | **19.90 %** | — |
/// | 0.10 | 21.89 % | 5 better, 31 worse |
/// | 0.05 | 20.73 % | 3 better, 22 worse |
/// | 0.02 | 20.79 % | **0 better**, 13 worse |
/// | 0.01 / 0.00 | 19.90 % | never fires |
///
/// **Tightening kills the wins before the losses**, and train carries the defect
/// at 10 of 80 pages (12.5 %, three times holdout's rate), so this is not a
/// population artifact. Gutter CLEANLINESS does not separate the pages this
/// helps from the pages it wrecks.
///
/// Left as the seam for a better predicate, defaulted OFF so nothing ships. The
/// untried signal is `boxes::find_gutters` — the ordering path's own calibrated
/// gutter finder — rather than this ad-hoc coverage profile.
/// `FFAI_GUTTER_SPLIT` = 0 disables the pass.
fn split_internal_gutters(
    boxes: Vec<crate::boxes::DetBox>,
    prob: &[f32],
    w: usize,
    h: usize,
    sx: f32,
    sy: f32,
    bin_thr: f32,
) -> Vec<crate::boxes::DetBox> {
    if env_f32("FFAI_GUTTER_SPLIT", 0.0) <= 0.0 || boxes.len() < 8 {
        return boxes;
    }
    let page_w = (w as f32 / sx).round().max(1.0) as usize;
    // Use the ORDERING path's gutter finder, not a profile invented here. It
    // ERODES each box by ~0.6x its height before projecting, undoing the
    // UNCLIP_LINE dilation that closes a real gutter — the ad-hoc coverage
    // profile did not, which is the likeliest reason it fired on pages with no
    // columns at all. It also skips spanning lines, so a merged box cannot veto
    // the very gutter it straddles, and its thresholds are calibrated across
    // §8.54/§8.55 rather than guessed.
    let as_lines: Vec<Vec<crate::boxes::DetBox>> = boxes.iter().map(|b| vec![*b]).collect();
    let gutters = crate::boxes::find_gutters(&as_lines, page_w);
    if gutters.is_empty() {
        return boxes;
    }
    let cuts: Vec<usize> = gutters.iter().map(|g| (g.0 + g.1) / 2).collect();
    let mut out = Vec::with_capacity(boxes.len() + cuts.len());
    for b in boxes {
        let mut left = b.x0;
        for &g in &cuts {
            if g > left && g < b.x1 {
                out.push(crate::boxes::DetBox { x0: left, x1: g, ..b });
                left = g;
            }
        }
        out.push(crate::boxes::DetBox { x0: left, ..b });
    }
    let _ = (prob, h, sy, bin_thr);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;

    fn bits(t: &Tensor) -> Vec<u32> {
        t.flatten_all().unwrap().to_vec1::<f32>().unwrap().iter().map(|v| v.to_bits()).collect()
    }

    /// The direct interleave against the permute-and-reshape it replaces.
    #[test]
    fn interleave_matches_permute() {
        for (n, oc, kh, kw, h, w) in
            [(1, 24, 2, 2, 7, 13), (1, 1, 2, 2, 5, 8), (2, 3, 2, 2, 1, 1), (2, 3, 3, 3, 4, 5), (1, 2, 1, 4, 3, 3)]
        {
            let y = Tensor::randn(0f32, 1.0, (n, oc * kh * kw, h * w), &Device::Cpu).unwrap();
            let want = y
                .reshape((n, oc, kh, kw, h, w))
                .unwrap()
                .permute((0, 1, 4, 2, 5, 3))
                .unwrap()
                .reshape((n, oc, h * kh, w * kw))
                .unwrap();
            let got = y.apply_op1_no_bwd(&Interleave { oc, kh, kw, h, w }).unwrap();
            assert_eq!(got.dims(), want.dims());
            assert_eq!(bits(&got), bits(&want), "{n} {oc} {kh}x{kw} {h}x{w}");
        }
    }

    /// The hull of the row ends is the hull of the whole blob, vertex for
    /// vertex and in the same order, on blobs of every shape from one pixel up.
    #[test]
    fn row_ends_give_the_whole_blobs_hull() {
        let (w, h) = (41usize, 29usize);
        let mut seed = 0x2545_F491u32;
        let mut rnd = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        };
        let mut blobs = 0;
        for density in [6u32, 25, 40, 50, 70, 100] {
            for _ in 0..6 {
                let prob: Vec<f32> = (0..w * h).map(|_| (rnd() % 100) as f32).collect();
                let mut mask = Mask::above(&prob, w, (100 - density) as f32 - 0.5);
                let mut seen: Vec<bool> =
                    prob.iter().map(|&p| p > (100 - density) as f32 - 0.5).collect();
                let mut from = 0;
                while let Some(start) = mask.next_set(from) {
                    from = start + 1;
                    let (mut stack, mut rows) = (Vec::new(), Vec::new());
                    mask.take_blob(start, &mut stack, &mut rows);
                    // The same blob by the plain fill, range tests and all.
                    let first = seen.iter().position(|&m| m).unwrap();
                    assert_eq!(first, mask.row_of(start) * w + start % mask.stride - 1);
                    let mut all: Vec<(f32, f32)> = Vec::new();
                    let mut todo = vec![first];
                    seen[first] = false;
                    while let Some(i) = todo.pop() {
                        let (x, y) = ((i % w) as i32, (i / w) as i32);
                        all.push((x as f32, y as f32));
                        for (nx, ny) in (-1..=1).flat_map(|dy| (-1..=1).map(move |dx| (x + dx, y + dy))) {
                            if nx < 0 || ny < 0 || nx >= w as i32 || ny >= h as i32 {
                                continue;
                            }
                            let j = ny as usize * w + nx as usize;
                            if std::mem::take(&mut seen[j]) {
                                todo.push(j);
                            }
                        }
                    }
                    assert!(!all.is_empty() && stack.is_empty());
                    assert_eq!(convex_hull(row_ends(&rows, mask.row_of(start))), convex_hull(all));
                    blobs += 1;
                }
                assert!(seen.iter().all(|&m| !m) && mask.cells.iter().all(|&m| m == 0));
            }
        }
        assert!(blobs > 100, "only {blobs} blobs");
    }

    /// The one-pass epilogue against candle's chain of ops, in all four of its
    /// forms: every element is written, with the same bits.
    #[test]
    fn rep_epilogue_matches_candle_chain() {
        let d = Device::Cpu;
        let x = (Tensor::randn(0f32, 1.0, (2, 5, 7, 19), &d).unwrap() * 4.0).unwrap();
        let b = Tensor::randn(0f32, 1.0, 5, &d).unwrap();
        for biased in [false, true] {
            for act in [None, Some((1.25f64, -0.375f64))] {
                let bias = if biased { b.to_vec1::<f32>().unwrap() } else { Vec::new() };
                let got = x.apply_op1_no_bwd(&RepEpilogue { bias, act }).unwrap();
                let mut want = x.clone();
                if biased {
                    want = want.broadcast_add(&b.reshape((1, 5, 1, 1)).unwrap()).unwrap();
                }
                if let Some((s, a)) = act {
                    want = hardswish(&want).unwrap().affine(s, a).unwrap();
                }
                assert_eq!(got.dims(), want.dims());
                assert_eq!(bits(&got), bits(&want), "bias {biased} act {act:?}");
            }
        }
    }

    /// The map's sigmoid against the exact one, and its eight-lane build
    /// against the baseline one over every tail length.
    #[test]
    fn map_sigmoid_matches_exact() {
        let x: Vec<f32> = (0..=60_000).map(|i| i as f32 * 1e-3 - 30.0).collect();
        let n = x.len();
        let t = Tensor::from_vec(x.clone(), (1, 1, 1, n), &candle_core::Device::Cpu).unwrap();
        let got = probabilities(t).unwrap().flatten_all().unwrap().to_vec1::<f32>().unwrap();
        for (x, g) in x.iter().zip(&got) {
            let want = 1.0 / (1.0 + (-f64::from(*x)).exp());
            let d = (f64::from(*g) - want).abs();
            assert!(d < 5e-6, "sigmoid({x}) = {g}, exactly {want}");
        }
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            for n in 0..70usize {
                let mut plain: Vec<f32> = (0..n).map(|i| i as f32 * 0.37 - 9.0).collect();
                if n > 5 {
                    plain[5] = f32::NAN;
                }
                let mut wide = plain.clone();
                sigmoid(&mut plain);
                // SAFETY: AVX2 was just detected.
                #[allow(unsafe_code)]
                unsafe { sigmoid_avx2(&mut wide) };
                let same = plain.iter().zip(&wide).all(|(a, b)| a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()));
                assert!(same, "{n} pixels");
            }
        }
    }

    /// The eight-lane build of the epilogue against the baseline one, over
    /// every tail length, across both clamps, with signed zeros and a NaN.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn rep_plane_avx2_matches_scalar() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        for n in 0..70usize {
            let x: Vec<f32> = (0..n)
                .map(|i| match i {
                    3 => -0.0,
                    11 => f32::NAN,
                    _ => ((i * 37 + n) % 101) as f32 * 0.17 - 8.0,
                })
                .collect();
            for bias in [None, Some(0.31f32)] {
                for act in [None, Some((1.25f32, -0.375f32))] {
                    // SAFETY: both builds write all `n` elements, and AVX2 was
                    // detected above.
                    #[allow(unsafe_code)]
                    let (plain, wide) = unsafe {
                        (
                            crate::uninit::vec_filled_by(n, |o| rep_plane(bias, act, &x, o)),
                            crate::uninit::vec_filled_by(n, |o| rep_plane_avx2(bias, act, &x, o)),
                        )
                    };
                    let bits = |v: &[f32]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
                    assert_eq!(bits(&wide), bits(&plain), "{n} elements, {bias:?} {act:?}");
                }
            }
        }
    }

    /// The block scan finds what a cell-by-cell scan finds, from every start,
    /// with set cells on either side of a block's edge and none at all.
    #[test]
    fn next_set_matches_a_plain_scan() {
        for set in [&[][..], &[0], &[31, 32, 33], &[5, 64, 127, 128, 199], &[200]] {
            let mut cells = vec![0u8; 201];
            for &i in set {
                cells[i] = 1;
            }
            let mask = Mask { cells, stride: 3 };
            for from in 0..=202 {
                let want = (from..201).find(|&i| mask.cells[i] != 0);
                assert_eq!(mask.next_set(from), want, "{set:?} from {from}");
            }
        }
    }

    /// The one-pass top-down step against candle's upsample and add, on both
    /// builds of the loop.
    #[test]
    fn add_upsampled_matches_candle() {
        let d = Device::Cpu;
        for (c, h, w) in [(96, 9, 23), (3, 1, 1), (2, 4, 16), (1, 5, 17)] {
            let low = Tensor::randn(0f32, 1.0, (1, c, h, w), &d).unwrap();
            let lat = Tensor::randn(0f32, 1.0, (1, c, 2 * h, 2 * w), &d).unwrap();
            let want = (&lat + low.upsample_nearest2d(2 * h, 2 * w).unwrap()).unwrap();
            let got = add_upsampled(&lat, &low).unwrap();
            assert_eq!(got.dims(), want.dims());
            assert_eq!(bits(&got), bits(&want), "{c}x{h}x{w}");
            let flat = |t: &Tensor| t.flatten_all().unwrap().to_vec1::<f32>().unwrap();
            // SAFETY: the plain loop writes every row pair of the output.
            #[allow(unsafe_code)]
            let plain = unsafe {
                crate::uninit::vec_filled_by(want.elem_count(), |o| {
                    add_doubled(&flat(&lat), &flat(&low), 2 * w, o);
                })
            };
            assert_eq!(plain, flat(&want));
        }
        // Four times the values in rows that do not pair up: refused by the op
        // itself, which would otherwise leave part of its output unwritten.
        let flat = |shape| Tensor::ones(shape, candle_core::DType::F32, &d).unwrap();
        for (lat, low) in [((1, 1, 1, 8), (1, 1, 1, 2)), ((1, 1, 3, 4), (1, 1, 3, 1))] {
            assert!(flat(lat).apply_op2_no_bwd(&flat(low), &AddDoubled).is_err(), "{lat:?} {low:?}");
        }
        // A level that is not twice the other still goes through candle.
        let low = Tensor::ones((1, 2, 2, 3), candle_core::DType::F32, &d).unwrap();
        let lat = Tensor::ones((1, 2, 6, 6), candle_core::DType::F32, &d).unwrap();
        assert_eq!(add_upsampled(&lat, &low).unwrap().dims(), &[1, 2, 6, 6]);
    }

    /// The matmul form against candle's own transposed convolution.
    #[test]
    fn tiled_transpose_matches_candle() {
        let d = Device::Cpu;
        let w = Tensor::randn(0f32, 1.0, (6, 4, 2, 2), &d).unwrap();
        let b = Tensor::randn(0f32, 1.0, 4, &d).unwrap();
        let conv = ConvTranspose2d::new(w, Some(b), ConvTranspose2dConfig { stride: 2, ..Default::default() });
        let x = Tensor::randn(0f32, 1.0, (1, 6, 9, 11), &d).unwrap();
        let want = conv.forward(&x).unwrap();
        let ours = TiledTranspose::new(conv).unwrap();
        assert!(ours.matrix.is_some());
        let got = ours.forward(&x).unwrap();
        assert_eq!(got.dims(), want.dims());
        let diff = (got - want).unwrap().abs().unwrap().max_all().unwrap().to_scalar::<f32>().unwrap();
        assert!(diff < 1e-5, "max abs diff {diff}");
    }
}
