//! PP-OCRv5 mobile recognition (SVTR) — the matched half of our detector.
//!
//! We pair a 2024 PP-OCRv5 DETECTOR with EasyOCR's 2019 VGG-CRNN recognizer.
//! §8.165 measured the mismatch: with detection held constant and only the
//! recognizer swapped, SVTR reads our hardest stylized pages at 40.12 % against
//! CRNN's 44.13 % (-4.01 pp) AND the clean controls at 2.66 % against 3.20 %
//! (-0.53 pp). It wins on both halves, so the 18,383-class multilingual head's
//! confusability risk did not materialise.
//!
//! ## Written against the checkpoint, not a paper
//!
//! Structure and constants come from the recorded inference program
//! (`corpora/refs/fixtures/ppocrv5_mobile_rec_graph.json`, 407 ops with their
//! weights, strides, groups and paddings), and the backbone table below is
//! GENERATED from it rather than transcribed — hand-copying 30 layers is the
//! error class that yields fluent-but-wrong text.
//!
//! §8.167 wrote a numpy reference first and matched the paddle oracle at
//! **1.3e-5**. Three hypotheses died there, two of which looked correct:
//! skipping the head convs still matched EVERY SHAPE, and `concat([h, h])`
//! scored 100 % argmax agreement while being structurally wrong. What fixed it
//! was an op's `struct_name` — `/MultiHead/SequenceEncoder/EncoderWithSVTR/` —
//! revealing that the encoder keeps a SHORTCUT concatenated with its own output
//! (960 = 480 shortcut + 480 encoder). This port carries that structure.
//!
//! `examples/svtr_oracle.rs` asserts this module against the same fixture.

use candle_core::{DType, Device, Result, Tensor, D};
use candle_nn::{ops::softmax, Module, VarBuilder};

/// One backbone unit: conv -> +bias -> LAB -> hardswish -> LAB.
/// BatchNorm is folded into the weights at export, so only the stem has a real
/// one; every other block's `.b_0` IS the folded bias.
struct Blk(&'static str, usize, (usize, usize), (usize, usize));
/// Squeeze-excite: global avg -> conv -> relu -> conv -> hardsigmoid -> scale.
struct Se(&'static str, &'static str);

enum Stage {
    Blk(Blk),
    Se(Se),
}

/// Generated from the recorded graph; 28 blocks and 2 SE branches, in order.
fn backbone_spec() -> Vec<Stage> {
    use Stage::{Blk as B, Se as S};
    vec![
        B(Blk("conv2d_136", 16, (1, 1), (1, 1))),
        B(Blk("conv2d_137", 1, (1, 1), (0, 0))),
        B(Blk("conv2d_138", 32, (1, 1), (1, 1))),
        B(Blk("conv2d_139", 1, (1, 1), (0, 0))),
        B(Blk("conv2d_140", 64, (1, 1), (1, 1))),
        B(Blk("conv2d_141", 1, (1, 1), (0, 0))),
        B(Blk("conv2d_142", 64, (2, 1), (1, 1))),
        B(Blk("conv2d_143", 1, (1, 1), (0, 0))),
        B(Blk("conv2d_144", 128, (1, 1), (1, 1))),
        B(Blk("conv2d_145", 1, (1, 1), (0, 0))),
        B(Blk("conv2d_146", 128, (1, 2), (1, 1))),
        B(Blk("conv2d_147", 1, (1, 1), (0, 0))),
        B(Blk("conv2d_148", 240, (1, 1), (2, 2))),
        B(Blk("conv2d_149", 1, (1, 1), (0, 0))),
        B(Blk("conv2d_150", 240, (1, 1), (2, 2))),
        B(Blk("conv2d_151", 1, (1, 1), (0, 0))),
        B(Blk("conv2d_152", 240, (1, 1), (2, 2))),
        B(Blk("conv2d_153", 1, (1, 1), (0, 0))),
        B(Blk("conv2d_154", 240, (1, 1), (2, 2))),
        B(Blk("conv2d_155", 1, (1, 1), (0, 0))),
        B(Blk("conv2d_156", 240, (2, 1), (2, 2))),
        S(Se("conv2d_96", "conv2d_97")),
        B(Blk("conv2d_157", 1, (1, 1), (0, 0))),
        B(Blk("conv2d_158", 480, (1, 1), (2, 2))),
        S(Se("conv2d_107", "conv2d_108")),
        B(Blk("conv2d_159", 1, (1, 1), (0, 0))),
        B(Blk("conv2d_160", 480, (2, 1), (2, 2))),
        B(Blk("conv2d_161", 1, (1, 1), (0, 0))),
        B(Blk("conv2d_162", 480, (1, 1), (2, 2))),
        B(Blk("conv2d_163", 1, (1, 1), (0, 0))),
    ]
}

const BN_EPS: f64 = 1e-5;
/// The final encoder norm uses a tighter epsilon than the rest (recorded).
const LN_EPS: f64 = 1e-5;
const LN_EPS_FINAL: f64 = 1e-6;
const HEADS: usize = 8;
/// `HEAD_DIM^-0.5`, precomputed — see `attention`.
///
/// # This constant was WRONG, and the guard on it could not fire
///
/// It was first written as `0.125`. `0.125` is `64^-0.5`; `HEAD_DIM` is 15,
/// whose inverse square root is `0.2581988897…` — a **2.07x** error on every
/// attention score in the model, i.e. a temperature change on every softmax.
/// The paddle oracle caught it at `max abs 6.760e-2` against a `1e-4` bar,
/// while argmax agreement stayed at **100 %**, which is exactly why argmax
/// agreement is not evidence (see `examples/svtr_oracle.rs`).
///
/// The guard was a `debug_assert!` comparing it against
/// `(HEAD_DIM as f64).powf(-0.5)`. That assertion is correct and it never
/// ran: `debug_assert!` compiles out in release, and release is the only
/// profile the oracle, the benches and production ever use. **A guard that
/// cannot fire where the code runs is not a guard.** It is now a real test
/// (`attn_scale_matches_head_dim`), which runs in both profiles.
const ATTN_SCALE: f64 = 0.258_198_889_747_161_15;

const HEAD_DIM: usize = 15;

pub struct Svtr {
    vb: VarBuilder<'static>,
    n_class: usize,
    /// The whole graph with its weights in hand, built by the first forward.
    ///
    /// # Why not a lookup per forward
    ///
    /// `VarBuilder::get_unchecked` on a mmaped safetensors backend is not a
    /// map lookup. It calls `MmapedSafetensors::load`, which calls candle's
    /// `convert` — and that **allocates a fresh tensor and copies the weight
    /// out of the mapping**, every call: the whole parameter set, once per
    /// crop. Keeping the tensors in a map under their names removed that copy
    /// and left the rest: two hundred names formatted, hashed and compared,
    /// every batch norm's scale and shift worked out again, every epilogue's
    /// parameters copied into fresh vectors. None of it depends on the crop,
    /// so all of it is done here, once.
    ///
    /// Built on the first forward rather than at load, so an engine that never
    /// sees a line of text never pays for the copy. If several forwards arrive
    /// first, each builds a graph and one is kept: a caller about to read
    /// crops in parallel calls [`Svtr::prepare`] before it fans out.
    graph: OnceLock<Graph>,
}

fn hardswish(x: &Tensor) -> Result<Tensor> {
    ((x + 3.0)?.clamp(0.0, 6.0)? * x)? / 6.0
}

fn hardsigmoid(x: &Tensor) -> Result<Tensor> {
    ((x / 6.0)? + 0.5)?.clamp(0.0, 1.0)
}

fn swish(x: &Tensor) -> Result<Tensor> {
    x * candle_nn::ops::sigmoid(x)?
}

/// `FFAI_SVTR_FUSED=0` sends the backbone through the unfused candle chain
/// and candle's conv for 1x1s, so the fast path stays one variable from its
/// oracle.
fn fused() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| std::env::var("FFAI_SVTR_FUSED").as_deref() != Ok("0"))
}

/// `lab(hardswish(lab(conv + bias)))` in ONE pass over the activation. Each
/// parameter is per channel, or one value broadcast to every channel.
///
/// The unfused form ([`Epilogue::chain`]) is eight candle ops — bias add, two
/// affine blocks of two ops each, and hardswish's add, clamp, multiply and
/// divide — each a full read, write and allocation of the block's output.
/// `PdfCraft`'s page profile put those passes at a third of the backbone. The
/// arithmetic below is candle's own, operation for operation (`+ 3.0` is
/// `v * 1 + 3`, `clamp` is maximum-then-minimum, `/ 6.0` is `v * (1/6) + 0`),
/// and Rust never contracts a multiply-add on its own, so the result is
/// bit-identical to the unfused chain. `FFAI_SVTR_FUSED=0` restores that chain
/// for an A/B.
struct Epilogue {
    bias: Vec<f32>,
    s1: Vec<f32>,
    b1: Vec<f32>,
    s2: Vec<f32>,
    b2: Vec<f32>,
}

impl Epilogue {
    /// The candle ops the one pass replaces, which stay as its oracle.
    fn chain(&self, x: &Tensor) -> Result<Tensor> {
        let p = |v: &[f32]| Tensor::from_slice(v, (1, v.len(), 1, 1), x.device());
        let y = x.broadcast_add(&p(&self.bias)?)?;
        let y = y.broadcast_mul(&p(&self.s1)?)?.broadcast_add(&p(&self.b1)?)?;
        hardswish(&y)?.broadcast_mul(&p(&self.s2)?)?.broadcast_add(&p(&self.b2)?)
    }
}

/// Softmax over the last dimension, in place, a row at a time.
///
/// The head has 18,385 classes per timestep. Candle's softmax walks them five
/// times — max, subtract, `exp`, sum, divide — into three buffers of the full
/// size; here each row gets the house row kernels (max, then `exp` and sum
/// together) and one division, where it lies. The kernel's `exp` is a
/// polynomial, about 4e-6 relative off libm's, so this is close to candle's
/// answer and not bit-equal to it. `FFAI_SVTR_FUSED=0` runs candle's.
struct SoftmaxRows;

impl candle_core::InplaceOp1 for SoftmaxRows {
    fn name(&self) -> &'static str {
        "ffai-svtr-softmax"
    }

    fn cpu_fwd(
        &self,
        s: &mut candle_core::CpuStorage,
        l: &candle_core::Layout,
    ) -> Result<()> {
        let candle_core::CpuStorage::F32(data) = s else {
            candle_core::bail!("ffai-svtr-softmax: f32 only")
        };
        let Some((o0, o1)) = l.contiguous_offsets() else {
            candle_core::bail!("ffai-svtr-softmax: non-contiguous input")
        };
        let n = l.shape().dims().last().copied().unwrap_or(1).max(1);
        let kernels = ffai_core::fastmath::row_kernels();
        for row in data[o0..o1].chunks_exact_mut(n) {
            softmax_row(row, &kernels);
        }
        Ok(())
    }
}

fn softmax_row(row: &mut [f32], kernels: &ffai_core::fastmath::RowKernels) {
    let max = (kernels.max)(row);
    // `max` is the row's own, which is this kernel's precondition.
    let sum = (kernels.exp_sub_rowmax_sum)(row, max);
    for v in row {
        *v /= sum;
    }
}

/// [`SoftmaxRows`] on a tensor this module has just computed and holds alone.
fn softmax_rows(y: Tensor) -> Result<Tensor> {
    if !(fused() && y.device().is_cpu() && y.dtype() == DType::F32 && y.is_contiguous()) {
        return softmax(&y, D::Minus1);
    }
    y.inplace_op1(&SoftmaxRows)?;
    Ok(y)
}

impl candle_core::CustomOp1 for Epilogue {
    fn name(&self) -> &'static str {
        "ffai-svtr-epilogue"
    }

    fn cpu_fwd(
        &self,
        s: &candle_core::CpuStorage,
        l: &candle_core::Layout,
    ) -> Result<(candle_core::CpuStorage, candle_core::Shape)> {
        use crate::par::prelude::*;
        let candle_core::CpuStorage::F32(inp) = s else {
            candle_core::bail!("ffai-svtr-epilogue: f32 only")
        };
        let Some((o0, o1)) = l.contiguous_offsets() else {
            candle_core::bail!("ffai-svtr-epilogue: non-contiguous input")
        };
        let inp = &inp[o0..o1];
        let (_, c, h, w) = l.shape().dims4()?;
        let ok = |p: &[f32]| p.len() == 1 || p.len() == c;
        if !(ok(&self.bias) && ok(&self.s1) && ok(&self.b1) && ok(&self.s2) && ok(&self.b2)) {
            candle_core::bail!("ffai-svtr-epilogue: parameter length is neither 1 nor {c}")
        }
        let at = |p: &[f32], ch: usize| if p.len() == 1 { p[0] } else { p[ch] };
        let plane = (h * w).max(1);
        #[cfg(target_arch = "x86_64")]
        let avx2 = std::arch::is_x86_feature_detected!("avx2");
        let pass = |out: &mut [std::mem::MaybeUninit<f32>]| {
            out.par_chunks_mut(plane).zip(inp.par_chunks(plane)).enumerate().for_each(|(i, (o, x))| {
                let p = [&self.bias, &self.s1, &self.b1, &self.s2, &self.b2].map(|p| at(p, i % c));
                #[cfg(target_arch = "x86_64")]
                if avx2 {
                    // SAFETY: AVX2 was detected above.
                    #[allow(unsafe_code)]
                    unsafe { epilogue_plane_avx2(p, x, o) };
                    return;
                }
                epilogue_plane(p, x, o);
            });
        };
        // SAFETY: the output has the input's length, both are cut into the same
        // planes, and `epilogue_plane` writes every element of its plane.
        #[allow(unsafe_code)]
        let out = unsafe { crate::uninit::vec_filled_by(inp.len(), pass) };
        Ok((candle_core::CpuStorage::F32(out), l.shape().clone()))
    }
}

/// One plane of [`Epilogue`], its parameters in the order of the fields. `out`
/// is as long as `x` and all of it is written.
#[inline(always)]
fn epilogue_plane(
    [bias, s1, b1, s2, b2]: [f32; 5],
    x: &[f32],
    out: &mut [std::mem::MaybeUninit<f32>],
) {
    // Candle's `/ 6.0` is an affine with this multiplier.
    let sixth = (1.0f64 / 6.0) as f32;
    for (o, &x) in out.iter_mut().zip(x) {
        let v = x + bias;
        let v = v * s1 + b1;
        let t = v * 1.0 + 3.0;
        let t = if t < 0.0 { 0.0 } else { t };
        let t = if t > 6.0 { 6.0 } else { t };
        let v = (t * v) * sixth + 0.0;
        o.write(v * s2 + b2);
    }
}

/// The same loop compiled for eight lanes. FMA stays off, and Rust fuses
/// nothing by itself, so every operation rounds as it does at the baseline and
/// the bits cannot differ. aarch64 and wasm32 use their baseline lanes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn epilogue_plane_avx2(p: [f32; 5], x: &[f32], out: &mut [std::mem::MaybeUninit<f32>]) {
    epilogue_plane(p, x, out);
}

/// A convolution of the recorded graph: weight, stride, padding and groups,
/// and the bias as `(1, c, 1, 1)` where this layer is the one that adds it.
struct Conv {
    w: Tensor,
    bias: Option<Tensor>,
    stride: (usize, usize),
    pad: (usize, usize),
    groups: usize,
}

/// A batch norm at inference: one scale and one shift per channel.
struct Norm {
    scale: Tensor,
    shift: Tensor,
}

struct LayerNorm {
    w: Tensor,
    b: Tensor,
    eps: f64,
}

struct Linear {
    w: Tensor,
    b: Tensor,
}

enum Step {
    Block(Conv, Epilogue),
    Se(Conv, Conv),
}

/// One SVTR block: norm, attention, norm, MLP.
struct EncBlock {
    ln1: LayerNorm,
    qkv: Linear,
    proj: Linear,
    ln2: LayerNorm,
    fc1: Linear,
    fc2: Linear,
}

/// The recorded graph with every weight resolved. See [`Svtr::graph`].
struct Graph {
    stem: (Conv, Norm),
    backbone: Vec<Step>,
    neck: [(Conv, Norm); 2],
    blocks: [EncBlock; 2],
    norm: LayerNorm,
    head: [(Conv, Norm); 3],
    classes: Linear,
}

/// Copies a weight out of the mapping.
///
/// Counted so the traffic is a DETERMINISTIC number rather than a wall clock:
/// `examples/svtr_weight_traffic.rs` reports elements copied on the first
/// forward against every forward after it.
fn fetch(vb: &VarBuilder<'static>, name: &str) -> Result<Tensor> {
    let t = vb.get_unchecked(name)?;
    ffai_core::cost::copy(t.elem_count() as u64);
    Ok(t)
}

/// One value per channel, shaped to broadcast over `(b, c, h, w)`.
fn per_channel(t: &Tensor) -> Result<Tensor> {
    t.reshape((1, t.elem_count(), 1, 1))
}

impl Conv {
    fn resolve(
        vb: &VarBuilder<'static>,
        name: &str,
        stride: (usize, usize),
        pad: (usize, usize),
        groups: usize,
        bias: bool,
    ) -> Result<Self> {
        let w = fetch(vb, &format!("{name}.w_0"))?;
        let bias = if bias {
            Some(per_channel(&fetch(vb, &format!("{name}.b_0"))?)?)
        } else {
            None
        };
        Ok(Self { w, bias, stride, pad, groups })
    }
}

impl Norm {
    fn resolve(vb: &VarBuilder<'static>, name: &str) -> Result<Self> {
        let mean = fetch(vb, &format!("{name}.w_1"))?;
        let var = fetch(vb, &format!("{name}.w_2"))?;
        let gamma = fetch(vb, &format!("{name}.w_0"))?;
        let beta = fetch(vb, &format!("{name}.b_0"))?;
        let s = (gamma / (var + BN_EPS)?.sqrt()?)?;
        let shift = (beta - (mean * &s)?)?;
        Ok(Self { scale: per_channel(&s)?, shift: per_channel(&shift)? })
    }
}

impl LayerNorm {
    fn resolve(vb: &VarBuilder<'static>, name: &str, eps: f64) -> Result<Self> {
        let w = fetch(vb, &format!("{name}.w_0"))?;
        let b = fetch(vb, &format!("{name}.b_0"))?;
        Ok(Self { w, b, eps })
    }
}

impl Linear {
    fn resolve(vb: &VarBuilder<'static>, name: &str) -> Result<Self> {
        let w = fetch(vb, &format!("{name}.w_0"))?;
        let b = fetch(vb, &format!("{name}.b_0"))?;
        Ok(Self { w, b })
    }
}

impl Epilogue {
    /// The folded bias of `conv` and the affine blocks `lab` and `lab + 1`:
    /// the recorded graph numbers them in the order it consumes them.
    fn resolve(vb: &VarBuilder<'static>, conv: &str, lab: usize) -> Result<Self> {
        let v = |name: String| fetch(vb, &name)?.flatten_all()?.to_vec1::<f32>();
        Ok(Self {
            bias: v(format!("{conv}.b_0"))?,
            s1: v(format!("learnable_affine_block_{lab}.w_0"))?,
            b1: v(format!("learnable_affine_block_{lab}.w_1"))?,
            s2: v(format!("learnable_affine_block_{}.w_0", lab + 1))?,
            b2: v(format!("learnable_affine_block_{}.w_1", lab + 1))?,
        })
    }
}

impl Graph {
    fn resolve(vb: &VarBuilder<'static>) -> Result<Self> {
        let unit = |conv: &str, stride, pad, bn: &str| {
            Ok::<_, candle_core::Error>((
                Conv::resolve(vb, conv, stride, pad, 1, false)?,
                Norm::resolve(vb, bn)?,
            ))
        };
        let block = |ln: [&str; 2], lin: [&str; 4]| {
            Ok::<_, candle_core::Error>(EncBlock {
                ln1: LayerNorm::resolve(vb, ln[0], LN_EPS)?,
                qkv: Linear::resolve(vb, lin[0])?,
                proj: Linear::resolve(vb, lin[1])?,
                ln2: LayerNorm::resolve(vb, ln[1], LN_EPS)?,
                fc1: Linear::resolve(vb, lin[2])?,
                fc2: Linear::resolve(vb, lin[3])?,
            })
        };
        let stem = unit("conv2d_0", (2, 2), (1, 1), "batch_norm2d_0")?;
        let mut lab = 0usize;
        let mut backbone = Vec::new();
        for st in backbone_spec() {
            backbone.push(match st {
                Stage::Blk(Blk(name, groups, stride, pad)) => {
                    let epilogue = Epilogue::resolve(vb, name, lab)?;
                    lab += 2;
                    Step::Block(Conv::resolve(vb, name, stride, pad, groups, false)?, epilogue)
                }
                Stage::Se(Se(reduce, expand)) => Step::Se(
                    Conv::resolve(vb, reduce, (1, 1), (0, 0), 1, true)?,
                    Conv::resolve(vb, expand, (1, 1), (0, 0), 1, true)?,
                ),
            });
        }
        Ok(Self {
            stem,
            backbone,
            neck: [
                unit("conv2d_131", (1, 1), (0, 1), "batch_norm2d_146")?,
                unit("conv2d_132", (1, 1), (0, 0), "batch_norm2d_147")?,
            ],
            blocks: [
                block(["layer_norm_0", "layer_norm_1"], ["linear_0", "linear_1", "linear_2", "linear_3"])?,
                block(["layer_norm_2", "layer_norm_3"], ["linear_4", "linear_5", "linear_6", "linear_7"])?,
            ],
            norm: LayerNorm::resolve(vb, "layer_norm_4", LN_EPS_FINAL)?,
            head: [
                unit("conv2d_133", (1, 1), (0, 0), "batch_norm2d_148")?,
                unit("conv2d_134", (1, 1), (0, 1), "batch_norm2d_149")?,
                unit("conv2d_135", (1, 1), (0, 0), "batch_norm2d_150")?,
            ],
            classes: Linear::resolve(vb, "linear_8")?,
        })
    }
}

impl Svtr {
    pub fn new(vb: VarBuilder<'static>, n_class: usize) -> Result<Self> {
        Ok(Self { vb, n_class, graph: OnceLock::new() })
    }

    /// Builds the graph now, unless a forward already has.
    ///
    /// The first forward does this by itself. Called before reading crops on
    /// several threads it keeps them from each copying the whole parameter set
    /// (16.5 MB) out of the weight file at the same moment, only for all but
    /// one copy to be thrown away.
    pub fn prepare(&self) -> Result<()> {
        self.graph().map(|_| ())
    }

    /// The resolved graph, building it if this is the first forward.
    fn graph(&self) -> Result<&Graph> {
        if let Some(g) = self.graph.get() {
            return Ok(g);
        }
        // No lock around the build: a rayon worker waiting on one could hold
        // up the very worker that is building.
        let built = Graph::resolve(&self.vb)?;
        Ok(self.graph.get_or_init(|| built))
    }

    // Unreferenced today. Kept rather than deleted because it is the
    // shaped-weight accessor the other loaders are written against;
    // deleting it is a call for whoever owns this loader.
    #[allow(dead_code)]
    fn w(&self, name: &str, shape: (usize, usize, usize, usize)) -> Result<Tensor> {
        self.vb.get(shape, name)
    }

    /// Conv with the recorded stride/pad/groups, then the folded bias.
    fn conv(x: &Tensor, c: &Conv) -> Result<Tensor> {
        let y = if crate::dwconv::applies(x, &c.w, c.groups) {
            // 14 of the 30 backbone convs. Candle splits a grouped conv into
            // one convolution per channel (see `dwconv`), and the kernel takes
            // the asymmetric stride directly instead of computing a stride-1
            // output and keeping every other row of it.
            crate::dwconv::depthwise(x, &c.w, c.stride, c.pad)?
        } else {
            Self::dense(x, c)?
        };
        match &c.bias {
            Some(b) => y.broadcast_add(b),
            None => Ok(y),
        }
    }

    /// Candle's conv for everything that is not depthwise: the stem and the
    /// pointwise and head convs.
    fn dense(x: &Tensor, c: &Conv) -> Result<Tensor> {
        let Conv { w, stride, pad, groups, .. } = c;
        let (stride, pad, groups) = (*stride, *pad, *groups);
        let (oc, icg, kh, kw) = w.dims4()?;
        if fused() && (kh, kw) == (1, 1) && stride == (1, 1) && pad == (0, 0) && groups == 1 {
            // A 1x1 conv in NCHW IS a matmul — `(oc, ic) x (ic, h*w)` — with
            // no im2col copy and no layout permute on either side. Candle's
            // conv path builds both; 16 of the 30 backbone convs are 1x1.
            let (n, _, h, wd) = x.dims4()?;
            let y = w.reshape((oc, icg))?.broadcast_matmul(&x.reshape((n, icg, h * wd))?)?;
            return y.reshape((n, oc, h, wd));
        }
        // candle's conv2d takes ONE stride and ONE padding; the recorded model
        // uses asymmetric values (e.g. (2,1) to collapse height faster than
        // width). Emulate by padding manually and striding per axis. A
        // symmetric stride (the (2,2) stem) is candle's own, so it computes a
        // quarter of the outputs rather than all of them.
        let x = x.pad_with_zeros(2, pad.0, pad.0)?.pad_with_zeros(3, pad.1, pad.1)?;
        let native = if stride.0 == stride.1 { stride.0 } else { 1 };
        let cfg = candle_nn::Conv2dConfig { padding: 0, stride: native, dilation: 1, groups,
            ..Default::default() };
        let y = candle_nn::Conv2d::new(w.clone(), None, cfg).forward(&x)?;
        let stride = if native > 1 { (1, 1) } else { stride };
        let y = if stride.0 > 1 {
            let n = y.dim(2)?.div_ceil(stride.0);
            y.index_select(
                &Tensor::from_vec(
                    (0..n).map(|i| (i * stride.0) as u32).collect::<Vec<_>>(),
                    n,
                    y.device(),
                )?,
                2,
            )?
        } else {
            y
        };
        let y = if stride.1 > 1 {
            let n = y.dim(3)?.div_ceil(stride.1);
            y.index_select(
                &Tensor::from_vec(
                    (0..n).map(|i| (i * stride.1) as u32).collect::<Vec<_>>(),
                    n,
                    y.device(),
                )?,
                3,
            )?
        } else {
            y
        };
        Ok(y)
    }

    /// A convolution and the batch norm after it.
    fn conv_bn(x: &Tensor, (conv, norm): &(Conv, Norm)) -> Result<Tensor> {
        Self::conv(x, conv)?.broadcast_mul(&norm.scale)?.broadcast_add(&norm.shift)
    }

    fn ln(x: &Tensor, n: &LayerNorm) -> Result<Tensor> {
        let mean = x.mean_keepdim(D::Minus1)?;
        let d = x.broadcast_sub(&mean)?;
        let var = d.sqr()?.mean_keepdim(D::Minus1)?;
        d.broadcast_div(&(var + n.eps)?.sqrt()?)?
            .broadcast_mul(&n.w)?
            .broadcast_add(&n.b)
    }

    fn linear(x: &Tensor, l: &Linear) -> Result<Tensor> {
        // Instrumented so the scale-fold question below can be answered with a
        // deterministic count instead of a stopwatch.
        if let (Ok((bs, m, k)), Ok((_, n))) = (x.dims3(), l.w.dims2()) {
            ffai_core::cost::matmul(bs as u64, m as u64, k as u64, n as u64);
        }
        x.broadcast_matmul(&l.w)?.broadcast_add(&l.b)
    }

    fn attention(x: &Tensor, qkv: &Linear, proj: &Linear) -> Result<Tensor> {
        let (b, n, c) = x.dims3()?;
        let t = Self::linear(x, qkv)?
            .reshape((b, n, 3, HEADS, HEAD_DIM))?
            .permute((2, 0, 3, 1, 4))?
            .contiguous()?;
        // The `powf` this constant replaced was ONE scalar call per attention
        // — not per element — sitting in front of a matmul over `b*n*c`
        // values. Hoisting it was worth approximately nothing, and getting it
        // wrong cost a 2.07x error on every score (see [`ATTN_SCALE`]). Kept
        // only because it is now correct and tested; it is not a win.
        //
        // # The scale FOLD is refuted here, and the cache is not why
        //
        // Argus folds this constant into the q third of the qkv weights at
        // load — `(q·kᵀ)s == (q·s)·kᵀ` — deleting the multiply below for ~15 %
        // of a layer. That was blocked here until the weight cache existed,
        // and it is still not worth doing, for a reason that has nothing to do
        // with the cache: **the geometry is three orders of magnitude
        // different.** Argus scales 1088 tokens x 768 dims per layer; this
        // scales 8 heads x 40 timesteps x 15 dims — 4 800 elements, twice per
        // forward — against 194.93 MFLOP of matmul. Counted by
        // `examples/svtr_weight_traffic.rs` under the workspace cost model:
        // **1.28 %** of the instrumented linear algebra, and that denominator
        // excludes the whole convolutional backbone, so the share of an actual
        // forward is lower still.
        //
        // And it would not be free: `ATTN_SCALE` is not a power of two, so
        // folding it reassociates `(Σ x·w + b)·s` into `Σ x·(w·s) + b·s` and
        // changes the rounding. The paddle oracle sits at 8.857e-5 against a
        // 1e-4 bar — **12 % of headroom left**. Spending an unknown share of
        // that to buy at most 1.28 % of the linear algebra is the wrong trade,
        // so the fold is REFUTED here rather than deferred. If the geometry
        // ever changes — a longer sequence, a wider embed — re-run the probe
        // before re-proposing it, because this verdict is about the shape, not
        // about the idea.
        let qs = t.i(0)?;
        ffai_core::cost::elementwise(qs.elem_count() as u64, 1, 1);
        let q = (qs * ATTN_SCALE)?;
        let k = t.i(1)?;
        let v = t.i(2)?;
        let a = q.contiguous()?.matmul(&k.transpose(2, 3)?.contiguous()?)?;
        let a = softmax(&a, D::Minus1)?;
        let o = a.matmul(&v.contiguous()?)?.transpose(1, 2)?.reshape((b, n, c))?;
        Self::linear(&o, proj)
    }

    fn enc_block(x: &Tensor, e: &EncBlock) -> Result<Tensor> {
        let x = (x + Self::attention(&Self::ln(x, &e.ln1)?, &e.qkv, &e.proj)?)?;
        let h = swish(&Self::linear(&Self::ln(&x, &e.ln2)?, &e.fc1)?)?;
        &x + Self::linear(&h, &e.fc2)?
    }

    /// (1, 3, 48, W) normalised to [-1, 1] -> (1, T, n_class) probabilities.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let y = self.logits(x)?;
        // `logits` ends in a broadcast add, which allocates: nobody else can
        // see what this overwrites.
        crate::profile::timed(|p| &p.rec_head, || softmax_rows(y))
    }

    /// [`Self::forward`] without its softmax, for [`ctc_greedy_logits`], which
    /// needs the probabilities of a few steps only.
    pub fn logits(&self, x: &Tensor) -> Result<Tensor> {
        let g = self.graph()?;
        // Three stages on the profile's `rec_*` rows, so `FFAI_PROFILE=1`
        // says WHERE a recognizer forward goes rather than one opaque number.
        let x = crate::profile::timed(|p| &p.rec_cnn, || Self::backbone(x, g))?;
        let (x, shortcut) = crate::profile::timed(|p| &p.rec_rnn, || Self::encoder(&x, g))?;
        crate::profile::timed(|p| &p.rec_head, || self.head(&x, &shortcut, g))
    }

    fn backbone(x: &Tensor, g: &Graph) -> Result<Tensor> {
        let mut x = Self::conv_bn(x, &g.stem)?;
        for step in &g.backbone {
            match step {
                Step::Block(conv, epilogue) => {
                    let y = Self::conv(&x, conv)?;
                    x = if fused() {
                        y.contiguous()?.apply_op1_no_bwd(epilogue)?
                    } else {
                        epilogue.chain(&y)?
                    };
                }
                Step::Se(reduce, expand) => {
                    let s = crate::mean::mean_height(&x)?.mean_keepdim(3)?;
                    let s = Self::conv(&s, reduce)?.relu()?;
                    let s = Self::conv(&s, expand)?;
                    x = x.broadcast_mul(&hardsigmoid(&s)?)?;
                }
            }
        }
        Ok(x)
    }

    /// Neck pool, the two SVTR blocks and the final norm. Returns the encoder
    /// output and the pooled SHORTCUT the head concatenates with it.
    fn encoder(x: &Tensor, g: &Graph) -> Result<(Tensor, Tensor)> {
        // Neck pool k=(3,2) s=(3,2): H 3->1, W 80->40 (the timesteps).
        let (_, _, h, w) = x.dims4()?;
        let x = x.avg_pool2d_with_stride((3, 2), (3, 2))?;
        let _ = (h, w);
        // SHORTCUT: EncoderWithSVTR keeps the pre-reduction tensor and
        // concatenates it with the encoder output later. 960 = 480 + 480.
        let shortcut = x.clone();
        let x = swish(&Self::conv_bn(&x, &g.neck[0])?)?;
        let x = swish(&Self::conv_bn(&x, &g.neck[1])?)?;
        let (b, c, h, w) = x.dims4()?;
        let x = x.reshape((b, c, h * w))?.transpose(1, 2)?.contiguous()?;
        let x = Self::enc_block(&x, &g.blocks[0])?;
        let x = Self::enc_block(&x, &g.blocks[1])?;
        let x = Self::ln(&x, &g.norm)?;
        Ok((x, shortcut))
    }

    fn head(&self, x: &Tensor, shortcut: &Tensor, g: &Graph) -> Result<Tensor> {
        // Head: (B,N,C) -> (B,C,1,N) -> conv133 -> cat(shortcut) -> conv134 -> conv135
        let (b, n, c) = x.dims3()?;
        let hd = x.reshape((b, 1, n, c))?.permute((0, 3, 1, 2))?.contiguous()?;
        let hd = swish(&Self::conv_bn(&hd, &g.head[0])?)?;
        let hd = Tensor::cat(&[shortcut, &hd], 1)?;
        let hd = swish(&Self::conv_bn(&hd, &g.head[1])?)?;
        let hd = swish(&Self::conv_bn(&hd, &g.head[2])?)?;
        let x = hd.squeeze(2)?.transpose(1, 2)?.contiguous()?;
        let _ = self.n_class;
        Self::linear(&x, &g.classes)
    }
}


/// CRNN-path crops are 1x64xW grayscale; SVTR wants 3x48xW **BGR**, normalised
/// (x/255 - 0.5)/0.5, height fixed at 48 with the width scaled by aspect
/// (PaddleOCR's `RecResizeImg`, image_shape [3,48,320]).
///
/// The model's own input signature is `[-1, 3, 48, -1]` — width is dynamic — so
/// a single crop is sized to its true aspect instead of being padded to 320.
/// That is what PaddleOCR does for a one-image batch (it sets `imgW` from the
/// batch's max width/height ratio), and it is also what the §8.165 ceiling probe
/// measured, so the accuracy result carries over.
///
/// BGR is not cosmetic: the checkpoint was trained on cv2-decoded images, and
/// feeding RGB silently swaps two channels of every crop.
pub fn svtr_input(
    img: &ffai_core::types::ImageBuffer,
    x0: usize,
    y0: usize,
    x1: usize,
    y1: usize,
    device: &Device,
) -> Result<Tensor> {
    const H: usize = 48;
    let (iw, ih) = (img.width as usize, img.height as usize);
    let (x1, y1) = (x1.min(iw), y1.min(ih));
    if x1 <= x0 + 1 || y1 <= y0 + 1 {
        return Err(candle_core::Error::Msg("degenerate crop".into()));
    }
    crate::image::checked_pixels(img).map_err(candle_core::Error::wrap)?;
    let (cw, ch) = (x1 - x0, y1 - y0);
    let w = (((H as f32) * cw as f32 / ch as f32).ceil() as usize).clamp(8, 2048);
    let stride = match img.format {
        ffai_core::types::PixelFormat::Rgb8 => 3,
        ffai_core::types::PixelFormat::Rgba8 => 4,
        ffai_core::types::PixelFormat::Gray8 => 1,
    };
    // planar BGR, bilinear sample from the crop
    let mut planes = vec![0f32; 3 * H * w];
    for oy in 0..H {
        let sy = ((oy as f32 + 0.5) * ch as f32 / H as f32 - 0.5).max(0.0);
        let (y0u, fy) = ffai_core::fastmath::floor_frac_nonneg(sy);
        // `.min(ch - 1)` is a no-op on the value (`sy <= ch - 1` by
        // construction) but it is the fact the bounds-check elimination needs.
        let y0i = (y0u as usize).min(ch - 1);
        let y1i = (y0i + 1).min(ch - 1);
        // The two source rows, hoisted out of the pixel loop as slices of
        // exactly `iw * stride`. The `at` closure below used to be rebuilt per
        // pixel and indexed the whole image, so every tap carried a bounds
        // check; against a row of known length the index is provably inside.
        let row0 = &img.data[(y0 + y0i) * iw * stride..][..iw * stride];
        let row1 = &img.data[(y0 + y1i) * iw * stride..][..iw * stride];
        for ox in 0..w {
            let sx = ((ox as f32 + 0.5) * cw as f32 / w as f32 - 0.5).max(0.0);
            let (x0u, fx) = ffai_core::fastmath::floor_frac_nonneg(sx);
            let x0i = (x0u as usize).min(cw - 1);
            let x1i = (x0i + 1).min(cw - 1);
            let (i0, i1) = ((x0 + x0i) * stride, (x0 + x1i) * stride);
            for c in 0..3 {
                // source channel: BGR output from RGB input. For `stride == 1`
                // `sc` is 0, so `row[i + sc]` is exactly the old `data[i]`.
                let sc = if stride == 1 { 0 } else { 2 - c };
                let top = f32::from(row0[i0 + sc]) * (1.0 - fx)
                    + f32::from(row0[i1 + sc]) * fx;
                let bot = f32::from(row1[i0 + sc]) * (1.0 - fx)
                    + f32::from(row1[i1 + sc]) * fx;
                let v = top * (1.0 - fy) + bot * fy;
                planes[c * H * w + oy * w + ox] = (v / 255.0 - 0.5) / 0.5;
            }
        }
    }
    // R.1 ORACLE HAND-OFF. `FFAI_SVTR_DUMP=<dir>` writes the exact tensor this
    // recognizer is about to read, so the reference weights can be given
    // BYTE-IDENTICAL input under onnxruntime.
    //
    // Handing the reference our IMAGE instead would re-run its own
    // preprocessing and compare two different things — §48 learned that the
    // hard way, where a token-perfect ORT match validated the executor while a
    // white-padding bug sat untouched in the preprocessing the oracle never saw.
    //
    // Pair with `FFAI_REC_SERIAL=1`: lines are recognised in parallel above a
    // threshold, and a shared counter would not match the emitted line order.
    if let Ok(dir) = std::env::var("FFAI_SVTR_DUMP") {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static N: AtomicUsize = AtomicUsize::new(0);
        let n = N.fetch_add(1, Ordering::SeqCst);
        let _ = std::fs::create_dir_all(&dir);
        let mut b = Vec::with_capacity(8 + planes.len() * 4);
        b.extend_from_slice(&(w as u32).to_le_bytes());
        b.extend_from_slice(&(H as u32).to_le_bytes());
        for v in &planes {
            b.extend_from_slice(&v.to_le_bytes());
        }
        let _ = std::fs::write(std::path::Path::new(&dir).join(format!("{n:05}.bin")), b);
    }
    Tensor::from_vec(planes, (1, 3, H, w), device)
}

/// Greedy CTC over the head's label order: index 0 is the blank, 1..N are the
/// charset lines. Returns the string and the mean probability of the kept
/// (non-blank, non-repeat) steps, matching what `crnn::decode` reports.
pub fn ctc_greedy(probs: &Tensor, charset: &[String]) -> Result<(String, Option<f32>)> {
    let (_, t, n) = probs.dims3()?;
    let (best, conf) = crate::best::per_row(probs)?;
    let mut out = String::new();
    let mut kept = Vec::new();
    let mut prev = usize::MAX;
    for i in 0..t {
        let k = best[i];
        if k != 0 && k != prev {
            // class k -> charset[k - 1]; the blank occupies index 0
            if let Some(s) = charset.get(k - 1) {
                out.push_str(s);
            }
            kept.push(conf[i]);
        }
        prev = k;
    }
    let _ = n;
    Ok((out, crate::crnn::line_confidence(&kept)))
}

/// Per-class allow mask for SVTR's head: index 0 (blank) always true, class
/// `k` true when charset entry `k - 1` is non-empty and every character in it
/// is in `allowed`. Entries can be multi-character, so an entry is allowed
/// only when ALL of it is. A requested character no single-character entry
/// covers is an error naming it.
pub fn class_mask(charset: &[String], allowed: &str) -> Result<Vec<bool>> {
    let missing: String = allowed
        .chars()
        .filter(|c| !charset.iter().any(|e| e.chars().eq(std::iter::once(*c))))
        .collect();
    if !missing.is_empty() {
        return Err(candle_core::Error::Msg(format!(
            "charset constraint: this recognizer cannot emit {missing:?}"
        )));
    }
    let mut mask = Vec::with_capacity(charset.len() + 1);
    mask.push(true);
    mask.extend(
        charset.iter().map(|e| !e.is_empty() && e.chars().all(|c| allowed.contains(c))),
    );
    Ok(mask)
}

/// [`ctc_greedy`] restricted to the classes `mask` allows. As in the CRNN
/// twin, the kept confidence is the class's probability over the full
/// distribution, not renormalised, so a forced character reads as uncertain.
/// With every class allowed it equals `ctc_greedy`.
pub fn ctc_greedy_masked(
    probs: &Tensor,
    charset: &[String],
    mask: &[bool],
) -> Result<(String, Option<f32>)> {
    let (_, t, n) = probs.dims3()?;
    if mask.len() != n || !mask[0] {
        return Err(candle_core::Error::Msg(format!(
            "class mask has {} entries; the head has {n} classes and the blank must be allowed",
            mask.len()
        )));
    }
    let flat = probs.flatten_all()?.to_vec1::<f32>()?;
    let mut out = String::new();
    let mut kept = Vec::new();
    let mut prev = usize::MAX;
    for i in 0..t {
        let row = &flat[i * n..(i + 1) * n];
        let (k, p) = row
            .iter()
            .enumerate()
            .filter(|(j, _)| mask[*j])
            .fold((0usize, f32::NEG_INFINITY), |best, (j, &p)| if p > best.1 { (j, p) } else { best });
        if k != 0 && k != prev {
            if let Some(s) = charset.get(k - 1) {
                out.push_str(s);
            }
            kept.push(p);
        }
        prev = k;
    }
    Ok((out, crate::crnn::line_confidence(&kept)))
}

/// [`ctc_greedy`] (or [`ctc_greedy_masked`] when `mask` is given) that also
/// returns every emission with the frames it spans, for word geometry.
///
/// The per-frame choice is made exactly as in those two — the tensor argmax
/// and max unmasked, the same masked fold otherwise — and the string and
/// confidence are built by the same loop, so both are byte-identical to theirs.
/// Returns `(text, confidence, emissions, timesteps)`.
pub fn ctc_greedy_emits(
    probs: &Tensor,
    charset: &[String],
    mask: Option<&[bool]>,
) -> Result<(String, Option<f32>, Vec<crate::words::Emit>, usize)> {
    let (_, t, n) = probs.dims3()?;
    let (best, conf): (Vec<usize>, Vec<f32>) = match mask {
        None => crate::best::per_row(probs)?,
        Some(mask) => {
            if mask.len() != n || !mask[0] {
                return Err(candle_core::Error::Msg(format!(
                    "class mask has {} entries; the head has {n} classes and the blank must be allowed",
                    mask.len()
                )));
            }
            let flat = probs.flatten_all()?.to_vec1::<f32>()?;
            (0..t)
                .map(|i| {
                    flat[i * n..(i + 1) * n]
                        .iter()
                        .enumerate()
                        .filter(|(j, _)| mask[*j])
                        .fold((0usize, f32::NEG_INFINITY), |b, (j, &p)| if p > b.1 { (j, p) } else { b })
                })
                .unzip()
        }
    };
    let (text, conf, emits) = collapse(&best, &conf, t, charset);
    Ok((text, conf, emits, t))
}

/// [`ctc_greedy_emits`] straight from [`Svtr::logits`], to the same answer.
///
/// The decoder reads a step's probability only where the step emits: a blank
/// and a repeat of the step before are dropped, and they are most of a line.
/// The softmax does not reorder a row, so those two are recognised from the
/// logits, and the row of 18,385 exponentials is computed for the steps that
/// emit.
///
/// "Does not reorder" is exact for the function and not for floats: classes
/// that nearly tie can round into another order. A step is therefore only
/// dropped early when its largest logit stands clear of all others by
/// [`CLEAR`]; any other step, and any with a NaN or an infinity at the top,
/// goes through the softmax and is decided there. With a mask, or with
/// `FFAI_SVTR_FUSED=0`, every step does.
pub fn ctc_greedy_logits(
    logits: &Tensor,
    charset: &[String],
    mask: Option<&[bool]>,
) -> Result<(String, Option<f32>, Vec<crate::words::Emit>, usize)> {
    let (_, t, n) = logits.dims3()?;
    let picked = {
        let (storage, layout) = logits.storage_and_layout();
        match (&*storage, layout.contiguous_offsets()) {
            (candle_core::Storage::Cpu(candle_core::CpuStorage::F32(data)), Some((start, end)))
                if fused() && mask.is_none() && n > 0 =>
            {
                Some(pick_steps(&data[start..end], n))
            }
            _ => None,
        }
    };
    let Some((best, conf)) = picked else {
        // A copy, because `softmax_rows` works in place and the caller's
        // tensor may be shared.
        return ctc_greedy_emits(&softmax_rows(logits.copy()?)?, charset, mask);
    };
    let (text, conf, emits) = collapse(&best, &conf, t, charset);
    Ok((text, conf, emits, t))
}

/// How far, in logits, the largest class must stand from the others for a step
/// to be decided without its softmax. The next one's probability is then below
/// 0.9991 of the largest; the row kernel is good to about 1e-5 of a value.
const CLEAR: f32 = 1e-3;

/// The class of every step and, for the steps that emit, its probability. A
/// step that is blank or repeats the one before may carry a NaN there: nothing
/// reads it.
fn pick_steps(logits: &[f32], n: usize) -> (Vec<usize>, Vec<f32>) {
    let kernels = ffai_core::fastmath::row_kernels();
    let mut scratch: Vec<f32> = Vec::with_capacity(n);
    let mut prev = usize::MAX;
    logits
        .chunks_exact(n)
        .map(|row| {
            let (k, top) = crate::best::of_row(row);
            let step = if (k == 0 || k == prev) && crate::best::stands_clear(row, top, CLEAR) {
                (k, f32::NAN)
            } else {
                scratch.clear();
                scratch.extend_from_slice(row);
                softmax_row(&mut scratch, &kernels);
                crate::best::of_row(&scratch)
            };
            prev = step.0;
            step
        })
        .unzip()
}

/// The CTC collapse: the text, its confidence and the emissions, from each
/// step's class and its probability. `conf` is read only where a step emits.
/// Of a batch only the first line is read, its `t` steps, as in [`ctc_greedy`].
fn collapse(
    best: &[usize],
    conf: &[f32],
    t: usize,
    charset: &[String],
) -> (String, Option<f32>, Vec<crate::words::Emit>) {
    let mut out = String::new();
    let mut kept = Vec::new();
    let mut emits: Vec<crate::words::Emit> = Vec::new();
    let mut prev = usize::MAX;
    // Whether the run `prev` belongs to was pushed as an emission.
    let mut open = false;
    for (i, (&k, &p)) in best.iter().zip(conf).take(t).enumerate() {
        if k != 0 && k != prev {
            open = false;
            if let Some(s) = charset.get(k - 1) {
                out.push_str(s);
                emits.push(crate::words::Emit { text: s.clone(), t0: i, t1: i, p });
                open = true;
            }
            kept.push(p);
        } else if k != 0
            && open
            && let Some(e) = emits.last_mut()
        {
            e.t1 = i;
        }
        prev = k;
    }
    (out, crate::crnn::line_confidence(&kept), emits)
}

/// One emitted run of characters, with WHERE ON THE LINE it came from.
#[derive(Debug, Clone)]
pub struct CharSpan {
    /// byte offset of this run within the decoded string
    pub byte: usize,
    /// fraction along the crop, 0..1, of the timestep that emitted it
    pub x: f32,
}

/// `ctc_greedy`, plus the x-position of every emitted character run.
///
/// F.2 of the recognition audit. Splicing a formula's LaTeX into a line needs to
/// know WHERE in the decoded string a pixel span falls, and CTC already knows:
/// the decoder walks T timesteps left to right across the resized crop, so a
/// kept timestep IS an x-position. Timestep `i` of `t` sits at `(i + 0.5) / t`
/// along the crop, which the caller maps back to page pixels through the crop
/// rectangle it built.
///
/// No model change and no second forward pass — the information was always in
/// the loop, simply discarded. Kept as a SEPARATE function so `ctc_greedy` stays
/// byte-identical: F.2's gate is that the emitted text does not move, and the
/// cheapest way to pass a byte-identity gate is to not touch the code that
/// produces the bytes.
pub fn ctc_greedy_spans(
    probs: &Tensor,
    charset: &[String],
) -> Result<(String, Option<f32>, Vec<CharSpan>)> {
    let (_, t, _) = probs.dims3()?;
    let (best, conf) = crate::best::per_row(probs)?;
    let mut out = String::new();
    let mut spans = Vec::new();
    let (mut sum, mut kept) = (0f32, 0usize);
    let mut prev = usize::MAX;
    for i in 0..t {
        let k = best[i];
        if k != 0 && k != prev {
            if let Some(s) = charset.get(k - 1) {
                spans.push(CharSpan {
                    byte: out.len(),
                    x: (i as f32 + 0.5) / t as f32,
                });
                out.push_str(s);
            }
            sum += conf[i];
            kept += 1;
        }
        prev = k;
    }
    Ok((out, if kept == 0 { None } else { Some(sum / kept as f32) }, spans))
}

/// Charset in head order from the file `carmenta_svtr_prepare.py` writes.
/// Entries can be multi-character (CJK ligatures are single lines), so this is
/// `Vec<String>`, not `Vec<char>` — indexing chars here would desynchronise the
/// table from the head.
pub fn load_charset(path: &std::path::Path) -> Result<Vec<String>> {
    let txt = std::fs::read_to_string(path)
        .map_err(|e| candle_core::Error::Msg(format!("charset {}: {e}", path.display())))?;
    Ok(charset_from_str(&txt))
}

/// The same parse, from text already in hand.
///
/// Split out so the bytes constructor reaches the identical charset — one
/// entry per line, in order, index = class. A charset that parsed differently
/// from the file path's would shift every decoded character by the difference
/// and look like a bad model rather than a bad loader (§8.168).
#[must_use]
pub fn charset_from_str(txt: &str) -> Vec<String> {
    txt.lines().map(std::string::ToString::to_string).collect()
}

use candle_core::IndexOp;
use std::sync::OnceLock;

/// Load from a safetensors file produced by `tools/carmenta_svtr_prepare.py`.
pub fn load(path: &std::path::Path, device: &Device, n_class: usize) -> Result<Svtr> {
    #[allow(unsafe_code)]
    let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[path], DType::F32, device)? };
    Svtr::new(vb, n_class)
}

#[cfg(test)]
mod tests {
    use super::{
        ATTN_SCALE, Blk, Epilogue, Graph, HEAD_DIM, HEADS, Se, Stage, Step, Svtr, backbone_spec,
        epilogue_plane, hardswish, softmax_rows,
    };
    use candle_core::{DType, Device, Result, Shape, Tensor};
    use candle_nn::VarBuilder;
    use candle_nn::var_builder::SimpleBackend;
    use std::collections::HashMap;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn bits(t: &Tensor) -> Vec<u32> {
        t.flatten_all().unwrap().to_vec1::<f32>().unwrap().iter().map(|v| v.to_bits()).collect()
    }

    /// The one-pass block epilogue against the eight ops it replaces, with
    /// scalar and with per-channel affine blocks.
    #[test]
    fn epilogue_matches_candle_chain() {
        let d = Device::Cpu;
        let c = 6;
        let x = (Tensor::randn(0f32, 1.0, (2, c, 3, 21), &d).unwrap() * 5.0).unwrap();
        for n in [1, c] {
            let p: Vec<Tensor> = [c, n, n, n, n]
                .iter()
                .map(|&len| Tensor::randn(0f32, 1.0, len, &d).unwrap())
                .collect();
            let v = |i: usize| p[i].to_vec1::<f32>().unwrap();
            let r = |i: usize| p[i].reshape((1, p[i].elem_count(), 1, 1)).unwrap();
            let op = Epilogue { bias: v(0), s1: v(1), b1: v(2), s2: v(3), b2: v(4) };
            let got = x.apply_op1_no_bwd(&op).unwrap();
            let y = x.broadcast_add(&r(0)).unwrap();
            let y = y.broadcast_mul(&r(1)).unwrap().broadcast_add(&r(2)).unwrap();
            let y = hardswish(&y).unwrap();
            let want = y.broadcast_mul(&r(3)).unwrap().broadcast_add(&r(4)).unwrap();
            assert_eq!(got.dims(), want.dims());
            assert_eq!(bits(&got), bits(&want), "affine blocks of {n}");
            assert_eq!(bits(&op.chain(&x).unwrap()), bits(&want), "oracle chain, blocks of {n}");
        }
    }

    /// The eight-lane build of the epilogue against the baseline one, over
    /// every tail length, across both clamps, with signed zeros and a NaN.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn epilogue_plane_avx2_matches_scalar() {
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
            for p in [[0.31f32, 1.25, -0.375, 0.8, 0.05], [0.0, 1.0, 0.0, 1.0, 0.0]] {
                // SAFETY: both builds write all `n` elements, and AVX2 was
                // detected above.
                #[allow(unsafe_code)]
                let (plain, wide) = unsafe {
                    (
                        crate::uninit::vec_filled_by(n, |o| epilogue_plane(p, &x, o)),
                        crate::uninit::vec_filled_by(n, |o| super::epilogue_plane_avx2(p, &x, o)),
                    )
                };
                let bits = |v: &[f32]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
                assert_eq!(bits(&wide), bits(&plain), "{n} elements, {p:?}");
            }
        }
    }

    /// Decodes `rows`, one step of `n` logits after the other, from the logits
    /// and from the probabilities of every step, and holds the two to the same
    /// text, confidence and emissions, to the bit. Class `k` reads as `<k>`.
    fn decode_both_ways(rows: &[f32], n: usize, what: &str) -> String {
        let charset: Vec<String> = (1..n - 1).map(|i| format!("<{i}>")).collect();
        let logits = Tensor::from_slice(rows, (1, rows.len() / n, n), &Device::Cpu).unwrap();
        // A deep copy: the softmax below works in place.
        let probs = softmax_rows(logits.copy().unwrap()).unwrap();
        let want = super::ctc_greedy_emits(&probs, &charset, None).unwrap();
        let got = super::ctc_greedy_logits(&logits, &charset, None).unwrap();
        assert_eq!(got.0, want.0, "{what}");
        assert_eq!(got.1.map(f32::to_bits), want.1.map(f32::to_bits), "{what}");
        assert_eq!(got.3, want.3, "{what}");
        let flat = |e: &[crate::words::Emit]| {
            e.iter().map(|e| (e.text.clone(), e.t0, e.t1, e.p.to_bits())).collect::<Vec<_>>()
        };
        assert_eq!(flat(&got.2), flat(&want.2), "{what}");
        got.0
    }

    /// Decoding from logits against decoding from probabilities, with repeats,
    /// blanks, exact ties, a second class on both sides of the margin, and a
    /// step that is not a number. The peaks are too large for the softmax to
    /// round two of them together; the next test is the one that needs the
    /// margin.
    #[test]
    fn logits_decode_as_their_probabilities_do() {
        let n = 101usize;
        for seed in 0..40usize {
            let t = 23;
            let mut rows: Vec<f32> =
                (0..t * n).map(|i| ((i * 7919 + seed * 104_729 + i * i % 811) % 997) as f32 / 180.0).collect();
            for (step, row) in rows.chunks_exact_mut(n).enumerate() {
                // Blank, repeat and new class in turn, a peak or none.
                let k = [0, 0, 7, 7, 7, (seed * 13 + step) % n][(step + seed) % 6];
                row[k] = 6.0 + (step % 3) as f32;
                let near = [0.0, 1e-7, 5e-4, 2e-3][(step + seed / 6) % 4];
                if step % 4 == 1 {
                    row[(k + 40) % n] = row[k] - near;
                }
                if step == seed {
                    row[n / 2] = [f32::NAN, f32::INFINITY][seed % 2];
                }
            }
            decode_both_ways(&rows, n, &format!("seed {seed}"));
        }
    }

    /// Two small logits one `f32` apart have the same probability, and the
    /// first of equal classes wins. By its logits the second step repeats the
    /// first and would be dropped; by its probabilities it is another class,
    /// and emits. Only the margin in `pick_steps` keeps the two alike.
    #[test]
    fn a_near_tie_is_not_dropped_as_a_repeat() {
        let n = 101usize;
        for top in [0.1f32, 0.01, -0.05] {
            let mut rows = vec![-9f32; 2 * n];
            rows[7] = 5.0;
            rows[n + 7] = top;
            rows[n + 3] = top.next_down();
            assert_eq!(crate::best::of_row(&rows[n..]).0, 7);
            // Without this the test would say nothing.
            let logits = Tensor::from_slice(&rows, (1, 2, n), &Device::Cpu).unwrap();
            let (best, _) = crate::best::per_row(&softmax_rows(logits).unwrap()).unwrap();
            assert_eq!(best, [7, 3], "{top}: the softmax no longer rounds these two together");
            assert_eq!(decode_both_ways(&rows, n, &format!("top {top}")), "<7><3>");
        }
    }

    /// Every decoder reads the first line of a batch and none runs on into the
    /// second.
    #[test]
    fn a_batch_decodes_as_its_first_line() {
        let charset = ["a".to_string(), "b".to_string()];
        // Blank, a; and in the second line b, b.
        let rows = [8f32, 0., 0., 0., 8., 0., 0., 0., 8., 0., 0., 8.];
        let logits = Tensor::from_slice(&rows, (2, 2, 3), &Device::Cpu).unwrap();
        let probs = softmax_rows(logits.copy().unwrap()).unwrap();
        for (what, (text, _, emits, steps)) in [
            ("emits", super::ctc_greedy_emits(&probs, &charset, None).unwrap()),
            ("masked", super::ctc_greedy_emits(&probs, &charset, Some(&[true; 3])).unwrap()),
            ("logits", super::ctc_greedy_logits(&logits, &charset, None).unwrap()),
        ] {
            assert_eq!((text.as_str(), steps, emits.len()), ("a", 2, 1), "{what}");
            assert_eq!((emits[0].t0, emits[0].t1), (1, 1), "{what}");
        }
        assert_eq!(super::ctc_greedy(&probs, &charset).unwrap().0, "a");
    }

    /// A line's input is an error, not a panic, on a buffer shorter than the
    /// image's size claims.
    #[test]
    fn a_short_buffer_is_an_error() {
        let format = ffai_core::types::PixelFormat::Rgb8;
        let img = ffai_core::types::ImageBuffer { width: 4, height: 4, format, data: vec![7; 12] };
        let e = super::svtr_input(&img, 0, 0, 4, 4, &Device::Cpu).unwrap_err().to_string();
        assert!(e.contains("needs 16 pixels"), "{e}");
    }

    /// The in-place softmax against the exact one: close element by element,
    /// rows that sum to one, the same winner where the logits have a clear one.
    /// Lengths on both sides of the kernel's lanes, and the head's own.
    ///
    /// The reference is formed in `f64` from the logits, not by candle: over
    /// 18,385 classes candle's single `f32` running sum is itself off by up to
    /// 2.7e-5, more than the bar.
    #[test]
    fn softmax_rows_matches_exact() {
        // Sums of twelve uniform draws: logits spread like a head's, and the
        // same ones on every run.
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut draw = || {
            let mut sum = 0u64;
            for _ in 0..12 {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                sum += seed >> 40;
            }
            (sum as f32 / (1u64 << 24) as f32 - 6.0) * 6.0
        };
        for n in [1, 5, 8, 19, 18_385] {
            let logits: Vec<f32> = (0..6 * n).map(|_| draw()).collect();
            let x = Tensor::from_slice(&logits, (2, 3, n), &Device::Cpu).unwrap();
            let got = softmax_rows(x).unwrap();
            assert_eq!(got.dims(), [2, 3, n]);
            let got = got.flatten_all().unwrap().to_vec1::<f32>().unwrap();
            for (row, logits) in got.chunks(n).zip(logits.chunks(n)) {
                let max = f64::from(logits.iter().copied().fold(f32::MIN, f32::max));
                let exact: Vec<f64> = logits.iter().map(|&v| (f64::from(v) - max).exp()).collect();
                let sum: f64 = exact.iter().sum();
                for (&g, e) in row.iter().zip(&exact) {
                    let (g, w) = (f64::from(g), e / sum);
                    assert!((g - w).abs() <= 2e-5 * w + 1e-30, "{n} classes: {g} against {w}");
                }
                assert!((row.iter().sum::<f32>() - 1.0).abs() < 1e-3);
                let top = |v: &[f32]| (0..n).max_by(|&a, &b| v[a].total_cmp(&v[b])).unwrap();
                let (best, picked) = (top(logits), top(row));
                assert!(logits[best] - logits[picked] < 1e-4, "{n} classes: {picked} over {best}");
            }
        }
    }

    /// A weight file in memory that counts how often it is read.
    struct Weights(Arc<HashMap<String, Tensor>>, Arc<AtomicUsize>);

    impl SimpleBackend for Weights {
        fn get(
            &self,
            _: Shape,
            name: &str,
            _: candle_nn::Init,
            dtype: DType,
            dev: &Device,
        ) -> Result<Tensor> {
            self.get_unchecked(name, dtype, dev)
        }

        fn get_unchecked(&self, name: &str, _: DType, _: &Device) -> Result<Tensor> {
            self.1.fetch_add(1, Ordering::Relaxed);
            match self.0.get(name) {
                Some(t) => Ok(t.clone()),
                None => candle_core::bail!("no weight named {name}"),
            }
        }

        fn contains_tensor(&self, name: &str) -> bool {
            self.0.contains_key(name)
        }
    }

    const CLASSES: usize = 7;

    /// Random weights with the names and shapes of the recorded graph.
    fn weights() -> HashMap<String, Tensor> {
        let mut m = HashMap::new();
        let mut put = |name: String, shape: &[usize]| {
            // A variance is positive; everything else is centred.
            let (mean, std) = if name.ends_with(".w_2") { (1.0f32, 0.0) } else { (0.0, 0.3) };
            m.insert(name, Tensor::randn(mean, std, shape, &Device::Cpu).unwrap());
        };
        let mut c = 16;
        let mut lab = 0;
        for st in backbone_spec() {
            match st {
                Stage::Blk(Blk(name, groups, _, pad)) => {
                    let k = 2 * pad.0 + 1;
                    let (oc, icg) = if groups > 1 {
                        (groups, 1)
                    } else {
                        let oc = match name {
                            "conv2d_137" => 32,
                            "conv2d_139" | "conv2d_141" => 64,
                            "conv2d_143" | "conv2d_145" => 128,
                            "conv2d_147" | "conv2d_149" | "conv2d_151" | "conv2d_153"
                            | "conv2d_155" => 240,
                            _ => 480,
                        };
                        (oc, c)
                    };
                    put(format!("{name}.w_0"), &[oc, icg, k, k]);
                    put(format!("{name}.b_0"), &[oc]);
                    for i in [lab, lab + 1] {
                        put(format!("learnable_affine_block_{i}.w_0"), &[1]);
                        put(format!("learnable_affine_block_{i}.w_1"), &[1]);
                    }
                    lab += 2;
                    c = oc;
                }
                Stage::Se(Se(reduce, expand)) => {
                    put(format!("{reduce}.w_0"), &[c / 4, c, 1, 1]);
                    put(format!("{reduce}.b_0"), &[c / 4]);
                    put(format!("{expand}.w_0"), &[c, c / 4, 1, 1]);
                    put(format!("{expand}.b_0"), &[c]);
                }
            }
        }
        for (conv, bn, [oc, ic, kh, kw]) in [
            (0, 0, [16, 3, 3, 3]),
            (131, 146, [60, 480, 1, 3]),
            (132, 147, [120, 60, 1, 1]),
            (133, 148, [480, 120, 1, 1]),
            (134, 149, [60, 960, 1, 3]),
            (135, 150, [120, 60, 1, 1]),
        ] {
            put(format!("conv2d_{conv}.w_0"), &[oc, ic, kh, kw]);
            for p in ["w_0", "w_1", "w_2", "b_0"] {
                put(format!("batch_norm2d_{bn}.{p}"), &[oc]);
            }
        }
        for i in 0..5 {
            put(format!("layer_norm_{i}.w_0"), &[120]);
            put(format!("layer_norm_{i}.b_0"), &[120]);
        }
        let lin = [(120, 360), (120, 120), (120, 240), (240, 120)];
        for (i, (k, n)) in lin.iter().chain(&lin).copied().chain([(120, CLASSES)]).enumerate() {
            put(format!("linear_{i}.w_0"), &[k, n]);
            put(format!("linear_{i}.b_0"), &[n]);
        }
        m
    }

    /// The graph reads each weight once however many crops it sees, and a
    /// second forward gives the first one's bits.
    #[test]
    fn weights_are_resolved_once() {
        let (map, reads) = (Arc::new(weights()), Arc::new(AtomicUsize::new(0)));
        let backend = Box::new(Weights(map.clone(), reads.clone()));
        let vb = VarBuilder::from_backend(backend, DType::F32, Device::Cpu);
        let m = Svtr::new(vb, CLASSES).unwrap();
        assert_eq!(reads.load(Ordering::Relaxed), 0, "nothing is read before the first crop");
        let x = Tensor::randn(0f32, 0.5, (1, 3, 48, 64), &Device::Cpu).unwrap();
        let first = m.forward(&x).unwrap();
        assert_eq!(reads.load(Ordering::Relaxed), map.len(), "every weight, once");
        assert_eq!(first.dims(), [1, 8, CLASSES]);
        assert!(first.flatten_all().unwrap().to_vec1::<f32>().unwrap().iter().all(|v| v.is_finite()));
        let again = m.forward(&x).unwrap();
        assert_eq!(reads.load(Ordering::Relaxed), map.len(), "no more reads");
        assert_eq!(bits(&first), bits(&again));
    }

    /// After `prepare`, crops read on several threads at once share one graph:
    /// no thread goes back to the weights.
    #[test]
    fn prepared_graph_serves_parallel_crops() {
        let (map, reads) = (Arc::new(weights()), Arc::new(AtomicUsize::new(0)));
        let backend = Box::new(Weights(map.clone(), reads.clone()));
        let m = Svtr::new(VarBuilder::from_backend(backend, DType::F32, Device::Cpu), CLASSES).unwrap();
        m.prepare().unwrap();
        assert_eq!(reads.load(Ordering::Relaxed), map.len(), "every weight, before the first crop");
        let x = Tensor::randn(0f32, 0.5, (1, 3, 48, 32), &Device::Cpu).unwrap();
        std::thread::scope(|s| {
            for _ in 0..4 {
                s.spawn(|| m.forward(&x).unwrap());
            }
        });
        m.prepare().unwrap();
        assert_eq!(reads.load(Ordering::Relaxed), map.len(), "no more reads");
    }

    /// Block `k` takes the affine blocks `2k` and `2k + 1`, squeeze-excite
    /// stages in between or not: every weight has the right shape for any
    /// numbering, so only the values can tell.
    #[test]
    fn blocks_take_their_own_affine_blocks() {
        let map = Arc::new(weights());
        let backend = Box::new(Weights(map.clone(), Arc::default()));
        let g = Graph::resolve(&VarBuilder::from_backend(backend, DType::F32, Device::Cpu)).unwrap();
        let want = |i: usize, p: &str| {
            map[&format!("learnable_affine_block_{i}.{p}")].to_vec1::<f32>().unwrap()
        };
        let mut k = 0;
        for step in &g.backbone {
            if let Step::Block(_, e) = step {
                assert_eq!(e.s1, want(2 * k, "w_0"));
                assert_eq!(e.b1, want(2 * k, "w_1"));
                assert_eq!(e.s2, want(2 * k + 1, "w_0"));
                assert_eq!(e.b2, want(2 * k + 1, "w_1"));
                k += 1;
            }
        }
        assert_eq!(k, 28);
    }

    /// The check that `debug_assert!` could not perform.
    ///
    /// `ATTN_SCALE` shipped as `0.125` — `64^-0.5` against a `HEAD_DIM` of 15
    /// — putting a 2.07x error on every attention score. A `debug_assert!`
    /// guarded it and compiled out of every profile anyone runs. This is the
    /// same assertion in a form that executes: `cargo test` builds the test
    /// harness in both debug and release, so the constant is checked either
    /// way, and it fails at build-verification time rather than in an oracle
    /// run that needs a 300 MB weight file to be present.
    #[test]
    fn attn_scale_matches_head_dim() {
        let want = (HEAD_DIM as f64).powf(-0.5);
        assert!(
            (ATTN_SCALE - want).abs() < 1e-15,
            "ATTN_SCALE is {ATTN_SCALE} but HEAD_DIM = {HEAD_DIM} wants {want}"
        );
    }

    /// A wrong `ATTN_SCALE` is only ever the visible half of a stale-geometry
    /// bug. `0.125` is `64^-0.5`, and 64 is a plausible head dim for a
    /// different model — so pin the geometry it was derived from too, and the
    /// next person editing one of the three constants is told which others
    /// move with it.
    #[test]
    fn head_geometry_is_the_one_the_weights_were_recorded_with() {
        assert_eq!(HEADS, 8, "HEADS moved; ATTN_SCALE and the qkv reshape follow");
        assert_eq!(HEAD_DIM, 15, "HEAD_DIM moved; ATTN_SCALE must be rederived");
        assert_eq!(HEADS * HEAD_DIM, 120, "embed dim per qkv third");
    }
}
