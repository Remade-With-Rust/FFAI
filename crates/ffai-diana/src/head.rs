//! The YOLO26 detection head — the **one-to-one** branch only — and decode.
//!
//! # Which branch, and why it matters
//!
//! The checkpoint carries two parallel heads: `cv2`/`cv3` (one-to-many) and
//! `one2one_cv2`/`one2one_cv3`. `Detect.forward` runs
//! `self._inference(preds["one2one"] if self.end2end else preds)` — so at
//! inference the one2many branch contributes **nothing**. It has identical
//! shapes and would produce plausible detections, which is exactly the
//! failure Mercury hit when hidden states were argmaxed as logits. The
//! conversion drops it (mission plan §8.2) and this module never names it.
//!
//! # The head's two branches
//!
//! Per level, from feature widths 64 / 128 / 256:
//!
//! ```text
//! box:  Conv(c->16, k3) -> Conv(16->16, k3) -> Conv2d(16->4, k1, raw)
//! cls:  DWConv(c->c, k3) -> Conv(c->80, k1)
//!       DWConv(80->80, k3) -> Conv(80->80, k1)
//!       Conv2d(80->80, k1, raw)
//! ```
//!
//! The two final 1x1s are raw `Conv2d` with bias and **no** `BatchNorm` in the
//! checkpoint, so the conversion passes them through unfused; every other
//! conv here is fused and carries `SiLU` — including the depthwise ones,
//! which an earlier probe missed because `DWConv` subclasses `Conv` and a
//! name-equality test skipped all twelve of them.
//!
//! # Decode
//!
//! `reg_max == 1`, so there is no DFL: the four box channels are `(l,t,r,b)`
//! distances from the anchor point. `end2end`, so `xywh` is false and boxes
//! come out xyxy:
//!
//! ```text
//! x1y1 = (anchor - lt) * stride      x2y2 = (anchor + rb) * stride
//! ```
//!
//! Anchors are cell centres — `arange(w) + 0.5` — per level, with strides
//! 8/16/32 over an 80x80 + 40x40 + 20x20 grid = 8400 positions at 640px.

use candle_core::{Result, Tensor};
use candle_nn::{conv2d, Conv2d, Conv2dConfig, Module, VarBuilder};

use crate::blocks::ConvAct;
use crate::config::Dims;
use crate::conv3x3::CachedWeight;
use crate::neck::NeckOutput;

/// One level's box branch: two 3x3 convs then a raw 1x1 to 4 channels.
struct BoxBranch {
    c0: ConvAct,
    c1: ConvAct,
    out: RawConv,
}

impl BoxBranch {
    /// `c2` is the branch's internal width, `max(16, ch[0]/4, reg_max*4)` —
    /// 16 at the n tier, 32 at s.
    fn new(vb: VarBuilder, c_in: usize, c2: usize) -> Result<Self> {
        Ok(Self {
            c0: ConvAct::new(vb.pp(0), c_in, c2, 3, 1, 1, true)?,
            c1: ConvAct::new(vb.pp(1), c2, c2, 3, 1, 1, true)?,
            out: RawConv::new(vb.pp(2), c2, 4)?,
        })
    }
}

impl Module for BoxBranch {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.out.forward(&self.c1.forward(&self.c0.forward(x)?)?)
    }
}

/// The raw (activation-free) 1x1 that ends each branch, as the matmul it is.
///
/// candle's `Conv2d::forward` reaches the SAME `[c_out, c_in] @ [c_in, h*w]`
/// matmul for a 1x1 kernel — but wraps it in an element-by-element copy of
/// the input into a fresh `Vec` (through a rayon fan-out), a zero-filled
/// output it then copies the result into, and a `broadcast_add` for the
/// bias. callgrind: 31.2 M instructions for six convolutions whose
/// arithmetic is a fraction of that. `pointwise_matmul` runs the identical
/// matmul on a reshape and adds the bias in place: same products, same
/// sums, same bytes.
struct RawConv {
    conv: Conv2d,
    /// The matrix the product keeps of the weight, dropped with this layer.
    _cached: CachedWeight,
}

impl RawConv {
    fn new(vb: VarBuilder, c_in: usize, c_out: usize) -> Result<Self> {
        let conv = conv2d(c_in, c_out, 1, Conv2dConfig::default(), vb)?;
        let cached = CachedWeight::of(conv.weight());
        Ok(Self { conv, _cached: cached })
    }
}

impl Module for RawConv {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        crate::blocks::pointwise_matmul(x, self.conv.weight(), self.conv.bias(), false)
    }
}

/// One level's class branch: two depthwise-separable pairs then a raw 1x1.
struct ClsBranch {
    dw0: ConvAct,
    pw0: ConvAct,
    dw1: ConvAct,
    pw1: ConvAct,
    out: RawConv,
}

impl ClsBranch {
    /// `c3` is the branch's internal width — **not `nc`**.
    ///
    /// The reference builds it as `max(ch[0], min(nc, 100))`. At the n tier
    /// that happens to equal `nc` (max(64, 80) = 80 = nc), which hid a real
    /// bug here until the s tier was probed: s wants 128, not 80. A constant
    /// that is correct only because two unrelated numbers coincide at one
    /// configuration is exactly the kind a second configuration exposes.
    fn new(vb: VarBuilder, c_in: usize, c3: usize, nc: usize) -> Result<Self> {
        Ok(Self {
            // groups == channels: depthwise. SiLU on all four, verified per
            // module rather than assumed from the class name.
            dw0: ConvAct::new(vb.pp(0).pp(0), c_in, c_in, 3, 1, c_in, true)?,
            pw0: ConvAct::new(vb.pp(0).pp(1), c_in, c3, 1, 1, 1, true)?,
            dw1: ConvAct::new(vb.pp(1).pp(0), c3, c3, 3, 1, c3, true)?,
            pw1: ConvAct::new(vb.pp(1).pp(1), c3, c3, 1, 1, 1, true)?,
            out: RawConv::new(vb.pp(2), c3, nc)?,
        })
    }
}

impl Module for ClsBranch {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let x = self.pw0.forward(&self.dw0.forward(x)?)?;
        let x = self.pw1.forward(&self.dw1.forward(&x)?)?;
        self.out.forward(&x)
    }
}

pub struct Head {
    boxes: Vec<BoxBranch>,
    scores: Vec<ClsBranch>,
    nc: usize,
    strides: Vec<f32>,
}

impl Head {
    /// Build for a given tier.
    ///
    /// The two branch widths follow the reference's own formulas, which
    /// depend on the FINEST level's channel count (`ch[0]`) rather than on
    /// the level being built — every level shares one width.
    pub fn new(vb: VarBuilder, d: Dims, nc: usize, reg_max: usize, strides: Vec<f32>) -> Result<Self> {
        let m = vb.pp("model").pp(23);
        let levels = Self::level_channels(d);
        let c2 = (levels[0] / 4).max(16).max(reg_max * 4);
        let c3 = levels[0].max(nc.min(100));
        let mut boxes = Vec::with_capacity(3);
        let mut scores = Vec::with_capacity(3);
        for (i, &c) in levels.iter().enumerate() {
            boxes.push(BoxBranch::new(m.pp("one2one_cv2").pp(i), c, c2)?);
            scores.push(ClsBranch::new(m.pp("one2one_cv3").pp(i), c, c3, nc)?);
        }
        Ok(Self { boxes, scores, nc, strides })
    }

    /// The three feature widths the neck hands over, at this tier.
    #[must_use] 
    pub fn level_channels(d: Dims) -> [usize; 3] {
        [d.ch(256), d.ch(512), d.ch(1024)]
    }

    /// Raw per-level outputs: `(box, score)` per level, pre-decode.
    pub fn forward(&self, n: &NeckOutput) -> Result<Vec<(Tensor, Tensor)>> {
        let feats = [&n.p3, &n.p4, &n.p5];
        let mut out = Vec::with_capacity(3);
        for (i, f) in feats.iter().enumerate() {
            out.push((self.boxes[i].forward(f)?, self.scores[i].forward(f)?));
        }
        Ok(out)
    }

    /// Flatten the per-level outputs into `(boxes [1,4,A], scores [1,nc,A])`
    /// in the level order the anchor grid assumes.
    pub fn concat_levels(&self, per_level: &[(Tensor, Tensor)]) -> Result<(Tensor, Tensor)> {
        let mut bs = Vec::with_capacity(per_level.len());
        let mut ss = Vec::with_capacity(per_level.len());
        for (b, s) in per_level {
            let (n, _, h, w) = b.dims4()?;
            bs.push(b.reshape((n, 4, h * w))?);
            ss.push(s.reshape((n, self.nc, h * w))?);
        }
        // Row-wise `memcpy`s into one buffer (`cpuop::cat_last`): candle's
        // `cat` along the last axis went through `copy2d` with per-row layout
        // work and a zeroed destination for the same bytes.
        let bs: Vec<&Tensor> = bs.iter().collect();
        let ss: Vec<&Tensor> = ss.iter().collect();
        Ok((crate::cpuop::cat_last(&bs)?, crate::cpuop::cat_last(&ss)?))
    }

    /// The anchor grid, as three `(h, w, stride)` levels rather than 8400
    /// materialized tuples.
    ///
    /// It used to build a `Vec<(f32, f32, f32)>` of every grid position on
    /// **every call** — a 100 KB allocation whose contents depend only on
    /// the feature-map sizes, which are fixed for a fixed input geometry.
    /// That is the textbook "does this value depend on the input?"
    /// redundancy.
    ///
    /// The fix is not to cache the vector but to **not build one**: decode
    /// needs an anchor for the `max_det` positions it actually selects
    /// (300), not for all 8400, and position → `(x, y, stride)` is three
    /// integer ops. So this removes an allocation *and* 96% of the
    /// arithmetic, and it is byte-identical by construction.
    pub fn anchors(&self, per_level: &[(Tensor, Tensor)]) -> Result<AnchorGrid> {
        let mut levels = [(0usize, 0usize, 0f32); 3];
        for (i, (b, _)) in per_level.iter().enumerate() {
            let (_, _, h, w) = b.dims4()?;
            levels[i] = (h, w, self.strides[i]);
        }
        Ok(AnchorGrid { levels })
    }

    #[must_use] 
    pub fn nc(&self) -> usize {
        self.nc
    }

    /// Decode to `(xyxy, score, class)` triples, applying the reference's
    /// **two-stage** top-k.
    ///
    /// Stage one takes the `max_det` best anchors by their single best
    /// class score; stage two takes the `max_det` best entries from those
    /// anchors' full `anchor x class` score block. The second stage is why
    /// **one anchor can emit several detections under different classes** —
    /// a "top-k anchors, take each one's argmax class" shortcut produces
    /// different output and no shape check would notice.
    ///
    /// Done on CPU vectors rather than in tensor ops: candle has no `topk`
    /// or `gather` in the shapes this needs, batch is 1, and 8400x80 floats
    /// is a sub-millisecond scan. The reference semantics are the hard
    /// part here, not the arithmetic.
    pub fn decode(
        &self,
        boxes: &Tensor,
        scores: &Tensor,
        anchors: &AnchorGrid,
        max_det: usize,
    ) -> Result<Vec<DecodedBox>> {
        self.decode_classes(boxes, scores, anchors, max_det, &[])
    }

    /// [`Self::decode`] for the wanted `classes` alone; an empty list means
    /// every class, and ids the model does not have are ignored.
    ///
    /// The restriction comes BEFORE both top-k stages, so `max_det` counts
    /// wanted detections only. Filtering the finished list instead lets the
    /// other classes use up the places: in a crowd of people, a caller who
    /// asked for dogs got none although the model had scored them.
    /// Ultralytics selects first and filters afterwards, so with a class
    /// filter this can return more than the reference does. Without one
    /// nothing differs.
    pub fn decode_classes(
        &self,
        boxes: &Tensor,
        scores: &Tensor,
        anchors: &AnchorGrid,
        max_det: usize,
        classes: &[u32],
    ) -> Result<Vec<DecodedBox>> {
        self.decode_parts(&[(boxes, scores)], anchors, max_det, classes)
    }

    /// [`Self::decode_classes`] of the per-level outputs of [`Self::forward`]
    /// as they are, without [`Self::concat_levels`]: same rows, same order.
    pub fn decode_levels(
        &self,
        per_level: &[(Tensor, Tensor)],
        anchors: &AnchorGrid,
        max_det: usize,
        classes: &[u32],
    ) -> Result<Vec<DecodedBox>> {
        let parts: Vec<(&Tensor, &Tensor)> = per_level.iter().map(|(b, s)| (b, s)).collect();
        self.decode_parts(&parts, anchors, max_det, classes)
    }

    /// The decode over `(boxes, scores)` parts that follow each other in
    /// anchor order; each holds `4` and `nc` rows of its own anchors.
    fn decode_parts(
        &self,
        parts: &[(&Tensor, &Tensor)],
        anchors: &AnchorGrid,
        max_det: usize,
        classes: &[u32],
    ) -> Result<Vec<DecodedBox>> {
        let nc = self.nc;
        // Borrow the head's outputs IN PLACE. `flatten_all().to_vec1()` copied
        // `(4 + nc) * A` floats — half a megabyte per image at the n tier —
        // to read them once. `storage_and_layout` hands out the buffer the
        // tensor already owns; the parts are fresh outputs of a matmul or a
        // `cat`, so the layout is contiguous and the view is the whole buffer.
        let stores: Vec<_> = parts.iter().map(|(b, s)| (b.storage_and_layout(), s.storage_and_layout())).collect();
        let mut views = Vec::with_capacity(parts.len());
        let mut a = 0;
        for ((b_store, b_layout), (s_store, s_layout)) in &stores {
            let b = crate::cpuop::storage_f32(b_store, b_layout)?;
            let s = crate::cpuop::storage_f32(s_store, s_layout)?;
            let here = b.len() / 4;
            views.push(Part { first: a, a: here, b: &b[..4 * here], s: &s[..nc * here] });
            a += here;
        }

        // With a class filter, the selection below runs on the wanted rows
        // alone, as if the model had no other classes. `wanted` maps a row
        // back to its class id.
        let wanted: Vec<usize> = if classes.is_empty() {
            Vec::new()
        } else {
            (0..nc).filter(|&c| classes.contains(&(c as u32))).collect()
        };
        let rows: Vec<Vec<f32>>;
        let nc = if classes.is_empty() {
            nc
        } else if wanted.is_empty() {
            return Ok(Vec::new());
        } else {
            rows = views.iter().map(|p| wanted.iter().flat_map(|&c| &p.s[c * p.a..(c + 1) * p.a]).copied().collect()).collect();
            for (p, s) in views.iter_mut().zip(&rows) {
                p.s = s;
            }
            wanted.len()
        };

        // RAW LOGITS. The sigmoid is deferred to the survivors.
        //
        // Sigmoid is strictly monotonic, so `max`, `argmax` and every
        // top-k ORDER are identical whether taken on logits or on
        // probabilities — the selection cannot know the difference. Applying
        // it up front evaluated it 8400 x 80 = 672,000 times to report 300
        // numbers, which is 2,240 wasted evaluations per detection.
        //
        // The transform is exact, not approximate: same survivors, same
        // order, same reported scores, because sigmoid is still applied — to
        // the ones that survive.
        //
        // Stage one: best class per anchor, then the top `k` anchors.
        let k = max_det.min(a);
        // Class-OUTER, anchor-inner. The scores are `[nc, A]`, so the per-
        // anchor maximum is a reduction down a column — the anchor-outer
        // form read every element at stride `A` and could not vectorize.
        // Walking each class row against a running-max row is contiguous on
        // both sides and compiles to packed compares. Same strict `>`, so
        // the maximum (and its treatment of NaN) is unchanged; the result
        // only records the value, never which class produced it.
        let mut best: Vec<(usize, f32)> = Vec::with_capacity(a);
        for p in &views {
            best.extend((p.first..).zip(class_maxima(p.s, p.a)));
        }
        // Partition, do not sort. Stage one only needs the top-k SET — its
        // order is irrelevant because stage two re-ranks the whole block. A
        // full sort of 8400 to keep 300 is ~13x the comparisons of a
        // selection, for an ordering nothing reads.
        if k < best.len() {
            best.select_nth_unstable_by(k - 1, |x, y| y.1.total_cmp(&x.1));
            best.truncate(k);
        }

        // Stage two: top `k` over those anchors' full class block.
        //
        // With a lower bound first. Every surviving anchor's own maximum is
        // one of the `k * nc` candidates, so the k-th largest of those maxima
        // (`floor`) is at most the k-th largest candidate overall: a candidate
        // strictly below `floor` cannot be in the top `k` and need not be
        // materialised, let alone partitioned. On a real image that is the
        // bulk of the block — most of an anchor's 80 class logits sit far
        // under its best one. Candidates at or above `floor` are kept
        // unconditionally, so the set the selection sees is the same at and
        // above the boundary.
        // Only when stage one actually truncated: with `k >= a` there are
        // fewer maxima than slots and the bound does not hold.
        let floor = if best.len() == k && k < a {
            best.iter().map(|&(_, m)| m).fold(f32::INFINITY, f32::min)
        } else {
            f32::NEG_INFINITY
        };
        let mut cand: Vec<(usize, usize, f32)> = Vec::with_capacity(k * nc);
        for &(i, _) in &best {
            let p = part_of(&views, i);
            for c in 0..nc {
                let v = p.s[c * p.a + i - p.first];
                if v >= floor {
                    cand.push((i, c, v));
                }
            }
        }
        // Here the order IS read, so: select the k best, then sort only
        // those. 300 sorted out of 24,000 instead of 24,000 sorted to keep
        // 300.
        if k < cand.len() {
            cand.select_nth_unstable_by(k - 1, |x, y| y.2.total_cmp(&x.2));
            cand.truncate(k);
        }
        cand.sort_by(|x, y| y.2.total_cmp(&x.2));

        Ok(cand
            .into_iter()
            .map(|(i, c, logit)| {
                // Sigmoid HERE, on the survivors only.
                let score = 1.0 / (1.0 + (-logit).exp());
                let (ax, ay, stride) = anchors.at(i);
                let p = part_of(&views, i);
                let side = |k: usize| p.b[k * p.a + i - p.first];
                let (l, t, r, btm) = (side(0), side(1), side(2), side(3));
                DecodedBox {
                    x0: (ax - l) * stride,
                    y0: (ay - t) * stride,
                    x1: (ax + r) * stride,
                    y1: (ay + btm) * stride,
                    class_id: wanted.get(c).copied().unwrap_or(c) as u32,
                    confidence: score,
                }
            })
            .collect())
    }

    /// The `[1, 4+nc, A]` tensor the reference calls `decoded`, for the
    /// oracle. Not on the serving path — the engine goes straight to
    /// [`Self::decode`].
    pub fn decoded_tensor(
        &self,
        boxes: &Tensor,
        scores: &Tensor,
        anchors: &AnchorGrid,
    ) -> Result<Tensor> {
        let (n, _, a) = boxes.dims3()?;
        let dev = boxes.device();
        let ax: Vec<f32> = (0..a).map(|i| anchors.at(i).0).collect();
        let ay: Vec<f32> = (0..a).map(|i| anchors.at(i).1).collect();
        let st: Vec<f32> = (0..a).map(|i| anchors.at(i).2).collect();
        let ax = Tensor::from_vec(ax, (1, 1, a), dev)?;
        let ay = Tensor::from_vec(ay, (1, 1, a), dev)?;
        let st = Tensor::from_vec(st, (1, 1, a), dev)?;

        let lt = boxes.narrow(1, 0, 2)?;
        let rb = boxes.narrow(1, 2, 2)?;
        let anchor_xy = Tensor::cat(&[&ax, &ay], 1)?;
        let x1y1 = anchor_xy.broadcast_sub(&lt)?;
        let x2y2 = anchor_xy.broadcast_add(&rb)?;
        let dbox = Tensor::cat(&[&x1y1, &x2y2], 1)?.broadcast_mul(&st)?;
        let probs = candle_nn::ops::sigmoid(scores)?;
        let out = Tensor::cat(&[&dbox, &probs], 1)?;
        debug_assert_eq!(out.dims()[0], n);
        Ok(out)
    }
}

/// One run of anchors of the decode: `a` of them from position `first` on,
/// with their four rows of box sides and their rows of class scores.
struct Part<'a> {
    first: usize,
    a: usize,
    b: &'a [f32],
    s: &'a [f32],
}

/// The part that holds position `i`, which must be one of theirs.
fn part_of<'p, 'a>(parts: &'p [Part<'a>], i: usize) -> &'p Part<'a> {
    let after = parts.iter().position(|p| i < p.first + p.a);
    &parts[after.unwrap_or(parts.len() - 1)]
}

/// The anchor grid, described rather than materialized.
///
/// Three `(h, w, stride)` levels, flattened in level order — position `i`
/// resolves to its cell centre and stride by integer arithmetic. This is a
/// `Copy` 40-byte value, so sharing it across threads costs nothing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AnchorGrid {
    levels: [(usize, usize, f32); 3],
}

impl AnchorGrid {
    /// Total positions across all levels (8400 at 640x640).
    #[must_use] 
    pub fn len(&self) -> usize {
        self.levels.iter().map(|(h, w, _)| h * w).sum()
    }

    #[must_use] 
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// `(anchor_x, anchor_y, stride)` at flat position `i`.
    ///
    /// Cell centres are `index + 0.5`, matching `make_anchors`'s
    /// `grid_cell_offset` — the reference's own constant, not a guess.
    #[inline]
    #[must_use] 
    pub fn at(&self, i: usize) -> (f32, f32, f32) {
        let mut base = 0;
        for &(h, w, stride) in &self.levels {
            let n = h * w;
            if i < base + n {
                let local = i - base;
                return ((local % w) as f32 + 0.5, (local / w) as f32 + 0.5, stride);
            }
            base += n;
        }
        (0.0, 0.0, 1.0)
    }
}

/// One decoded detection in **letterboxed input** pixels; the engine maps
/// it back to original-image coordinates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DecodedBox {
    pub x0: f32,
    pub y0: f32,
    pub x1: f32,
    pub y1: f32,
    pub class_id: u32,
    pub confidence: f32,
}

/// The largest of each anchor's class scores; `rows` is one row of `a`
/// anchors per class. `NEG_INFINITY` where nothing exceeds it, NaN included.
fn class_maxima(rows: &[f32], a: usize) -> Vec<f32> {
    let mut maxes = vec![f32::NEG_INFINITY; a];
    #[cfg(target_arch = "x86_64")]
    if a >= 8 && crate::silu::avx2_enabled() {
        // SAFETY: `avx2_enabled()` verified AVX2; `a >= 8`.
        #[allow(unsafe_code)]
        unsafe {
            raise_maxima_avx2(rows, &mut maxes);
        }
        return maxes;
    }
    raise_maxima(rows, &mut maxes);
    maxes
}

/// `m = max(m, v)` down every column of `rows`, `v` only where it is strictly
/// greater.
///
/// A select, not a conditional store: a store the compiler may not invent
/// keeps the loop scalar, a select is one packed maximum.
fn raise_maxima(rows: &[f32], maxes: &mut [f32]) {
    if maxes.is_empty() {
        return;
    }
    for row in rows.chunks_exact(maxes.len()) {
        for (m, &v) in maxes.iter_mut().zip(row) {
            *m = if v > *m { v } else { *m };
        }
    }
}

/// [`raise_maxima`] eight anchors at a time and four classes per walk, so the
/// running maxima are loaded and stored once for four rows.
///
/// `_mm256_max_ps(v, m)` is `if v > m { v } else { m }` lane by lane, NaN and
/// equal zeros included, because it returns its SECOND operand for both. The
/// anchors past the last whole vector are covered by one that overlaps:
/// raising a maximum twice by the same value changes nothing.
///
/// aarch64 and wasm32 use the portable form: their packed maximum propagates
/// NaN, and the select compiles to a compare and a blend.
///
/// # Safety
///
/// The CPU has AVX2 and `maxes.len() >= 8`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(unsafe_code)]
unsafe fn raise_maxima_avx2(rows: &[f32], maxes: &mut [f32]) {
    use std::arch::x86_64::{_mm256_loadu_ps, _mm256_max_ps, _mm256_storeu_ps};

    /// # Safety
    ///
    /// `rows` is valid for `N * a` floats, `m` for `a`, and `a >= 8`.
    #[target_feature(enable = "avx2")]
    unsafe fn walk<const N: usize>(rows: *const f32, a: usize, m: *mut f32) {
        let step = |i: usize| {
            // SAFETY: every use has `i + 8 <= a`.
            unsafe {
                let mut v = _mm256_loadu_ps(m.add(i));
                for r in 0..N {
                    v = _mm256_max_ps(_mm256_loadu_ps(rows.add(r * a + i)), v);
                }
                _mm256_storeu_ps(m.add(i), v);
            }
        };
        let mut i = 0;
        while i + 8 <= a {
            step(i);
            i += 8;
        }
        if i < a {
            step(a - 8);
        }
    }

    let a = maxes.len();
    let m = maxes.as_mut_ptr();
    let fours = rows.chunks_exact(4 * a);
    let rest = fours.remainder();
    for four in fours {
        // SAFETY: `four` is `4 * a` floats, `maxes` is `a`, `a >= 8`.
        unsafe { walk::<4>(four.as_ptr(), a, m) }
    }
    for row in rest.chunks_exact(a) {
        // SAFETY: `row` is `a` floats; the rest as above.
        unsafe { walk::<1>(row.as_ptr(), a, m) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::conv3x3::is_cached;
    use candle_core::{DType, Device};

    /// The raw 1x1 at the end of each branch goes from the weight cache with
    /// the head.
    #[test]
    fn a_dropped_head_leaves_no_cached_weight() {
        let dev = Device::Cpu;
        let vars = candle_nn::VarMap::new();
        let vb = VarBuilder::from_varmap(&vars, DType::F32, &dev);
        let boxes = BoxBranch::new(vb.pp("box"), 8, 16).unwrap();
        let scores = ClsBranch::new(vb.pp("cls"), 8, 12, 5).unwrap();
        let weights = [boxes.out.conv.weight().id(), scores.out.conv.weight().id()];
        let x = Tensor::zeros((1, 8, 4, 6), DType::F32, &dev).unwrap();
        assert_eq!(boxes.forward(&x).unwrap().dims(), &[1, 4, 4, 6]);
        assert_eq!(scores.forward(&x).unwrap().dims(), &[1, 5, 4, 6]);
        assert!(weights.iter().all(|&w| is_cached(w)));
        drop((boxes, scores));
        assert!(!weights.iter().any(|&w| is_cached(w)), "a weight outlives its head");
    }

    /// The levels as they are and the levels joined: the same rows in the same
    /// order, with scores coarse enough to tie at every cut.
    #[test]
    fn decode_levels_matches_the_joined_form() {
        let nc = 7;
        let head = Head { boxes: Vec::new(), scores: Vec::new(), nc, strides: vec![8.0, 16.0, 32.0] };
        let mut s = 3u32;
        let mut draw = |n: usize, steps: f32| -> Vec<f32> {
            (0..n)
                .map(|_| {
                    s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    ((s >> 8) as f32 / 16_777_216.0 * steps).floor() * 0.25 - 4.0
                })
                .collect()
        };
        for sizes in [[(8usize, 12usize), (4, 6), (2, 3)], [(1, 1), (1, 1), (1, 1)], [(20, 20), (10, 10), (5, 5)]] {
            let mut levels = Vec::new();
            for (h, w) in sizes {
                let b = Tensor::from_vec(draw(4 * h * w, 40.0), (1, 4, h, w), &Device::Cpu).unwrap();
                let c = Tensor::from_vec(draw(nc * h * w, 24.0), (1, nc, h, w), &Device::Cpu).unwrap();
                levels.push((b, c));
            }
            let grid = head.anchors(&levels).unwrap();
            let (b, c) = head.concat_levels(&levels).unwrap();
            for k in [1usize, 2, 10, 100, 300, 1000] {
                let want = head.decode(&b, &c, &grid, k).unwrap();
                assert!(!want.is_empty());
                assert_eq!(head.decode_levels(&levels, &grid, k, &[]).unwrap(), want, "{sizes:?} k={k}");
                for classes in [&[3u32][..], &[6, 1, 1], &[0, 1, 2, 3, 4, 5, 6], &[2, 99], &[99]] {
                    let want = head.decode_classes(&b, &c, &grid, k, classes).unwrap();
                    let got = head.decode_levels(&levels, &grid, k, classes).unwrap();
                    assert_eq!(got, want, "{sizes:?} k={k} classes {classes:?}");
                }
            }
        }
    }

    /// Every number of classes modulo the walk and of anchors modulo a vector,
    /// with NaN, infinities and both zeros in the rows.
    #[test]
    fn class_maxima_match_the_scalar_rule() {
        let mut s = 9u32;
        for a in (1..=20usize).chain([63, 100]) {
            for nc in 0..=9usize {
                let rows: Vec<f32> = (0..nc * a)
                    .map(|_| {
                        s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                        match (s >> 8) % 12 {
                            0 => f32::NAN,
                            1 => f32::NEG_INFINITY,
                            2 => 0.0,
                            3 => -0.0,
                            4 if a % 5 == 0 => f32::INFINITY,
                            _ => (s >> 12) as f32 / 65_536.0 - 8.0,
                        }
                    })
                    .collect();
                let mut want = vec![f32::NEG_INFINITY; a];
                for row in rows.chunks_exact(a) {
                    for (m, &v) in want.iter_mut().zip(row) {
                        if v > *m {
                            *m = v;
                        }
                    }
                }
                let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                assert_eq!(bits(&class_maxima(&rows, a)), bits(&want), "a={a} nc={nc}");
                let mut portable = vec![f32::NEG_INFINITY; a];
                raise_maxima(&rows, &mut portable);
                assert_eq!(bits(&portable), bits(&want), "portable a={a} nc={nc}");
            }
        }
    }

    const A: usize = 40;
    const NC: usize = 5;

    fn head() -> Head {
        Head { boxes: Vec::new(), scores: Vec::new(), nc: NC, strides: Vec::new() }
    }

    fn grid() -> AnchorGrid {
        AnchorGrid { levels: [(5, 8, 8.0), (0, 0, 16.0), (0, 0, 32.0)] }
    }

    /// Distinct logits, so that no selection hangs on a tie. Class 0 is above
    /// all the others at every anchor, like a crowd of one kind of object.
    fn logits() -> Vec<f32> {
        (0..NC * A)
            .map(|i| {
                let v = ((i * 73) % (NC * A)) as f32 / 100.0 - 3.0;
                if i < A { v + 10.0 } else { v }
            })
            .collect()
    }

    fn run(s: Vec<f32>, k: usize, classes: &[u32]) -> Vec<DecodedBox> {
        let b: Vec<f32> = (0..4 * A).map(|i| i as f32 * 0.25).collect();
        let b = Tensor::from_vec(b, (1, 4, A), &Device::Cpu).unwrap();
        let s = Tensor::from_vec(s, (1, NC, A), &Device::Cpu).unwrap();
        head().decode_classes(&b, &s, &grid(), k, classes).unwrap()
    }

    #[test]
    fn the_limit_counts_wanted_classes_only() {
        // Class 0 takes all ten places when nothing is filtered ...
        assert!(run(logits(), 10, &[]).iter().all(|d| d.class_id == 0));
        // ... and must not take any from a caller who asked for class 3.
        let got = run(logits(), 10, &[3]);
        assert_eq!(got.len(), 10);
        assert!(got.iter().all(|d| d.class_id == 3));
    }

    #[test]
    fn a_filter_selects_as_if_the_model_had_no_other_classes() {
        for classes in [&[3u32][..], &[1, 4], &[4, 2, 2], &[0, 1, 2, 3, 4], &[3, 99]] {
            for k in [1, 7, 39, 40, 300] {
                let mut only = logits();
                for (c, row) in only.chunks_exact_mut(A).enumerate() {
                    if !classes.contains(&(c as u32)) {
                        row.fill(f32::NEG_INFINITY);
                    }
                }
                let mut want = run(only, k, &[]);
                want.retain(|d| classes.contains(&d.class_id));
                assert_eq!(run(logits(), k, classes), want, "classes {classes:?}, limit {k}");
            }
        }
    }

    #[test]
    fn only_unknown_classes_select_nothing() {
        assert!(run(logits(), 10, &[99]).is_empty());
    }
}
