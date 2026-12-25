//! CRNN recognition (`english_g2`) on candle: VGG feature extractor →
//! 2× bidirectional LSTM → linear → CTC greedy decode.
//!
//! Ported layer-for-layer from `EasyOCR`'s generation-2 model
//! (JaidedAI/EasyOCR, Apache-2.0: `model/vgg_model.py` + `model/modules.py`),
//! weights `english_g2` converted by `tools/carmenta_crnn_prepare.py` under
//! `load_state_dict(strict=True)`.
//!
//! This seat was `TrOCR`'s until the oracle fixture measured trocr-small-
//! printed reading mixed-case text as ALL CAPS (SROIE-trained) — a lineage
//! that can't approach a case-scoring CER gate. The g2 charset below is the
//! reason this model won: 96 characters covering digits, punctuation, and
//! BOTH cases. Oracle: `tests/oracles.rs` (`crnn_ids_match_…`) reproduces the
//! reference's CTC ids exactly on the pinned fixture tensor.

use candle_core::backend::BackendStorage;
use candle_core::{CpuStorage, Layout, Result, Storage, Tensor};
use candle_nn::{batch_norm, conv2d, linear, BatchNorm, Conv2d, Conv2dConfig, Linear, ModuleT, VarBuilder};

/// Index i in CTC output = charset[i-1]; index 0 is the CTC blank.
///
/// This is the ENGLISH charset and the default. `FFAI_REC_LANG=zh` selects
/// `zh_sim_g2` instead, whose 6 718-character set covers the same ASCII plus
/// 6 614 CJK characters — see [`charset_for`] and §8.143.
pub const CHARSET: &str = "0123456789!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~ €ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";

/// One direction of an LSTM layer over one sequence, stepped on slices.
///
/// Candle's `LSTM::step` makes some 25 tensors a step (transposes, two
/// broadcast adds, four chunks, eleven element-wise ops), and with 256 hidden
/// units the tensors cost a visible part of the arithmetic. The two products
/// still go to candle's `matmul` with the operands and strides its step hands
/// it, and the gates are the same scalar functions combined in the same
/// order, so every state is candle's to the bit
/// (`tests::lstm_matches_candle`).
struct Direction {
    /// `(input, 4 * hidden)`: the transposed view the product takes.
    w_ih: Tensor,
    /// `(hidden, 4 * hidden)`, likewise.
    w_hh: Tensor,
    b_ih: Vec<f32>,
    b_hh: Vec<f32>,
    hidden: usize,
}

impl Direction {
    fn new(vb: &VarBuilder, suffix: &str, input: usize, hidden: usize) -> Result<Self> {
        let gates = 4 * hidden;
        let bias = |name: &str| vb.get(gates, &format!("{name}_l0{suffix}"))?.to_vec1::<f32>();
        Ok(Self {
            w_ih: vb.get((gates, input), &format!("weight_ih_l0{suffix}"))?.t()?,
            w_hh: vb.get((gates, hidden), &format!("weight_hh_l0{suffix}"))?.t()?,
            b_ih: bias("bias_ih")?,
            b_hh: bias("bias_hh")?,
            hidden,
        })
    }

    /// Runs over the timesteps of `x`, `(1, steps, input)` and contiguous, in
    /// the order given, and hands each one's hidden state to `emit`.
    fn run(
        &self,
        x: &Tensor,
        order: impl Iterator<Item = usize>,
        mut emit: impl FnMut(usize, &[f32]),
    ) -> Result<()> {
        let (_, steps, input) = x.dims3()?;
        let (hidden, gates) = (self.hidden, 4 * self.hidden);
        let (xs, xl) = x.storage_and_layout();
        let (ih, ih_l) = self.w_ih.storage_and_layout();
        let (hh, hh_l) = self.w_hh.storage_and_layout();
        let (Storage::Cpu(xs), Storage::Cpu(ih), Storage::Cpu(hh)) = (&*xs, &*ih, &*hh) else {
            candle_core::bail!("the CRNN runs on the CPU")
        };
        let state_l = Layout::contiguous((1, hidden));
        let mut state = CpuStorage::F32(vec![0f32; hidden]);
        let mut cell = vec![0f32; hidden];
        let mut sum = vec![0f32; gates];
        let sigmoid = |v: f32| ((-v).exp() + 1.0).recip();
        for t in order {
            let step_l =
                Layout::new((1, input).into(), vec![steps * input, 1], xl.start_offset() + t * input);
            let from_x = xs.matmul(ih, (1, 1, gates, input), &step_l, ih_l)?;
            let from_h = state.matmul(hh, (1, 1, gates, hidden), &state_l, hh_l)?;
            let (from_x, from_h) = (from_x.as_slice::<f32>()?, from_h.as_slice::<f32>()?);
            for (((s, x), h), (bi, bh)) in
                sum.iter_mut().zip(from_x).zip(from_h).zip(self.b_ih.iter().zip(&self.b_hh))
            {
                *s = (x + bi) + (h + bh);
            }
            let (input_gate, rest) = sum.split_at(hidden);
            let (forget_gate, rest) = rest.split_at(hidden);
            let (candidate, output_gate) = rest.split_at(hidden);
            let CpuStorage::F32(state) = &mut state else {
                candle_core::bail!("the CRNN's state is f32")
            };
            for ((((h, c), i), f), (g, o)) in state
                .iter_mut()
                .zip(&mut cell)
                .zip(input_gate)
                .zip(forget_gate)
                .zip(candidate.iter().zip(output_gate))
            {
                *c = sigmoid(*f) * *c + sigmoid(*i) * g.tanh();
                *h = sigmoid(*o) * c.tanh();
            }
            emit(t, state);
        }
        Ok(())
    }
}

struct BiLstm {
    fwd: Direction,
    bwd: Direction,
    linear: Linear,
}

impl BiLstm {
    fn new(vb: &VarBuilder, name: &str, input: usize, hidden: usize, out: usize) -> Result<Self> {
        let vb = vb.pp(name);
        Ok(Self {
            fwd: Direction::new(&vb.pp("rnn"), "", input, hidden)?,
            bwd: Direction::new(&vb.pp("rnn"), "_reverse", input, hidden)?,
            linear: linear(hidden * 2, out, vb.pp("linear"))?,
        })
    }

    /// Both directions' hidden states: (1, T, input) -> (1, T, 2 * hidden).
    fn states(&self, x: &Tensor) -> Result<Tensor> {
        let x = x.contiguous()?;
        let (lines, t, _) = x.dims3()?;
        if lines != 1 {
            candle_core::bail!("the CRNN reads one line at a time, not a batch of {lines}");
        }
        let hidden = self.fwd.hidden;
        let mut out = vec![0f32; t * 2 * hidden];
        self.fwd.run(&x, 0..t, |t, h| out[2 * t * hidden..][..hidden].copy_from_slice(h))?;
        // Backward: the last timestep first, each state back at its own step.
        self.bwd.run(&x, (0..t).rev(), |t, h| {
            out[(2 * t + 1) * hidden..][..hidden].copy_from_slice(h);
        })?;
        Tensor::from_vec(out, (1, t, 2 * hidden), x.device())
    }

    /// (1, T, input) -> (1, T, out)
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.states(x)?.apply(&self.linear)
    }
}

/// Which recognizer the engine loads, chosen at runtime by `FFAI_REC_LANG`.
///
/// §8.142 measured 11 holdout pages of 236 as **51 % of the competitive gap**
/// for one reason: they contain Chinese and a 96-class CTC head cannot emit a
/// character it has no class for. The two checkpoints are architecturally
/// identical — same 44 tensors, same names — and differ only in the head
/// (97 vs 6 719), so the same code runs both.
///
/// **English is the default and stays the oracle.** A 6 719-class head is
/// normally weaker on Latin than a 97-class specialist, and trading English CER
/// for CJK coverage is a bad bargain until measured. Opt in, measure, and only
/// then consider changing the default — the shape `--features mimalloc` and
/// `FFAI_CONV3X3=0` already use here.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RecLang {
    English,
    ChineseSimplified,
}

impl RecLang {
    /// `FFAI_REC_LANG=zh` (or `zh_sim`, `chinese`) selects the Chinese model.
    /// Anything else, including unset, is English.
    #[must_use] 
    pub fn from_env() -> Self {
        match std::env::var("FFAI_REC_LANG").as_deref() {
            Ok("zh") | Ok("zh_sim") | Ok("chinese") => Self::ChineseSimplified,
            _ => Self::English,
        }
    }

    /// The model-registry name whose `crnn.safetensors` this variant loads.
    #[must_use] 
    pub fn model_name(self) -> &'static str {
        match self {
            Self::English => "crnn-english-g2",
            Self::ChineseSimplified => "crnn-zh-sim-g2",
        }
    }

    /// The files a loader opens for this variant: English's charset is
    /// compiled in, Chinese reads `charset.txt` beside the weights.
    #[must_use]
    pub fn runtime_files(self) -> &'static [&'static str] {
        match self {
            Self::English => &["crnn.safetensors"],
            Self::ChineseSimplified => &["crnn.safetensors", "charset.txt"],
        }
    }
}

/// The charset a variant decodes with.
///
/// English is compiled in; Chinese is read from `charset.txt` beside the
/// weights, because 6 718 characters is 20 KB of UTF-8 and a generated `const`
/// that large is a merge hazard for no benefit. The file MUST have as many
/// characters as the head has classes minus one — a mismatch shifts every
/// decoded character, which is §8.113's failure in a form far harder to notice,
/// so `Crnn::new_with_charset` refuses rather than decoding nonsense.
pub fn charset_for(lang: RecLang, dir: Option<&std::path::Path>) -> Result<Vec<char>> {
    match lang {
        RecLang::English => Ok(CHARSET.chars().collect()),
        RecLang::ChineseSimplified => {
            let d = dir.ok_or_else(|| candle_core::Error::Msg(
                "FFAI_REC_LANG=zh needs the model directory to read charset.txt".into()))?;
            let f = d.join("charset.txt");
            let txt = std::fs::read_to_string(&f).map_err(|e| candle_core::Error::Msg(
                format!("FFAI_REC_LANG=zh: cannot read {}: {e}", f.display())))?;
            Ok(txt.chars().filter(|c| *c != '\n' && *c != '\r').collect())
        }
    }
}

pub struct Crnn {
    /// What index `i` in the CTC output means. Carried per instance rather than
    /// read from a global, because the two models disagree about it.
    charset: Vec<char>,
    convs: [Conv2d; 7],
    bns: [BatchNorm; 2],
    rnn0: BiLstm,
    rnn1: BiLstm,
    prediction: Linear,
}

impl Crnn {
    /// The English recognizer — the default and the oracle.
    pub fn new(vb: VarBuilder) -> Result<Self> {
        Self::new_with_charset(vb, CHARSET.chars().collect())
    }

    /// Build with an explicit charset; the head is sized from it.
    pub fn new_with_charset(vb: VarBuilder, charset: Vec<char>) -> Result<Self> {
        if charset.is_empty() {
            return Err(candle_core::Error::Msg("empty charset".into()));
        }
        let n_class = charset.len() + 1;
        let f = vb.pp("FeatureExtraction").pp("ConvNet");
        let p1 = Conv2dConfig { padding: 1, ..Default::default() };
        let seq = vb.pp("SequenceModeling");
        Ok(Self {
            convs: [
                conv2d(1, 32, 3, p1, f.pp("0"))?,
                conv2d(32, 64, 3, p1, f.pp("3"))?,
                conv2d(64, 128, 3, p1, f.pp("6"))?,
                conv2d(128, 128, 3, p1, f.pp("8"))?,
                candle_nn::conv2d_no_bias(128, 256, 3, p1, f.pp("11"))?,
                candle_nn::conv2d_no_bias(256, 256, 3, p1, f.pp("14"))?,
                conv2d(256, 256, 2, Conv2dConfig::default(), f.pp("18"))?,
            ],
            bns: [batch_norm(256, 1e-5, f.pp("12"))?, batch_norm(256, 1e-5, f.pp("15"))?],
            rnn0: BiLstm::new(&seq, "0", 256, 256, 256)?,
            rnn1: BiLstm::new(&seq, "1", 256, 256, 256)?,
            prediction: linear(256, n_class, vb.pp("Prediction"))?,
            charset,
        })
    }

    /// CTC greedy decode against THIS model's charset.
    pub fn decode(&self, logits: &Tensor) -> Result<(String, Option<f32>)> {
        ctc_greedy_with(logits, &self.charset)
    }

    /// CTC greedy decode restricted to the classes `mask` allows — see
    /// [`ctc_greedy_masked`]. Build the mask with [`Self::class_mask`].
    pub fn decode_masked(&self, logits: &Tensor, mask: &[bool]) -> Result<(String, Option<f32>)> {
        ctc_greedy_masked(logits, &self.charset, mask)
    }

    /// Per-class allow mask for `allowed`: index 0 (blank) always true, class
    /// `i` true when `charset[i - 1]` is in `allowed`. A requested character
    /// this model cannot emit is an error naming it — silently dropping it
    /// would make the constraint mean something other than what was asked.
    pub fn class_mask(&self, allowed: &str) -> Result<Vec<bool>> {
        let missing: String = allowed.chars().filter(|c| !self.charset.contains(c)).collect();
        if !missing.is_empty() {
            return Err(candle_core::Error::Msg(format!(
                "charset constraint: this recognizer cannot emit {missing:?}"
            )));
        }
        let mut mask = Vec::with_capacity(self.charset.len() + 1);
        mask.push(true);
        mask.extend(self.charset.iter().map(|c| allowed.contains(*c)));
        Ok(mask)
    }

    /// How many characters this instance can emit — 96 for English, 6 718 for
    /// Chinese. Exposed so a caller can assert which model it actually got.
    #[must_use] 
    pub fn charset_len(&self) -> usize {
        self.charset.len()
    }

    /// (1, 1, 64, W) normalized crop -> per-timestep logits (T, `num_class`).
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        // Three stages on the profile's `rec_*` rows; the clock runs only when
        // somebody reads it.
        let x = crate::profile::timed(|p| &p.rec_cnn, || self.backbone(x))?;
        let x = crate::profile::timed(|p| &p.rec_rnn, || {
            self.rnn1.forward(&self.rnn0.forward(&x)?)
        })?;
        crate::profile::timed(|p| &p.rec_head, || x.apply(&self.prediction)?.squeeze(0))
    }

    /// The seven convolutions and the mean over the height: (1, 1, 64, W) to
    /// (1, timesteps, 256).
    fn backbone(&self, x: &Tensor) -> Result<Tensor> {
        use crate::pool::max_pool;
        let x = max_pool(&crate::conv3x3::apply(x, &self.convs[0])?.relu()?, (2, 2), (2, 2))?;
        let x = max_pool(&crate::conv3x3::apply(&x, &self.convs[1])?.relu()?, (2, 2), (2, 2))?;
        let x = crate::conv3x3::apply(&x, &self.convs[2])?.relu()?;
        let x = max_pool(&crate::conv3x3::apply(&x, &self.convs[3])?.relu()?, (2, 1), (2, 1))?;
        let x = self.bns[0].forward_t(&crate::conv3x3::apply(&x, &self.convs[4])?, false)?.relu()?;
        let x = self.bns[1].forward_t(&crate::conv3x3::apply(&x, &self.convs[5])?, false)?.relu()?;
        let x = max_pool(&x, (2, 1), (2, 1))?;
        let x = crate::columns::apply(&x, &self.convs[6])?.relu()?; // (1, 256, H', W')

        // AdaptiveAvgPool2d((None, 1)) after permute(0,3,1,2) == mean over
        // the height axis, sequence along width: (1, C, H, W) -> (1, W, C).
        crate::mean::mean_height(&x)?.squeeze(2)?.transpose(1, 2)?.contiguous()
    }
}

/// CTC greedy decode: argmax per step, collapse repeats, drop blanks.
/// Returns (text, mean softmax probability of the kept steps).
pub fn ctc_greedy(logits: &Tensor) -> Result<(String, Option<f32>)> {
    let charset: Vec<char> = CHARSET.chars().collect();
    ctc_greedy_with(logits, &charset)
}

/// The same decode against an explicit charset.
pub fn ctc_greedy_with(logits: &Tensor, charset: &[char]) -> Result<(String, Option<f32>)> {
    let probs = candle_nn::ops::softmax(logits, 1)?;
    let (t, _) = logits.dims2()?;
    // The kept confidence is the probability OF THE ARGMAX, which is the row
    // maximum — so take both from the row where it lies, instead of
    // materialising the whole (T, n_class) matrix as a `Vec<Vec<f32>>` to read
    // one number per row.
    //
    // With English's 97 classes that was merely wasteful. With `zh_sim_g2`'s
    // 6 719 it is 69x worse and it showed: peak working set went 2 119 -> 2 854
    // MB (+35 %) and two pages of a 236-page run died with an access violation
    // and a stack-buffer overrun. Fixing it here helps BOTH models (§8.144).
    let (ids, maxp) = crate::best::per_row(&probs)?;

    let mut out = String::new();
    let mut confs = Vec::new();
    let mut prev = 0usize;
    for step in 0..t {
        let id = ids[step];
        if id != 0 && id != prev {
            out.push(charset[id - 1]);
            confs.push(maxp[step]);
        }
        prev = id;
    }
    Ok((out, line_confidence(&confs)))
}

/// How a line's per-character probabilities become one confidence.
///
/// The shipped reduction is the MEAN. `FFAI_CONF_REDUCE=min` reports the
/// weakest character instead — the calibration experiment of
/// docs/plans/commercial-gaps.md gap 12: a line with one badly-read character
/// averages out to a confident mean, and a caller gating on confidence keeps
/// it. Experimental until the form bench says which separates right from
/// wrong better.
#[must_use]
pub fn line_confidence(confs: &[f32]) -> Option<f32> {
    static MIN: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if confs.is_empty() {
        return None;
    }
    if *MIN.get_or_init(|| std::env::var("FFAI_CONF_REDUCE").is_ok_and(|v| v == "min")) {
        return confs.iter().copied().reduce(f32::min);
    }
    Some(confs.iter().sum::<f32>() / confs.len() as f32)
}

/// [`ctc_greedy_with`], with the argmax at each step taken only over the
/// classes `mask` allows (`mask[0]`, the blank, must be allowed).
///
/// The kept confidence is the step's softmax probability for the chosen class
/// over the FULL distribution — deliberately not renormalised over the allowed
/// set. Renormalising would report a forced digit with high confidence even
/// where the model put nearly all its mass on a letter; unrenormalised, that
/// line comes back with low confidence, which is the signal a caller gating on
/// confidence needs.
///
/// With every class allowed this is `ctc_greedy_with`, character for
/// character (`masked_decode_with_everything_allowed_is_the_free_decode`).
pub fn ctc_greedy_masked(
    logits: &Tensor,
    charset: &[char],
    mask: &[bool],
) -> Result<(String, Option<f32>)> {
    let probs = candle_nn::ops::softmax(logits, 1)?.to_vec2::<f32>()?;
    if mask.len() != charset.len() + 1 || !mask[0] {
        return Err(candle_core::Error::Msg(format!(
            "class mask has {} entries with blank {}; the head has {} classes",
            mask.len(),
            if mask.first() == Some(&true) { "allowed" } else { "DISALLOWED" },
            charset.len() + 1
        )));
    }
    let mut out = String::new();
    let mut confs = Vec::new();
    let mut prev = 0usize;
    for row in &probs {
        // First maximum among allowed classes, matching argmax's tie rule.
        let (id, p) = row
            .iter()
            .enumerate()
            .filter(|(i, _)| mask[*i])
            .fold((0usize, f32::NEG_INFINITY), |best, (i, &p)| if p > best.1 { (i, p) } else { best });
        if id != 0 && id != prev {
            out.push(charset[id - 1]);
            confs.push(p);
        }
        prev = id;
    }
    Ok((out, line_confidence(&confs)))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The slice loop against candle's own LSTM, both directions, to the bit.
    #[test]
    fn lstm_matches_candle() {
        use candle_core::{DType, Device};
        use candle_nn::rnn::{lstm, Direction, LSTMConfig, RNN};
        let d = Device::Cpu;
        for (input, hidden, t) in [(256usize, 256usize, 7usize), (13, 5, 1), (32, 24, 4)] {
            let mut weights = std::collections::HashMap::new();
            for side in ["", "_reverse"] {
                for (name, cols) in [("weight_ih", input), ("weight_hh", hidden)] {
                    let w = Tensor::randn(0f32, 0.3, (4 * hidden, cols), &d).unwrap();
                    weights.insert(format!("0.rnn.{name}_l0{side}"), w);
                }
                for name in ["bias_ih", "bias_hh"] {
                    let b = Tensor::randn(0f32, 0.3, 4 * hidden, &d).unwrap();
                    weights.insert(format!("0.rnn.{name}_l0{side}"), b);
                }
            }
            weights.insert("0.linear.weight".into(), Tensor::zeros((3, 2 * hidden), DType::F32, &d).unwrap());
            weights.insert("0.linear.bias".into(), Tensor::zeros(3, DType::F32, &d).unwrap());
            let vb = VarBuilder::from_tensors(weights, DType::F32, &d);
            let x = Tensor::randn(0f32, 1.0, (1, t, input), &d).unwrap();

            let run = |x: &Tensor, direction| {
                let config = LSTMConfig { direction, ..Default::default() };
                let net = lstm(input, hidden, config, vb.pp("0.rnn")).unwrap();
                net.states_to_tensor(&net.seq(x).unwrap()).unwrap()
            };
            let rev = Tensor::from_vec((0..t as u32).rev().collect::<Vec<_>>(), t, &d).unwrap();
            let fwd = run(&x, Direction::Forward);
            let bwd = run(&x.index_select(&rev, 1).unwrap(), Direction::Backward);
            let want = Tensor::cat(&[fwd, bwd.index_select(&rev, 1).unwrap()], 2).unwrap();

            let got = BiLstm::new(&vb, "0", input, hidden, 3).unwrap().states(&x).unwrap();
            assert_eq!(got.dims(), want.dims());
            let bits = |t: &Tensor| {
                let v = t.flatten_all().unwrap().to_vec1::<f32>().unwrap();
                v.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            };
            assert!(bits(&got) == bits(&want), "input {input}, hidden {hidden}, {t} steps");
        }
    }

    /// The LSTM walks one line. A batch is refused, not cut to its first item.
    #[test]
    fn a_batch_of_lines_is_an_error() {
        let d = candle_core::Device::Cpu;
        let net = Crnn::new(VarBuilder::zeros(candle_core::DType::F32, &d)).unwrap();
        let read = |lines: usize| {
            let x = Tensor::zeros((lines, 1, 64, 32), candle_core::DType::F32, &d).unwrap();
            net.forward(&x)
        };
        assert_eq!(read(1).unwrap().dims(), [7, 97]);
        let e = read(2).unwrap_err().to_string();
        assert!(e.contains("batch of 2"), "{e}");
    }

    /// Logits for a toy 3-char charset "abc": steps favour a, a, blank, c, b.
    fn toy_logits() -> Tensor {
        let rows: Vec<f32> = vec![
            0.0, 5.0, 1.0, 0.0, // a
            0.0, 5.0, 1.0, 0.0, // a (repeat, collapsed)
            5.0, 0.0, 0.0, 0.0, // blank
            0.0, 0.0, 1.0, 4.0, // c
            0.0, 1.0, 3.0, 2.0, // b
        ];
        Tensor::from_vec(rows, (5, 4), &candle_core::Device::Cpu).unwrap()
    }

    #[test]
    fn masked_decode_with_everything_allowed_is_the_free_decode() {
        let cs = ['a', 'b', 'c'];
        let free = ctc_greedy_with(&toy_logits(), &cs).unwrap();
        let masked = ctc_greedy_masked(&toy_logits(), &cs, &[true; 4]).unwrap();
        assert_eq!(free.0, "acb");
        assert_eq!(free, masked);
    }

    /// Disallowing `a` must substitute the best ALLOWED class at those steps,
    /// and the confidence must fall — the forced choice is reported honestly.
    #[test]
    fn masked_decode_substitutes_and_reports_the_lower_confidence() {
        let cs = ['a', 'b', 'c'];
        let free = ctc_greedy_with(&toy_logits(), &cs).unwrap();
        let masked = ctc_greedy_masked(&toy_logits(), &cs, &[true, false, true, true]).unwrap();
        assert_eq!(masked.0, "bcb");
        assert!(masked.1.unwrap() < free.1.unwrap(), "{masked:?} vs {free:?}");
    }

    #[test]
    fn a_mask_that_disallows_blank_or_mis_sizes_the_head_is_refused() {
        let cs = ['a', 'b', 'c'];
        assert!(ctc_greedy_masked(&toy_logits(), &cs, &[false, true, true, true]).is_err());
        assert!(ctc_greedy_masked(&toy_logits(), &cs, &[true; 3]).is_err());
    }

    /// The switch is OFF unless asked for, and only for the values documented.
    #[test]
    fn rec_lang_defaults_to_english() {
        assert_eq!(RecLang::English.model_name(), "crnn-english-g2");
        assert_eq!(RecLang::ChineseSimplified.model_name(), "crnn-zh-sim-g2");
        let cs = charset_for(RecLang::English, None).unwrap();
        assert_eq!(cs.len(), CHARSET.chars().count());
        assert_eq!(cs.len(), 96);
        // Chinese without a directory must ERROR, never silently fall back to
        // the English charset — that would decode every CJK class as Latin.
        assert!(charset_for(RecLang::ChineseSimplified, None).is_err());
    }

    /// A charset and a head that disagree shift EVERY decoded character, so the
    /// constructor sizes the head FROM the charset rather than trusting both.
    #[test]
    fn empty_charset_is_refused() {
        let dev = candle_core::Device::Cpu;
        let vb = VarBuilder::zeros(candle_core::DType::F32, &dev);
        assert!(Crnn::new_with_charset(vb, Vec::new()).is_err());
    }
}
