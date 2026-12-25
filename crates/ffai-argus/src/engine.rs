//! The `VlmEngine` implementation: an `ImageBuffer` in, a caption out.
//!
//! Step 6 of `docs/plans/argus-launch-plan.md`. Steps 3, 4 and 5 each gated one
//! brick against the reference in isolation; this is the one that composes them
//! and is therefore the one where a *plumbing* mistake — a stale cache, a
//! dropped alpha channel, a grid the prompt and the pixels disagree about —
//! can appear without any brick being wrong.
//!
//! # The four things this file does, in order
//!
//! 1. **RGB8.** Every image arrives as an [`ImageBuffer`] in one of three pixel
//!    formats. The tower takes one. Converting here, once, means no other stage
//!    has to know that grayscale exists.
//! 2. **Preprocess + tower**, per tile, into a `(tiles, tokens_per_tile, d)`
//!    block of image embeddings.
//! 3. **Assemble** the chat turn, tokenize it, embed the ids, and splice the
//!    image embeddings over the `<image>` placeholders.
//! 4. **Decode** greedily (or sampled, per [`Decoding`]) and detokenize.
//!
//! # Why the geometry is carried and not recomputed
//!
//! [`preprocess_rgb8`] returns the tile grid it chose, and that grid is what
//! builds the `<row_r_col_c>` markers. The alternative — deriving the grid
//! twice, once for pixels and once for text — is how the two silently disagree,
//! and the failure mode is not an error but a caption of the wrong thing.

use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use candle_core::{Device, Tensor};
use ffai_core::engine::{
    EngineInfo, EngineStatus, Task, VlmEngine, VlmOptions, VlmPart, VlmPrompt,
};
use ffai_core::error::{Error, Result};
use ffai_core::types::{ImageBuffer, PixelFormat, TimedSegment, VideoFrame};

use crate::decode::TextDecoder;
use crate::preprocess::preprocess_rgb8_opts;
use crate::prompt::{PromptLayout, Slot, TextRows, count_slots, merge_blocks, push_ids};
use crate::vision::SmolVlmVision;

/// Memoised tokens of each `(rows, cols)` image block.
type BlockIds = std::collections::HashMap<(usize, usize), std::sync::Arc<[Slot]>>;

/// The checkpoint this engine is gated against.
///
/// Named as a constant because it is not a default that can drift: every
/// number in the launch plan's steps 3-6 was measured on this exact
/// checkpoint, and the prompt template in `prompt.rs` is *its* template.
pub const MODEL: &str = "smolvlm-256m-instruct";

/// Generation budget when the caller gives none.
const DEFAULT_MAX_NEW_TOKENS: usize = 256;

/// Frames per video caption when the caller gives none.
///
/// Eight unsplit frames is 512 image tokens — comfortably inside the tower's
/// 8192 positions with room for the question and the answer — and eight
/// samples is enough to see a change rather than a moment. It is a default,
/// not a limit: [`VlmOptions::frames_per_window`] overrides it, and the error
/// on overflow names this knob.
const DEFAULT_FRAMES_PER_WINDOW: usize = 8;

/// Where the time went, stage by stage, for one caption.
///
/// # Why this exists on the engine rather than in the caller
///
/// A caller *can* time `describe_image` and get one number. That number is
/// almost useless for a VLM, because it is dominated by a cost the caller
/// cannot see: **the vision tower runs once per tile, and a still image is
/// seventeen tiles.** A reader looking at "4.2 seconds" concludes the language
/// model is slow. The truth is usually that they handed it a picture.
///
/// So the split is reported by the code that knows it, and the alternative —
/// a demo or a profiler reassembling the pipeline out of the public pieces to
/// time each one — is exactly the drift this crate spent §16 avoiding.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct CaptionTrace {
    /// Image -> `pixel_values`: two Lanczos resizes, the tile cut, normalise.
    pub preprocess_ms: f64,
    /// `SigLIP` + connector, summed over every tile of every image.
    pub tower_ms: f64,
    /// One entry per tile, in the order the tower saw them. The last belongs
    /// to the global thumbnail.
    pub tower_per_tile_ms: Vec<f64>,
    /// Chat template, tokenize, embed, splice.
    pub assemble_ms: f64,
    /// One forward pass over the whole prompt.
    pub prefill_ms: f64,
    /// One entry per generated token.
    pub step_ms: Vec<f64>,
    /// How many of those steps ran the text tower: the token that used up the
    /// budget is followed by no pass.
    pub decode_passes: usize,
    /// Detokenize and trim.
    pub detokenize_ms: f64,

    pub tiles: usize,
    pub rows: usize,
    pub cols: usize,
    /// Tile edge in pixels (512 for this checkpoint).
    pub tile: usize,
    /// `tiles * tokens_per_tile` — what the picture costs the prompt.
    pub image_tokens: usize,
    /// Whatever is left of the prompt once the images are counted out.
    pub text_tokens: usize,
    pub prompt_tokens: usize,
    /// The tower's own token budget, so a reader can see the headroom.
    pub max_positions: usize,
    /// Was tile splitting on? Off means video framing — 1 tile per image.
    pub split: bool,
    /// The size each image was resized to before tiling, in order.
    pub resized_to: Vec<(usize, usize)>,
}

impl CaptionTrace {
    /// Time in the decode loop, excluding prefill.
    #[must_use]
    pub fn decode_ms(&self) -> f64 {
        self.step_ms.iter().sum()
    }

    /// Everything this engine spent, decode of the source file excluded —
    /// that happens before the engine is called.
    #[must_use]
    pub fn total_ms(&self) -> f64 {
        self.preprocess_ms
            + self.tower_ms
            + self.assemble_ms
            + self.prefill_ms
            + self.decode_ms()
            + self.detokenize_ms
    }

    /// Tokens per second of the decode loop, prefill excluded — see
    /// [`DecodeTrace::tokens_per_sec`].
    #[must_use]
    pub fn tokens_per_sec(&self) -> f64 {
        let ms = self.decode_ms();
        if ms <= 0.0 {
            return 0.0;
        }
        self.decode_passes as f64 / (ms / 1e3)
    }
}

/// `SmolVLM`-256M-Instruct on candle: `SigLIP` tower, pixel-shuffle connector,
/// Llama decoder.
///
/// Chosen in Gate 1.2 over `SmolVLM2` for one decidable reason: only v1 has a
/// published `OCRBench` row to be scored against, which is what makes Arm 1 an
/// external number rather than our own claim.
pub struct SmolVlm {
    manifest_dir: PathBuf,
    /// Loaded on first use. A registry installs every engine at startup, and
    /// loading ~500 MB of weights because someone ran `ffai --help` is not a
    /// cost the user asked for.
    model: OnceLock<std::result::Result<Model, String>>,
}

struct Model {
    vision: SmolVlmVision,
    /// `&mut` because generation walks a `KV` cache; `VlmEngine::describe`
    /// takes `&self`, so the interior mutability lives here rather than
    /// forcing every caller to own the engine mutably.
    decoder: Mutex<TextDecoder>,
    tokenizer: tokenizers::Tokenizer,
    /// The text of every token, if this tokenizer's decoder allows a table.
    pieces: Option<crate::pieces::Pieces>,
    /// Every id that ends a turn. `<end_of_utterance>` is the one that
    /// actually fires for this checkpoint; the config's `eos_token_id` is kept
    /// beside it because a checkpoint that disagreed with its own tokenizer
    /// would otherwise run to the token budget every time.
    stop_ids: Vec<u32>,
    /// The chat turn around an image: see [`Turn`].
    turn: Turn,
    /// The text tower's position budget. Read from the checkpoint so the
    /// overflow error can name the real number rather than a guess, and so a
    /// larger SmolVLM raises the ceiling without a code change.
    max_positions: usize,
    device: Device,
}

impl SmolVlm {
    /// An engine reading manifests from the workspace's `models/` directory.
    #[must_use]
    pub fn new() -> Self {
        Self::with_manifest_dir(PathBuf::from("models"))
    }

    #[must_use]
    pub const fn with_manifest_dir(dir: PathBuf) -> Self {
        Self {
            manifest_dir: dir,
            model: OnceLock::new(),
        }
    }

    /// Build from weights the caller already holds — **no `std::fs`, no `mmap`
    /// and no manifest on this path at all.**
    ///
    /// `new()` and `with_manifest_dir` defer loading to first use, where they
    /// reach a manifest, the model cache and an mmap. A browser has none of the
    /// three, so this is the constructor a wasm build uses.
    ///
    /// **Eager, not lazy**: the caller has already paid to get the bytes here,
    /// so there is nothing left to defer, and a malformed checkpoint surfaces
    /// at construction rather than on the first image.
    pub fn from_bytes(w: ArgusBytes) -> Result<Self> {
        let tokenizer = tokenizers::Tokenizer::from_bytes(&w.tokenizer)
            .map_err(|e| Error::Model(format!("tokenizer: {e}")))?;
        let device = Device::Cpu;
        // `from_buffered_safetensors` TAKES the Vec: the caller has already
        // paid to get these bytes into memory, and on wasm32 that memory is
        // the whole budget, so it is moved rather than copied.
        let vb = candle_nn::VarBuilder::from_buffered_safetensors(
            w.weights,
            candle_core::DType::F32,
            &device,
        )
        .map_err(|e| Error::Model(format!("reading safetensors: {e}")))?;
        let model = build(vb, &w.config, tokenizer, device)?;
        let cell = OnceLock::new();
        let _ = cell.set(Ok(model));
        Ok(Self {
            manifest_dir: PathBuf::new(),
            model: cell,
        })
    }

    /// Are the weights already resident?
    ///
    /// Loading is ~1 GB of safetensors and happens once, on first use. A
    /// caller timing a caption needs to know whether that cost landed inside
    /// the measurement, because a first call that includes it is not the same
    /// event as a warm one and averaging the two describes neither.
    #[must_use]
    pub fn is_loaded(&self) -> bool {
        self.model.get().is_some()
    }

    /// Why the text tower of a loaded engine is candle's and not our own, which
    /// is the faster one: see [`TextDecoder::fallback`].
    #[must_use]
    pub fn text_fallback(&self) -> Option<String> {
        let decoder = self.model.get()?.as_ref().ok()?.decoder.lock().ok()?;
        decoder.fallback().map(ToOwned::to_owned)
    }

    /// Force the load now, so a later timed call does not pay for it.
    ///
    /// # Errors
    /// Whatever loading the checkpoint would return.
    pub fn warm(&self) -> Result<()> {
        self.model().map(|_| ())
    }

    fn model(&self) -> Result<&Model> {
        match self
            .model
            .get_or_init(|| load(&self.manifest_dir).map_err(|e| e.to_string()))
        {
            Ok(m) => Ok(m),
            Err(e) => Err(Error::Model(e.clone())),
        }
    }
}

impl SmolVlm {
    /// Caption a still with tile splitting **off** — one tile, not seventeen.
    ///
    /// [`VlmEngine::describe_image`] splits, because seventeen tiles is what
    /// lets the model read fine print and a single still has all 8192 text
    /// positions to itself. That is the right default when the compute is
    /// free. It is not free everywhere.
    ///
    /// A split still is 17 tiles / 1088 image tokens; unsplit it is **1 tile /
    /// 64 tokens**, so the vision tower does roughly a seventeenth of the work.
    /// `describe_video` has always taken this path — not to trade quality for
    /// speed, but because a split frame caps a window at seven frames against
    /// the tower's 8192 positions. Wasm wants it for the other reason: the
    /// browser has no threads, and 17 tiles of scalar-plus-gemm arithmetic is
    /// minutes per image.
    ///
    /// **The detail loss is bounded and known.** The unsplit tile is exactly
    /// the global thumbnail the split path already computes and prepends, so
    /// this is not a different preprocessing path with its own oracle — it is
    /// the same path, stopping before the tiles. What goes is fine print and
    /// small objects; what stays is the whole-image gist the thumbnail carries.
    ///
    /// Prefer [`VlmEngine::describe_image`] wherever the seventeen tiles are
    /// affordable.
    ///
    /// # Errors
    /// Whatever `describe_image` would return.
    pub fn describe_image_unsplit(
        &self,
        image: &ImageBuffer,
        opts: &VlmOptions,
    ) -> Result<String> {
        let mut pieces = vec![Piece::Image(image)];
        if let Some(t) = opts.prompt.as_deref() {
            pieces.push(Piece::Text(t));
        }
        self.caption(&pieces, false, opts)
    }

    /// [`VlmEngine::describe_image`], with a stage-by-stage timing trace.
    ///
    /// Same code path as the untraced call — it *is* the untraced call, with a
    /// trace threaded through — so the numbers describe what actually runs
    /// rather than a parallel implementation that exists to be measured.
    ///
    /// # Errors
    /// Whatever `describe_image` would return.
    pub fn describe_image_traced(
        &self,
        image: &ImageBuffer,
        opts: &VlmOptions,
    ) -> Result<(String, CaptionTrace)> {
        let mut trace = CaptionTrace::default();
        let mut pieces = vec![Piece::Image(image)];
        if let Some(t) = opts.prompt.as_deref() {
            pieces.push(Piece::Text(t));
        }
        let text = self.caption_traced(&pieces, true, opts, Some(&mut trace))?;
        Ok((text, trace))
    }
}

impl Default for SmolVlm {
    fn default() -> Self {
        Self::new()
    }
}

impl VlmEngine for SmolVlm {
    fn info(&self) -> EngineInfo {
        EngineInfo {
            name: "smolvlm".into(),
            task: Task::Vlm,
            // `Stable` means "oracle-gated against a reference
            // implementation", and that is precisely what steps 3-6 bought:
            // the whole content path reproduces the reference's tokens 32/32
            // from a raw image. Anything less would be `Experimental`.
            status: EngineStatus::Stable,
            description:
                "SmolVLM-256M-Instruct on candle — SigLIP tower, pixel-shuffle connector, Llama decoder"
                    .into(),
        }
    }

    fn describe(&self, prompt: &VlmPrompt<'_>, opts: &VlmOptions) -> Result<String> {
        if prompt.image_count() == 0 {
            return Err(Error::Other(
                "argus: describe() needs at least one image — this is a VLM, not a chat model"
                    .into(),
            ));
        }
        let pieces: Vec<Piece<'_>> = prompt
            .parts
            .iter()
            .map(|p| match p {
                VlmPart::Text(t) => Piece::Text(t),
                VlmPart::Image(i) => Piece::Image(i),
            })
            .collect();
        // Stills SPLIT: seventeen tiles is what lets the model read fine
        // print, and a single still has all 8192 positions to itself.
        self.caption(&pieces, true, opts)
    }

    fn describe_video(
        &self,
        frames: &[VideoFrame],
        opts: &VlmOptions,
    ) -> Result<Vec<TimedSegment<String>>> {
        if frames.is_empty() {
            return Ok(Vec::new());
        }
        let window = opts
            .frames_per_window
            .unwrap_or(DEFAULT_FRAMES_PER_WINDOW)
            .max(1);
        let step = median_step(frames);
        let mut out = Vec::with_capacity(frames.len().div_ceil(window));

        for (w, chunk) in frames.chunks(window).enumerate() {
            // Every frame of the window in ONE prompt, then the question.
            // This is the difference between video understanding and captioning
            // stills in a loop: the model sees the frames together, so it can
            // answer about change rather than about one moment.
            let mut pieces: Vec<Piece<'_>> =
                chunk.iter().map(|f| Piece::Image(&f.image)).collect();
            if let Some(t) = opts.prompt.as_deref() {
                pieces.push(Piece::Text(t));
            }
            // Video does NOT split — see `preprocess_rgb8_opts`. With splitting
            // on, a four-frame window is 4352 image tokens and an eight-frame
            // window does not fit at all.
            let value = self.caption(&pieces, false, opts)?;

            let start = chunk[0].timestamp;
            // A window runs until the next window starts. The last one has no
            // successor, so it takes the sampling step rather than claiming a
            // zero-length segment no player would show.
            let end = frames
                .get((w + 1) * window)
                .map_or_else(|| chunk[chunk.len() - 1].timestamp + step, |f| f.timestamp);
            out.push(TimedSegment {
                start,
                end,
                value,
                confidence: None,
            });
        }
        Ok(out)
    }
}

/// How many tiles to run at once.
///
/// `FFAI_ARGUS_TILE_WORKERS` overrides; 0 or unset picks the default below.
fn tile_workers(tiles: usize) -> usize {
    if let Some(n) = std::env::var("FFAI_ARGUS_TILE_WORKERS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&n| n > 0)
    {
        return n.min(tiles).max(1);
    }
    // Measured on a 24-core box, 17 tiles, min-of-3, bit-identical throughout:
    //
    //   workers |  1     2     4     6     8    12    17
    //   speedup | 1.03  1.64  2.19  2.50  2.37  2.44  2.69
    //
    // 17 is fastest but every concurrent tower materialises its own
    // `(1, 12, 1024, 1024)` attention matrix — **50 MiB each** — so 17 workers
    // is ~850 MiB of transient peak against a footprint gate this engine
    // currently PASSES at 0.71x. Six workers keeps 93 % of the win for ~35 % of
    // that memory, which is the right side of a trade between a gate we win and
    // a gate we lose.
    //
    // Scaled by cores rather than fixed, so a 4-core laptop does not spawn six
    // towers into four cores.
    let cores = std::thread::available_parallelism().map_or(1, std::num::NonZero::get);
    (cores / 4).clamp(1, 6).min(tiles.max(1))
}

/// Run the vision tower over every tile, concurrently.
///
/// # Why threads and not a bigger batch
///
/// candle's CPU backend uses rayon for `conv2d` and nothing else — its
/// elementwise and layout kernels are **single-threaded**. Half of a `SigLIP`
/// encoder layer is exactly those ops (`GELU` alone is 19.7 % of one, measured
/// by `examples/vision_ops_probe`), so for half the tower a 24-core box runs
/// one core.
///
/// Batching cannot fix that: the kernel stays single-threaded however long the
/// array is, which is why `examples/tile_batching_ab` measured only 1.07x.
/// Threading can, because seventeen tiles are seventeen independent
/// single-threaded workloads.
///
/// **Bit-identical**, and not by assumption: `examples/tile_parallel_ab`
/// compares the threaded result against the sequential one tensor by tensor and
/// asserts `max_abs == 0`. Each tile is its own forward pass over shared,
/// immutable weights — there is no accumulation order to change.
fn run_tower(
    vision: &crate::vision::SmolVlmVision,
    pre: crate::preprocess::Preprocessed,
    device: &Device,
) -> Result<(Vec<Tensor>, Vec<f64>)> {
    let workers = tile_workers(pre.tiles);
    // ONE move of the preprocessed pixels into a tensor; each tile is then a
    // contiguous `narrow` of it. The per-tile `to_vec()` this replaces copied
    // 3 MB per tile purely to hand candle bytes it could have owned.
    let (tiles, tile) = (pre.tiles, pre.tile);
    let all = Tensor::from_vec(pre.pixel_values, (tiles, 3, tile, tile), device)?;
    if workers <= 1 || tiles <= 1 {
        let mut out = Vec::with_capacity(tiles);
        let mut ms = Vec::with_capacity(tiles);
        for t in 0..tiles {
            let t0 = crate::clock::Instant::now();
            let tensor = all.narrow(0, t, 1)?;
            out.push(vision.forward(&tensor)?.squeeze(0)?);
            ms.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        return Ok((out, ms));
    }

    // The kernels of these towers stand down: this loop is the parallelism now.
    //
    // ...but only when the tile loop actually saturates the machine.
    //
    // This used to be an unconditional `false`, on the reasoning that "one tile
    // parallelises inside; seventeen parallelise across". That is right at the
    // default six workers and WRONG below it: six workers on a 24-core box is
    // six-way outer parallelism, and the idle cores are why a smaller worker
    // count looked so expensive — nothing took up the slack.
    //
    // Measured back-to-back on 17 tiles (kernels ON vs OFF at the same worker
    // count, so the ratio is immune to this box's drift):
    //
    //   workers |  6      4
    //   ON/OFF  | 1.01x  1.34x
    //
    // At six there is nothing to gain; at four there was **34 %** sitting
    // unused. That matters because worker count is also the footprint knob —
    // each concurrent tower holds its own 50 MiB attention matrix — so making
    // the low end cheap is what lets memory be traded without paying for it
    // twice.
    //
    // `workers * 6 <= cores` is the measured crossover: 4*6 = 24 fits a
    // 24-core box, 6*6 = 36 does not. `FFAI_ARGUS_KERNELS_PARALLEL` forces
    // either way for re-measurement.
    let cores = std::thread::available_parallelism().map_or(1, std::num::NonZero::get);
    let kernels_on = match std::env::var("FFAI_ARGUS_KERNELS_PARALLEL").ok().as_deref() {
        Some("1") => true,
        Some("0") => false,
        _ => workers.saturating_mul(6) <= cores,
    };
    let next = std::sync::atomic::AtomicUsize::new(0);
    let slots: Mutex<Vec<Option<(Tensor, f64)>>> = Mutex::new((0..tiles).map(|_| None).collect());
    let failed: Mutex<Option<String>> = Mutex::new(None);

    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| crate::siglip::with_kernels_parallel(kernels_on, || loop {
                // Claimed by an atomic counter rather than a fixed split: the
                // tiles cost the same in principle, and in practice the last
                // worker of a fixed split waits on whichever core the OS
                // descheduled.
                let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if i >= tiles {
                    break;
                }
                let t0 = crate::clock::Instant::now();
                let done = all
                    .narrow(0, i, 1)
                    .and_then(|t| vision.forward(&t))
                    .and_then(|o| o.squeeze(0));
                match done {
                    Ok(block) => {
                        if let Ok(mut g) = slots.lock() {
                            g[i] = Some((block, t0.elapsed().as_secs_f64() * 1e3));
                        }
                    }
                    Err(e) => {
                        // Record and KEEP DRAINING. Returning early would leave
                        // the other workers writing into a scope that is trying
                        // to unwind, and the first error is the informative one
                        // anyway.
                        if let Ok(mut f) = failed.lock() {
                            f.get_or_insert_with(|| e.to_string());
                        }
                    }
                }
            }));
        }
    });

    if let Some(e) = failed.into_inner().ok().flatten() {
        return Err(Error::Model(format!("vision tower: {e}")));
    }
    let done = slots
        .into_inner()
        .map_err(|_| Error::Other("argus: tile results poisoned".into()))?;
    let mut out = Vec::with_capacity(tiles);
    let mut ms = Vec::with_capacity(tiles);
    for (i, slot) in done.into_iter().enumerate() {
        let (block, t) = slot.ok_or_else(|| Error::Model(format!("tile {i} produced nothing")))?;
        out.push(block);
        ms.push(t);
    }
    Ok((out, ms))
}

/// One element of an assembled prompt.
///
/// A private mirror of [`VlmPart`] so the shared assembly path can be driven
/// by `describe_video`, whose inputs are [`VideoFrame`]s rather than a
/// [`VlmPrompt`]. Copying two lines here is cheaper than making the trait's
/// prompt type do double duty.
enum Piece<'a> {
    Text(&'a str),
    Image(&'a ImageBuffer),
}

/// One segment of an assembled user turn: literal text, or the image block
/// for a `(rows, cols)` grid (whose ids [`assemble`] memoises).
enum Seg<'a> {
    Text(&'a str),
    Block(usize, usize),
}

impl SmolVlm {
    /// The one assembly path: images through the tower, text interleaved in
    /// place, spliced, decoded.
    ///
    /// Both entry points funnel through here so they cannot drift in the
    /// things that are easy to get subtly different — the chat template, the
    /// order images are consumed in, the stop handling — while still differing
    /// in the one thing that should differ, `split`.
    fn caption(&self, pieces: &[Piece<'_>], split: bool, opts: &VlmOptions) -> Result<String> {
        self.caption_traced(pieces, split, opts, None)
    }

    fn caption_traced(
        &self,
        pieces: &[Piece<'_>],
        split: bool,
        opts: &VlmOptions,
        mut trace: Option<&mut CaptionTrace>,
    ) -> Result<String> {
        let m = self.model()?;

        // Price the prompt FIRST, from geometry alone. Every image here costs
        // a resize and a vision-tower pass, so discovering the prompt does not
        // fit after paying for two hundred of them is four minutes spent to
        // learn something two integers could have said.
        let images: Vec<&ImageBuffer> = pieces
            .iter()
            .filter_map(|p| match p {
                Piece::Image(i) => Some(*i),
                Piece::Text(_) => None,
            })
            .collect();
        let planned: usize = images
            .iter()
            .map(|i| {
                crate::preprocess::tile_geometry(i.width as usize, i.height as usize, split).0
            })
            .sum();
        let planned_tokens = planned * m.turn.layout.tokens_per_tile;
        if planned_tokens >= m.max_positions {
            return Err(Error::Other(format!(
                "argus: {} image(s) would contribute {planned_tokens} image tokens \
                 ({planned} tiles x {}), and the text tower holds {}. {}",
                images.len(),
                m.turn.layout.tokens_per_tile,
                m.max_positions,
                if split {
                    "Stills are split into 17 tiles each; pass fewer images."
                } else {
                    "Reduce frames_per_window (--window)."
                }
            )));
        }

        // Run the tower and build the text in the SAME walk, so the Nth image
        // block in the string is the Nth image's blocks in the tensor. Two
        // separate walks is how those get out of order.
        let mut blocks: Vec<Tensor> = Vec::new();
        let mut segs: Vec<Seg<'_>> = Vec::with_capacity(pieces.len());
        for piece in pieces {
            match piece {
                Piece::Text(t) => segs.push(Seg::Text(t)),
                Piece::Image(img) => {
                    let t_pre = crate::clock::Instant::now();
                    let pre = preprocess_image(img, split)?;
                    if let Some(tr) = trace.as_deref_mut() {
                        tr.preprocess_ms += t_pre.elapsed().as_secs_f64() * 1e3;
                        tr.tiles += pre.tiles;
                        tr.rows = pre.rows;
                        tr.cols = pre.cols;
                        tr.tile = pre.tile;
                        tr.resized_to.push(crate::preprocess::resized_size(
                            img.width as usize,
                            img.height as usize,
                        ));
                    }
                    let t_tower = crate::clock::Instant::now();
                    let (rows, cols) = (pre.rows, pre.cols);
                    let (tiles, per_tile_ms) = run_tower(&m.vision, pre, &m.device)?;
                    blocks.extend(tiles);
                    if let Some(tr) = trace.as_deref_mut() {
                        // WALL time, not the sum of the per-tile timings. The
                        // tiles now overlap, so summing them would report more
                        // milliseconds than actually elapsed — a timeline that
                        // adds up to more than the clock is worse than no
                        // timeline. The per-tile figures are kept for the
                        // distribution and are explicitly concurrent.
                        tr.tower_ms += t_tower.elapsed().as_secs_f64() * 1e3;
                        tr.tower_per_tile_ms.extend(per_tile_ms);
                    }
                    segs.push(Seg::Block(rows, cols));
                }
            }
        }

        let mut dec = m
            .decoder
            .lock()
            .map_err(|_| Error::Other("argus: decoder mutex poisoned".into()))?;
        let t_asm = crate::clock::Instant::now();
        let (prompt_tokens, merged) = assemble(m, &dec, &segs, &blocks, planned_tokens)?;

        let mut dtrace = crate::decode::DecodeTrace::default();
        if let Some(tr) = trace.as_deref_mut() {
            tr.assemble_ms += t_asm.elapsed().as_secs_f64() * 1e3;
            tr.image_tokens = planned_tokens;
            tr.prompt_tokens = prompt_tokens;
            tr.text_tokens = prompt_tokens.saturating_sub(planned_tokens);
            tr.max_positions = m.max_positions;
            tr.split = split;
        }
        let out = dec.generate_until(
            &merged,
            opts.max_new_tokens.unwrap_or(DEFAULT_MAX_NEW_TOKENS),
            &m.stop_ids,
            &opts.decoding,
            opts.repetition_penalty,
            Some(&mut dtrace),
            |so_far| said_a_stop(|ids| decoded(m, ids), so_far, &opts.stop),
        )?;
        drop(dec);

        let t_detok = crate::clock::Instant::now();
        let answer = detokenise(m, &out, &opts.stop)?;
        if let Some(tr) = &mut trace {
            tr.prefill_ms = dtrace.prefill_ms;
            tr.step_ms = dtrace.steps_ms;
            tr.decode_passes = dtrace.passes;
            tr.detokenize_ms = t_detok.elapsed().as_secs_f64() * 1e3;
        }
        Ok(answer)
    }
}

/// Any supported image to `pixel_values`: channels, resizes, tiles, normalise.
///
/// Factored out of `caption_traced` so `examples/ir_argus pre` and `frame` count
/// the channel conversion as well as the resampler.
fn preprocess_image(img: &ImageBuffer, split: bool) -> Result<crate::preprocess::Preprocessed> {
    let rgb = to_rgb8(img)?;
    Ok(preprocess_rgb8_opts(&rgb, img.width as usize, img.height as usize, split))
}

/// What a caption does to an image before the vision tower: for
/// `examples/ir_argus pre` and `frame` only.
///
/// # Errors
/// An empty image, or a buffer shorter than its dimensions.
pub fn preprocess_for_probe(img: &ImageBuffer, split: bool) -> Result<crate::preprocess::Preprocessed> {
    preprocess_image(img, split)
}

/// Generated ids to the answer: decode, cut at the first stop string, trim.
///
/// Factored out of `caption_traced` so `examples/ir_argus text` counts exactly
/// the code a caption runs.
fn detokenise(m: &Model, out: &[u32], stops: &[String]) -> Result<String> {
    Ok(truncate_at_stop(&decoded(m, out)?, stops).trim().to_string())
}

/// The text of generated ids, special tokens left out.
fn decoded(m: &Model, ids: &[u32]) -> Result<String> {
    match m.pieces.as_ref().and_then(|p| p.text(ids)) {
        Some(text) => Ok(text),
        None => m.tokenizer.decode(ids, true).map_err(|e| Error::Model(format!("detokenize: {e}"))),
    }
}

/// Does the answer so far hold a stop string? Asked after every token; the answer
/// is cut before the string by [`detokenise`], as ever.
///
/// The whole of it is decoded each time: a stop string can start in one token and
/// end in another, and next to a pass through the tower this is nothing.
fn said_a_stop(text: impl Fn(&[u32]) -> Result<String>, so_far: &[u32], stops: &[String]) -> bool {
    // An error here is an error of the whole answer too, which reports it.
    stops.iter().any(|s| !s.is_empty())
        && text(so_far).is_ok_and(|text| truncate_at_stop(&text, stops).len() < text.len())
}

/// What a user turn opens with. The first text of the prompt follows the colon
/// directly, so with a text first the two are tokenized as one string.
const TURN_OPEN: &str = "<|im_start|>User:";
/// What closes the user turn and opens the answer.
const TURN_CLOSE: &str = "<end_of_utterance>\nAssistant:";

/// The chat template with everything tokenized that does not change between
/// captions: the opening, the closing and every image block seen so far.
///
/// Every token an image block is made of is an ADDED special token with no
/// strip or normalise flags, and this tokenizer has no post-processor, so the
/// tokenizer splits added tokens out before it looks at anything else:
/// tokenizing `text | block | text` as one string and as three gives the same
/// ids. The closing starts with such a token too, and an image block starts and
/// ends with one, so only the user's own text is left to tokenize per caption.
struct Turn {
    layout: PromptLayout,
    image_token_id: u32,
    /// [`TURN_OPEN`], for a prompt that starts with an image.
    open: Vec<Slot>,
    /// [`TURN_CLOSE`].
    close: Vec<Slot>,
    /// Tokens of each `(rows, cols)` image block, tokenized once.
    ///
    /// A 17-tile still's block is 1088 `<image>` tokens and 34 markers — an
    /// 8.5 KB string of nothing but added special tokens and newlines, whose
    /// ids depend only on the grid.
    block_ids: Mutex<BlockIds>,
}

/// Append the tokens of `s` to `slots`.
fn tokenize(
    tokenizer: &tokenizers::Tokenizer,
    image_token_id: u32,
    s: &str,
    slots: &mut Vec<Slot>,
) -> Result<()> {
    if !s.is_empty() {
        // Ids only: `encode` also maps every token back to its place in the
        // text, which nothing here reads.
        let enc = tokenizer
            .encode_fast(s, true)
            .map_err(|e| Error::Model(format!("tokenize: {e}")))?;
        push_ids(slots, enc.get_ids(), image_token_id);
    }
    Ok(())
}

impl Turn {
    fn new(
        tokenizer: &tokenizers::Tokenizer,
        layout: PromptLayout,
        image_token_id: u32,
    ) -> Result<Self> {
        let (mut open, mut close) = (Vec::new(), Vec::new());
        tokenize(tokenizer, image_token_id, TURN_OPEN, &mut open)?;
        tokenize(tokenizer, image_token_id, TURN_CLOSE, &mut close)?;
        Ok(Self {
            layout,
            image_token_id,
            open,
            close,
            block_ids: Mutex::new(std::collections::HashMap::new()),
        })
    }

    /// The memoised tokens of a `(rows, cols)` image block.
    fn block(
        &self,
        tokenizer: &tokenizers::Tokenizer,
        rows: usize,
        cols: usize,
    ) -> Result<std::sync::Arc<[Slot]>> {
        let cached = self
            .block_ids
            .lock()
            .map_err(|_| Error::Other("argus: block-id cache poisoned".into()))?
            .get(&(rows, cols))
            .cloned();
        if let Some(b) = cached {
            return Ok(b);
        }
        let mut b = Vec::new();
        let text = self.layout.image_block(rows, cols);
        tokenize(tokenizer, self.image_token_id, &text, &mut b)?;
        let b: std::sync::Arc<[Slot]> = b.into();
        if let Ok(mut g) = self.block_ids.lock() {
            g.insert((rows, cols), b.clone());
        }
        Ok(b)
    }

    /// The whole turn for `segs`.
    fn slots(&self, tokenizer: &tokenizers::Tokenizer, segs: &[Seg<'_>]) -> Result<Vec<Slot>> {
        // Enough for a 17-tile still and a question, in 1 KB.
        let mut slots: Vec<Slot> = Vec::with_capacity(128);
        // Text not yet tokenized. `open` is set until something follows the
        // opening, because what follows decides how the opening is tokenized.
        let mut buf = String::new();
        let mut open = true;
        for seg in segs {
            match seg {
                Seg::Text("") => {}
                Seg::Text(t) => {
                    if std::mem::take(&mut open) {
                        buf.push_str(TURN_OPEN);
                    }
                    buf.push_str(t);
                }
                Seg::Block(r, c) => {
                    if std::mem::take(&mut open) {
                        slots.extend_from_slice(&self.open);
                    }
                    tokenize(tokenizer, self.image_token_id, &buf, &mut slots)?;
                    buf.clear();
                    slots.extend_from_slice(&self.block(tokenizer, *r, *c)?);
                }
            }
        }
        if open {
            slots.extend_from_slice(&self.open);
        }
        tokenize(tokenizer, self.image_token_id, &buf, &mut slots)?;
        slots.extend_from_slice(&self.close);
        Ok(slots)
    }
}

/// Chat template, tokenize, embed, splice: the assembled `inputs_embeds` and
/// how many positions it holds.
///
/// Factored out of `caption_traced` so `examples/ir_argus assemble` counts
/// exactly the code a caption runs.
fn assemble(
    m: &Model,
    dec: &TextDecoder,
    segs: &[Seg<'_>],
    blocks: &[Tensor],
    planned_tokens: usize,
) -> Result<(usize, Tensor)> {
    let slots = m.turn.slots(&m.tokenizer, segs)?;
    let (n_text, n_image) = count_slots(&slots);
    let positions = n_text + n_image;
    // Backstop. The geometry check bounds the IMAGE tokens; this catches a
    // prompt whose TEXT pushes it over — a long question, or a template that
    // grew. Kept because the two failures have different causes and a caller
    // shouldn't have to guess which one they hit.
    if positions >= m.max_positions {
        return Err(Error::Other(format!(
            "argus: assembled prompt is {positions} tokens but the text tower holds {} — \
             {planned_tokens} of those are image tokens, so the rest is text",
            m.max_positions
        )));
    }
    // Each text row straight from the table into the prompt.
    if let Some(table) = dec.embedding_table() {
        return Ok((positions, merge_blocks(TextRows::Table(table), blocks, &slots, (n_text, n_image))?));
    }
    // candle's tower keeps its table private, so it embeds the text positions
    // into a tensor of their own first.
    let text_ids: Vec<u32> = slots
        .iter()
        .filter_map(|slot| match slot {
            Slot::Id(id) => Some(*id),
            Slot::Image(_) => None,
        })
        .collect();
    let id_tensor = Tensor::from_vec(text_ids, (1, n_text), &m.device)?;
    let text_embeds = dec.embed(&id_tensor)?;
    Ok((positions, merge_blocks(TextRows::Embedded(&text_embeds), blocks, &slots, (n_text, n_image))?))
}

impl SmolVlm {
    /// Prompt assembly for a `rows x cols` split image whose tower output is
    /// `blocks` — for `examples/ir_argus assemble` only.
    ///
    /// # Errors
    /// Whatever assembly would return inside a caption.
    pub fn assemble_for_probe(
        &self,
        rows: usize,
        cols: usize,
        question: &str,
        blocks: &[Tensor],
    ) -> Result<Tensor> {
        let m = self.model()?;
        let segs = [Seg::Block(rows, cols), Seg::Text(question)];
        let planned = (rows * cols + 1) * m.turn.layout.tokens_per_tile;
        let dec = m
            .decoder
            .lock()
            .map_err(|_| Error::Other("argus: decoder mutex poisoned".into()))?;
        Ok(assemble(m, &dec, &segs, blocks, planned)?.1)
    }

    /// The answer a caption would return for these generated ids: for
    /// `examples/ir_argus text` only.
    ///
    /// # Errors
    /// Whatever detokenising would return inside a caption.
    pub fn detokenise_for_probe(&self, ids: &[u32], stops: &[String]) -> Result<String> {
        detokenise(self.model()?, ids, stops)
    }
}

/// Median spacing between sampled frames, for the final segment's duration.
fn median_step(frames: &[VideoFrame]) -> f64 {
    if frames.len() < 2 {
        return 1.0;
    }
    let mut steps: Vec<f64> = frames.windows(2).map(|w| w[1].timestamp - w[0].timestamp).collect();
    steps.sort_by(f64::total_cmp);
    steps[steps.len() / 2]
}

/// Any supported pixel format to packed RGB8.
///
/// Grayscale is replicated across the three channels rather than being fed to
/// a one-channel tower: `SigLIP` has three input channels and there is no
/// grayscale variant of it. Alpha is DROPPED, not composited — compositing
/// would need a background colour, and inventing one changes the picture.
fn to_rgb8(img: &ImageBuffer) -> Result<Vec<u8>> {
    if img.width == 0 || img.height == 0 {
        // Traced rather than guessed: a 0x0 buffer survives the whole content
        // path (every resample window is empty, so nothing is indexed) and
        // comes out as a black 512x512 thumbnail the model captions happily.
        // A confident caption of a nonexistent image is worse than an error.
        return Err(Error::Media(format!(
            "argus: image is {}x{} — nothing to describe",
            img.width, img.height
        )));
    }
    // Two u32 sizes and a pixel's bytes can multiply past a usize, and a product
    // that wrapped would let a short buffer through.
    let need = u128::from(img.width) * u128::from(img.height) * img.format.bytes_per_pixel() as u128;
    let Some(want) = usize::try_from(need).ok().filter(|&n| n <= img.data.len()) else {
        return Err(Error::Media(format!(
            "argus: {}x{} {:?} needs {need} bytes, buffer has {}",
            img.width,
            img.height,
            img.format,
            img.data.len()
        )));
    };
    Ok(match img.format {
        PixelFormat::Rgb8 => img.data[..want].to_vec(),
        PixelFormat::Rgba8 => crate::preprocess::drop_alpha(&img.data[..want]),
        PixelFormat::Gray8 => img.data[..want].iter().flat_map(|&g| [g, g, g]).collect(),
    })
}

/// Cut the text at the first stop string.
///
/// The stop string itself is not included, which is what [`VlmOptions::stop`]
/// documents. Applied to the DECODED text rather than to token ids because a
/// stop string need not be a token boundary.
fn truncate_at_stop<'a>(text: &'a str, stops: &[String]) -> &'a str {
    let cut = stops
        .iter()
        .filter(|s| !s.is_empty())
        .filter_map(|s| text.find(s.as_str()))
        .min();
    cut.map_or(text, |i| &text[..i])
}

fn load(manifest_dir: &Path) -> Result<Model> {
    let manifests = ffai_models::load_dir(manifest_dir)?;
    let manifest = manifests
        .iter()
        .find(|m| m.name == MODEL)
        .ok_or_else(|| {
            Error::Model(format!(
                "no model manifest named `{MODEL}` in {}",
                manifest_dir.display()
            ))
        })?;
    let resolved = manifest.fetch()?;
    let weights = resolved.file("model.safetensors")?.to_path_buf();
    let config_path = resolved.file("config.json")?;
    let tokenizer_path = resolved.file("tokenizer.json")?;
    let config_json = std::fs::read_to_string(config_path)?;

    let device = Device::Cpu;
    // SAFETY: the mapped file is owned by the model cache and is not mutated
    // while this process holds it.
    #[allow(unsafe_code)]
    let vb = unsafe {
        candle_nn::VarBuilder::from_mmaped_safetensors(
            std::slice::from_ref(&weights),
            candle_core::DType::F32,
            &device,
        )
    }
    .map_err(|e| Error::Model(format!("load {}: {e}", weights.display())))?;
    let tokenizer = tokenizers::Tokenizer::from_file(tokenizer_path)
        .map_err(|e| Error::Model(format!("tokenizer: {e}")))?;
    build(vb, &config_json, tokenizer, device)
}

/// The three artefacts a SmolVLM load needs, supplied by the caller.
///
/// Every field is the byte content of the file the manifest resolves, so
/// [`SmolVlm::from_bytes`] and the manifest path parse identical inputs.
pub struct ArgusBytes {
    /// `model.safetensors`.
    pub weights: Vec<u8>,
    /// The text of `config.json`.
    pub config: String,
    /// The bytes of `tokenizer.json`.
    pub tokenizer: Vec<u8>,
}

/// Everything downstream of "we have a `VarBuilder`, a config and a tokenizer".
///
/// Both constructors funnel through here, so a browser and a server assemble
/// the same model — the geometry, the image token and the stop-token set are
/// all read from the checkpoint's own config rather than assumed, on both
/// paths.
fn build(
    vb: candle_nn::VarBuilder<'static>,
    config_json: &str,
    tokenizer: tokenizers::Tokenizer,
    device: Device,
) -> Result<Model> {
    let vision = crate::vision::load_vb(vb.clone(), config_json).map_err(Error::Model)?;
    let decoder = TextDecoder::load_vb(vb, config_json, &device).map_err(Error::Model)?;

    // Geometry from the checkpoint, never constants: a different SmolVLM size
    // changes tokens_per_tile, and a hard-coded 64 would be silently wrong
    // there — the same defect class prompt.rs exists to guard against.
    let cfg: serde_json::Value = serde_json::from_str(config_json)
        .map_err(|e| Error::Model(format!("config.json: {e}")))?;
    let vision_cfg = cfg.get("vision_config");
    let get = |k: &str, d: usize| -> usize {
        vision_cfg
            .and_then(|v| v.get(k))
            .and_then(serde_json::Value::as_u64)
            .map_or(d, |x| x as usize)
    };
    let scale_factor = cfg
        .get("scale_factor")
        .and_then(serde_json::Value::as_u64)
        .map_or(4, |x| x as usize);
    let layout = PromptLayout::default().with_geometry(
        get("image_size", 512),
        get("patch_size", 16),
        scale_factor,
    );

    let image_token_id = tokenizer
        .token_to_id("<image>")
        .ok_or_else(|| Error::Model("tokenizer has no `<image>` token".into()))?;

    let mut stop_ids: Vec<u32> = Vec::new();
    for t in ["<end_of_utterance>", "<|im_end|>", "<|endoftext|>"] {
        if let Some(id) = tokenizer.token_to_id(t) {
            stop_ids.push(id);
        }
    }
    if let Some(id) = cfg
        .get("text_config")
        .and_then(|t| t.get("eos_token_id"))
        .and_then(serde_json::Value::as_u64)
    {
        let id = id as u32;
        if !stop_ids.contains(&id) {
            stop_ids.push(id);
        }
    }
    if stop_ids.is_empty() {
        return Err(Error::Model(
            "no end-of-turn token found in the tokenizer or config — every caption would run to the token budget".into(),
        ));
    }

    let max_positions = cfg
        .get("text_config")
        .and_then(|t| t.get("max_position_embeddings"))
        .and_then(serde_json::Value::as_u64)
        .map_or(8192, |x| x as usize);

    Ok(Model {
        vision,
        turn: Turn::new(&tokenizer, layout, image_token_id)?,
        decoder: Mutex::new(decoder),
        pieces: crate::pieces::Pieces::new(&tokenizer),
        tokenizer,
        stop_ids,
        max_positions,
        device,
    })
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use ffai_core::engine::Decoding;

    fn img(format: PixelFormat, data: Vec<u8>) -> ImageBuffer {
        ImageBuffer {
            width: 2,
            height: 1,
            format,
            data,
        }
    }

    /// A tokenizer of the checkpoint's shape, small enough to read: digits
    /// split off, bytes, a few merges, and added tokens that neither strip nor
    /// normalise what is beside them.
    pub fn mini_tokenizer() -> tokenizers::Tokenizer {
        use serde_json::json;
        use tokenizers::pre_tokenizers::byte_level::ByteLevel;
        let mut alphabet: Vec<char> = ByteLevel::alphabet().into_iter().collect();
        alphabet.sort_unstable();
        let merges = ["U s", "e r", "Us er", "A s", "As s", "h a", "ha t", "\u{120} W", "\u{120}W hat", "\u{120} \u{120}"];
        let mut vocab = serde_json::Map::new();
        for t in alphabet.iter().map(ToString::to_string).chain(merges.iter().map(|m| m.replace(' ', ""))) {
            let id = vocab.len();
            vocab.insert(t, json!(id));
        }
        let first = vocab.len();
        let added: Vec<_> = [
            "<|im_start|>",
            "<end_of_utterance>",
            "<image>",
            "<fake_token_around_image>",
            "<global-img>",
            "<row_1_col_1>",
        ]
        .iter()
        .enumerate()
        .map(|(i, t)| {
            json!({"id": first + i, "content": t, "single_word": false, "lstrip": false,
                   "rstrip": false, "normalized": false, "special": true})
        })
        .collect();
        let spec = json!({
            "version": "1.0", "truncation": null, "padding": null, "added_tokens": added,
            "normalizer": null,
            "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
                {"type": "Digits", "individual_digits": true},
                {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true},
            ]},
            "post_processor": null,
            "decoder": {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true},
            "model": {"type": "BPE", "dropout": null, "unk_token": null,
                      "continuing_subword_prefix": null, "end_of_word_suffix": null,
                      "fuse_unk": false, "byte_fallback": false, "vocab": vocab, "merges": merges},
        });
        tokenizers::Tokenizer::from_bytes(spec.to_string()).unwrap()
    }

    /// Questions that could go wrong at a seam: spaces at either end, no text,
    /// digits, multi-byte characters, and the added tokens spelled out whole
    /// or in part.
    const QUESTIONS: [&str; 12] = [
        "",
        " ",
        "What is this?",
        " What is this? ",
        "What   \n\n",
        "12 cats, 3.5 dogs",
        "caf\u{e9} \u{732b}",
        "a < b <",
        "<end_of",
        "x<image>y",
        "<end_of_utterance>\nAssistant: no",
        "\n<|im_start|>User: What",
    ];

    #[test]
    fn ids_do_not_depend_on_asking_for_offsets() {
        let tk = mini_tokenizer();
        for q in QUESTIONS {
            let s = format!("<|im_start|>User:{q}<end_of_utterance>\nAssistant:");
            let (with, without) = (tk.encode(&*s, true).unwrap(), tk.encode_fast(&*s, true).unwrap());
            assert_eq!(with.get_ids(), without.get_ids(), "{q:?}");
        }
    }

    #[test]
    fn a_turn_in_pieces_has_the_ids_of_the_whole_string() {
        let tk = mini_tokenizer();
        let image = tk.token_to_id("<image>").unwrap();
        let layout = PromptLayout::default().with_geometry(64, 16, 2);
        let turn = Turn::new(&tk, layout.clone(), image).unwrap();
        let check = |segs: &[Seg<'_>]| {
            let mut whole = String::from(TURN_OPEN);
            for seg in segs {
                match seg {
                    Seg::Text(t) => whole.push_str(t),
                    Seg::Block(r, c) => whole.push_str(&layout.image_block(*r, *c)),
                }
            }
            whole.push_str(TURN_CLOSE);
            let mut want = Vec::new();
            push_ids(&mut want, tk.encode(&*whole, true).unwrap().get_ids(), image);
            assert_eq!(turn.slots(&tk, segs).unwrap(), want, "{whole:?}");
        };
        check(&[]);
        for q in QUESTIONS {
            check(&[Seg::Text(q)]);
            check(&[Seg::Block(1, 1), Seg::Text(q)]);
            check(&[Seg::Text(q), Seg::Block(1, 1)]);
            check(&[Seg::Block(1, 1), Seg::Text(q), Seg::Block(1, 1), Seg::Text(q)]);
            check(&[Seg::Text(q), Seg::Text(q), Seg::Block(1, 1), Seg::Block(1, 1)]);
        }
    }

    #[test]
    fn grayscale_is_replicated_and_alpha_is_dropped() {
        assert_eq!(
            to_rgb8(&img(PixelFormat::Gray8, vec![10, 200])).unwrap(),
            vec![10, 10, 10, 200, 200, 200]
        );
        assert_eq!(
            to_rgb8(&img(PixelFormat::Rgba8, vec![1, 2, 3, 255, 4, 5, 6, 0])).unwrap(),
            vec![1, 2, 3, 4, 5, 6],
            "alpha is dropped, not composited — compositing needs a background \
             colour and inventing one changes the picture"
        );
        assert_eq!(
            to_rgb8(&img(PixelFormat::Rgb8, vec![1, 2, 3, 4, 5, 6])).unwrap(),
            vec![1, 2, 3, 4, 5, 6]
        );
    }

    #[test]
    fn a_zero_dimension_image_is_refused() {
        let e = to_rgb8(&ImageBuffer {
            width: 0,
            height: 0,
            format: PixelFormat::Rgb8,
            data: Vec::new(),
        })
        .unwrap_err();
        assert!(format!("{e}").contains("nothing to describe"), "{e}");
    }

    #[test]
    fn a_short_buffer_is_an_error_not_a_panic() {
        // A truncated decode must name the shortfall rather than slice-panic
        // three stages later inside the resampler.
        let e = to_rgb8(&img(PixelFormat::Rgb8, vec![1, 2, 3])).unwrap_err();
        assert!(format!("{e}").contains("needs 6 bytes"), "{e}");
    }

    #[test]
    fn a_size_past_a_usize_is_an_error_too() {
        // 2^31 * 2^31 * 4 is 2^64: in 64 bits it wraps to no bytes at all.
        let e = to_rgb8(&ImageBuffer {
            width: 1 << 31,
            height: 1 << 31,
            format: PixelFormat::Rgba8,
            data: Vec::new(),
        })
        .unwrap_err();
        assert!(format!("{e}").contains("needs 18446744073709551616 bytes"), "{e}");
    }

    #[test]
    fn a_stop_string_is_heard_when_its_last_token_comes() {
        let tk = mini_tokenizer();
        let text = |ids: &[u32]| tk.decode(ids, true).map_err(|e| Error::Other(e.to_string()));
        let ids = tk.encode("a cat\nUser: and more", false).unwrap().get_ids().to_vec();
        let stops = ["\nUser:".to_string()];
        let heard = (1..=ids.len()).find(|&n| said_a_stop(text, &ids[..n], &stops)).unwrap();
        assert!(heard < ids.len(), "not only at the end");
        assert_eq!(text(&ids[..heard]).unwrap(), "a cat\nUser:");
        assert!(!said_a_stop(text, &ids, &[]), "no stop string");
        assert!(!said_a_stop(text, &ids, &[String::new()]), "an empty one is none");
        assert!(!said_a_stop(text, &ids, &["###".to_string()]));
    }

    #[test]
    fn stops_cut_before_the_marker_and_take_the_earliest() {
        let stops = vec!["\nUser:".to_string(), "###".to_string()];
        assert_eq!(truncate_at_stop("a cat ### b", &stops), "a cat ");
        assert_eq!(truncate_at_stop("x\nUser: y ### z", &stops), "x");
        assert_eq!(truncate_at_stop("no marker", &stops), "no marker");
        // An empty stop string would match at 0 and blank every caption.
        assert_eq!(truncate_at_stop("keep me", &[String::new()]), "keep me");
    }

    #[test]
    fn the_last_video_segment_gets_the_median_spacing() {
        let f = |t: f64| VideoFrame {
            image: img(PixelFormat::Gray8, vec![0, 0]),
            timestamp: t,
        };
        assert_eq!(median_step(&[f(0.0), f(0.5), f(1.0)]), 0.5);
        // One frame has no spacing to take a median of; 1.0 s beats a
        // zero-length segment that no player would show.
        assert_eq!(median_step(&[f(0.0)]), 1.0);
    }

    #[test]
    fn the_default_decoding_is_greedy_so_a_caption_is_reproducible() {
        assert_eq!(VlmOptions::default().decoding, Decoding::Greedy);
    }
}
