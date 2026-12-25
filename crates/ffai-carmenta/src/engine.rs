//! The `craft-crnn` engine: CRAFT detection + `english_g2` CRNN recognition,
//! composed exactly as the mission plan's §2 stages — detect → group lines →
//! crop → recognize — with each stage independently oracle-tested.

use std::path::Path;
use std::sync::OnceLock;

use candle_core::{DType, Device};
use candle_nn::VarBuilder;
use ffai_core::engine::{EngineInfo, EngineStatus, OcrEngine, OcrOptions, Task};
use ffai_core::error::{Error, Result};
use ffai_core::types::{BoundingBox, ImageBuffer, OcrBlock, OcrLine, OcrOutput};

use crate::boxes;
use crate::craft::Craft;
use crate::crnn::Crnn;
use crate::image;

/// Crop padding around a detected line, as fractions of line height. CRAFT
/// region scores hug character cores; without context the recognizer clips
/// ascenders/descenders. Tuned on the TRAIN split of carmenta-render-v1
/// (holdout stays legal for claims).
const PAD_Y: f32 = 0.35;
const PAD_X: f32 = 0.25;

/// Which recognition stage this engine composes over CRAFT detection.
#[derive(Clone, Copy, PartialEq)]
pub enum RecStage {
    /// `english_g2` CRNN: LINE-level crops (arbitrary width, CTC).
    Crnn,
    /// PARSeq-tiny: WORD-level 32x128 crops (25-char AR decoder), joined
    /// with spaces within each detected line.
    Parseq,
    /// PP-OCRv5 mobile rec (SVTR): the matched half of the mobile DETECTOR we
    /// already ship. LINE crops at 3x48xW BGR, 18,385-class CTC. Opt-in by
    /// engine name until an A/B says otherwise (§8.165-168).
    Svtr,
}

/// Which detector feeds the recognition stage.
#[derive(Clone, Copy, PartialEq)]
pub enum DetStage {
    /// CRAFT: character heatmaps, reassembled into words by the component walk.
    Craft,
    /// PP-OCRv5 mobile-det (DBNet/PP-LCNetV3): emits text-LINE regions
    /// directly, from 4.7 MB against CRAFT's VGG16.
    MobileDet,
    /// Both, composed: `DBNet` supplies the LINE GROUPING, CRAFT supplies the
    /// WORD BOXES. Deliberately the expensive option — it runs both detectors —
    /// because it isolates a question neither alone can answer: when CRAFT
    /// loses, is it the box geometry or is it `group_lines`' heuristic
    /// stitching those boxes into the wrong lines?
    Composed,
}

/// A page read at or above this confidence is taken as upright and
/// `auto_orient` does not run its orientation decision on it. Between the
/// lowest upright page PdfCraft measured (0.806, all capitals) and the highest
/// turned one (0.474, upside down).
const ORIENT_TRUST_ABOVE: f32 = 0.7;

/// A page's recognition confidence: the line confidences weighted by their
/// characters. `None` when no line has text and a confidence.
fn page_confidence(out: &OcrOutput) -> Option<f32> {
    let (mut sum, mut n) = (0f64, 0usize);
    for line in out.lines() {
        if let Some(c) = line.confidence {
            let k = line.text.chars().filter(|c| !c.is_whitespace()).count();
            sum += f64::from(c) * k as f64;
            n += k;
        }
    }
    (n > 0).then(|| (sum / n as f64) as f32)
}

/// Minimum short side the mobile-det input is scaled UP to; larger images pass
/// through untouched (capped at `FFAI_DET_MAX_SIDE`). See
/// `image::mobiledet_input` for why this is a floor and not a ceiling — the
/// reading that made it a ceiling cost a factor of 17 in detector input.
/// Swept per corpus because detection dominates frame time.
fn mobiledet_min_side() -> usize {
    static V: OnceLock<usize> = OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("FFAI_DET_MIN_SIDE").ok().and_then(|v| v.parse().ok()).unwrap_or(736)
    })
}

/// Crop pads for the mobile-det path, as fractions of line height. Zero by
/// default because DB's unclip has already expanded the box; sweepable because
/// "already expanded" is a claim a gate should get to test.
///
/// Tested 2026-10-30 and refuted: `FFAI_MDET_PAD_Y=0.3` made PdfCraft's
/// blocky 5x7 "HELLO WORLD" read its `D` correctly instead of as `O`, and wrecked
/// everything else — PdfCraft's 42 pages 0.25 % -> 9.93 % CER (its ruled table
/// 0 -> 55 %), `carmenta-form` 0.41 -> 2.53 % (73 of 240 worse), `carmenta-doc`
/// 30.1 -> 48.5 % (all 32 worse). The extra rows are the neighbouring lines.
/// The 5x7 `D` stays a known misread of a blocky font.
fn mobiledet_pads() -> (f32, f32) {
    static V: OnceLock<(f32, f32)> = OnceLock::new();
    *V.get_or_init(|| {
        let get = |k: &str| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(0.0);
        (get("FFAI_MDET_PAD_X"), get("FFAI_MDET_PAD_Y"))
    })
}

/// Minimum recognition confidence for a line to be emitted at all.
///
/// Zero by default — off until a gate says otherwise, and the sweep that sets
/// it lives on the CORD train split. Raising it trades deletions for
/// insertions, so the optimum is wherever that exchange stops paying.
fn reject_threshold() -> f32 {
    static V: OnceLock<f32> = OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("FFAI_REJECT").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0)
    })
}

struct Models {
    craft: Option<Craft>,
    mobiledet: Option<crate::mobiledet::MobileDet>,
    crnn: Option<Crnn>,
    parseq: Option<crate::parseq::Parseq>,
    svtr: Option<(crate::svtr::Svtr, Vec<String>)>,
    device: Device,
}

/// Where an engine's manifests and weights come from.
#[derive(Clone)]
enum Source {
    /// `./models` when it exists — a repository checkout — overlaid on the
    /// manifests compiled into the crate; otherwise the compiled-in ones alone.
    /// Weights resolve through the cache and download when `fetch` is on.
    Default,
    /// A caller-named manifest directory, which MUST exist, overlaid on the
    /// compiled-in manifests by model name. Weights as for `Default`.
    ManifestDir(std::path::PathBuf),
    /// The compiled-in manifests, and weights ONLY from `root/<model>/<file>`.
    /// Never touches the cache or the network.
    Offline(std::path::PathBuf),
    /// Built by [`CraftCrnn::from_bytes`]; there is nothing to load.
    Bytes,
}

pub struct CraftCrnn {
    /// Lazy: weights load on first `recognize`, matching Mercury's contract
    /// (the bench harness warms and records this separately).
    models: OnceLock<std::result::Result<Models, String>>,
    source: Source,
    rec: RecStage,
    det: DetStage,
    /// §48: the three ONNX stages, loaded on first ROUTED page. Separate from
    /// `models` because a run with routing off must not pay for them at all.
    router: OnceLock<std::result::Result<crate::route::Router, String>>,
}

impl CraftCrnn {
    /// CRAFT + CRNN. Manifests come from `./models` when it exists and from
    /// the copies compiled into this crate otherwise, so a crates.io user
    /// needs no manifest directory at all — only the weights.
    #[must_use]
    pub fn new() -> Self {
        Self::variant(RecStage::Crnn, DetStage::Craft)
    }

    /// The `craft-parseq` variant: same detection, PARSeq-tiny recognition.
    #[must_use] 
    pub fn new_parseq() -> Self {
        Self::variant(RecStage::Parseq, DetStage::Craft)
    }

    /// The mobile-det variants: `DBNet` line regions instead of CRAFT's
    /// reassembled character components.
    #[must_use] 
    pub fn new_mobiledet(rec: RecStage) -> Self {
        Self::variant(rec, DetStage::MobileDet)
    }

    /// The composed variant: both detectors, `DBNet` grouping CRAFT's words.
    #[must_use] 
    pub fn new_composed(rec: RecStage) -> Self {
        Self::variant(rec, DetStage::Composed)
    }

    fn variant(rec: RecStage, det: DetStage) -> Self {
        Self::with_source(rec, det, Source::Default)
    }

    fn with_source(rec: RecStage, det: DetStage, source: Source) -> Self {
        Self { models: OnceLock::new(), source, rec, det, router: OnceLock::new() }
    }

    /// CRAFT + CRNN with manifests read from `dir`, which must exist.
    #[must_use]
    pub fn with_manifest_dir(dir: &Path) -> Self {
        Self::variant_in(RecStage::Crnn, DetStage::Craft, dir)
    }

    /// Any det/rec pair for an OFFLINE, scheduled or production job: the
    /// manifests compiled into this crate, and weights read ONLY from
    /// `weights_root/<model name>/<file>`.
    ///
    /// Nothing is looked up in the cache and nothing is downloaded, ever. A
    /// missing or corrupt file is an error naming the exact path that was
    /// expected and the checksum it failed (docs/plans/commercial-gaps.md,
    /// gap 7). Call [`Self::preload`] at startup to fail before the first page
    /// rather than on it.
    ///
    /// The layout under `weights_root` is the cache's own layout, so a
    /// populated cache directory (`ffai models` prints its root) can be copied
    /// or mounted as-is.
    #[must_use]
    pub fn offline(rec: RecStage, det: DetStage, weights_root: &Path) -> Self {
        Self::with_source(rec, det, Source::Offline(weights_root.to_path_buf()))
    }

    /// Read `img` rotated back by `degrees` (see `crate::deskew`) and map the
    /// result onto `img`'s own coordinates.
    fn recognize_straightened(&self, img: &ImageBuffer, opts: &OcrOptions, degrees: f32) -> Result<OcrOutput> {
        let (straight, sk) = crate::deskew::straighten(img, degrees);
        let inner = OcrOptions { deskew: false, ..opts.clone() };
        let mut out = self.recognize(&straight, &inner)?;
        let (w, h) = (img.width as f32, img.height as f32);
        for block in &mut out.blocks {
            if let Some(b) = block.bbox {
                block.bbox = Some(sk.back_box(b, w, h));
            }
            for line in &mut block.lines {
                if let Some(b) = line.bbox {
                    line.bbox = Some(sk.back_box(b, w, h));
                }
                for word in &mut line.words {
                    if let Some(b) = word.bbox {
                        word.bbox = Some(sk.back_box(b, w, h));
                    }
                }
            }
        }
        out.skew_degrees = Some(degrees);
        Ok(out)
    }

    /// Load every model now, returning the error instead of deferring it to
    /// the first `recognize`. For a batch job, a missing weight file should
    /// stop the job before page one, not after it has started writing output.
    pub fn preload(&self) -> Result<()> {
        self.models().map(|_| ())
    }

    /// Any det/rec pair, with manifests read from `dir`.
    ///
    /// `with_manifest_dir` fixes the pair to CRAFT+CRNN and `variant` fixes the
    /// directory to `models/`; a caller wanting a non-default pair from a
    /// non-default directory had neither. A test binary is exactly that case —
    /// `cargo test` runs from the crate directory, so the relative `models/`
    /// the other constructors assume does not resolve.
    #[must_use]
    pub fn variant_in(rec: RecStage, det: DetStage, dir: &Path) -> Self {
        Self::with_source(rec, det, Source::ManifestDir(dir.to_path_buf()))
    }

    fn router(&self) -> Result<&crate::route::Router> {
        match self.router.get_or_init(|| crate::route::Router::new().map_err(cached_message)) {
            Ok(r) => Ok(r),
            Err(e) => Err(Error::Model(e.clone())),
        }
    }

    fn models(&self) -> Result<&Models> {
        let (rec, det) = (self.rec, self.det);
        let loaded = self
            .models
            .get_or_init(|| load_models(&self.source, rec, det).map_err(cached_message));
        match loaded {
            Ok(m) => Ok(m),
            Err(e) => Err(Error::Model(e.clone())),
        }
    }
}

/// The message a cached load failure is re-raised with as `Error::Model`.
/// Taking `to_string()` of an `Error::Model` and wrapping it again printed
/// "model error: model error: ..."; this keeps the prefix single.
fn cached_message(e: Error) -> String {
    match e {
        Error::Model(msg) => msg,
        other => other.to_string(),
    }
}

impl Default for CraftCrnn {
    fn default() -> Self {
        Self::new()
    }
}

/// Weights supplied by the caller, for targets with no filesystem.
///
/// Only the fields the chosen [`DetStage`]/[`RecStage`] pair needs must be
/// populated; anything else is ignored. Every blob is the byte content of the
/// same file the filesystem path resolves, so the two constructors load
/// identical tensors and there is no lenient door here — a missing field is an
/// error naming what it wanted, not a silent fallback.
#[derive(Default)]
pub struct WeightBytes {
    /// `craft.safetensors` — [`DetStage::Craft`].
    pub craft: Option<Vec<u8>>,
    /// `det-fused.safetensors` — [`DetStage::MobileDet`].
    pub mobiledet: Option<Vec<u8>>,
    /// `crnn.safetensors` — [`RecStage::Crnn`]. The English charset is a
    /// compile-time constant, so no second file is needed.
    pub crnn: Option<Vec<u8>>,
    /// `parseq-tiny.safetensors` — [`RecStage::Parseq`].
    pub parseq: Option<Vec<u8>>,
    /// `rec.safetensors` and the text of `charset.txt` — [`RecStage::Svtr`].
    pub svtr: Option<(Vec<u8>, String)>,
}

impl CraftCrnn {
    /// Build from weights the caller already holds — **no `std::fs` on this
    /// path at all.**
    ///
    /// `CraftCrnn::new()` reaches `ffai_models::load_dir`, which is `std::fs`
    /// against a filesystem a browser does not have, and then
    /// `VarBuilder::from_mmaped_safetensors`, which wants an mmap a browser
    /// does not have either. This is the constructor a wasm build uses, and
    /// the one an embedded target that ships weights in flash wants for the
    /// same reason.
    ///
    /// Eager, not lazy: the caller has already paid to get the bytes here, so
    /// there is nothing left to defer, and a load error surfaces at
    /// construction where it can be reported instead of on the first frame.
    pub fn from_bytes(det: DetStage, rec: RecStage, w: WeightBytes) -> Result<Self> {
        let models = build_models(det, rec, w)?;
        Ok(Self {
            models: {
                let cell = OnceLock::new();
                let _ = cell.set(Ok(models));
                cell
            },
            rec,
            det,
            source: Source::Bytes,
            // The routing stages are ONNX files read from disk, so a
            // from-bytes caller cannot have them. Left uninitialised: routing
            // is opt-in (`FFAI_ROUTE=1`) and a page that asks for it here gets
            // the router's own error rather than a wrong answer.
            router: OnceLock::new(),
        })
    }
}

/// The [`WeightBytes`] half of [`load_models`], sharing its construction so
/// the two paths cannot drift in what they build from the same tensors.
fn build_models(det: DetStage, rec: RecStage, w: WeightBytes) -> Result<Models> {
    let device = Device::Cpu;
    let vb = |bytes: Vec<u8>| {
        VarBuilder::from_buffered_safetensors(bytes, DType::F32, &device).map_err(image::candle_err)
    };
    let need = |what: &str| Error::Model(format!("from_bytes: `{what}` weights were not supplied"));

    let (craft, mobiledet) = match det {
        DetStage::Craft => (
            Some(Craft::new(vb(w.craft.ok_or_else(|| need("craft"))?)?).map_err(image::candle_err)?),
            None,
        ),
        DetStage::MobileDet => (
            None,
            Some(
                crate::mobiledet::MobileDet::new(vb(w.mobiledet.ok_or_else(|| need("mobiledet"))?)?)
                    .map_err(image::candle_err)?,
            ),
        ),
        DetStage::Composed => (
            Some(Craft::new(vb(w.craft.ok_or_else(|| need("craft"))?)?).map_err(image::candle_err)?),
            Some(
                crate::mobiledet::MobileDet::new(vb(w.mobiledet.ok_or_else(|| need("mobiledet"))?)?)
                    .map_err(image::candle_err)?,
            ),
        ),
    };

    let mut svtr = None;
    let (crnn, parseq) = match rec {
        RecStage::Crnn => (
            Some(
                Crnn::new_with_charset(
                    vb(w.crnn.ok_or_else(|| need("crnn"))?)?,
                    crate::crnn::charset_for(crate::crnn::RecLang::English, None)
                        .map_err(image::candle_err)?,
                )
                .map_err(image::candle_err)?,
            ),
            None,
        ),
        RecStage::Parseq => (
            None,
            Some(
                crate::parseq::Parseq::new(vb(w.parseq.ok_or_else(|| need("parseq"))?)?)
                    .map_err(image::candle_err)?,
            ),
        ),
        RecStage::Svtr => {
            let (bytes, charset_txt) = w.svtr.ok_or_else(|| need("svtr"))?;
            let charset = crate::svtr::charset_from_str(&charset_txt);
            // Head classes = charset + 1 blank, asserted at load rather than
            // trusted: an off-by-one shifts every decoded character (§8.168).
            // The bytes path gets the SAME assertion as the file path — a
            // constructor that skips the check is a lenient door.
            let m = crate::svtr::Svtr::new(vb(bytes)?, charset.len() + 1)
                .map_err(image::candle_err)?;
            svtr = Some((m, charset));
            (None, None)
        }
    };
    Ok(Models { craft, mobiledet, crnn, parseq, svtr, device })
}

/// The manifests a [`Source`] sees, and where its weights resolve.
///
/// Disk manifests REPLACE compiled-in ones of the same name, so a repository
/// checkout (or a caller's directory) still wins — which is what lets a model
/// be re-converted and re-pinned without a release. Offline resolution uses
/// only the compiled-in manifests: its point is that the checksums a job runs
/// against are the ones this release was gated on.
fn manifests_for(source: &Source) -> Result<(Vec<ffai_models::ModelManifest>, String)> {
    let mut manifests = crate::manifests::embedded()?;
    let overlay = |manifests: &mut Vec<ffai_models::ModelManifest>, dir: &Path| -> Result<()> {
        for m in ffai_models::load_dir(dir)? {
            manifests.retain(|e| e.name != m.name);
            manifests.push(m);
        }
        Ok(())
    };
    let described = match source {
        Source::Default => {
            let dir = Path::new("models");
            if dir.is_dir() {
                overlay(&mut manifests, dir)?;
                format!("{} and the manifests compiled into ffai-carmenta", dir.display())
            } else {
                "the manifests compiled into ffai-carmenta".to_string()
            }
        }
        Source::ManifestDir(dir) => {
            overlay(&mut manifests, dir)?;
            format!("{} and the manifests compiled into ffai-carmenta", dir.display())
        }
        Source::Offline(_) => "the manifests compiled into ffai-carmenta".to_string(),
        Source::Bytes => {
            return Err(Error::Model(
                "engine was built from bytes and has no manifest source to load from".into(),
            ));
        }
    };
    Ok((manifests, described))
}

fn load_models(source: &Source, rec: RecStage, det: DetStage) -> Result<Models> {
    let device = Device::Cpu;
    let (manifests, searched) = manifests_for(source)?;
    let find = |name: &str| -> Result<Resolver<'_>> {
        manifests
            .iter()
            .find(|m| m.name == name)
            .map(|m| Resolver { manifest: m, source })
            .ok_or_else(|| Error::Model(format!("no model manifest named `{name}` in {searched}")))
    };
    #[allow(unsafe_code)]
    let load_vb = |file: std::path::PathBuf| {
        unsafe { VarBuilder::from_mmaped_safetensors(&[file], DType::F32, &device) }
            .map_err(image::candle_err)
    };
    let (craft, mobiledet) = match det {
        DetStage::Craft => {
            let f = find("craft-mlt")?.fetch(&["craft.safetensors"])?;
            let m = Craft::new(load_vb(f.file("craft.safetensors")?.to_path_buf())?)
                .map_err(image::candle_err)?;
            (Some(m), None)
        }
        DetStage::MobileDet => {
            let f = find("ppocrv5-mobile-det")?.fetch(&["det-fused.safetensors"])?;
            let m = crate::mobiledet::MobileDet::new(load_vb(
                f.file("det-fused.safetensors")?.to_path_buf(),
            )?)
            .map_err(image::candle_err)?;
            (None, Some(m))
        }
        DetStage::Composed => {
            let cf = find("craft-mlt")?.fetch(&["craft.safetensors"])?;
            let c = Craft::new(load_vb(cf.file("craft.safetensors")?.to_path_buf())?)
                .map_err(image::candle_err)?;
            let df = find("ppocrv5-mobile-det")?.fetch(&["det-fused.safetensors"])?;
            let d = crate::mobiledet::MobileDet::new(load_vb(
                df.file("det-fused.safetensors")?.to_path_buf(),
            )?)
            .map_err(image::candle_err)?;
            (Some(c), Some(d))
        }
    };
    let mut svtr = None;
    let (crnn, parseq) = match rec {
        RecStage::Crnn => {
            // §8.143: `FFAI_REC_LANG=zh` swaps in `zh_sim_g2`, whose head is
            // 6 719 classes against English's 97 and whose charset covers the
            // same ASCII plus 6 614 CJK characters. Architecturally identical
            // otherwise, so the same code path runs both. English is the
            // default and remains the oracle.
            let lang = crate::crnn::RecLang::from_env();
            let f = find(lang.model_name())?.fetch(lang.runtime_files())?;
            let weights = f.file("crnn.safetensors")?.to_path_buf();
            let charset = crate::crnn::charset_for(lang, weights.parent())
                .map_err(image::candle_err)?;
            let m = Crnn::new_with_charset(load_vb(weights)?, charset)
                .map_err(image::candle_err)?;
            (Some(m), None)
        }
        RecStage::Parseq => {
            let f = find("parseq-tiny")?.fetch(&["parseq-tiny.safetensors"])?;
            let m = crate::parseq::Parseq::new(load_vb(f.file("parseq-tiny.safetensors")?.to_path_buf())?)
                .map_err(image::candle_err)?;
            (None, Some(m))
        }
        RecStage::Svtr => {
            let f = find("ppocrv5-mobile-rec")?.fetch(&["rec.safetensors", "charset.txt"])?;
            let weights = f.file("rec.safetensors")?.to_path_buf();
            let charset = crate::svtr::load_charset(f.file("charset.txt")?)
                .map_err(image::candle_err)?;
            // Head classes = charset + 1 blank. Asserted at load rather than
            // trusted: an off-by-one shifts every decoded character (§8.168).
            let m = crate::svtr::Svtr::new(load_vb(weights)?, charset.len() + 1)
                .map_err(image::candle_err)?;
            svtr = Some((m, charset));
            (None, None)
        }
    };
    Ok(Models { craft, mobiledet, crnn, parseq, svtr, device })
}

/// A manifest bound to the weight-resolution rule of its [`Source`].
struct Resolver<'a> {
    manifest: &'a ffai_models::ModelManifest,
    source: &'a Source,
}

impl Resolver<'_> {
    /// Resolve the files this loader will open, and only those, whichever the
    /// source: a deployment never has to ship, and a hosted repo never has to
    /// carry, files a manifest lists only for provenance (a training
    /// checkpoint, say). The cache path used to resolve every declared file,
    /// and the first download from the published PP-OCRv5 repo failed on
    /// `det.safetensors`, which no engine opens.
    fn fetch(&self, needed: &[&str]) -> Result<ffai_models::ResolvedModel> {
        match self.source {
            Source::Offline(root) => self.manifest.resolve_only_in(root, needed),
            _ => self.manifest.fetch_only(needed),
        }
    }
}

/// What [`CraftCrnn::detect_orientation`] decided, and the evidence for it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Orientation {
    /// Clockwise quarter turns to APPLY to the image to make it upright (0-3).
    pub turns: u8,
    /// Detected text area in boxes wider than tall (lines running across).
    pub horizontal_area: f32,
    /// Detected text area in boxes taller than wide (lines running down).
    pub vertical_area: f32,
    /// Mean recognition confidence of the sampled boxes at the chosen turn.
    pub chosen_confidence: f32,
    /// ...and at the other candidate on the same axis. The gap between the
    /// two is how sure the decision is.
    pub other_confidence: f32,
    /// Boxes sampled for the confidence comparison.
    pub sampled: usize,
}

/// How many of the largest boxes are read to decide which way up.
const ORIENT_SAMPLES: usize = 12;
/// Short side the page is decimated toward for the orientation axis vote.
const ORIENT_DET_SHORT: usize = 640;
/// A box counts toward an axis when its long side is this many times its
/// short side; near-square boxes (single glyphs, logos) vote for neither.
const ORIENT_ASPECT: f32 = 1.5;

fn crop(img: &ImageBuffer, x0: usize, y0: usize, x1: usize, y1: usize) -> ImageBuffer {
    let (w, h) = (img.width as usize, img.height as usize);
    let (x0, y0, x1, y1) = (x0.min(w), y0.min(h), x1.min(w), y1.min(h));
    let bpp = img.format.bytes_per_pixel();
    let (cw, ch) = (x1.saturating_sub(x0), y1.saturating_sub(y0));
    let mut data = Vec::with_capacity(cw * ch * bpp);
    for y in y0..y1 {
        data.extend_from_slice(&img.data[(y * w + x0) * bpp..(y * w + x1) * bpp]);
    }
    ImageBuffer { width: cw as u32, height: ch as u32, format: img.format, data }
}

impl CraftCrnn {
    /// Decide which clockwise quarter turn makes `img` upright.
    ///
    /// One detection pass decides the AXIS: text lines produce boxes wider
    /// than tall when they run across the image and taller than wide when they
    /// run down it. Then the largest boxes on that axis are read in both
    /// candidate turns, and the turn with the higher mean recognition
    /// confidence wins — an upside-down or mirrored-axis line reads with
    /// clearly lower confidence. About one detection pass plus two dozen
    /// small crop reads, against three or four full-page reads for trying
    /// every turn.
    ///
    /// A page with no detected text returns `turns: 0` and `sampled: 0`.
    pub fn detect_orientation(&self, img: &ImageBuffer) -> Result<Orientation> {
        // Decimation and the crops index the buffer by the size it claims.
        image::checked_pixels(img)?;
        let m = self.models()?;
        // The axis vote needs box SHAPES, not fine geometry: detect on a
        // decimated page (short side near ORIENT_DET_SHORT) and scale the
        // boxes back, so the crops read below still come from full-resolution
        // pixels.
        let short = img.width.min(img.height) as usize;
        let f = (short / ORIENT_DET_SHORT).max(1);
        let boxes: Vec<boxes::DetBox> = self
            .raw_boxes(m, &crate::orient::decimate(img, f))?
            .into_iter()
            .map(|b| boxes::DetBox { x0: b.x0 * f, y0: b.y0 * f, x1: b.x1 * f, y1: b.y1 * f, score: b.score })
            .collect();
        let (mut horizontal_area, mut vertical_area) = (0f32, 0f32);
        let mut across = Vec::new();
        let mut down = Vec::new();
        for b in boxes {
            let (bw, bh) = ((b.x1 - b.x0) as f32, (b.y1 - b.y0) as f32);
            if bw >= ORIENT_ASPECT * bh {
                horizontal_area += bw * bh;
                across.push(b);
            } else if bh >= ORIENT_ASPECT * bw {
                vertical_area += bw * bh;
                down.push(b);
            }
        }
        let (candidates, mut sample) = if vertical_area > horizontal_area {
            ([1u8, 3u8], down)
        } else {
            ([0u8, 2u8], across)
        };
        sample.sort_by_key(|b| std::cmp::Reverse((b.x1 - b.x0) * (b.y1 - b.y0)));
        sample.truncate(ORIENT_SAMPLES);
        if sample.is_empty() {
            return Ok(Orientation {
                turns: 0,
                horizontal_area,
                vertical_area,
                chosen_confidence: 0.0,
                other_confidence: 0.0,
                sampled: 0,
            });
        }
        let mean_at = |turns: u8| -> Result<f32> {
            use crate::par::prelude::*;
            // The crops are independent reads: fan them across cores, the way
            // `recognize` fans out lines.
            let confs = sample
                .par_iter()
                .map(|b| {
                    let c = crate::orient::rotate(&crop(img, b.x0, b.y0, b.x1, b.y1), turns);
                    read_confidence(m, self.rec, &c).map(|c| c.unwrap_or(0.0))
                })
                .collect::<Result<Vec<f32>>>()?;
            Ok(confs.iter().sum::<f32>() / sample.len() as f32)
        };
        let (a, b) = (mean_at(candidates[0])?, mean_at(candidates[1])?);
        let (turns, chosen_confidence, other_confidence) =
            if b > a { (candidates[1], b, a) } else { (candidates[0], a, b) };
        Ok(Orientation {
            turns,
            horizontal_area,
            vertical_area,
            chosen_confidence,
            other_confidence,
            sampled: sample.len(),
        })
    }

    /// Detection boxes in image coordinates, before any line grouping,
    /// splitting or reading-order logic — the raw geometry the axis vote needs.
    fn raw_boxes(&self, m: &Models, img: &ImageBuffer) -> Result<Vec<boxes::DetBox>> {
        match self.det {
            DetStage::MobileDet | DetStage::Composed => {
                let (input, sx, sy) = image::mobiledet_input(img, mobiledet_min_side(), &m.device)?;
                let det = m.mobiledet.as_ref().expect("mobiledet loaded for a mobile-det stage");
                let prob = det.forward(&input).map_err(image::candle_err)?;
                let (_, _, ph, pw) = image::ok(prob.dims4())?;
                let flat = image::ok(prob.flatten_all()?.to_vec1::<f32>())?;
                Ok(crate::mobiledet::boxes_from_probability(
                    &flat,
                    pw,
                    ph,
                    sx,
                    sy,
                    crate::mobiledet::UNCLIP_LINE,
                ))
            }
            DetStage::Craft => {
                let (input, scale) = image::craft_input_color(img, &m.device)?;
                let craft = m.craft.as_ref().expect("craft loaded for DetStage::Craft");
                let maps = craft.forward(&input).map_err(image::candle_err)?;
                let (mh, mw, _) = image::ok(maps.dims3())?;
                let flat = image::ok(maps.flatten_all()?.to_vec1::<f32>())?;
                let region: Vec<f32> = flat.iter().step_by(2).copied().collect();
                let affinity: Vec<f32> = flat.iter().skip(1).step_by(2).copied().collect();
                let k = 2.0 / scale;
                let to = |v: usize| (v as f32 * k).round() as usize;
                Ok(boxes::extract_boxes(&region, &affinity, mw, mh)
                    .into_iter()
                    .map(|b| boxes::DetBox {
                        x0: to(b.x0),
                        y0: to(b.y0),
                        x1: to(b.x1),
                        y1: to(b.y1),
                        score: b.score,
                    })
                    .collect())
            }
        }
    }
}

/// Mean recognition confidence of a whole crop, read as one line by this
/// engine's recognizer. `None` when nothing was read or the crop is degenerate.
fn read_confidence(m: &Models, rec: RecStage, img: &ImageBuffer) -> Result<Option<f32>> {
    let (w, h) = (img.width as usize, img.height as usize);
    if w < 2 || h < 2 {
        return Ok(None);
    }
    match rec {
        RecStage::Svtr => {
            let (svtr, charset) = m.svtr.as_ref().expect("svtr loaded for RecStage::Svtr");
            let Ok(x) = crate::svtr::svtr_input(img, 0, 0, w, h, &m.device) else {
                return Ok(None);
            };
            let probs = svtr.forward(&x).map_err(image::candle_err)?;
            Ok(crate::svtr::ctc_greedy(&probs, charset).map_err(image::candle_err)?.1)
        }
        RecStage::Crnn => {
            let crnn = m.crnn.as_ref().expect("crnn loaded for RecStage::Crnn");
            let gray = image::to_gray_f32(img)?;
            let Ok(x) = image::crnn_input(&gray, w, h, 0, 0, w, h, &m.device) else {
                return Ok(None);
            };
            let logits = crnn.forward(&x).map_err(image::candle_err)?;
            Ok(crnn.decode(&logits).map_err(image::candle_err)?.1)
        }
        RecStage::Parseq => {
            let parseq = m.parseq.as_ref().expect("parseq loaded for RecStage::Parseq");
            let gray = image::to_gray_f32(img)?;
            let x = crate::parseq::parseq_input(&gray, w, h, &m.device).map_err(image::candle_err)?;
            Ok(parseq.recognize(&x).map_err(image::candle_err)?.1)
        }
    }
}

impl OcrEngine for CraftCrnn {
    fn info(&self) -> EngineInfo {
        let (name, description) = match (self.det, self.rec) {
            (DetStage::Craft, RecStage::Crnn) => (
                "craft-crnn",
                "CRAFT detection + english_g2 CRNN recognition (EasyOCR lineage), pure Rust on candle",
            ),
            (DetStage::MobileDet, RecStage::Svtr) => (
                "mobiledet-svtr",
                "PP-OCRv5 mobile det + PP-OCRv5 mobile rec (SVTR) — the matched pair, pure Rust on candle",
            ),
            (_, RecStage::Svtr) => (
                "svtr",
                "PP-OCRv5 mobile rec (SVTR) recognition",
            ),
            (DetStage::Craft, RecStage::Parseq) => (
                "craft-parseq",
                "CRAFT detection + PARSeq-tiny recognition (word-level AR decoder), pure Rust on candle",
            ),
            (DetStage::MobileDet, RecStage::Crnn) => (
                "mobiledet-crnn",
                "PP-OCRv5 mobile-det (DBNet/PP-LCNetV3) + english_g2 CRNN, pure Rust on candle",
            ),
            (DetStage::MobileDet, RecStage::Parseq) => (
                "mobiledet-parseq",
                "PP-OCRv5 mobile-det (DBNet/PP-LCNetV3) + PARSeq-tiny, pure Rust on candle",
            ),
            (DetStage::Composed, RecStage::Crnn) => (
                "composed-crnn",
                "DBNet line grouping over CRAFT word boxes + english_g2 CRNN (both detectors)",
            ),
            (DetStage::Composed, RecStage::Parseq) => (
                "composed-parseq",
                "DBNet line grouping over CRAFT word boxes + PARSeq-tiny (both detectors)",
            ),
        };
        EngineInfo {
            name: name.into(),
            task: Task::Ocr,
            status: EngineStatus::Experimental,
            description: description.into(),
        }
    }

    fn recognize(&self, img: &ImageBuffer, opts: &OcrOptions) -> Result<OcrOutput> {
        // Before anything reads a pixel: rule removal, the content class and
        // the detector input all index the buffer by the size it claims.
        image::checked_pixels(img)?;
        // Orientation first: rule removal and everything after it assume the
        // lines run across the image. The inner call reads the upright page;
        // its boxes are mapped back so the caller's coordinates never change
        // meaning underneath them.
        if opts.auto_orient {
            let inner = OcrOptions { auto_orient: false, ..opts.clone() };
            // Read the page as given FIRST, and decide orientation only when
            // that read is unconvincing. PdfCraft measured the unconditional
            // decision at 2.2-2.3x the time of every page, upright ones
            // included (the decision is a detection pass plus two dozen crop
            // reads, and an upright page was then read in full anyway), while
            // the page's own confidence already separates the cases: upright
            // pages 0.967-0.997 (0.806 for a page of capitals), pages turned
            // 90 / 180 / 270 degrees 0.000 / 0.474 / 0.267, a blank page none.
            let first = self.recognize(img, &inner)?;
            if page_confidence(&first).is_some_and(|c| c >= ORIENT_TRUST_ABOVE) {
                return Ok(first);
            }
            let o = self.detect_orientation(img)?;
            if o.turns == 0 {
                return Ok(first);
            }
            let upright = crate::orient::rotate(img, o.turns);
            let mut out = self.recognize(&upright, &inner)?;
            // The decision samples two dozen crops; the two full reads are the
            // better witness. A low-confidence upright page the sample misjudged
            // keeps its own read. (`None`, no text, orders below any `Some`.)
            if page_confidence(&out) <= page_confidence(&first) {
                return Ok(first);
            }
            out.turns = o.turns;
            let (w, h) = (img.width as f32, img.height as f32);
            for line in out.blocks.iter_mut().flat_map(|b| b.lines.iter_mut()) {
                if let Some(b) = line.bbox {
                    line.bbox = Some(crate::orient::unrotate_box(b, o.turns, w, h));
                }
                for word in &mut line.words {
                    if let Some(b) = word.bbox {
                        word.bbox = Some(crate::orient::unrotate_box(b, o.turns, w, h));
                    }
                }
            }
            for block in &mut out.blocks {
                if let Some(b) = block.bbox {
                    block.bbox = Some(crate::orient::unrotate_box(b, o.turns, w, h));
                }
            }
            return Ok(out);
        }
        if opts.deskew && self.det != DetStage::MobileDet {
            return Err(Error::Other(
                "deskew is measured from the mobile detector's text regions; use a mobiledet-* \
                 engine"
                    .into(),
            ));
        }
        let m = self.models()?;
        // The caller's image, before rule removal: a page found skewed is
        // straightened from THIS and read again from the top.
        let caller_img = img;

        // Form rules come out BEFORE detection as well as recognition: a rule
        // joins the boxes DBNet draws, and the crop the recognizer reads is cut
        // from the same pixels. Boxes are unaffected in coordinates — the image
        // keeps its size.
        let cleaned;
        let img = if opts.remove_rules {
            let params = crate::rules::RuleParams::for_width(img.width as usize);
            cleaned = crate::rules::remove_horizontal_rules(img, params).0;
            &cleaned
        } else {
            img
        };

        // Charset constraint (`OcrOptions::charset`): one allow-mask per call,
        // over the recognizer's own classes. An engine that cannot honour it
        // refuses — reading freely while the caller believes the output is
        // constrained is the failure this option exists to prevent.
        let mask: Option<Vec<bool>> = match (opts.charset.as_deref(), self.rec) {
            (None, _) => None,
            (Some(_), RecStage::Parseq) => {
                return Err(Error::Other(
                    "charset constraint is not supported by the PARSeq recognizer (its \
                     autoregressive decoder is not masked); use a CRNN or SVTR engine"
                        .into(),
                ));
            }
            (Some(_), _) if crate::route::enabled() => {
                return Err(Error::Other(
                    "charset constraint cannot be combined with region routing (FFAI_ROUTE): \
                     routed regions are rendered by other models"
                        .into(),
                ));
            }
            (Some(cs), RecStage::Crnn) => Some(
                m.crnn
                    .as_ref()
                    .expect("crnn loaded for RecStage::Crnn")
                    .class_mask(cs)
                    .map_err(image::candle_err)?,
            ),
            (Some(cs), RecStage::Svtr) => {
                let (_, charset) = m.svtr.as_ref().expect("svtr loaded for RecStage::Svtr");
                Some(crate::svtr::class_mask(charset, cs).map_err(image::candle_err)?)
            }
        };
        let crnn_decode = |crnn: &Crnn, logits: &candle_core::Tensor| match &mask {
            Some(mk) => crnn.decode_masked(logits, mk),
            None => crnn.decode(logits),
        };

        let (w, h) = (img.width as usize, img.height as usize);

        // --psm-7 analog: the caller vouches the image is ONE text line
        // (LIVE dirty bands with known single-line geometry). Detection is
        // skipped entirely — the CRNN reads the whole frame as a line crop.
        // Falls through to the full path for the word-level (parseq) stage,
        // which needs the maps for word splitting.
        if opts.single_line && self.rec == RecStage::Crnn {
            let gray = crate::profile::timed(|p| &p.det_pre, || image::to_gray_f32(img))?;
            let crnn = m.crnn.as_ref().expect("crnn loaded for RecStage::Crnn");
            // Ink-extent x-trim: CRNN cost is linear in strip WIDTH (the
            // LSTM walks the columns), and a full-width band is mostly
            // margin. The extent is measured on the CURRENT pixels (column
            // deviation from the strip's median background), never on cached
            // geometry — cached extents clip text that just grew longer.
            let (x0, x1) = if std::env::var("FFAI_NO_TRIM").is_ok() {
                (0, w)
            } else {
                image::ink_extent(&gray, w, h)
            };
            let crop = crate::profile::timed(|p| &p.rec_pre, || {
                image::crnn_input(&gray, w, h, x0, 0, x1, h, &m.device)
            })?;
            let logits = crate::profile::timed(|p| &p.rec_fwd, || crnn.forward(&crop))
                .map_err(image::candle_err)?;
            let (text, confidence) =
                crate::profile::timed(|p| &p.decode, || crnn_decode(crnn, &logits))
                    .map_err(image::candle_err)?;
            let mut lines = Vec::new();
            if !text.is_empty() {
                lines.push(OcrLine {
                    text,
                    words: Vec::new(),
                    bbox: Some(BoundingBox { x: 0.0, y: 0.0, width: w as f32, height: h as f32 }),
                    confidence,
                });
            }
            return Ok(OcrOutput { blocks: vec![OcrBlock { lines, bbox: None }], skew_degrees: None, turns: 0 });
        }

        // ---- detect ----
        // Only the PARSeq arm asks, to choose its word splitter.
        let content_kind =
            (self.rec == RecStage::Parseq).then(|| crate::content::classify(img));
        let gray = crate::profile::timed(|p| &p.det_pre, || image::to_gray_f32(img))?;
        // `scale` is carried so the crop stage can map detector coordinates
        // back to image pixels via `to_img` below; mobile-det already emits
        // image coordinates, which is why its scale is the identity 2.0.
        // Set by the mobile-det arm when `opts.deskew` asks for it.
        let mut skew: Option<f32> = None;
        let (lines, region, affinity, mw, scale) = match self.det {
            DetStage::Craft => {
                // Detection sees COLOR (chroma contrast is real signal on
                // photographs); recognition crops stay grayscale (both rec
                // lineages take gray, and their gates were earned on it).
                let (input, scale) = crate::profile::timed(|p| &p.det_pre, || {
                    image::craft_input_color(img, &m.device)
                })?;
                let craft = m.craft.as_ref().expect("craft loaded for DetStage::Craft");
                let maps = crate::profile::timed(|p| &p.det_fwd, || craft.forward(&input))
                    .map_err(image::candle_err)?;
                crate::profile::timed(
                    |p| &p.boxes,
                    || -> Result<_> {
                        let (mh, mw, _) = image::ok(maps.dims3())?;
                        let flat = image::ok(maps.flatten_all()?.to_vec1::<f32>())?;
                        // maps are (h, w, 2) interleaved: region even, affinity odd.
                        let region: Vec<f32> = flat.iter().step_by(2).copied().collect();
                        let affinity: Vec<f32> = flat.iter().skip(1).step_by(2).copied().collect();
                        let word_boxes = boxes::extract_boxes(&region, &affinity, mw, mh);
                        Ok((
                            boxes::order_reading(boxes::group_lines(word_boxes), mw),
                            region, affinity, mw, scale,
                        ))
                    },
                )?
            }
            DetStage::MobileDet => {
                let (input, sx, sy) = crate::profile::timed(|p| &p.det_pre, || {
                    image::mobiledet_input(img, mobiledet_min_side(), &m.device)
                })?;
                let det = m.mobiledet.as_ref().expect("mobiledet loaded for DetStage::MobileDet");
                let prob = crate::profile::timed(|p| &p.det_fwd, || det.forward(&input))
                    .map_err(image::candle_err)?;
                crate::profile::timed(
                    |p| &p.boxes,
                    || -> Result<_> {
                        let (_, _, ph, pw) = image::ok(prob.dims4())?;
                        let flat = image::ok(prob.flatten_all()?.to_vec1::<f32>())?;
                        // Unclip is a property of the RECOGNIZER's crop, not
                        // of the detector — see `UNCLIP_LINE` / `UNCLIP_WORD`.
                        let unclip = match self.rec {
                            // SVTR is a LINE recognizer like CRNN, so it takes
                            // the line unclip. Holding this constant is also
                            // what keeps the A/B honest: detection identical,
                            // only the recognizer differs.
                            RecStage::Crnn | RecStage::Svtr => crate::mobiledet::UNCLIP_LINE,
                            RecStage::Parseq => crate::mobiledet::UNCLIP_WORD,
                        };
                        // FFAI_DUMP_PROB writes the raw text-probability map so
                        // a probe can ask whether it separates figures better
                        // than "absence of boxes" does. Boxes are thresholded
                        // FROM this map, so the marginal information is exactly
                        // what a continuous value adds over a binary one — and
                        // ink alone was refuted at 1.8x on both axes (§8.71).
                        if let Ok(dir) = std::env::var("FFAI_DUMP_PROB") {
                            let tag = std::env::var("FFAI_TRACE_TAG").unwrap_or_default();
                            let _ = std::fs::create_dir_all(&dir);
                            let mut out = format!("{pw} {ph}
");
                            for v in &flat {
                                out.push_str(&format!("{v:.3} "));
                            }
                            let _ = std::fs::write(format!("{dir}/{tag}.prob"), out);
                        }
                        if opts.deskew {
                            skew = crate::mobiledet::skew_degrees(&flat, pw, ph, sx, sy);
                        }
                        let mut b = crate::mobiledet::boxes_from_probability(
                            &flat, pw, ph, sx, sy, unclip,
                        );
                        // DBNet emits text LINES, so there is nothing to group
                        // — each region IS a line. Sorting is still needed:
                        // the component walk returns raster order, and reading
                        // order is what the output contract promises.
                        b.sort_by_key(|r| (r.y0, r.x0));
                        // §53: word fragments on large-font pages merge back
                        // into lines BEFORE the corridor splitter, so a rare
                        // gutter-jumping merge is re-split by the guard below.
                        // ON by default (`FFAI_WORD_MERGE=0` disables); the
                        // merged crop is what recognition then reads, as one
                        // line.
                        let b = boxes::merge_word_fragments(b);
                        // §8.88: split any box carrying a white corridor wide
                        // enough to be a column gutter, read from the SOURCE
                        // PIXELS. The probability map cannot arbitrate this —
                        // it reads 1.000 at the very gutter that was bridged,
                        // and that hallucination is the defect.
                        let mut b = boxes::split_at_white_corridor(b, &gray, w, h);
                        // §43: vertical CJK columns into upright glyph cells.
                        // ON by default (aspect 4.0); `FFAI_VSPLIT_ASPECT=0`
                        // disables. See `split_vertical_columns`.
                        b = boxes::split_vertical_columns(b);
                        if std::env::var("FFAI_DET_DEBUG").is_ok() {
                            eprintln!(
                                "mobiledet: {} boxes; image {w}x{h} -> map {pw}x{ph} (sx {sx:.3} sy {sy:.3})",
                                b.len()
                            );
                            for r in &b {
                                eprintln!(
                                    "   [{},{},{},{}] {}x{} score {:.3}",
                                    r.x0, r.y0, r.x1, r.y1, r.x1 - r.x0, r.y1 - r.y0, r.score
                                );
                            }
                        }
                        let lines: Vec<Vec<boxes::DetBox>> =
                            b.into_iter().map(|r| vec![r]).collect();
                        Ok((boxes::order_reading(lines, w), Vec::new(), Vec::new(), 0, 2.0))
                    },
                )?
            }
            DetStage::Composed => {
                // Both detectors. CRAFT's components are the word boxes; DBNet's
                // regions decide which words share a line. Everything downstream
                // therefore sees CRAFT geometry in image coordinates, which is
                // why the scale is the identity 2.0.
                let (cinput, cscale) = crate::profile::timed(|p| &p.det_pre, || {
                    image::craft_input_color(img, &m.device)
                })?;
                let craft = m.craft.as_ref().expect("craft loaded for DetStage::Composed");
                let det = m.mobiledet.as_ref().expect("mobiledet loaded for DetStage::Composed");
                let maps = crate::profile::timed(|p| &p.det_fwd, || craft.forward(&cinput))
                    .map_err(image::candle_err)?;
                let (dinput, sx, sy) = crate::profile::timed(|p| &p.det_pre, || {
                    image::mobiledet_input(img, mobiledet_min_side(), &m.device)
                })?;
                let prob = crate::profile::timed(|p| &p.det_fwd, || det.forward(&dinput))
                    .map_err(image::candle_err)?;
                crate::profile::timed(
                    |p| &p.boxes,
                    || -> Result<_> {
                        let (mh, mwid, _) = image::ok(maps.dims3())?;
                        let flat = image::ok(maps.flatten_all()?.to_vec1::<f32>())?;
                        let region: Vec<f32> = flat.iter().step_by(2).copied().collect();
                        let affinity: Vec<f32> = flat.iter().skip(1).step_by(2).copied().collect();
                        let k = 2.0 / cscale;
                        let words: Vec<boxes::DetBox> =
                            boxes::extract_boxes(&region, &affinity, mwid, mh)
                                .into_iter()
                                .map(|b| boxes::DetBox {
                                    x0: (b.x0 as f32 * k).round() as usize,
                                    y0: (b.y0 as f32 * k).round() as usize,
                                    x1: (b.x1 as f32 * k).round() as usize,
                                    y1: (b.y1 as f32 * k).round() as usize,
                                    score: b.score,
                                })
                                .collect();

                        let (_, _, ph, pw) = image::ok(prob.dims4())?;
                        let pflat = image::ok(prob.flatten_all()?.to_vec1::<f32>())?;
                        let regions = crate::mobiledet::boxes_from_probability(
                            &pflat, pw, ph, sx, sy, crate::mobiledet::UNCLIP_LINE,
                        );

                        // A word joins the region containing its centre. Words
                        // landing in no region are NOT dropped — they fall back
                        // to `group_lines`, so composing can change grouping but
                        // can never lose text.
                        let mut groups: Vec<Vec<boxes::DetBox>> = vec![Vec::new(); regions.len()];
                        let mut orphans = Vec::new();
                        for wb in words {
                            let cx = (wb.x0 + wb.x1) / 2;
                            let cy = (wb.y0 + wb.y1) / 2;
                            match regions
                                .iter()
                                .position(|r| cx >= r.x0 && cx < r.x1 && cy >= r.y0 && cy < r.y1)
                            {
                                Some(i) => groups[i].push(wb),
                                None => orphans.push(wb),
                            }
                        }
                        let mut lines: Vec<Vec<boxes::DetBox>> = groups
                            .into_iter()
                            .filter(|g| !g.is_empty())
                            .map(|mut g| {
                                g.sort_by_key(|b| b.x0);
                                g
                            })
                            .collect();
                        lines.extend(boxes::group_lines(orphans));
                        lines.sort_by_key(|l| boxes::line_bbox(l).y0);
                        Ok((lines, region, affinity, mwid, 2.0))
                    },
                )?
            }
        };

        // ---- recognize, line by line, ACROSS CORES ----
        // Lines are independent; recognition was the serial half of the
        // frame after detection banding. Models hold only candle tensors
        // (Send+Sync), so rayon fans lines out with zero locking; profile
        // stages accumulate atomically.
        // Map coords are at (input/2); input coords are original * scale.
        use crate::par::prelude::*;
        let to_img = |v: usize| (v as f32 * 2.0 / scale).round();
        // Mobile-det gives one line box per region rather than per-word
        // components, so the photographic per-word path has nothing to iterate;
        // the ink-gap splitter supplies word boundaries inside each line.
        let det_is_line_level = self.det == DetStage::MobileDet;
        // A page found skewed is straightened and read again from the top,
        // its boxes mapped back onto the caller's image. Only skewed pages pay
        // the second detection pass; a square one carries on with these boxes.
        if let Some(deg) = skew.filter(|d| d.abs() >= crate::deskew::MIN_DEGREES) {
            return self.recognize_straightened(caller_img, opts, deg);
        }
        // Parallel across lines ONLY when there are enough to amortize the
        // pool contention with candle's internal rayon: measured, a 1-line
        // band strip pays 177 ms/line under par_iter vs 82 ms serial, while
        // a 7-line frame wins 2.07s -> 1.65s. Threshold 3 splits the cases.
        let recognize_line = |line: &Vec<boxes::DetBox>| -> Result<Option<OcrLine>> {
                let lb = boxes::line_bbox(line);
                let line_h = to_img(lb.y1) - to_img(lb.y0);
                // CRAFT's boxes hug character cores and need padding; DBNet's
                // arrive ALREADY unclipped, and the two expansions compound
                // badly. DB's offset is `area * 1.5 / perimeter`, which on a
                // wide line is enormous vertically: a 1900x90 line grows 64 px
                // on every side — 72 % of its own height — before the crop pad
                // adds another 35 %. Padding a second time hands the recognizer
                // mostly background and the neighbouring lines.
                let (pad_x, pad_y) = match self.det {
                    // Composed crops CRAFT's word boxes, so it inherits CRAFT's
                    // pads — the detector that produced the geometry is the one
                    // whose padding was tuned for it.
                    DetStage::Craft | DetStage::Composed => (PAD_X, PAD_Y),
                    DetStage::MobileDet => mobiledet_pads(),
                };
                let (px, py) = (line_h * pad_x, line_h * pad_y);
                let x0 = (to_img(lb.x0) - px).max(0.0) as usize;
                let y0 = (to_img(lb.y0) - py).max(0.0) as usize;
                let x1 = (to_img(lb.x1) + px) as usize;
                let y1 = (to_img(lb.y1) + py) as usize;

                // Word geometry, where the recognizer can give it (SVTR).
                let mut words: Vec<ffai_core::types::OcrWord> = Vec::new();
                let (text, confidence) = match self.rec {
                    RecStage::Svtr => {
                        let (svtr, charset) =
                            m.svtr.as_ref().expect("svtr loaded for RecStage::Svtr");
                        let crop = match crate::profile::timed(|p| &p.rec_pre, || {
                            crate::svtr::svtr_input(img, x0, y0, x1, y1, &m.device)
                        }) {
                            Ok(c) => c,
                            Err(_) => return Ok(None),
                        };
                        // Logits, not probabilities: the decoder takes the
                        // softmax of the steps it keeps.
                        let logits = crate::profile::timed(|p| &p.rec_fwd, || svtr.logits(&crop))
                            .map_err(image::candle_err)?;
                        let (mut text, conf, emits, steps) = crate::profile::timed(|p| &p.decode, || {
                            crate::svtr::ctc_greedy_logits(&logits, charset, mask.as_deref())
                        })
                        .map_err(image::candle_err)?;
                        // SVTR's multilingual charset can put a full-width
                        // `０` or `，` into a Latin line; see `fold`.
                        crate::fold::apply(&mut text);
                        // The crop exactly as `svtr_input` clamped it.
                        let crop = (x0, y0, x1.min(w), y1.min(h));
                        words = crate::words::boxes(&emits, steps, &gray, w, crop, crate::fold::apply);
                        (text, conf)
                    }
                    RecStage::Crnn => {
                        let crnn = m.crnn.as_ref().expect("crnn loaded for RecStage::Crnn");
                        let crop = match crate::profile::timed(|p| &p.rec_pre, || {
                            image::crnn_input(&gray, w, h, x0, y0, x1, y1, &m.device)
                        }) {
                            Ok(c) => c,
                            Err(_) => return Ok(None), // degenerate box: skip, not fail
                        };
                        let logits = crate::profile::timed(|p| &p.rec_fwd, || crnn.forward(&crop))
                            .map_err(image::candle_err)?;
                        crate::profile::timed(|p| &p.decode, || crnn_decode(crnn, &logits))
                            .map_err(image::candle_err)?
                    }
                    RecStage::Parseq => {
                        // Word-level: recognize each split box, join with spaces.
                        let parseq = m.parseq.as_ref().expect("parseq loaded for RecStage::Parseq");
                        let mut words = Vec::new();
                        let mut confs = Vec::new();
                        // WORD BOXES COME FROM CRAFT DIRECTLY.
                        //
                        // The ink-gap splitter used to re-derive word
                        // boundaries from the line's pixels, and it is the
                        // measured reason parseq read 33.4% in-pipeline
                        // while reading 1.5% on true crops. The census says
                        // the re-derivation was never needed: 1230 CRAFT
                        // boxes against 1027 ground-truth words on the CORD
                        // holdout — CRAFT's connected components ARE words.
                        // FFAI_PARSEQ_SPLIT=1 restores the old path for A/B.
                        // DISPATCH (mission plan §4). A measured, TWO-SIDED
                        // sign-flip: the ink-gap splitter is 4.5x better on
                        // rendered text (0.149 % vs 0.673 %) and 1.6x worse
                        // on photographs (34.16 % vs 21.70 %). Clean rendered
                        // gaps suit a projection; camera noise, tilt and
                        // variable spacing suit CRAFT's learned affinity.
                        // Neither wins everywhere, so the strategy is chosen
                        // per image — see `content` for the signal and its
                        // empty-band margin.
                        let word_ranges: Vec<(usize, usize, usize, usize)> = match (det_is_line_level, content_kind) {
                            // Rendered text takes the ink-gap projection, and
                            // so does ANY line-level detector: DBNet hands us
                            // one box per line, so there are no per-word
                            // components to iterate and the gaps are all we
                            // have to go on.
                            (_, Some(crate::content::ContentKind::Rendered)) | (true, _) => {
                                let lb_map = boxes::line_bbox(line);
                                let bh = (to_img(lb_map.y1) - to_img(lb_map.y0)).max(1.0);
                                let sy0 = (to_img(lb_map.y0) - bh * 0.12).max(0.0) as usize;
                                let sy1 = ((to_img(lb_map.y1) + bh * 0.12) as usize).min(h);
                                let sx0 = (to_img(lb_map.x0) - bh * 0.5).max(0.0) as usize;
                                let sx1 = ((to_img(lb_map.x1) + bh * 0.5) as usize).min(w);
                                image::split_ink_words(&gray, w, sy0, sy1, sx0, sx1)
                                    .into_iter()
                                    .map(|(a, b)| (a, sy0, b, sy1))
                                    .collect()
                            }
                            // PER-WORD geometry, expanded by the MEASURED
                            // bias. Matched against CORD's ground-truth word
                            // quads our boxes run 0.69x their height and
                            // 0.82x their width, shifted +0.17/+0.18 — and
                            // reading the same words from our boxes instead
                            // of theirs costs PARSeq 1.30 % -> 17.41 % CER.
                            //
                            // The expansion happens HERE, at crop time, and
                            // NOT in `extract_boxes`: widening the detector's
                            // boxes changes line GROUPING, and that cascade
                            // measured far worse than the crop win (CORD
                            // 21.70 -> 32.5 %). Tight boxes for structure,
                            // expanded boxes for reading.
                            (false, _) => line
                                .iter()
                                .map(|b| {
                                    let (bx0, by0) = (to_img(b.x0), to_img(b.y0));
                                    let (bx1, by1) = (to_img(b.x1), to_img(b.y1));
                                    let bh = (by1 - by0).max(1.0);
                                    (
                                        (bx0 - bh * 0.27).max(0.0) as usize,
                                        (by0 - bh * 0.24).max(0.0) as usize,
                                        ((bx1 + bh * 0.20) as usize).min(w),
                                        ((by1 + bh * 0.21) as usize).min(h),
                                    )
                                })
                                .collect(),
                        };
                        let lb_map = boxes::line_bbox(line);
                        let bh_img = (to_img(lb_map.y1) - to_img(lb_map.y0)).max(1.0);
                        // Word-crop pads, fractions of line height. Swept on
                        // CORD's TRAIN split and left at their synthetic-render
                        // values, which measured optimal on photographs too;
                        // FFAI_PARSEQ_PAD_X/_Y keep the sweep repeatable.
                        let (pad_x, pad_y) = crate::parseq_pads();
                        let ly0 = (to_img(lb_map.y0) - bh_img * pad_y).max(0.0) as usize;
                        let ly1 = ((to_img(lb_map.y1) + bh_img * pad_y) as usize).min(h);
                        let _ = (&region, &affinity, mw);
                        let _ = (ly0, ly1);
                        for &(wx0, wy0, wx1, wy1) in &word_ranges {
                            let pad = (bh_img * pad_x) as usize;
                            let bx0 = wx0.saturating_sub(pad);
                            let by0 = wy0.saturating_sub((bh_img * pad_y * 0.0) as usize);
                            let bx1 = (wx1 + pad).min(w);
                            let by1 = wy1.min(h);
                            if bx1 <= bx0 + 1 || by1 <= by0 + 1 {
                                continue;
                            }
                            let (cw, ch) = (bx1 - bx0, by1 - by0);
                            let mut crop = vec![0f32; cw * ch];
                            for y in 0..ch {
                                crop[y * cw..(y + 1) * cw]
                                    .copy_from_slice(&gray[(by0 + y) * w + bx0..(by0 + y) * w + bx1]);
                            }
                            if let Ok(dir) = std::env::var("FFAI_DUMP_CROPS") {
                                dump_crop(&crop, cw, ch, &dir);
                            }
                            let x = crate::profile::timed(|p| &p.rec_pre, || {
                                crate::parseq::parseq_input(&crop, cw, ch, &m.device)
                            })
                            .map_err(image::candle_err)?;
                            let (wtext, wconf) =
                                crate::profile::timed(|p| &p.rec_fwd, || parseq.recognize(&x))
                                    .map_err(image::candle_err)?;
                            if !wtext.is_empty() {
                                words.push(wtext);
                                if let Some(c) = wconf {
                                    confs.push(c);
                                }
                            }
                        }
                        let conf = if confs.is_empty() {
                            None
                        } else {
                            Some(confs.iter().sum::<f32>() / confs.len() as f32)
                        };
                        (words.join(" "), conf)
                    }
                };
                if text.is_empty() {
                    return Ok(None);
                }
                // REJECTION. §8.22 decomposed the CORD gap and found 97 % of it
                // is INSERTIONS — text emitted for regions the ground truth does
                // not contain, because CORD's receipts are privacy-blurred and
                // we read the smear. Our substitutions are within 0.46 pp of
                // PaddleOCR's; what it does that we do not is refuse to answer.
                // A recognizer asked to read an illegible crop still returns its
                // best guess, and the confidence it returns alongside is the
                // signal that the guess is worthless.
                if let Some(c) = confidence
                    && c < reject_threshold() {
                        return Ok(None);
                    }
                Ok(Some(OcrLine {
                    text,
                    // Empty for CRNN and the PARSeq path; see `crate::words`.
                    words,
                    bbox: Some(BoundingBox {
                        x: x0 as f32,
                        y: y0 as f32,
                        width: (x1 - x0) as f32,
                        height: (y1 - y0) as f32,
                    }),
                    confidence,
                }))
        };
        // FFAI_REC_SERIAL forces the serial path so the OUTER fan-out can be
        // isolated from candle's INTERNAL tile parallelism (§8.100 D5). Both
        // are rayon; measuring them apart is the only way to tell which one is
        // actually delivering the speedup.
        // `FFAI_REC_SERIAL` is an environment variable and a browser has no
        // environment, so on wasm this reads `false` and the `>= 3` branch is
        // taken on any page with three lines. That branch is safe there only
        // because `crate::par` makes it serial — see the module docs.
        let serial = std::env::var("FFAI_REC_SERIAL").is_ok();
        let results: Vec<Option<OcrLine>> = if lines.len() >= 3 && !serial {
            // On the first page every thread would otherwise resolve the
            // recognizer's graph for itself.
            if let Some((svtr, _)) = &m.svtr {
                svtr.prepare().map_err(image::candle_err)?;
            }
            // Three levels of rayon nest here — ours over lines, candle's over
            // im2col tiles, and `gemm`, which candle hands
            // `Parallelism::Rayon(num_cpus::get())` on EVERY matmul
            // (`cpu_backend/mod.rs:1394`). Flattening it to ONE level via a
            // dedicated pool + RAYON_NUM_THREADS=1 was built and measured:
            // z = +1.50 over 16 ABBA-paired rounds, INSIDE a 17-27 % noise
            // floor. Reverted per revert-if-unproven; §8.100 carries the
            // numbers so it is not rebuilt.
            //
            // Re-measured 2026-10-30 after the depthwise/epilogue work removed
            // the per-channel conv overhead, with a thread-local "inner ops
            // serial" flag and SVTR's matmuls calling gemm with
            // `Parallelism::None` inside this fan-out (bit-identical output):
            // SLOWER, 1.066x at 24 threads (0/6 ABBA wins) and 1.040x at 8
            // (1/6), on 10 of PdfCraft's pages. Lines are uneven, and the
            // inner fan-out is what lets the long ones finish with the rest.
            // Serialising the LINES instead is worse still (55.6 s against
            // 40.3 s on the 42-page corpus). Both refuted; keep this shape.
            lines.par_iter().map(&recognize_line).collect::<Result<Vec<_>>>()?
        } else {
            lines.iter().map(&recognize_line).collect::<Result<Vec<_>>>()?
        };
        let out_lines: Vec<OcrLine> = results.into_iter().flatten().collect();
        // §8.106: opt-in body-text scope. Off by default — a filter that
        // silently deletes output must be asked for, and a document-to-text
        // user usually wants the table cells this drops.
        // §8.157: the guard's geometry comes from the FULL population, before
        // suppression deletes any of it — gutters over 111 lines are not gutters
        // over 80, and that mistake voided a whole harness in §8.153.
        let probe_stats = crate::suppress::probe_stats(&out_lines, w as f32, h as f32);
        let out_lines = crate::suppress::body_only(out_lines, w as f32, h as f32);
        // §8.171: the abstain's low-confidence line belongs to the RECOGNIZER,
        // not to the page. Passed in from here because this is the only place
        // that knows which one ran.
        let lowconf = match self.rec {
            RecStage::Svtr => crate::suppress::VERIFY_LOWCONF_SVTR,
            RecStage::Crnn | RecStage::Parseq => crate::suppress::VERIFY_LOWCONF_CRNN,
        };
        let out_lines =
            crate::suppress::probe_reorder(out_lines, &probe_stats, lowconf, w as f32, h as f32);
        // Table bands read across their rows, on the finished order.
        let out_lines = {
            let bbs: Vec<boxes::DetBox> = out_lines
                .iter()
                .map(|l| {
                    let b = l.bbox.unwrap_or(BoundingBox { x: 0.0, y: 0.0, width: 0.0, height: 0.0 });
                    boxes::DetBox {
                        x0: b.x.max(0.0) as usize,
                        y0: b.y.max(0.0) as usize,
                        x1: (b.x + b.width).max(0.0) as usize,
                        y1: (b.y + b.height).max(0.0) as usize,
                        score: 1.0,
                    }
                })
                .collect();
            let perm = boxes::grid_order(&bbs);
            let mut slots: Vec<Option<OcrLine>> = out_lines.into_iter().map(Some).collect();
            perm.into_iter().filter_map(|i| slots[i].take()).collect::<Vec<_>>()
        };

        // §48: REGION ROUTING. Runs last, on the finished sequence, so the
        // reading order §29–§43 earned is spliced into rather than rebuilt.
        // Opt-in (`FFAI_ROUTE=1`) — a stage that replaces read text with a
        // model's rendering must be asked for until a gate says it pays.
        let out_lines = if crate::route::enabled() {
            let r = self.router()?;
            // The router reads TABLE CELLS with whatever recognizer this engine
            // was built with — it is the only place that knows which one ran.
            let rec_box = |x0: usize, y0: usize, x1: usize, y1: usize| -> Option<String> {
                match self.rec {
                    RecStage::Svtr => {
                        let (svtr, charset) = m.svtr.as_ref()?;
                        let crop = crate::svtr::svtr_input(img, x0, y0, x1, y1, &m.device).ok()?;
                        let probs = svtr.forward(&crop).ok()?;
                        crate::svtr::ctc_greedy(&probs, charset).ok().map(|(t, _)| t)
                    }
                    RecStage::Crnn => {
                        let crnn = m.crnn.as_ref()?;
                        let crop =
                            image::crnn_input(&gray, w, h, x0, y0, x1, y1, &m.device).ok()?;
                        let logits = crnn.forward(&crop).ok()?;
                        crnn.decode(&logits).ok().map(|(t, _)| t)
                    }
                    // PARSeq is word-level with its own splitting; a cell crop
                    // is not the unit it takes, so the line fallback applies.
                    RecStage::Parseq => None,
                }
            };
            // §54: the span-carrying twin, for the inline-formula splice. SVTR
            // only — `ctc_greedy_spans` is its decoder; the splice never fires
            // on the other recognizers.
            let rec_spans = |x0: usize, y0: usize, x1: usize, y1: usize|
                -> Option<(String, Vec<crate::svtr::CharSpan>)> {
                match self.rec {
                    RecStage::Svtr => {
                        let (svtr, charset) = m.svtr.as_ref()?;
                        let crop = crate::svtr::svtr_input(img, x0, y0, x1, y1, &m.device).ok()?;
                        let probs = svtr.forward(&crop).ok()?;
                        crate::svtr::ctc_greedy_spans(&probs, charset)
                            .ok()
                            .map(|(t, _, s)| (t, s))
                    }
                    _ => None,
                }
            };
            crate::profile::timed(|p| &p.boxes, || {
                crate::route::apply(r, img, out_lines, &rec_box, &rec_spans)
            })?
        } else {
            out_lines
        };

        // v1: one block per page — paragraph segmentation is the DOCUMENT
        // milestone's work, and inventing it early would be unearned.
        Ok(OcrOutput { blocks: vec![OcrBlock { lines: out_lines, bbox: None }], skew_degrees: None, turns: 0 })
    }
}

/// Six-whys instrument for the parseq word-crop defect: write the exact
/// crops the recognizer receives so the failure can be SEEN, not guessed.
fn dump_crop(gray: &[f32], w: usize, h: usize, dir: &str) {
    use std::sync::atomic::{AtomicUsize, Ordering};
    static N: AtomicUsize = AtomicUsize::new(0);
    let n = N.fetch_add(1, Ordering::Relaxed);
    if n >= 40 {
        return;
    }
    let _ = std::fs::create_dir_all(dir);
    let path = std::path::Path::new(dir).join(format!("crop-{n:02}.png"));
    if let Ok(f) = std::fs::File::create(&path) {
        let mut enc = png::Encoder::new(std::io::BufWriter::new(f), w as u32, h as u32);
        enc.set_color(png::ColorType::Grayscale);
        enc.set_depth(png::BitDepth::Eight);
        if let Ok(mut wr) = enc.write_header() {
            let buf: Vec<u8> = gray.iter().map(|&v| v.clamp(0.0, 255.0) as u8).collect();
            let _ = wr.write_image_data(&buf);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ffai_core::types::PixelFormat;

    /// A buffer too short for the image's size, or a size without pixels, is
    /// refused as such by every recognizer and by the orientation vote, before
    /// a model is loaded or a pixel is read.
    #[test]
    fn a_short_buffer_is_an_error_for_every_engine() {
        for (height, want) in [(4, "needs 16 pixels"), (0, "has no pixels")] {
            let img = ImageBuffer { width: 4, height, format: PixelFormat::Rgb8, data: vec![7; 12] };
            for rec in [RecStage::Crnn, RecStage::Svtr, RecStage::Parseq] {
                let engine = CraftCrnn::offline(rec, DetStage::MobileDet, Path::new("no-weights-here"));
                for remove_rules in [false, true] {
                    let opts = OcrOptions { remove_rules, ..Default::default() };
                    let e = engine.recognize(&img, &opts).unwrap_err().to_string();
                    assert!(e.contains(want), "{e}");
                }
                let e = engine.detect_orientation(&img).unwrap_err().to_string();
                assert!(e.contains(want), "{e}");
            }
        }
    }
}
