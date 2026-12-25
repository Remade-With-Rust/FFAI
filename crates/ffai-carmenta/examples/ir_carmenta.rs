//! The instruction-count instruments for the Carmenta veins campaign
//! (`docs/plans/veins-carmenta.md`).
//!
//! ```sh
//! valgrind --tool=callgrind --collect-atstart=no --toggle-collect='*ir_region_rec*' \
//!     target/release/examples/ir_carmenta rec
//! ```
//!
//! Run from the workspace root (it opens `corpora/clips/...`), with
//! `RAYON_NUM_THREADS=1` and `FFAI_CACHE` naming the weight cache.
//!
//! Each mode is ONE toggled region after an uncounted warm-up:
//!
//! | mode | region | covers |
//! |---|---|---|
//! | `ocr` | `ir_region_ocr` | a small receipt end to end with the document default, `mobiledet-svtr` |
//! | `det` | `ir_region_det` | the detector's input and forward on the same receipt |
//! | `rec` | `ir_region_rec` | six of its line crops: SVTR input, forward, CTC decode, word boxes |
//! | `pre` | `ir_region_pre` | classify, grayscale and detector input on a dense page and a receipt |
//! | `post` | `ir_region_post` | probability map to boxes, merges, splits, reading order, suppression |
//! | `craft` | `ir_region_craft` | a small screen crop through the registry default, `craft-crnn` |
//! | `live` | `ir_region_live` | two changed screen frames and an unchanged one through a calibrated auto-ROI session |
//!
//! Everything runs inside a ONE-thread rayon pool, so the toggled function and
//! every parallel iterator beneath it stay on one worker thread.
//!
//! Work-parity anchors go to stdout: an fnv64 of the region's output bytes,
//! counts of what was found, and the allocator's calls, bytes and zeroed bytes.
//! The hash and the counts must not move for a bit-identical change; the
//! allocation figures may, and say what moved.

use std::alloc::{GlobalAlloc, Layout, System};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use ffai_carmenta::boxes::{self, DetBox};
use ffai_carmenta::engine::{CraftCrnn, DetStage, RecStage};
use ffai_carmenta::live::{LiveConfig, LiveSession};
use ffai_carmenta::mobiledet::{self, MobileDet};
use ffai_carmenta::svtr::Svtr;
use ffai_carmenta::{content, fold, image, suppress, svtr, words};
use ffai_core::engine::{OcrEngine, OcrOptions};
use ffai_core::types::{BoundingBox, ImageBuffer, OcrLine, OcrOutput};

// ---- counting allocator ------------------------------------------------------

struct Counting;

static ALLOCS: AtomicU64 = AtomicU64::new(0);
static BYTES: AtomicU64 = AtomicU64::new(0);
static ZEROED: AtomicU64 = AtomicU64::new(0);

// SAFETY: a pass-through to `System`; the counters are relaxed atomics and
// never influence the allocation itself.
#[allow(unsafe_code)]
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        BYTES.fetch_add(l.size() as u64, Ordering::Relaxed);
        // SAFETY: the caller's own contract, passed on.
        unsafe { System.alloc(l) }
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        BYTES.fetch_add(l.size() as u64, Ordering::Relaxed);
        ZEROED.fetch_add(l.size() as u64, Ordering::Relaxed);
        // SAFETY: the caller's own contract, passed on.
        unsafe { System.alloc_zeroed(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        // SAFETY: the caller's own contract, passed on.
        unsafe { System.dealloc(p, l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        BYTES.fetch_add(n as u64, Ordering::Relaxed);
        // SAFETY: the caller's own contract, passed on.
        unsafe { System.realloc(p, l, n) }
    }
}

#[global_allocator]
static A: Counting = Counting;

fn alloc_reset() {
    ALLOCS.store(0, Ordering::Relaxed);
    BYTES.store(0, Ordering::Relaxed);
    ZEROED.store(0, Ordering::Relaxed);
}

fn alloc_report() -> String {
    format!(
        "allocs={} bytes={} zeroed={}",
        ALLOCS.load(Ordering::Relaxed),
        BYTES.load(Ordering::Relaxed),
        ZEROED.load(Ordering::Relaxed)
    )
}

// ---- anchors -------------------------------------------------------------------

struct Fnv(u64);

impl Fnv {
    const fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }
    fn bytes(&mut self, b: &[u8]) {
        for &x in b {
            self.0 = (self.0 ^ u64::from(x)).wrapping_mul(0x0100_0000_01b3);
        }
    }
    fn f32s(&mut self, v: &[f32]) {
        for x in v {
            self.bytes(&x.to_bits().to_le_bytes());
        }
    }
    fn bbox(&mut self, b: Option<BoundingBox>) {
        if let Some(b) = b {
            self.f32s(&[b.x, b.y, b.width, b.height]);
        }
    }
    fn line(&mut self, l: &OcrLine) {
        self.bytes(l.text.as_bytes());
        self.bbox(l.bbox);
        self.f32s(&[l.confidence.unwrap_or(-1.0)]);
        for w in &l.words {
            self.bytes(w.text.as_bytes());
            self.bbox(w.bbox);
        }
    }
    fn output(&mut self, o: &OcrOutput) {
        for l in o.lines() {
            self.line(l);
        }
    }
}

fn report(mode: &str, h: &Fnv, counts: &str) {
    println!("{mode} fnv={:016x} {counts} {}", h.0, alloc_report());
}

fn output_counts(o: &OcrOutput) -> String {
    let (mut n, mut w, mut c) = (0, 0, 0);
    for l in o.lines() {
        n += 1;
        w += l.words.len();
        c += l.text.chars().count();
    }
    format!("lines={n} words={w} chars={c}")
}

// ---- fixtures ------------------------------------------------------------------

const RECEIPT: &str = "carmenta-cord/cord-018.png";
const DENSE: &str = "carmenta-omnidoc/omni-0274.png";
const SCAN: &str = "carmenta-doc/doc-000.png";
const SCREEN: &str = "carmenta-capture/cap-000.png";

fn clip(name: &str) -> ImageBuffer {
    let p = Path::new("corpora/clips").join(name);
    ffai_media::load_image(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()))
}

fn crop(img: &ImageBuffer, x0: usize, y0: usize, x1: usize, y1: usize) -> ImageBuffer {
    let bpp = img.format.bytes_per_pixel();
    let w = img.width as usize;
    let mut data = Vec::with_capacity((x1 - x0) * (y1 - y0) * bpp);
    for y in y0..y1 {
        data.extend_from_slice(&img.data[(y * w + x0) * bpp..(y * w + x1) * bpp]);
    }
    ImageBuffer { width: (x1 - x0) as u32, height: (y1 - y0) as u32, format: img.format, data }
}

fn weights_root() -> PathBuf {
    ffai_models::cache_dir().join("models")
}

fn detector(dev: &Device) -> MobileDet {
    let p = weights_root().join("ppocrv5-mobile-det/det-fused.safetensors");
    // SAFETY: the weight file is not modified while this process maps it.
    #[allow(unsafe_code)]
    let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[p], DType::F32, dev) }.expect("det weights");
    MobileDet::new(vb).expect("detector")
}

fn recognizer(dev: &Device) -> (Svtr, Vec<String>) {
    let dir = weights_root().join("ppocrv5-mobile-rec");
    let charset = svtr::load_charset(&dir.join("charset.txt")).expect("charset");
    let net = svtr::load(&dir.join("rec.safetensors"), dev, charset.len() + 1).expect("recognizer");
    (net, charset)
}

/// The detector's map for a page, with everything `post` needs beside it.
struct Page {
    prob: Vec<f32>,
    pw: usize,
    ph: usize,
    sx: f32,
    sy: f32,
    gray: Vec<f32>,
    w: usize,
    h: usize,
}

fn page(det: &MobileDet, img: &ImageBuffer, dev: &Device) -> Page {
    let (x, sx, sy) = image::mobiledet_input(img, MIN_SIDE, dev).expect("det input");
    let prob = det.forward(&x).expect("det forward");
    let (_, _, ph, pw) = prob.dims4().expect("map");
    Page {
        prob: prob.flatten_all().expect("flat").to_vec1().expect("vec"),
        pw,
        ph,
        sx,
        sy,
        gray: image::to_gray_f32(img).expect("gray"),
        w: img.width as usize,
        h: img.height as usize,
    }
}

/// The engine's default `FFAI_DET_MIN_SIDE`.
const MIN_SIDE: usize = 736;

/// The engine's own sequence from the probability map to one box per line.
fn line_boxes(p: &Page) -> Vec<Vec<DetBox>> {
    let mut b = mobiledet::boxes_from_probability(&p.prob, p.pw, p.ph, p.sx, p.sy, mobiledet::UNCLIP_LINE);
    b.sort_by_key(|r| (r.y0, r.x0));
    let b = boxes::merge_word_fragments(b);
    let b = boxes::split_at_white_corridor(b, &p.gray, p.w, p.h);
    let b = boxes::split_vertical_columns(b);
    boxes::order_reading(b.into_iter().map(|r| vec![r]).collect(), p.w)
}

/// Stand-in text for a box: the ordering's text verifier reads lengths, case
/// and line ends, not meaning, so a deterministic filler of about the right
/// length gives it its real workload without running recognition.
fn filler(b: &DetBox, i: usize) -> String {
    const WORDS: [&str; 8] = ["the", "reading", "Order", "of", "a", "page", "is", "computed."];
    let chars = ((b.x1 - b.x0) * 2 / (b.y1 - b.y0).max(1)).max(1);
    let mut s = String::new();
    let mut k = i;
    while s.len() < chars {
        if !s.is_empty() {
            s.push(' ');
        }
        s.push_str(WORDS[k % WORDS.len()]);
        k += 1;
    }
    s
}

// ---- regions -------------------------------------------------------------------

#[inline(never)]
pub fn ir_region_ocr(engine: &CraftCrnn, img: &ImageBuffer, opts: &OcrOptions) -> OcrOutput {
    engine.recognize(img, opts).expect("ocr")
}

#[inline(never)]
pub fn ir_region_craft(engine: &CraftCrnn, img: &ImageBuffer, opts: &OcrOptions) -> OcrOutput {
    engine.recognize(img, opts).expect("craft")
}

#[inline(never)]
pub fn ir_region_det(det: &MobileDet, img: &ImageBuffer, dev: &Device) -> Vec<f32> {
    let (x, _, _) = image::mobiledet_input(img, MIN_SIDE, dev).expect("det input");
    let prob = det.forward(&x).expect("det forward");
    prob.flatten_all().expect("flat").to_vec1().expect("vec")
}

#[inline(never)]
pub fn ir_region_rec(
    net: &Svtr,
    charset: &[String],
    img: &ImageBuffer,
    gray: &[f32],
    crops: &[DetBox],
    dev: &Device,
) -> Vec<OcrLine> {
    let (w, h) = (img.width as usize, img.height as usize);
    crops
        .iter()
        .map(|b| {
            let x = svtr::svtr_input(img, b.x0, b.y0, b.x1, b.y1, dev).expect("rec input");
            let probs = net.forward(&x).expect("rec forward");
            let (mut text, confidence, emits, steps) =
                svtr::ctc_greedy_emits(&probs, charset, None).expect("decode");
            fold::apply(&mut text);
            let rect = (b.x0, b.y0, b.x1.min(w), b.y1.min(h));
            let words = words::boxes(&emits, steps, gray, w, rect, fold::apply);
            OcrLine { text, words, bbox: None, confidence }
        })
        .collect()
}

#[inline(never)]
pub fn ir_region_pre(imgs: &[ImageBuffer], dev: &Device) -> Vec<(bool, Vec<f32>, Tensor)> {
    imgs.iter()
        .map(|img| {
            let photo = matches!(content::classify(img), content::ContentKind::Photographic);
            let gray = image::to_gray_f32(img).expect("gray");
            let (x, _, _) = image::mobiledet_input(img, MIN_SIDE, dev).expect("det input");
            (photo, gray, x)
        })
        .collect()
}

#[inline(never)]
pub fn ir_region_post(p: &Page2) -> Vec<OcrLine> {
    let lines = line_boxes(&p.page);
    let out: Vec<OcrLine> = lines
        .iter()
        .enumerate()
        .map(|(i, l)| {
            let b = boxes::line_bbox(l);
            OcrLine {
                text: p.texts[i % p.texts.len()].clone(),
                words: Vec::new(),
                bbox: Some(BoundingBox {
                    x: b.x0 as f32,
                    y: b.y0 as f32,
                    width: (b.x1 - b.x0) as f32,
                    height: (b.y1 - b.y0) as f32,
                }),
                confidence: Some(0.98),
            }
        })
        .collect();
    let (w, h) = (p.page.w as f32, p.page.h as f32);
    let stats = suppress::probe_stats(&out, w, h);
    let out = suppress::body_only(out, w, h);
    let out = suppress::probe_reorder(out, &stats, suppress::VERIFY_LOWCONF_SVTR, w, h);
    let bbs: Vec<DetBox> = out
        .iter()
        .map(|l| {
            let b = l.bbox.expect("every line has a box");
            DetBox {
                x0: b.x as usize,
                y0: b.y as usize,
                x1: (b.x + b.width) as usize,
                y1: (b.y + b.height) as usize,
                score: 1.0,
            }
        })
        .collect();
    let perm = boxes::grid_order(&bbs);
    let mut slots: Vec<Option<OcrLine>> = out.into_iter().map(Some).collect();
    perm.into_iter().filter_map(|i| slots[i].take()).collect()
}

/// A page and the filler text of its lines.
pub struct Page2 {
    page: Page,
    texts: Vec<String>,
}

#[inline(never)]
pub fn ir_region_live(session: &mut LiveSession, frames: &[ImageBuffer]) -> Vec<OcrOutput> {
    frames
        .iter()
        .enumerate()
        .map(|(i, f)| session.push_frame(f, 1.0 + i as f64 / 3.0).expect("frame").clone())
        .collect()
}

// ---- main ----------------------------------------------------------------------

fn run(mode: &str) {
    let dev = Device::Cpu;
    let opts = OcrOptions::default();
    let mut h = Fnv::new();
    match mode {
        "ocr" => {
            let engine = CraftCrnn::offline(RecStage::Svtr, DetStage::MobileDet, &weights_root());
            let img = clip(RECEIPT);
            std::hint::black_box(ir_region_ocr(&engine, &img, &opts));
            alloc_reset();
            let out = ir_region_ocr(&engine, &img, &opts);
            let counts = output_counts(&out);
            h.output(&out);
            report(mode, &h, &counts);
        }
        "craft" => {
            let engine = CraftCrnn::offline(RecStage::Crnn, DetStage::Craft, &weights_root());
            let img = crop(&clip(SCREEN), 8, 10, 152, 58);
            std::hint::black_box(ir_region_craft(&engine, &img, &opts));
            alloc_reset();
            let out = ir_region_craft(&engine, &img, &opts);
            let counts = output_counts(&out);
            h.output(&out);
            println!("craft text={:?}", out.text());
            report(mode, &h, &counts);
        }
        "det" => {
            let det = detector(&dev);
            let img = clip(RECEIPT);
            std::hint::black_box(ir_region_det(&det, &img, &dev));
            alloc_reset();
            let prob = ir_region_det(&det, &img, &dev);
            let hot = prob.iter().filter(|&&p| p > mobiledet::BIN_THRESHOLD).count();
            h.f32s(&prob);
            report(mode, &h, &format!("map={} hot={hot}", prob.len()));
        }
        "rec" => {
            let img = clip(RECEIPT);
            let p = page(&detector(&dev), &img, &dev);
            let all: Vec<DetBox> = line_boxes(&p).iter().map(|l| boxes::line_bbox(l)).collect();
            const N: usize = 6;
            let crops: Vec<DetBox> = (0..N).map(|i| all[i * (all.len() - 1) / (N - 1)]).collect();
            let (net, charset) = recognizer(&dev);
            std::hint::black_box(ir_region_rec(&net, &charset, &img, &p.gray, &crops, &dev));
            alloc_reset();
            let out = ir_region_rec(&net, &charset, &img, &p.gray, &crops, &dev);
            let rep = alloc_report();
            let mut chars = 0;
            for l in &out {
                h.line(l);
                chars += l.text.chars().count();
            }
            let sizes: Vec<String> =
                crops.iter().map(|b| format!("{}x{}", b.x1 - b.x0, b.y1 - b.y0)).collect();
            println!("rec crops={}", sizes.join(","));
            println!("rec texts={:?}", out.iter().map(|l| l.text.as_str()).collect::<Vec<_>>());
            println!("rec fnv={:016x} lines={} chars={chars} {rep}", h.0, out.len());
        }
        "pre" => {
            let imgs = [clip(SCAN), clip(RECEIPT)];
            std::hint::black_box(ir_region_pre(&imgs, &dev));
            alloc_reset();
            let out = ir_region_pre(&imgs, &dev);
            let rep = alloc_report();
            let mut kinds = String::new();
            for (photo, gray, x) in &out {
                kinds.push(if *photo { 'P' } else { 'R' });
                h.f32s(gray);
                h.f32s(&x.flatten_all().expect("flat").to_vec1::<f32>().expect("vec"));
                kinds.push_str(&format!("{:?}", x.dims()));
            }
            println!("pre fnv={:016x} kinds={kinds} {rep}", h.0);
        }
        "post" => {
            let img = clip(DENSE);
            let page = page(&detector(&dev), &img, &dev);
            let texts = line_boxes(&page)
                .iter()
                .enumerate()
                .map(|(i, l)| filler(&boxes::line_bbox(l), i))
                .collect();
            let p = Page2 { page, texts };
            std::hint::black_box(ir_region_post(&p));
            alloc_reset();
            let out = ir_region_post(&p);
            let rep = alloc_report();
            for l in &out {
                h.line(l);
            }
            println!("post fnv={:016x} lines={} map={}x{} {rep}", h.0, out.len(), p.page.pw, p.page.ph);
        }
        "live" => {
            // The band path is the CRNN one whichever detector calibrated the
            // bands, so the cheap detector stands in for CRAFT. One calibration
            // call, then no sweep: a background sweep would run on another
            // thread, outside the count.
            let engine = Arc::new(CraftCrnn::offline(RecStage::Crnn, DetStage::MobileDet, &weights_root()));
            let mut session = LiveSession::new(
                engine,
                opts,
                LiveConfig {
                    auto_roi: true,
                    calib_calls: 1,
                    full_sweep_every: usize::MAX,
                    sweep_max_age_secs: 1e9,
                    ..LiveConfig::default()
                },
            );
            let frame = |i: usize| clip(&format!("carmenta-screencast/sc-{i:03}.png"));
            std::hint::black_box(ir_region_live(&mut session, &[frame(22), frame(23)]));
            // Two frames that change the text and one that only carries noise.
            let frames = [frame(31), frame(32), frame(41)];
            alloc_reset();
            let outs = ir_region_live(&mut session, &frames);
            let rep = alloc_report();
            for o in &outs {
                h.output(o);
            }
            let (_, st) = session.finish(10.0);
            println!(
                "live fnv={:016x} frames={} calls={} roi={} gated={} dirty={} sweeps={} {rep}",
                h.0, st.frames, st.ocr_calls, st.roi_calls, st.gated, st.dirty_bands, st.sweeps_landed
            );
        }
        other => {
            eprintln!("usage: ir_carmenta ocr|det|rec|pre|post|craft|live (got {other})");
            std::process::exit(2);
        }
    }
}

fn main() {
    let mode = std::env::args().nth(1).unwrap_or_else(|| "ocr".into());
    let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build().expect("pool");
    pool.install(|| run(&mode));
}
