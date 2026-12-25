//! The Ir instruments for the Argus veins campaigns (`docs/plans/argus-ir-veins.md`,
//! `docs/plans/veins-argus.md`).
//!
//! ```sh
//! valgrind --tool=callgrind --collect-atstart=no --toggle-collect='*ir_region_tile*' \
//!     target/release/examples/ir_argus tile2
//! ```
//!
//! Each mode is ONE toggled region. The everyday modes are sized for a count in
//! a minute or two and keep the shipping shapes; where a mode runs fewer LAYERS
//! than the checkpoint has, its name and its anchor line say so, and its shares
//! are shares of that shorter tower.
//!
//! | mode | region | covers |
//! |---|---|---|
//! | `pre` | `ir_region_pre` | one 512x512 still, split: 16 tiles and a thumbnail |
//! | `frame` | `ir_region_frame` | two 640x480 video frames, one RGB and one RGBA, unsplit |
//! | `assemble` | `ir_region_assemble` | 12 questions over a 17-tile still, 1142 tokens each |
//! | `text` | `ir_region_text` | 48 questions over an unsplit image, 48 answers detokenised |
//! | `tile2` | `ir_region_tile` | one 512x512 tile, **2 of 12** vision layers, connector |
//! | `prefill160` | `ir_region_prefill` | all 30 text layers over the last 160 prompt positions |
//! | `decode160` | `ir_region_decode` | 8 greedy steps after that prefill |
//! | `decode1142` | `ir_region_decode` | 8 greedy steps after the whole prompt, **6 of 30** text layers |
//! | `generate` | `ir_region_generate` | 96-position prompt, 4 tokens, all 30 layers |
//! | `caption_lite` | `ir_region_caption` | `describe_image_unsplit`, **1 of 12** vision and **3 of 30** text layers |
//!
//! The full-size runs stay for a final confirmation: `tile` (12 layers),
//! `prefill` (1142 positions), `decode` (8 steps after it), `caption` (16
//! tokens, every layer).
//!
//! # The warm-up is not in the count
//!
//! Lazily built state (thread-local pack buffers, runtime switches, the rope
//! table) is built by a warm-up that calls the library DIRECTLY. It used to call
//! the toggled `ir_region_*` function itself, so callgrind counted warm-up and
//! region together and every absolute number was about double. Ratios were not
//! affected.
//!
//! Every region runs inside a ONE-thread rayon pool's `install`, so the toggled
//! function and every `par_chunks` beneath it execute on the same worker thread
//! and callgrind sees one thread doing the work. The engine's `AddInplace` /
//! `SwiGluInplace` see `current_thread_index() == Some(_)` and take their serial
//! arms, which is also what they do under six tile workers in production.
//!
//! Anchors are printed beside the count: an fnv64 of the region's output, the
//! token ids, the text. A moved anchor means the answer changed
//! (`instruction-counting` section 3). What a change is ALLOWED to lower is not
//! an anchor and is printed only with `IR_ARGUS_VERBOSE=1`: the counting
//! allocator's calls / bytes / zeroed bytes and the `ffai_core::cost` counters.

use std::alloc::{GlobalAlloc, Layout, System};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use candle_core::{Device, Tensor};
use ffai_argus::decode::TextDecoder;
use ffai_argus::SmolVlm;
use ffai_core::engine::VlmOptions;
use ffai_core::types::{ImageBuffer, PixelFormat};

// ---- counting allocator -----------------------------------------------------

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
        // SAFETY: the caller's contract is `System`'s.
        unsafe { System.alloc(l) }
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        BYTES.fetch_add(l.size() as u64, Ordering::Relaxed);
        ZEROED.fetch_add(l.size() as u64, Ordering::Relaxed);
        // SAFETY: as in `alloc`.
        unsafe { System.alloc_zeroed(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        // SAFETY: as in `alloc`.
        unsafe { System.dealloc(p, l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        BYTES.fetch_add(n as u64, Ordering::Relaxed);
        // SAFETY: as in `alloc`.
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

// ---- anchors -----------------------------------------------------------------

const FNV: u64 = 0xcbf2_9ce4_8422_2325;

fn fnv_bytes(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

fn fnv_slice(h: u64, v: &[f32]) -> u64 {
    v.iter().fold(h, |h, x| fnv_bytes(h, &x.to_le_bytes()))
}

fn fnv_f32(t: &Tensor) -> u64 {
    fnv_slice(FNV, &t.flatten_all().expect("flatten").to_vec1::<f32>().expect("vec"))
}

fn argmax(logits: &Tensor) -> u32 {
    let v = logits.flatten_all().expect("flatten").to_vec1::<f32>().expect("vec");
    let mut best = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &x) in v.iter().enumerate() {
        if x > best_v {
            best_v = x;
            best = i;
        }
    }
    best as u32
}

// ---- fixtures ------------------------------------------------------------------

const IMG: usize = 512;
const HIDDEN: usize = 576;
/// Positions of the everyday prefill. The prompt's TAIL is taken, so the
/// sequence ends as a real one does: the thumbnail's 64 tokens, the question,
/// and the assistant marker.
const SHORT: usize = 160;

/// The oracle's synthetic picture at any size and phase; at 512x512 and phase 0
/// it is `tests/engine_oracle.rs`'s image byte for byte.
fn picture(w: usize, h: usize, phase: f64) -> ImageBuffer {
    let mut data = vec![0u8; w * h * 3];
    let mut i = 0;
    for y in 0..h {
        let fy = y as f64 / h as f64;
        for x in 0..w {
            let fx = x as f64 / w as f64 + phase;
            let r = 0.5 + 0.5 * (6.0 * std::f64::consts::PI * fx).sin();
            let g = 0.5 + 0.5 * (6.0 * std::f64::consts::PI * fy + 1.0).sin();
            let b = 0.5 + 0.5 * (6.0 * std::f64::consts::PI * (fx + fy) + 2.0).sin();
            data[i] = (r.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            data[i + 1] = (g.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            data[i + 2] = (b.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            i += 3;
        }
    }
    ImageBuffer { width: w as u32, height: h as u32, format: PixelFormat::Rgb8, data }
}

/// The same picture as RGBA, which is what a browser canvas hands over.
fn rgba(img: &ImageBuffer) -> ImageBuffer {
    let mut data = Vec::with_capacity(img.data.len() / 3 * 4);
    for px in img.data.chunks_exact(3) {
        data.extend_from_slice(&[px[0], px[1], px[2], 255]);
    }
    ImageBuffer { width: img.width, height: img.height, format: PixelFormat::Rgba8, data }
}

/// Questions of the lengths people type, so the tokenizer sees different text
/// on every pass rather than one string from its cache.
const QUESTIONS: [&str; 12] = [
    "What is written in this image?",
    "Describe the scene in one sentence.",
    "How many people are visible, and what are they doing?",
    "Is it day or night?",
    "Read the sign on the left and translate it into English.",
    "What colour is the car?",
    "List every object on the table, from left to right.",
    "Does anything in this picture look out of place? Explain briefly.",
    "Where was this photograph most likely taken?",
    "Summarise the chart: axes, units, and the overall trend.",
    "Is the door open?",
    "Write a short caption suitable for a news article about flooding in the city centre.",
];

const ANSWERS: [&str; 6] = [
    "The image shows a colourful, abstract pattern of overlapping waves.",
    "A man in a blue jacket is standing next to a bicycle, and a dog sits beside him on the pavement.",
    "There is no text visible in the image.",
    "Two people are sitting at a table outdoors. One is reading a newspaper; the other is drinking coffee.",
    "The sign reads \"No parking between 8:00 and 18:00\".",
    "The chart shows monthly sales in 2023, rising from about 1,200 units in January to 4,850 in December.",
];

fn manifest_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models")
}

/// The reference dumps: under the working directory when they are there (a
/// binary built from a copy of the source has none beside it), else beside the
/// source.
fn oracle(name: &str) -> PathBuf {
    let here = Path::new(".oracle/smolvlm-prompt").join(name);
    if here.exists() {
        return here;
    }
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../.oracle/smolvlm-prompt").join(name)
}

fn model_file(name: &str) -> PathBuf {
    ffai_models::load_dir(&manifest_dir())
        .expect("models dir")
        .into_iter()
        .find(|m| m.name == ffai_argus::engine::MODEL)
        .expect("smolvlm manifest")
        .local_path(name)
        .expect("model file in cache")
}

/// The checkpoint's config with the towers cut to `vision` and `text` layers.
/// `None` keeps the checkpoint's own depth.
fn config(vision: Option<usize>, text: Option<usize>) -> String {
    let raw = std::fs::read_to_string(model_file("config.json")).expect("config.json");
    let mut v: serde_json::Value = serde_json::from_str(&raw).expect("config json");
    for (section, layers) in [("vision_config", vision), ("text_config", text)] {
        if let Some(n) = layers {
            v[section]["num_hidden_layers"] = n.into();
        }
    }
    v.to_string()
}

fn full_engine() -> SmolVlm {
    let engine = SmolVlm::with_manifest_dir(manifest_dir());
    engine.warm().expect("warm");
    engine
}

/// The whole engine on the real checkpoint with fewer layers: the tokenizer,
/// the embedding table and the glue between the towers are the shipping ones.
fn lite_engine(vision: usize, text: usize) -> SmolVlm {
    SmolVlm::from_bytes(ffai_argus::engine::ArgusBytes {
        weights: std::fs::read(model_file("model.safetensors")).expect("weights"),
        config: config(Some(vision), Some(text)),
        tokenizer: std::fs::read(model_file("tokenizer.json")).expect("tokenizer"),
    })
    .expect("engine")
}

fn read_f32(name: &str) -> Vec<f32> {
    let bytes = std::fs::read(oracle(name)).expect("oracle dump");
    bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

/// The last `keep` positions of the 17-tile oracle prompt, or all 1142.
fn oracle_embeds(keep: Option<usize>, dev: &Device) -> Tensor {
    let v = read_f32("ours_inputs_embeds.f32");
    let seq = v.len() / HIDDEN;
    let n = keep.unwrap_or(seq);
    Tensor::from_vec(v[(seq - n) * HIDDEN..].to_vec(), (1, n, HIDDEN), dev).expect("embeds")
}

/// The tower output of the oracle's 17 tiles, one block a tile.
fn oracle_blocks(dev: &Device) -> Vec<Tensor> {
    let all = Tensor::from_vec(read_f32("image_hidden.f32"), (17, 64, HIDDEN), dev).expect("hidden");
    (0..17).map(|i| all.get(i).expect("block")).collect()
}

// ---- regions -------------------------------------------------------------------
//
// No closures in these bodies: a closure's symbol contains its function's name,
// so it would match the toggle too and switch the collection OFF inside the
// region wherever it was not inlined.

#[inline(never)]
pub fn ir_region_tile(vision: &ffai_argus::vision::SmolVlmVision, px: &Tensor) -> Tensor {
    vision.forward(px).expect("tile forward")
}

#[inline(never)]
pub fn ir_region_prefill(dec: &mut TextDecoder, embeds: &Tensor) -> Tensor {
    dec.reset();
    dec.forward_embeds(embeds, 0).expect("prefill")
}

/// `steps` greedy steps from `start`: argmax, embed, forward, as the caption's
/// loop does.
fn decode_steps(dec: &mut TextDecoder, mut logits: Tensor, start: usize, steps: usize) -> (Vec<u32>, Tensor) {
    let mut out = Vec::with_capacity(steps);
    for pos in start..start + steps {
        let next = ffai_argus::decode::argmax(&logits).expect("argmax");
        out.push(next);
        logits = dec.step(next, pos).expect("step");
    }
    (out, logits)
}

#[inline(never)]
pub fn ir_region_decode(dec: &mut TextDecoder, logits: Tensor, start: usize, steps: usize) -> (Vec<u32>, Tensor) {
    decode_steps(dec, logits, start, steps)
}

#[inline(never)]
pub fn ir_region_generate(dec: &mut TextDecoder, embeds: &Tensor, tokens: usize) -> Vec<u32> {
    dec.reset();
    dec.generate_greedy(embeds, tokens, &[]).expect("generate")
}

fn preprocess(img: &ImageBuffer, split: bool) -> ffai_argus::preprocess::Preprocessed {
    ffai_argus::engine::preprocess_for_probe(img, split).expect("preprocess")
}

#[inline(never)]
pub fn ir_region_pre(img: &ImageBuffer) -> ffai_argus::preprocess::Preprocessed {
    preprocess(img, true)
}

#[inline(never)]
pub fn ir_region_frame(frames: &[ImageBuffer]) -> Vec<ffai_argus::preprocess::Preprocessed> {
    let mut out = Vec::with_capacity(frames.len());
    for f in frames {
        out.push(preprocess(f, false));
    }
    out
}

#[inline(never)]
pub fn ir_region_assemble(engine: &SmolVlm, blocks: &[Tensor], questions: &[&str]) -> Vec<Tensor> {
    let mut out = Vec::with_capacity(questions.len());
    for q in questions {
        out.push(engine.assemble_for_probe(4, 4, q, blocks).expect("assemble"));
    }
    out
}

#[inline(never)]
pub fn ir_region_text(
    engine: &SmolVlm,
    block: &[Tensor],
    questions: &[String],
    answers: &[Vec<u32>],
    stops: &[String],
) -> (Vec<Tensor>, Vec<String>) {
    let mut prompts = Vec::with_capacity(questions.len());
    for q in questions {
        prompts.push(engine.assemble_for_probe(0, 0, q, block).expect("assemble"));
    }
    let mut texts = Vec::with_capacity(answers.len());
    for ids in answers {
        texts.push(engine.detokenise_for_probe(ids, stops).expect("detokenise"));
    }
    (prompts, texts)
}

#[inline(never)]
pub fn ir_region_caption(engine: &SmolVlm, img: &ImageBuffer, opts: &VlmOptions) -> String {
    engine.describe_image_unsplit(img, opts).expect("caption")
}

// ---- modes ------------------------------------------------------------------------

/// Run `region` on the pool's one worker. With `IR_ARGUS_VERBOSE=1` the
/// allocator and cost counters of the region are reported on stderr.
fn counted<T: Send>(pool: &rayon::ThreadPool, name: &str, region: impl FnOnce() -> T + Send) -> T {
    let verbose = std::env::var_os("IR_ARGUS_VERBOSE").is_some();
    if verbose {
        ffai_core::cost::start();
    }
    alloc_reset();
    let out = pool.install(region);
    if verbose {
        eprintln!("{name} {} | {}", alloc_report(), ffai_core::cost::stop().report(name));
    }
    out
}

fn tile_mode(pool: &rayon::ThreadPool, mode: &str, layers: Option<usize>) {
    let dev = Device::Cpu;
    let vision = ffai_argus::vision::load(&model_file("model.safetensors"), &config(layers, None), &dev)
        .expect("vision");
    let mut pre = preprocess(&picture(IMG, IMG, 0.0), true);
    pre.pixel_values.truncate(3 * pre.tile * pre.tile);
    let px = Tensor::from_vec(pre.pixel_values, (1, 3, pre.tile, pre.tile), &dev).expect("px");
    std::hint::black_box(pool.install(|| vision.forward(&px).expect("warm")));
    let out = counted(pool, mode, || ir_region_tile(&vision, &px));
    println!("{mode} layers={layers:?} fnv={:016x} dims={:?}", fnv_f32(&out), out.dims());
}

fn decoder(layers: Option<usize>) -> TextDecoder {
    TextDecoder::load(&model_file("model.safetensors"), &config(None, layers), &Device::Cpu).expect("decoder")
}

fn prefill_mode(pool: &rayon::ThreadPool, mode: &str, keep: Option<usize>) {
    let mut dec = decoder(None);
    let embeds = oracle_embeds(keep, &Device::Cpu);
    let seq = embeds.dim(1).expect("seq");
    let short = embeds.narrow(1, 0, 32).and_then(|t| t.contiguous()).expect("short");
    std::hint::black_box(pool.install(|| dec.forward_embeds(&short, 0).expect("warm")));
    let logits = counted(pool, mode, || ir_region_prefill(&mut dec, &embeds));
    println!("{mode} fnv={:016x} seq={seq} argmax={}", fnv_f32(&logits), argmax(&logits));
}

fn decode_mode(pool: &rayon::ThreadPool, mode: &str, keep: Option<usize>, layers: Option<usize>) {
    let mut dec = decoder(layers);
    let embeds = oracle_embeds(keep, &Device::Cpu);
    let seq = embeds.dim(1).expect("seq");
    // One step belongs to the warm-up, so the first counted step is steady state.
    let logits = pool.install(|| {
        let logits = dec.forward_embeds(&embeds, 0).expect("prefill");
        decode_steps(&mut dec, logits, seq, 1).1
    });
    let (toks, last) = counted(pool, mode, || ir_region_decode(&mut dec, logits, seq + 1, 8));
    println!("{mode} layers={layers:?} seq={seq} tokens={toks:?} fnv={:016x}", fnv_f32(&last));
}

fn generate_mode(pool: &rayon::ThreadPool) {
    let mut dec = decoder(None);
    let embeds = oracle_embeds(Some(96), &Device::Cpu);
    let short = embeds.narrow(1, 0, 32).and_then(|t| t.contiguous()).expect("short");
    std::hint::black_box(pool.install(|| dec.generate_greedy(&short, 1, &[]).expect("warm")));
    let toks = counted(pool, "generate", || ir_region_generate(&mut dec, &embeds, 4));
    println!("generate tokens={toks:?}");
}

fn caption_mode(pool: &rayon::ThreadPool, mode: &str, engine: &SmolVlm, tokens: usize) {
    let img = picture(IMG, IMG, 0.0);
    let opts = VlmOptions {
        prompt: Some(QUESTIONS[0].into()),
        max_new_tokens: Some(tokens),
        ..VlmOptions::default()
    };
    std::hint::black_box(pool.install(|| engine.describe_image_unsplit(&img, &opts).expect("warm")));
    let text = counted(pool, mode, || ir_region_caption(engine, &img, &opts));
    println!("{mode} text={text:?}");
}

fn pre_mode(pool: &rayon::ThreadPool) {
    // The SPLIT path: 512 -> 2048 -> 16 tiles + thumbnail. The unsplit caption
    // never cuts tiles, so it cannot see the tile plumbing.
    let img = picture(IMG, IMG, 0.0);
    std::hint::black_box(pool.install(|| preprocess(&img, true).tiles));
    let pre = counted(pool, "pre", || ir_region_pre(&img));
    println!("pre fnv={:016x} tiles={}", fnv_slice(FNV, &pre.pixel_values), pre.tiles);
}

fn frame_mode(pool: &rayon::ThreadPool) {
    let frames = [picture(640, 480, 0.0), rgba(&picture(640, 480, 0.21))];
    std::hint::black_box(pool.install(|| preprocess(&frames[0], false).tiles));
    let pres = counted(pool, "frame", || ir_region_frame(&frames));
    let h = pres.iter().fold(FNV, |h, p| fnv_slice(h, &p.pixel_values));
    let tiles: usize = pres.iter().map(|p| p.tiles).sum();
    println!("frame fnv={h:016x} frames={} tiles={tiles}", pres.len());
}

fn assemble_mode(pool: &rayon::ThreadPool) {
    // The 17-tile prompt (1142 tokens with the first question) from the
    // oracle's own tower output.
    let engine = lite_engine(1, 1);
    let blocks = oracle_blocks(&Device::Cpu);
    std::hint::black_box(
        pool.install(|| engine.assemble_for_probe(4, 4, "Warm-up.", &blocks).expect("warm")),
    );
    let out = counted(pool, "assemble", || ir_region_assemble(&engine, &blocks, &QUESTIONS));
    let (mut h, mut tokens) = (FNV, 0);
    for t in &out {
        h = fnv_bytes(h, &fnv_f32(t).to_le_bytes());
        tokens += t.dim(1).expect("seq");
    }
    println!("assemble fnv={h:016x} prompts={} tokens={tokens}", out.len());
}

fn text_mode(pool: &rayon::ThreadPool) {
    let engine = lite_engine(1, 1);
    let block = [oracle_blocks(&Device::Cpu).swap_remove(16)];
    let tok = tokenizers::Tokenizer::from_file(model_file("tokenizer.json")).expect("tokenizer");
    let questions: Vec<String> = (0..48)
        .map(|i| format!("{} {}", QUESTIONS[i % QUESTIONS.len()], QUESTIONS[(i * 5 + i / 12 + 1) % QUESTIONS.len()]))
        .collect();
    let answers: Vec<Vec<u32>> = (0..48)
        .map(|i| {
            let text = format!(" {} {}", ANSWERS[i % ANSWERS.len()], ANSWERS[(i / 6 + i + 1) % ANSWERS.len()]);
            tok.encode(text, false).expect("encode").get_ids().to_vec()
        })
        .collect();
    let stops = ["<end_of_utterance>".to_string(), "\nUser:".to_string()];
    std::hint::black_box(pool.install(|| {
        let t = engine.assemble_for_probe(0, 0, "Warm-up.", &block).expect("warm");
        (t, engine.detokenise_for_probe(&answers[0], &stops).expect("warm"))
    }));
    let (prompts, texts) =
        counted(pool, "text", || ir_region_text(&engine, &block, &questions, &answers, &stops));
    let mut h = FNV;
    let mut tokens = 0;
    for p in &prompts {
        h = fnv_bytes(h, &fnv_f32(p).to_le_bytes());
        tokens += p.dim(1).expect("seq");
    }
    let th = texts.iter().fold(FNV, |h, t| fnv_bytes(h, t.as_bytes()));
    println!("text fnv={h:016x} tokens={tokens} answers={th:016x} last={:?}", texts.last());
}

fn main() {
    let mode = std::env::args().nth(1).unwrap_or_else(|| "tile2".into());
    // `FFAI_ARGUS_TILE_WORKERS=1` and `RAYON_NUM_THREADS=1` belong in the
    // environment, so the engine's tile loop stays on this thread.
    let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build().expect("pool");
    match mode.as_str() {
        "pre" => pre_mode(&pool),
        "frame" => frame_mode(&pool),
        "assemble" => assemble_mode(&pool),
        "text" => text_mode(&pool),
        "tile2" => tile_mode(&pool, "tile2", Some(2)),
        "tile" => tile_mode(&pool, "tile", None),
        "prefill160" => prefill_mode(&pool, "prefill160", Some(SHORT)),
        "prefill" => prefill_mode(&pool, "prefill", None),
        "decode160" => decode_mode(&pool, "decode160", Some(SHORT), None),
        "decode1142" => decode_mode(&pool, "decode1142", None, Some(6)),
        "decode" => decode_mode(&pool, "decode", None, None),
        "generate" => generate_mode(&pool),
        "caption_lite" => caption_mode(&pool, "caption_lite", &lite_engine(1, 3), 4),
        "caption" => caption_mode(&pool, "caption", &full_engine(), 16),
        other => {
            eprintln!(
                "usage: ir_argus pre|frame|assemble|text|tile2|prefill160|decode160|decode1142|generate|\
                 caption_lite|tile|prefill|decode|caption (got {other})"
            );
            std::process::exit(2);
        }
    }
}
