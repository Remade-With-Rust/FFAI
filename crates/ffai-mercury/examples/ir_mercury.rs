//! The Ir instrument for Mercury: one public operation per mode, framed for callgrind.
//!
//! ```sh
//! # under WSL, from the repository root (the corpora live there)
//! RAYON_NUM_THREADS=1 valgrind --tool=callgrind --collect-atstart=no \
//!     --toggle-collect='*ir_region_asr*' target/release/examples/ir_mercury asr
//! ```
//!
//! | mode | region | the operation |
//! |---|---|---|
//! | `asr` | `ir_region_asr` | transcribe a 1.9 s clip, whisper-tiny.en, default options (10 s context) |
//! | `asr30` | `ir_region_asr` | transcribe a 14.4 s clip (30 s context, more tokens) |
//! | `tts` | `ir_region_tts` | one Harvard sentence, text to samples, piper lessac-medium, seed 7 |
//! | `diarize` | `ir_region_diarize` | speaker turns of 4.5 s of a two-speaker conversation (ECAPA-TDNN) |
//! | `align` | `ir_region_align` | word timestamps for a 1.9 s clip and its transcript (wav2vec2) |
//! | `mel` | `ir_region_mel` | the log-mel spectrogram of one full 30 s window |
//! | `vad` | `ir_region_vad` | speech regions of the four long-form recordings, packed into windows |
//! | `cluster` | `ir_region_cluster` | cluster 240 speaker embeddings (3 minutes at the default hop) |
//! | `phon` | `ir_region_phon` | 200 Harvard sentences, text to phoneme ids |
//! | `lex` | `ir_region_lex` | load the pronunciation dictionary |
//! | `voice` | `ir_region_voice` | load a piper voice from its `.onnx` |
//!
//! Every mode warms up OUTSIDE the region, so the count is one steady-state
//! call and not the lazy weight load; `lex` and `voice` are loads and are the
//! exception by design.
//!
//! The main thread is made the rayon pool's only worker (`use_current_thread`),
//! so every `par_*` beneath the region runs on the thread callgrind toggles.
//! Without that the pool's worker would do the work and the region would count
//! nothing but the wait.
//!
//! The line on stdout carries the work-parity anchors: an FNV-1a hash of the
//! region's output and its item counts. If one moves, the experiment changed,
//! not the code. No region function contains a closure: a closure's symbol
//! would match the toggle pattern too and switch collection off again.

use std::hint::black_box;
use std::path::{Path, PathBuf};

use ffai_core::engine::{AsrEngine, AsrOptions};
use ffai_core::types::{AudioBuffer, TimedSegment, Transcript};
use ffai_mercury::WhisperCandle;
use ffai_mercury::asr::aligner::{Aligner, DEFAULT_MODEL as ALIGN_MODEL};
use ffai_mercury::asr::diarize::{self, SpeakerTurn};
use ffai_mercury::asr::diarizer::{DEFAULT_MODEL as DIARIZE_MODEL, Diarizer};
use ffai_mercury::asr::mel::{MelChunk, MelSpectrogram, N_SAMPLES};
use ffai_mercury::asr::vad::{self, VadWindow};
use ffai_mercury::tts::lexicon::Lexicon;
use ffai_mercury::tts::phonemize::Phonemizer;
use ffai_mercury::tts::vits::{SynthesisOptions, Vits};

type Res<T> = Result<T, Box<dyn std::error::Error>>;

const CLIPS: &str = "corpora/clips/librispeech-test-clean/audio";
const LONGFORM: &str = "corpora/clips/librispeech-longform/audio";
const CONVERSATION: &str = "corpora/clips/librispeech-diarization/audio/conv-01.wav";
const HARVARD: &str = "corpora/texts/harvard";
const SHORT_CLIP: &str = "6930-75918-0012.wav";
const LONG_CLIP: &str = "2094-142345-0009.wav";

// ---- the toggled regions ----------------------------------------------------

#[must_use]
#[inline(never)]
pub fn ir_region_asr(engine: &WhisperCandle, audio: &AudioBuffer, opts: &AsrOptions) -> Transcript {
    engine.transcribe(audio, opts).expect("transcribe")
}

#[must_use]
#[inline(never)]
pub fn ir_region_tts(
    g2p: &Phonemizer,
    vits: &Vits,
    text: &str,
    opts: &SynthesisOptions,
) -> Vec<f32> {
    let ipa = g2p.phonemize(text).expect("phonemize");
    let (ids, _unknown) = vits.id_map.sentence_to_ids(&ipa);
    vits.synthesize_ids(&ids, opts).expect("synthesize")
}

#[must_use]
#[inline(never)]
pub fn ir_region_diarize(
    d: &Diarizer,
    samples: &[f32],
    regions: &[TimedSegment<()>],
) -> Vec<SpeakerTurn> {
    d.diarize(samples, regions, 0.80, None)
}

#[must_use]
#[inline(never)]
pub fn ir_region_align(
    a: &Aligner,
    samples: &[f32],
    segments: &[TimedSegment<String>],
) -> Vec<TimedSegment<String>> {
    a.align_segments(samples, segments).expect("align")
}

#[must_use]
#[inline(never)]
pub fn ir_region_mel(m: &MelSpectrogram, samples: &[f32]) -> MelChunk {
    m.compute_window(samples, N_SAMPLES)
}

#[must_use]
#[inline(never)]
pub fn ir_region_vad(samples: &[f32]) -> (Vec<TimedSegment<()>>, Vec<VadWindow>) {
    let regions = vad::detect(samples, 0.5);
    let windows = vad::pack(&regions, 30.0);
    (regions, windows)
}

#[must_use]
#[inline(never)]
pub fn ir_region_cluster(embeddings: &[Vec<f32>]) -> Vec<usize> {
    diarize::cluster(embeddings, 0.80, None)
}

#[must_use]
#[inline(never)]
pub fn ir_region_phon(g2p: &Phonemizer, vits: &Vits, sentences: &[String]) -> Vec<Vec<i64>> {
    let mut out = Vec::with_capacity(sentences.len());
    for s in sentences {
        let ipa = g2p.phonemize(s).expect("phonemize");
        out.push(vits.id_map.sentence_to_ids(&ipa).0);
    }
    out
}

#[must_use]
#[inline(never)]
pub fn ir_region_lex(path: &Path) -> Lexicon {
    Lexicon::load(path).expect("lexicon")
}

#[must_use]
#[inline(never)]
pub fn ir_region_voice(onnx: &Path, config: &Path) -> Vits {
    Vits::load_onnx(onnx, config).expect("voice")
}

// ---- anchors ----------------------------------------------------------------

struct Fnv(u64);

impl Fnv {
    const fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }
    fn bytes(&mut self, b: &[u8]) {
        for &x in b {
            self.0 ^= u64::from(x);
            self.0 = self.0.wrapping_mul(0x0100_0000_01b3);
        }
    }
    fn f32s(&mut self, v: &[f32]) {
        for x in v {
            self.bytes(&x.to_bits().to_le_bytes());
        }
    }
    fn f64(&mut self, v: f64) {
        self.bytes(&v.to_bits().to_le_bytes());
    }
    fn segments(&mut self, segs: &[TimedSegment<String>]) {
        for s in segs {
            self.f64(s.start);
            self.f64(s.end);
            self.bytes(s.value.as_bytes());
        }
    }
}

// ---- fixtures ---------------------------------------------------------------

fn audio(path: impl AsRef<Path>) -> Res<AudioBuffer> {
    Ok(ffai_media::load_audio(path.as_ref())?)
}

fn cache() -> Res<PathBuf> {
    Ok(PathBuf::from(std::env::var("FFAI_CACHE")?).join("models"))
}

fn voice() -> Res<Vits> {
    Ok(Vits::load(&cache()?.join("piper-vits-lessac-medium"))?)
}

fn dictionary() -> Res<PathBuf> {
    Ok(cache()?.join("cmudict").join("cmudict.dict"))
}

/// The Harvard sentences, in name order.
fn sentences() -> Res<Vec<String>> {
    let mut paths: Vec<PathBuf> = std::fs::read_dir(HARVARD)?
        .map(|e| e.map(|e| e.path()))
        .collect::<Result<_, _>>()?;
    paths.retain(|p| p.extension().is_some_and(|e| e == "txt"));
    paths.sort();
    let mut out = Vec::with_capacity(paths.len());
    for p in &paths {
        out.push(std::fs::read_to_string(p)?.trim().to_string());
    }
    Ok(out)
}

/// `n` unit-scale 192-float vectors around five fixed voices, from a fixed
/// xorshift stream: same bits on every run and every machine.
fn embeddings(n: usize) -> Vec<Vec<f32>> {
    let mut s = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 40) as f32 / (1u64 << 24) as f32 - 0.5
    };
    let voices: Vec<Vec<f32>> = (0..5).map(|_| (0..192).map(|_| next()).collect()).collect();
    (0..n)
        .map(|i| {
            voices[(i / 12) % 5]
                .iter()
                .map(|v| v + 0.7 * next())
                .collect()
        })
        .collect()
}

fn main() -> Res<()> {
    let mode = std::env::args().nth(1).ok_or("usage: ir_mercury <mode>")?;
    rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .use_current_thread()
        .build_global()?;

    let mut h = Fnv::new();
    let anchors = match mode.as_str() {
        "asr" | "asr30" => {
            let clip =
                audio(Path::new(CLIPS).join(if mode == "asr" { SHORT_CLIP } else { LONG_CLIP }))?;
            let engine = WhisperCandle::new();
            let opts = AsrOptions::default();
            let warm = engine.transcribe(&clip, &opts)?;
            let out = ir_region_asr(&engine, &clip, &opts);
            h.segments(&out.segments);
            let text: Vec<&str> = out.segments.iter().map(|s| s.value.as_str()).collect();
            format!(
                "samples={} segments={} warm_eq={} text={:?}",
                clip.samples.len(),
                out.segments.len(),
                format!("{:?}", warm.segments) == format!("{:?}", out.segments),
                text.join(" ")
            )
        }
        "tts" => {
            let vits = voice()?;
            let g2p = Phonemizer::new(Lexicon::load(&dictionary()?)?);
            let text = sentences()?.swap_remove(0);
            let opts = SynthesisOptions {
                seed: 7,
                ..vits.defaults
            };
            let warm = ir_warm_tts(&g2p, &vits, &text, &opts)?;
            let out = ir_region_tts(&g2p, &vits, &text, &opts);
            h.f32s(&out);
            format!(
                "samples={} warm_eq={} text={text:?}",
                out.len(),
                warm == out
            )
        }
        "diarize" => {
            let clip = audio(CONVERSATION)?;
            // 8.4 s to 12.9 s: the speaker changes at 10.4 s.
            let samples = &clip.samples[134_400..206_400];
            let regions = vad::detect(samples, 0.5);
            let d = Diarizer::from_manifest_source(None, DIARIZE_MODEL, ffai_core::best_device())?;
            let warm = d.diarize(samples, &regions, 0.80, None);
            // The embeddings are cached by audio content; the region must
            // compute them.
            d.clear_embed_cache();
            let out = ir_region_diarize(&d, samples, &regions);
            for t in &out {
                h.bytes(format!("{t:?}").as_bytes());
            }
            let cached = d.embed_cache_len();
            let mut e = Fnv::new();
            let (feats, frames) = d.fbank_for(&samples[..24_000]);
            e.f32s(&d.embed_for(&feats, frames)?);
            format!(
                "regions={} windows={cached} turns={} warm_turns={} embed={:016x}",
                regions.len(),
                out.len(),
                warm.len(),
                e.0
            )
        }
        "align" => {
            let clip = audio(Path::new(CLIPS).join(SHORT_CLIP))?;
            let segments = [TimedSegment {
                start: 0.0,
                end: clip.duration_secs(),
                value: "It is annoyance then.".to_string(),
                confidence: None,
            }];
            let a = Aligner::from_manifest_source(None, ALIGN_MODEL, ffai_core::best_device())?;
            black_box(a.align_segments(&clip.samples, &segments)?);
            let out = ir_region_align(&a, &clip.samples, &segments);
            h.segments(&out);
            format!("samples={} words={}", clip.samples.len(), out.len())
        }
        "mel" => {
            let clip = audio(Path::new(LONGFORM).join("longform-01.wav"))?;
            let m = MelSpectrogram::new(80);
            black_box(m.compute_window(&clip.samples, N_SAMPLES));
            let out = ir_region_mel(&m, &clip.samples);
            h.f32s(&out.data);
            format!("mels={} frames={}", out.n_mels, out.n_frames)
        }
        "vad" => {
            let mut samples = Vec::new();
            for i in 1..=4 {
                samples
                    .extend(audio(Path::new(LONGFORM).join(format!("longform-0{i}.wav")))?.samples);
            }
            black_box(vad::detect(&samples[..16_000], 0.5));
            let (regions, windows) = ir_region_vad(&samples);
            for r in &regions {
                h.f64(r.start);
                h.f64(r.end);
            }
            for w in &windows {
                h.f64(w.start);
                h.f64(w.end);
            }
            format!(
                "samples={} regions={} windows={}",
                samples.len(),
                regions.len(),
                windows.len()
            )
        }
        "cluster" => {
            let e = embeddings(240);
            let labels = ir_region_cluster(&e);
            for &l in &labels {
                h.bytes(&(l as u64).to_le_bytes());
            }
            format!(
                "windows={} speakers={}",
                labels.len(),
                labels.iter().max().map_or(0, |m| m + 1)
            )
        }
        "phon" => {
            let vits = voice()?;
            let g2p = Phonemizer::new(Lexicon::load(&dictionary()?)?);
            let text = sentences()?;
            black_box(g2p.phonemize(&text[0])?);
            let out = ir_region_phon(&g2p, &vits, &text);
            let mut n = 0usize;
            for ids in &out {
                n += ids.len();
                for id in ids {
                    h.bytes(&id.to_le_bytes());
                }
            }
            format!("sentences={} ids={n}", out.len())
        }
        "lex" => {
            let path = dictionary()?;
            let lex = ir_region_lex(&path);
            for w in [
                "the", "birch", "canoe", "slid", "smooth", "planks", "zygote", "o'clock",
            ] {
                h.bytes(format!("{:?}", lex.lookup(w)).as_bytes());
            }
            // Every line's word in the order of the file, variants such as `the(2)`
            // among them, which the loader must not know.
            let mut all = Fnv::new();
            let mut found = 0usize;
            for line in String::from_utf8_lossy(&std::fs::read(&path)?).lines() {
                let word = line.split(' ').next().unwrap_or("").to_ascii_lowercase();
                all.bytes(word.as_bytes());
                for p in lex.lookup(&word).unwrap_or(&[]) {
                    all.bytes(p.symbol().as_bytes());
                    all.bytes(&[p.stress]);
                    found += 1;
                }
                all.bytes(b"\n");
            }
            format!("words={} phones={found} all={:016x}", lex.len(), all.0)
        }
        "voice" => {
            let manifest = ffai_mercury::manifests::resolve(None, "piper-vits-lessac-medium")?;
            let file = "en/en_US/lessac/medium/en_US-lessac-medium.onnx";
            let onnx = manifest
                .local_path(file)
                .ok_or("voice .onnx is not in the cache")?;
            let config = manifest
                .local_path(&format!("{file}.json"))
                .ok_or("voice config is not in the cache")?;
            let vits = ir_region_voice(&onnx, &config);
            let (m_p, logs_p, _) = vits.text_encoder(&[1, 0, 20, 0, 59, 0, 24, 0, 2])?;
            h.f32s(&m_p.flatten_all()?.to_vec1::<f32>()?);
            h.f32s(&logs_p.flatten_all()?.to_vec1::<f32>()?);
            format!("sample_rate={}", vits.sample_rate)
        }
        other => return Err(format!("unknown mode `{other}`").into()),
    };
    println!("anchors mode={mode} fnv={:016x} {anchors}", h.0);
    Ok(())
}

/// The warm-up twin of [`ir_region_tts`], outside the toggled symbol.
fn ir_warm_tts(
    g2p: &Phonemizer,
    vits: &Vits,
    text: &str,
    opts: &SynthesisOptions,
) -> Res<Vec<f32>> {
    let ids = vits.id_map.sentence_to_ids(&g2p.phonemize(text)?).0;
    Ok(vits.synthesize_ids(&ids, opts)?)
}
