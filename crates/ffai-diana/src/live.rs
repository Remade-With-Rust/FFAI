//! LIVE: streaming detection over a frame sequence.
//!
//! The function is the loop, not the model. A [`LiveSession`] wraps ANY
//! [`DetectEngine`] and never reaches inside it, adding the one thing a
//! stream needs that a single image does not: **the ability to not run.**
//!
//! # Why a gate exists here and nowhere else in Diana
//!
//! Diana's per-image path has no gate site at all. It is a fixed-compute
//! feedforward graph — a blank wall and a crowded street cost identical
//! FLOPs — with no search, no null arm and no per-unit trial to skip. The
//! only conditional in the hot path is optional NMS, off by default because
//! the one2one head is NMS-free.
//!
//! Across FRAMES the picture inverts. The expensive arm is the entire
//! forward pass, and the cheap signal — did the picture change — is directly
//! observable from the input, costs a single pass over pixels, and needs no
//! ground truth to evaluate. That is the whole argument for putting the gate
//! here.
//!
//! # The signal, and the mistake not to repeat
//!
//! Carmenta shipped this pattern first and **revised it after measurement**.
//! Its v1 used mean absolute pixel difference against a threshold of 2.0, and
//! a bench caught the gate swallowing real changes: the signal for a genuine
//! event was ~2.3 against a ~0.9 noise floor. Separated by a hair, so any
//! threshold either admitted noise or dropped events.
//!
//! The fix was to change the STATISTIC, not tune the constant: count the
//! FRACTION of pixels that move by more than a per-pixel delta the noise can
//! never cross. Sensor noise of plus or minus one level crosses a delta of 8
//! never; a real object moving crosses it on thousands of pixels. That
//! separates the two classes by orders of magnitude instead of a hair.
//!
//! This module inherits the lesson, not the constants — Carmenta gates on
//! text, which is small, static and high-contrast, while detection gates on
//! objects, which are large and can move behind low contrast.
//!
//! **And it inherited the lesson incompletely the first time.** The delta was
//! harvested on UNCOMPRESSED frames and shipped at 8, where it looked
//! flawless: sensor noise moved 0.000000 % of pixels past it. On real encoded
//! video — the content this feature exists for — codec noise moves 9.55 %,
//! and the gate skips nothing. The harvest was right about the STATISTIC and
//! wrong about the CONTENT it was harvested on. See [`DEFAULT_PIXEL_DELTA`].

use ffai_core::engine::{DetectEngine, DetectOptions};
use ffai_core::error::Result;
use ffai_core::types::{DetectOutput, ImageBuffer, PixelFormat};

/// Fraction of pixels that must move by more than [`LiveConfig::pixel_delta`]
/// for a frame to count as changed.
///
/// Harvested, not chosen — see `examples/live_harvest.rs`.
pub const DEFAULT_CHANGE_FRACTION: f32 = 0.002;

/// Per-pixel grayscale delta that counts as a changed pixel.
///
/// **32, raised from 8 after testing on real compressed video — the content
/// this feature exists to serve.**
///
/// 8 was harvested on UNCOMPRESSED frames, where it separated perfectly:
/// plus-or-minus 6 levels of sensor noise moved 0.000000 % of pixels past it
/// while a one-pixel shift moved 63 %. On a real encoded clip it fails
/// outright, because a codec re-quantises every frame and a "static" scene
/// is not static in pixels:
///
/// | delta | worst static (codec noise) | weakest real motion | separates? |
/// |---:|---:|---:|---|
/// | **8** | **9.55 %** | 1.73 % | **NO** |
/// | 16 | 0.70 % | 1.61 % | barely, 2.3x |
/// | 24 | 0.056 % | 1.51 % | 27x |
/// | **32** | **0.0022 %** | **1.42 %** | **647x** |
/// | 48 | 0.0000 % | 0.97 % | yes |
///
/// Measured on `corpora/clips/diana-video`, whose clips are encoded and
/// decoded with the same `cv2` path Ultralytics ingests video through, and
/// which record WHICH frames genuinely moved — so codec noise and real change
/// are told apart by construction rather than by eye.
///
/// End to end on the corpus, model runs over 48 frames:
///
/// | clip | delta 8 | delta 32 |
/// |---|---|---|
/// | static (no real motion) | 8 ran, 40 gated | **2 ran, 46 gated** |
/// | walk | 39 ran, 9 gated | 33 ran, 15 gated |
/// | pan (every frame moves) | 48 ran, 0 gated | 48 ran, 0 gated |
///
/// **Four times the model runs a static compressed clip needs.** Not a total
/// failure — the worst-case frame reading of 9.55 % suggested the gate would
/// skip nothing, and the distribution is milder than its worst frame, which
/// is a correction worth keeping: codec noise SPIKES at some frames rather
/// than sitting high on all of them, and it is the spikes that cost the runs.
/// `pan` gating nothing at both deltas is the control — every frame there
/// genuinely moved.
///
/// 32 keeps the uncompressed case intact — sensor noise still moves
/// 0.000000 % past it, a one-pixel shift moves 26 %, which is 130x the
/// default threshold. One constant serves both, and it is the compressed
/// class that constrains it.
pub const DEFAULT_PIXEL_DELTA: u8 = 32;

#[derive(Debug, Clone)]
pub struct LiveConfig {
    pub change_fraction: f32,
    pub pixel_delta: u8,
    /// Process every Nth frame (1 = consider every frame).
    pub sample_every: usize,
    /// Re-run regardless after this many consecutive gated frames.
    ///
    /// A gate that can never expire will serve a stale result forever if the
    /// signal is blind to some real change — a slow drift that never crosses
    /// the delta on enough pixels at once. This bounds that failure to a
    /// known number of frames instead of leaving it unbounded.
    pub max_gated_run: usize,
}

impl Default for LiveConfig {
    fn default() -> Self {
        Self {
            change_fraction: DEFAULT_CHANGE_FRACTION,
            pixel_delta: DEFAULT_PIXEL_DELTA,
            sample_every: 1,
            max_gated_run: 30,
        }
    }
}

/// Per-session counters. Deterministic, and the numbers any gate claim reads.
#[derive(Debug, Clone, Default)]
pub struct LiveStats {
    /// Frames handed to [`LiveSession::process`].
    pub frames: usize,
    /// Frames that ran the model.
    pub processed: usize,
    /// Frames served from the previous result by the change gate.
    pub gated: usize,
    /// Frames skipped by the sampler before the gate saw them.
    pub sampled_out: usize,
    /// Times `max_gated_run` forced a run the signal would have gated.
    pub forced: usize,
}

impl LiveStats {
    /// Fraction of frames that never touched the model. This is the prize.
    #[must_use] 
    pub fn skip_rate(&self) -> f32 {
        if self.frames == 0 {
            return 0.0;
        }
        (self.gated + self.sampled_out) as f32 / self.frames as f32
    }
}

/// Fraction of pixels differing by more than `delta` grayscale levels.
///
/// The cheap arm. One pass, no allocation, integer compares — it must stay
/// far below the cost of the model or the gate pays for itself and nothing
/// more.
///
/// **Measured at 0.2 % of a detect — at 428x640.** This is O(pixels) and the
/// figure does NOT transfer to larger frames by assumption: 1920x1080 is 7x
/// the work. An attempt to verify it at 1080p on MOT17 was defeated by a box
/// reading a 4.7x spread across eight ABBA runs, so at that resolution the
/// cost is currently UNKNOWN rather than small. Returns 1.0 for a size or format change, which is not a "difference"
/// so much as a different picture, and must never be gated.
#[must_use] 
pub fn changed_fraction(prev: &ImageBuffer, cur: &ImageBuffer, delta: u8) -> f32 {
    if prev.width != cur.width || prev.height != cur.height || prev.format != cur.format {
        return 1.0;
    }
    let step = match cur.format {
        PixelFormat::Gray8 => 1,
        PixelFormat::Rgb8 => 3,
        PixelFormat::Rgba8 => 4,
    };
    let n = (cur.width as usize) * (cur.height as usize);
    if n == 0 {
        return 0.0;
    }
    // Compare the first channel only. A green-only change with red and blue
    // held is not a thing a camera produces, and one channel is a third of
    // the memory traffic — which matters because this runs on every frame,
    // including the ones it saves.
    changed_pixels(&prev.data, &cur.data, n, step, delta) as f32 / n as f32
}

/// How many of the first `n` pixels moved by more than `delta` in their first
/// channel. The channels lie `step` bytes apart.
fn changed_pixels(prev: &[u8], cur: &[u8], n: usize, step: usize, delta: u8) -> usize {
    #[cfg(target_arch = "x86_64")]
    if crate::silu::avx2_enabled() {
        // Whole pixels present in both frames: a frame shorter than its
        // dimensions say still reaches the scalar loop's bounds checks.
        let blocks = n.min(prev.len() / step).min(cur.len() / step) / BLOCK;
        // SAFETY: `avx2_enabled()` verified AVX2 at runtime.
        #[allow(unsafe_code)]
        let same = unsafe {
            match step {
                1 => unchanged_avx2::<1>(prev, cur, blocks, delta),
                3 => unchanged_avx2::<3>(prev, cur, blocks, delta),
                4 => unchanged_avx2::<4>(prev, cur, blocks, delta),
                _ => return changed_scalar(prev, cur, 0..n, step, delta),
            }
        };
        let done = blocks * BLOCK;
        return done - same + changed_scalar(prev, cur, done..n, step, delta);
    }
    changed_scalar(prev, cur, 0..n, step, delta)
}

/// [`changed_pixels`] over a range of pixels, one at a time.
fn changed_scalar(prev: &[u8], cur: &[u8], pixels: std::ops::Range<usize>, step: usize, delta: u8) -> usize {
    pixels.filter(|i| prev[i * step].abs_diff(cur[i * step]) > delta).count()
}

/// Pixels in one block of [`unchanged_avx2`].
#[cfg(target_arch = "x86_64")]
const BLOCK: usize = 32;

/// `FIRST_OF_THREE[r]` keeps the bytes of the `r`-th register of a block that
/// start a three-byte pixel. The three sets do not meet, so an OR of the three
/// registers holds one byte of each of the 32 pixels.
#[cfg(target_arch = "x86_64")]
const FIRST_OF_THREE: [[u8; BLOCK]; 3] = {
    let mut m = [[0u8; BLOCK]; 3];
    let mut i = 0;
    while i < 3 * BLOCK {
        if i % 3 == 0 {
            m[i / BLOCK][i % BLOCK] = 0xFF;
        }
        i += 1;
    }
    m
};

/// How many pixels of the first `blocks` blocks of 32 moved by at most `delta`
/// in their first channel; pixels are `STEP` (1, 3 or 4) bytes.
///
/// The order of the 32 bytes gathered from a block does not matter, only that
/// both frames use the same one. A byte is unchanged when `min(|a - b|, delta)`
/// is `|a - b|`; the matches are counted in byte lanes, which are emptied
/// before they can pass 255.
///
/// aarch64 and wasm32 keep the scalar loop.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(unsafe_code)]
fn unchanged_avx2<const STEP: usize>(prev: &[u8], cur: &[u8], blocks: usize, delta: u8) -> usize {
    #[allow(clippy::wildcard_imports)]
    use std::arch::x86_64::*;

    assert!(matches!(STEP, 1 | 3 | 4), "live: pixels of 1, 3 or 4 bytes");
    let bytes = blocks * BLOCK * STEP;
    let (prev, cur) = (&prev[..bytes], &cur[..bytes]);

    // SAFETY: each mask is 32 bytes.
    let masks = FIRST_OF_THREE.each_ref().map(|m| unsafe { _mm256_loadu_si256(m.as_ptr().cast()) });
    let low = _mm256_set1_epi32(0xFF);
    let firsts = |src: &[u8], block: usize| {
        // SAFETY: callers pass `block < blocks` and `r < STEP`, so the load
        // ends within the `blocks * 32 * STEP` bytes both slices hold.
        let load = |r: usize| unsafe { _mm256_loadu_si256(src.as_ptr().add((block * STEP + r) * BLOCK).cast()) };
        match STEP {
            1 => load(0),
            3 => {
                let part = |r: usize| _mm256_and_si256(load(r), masks[r]);
                _mm256_or_si256(_mm256_or_si256(part(0), part(1)), part(2))
            }
            _ => {
                let part = |r: usize| _mm256_and_si256(load(r), low);
                let even = _mm256_or_si256(part(0), _mm256_slli_epi32::<16>(part(2)));
                let odd = _mm256_or_si256(_mm256_slli_epi32::<8>(part(1)), _mm256_slli_epi32::<24>(load(3)));
                _mm256_or_si256(even, odd)
            }
        }
    };

    let delta = _mm256_set1_epi8(i8::from_ne_bytes([delta]));
    let mut total = _mm256_setzero_si256();
    let mut block = 0;
    while block < blocks {
        let mut lanes = _mm256_setzero_si256();
        for b in block..blocks.min(block + 255) {
            let (p, c) = (firsts(prev, b), firsts(cur, b));
            let moved = _mm256_or_si256(_mm256_subs_epu8(p, c), _mm256_subs_epu8(c, p));
            // A match is -1 in its lane.
            lanes = _mm256_sub_epi8(lanes, _mm256_cmpeq_epi8(_mm256_min_epu8(moved, delta), moved));
        }
        total = _mm256_add_epi64(total, _mm256_sad_epu8(lanes, _mm256_setzero_si256()));
        block += 255;
    }
    let mut sums = [0u64; 4];
    // SAFETY: `sums` is 32 bytes.
    unsafe { _mm256_storeu_si256(sums.as_mut_ptr().cast(), total) };
    sums.iter().sum::<u64>() as usize
}

/// A streaming detection session over an ordered frame sequence.
pub struct LiveSession<E: DetectEngine + ?Sized> {
    engine: std::sync::Arc<E>,
    cfg: LiveConfig,
    opts: DetectOptions,
    prev: Option<ImageBuffer>,
    last: Option<DetectOutput>,
    gated_run: usize,
    stats: LiveStats,
}

impl<E: DetectEngine + ?Sized> LiveSession<E> {
    pub fn new(engine: std::sync::Arc<E>, cfg: LiveConfig, opts: DetectOptions) -> Self {
        Self {
            engine,
            cfg,
            opts,
            prev: None,
            last: None,
            gated_run: 0,
            stats: LiveStats::default(),
        }
    }

    #[must_use] 
    pub fn stats(&self) -> &LiveStats {
        &self.stats
    }

    /// Feed the next frame, in order.
    ///
    /// Returns the detections for it — either freshly computed, or the
    /// previous result reused. **A gated frame returns the PREVIOUS output
    /// verbatim**, which is what makes the gate an output stabiliser as well
    /// as a saving: an unchanged frame cannot churn, because nothing
    /// re-rolled the model.
    pub fn process(&mut self, frame: &ImageBuffer) -> Result<DetectOutput> {
        self.stats.frames += 1;

        // Sampler, ahead of the gate: a frame we never look at costs nothing,
        // not even the diff.
        if self.cfg.sample_every > 1 && (self.stats.frames - 1) % self.cfg.sample_every != 0
            && let Some(prev) = &self.last {
                self.stats.sampled_out += 1;
                return Ok(prev.clone());
            }
            // No previous result to serve; fall through and run.

        let gate = match (&self.prev, &self.last) {
            (Some(p), Some(l)) => {
                let f = changed_fraction(p, frame, self.cfg.pixel_delta);
                if f < self.cfg.change_fraction {
                    if self.gated_run + 1 >= self.cfg.max_gated_run {
                        self.stats.forced += 1;
                        None
                    } else {
                        Some(l.clone())
                    }
                } else {
                    None
                }
            }
            _ => None,
        };

        if let Some(out) = gate {
            self.gated_run += 1;
            self.stats.gated += 1;
            // The reference frame is NOT updated on a gated frame. Comparing
            // against the last PROCESSED frame is what stops a slow drift
            // from being gated forever one imperceptible step at a time.
            return Ok(out);
        }

        let out = self.engine.detect(frame, &self.opts)?;
        self.stats.processed += 1;
        self.gated_run = 0;
        self.prev = Some(frame.clone());
        self.last = Some(out.clone());
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ffai_core::engine::{EngineInfo, EngineStatus, Task};
    use ffai_core::types::Detection;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    /// Counts calls and returns a different box each time, so a reused result
    /// is distinguishable from a recomputed one.
    struct Counting(AtomicUsize, Vec<String>);

    impl DetectEngine for Counting {
        fn info(&self) -> EngineInfo {
            EngineInfo {
                name: "counting".into(),
                task: Task::Detect,
                status: EngineStatus::Experimental,
                description: "test double".into(),
            }
        }
        fn class_names(&self) -> &[String] {
            &self.1
        }
        fn detect(&self, _i: &ImageBuffer, _o: &DetectOptions) -> Result<DetectOutput> {
            let n = self.0.fetch_add(1, Ordering::Relaxed) as f32;
            Ok(DetectOutput {
                detections: vec![Detection {
                    x0: n,
                    y0: n,
                    x1: n + 1.0,
                    y1: n + 1.0,
                    class_id: 0,
                    confidence: 0.9,
                    track_id: None,
                }],
                letterbox: None,
            })
        }
    }

    fn frame(w: u32, h: u32, fill: u8) -> ImageBuffer {
        ImageBuffer {
            width: w,
            height: h,
            format: PixelFormat::Rgb8,
            data: vec![fill; (w * h * 3) as usize],
        }
    }

    /// Every pixel size, tails, more blocks than a byte lane can count, and
    /// deltas at both ends: the same count as the scalar loop.
    #[test]
    fn changed_pixels_matches_scalar() {
        let mut seed = 5u32;
        let mut noise = |n: usize| -> Vec<u8> {
            (0..n)
                .map(|_| {
                    seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    (seed >> 24) as u8
                })
                .collect()
        };
        for step in [1usize, 3, 4] {
            for n in [0usize, 1, 31, 32, 33, 95, 640, 300 * 32 + 7] {
                let a = noise(n * step);
                // Near `a`, equal to `a`, and unrelated to it.
                let near: Vec<u8> = a.iter().zip(noise(n * step)).map(|(&v, d)| v.wrapping_add(d % 67)).collect();
                for b in [near, a.clone(), noise(n * step)] {
                    for delta in [0u8, 1, 32, 127, 128, 254, 255] {
                        let want = changed_scalar(&a, &b, 0..n, step, delta);
                        assert_eq!(changed_pixels(&a, &b, n, step, delta), want, "step {step} n {n} delta {delta}");
                    }
                }
            }
        }
    }

    #[test]
    fn unchanged_frames_are_gated_and_cannot_churn() {
        let eng = Arc::new(Counting(AtomicUsize::new(0), vec!["thing".into()]));
        let mut s = LiveSession::new(eng.clone(), LiveConfig::default(), DetectOptions::default());
        let f = frame(64, 64, 100);

        let first = s.process(&f).unwrap();
        for _ in 0..10 {
            let out = s.process(&f).unwrap();
            // Byte-identical to the first result, not merely similar: the
            // gate's whole value as a stabiliser is that nothing re-rolled.
            assert_eq!(out.detections[0].x0, first.detections[0].x0, "gated frame churned");
        }
        assert_eq!(s.stats().processed, 1, "model ran more than once on a static stream");
        assert_eq!(s.stats().gated, 10);
        assert!((s.stats().skip_rate() - 10.0 / 11.0).abs() < 1e-6);
    }

    /// Noise below the per-pixel delta must not defeat the gate — this is the
    /// property Carmenta's v1 statistic lacked.
    #[test]
    fn sub_delta_noise_still_gates() {
        let eng = Arc::new(Counting(AtomicUsize::new(0), vec!["thing".into()]));
        let mut s = LiveSession::new(eng, LiveConfig::default(), DetectOptions::default());
        let base = frame(64, 64, 100);
        s.process(&base).unwrap();
        let mut noisy = base.clone();
        for (i, p) in noisy.data.iter_mut().enumerate() {
            *p = if i % 2 == 0 { 100 + 4 } else { 100 - 4 }; // ±4, far under DEFAULT_PIXEL_DELTA
        }
        s.process(&noisy).unwrap();
        assert_eq!(s.stats().processed, 1, "sub-delta noise defeated the gate");
    }

    #[test]
    fn a_real_change_is_not_gated() {
        let eng = Arc::new(Counting(AtomicUsize::new(0), vec!["thing".into()]));
        let mut s = LiveSession::new(eng, LiveConfig::default(), DetectOptions::default());
        let a = frame(64, 64, 100);
        s.process(&a).unwrap();
        let mut b = a.clone();
        // A 16x16 block moves well past the delta: 256 of 4096 pixels = 6.25%,
        // far above the 0.2% threshold.
        for y in 0..16 {
            for x in 0..16 {
                b.data[((y * 64 + x) * 3) as usize] = 200;
            }
        }
        s.process(&b).unwrap();
        assert_eq!(s.stats().processed, 2, "a real change was gated");
    }

    #[test]
    fn size_change_is_never_gated() {
        let eng = Arc::new(Counting(AtomicUsize::new(0), vec!["thing".into()]));
        let mut s = LiveSession::new(eng, LiveConfig::default(), DetectOptions::default());
        s.process(&frame(64, 64, 100)).unwrap();
        s.process(&frame(32, 32, 100)).unwrap();
        assert_eq!(s.stats().processed, 2, "a resolution change was gated");
    }

    /// An unbounded gate serves a stale result forever if the signal is blind
    /// to a real change. `max_gated_run` bounds that.
    #[test]
    fn gate_expires_after_max_run() {
        let eng = Arc::new(Counting(AtomicUsize::new(0), vec!["thing".into()]));
        let cfg = LiveConfig { max_gated_run: 4, ..Default::default() };
        let mut s = LiveSession::new(eng, cfg, DetectOptions::default());
        let f = frame(32, 32, 50);
        for _ in 0..10 {
            s.process(&f).unwrap();
        }
        assert!(s.stats().forced > 0, "the gate never expired");
        assert!(s.stats().processed > 1, "a blind gate ran the model only once in 10 frames");
    }
}
