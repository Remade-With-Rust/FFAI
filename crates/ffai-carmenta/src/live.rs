//! LIVE: streaming OCR over a frame sequence (mission plan §4.1).
//!
//! The function is the loop, not the model: a [`LiveSession`] wraps ANY
//! `OcrEngine` (it never reaches inside — the §2 independence contract) and
//! adds the three things a stream needs:
//!
//! - **Change gate**: a frame whose mean absolute pixel difference from the
//!   previous processed frame is below threshold reuses the previous result
//!   at zero model cost — which is also the v1 output stabilizer: an
//!   unchanged frame *cannot* churn, because it never re-rolls the model.
//! - **Sampler**: process every Nth frame; skipped frames cost nothing.
//! - **Timed segments**: output text becomes `TimedSegment<String>` spans
//!   (start = first frame that showed the text, end = first frame that
//!   didn't), rendered as SRT/VTT with the same shape Mercury's transcript
//!   converters use.
//!
//! Frame SOURCE is deliberately out of scope: v1 consumes decoded
//! `ImageBuffer`s in order (the CLI feeds it an image-sequence directory).
//! When rff publishes video ingest, `ffai-media::sample_frames` slots in
//! front of this unchanged — that decision is recorded in the mission plan
//! §9, not silently assumed.

use ffai_core::engine::{OcrEngine, OcrOptions};
use ffai_core::error::Result;
use ffai_core::types::{ImageBuffer, OcrOutput, TimedSegment};


#[derive(Debug, Clone)]
pub struct LiveConfig {
    /// Fraction of pixels that must differ by more than [`Self::pixel_delta`]
    /// grayscale levels for a frame to count as changed.
    ///
    /// Measured revision: v1 used mean absolute difference with threshold
    /// 2.0, and the screencast bench caught it swallowing REAL single-slot
    /// text changes (~2.3 mean diff against a ~0.9 noise floor — 9 OCR calls
    /// for 24 change events, stale text scored 12% CER). A changed-pixel
    /// FRACTION with a per-pixel delta the noise can never cross separates
    /// the classes by orders of magnitude instead of a hair: ±1-level noise
    /// crosses delta 8 never; one changed text line crosses it on thousands
    /// of pixels.
    pub change_fraction: f32,
    /// Per-pixel grayscale delta that counts as a changed pixel.
    pub pixel_delta: f32,
    /// Process every Nth frame (1 = every frame).
    pub sample_every: usize,
    /// Auto-ROI (mission plan §4.1): after calibration, run recognition on
    /// the learned horizontal text bands instead of the full frame, with a
    /// periodic full-frame sweep to catch new elements. Opt-in — landed
    /// because the observe-only harvest measured 100% box coverage at 38.8%
    /// of frame area on the screencast corpus (61% detection-pixel ceiling).
    pub auto_roi: bool,
    /// OCR calls spent calibrating (full-frame) before bands activate.
    pub calib_calls: usize,
    /// Every Nth OCR call runs full-frame anyway (new-element sweep, and the
    /// band set is rebuilt from its result).
    pub full_sweep_every: usize,
    /// Also dispatch a background sweep when the last one is older than this
    /// many seconds — call-count cadence alone lets a quiet-then-busy stream
    /// serve stale geometry.
    pub sweep_max_age_secs: f64,
}

impl Default for LiveConfig {
    fn default() -> Self {
        Self {
            change_fraction: 0.0005,
            pixel_delta: 8.0,
            sample_every: 1,
            auto_roi: false,
            calib_calls: 8,
            full_sweep_every: 10,
            sweep_max_age_secs: 10.0,
        }
    }
}

/// Per-session counters — the numbers the M-C2 gates read.
#[derive(Debug, Default, Clone)]
pub struct LiveStats {
    pub frames: usize,
    /// Frames that ran the full model.
    pub ocr_calls: usize,
    /// Frames served by the change gate.
    pub gated: usize,
    /// Frames skipped by the sampler.
    pub sampled_out: usize,
    /// OCR calls served by band (auto-ROI) recognition.
    pub roi_calls: usize,
    /// Bands actually re-recognized across all `roi_calls` (dirty bands).
    pub dirty_bands: usize,
    /// Wall seconds of each STEADY-STATE call (band recognition), for
    /// p50/p95 — the number the latency gate reads.
    pub call_secs: Vec<f64>,
    /// Wall seconds of calibration + synchronous full-frame calls — the
    /// `LOAD_S` of this loop: one-time/async-maintenance cost, reported
    /// beside steady p95, never inside it.
    pub full_secs: Vec<f64>,
    /// Background sweeps completed (band geometry refreshes).
    pub sweeps_landed: usize,
    /// Wall seconds from session start to the first non-empty output — the
    /// plan's time-to-first-text metric.
    pub first_text_secs: Option<f64>,
}

impl LiveStats {
    #[must_use] 
    pub fn percentile(&self, p: f64) -> Option<f64> {
        if self.call_secs.is_empty() {
            return None;
        }
        let mut v = self.call_secs.clone();
        v.sort_by(f64::total_cmp);
        Some(v[((v.len() - 1) as f64 * p).round() as usize])
    }
}

pub struct LiveSession {
    engine: std::sync::Arc<dyn OcrEngine + Send + Sync>,
    opts: OcrOptions,
    cfg: LiveConfig,
    prev_gray: Option<Vec<f32>>,
    /// Width and height of the frame before: `prev_gray` and `bands` are only
    /// about frames of this size.
    prev_size: (u32, u32),
    prev_out: OcrOutput,
    prev_text: String,
    /// Open span: (start time, text).
    open: Option<(f64, String)>,
    segments: Vec<TimedSegment<String>>,
    /// In-flight background full-frame sweep (band-geometry refresh). Its
    /// result replaces the band set when it lands; it is NEVER on the
    /// serving path — that is what moves full-frame cost out of steady p95.
    pending_sweep: Option<std::thread::JoinHandle<Result<OcrOutput>>>,
    /// The sweep in flight reads a frame of another size than the current one,
    /// or one from before the last full read: its result is dropped when it
    /// lands. (It keeps its place until then, so that there is never more than
    /// one.)
    sweep_outdated: bool,
    /// Wall time of the last dispatched sweep (or session start).
    last_sweep: std::time::Instant,
    /// Session start, for time-to-first-text.
    started: std::time::Instant,
    /// Auto-ROI bands with cached per-band output blocks (absolute coords),
    /// rebuilt on every full-frame call. The dirty-band gate re-recognizes
    /// ONLY bands whose pixels moved: on single-slot HUD changes that is 1/N
    /// of the frame's work.
    bands: Vec<Band>,
    pub stats: LiveStats,
}

#[derive(Clone)]
struct Band {
    y0: usize,
    y1: usize,
    /// Cached output for this band, bboxes in FRAME coordinates.
    cached: Vec<ffai_core::types::OcrBlock>,
}

/// Vertical slack added to each side of a calibrated band, as a fraction of
/// the band's own height.
///
/// Was a flat 8 px. The pad absorbs frame-to-frame jitter in a line's detected
/// extent and bounds how much of a glyph the band crop can clip, and both scale
/// with the line — so a constant is the wrong shape. Swept on the screencast
/// corpus, CER on change frames:
///
/// | frac | 0.0 | 0.12 | 0.25 | 0.29 | **0.33** | 0.36 | 0.40 | 0.50 | 0.65 |
/// |---|---|---|---|---|---|---|---|---|---|
/// | CRAFT | 1.74 | 1.74 | 1.77 | 1.74 | **1.43** | 1.47 | 1.54 | 2.47 | 3.42 |
///
/// A real basin, not a spike: three values inside it and a monotone rise on
/// both sides. Confirmed on the other detector rather than assumed to be
/// CRAFT-specific — mobile-det goes 1.83 % -> 1.80 % at the same setting.
///
/// **The cliff past ~0.45 is mechanical and worth knowing.** Bands are clamped
/// to the midpoint of the gap to their neighbour, so a large fraction grows a
/// band until its crop reaches halfway into the next line and the CRNN starts
/// reading two lines as one. Where that cliff sits therefore depends on the
/// corpus's line SPACING, and 0.33 leaves roughly 0.12 of margin on this one.
/// A denser corpus would want less; `FFAI_BAND_PAD` is the knob.
fn band_pad(span_h: usize) -> usize {
    static V: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    let frac = *V.get_or_init(|| {
        std::env::var("FFAI_BAND_PAD").ok().and_then(|v| v.parse().ok()).unwrap_or(0.33)
    });
    8.max((span_h as f32 * frac).round() as usize)
}

/// Build bands from a full-frame result and cache each band's blocks:
/// loose +-8 px unions of line y-bands (the harvest's construction), output
/// lines assigned to their band for the dirty-band cache.
fn calibrate_bands(full: &OcrOutput, frame_h: usize) -> Vec<Band> {
    // Merge only when RAW line ranges overlap — padding used to glue close
    // neighbours into multi-line bands, which locked them out of the
    // single-line fast path. Pads are clamped to the gap midpoint after, so
    // bands stay disjoint (the diff pass attributes each row to one band).
    let mut lines: Vec<(usize, usize)> = full
        .lines()
        .filter_map(|l| l.bbox.as_ref())
        .map(|b| {
            // A box can reach past the frame: its rows end where the frame does.
            let y0 = (b.y.max(0.0) as usize).min(frame_h);
            (y0, ((b.y + b.height) as usize).clamp(y0, frame_h))
        })
        .collect();
    // Taken by first row, a line can only overlap the span before it, so the
    // spans end up disjoint: a tall line beside several short ones takes them
    // all in, wherever it stood in the reading order.
    lines.sort_unstable();
    let mut raw: Vec<(usize, usize)> = Vec::with_capacity(lines.len());
    for (y0, y1) in lines {
        match raw.last_mut() {
            Some(last) if y0 < last.1 => last.1 = last.1.max(y1),
            _ => raw.push((y0, y1)),
        }
    }
    let mut spans = raw.clone();
    for i in 0..spans.len() {
        let lo = if i == 0 { 0 } else { raw[i - 1].1.midpoint(raw[i].0) };
        let hi = if i + 1 == spans.len() { frame_h } else { raw[i].1.midpoint(raw[i + 1].0) };
        // The pad absorbs frame-to-frame jitter in a line's detected extent,
        // and that jitter scales with the line — so a flat 8 px is the wrong
        // shape. It was tuned against CRAFT, whose many small word boxes union
        // into generous spans; DBNet's few line-level boxes union tightly, and
        // the same 8 px left its band crops clipping ascenders. Proportional,
        // with the old value as the floor.
        let pad = band_pad(raw[i].1.saturating_sub(raw[i].0));
        spans[i].0 = spans[i].0.saturating_sub(pad).max(lo);
        spans[i].1 = (spans[i].1 + pad).min(hi);
    }
    spans
        .into_iter()
        .map(|(y0, y1)| {
            let lines: Vec<_> = full.lines().filter(|l| middle_in(l, y0, y1)).cloned().collect();
            Band { y0, y1, cached: vec![ffai_core::types::OcrBlock { lines, bbox: None }] }
        })
        .collect()
}

/// Whether the middle of `line` is in rows `y0..y1`, which is what makes it a
/// line of the band there.
fn middle_in(line: &ffai_core::types::OcrLine, y0: usize, y1: usize) -> bool {
    line.bbox.as_ref().is_some_and(|b| {
        let c = b.y + b.height / 2.0;
        c >= y0 as f32 && c < y1 as f32
    })
}

/// The `known` bands brought up to date with the geometry of a sweep, whose
/// bands are disjoint as theirs are. Every known band is in the result once at
/// most, and so is its text:
///
/// - a swept band over no known one is new;
/// - a swept band over one known band widens it, and a second one over the same
///   band does too, so a band seen as two lines stays one;
/// - a swept band that only reaches into the padding of one known band, and is
///   a line of its own, also brings that line: the band then has two, and is
///   not read as a single one;
/// - a swept band over several leaves them as they are, each with its own text;
/// - a known band the sweep saw nothing of is gone.
///
/// The result is disjoint again: a band is only widened by rows that no other
/// one has.
fn merge_sweep(known: Vec<Band>, swept: Vec<Band>) -> Vec<Band> {
    let mut known: Vec<(Band, bool)> = known.into_iter().map(|band| (band, false)).collect();
    let mut bands = Vec::with_capacity(swept.len());
    for mut s in swept {
        let (y0, y1) = (s.y0, s.y1);
        let mut over = known.iter_mut().filter(|(k, _)| y0 < k.y1 && y1 > k.y0);
        match (over.next(), over.next()) {
            (None, _) => bands.push(s),
            (Some((k, seen)), None) => {
                // A swept band around all of the known one is the same place
                // seen larger, and its text is older than the band's.
                if y0 > k.y0 || y1 < k.y1 {
                    for block in &mut s.cached {
                        block.lines.retain(|l| !middle_in(l, k.y0, k.y1));
                    }
                    s.cached.retain(|block| !block.lines.is_empty());
                    let at = if y0 < k.y0 { 0 } else { k.cached.len() };
                    k.cached.splice(at..at, s.cached);
                }
                k.y0 = k.y0.min(y0);
                k.y1 = k.y1.max(y1);
                *seen = true;
            }
            (Some((_, first)), Some((_, second))) => {
                *first = true;
                *second = true;
                over.for_each(|(_, seen)| *seen = true);
            }
        }
    }
    bands.extend(known.into_iter().filter_map(|(band, seen)| seen.then_some(band)));
    bands.sort_by_key(|band| band.y0);
    bands
}

/// 2x2-decimated grayscale plane for the change gate (see `push_frame`). The
/// first thing done with a frame, so it is what refuses one without pixels or
/// whose buffer is shorter than its size claims.
fn decimated_gray(img: &ImageBuffer) -> Result<Vec<f32>> {
    crate::image::checked_pixels(img)?;
    let (w, h) = (img.width as usize, img.height as usize);
    let bpp = img.format.bytes_per_pixel();
    // Every second row, and in it the first pixel of every pair (an odd width
    // ends on a pair of one). A row is appended whole: a buffer cleared first
    // would cost more than the loop saves.
    let mut out = Vec::with_capacity(w.div_ceil(2) * h.div_ceil(2));
    for row in img.data[..w * h * bpp].chunks(2 * w * bpp) {
        let row = &row[..w * bpp];
        match img.format {
            ffai_core::types::PixelFormat::Gray8 => gray_pairs::<2>(row, |p| f32::from(p[0]), &mut out),
            ffai_core::types::PixelFormat::Rgb8 => gray_pairs::<6>(row, |p| crate::image::luma(p[0], p[1], p[2]), &mut out),
            ffai_core::types::PixelFormat::Rgba8 => gray_pairs::<8>(row, |p| crate::image::luma(p[0], p[1], p[2]), &mut out),
        }
    }
    Ok(out)
}

/// The grey of the first pixel of every pair of a row, `PAIR` bytes to a pair.
/// The size is a constant, so a pair is read without a length check.
fn gray_pairs<const PAIR: usize>(row: &[u8], gray: impl Fn(&[u8; PAIR]) -> f32, out: &mut Vec<f32>) {
    let (pairs, rest) = row.as_chunks::<PAIR>();
    out.extend(pairs.iter().map(&gray));
    if !rest.is_empty() {
        let mut last = [0; PAIR];
        last[..rest.len()].copy_from_slice(rest);
        out.push(gray(&last));
    }
}

/// Copy a horizontal band of rows out of a frame (any pixel format).
fn crop_rows(img: &ImageBuffer, y0: usize, y1: usize) -> ImageBuffer {
    let bpp = img.format.bytes_per_pixel();
    let stride = img.width as usize * bpp;
    let y1 = y1.min(img.height as usize);
    let y0 = y0.min(y1);
    ImageBuffer {
        width: img.width,
        height: (y1 - y0) as u32,
        format: img.format,
        data: img.data[y0 * stride..y1 * stride].to_vec(),
    }
}

impl LiveSession {
    pub fn new(
        engine: std::sync::Arc<dyn OcrEngine + Send + Sync>,
        opts: OcrOptions,
        cfg: LiveConfig,
    ) -> Self {
        Self {
            engine,
            opts,
            cfg,
            prev_gray: None,
            prev_size: (0, 0),
            prev_out: OcrOutput::default(),
            prev_text: String::new(),
            open: None,
            segments: Vec::new(),
            pending_sweep: None,
            sweep_outdated: false,
            last_sweep: std::time::Instant::now(),
            started: std::time::Instant::now(),
            bands: Vec::new(),
            stats: LiveStats::default(),
        }
    }

    /// Feed the next frame with its presentation time; returns the current
    /// (possibly reused) recognition result.
    pub fn push_frame(&mut self, img: &ImageBuffer, t_secs: f64) -> Result<&OcrOutput> {
        self.stats.frames += 1;
        let n = self.stats.frames;
        if self.cfg.sample_every > 1 && (n - 1) % self.cfg.sample_every != 0 {
            self.stats.sampled_out += 1;
            return Ok(&self.prev_out);
        }

        // DECIMATED diff (2x2): the gate is the every-frame cost, and at a
        // real 30 fps it must be sub-millisecond. Sampling every 2nd pixel
        // in both axes is 4x cheaper in convert+diff+memory; the metric is a
        // FRACTION, so thresholds carry over unchanged (a one-line change
        // still moves thousands of sampled pixels; +-1 noise still moves
        // none past pixel_delta).
        let w = img.width as usize;
        let gray = decimated_gray(img)?;
        // Another size is another picture: neither the pixels to compare with
        // nor the bands carry over, and the frame is read in full. The length
        // of the plane does not tell: 1280x720 and 720x1280 have the same.
        if self.prev_size != (img.width, img.height) {
            self.prev_size = (img.width, img.height);
            self.prev_gray = None;
            self.bands.clear();
            self.sweep_outdated = true;
        }

        // Harvest a finished background sweep: refresh band geometry.
        // Before the diff, which counts the changed pixels per band: the counts
        // must be about the bands that are read below.
        if self.pending_sweep.as_ref().is_some_and(std::thread::JoinHandle::is_finished)
            && let Some(handle) = self.pending_sweep.take()
                && let Ok(Ok(full)) = handle.join()
                && !self.sweep_outdated {
                    // GEOMETRY ONLY. The sweep ran on an older frame, so its
                    // TEXT is stale by construction — caching it clobbered
                    // fresh dirty-band re-reads and resurrected old text
                    // (measured: CER 8.74% vs 1.85%, a swallowed segment).
                    // Overlapping bands keep their current (fresher)
                    // caches; only genuinely new bands take the sweep's
                    // lines, and they'll re-read on their first dirty frame.
                    let swept = calibrate_bands(&full, img.height as usize);
                    self.bands = merge_sweep(std::mem::take(&mut self.bands), swept);
                    self.stats.sweeps_landed += 1;
                }

        let ws = w.div_ceil(2);
        let (mut global_changed, mut outside_changed) = (0usize, 0usize);
        let mut band_changed = vec![0usize; self.bands.len()];
        if let Some(prev) = &self.prev_gray {
            let delta = self.cfg.pixel_delta;
            for (i, (a, b)) in prev.iter().zip(&gray).enumerate() {
                if (a - b).abs() > delta {
                    global_changed += 1;
                    let y = (i / ws) * 2; // decimated row -> frame row
                    match self.bands.iter().position(|bd| y >= bd.y0 && y < bd.y1) {
                        Some(k) => band_changed[k] += 1,
                        None => outside_changed += 1,
                    }
                }
            }
        } else {
            global_changed = usize::MAX; // first frame of its size: always process
        }
        let frac = f64::from(self.cfg.change_fraction);
        if (global_changed as f64) < gray.len() as f64 * frac {
            self.stats.gated += 1;
            return Ok(&self.prev_out);
        }

        let bands_ready = self.cfg.auto_roi
            && !self.bands.is_empty()
            && self.stats.ocr_calls >= self.cfg.calib_calls;
        // Outside-band change: something appeared where no band is; the band
        // set is stale by construction — a sweep must run NOW, synchronously,
        // or the new element would be served stale.
        let new_element = global_changed != usize::MAX
            && (outside_changed as f64) >= gray.len() as f64 * frac;
        let use_bands = bands_ready && !new_element;

        // Periodic sweep: dispatched in the BACKGROUND on its schedule; the
        // serving path below stays on bands. At most one in flight.
        let sweep_stale =
            self.last_sweep.elapsed().as_secs_f64() > self.cfg.sweep_max_age_secs.max(0.1);
        if use_bands
            && self.pending_sweep.is_none()
            && ((self.stats.ocr_calls + 1) % self.cfg.full_sweep_every.max(1) == 0 || sweep_stale)
        {
            self.last_sweep = std::time::Instant::now();
            self.sweep_outdated = false;
            let engine = self.engine.clone();
            let opts = self.opts.clone();
            let frame = img.clone();
            self.pending_sweep =
                Some(std::thread::spawn(move || engine.recognize(&frame, &opts)));
        }

        let t0 = std::time::Instant::now();
        let out = if use_bands {
            self.stats.roi_calls += 1;
            // Re-recognize DIRTY bands only, IN PARALLEL (a multi-slot
            // change re-reads each dirty band independently); clean bands
            // answer from cache.
            use rayon::prelude::*;
            let dirty: Vec<usize> = (0..self.bands.len())
                .filter(|&k| {
                    // Decimated grid: a band's sampled population is 1/4.
                    let band_px = (self.bands[k].y1 - self.bands[k].y0) * w / 4;
                    (band_changed[k] as f64) >= (band_px as f64 * frac).max(1.0)
                })
                .collect();
            self.stats.dirty_bands += dirty.len();
            let engine = &self.engine;
            let opts = &self.opts;
            let fresh: Vec<(usize, Vec<ffai_core::types::OcrBlock>)> = dirty
                .par_iter()
                .map(|&k| -> Result<_> {
                    let (y0, y1) = (self.bands[k].y0, self.bands[k].y1);
                    let sub = crop_rows(img, y0, y1);
                    // Known geometry: a band holding exactly one line skips
                    // detection (the --psm-7 analog) — recognition is the
                    // only synchronous work; sweeps keep geometry honest.
                    let single =
                        self.bands[k].cached.iter().map(|b| b.lines.len()).sum::<usize>() == 1;
                    let band_opts =
                        OcrOptions { single_line: single, ..opts.clone() };
                    let band_out = engine.recognize(&sub, &band_opts)?;
                    let blocks = band_out
                        .blocks
                        .into_iter()
                        .map(|mut block| {
                            for line in &mut block.lines {
                                if let Some(b) = &mut line.bbox {
                                    b.y += y0 as f32;
                                }
                            }
                            block
                        })
                        .collect();
                    Ok((k, blocks))
                })
                .collect::<Result<Vec<_>>>()?;
            for (k, blocks) in fresh {
                self.bands[k].cached = blocks;
            }
            OcrOutput {
                blocks: self.bands.iter().flat_map(|b| b.cached.clone()).collect(),
                skew_degrees: None,
                turns: 0,
            }
        } else {
            let full = self.engine.recognize(img, &self.opts)?;
            self.bands = calibrate_bands(&full, img.height as usize);
            // These bands are newer than what a sweep in flight will find, which
            // would take away the band of the element that asked for this read.
            self.sweep_outdated = true;
            full
        };
        if use_bands {
            self.stats.call_secs.push(t0.elapsed().as_secs_f64());
        } else {
            self.stats.full_secs.push(t0.elapsed().as_secs_f64());
        }
        self.stats.ocr_calls += 1;

        let text = out.text();
        if self.stats.first_text_secs.is_none() && !text.is_empty() {
            self.stats.first_text_secs = Some(self.started.elapsed().as_secs_f64());
        }
        if text != self.prev_text {
            if let Some((start, prev)) = self.open.take()
                && !prev.is_empty() {
                    self.segments.push(TimedSegment { start, end: t_secs, value: prev, confidence: None });
                }
            if !text.is_empty() {
                self.open = Some((t_secs, text.clone()));
            }
            self.prev_text = text;
        }
        self.prev_gray = Some(gray);
        self.prev_out = out;
        Ok(&self.prev_out)
    }

    /// Close the session at `end_secs` and take the timed track.
    #[must_use] 
    pub fn finish(mut self, end_secs: f64) -> (Vec<TimedSegment<String>>, LiveStats) {
        if let Some((start, text)) = self.open.take()
            && !text.is_empty() {
                self.segments.push(TimedSegment { start, end: end_secs, value: text, confidence: None });
            }
        (self.segments, self.stats)
    }
}

/// Render timed OCR spans as SRT.
#[must_use] 
pub fn to_srt(segments: &[TimedSegment<String>]) -> String {
    let mut out = String::new();
    for (i, s) in segments.iter().enumerate() {
        out.push_str(&format!(
            "{}\n{} --> {}\n{}\n\n",
            i + 1,
            srt_time(s.start, ','),
            srt_time(s.end, ','),
            s.value
        ));
    }
    out
}

/// Render timed OCR spans as `WebVTT`.
#[must_use] 
pub fn to_vtt(segments: &[TimedSegment<String>]) -> String {
    let mut out = String::from("WEBVTT\n\n");
    for s in segments {
        out.push_str(&format!(
            "{} --> {}\n{}\n\n",
            srt_time(s.start, '.'),
            srt_time(s.end, '.'),
            s.value
        ));
    }
    out
}

fn srt_time(secs: f64, ms_sep: char) -> String {
    let ms = (secs.max(0.0) * 1000.0).round() as u64;
    format!(
        "{:02}:{:02}:{:02}{ms_sep}{:03}",
        ms / 3_600_000,
        ms / 60_000 % 60,
        ms / 1000 % 60,
        ms % 1000
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use ffai_core::engine::{EngineInfo, EngineStatus, Task};
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// A frame whose buffer is too short is an error, a frame without pixels as
    /// well, and the session goes on with the next one.
    #[test]
    fn a_short_frame_is_an_error() {
        let mut frame = ImageBuffer {
            width: 8,
            height: 6,
            format: ffai_core::types::PixelFormat::Rgb8,
            data: vec![7; 8 * 6 * 3],
        };
        let engine = std::sync::Arc::new(CountingEngine(AtomicUsize::new(0)));
        let mut session = LiveSession::new(engine, OcrOptions::default(), LiveConfig::default());
        frame.data.truncate(100);
        assert!(session.push_frame(&frame, 0.0).is_err());
        let empty = ImageBuffer { width: 0, height: 0, format: frame.format, data: vec![] };
        assert!(session.push_frame(&empty, 0.0).is_err());
        frame.data.resize(8 * 6 * 3, 7);
        assert!(session.push_frame(&frame, 0.1).is_ok());
    }

    /// The change gate's plane, against the sample-by-sample index it replaced:
    /// every format, odd and even sizes down to one pixel.
    #[test]
    fn decimated_gray_matches_the_indexed_loop() {
        use ffai_core::types::PixelFormat;
        for (w, h) in [(1usize, 1usize), (2, 1), (1, 4), (7, 5), (8, 6), (33, 3)] {
            for format in [PixelFormat::Gray8, PixelFormat::Rgb8, PixelFormat::Rgba8] {
                let bpp = format.bytes_per_pixel();
                let data: Vec<u8> = (0..w * h * bpp).map(|i| (i * 131 + i / 7) as u8).collect();
                let img = ImageBuffer { width: w as u32, height: h as u32, format, data };
                let mut want = Vec::new();
                for y in (0..h).step_by(2) {
                    for x in (0..w).step_by(2) {
                        let i = (y * w + x) * bpp;
                        want.push(if bpp == 1 {
                            f32::from(img.data[i])
                        } else {
                            0.299 * f32::from(img.data[i])
                                + 0.587 * f32::from(img.data[i + 1])
                                + 0.114 * f32::from(img.data[i + 2])
                        });
                    }
                }
                let got = decimated_gray(&img).unwrap();
                assert_eq!(got.len(), want.len(), "{w}x{h} {format:?}");
                assert!(got.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()), "{w}x{h} {format:?}");
            }
        }
    }

    /// Counts real calls; answers with a text derived from the frame's first
    /// pixel so tests can force "same pixels" vs "changed pixels".
    struct CountingEngine(AtomicUsize);

    impl OcrEngine for CountingEngine {
        fn info(&self) -> EngineInfo {
            EngineInfo {
                name: "counting".into(),
                task: Task::Ocr,
                status: EngineStatus::Experimental,
                description: String::new(),
            }
        }
        fn recognize(&self, img: &ImageBuffer, _o: &OcrOptions) -> Result<OcrOutput> {
            self.0.fetch_add(1, Ordering::Relaxed);
            Ok(OcrOutput::from_lines([format!("pixel {}", img.data[0])]))
        }
    }

    /// What an engine answers: one block of lines, each `(y, height, text)`.
    fn page_of(lines: &[(f32, f32, &str)]) -> OcrOutput {
        let lines = lines
            .iter()
            .map(|&(y, height, text)| ffai_core::types::OcrLine {
                text: text.into(),
                bbox: Some(ffai_core::types::BoundingBox { x: 0.0, y, width: 8.0, height }),
                ..Default::default()
            })
            .collect();
        OcrOutput {
            blocks: vec![ffai_core::types::OcrBlock { lines, bbox: None }],
            skew_degrees: None,
            turns: 0,
        }
    }

    /// Bands are disjoint, in order and never inside out, also for a tall line
    /// beside short ones that comes last and for a line below the frame.
    #[test]
    fn bands_are_disjoint_for_any_lines() {
        let rows = |lines: &[(f32, f32, &str)], h| {
            calibrate_bands(&page_of(lines), h).iter().map(|b| (b.y0, b.y1)).collect::<Vec<_>>()
        };
        // Apart: padded by 8 rows, the second one only to the middle of the gap.
        assert_eq!(rows(&[(30.0, 10.0, "b"), (0.0, 20.0, "a")], 64), [(0, 25), (25, 48)]);
        // The tall one takes both others in; its pad is a third of its 70 rows.
        assert_eq!(rows(&[(0.0, 10.0, "a"), (20.0, 10.0, "b"), (5.0, 65.0, "c")], 128), [(0, 93)]);
        assert_eq!(rows(&[(50.0, 14.0, "a"), (70.0, 10.0, "off")], 64), [(42, 64), (64, 64)]);
    }

    fn frame(v: u8) -> ImageBuffer {
        ImageBuffer {
            width: 8,
            height: 8,
            format: ffai_core::types::PixelFormat::Gray8,
            data: vec![v; 64],
        }
    }

    /// One full frame and what is read in it: its size and its lines.
    type Page = ((u32, u32), &'static [(f32, f32, &'static str)]);

    /// Reads the full frames it is given a script for, in that order, and takes
    /// everything else for the crop of a band: one line that says the crop's
    /// largest pixel, so that a test sees which pixels a band was last read from.
    struct ScriptedEngine(std::sync::Mutex<std::collections::VecDeque<Page>>);

    impl OcrEngine for ScriptedEngine {
        fn info(&self) -> EngineInfo {
            EngineInfo {
                name: "scripted".into(),
                task: Task::Ocr,
                status: EngineStatus::Experimental,
                description: String::new(),
            }
        }
        fn recognize(&self, img: &ImageBuffer, _o: &OcrOptions) -> Result<OcrOutput> {
            let mut script = self.0.lock().unwrap();
            if script.front().is_some_and(|page| page.0 == (img.width, img.height)) {
                return Ok(page_of(script.pop_front().unwrap().1));
            }
            let read = img.data.iter().max().unwrap().to_string();
            Ok(page_of(&[(0.0, img.height as f32, read.as_str())]))
        }
    }

    /// An auto-ROI session that uses its bands from the second frame on and
    /// sweeps on every `full_sweep_every`th read.
    fn scripted(script: &[Page], full_sweep_every: usize) -> LiveSession {
        let engine = ScriptedEngine(std::sync::Mutex::new(script.iter().copied().collect()));
        let cfg = LiveConfig {
            auto_roi: true,
            calib_calls: 1,
            full_sweep_every,
            sweep_max_age_secs: f64::INFINITY,
            ..LiveConfig::default()
        };
        LiveSession::new(std::sync::Arc::new(engine), OcrOptions::default(), cfg)
    }

    /// A black `width x height` frame with `rows` at `v`.
    fn striped((width, height): (u32, u32), rows: std::ops::Range<usize>, v: u8) -> ImageBuffer {
        let w = width as usize;
        let mut data = vec![0; w * height as usize];
        data[rows.start * w..rows.end * w].fill(v);
        ImageBuffer { width, height, format: ffai_core::types::PixelFormat::Gray8, data }
    }

    fn wait_for_sweep(s: &LiveSession) {
        while !s.pending_sweep.as_ref().expect("a sweep in flight").is_finished() {
            std::thread::yield_now();
        }
    }

    /// Nothing of the old size answers for a frame of a new one: not the bands'
    /// cached text, and not the pixels, though the two decimated planes of the
    /// second case are the same 1024 values.
    #[test]
    fn a_frame_of_another_size_is_read_afresh() {
        for (size, rows, v) in [((32, 32), 0..16, 200), ((128, 32), 0..8, 100)] {
            let mut s = scripted(&[((64, 64), &[(0.0, 16.0, "old")]), (size, &[(0.0, 16.0, "new")])], 100);
            assert_eq!(s.push_frame(&striped((64, 64), 0..16, 100), 0.0).unwrap().text(), "old");
            assert_eq!(s.push_frame(&striped(size, rows, v), 1.0).unwrap().text(), "new", "{size:?}");
        }
    }

    /// A sweep that read a frame of the old size says nothing about the new one.
    #[test]
    fn a_sweep_of_another_size_is_dropped() {
        let mut s = scripted(
            &[
                ((64, 64), &[(0.0, 16.0, "old")]),
                ((64, 64), &[(0.0, 16.0, "swept")]),
                ((32, 32), &[(0.0, 16.0, "new")]),
            ],
            2,
        );
        s.push_frame(&striped((64, 64), 0..16, 0), 0.0).unwrap();
        assert_eq!(s.push_frame(&striped((64, 64), 0..16, 100), 1.0).unwrap().text(), "100");
        wait_for_sweep(&s);
        assert_eq!(s.push_frame(&striped((32, 32), 0..16, 100), 2.0).unwrap().text(), "new");
        assert_eq!(s.stats.sweeps_landed, 0);
    }

    /// A sweep that began before a new element forced a full read does not know
    /// the element, and must not take its band away when it lands afterwards.
    #[test]
    fn a_sweep_older_than_a_full_read_is_dropped() {
        const SIZE: (u32, u32) = (64, 64);
        let mut s = scripted(
            &[
                (SIZE, &[(0.0, 16.0, "a")]),
                (SIZE, &[(0.0, 16.0, "a")]),
                (SIZE, &[(0.0, 16.0, "a"), (40.0, 16.0, "b")]),
            ],
            2,
        );
        s.push_frame(&striped(SIZE, 0..16, 0), 0.0).unwrap();
        s.push_frame(&striped(SIZE, 0..16, 100), 1.0).unwrap();
        wait_for_sweep(&s);
        // Out of sight for one frame: a sweep that is not finished yet.
        let sweep = s.pending_sweep.take();
        let with_b = |v| {
            let mut frame = striped(SIZE, 0..16, v);
            frame.data[40 * 64..56 * 64].fill(100);
            frame
        };
        assert_eq!(s.push_frame(&with_b(100), 2.0).unwrap().text(), "a\nb");
        s.pending_sweep = sweep;
        assert_eq!(s.push_frame(&with_b(200), 3.0).unwrap().text(), "200\n\nb");
        assert_eq!(s.stats.sweeps_landed, 0);
    }

    /// The frame on which a sweep lands is counted against the bands the sweep
    /// leaves, whether it found one more or one fewer than there were.
    #[test]
    fn a_landing_sweep_does_not_shift_the_changed_bands() {
        const SIZE: (u32, u32) = (64, 64);
        let run = |first, swept, rows: std::ops::Range<usize>| {
            let mut s = scripted(&[(SIZE, first), (SIZE, swept)], 2);
            s.push_frame(&striped(SIZE, rows.clone(), 0), 0.0).unwrap();
            s.push_frame(&striped(SIZE, rows.clone(), 100), 1.0).unwrap();
            wait_for_sweep(&s);
            let text = s.push_frame(&striped(SIZE, rows, 200), 2.0).unwrap().text();
            assert_eq!(s.stats.sweeps_landed, 1);
            text
        };
        assert_eq!(run(&[(0.0, 16.0, "a")], &[(0.0, 16.0, "a"), (40.0, 16.0, "b")], 0..16), "200\n\nb");
        assert_eq!(
            run(
                &[(0.0, 8.0, "a"), (24.0, 8.0, "b"), (48.0, 8.0, "c")],
                &[(24.0, 8.0, "b"), (48.0, 8.0, "c")],
                48..56,
            ),
            "b\n\n200"
        );
    }

    /// A sweep that sees the lines grouped in another way, or a row higher or
    /// lower, neither doubles the text of a band nor loses it.
    #[test]
    fn a_regrouping_sweep_keeps_every_text_once() {
        const SIZE: (u32, u32) = (64, 64);
        let cases: [(Page, Page, &str); 3] = [
            // One band is seen as two lines.
            ((SIZE, &[(0.0, 40.0, "ab")]), (SIZE, &[(0.0, 16.0, "a"), (24.0, 16.0, "b")]), "200"),
            // Two bands are seen as one line.
            ((SIZE, &[(0.0, 8.0, "a"), (24.0, 8.0, "b")]), (SIZE, &[(0.0, 32.0, "ab")]), "200\n\nb"),
            // The second of two touching bands is seen to reach into the first.
            (
                (SIZE, &[(0.0, 8.0, "a"), (24.0, 8.0, "b")]),
                (SIZE, &[(0.0, 8.0, "a"), (22.0, 10.0, "b")]),
                "200\n\nb",
            ),
        ];
        for (first, swept, want) in cases {
            let mut s = scripted(&[first, swept], 2);
            s.push_frame(&striped(SIZE, 0..8, 0), 0.0).unwrap();
            s.push_frame(&striped(SIZE, 0..8, 100), 1.0).unwrap();
            wait_for_sweep(&s);
            assert_eq!(s.push_frame(&striped(SIZE, 0..8, 200), 2.0).unwrap().text(), want);
            assert_eq!(s.stats.sweeps_landed, 1);
            assert!(s.bands.is_sorted_by(|a, b| a.y1 <= b.y0), "disjoint and in order");
        }
    }

    /// Lines closer than their padding: the one the first read missed reaches
    /// into the band of the other. The band takes it in with its text, so it
    /// counts two lines and is not read as a single one.
    #[test]
    fn a_line_found_beside_a_band_joins_it_with_its_text() {
        let bands = |lines: &[(f32, f32, &str)]| calibrate_bands(&page_of(lines), 128);
        let (a, c) = ((0.0, 20.0, "a"), (30.0, 20.0, "c"));
        // Alone they are rows 0..28 and 22..58, together 0..25 and 25..58.
        for known in [a, c] {
            let merged = merge_sweep(bands(&[known]), bands(&[a, c]));
            assert_eq!(merged.iter().map(|b| (b.y0, b.y1)).collect::<Vec<_>>(), [(0, 58)]);
            let lines = merged[0].cached.iter().flat_map(|b| &b.lines);
            assert_eq!(lines.map(|l| l.text.as_str()).collect::<Vec<_>>(), ["a", "c"]);
        }
    }

    #[test]
    fn unchanged_frames_are_gated_and_cannot_churn() {
        let eng = std::sync::Arc::new(CountingEngine(AtomicUsize::new(0)));
        let mut s = LiveSession::new(eng.clone(), OcrOptions::default(), LiveConfig::default());
        for i in 0..5 {
            s.push_frame(&frame(100), f64::from(i)).unwrap();
        }
        // frame changes at t=5
        s.push_frame(&frame(200), 5.0).unwrap();
        let calls = eng.0.load(Ordering::Relaxed);
        assert_eq!(calls, 2, "one call per distinct frame, gate served the rest");
        let (segments, stats) = s.finish(6.0);
        assert_eq!(stats.gated, 4);
        assert_eq!(segments.len(), 2);
        assert_eq!(segments[0].value, "pixel 100");
        assert!((segments[0].start, segments[0].end) == (0.0, 5.0));
        assert_eq!(segments[1].value, "pixel 200");
    }

    #[test]
    fn srt_renders_spans() {
        let segs = vec![TimedSegment { start: 0.0, end: 2.5, value: "REC 00:12".to_string(), confidence: None }];
        let srt = to_srt(&segs);
        assert!(srt.contains("00:00:00,000 --> 00:00:02,500"), "{srt}");
        assert!(srt.contains("REC 00:12"));
    }
}
