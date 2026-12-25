//! Speaker diarization — who spoke when.
//!
//! The pipeline is four stages, and **only the third needs a neural model**:
//!
//! 1. [`subsegment`] — cut speech regions into short overlapping windows.
//! 2. embed each window (an acoustic model: [`super::speaker`]).
//! 3. [`cluster`] — group windows by voice.
//! 4. [`turns_from_labels`] then [`assign`] — turn labels into speaker turns
//!    and attach them to transcript segments.
//!
//! Stages 1, 3 and 4 live here and are model-free. That is deliberate and it
//! is the same split that paid off in [`super::align`]: the algorithm can be
//! written, tested and argued about against synthetic embeddings before the
//! expensive port exists, and a bug in the port cannot hide inside the
//! clustering.
//!
//! **Licence note, because it shaped the design.** The obvious embedding model
//! is pyannote's. It is MIT-licensed and **gated** — a licence that permits
//! use sitting behind an acceptance wall that prevents fetching, which cannot
//! go in a manifest under principle 4 ("weights are data, fetched from
//! manifests that surface each model's own licence"). `SpeechBrain`'s
//! ECAPA-TDNN is Apache-2.0 and ungated, so that is what
//! [`super::speaker`] targets.

use ffai_core::types::TimedSegment;

/// Window length for embedding, in seconds. Long enough for a voice to be
/// characterised, short enough that a window rarely straddles a speaker
/// change — the two failure modes pull in opposite directions and 1.5 s is
/// the usual compromise.
pub const WINDOW_SECS: f64 = 1.5;

/// Hop between windows. Half the window, so a speaker change is at worst
/// half a window from a boundary.
pub const HOP_SECS: f64 = 0.75;

/// Cosine-distance threshold for merging clusters.
///
/// **Measured, and deliberately NOT the in-sample optimum.** Swept against
/// DER on `corpora/librispeech-diarization.toml`, 6 conversations, 0.25 s
/// collar (`examples/diarize_gate.rs sweep`):
///
/// ```text
///   0.55  34.00%   0.70   5.62%   0.85   2.71%  <- minimum
///   0.60  21.34%   0.75   5.20%   0.90   9.25%
///   0.65   8.60%   0.80   4.21%   0.95  44.65%   1.00+ 57.80%
/// ```
///
/// The minimum is 0.85. **0.80 ships instead**, because the curve is
/// violently asymmetric and the two directions fail differently:
///
/// - **Too low** over-splits. One speaker becomes two, and DER degrades
///   gently — 8.6 % at 0.65, still under 6 % at 0.70.
/// - **Too high** over-merges. Two speakers become one, every word of the
///   second is attributed to the first, and DER explodes — 9.3 % at 0.90,
///   **44.7 % at 0.95**, 57.8 % once everything collapses to a single
///   cluster.
///
/// Taking 0.85 would put the shipped default 0.05 from a 3.4x degradation on
/// audio that is not this corpus. 0.80 costs 1.5 pp in sample and buys a far
/// wider margin on everything else — the right trade when the penalty for
/// being wrong in one direction is six times the penalty in the other.
///
/// **This is in-sample.** Tuned on six conversations and reported on the same
/// six. The curve's shape is strong evidence the minimum is real rather than
/// a fluke — it is smooth and monotone on both sides, not scattered — but the
/// VALUE needs a holdout before it is a claim rather than a setting.
pub const DEFAULT_THRESHOLD: f32 = 0.80;

/// A stretch of audio attributed to one speaker.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpeakerTurn {
    pub start: f64,
    pub end: f64,
    /// Cluster index; rendered as `SPEAKER_00`, `SPEAKER_01`, ...
    pub speaker: usize,
}

/// Conventional label for a cluster index.
#[must_use]
pub fn speaker_label(index: usize) -> String {
    format!("SPEAKER_{index:02}")
}

/// Cut speech regions into overlapping fixed-length windows for embedding.
///
/// Windows never cross a region boundary: a gap in speech is exactly where a
/// speaker change is most likely, so a window spanning one would blend two
/// voices into a single embedding and produce a cluster belonging to neither.
///
/// A region shorter than one window still yields one window covering it —
/// dropping it would silently leave that speech unattributed.
#[must_use]
pub fn subsegment(regions: &[TimedSegment<()>], window: f64, hop: f64) -> Vec<(f64, f64)> {
    subsegment_at(regions, window, hop, 0.0)
}

/// [`subsegment`], with the buffer's absolute position in the stream so the
/// window grid does not move when the buffer does. See the snapping comment
/// below for why that matters.
#[must_use]
pub fn subsegment_at(
    regions: &[TimedSegment<()>],
    window: f64,
    hop: f64,
    offset: f64,
) -> Vec<(f64, f64)> {
    let window = if window > 0.0 { window } else { WINDOW_SECS };
    let hop = if hop > 0.0 { hop } else { HOP_SECS };
    let mut out = Vec::new();
    for region in regions {
        let span = region.end - region.start;
        if span <= 0.0 {
            continue;
        }
        if span <= window {
            out.push((region.start, region.end));
            continue;
        }
        // Snap the chain's first window to the ABSOLUTE hop grid.
        //
        // Without this, windows are anchored to `region.start`, and a region
        // clipped by a sliding buffer's leading edge is anchored to the
        // BUFFER — which moves. Measured on a live 10 s window at a 1 s tick:
        // the leading region is pinned at 0.000 every tick while its content
        // slides underneath, so identical window bounds hold different audio
        // and every embedding is recomputed. Grids realigned only every 3 s
        // (`lcm(tick, hop)`), which is exactly where the hits appeared.
        //
        // `offset` is the buffer's position in the stream, so `offset + start`
        // is absolute and the same audio lands on the same bounds regardless
        // of where the buffer begins. With the default `offset = 0` and a
        // non-sliding caller this is the previous behaviour for any region
        // already on the grid, and shifts the chain by under one hop
        // otherwise.
        // ALWAYS cover the region's own start, THEN follow the absolute grid.
        //
        // The first version snapped the whole chain forward to the grid, which
        // skipped up to one hop of each region's leading audio — and a hop is
        // 0.75 s of speech at the moment a speaker begins, which is exactly
        // the evidence a cluster needs. Measured: blind DER 4.21 % -> 9.60 %,
        // oracle 5.00 % -> 8.11 %. It shipped in 0.6.0 described as "DER
        // unchanged" because the gate was re-run against a STALE example
        // binary (the library was rebuilt, the example was not).
        //
        // Emitting the region-start window first costs one extra forward per
        // region and restores that coverage; every window after it sits on the
        // absolute grid, which is what lets a sliding buffer's repeated audio
        // hit the embedding cache. Coverage and alignment, rather than a
        // trade between them.
        let snap = std::env::var("FFAI_DIARIZE_ABSGRID").as_deref() != Ok("off");
        out.push((region.start, (region.start + window).min(region.end)));
        let mut start = if snap {
            let abs = offset + region.start;
            region.start + (abs / hop).ceil().mul_add(hop, -abs)
        } else {
            region.start
        };
        // Never re-emit the window just pushed.
        if start <= region.start {
            start = region.start + hop;
        }
        // Float loop condition, but `start` advances by a positive `hop` every
        // iteration and the body breaks explicitly once the window reaches
        // `region.end`, so it cannot stall on rounding.
        #[allow(clippy::while_float)]
        while start < region.end {
            let end = (start + window).min(region.end);
            out.push((start, end));
            if end >= region.end {
                break;
            }
            start += hop;
        }
    }
    out
}

/// Cosine distance, `1 - cos(a, b)`, in `[0, 2]`.
///
/// A zero-norm embedding is maximally distant from everything rather than
/// NaN: a silent or degenerate window should fail to join a cluster, not
/// poison every comparison it takes part in.
#[must_use]
pub fn cosine_distance(a: &[f32], b: &[f32]) -> f32 {
    cosine_distance_with_norms(a, b, norm(a), norm(b))
}

/// `sqrt(sum x^2)` — the per-embedding half of a cosine distance, which
/// depends on one embedding only and so is computed once per embedding in
/// `cluster` rather than once per PAIR (vein 10). Same expression, same bits.
fn norm(a: &[f32]) -> f32 {
    a.iter().map(|x| x * x).sum::<f32>().sqrt()
}

/// [`cosine_distance`] with the two norms already known.
fn cosine_distance_with_norms(a: &[f32], b: &[f32], na: f32, nb: f32) -> f32 {
    super::profile::counters().dist_evals.hit();
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    if na <= f32::EPSILON || nb <= f32::EPSILON {
        return 2.0;
    }
    1.0 - (dot / (na * nb)).clamp(-1.0, 1.0)
}

/// Agglomerative clustering with average linkage over cosine distance.
///
/// Merges the closest pair of clusters until either the closest pair is
/// further apart than `threshold`, or `max_speakers` clusters remain. Average
/// linkage rather than single linkage because single linkage chains: one
/// ambiguous window between two speakers merges both into one cluster, which
/// is the characteristic diarization failure.
///
/// `max_speakers` is the caller's prior knowledge ("this is an interview, two
/// people"). When given it overrides the threshold — but note that this is
/// **not automatically the better option**, and measurement says so: with the
/// threshold tuned, blind clustering scores 4.21 % DER against 5.00 % when the
/// true count is supplied.
///
/// The reason is that forcing the count forces a MERGE. Hitting "exactly 4"
/// on a conversation the embeddings want to split 6 ways means joining two
/// clusters that should not join, and every word of one speaker is then
/// attributed to another — 8.87 s of confusion on the worst conversation
/// versus 2.89 s when left alone. Extra clusters are cheap under DER's
/// optimal mapping; a bad merge is not. Supply the count when it is certain,
/// not as a safety measure.
#[must_use]
pub fn cluster<E: AsRef<[f32]>>(
    embeddings: &[E],
    threshold: f32,
    max_speakers: Option<usize>,
) -> Vec<usize> {
    let n = embeddings.len();
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![0];
    }

    // Vein 10: every pairwise distance ONCE, up front. The loop below used
    // to re-evaluate `cosine_distance` (a 192-wide dot and two norms) for
    // every member pair of every cluster pair on every merge round —
    // O(n^2) evaluations per round, O(n^3)-O(n^4) per call — for values that
    // never change. The matrix holds the identical f32 each pair produced,
    // and the average-linkage sums below add them in the same member order,
    // so every merge decision is bit-for-bit the one the recomputing loop
    // made. The norms, which depend on one embedding each, are n sqrts
    // instead of n^2.
    let norms: Vec<f32> = embeddings.iter().map(|e| norm(e.as_ref())).collect();
    let mut dist = vec![0.0f32; n * n];
    for a in 0..n {
        for b in (a + 1)..n {
            let d = cosine_distance_with_norms(
                embeddings[a].as_ref(),
                embeddings[b].as_ref(),
                norms[a],
                norms[b],
            );
            dist[a * n + b] = d;
            dist[b * n + a] = d;
        }
    }

    let members = merge_closest(&dist, n, threshold, max_speakers);

    // Label by first appearance, so SPEAKER_00 is whoever spoke first — a
    // stable, explainable ordering rather than whatever the merge order left.
    let mut order: Vec<(usize, usize)> = members
        .iter()
        .enumerate()
        .map(|(ci, m)| (*m.iter().min().expect("clusters are non-empty"), ci))
        .collect();
    order.sort_unstable();

    let mut labels = vec![0usize; n];
    for (speaker, (_, ci)) in order.into_iter().enumerate() {
        for &item in &members[ci] {
            labels[item] = speaker;
        }
    }
    labels
}

/// The merge loop of [`cluster`], over the `n x n` distance matrix: the member
/// lists of the clusters that remain.
///
/// A merge changes the averages of the merged cluster and no others, so the
/// average of every live pair is kept (half a matrix) and only those are taken
/// again, each summed over the same members in the same order. Beside them,
/// every cluster keeps its nearest later cluster, so finding the closest pair
/// is one pass over the clusters, not over the pairs. Ties go to the first
/// pair, in cluster order, as they did when every pair was compared.
fn merge_closest(
    dist: &[f32],
    n: usize,
    threshold: f32,
    max_speakers: Option<usize>,
) -> Vec<Vec<usize>> {
    /// No later cluster at a comparable distance.
    const NONE: (f32, usize) = (f32::INFINITY, usize::MAX);

    // Each item starts in its own cluster. A cluster keeps the number of its
    // first item, so ascending numbers are the clusters' order throughout.
    let mut members: Vec<Vec<usize>> = (0..n).map(|i| vec![i]).collect();
    let mut live: Vec<usize> = (0..n).collect();
    let target = max_speakers.unwrap_or(1).max(1);

    // Row `a` of the averages holds the pairs `(a, a + 1..n)`.
    let at = |a: usize, b: usize| a * (2 * n - a - 1) / 2 + (b - a - 1);
    let mut avg: Vec<f32> = (0..n)
        .flat_map(|a| dist[a * n + a + 1..(a + 1) * n].iter().copied())
        .collect();
    let linkage = |x: &[usize], y: &[usize]| -> f32 {
        let mut sum = 0.0f32;
        for &a in x {
            let row = &dist[a * n..(a + 1) * n];
            for &b in y {
                sum += row[b];
            }
        }
        sum / (x.len() * y.len()) as f32
    };
    let nearest_in = |avg: &[f32], a: usize, later: &[usize]| -> (f32, usize) {
        let mut best = NONE;
        for &b in later {
            let d = avg[at(a, b)];
            if d < best.0 {
                best = (d, b);
            }
        }
        best
    };
    let mut nearest: Vec<(f32, usize)> = (0..n)
        .map(|a| nearest_in(&avg, a, &live[a + 1..]))
        .collect();

    while live.len() > 1 && !(max_speakers.is_some() && live.len() <= target) {
        // Closest pair by average linkage. A NaN average is never closer than
        // anything; as the very first pair, nothing is closer than it.
        let first = avg[at(live[0], live[1])];
        let mut best = (live[0], live[1], first);
        if !first.is_nan() {
            for &a in &live {
                let (d, b) = nearest[a];
                if d < best.2 {
                    best = (a, b, d);
                }
            }
        }
        let (i, j, d) = best;
        // With a speaker count given, merge regardless of distance until the
        // count is reached; otherwise stop at the threshold.
        if max_speakers.is_none() && d > threshold {
            break;
        }
        let moved = std::mem::take(&mut members[j]);
        members[i].extend(moved);
        live.retain(|&c| c != j);

        for (pos, &x) in live.iter().enumerate() {
            if x > j {
                break;
            }
            let later = &live[pos + 1..];
            if x < i {
                let d = linkage(&members[x], &members[i]);
                avg[at(x, i)] = d;
                let (nd, nb) = nearest[x];
                if nb == i || nb == j {
                    nearest[x] = nearest_in(&avg, x, later);
                } else if d < nd || (d <= nd && i < nb) {
                    // The second arm is a tie: the earlier cluster wins it.
                    nearest[x] = (d, i);
                }
            } else if x == i {
                for &y in later {
                    avg[at(i, y)] = linkage(&members[i], &members[y]);
                }
                nearest[i] = nearest_in(&avg, i, later);
            } else if nearest[x].1 == j {
                nearest[x] = nearest_in(&avg, x, later);
            }
        }
    }
    members.retain(|m| !m.is_empty());
    members
}

/// Collapse per-window labels into contiguous speaker turns.
///
/// Adjacent windows sharing a label become one turn. Because windows overlap,
/// a turn's end is the max end seen, not the last window's start plus a hop.
#[must_use]
pub fn turns_from_labels(windows: &[(f64, f64)], labels: &[usize]) -> Vec<SpeakerTurn> {
    let mut turns: Vec<SpeakerTurn> = Vec::new();
    for (&(start, end), &speaker) in windows.iter().zip(labels.iter()) {
        match turns.last_mut() {
            Some(last) if last.speaker == speaker && start <= last.end => {
                last.end = last.end.max(end);
            }
            _ => turns.push(SpeakerTurn {
                start,
                end,
                speaker,
            }),
        }
    }
    turns
}

/// Attach a speaker to each transcript segment by greatest temporal overlap.
///
/// Overlap rather than midpoint: a segment spanning a speaker change belongs
/// to whoever holds more of it, and a midpoint test would hand the whole
/// segment to whoever happened to own one instant. A segment overlapping no
/// turn gets `None` — unattributed, not guessed.
#[must_use]
pub fn assign(segments: &[TimedSegment<String>], turns: &[SpeakerTurn]) -> Vec<Option<usize>> {
    segments
        .iter()
        .map(|seg| {
            let mut best: Option<(usize, f64)> = None;
            for turn in turns {
                let overlap = seg.end.min(turn.end) - seg.start.max(turn.start);
                if overlap <= 0.0 {
                    continue;
                }
                match best {
                    Some((_, bo)) if bo >= overlap => {}
                    _ => best = Some((turn.speaker, overlap)),
                }
            }
            best.map(|(s, _)| s)
        })
        .collect()
}

/// Speaker turns as timed segments, ready to hang on a [`Transcript`].
#[must_use]
pub fn labelled_turns(turns: &[SpeakerTurn]) -> Vec<TimedSegment<String>> {
    turns
        .iter()
        .map(|t| TimedSegment {
            start: t.start,
            end: t.end,
            value: speaker_label(t.speaker),
            confidence: None,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn region(start: f64, end: f64) -> TimedSegment<()> {
        TimedSegment {
            start,
            end,
            value: (),
            confidence: None,
        }
    }

    fn seg(start: f64, end: f64) -> TimedSegment<String> {
        TimedSegment {
            start,
            end,
            value: "x".into(),
            confidence: None,
        }
    }

    /// Two well-separated directions in embedding space stand in for two
    /// voices; no model needed to test the clustering.
    fn voice_a() -> Vec<f32> {
        vec![1.0, 0.0, 0.0, 0.0]
    }
    fn voice_b() -> Vec<f32> {
        vec![0.0, 1.0, 0.0, 0.0]
    }
    fn near(v: &[f32], jitter: f32) -> Vec<f32> {
        v.iter().map(|x| x + jitter).collect()
    }

    #[test]
    fn subsegment_never_spans_a_gap() {
        // The gap 2.0-5.0 is where a speaker change is most likely; no window
        // may cover it.
        let windows = subsegment(&[region(0.0, 2.0), region(5.0, 7.0)], 1.5, 0.75);
        assert!(
            windows.iter().all(|(s, e)| (*e <= 2.0) || (*s >= 5.0)),
            "{windows:?}"
        );
    }

    #[test]
    fn short_region_still_produces_one_window() {
        let windows = subsegment(&[region(0.0, 0.4)], 1.5, 0.75);
        assert_eq!(windows, vec![(0.0, 0.4)]);
    }

    #[test]
    fn windows_cover_a_long_region_to_its_end() {
        let windows = subsegment(&[region(0.0, 5.0)], 1.5, 0.75);
        assert!(windows.first().expect("some").0 == 0.0);
        assert!(
            (windows.last().expect("some").1 - 5.0).abs() < 1e-9,
            "{windows:?}"
        );
    }

    #[test]
    fn zero_norm_embedding_is_distant_not_nan() {
        let d = cosine_distance(&[0.0, 0.0], &[1.0, 0.0]);
        assert!(d.is_finite() && d >= 2.0 - 1e-6, "{d}");
    }

    #[test]
    fn identical_voices_have_zero_distance() {
        assert!(cosine_distance(&voice_a(), &voice_a()).abs() < 1e-6);
    }

    #[test]
    fn two_voices_separate_into_two_clusters() {
        let e = vec![
            voice_a(),
            near(&voice_a(), 0.05),
            voice_b(),
            near(&voice_b(), 0.05),
        ];
        let labels = cluster(&e, DEFAULT_THRESHOLD, None);
        assert_eq!(labels[0], labels[1], "same voice split: {labels:?}");
        assert_eq!(labels[2], labels[3], "same voice split: {labels:?}");
        assert_ne!(labels[0], labels[2], "different voices merged: {labels:?}");
    }

    /// The loop `merge_closest` replaced: every average of every pair taken
    /// again on every round. Its oracle.
    fn merge_closest_reference(
        dist: &[f32],
        n: usize,
        threshold: f32,
        max_speakers: Option<usize>,
    ) -> Vec<Vec<usize>> {
        let mut members: Vec<Vec<usize>> = (0..n).map(|i| vec![i]).collect();
        let target = max_speakers.unwrap_or(1).max(1);

        loop {
            if members.len() <= 1 || (max_speakers.is_some() && members.len() <= target) {
                break;
            }
            // Closest pair by average linkage.
            let mut best: Option<(usize, usize, f32)> = None;
            for i in 0..members.len() {
                for j in (i + 1)..members.len() {
                    let mut sum = 0.0f32;
                    // |i|·|j| terms, each a table read; the count is the product.
                    let count = members[i].len() * members[j].len();
                    for &a in &members[i] {
                        for &b in &members[j] {
                            sum += dist[a * n + b];
                        }
                    }
                    let d = if count > 0 {
                        sum / count as f32
                    } else {
                        f32::MAX
                    };
                    if best.as_ref().is_none_or(|(_, _, bd)| d < *bd) {
                        best = Some((i, j, d));
                    }
                }
            }
            let Some((i, j, d)) = best else { break };
            // With a speaker count given, merge regardless of distance until the
            // count is reached; otherwise stop at the threshold.
            if max_speakers.is_none() && d > threshold {
                break;
            }
            let moved = members.remove(j);
            members[i].extend(moved);
        }
        members
    }

    #[test]
    fn merge_closest_matches_the_reference_loop() {
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s >> 33
        };
        for round in 0..60usize {
            let n = 2 + round % 29;
            // Coarse values make ties common; every sixth round holds NaNs,
            // and every twelfth has one as its first pair.
            let steps = [4u64, 16, 1 << 20][round % 3];
            let mut dist = vec![0f32; n * n];
            for a in 0..n {
                for b in a + 1..n {
                    let mut d = (next() % steps) as f32 / steps as f32 * 2.0;
                    if round.is_multiple_of(6) && next().is_multiple_of(9) {
                        d = f32::NAN;
                    }
                    if round.is_multiple_of(12) && (a, b) == (0, 1) {
                        d = f32::NAN;
                    }
                    dist[a * n + b] = d;
                    dist[b * n + a] = d;
                }
            }
            for (threshold, count) in [
                (0.3f32, None),
                (0.9, None),
                (5.0, None),
                (0.5, Some(3)),
                (0.5, Some(1)),
                (0.5, Some(0)),
            ] {
                assert_eq!(
                    merge_closest(&dist, n, threshold, count),
                    merge_closest_reference(&dist, n, threshold, count),
                    "round {round}, n {n}, threshold {threshold}, count {count:?}"
                );
            }
        }
    }

    #[test]
    fn one_voice_stays_one_cluster() {
        let e = vec![voice_a(), near(&voice_a(), 0.02), near(&voice_a(), 0.04)];
        let labels = cluster(&e, DEFAULT_THRESHOLD, None);
        assert_eq!(
            labels
                .iter()
                .collect::<std::collections::HashSet<_>>()
                .len(),
            1,
            "{labels:?}"
        );
    }

    #[test]
    fn a_known_speaker_count_overrides_the_threshold() {
        // Four distinct directions; the threshold would keep four clusters,
        // but the caller says there are two people in the room.
        let e = vec![
            vec![1.0, 0.0, 0.0, 0.0],
            vec![0.0, 1.0, 0.0, 0.0],
            vec![0.0, 0.0, 1.0, 0.0],
            vec![0.0, 0.0, 0.0, 1.0],
        ];
        let labels = cluster(&e, DEFAULT_THRESHOLD, Some(2));
        assert_eq!(
            labels
                .iter()
                .collect::<std::collections::HashSet<_>>()
                .len(),
            2,
            "{labels:?}"
        );
    }

    #[test]
    fn speaker_zero_is_whoever_spoke_first() {
        // Item 0 is voice B here; it must still be labelled SPEAKER_00.
        let e = vec![voice_b(), voice_a(), near(&voice_b(), 0.05)];
        let labels = cluster(&e, DEFAULT_THRESHOLD, None);
        assert_eq!(labels[0], 0, "{labels:?}");
        assert_eq!(labels[2], 0, "{labels:?}");
        assert_eq!(labels[1], 1, "{labels:?}");
    }

    #[test]
    fn empty_input_is_empty_output() {
        assert!(cluster::<Vec<f32>>(&[], DEFAULT_THRESHOLD, None).is_empty());
        assert!(subsegment(&[], 1.5, 0.75).is_empty());
        assert!(turns_from_labels(&[], &[]).is_empty());
    }

    #[test]
    fn turns_merge_adjacent_windows_of_one_speaker() {
        let windows = vec![(0.0, 1.5), (0.75, 2.25), (1.5, 3.0)];
        let turns = turns_from_labels(&windows, &[0, 0, 0]);
        assert_eq!(turns.len(), 1);
        assert_eq!((turns[0].start, turns[0].end), (0.0, 3.0));
    }

    #[test]
    fn turns_break_at_a_speaker_change() {
        let windows = vec![(0.0, 1.5), (1.5, 3.0), (3.0, 4.5)];
        let turns = turns_from_labels(&windows, &[0, 1, 1]);
        assert_eq!(turns.len(), 2, "{turns:?}");
        assert_eq!(turns[0].speaker, 0);
        assert_eq!(turns[1].speaker, 1);
        assert_eq!(turns[1].end, 4.5);
    }

    #[test]
    fn a_segment_goes_to_whoever_holds_more_of_it() {
        // Segment 0.0-1.0: speaker 0 holds 0.2, speaker 1 holds 0.8.
        let turns = vec![
            SpeakerTurn {
                start: 0.0,
                end: 0.2,
                speaker: 0,
            },
            SpeakerTurn {
                start: 0.2,
                end: 1.0,
                speaker: 1,
            },
        ];
        assert_eq!(assign(&[seg(0.0, 1.0)], &turns), vec![Some(1)]);
    }

    #[test]
    fn a_segment_overlapping_nothing_is_unattributed() {
        let turns = vec![SpeakerTurn {
            start: 10.0,
            end: 11.0,
            speaker: 0,
        }];
        assert_eq!(assign(&[seg(0.0, 1.0)], &turns), vec![None]);
    }

    #[test]
    fn labels_render_conventionally() {
        assert_eq!(speaker_label(0), "SPEAKER_00");
        assert_eq!(speaker_label(11), "SPEAKER_11");
    }
}

#[cfg(test)]
mod absolute_grid_tests {
    use super::*;

    fn region(start: f64, end: f64) -> TimedSegment<()> {
        TimedSegment {
            start,
            end,
            value: (),
            confidence: None,
        }
    }

    /// THE invariant the live cache depends on: the same audio must produce
    /// the same ABSOLUTE window bounds no matter where the buffer starts.
    ///
    /// A live caller re-sends a sliding window, and a region clipped by the
    /// buffer's leading edge is anchored to the buffer — which moves. Before
    /// this, consecutive ticks re-cut identical audio at shifted offsets and
    /// every embedding was recomputed; measured hit rate ~24 %, and the
    /// window grids only realigned every `lcm(tick, hop)`.
    #[test]
    fn same_audio_lands_on_the_same_absolute_windows_as_the_buffer_slides() {
        // The same speech, seen from two buffers 1 s apart. Both are clipped
        // at the buffer's start, which is what pins the anchor.
        let a = subsegment_at(&[region(0.0, 6.0)], 1.5, 0.75, 10.0);
        let b = subsegment_at(&[region(0.0, 5.0)], 1.5, 0.75, 11.0);

        // Compare in ABSOLUTE time; buffer-relative bounds differ by design.
        let abs = |v: &[(f64, f64)], off: f64| -> Vec<(f64, f64)> {
            v.iter()
                .map(|&(s, _)| ((s + off) * 1e6).round() / 1e6)
                .zip(v.iter().map(|&(_, e)| ((e + off) * 1e6).round() / 1e6))
                .collect()
        };
        let (aa, bb) = (abs(&a, 10.0), abs(&b, 11.0));

        // Every window of the later buffer must coincide with one from the
        // earlier: overlapping audio => identical bounds => a cache hit.
        let shared: Vec<_> = bb.iter().filter(|w| aa.contains(w)).collect();
        assert!(
            shared.len() >= bb.len() - 1,
            "overlapping audio must reuse the same absolute windows: {aa:?} vs {bb:?}"
        );
    }

    /// Snapping must never drop a region's audio entirely. A short region
    /// whose snap point lands past its end falls back to its own start.
    #[test]
    fn a_region_is_never_silently_dropped_by_snapping() {
        // Long enough to take the windowed path, offset so the snap moves.
        let w = subsegment_at(&[region(0.10, 2.00)], 1.5, 0.75, 0.70);
        assert!(!w.is_empty(), "snapping must not erase a region");
        assert!(
            w[0].0 >= 0.10 && w[0].0 < 2.00,
            "first window must start inside the region"
        );
    }
}

/// The window geometry actually used, after any runtime override.
///
/// `FFAI_DIARIZE_HOP` / `FFAI_DIARIZE_WINDOW` exist so the geometry can be
/// SWEPT against DER rather than argued about. Embedding is ~100 % of
/// diarization's cost and the forward count is `span / hop`, so the hop is
/// the one knob that trades quality for compute linearly — and 0.75 s was
/// inherited convention, never measured on this corpus.
///
/// Read per call rather than cached: a sweep changes it between runs in one
/// process, and the cost of two env reads against a ~172 ms forward is
/// nothing.
#[must_use]
pub fn geometry() -> (f64, f64) {
    let read = |name: &str, default: f64| -> f64 {
        std::env::var(name)
            .ok()
            .and_then(|v| v.parse::<f64>().ok())
            .filter(|v| *v > 0.0 && *v <= 30.0)
            .unwrap_or(default)
    };
    (
        read("FFAI_DIARIZE_WINDOW", WINDOW_SECS),
        read("FFAI_DIARIZE_HOP", HOP_SECS),
    )
}

/// Embeddings already computed, in ABSOLUTE stream time.
///
/// The streaming path was re-deriving every window of the buffer on every
/// call. A content-keyed cache removed the repeated *forwards*, but the
/// pipeline still asked for windows it had already answered — and the ones it
/// could not reuse were the boundary windows, whose bounds move as the buffer
/// slides even when the speech does not.
///
/// This holds the answers instead of re-deriving the questions: window bounds
/// in absolute time, so audio settled by an earlier call is never
/// sub-segmented again. A tick then embeds only its NEW tail, and clustering
/// runs over the union of stored and new.
///
/// Bounded by a horizon rather than growing with the session: clustering is
/// O(n²) in windows, and a speaker registry already carries identity across
/// calls, so windows older than the horizon have nothing left to contribute.
#[derive(Default)]
pub struct StreamState {
    /// `(abs_start, abs_end, embedding)`, ascending by start.
    windows: Vec<(f64, f64, Vec<f32>)>,
    /// Absolute time through which windows have been generated. Audio before
    /// this is settled and is never re-cut.
    processed_to: f64,
}

/// How much stream history to cluster over. Long enough that a returning
/// voice is still represented, short enough that clustering stays cheap.
pub const STREAM_HORIZON_SECS: f64 = 30.0;

impl StreamState {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Absolute time already covered.
    #[must_use]
    pub const fn processed_to(&self) -> f64 {
        self.processed_to
    }

    /// Stored window count — the clustering input size.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.windows.len()
    }

    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.windows.is_empty()
    }

    /// Windows that still need embedding for this call: those of `regions`
    /// (already absolute) that start at or after what is settled.
    ///
    /// The `processed_to` cut is on the window's START, not its end: a window
    /// that merely *extends* past the mark was already generated with the
    /// audio available at the time, and regenerating it would produce a
    /// second embedding of overlapping speech that clustering would then
    /// weigh twice.
    #[must_use]
    pub fn pending(&self, abs_regions: &[(f64, f64)], window: f64, hop: f64) -> Vec<(f64, f64)> {
        let regions: Vec<TimedSegment<()>> = abs_regions
            .iter()
            .map(|&(s, e)| TimedSegment {
                start: s,
                end: e,
                value: (),
                confidence: None,
            })
            .collect();
        // Offset 0: the bounds are already absolute, so the grid is absolute.
        subsegment_at(&regions, window, hop, 0.0)
            .into_iter()
            .filter(|&(s, _)| s >= self.processed_to - 1e-9)
            .collect()
    }

    /// Record newly embedded windows and advance the settled mark.
    pub fn extend(&mut self, new: Vec<(f64, f64, Vec<f32>)>, processed_to: f64) {
        self.windows.extend(new);
        self.windows.sort_by(|a, b| a.0.total_cmp(&b.0));
        self.processed_to = self.processed_to.max(processed_to);
        let cutoff = self.processed_to - STREAM_HORIZON_SECS;
        self.windows.retain(|w| w.1 >= cutoff);
    }

    /// Forget everything. The stream has moved backwards, so the history
    /// describes audio that is no longer where it was.
    pub fn reset(&mut self) {
        self.windows.clear();
        self.processed_to = 0.0;
    }

    /// Note the buffer about to be processed; returns `true` if it forced a
    /// reset because the stream went BACKWARDS.
    ///
    /// `processed_to` is the furthest buffer end seen, and normal streaming
    /// only ever advances it — a sliding window overlaps its predecessor but
    /// always ends later. A buffer that ends EARLIER is a different stream: a
    /// seek, a restart, or a second recording without `reset_speakers`.
    ///
    /// Without this the failure is silent and total: every window of the
    /// rewound audio sorts before `processed_to`, so `pending` returns
    /// nothing, that audio is never embedded, and the turns get clipped to a
    /// range the stored windows do not overlap — **no speaker labels at all,
    /// and no error**. Measured directly before this existed.
    ///
    /// Only the window history is dropped. Speaker IDENTITY is the caller's
    /// to keep or clear (`reset_speakers`); discarding it here would silently
    /// overrule them.
    pub fn note_buffer(&mut self, buffer_end: f64) -> bool {
        if !self.windows.is_empty() && buffer_end < self.processed_to - 1e-6 {
            self.reset();
            return true;
        }
        false
    }

    /// The stored windows and their embeddings, for clustering.
    #[must_use]
    pub fn parts(&self) -> (Vec<(f64, f64)>, Vec<Vec<f32>>) {
        (
            self.windows.iter().map(|w| (w.0, w.1)).collect(),
            self.windows.iter().map(|w| w.2.clone()).collect(),
        )
    }

    /// [`Self::parts`] without copying the embeddings (vein 10): the bounds
    /// are copied (16 bytes each), the embeddings are borrowed.
    #[must_use]
    pub fn parts_ref(&self) -> (Vec<(f64, f64)>, Vec<&[f32]>) {
        (
            self.windows.iter().map(|w| (w.0, w.1)).collect(),
            self.windows.iter().map(|w| w.2.as_slice()).collect(),
        )
    }
}

/// Clip turns to the buffer the caller actually sent, and return them in
/// BUFFER-relative time.
///
/// The stream state speaks absolute; a caller's transcript timestamps do not.
/// Getting this wrong shifts every speaker label by the stream offset — the
/// kind of error that looks like a diarization bug and is arithmetic. Kept
/// model-free so it is testable without weights, like the rest of this module.
#[must_use]
pub fn clip_to_buffer(turns: Vec<SpeakerTurn>, offset: f64, buffer_end: f64) -> Vec<SpeakerTurn> {
    turns
        .into_iter()
        .filter(|t| t.end > offset && t.start < buffer_end)
        .map(|t| SpeakerTurn {
            start: t.start.max(offset) - offset,
            end: t.end.min(buffer_end) - offset,
            speaker: t.speaker,
        })
        .collect()
}

#[cfg(test)]
mod stream_state_tests {
    use super::*;

    fn emb(v: f32) -> Vec<f32> {
        vec![v; 4]
    }

    /// The defect this was written against: after a rewind the old code
    /// returned ZERO pending windows, so the new audio was never embedded and
    /// the caller got no speaker labels at all — silently, with no error.
    #[test]
    fn a_rewound_stream_is_re_embedded_not_silently_dropped() {
        let mut st = StreamState::new();
        let first = st.pending(&[(100.0, 110.0)], 1.5, 0.75);
        assert!(!first.is_empty());
        st.extend(
            first.iter().map(|&(s, e)| (s, e, emb(1.0))).collect(),
            110.0,
        );

        // A new recording, back at the start of the clock.
        assert!(
            st.note_buffer(10.0),
            "a buffer ending before everything seen is a rewind"
        );
        let after = st.pending(&[(0.0, 10.0)], 1.5, 0.75);
        assert!(
            !after.is_empty(),
            "rewound audio must be embedded, not swallowed by a stale processed_to"
        );
        assert!(
            st.is_empty(),
            "stale history describes audio that has moved"
        );
    }

    /// A normal sliding window overlaps its predecessor heavily and must NOT
    /// be mistaken for a rewind — that would throw away the reuse the whole
    /// design exists for.
    #[test]
    fn ordinary_sliding_is_not_mistaken_for_a_rewind() {
        let mut st = StreamState::new();
        let w = st.pending(&[(0.0, 10.0)], 1.5, 0.75);
        st.extend(w.iter().map(|&(s, e)| (s, e, emb(1.0))).collect(), 10.0);
        let n = st.len();
        // Next tick: starts 1 s later, ends 1 s later.
        assert!(
            !st.note_buffer(11.0),
            "advancing buffer end is not a rewind"
        );
        assert_eq!(st.len(), n, "history must survive ordinary sliding");
    }

    /// Turns come back in BUFFER-relative time. An error here shifts every
    /// speaker label by the stream offset, which reads as a diarization bug
    /// and is arithmetic.
    #[test]
    fn turns_are_clipped_and_returned_buffer_relative() {
        let t = |start: f64, end: f64| SpeakerTurn {
            start,
            end,
            speaker: 0,
        };
        let turns = vec![
            t(90.0, 95.0),   // entirely before the buffer -> dropped
            t(99.0, 102.0),  // straddles the start -> clipped to 0.0
            t(103.0, 106.0), // inside -> shifted by the offset
            t(108.0, 115.0), // straddles the end -> clipped to the buffer end
            t(120.0, 125.0), // entirely after -> dropped
        ];
        let out = clip_to_buffer(turns, 100.0, 110.0);
        assert_eq!(out.len(), 3, "only overlapping turns survive: {out:?}");
        assert!((out[0].start - 0.0).abs() < 1e-9 && (out[0].end - 2.0).abs() < 1e-9);
        assert!((out[1].start - 3.0).abs() < 1e-9 && (out[1].end - 6.0).abs() < 1e-9);
        assert!((out[2].start - 8.0).abs() < 1e-9 && (out[2].end - 10.0).abs() < 1e-9);
        assert!(
            out.iter().all(|t| t.start >= 0.0 && t.end <= 10.0),
            "nothing may fall outside the buffer the caller sent"
        );
    }

    /// The point of the whole design: settled audio is never re-cut, so a
    /// sliding buffer asks only for its new tail.
    #[test]
    fn settled_audio_is_never_resegmented() {
        let mut st = StreamState::new();
        // First call: a 10 s buffer at the start of the stream.
        let first = st.pending(&[(0.0, 10.0)], 1.5, 0.75);
        assert!(first.len() > 5, "a fresh 10 s region must yield windows");
        let n = first.len();
        st.extend(first.iter().map(|&(s, e)| (s, e, emb(1.0))).collect(), 10.0);

        // Second call one second later: the SAME speech plus 1 s of new audio.
        let second = st.pending(&[(0.0, 11.0)], 1.5, 0.75);
        assert!(
            second.len() <= 2,
            "only the new tail should be pending, got {} of {n} windows",
            second.len()
        );
        assert!(
            second.iter().all(|&(s, _)| s >= 10.0 - 1e-9),
            "pending windows must lie in the new tail: {second:?}"
        );
    }

    /// History is bounded, or clustering (O(n^2)) grows without limit over a
    /// long session.
    #[test]
    fn history_is_bounded_by_the_horizon() {
        let mut st = StreamState::new();
        for i in 0..200 {
            let t = i as f64;
            st.extend(vec![(t, t + 1.5, emb(t as f32))], t + 1.0);
        }
        assert!(
            st.len() as f64 <= STREAM_HORIZON_SECS + 2.0,
            "history must stay bounded, got {}",
            st.len()
        );
        assert!(st.processed_to() >= 199.0);
    }
}
