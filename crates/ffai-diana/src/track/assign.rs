//! `IoU` cost and rectangular Hungarian assignment.
//!
//! # Why Hungarian and not greedy
//!
//! Greedy descending-IoU matching is what a first draft reaches for and it is
//! not what `ByteTrack` does. The difference does not show up as missed boxes —
//! it shows up as **identity switches**, because greedy will hand a detection
//! to the track that wants it most rather than to the assignment that is best
//! overall. AP50 cannot see that; IDF1 can, and IDF1 is exactly the metric this
//! project has never measured.
//!
//! `greedy_picks_a_worse_global_assignment` below is a case where the two
//! disagree. It exists so that swapping Hungarian back out for greedy fails a
//! test rather than quietly costing IDF1.

/// Intersection over union of two `[x0, y0, x1, y1]` boxes.
#[must_use] 
pub fn iou(a: [f32; 4], b: [f32; 4]) -> f32 {
    let x0 = a[0].max(b[0]);
    let y0 = a[1].max(b[1]);
    let x1 = a[2].min(b[2]);
    let y1 = a[3].min(b[3]);
    if x1 <= x0 || y1 <= y0 {
        return 0.0;
    }
    let inter = (x1 - x0) * (y1 - y0);
    let aa = (a[2] - a[0]).max(0.0) * (a[3] - a[1]).max(0.0);
    let bb = (b[2] - b[0]).max(0.0) * (b[3] - b[1]).max(0.0);
    let union = aa + bb - inter;
    if union <= 0.0 {
        0.0
    } else {
        inter / union
    }
}

/// A row-major cost matrix in ONE allocation.
///
/// `Vec<Vec<f32>>` cost one allocation per row — three matrices per frame,
/// tens of rows each — in a tracker whose instruction census was 42 %
/// malloc/free. Same values at the same `(i, j)`; only the storage changes.
#[derive(Debug, Clone, PartialEq)]
pub struct CostMat {
    /// Rows (tracks).
    pub n: usize,
    /// Columns (detections).
    pub m: usize,
    /// `n * m` values, row-major.
    pub d: Vec<f32>,
}

impl CostMat {
    #[inline]
    #[must_use]
    pub fn at(&self, i: usize, j: usize) -> f32 {
        self.d[i * self.m + j]
    }

    /// From the row-of-rows form (the public API's shape).
    #[must_use]
    pub fn from_rows(rows: &[Vec<f32>]) -> Self {
        let n = rows.len();
        let m = rows.first().map_or(0, Vec::len);
        let mut d = Vec::with_capacity(n * m);
        for r in rows {
            d.extend_from_slice(&r[..m]);
        }
        Self { n, m, d }
    }
}

/// `1 - IoU`, flat.
#[must_use]
pub fn cost_matrix_flat(tracks: &[[f32; 4]], dets: &[[f32; 4]]) -> CostMat {
    let mut d = Vec::with_capacity(tracks.len() * dets.len());
    for t in tracks {
        d.extend(dets.iter().map(|dt| 1.0 - iou(*t, *dt)));
    }
    CostMat { n: tracks.len(), m: dets.len(), d }
}

/// `1 - IoU * score`, flat. See [`cost_matrix_fused`].
#[must_use]
pub fn cost_matrix_fused_flat(tracks: &[[f32; 4]], dets: &[[f32; 4]], scores: &[f32]) -> CostMat {
    let mut d = Vec::with_capacity(tracks.len() * dets.len());
    for t in tracks {
        d.extend(dets.iter().zip(scores).map(|(dt, sc)| 1.0 - iou(*t, *dt) * sc));
    }
    CostMat { n: tracks.len(), m: dets.len(), d }
}

/// The cost of a pair that may not match: beyond any usable gate, but finite.
///
/// The solver has to weigh it against ordinary costs, which are at most 1: it
/// must exceed their sum over a whole matching, so that a forbidden pair is
/// the last resort, and it must not drown them. `2^20` does both beside the
/// `f64` potentials of the solver. `f32::MAX / 4` swamped every cost
/// that came after it.
pub const FORBIDDEN: f32 = 1_048_576.0;

/// [`cost_matrix_flat`] or [`cost_matrix_fused_flat`] with
/// [`forbid_cross_class_flat`] applied: `cost(iou, detection)` where the
/// classes agree, [`FORBIDDEN`] elsewhere, where no overlap is computed.
#[must_use]
pub fn cost_matrix_by_class(
    (tracks, track_cls): (&[[f32; 4]], &[u32]),
    (dets, det_cls): (&[[f32; 4]], &[u32]),
    cost: impl Fn(f32, usize) -> f32,
) -> CostMat {
    assert!(tracks.len() == track_cls.len() && dets.len() == det_cls.len(), "one class per box");
    let mut d = Vec::with_capacity(tracks.len() * dets.len());
    for (t, tc) in tracks.iter().zip(track_cls) {
        d.extend(dets.iter().zip(det_cls).enumerate().map(|(j, (dt, dc))| {
            if tc == dc { cost(iou(*t, *dt), j) } else { FORBIDDEN }
        }));
    }
    CostMat { n: tracks.len(), m: dets.len(), d }
}

/// [`forbid_cross_class`] on the flat form.
pub fn forbid_cross_class_flat(cost: &mut CostMat, track_cls: &[u32], det_cls: &[u32]) {
    let m = cost.m;
    if m == 0 {
        // No detections: nothing to forbid, and `chunks_exact_mut(0)` panics.
        return;
    }
    for (i, row) in cost.d.chunks_exact_mut(m).enumerate() {
        for (j, c) in row.iter_mut().enumerate() {
            if track_cls.get(i) != det_cls.get(j) {
                *c = FORBIDDEN;
            }
        }
    }
}

/// [`assign`] on the flat form.
#[must_use]
pub fn assign_flat(cost: &CostMat, max_cost: f32) -> Vec<(usize, usize)> {
    assign_gated_flat(cost, cost, max_cost)
}

/// [`assign_gated`] on the flat form — the solver proper. The `Vec<Vec>`
/// entry points convert and call this, so there is one solver.
#[must_use]
pub fn assign_gated_flat(rank_cost: &CostMat, gate_cost: &CostMat, max_cost: f32) -> Vec<(usize, usize)> {
    assign_gated_by(rank_cost, |i, j| gate_cost.at(i, j), max_cost)
}

/// [`assign_gated_flat`] with the gate as a function of `(track, detection)`.
///
/// The solver reads the gate for the pairs it matched and for nothing else:
/// at most `min(n, m)` cells of `n * m`. A caller that can compute one cell
/// has no use for the whole matrix.
#[must_use]
pub fn assign_gated_by(
    rank_cost: &CostMat,
    gate_at: impl Fn(usize, usize) -> f32,
    max_cost: f32,
) -> Vec<(usize, usize)> {
    solve(rank_cost, gate_at, max_cost)
}

/// `1 - IoU`, the cost the assignment minimises.
#[must_use] 
pub fn cost_matrix(tracks: &[[f32; 4]], dets: &[[f32; 4]]) -> Vec<Vec<f32>> {
    tracks
        .iter()
        .map(|t| dets.iter().map(|d| 1.0 - iou(*t, *d)).collect())
        .collect()
}

/// `1 - IoU * score` — the association cost with detection confidence folded
/// in, which is what the reference tracker's `fuse_score` computes.
///
/// The argument for it: when two detections overlap one track similarly, pure
/// `IoU` picks by geometry alone and is indifferent to the detector saying one of
/// them is far more likely to be a real object. Folding the score in breaks
/// that tie toward the confident box.
///
/// It is NOT free — it makes the `match_thresh` gate stricter, because the
/// product is always ≤ the `IoU`. A fair test therefore has to re-sweep the
/// threshold rather than compare at the value tuned for pure `IoU`, or it prices
/// a gate change as an algorithm change.
#[must_use] 
pub fn cost_matrix_fused(
    tracks: &[[f32; 4]],
    dets: &[[f32; 4]],
    scores: &[f32],
) -> Vec<Vec<f32>> {
    tracks
        .iter()
        .map(|t| {
            dets.iter()
                .zip(scores.iter())
                .map(|(d, s)| 1.0 - iou(*t, *d) * s)
                .collect()
        })
        .collect()
}

/// Raise the cost of every CROSS-CLASS pair beyond any usable gate.
///
/// The cost matrix was pure geometry, and `Track::class_id` was stored, then
/// overwritten by whatever matched — so a car detection sitting where a person
/// was could take that person's track and silently relabel it. On MOT17-13,
/// 36.8 % of our detections are cars, buses and traffic lights, so this is not
/// hypothetical.
///
/// A separate pass rather than a parameter on `cost_matrix` because the second
/// association pass deliberately uses a different gate, and threading a class
/// rule through both is how one of them ends up forgotten.
pub fn forbid_cross_class(cost: &mut [Vec<f32>], track_cls: &[u32], det_cls: &[u32]) {
    for (i, row) in cost.iter_mut().enumerate() {
        for (j, c) in row.iter_mut().enumerate() {
            if track_cls.get(i) != det_cls.get(j) {
                *c = FORBIDDEN;
            }
        }
    }
}

/// Optimal one-to-one assignment minimising total cost, for a rectangular
/// matrix. Returns `(row, col)` pairs whose cost is at most `max_cost`.
///
/// Jonker-Volgenant-style shortest augmenting path with dual potentials — the
/// same algorithm `scipy.optimize.linear_sum_assignment` runs, which is what
/// the reference tracker calls. O(n^2 m) and n here is the number of live
/// tracks, so tens.
///
/// Pairs are filtered by `max_cost` AFTER solving, not before: removing
/// expensive edges up front changes which assignment is optimal, and a pair the
/// solver only chose because a cheaper one was taken elsewhere still tells you
/// the cheaper one was taken.
#[must_use] 
pub fn assign(cost: &[Vec<f32>], max_cost: f32) -> Vec<(usize, usize)> {
    assign_gated(cost, cost, max_cost)
}

/// Assign on one cost matrix, ADMIT on another.
///
/// Exists because folding detection confidence into the cost changes two
/// things at once, and they want separating. `1 - IoU * score` is a better
/// RANKING — when two detections overlap a track equally, the one the detector
/// believes in should win — but it is a worse GATE, because the product is
/// always ≤ the `IoU`, so a fixed `max_cost` silently tightens by a factor of the
/// score. Sweeping the threshold to compensate then prices a gate change as an
/// algorithm change, and the measured response is correspondingly jumpy.
///
/// So: rank by `rank_cost`, admit by `gate_cost`. "Whose box is it" and "is it
/// close enough to be anyone's" are different questions.
#[must_use] 
pub fn assign_gated(
    rank_cost: &[Vec<f32>],
    gate_cost: &[Vec<f32>],
    max_cost: f32,
) -> Vec<(usize, usize)> {
    assign_gated_flat(&CostMat::from_rows(rank_cost), &CostMat::from_rows(gate_cost), max_cost)
}

/// The first step of one row's search: the reduced cost `cost - v` of every
/// column into `minv`, and the smallest with its column (the first on a tie).
/// `(INFINITY, 0)` when no column has a finite cost. All three run over the
/// columns; slot 0 of the solver's arrays is not passed.
#[inline]
fn first_scan(costs: impl Iterator<Item = f32>, v: &[f64], minv: &mut [f64]) -> (f64, usize) {
    let (mut delta, mut best) = (f64::INFINITY, 0);
    for (j, ((c, v), m)) in costs.zip(v).zip(minv).enumerate() {
        let cur = f64::from(c) - v;
        // A NaN counts as unreachable, as it does for `cur < minv[j]` below.
        *m = if cur < f64::INFINITY { cur } else { f64::INFINITY };
        if *m < delta {
            delta = *m;
            best = j + 1;
        }
    }
    (delta, best)
}

/// Jonker-Volgenant on the flat matrix or, when it has more rows than
/// columns, on its transpose; the gate is read through a closure. One solver
/// and no copies.
fn solve(rank_cost: &CostMat, gate_at: impl Fn(usize, usize) -> f32, max_cost: f32) -> Vec<(usize, usize)> {
    let (rows, cols) = (rank_cost.n, rank_cost.m);
    if rows == 0 || cols == 0 {
        return Vec::new();
    }
    // The formulation below REQUIRES rows <= cols (see the module doc and
    // `rectangular_more_tracks_than_detections`): solve the transpose by
    // swapping the indices, swap the pairs back.
    let swapped = rows > cols;
    let (n, m) = if swapped { (cols, rows) } else { (rows, cols) };
    let rank = |i: usize, j: usize| f64::from(if swapped { rank_cost.at(j, i) } else { rank_cost.at(i, j) });
    let gate = |i: usize, j: usize| if swapped { gate_at(j, i) } else { gate_at(i, j) };
    const INF: f64 = f64::INFINITY;

    // u/v are dual potentials, p maps column -> assigned row (1-indexed via the
    // usual sentinel-row trick), way is the augmenting path predecessor.
    // `f64`, so that a potential of the size of `FORBIDDEN` still carries the
    // digits of an ordinary cost.
    let mut u = vec![0.0f64; n + 1];
    let mut v = vec![0.0f64; m + 1];
    let mut p = vec![0usize; m + 1];
    let mut way = vec![0usize; m + 1];
    // Per-row scratch, allocated ONCE per solve and refilled. These two were
    // allocated inside the row loop — 2n allocations per solve, ~2 000 solves
    // per 600-frame clip — and malloc/free were 42 % of the tracker's
    // instructions on the callgrind census. `fill` writes the same values
    // the fresh `vec!` held, so the solve is unchanged.
    let mut minv = vec![INF; m + 1];
    let mut used = vec![false; m + 1];

    for i in 1..=n {
        // The first step of a row starts from nothing: no column is used, no
        // `minv` is set and `u[i]` is still zero, so it is a plain scan. When
        // it lands on a free column, which is the usual case for boxes that
        // do not compete, the row is done and no scratch is touched.
        let (delta, j1) = if swapped {
            first_scan(rank_cost.d[i - 1..].iter().step_by(cols).copied(), &v[1..], &mut minv[1..])
        } else {
            first_scan(rank_cost.d[(i - 1) * cols..i * cols].iter().copied(), &v[1..], &mut minv[1..])
        };
        if !delta.is_finite() {
            continue;
        }
        u[i] += delta;
        if p[j1] == 0 {
            p[j1] = i;
            continue;
        }
        // The column is taken: go on from the state that step leaves.
        p[0] = i;
        way.fill(0);
        used.fill(false);
        used[0] = true;
        for c in &mut minv[1..] {
            *c -= delta;
        }
        let mut j0 = j1;
        loop {
            used[j0] = true;
            let i0 = p[j0];
            let mut delta = INF;
            let mut j1 = 0usize;
            for j in 1..=m {
                if used[j] {
                    continue;
                }
                let cur = rank(i0 - 1, j - 1) - u[i0] - v[j];
                if cur < minv[j] {
                    minv[j] = cur;
                    way[j] = j0;
                }
                if minv[j] < delta {
                    delta = minv[j];
                    j1 = j;
                }
            }
            if !delta.is_finite() {
                break;
            }
            for j in 0..=m {
                if used[j] {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
            if p[j0] == 0 {
                break;
            }
        }
        // Walk the augmenting path back, flipping assignments.
        loop {
            let j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
            if j0 == 0 {
                break;
            }
        }
    }

    let mut out = Vec::new();
    for j in 1..=m {
        let i = p[j];
        if i >= 1 && i <= n && gate(i - 1, j - 1) <= max_cost {
            out.push(if swapped { (j - 1, i - 1) } else { (i - 1, j - 1) });
        }
    }
    out.sort_unstable();
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Ranking and admission are genuinely separate matrices.
    ///
    /// The whole point of `assign_gated`: a pair too expensive to be ADMITTED
    /// under the ranking cost must still be admitted if the GATE cost allows
    /// it. Folding score into the cost made every pair look worse and silently
    /// tightened the threshold — this is the test that stops that returning.
    #[test]
    fn gate_admits_what_the_ranking_cost_would_reject() {
        let rank = vec![vec![0.9f32]];   // 1 - IoU*score, above max_cost
        let gate = vec![vec![0.5f32]];   // 1 - IoU,       below max_cost
        assert!(assign(&rank, 0.8).is_empty(), "ranking cost alone rejects it");
        assert_eq!(assign_gated(&rank, &gate, 0.8), vec![(0, 0)], "gate should admit");
    }

    /// The transposed path (more tracks than detections) must gate on the
    /// transposed GATE matrix, not on the ranking one.
    #[test]
    fn gate_survives_the_transpose_path() {
        // 3 tracks, 1 detection -> rows > cols, so the transpose branch runs.
        let rank = vec![vec![0.95f32], vec![0.90], vec![0.99]];
        let gate = vec![vec![0.70f32], vec![0.10], vec![0.90]];
        let got = assign_gated(&rank, &gate, 0.8);
        assert_eq!(got, vec![(1, 0)], "track 1 is both best-ranked and inside the gate");
    }

    /// A small deterministic generator: the tests below need many different
    /// problems, not random ones.
    struct Lcg(u32);
    impl Lcg {
        fn below(&mut self, n: u32) -> u32 {
            self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (self.0 >> 8) % n
        }
    }

    /// Reading the gate on demand gives the pairs the full gate matrix gave,
    /// classes included, on either side of the transpose.
    #[test]
    fn gate_on_demand_matches_the_full_gate_matrix() {
        let mut r = Lcg(5);
        for _ in 0..500 {
            let (n, m) = (r.below(9) as usize, r.below(9) as usize);
            let mut boxes = |k: usize| -> Vec<[f32; 4]> {
                (0..k)
                    .map(|_| {
                        let (x, y) = (r.below(60) as f32, r.below(60) as f32);
                        [x, y, x + 10.0 + r.below(40) as f32, y + 10.0 + r.below(40) as f32]
                    })
                    .collect()
            };
            let (t, d) = (boxes(n), boxes(m));
            let tc: Vec<u32> = (0..n).map(|_| r.below(2)).collect();
            let dc: Vec<u32> = (0..m).map(|_| r.below(2)).collect();
            let scores: Vec<f32> = (0..m).map(|_| 0.5 + r.below(50) as f32 / 100.0).collect();
            let mut rank = cost_matrix_fused_flat(&t, &d, &scores);
            let mut gate = cost_matrix_flat(&t, &d);
            forbid_cross_class_flat(&mut rank, &tc, &dc);
            forbid_cross_class_flat(&mut gate, &tc, &dc);
            let bits = |c: &CostMat| (c.n, c.m, c.d.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
            let one_walk = cost_matrix_by_class((&t, &tc), (&d, &dc), |iou, j| 1.0 - iou * scores[j]);
            assert_eq!(bits(&one_walk), bits(&rank), "fused {t:?} {d:?}");
            let one_walk = cost_matrix_by_class((&t, &tc), (&d, &dc), |iou, _| 1.0 - iou);
            assert_eq!(bits(&one_walk), bits(&gate), "plain {t:?} {d:?}");
            let cell = |i: usize, j: usize| if tc[i] == dc[j] { 1.0 - iou(t[i], d[j]) } else { FORBIDDEN };
            assert_eq!(assign_gated_by(&rank, cell, 0.8), assign_gated_flat(&rank, &gate, 0.8), "{t:?} {d:?}");
        }
    }

    /// `solve` with every row's search written as one loop: the form the first
    /// step was taken out of, kept as its oracle.
    fn solve_in_one_loop(
        rows: usize,
        cols: usize,
        rank_at: impl Fn(usize, usize) -> f32,
        gate_at: impl Fn(usize, usize) -> f32,
        max_cost: f32,
    ) -> Vec<(usize, usize)> {
        if rows == 0 || cols == 0 {
            return Vec::new();
        }
        // The formulation below REQUIRES rows <= cols (see the module doc and
        // `rectangular_more_tracks_than_detections`): solve the transpose by
        // swapping the indices, swap the pairs back.
        let swapped = rows > cols;
        let (n, m) = if swapped { (cols, rows) } else { (rows, cols) };
        let rank = |i: usize, j: usize| f64::from(if swapped { rank_at(j, i) } else { rank_at(i, j) });
        let gate = |i: usize, j: usize| if swapped { gate_at(j, i) } else { gate_at(i, j) };
        const INF: f64 = f64::INFINITY;

        // u/v are dual potentials, p maps column -> assigned row (1-indexed via the
        // usual sentinel-row trick), way is the augmenting path predecessor.
        let mut u = vec![0.0f64; n + 1];
        let mut v = vec![0.0f64; m + 1];
        let mut p = vec![0usize; m + 1];
        let mut way = vec![0usize; m + 1];
        let mut minv = vec![INF; m + 1];
        let mut used = vec![false; m + 1];

        for i in 1..=n {
            p[0] = i;
            let mut j0 = 0usize;
            minv.fill(INF);
            used.fill(false);
            loop {
                used[j0] = true;
                let i0 = p[j0];
                let mut delta = INF;
                let mut j1 = 0usize;
                for j in 1..=m {
                    if used[j] {
                        continue;
                    }
                    let cur = rank(i0 - 1, j - 1) - u[i0] - v[j];
                    if cur < minv[j] {
                        minv[j] = cur;
                        way[j] = j0;
                    }
                    if minv[j] < delta {
                        delta = minv[j];
                        j1 = j;
                    }
                }
                if !delta.is_finite() {
                    break;
                }
                for j in 0..=m {
                    if used[j] {
                        u[p[j]] += delta;
                        v[j] -= delta;
                    } else {
                        minv[j] -= delta;
                    }
                }
                j0 = j1;
                if p[j0] == 0 {
                    break;
                }
            }
            // Walk the augmenting path back, flipping assignments.
            loop {
                let j1 = way[j0];
                p[j0] = p[j1];
                j0 = j1;
                if j0 == 0 {
                    break;
                }
            }
        }

        let mut out = Vec::new();
        for j in 1..=m {
            let i = p[j];
            if i >= 1 && i <= n && gate(i - 1, j - 1) <= max_cost {
                out.push(if swapped { (j - 1, i - 1) } else { (i - 1, j - 1) });
            }
        }
        out.sort_unstable();
        out
    }

    /// Free columns, contested ones, ties, forbidden and non-finite costs, on
    /// either side of the transpose: the same pairs as the one-loop form.
    #[test]
    fn first_step_taken_out_matches_the_one_loop_form() {
        let mut r = Lcg(11);
        for round in 0..4000u32 {
            let (n, m) = (r.below(10) as usize, r.below(10) as usize);
            let d: Vec<f32> = (0..n * m)
                .map(|_| match r.below(24) {
                    0 | 1 => FORBIDDEN,
                    2 if round % 4 == 1 => f32::INFINITY,
                    3 if round % 4 == 1 => f32::NAN,
                    4 if round % 8 == 1 => f32::NEG_INFINITY,
                    // Few distinct values, so ties and contested columns.
                    _ if round % 2 == 0 => r.below(5) as f32 / 4.0,
                    _ => r.below(1 << 20) as f32 / (1 << 20) as f32,
                })
                .collect();
            let cost = CostMat { n, m, d };
            for max_cost in [0.8, f32::INFINITY] {
                let at = |i: usize, j: usize| cost.at(i, j);
                assert_eq!(solve(&cost, at, max_cost), solve_in_one_loop(n, m, at, at, max_cost), "{cost:?}");
            }
        }
    }

    /// The best matching of `cost` with every pair of the smaller side used, by
    /// trying them all: `(forbidden pairs, sum of the ordinary costs)`.
    fn best_by_trying_all(cost: &CostMat, row: usize, taken: &mut [bool], skips: usize) -> (usize, f64) {
        if row == cost.n {
            return (0, 0.0);
        }
        let mut best = (usize::MAX, 0.0);
        let mut offer = |pairs: usize, sum: f64| {
            if pairs < best.0 || (pairs == best.0 && sum < best.1) {
                best = (pairs, sum);
            }
        };
        if skips > 0 {
            let (pairs, sum) = best_by_trying_all(cost, row + 1, taken, skips - 1);
            offer(pairs, sum);
        }
        for j in 0..cost.m {
            if taken[j] {
                continue;
            }
            taken[j] = true;
            let (pairs, sum) = best_by_trying_all(cost, row + 1, taken, skips);
            taken[j] = false;
            let c = cost.at(row, j);
            if c == FORBIDDEN {
                offer(pairs + 1, sum);
            } else {
                offer(pairs, sum + f64::from(c));
            }
        }
        best
    }

    /// With several classes the matching must still be the best one: as few
    /// forbidden pairs as possible, and among those the least cost.
    #[test]
    fn forbidden_pairs_do_not_spoil_the_rest_of_the_matching() {
        let mut r = Lcg(21);
        for _ in 0..4000 {
            let (n, m) = (1 + r.below(5) as usize, 1 + r.below(5) as usize);
            let kinds = 1 + r.below(3);
            let tc: Vec<u32> = (0..n).map(|_| r.below(kinds)).collect();
            let dc: Vec<u32> = (0..m).map(|_| r.below(kinds)).collect();
            let d = (0..n * m).map(|_| r.below(10_000) as f32 / 10_000.0).collect();
            let mut cost = CostMat { n, m, d };
            forbid_cross_class_flat(&mut cost, &tc, &dc);

            let all = assign_flat(&cost, f32::INFINITY);
            assert_eq!(all.len(), n.min(m), "{cost:?}");
            let forbidden = all.iter().filter(|&&(i, j)| tc[i] != dc[j]).count();
            let sum: f64 = all.iter().filter(|&&(i, j)| tc[i] == dc[j]).map(|&(i, j)| f64::from(cost.at(i, j))).sum();
            let (least, least_sum) = best_by_trying_all(&cost, 0, &mut vec![false; m], n.saturating_sub(m));
            assert_eq!(forbidden, least, "{cost:?}: {all:?}");
            assert!((sum - least_sum).abs() < 1e-6, "{cost:?}: {all:?} costs {sum}, the best {least_sum}");

            // And no gate lets a forbidden pair through.
            assert!(assign_flat(&cost, 1.0).iter().all(|&(i, j)| tc[i] == dc[j]), "{cost:?}");
        }
    }

    #[test]
    fn iou_basics() {
        assert!((iou([0.0, 0.0, 10.0, 10.0], [0.0, 0.0, 10.0, 10.0]) - 1.0).abs() < 1e-6);
        assert_eq!(iou([0.0, 0.0, 10.0, 10.0], [20.0, 20.0, 30.0, 30.0]), 0.0);
        // half-overlap: inter 50, union 150
        let v = iou([0.0, 0.0, 10.0, 10.0], [5.0, 0.0, 15.0, 10.0]);
        assert!((v - 50.0 / 150.0).abs() < 1e-6, "{v}");
    }

    /// THE test that keeps Hungarian in place.
    ///
    /// Greedy takes the globally-cheapest edge first — (0,0) at 0.10 — and is
    /// then forced into (1,1) at 0.90, total 1.00. The optimal assignment is
    /// (0,1) + (1,0) = 0.20 + 0.15 = 0.35. A greedy implementation passes every
    /// other test in this file and fails this one.
    #[test]
    fn greedy_picks_a_worse_global_assignment() {
        let cost = vec![vec![0.10, 0.20], vec![0.15, 0.90]];
        let got = assign(&cost, 1.0);
        let total: f32 = got.iter().map(|(i, j)| cost[*i][*j]).sum();
        assert_eq!(got.len(), 2, "{got:?}");
        assert!(total < 0.40, "total {total} — this is the greedy answer");
        assert!(got.contains(&(0, 1)) && got.contains(&(1, 0)), "{got:?}");
    }

    #[test]
    fn rectangular_more_detections_than_tracks() {
        let cost = vec![vec![0.9, 0.1, 0.8]];
        let got = assign(&cost, 1.0);
        assert_eq!(got, vec![(0, 1)]);
    }

    #[test]
    fn rectangular_more_tracks_than_detections() {
        let cost = vec![vec![0.7], vec![0.2], vec![0.9]];
        let got = assign(&cost, 1.0);
        assert_eq!(got, vec![(1, 0)]);
    }

    /// Pairs above `max_cost` are dropped — an assignment is not a match.
    #[test]
    fn max_cost_filters_after_solving() {
        let cost = vec![vec![0.95, 0.99], vec![0.99, 0.10]];
        let got = assign(&cost, 0.5);
        assert_eq!(got, vec![(1, 1)], "{got:?}");
    }

    #[test]
    fn empty_inputs_are_not_a_panic() {
        assert!(assign(&[], 0.5).is_empty());
        let empty_row: Vec<Vec<f32>> = vec![vec![]];
        assert!(assign(&empty_row, 0.5).is_empty());
    }
}
