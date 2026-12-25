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

/// The cost of a pair that may not match.
///
/// A mark, not a number to weigh: every function here that returns pairs reads
/// any cost that is not finite as "never", works out from the other costs what
/// such a pair has to weigh in the search, and does not return it. So it holds
/// beside costs of any size.
pub const FORBIDDEN: f32 = f32::INFINITY;

/// What the search counts for a pair that may not match: more than a whole
/// matching of ordinary pairs can save, so that such a pair is the last
/// resort, and no more than that, so that `f64` potentials keep the digits of
/// the ordinary costs beside it.
///
/// With `k` pairs in a matching and `c` the largest ordinary cost in size, one
/// pair less that may not match changes the others by `(2 k - 1) c` at most.
fn forbidden_price(cost: &CostMat, largest: f32) -> f64 {
    if largest == 0.0 {
        return 1.0;
    }
    2.0 * cost.n.min(cost.m) as f64 * f64::from(largest)
}

/// The largest ordinary cost in size, and whether a cost is minus infinity.
fn survey(costs: &[f32]) -> (f32, bool) {
    // In lanes, as a float maximum vectorizes only when it is written so.
    const LANES: usize = 4;
    let (mut most, mut least) = ([0.0f32; LANES], [0.0f32; LANES]);
    let mut take = |i: usize, c: f32| {
        let size = if c.abs() < f32::INFINITY { c.abs() } else { 0.0 };
        most[i] = if size > most[i] { size } else { most[i] };
        least[i] = if c < least[i] { c } else { least[i] };
    };
    let (blocks, rest) = costs.as_chunks::<LANES>();
    for block in blocks {
        for (i, &c) in block.iter().enumerate() {
            take(i, c);
        }
    }
    for &c in rest {
        take(0, c);
    }
    (most.into_iter().fold(0.0, f32::max), least.contains(&f32::NEG_INFINITY))
}

/// [`forbid_cross_class`] on the flat form.
pub fn forbid_cross_class_flat(cost: &mut CostMat, track_cls: &[u32], det_cls: &[u32]) {
    let m = cost.m;
    if m == 0 {
        // No detections: nothing to forbid, and `chunks_exact_mut(0)` panics.
        return;
    }
    for (i, row) in cost.d.chunks_exact_mut(m).enumerate() {
        // A box without a class agrees only with another one without.
        let (known, rest) = row.split_at_mut(det_cls.len().min(m));
        let Some(tc) = track_cls.get(i) else {
            known.fill(FORBIDDEN);
            continue;
        };
        rest.fill(FORBIDDEN);
        // Every cell is written, so that the walk vectorizes.
        for (c, dc) in known.iter_mut().zip(det_cls) {
            *c = if dc == tc { *c } else { FORBIDDEN };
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
/// has no use for the whole matrix. A pair that `rank_cost` forbids is not
/// asked for.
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

/// Mark every CROSS-CLASS pair as [`FORBIDDEN`].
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
///
/// A cost that is not finite ([`FORBIDDEN`], an infinity, a NaN) marks a pair
/// that may not match. It is never returned, whatever `max_cost` is, and the
/// rest get their best matching: as many ordinary pairs as possible, and among
/// those matchings the cheapest.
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
/// The costs are finite. All three run over the columns; slot 0 of the
/// solver's arrays is not passed.
#[inline]
fn first_scan(costs: impl Iterator<Item = f64>, v: &[f64], minv: &mut [f64]) -> (f64, usize) {
    let (mut delta, mut best) = (f64::INFINITY, 0);
    for (j, ((c, v), m)) in costs.zip(v).zip(minv).enumerate() {
        let cur = c - v;
        *m = cur;
        if cur < delta {
            delta = cur;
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
    let (largest, below_all) = survey(&rank_cost.d);
    if below_all {
        // Minus infinity forbids like the other one, but a minimum keeps it.
        let d = rank_cost.d.iter().map(|&c| if c == f32::NEG_INFINITY { FORBIDDEN } else { c }).collect();
        return solve(&CostMat { d, ..*rank_cost }, gate_at, max_cost);
    }
    // Every cost the search sees is a finite number. With `n <= m` a row then
    // always reaches a free column. The price is above every ordinary cost, so
    // the smaller of the two is the cost of an ordinary pair and the price of
    // a forbidden one; a NaN is not smaller.
    let forbidden = forbidden_price(rank_cost, largest);
    let price = |c: f32| {
        let c = f64::from(c);
        if c < forbidden { c } else { forbidden }
    };
    let rank = |i: usize, j: usize| price(if swapped { rank_cost.at(j, i) } else { rank_cost.at(i, j) });
    const INF: f64 = f64::INFINITY;

    // u/v are dual potentials, p maps column -> assigned row (1-indexed via the
    // usual sentinel-row trick), way is the augmenting path predecessor.
    // `f64`, so that a potential of the size of `forbidden` still carries the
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
            first_scan(rank_cost.d[i - 1..].iter().step_by(cols).map(|&c| price(c)), &v[1..], &mut minv[1..])
        } else {
            first_scan(rank_cost.d[(i - 1) * cols..i * cols].iter().map(|&c| price(c)), &v[1..], &mut minv[1..])
        };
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
            debug_assert!(delta.is_finite(), "no free column for row {i} of {n}x{m}");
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
        if i == 0 {
            continue;
        }
        let (t, d) = if swapped { (j - 1, i - 1) } else { (i - 1, j - 1) };
        // A forbidden pair is only the solver's way to finish the row, and an
        // infinite `max_cost` does not admit one either.
        if rank_cost.at(t, d).is_finite() && admits(gate_at(t, d), max_cost) {
            out.push((t, d));
        }
    }
    out.sort_unstable();
    out
}

/// Whether a pair of this gate cost may match.
fn admits(gate: f32, max_cost: f32) -> bool {
    gate < FORBIDDEN && gate <= max_cost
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
            let cell = |i: usize, j: usize| if tc[i] == dc[j] { 1.0 - iou(t[i], d[j]) } else { FORBIDDEN };
            assert_eq!(assign_gated_by(&rank, cell, 0.8), assign_gated_flat(&rank, &gate, 0.8), "{t:?} {d:?}");
        }
    }

    /// The mask of the flat form is a walk of its own: it forbids what the form
    /// with rows forbids, for class lists of the wrong length too.
    #[test]
    fn the_class_mask_is_the_same_on_both_forms() {
        let mut r = Lcg(3);
        for _ in 0..500 {
            let (n, m) = (r.below(6) as usize, r.below(20) as usize);
            let mut classes = |k: usize| -> Vec<u32> {
                let k = (k + r.below(3) as usize).saturating_sub(1);
                (0..k).map(|_| r.below(3)).collect()
            };
            let (tc, dc) = (classes(n), classes(m));
            let mut rows: Vec<Vec<f32>> = (0..n).map(|i| (0..m).map(|j| (i * m + j) as f32).collect()).collect();
            let mut flat = CostMat { n, m, d: rows.concat() };
            forbid_cross_class(&mut rows, &tc, &dc);
            forbid_cross_class_flat(&mut flat, &tc, &dc);
            assert_eq!(flat.d, rows.concat(), "{tc:?} {dc:?}");
        }
    }

    /// `solve` with every row's search written as one loop: the form the first
    /// step was taken out of, kept as its oracle.
    fn solve_in_one_loop(
        rows: usize,
        cols: usize,
        forbidden: f64,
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
        let rank = |i: usize, j: usize| {
            let c = if swapped { rank_at(j, i) } else { rank_at(i, j) };
            if c.is_finite() { f64::from(c) } else { forbidden }
        };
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
                assert!(delta.is_finite(), "no free column for row {i}");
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
            let (t, d) = if swapped { (j - 1, p[j].wrapping_sub(1)) } else { (p[j].wrapping_sub(1), j - 1) };
            if p[j] != 0 && rank_at(t, d).is_finite() && admits(gate_at(t, d), max_cost) {
                out.push((t, d));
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
                let want = solve_in_one_loop(n, m, forbidden_price(&cost, survey(&cost.d).0), at, at, max_cost);
                assert_eq!(solve(&cost, at, max_cost), want, "{cost:?}");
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
            if !c.is_finite() {
                offer(pairs + 1, sum);
            } else {
                offer(pairs, sum + f64::from(c));
            }
        }
        best
    }

    /// With several classes, and with costs that are not finite, the matching
    /// must still be the best one: as few forbidden pairs as possible, and among
    /// those the least cost. The same for costs of any size and either sign,
    /// and no gate lets a forbidden pair through.
    #[test]
    fn forbidden_pairs_do_not_spoil_the_rest_of_the_matching() {
        let mut r = Lcg(21);
        for round in 0..6000 {
            let (n, m) = (1 + r.below(5) as usize, 1 + r.below(5) as usize);
            let kinds = 1 + r.below(3);
            let tc: Vec<u32> = (0..n).map(|_| r.below(kinds)).collect();
            let dc: Vec<u32> = (0..m).map(|_| r.below(kinds)).collect();
            let (scale, shift) = [(1.0, 0.0), (1e-12, 0.0), (4e6, 0.0), (1e30, 0.0), (2.0, -1.0), (1e9, -5e8)][round % 6];
            let odd = [f32::INFINITY, f32::NAN, f32::NEG_INFINITY];
            let d = (0..n * m)
                .map(|_| match r.below(12) {
                    k @ 0..=2 if round % 4 == 1 => odd[k as usize],
                    _ => (r.below(10_000) as f32 / 10_000.0).mul_add(scale, shift),
                })
                .collect();
            let mut cost = CostMat { n, m, d };
            forbid_cross_class_flat(&mut cost, &tc, &dc);

            let all = assign_flat(&cost, f32::INFINITY);
            assert!(all.iter().all(|&(i, j)| tc[i] == dc[j] && cost.at(i, j).is_finite()), "{cost:?}: {all:?}");
            let forbidden = n.min(m) - all.len();
            let sum: f64 = all.iter().map(|&(i, j)| f64::from(cost.at(i, j))).sum();
            let (least, least_sum) = best_by_trying_all(&cost, 0, &mut vec![false; m], n.saturating_sub(m));
            assert_eq!(forbidden, least, "{cost:?}: {all:?}");
            let slack = 1e-6 * f64::from(scale);
            assert!((sum - least_sum).abs() < slack, "{cost:?}: {all:?} costs {sum}, the best {least_sum}");
        }
    }

    /// A row that can reach no free column must not take the column of a row
    /// that could, and an infinite `max_cost` admits every ordinary pair only.
    #[test]
    fn a_row_without_a_finite_cost_takes_nobodys_match() {
        for never in [f32::INFINITY, f32::NAN, f32::NEG_INFINITY, FORBIDDEN] {
            assert_eq!(assign(&[vec![0.1, never], vec![0.9, never]], 0.5), [(0, 0)], "{never}");
            assert_eq!(assign(&[vec![0.9, never], vec![0.1, never]], 0.5), [(1, 0)], "{never}");
            assert_eq!(assign(&[vec![0.1, 0.9], vec![never, never]], 0.5), [(0, 0)], "{never}");
            assert_eq!(assign(&[vec![never, never], vec![0.1, 0.9]], 0.5), [(1, 0)], "{never}");
            assert_eq!(assign(&[vec![0.1, never], vec![0.9, never]], f32::INFINITY), [(0, 0)], "{never}");
            assert!(assign(&[vec![never]], f32::INFINITY).is_empty(), "{never}");
        }
        assert!(assign_gated(&[vec![0.1]], &[vec![FORBIDDEN]], f32::INFINITY).is_empty());
    }

    /// The class rule holds beside costs that are not overlaps.
    #[test]
    fn a_forbidden_pair_loses_to_an_ordinary_one_of_any_cost() {
        for c in [0.0f32, 1e-30, 2e6, 1e30, f32::MAX, -2e6] {
            let mut cost = vec![vec![c, 0.0]];
            forbid_cross_class(&mut cost, &[1], &[1, 2]);
            assert_eq!(assign(&cost, f32::MAX), [(0, 0)], "{c}");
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
