//! The best class of each timestep, for the CTC decoders.
//!
//! A decoder wants two things of every row of its probabilities: which class
//! is the largest, and how large. Candle answers them with two reductions,
//! `argmax` and `max`, each a scalar walk over the whole row, and the
//! recogniser's rows are 18,385 classes long. Here the row is walked once, in
//! lanes, for the maximum, and the class is where that value first stands: a
//! search that ends early, and at the first element when the step is blank.
//!
//! The answers are candle's to the bit. The comparison is its own, `if largest
//! < x` starting from the first element, so the first of several equal classes
//! wins, a NaN never replaces a number, and a row that starts with a NaN keeps
//! it. `tests::matches_candle` asserts it.

use candle_core::{CpuStorage, D, Result, Storage, Tensor};

/// `(argmax, max)` of every row of `probs` along its last dimension.
pub fn per_row(probs: &Tensor) -> Result<(Vec<usize>, Vec<f32>)> {
    let n = probs.dim(D::Minus1)?;
    {
        let (storage, layout) = probs.storage_and_layout();
        if n > 0
            && let Storage::Cpu(CpuStorage::F32(data)) = &*storage
            && let Some((start, end)) = layout.contiguous_offsets()
        {
            return Ok(data[start..end].chunks_exact(n).map(of_row).unzip());
        }
    }
    let class = probs.argmax(D::Minus1)?.flatten_all()?.to_vec1::<u32>()?;
    let value = probs.max(D::Minus1)?.flatten_all()?.to_vec1::<f32>()?;
    Ok((class.into_iter().map(|k| k as usize).collect(), value))
}

/// `(argmax, max)` of one row, which must not be empty.
pub fn of_row(row: &[f32]) -> (usize, f32) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 was just detected.
        #[allow(unsafe_code)]
        return unsafe { of_row_avx2(row) };
    }
    of_row_scalar(row)
}

/// Whether `top`, the largest value of `row`, is there once and everything
/// else is at least `margin` below it. False when the row holds a NaN, or when
/// `top` is infinite.
pub fn stands_clear(row: &[f32], top: f32, margin: f32) -> bool {
    /// How many are NOT at or below the floor: counted that way round, a NaN
    /// is one of them.
    #[inline(always)]
    #[allow(clippy::neg_cmp_op_on_partial_ord)]
    fn above(row: &[f32], floor: f32) -> u32 {
        row.iter().fold(0, |n, x| n + u32::from(!(*x <= floor)))
    }
    /// The same loop compiled for eight lanes.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    fn above_avx2(row: &[f32], floor: f32) -> u32 {
        above(row, floor)
    }
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 was just detected.
        #[allow(unsafe_code)]
        return unsafe { above_avx2(row, top - margin) } == 1;
    }
    above(row, top - margin) == 1
}

/// Candle's two folds in one, and the oracle of the lanes. aarch64 and wasm32
/// run it.
fn of_row_scalar(row: &[f32]) -> (usize, f32) {
    let mut best = (0, row[0]);
    for (i, &x) in row.iter().enumerate() {
        if best.1 < x {
            best = (i, x);
        }
    }
    best
}

/// [`of_row_scalar`] in four vectors of eight lanes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(unsafe_code)]
fn of_row_avx2(row: &[f32]) -> (usize, f32) {
    use std::arch::x86_64::*;
    // `max_ps(x, largest)` is `if x > largest { x } else { largest }`: with a
    // NaN on either side it keeps the second, which is the scalar comparison.
    let mut largest = [_mm256_set1_ps(row[0]); 4];
    let (blocks, tail) = row.as_chunks::<32>();
    for block in blocks {
        for (k, acc) in largest.iter_mut().enumerate() {
            // SAFETY: `k` is below 4, so the eight floats are in the block.
            let x = unsafe { _mm256_loadu_ps(block.as_ptr().add(8 * k)) };
            *acc = _mm256_max_ps(x, *acc);
        }
    }
    let mut lanes = [0f32; 32];
    for (k, acc) in largest.iter().enumerate() {
        // SAFETY: as above, eight floats of the thirty-two.
        unsafe { _mm256_storeu_ps(lanes.as_mut_ptr().add(8 * k), *acc) };
    }
    // Every lane started from the first element, so this does too.
    let max = lanes.iter().chain(tail).fold(row[0], |m, &x| if m < x { x } else { m });
    // The first element equal to it. A NaN maximum means the row starts with
    // one, which nothing replaces.
    let mut at = 0;
    for block in blocks {
        // `|` on purpose: with `||` each comparison waits for the ones before
        // it; like this all 32 are made, and can be made in lanes.
        #[allow(clippy::needless_bitwise_bool)]
        let found = block.iter().fold(false, |hit, &x| hit | (x == max));
        if found {
            break;
        }
        at += 32;
    }
    match row[at.min(row.len())..].iter().position(|&x| x == max) {
        Some(i) => (at + i, row[at + i]),
        None => (0, row[0]),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;

    /// Rows with ties, signed zeros and NaNs in every position that matters,
    /// at every length across two blocks.
    fn rows(n: usize) -> Vec<Vec<f32>> {
        let base: Vec<f32> = (0..n).map(|i| ((i * 37 + n) % 23) as f32 * 0.25 - 3.0).collect();
        let with = |at: usize, v: f32| {
            let mut r = base.clone();
            r[at % n] = v;
            r
        };
        let mut twice = with(n / 3, 9.0);
        twice[n - 1] = 9.0;
        vec![
            base.clone(),
            with(0, 9.0),
            with(n - 1, 9.0),
            with(n / 2, f32::NAN),
            with(0, f32::NAN),
            with(n / 2, f32::INFINITY),
            twice,
            vec![f32::NAN; n],
            (0..n).map(|i| if i % 2 == 0 { -0.0 } else { 0.0 }).collect(),
            vec![f32::NEG_INFINITY; n],
        ]
    }

    #[test]
    fn a_top_that_stands_clear() {
        for n in [1usize, 7, 8, 40, 1001] {
            let mut row: Vec<f32> = (0..n).map(|i| -(i as f32) - 1.0).collect();
            let at = n / 2;
            row[at] = 3.0;
            assert!(stands_clear(&row, 3.0, 1e-3), "{n}");
            for (other, clear) in [(3.0, false), (2.9995, false), (2.99, true), (f32::NAN, false)] {
                if n > 1 {
                    let mut row = row.clone();
                    row[(at + 1) % n] = other;
                    assert_eq!(stands_clear(&row, 3.0, 1e-3), clear, "{n}, {other}");
                }
            }
            row[at] = f32::INFINITY;
            assert!(!stands_clear(&row, f32::INFINITY, 1e-3), "{n}");
        }
    }

    #[test]
    fn matches_candle() {
        for n in (1..=70).chain([97, 1000, 18_385]) {
            let rows = rows(n);
            let flat: Vec<f32> = rows.concat();
            let t = Tensor::from_vec(flat, (1, rows.len(), n), &Device::Cpu).unwrap();
            let class = t.argmax(2).unwrap().flatten_all().unwrap().to_vec1::<u32>().unwrap();
            let value = t.max(2).unwrap().flatten_all().unwrap().to_vec1::<f32>().unwrap();
            let (k, v) = per_row(&t).unwrap();
            for i in 0..rows.len() {
                assert_eq!(k[i], class[i] as usize, "row {i} of {n}");
                assert_eq!(v[i].to_bits(), value[i].to_bits(), "row {i} of {n}");
                let plain = of_row_scalar(&rows[i]);
                assert_eq!((plain.0, plain.1.to_bits()), (k[i], v[i].to_bits()), "row {i} of {n}");
            }
        }
        // A view that is not contiguous goes through candle and agrees.
        let t = Tensor::from_vec(rows(9).concat(), (10, 9), &Device::Cpu).unwrap().t().unwrap();
        let (k, _) = per_row(&t).unwrap();
        let want = t.argmax(1).unwrap().to_vec1::<u32>().unwrap();
        assert_eq!(k, want.iter().map(|&k| k as usize).collect::<Vec<_>>());
    }
}
