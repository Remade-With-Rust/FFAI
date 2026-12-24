//! Output buffers that are written once, not cleared and then written.
//!
//! `vec![0f32; n]` in front of a kernel that writes every element is a pass
//! over memory whose result nobody reads. The allocator only hands it out for
//! free when the block is fresh from the system; a forward pass mostly reuses
//! blocks it has just freed, and those are cleared by hand.

use std::mem::MaybeUninit;

/// Set every element of `out` to `v` and hand it back as plain floats: for a
/// kernel that adds into its output and has to start from something.
#[allow(unsafe_code)]
pub fn filled(out: &mut [MaybeUninit<f32>], v: f32) -> &mut [f32] {
    out.fill(MaybeUninit::new(v));
    // SAFETY: the line above initialised every element.
    unsafe { out.assume_init_mut() }
}

/// A vector of `n` floats whose every element is written by `fill`.
///
/// # Safety
/// `fill` must initialise EVERY element of the slice it is handed (which has
/// length `n`). An element it skips would be read later as uninitialised
/// memory.
#[allow(unsafe_code)]
pub unsafe fn vec_filled_by(n: usize, fill: impl FnOnce(&mut [MaybeUninit<f32>])) -> Vec<f32> {
    let mut v = Vec::with_capacity(n);
    fill(&mut v.spare_capacity_mut()[..n]);
    // SAFETY: the capacity is at least `n`, and the caller's contract says
    // `fill` initialised the first `n` elements.
    unsafe { v.set_len(n) };
    v
}
