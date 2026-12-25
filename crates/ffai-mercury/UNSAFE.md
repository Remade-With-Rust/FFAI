# ffai-mercury — `unsafe` inventory

Satisfies gate **H-16**. Every `unsafe` site in this crate, what it is for, and what makes
it sound. **Last audited: 2026-08-15** (survey depth — no Miri, no TSan; see H-23/H-24).

> **How this list was built, and why the obvious method undercounts — TWICE.** The
> workspace lint `unsafe_code = "warn"` enumerates 25 sites. It reports **nothing** for the
> 3 sites carrying `#[allow(unsafe_code)]`: an attribute that silences the lint also
> silences the inventory. It also reports nothing for code behind a `cfg` for a target you
> are not compiling — the 3 `#[cfg(not(target_arch = "x86_64"))]` fallback stubs were
> invisible on this x86 machine and were missed by the first pass of this file. They were
> caught later by `tools/lint_invariants.py`, which reads the SOURCE rather than the
> compiler's opinion about one target.
>
> The lesson generalises: **an inventory built from compiler output describes one
> configuration, not the crate.** `tools/lint_invariants.py` now enforces R1 (every unsafe
> site has a SAFETY comment) and R2 (every `#[allow(unsafe_code)]` file is named here) in
> CI, so neither blind spot can reopen.

**Totals**: **37 sites** — 18 blocks, 14 `unsafe fn`, 2 `unsafe impl`, 9 allow-suppressed.
**SAFETY comments**: 36, covering all 37 sites — the adjacent `unsafe impl Send`/`Sync`
pair at `decoder_kernels.rs:194-195` shares one comment. Each states the invariant *and*
what upholds it: for Class A the dominating `have_avx2()`/`have_f16c()` check, for Class B
the index arithmetic that makes the regions disjoint, for Class C the fact that the
invariant is **not** enforceable from inside this crate.

## Class A — SIMD kernels (`#[target_feature]`)

> **Drift, recorded 2026-11-07.** The 2026-11 instruction-veins campaign added `unsafe`
> sites without updating this file. By `tools/lint_invariants.py`'s pattern (one hit per
> `unsafe fn`, `unsafe impl` or `unsafe {` line), the counts moved from the pre-campaign
> tree (2635b6b) as follows: `asr/vocab_int8.rs` 4 → 17 (new blocked int8 kernels, their
> x2 pairing and two non-x86 stubs), `asr/f16_gemv.rs` 4 → 5 (the bias-fused GEMV call),
> `asr/flash_attn.rs` 22 → 23 (the strided-I/O kernel). All are Class A, guarded by the
> same `have_avx2()` / `have_f16c()` dispatch, and every one has a SAFETY comment (R1
> passes). The table and totals below predate them except where Classes D and E say
> otherwise; a full re-inventory is owed.


23 sites. `unsafe` here is a *compile-time capability* claim, not pointer arithmetic: a
`#[target_feature(enable = "avx2")]` function is `unsafe` because calling it on a CPU
without AVX2 is UB. Soundness therefore rests entirely on the runtime dispatch check.

| File | Sites | Guard |
|---|---|---|
| [`asr/flash_attn.rs`](src/asr/flash_attn.rs) | 15 — 7 blocks, 8 `fn` | `have_avx2()` / `have_f16c()`; non-x86 builds get an `unreachable!` stub |
| [`tts/decoder_kernels.rs`](src/tts/decoder_kernels.rs) | 4 — 212, 241, 1341 (blocks); 732 (`fn`) | same dispatch pattern |
| [`asr/f16_gemv.rs`](src/asr/f16_gemv.rs) | 2 — 141 (block); 153 (`fn`) | `have_f16c()` |
| non-x86 fallback stubs | 3 — one per kernel file | `unsafe fn` only to match the x86 signature; body is `unreachable!`, so no reachable code exists to be unsound |
| [`asr/vocab_int8.rs`](src/asr/vocab_int8.rs) | 2 — 202 (block); 237 (`fn`) | `have_avx2()` |

**Invariant**: every `#[target_feature]` function is called only from a path that has
already tested for that feature at runtime. Adding a call site without the check is UB on
older CPUs and will not fail any current test — the CI machine has AVX2.

Two of these blocks carry a *second* obligation beyond the feature check: `flash_attn`'s
f16 K/V views reinterpret candle's `F16` storage as `u16`, which is sound only because
`half::f16` is `repr(transparent)` over `u16` and the tensors were checked contiguous.
Both say so at the site.

### Kernels of the 2026-12 veins campaign

The first five files are new to this list, and their sites carry `#[allow(unsafe_code)]`,
so the compiler's lint does not report them. The other four gained sites. The counts are by
the pattern of `tools/lint_invariants.py`, before the campaign and after it, blocks in tests
included.

| File | Sites | What the `unsafe` is for | Why it is sound | Covered by |
|---|---|---|---|---|
| [`asr/layer_norm.rs`](src/asr/layer_norm.rs) | 0 → 3 | The call of `rows_avx2`, the `fn` itself, and its loads and stores through raw pointers | `lanes` returns before the call unless AVX2 was detected and `x`, the weight and the bias are contiguous f32 with `d` elements to a row. Both sides are cut by the same `LANES * d`, so a task gets the same whole rows of each. The pointer loop runs only on exactly eight rows and reads eight floats at `r * d + c` with `c + 8 <= d`; the columns left over are indexed with bounds checks | `lanes_match_candle_bitwise` |
| [`asr/mel.rs`](src/asr/mel.rs) | 0 → 1 | The call of `project_rows_avx2` | The feature is the only obligation: AVX2 and FMA are detected in the condition around the call, and the body is the safe `project_rows` | `projection_over_the_support_matches_scalar` |
| [`asr/speaker.rs`](src/asr/speaker.rs) | 0 → 1 | The call of `relu_norm_rows_avx2` | As above: AVX2 is detected in the condition around the call, the body is the safe `relu_norm_span` | `relu_norm_matches_the_five_ops` |
| [`asr/text_decoder.rs`](src/asr/text_decoder.rs) | 0 → 1 | The call of `gelu_span_avx2` | As above: AVX2 and FMA are detected in the condition around the call, the body is the safe `gelu_span_scalar` | `gelu_span_matches_scalar` |
| [`asr/vad.rs`](src/asr/vad.rs) | 0 → 3 | The call of `square_sums_avx2`; in it, one unaligned load and one unaligned store | AVX2 is detected in the condition around the call. The function asserts that it was given `7 * HOP_LENGTH + N_FFT` samples, and the load reads eight at `f * HOP_LENGTH + t` with `f < 8` and `t + 8 <= N_FFT` (a multiple of eight, asserted at compile time). The store is into a `[f32; 8]` | `square_sums_matches_scalar` |
| [`asr/f16_gemv.rs`](src/asr/f16_gemv.rs) | 5 → 9 | `narrow_f16c` (f32 to f16) and its call; the row loop `rows_f16` around `dot_f16` | `have_f16c()` is tested in `to_f16` and before the op is built. `narrow_f16c` stops at the last multiple of eight of two slices of one length, and `half::f16` is `repr(transparent)` over `u16`. `rows_f16` takes each row from `chunks_exact(d)`, `d` the length of `x` | `to_f16_matches_scalar`, `rows_match_scalar_bitwise` |
| [`asr/flash_attn.rs`](src/asr/flash_attn.rs) | 23 → 29 | The 6 x 16 and 4 x 16 tiles, one macro for both; two of the six are the test's own calls | Reached through `scores_tile` and `accum_pv` only, whose contract is the old one. `tile_rows` splits the rows into tiles that end at `whole <= rows`; columns past the last multiple of 16 stay in the scalar loop | `tiles_match_scalar_bitwise` |
| the same file, later | 29 → 37 | `flash_head_strided` and `flash_head_strided_io` (with their non-x86 stubs) are `unsafe fn` since they take the output as a raw pointer; the calls, the row slice and one test call | Class B below | `a_head_writes_its_own_band_and_no_other` |
| [`asr/vocab_int8.rs`](src/asr/vocab_int8.rs) | 17 → 26 | The row loops `rows_grouped`, `rows_paired` and `rows_legacy`, and their non-x86 stubs | `Int8Vocab::new` declines a machine without AVX2, so there is no value to project with. Every group and row is sliced out of the weights with a bounds check before the kernel gets a pointer | `grouped_rows_match_legacy_rows_bitwise` |
| [`tts/decoder_kernels.rs`](src/tts/decoder_kernels.rs) | 7 → 10 | The calls of `transpose_channel_avx2`, `leaky_span_mut_avx2` and `leaky_span_avx2` | The feature is the only obligation, detected before each call; the bodies are the safe portable loops | `transpose_channel_matches_every_tap`, `leaky_twins_match_scalar` |
| [`tts/decoder_kernels.rs`](src/tts/decoder_kernels.rs) | 10 → 11 | `conv_strip_avx2`, the strip of 24, 16 or 8 columns that `conv_quad_avx2` had written out twice, and its calls | Interior columns only, so every tap reads inside its row; each strip writes the columns it was called for | `conv_quad_is_the_plain_sum_at_every_width`, bit for bit |

A `#[target_feature]` function whose body is safe is declared as a safe `fn`: the compiler
then asks for `unsafe` at every caller that does not have the feature itself, and only there.
aarch64 and wasm32 compile none of these kernels and run the portable loop or candle's.

## Class B — raw-pointer sharing across rayon tasks

| Site | What it does | Argument | Status |
|---|---|---|---|
| [`tts/decoder_kernels.rs:194-195`](src/tts/decoder_kernels.rs#L194) | `unsafe impl Send`/`Sync` for `SendPtr(*mut f32)` | Chunk co-ranges partition `[0, c_out)` and block t-ranges partition `[0, l_out)`, so no two tasks address the same element | Documented at the site, **still unproven by tooling** — no TSan |
| `tts/decoder_kernels.rs:212, 241` | `from_raw_parts_mut` into the output buffer per task, and the kernel's reads of the input through a raw pointer | Disjointness as above. Inside the buffers because `conv1d_flat_prepacked_into` asserts the three lengths against the shape at its entry, in every build and without wrapping; `FlatDecoder::from_weights` already refuses a voice whose convs do not chain | SAFETY comment present; `conv1d_refuses_an_input_one_sample_short`, `conv1d_refuses_an_output_of_another_length` |
| `asr/flash_attn.rs`, `MergedAttnOp::cpu_fwd` and `flash_head_strided_io` | Each head gets a raw pointer to its column band; `from_raw_parts_mut` over the `HD` elements it owns in one row, one row at a time | Bands start at `h * HD` and are `HD` wide in rows of `heads * HD`, so no two heads share an element, and no `&mut` spans more than one head's part of one row. The last row of the last band ends at `seq * width`. Until 2026-12 every head had one slice from its band to the end of the buffer: the elements written were disjoint, the `&mut` slices were not | SAFETY comment present; `a_head_writes_its_own_band_and_no_other` |

**Invariant**: the index arithmetic that computes each task's region must be *provably*
non-overlapping. This is the crate's highest-risk `unsafe`: a wrong bound is a data race,
not a panic — silently wrong audio, or memory corruption, with no test failing.

**Open**: no TSan run (H-24), no Miri (H-23). The disjointness argument is now written at
the site rather than only in this file, but a comment is not a proof. TSan on the TTS
decode path remains the single highest-value item here.

## Class C — memory-mapped model weights (allow-suppressed)

| Site | What it does |
|---|---|
| [`asr/model.rs:110`](src/asr/model.rs#L110) | `VarBuilder::from_mmaped_safetensors` |
| [`asr/model.rs:118`](src/asr/model.rs#L118) | same, second mapping of the same blob |
| [`asr/aligner.rs:86`](src/asr/aligner.rs#L86) | same, for the alignment model |

**Invariant**: the mapped file must not change for the lifetime of the mapping. This is
**not enforceable from inside this crate** — any process with write access to the model
cache can violate it, and the result is immediate UB rather than a parse error.

This is R-001 in the audit and the primary path in the
[threat model](docs/threat-model.md#4-the-highest-value-attack-path). Deployers must treat
the model cache directory as security-relevant. The code-side mitigation is to assert the
upstream hash verification at this boundary instead of assuming it.

## Class D — OS thread-affinity FFI (allow-suppressed)

| Site | What it does |
|---|---|
| [`gemm_pin.rs`](src/gemm_pin.rs) Windows block | `GetProcessAffinityMask` + `SetThreadAffinityMask` on the current thread |
| [`gemm_pin.rs`](src/gemm_pin.rs) Linux block | `sched_getaffinity` + `sched_setaffinity` on the current thread |

Both pin one short-lived helper thread to the lowest allowed logical CPU, so gemm's
once-per-process CPUID cache detection reads the same core on every run (see the module
docs for the hybrid-CPU bug this fixes). **Invariant**: the handles are the OS
pseudo-handles for the calling process and thread (Windows) or pid 0 (Linux), and every
out-pointer is a live, aligned local of the size passed. Each call's failure return
leaves the thread unpinned, which is a valid state.

## Class E — write-before-read buffers (allow-suppressed)

| Site | What it does |
|---|---|
| [`buf.rs`](src/buf.rs) `filled_f32`, 2 blocks | `&mut [f32]` over a `Vec`'s spare capacity, then `set_len` |
| [`buf.rs`](src/buf.rs) `filled_f16`, 2 blocks | same for `half::f16` |

Added by the 2026-11 instruction-veins campaign and missed from this file until
`tools/lint_invariants.py` R2 flagged it. **Invariant**: the caller's closure writes every
element before `set_len` publishes the length. The element types have no invalid bit
patterns and no drop glue, so nothing is dropped on unwind. **Caveat**: forming a
`&mut [T]` over uninitialized memory is the pattern `ffai_core::fastops::ElemOp` already
uses, but it is not sound under a strict reading of the reference rules; a
`&mut [MaybeUninit<T>]` signature would be. A closure that skips an element would also
make the output depend on stale heap contents, which breaks determinism without
crashing. The identity gate is the check for that.

The 2026-12 veins campaign added callers of these functions, not sites. The obligation to
write every element is theirs. These have a test that compares the whole buffer with one
written another way: `rows_avx2` in `asr/layer_norm.rs`, `project_rows` in `asr/mel.rs`,
`im2col_rows` (`conv1d_rows_matches_candle`) and `relu_norm_rows` in `asr/speaker.rs`,
`gather_windows` in `asr/wav2vec2.rs` (`pos_conv_by_slices_matches_the_convolution`),
`narrow_f16c` in `asr/f16_gemv.rs`, and `leaky_into` and `im2col_k3_into`
(`im2col_k3_writes_every_element`) in `tts/decoder_kernels.rs`. The two buffers of
`FlatFlow` in that file have no unit test of their own: the loops there store every row,
and the check is the `dec_in` stage of `examples/vits_oracle.rs`, which needs the voice and
its fixtures. For `acts` that holds only if an in-layer gives `2 * hidden` rows, which
`FlatFlow::from_weights` checks (`a_flow_without_both_gate_halves_is_refused`).
`refill_f32` hands out a buffer that is initialized already, or one from `filled_f32`; it
holds no `unsafe` itself.

## Rules for changing anything here

1. Every new `unsafe` gets a `// SAFETY:` comment naming the invariant *and* what upholds
   it. "Coverage is 28/28" is a gate (H-16) — a new site without a comment breaks it.
2. Every new site is added to this file in the same commit, including `#[allow]`-ed ones.
3. Class A: prove the runtime feature check dominates the call site.
4. Class B: state the disjointness arithmetic explicitly; TSan before merge.
5. Class C: do not add another mapping without revisiting R-001.
6. Class D: affinity calls only; never pin a thread that outlives the call.
