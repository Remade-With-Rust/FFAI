# Minerva ledger

One line of evidence per brick. Commit hashes refer to the development history, which was
squashed when Minerva was published; `rusty_ternary` revisions are from before its 0.1.0 release.
Machine: i7-14650HX (8P+8E, 24 threads, L3 30 MB), 2 x 16 GB DDR5-5600 (dual channel,
89.6 GB/s theoretical), Windows 11, rustc 1.95.0.

## Brick a — roofline (2026-11-23)

Instrument: `minerva roofline` (`src/roofline.rs`).

### Bytes per token — deterministic, from the file's tensor table

`ours-i2_s.gguf` (our I2_S export of bitnet-b1.58-2B-4T):

| term | bytes / token | note |
|---|---:|---|
| ternary projections (210 `I2_S` tensors, 30 layers x 7) | 521.0 MB | codes + per-tensor scale block |
| head (tied `token_embd`, 128,256 x 2,560, f16) | 656.7 MB | **55.7 % of a token** |
| norms (f32) | 1.76 MB | |
| embedding row (input lookup) | 5 KB | |
| KV cache (f16, K+V, 30 layers x 640) | 76.8 KB per cached position | 78.6 MB at position 1,024 |
| **total at position 0** | **1,179.5 MB** | |

With an int8 head screen (one byte an element + an f32 bound a row; the 1-12 survivors'
exact recompute is ignored), the head is 328.9 MB and a token is **851.6 MB, -27.8 %**.
That confirms the brief's "roughly a quarter" from the file's own counts.

### Read bandwidth — CONTENDED, a lower bound, not yet banked

Method: a 512 MiB buffer (17x L3), every page pre-written; N scoped threads each sum a
contiguous share (8 independent lanes); a NULL arm runs the same harness over 0 bytes;
read and null arms run ABBA, 21 passes each, plus one warm-up pass discarded. The clock is
`Instant` (QPC, 100 ns); GB/s = bytes / (arm - null arm). The process ran at High
priority, unpinned (a multithreaded read). **The box was loaded:** `faucet.exe` (another
project) was using ~55 % of all 24 threads, a solidcraft release build was running, and
only 3.6 GB of RAM was free. Read spread was 1.36-1.91x, so treat the medians as a floor.

| threads | best GB/s | median GB/s | null / read |
|---:|---:|---:|---:|
| 1 | 16.2 | 14.2 | 0.5 % |
| 2 | 25.4 | 20.9 | 1.1 % |
| 4 | 37.7 | 28.7 | 2.0 % |
| 6 | 47.6 | 40.7 | 3.8 % |
| 8 | 48.3 | 43.5 | 4.1 % |
| 12 | 58.5 | 58.2 | 7.8 % |
| 16 | 68.4 | 56.7 | 12.1 % |
| 24 | 71.0 | 69.8 | 14.8 % |

### Ceiling (at the 24-thread median, 69.8 GB/s): tok/s <= bandwidth / bytes per token

| head | pos 0 | pos 64 | pos 512 | pos 1024 |
|---|---:|---:|---:|---:|
| f16 | 59.2 | 58.9 | 57.3 | 55.5 |
| int8 screen | 82.0 | 81.5 | 78.4 | 75.0 |

At 8 threads (43.5 GB/s) the f16 ceiling is 36.9 tok/s at position 0.

### What it decides

- **The head is the biggest single term (55.7 %).** That makes brick d (the int8 screen)
  worth up to 1.39x on the ceiling, more than any ternary-kernel change can buy.
- **TL1 does not save bytes; TL2 does.** TL1 is still 2 bits a weight. TL2 packs 3 weights
  in 5 bits (1.67 bits a weight), so it would cut the 521 MB ternary stream by about 87 MB
  per token: -7.4 % of a token with the f16 head, -10.2 % with the int8 screen. Brick e
  prices TL2 on that, plus an Ir count. It cannot be refuted on bytes alone.
- **Brick d requirement (the trainer team, 2026-11-23):** with the screen, the f16 head is read
  only for its 1-12 survivor rows a token (5 KB each) plus the input embedding row. So keep it
  **memory-mapped from the GGUF, not loaded**: resident becomes ~520 MB of codes + 328 MB of
  int8 head + KV, not +657 MB more, and that matters for a phone's budget. Measure resident set and
  page faults in both arms. Two caveats: mapping is `unsafe` (a fenced seam under
  `unsafe.md`, outside the `forbid` library core), and wasm32 has no mmap, so the browser
  build keeps the f16 head out of memory some other way (fetch survivor rows on demand, or
  ship the int8 screen plus an f16 side file).
- **The ceiling does not go in the README** until the bandwidth is rerun on a quiet box.
- **Open:** a clean rerun (faucet stopped, free RAM restored), then a P-core-only
  affinity sweep to see what the E-cores add.

## Brick b: the scalar engine, end to end (2026-11-23)

`src/model.rs` (GGUF load and checks), `src/engine.rs` (the `build_bitnet_158` graph, f16 KV
cache, greedy), `src/kernel.rs` (the I2_S GEMV, rows split across rayon), `src/numerics.rs`
(the float arithmetic). Run with `minerva generate --ids F --new N`.

### Gate: bitnet.cpp's tokens, teacher-forced, under the near-tie rule — PASS

`tools/conformance.py`:
our greedy ids for each bench prompt, then bitnet.cpp's `llama-server` (765741d, Windows MSVC,
CPU, n_probs 256) asked for its distribution at every step of them. The result is in
`docs/conformance-b.json`.

| prompt | in / out | agree | worst gap |
|---|---|---:|---:|
| p64 | 64 / 48 | 48/48 | 0 |
| p256 | 256 / 48 | 48/48 | 0 |
| p512 | 512 / 48 | 47/48 | 0.0012 |
| p1024 | 1024 / 48 | 48/48 | 0 |

The one parting (p512 step 38) is a near-tie on both sides: bitnet.cpp has 0.4538 against
our token's 0.4526, and we have 0.467 against 0.430. **191/192 steps, gate < 0.1.**

- **The gate can fail:** `--poison` (our ids rotated by one) reads 43/48 with a worst gap of
  0.998, exit 1.
- **The quick gate against bitnet.cpp's own greedy output** (`bitnet-golden/cpp-ours.json`,
  3 prompts x 16): 48/48. After renormalising ours over its top-4 (that server softmaxes
  among the top n_probs only), the largest probability difference is 0.050.

### Arithmetic rules adopted here (`numerics.rs`), for "same file, same tokens on every device"

- The integer paths are exact: the I2_S product and `act_quant`.
- Every transcendental (`expf`, `cosf`, `sinf`, `powf`) comes from the pure-Rust `libm` crate,
  never the platform libm (MSVC CRT, glibc and wasm differ in the last bit).
- Float dot products use one canonical order: 16 lanes, multiply then add, no FMA, a fixed
  pairwise reduction. The SIMD twins (brick c) must reproduce it bit for bit.
- Scale-setting sums (RMS norm, softmax denominator) run in f64, sequentially, as `ggml_float`.
- f16 rounding happens where the reference rounds: K and V cached as f16, the query and the
  attention weights rounded to f16 before their products, and the hidden state rounded to f16
  before the head.
- RoPE is NEOX (pairs half a head apart), with the angle advanced by repeated f32
  multiplication, as `ggml_rope`.
- The loader refuses RoPE scaling, `rope_freqs`, partial RoPE, and any tensor of the wrong
  type or shape.

### Speed, for orientation only (contended box, not a measurement)

24 threads, the scalar row product, no SIMD: decode 9.7-12.4 tok/s, which is already 16-21 %
of the contended 59 tok/s ceiling. Prefill runs the GEMV once per token (p1024: 69.6 s,
68 ms a token), so a GEMM prefill that decodes each weight row once for many tokens is open
work. It is not on the decode path the bench gates.

### Open

- Rows split across threads need a row-range GEMV from `rusty_ternary`; closed in brick c by
  its public `gemv_codes` (pin `e68e203`), which every tier's scalar arm calls.
- Activation rounding: rusty_ternary ties to even (training's rule); bitnet.cpp rounds half
  away from zero. They can part only on exact ties, which the near-tie gate covers.

## Brick c: a SIMD twin for every scalar kernel (2026-11-23)

`src/simd/` (`mod.rs` holds dispatch and the reach census; `x86.rs`, `neon.rs` and `wasm.rs`
hold the twins; `tests.rs` holds the oracle tests). Every kernel on the decode path has a
twin at each tier, **bit-identical** to its scalar oracle:

| kernel | oracle | SSSE3 | AVX2 | NEON | SIMD128 |
|---|---|:-:|:-:|:-:|:-:|
| I2_S GEMV | `rusty_ternary::kernel::gemv_codes` | yes | yes | yes | yes |
| f16 mat-vec (head, attention scores) | `numerics::dot16_f16{,_bytes}` | yes | yes | yes | yes |
| attention value sum | `numerics::weighted_sum_f16` | yes | yes | yes | yes |
| act_quant | `rusty_ternary::quant::act_quant` | yes | yes | yes | yes |
| rms_norm | `numerics::rms_norm` | yes | yes | yes | yes |
| softmax (scale, max, exp, sum) | `numerics::softmax` | yes | yes | yes | yes |
| f16 <-> f32 conversions | `half` | yes | yes (F16C) | yes | yes |
| finish, ReLU²·up, residual add, RoPE | `numerics::*` | yes | yes | yes | yes |

The only per-token code left scalar is the RoPE angle table: 64 `libm` cos/sin values a token,
which is setup, not a kernel.

**Oracle changes, made in scalar first so they could be twinned:** the f64 sums that set a
scale (RMS norm, softmax denominator) moved from a sequential order to 4 f64 lanes (an order
every ISA can express). `exp` moved from libm to `exp_canon`: Cephes' polynomial behind a
ties-to-even range reduction, plain f32 multiplies and adds, within 3e-7 of exp. Softmax now
takes the attention scale, as `soft_max_ext` does.

**Dispatch:** `Isa` is opaque, built only by run-time detection or a checked `MINERVA_ISA`, so
safe code cannot name an unsupported tier. Dispatch happens once per kernel call, with the loop
inside the `#[target_feature]` function. `unsafe` is confined to `src/simd/`; the crate is
`deny(unsafe_code)`.

### Validation

- **Oracle tests:** 22 tests, every kernel at every supported tier, `assert_eq!` on bits.
  Inputs cover every tail length, ±128 saturation, subnormals, ±0, ±inf, and exact rounding
  ties.
  - x86 (scalar, ssse3, avx2) runs natively.
  - **wasm32 (scalar, simd128) runs under wasmtime**, simd128 and scalar-only builds both.
  - The f16->f32 sweep covers all 65,536 halves; **f32->f16 was swept over all 2^32 floats** on
    SSSE3 and AVX2 (55 s, `--ignored`).
- **Planted bugs, each caught:** a dropped `- Σa` in the AVX2 GEMV, a reordered SSE reduction
  (a 1-ulp drift), and an FMA in the AVX2 mat-vec.
- **End to end, five configurations, one hash:** a golden prompt (13 + 16) gives the same 16
  ids and the same FNV-1a over every generated step's 128,256 logit bits (`f2f2db068ec651cb`)
  on x86 scalar, SSSE3 and AVX2, and **in WebAssembly** (`minerva.wasm`, wasmtime) at scalar
  and simd128.
- **Reach census:** each tier's run shows 100.00 % of every kernel's elements at that tier,
  with element counts equal across tiers. The GEMV counts 58,353,254,400 = 28 steps x
  2,084,044,800 weights.
- **Conformance gate rerun (default tier, AVX2):** 190/192, worst gap 0.0154, **PASS**
  (`docs/conformance-c.json`). The new parting (p1024 step 21) is a coin flip on both sides
  (bitnet.cpp 0.4802 / 0.4648, ours 0.4732 / 0.4702). The int8 activation quantiser is
  discontinuous, so a last-bit oracle change can move a probability ~0.02 downstream; that is
  what the near-tie rule absorbs. The golden prompts still give 48/48, and the worst probability
  difference is unchanged at 0.0501.
- **Clippy `-D warnings`** clean on x86_64, aarch64, wasm32+simd128 and wasm32 scalar-only.
- **NEON is compiled and clippy-clean but NOT executed:** this host has no ARM hardware and no
  emulator, and WSL is paused. Its tests need one run on an aarch64 machine.

### Speed (`tools/tier_ab.py`): one binary, `MINERVA_ISA` per arm, 10 rotated rounds, internal clock

24 threads, p64 + 64 new. Every run printed the same logits hash (work parity OK). The box
was lightly loaded (another session's build at ~9 % CPU).

| tier | decode tok/s median (min-max) | vs scalar | prefill p64 median |
|---|---|---|---:|
| scalar | 14.21 (13.09-14.40) | 1.000x | 3.26 s |
| ssse3 | 29.07 (25.46-30.01) | 2.036x, 10/10, z = +3.16 | 1.14 s |
| avx2 | 37.18 (34.87-38.62) | 2.650x, 10/10, z = +3.16 | 1.07 s |
| null (avx2 vs avx2) | median 0.969, range 0.858-1.059 | | |

AVX2 over SSSE3 is 1.18-1.40x per round (10/10), beyond the null range. In wasm, one thread:
simd128 2.90 tok/s against scalar 1.11 (2.6x).

At 37.2 tok/s x 1,179.5 MB a token, decode streams ~44 GB/s: 63 % of the contended 69.8 GB/s
ceiling. The f16 head is still 55.7 % of those bytes, which is brick d's target.

### Open

- Run NEON's tests on aarch64.
- Prefill is still one GEMV per token. `rusty_ternary::kernel::gemm_codes` (pinned) plus a
  GEMM twin that decodes each weight row once for many tokens is the prefill lever.
- Bandwidth rerun on a quiet box (still open from brick a).

## Standing rule: engine comparisons run at EQUAL thread counts (2026-11-23)

Every Minerva vs bitnet.cpp (or any other engine) corpus comparison sets the thread count
explicitly on both engines: Minerva's `--threads` and bitnet.cpp's `-t` / `-tb`. The count is
recorded on every row, and each count is its own matched pair (8 vs 8, 24 vs 24). No
cross-thread number goes in a report, this ledger or the README. The one bitnet.cpp CPU number
we hold (25.8 tok/s decode at 8 threads, a 2026-11-21 WSL smoke run) is not comparable to any
Minerva number above, all of which were taken at 24 threads.

## Brick d: the int8 head screen, and the copies around the model (2026-11-23)

Run through `codec-memory-copies`: instruments first, then each hop A/B'd.

### Instruments added

- `memstat` (Windows `K32GetProcessMemoryInfo`) at the end of `generate`: page faults, peak and
  final working set, peak private commit.
- `--features census-alloc`: a counting allocator. It reports allocations per phase (load,
  prefill + first, decode) and is off in every timed build.
- `tools/cold_ab.py`: a cold-cache load A/B. Each run gets a fresh `robocopy /J` (unbuffered)
  copy of the model, then the same copy again warm as the control.
- `tools/tier_ab.py --var X`: any env var as the A/B arm. Ids must be equal across arms, and the
  logits hash equal within an arm.

### Baseline (brick c plumbing, p64 + 64)

- Load 0.41 s.
- 1,220 MB peak private commit and ~301,600 page faults: the whole-file heap copy.
- 409,688 allocations at load. These are the GGUF metadata's vocabulary strings (128,256
  tokens + 280,147 merges) copied by `rusty_ternary::gguf::Gguf::parse`.
- Decode: 3.83 allocations a token (~6 KB). At ~100 ns each that is under 1 us of a ~27 ms
  token, priced as negligible and not chased.

### Copy 1: the model memory-mapped instead of read onto the heap (native; wasm keeps the read)

| | heap copy | map | map + prefetch hint |
|---|---:|---:|---:|
| warm load | 0.41 s | 0.04 s | 0.04-0.11 s |
| peak private commit | 1,220 MB | 33 MB | 33 MB |
| cold load + first token (`cold_ab.py`, 3 rounds, median) | 29.2 s / 32.4 s (two runs) | 34.0 s | **28.7 s** |
| warm load + first token | 2.04 s / 1.79 s | 1.79 s | **1.62 s** |

A plain map is 1.16x slower cold than the streamed read: the first token faults the file in
page by page. `PrefetchVirtualMemory` (Windows) / `madvise(WILLNEED)` (unix) right after
mapping is an async hint that fixes it, so the map now wins cold and warm. Cold numbers are
disk-bound on this drive (~43 MB/s). Logits are unchanged (`f2f2db068ec651cb`).
`MINERVA_LOAD=read` keeps the streamed read as the A/B arm.

### The screen (`src/head.rs`, `simd::i8f_matvec`)

The greedy head reads an int8 copy (328 MB, built at first use) instead of the f16 head
(657 MB), with a proven per-row bound. Only the rows it cannot rule out are recomputed in f16.
The token is the full head's by proof (the bound and its proof are in `head.rs`), and it
follows a design first measured in our private trainer.

- **Refuted first: an int8 activation (an integer screen).** Its bound term
  `s ‖q‖ ‖x - t·a‖` ran 1.1-4.7x the weight term: this model's hidden state has outlier
  channels (`max|x|/rms` 5.5-22.5). That left 98.8 and 38,751 survivors a step on two golden
  prompts. The `simd::i8_gemv` kernel stays in tree, tested, but unused.
- **Kept: int8 weights x f32 activation**, in the canonical 16-lane order. The products are
  exact (8 + 11 bits), so the twins are bit-identical to the oracle at every tier.

**Survivors a step** (rows recomputed exactly, of 128,256):

| prompt | avg | most |
|---|---:|---:|
| golden 0 / 1 / 2 (16 steps) | 1.81 / 33.69 / 2.94 | 7 / 157 / 7 |
| p64 / p256 / p512 / p1024 (48 steps) | 2.19 / 5.35 / 2.69 / 14.73 | 11 / 137 / 10 / 563 |

**Validation:**

- `MINERVA_HEAD=verify` runs the screen and the full head every step and errors on any
  difference: 240 steps, no difference.
- At scalar, ssse3 and avx2 the survivor sets are identical, and so are the ids.
- The conformance gate passes: 190/192, worst gap 0.0154 (`docs/conformance-d.json`). The
  full-head logits hashes are identical to brick c's, and the gate now also requires the
  screened ids to equal the full head's on every bench prompt.
- The census shows `i8f_matvec` at 100 % of its tier.

**Copy 2: the f16 head released from the working set.** Building the int8 copy read the whole
f16 head, and those pages stayed resident: the working set went **1,207 -> 1,538 MB**. The
build now runs chunk by chunk and drops each chunk's f16 pages (`VirtualUnlock` /
`madvise(DONTNEED)`; a later read re-faults them from the file cache):

| p64 + 64 | full head | screen, no release | screen + release |
|---|---:|---:|---:|
| working set | 1,207 MB | 1,538 MB | **884 MB** (peak 897) |
| peak private commit | 33 MB | 352 MB | 351 MB (the int8 copy) |

This is the trainer team's predicted phone budget: 521 MB of codes + 328 MB int8 + KV. The
screen adds no allocation a token (decode stays at 3.83).

**Speed** (`tier_ab.py --var MINERVA_HEAD --arms full,screen,screen`, 12 rotated rounds, 24
threads, p64 + 64; ids equal across arms). The box was loaded by another session's build
(~11 % CPU):

| head | decode tok/s median (min-max) | vs full |
|---|---|---|
| full | 31.30 (25.72-36.44) | 1.000x |
| screen | 37.71 (29.00-41.31) | **1.168x, 12/12, z = +3.46** |
| null (screen vs screen) | median 1.001, range 0.889-1.251 | |

The screen won every round by 1.10-1.31x. The byte arithmetic (1,179.5 -> 851.6 MB a token)
predicts at most 1.385x if decode were purely bandwidth-bound; at ~63 % of bandwidth, 1.17x
is consistent. The screen's build costs a one-time ~0.2 s on the first token.

### NEON executed (closes brick c's open item)

On a Pixel 9 Pro XL (Android 17, aarch64, adb over Wi-Fi), with the test binary built with the
NDK r27c linker: tiers `["scalar", "neon"]`, all 24 oracle tests pass, and **the exhaustive
f32->f16 sweep (all 2^32) passes on NEON** (67.3 s). The binary was deleted from the phone
afterwards. The CPU also has asimddp, i8mm and sve2, so dot-product and i8mm tiers are now
testable.

### Open

- The 409,688 load-time allocations are in `rusty_ternary`'s metadata parse (the vocabulary).
  Minerva does not need the vocabulary; a parse mode that skips arrays is a rusty_ternary
  question for the trainer team.
- A sidecar int8 head file would skip the build and never touch the f16 head at all. That is
  an export-format question (keyed to the model's hash).
- Prefill is still one GEMV a token (GEMM via `gemm_codes` is next).

## Brick g, first matched-thread race vs bitnet.cpp (2026-11-23, run by the trainer team)

> **Withdrawn (2026-11-25).** The opponent was a locally patched MSVC build of bitnet.cpp
> (BitNet's CMake supports only clang), and the harness compared token counts, not ids. The
> figures are removed; the clang reruns are in "Laptop races against clang bitnet.cpp" below.

What it did show, and what drove the next bricks: decode led at matched threads, mostly from the
int8 head screen, and prefill trailed because Minerva still ran one GEMV a token.

## Next brick (plan): GEMM prefill, from the trainer team's prefill audit of 2011d91 (2026-11-23)

The audit was read-only, through the codec-vectorize-kernel and codec-memory-copies lenses.
Ranked inputs:

1. **Root cause, memory traffic:** prefill runs one GEMV per prompt token, so every token
   streams all 521 MB of codes. p512 reads 512 x 521 MB = 267 GB, which at 31-40 GB/s (8
   threads) is 6.7-8.6 s against the measured 8.65 s, so the arithmetic closes. It is the
   front-drain pattern: the same bytes moved N times. bitnet.cpp reads the weights once a
   batch and is compute-bound.
2. **GEMM shape:**
   - Unpack each code vector once and apply it to a tile of tokens.
   - The token tile's activations stay L1-resident (8 tokens x 2,560 B; `down` 6,912 B).
   - Register-tile 2-4 rows x 4 tokens of i32. Loops: rows outer, then k blocks, then tokens.
   - Gate: one token's result must be bit-identical to `gemv_codes`, `assert_eq!` against
     `rusty_ternary::kernel::gemm_codes` (pinned, 03ebc97).
3. **Missing ISA rungs:**
   - This CPU has **AVX-VNNI** (confirmed locally: `avxvnni=true`, no AVX-512).
     `_mm256_dpbusd_avx_epi32` fuses maddubs + madd + add with no i16 step.
   - The Pixel has `asimddp` (sdot) and `i8mm`.
   - New tiers `Avx2Vnni` and `NeonDot`, each `assert_eq!` to the oracle. Decode is
     memory-bound and will barely move; compute-bound prefill should.
   - **Correction to the audit's i16 budget:** the oracle and the twins accept the invalid
     code 3 (it contributes 2a), so a block can reach 4 x 768 = 3,072 per i16 lane. That
     allows at most 10 blocks in i16 before widening, not 15.
4. **Fork-join tax:**
   - ~240 rayon regions a token (7 projections x 30 layers + attention). At 5-15 us each that
     is 1-4 ms of a ~22 ms decode token.
   - GEMM prefill pays it once a batch.
   - For decode, fuse q/k/v and gate/up into one region each (they share one activation).
     Measure it with a par-region census, before and after.
5. **Prefill attention** is O(n²) per-position mat-vecs (p512 ~1e10 f16 MACs). A tiled causal
   kernel (query tile x key blocks, online softmax) follows once the GEMM lands.

Bounds: p512 is 1.2 T MACs, and ideal AVX-VNNI on 8 P-cores is ~2 T MAC/s, so the compute floor
is ~0.6 s. bitnet.cpp does 3.1 s at 8 threads, so beating it on prefill is realistic. Every
measurement runs at equal threads, on p64 and p512.

## Brick e0: code 3 refused at load (2026-11-23)

`rusty_ternary::i2s::check_codes` (pin e68e203) runs once per projection in `Model::load`. A
tensor holding code 3 (not an I2_S weight; no writer emits it) is a load error naming the
tensor, so every kernel may take `code <= 2` as given: the i16 budget is 15 blocks, and the
VNNI / sdot range proofs are tighter.

- Both GGUFs load: ours, and **Microsoft's `ggml-model-i2_s.gguf` (their converter's output)
  holds no code 3**.
- `model::tests::a_tensor_holding_code_3_is_refused` plants `0xff` in `blk.0.attn_q` and
  expects the error.
- **Cost:** warm load 0.04 -> 0.27 s, but load + first token is unchanged (1.61-1.72 s, against
  1.62 s): the scan pages the codes in at load instead of at the first token. Cold
  (`cold_ab.py`, 3 rounds) load + first token is 28.75 s, against 28.7 s.

## Brick e1: GEMM prefill (2026-11-23)

`Session::prefill` runs a prompt in batches of up to 128 tokens.

- Every per-token operation (norms, quantisation, RoPE, KV store, attention, residual) is the
  same as in `step`.
- The seven projections per layer are batched through `simd::ternary_gemm` / `kernel::gemm_par`.
  The output is `[rows, tokens]`; threads split the rows; each code block is unpacked once and
  applied to a tile of 8 tokens held in 8 i32 accumulators (single-token tail tiles).
- So the weights stream once per batch, not once a token. The audit's root cause: p512 used to
  read 267 GB.
- `MINERVA_PREFILL=step` keeps the per-token path as the A/B arm and the oracle.

**Gates:**

- `ternary_gemm` is `assert_eq!` to `rusty_ternary::kernel::gemm_codes` at every tier, x86
  native and wasm simd128 under wasmtime; the cases include ±128/127 saturation and token
  counts with tails.
- End to end, full head, `MINERVA_PREFILL=step` vs the GEMM: the logits hashes are identical on
  p64 (`1c2856725481ae14`) and p512 (`b94e537d411a31eb`).
- Conformance gate PASS, 190/192, worst gap 0.0154 (`docs/conformance-e1.json`). Every bench
  prompt's logits hash is identical to bricks c and d.
- Clippy `-D warnings` on x86_64, aarch64, wasm32 ± simd128.

**Speed** (`tier_ab.py --var MINERVA_PREFILL --arms step,gemm,gemm --threads T --new 8`, 6
rotated rounds; "prefill" is the `prefill + first` median, so it includes the first decoded
token and the one-time ~0.2 s screen build):

| threads | prompt | step | GEMM | speedup | null arm (gemm#2 / gemm), on decode |
|---|---|---:|---:|---:|---|
| 8 | p64 | 1.40 s | 0.56 s | **2.5x** | 0.958 (0.84-1.06) |
| 8 | p512 | 11.18 s | 3.37 s | **3.3x** | 0.992 (0.62-1.04) |
| 12 | p64 | 1.47 s | 0.55 s | **2.7x** | 1.006 (0.93-1.14) |
| 12 | p512 | 10.74 s | 3.27 s | **3.3x** | 0.995 (0.91-1.11) |

Decode is unchanged (within the null arm), as it must be. At 24 threads (gate run), p1024
prefill went from 22.2 s to 6.2 s.

Next: brick e2, the `Avx2Vnni` and `NeonDot` GEMM tiers. Prefill is now compute-bound, so a
fused `vpdpbusd` / `sdot` should show.

## Brick e2: AVX-VNNI and NEON-dot tiers (2026-11-23)

New tiers `avx2vnni` (AVX2 + F16C + AVX-VNNI; `Isa::best` on this CPU) and `neondot` (NEON +
dotprod).

- They change only the ternary GEMV and GEMM. `vpdpbusd` / `sdot` take codes <= 2 times the
  activations straight into i32, in place of `pmaddubsw` + `paddw` + `pmaddwd` + `paddd`.
- Every other kernel at these tiers runs its `avx2` / `neon` twin.
- `sdot` is a one-instruction inline `asm!` helper, because `vdotq_s32` is unstable
  (`stdarch_neon_dotprod`) on the pinned 1.95 toolchain. It is register-only:
  `pure, nomem, nostack`.
- **Census bug caught by its own test:** cells are written by the tier's discriminant but were
  read by its position in `TIERS`, which now differ. `snapshot` now indexes by discriminant.

**Gates:**

- `avx2vnni` passes every oracle test (`assert_eq!` on the GEMV and GEMM).
- Conformance PASS 190/192 at `avx2vnni` (`docs/conformance-e2.json`), screen ids == full ids.
- Clippy `-D warnings` on x86_64, aarch64, wasm32 ± simd128.
- **NEON-dot: compiled for aarch64; its oracle run on the Pixel is pending** (wireless adb
  re-pair).

**Speed:** `tier_ab.py --var MINERVA_ISA --arms avx2,avx2vnni,avx2vnni --threads T --new 32`, 6
rotated rounds, paired prefill speedups. Work parity OK.

| threads | prompt | prefill+first speedup, each vnni arm (median) | wins | decode |
|---|---|---|---|---|
| 8 | p64 | 1.055x / 1.046x | 4/6, 4/6 | 0.95-0.98x (within null 0.88-1.05) |
| 8 | p512 | 1.097x / 1.200x | 6/6, 4/6 | 1.09x |
| 12 | p64 | 1.081x / 1.066x | 4/6, 5/6 | 1.04-1.05x |
| 12 | p512 | 1.204x / 1.087x | 4/6, 6/6 | 1.03-1.05x |

At p512 the gain is real: pooled, 10/12 at both thread counts (z ≈ +2.3). Kept. It is far
short of ~2x. the trainer team's reading (V1 below): the GEMM tile is 1 row x 8 tokens, so every
activation load feeds one dot instruction and the loop is load-bound. Attention and the
per-token glue now also share p512's cost.

## Instruction-reduction veins (the trainer team's read of d25f871, 2026-11-23): the work queue after e2

Instrument: static instructions per innermost loop / MACs retired, from the LINKED binary's
asm (`cargo rustc --release --bin minerva -- --emit asm`; ThinLTO makes library asm lie), with
census call counts as work-parity anchors. Intel SDE gives dynamic counts if needed.

- **V1:** tile R rows x T tokens in the GEMM (each activation load feeds R dots, each
  unpacked code T); sweep R x T within 16 ymm.
- **V2:** with codes <= 2, keep AVX2 / SSSE3 per-block sums in i16 for up to 15 blocks, then
  widen once. Applies to the decode GEMV too.
- **V3:** grouped-query attention widens each f16 K and V element once per query head (4 per
  KV head). Process a group's 4 heads per KV row: one widen, 4 chains, each in its current
  order, so bit-identical.
- **V4:** `census::add` runs on every dispatcher call. Gate it on a relaxed `AtomicBool` set
  by `--census`.
- **V5:** loop-invariant broadcasts and recomputed constants in the per-token glue (the asm
  INVARIANT / HALF-STORE greps).

Each gets an `assert_eq!` twin gate plus an unchanged logits hash, or a recorded refutation.
Order: e2's NeonDot run, V1, V3, V2, V4, then bricks 3-4.

## Brick e1b: prefill's transpose + finish, parallel and fused (2026-11-23)

**Instrument first:** `src/prof.rs` adds coarse prefill stage timers (`MINERVA_PROF=1`; a few
scopes a layer phase, one relaxed load when off). At `c7ae4c1`, p512 prefill split as:

| threads | total | GEMM | transpose + finish | attention | other |
|---|---:|---:|---:|---:|---:|
| 8 | 3.97 s | 58.6 % | **25.8 %** | 6.5 % | 9.2 % |
| 12 | 3.11 s | 55.7 % | **28.5 %** | 5.7 % | 10.1 % |

A quarter of prefill was the serial gather of each token's column out of the GEMM's
`[rows, tokens]` sums (512-byte strides), plus a separate `finish` pass. It is now parallel over
blocks of 16 tokens (each 64-byte line of the sums read once), with the scalar `finish` (the
oracle, which the twins equal bit for bit) fused into the same pass. The logits hashes are
unchanged (p64 `1c2856725481ae14`, p512 `b94e537d411a31eb`). The stage went 1.03 s -> 0.16 s at
8 threads.

**Paired A/B, old binary (`c7ae4c1`) vs new** (`tier_ab.py --var EXE`, 6 rotated rounds, two
new arms, `--new 8`), prefill speedups:

| threads | p512 | p64 |
|---|---|---|
| 8 | **1.329x / 1.204x, 6/6 + 6/6** | 1.019x / 1.034x |
| 12 | **1.218x / 1.239x, 6/6 + 6/6** | 1.043x / 1.033x |

After: p512 at 8 threads is about 2.3 s (GEMM 71 %, finish 7 %, attention 8 %, other 14 %).
The serial per-token loops in "other" are next.

## Copies audit of the kernels and glue (codec-memory-copies, 2026-11-23)

A grep of every allocation / collect / fill / copy in `engine`, `head`, `kernel`, `numerics`,
`model` and `simd/*`, each classified by how often it fires. **No front-drain and no
runtime-length memcpy on a hot path; no copy inside any kernel** (kernel tails and lane
stores are at most 16 elements).

- **Decode, 3.87 allocations a token: rayon's injector, now fixed.** Traced with the census
  allocator's new backtrace mode (`MINERVA_ALLOC_TRACE`; it now also hooks `alloc_zeroed`):
  `crossbeam_deque::Injector::push` from `kernel::gemv_par` and `Session::forward`, a 1,520 B
  block every 63 jobs. Every one of the ~240 parallel regions a token was injected from the
  main thread, a non-pool thread. `generate` now runs on a pool worker (`rayon::scope`), so
  nested regions fork through the worker's own deque. `MINERVA_POOL=outside` keeps the old arm.
  - Counter: **3.93 -> 0.07 allocations a decode token**. Logits hash unchanged.
  - Clock (`tier_ab.py --var MINERVA_POOL`, 6 rounds, two inside arms), decode p64 + 64:
    **8T 1.224x / 1.187x (12/12)**, **12T 1.291x / 1.251x (12/12)**; null arms 0.97 / 0.98.
    p512 prefill: inside the noisy null arm (0.76-1.71), no claim.
- Prefill batch buffers: 14 fresh zeroed vectors a 128-token batch (~31 MB), +25,808 page
  faults at p512 (415,385 against the step path's 389,577). Measured next.
- `sums` collect in `bitlinear_batch` (210 a batch, ~0.5 KB each) and the session buffers
  (once): negligible.
- `i8f_matvec_scalar` builds a temp row per call: scalar tier only.
- `read_chunked` zero-fill then read: wasm / `MINERVA_LOAD=read` only. It stays: wasmtime
  refuses one 1.2 GB read, which the chunks work around.
- The "3.87 a token" reported in brick d was this injector, not the engine's own buffers;
  the engine allocates nothing a decode step.
- **Refuted (reverted): reusing the prefill batch buffers across batches.** Moving the 14
  buffers into the session (grown, never re-zeroed; every cell written before it is read) is
  bit-identical, including p1024's shorter final batch (logits hash `566af54a37be0f53` both
  ways), and deterministically cuts page faults by **53,963 at p1024 and 19,245 at p512**.
  The clock did not move: old (`c2dd617`) vs new, 6 rounds, two arms:
  - 8T p512: 0.958x / 0.954x (4/12)
  - 12T p512: 1.020x / 1.083x (7/12)
  - 8T p1024: 1.029x / 1.035x (9/12)

  That is within the null arms (0.69-1.42, 0.88-1.11, 0.82-1.08), consistent with the
  estimated 1-2 %. It also cost +27 MB of peak working set (916 -> 943 MB), which counts
  against the phone budget. Reverted because it is not measurably faster, not because it is
  measurably worse.

## Norm / quantise chain: deterministic instruction wins W1-W3 (2026-11-23)

Instrument: a static instruction counter (`asm_count.py`, the trainer team's), static instructions
per innermost loop trip from the LINKED binary's asm (AVX2), divided by the elements a trip
retires. The chain runs 4 times a layer per token (2,560 + 2,560 + 2,560 + 6,912 = 14,592
elements).

| step | baseline | after | commit |
|---|---:|---:|---|
| `act_sum` pass (inlined, SSE2 baseline) | 13 per 8 = 1.625/elem | removed (fused into the quantiser: 4 `vpaddd` per 32) | W1 `42d4dba` |
| quantise loop | 36 per 32 = 1.125 | 40 (W1) -> **28 per 32 = 0.875** | W2 `829f76a` |
| rms_norm sum of squares | 16 per 16 = 1.00 | **12 per 16 = 0.75** | W3 `bbff372` |
| rms_norm apply | 15 per 32 = 0.47 | unchanged | |
| max \|x\| | 12 per 32 = 0.375 | unchanged | |
| **chain total** | **4.60/elem** | **2.47/elem (-46 %)** | |

- **W1:** the quantiser holds each code as an i32 lane in -128..=127 (so the saturating pack
  stores exactly it) and adds the lanes as it goes. `act_quant_sum` returns (scale, sum).
  `Session::forward`'s static size went 1,138 -> 970.
- **W2:** `|x·s| <= 127·(1+2u)` because `s = 127/max|x|` (or `|x| < 1e-5` under the floor), so
  the oracle's clamp never acts. `cvtps2dq` / `vcvtnq` round ties-to-even, so the separate round
  goes too. The NaN mask stays.
- **W3:** an f32 squared is exact in f64 (48 of 53 bits), so `fma(v, v, acc)` == `acc + v·v` bit
  for bit (`vfmadd231pd`, NEON `vfmaq_f64`). The avx2 tier now requires `fma`.
- **Trap seen on the way:** a 188-insn "loop" in `act_quant_avx2` is the scalar tail
  (`quant_one`), auto-vectorised 32 wide by LLVM with a scalarised conversion. It never runs
  (the tail is < 32 elements); it is static size only. Read the op mix before trusting a loop's
  identity.
- **Gates for each:** `assert_eq!` vs the oracles at every tier (x86 native, wasm simd128
  under wasmtime), the fused sum against `act_sum`; logits hashes unchanged (p64
  `1c2856725481ae14`, p512 `b94e537d411a31eb`); clippy `-D warnings` on 4 builds.
- **Clock:** pre-W1 `1325dac` vs W1-W3, 6 rounds, two arms. Prefill p512: 8T 1.04x / 1.03x (9/12),
  12T 0.99x / 1.01x. Decode p64 + 64: 8T 0.99x / 0.95x, 12T 1.01x / 0.98x. All within the null
  arms. That matches the counter: ~0.9 M insns a token, ~0.25 % of decode, ~2-4 % of the
  serial share of prefill. The verdict is the counter (codec-measurement §15: sub-1 % bricks);
  the clock shows no regression. **Below clock resolution, not "no effect".**
- **Not built (arithmetic):** W4, fusing max|x| into the norm's apply pass. It saves 0.125/elem
  (~55k insns a token) for two new fused kernels across four tiers.
- The time lever left in this chain is not instructions but its serial execution in prefill
  (it runs token by token on one thread, the "other" ~14 %). Parallelise it across tokens.

## Hammer round 2 (2026-11-23): the per-token chain across tokens, V1, V3, V4, V2

Every row is bit-identical (logits hashes unchanged on p64 / p512 / p1024) and gated by
`assert_eq!` vs the oracles at every tier; clippy clean. Counts are from
`asm_count.py` (linked asm); clocks from `tier_ab.py --var EXE`, old binary vs new, 6-10
rotated rounds, two new arms, null arm beside each.

| commit | change | count | clock |
|---|---|---|---|
| `6a85b07` | prefill's per-token loops (norm + quant x3, residual adds, relu²+subnorm+quant, RoPE+KV+round) run in parallel across tokens | (time win) "other" 0.32 -> 0.08 s at p512 8T | p512 1.09/1.18x (8T), 1.07/1.04x (12T); p64 1.01-1.04x |
| `e017486` | V1: 2-row x 4-token VNNI GEMM tile | 53 -> 67 insns, **33 -> 18 loads** per 1,024 MACs (the 1x8 tile folds its activation loads into `vpdpbusd`) | **p512 1.13/1.14x (8T), 1.20/1.21x (12T), 24/24**; GEMM 1.76 -> 1.21 s |
| `1d6776c` | V3: grouped-query attention kernels (each f16 K / V element widened once per 4-head group), prefill only | scores 68 -> 24 per 16 K elements for 4 heads (-65 %), values 68 -> 52 (-24 %) | prefill p512 1.01-1.04x, p1024 1.05-1.10x |
| `4f942f5` | V4: census off unless `--census` (relaxed flag, outlined cold counter) | dispatchers -5..-10 insns each (e.g. `ternary_gemm` 224 -> 215) | (per-dispatch tax, below resolution) |
| `c2b6bc7` | V2: i16 sums across 15 blocks in the AVX2 GEMM tile (non-VNNI CPUs) | 91 -> 76 insns per 1,024 MACs (-16 %) | at `MINERVA_ISA=avx2`: 1.00-1.06x, within null |

**Refuted and recorded:**

- **Grouped decode attention:** 5 tasks (one a KV head) against 20 measured 0.95-0.99x at
  64-1,088 positions; the lost parallelism outweighs the 4x widen saving. Decode stays one
  task a query head.
- **V2 in the GEMV:** 20 -> 20 insns a block, so `gemv_avx2` is unchanged.
- **Lesson (V1):** for a load-bound kernel, the static instruction count points the wrong way
  when the baseline folds its loads into memory operands. Quote loads per trip beside insns;
  `asm_count.py` now counts folded loads (the trainer team).

Counted toward the goal of 10: W1, W2, W3, V1, V3, V4, V2 (7). Time wins beside them: the rayon
pool fix, e1b, the parallel per-token chain.

## The last three (2026-11-23)

| commit | change | count | clock |
|---|---|---|---|
| `45cc198` | decode GEMV (VNNI) in row pairs, two accumulators a row (4 independent `vpdpbusd` chains, not one 4-deep chain a block) | 11 -> 11.5 insns a row-block (latency, not instructions) | **decode 8T 1.052/1.040x (16/16)**, 12T 1.013/1.016x |
| `ce0a766` | V5: head screen loads each 8-byte half straight into `vpmovsxbd` (LLVM had rebuilt the high half via `vpbroadcastq`); softmax exp drops the never-acting upper clamp and fuses the exact `n·C1` step | `i8f_matvec` 22 -> 20 per trip (-9 %); softmax 41 -> 38 per 8 elements (-7 %) | 0.99-1.01x, within null (below resolution) |
| latest | decode runs q\|k\|v and gate\|up under one `rayon::join` each | sync points 7 -> 4 a layer (210 -> 120 a token) | **decode 8T 1.045/1.051x, 12T 1.034/1.046x (15/16 each)** |

**Refuted / not built:**

- Softmax constants as 8-lane statics: LLVM re-derived the broadcasts (41 -> 41). They are pure
  load uops in an ALU-bound loop.
- **Brick 4, tiled prefill attention, as planned.** An online-softmax tile reorders the
  softmax sums, so it cannot be bit-identical to the canonical oracle. The bit-identical
  variant, tiling query tokens over each widened K row, only re-saves the widening, which V3
  already cut to ~12 % of the score kernel: under 1 % of prefill. Not built.

**Counted toward the goal of 10:** W1, W2, W3, V1, V3, V4, V2, the paired GEMV, V5, and the q|k|v +
gate|up join. Every one is bit-identical, gated by `assert_eq!` and the logits hashes.

## NeonDot executed on the Pixel (closes brick e2's open item, 2026-11-23)

Pixel 9 Pro XL, Android 17, aarch64, wireless adb; test binary built with the NDK r27c
linker: tiers `["scalar", "neon", "neondot"]`. **All 26 oracle tests pass at every tier**,
including the `sdot` (inline `asm!`) GEMV and GEMM against `gemv_codes` / `gemm_codes`, and
the exhaustive f32 -> f16 sweep passes (93.8 s). The binary was deleted from the phone
afterwards (`ls` confirms).

## Final matched race vs bitnet.cpp (the trainer team, 2026-11-23)

> **Withdrawn (2026-11-25).** The opponent was a locally patched MSVC build of bitnet.cpp
> (BitNet's CMake supports only clang), and the harness compared token counts, not ids. The
> figures are removed; the clang reruns are in "Laptop races against clang bitnet.cpp" below.

## Corrections (2026-11-25)

- **Both race sections above are withdrawn**; see the note at the head of each.
- **The conformance gate's reference is the Windows MSVC `bitnet-win` build too** (its default
  `--server`), so every 190/192 above is agreement with that build. Rerun the gate against the
  clang build when it exists.
- **Scope of "same file, same tokens":** full-model logit-bit equality is shown for x86 tiers and
  for wasm32 under wasmtime, the latter on brick c only (16 tokens, before the screen, GEMM
  prefill and grouped attention). The Pixel ran kernel tests only. No full model has run on a
  phone or in a browser.
- **Counted wins: 7, not 10.** W1, W2, W3, V2, V3, V4 and V5 lower an instruction count. V1
  (53 -> 67), the paired GEMV (11 -> 11.5) and the q|k|v + gate|up join do not; they are time
  wins.
- **The root `Cargo.toml` edit was this session's, not another session's.** `cargo remove
  rusty_ternary`, run on 2026-11-23 while the crate was still a workspace member, garbage-collects
  unused `[workspace.dependencies]`: it deleted `rusty_png` / `rusty_jpeg` and their comment
  (reproduced in a throwaway workspace). It was never committed.

## Full model across devices, and the clang gate (2026-11-25, code `d2ac1ca`)

**Gate rerun against clang bitnet.cpp** (`build-clang-noomp`, clang 18.1.8, `-O3 -march=native`, no
OpenMP): **PASS, 189/192, worst gap 0.0108**, three partings, all near-ties
(`docs/conformance-clang.json`). It supersedes the MSVC 190/192 as the reference for the gate.

**Full-logit hash (`MINERVA_HEAD=full`), same file** (sha256 `adead0a1...`, checked on the phone):

| run | g0 +16 | p64 +8 | p512 +8 |
|---|---|---|---|
| x86 (earlier recorded values) | f2f2db068ec651cb | 1c2856725481ae14 | b94e537d411a31eb |
| Pixel 9 Pro XL, neondot | same | same | same |
| Pixel, neon | - | same | - |
| Pixel, scalar | same | - | - |
| wasm32 wasmtime, simd128 | same | same | same |
| wasm32 wasmtime, scalar | same | - | - |

Pixel `MINERVA_HEAD=screen` gave the full head's ids on p64, and `verify` passed. The x86 gate run
at 24 threads reproduced all four --new 48 hashes. Not covered: a browser, iOS, other phones,
32-bit devices other than wasm32. This replaces the "Scope" bullet in Corrections above, which
was true when written. wasm runs are single-threaded (simd128: 1.98-2.73 tok/s decode, p512
prefill 106 s; one run each, machine not quiet).

**Pixel speed and memory**: neondot, screen, p64 +32, 4 runs a setting in alternating order,
plugged in, phone warming from 27.3 to 30.9 C, background apps open (1.9-2.4 GB available, swap
nearly full). Thermal and clock state not controlled; provisional, no reference engine.

| threads | 1 | 2 | 4 | 5 | 6 | 8 (default) |
|---|---|---|---|---|---|---|
| decode tok/s, median | 9.23 | 10.86 | 16.54 | 15.77 | 17.56 | 14.62 |

6 beat the 8-thread default in 4/4 rounds (a fixed default of 8 is not the best here; 4 is close to
6). Prefill p64 2.3-3.9 s. Peak RSS (includes mapped pages): 0.86 GB screen, 1.16-1.20 GB full.
neon and neondot were one run each for speed: no verdict.

## Phone-driven wins: integer head screen, sdot rows in fours, head build, thread default (2026-11-25)

Pixel 9 Pro XL, p64 +32, paired rounds in alternating order, runs kept only if the screen was on
before and after (dozing slows decode 5-10x; earlier rounds in which it dozed were discarded).
Unplugged for these rounds (93-98%), 30-36 C, not thermally controlled: ratios only. All arms gave
the same ids.

| change | result | verdict |
|---|---|---|
| head screen with a 16-bit activation and an exact integer dot (`i8i16_matvec`; `sdot` x2 on NeonDot), versus the f32 screen | 4 threads 1.35x, 6/6; with the next row, 1 thread 1.69x, 6/6. Laptop: 1 thread 1.09x 10/10 (null 1.00); 4 and 8 threads not distinguishable (1.05x 6/10, 0.97x 3/10) | kept |
| `gemv_dot` rows in fours, independent chains | 1 thread **1.255x, 8/8** (null 0.98, 3/8); 4 threads 1.03x 6/8 and, in an earlier 6-round set, 0.98x 3/6 (null 1.00): neutral | kept |
| default threads = cores with at least half the fastest core's capacity (4 here) | vs 8: 1.34x, 6/6 | kept |
| all three, default settings, old -> new | 1.42x (6/6), 1.63x (8/8, without the fours) | |
| head build vectorised (lanes; magic-number rounding) | 0.27 -> 0.157 s, 6/6, identical codes hash; laptop p64 first token 1.185x, 10/10 (null 0.96) at 8 threads | kept |
| NeonDot vs NEON (same build, default threads) | decode 1.25x, first 1.48x, 8/8 each | the earlier one-run "about equal" was noise |

Refuted or corrected on the way: pinning to the fast cores adds little over an unpinned 4 threads
(1.05x, 4/6; not implemented); WASM prefill was guessed to be attention-bound at 512 tokens and is
not: GEMM is 89-97% of prefill, attention 10% at 512 (one run each, single thread, laptop). On the
phone, GEMM is 65% of p512 prefill and attention 30%: the next lead is a wider GEMM (`i8mm`).

Correctness: kernel oracle tests (27 on the laptop and on the phone); x86 full-head hashes unchanged (p512, p1024 +48);
phone `verify` on g0, p64, p512 with the x86 hashes; x86 ssse3, avx2, avx2vnni `verify` on p64;
wasm simd128 (p64, p512, +4, screened) gives the phone's ids. The screen's 16-bit activation
rechecks 15.94 rows a step against 14.73 (p1024).

## Phone, continued: fcvtl, i8mm, and where a long answer's time goes (2026-11-25)

Sustained decode, Pixel, p64 + 2,000 tokens, per-token times (`--latency`, new), clocks and
temperature sampled every 5 s: the 200-token median rose 51 -> 127 ms at 4 threads and 49 -> 139 ms
at 3, in step with position. CPU frequency caps stayed at the hardware maximum in the 4-thread run
and dropped only at the end of the 3-thread one (34-36 C). That growth is mostly attention, not the throttling
suggested earlier. Spikes over 1.8x the local median: 4 of 1,999 tokens (max 249 ms); none at 3
threads.

| change (p512, 6 paired rounds, phone screen on) | first token | decode |
|---|---|---|
| `neoni8mm` tier: GEMM by `smmla`, against NeonDot | 1.15x, 6/6 | not expected to change (1.06x, 4/6) |
| f16 conversions by `fcvtl` / `fcvtn` in place of integer sequences, and the value sum 64 wide, against i8mm | **1.44x, 6/6** | 1.22x, 5/6 |
| both, against NeonDot | **1.65x, 6/6** | 1.44x, 5/6 |
| null arm (i8mm twice) | 0.97x, 3/6 | 0.99x, 3/6 |

Profiled p512 attention 6.03 -> 1.79 s (one run each). The phone reached 36 C: ratios only.
Phone gates: the unit tests pass (28; the only failures were two ignored tests that open a Windows
model path); full-head hash of p64 equals x86 at neoni8mm, neondot and neon; `verify` on g0 and
p512 gives the x86 hashes. The two NEON changes were not separated from one another.

Not landed: GEMM tokens-outside loop order (activations in L1). One round only on the phone, 1.35x
first token, before the phone left the network; needs its A/B.

## Phone: GEMM tokens outside, rows inside; long-answer before and after (2026-11-25)

Both aarch64 GEMMs (`sdot`, `smmla`) now run a tile of 8 tokens over every row of a 64-row chunk
before the next tile, so the activations (20-55 KB) stay in L1. Pixel p512, 6 paired rounds,
screen awake, unplugged, hot (36-37 C by the end):

| | first token |
|---|---|
| new order vs old, i8mm | **1.48x, 6/6** |
| new order vs old, NeonDot | **1.44x, 6/6** |
| null arm (old i8mm twice) | 1.05x, 4/6 (range 0.97-1.91, noisy) |

Kernel tests (27, plus the ignored exhaustive one) pass on the phone, full-head p64 hash equals x86
at neoni8mm, neondot and neon; `verify` g0 and p512 as x86. Decode is not timed here (4 tokens).
With the new order, i8mm against NeonDot: 1.22x, 4/6, two rounds far the other way; not established.

2,000-token answer, p64, 4 threads, per-token 200-token medians (ms), one run each, fcvtl build run
first (36 -> 37 C while these ran; caps fell to 1.4-1.8 GHz late in both):
fcvtl `51.6 55.9 53.0 71.8 83.8 80.8 85.2 87.4 90.4 92.8` (12.4 tok/s, max 162 ms); before
`58.6 67.6 78.2 94.7 101.8 121 134 143 153 162` (8.5 tok/s). The growth is smaller but the phone
was throttling in both and the order was not swapped: not a clean ratio.

Correction: the previous section says the growth was not throttling. Here the frequency caps did
fall (cpu7 3.1 to 1.4 GHz), so a long run has both causes; the first, cooler 4-thread run had no cap
change while its medians still rose 51 -> 127, so attention's growth is real, but the size of each
part is not separated.

## Phone race against bitnet.cpp, 4 vs 4 threads (2026-11-25, PROVISIONAL)

Pixel 9 Pro XL, unpinned, fresh process a run, 6 rounds, order rotated and reversed; a run starts
only with the screen awake, cpu4 and cpu7 caps at hardware maximum and battery <= 33.0 C (a run
ending with the screen off is redone: 1). Partly unplugged. Minerva at 3a723d1 (neoni8mm, screen
head). bitnet.cpp 765741d, NDK r27c clang -O3 dotprod+i8mm+fp16, `-noomp` and `-omp`, TL1 OFF (no
TL1 file priced). Token check first: both builds agree with Minerva at 47/48 teacher-forced steps
(p64, p256), worst gap 0.0163. The server's rate is (M-1)/predicted_ms; it warms up at load, and
Minerva's first token includes its one-time int8 head build (~0.5 s).

| cell | | Minerva | bitnet.cpp -omp | Minerva / -omp, per round | median, wins | null arm (Minerva / Minerva), per round |
|---|---|---|---|---|---|---|
| 64 -> 128 | decode tok/s | 21.4 | 19.4 | 1.25 1.12 1.09 1.25 1.04 1.04 | 1.10, 6/6 | 1.08 0.95 0.90 1.07 1.16 0.87 |
| 64 -> 128 | first token s | 1.94 | 1.31 | 0.85 0.46 0.64 0.63 0.72 0.72 | 0.68, 0/6 | 0.93 0.70 0.99 0.95 1.04 0.93 |
| 512 -> 32 | decode tok/s | 20.9 | 18.7 | 1.14 1.16 0.89 1.10 1.13 1.13 | 1.13, 5/6 | 1.04 1.03 0.72 1.03 1.00 1.18 |
| 512 -> 32 | first token s | 7.16 | 10.35 | 1.48 1.60 1.55 1.34 1.41 1.50 | **1.49, 6/6** | 1.08 1.20 1.11 1.02 0.98 0.92 |

Ratios are Minerva faster above 1. Against `-noomp` decode is 2.20x and 2.05x and first token 0.72x
and 1.45x: the better arm is `-omp`, and that is what Minerva is quoted against.

What this supports: at 4 threads on this phone Minerva's first token is faster on the 512-token
prompt (1.49x, 6/6, against a null of 0.92-1.20) and **slower on the 64-token one** (0.68x, 0/6).
Decode is 1.10x and 1.13x, but the null arm alone ran 0.72-1.18, so that lead is **not established**.
Only 4 threads, one phone, two cells, both prompts greedy.

Also: `zero` attention weights after f16 rounding are 1-5% of weights at 512-2,000 positions (two
prompts, x86), so skipping them is not worth code.

## Phone: fmlal, keep-awake workers, background head (2026-11-25)

Pixel 9 Pro XL, 4 threads, one binary, arms by environment variable, fresh process a run, order
rotated; a run starts only awake, caps at maximum and battery <= 33.0 C (1856 cell: <= 35.0 C).
Every arm's tokens identical. Ratios are against the `base` arm, faster above 1; `null` is a
second copy of `base`, so it shows the noise.

| cell | arm | decode, per round | median | first token median | caps min |
|---|---|---|---|---|---|
| 64 -> 128, 8 rounds | null | 1.06 1.15 1.01 0.96 0.98 1.01 1.03 1.07 | 1.019 | 1.151 | 3.1 GHz |
| | fhm | 1.11 1.11 1.02 0.95 1.00 1.02 1.03 1.00 | 1.018 | 1.051 | 3.1 GHz |
| | keep-awake | 0.91 0.96 0.94 0.82 0.85 0.82 0.88 0.86 | **0.870** | 1.423, 8/8 | 3.1 GHz |
| | background head | 0.96 1.06 0.97 0.87 0.95 0.94 0.92 0.96 | 0.954 | 1.135 | 3.1 GHz |
| 1856 -> 64, 6 rounds | null | 1.17 1.09 0.97 1.18 1.15 1.19 | 1.159 | 1.005 | 2.36 GHz |
| | fhm | 1.36 1.27 1.16 1.60 1.35 1.32 | **1.338, 6/6** | **1.375, 6/6** | 2.69 GHz |

- **fmlal (`neonfhm`): kept.** No change at 64 positions, where attention is small. At 1,856
  positions, against the null arm in the same round, decode is 1.16 1.17 1.20 1.36 1.17 1.11
  (16.45 against 13.58 tok/s) and the first token 24.6 s against 34.5 s. The base arm throttled
  the most (2.15 GHz) and the phone warmed 27 -> 36 C through the cell, so the fair reference is
  the null arm, not the base. Same bits: `f16 x f16` products are exact in `f32`, and the fused
  path is taken only when the vector is all `f16` values (checked; else the old path).
- **Keep-awake workers for the whole answer: refuted** for decode (0.870, 0/8) though the first
  token gains 1.42x: spinning workers cost the decode step more than parking saves.
- **Building the int8 head in the background: refuted.** First token 1.135 sits inside the null's
  1.151; decode 0.954. Reverted.

### Keep-awake through the prompt only (`MINERVA_SPIN`)

Workers kept awake until the first token, then parked for the answer. Same harness; `null` is a
second copy of the no-spin arm.

| prompt -> answer, rounds | first token, keep-awake / null | decode, keep-awake per round | decode median (null) |
|---|---|---|---|
| 64 -> 64, 8 | **1.313, 7/8** / 1.042 | 0.84 1.11 1.05 1.15 1.04 1.07 0.89 0.95 | 1.045 (1.017) |
| 256 -> 32, 6 | 1.084, 5/6 / 0.969 | 1.04 0.97 0.96 1.09 1.00 1.01 | 1.003 (0.970) |
| 512 -> 32, 6 | 1.088, 6/6 / 1.046 | 0.87 0.84 0.95 1.03 1.03 0.91 | **0.932** (1.020) |

**Kept for short prompts only:** on by default on aarch64 for prompts up to 64 tokens (the
measured win), off above (`MINERVA_SPIN=0` off, `prompt` at any length). At 256 the gain is about
0.2 s; at 512 decode lost 7%, likely the three spinning cores warming the phone (lowest cap 2.97
against 3.1 GHz). Spot check with the default: 64-token first token 1.28 s against 1.92 s with
`MINERVA_SPIN=0`, tokens identical. Not measured on x86 or WASM, so not on there.

### Re-race at 64 tokens after fmlal and short-prompt keep-awake (2026-11-25, PROVISIONAL)

Same phone, harness and gates as the race above; Minerva at e0df6a7 (neonfhm, keep-awake on for
this 64-token prompt), 6 rounds, three arms (`-noomp` dropped: the phone is in daily use, and
only `-omp` is quoted). Battery 24.5 -> 31.8 C; no cap fell; no run redone.

| 64 -> 128 | Minerva | bitnet.cpp -omp | Minerva / -omp, per round | median, wins | null arm, per round |
|---|---|---|---|---|---|
| decode tok/s | 23.9 | 19.4 | 1.18 1.21 1.23 1.11 1.46 1.28 | 1.22, 6/6 | 0.95 0.96 1.15 1.02 1.23 1.37 |
| first token s | 1.47 | 1.35 | 0.82 0.94 0.95 1.11 0.88 0.90 | 0.92, 1/6 | 0.80 1.01 1.10 1.02 0.87 1.07 |

The first-token gap went from 0.68x (1.94 s against 1.31 s) to 0.92x, and 0.92 is inside the null's
0.80-1.10: **level within the noise, not a win**. Minerva's 1.47 s still includes its one-time int8
head build (about 0.5 s), which the server does at load; a prepared head would remove it. Decode
leads in all 6 rounds (1.22x), but the null alone spans 0.95-1.37, so the lead is still **not
established**.

## Phone: contiguous KV layout, and stage times by position (2026-11-26)

**Contiguous KV (`[layer][kv_head][position][head_dim]`) on top of fmlal: refuted, reverted.** One
binary, `MINERVA_KV=contig` against the strided layout, tokens identical; Pixel 9 Pro XL, 4
threads, gated as before, plugged in, battery 26 -> 35.6 C.

| cell, rounds | contig decode, per round | median | null, per round | median |
|---|---|---|---|---|
| 256 -> 64, 6 | 0.98 0.97 1.08 1.05 0.98 0.97 | 0.980 | 0.95 0.95 1.01 0.98 1.01 1.02 | 0.995 |
| 1024 -> 64, 6 | 1.01 1.04 0.94 1.02 0.98 1.01 | 1.012 | 1.01 0.94 0.92 0.77 0.96 1.08 | 0.951 |
| 1856 -> 64, 5 | 0.97 1.06 1.06 1.13 1.03 | 1.057 | 1.06 1.06 1.05 1.03 0.99 | 1.054 |

First token 0.981 / 0.995 / 0.988 against nulls 1.057 / 0.990 / 1.001. The kernel probe's 1.3x at
2,000 positions does not reach the engine once fmlal has halved the KV reads.

**Stage times** (`MINERVA_PROF=1`; decode per step over steps 2-33, the first carries the head
build; ternary joins timed as one). 3 repeats a cell, order alternated, battery 34.5-35.5 C with
caps at maximum, yet ternary time moved up to 1.9x between repeats at the same position (heat:
the caps show the limit, not the clock). Best repeat / median, ms a step:

| position | ternary | attention | head | other | total |
|---|---|---|---|---|---|
| 64 | 26.9 / 36.0 | 0.8 / 1.6 | 12.0 / 13.1 | 0.6 / 1.0 | 40.4 / 51.6 |
| 1,024 | 36.5 / 45.7 | 10.1 / 12.9 | 13.1 / 17.0 | 0.7 / 1.3 | 60.5 / 77.3 |
| 1,856 | 31.0 / 37.9 | 15.9 / 18.8 | 13.1 / 13.2 | 0.8 / 0.8 | 60.9 / 70.6 |

1,856-token prefill, 3 repeats: 24.0-26.3 s = GEMM 63-64%, attention 27%, finish 5%, other 4-5%.

Read: attention grows with position (0.8 -> 16 ms, best repeats) and is a quarter of a step at
1,856; the head is flat at about 13 ms, about 30% of a short-context step: the int8 screen reads
128,256 x 2,560 bytes (328 MB) a token, 11.8 ms at the probed 27.8 GB/s, so it sits at the
bandwidth floor and only fewer bytes would move it. Laptop, 8 threads, for comparison: p64 18.6 ms
= ternary 11.3 + head 6.3 + attention 0.5; p512 19.8 = 10.9 + 5.7 + 2.7.

### A narrower head screen: survivor census (2026-11-26, laptop)

The screen's bound is exact at any code width (it uses each row's measured quantisation error), so
narrower codes keep the tokens and only change how many rows are rescored exactly. Census over 32
decode steps on the golden model, p64 and p512, steps after the first; codes held as `i8`, so only
the bound changed (no speed measured). Rows rescored a step, mean / most:

| screen | bytes a row (now 2,572) | p64 | p512 |
|---|---|---|---|
| 8-bit, a scale a row (now) | 2,572 | 2.2 / 11 | 2.5 / 6 |
| 7-bit, a scale a row | ~2,250 | 6.4 / 25 | 7.8 / 24 |
| 6-bit, a scale a row | ~1,930 | 85 / 595 | 121 / 774 |
| 6-bit, blocks of 128 (scale + error norm a block) | ~2,000 | 15 / 72 | 21 / 97 |
| 5-bit, blocks of 32 | ~1,920 | 105 / 686 | 173 / 882 |
| 5-bit, a scale a row | ~1,610 | 20,486 / 104,659 | 14,896 / 127,713 |
| 4-bit, blocks of 16 / 32 / 64 | 1,300-1,600 | 7,123-61,644 / up to all | 10,718-68,632 / all |
| 4-bit, a scale a row | ~1,290 | all | all |

Block bounds sum `‖e_b‖ ‖x_b‖` over blocks (tighter than one Cauchy-Schwarz term, given the hidden
state's outlier channels). **4-bit is refuted** (most of the vocabulary survives). The best width
that keeps survivors small saves about a quarter of the head's bytes: ~13 -> ~10 ms a step on the
phone, 6.3 -> ~4.7 ms on the laptop, 5-8% of a step, for a packed 6-bit kernel on every tier.
Parked behind decode attention.

## Decode attention: split, and grouped by KV head (2026-11-26, laptop, PROVISIONAL)

Split of decode attention (CPU time summed over threads, 8 threads, golden model): at 1,856
positions scores 47 ms and values 40 ms a step against softmax 1.9 and `f16` rounding 0.2; at
1,024, 24 / 21 / 1.1 / 0.2. Reading K and V is the attention. Decode ran one task per query head,
so each KV head's K and V were read once per query head in its group (4x): about 570 MB a step at
1,856 positions, near the laptop's memory bandwidth for the ~12 ms measured.

**Grouped decode attention** (`MINERVA_DECATT=group|head`): three phases, each with enough tasks:
scores by (KV head, 128 positions) through the grouped kernel (each score is independent),
softmax and rounding by query head, values by (KV head, 32 outputs) through the grouped kernel
(each output still sums positions in order from zero). Tokens identical at p64, p1024 and p1856.
Laptop, 8 threads, 8 rounds, **no load gate** (another session was compiling: load median 67%,
11-100%), so the null arms are wide; attention stage time, then decode:

| positions | attention speed, grouped (null) | per round, grouped | decode, grouped (null) |
|---|---|---|---|
| 1,856 | **1.283** (0.978) | 1.36 1.69 1.04 1.41 1.03 1.27 0.69 1.30 | 1.076 (0.981) |
| 1,024 | 1.266 (1.099) | 1.65 1.16 1.22 2.23 4.86 1.31 1.01 1.20 | 1.074 (1.126) |
| 256 | 0.700 (1.052) | 0.89 0.64 0.75 0.68 0.72 0.65 0.64 0.93 | 0.846 (1.014) |
| 64 | 0.673 (0.935) | 0.80 1.08 0.50 0.41 0.69 0.65 0.69 0.51 | 0.967 (0.948) |

Default on x86 from 1,024 positions only; the decode gain is **not established** under this load
(attention is about a third of a step at 1,856, so ~1.28x on it is ~8% of the step). Below 1,024
the three phases cost more than the reads they save. On aarch64 the grouped kernels are AVX2-only
(NEON loops per head), so the phone keeps the per-head path; NEON fhm grouped kernels are written
but unrun on a phone, held back for the next phone session (they would also change prefill).

## Head file: the screen prepared once (2026-11-26)

`minerva prepare-head --out FILE [--gguf PATH] [--beside-model]` builds the int8 screen and
writes it; `minerva generate ... --head FILE` maps it instead of building the screen at the first
token. Explicit only: nothing is discovered beside a model, `prepare-head` refuses the model's own
directory unless `--beside-model`, and the load line ends `| head: built|sidecar|none`. Format
(little-endian): `MNVHEAD\0`, version 1, rows, cols, 0 (`u32`), fingerprint (`u64`); scale, `c`,
`s ‖q‖₂` (`f32 x rows` each); zeros to 4,096; codes (`i8`, rows x cols). 329.9 MB for this model.

Opening checks every 64th row (2,004 rows) against the model: re-quantised, codes and the three
floats bit for bit, and their f16 bytes' FNV against the fingerprint; a changed scale, a changed
code in a checked row, a changed fingerprint and a short file were all refused. A byte changed in
an unchecked row opens (by design: the flag asserts the file is the one written for this model).

Laptop, p64, 8 threads, 2 runs each: first token 0.92 / 1.04 s building the screen, 0.66 / 0.77 s
with the head file; load 0.52-0.57 -> 0.60-0.62 s (the check, 0.05 s). About 0.2 s saved; tokens
identical. Phone and the race arm pending (the trainer team wires it into export and the race).

## Phone: NEON grouped attention, the head file, uneven core split (2026-11-26)

Pixel 9 Pro XL, gated as before (awake, caps at maximum), plugged in; one binary per test, arms
by environment or flag, tokens identical in every arm.

**NEON fhm group-of-4 attention kernels: refuted, not committed.** Kernel test on the phone 27/27
(grouped kernels on exact-f16 queries included). 4 threads, battery 27 -> 36 C; `g4pre` = the
kernels in prefill only, `g4dec` = also grouped decode attention:

| cell | decode null / g4pre / g4dec | first token null / g4pre / g4dec |
|---|---|---|
| 1024 -> 64, 6 rounds | 1.024 / 1.003 / 1.028 | 0.975 / 0.976 / 0.979 |
| 1856 -> 64, 5 rounds | 1.004 / 0.983 / 1.012 | 1.009 / 0.984 / 0.965 |

Unlike the laptop, the per-head path does not pay for the 4x K/V re-read here (the group's four
query heads run together and the reads appear to come from cache). Grouped decode stays x86-only.

**Head file: kept** (b07aa41). Made on the phone in 0.42 s into its own folder. 64 -> 32, 8 rounds,
battery 31-33 C: first token 1.51 -> **1.13 s, 1.348x, 8/8** (null 1.007); decode 0.968 (null
0.981), neutral. (Last night's re-race had bitnet.cpp -omp at 1.35 s on this cell; not a race
until re-raced with a head arm.)

**Uneven work across core classes: refuted at 64 positions.** Threads x rows a task (decode
`par_chunks`; tasks are stolen, so the split is already uneven), every run starting at <= 31.0 C,
6 rounds, 64 -> 64. Decode against 4 threads x 64 rows (null 0.990): 4 x 16 rows 1.013, 5 x 16
0.819, 6 x 16 0.875, 8 x 16 0.630, 8 x 64 0.693; first token 0.555-0.756 for 5-8 threads. Smaller
tasks do not let the A520s help: the 4-thread default stands. The 1,856-position cell is below.

## Phone: head-file re-race and the long-prompt core split (2026-11-27)

**Re-race with a head arm** (b07aa41 binary; bitnet.cpp `llama-server` with OpenMP), 64 -> 128,
4 v 4 threads, 6 rounds, arms rotated, battery 29.1-32.6 C. Every head run printed `head: sidecar`.

| arm | first token | decode | p99 token |
|---|---|---|---|
| Minerva + head file | **1,140 ms** | 22.63 tok/s | 62.9 ms |
| Minerva, head built | 1,475 ms | 22.73 tok/s | 69.9 ms |
| bitnet.cpp -omp | 1,306 ms | 19.44 tok/s | - |

+head v bitnet.cpp: first token **1.153x 6/6**, decode 1.167x 4/6 (two 0.96 rounds at 32-33 C).
Built head v bitnet.cpp: first token 0.844x 1/6, decode 1.166x 6/6. Null v built: first token
0.985, decode 0.993. The head file turns the phone's short-prompt first token from behind to
ahead; decode lead unchanged. Provisional (one session, 6 rounds).

**Uneven core split at 1,856 positions: refuted.** Same arms as the 64-position cell, 1,856 -> 64,
4 rounds. The battery sat at 32.5 C on the charger overnight, so the gate was <= 33.0 C. Decode
against 4 x 64 (null 0.990, one 0.48 outlier): 4 x 16 0.860, 5 x 16 0.894, 6 x 16 0.900,
8 x 16 0.571, 8 x 64 0.763, 0/4 wins for each; first token 0.906-0.962. The 4-thread default
stands at both lengths.

Phone folder deleted after these runs.

## Brick f: LoRA adapters and log-probabilities (2026-11-27)

**What.** `lora.rs` reads llama.cpp's adapter `GGUF` (`general.type = adapter`,
`adapter.type = lora`, `blk.N.<proj>.weight.lora_a|lora_b`, `f32`) and adds
`s · B (A x)` to each adapted projection's finished output, `x` the projection's `f32` input
before its 8-bit quantisation and `s = user_scale · alpha / rank`, as bitnet.cpp's
`llm_build_lora_mm` does in `build_bitnet_158` (765741d). Decode and the batched prefill both
apply it. Every dot product is eight running sums in a fixed tree, no FMA, so it vectorises
everywhere and gives the same bits everywhere. CLI: `generate --lora FILE [--lora-scale S]`,
`generate --logprobs OUT.jsonl` (each step's token, log-probability and top 8, a full-vocabulary
log-softmax in `f64` with `libm`), and `score --ids P --target T` (teacher-forced
log-probabilities, total, mean, perplexity). `top_k` for `--probs` now uses `libm` too.
Without `--lora` the load line is unchanged; with it a second `minerva: | lora: ...` line follows.

**Same bits.** Adapter `handbook-s2.gguf` (rank 16, alpha 16, 210 projections) on the golden
base, h2 + 8 tokens, `MINERVA_HEAD=full`: logits hash `fae5e6bad613bf9c` on x86 AVX2, SSSE3 and
scalar, with `MINERVA_PREFILL=step`, and in wasm32 under wasmtime at scalar and simd128. p256 + 8:
`0588a63983818c75` on AVX2, SSSE3, scalar and step prefill. Without an adapter, p64 + 8 still
gives `1c2856725481ae14` (the recorded value). Not run on the phone.

**Against bitnet.cpp** (clang build, `llama-server --lora`, teacher-forced, n_probs 256,
`docs/conformance-lora.json`): the four golden adapter prompts plus p64, p256 and p512, 48 new
tokens each. **329/336 steps agree; the near-tie gate FAILS at one step**: h0 step 23, where
ours is a coin flip (0.4999 / 0.4978) and bitnet.cpp gives 0.570 / 0.428, gap 0.142. The other
six partings are near-ties (worst 0.055). The head screen chose the full head's ids on all
seven prompts.

Is the wide parting a defect or amplified noise? Every teacher-forced step's difference in the
two engines' top-2 log-ratio (invariant to the server's top-256 renormalisation), with negative
controls that scale only our adapter:

| arms | steps | rms difference | max |
|---|---|---|---|
| no adapter on either side | 336 | 0.140 nats | 0.730 |
| adapter on both, ours at 1.00 | 336 | **0.175** | 0.809 |
| ours at 1.05 (planted 5 % error) | 336 | 0.250 | 1.208 |
| ours at 1.25 (planted 25 % error) | 335 | 0.814 | 4.029 |

The failing step differs by 0.29 nats, inside the base model's own spread (max 0.73). A 5 %
error in the update would add about 0.21 nats rms in quadrature; ours adds 0.10, which is what
a different summation order through the int8 quantiser looks like. Verdict: **kept**, with the
gate's FAIL recorded as is, not waived. The adapter's speed cost is unmeasured: the laptop's
base runs alone spread 18-40 tok/s.

The adapter's provenance (the trainer team): trained 2026-11-20 08:39, before the checkpoint damage
window; `ref-handbook-s2.json` came from the damaged checkpoint and was not used.

## Laptop races against clang bitnet.cpp (the trainer team, 2026-11-26 and 2026-11-27)

Run by the trainer team with bitnet.cpp `765741d` built with clang, equal threads on every row, ids
compared, start gated at <= 40 % CPU (the laptop is never idle; load is recorded per run and a
null arm sets the floor). Provisional: one machine, under load, where a single cell can move
about 10 %.

- **Minerva `e0df6a7`:** decode 1.39-1.66x bitnet.cpp's; 512-token prefill 1.74-1.88x; 64-token
  prefill level at 8 threads and behind at 12 and 16; worst-case token latency much lower.
- **Minerva `b07aa41` with a head file**, 8 rounds, 8 / 12 / 16 threads, 64 -> 128: first token
  250 / 260 / 230 ms against bitnet.cpp's 390 / 364 / 352 (1.57x 6/8, 1.41x 8/8, 1.49x 8/8;
  nulls 0.98-1.04). Decode 1.46-1.86x, 8/8. 512 -> 64: prefill about 1.9x, 8/8; the head file is
  within noise there.

The gate tool now has its own judge (the server's `/detokenize` names our token) instead of importing
the trainer's; rerun on the same ids it reproduces every row above exactly.

## Brick h: Minerva you can chat with (2026-11-27)

**Tokenizer** (`tokenizer.rs`): the model file's own byte-level BPE (`tokenizer.ggml.*`, GPT-2
byte alphabet, Llama 3 pre-tokenizer written out by hand because its regex needs look-ahead,
`ignore_merges`, lowest rank first and leftmost on a tie), special-token strings parsed as
specials, a detokenizer, a streaming detokenizer that holds incomplete UTF-8, and the file's
chat template (`Role: content<|eot_id|>` per message, then `Assistant: `). Letter and number
classes from `unicode-general-category` (Rust's `is_alphabetic` is not `\p{L}`).
**Gate: exact on every reference case** (the trainer team's file, two oracles that agree:
Hugging Face `tokenizers` and bitnet.cpp's `/tokenize`): 28 texts (Latin, CJK, Korean, Arabic,
Cyrillic, emoji with ZWJ and skin tones, combining marks, CRLF, NBSP, zero-width, code, JSON,
URLs, contractions, specials inside text) for `ids`, `ids_bos` and `decoded`; 5 chats for the
rendering and `ids_bos`; the streamed partial pieces. Ignored test
`reproduces_the_reference_exactly` (`MINERVA_GGUF`, `MINERVA_TOKREF`).

**Sampling** (`sampling.rs`): llama.cpp's default chain (top-k, top-p, min-p, temperature, one
draw). Candidates ordered (logit desc, id asc), weights from `exp_canon`, sums in `f64` in that
order, xoshiro256** seeded by splitmix64. A seed and a file give the same tokens on every tier:
the server's 48-token seeded story had one token digest on AVX-VNNI and on scalar.

**Top-k through the head screen** (`head::top_k`, a design first measured in our private
trainer): `T` = the k-th largest lower bound; rows whose upper bound is below `T` cannot be in
the top k; the rest are recomputed exactly. `minerva topk-census` checks the screen's top k
against the full head's (ids and value bits) at every step:

| prompt | k = 1 rows (mean / max) | k = 2 | k = 40 | k = 1000 |
|---|---|---|---|---|
| p64 | 2.3 / 11 | 7.3 / 30 | 168.9 / 334 | 4,587 / 8,407 |
| p256 | 2.4 / 8 | 5.8 / 22 | 189.8 / 284 | 4,378 / 6,066 |
| p512 | 2.5 / 6 | 5.9 / 15 | 166.2 / 491 | 4,376 / 15,199 |
| p1024 | 21.4 / 618 | 25.5 / 672 | 222.9 / 2,428 | 4,695 / 11,235 |

32 greedy steps each, out of 128,256 rows. **Equal to the full head at every step and every k**,
on avx2vnni (all four prompts) and on scalar, SSSE3 and AVX2 (p64, 16 steps, identical counts).
At k = 40 a step reads ~1 MB of f16 rows beside the int8 screen instead of the 657 MB head.
Server, 48-token seeded story, laptop under load: 37.2 tok/s through the screen against 25.0
through the full head (`n_probs: 1` forces it), the same tokens.

**Server** (`minerva-server`): llama-server's flags (`-m --port --host -c -t --lora --head`;
`-ngl -np -tb -b -ub -fa` accepted and ignored) and endpoints: `/health`, `/props`,
`/completion` (`prompt` text or ids, `n_predict`, `temperature`, `top_k`, `top_p`, `min_p`,
`seed`, `n_probs`, `stop`, `ignore_eos`, `stream` as server-sent events),
`/tokenize`, `/detokenize`, `/apply-template`. `completion_probabilities` in llama-server's
current shape with full-vocabulary log-probabilities. One slot; the prompt cache keeps the
longest prefix shared with the last request (a seeded run gave one token digest with 3 and 13
cached tokens). Greedy goes through the screen, sampling with top-k through `head::top_k`,
`n_probs` or `top_k = 0` through the full head.

**`minerva chat`**: a terminal conversation through the template, streamed, with the prompt
cache across turns. "What is the capital of France?" -> "The capital of France is Paris.";
"And what river runs through it?" -> "The Seine River runs through Paris."

**Load**: `rusty_ternary` repinned for `Gguf::parse_lazy` (metadata arrays checked, not built).
Load allocations 409,688 -> 1,289 (8.8 MB), `--features census-alloc`; load 0.30 s warm. Logits
hashes unchanged (p64 + 8 `1c2856725481ae14`; LoRA h2 + 8 `fae5e6bad613bf9c`).

### Brick h, continued: the full model in a real browser (2026-11-27)

`web/` (`ffai-minerva-web`, in this workspace, wasm-bindgen 0.2.128): the model file streams from
`fetch` straight into a `Vec` in the module's memory (no second copy in JavaScript), and the
engine runs in a Web Worker. Headless Chrome 158 on Windows, simd128, one thread:

- **Logits hash for p64 + 8 through the full head: `1c2856725481ae14`**, the native value
  (x86, Pixel, wasmtime). Same greedy ids.
- Greedy two-turn chat gives the native replies, the second turn reusing 13 cached tokens.
- Load 58-74 s (1.19 GB from a local Python server), first token ~7.3 s including the screen
  build, decode ~1.2 tok/s on one thread under load.

The library change: the screen build reads the clock only under `MINERVA_PROF`
(`Instant::now` panics on wasm32-unknown-unknown). Next: threads in the browser
(SharedArrayBuffer, which needs COOP/COEP), and FFAI's browser app.

**Threads in the browser** (`web` feature `threads`, wasm-bindgen-rayon 1.3.0, nightly
`-Z build-std`, `+atomics`, explicit `--shared-memory --import-memory` and TLS exports; the page
cross-origin isolated by COOP/COEP). Headless Chrome 158, 8 threads: logits hash
**`1c2856725481ae14`** again, the same chat replies; decode ~8.0 tok/s (one thread ~1.2), first
token 1.1 s (7.3 s), p64 + 8 through the full head 3.8 s (23.6 s). Under load. Two traps on the
way: this nightly no longer makes atomics imply shared memory (the module's memory came out
unshared and the helper workers could not receive it), and the rayon helper imports its package
as a bare directory, which only bundlers resolve.

## Twin reach audit of the chat tooling (codec-vectorize-kernel, 2026-11-27)

**Census, every path the new tooling takes** (`--census`, p64, avx2vnni, now also on
`topk-census`): greedy through the screen, top-k 40 through the screen, `--logprobs` through the
full head, and `--lora`. Every one of the 11 kernels ran **100.00 % on avx2vnni** on every path.
The single zero, `i8f_matvec`, is the float screen (`MINERVA_SCREEN=f32`, not the default).

**Loops the census cannot see** (plain Rust, no `simd::` call), priced before any twin:

- **`lora::dot`**: auto-vectorised (linked post-LTO asm: SSE2, 8 floats a trip, `mulps` + `addps`,
  no FMA, the fixed order kept). It is **memory-bound, not compute-bound**: the adapter is 86 MB of
  f32 read every token, and one core streams ~6 GB/s (serial: 13.5 ms a token for 21.6 M
  multiply-adds). A wider SIMD dot cannot move that, so there is no twin to write. The real cost
  was synchronisation: every update forked twice (420 fork-joins a token for ~30 µs of work each).
  Isolated benchmark (`lora::tests::bench_apply`, a token's 210 updates, best of 7, 8 threads):

  | arm | ms a token |
  |---|---|
  | serial | 13.54 |
  | parallel, B in 256-row chunks (the shipped version) | 8.73-10.52 |
  | parallel, B in 1,024-row chunks | 8.62-10.59 |
  | **grouped: q+k+v, o, gate+up, down, two phases a group, nested joins** | **7.69** |

  Kept: decode runs `lora::apply_group` (240 sync points a token instead of 420, nothing
  allocated); prefill, already parallel across tokens, runs each token's update serially.
  The same bits: LoRA hashes unchanged (h2 + 8 `fae5e6bad613bf9c`; p256 + 8 `0588a63983818c75` on
  avx2vnni, scalar and step prefill). Floor still ~3 ms (86 MB at ~30 GB/s); the next lever is
  running the update inside decode's existing q|k|v and gate|up joins, beside the ternary GEMV.
- **`log_norm`** (128 K `libm::exp` in `f64`, only with `--logprobs` / `n_probs`): ~0.5 ms a step
  when this audit was made, which found no SIMD form that keeps `libm`'s bits. *Since amended:*
  there is one. `libm`'s own operations in four AVX2 lanes keep them (`simd::sum_exp`, v10a in
  `docs/plans/veins-minerva.md`); NEON and wasm still call `libm::exp`. **It ran twice a step**: the CLI and
  the server computed it, then `top_k_logprobs` computed it again. `top_k_logprobs_norm` takes
  it; the `--logprobs` file is byte-identical.
- **Sampling weights** (`exp_canon` over the top-k candidates, k <= 40 by default) and the
  **tokenizer** (prompt time only): not hot, no twin.
- **`head::top_k` survivors**: each is one `f16_matvec_bytes` call (in the census, at the top
  tier); ~140-220 a step at k = 40, so the per-call dispatch is noise.

## Copies and allocations in the chat tooling (codec-memory-copies, 2026-11-27)

Census by reading every new path, then each candidate priced:

| site | what it did | verdict |
|---|---|---|
| `head::top_k` | `sc.dots.clone()`: 128,256 f32 (513 KB) allocated and copied every sampled step, then `select_nth` | **removed**: the k-th lower bound comes from a heap pass |
| top-k ids, four copies (`sampling::candidates`, `engine::top_ids`, `check_top_k`, `step_top_k`'s fallback) | each built a 128 K-index `Vec`, then `select_nth` and a sort | **one helper**, `engine::top_k_ids`: a k-slot heap for k <= 128, the select above |
| `log_norm` | computed twice per log-prob step (found by the twin audit) | **removed** (above) |
| `Adapter::load` | `fs::read` of the 86 MB file beside its f32 copies | **refuted, reverted**: peak private commit 432.6 MB with a map or a read, load 0.34-0.38 s either way. The copy happens before the screen and the cache exist, so it never sets the peak |
| `ModelBuffer::new` (browser) | `vec![0; 1.19 GB]`, then overwritten by the fetch | kept: a zeroed request this large gets fresh `memory.grow` pages, already zero, so the allocator skips the fill (reasoned, not measured; the 58 s load is the download) |
| `Tokenizer::from_gguf` | each token's text twice (a `String` key and its bytes) | kept: **216.6 ms once** a process (best of 5) |
| `sampling::weights` | a k-length `Vec` a sampled step (k <= 40) | kept: tiny |

`top_k_ids` against the previous select, 128,256 logits with ties, best of 9
(`engine::top_k_ids_tests::bench_top_k_ids`): k = 1 1.0x, k = 8 1.6x, k = 40 1.5x, k = 128 1.3x,
k = 256 1.0x, k = 1000 0.2x, hence the heap only up to 128. `heap_equals_select_with_ties` checks
the two give the same ids for every k on tied data. Unchanged after: the screen's top-k equal to
the full head's at every step for k in {1, 2, 40, 1000} (p64, p1024); the server's seeded story
digest `072048c851d9` with and without `n_probs`; the `--logprobs` file byte for byte.
