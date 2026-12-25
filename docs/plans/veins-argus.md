# Argus: the second pass of the fifteen veins

The first campaign is `argus-ir-veins.md`: its wins are credited there and its refutations stand unless this
page says what is different now. This page is the map for the second pass: where the instructions are, what is
worth trying in each vein, and what is not.

**Verdict:** callgrind Ir of one toggled region, one thread, AVX2 + FMA. A win is one change in one commit, at
least 0.1 % of a mode and 20,000 Ir, anchors identical (or `float-close`, with the oracle and its margin
named), no other mode worse by more than 0.02 %.

<!-- results -->
## Results

Instructions counted with callgrind on GitHub's runners, one thread, each commit against the counted commit before it on
the same machine. A win saves at least 0.1 % and 20,000 instructions on one public operation, makes no other more than 0.02 % worse and
leaves the printed results as they were. A larger rise marked "noise" was counted repeatedly on both sides, and the 95 % interval of the
difference reaches zero; other rises beside a win are explained in the notes. The commits are those of the branch before it was merged as one. These are instruction counts, not times.

| id | vein | commit | largest saving | largest loss | verdict |
|---|---|---|---|---|---|
| base1 |  | 322f88e count the channel conversion, with one RGBA frame | `caption_lite` −143,702 (−0.00 %) | `frame` +3,380,536 (+0.40 %) | not a candidate |
| v15a | V15 | cf871d5 ask for the thread count once, not once a product | `decode160` −1,156,753 (−0.25 %) | none above 0.02 % | win |
| v02a | V02 | 4bcb55d merge the prompt from the tower's own blocks | `assemble` −30,400,232 (−77.12 %) | none above 0.02 % | win |
| v02d | V02 | 55b4f86 copy each text vector from the table into the prompt | `assemble` −2,141,570 (−23.74 %) | none above 0.02 % | win |
| v05b | V05 | 3038fd9 carry the runs of image tokens, not 1,088 ids | `assemble` −149,769 (−2.18 %) | `text` +32,680 (+0.17 %) | win |
| v13d | V13 | f23f8d6 tokenise for the ids, without the offsets | `text` −328,175 (−1.69 %) | none above 0.02 % | win |
| v04b | V04 | ee30f49 the chat template is tokenised once, at load | `text` −3,769,702 (−19.78 %) | none above 0.02 % | win |
| v13b | V13 | aabacab no pass for the token after the last | `generate` −55,914,365 (−1.47 %) | none above 0.02 % | win |
| v03c | V03 | 8761c67 one scratch row for the resampler's weights | `frame` −4,699,382 (−0.55 %) | none above 0.02 % | win |
| v04a | V04 | ded68f0 one weight table for both axes of a square image | `pre` −6,550,169 (−1.19 %) | none above 0.02 % | win |
| v06a | V06 | d0a6cfc the resampler's windows are checked once a table | `frame` −71,208,308 (−8.45 %) | none above 0.02 % | win |
| v04d | V04 | f816508 a repeating row of weights is computed once | `frame` −20,966,294 (−2.72 %) | none above 0.02 % | win |
| v01a | V14 | 013c154 the vertical pass starts its sum with the first tap | `frame` −4,179,052 (−0.56 %) | `text` +4,028 (+0.03 %), noise | win |
| v12b | V12 | d2bb975 vertical taps that weigh nothing are passed over | `frame` −4,336,474 (−0.58 %) | `pre` +269,304 (+0.05 %) | win |
| v14c | V14 | 61ab3d7 the vertical pass keeps 64 sums in registers | `pre` −7,194,605 (−1.45 %) | none above 0.02 % | win |
| v11b | V11 | 74a378b the vertical pass stores bytes, not sums | `frame` −44,029,983 (−6.01 %) | none above 0.02 % | win |
| v08c | V08 | 7921462 an AVX2 kernel for the horizontal RGB pass | `frame` −452,617,239 (−65.75 %) | none above 0.02 % | win |
| v13b-fix |  | 698e46a v13b the trace counts the passes that ran | `caption_lite` −5,752 (−0.00 %) | none above 0.02 % | not a candidate |
| v11a | V11 | 19c62d5 a tile's pixels to planes, eight at a time | `pre` −33,037,497 (−17.94 %) | none above 0.02 % | win |
| v08a | V08 | 9d30818 the vision tower's linear layers on panels packed once | `tile2` −980,134,197 (−16.61 %) | `text` +4,234 (+0.03 %), noise | gain, output check open |
| v11c | V11 | 5fa9cf4 the alpha channel dropped eight pixels at a time | `frame` −2,169,419 (−0.94 %) | none above 0.02 % | win |
| v05c | V05 | 78d3aac the gated MLP's activation in one walk | `decode160` −241,712 (−0.05 %) | none above 0.02 % | below the floor |
| v08b | V08 | 0dbb028 the text tower's linear layers on panels | `decode160` −242,932,192 (−52.48 %) | none above 0.02 % | win |
| v14d | V14 | e0db842 text attention a block of rows at a time | `decode1142` −40,422,305 (−33.83 %) | none above 0.02 % | win |
| v01d | V01 | c83bd95 attention's output is not zeroed before it is written | `decode160` −606,720 (−0.33 %) | none above 0.02 % | win |
| v12c | V12 | 9a5b1c9 the prompt's masked half is not computed | `prefill160` −24,265,980 (−0.55 %) | `decode160` +165,600 (+0.09 %) | win |
| v14f | V14 | 425a135 vision attention a block of rows at a time | `tile2` −218,032,054 (−4.43 %) | none above 0.02 % | gain, not timed alone |
| v07c | V07 | ffcd42c the softmax row inside the block, its constants loaded once | `generate` −692,940 (−0.03 %) | `decode1142` +86,184 (+0.11 %) | no gain, some modes worse |
| v10a | V10 | c230f8c a shorter exp for the softmax row | `decode1142` −534,942 (−0.68 %) | none above 0.02 % | win |
| v09b | V09 | 13fefe6 the row maximum on four vectors | `text` −14,493 (−0.09 %) | `generate` +555,390 (+0.02 %) | no gain, some modes worse |
| v06d | V06 | ba54d54 the rotary turn of a row vectorises | `generate` −3,686,793 (−0.14 %) | `text` +12,499 (+0.08 %) | win |
| v09a | V09 | f144330 RMS norm's sums on four vectors | `decode160` −572,456 (−0.31 %) | none above 0.02 % | win |
| v10b | V10 | a77c386 SiLU and GELU on the shorter exp | `tile2` −8,665,106 (−0.19 %) | none above 0.02 % | win |
| v13a | V13 | fe67ff6 the last layer answers for the last token only | `prefill160` −133,977,123 (−3.10 %) | `decode160` +92,030 (+0.05 %) | gain on one mode, loss on another |
| v15e | V15 | 7a94c7e token ids to text by table | `text` −2,371,654 (−15.52 %) | none above 0.02 % | win |
| v03b | V03 | 7e259ab a decode step on slices | `decode160` −5,372,554 (−2.93 %) | none above 0.02 % | win |
| v10b-fix |  | bfb63ed v10b a constant with no digits an f32 cannot hold | `text` −5,908 (−0.05 %) | none above 0.02 % | not a candidate |
| v14d-fix |  | 60ae83b v14d heads that cannot share a cache keep the tensor path | `caption_lite` −3,258 (−0.00 %) | none above 0.02 % | not a candidate |
| v08a-fix |  | 2709c0e v08a the weight pointer may end outside its allocation | none | none above 0.02 % | not a candidate |
| v03b-fix |  | 41a17a7 v03b as_room is an unsafe function | none | none above 0.02 % | not a candidate |
| v14f-fix |  | 301c98c v14f vision attention shares its blocks out in the tile loop too | `caption_lite` −6,570 (−0.00 %) | none above 0.02 % | not a candidate |
| v05b-fix |  | 025cf36 v05b the list of runs is small and counted once | `text` −40,726 (−0.32 %) | none above 0.02 % | not a candidate |
| v08-tile3 |  | 360fe8c v08 the three-row tile no longer keeps a sum on the stack | `tile2` −12,449,155 (−0.27 %) | `assemble` +2,531 (+0.04 %) | not a candidate |
| v12b-fix |  | ef28a75 v12b a table is asked once whether it has zero weights | `pre` −618,488 (−0.41 %) | `text` +10,972 (+0.09 %), noise | not a candidate |
| v12c-fix |  | ad5623d v12c a row that sees every key does not look for a masked half | `decode160` −134,640 (−0.08 %) | none above 0.02 % | not a candidate |

Notes:

- **v05b**: Judged with its repair, each counted against its own parent: building a prompt falls by 161,063 instructions over the two, and the rise in tokenizing (+32,680) is more than taken back by the repair (-40,726).
- **v13b**: The rise in the text mode is noise: over 16 counts of each build the medians differ by 0.009%.
- **v12b**: Judged with its repair, each counted against its own parent: photo preparation falls by 349,184 instructions over the two and a video frame by 0.58 %. The rise in the text mode is noise: over 20 counts of each build the 95 % interval spans zero.
- **v08b**: Float-close: With the branch as a whole, the reference caption is reproduced word for word, and the unit test holds the logits within 1e-4 of their size.
- **v14d**: Float-close: With the branch as a whole, the reference caption is reproduced word for word, and the unit test bounds the difference from the scalar softmax.
- **v12c**: Judged with its repair, each counted against its own parent: what is left on a decode step is +0.017 % and +0.006 %, under the limit of 0.02 %.
- **v14f**: Its split across cores cannot be seen in a one-thread count, and it was timed only with the branch as a whole: two layers of the image encoder take 30 to 36 % less time on four cores. One idea with v14d, so it earns nothing of its own. Float-close: with the branch as a whole, the reference caption is reproduced word for word, and the image encoder agrees with the reference one (SNR above 70 dB).
- **v10a**: Float-close: With the branch as a whole, the reference caption is reproduced word for word, and the unit test bounds the difference from the scalar softmax.
- **v06d**: Its two parts were counted apart, as asked beforehand: the slices cut to one length save 0.101 % (186,880) of a decode run by themselves, just above the bar, and the vector form adds the rest (0.139 % when generating). The rise in the tokenizer is noise: over 16 counts of each build it is -0.01 % against the commit two before, and neither commit touches the tokenizer.
- **v09a**: Float-close: With the branch as a whole, the reference caption is reproduced word for word, and the unit test bounds the difference from the scalar softmax.
- **v10b**: Float-close: with the branch as a whole, the reference caption is reproduced word for word, the image encoder agrees with the reference one (SNR above 70 dB), and the unit test bounds the error at 8e-6.

Counted as one idea: v08a and v08b; v14d and v14f; v10a and v10b; v01a and v14c.

With at most two wins a vein, 24 count towards 30.
<!-- /results -->

## The instrument

`examples/ir_argus.rs`. Every mode is one region, minutes to count.

| mode | what it runs | share it can show |
|---|---|---|
| `pre` | one 512x512 still, split (16 tiles and a thumbnail) | resampler, normalise |
| `frame` | two 640x480 video frames, unsplit | resampler on non-square sizes, repeated geometry |
| `assemble` | 12 questions, 17-tile prompt (1142 tokens) | tokenise, embed, merge |
| `text` | 48 questions, unsplit prompt; 48 answers detokenised | tokenise and detokenise |
| `tile2` | one tile, **2 of 12** vision layers | encoder layer, patch embedding, connector |
| `prefill160` | 160 positions, all 30 text layers | text layer at prefill |
| `decode160` | 8 steps after that | decode step, short context |
| `decode1142` | 8 steps after the whole prompt, **6 of 30** text layers | decode step, long context |
| `generate` | 96 positions, 4 tokens, all 30 layers | the generation loop |
| `caption_lite` | `describe_image_unsplit`, **1 of 12** vision and **3 of 30** text layers | the glue |

Final confirmation only: `tile`, `prefill`, `decode`, `caption`.

**The old absolute numbers are about double.** The first campaign's warm-up called the toggled function, so
callgrind counted it too (`cfn=ir_region_tile` is called twice in the old output). One tile is 33.7 G, not
67.3 G; one 1142-token prefill 45.7 G; `pre` 546 M; `assemble` 5.48 M. Percentages were not affected.

## Where the instructions are

From the first campaign's last counts, divided by the number of times each region ran. The `base0` count of the new
modes replaces the estimates marked ~.

**One tile, 33.67 G.** 13.36 G FMAs (eight lanes each).

| | Ir | share |
|---|---:|---:|
| gemm's 16x6 microkernel | 32.1 G | 95.5 % |
| `exp` and row sum of the softmax (151 M elements, 24 Ir per eight) | 457 M | 1.36 % |
| packing the weights and K, one float at a time | 322 M | 0.96 % |
| gemm's loop around the microkernel (3.84 M calls, 63 Ir each) | 243 M | 0.72 % |
| GELU (34 Ir per eight) | 161 M | 0.48 % |
| packing the activation for qkv and fc1 | 62 M | 0.18 % |
| add bias, residual and LayerNorm rows | 57 M | 0.17 % |
| row maximum | 40 M | 0.12 % |

**The microkernel spends 28.9 Ir on a step whose work is 20** (2 loads, 6 broadcasts, 12 FMAs): 32.1 G over
13.36 G FMAs is 2.40 Ir each.

**Prefill.** 34 M Ir a token at 160 to 1142 positions; ~5.7 G for `prefill160`. **Its packing does not shrink with the
prompt:** 30 layers x 3.54 M weights x 3.36 Ir = 357 M a prefill, 0.8 % at 1142 positions and **~6.3 % at
160**, the size of a video frame's or an unsplit still's prompt.

**One decode step.** 87.4 M at 1142 keys, ~57 M at 160.

| per step | Ir | |
|---|---:|---|
| weight products (16.8 M FMAs) | 50.4 M | 3.0 Ir per FMA |
| attention at 1142 keys | 36.0 M | of it 19.2 M packs K and V again |
| about 4,460 allocations | 0.56 M | |
| 652 reads of the environment | ~0.16 M | `candle_core::utils::get_num_threads` |

**`pre`, 546 M.** Horizontal pass 397 M (31.5 M pixel-taps, 12.6 Ir each), vertical pass 90 M (7.6 Ir per eight
samples and tap), normalise ~45 M (13.4 M samples), tap tables 13.8 M (98,016 `sin` calls).

**`assemble`, 5.48 M a prompt.** 2.5 M is `Tensor::stack` copying the 17 image blocks that the merge then copies again.

## The map

Shares are of the mode named. "Exact" means bit-identical output.

### V01 zero fill

| id | site | mechanism | evidence | size | gate |
|---|---|---|---|---|---|
| v01a | `preprocess.rs` `vertical_row` | `acc.fill(seed)` and then the first tap adds: let the first tap write `seed + s*w` | 2,560 rows x 192 or 768 vectors x 1 to 2 Ir | ~1 to 2 M, 0.2 to 0.4 % of `pre` | exact |
| v01b | `text.rs` `attend_chunked` | a zeroed output that `AttnMergeInto` then writes whole: append the chunks' rows to spare capacity | 160 x 576 x 4 B x 30 layers = 11 MB | up to 11 M, 0.2 % of `prefill160` | exact |
| v01c | `text.rs` KV allocation | 60 zeroed tensors with 256 spare positions nobody reads before writing | 60 x 416 x 192 x 4 B = 19 MB | up to 19 M, 0.3 % of `prefill160` | exact |

v01b and v01c depend on whether the allocator hands out fresh pages (no visible fill) or reuses warm ones: at 1142
positions the old count shows only 7.7 M of `memset` for ~140 MB of zeroed tensors. **Read `memset` in `base0` before
building either.** v01c needs a sound way to hold spare capacity (a `Vec` that grows by `extend`, not `set_len`). v01a is
gone if v14c lands; do v14c first and count v01a only if the fill is still there.

### V02 copies and layout

| id | site | mechanism | evidence | size | gate |
|---|---|---|---|---|---|
| v02a | `engine.rs` `assemble`, `prompt.rs` `merge_compact` | merge straight from the image blocks; no `Tensor::stack` | 1088 x 576 x 4 B = 2.5 MB copied twice | 2.5 M a prompt, ~45 % of `assemble` | exact |
| v02b | `text.rs` `attend_chunked` | `RopeHeads` writes the chunk-major order (chunk, head, row), so `narrow().contiguous()` goes | 160 x 576 x 4 B x 30 = 11 MB | ~11 M, 0.2 % of `prefill160`; 82 M at 1142 | exact |
| v02c | `mm.rs` | gemm copies the activation when a product has more than 128 x 16 = 2048 outputs (qkv 2304, fc1 3072). Its rows are already unit-stride: raise `gemm::set_rhs_packing_threshold` to its cap (256, so 4096 outputs) once | 48 calls over 1024 x 768 floats, 1.29 M each, in the old two-tile count | 62 M a tile, 0.18 % of `tile2` | exact |

v02c first re-opens one refutation: fused gate\|up at prefill (3072 outputs) lost by +175 M partly through this copy.
Below the bar: storing vision K in gemm's order (32 M of packing against the cost of the transpose), `to_rgb8`'s copy of an RGB
image (real, but 0.02 % of a caption; borrow it in passing).

### V03 per-call allocation and dispatch

| id | site | mechanism | evidence | size | gate |
|---|---|---|---|---|---|
| v03a | `text.rs` `block`, `linear` | build the narrowed and transposed weight views once at load; a step makes 9 products a layer and each re-derives its views (a shape, a stride and an `Arc` each) | 14,226 allocations in `narrow` and 7,944 in `transpose` over 9 steps | ~60 to 90 K a step, 0.1 to 0.15 % of `decode160` | exact |
| v03b | `text.rs` `block` at `seq == 1` | one decode block over raw slices and one scratch buffer kept in the tower: no tensors between the products | 148 allocations a layer and step, ~0.56 M a step with frees, plus op dispatch | ~0.5 M a step, 0.8 % of `decode160` | exact |
| v03c | `preprocess.rs` `build_fixed_taps` | one `Vec<f64>` a target pixel: keep one | 5,124 pairs x 131 Ir | 0.67 M, 0.12 % of `pre` | exact |

v03a is inside v03b: land v03a, count, then v03b on top of what is left. v03b is easiest after v08b and v14b have put raw-slice
kernels in place.

### V04 invariants and tables

| id | site | mechanism | evidence | size | gate |
|---|---|---|---|---|---|
| v04a | `preprocess.rs` `resize_lanczos_u8` | the tap table is a function of `(src, dst)`: keep the last few | 4 builds a still, 3.46 M each, two pairs equal on a square image; every frame of a video repeats all four | 6.9 M, 1.3 % of `pre`; about half the tables of `frame` | exact |
| v04b | `engine.rs` `assemble` | the ids of `<\|im_start\|>User:` never change: hold them in `Model` when a block follows directly | one of the two encodes of every image prompt | a third to a half of `text`'s tokenising | exact |
| v04c | `engine.rs` `assemble` | the tail `<end_of_utterance>\nAssistant:` starts with an added token, which splits the text before anything else, so its ids are fixed too | ~8 tokens of BPE and an added-token scan a prompt | smaller than v04b; count it apart | exact, asserted against the one-string encode for every question |

v04c only counts if the user's text is not re-normalised across the split; the block memo already rests on the same rule.
Weight packing is an invariant recomputed on every call: that is v14a.

### V05 one walk

| id | site | mechanism | evidence | size | gate |
|---|---|---|---|---|---|
| v05a | `preprocess.rs` thumbnail | the vertical pass clips to bytes and `write_tile` reads them back: write the normalised planes from the clipped vector | 786 K samples x ~3 Ir, once a frame | ~0.4 % of `pre`, ~1 % of `frame` before v11a | exact |
| v05b | `engine.rs` `assemble` | the ids are walked four times (to `i64`, filter, count, merge) though the segments already say where every run lies: carry runs | 1142 x ~8 Ir | ~9 K a prompt, 0.3 % of `assemble` after v02a | exact |
| v05c | `text.rs` `RmsNorm` / `RopeHeads` | none worth it: the norm needs its sum before its scale | | | |

Sharing the two tables of one square resize is v04a, not a second win.

### V06 facts for the compiler

| id | site | mechanism | evidence | size | gate |
|---|---|---|---|---|---|
| v06a | `preprocess.rs` `horizontal_row` | the table's bounds (`start + n <= src`, `n <= ksize`) checked once at build, then a row reads fixed windows: four checks and two length reads a pixel go | 2.1 M pixels x ~10 Ir | ~20 M, 3 to 4 % of `pre` | exact |
| v06b | `text.rs` `HeadsIntoCache` | `match &self.rope` and four index products a row, through `&mut` storage; `RopeHeads` does the same rotation for 279 Ir. Split the two loops, step slices with `chunks_exact` | 512 against 279 Ir a row, 14,400 rows of each kind at 160 | ~4 to 5 M, ~0.1 % of `prefill160` | exact |
| v06c | `text.rs` `rms_row` | `zip` of three slices of unproven equal length after a fixed-lane loop: 22 Ir per eight where the work is 8. Fix the lengths once | 1,606 Ir a 576-float row, two rows a token and layer | ~6 M, 0.1 % of `prefill160` | exact |

v06a goes if v08c lands first; count it first. v06c and v09a touch the same loop: take one.

### V07 frame economics

Thin, and said so. The crate's hot functions are leaves entered once a row or once a product. The only call boundary with
weight is inside gemm.

| id | site | mechanism | evidence | size | gate |
|---|---|---|---|---|---|
| v07a | the driver around our own microkernel (needs v08a) | gemm's closure recomputes both pointers, tests the pack flags and calls through a table for every 16x6 block; ours walks one panel with the kernel inlined | 63 Ir x 3.84 M calls | up to 150 M, 0.45 % of `tile2` | exact |
| v07b | `text.rs` `block` | the prefill and the measurement arms share a frame with the decode step: move them out together | a frame entered 30 times a step | far below the bar alone | exact |

### V08 vector width and kernel reach

| id | site | mechanism | evidence | size | gate |
|---|---|---|---|---|---|
| v08a | `mm.rs`, all linear layers | our own AVX2 + FMA 16x6 microkernel, unrolled, on the panels of v14a | 28.9 Ir a step against ~20.5: 0.7 Ir x 13.4 G FMAs a tile, x 2.1 G for `prefill160` | -9 G a tile (~27 %), -1.5 G (~26 %) of `prefill160` | exact if the depth blocks (`kc`) and the add order are gemm's; else float-close |
| v08b | `mm.rs`, one-row products | our own matrix by vector product: four rows at a time share each load of the vector and one transposing sum at the end | 50.4 M for 16.8 M FMAs now; ~1.35 Ir each plus sums | -26 M a step, ~45 % of `decode160`, ~30 % at 1142 | float-close: `decode_oracle`, `engine_oracle` |
| v08c | `preprocess.rs` `horizontal_row_avx2` | the function has the AVX2 attribute and still runs one sample at a time: widen two pixels, multiply by two broadcast taps, one add | 12.6 Ir a pixel-tap now, ~3 to 4 after | ~-270 M, ~50 % of `pre` and `frame` | exact |
| v08d | `text.rs` `rope_row` | the one row kernel with no AVX2 twin | 279 Ir a 64-float row, ~70 after; 57,600 rows at 160 | ~-12 M, 0.2 % of `prefill160` and of `decode160` | exact (no `fma`) |

v08a is the largest prize here and the largest risk: production threads over gemm's jobs, so ours must split panels over rayon,
and machines without FMA, ARM and wasm keep gemm. Wall clock: a step has 12 FMAs, 6 cycles at two a cycle; 29 instructions in 6
cycles is close to what a six-wide core retires, so fewer should not lose, but it needs a clock.

### V09 reductions

| id | site | mechanism | evidence | size | gate |
|---|---|---|---|---|---|
| v09a | `text.rs` `rms_row`, `add_rms_row` | two accumulators of eight, FMA, and the scale loop unrolled | 1,606 and 1,948 Ir a row, 4,800 of each at 160 = 17 M | ~-8 M, 0.14 % of `prefill160` | float-close: `decode_oracle` |
| v09b | `fastmath.rs` `max_f32_avx2` | four accumulators and no compare a vector (a new function; the shared one stays) | 40 M a tile, 4.3 Ir a vector, ~1.8 after | ~-24 M a tile, 0.07 %: **below the bar** alone | exact |
| v09c | gemm's gemv sum | eight scalar adds a row, 187 K rows a step | ~40 Ir a row | part of v08b; not counted apart | |

`argmax`'s second pass (27 K a step, 0.05 %) is below the bar.

### V10 transcendentals

| id | site | mechanism | evidence | size | gate |
|---|---|---|---|---|---|
| v10a | a new softmax row in `ffai-core::fastmath` | subtract and scale in one FMA; take the exponent straight from the bits of `t + magic` with the bias inside the constant (no convert, no add); two vectors a trip | 24 Ir a vector, ~18 after, 18.9 M vectors a tile | ~-110 M, 0.33 % of `tile2`; 0.3 % at 1142 | float-close: `exp` tolerance test, `vision_oracle` |
| v10b | `gelu_tanh_bias`, `silu_mul` (new functions) | the same exponent trick, and three constant factors folded into one | 34 Ir a vector, ~28 after | 28 M a tile, 0.085 %: **just below**; with SiLU 0.08 % of prefill | float-close |
| v10c | `preprocess.rs` `lanczos3_f64` | `sin(3a) = 3 sin a - 4 sin^3 a`: one `sin` for the two | 98,016 calls x 86 Ir | ~-4 M, 0.7 % of `pre` (half that after v04a) | exact only if the quantised tables match for every size up to 4096: test that, or drop it |

### V11 number conversions

| id | site | mechanism | evidence | size | gate |
|---|---|---|---|---|---|
| v11a | `preprocess.rs` `write_tile` | bytes to three float planes eight pixels at a time (shuffle, widen, convert, divide) | 13.4 M samples x 3.3 Ir, ~1 after | ~-30 M, 5 to 6 % of `pre` | exact (same divide, same subtract) |
| v11b | `preprocess.rs` `clip8` in the horizontal pass | shift the three sums as one vector and let the two saturating packs clip | 6.3 M samples x ~4 Ir | ~-18 M, 3 % of `pre` | exact |
| v11c | `engine.rs` `to_rgb8` | RGBA and grey rows built through `flat_map`: write by exact chunks | not in a mode; needs an RGBA frame in `frame` | unknown until instrumented | exact |

v11b is worth counting only before v08c or as part of it; not both.

### V12 zeros paid for

| id | site | mechanism | evidence | size | gate |
|---|---|---|---|---|---|
| v12a | `text.rs` `CAUSAL_CHUNK` | the part of each chunk past the diagonal is scored, zeroed and multiplied: 32 keys a row at chunk 64 | 512 FMAs x 2.4 Ir x 9 heads x 4,800 rows = 53 M | ~-20 M net at chunk 32, 0.35 % of `prefill160` | float-close: `decode_oracle` |
| v12b | spare KV positions | v01c | | | |

v12a retunes a credited win (3c, 128 to 64) and is only honest because v02b, v14b or v14a removes the cost a chunk had. A
kernel of our own could stop at the panel instead and need no constant. There is no third: the prompt has no padding rows, the
resampler's windows hold no zero taps (6.0 taps a pixel going up, 24.0 going down), the tower has no masked tokens.

### V13 phantom work

| id | site | mechanism | evidence | size | gate |
|---|---|---|---|---|---|
| v13a | `text.rs` `forward`, last layer at prefill | only the last row leaves the tower, but the last layer computes q, attention, o, both norms and the MLP for every row. K and V are needed for all, the rest for one | 93 % of one layer in 30 | ~-165 M, ~3 % of `prefill160` and of `generate` | float-close: `decode_oracle` (gemm takes other paths for one row) |
| v13b | `decode.rs` `generate_traced` | after the last allowed token the loop still runs a whole step, whose logits nobody reads | one step a length-limited answer | ~-57 M, 1.6 % of `generate`; a tenth or more of a short answer's decode | exact tokens |
| v13c | `siglip.rs` last encoder layer | the last residual is also stored un-normalised and dropped | 1,024 rows | ~0.2 M a tile: **below the bar** | exact |

v13b leaves the cache one position short of the tokens returned. Nothing continues a finished generation today; say so in the
doc comment.

### V14 loads, tiles, layout

| id | site | mechanism | evidence | size | gate |
|---|---|---|---|---|---|
| v14a | weights of every linear layer | hold them in 16-output panels, the order gemm packs into on every call, and make one gemm call a panel: with unit row stride, 16 rows and the packing threshold up, gemm packs nothing | vision 7.08 M weights a layer x 3.36 Ir; text 3.54 M x 30 | -285 M a tile (0.85 %); -357 M a prefill (~6 % of `prefill160`) | exact (same microkernel, same depth blocks) |
| v14b | `text.rs` decode attention | our own kernel: three query rows that share a K head go over it together, sixteen keys to a register tile, and once over V; nothing is packed | ~331 Ir a key now, ~100 after | ~-24 M a step at 1142 (27 %); ~4 to 6 % of `decode160` | float-close: `decode_oracle` |
| v14c | `preprocess.rs` `vertical_row` | hold a tile of the output row in registers over all its taps, instead of loading and storing the sums once a tap | 11.8 M vector-taps x 7.6 Ir, ~3.5 after | ~-48 M, 9 % of `pre` | exact |

**What is different from the refuted decode attentions** (stream +956 M, per head +93 M, direct one-row gemm +62 M): those had no
FMA, went over K once a query row, or fell into gemm's one-row path. **Order for v14a:** the vision tower first. For the text
tower one-row products must not fall into gemm's column path, so v08b lands first and learns the panel order in the same commit
that changes the text weights. Peak memory must not rise: drop the row-major tensors.

### V15 control plane

| id | site | mechanism | evidence | size | gate |
|---|---|---|---|---|---|
| v15a | `mm.rs` | `candle_core::utils::get_num_threads` reads and parses `RAYON_NUM_THREADS` on every product, and asks the system when it is not set: read it once | 652 calls a step, ~250 Ir each | ~-0.16 M a step, 0.28 % of `decode160` | exact |
| v15b | `engine.rs` `assemble` | the whole prompt but the question is a function of the grid: keep ids and text embeddings of the fixed part together | 142,000 Ir of embedding look-ups a 1142-token prompt | ~-100 K a prompt, ~3 % of `assemble` after v02a | exact |
| v15c | `text.rs` `block` | arm switches, `prof::now` pairs (13 a layer), `cost::` counters, two `Arc` clones a rope op | ~30 relaxed loads a layer | under 0.1 % of `decode160`; count the set once | exact |

## Order

1. Instruments and small exact ones: v15a, v02a, v02c, v13b, v04a, v04b, v03c.
2. The resampler: v06a, v14c, v08c, then v11a, v05a.
3. Decode: v08b, v14b, v03a, v03b.
4. The big two: v14a on the vision tower, v08a on its panels, v07a; then the text weights.
5. Prefill: v13a, v02b, v08d, v06b, v09a, v10a, v12a.

After 3 and 4 the shares of everything else about double in `decode160` and grow by a third elsewhere: re-price what was
"just below the bar" (v09b, v10b).

## Already credited, do not land again

Uninitialised product outputs; causal chunking and the merge into place; the softmax and activation kernels; the AVX2 twins of the
norm, merge, embedding and q\|k\|v rows; rope into the cache; tiles read in place; one tokenise per image grid; image positions not
embedded; the fused q\|k\|v and decode gate\|up; the serial threshold.

## Refuted, still standing

`row.fill` on the masked tail (+523 M); the 5a and 5d LayerNorm forms; 8c without its twin; the row-kernel table on the decode path;
fused q\|k\|v at decode (+2 M); per-head and blocked vision attention (wall clock).

## Defects found while reading

| site | defect |
|---|---|
| `examples/ir_argus.rs` | the warm-up was counted (fixed with this map) |
| `src/text.rs`, KV growth in `block` | the cache grows through `pk.narrow(2, 0, kv_len)`, which is not contiguous for three heads unless the cache is full, into `KvAppend`, which refuses anything else: a block of positions appended to a part-full cache fails. One token at a time grows a full cache and is safe |
| `src/decode.rs` `generate_traced` | the extra step (v13b) |
| `src/engine.rs` `run_tower` | swaps a process-global switch and puts it back: two captions at once can leave the kernels serial for good; an early return on error is safe |
| `src/decode.rs` `load_vb` | our tower's load error is dropped by `.ok()` and candle's tower runs instead, silently |
| `src/text.rs` `TextTower::load` | the vocabulary size 49280 is written out twice |
| `tests/video_oracle.rs` | prints SKIP and passes when the model is missing |
| comments | `Block::qkv` and "Three matmuls, deliberately" describe the unfused form; `DecodeArm::Direct` is called the default (`Gemm` is); `describe_image_traced`'s doc sits on `describe_image_unsplit` |

## Batch 1: built

One change a commit, one behind the other, on `base1` (the instrument, with the channel conversion now inside `pre` and `frame`).
Each is measured against the commit before it. All are meant to be bit-identical. They type-check, on x86-64 and aarch64. The counts are
in "Results".

| label | vein | what | where it should show |
|---|---|---|---|
| v15a | V15 | the thread count is asked for once a process, not once a product | every text mode |
| v02a | V02 | the merge reads the tower's blocks in place, no 2.5 MB stack | assemble |
| v02d | V02 | text rows come straight from the embedding table | assemble |
| v05b | V05 | the prompt is a list of runs, not an id a position | assemble |
| v13d | V13 | ids without character offsets | tokenise, assemble |
| v04b | V04 | the template's opening and closing are tokenised at load | tokenise, assemble |
| v13b | V13 | no pass after the last token of the budget | generate; nothing for a caption that stops by itself. The share is one step in the budget: `generate` has a budget of 4, a caption 256 |
| v03c | V03 | one scratch row for the resampler's weights | pre, frame |
| v04a | V04 | one weight table for both axes of a square image | square stills |
| v06a | V06 | windows checked once a table | pre, frame |
| v04d | V04 | repeating rows of weights computed once | pre, frame |
| v01a | V01 | the first vertical tap writes the sum | pre, frame |
| v12b | V12 | vertical taps of weight 0 skipped | sizes with a whole-number scale of three |
| v14c | V14 | 64 vertical sums in registers over all taps | pre, frame |
| v11b | V11 | sums leave the registers as bytes | pre, frame |
| v08c | V08 | AVX2 kernel for the horizontal RGB pass | pre, frame |

Two notes for whoever reads the counts:

- v06a went in before v04d, the other way round from the order above: rows that are shared need one more lookup a pixel unless the
  windows are already walked as structs, and that lookup would have cost more than the table saves.
- v08c and v14c replace the loops that v06a and v01a improve. Those two only count for what they are worth where they stand in the
  chain; with AVX2 most of their gain is inside the later kernels' gain.

Not in this batch, next in the order: v02c (before v14a), v11a, v05a, v11c, v02e, v14d, v08b, v14b, v03a, v03b. Replaced: v12a by v12c.
Dropped before building: v01c, v04c (part of v04b), v06b, v07a, v10c, v13c, v15b, v15c.

### Defects fixed at the end of the chain

- Appending several positions at once to a part-full KV cache failed when it had to grow: the live rows of two heads do not touch,
  and the copy refused them. Generations were never hit, because one token at a time grows a FULL cache, which is one run. No caller
  appends that way today. Test: 600 positions in blocks against one pass. (The commit's message says any long generation; it is wrong.)
- The vocabulary size was written into the loader; another one silently meant the slower tower. It is the table's own height now.
- The stale comments in the table above.

Open at the end of batch 1 and fixed in round 2: the process-global switch in `run_tower`; the dropped load error in `load_vb`;
`tests/video_oracle.rs` passing without a model; a caption that reaches the last position of the text tower.

## Round 2: built

Batch 1's chain goes on. Each change is one commit, measured against the commit before it. Everything type-checks on x86-64 with
the tests, and as a library on aarch64 and wasm32. The counts are in "Results"; every size below is an estimate from
the map above, and the shares are of the mode as it stands at that point of the chain, which nobody has seen.

Repairs of batch 1: the trace counts the passes that ran and no longer the tokens (`v13b-fix`); the test of the KV growth fails
without the change (`fix-kv-growth-fix`).

| label | vein | what | where it should show | gate |
|---|---|---|---|---|
| v11a | V11 | a tile's pixels to three float planes, eight at a time | pre, frame | exact |
| v08a | V08 | the vision tower's linear layers on panels packed once at load, under a 3x32 register tile | tile2, caption_lite | float-close: vision_oracle |
| v11c | V11 | the alpha channel dropped eight pixels at a time | frame | exact |
| v05c | V05 | the gated MLP's activation in one walk | text modes | exact |
| v08b | V08 | the text tower's linear layers on panels, one-row products included | prefill160, decode160, decode1142, generate | float-close: decode_oracle, engine_oracle |
| v14d | V14 | text attention a block of rows at a time, on a key cache kept in panels | the same | float-close: the same |
| v01d | V01 | attention's output is not zeroed first | prefill160 | exact |
| v12c | V12 | nothing past the causal diagonal is computed but a register tile's corner | prefill160, which overstates it: see the review | exact but for the sign of a zero |
| v14f | V14 | vision attention a block of rows at a time; no 50 MB score matrix | tile2, caption_lite | float-close: vision_oracle |
| v07c | V07 | the softmax row compiled into its block, constants once a block, no calls through pointers | attention everywhere | exact |
| v10a | V10 | a shorter exp for the softmax row; the last partial vector under a mask | attention everywhere | float-close: 2e-5 of an element |
| v09b | V09 | the row maximum on four vectors | attention everywhere | exact |
| v06d | V06 or V08, by the count of `v06d-cut` | the rotary turn of a row vectorises: six slices cut to one length, and an AVX2 twin | text modes | exact |
| v09a | V09 | RMS norm's sums on four vectors | text modes | float-close: 2e-6 of an element |
| v10b | V10 | SiLU and GELU on the shorter exp | tile2, text modes | float-close: 8e-6 |
| v13a | V13 | the last layer answers for the last token only | prefill160, generate, caption_lite | float-close: decode_oracle |
| v15e | V15 | token ids to text by table | text | exact |
| v03b | V03 | a decode step on slices, with buffers kept between steps | decode160, decode1142, generate | exact |

### Coverage

| vein | on the chain | |
|---|---|---|
| V01 | v01a, v01d | v01a's gain lies inside v14c's: together they are one saving on AVX2. v01d shows only if the allocator reuses warm memory |
| V02 | v02a, v02d | |
| V03 | v03c, v03b | |
| V04 | v04b, v04a, v04d | |
| V05 | v05b, v05c | |
| V06 | v06a, and v06d if its slice cut clears the bar alone | else v06d is V08's and V06 has one |
| V07 | v07c | one. gemm's driver (v07a) went with gemm in v08a and v08b; v07b is far below the bar |
| V08 | v08c, v08a with v08b | two: panels packed at load are one idea, landed a tower at a time |
| V09 | v09b, v09a | v09b was priced just below the bar in the old tower; it stands or falls with the count |
| V10 | v10a with v10b | one: the same exp in three places. What is v10b's own, GELU's folded constants, is below the bar |
| V11 | v11b, v11a, v11c | |
| V12 | v12b, v12c | |
| V13 | v13d, v13b, v13a | |
| V14 | v14c, v14d with v14f | two: blocks of rows on keys in panels are one idea, landed a tower at a time |
| V15 | v15a, v15e | v15a's site is gone where the panels run: it is worth what it is worth where it stands, and must not be added to v08a and v08b in a total |

### Why the vision attention can be blocked now

Every earlier attempt gave each block to gemm, which packed all the keys again for it. Here the keys are laid out once a layer, in
the order the kernel reads, and no block packs anything. That removes one reason for those losses, on paper. As it landed it had
another of its own, idle cores (`v14f-fix` below). They were losses of wall clock, so only a clock can close this one.

### Not built

- v14a and v07a are inside v08a and v08b: the panels are packed at load and there is no driver of gemm's to improve.
- v02c (gemm's packing threshold): the products it was about no longer go through gemm.
- v02b, v12a: the chunk-major order and the chunk size belong to an attention that no longer runs where FMA is present.
- v05a, the thumbnail in one walk: tiny once v11a and v14c are in.
- v06c: the loop of v09a.
- The argmax's second pass: ~30 K a step, 0.05 to 0.1 %, at or below the bar.
- Zero fill of the KV caches: mostly fresh pages; at 1142 positions the old count shows 7.7 M for ~140 MB.

### Defects

Fixed, each with a test that fails without the change (`red2-r2` checks that):

- Two captions at once could leave the kernels serial for good. The switch now belongs to the threads of the towers it is about.
- Our tower's load error was dropped. `TextDecoder::fallback` and `SmolVlm::text_fallback` say why candle's tower runs, and when
  neither loads the error has both reasons. This is reachable: a checkpoint whose head is its embedding table has no `lm_head`.
- A generation that reached the tower's last position returned an error instead of its text. The budget now ends there.
- `VlmOptions::stop` was only applied to the finished text. It now ends the generation.

`tests/video_oracle.rs` took any error of the engine for a missing checkpoint and passed. It asks for the checkpoint first now. All
oracle tests share one lookup, and with `FFAI_ARGUS_ORACLE` set to the directory of the dumps anything missing is a failure:

```text
FFAI_ARGUS_ORACLE=<dumps> FFAI_CACHE=<models> cargo test --release -p ffai-argus -- --test-threads=1
```

### Before any of this is called a win

- The float-close changes need the vision, decode and engine oracles, run that way (`oracles-r2`; `oracles-base` is the same tests
  on batch 1's code, so that a failure can be told from an old one). Until now these tests only ever printed SKIP in the runner's
  checkout.
- The wall clock, with threads. One-row products share their panels out over the pool, and the tower's threads and the tile
  loop's workers now meet in other places than gemm's.
- `ffai-demo` prints the pass count of `v13b-fix` and was not type-checked with it.

## The review of round 2

An independent reading of every commit, with nothing counted and no test run yet. Each finding was checked against the code; all
hold. Nothing below is counted either.

### Repairs

| label | what was wrong | now |
|---|---|---|
| v10b-fix | a constant with more digits than its f32 prints with: clippy's `excessive_precision`, an error in CI. `clippy-r2` is of the code before this and should fail on it | the same float, a digit less |
| v14d-fix | the block attention looked at the head width alone: 64 heads over one key head, and heads that do not divide by the key heads, panicked under the lock on the decoder | such checkpoints stay on tensors. Two tests; `red3-r3` shows them fail without it |
| v08a-fix | on rows of 64 values the weight pointer of the second panel ended up to 32 floats outside the allocation: undefined even though nothing is read there | it wraps. No run-time test can show it; Miri on the strides test can, and has not been run |
| v03b-fix | `as_room` was a safe function that let its caller leave floats uninitialised | `unsafe`, with a reason at each of the three calls |
| v14f-fix | with a tile loop, the whole vision attention ran on the tile worker's thread, where its two products used to take the pool | shared out over the pool whenever there is one, like the linear layers around it |
| (tests) | v12c's claim that a row's bits do not depend on its block was held by a test with a tolerance; v08a's and v14f's tests of sharing out used the global pool, which may have one thread | bits compared over four sizes of block; pools of their own |
| (tests) | the strides test held two sums of up to 200 terms to 2e-5 of each other, whatever their size: at 24.96, where one step of an f32 is 1.9e-6, the kernel and its oracle are 2.1e-5 apart, each within 1.3 % of what rounding allows | both against the f64 sum, within `(n + 1) u` of the sum of magnitudes; the test also asserts that a dropped, repeated or shifted input would be over twice that |

`v10b-fix` is the same machine code as the tip of round 2, so it is the base for the counts of the other repairs. None of them should
move by more than a rebuild does: with one thread the pool of `v14f-fix` is the serial path.

### Rulings on credit

- **v08a and v08b are one win**, and so are **v14d and v14f**, and **v10a and v10b**. Each pair is one mechanism in two places. The
  counts stay apart, the credit does not.
- **v06d** did two things. `v06d-cut` counts the slice cut without the AVX2 twin, against v09b, its parent. If that is 0.1 % and
  20,000 Ir, v06d is V06 and the twin is extra. If not, it is V08's (the map's v08d) and V06 keeps one.
- **v14f is not credited before a clock**: a split still at 8 and at 24 cores, against the commit before it. The rig counts one thread
  and one tile worker and cannot see what the repair is about.
- v09a and v09b stay two, each on its own count. v01d counts on `prefill160` only: for one-row steps the zero fill was v14d's own.
- V07 and V10 have one win each, and V06 perhaps one.

### Claims corrected

- **v12c.** The message says half of every score block lies past the diagonal, and that it was overwritten with minus infinity. Each
  block was already scored only as far as its last row sees, and the rest was written as zero. What was wasted is the corner between
  a block's first and last row, half of the first block only. With one thread that is 26 % of the scores at 160 positions (blocks of
  63 rows) and **3.4 % at the 1,142 of a real caption** (blocks of 42). The share of `prefill160` overstates a caption about
  sevenfold and must not be quoted without the other number.
- **v07c.** The message says each call looked up the CPU again. The table of row kernels probes once and hands out entries that do
  not. What went is two calls through pointers a row, their constants loaded again, and the sum of the lanes through memory.
- **v08a.** The message gives gemm's 8-row tile and its edges as the reason. The tile is 16x6, and the reason is the one in
  `kern.rs`: strides on both sides, 29 instructions for a step of 12 multiply-adds where the panels take 20.

### Open, for the clock

- v14f, as above.
- The decode step: q, k and v are one product of 552,960 multiply-adds, just over the limit of 524,288 from which a product is shared
  out, so with 24 threads it goes to the pool in 15 pieces. The three gemm products it replaced were each under gemm's limit of
  589,824 and ran on one core. Its weights are 2.2 MB, more than an L2 cache, so sharing may as well gain as lose; not changed
  without a number.
- The number of tile workers was chosen against a 50 MB score matrix a tower, which is no longer made where the panels run.
