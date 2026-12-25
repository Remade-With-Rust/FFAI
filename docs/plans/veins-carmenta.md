# Carmenta: the 15 veins, mapped

Instruction-count campaign on `ffai-carmenta`. The verdict is callgrind Ir, one thread, collected only inside the
instrument's region functions. **Every number outside "Results" is an estimate from reading the source**,
made before the baseline was counted. What came of each candidate is in "Results".

<!-- results -->
## Results

Instructions counted with callgrind on GitHub's runners, one thread, each commit against the counted commit before it on
the same machine. A win saves at least 0.1 % and 20,000 instructions on one public operation, makes no other more than 0.02 % worse and
leaves the printed results as they were. A larger rise marked "noise" was counted repeatedly on both sides, and the 95 % interval of the
difference reaches zero; other rises beside a win are explained in the notes. The commits are those of the branch before it was merged as one. These are instruction counts, not times.

| id | vein | commit | largest saving | largest loss | verdict |
|---|---|---|---|---|---|
| v08a | V08 | 41c4cfa stride-2 depthwise rows reach the vector kernel | `det` −498,875,918 (−6.24 %) | none above 0.02 % | win |
| v02a | V02 | 1ab518a the detector's upsampling interleave is written directly | `det` −343,923,979 (−4.59 %) | none above 0.02 % | win |
| v15a | V15 | e886a43 a text blob's hull is built from its row ends | `post` −181,272,714 (−39.10 %) | none above 0.02 % | win |
| v04a | V04 | 85e455d a bilinear resize finds each column's samples once | `pre` −495,752,349 (−39.61 %) | none above 0.02 % | win |
| v02f | V02 | 20b412c the copies around CRAFT's convolutions go by row | `craft` −6,955,682,098 (−29.43 %) | none above 0.02 % | win |
| v09e | V09 | 67106f5 max pooling compares whole rows | `live` −1,015,704,867 (−4.62 %) | none above 0.02 % | win |
| v14a | V14 | be9b0fe the white-corridor test reads its box by row | `post` −39,032,887 (−13.83 %) | none above 0.02 % | win |
| v06a | V06 | 42c5331 the flood fill needs no range tests | `post` −125,622,442 (−51.63 %) | none above 0.02 % | win |
| v05c | V05 | 8ff593f the neck's top-down step upsamples and adds in one pass | `det` −239,285,002 (−3.41 %) | none above 0.02 % | win |
| v13a | V13 | c944deb nobody reads the median width of a cut's lines | `post` −698,910 (−0.59 %) | none above 0.02 % | win |
| v12a | V12 | 96fac1e the search for the next text blob skips blank paper | `post` −23,506,368 (−20.10 %) | none above 0.02 % | win |
| v01a | V01 | 301ad1c the activation passes stop clearing their outputs | `rec` −94,162,609 (−3.90 %) | none above 0.02 % | win |
| v11a | V11 | 242db83 a resize converts each source sample once, in lanes | `pre` −466,759,589 (−61.76 %) | none above 0.02 % | win |
| v07a | V07 | 8204e41 the bounding box of a one-box line is the box | `post` −46,824 (−0.05 %) | none above 0.02 % | below the floor |
| v03a | V03 | c9afecf the SVTR graph is resolved once, not once per crop | `det` −20,330,486 (−0.32 %) | none above 0.02 % | win |
| v10a | V10 | 6ec12fd the SVTR head's softmax is one pass per row, in place | `rec` −119,775,447 (−5.17 %) | none above 0.02 % | win |
| r1-tip |  | 3f69a6e a named fixture directory without the fixtures fails the oracles | `pre` −17,666,708 (−6.11 %) | `det` +20,320,422 (+0.32 %) | not a candidate |
| v08b | V08 | 09bc871 both activation passes run in eight lanes | `rec` −75,522,907 (−3.44 %) | none above 0.02 % | win |
| v05d | V05 | 35a4d29 a grey page is resized once, not once per channel | `pre` −115,801,821 (−42.68 %) | none above 0.02 % | win |
| v05a | V05 | 2dcede9 a step's class and its probability come from one walk | `rec` −29,619,027 (−1.40 %) | none above 0.02 % | win |
| v14c | V14 | e1ab4d7 a depthwise row stays in registers over all its taps | `rec` −503,038,541 (−24.04 %) | `post` +34,572 (+0.04 %) | gain on one mode, loss on another |
| v09b | V09 | f68eb06 the mean over the height adds whole rows | `rec` −56,344,854 (−3.54 %) | none above 0.02 % | win |
| v06b | V06 | ad42bf8 a colour page is made grey by whole pixels | `rec` −213,692 (−0.01 %) | `pre` +497,416 (+0.32 %) | no gain, some modes worse |
| v11b | V06 | cd49272 the change gate reads its samples row by row | `rec` −98,357 (−0.01 %) | `live` +17,513,084 (+0.09 %) | no gain, some modes worse |
| v15b | V15 | 068cdb4 a crop's percentiles are selected, not sorted out | `rec` −3,998,729 (−0.26 %) | none above 0.02 % | win |
| v01b | V01 | d4c2f6a both convolution kernels write each output once | `det` −181,811,800 (−3.19 %) | none above 0.02 % | win |
| v07c | V06 | c7f2a84 the 3x3 tile knows its channel count when compiled | `live` −4,517,901,026 (−22.71 %) | none above 0.02 % | win |
| v02d | V02 | e012893 a 3x3 tile inside one row is stored, not copied out | `live` −1,115,033,725 (−7.25 %) | `post` +28,536 (+0.03 %) | gain on one mode, loss on another |
| v04c | V04 | 4fe38d5 a bicubic column's taps and weights are worked out once | `live` −78,355,537 (−0.55 %) | none above 0.02 % | win |
| v03b | V03 | bed2c22 the CRNN's LSTM steps on slices, not on tensors | `live` −318,560,473 (−2.25 %) | none above 0.02 % | win |
| v12c | V13 | e5c70ac no softmax for the steps a line drops | `ocr` −8,022,547 (−0.08 %) | `rec` +933,011 (+0.06 %) | no gain, some modes worse |
| v12e | V12 | 6cbc0be the 3x3 tile skips input rows that are all zero | `post` −25,396 (−0.03 %) | `live` +366,857,290 (+2.65 %) | no gain, some modes worse |
| v14e | V14 | 3cd33af a 3x3 filter is turned by 8x8 blocks, not weight by weight | `craft` −228,109,572 (−1.52 %) | none above 0.02 % | win |
| v10b | V10 | d854d7b the text map's sigmoid runs in lanes | `det` −43,280,396 (−0.96 %) | none above 0.02 % | win |
| v11b-fix |  | 40988c4 v11b the change gate appends its rows, nothing is cleared | `pre` −1,983,257 (−1.26 %) | `live` +4,355,454 (+0.03 %) | not a candidate |
| v06b-back |  | e1a48bf v06b a colour page is made grey by index again | `post` −40,417 (−0.04 %) | `pre` +1,485,823 (+0.95 %) | not a candidate |

Notes:

- **v10a**: Float-close: at the final head the line reader's output is within 3.7e-6 of the reference's (1e-4 allowed) and picks the same character at every step.
- **v12e**: Taken out: fewer instructions when reading a line, but on an AMD EPYC 9V45 that step took 40 % longer, and CRAFT ran 0.8 % more instructions.
- **v10b**: Float-close: at the final head the text detector's map is within 7.5e-5 of the reference's (5e-3 allowed), no pixel changes side at the threshold, and the four boxes agree.

Counted as one idea: v06b and v11b.

With at most two wins a vein, 25 count towards 30.
<!-- /results -->

## The instrument

`crates/ffai-carmenta/examples/ir_carmenta.rs`, seven modes. Each warms up outside its region and prints anchors
(FNV-64 of the output bits, item counts, allocations, bytes, zeroed bytes).

| mode | one operation a caller knows | input | estimated size |
|---|---|---|---:|
| `ocr` | OCR a page, `mobiledet-svtr` (the document default) | receipt, 576x864 RGB | 3 to 5 G |
| `det` | detect text lines: input tensor, forward, map | same receipt, 736x1120 tensor | 1.5 to 1.8 G |
| `rec` | read six lines: crop, SVTR, CTC, word boxes | same receipt | 0.8 to 1.2 G |
| `pre` | prepare a page: classify, grey, detector tensor | 1700x2200 grey page and the receipt | 0.35 G |
| `post` | map to ordered lines | dense page, 1675x2117, 153 lines | 0.13 to 0.2 G |
| `craft` | OCR a small capture, `craft-crnn` (the registry default) | 144x48 crop | 2 to 3 G |
| `live` | three frames of a live session, two gated and one read | caption video | to be counted |

Two properties of the instrument matter when reading a verdict:

- `rec` calls the public `Svtr::forward`, which returns probabilities. A change that lets the ENGINE ask for logits
  shows only in `ocr`; a change inside `forward` or `ctc_greedy_emits` shows in both.
- `craft`'s 288x96 input makes every level's position count a multiple of 24, so the scalar tail of `conv3x3` never
  runs there. In `det` it runs on two of five calls. Tail work is judged on `det`.

## Already credited or refuted: not on offer

Credited by earlier (wall-clock) work: the `conv3x3` register-tiled kernel, 1x1 as matmul, `RepEpilogue` and the SVTR
`Epilogue` (one pass for up to eight), the depthwise kernel, the transposed conv as a matmul, SVTR's weight cache,
`resize_bilinear_u8` without a source plane, row slices in the resizers.

Refuted, and staying so unless something named has changed:

- `conv3x3`: a thread-local pad buffer kept between calls (0.969x); tile blocking above the channel loop (neutral);
  sending CRAFT shapes wholesale to one kernel (some are slower than candle: `det_conv` picks); the scalar arm.
- Flattening the nested rayon levels, and forcing inner ops serial (tried twice).
- SVTR: folding the attention scale into the weights. The paddle oracle is at 8.857e-5 against a 1e-4 bar, so
  **anything float-close inside SVTR before its softmax has 12 % of the bar left to spend**. Prefer bit-identical there.
- Detector input caps and shape-aware floors, `FFAI_DB_*` sweeps, `FFAI_GUTTER_SPLIT`, raster as a default challenger,
  more ordering candidates, region coarsening. These change output and are not this campaign.
- From sibling crates: tiled im2col, a hand-written GEMM as a general replacement, a fused softmax written as one
  SCALAR pass, `row.fill()` per short row (it becomes a `memset` call), 8-lane sums left at the SSE2 baseline, an
  inline 8-float loop instead of `memcpy` for 80 to 640 byte rows, Winograd transforms compiled for AVX2 on narrow
  tiles, and Winograd below about 48 channels with scalar transforms.

No fix may add a dependency: `gemm` is not one of this crate's, so candle's zero-filled `matmul` output cannot be
avoided the way diana does it.

## The map

Shares are of the mode named. "bit" is bit-identical, "close" is float-close with the oracle named.

### V01 Zero-fill then overwrite

| id | site | mechanism and arithmetic | est. | gate |
|---|---|---|---|---|
| v01a | `mobiledet.rs:252` `RepEpilogue`, and `svtr.rs:183` `Epilogue` (same idea, one win) | `vec![0f32; n]`, then every element is written. 30.5 M floats a page in `det`, 0.13 to 0.25 Ir each | 4 to 8 M, 0.3 to 0.5 % `det` | bit |
| v01b | `conv3x3.rs:349` output and `:63` `pad` | the output is fully written; of the padded input only the border must be zero. About 3 M + 10 M floats over the five det calls | 2 to 3 M, 0.15 % `det` | bit |
| v01c | `dwconv.rs:196` and `:63` | cleared twice: `vec![0]`, then `out.fill(0.0)` per plane. 12.8 M floats; the vector's clear is the one to drop | 1.6 to 3 M, 0.1 to 0.2 % `det` | bit |
| v01d | `image.rs:97` and `:748` | plane and tensor both cleared, 8.8 M samples each | 2 to 4 M, 0.6 to 1 % `pre` | bit; mostly absorbed by v02c |

`calloc` hands back fresh pages without touching them, so these pay only where the allocator reuses a block. The
`zeroed` anchor and the `memset` line of the census say how much is real.

### V02 Copies and layout passes

| id | site | mechanism and arithmetic | est. | gate |
|---|---|---|---|---|
| v02a | `mobiledet.rs:209` `conv_transpose_fast` | a six-axis `permute` + `reshape` walks a strided index per element. 4.8 M + 0.8 M elements x about 20 Ir; the interleave written directly is 1 to 2 | 95 to 105 M, 6 % `det` | bit |
| v02b | `mobiledet.rs:437` neck concat | three `upsample_nearest2d` (3.6 M elements x 6 to 7 Ir, after a zero-fill), then `cat` copies 4.8 M. Widen each row once into the joined buffer and `memcpy` its repeats (diana 10a is the precedent) | 22 to 25 M, 1.4 % `det` | bit |
| v02c | `image.rs:752` `mobiledet_input` | resize into a plane, then normalise into the tensor. Normalise in the resize loop. 8.8 M samples x 1.5 to 2 | 13 to 17 M, 4 to 5 % `pre` | bit |
| v02d | `conv3x3.rs:160` tile write-back | 24 lanes to `tmp`, then a division, a remainder and two tests per output, about 10 Ir. 2.8 M outputs in `det`, about 8 M in `craft`. Copy row spans | 25 M, 1.6 % `det`; 70 M, 3 % `craft` | bit |
| v02e | `image.rs:233` and `:330`, `:337`, `:377` | a line crop is copied out, copied again (`to_vec`), cloned for the sort and collected once more on the way to the tensor | below 0.1 % in `craft`; `live` decides | bit |

### V03 Per-call allocation and op dispatch

| id | site | mechanism and arithmetic | est. | gate |
|---|---|---|---|---|
| v03a | `svtr.rs:213` `fetch`, `:330` `bn`, `:353` `block_epilogue`, `:471` | about 200 `format!` + lock + hash + clone a forward, 65 `to_vec1`, and a `Vec` for the graph spec. 200 x 700 to 1,000 Ir + 65 x 300 | 0.15 to 0.25 M a line, 0.1 to 0.2 % `rec` | bit |
| v03b | `crnn.rs:49` `BiLstm::forward` through candle's `LSTM::step` | per step and direction about 25 small tensors, two dispatched matmuls with a transposed weight, `chunk`, two `broadcast_add`. T x 4 steps x 10 to 15 K Ir of machinery. One loop over borrowed slices | 1.5 to 3 M a line; 0.1 % `craft`, 1 % or more `live` | close: CRNN output against candle's LSTM |
| v03c | `boxes.rs:1001` `order_by_selection_v2` | three deep clones of `Vec<Vec<DetBox>>` (one heap block per line), re-partitioned by value at every node. 450 allocations + frees, before the recursion's own. Order an index list over one box array | 0.2 to 0.4 M, 0.15 to 0.3 % `post` | bit |

### V04 Invariants and tables

| id | site | mechanism and arithmetic | est. | gate |
|---|---|---|---|---|
| v04a | `image.rs:111` `resize_bilinear_u8` | the horizontal position, its floor, fraction and two clamps are recomputed for each of `dh` rows and three channels. 12 of about 38 Ir x 8.8 M samples | 100 M, 28 % `pre`; 29 M, 0.7 % `ocr` | bit |
| v04b | `svtr.rs:579` `svtr_input` | the same per-row recompute, 48 rows. 15 K pixels x about 14 Ir a line, and the channel-order test per sample | 0.25 M a line, 0.2 % `rec` | bit |
| v04c | `image.rs:155` `resize_bicubic` | four cubic kernel evaluations per output pixel though they depend on the column only. 64 x W pixels x 60 to 70 Ir | 2 M a line; about 0.1 % `craft`, 1 % `live` | bit |
| v04d | `mobiledet.rs:207` | `head2` / `head3` weights permuted per forward: 9.3 K elements x 20 | 0.19 M, 0.012 % `det`: **below the bar alone**, fold into v02a | bit |

### V05 One walk, not several

| id | site | mechanism and arithmetic | est. | gate |
|---|---|---|---|---|
| v05a | `svtr.rs:726` `ctc_greedy_emits` | `argmax` then `max` over T x 18,385, two scalar folds of 4 to 6 Ir. One 8-lane walk returns both. 735 K elements a line | 6 to 7 M a line, 4 to 5 % `rec` | bit (first index wins ties; keep it) |
| v05b | `mobiledet.rs:334` `RseLayer::forward`, `:304` `Se` | `x * w`, then `x + that`: two broadcast passes, two buffers, over 7.9 M elements. One pass, same two operations | 8 to 12 M, 0.6 % `det` | bit |
| v05c | `mobiledet.rs:429` top-down path | `upsample_nearest2d` then `add`, 6.3 M elements x 7. Add the widened row directly | 38 to 42 M, 2.5 % `det` | bit |
| v05d | `image.rs:749` | a grey page's one plane is resized three times. Resize once, normalise three ways. Two thirds of 6.4 M samples x 36 Ir | 150 M, 40 % `pre` before v04a, less after; nothing in `ocr` | bit |
| v05e | `mobiledet.rs:213`, `:448` | `head2`'s bias add and `relu`, two passes over 4.8 M elements; do both in v02a's write | 8 to 10 M, 0.6 % `det` | bit |

v02b and v05c both replace candle's upsample. They are different sites and different second passes (a copy, an add),
but they share the row-widening kernel: whoever lands the second should say so and count it against the first.

### V06 Facts for the compiler

| id | site | mechanism and arithmetic | est. | gate |
|---|---|---|---|---|
| v06a | `mobiledet.rs:824` flood fill | per text pixel a division, a remainder, and nine neighbours each with four range tests, a multiply and a checked load: about 100 Ir. A mask with a one-pixel border needs eight fixed offsets and no range tests: about 35. 0.25 to 0.35 M pixels | 18 to 22 M, 12 to 15 % `post` | bit (same component sets; the hull sorts, so pop order does not matter) |
| v06b | `image.rs:19` `to_gray_f32` | three checked indices per pixel stop vectorising. `chunks_exact(3)`. 0.5 M pixels x about 8 | 3 to 4 M, 1 % `pre`, 0.1 % `ocr` | bit |
| v06c | `craft.rs:256` `upsample_bilinear` | five checked indices per output, about 0.8 M outputs over three calls; row slices of known length, and read the storage instead of `to_vec1` | 8 to 12 M, 0.4 % `craft` | bit |

### V07 Frame economics

| id | site | mechanism and arithmetic | est. | gate |
|---|---|---|---|---|
| v07a | `boxes.rs:166` `line_bbox` | called twice per comparison in every `sort_by_key` and three times per line in the scans, always on one-box lines here. A one-box early return kept inline, the fold out of line. 15 to 30 K calls x 15 to 25 Ir | 0.3 to 0.6 M, 0.2 to 0.4 % `post` | bit |
| v07b | `mobiledet.rs:826`, `:836` | `push` carries a capacity test and a growth arm per pixel, twice. Reserve once, write by index, growth cold. 0.3 M pixels x 6 to 8 | 2 M, 1.3 % `post` | bit |
| v07c | `conv3x3.rs:151` | the tile body is generic over `co_n` through `iter_mut().take(co_n)`. A full four-channel body, the remainder cold. Worth it only if the listing shows accumulators in memory | 0 to 10 % of the kernel: **read the assembly first** | bit |

Thin otherwise: the model code is a handful of large functions called tens of times.

### V08 Vector width and kernel reach

| id | site | mechanism and arithmetic | est. | gate |
|---|---|---|---|---|
| v08a | `dwconv.rs:88` stride 2 | the kernel's vector arm covers stride 1 only. The four stride-2 blocks walk 26 M taps at about 8 Ir. Deinterleave into lanes, same fused step in the same order | 190 M, 11 % `det` | bit |
| v08b | `mobiledet.rs:254` `RepEpilogue` | built for SSE2: 4.5 Ir an element, 1.5 with an AVX2 twin and no contraction. 30.5 M elements | 85 to 90 M, 5 to 6 % `det` | bit |
| v08c | `mobiledet.rs:408` stem | 3x3 stride 2, 3 to 16 channels, goes to candle: a scalar layout copy (2.4 M x 8) and a scalar tap copy, about 370 Ir per output position. No kernel here covers stride 2 | 70 to 75 M, 4.5 % `det` | bit if the fused order is candle's, else close: `det` oracle |
| v08d | `svtr.rs:185` `Epilogue` | as v08b, 2 to 3 M elements a line | 7 to 9 M a line, 5 % `rec` | bit |
| v08e | `svtr.rs:295` (1,3) head convs and stem | padded by two tensor ops, then candle's tap copy. 173 K + 100 K taps x 8 + copies | 1.5 to 2.5 M a line, 1 to 1.5 % `rec` | bit if three shifted matmul inputs keep the order; else close with little room |
| v08f | `conv3x3.rs:116` for 96 to 24 | 2.4 G multiply-adds, the largest item in `det` (about 550 M Ir). Winograd F(2x2,3x3) cuts them 2.25x; the output side is only 24 channels, so transforms weigh more than in diana | 100 to 200 M, 6 to 12 % `det`; also `craft` | close: `tests/oracles.rs` |

### V09 Reductions

| id | site | mechanism and arithmetic | est. | gate |
|---|---|---|---|---|
| v09a | `mobiledet.rs:581` `min_area_rect` | four running minima and maxima over the hull, for each hull edge. About 30 x 30 points x 14 Ir x 300 components. Min and max do not care about order | 2.5 to 3 M, 2 % `post` | bit |
| v09b | `svtr.rs:485` SE mean over height, `crnn.rs:235` | candle's reduce over a middle axis does two divisions per element (8 to 12 Ir). Add whole rows instead, in the same order. 173 K elements a line | 1.5 M a line, 1 % `rec` | bit |
| v09c | `mobiledet.rs:671` `box_score_fast` | a checked load, a widening and an f64 add chained per pixel, about 5 Ir. Four f64 lanes. 0.25 to 0.35 M pixels | 1 M, 0.7 % `post` | close: `tests/oracles.rs` scores, threshold 0.6 |
| v09d | `svtr.rs:374` `ln` | mean and variance as six tensor passes, five calls, 24 K elements a line x about 25 | 0.4 M a line, 0.3 % `rec` | keep candle's summation order for bit; close has little room |

### V10 Transcendentals

| id | site | mechanism and arithmetic | est. | gate |
|---|---|---|---|---|
| v10a | `svtr.rs:526` head softmax | five passes and a libm `exp` per class: 735 K elements a line x about 40 Ir. `ffai_core::fastmath::exp_sub_sum_inplace` exists and is not reached | 27 to 30 M a line, 18 to 20 % `rec` and about that of `ocr` | close: SVTR oracle on the probabilities; argmax and reject thresholds must not move |
| v10b | `mobiledet.rs:449` | libm `sigmoid` on every map pixel, 824 K x about 30 | 22 M, 1.4 % `det` | close: det oracle; compare the masks at 0.3 exactly |
| v10c | candle's `LSTM::step` in `crnn.rs` | 1,280 libm calls a step and direction x 25 to 30 | 4 to 6 M a line; 0.2 % `craft`, several % `live` | close: CRNN oracle. Same loop as v03b: count the dispatch and the function apart |
| v10d | `svtr.rs:135` `swish`, `:439` attention softmax | libm in six swishes (50 K elements) and two 8 x 40 x 40 softmaxes (26 K) | 2 M a line, 1.4 % `rec` | close, upstream of the oracle's tight spot: check the margin first |

### V11 Number conversions

| id | site | mechanism and arithmetic | est. | gate |
|---|---|---|---|---|
| v11a | `image.rs:108` taps | four scalar `u8 -> f32` per sample, 8 to 10 Ir. With v04a's table, widen in lanes | 40 to 60 M, 15 % `pre`; 0.4 % `ocr` | bit |
| v11b | `live.rs:235` `decimated_gray` | a format match, three conversions and a `push` per sampled pixel. One loop per format | 2 to 3 M a frame, on every frame; 1 to 3 % `live` | bit |
| v11c | `image.rs:756`, `svtr.rs:594` normalise | two divisions per sample. Reciprocals change bits, so keep the divisions and widen the loop | 1 % `pre` | bit |

### V12 Zero hero

| id | site | mechanism and arithmetic | est. | gate |
|---|---|---|---|---|
| v12a | `mobiledet.rs:815` start scan | 85 % of the mask is false and is tested byte by byte: 2.1 M x 3 Ir. Skip whole words of zeros | 5 to 6 M, 4 % `post` | bit |
| v12b | `mobiledet.rs:265`, `:268` `v * 1.0`, `+ 0.0` | two operations of about 18 per vector. In the detector `t * sixth` is never negative zero, so both go. In SVTR (`:193`, `:196`) the `+ 0.0` can turn -0.0 into +0.0 and matters if a shift is zero: keep it, or prove it | 8 to 15 M, 0.5 to 0.9 % `det`; halves after v08b | bit |
| v12c | `svtr.rs:526` with `:755` | the probability is read only at the first frame of an emission. For blank and repeated frames (about 60 %) the softmax is not needed; argmax comes from the logits | 60 % of what v10a leaves; `ocr` only | bit except rounding ties at the maximum: define first index of the largest probability |
| v12d | `conv3x3.rs:142` | two padded columns per row are computed and thrown away: 2 of w + 2 | 0.4 % `det`, 2 to 4 % `craft` (w = 18 to 288), less the row-end handling it adds | bit |

### V13 Phantom work

| id | site | mechanism and arithmetic | est. | gate |
|---|---|---|---|---|
| v13a | `boxes.rs:1440` `best_gap` | `let _ = median_width(lines)`: allocates, folds and sorts, and the result is dropped. Two calls a node, three strategies | 0.4 to 0.7 M, 0.3 to 0.5 % `post` | bit |
| v13b | `engine.rs:955` `content::classify` | read by the PARSeq arm only. Every other page pays 0.2 to 0.8 M checked pairs x about 5 Ir | 1 to 4 M, up to 0.1 % `ocr`: at the bar, count it | bit |
| v13c | `boxes.rs:1010` raster challenger | sorted and scored against an infinite margin; it cannot win | 0.1 M, about 0.1 % `post` | bit |
| v13d | `mobiledet.rs:842` | `pts.clone()` for a function that could take the buffer | 0.6 M, 0.4 % `post`; gone if v15a lands first | bit |

### V14 Loads, tiles and layout

| id | site | mechanism and arithmetic | est. | gate |
|---|---|---|---|---|
| v14a | `boxes.rs:1805` `split_at_white_corridor` | a column-by-column minimum over every line box, one strided checked load at a time: 3 to 4 M pixels x 4 to 5 Ir. Row by row into a column-minimum array | 12 to 16 M, 9 to 11 % `post`; also `ocr` | bit |
| v14b | `conv3x3.rs:153` | weights read through `((co0+i)*c_in+ci)*9+tap`, four computed addresses per tap. Interleave four output channels once per call (20.7 K values), walk one pointer | 30 to 50 M, 2 to 3 % `det`; same in `craft` | bit |
| v14c | `dwconv.rs:84` stride 1 | each tap loads and stores the output row: 144 M taps x 0.41. Hold the output vector across the nine or 25 taps | 30 to 36 M, 2 % `det`; `rec` too | bit (same tap order) |
| v14d | `conv3x3.rs:176` tail | up to 23 positions a call, scalar, every tap bounds-checked. 19 positions x 20.7 K taps x 6 Ir in `det`. A masked or overlapping last tile | 2.4 M, 0.15 % `det`; other page sizes up to four times that | bit only if the tail also fuses: today's tail does NOT, so close |

### V15 Control plane

| id | site | mechanism and arithmetic | est. | gate |
|---|---|---|---|---|
| v15a | `mobiledet.rs:491` `convex_hull` | sorts every pixel of a component with a tuple comparison: 0.3 M points x about 11 levels x 12 Ir. A hull vertex is always the first or last pixel of its row, so 2 points a row are enough | 35 to 45 M, 25 to 30 % `post` | bit (coordinates below 2,900, so the cross products are exact) |
| v15b | `words.rs:58` `Ink::new` | two full sorts for a median and a 98th percentile, and a step-by-7 iterator that visits every pixel. `select_nth_unstable_by` gives the same values | 0.4 to 0.7 M a line, 0.3 to 0.4 % `rec` | bit |
| v15c | `image.rs:338` `crnn_input_patch` | every pixel of the crop sorted for two percentiles | 2 M a line, 1 % `live`; below the bar in `craft` | bit |
| v15d | `boxes.rs:1350`, `:1479`, `:699`, `:99` | the environment is read per node and per box: 300 to 600 reads x about 400 Ir. Read once per page and pass down (tests set these at run time, so not a process-wide cell) | 0.15 to 0.25 M, 0.1 to 0.2 % `post` | bit |
| v15e | `live.rs:317` | a division and a band search per changed pixel. Count changes per row in lanes, then look the row's band up once | 1 to 2 % `live` | bit |
| v15f | `suppress.rs:1188` | `join_fluency` recounts every character's script for both orders of the same lines | 0.2 M, 0.15 % `post` if the probe fires on the fixture: check the call count | bit |

## Order of work

1. `det`: v08a, v02a, v08b, v08c, v05c, v02b. All bit-identical in design, together about a third of the mode.
2. `rec` and `ocr`: v10a, v05a, v08d. Then v12c, whose value depends on what v10a leaves.
3. `post`: v15a, v06a, v14a, v12a. Together over half the mode.
4. `pre`: v04a, v05d, v11a, v02c, in that order. Each shrinks the next: count in sequence.
5. The kernel itself: v02d, v14b, then v08f as a throwaway probe on one layer.

## Where two wins look hard

- **V03**: the large passes are already fused, so the rest is small. v03a is at the bar and v03b mainly shows in `live`.
- **V07**: two real candidates, both in `post`. Nothing on the model side.
- **V13**: v13a is sound; the second win has to come from v13b or v13c, both near 0.1 %.
- **V11**: v11a shares its loop with v04a. Land the table first, then count the widening alone.
- **V01**: real only where the allocator reuses memory.

## Bugs found while reading (each its own `fix` commit, after the wins of its round)

- `engine.rs:955`: classification computed and unused outside the PARSeq arm (v13b).
- `boxes.rs:1440`: discarded `median_width` (v13a).
- `conv3x3.rs:186`: the tail multiplies then adds while the tiles fuse, so an output's rounding depends on where it
  falls against a multiple of 24.
- `image.rs:15`: `width * height` in `u32` overflows (wraps in release) before widening.
- `crnn.rs:220`: clocks and counters run with profiling off, against what `profile.rs` promises.
- Stale or misplaced comments: `boxes.rs:999` (v2 selection is the default), `boxes.rs:1632` and the merge comment near
  `engine.rs:1041` (word merge is on by default), `boxes.rs:1543` to `:1608` (the text of `split_at_white_corridor`
  and of `split_vertical_columns` sits on `merge_word_fragments`),
  `suppress.rs:1149` (`join_fluency`'s text sits on `is_cjk`), the `mobiledet_input` text on `DET_MAX_SHORT`.
- Citations of files that do not exist: `mobiledet.rs:40`, `craft.rs:18` and the head of `crnn.rs` name oracle tests now
  in `tests/oracles.rs`; `conv3x3.rs:211` and `:410` cite the wasm plan under `docs/plans`, now in `docs/finished`.

## Round 1: built

One commit each, in this order, on top of the instrument. Every row type-checks (library, tests and examples on
x86-64; the library up to v11a on aarch64). The counts are in "Results".

| vein | label | what | status |
|---|---|---|---|
| V08 | v08a | stride-2 depthwise rows take a vector kernel (de-interleaving loads) | counted |
| V02 | v02a | the transposed convolutions' weight matrix laid out at load, and the interleave of their output written directly (v04d folded in) | counted |
| V15 | v15a | a blob's hull is built from its row ends instead of every pixel; the skew estimate shares them | counted |
| V04 | v04a | the `u8` bilinear resize finds each column's samples once | counted |
| V02 | v02f | im2col and output copies by row for CRAFT's odd-shaped convolutions and the CRNN's last (`FFAI_IM2COL=0` restores candle) | counted |
| V09 | v09e | max pooling by whole rows, in CRAFT and the CRNN | counted |
| V14 | v14a | the white-corridor test reads its box by row, not by column | counted |
| V06 | v06a | a framed mask, so the flood fill needs no range tests, and neighbours are read a word at a time | counted |
| V05 | v05c | the neck's upsample and add in one pass | counted |
| V13 | v13a | the unused median width is no longer sorted for | counted |
| V12 | v12a | the search for the next blob skips 32 blank cells at a time | counted |
| V01 | v01a | both epilogues write into uninitialised buffers | counted |
| V11 | v11a | a resize widens each source row once, in lanes, and keeps the row it will need again | counted |
| V07 | v07a | the bounding box of a one-box line is the box | counted |
| V03 | v03a | the SVTR graph is resolved once per model, not once per crop | counted |
| V10 | v10a | the SVTR head's softmax is one in-place pass per row. **Float-close**: `examples/svtr_oracle.rs`, 8.857e-5 of a 1e-4 bar when last recorded, must be run on this commit. Last in the chain because it is the only one that moves bits | counted |

Every vein has one candidate in this round, V02 has two.

Left out on review: v01d, v02e, v10d, v12d, v13d. v04d is part of v02a. v13b is a fix below, not a win.

Fixes after the wins, each its own commit: `to_gray_f32` takes its pixel count in 64 bits and refuses a buffer shorter
than the size claims; the content class is measured only for the PARSeq arm; the CRNN's clocks run only when profiling;
`force_scalar` exists only where it is called; the misplaced and stale comments and the four dead citations listed
above. Still open: `conv3x3`'s scalar tail multiplies then adds while its tiles fuse. Fixing it moves output bits, so
it belongs with v14d and its oracles.

## Round 2: built

On top of round 1's tip, one commit each, in this order. The counts are in "Results". Round 1 had not been counted when these were chosen, so they were chosen from the
source and not from a census. Every estimate above that a commit below rests on is still an estimate.

Repairs after review, before the wins:

| label | what |
|---|---|
| v10a-fix | the softmax test compares with an exact f64 softmax on fixed inputs; its old bar was one the kernel could miss on a random draw. The kernel is unchanged |
| v05c-fix | the upsample-and-add refuses rows that do not pair up, instead of leaving a tail unwritten |
| v03a-fix | the recogniser's graph is resolved before the lines fan out, so parallel lines do not each fetch the weights |

Fixes: a buffer shorter than the image's size is an error in `recognize`, whichever engine (before the wins), and in a
live session (after them); the other public entries followed with the repairs after round 2, below. `tests/oracles.rs` fails when `FFAI_FIXTURES` is set and a fixture is missing.

| vein | label | what | gate |
|---|---|---|---|
| V08 | v08b | the detector's and the recogniser's activation passes compiled for eight lanes (v08d is the same idea and is in it) | bit |
| V05 | v05d | a grey page is resized once, not once per channel | bit |
| V05 | v05a | a step's class and its probability from one walk in lanes, in both recognisers | bit |
| V14 | v14c | a stride-1 depthwise row is held in registers over all its taps | bit |
| V09 | v09b | the mean over the height adds whole rows | bit |
| V06 | v06b | grey conversion by chunks of one pixel | bit |
| none | v11b | the live change gate reads its samples by row, one loop per format. Built as V11, **not credited**: see the rulings below | bit |
| V15 | v15b | order statistics are selected, not sorted for: the ink mask and the CRNN crop's contrast (v15c is the same idea and is in it) | bit |
| V01 | v01b | the 3x3 and depthwise outputs written once, zeros only in the 3x3's border (v01c is in it) | bit |
| V06 | v07c | the 3x3 tile's channel count is a constant. Built as V07, refiled: see the rulings below | bit |
| V02 | v02d | a 3x3 tile inside one image row is stored straight to it | bit |
| V04 | v04c | the bicubic resize's column table. Kin to v04a: see the rulings below | bit |
| V03 | v03b | the CRNN's LSTM stepped on slices, with the same two products | bit |
| V13 | v12c | the softmax only for the steps that emit. Shows in `ocr` alone: `rec` calls the public `forward` | bit |
| V12 | v12e | the 3x3 tile skips input rows that are all zero, for layers with 64 or more output channels | bit |
| V14 | v14e | 3x3 filters re-laid for candle's matmul by 8x8 transposes | bit |
| V10 | v10b | the text map's sigmoid in lanes. **Float-close**: 7.8e-7 of the exact value at worst in an emulation, against the detector oracle's 5e-3 | close |

### Coverage

| vein | round 1 | round 2 | on the chain |
|---|---|---|---:|
| V01 | v01a | v01b | 2 |
| V02 | v02a, v02f | v02d | 3 |
| V03 | v03a | v03b | 2 |
| V04 | v04a | v04c | 2 |
| V05 | v05c | v05d, v05a | 3 |
| V06 | v06a | v06b, v07c | 3 |
| V07 | v07a | none | 1 |
| V08 | v08a | v08b | 2 |
| V09 | v09e | v09b | 2 |
| V10 | v10a | v10b | 2 |
| V11 | v11a | none | 1 |
| V12 | v12a | v12e | 2 |
| V13 | v13a | v12c | 2 |
| V14 | v14a | v14c, v14e | 3 |
| V15 | v15a | v15b | 2 |

Where a win is least sure:

- **v01b** pays only for the clears the allocator does not get for free. It is not the refuted scratch buffer: the block
  still comes from the allocator on every call, so there is no stale border to clear.
- **v07c** may be nothing, if the compiler had already unrolled the channel loop. v02d and v12e
  are written on top of it, so it stays in the code either way; it is only not a win.
- **v04c**, **v03b** and half of **v15b** are CRNN preprocessing and sequence work. `live` is the mode to judge them on.
- **v12e** rests on a probe of the CRNN fixture line: 16 to 25 % of the row windows are zero in five of the six 3x3
  layers, 1 % in the first. The first layer has 32 outputs and keeps the plain walk, as do all of the detector's.

Left out: v12b (one addition of about twelve operations, and in the recogniser it can turn a negative zero); v14b (after
v07c the compiler should walk four weight pointers by itself: look at the listing before interleaving them).

Next, by size: v08c, the detector's stride-2 stem through the row-wise im2col; v14d, the 3x3's scalar tail, which moves
bits and so needs the oracles.

Every row type-checks on its own: library, tests and examples on x86-64, the library on aarch64 and wasm32. The new AVX2
kernels fall back to a portable loop on both, except `conv3x3`, which has its own wasm32 twin.

### Review of round 2: rulings

An independent reviewer read every commit of round 2. It was written before the counts; "sound" below means by reading and by emulation. The commits keep the vein they were built under in their messages;
this page decides what they count for.

- **v11b is not a V11 win.** The frames `live` measures are 8-bit grey, and each sample still gets its one scalar
  conversion. What the commit removes is a computed offset, a repeated format match, checked indices and `Vec::push`:
  V06's mechanism, and the same idea as v06b in the sibling grey conversion. The code stays; it is credited to no vein
  and is not a second V06 idea. V11 has v11a only.
- **v07c belongs to V06.** It takes a loop test per tap out of the tile by making the count a constant. That is a fact
  given to the compiler, not a prologue, a cold arm or a call. V07 has v07a only.
- **v04a and v04c are kin**: both lift per-column work out of the row loop of a resize. They count as two because they
  are different functions, shown by different modes, and neither was split off the other: v04c removes four cubic
  evaluations and sixteen clamps a pixel that v04a never touched.
- **v01a and v01b** are two, narrowly. The uninitialised outputs of v01b are v01a's idea in other kernels; writing zeros
  only in the padding's border is new. v01b has to clear the bar on its own count.
- v01b, v02d, v07c and v12e share a kernel and are four mechanisms. Each is read against its direct parent.
- **v02f and v14e** are two. v14e replaces a weight-by-weight loop that v02f wrote, but candle walked the weights the
  same way before, so it does not undo its own regression.
- Two each, or three, with nothing shared: v10a and v10b, v09e and v09b; v10a, v12c and v05a; v05c, v05d and v05a. v12c
  stays in V13.
- **v12e and v14c are bit-identical for finite weights, up to the sign of a zero.** A skipped `w * 0` would have made a
  NaN of an infinite or NaN weight, and can leave a -0.0 where the full sum ends at +0.0. Neither can be expected from
  the shipped weights.

### Repairs after round 2

| for | what | code changed |
|---|---|---|
| v12c | a decode test that fails without the margin in `pick_steps`: two logits one `f32` apart behind a step of the larger one's class. The old test's peaks were too large for the softmax to tie them | test only |
| short buffer | `detect_orientation`, the formula, table and layout models, `mobiledet_input`, `craft_input_color` and `svtr_input` refuse a buffer shorter than the image's size, each with a test that needs no weights | yes, one comparison a call |
| v12e, v14c | the comments on skipped zeros name their conditions, and the older depthwise comments name the paths they describe | comments |
| v06b | a test's comment back on its test | comments |

These can still panic on a short buffer, because their signatures have no error to return: `rotate`, `decimate`, `straighten`,
`remove_horizontal_rules`, `checkbox::find`, `content::flatness` and `content::classify`. Inside the crate every caller
of the first four and of `classify` has been through a check; whoever calls them directly has to hold the size
themselves, for instance with `image::checked_pixels`.

`red-r3` is a branch with the margin and the new checks taken out: its seven named tests must fail there. The lint job of
round 2 covered the library alone, where the workflow lints this crate with `--all-targets`; `clippy-all-r3` runs what
the workflow runs, so only that one speaks for the tests and examples.

Open: `tests/production.rs` and `tests/from_bytes.rs` still skip and pass when weights or images are missing, also with
`FFAI_FIXTURES` set.

Wanted for 30 of 30: a second win for V07 (v07b in the map is the open candidate) and one for V11. Neither is claimed
until it is built and counted.
