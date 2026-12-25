# Diana: the 15-vein map

Scout map for the instruction-count campaign. Nothing here is counted yet: every saving is an
**estimate**, from reading the shipping path and from the last recorded census
(`diana-ir-veins.md`: detect 702,792,245 Ir, track 16,148,683 Ir). A candidate becomes a win only when it is
applied alone and counted against its parent with the anchors unmoved. Depth, live and the other new modes have
never been counted, so their shares rest on arithmetic alone until the first baseline is read.

<!-- results -->
## Results

Instructions counted with callgrind on GitHub's runners, one thread, each commit against the counted commit before it on
the same machine. A win saves at least 0.1 % and 20,000 instructions on one public operation, makes no other more than 0.02 % worse and
leaves the printed results as they were. A larger rise marked "noise" was counted repeatedly on both sides, and the 95 % interval of the
difference reaches zero; other rises beside a win are explained in the notes. The commits are those of the branch before it was merged as one. These are instruction counts, not times.

| id | vein | commit | largest saving | largest loss | verdict |
|---|---|---|---|---|---|
| v14a | V14 | b667167 add whole rows in the depth head's transposed convolution | `depth` −1,677,804,437 (−38.55 %) | none above 0.02 % | win |
| v13a | V13 | 29efdc9 compute the tracker's gate only for matched pairs | `track04` −3,324,485 (−8.59 %) | none above 0.02 % | win |
| v12c | V12 | 0aaeb12 skip the letterbox row that is multiplied by zero | `detect_hd` −15,558,063 (−2.52 %) | none above 0.02 % | win |
| v12a | V12 | 325aebf read letterbox rows that need no interpolation | `detect` −13,526,166 (−1.92 %) | none above 0.02 % | win |
| v06c | V06 | 9756175 prove the Winograd transforms' bounds once per plane | `live` −21,991,983 (−2.55 %) | none above 0.02 % | win |
| v08a | V08 | 480c557 AVX2 twin of the Winograd plane transforms | `depth` −59,017,117 (−2.24 %) | none above 0.02 % | win |
| v15c | V15 | a3fadf4 take the first step out of the assignment search | `track04` −4,130,918 (−11.67 %) | none above 0.02 % | win |
| v03c | V03 | dd32937 take the depth logit through the shared 1x1 product | `depth` −31,305,407 (−1.22 %) | none above 0.02 % | win |
| v02a | V02 | ae7c85b last convolution of a block writes its concatenation slot | `detect_hd` −3,655,792 (−0.64 %) | none above 0.02 % | win |
| v07a | V06 | 4f18cd2 one bounds proof per channel in the im2col fill | `live` −4,726,949 (−0.57 %) | none above 0.02 % | win |
| v05c | V05 | 1b6f2b6 split a plane's even and odd columns in one walk | `detect_hd` −4,248,672 (−0.75 %) | none above 0.02 % | win |
| v10a | V10 | 006d1fe AVX2 exponentials for the attention softmax | `detect` −4,042,158 (−0.62 %) | none above 0.02 % | win |
| v11b | V04 | ea0d836 convert each source column of the depth resize once | `depth_full` −68,827,903 (−3.07 %) | none above 0.02 % | win |
| v04a | V04 | b0a37c8 one column table for the depth head's upsample | `depth` −31,557,097 (−1.25 %) | none above 0.02 % | win |
| v01b | V01 | 4d82f47 no zero fill under the attention products | `detect` −1,556,564 (−0.24 %) | none above 0.02 % | win |
| v09a | V09 | 9de96ca packed maximum over the class scores | `detect_hd` −1,453,277 (−0.26 %) | none above 0.02 % | win |
| v02a-fix |  | 9a1cac1 v02a the 1x1 needs its input in storage of its own | `detect` −4,560 (−0.00 %) | none above 0.02 % | not a candidate |
| v12a-fix |  | 89a47fb v12a compare the serial letterbox rows with the formula too | `detect_s` −50,750 (−0.00 %) | none above 0.02 % | not a candidate |
| v08c | V08 | 141a17e transposed convolution in register tiles | `depth` −354,311,736 (−14.21 %) | none above 0.02 % | win |
| v08b | V08 | 63445f5 count changed pixels 32 at a time | `live` −138,004,719 (−17.17 %) | none above 0.02 % | win |
| v05a | V05 | b3f6629 the depth upsample interpolates a source row once | `depth` −18,417,400 (−0.86 %) | none above 0.02 % | win |
| v01a | V01 | 9e1c0ea no zero fill under the softmax and the depth upsamples | `depth` −16,164,349 (−0.76 %) | none above 0.02 % | win |
| v02b | V02 | 3d19ac3 decode the head's levels where they lie | `detect` −1,449,756 (−0.22 %) | none above 0.02 % | win |
| v10b | V10 | dacf942 the exponent bias rides on the rounding constant | `detect_hd` −1,300,244 (−0.24 %) | none above 0.02 % | win |
| v14c | V14 | db4bd1b a Winograd tile block stays in registers through both passes | `live` −10,288,018 (−1.56 %) | none above 0.02 % | win |
| v07c | V07 | 40697e6 split a plane in one call instead of one call per row | `live` −888,941 (−0.14 %) | none above 0.02 % | win |
| v11a | V11 | e390eac letterbox bytes become floats eight at a time | `detect` −2,116,479 (−0.33 %) | none above 0.02 % | win |
| v09b | V09 | 1175a9a the maximum of a softmax row in lanes | `live` −784,759 (−0.12 %) | none above 0.02 % | win |
| v03b | V03 | 930c04b the tracker sizes its lists from what it already knows | `track04` −3,676,193 (−11.76 %) | none above 0.02 % | win |
| v15b | V15 | 2842d1e drop the matched tracks from the open list in one pass | `track04` −389,587 (−1.41 %) | none above 0.02 % | win |
| v13b | V13 | 1ff8d85 no copies of lists that nobody reads again | `track04` −572,694 (−2.11 %) | none above 0.02 % | win |
| v12d | V12 | 2cc7aea no overlap is computed for a pair the class rule masks | `track` −143,821 (−1.04 %) | `track04` +470,762 (+1.77 %) | gain on one mode, loss on another |
| v07b | V07 | e970074 the match update is compiled into its loops | `detect` −52,146 (−0.01 %) | `track04` +155,366 (+0.57 %) | no gain, some modes worse |
| fixforbid |  | ee364a2 a forbidden pair no longer drowns the costs of the others | `track` −369,174 (−2.67 %) | `track04` +414,768 (+1.52 %) | not a candidate |
| fixforbid-fix |  | 4e9eb82 fixforbid a forbidden pair is a mark, not a number | `detect_s` −65,406 (−0.00 %) | `track04` +1,575,864 (+5.70 %) | not a candidate |
| v07b-out |  | 1300398 the match update is a call again | `track04` −211,450 (−0.72 %) | none above 0.02 % | not a candidate |
| v12d-out |  | eb33108 the overlaps and the class rule are two walks again | `track04` −568,881 (−1.96 %) | `track` +73,056 (+0.52 %) | not a candidate |
| v12e | V12 | e0d9f61 the class rule marks a row of costs in lanes | `track04` −531,989 (−1.87 %) | none above 0.02 % | win |
| fixforbid-fix2 |  | ca4f9e9 fixforbid a forbidden pair is priced by one minimum | `track04` −997,177 (−3.57 %) | none above 0.02 % | not a candidate |

Notes:

- **v14c**: Timed on four machines, three of them with an 8-way 32 KB cache: whole operations take 0.6 to 2.3 % less time on one core. The inverse step alone is slower at two of three sizes on the small cache.
- **v07c**: Judged on the memory fills it removed alone, as the review asked: 0.14% of a detection.

Counted as one idea: v12c and v12a.

With at most two wins a vein, 28 count towards 30.
<!-- /results -->

## Modes

| mode | operation | expected Ir |
|---|---|---|
| `detect` | n tier, 640x425 photo (canvas 640x448), scale exactly 1 | 0.70 G (old census) |
| `detect_s` | the same photo, s tier | about 2.5 G |
| `detect_hd` | n tier, a crowded 1920x1080 frame, 3:1 downscale | about 0.6 G |
| `depth` | n depth tier, raw stride-4 map | about 2.2 G |
| `depth_full` | n depth tier, 1920x1080, map resized to the source | about 2.0 G |
| `live` | `LiveSession` over 30 frames of a static clip, change gate on | about 0.8 G |
| `track` | ByteTrack over 600 frames, about 10 boxes a frame | 16 M (old census) |
| `track04` | ByteTrack over 1,050 crowded frames, about 14 boxes a frame | 30 to 60 M |

## Facts the estimates use

- In the old detect census the GEMM microkernels are 72 %. They belong to a dependency; how we call them is in reach.
- `memset` and `memcpy` above a few KB are counted per BYTE (`rep stosb` / `rep movsb`): the softmax output is
  1,254,400 bytes and its `calloc` reads 1,255,121 Ir. Such savings are real copies, but the count overstates their time.
- Very large `vec![0; n]` buffers come straight from the kernel and cost no `memset`: the letterbox's 3.3 MB `hbuf` reads 0.
- `gemm` packs the pixel operand when a call has more than 48 output channels (5.8 M Ir) and the weights above 2,048 pixels (0.4 M).

## Candidates

Gate: **bit** = bit-identical, anchors must not move. **close** = needs the named oracle.

### V01 Zero-fill then overwrite
| id | site | mechanism | evidence | mode, estimate | gate |
|---|---|---|---|---|---|
| v01a | `softmax.rs:softmax_last` | `vec![0; n]` output, then every element written | census edge softmax -> calloc 1,255,121 | detect -1.25 M (0.18 %) | bit |
| v01b | `blocks.rs:forward_inner_res` (662, 680) | candle's `matmul` zero-fills the output that `gemm` then writes with `read_dst = false` | census edge candle MatMul -> calloc 1,542,542 | detect -1.5 M (0.22 %) | bit |
| v01c | `track/assign.rs:forbid_cross_class_flat` (93) | cost computed for cross-class cells, then overwritten by a second walk; test the class first | about 70 k cells x 2 matrices x 6 Ir, plus the IoU of the masked cells | track -0.5 to -0.8 M (3 to 5 %) | bit |

### V02 Copies and layout passes
| id | site | mechanism | evidence | mode, estimate | gate |
|---|---|---|---|---|---|
| v02a | `blocks.rs` C3k / C3k2, `cpuop.rs:write_block` | inner output built in its own tensor, then copied into the concat buffer; write it into its slot | census edge WriteBlock -> memcpy 3,208,668 over 13 copies | detect -3.2 M (0.46 %) | bit |
| v02b | `head.rs:concat_levels` (172), `cpuop.rs:cat_last` | three levels joined only so `decode` can read them; decode per level | census edge cat_last -> memcpy 1,555,456 | detect -1.5 M (0.22 %) | bit |
| v02c | `conv3x3.rs:conv3x3_gemm_res` (680) | small-K 3x3 (K of 72 to 144) gathers nine shifted copies for GEMM; read the taps where they lie, as `stem.rs` does | 6.45 M gathered elements x 1.9 Ir | detect -8 to -12 M (1.1 to 1.7 %) | bit while K is under `gemm`'s kc |

v02c touches a refuted idea (direct 3x3 for every shape). What changed: the 4x16 register tile written for the stem since
then, and the restriction to small K. If the kernel costs more per product than GEMM, it is refuted again.

### V03 Per-call allocation and dispatch
| id | site | mechanism | evidence | mode, estimate | gate |
|---|---|---|---|---|---|
| v03a | `track/assign.rs:solve` (242-252) | six vectors allocated per solve, two solves a frame; keep them in the tracker | 1,160 solves x 6 allocations x about 130 Ir | track -0.9 M (5 %) | bit |
| v03b | `track/mod.rs:update` (351-374) | `filter().collect()` grows from empty; reuse index buffers | census: reserve 2,273 calls, 1,118,045 Ir inclusive | track -0.8 to -1.0 M (5 to 6 %) | bit |

Detect is empty here: `malloc`, `free` and friends are about 1.2 M in all (0.17 %), spread over some hundreds of tensors. The largest
single group, the split-row buffer per channel in im2col, is 0.26 M (0.04 %).

### V04 Invariants and tables
| id | site | mechanism | evidence | mode, estimate | gate |
|---|---|---|---|---|---|
| v04a | `depth_ops.rs:bilinear2x_align_corners` (61-65) | column index and weight recomputed per pixel, per row, per plane; one table per call | 1.43 M outputs x about 14 of 30 Ir | depth -20 M (0.9 %) | bit |
| v04b | `track/assign.rs:solve` (236) | the `swapped` test and `i * m` are per-row invariants evaluated per element; choose the row once | about 0.25 M relaxations x 5 Ir | track -0.6 to -1.2 M (4 to 7 %) | bit |
| v04c | `track/assign.rs:iou` (27-28) | both box areas recomputed per overlapping pair | 8 Ir x overlapping pairs; grows with the crowd | track04 -0.2 to -0.5 M (about 1 %) | bit |

### V05 One walk, not several
| id | site | mechanism | evidence | mode, estimate | gate |
|---|---|---|---|---|---|
| v05a | `depth_ops.rs:bilinear2x_align_corners` (66-68) | every source row is lerped horizontally for each output row that reads it, about four times; lerp once, then blend vertically | 1.43 M outputs x about 8 Ir | depth -11 M (0.5 %) | bit |
| v05b | `image.rs:letterbox_with` hfill (195) | the same taps are read once per colour channel; one walk of the row for all three | 1.38 M samples x 14.6 Ir -> about 9 | detect_hd -7 M (1.2 %) | bit |
| v05c | `conv3x3.rs:deinterleave_rows` (933) | two walks of each plane, one for even and one for odd columns | 3.44 M elements x about 0.8 Ir | detect -2.5 M (0.36 %) | bit |
| v05d | `winograd.rs:output_transform` + `epilogue.rs` | bias, SiLU and residual run as a second pass over rows just written | one load and store per eight lanes | detect about -1 M (0.15 %) | bit |

### V06 Facts for the compiler
| id | site | mechanism | evidence | mode, estimate | gate |
|---|---|---|---|---|---|
| v06a | `track/assign.rs:solve` (264-287) | `1..=m` keeps an exhausted flag, and five indexed reads each carry a check; equal-length slices | census: range 0.74 M, index 0.71 M, inside the solver | track -1.2 M (7 %) | bit |
| v06b | `live.rs:changed_fraction` | two checked, multiplied indices per pixel; `chunks_exact` | 274 k pixels x 29 frames x about 4 Ir | live -30 M (about 4 %) | bit |
| v06c | `winograd.rs` (155, 238) | about 36 slices cut and checked per tile row | 36 x 6 Ir against about 640 Ir of work per tile row | detect -3 to -5 M (0.4 to 0.7 %) | bit |

### V07 Frame economics
| id | site | mechanism | evidence | mode, estimate | gate |
|---|---|---|---|---|---|
| v07a | `conv3x3.rs` im2col closure (800-846) | per row: nine range cuts, three length asserts and their panic arms around three short copies | 50.5 k rows x about 107 Ir | detect -3 M (0.4 %) | bit |
| v07b | `track/kalman.rs:predict`, `update`; `track/mod.rs:apply` | small functions with one or two callers, called out of line | about 11 k calls x 14 Ir | track -0.15 M (0.9 %) | bit |

Thin: the hot frames are the GEMM driver's (10.8 M, a dependency), and our kernels are entered once per plane, not per element.

### V08 Vector width and kernel reach
| id | site | mechanism | evidence | mode, estimate | gate |
|---|---|---|---|---|---|
| v08a | `winograd.rs` input and output transforms | baseline SSE2 loops; an AVX2 twin whose last block overlaps, or rows padded to eight lanes | census 46 to 48 M in the transforms | detect -15 to -20 M (2 to 3 %), more in depth | bit |
| v08b | `live.rs:changed_fraction` | scalar compare per pixel; saturating byte differences in lanes | 8 M pixels, 5 Ir -> under 1 after v06b | live -30 M (4 %) | bit |
| v08c | `depth_ops.rs:convtranspose2x` | AVX2 twin of the reordered loop (after v14a) | 73.4 M steps, about 4.5 Ir -> about 2.3 | depth -160 M (about 7 %) | bit, no FMA |

v08a touches refuted 1g (AVX2 compile of the transforms, +2.9 M). That build left a scalar remainder on rows of 10 to 56; the
overlapping last block, which later paid in the depthwise kernel, removes it.

### V09 Reductions
| id | site | mechanism | evidence | mode, estimate | gate |
|---|---|---|---|---|---|
| v09a | `head.rs:decode` (271-277) | per-anchor maximum written as a conditional store, so it stays scalar; a select and an AVX2 twin | 470 k elements x 4 Ir = 1.9 M | detect -1.6 M (0.23 %) | bit |
| v09b | `softmax.rs:softmax_last` | the row maximum is a loop-carried scalar | 313.6 k elements x 3 Ir | detect -0.8 M (0.11 %) | bit |
| v09c | `track/assign.rs:solve` (264-277) | relax plus argmin in lanes, first index winning ties | what v04b and v06a leave of 5.6 M | track -1 M (6 %), more on track04 | bit |

### V10 Transcendentals and float library calls
| id | site | mechanism | evidence | mode, estimate | gate |
|---|---|---|---|---|---|
| v10a | `softmax.rs:softmax_last` | the scalar polynomial `exp`, one element at a time; the same operations in lanes, the sum kept in order | census 4.0 M for 313.6 k elements | detect -3.2 M (0.45 %) | bit |
| v10b | `silu_avx2.rs:silu_ptr_res` | fold the exponent bias into the rounding constant: bias 126 (even, so ties round the same way) with the polynomial scaled by two | one of about 27 instructions, 36 M Ir of SiLU | detect -1.3 M (0.19 %), also depth | bit, dense sweep test |

`fastmath::exp_sub_sum_inplace` already has lanes but fuses and reassociates, so it would move bits: not the first choice for v10a.
Depth's final `exp` is 17,920 elements, about 0.02 %. No third candidate.

### V11 Number conversions
| id | site | mechanism | evidence | mode, estimate | gate |
|---|---|---|---|---|---|
| v11a | `image.rs:letterbox_with` hfill | bytes become floats one table load at a time; widen and divide in lanes | 1.38 M samples, two loads each, after v05b | detect_hd -4 to -6 M (0.7 to 1 %) | bit: packed division rounds the same |
| v11b | `depth_engine.rs:to_source_resolution` | float to integer floor and two range tests per output pixel for a column that never changes; one column table | 2.07 M pixels x about 20 of 25 Ir | depth_full -40 M (about 2 %) | bit |

### V12 Zero hero
| id | site | mechanism | evidence | mode, estimate | gate |
|---|---|---|---|---|---|
| v12a | `image.rs:letterbox_with` | at scale 1 every fraction is 0, so both lerps are `a * 1 + b * 0`; convert the row straight into the canvas | 15.5 M in the two passes for 816 k samples | detect -10 to -13 M (1.4 to 1.8 %), also detect_s, depth | bit |
| v12b | `track/assign.rs:solve` | rows whose every cell is forbidden still run a full augmentation | depends on the share of lone-class tracks | track, about 1 % | bit only if the potentials do not lose bits: see Bugs |

### V13 Phantom work
| id | site | mechanism | evidence | mode, estimate | gate |
|---|---|---|---|---|---|
| v13a | `track/mod.rs:update` (387-392) | the whole gate matrix is built, and only the matched cells are read; compute those on demand | census: 600 builds, 1.41 M Ir inclusive, plus its class walk | track -1.4 to -1.9 M (9 to 12 %) | bit |
| v13b | `track/mod.rs:update` (423, 439, 457) | three lists cloned though the source is never read again | up to 3 allocations and copies a frame | track -0.2 to -0.3 M (1 to 2 %) | bit |
| v13c | `live.rs:process` | the exact changed fraction is computed though only "reached the threshold" is asked; stop there | 274 k to 2 M pixels per moving frame | needs a moving clip; about 0.2 % of such a mode | bit |

### V14 Loads, tiles and layout
| id | site | mechanism | evidence | mode, estimate | gate |
|---|---|---|---|---|---|
| v14a | `depth_ops.rs:convtranspose2x` (111-121) | the innermost loop strides over channels, one checked load per step; make channels the outer loop and add whole rows, same order per element | 128 x 128 x 4,480 = 73.4 M steps, about 11 Ir -> about 4.5 | depth -450 M (about 20 %) | bit |
| v14b | `depth_ops.rs:convtranspose2x` | hold the four sums of eight pixels in registers across all channels (after v08c) | 2.3 Ir a step -> about 1.4 | depth -60 M (about 3 %) | bit |
| v14c | `winograd.rs:input_transform` | sixteen scratch rows are stored after the column pass and loaded by the row pass; do both in registers | 96 -> about 64 instructions per vector of tiles | detect -4 to -7 M (0.6 to 1 %) | bit |

### V15 Control plane
| id | site | mechanism | evidence | mode, estimate | gate |
|---|---|---|---|---|---|
| v15a | `track/mod.rs:update` (456) | second pass solved in full even when no cell is within the 0.5 gate, where the answer is always empty; one test of the matrix | census: 560 second-pass solves, 2.40 M Ir inclusive; the share with nothing admissible is not known | track -0.5 to -1.2 M (3 to 7 %) | bit |
| v15b | `track/mod.rs:update` (429, 463) | `retain` over the whole list per match; mark, then filter once | matches x tracks x about 4 Ir | track04 -0.5 to -0.8 M (1 to 2 %) | bit |

Decode's selection and sort are under 0.1 % of detect.

## Where it looks thin

V03 and V15 live only in the tracker. V07, V10, V11 and V12 have two candidates each, and v07b, v12b are weak. Several tracker candidates
share the solver, so each one shrinks the next: count them in order.

Considered and not proposed:

- Raising `gemm`'s packing limit, or splitting calls below it, would drop up to 5.8 M Ir of packing. The kernel would then read
  hundreds of columns with a stride of several KB, so a loss on the clock is likely.
- The transposed convolution as a GEMM would cost about 50 M instead of about 900 M, but fuses products and moves bits. It is the fallback if v14a
  to v14b fall short: float-close, oracle `tests/depth_oracle.rs`.
- Inlining the im2col row copies: already refuted (2d).

## Bugs found while reading

1. `track/assign.rs`: a forbidden cell costs `f32::MAX / 4`. Once a row is forced onto one, the potentials reach 8.5e37 and lose every ordinary cost, so later rows are
   matched by index order. A replica of the solver on random 2x2 to 5x5 problems returned a worse matching in 0 of 1,382 single-class cases and
   430 of 2,618 cases with two or three classes. The tracker is class-aware by default. The fix moves output, so it goes after the wins.
2. `engine.rs` (404, 321-324): the top `max_detections` are chosen over all classes, and only then is `classes` applied. A request for one class with a small limit can come back
   short or empty. The reference may filter in the same order, so this needs a decision, not only a patch.
3. `conv3x3.rs:conv3x3_gemm_res` (879-888): both early returns drop `res`, so `conv3x3_residual` without an activation omits the residual on shapes that
   do not take Winograd. No caller in the crate does this.
4. `depth_engine.rs:depth` never installs the latency pool that `detect` uses, and which was measured to cut CPU work 3.5 times.
5. `conv3x3.rs` (358, 374, 471) and `winograd.rs` (286): weight caches are process-wide and never evicted, so a dropped engine keeps its weights in memory.
6. Stale text: the `image.rs` header says the rectangular geometry is not implemented (it is the default); `softmax.rs` claims candle's exact bits (the
   default is the polynomial); `winograd.rs` (35) keeps 64-channel convolutions on the GEMM path (the limit is 16); `track/mod.rs` (123, 166) calls `fuse_mode`
   off by default (it is 1); `live.rs` (357) speaks of a delta of 8 (it is 32).
7. `winograd.rs` tolerance test covers 96 channels and more, though the path starts at 16.

## Round 1: built

**Status: counted, see "Results".** Every row type-checks (x86_64; the library also for aarch64 and wasm32). One commit each, in this order; the estimates above still stand as estimates.

| id | vein | what changed | same bits held by the test |
|---|---|---|---|
| v14a | V14 loads and layout | transposed convolution adds whole rows, channels outermost | `rows_match_the_per_pixel_form` |
| v13a | V13 phantom work | the gate is computed for matched pairs only, not as a full matrix | `gate_on_demand_matches_the_full_gate_matrix` |
| v12c | V12 zero hero | the letterbox row with weight 0 is neither built nor blended | `letterbox_matches_the_per_pixel_formula` |
| v12a | V12 zero hero | rows without interpolation are read from the source into the canvas | the same test (scale 1, 3:1 and 5:1 sizes) |
| v06c | V06 facts for the compiler | Winograd transforms over pointers, one proof per plane, SSE2 | `transforms_match_scalar` |
| v08a | V08 vector width | the same bodies at eight lanes, and an AVX2 input split, from width 16 up | the same test, both arms |
| v15c | V15 control plane | first step of each solver row is one scan; no scratch unless the column is taken | `first_step_taken_out_matches_the_one_loop_form` |
| v03c | V03 per-call dispatch | the depth logit uses the crate's 1x1 product, not candle's general convolution | `logit_matches_conv2d` |
| v02a | V02 copies and layout passes | the last convolution of an inner block writes its concatenation slot | `slots_match_the_copying_form`, `residual_into_a_slot_matches_the_separate_form` |
| v07a | V07 frame economics | im2col rows from three pointers, lengths checked once a channel | `taps_match_the_checked_form` |
| v05c | V05 one walk, not several | even and odd columns split in one loop | `one_walk_matches_two` |
| v10a | V10 transcendentals | softmax exponentials at eight lanes, the subtraction folded in | `exp_row_avx2_matches_scalar` |
| v11b | V11 number conversions | source columns of the full-size depth map converted once an image | `column_table_matches_per_pixel_mapping` |
| v04a | V04 invariants and tables | column table for the corner-pinned upsample | `bilinear_matches_the_per_pixel_form` |
| v01b | V01 zero fill | attention products into uninitialised memory | `matmul_heads_matches_candle_bit_for_bit` |
| v09a | V09 reductions | per-anchor maximum as a select, and at eight lanes | `class_maxima_match_the_scalar_rule` |

Order matters for the counts: v12a sits on v12c, v08a on v06c, and v02a on both transforms.

After them, no output moved: `conv3x3_residual` keeps its residual without an activation (bug 3 above, with a test), stale text put right (bug 6), and the
Winograd tolerance test starts at 16 channels (bug 7).

Not touched, each needs a decision or moves output: bug 1 (forbidden cost in the solver), bug 2 (class filter after the limit), bug 4 (no latency
pool for depth), bug 5 (weight caches never emptied).

Left for the next round, in the critic's order: v02c, v08c, v08b, v05a, v01a, v02b, v03b, v15a, v15b, v04b, v06a, v03a, v09c, v01c, v13b, v14c, v11a, v10b,
v06d, v02d, v07b, v05b, v09b, v06e, v01d. Dropped by the critic: v04c, v05d, v06b, v12b, v13c, v14b.

## Round 2: built

**Status: counted, see "Results".** No count and no test result existed when this was written, for round 1 or round 2. Every commit type-checks (x86_64 with
tests and examples; new kernels also for aarch64 and wasm32). All figures are estimates from reading the code, made without a new census, so the order of the
candidates rests on the old one.

### Repairs after the review of round 1

- The per-pixel letterbox test (v12a) runs the serial arm as well as the shared one.
- `forward_residual_into` (v02a) says that its input needs storage of its own for a 1x1 convolution too.
- v12c and v12a are one mechanism, weights that are zero, and count as **one** V12 win: the sum of the two deltas.
- The mechanism names the vein, so two rows of the round 1 table move: **v07a counts under V06** (lengths checked once, three pointers) and **v11b under V04**
  (a table of columns). The labels in the counting rig stay as they are.
- To see a test fail, the fix of the dropped residual is taken back on a branch of its own with its test kept: `residual_is_never_dropped` has to fail there.

### Built

| id | vein | what changed | estimate | same bits held by the test |
|---|---|---|---|---|
| v08c | V08 vector width | transposed convolution in tiles of 16 columns, eight accumulators in registers (takes v14b in) | depth -200 M | `rows_match_the_per_pixel_form` |
| v08b | V08 vector width | the live gate compares 32 pixels at a time | live -70 M | `changed_pixels_matches_scalar` |
| v05a | V05 one walk, not several | the depth upsample interpolates each source row once | depth -11 M | `bilinear_matches_the_per_pixel_form` |
| v01a | V01 zero fill | softmax and both depth upsamples into uninitialised memory | detect -1.25 M, depth more | the tests of the three kernels |
| v02b | V02 copies and layout passes | the head's levels are decoded where they lie | detect -1.5 M | `decode_levels_matches_the_joined_form` |
| v10b | V10 transcendentals | the exponent bias rides on the rounding constant, in SiLU and softmax | detect -1.3 M, depth more | `is_bit_identical_to_the_scalar_kernel_over_a_dense_sweep`, `exp_row_avx2_matches_scalar` |
| v14c | V14 loads, tiles and layout | both passes of a Winograd tile in registers, no scratch rows | detect -3 M, depth more | `transforms_match_scalar` |
| v07c | V07 frame economics | the input split takes a plane per call, not a row | detect -1 to -2.8 M | `transforms_match_scalar` |
| v11a | V11 number conversions | letterbox bytes to floats eight at a time, neighbours and 3:1 | detect -3 M, detect_hd -2.8 M | `read_bytes_avx2_matches_scalar`, `letterbox_matches_the_per_pixel_formula` |
| v09b | V09 reductions | the row maximum of the softmax in lanes | detect -0.8 M | `row_max_avx2_matches_scalar` |
| v03b | V03 per-call allocation | tracker lists allocated once at their bound | track -0.8 M | the tracker tests, the track anchors |
| v15b | V15 control plane | matched tracks filtered out once, not once per match | track -0.3 M | the tracker tests, the track anchors |
| v13b | V13 phantom work | three list copies a frame that nobody reads again (the first one only since v15b) | track -0.2 M | the tracker tests, the track anchors |
| v12d | V12 zero hero | masked cross-class pairs get no overlap computed (v01c of the map) | track -0.4 M | `gate_on_demand_matches_the_full_gate_matrix` |
| v07b | V07 frame economics | the match update inlined, its never-taken arm cold | track -0.05 M | the tracker tests, the track anchors |

Order matters for the counts: v14c and v07c sit on v06c and v08a, v01a on v08c, v11a on v12a, v13b on v15b.

The tracker has no scalar twin to compare with: v03b, v15b, v13b and v07b rest on the anchors of `track` and `track04` (1,650 frames, every box hashed).

### Vein coverage

"One" means one mechanism on the chain, not one counted win.

| vein | on the chain | note |
|---|---|---|
| V01 | v01b, v01a | |
| V02 | v02a, v02b | |
| V03 | v03c, v03b | |
| V04 | v04a, v11b | |
| V05 | v05c, v05a | |
| V06 | v06c, v07a | |
| V07 | v07c, v07b | v07c only for its memset share, see the review of round 2; v07b is close to the 20,000 Ir floor in `track` |
| V08 | v08a, v08c, v08b | |
| V09 | v09a, v09b | v09b is close to the 0.1 % floor |
| V10 | v10a, v10b | |
| V11 | v11a | **one**, see below |
| V12 | v12c with v12a, v12d | |
| V13 | v13a, v13b | |
| V14 | v14a, v14c | v14c was timed before it was credited, see "Results" |
| V15 | v15c, v15b | |

V11 has no second candidate worth a commit. Letterbox rows with real fractions still convert through the table, but no mode has such a frame (scale 1 and exact 3:1), so a
kernel there could not be counted. The other conversions are a few hundred per image: positions of the surviving anchors, sample rows, source rows of the depth map.

### Fixed after the wins

Bug 1, the forbidden cost: it became `2^20` (a mark since the review below) and the solver's potentials are `f64`. `forbidden_pairs_do_not_spoil_the_rest_of_the_matching` compares small problems of up
to three classes with every possible matching. **This moves the anchors of `track` and `track04`** where classes mix, and costs the solver a conversion per cell. A
second branch takes the fix back and keeps the test.

### Still open

- Bug 2 (class filter after the limit): fixed since, in #98.
- Bug 4 (depth without the latency pool): not visible in the output or in an instruction count of the serial path, and a test needs the depth weights. It wants the clock.
- Bug 5 (weight caches never emptied): they are keyed by tensor, and an engine that goes away does not say which keys were its own. It needs an owner for the caches.
- Not built: v02c, v15a, v04b, v06a, v03a, v09c, v02d, v06d, v06e, v01d, v05b.

## Review of round 2: rulings and repairs

All seven findings hold. This was written before the counts and the timing runs. The repairs type-check on x86_64 with tests and examples; `tests-r3`, `clippy-r3` and
`clippy-all-r3` run at the tip.

### Conditions on a credit (no code changed)

- **v14c is not credited before it is timed.** The inverse now reads twelve planes for every eight tiles where the old form read four. At many model shapes the
  planes lie a multiple of 4,096 bytes apart, so all of them share one L1 set. A simulation of a 32 KB 8-way L1 gives 2.2 to 2.5 times the misses there (6.0 to 13.0
  per eight-lane output step at 32x56x80, 6.3 to 15.9 at 128x28x40), no difference with 48 KB 12-way, and slightly fewer at shapes that do not alias (64x28x40).
  The instruction count sees none of this. Asked for: old inverse against new, at 32x56x80 and 64x48x80, on a core with an 8-way L1. If it loses, the forward half and
  the direct interleave stay, and the inverse forms its column sums plane group by plane group into the small scratch, both output rows in one walk.
- **v07c counts only for its memset calls.** The call per row, its slice checks and its `vzeroupper` came in with v08a; before that the split was a loop inside
  `input_transform`. Taking them out again belongs to v08a. The memset calls for one or two pad cells are older. v07c is a win if the census edge from the split to
  memset, in the count before it (`v14c`), passes 0.1 % of the mode and 20,000 Ir; otherwise V07 has v07b only.
- **v13b, a wrong sentence in its commit message.** The first of the three copies was read: pass 1 indexed the old list while the copy was being shortened. It became
  unnecessary through v15b, which moved the filter behind the loop. The other two were never needed. The change itself is right.
- Pairs that stay two wins: v15b and v13b, v14a and v08c, v01b and v01a, v10a and v10b, v12a and v11a, v13a and v12d, v04a and v05a. v06c, v08a and v14c are three,
  if v14c passes its timing.

### Repairs

| of | what changed | test |
|---|---|---|
| v11a | the byte reader's test builds its input from an inclusive range (`clippy::range_plus_one`; CI lints with `--all-targets`, which `clippy-r2` did not) | none, `clippy-all-r3` looks |
| fixforbid | `FORBIDDEN` is infinity, a mark; any cost that is not finite means "never", and such a pair is never returned | `a_row_without_a_finite_cost_takes_nobodys_match`, `a_forbidden_pair_loses_to_an_ordinary_one_of_any_cost`, and `forbidden_pairs_do_not_spoil_the_rest_of_the_matching` with costs that are not finite and of six sizes |
| v01a, also v08c, v14c, v07c | under `cfg(test)` memory from `uninit_f32` starts as NaN, so an element that a kernel forgets shows; the max-pool uses the same function | every bit-exact test of those kernels |

The two faults of the solver had one cause, so they are one repair. The solver gives a forbidden pair the weight `2 k c` (`k` pairs in a matching, `c` the largest ordinary
cost in size) instead of a fixed number. That is one more walk over the costs per solve, counted as `fixforbid-fix` (+5.70 % on `track04`; `fixforbid-fix2` took 3.57 % off again); it is not a win and is not
set against one. A replica of the solver in Python gave the best matching in 6,000 of 6,000 small problems with several classes, costs that are not finite and
six cost ranges, and the same pairs as the `2^20` form in 1,500 of 1,500 problems like the tracker's, so the anchors of `track` and `track04` should be those of
`fixforbid`. The old solver's wrong answers were also seen in a replica only, not in a failing Rust run.
