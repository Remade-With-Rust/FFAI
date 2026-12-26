# ffai-minerva: the 15-vein instruction map

A scout's map for a campaign on exact instruction counts (callgrind `Ir`), one thread, AVX2 tier.
**Every figure here is arithmetic (elements x calls x instructions read from the source), not a
count.** The first baseline had not been counted when this was written. Before building a
candidate, check its line in the baseline census; where the census disagrees, the census wins.

Line numbers are those of the instrument's commit.

<!-- results -->
## Results

Instructions counted with callgrind on one PC, one thread, each commit against the counted commit before it on
the same machine. A win saves at least 0.1 % and 20,000 instructions on one public operation, makes no other more than 0.02 % worse and
leaves the printed results as they were. A larger rise marked "noise" was counted repeatedly on both sides, and the 95 % interval of the
difference reaches zero; other rises beside a win are explained in the notes. These are instruction counts, not times.

| id | vein | commit | largest saving | largest loss | verdict |
|---|---|---|---|---|---|
| v13a | V13 | 9dd1aec a prefill's last block stops at its keys and values | `prefill` −229,279,766 (−3.17 %) | none above 0.02 % | win |
| v14a | V14 | 03862cf the prompt GEMM's tail tokens share one tile | `prefill` −406,298,528 (−5.80 %) | none above 0.02 % | win |
| v14b | V14 | 5bb4284 the AVX2 GEMV takes four blocks a trip | `decode` −13,444,800 (−0.73 %) | none above 0.02 % | win |
| v11d | V11 | 7b96c60 the GEMV multiplies half the codes at 4 times their value | `decode` −219,606,720 (−12.09 %) | none above 0.02 % | win |
| v06b | V06 | fba74df the top-k scan compares each value with the root's alone | `sample` −24,667,944 (−13.61 %) | none above 0.02 % | win |
| v15a | V15 | b28e755 the top-k scan passes over 32 values at a time | `sample` −142,883,364 (−91.25 %) | none above 0.02 % | win |
| v08c | V08 | 6eac283 the loader's check for code 3 runs in AVX2 | `load` −166,890,374 (−12.17 %) | none above 0.02 % | win |
| v03a | V03 | 7ec5cb7 the merge table forms each merged pair in one buffer | `load` −130,164,002 (−10.80 %) | `tokenize` +898,095 (+0.89 %) | gain on one mode, loss on another |
| v04a | V04 | 2b7c320 a token's chars become bytes through a flat table | `load` −127,696,365 (−11.88 %) | none above 0.02 % | win |
| v04b | V04 | 6b835ff the search for special tokens reads bytes, not chars | `tokenize` −17,927,945 (−17.72 %) | none above 0.02 % | win |
| v11a | V11 | b7960d3 the head's quantiser widens its halves with the f16 twin | `head` −2,453,024,136 (−26.82 %) | none above 0.02 % | win |
| v07a | V07 | 28a1388 the prompt GEMM runs each token tile down all its rows | `prefill` −54,520,208 (−0.83 %) | none above 0.02 % | win |
| v12a | V12 | b5d1c66 the GEMM tile's sums start from values, not from zeros | `tokenize` −38,060 (−0.05 %) | `prefill` +76,515,384 (+1.17 %) | no gain, some modes worse |
| v09a | V09 | 5d8de86 a GEMM tile adds its eight totals up together | `prefill` −119,152,536 (−1.80 %) | `tokenize` +23,175 (+0.03 %), noise | win |
| v05a | V05 | a4c510f the GEMM subtracts the activation sums as it stores | `prefill` −36,415,192 (−0.56 %) | none above 0.02 % | win |
| v02b | V03 | 772e69d the words of a text share one pair of buffers | `tokenize` −7,151,232 (−8.58 %) | none above 0.02 % | win |
| v02b-fix |  | f3cb7a0 v02b is V03's win: the ledger row, and what stays open | none | `tokenize` +115,232 (+0.15 %) | not a candidate |
| v08a | V08 | d21fbe8 a prefill's sums become floats eight rows by eight tokens | `prefill` −301,454,509 (−4.66 %) | none above 0.02 % | win |
| v13b | V09 | a3296c7 a row's scale comes from one integer maximum over its halves | `head` −347,317,248 (−5.19 %) | none above 0.02 % | win |
| v09b | V09 | ac9fb2f the GEMV adds four rows' lanes up together | none | `decode` +1,332,480 (+0.08 %) | no gain, some modes worse |
| v06a | V06 | 4db5643 the head screen's bounds walk slices, not indices | `decode` −6,547,726 (−0.41 %) | none above 0.02 % | win |
| v09d | V09 | 998b661 the head screen's bounds are two vector loops | `chat` −13,699,300 (−0.86 %) | none above 0.02 % | win |
| v12b | V12 | 7b89f78 the screen's product asks once whether its rows have a tail | `load` −1,535 (−0.00 %) | `decode` +10,793,544 (+0.68 %) | no gain, some modes worse |
| v08d | V08 | 2b73a0d the head's quantiser codes eight weights a step | `head` −4,831,403,520 (−76.14 %) | none above 0.02 % | win |
| v15d | V15 | d4fdacb a head file's sampled codes are compared without an early exit | `load` −28,965,824 (−3.50 %) | none above 0.02 % | win |
| v10b | V10 | 5e730df the sampler's exponential rounds without a libm call | `sample` −46,176 (−0.34 %) | none above 0.02 % | win |
| v10a | V10 | a19bec8 the logits' normaliser takes four libm exponentials a step | `logprobs` −23,373,686 (−1.69 %) | none above 0.02 % | win |
| v02a | V02 | 8c5617a a streamed token of whole chars is copied once | `tokenize` −5,011,813 (−6.57 %) | none above 0.02 % | win |
| v02d | V02 | 91de806 the splitter reads the text where it lies | `tokenize` −3,491,635 (−4.90 %) | none above 0.02 % | win |
| v04c | V04 | eee28cf a char's class is asked once, and by comparison for ASCII | none | `tokenize` +1,053,312 (+1.56 %) | no gain, some modes worse |
| v07d | V07 | e36328f the encoder's rare arms leave its hot paths' frames | `tokenize` −568,975 (−0.83 %) | none above 0.02 % | win |
| v05b | V05 | aa055d1 a merge looks up two pairs, not the whole word's | `tokenize` −10,319,832 (−15.13 %) | none above 0.02 % | win |
| v15c | V15 | 24c645f the tokenizer's tables hash with a multiply a word | `tokenize` −23,027,003 (−39.77 %) | none above 0.02 % | win |
| tip-r2 |  | d4076dd the second round of the instruction campaign, queued | `tokenize` −78,416 (−0.22 %) | none above 0.02 % | not a candidate |
| v10a-fix |  | a68b375 v10a each lane of the four exponentials is compared with libm | none | none above 0.02 % | not a candidate |

Counted as one idea: v09a and v09b.

With at most two wins a vein, 24 count towards 30.

### After the campaign: four changes taken out

v12a, v12b, v09b and v04c counted worse, so their code is no longer in the crate; a test size that came with
v12a stays. The whole crate was then counted again on one GitHub runner, one thread, AVX2 tier: the version
before the campaign, the campaign's tip, and the tip without the four. All three print the same results.

| mode | before the campaign | with the four | without them | against before | what taking them out saved |
|---|---|---|---|---|---|
| `prefill` | 7,231,179,344 | 6,210,373,409 | 6,074,856,273 | −15.99 % | −2.18 % |
| `decode` | 1,827,942,971 | 1,589,533,005 | 1,577,113,713 | −13.72 % | −0.78 % |
| `chat` | 1,846,216,297 | 1,592,784,248 | 1,580,364,956 | −14.40 % | −0.78 % |
| `logprobs` | 1,568,702,993 | 1,362,167,561 | 1,361,334,521 | −13.22 % | −0.06 % |
| `load` | 1,380,120,205 | 598,845,668 | 598,845,665 | −56.61 % | 0 |
| `head` | 9,145,207,685 | 1,511,538,935 | 1,511,538,935 | −83.47 % | 0 |
| `tokenize` (median of 10) | 102,325,938 | 36,729,681 | 35,870,865 | −64.94 % | −2.34 % |
| `sample` | 181,278,946 | 13,478,180 | 13,478,180 | −92.56 % | 0 |
<!-- /results -->

## The instrument

`crates/ffai-minerva/examples/ir_minerva.rs`, on the real 2B ternary model. Expected sizes:

| mode | what runs | est. Ir |
|---|---|---:|
| `prefill` | 35 prompt tokens: 4 tiles of 8 and a tail of 3 | 6.3 G |
| `decode` | 4 greedy tokens through the head screen | 1.85 G |
| `chat` | 4 tokens, top 40 through the screen, then a draw (the server's defaults) | 1.9 G |
| `logprobs` | 3 full-head steps, `log_norm`, top 8 | 1.7 G |
| `load` | model, head file, tokenizer, session | 0.7-0.8 G |
| `head` | `HeadQ8::build` | 6.6 G |
| `tokenize` | encode about 2 KB x 64, then a streamed decode | 30-50 M |
| `sample` | 48 draws over real logits | 100 M |

Shapes used below: width 2,560, 30 layers, 128,256 vocabulary rows, 683,520 ternary rows a token,
16.28 M blocks of 128 weights a token, 328 M head elements. The AVX2 GEMV is taken as 20 Ir a
block (326 M a step), the head screen as 4-6 Ir per 16 elements (77-123 M a step).

A win is at least 0.1 % of a mode and 20,000 Ir with identical anchors. "Bits" below means
bit-identical output; nothing on this map needs a tolerance.

## The veins

### V01 Zero-fill (thin)

| id | site | mechanism | evidence | est. |
|---|---|---|---|---|
| v01a | `head.rs:439 intervals` | `[0i64; CHUNK]` is zeroed, then every element is written by the mat-vec | 2,048 B x 501 chunks a step = 1.03 M if the fill is `rep stosb` (counted per byte), 0.03-0.05 M if it is vector stores | decode 0.22 % or nothing: read the `memset` line first |

Otherwise empty. The 14 `vec![0; ..]` of a prefill batch, the session's KV and the codes of
`HeadQ8::build` are large `calloc`s served by fresh pages: no instructions. Reusing the prefill
buffers was already refuted on the clock. A second win here is unlikely.

### V02 Copies

| id | site | mechanism | evidence | est. |
|---|---|---|---|---|
| v02a | `tokenizer.rs:374 StreamDecoder::push` | validates UTF-8, validates again in `from_utf8_lossy`, copies, then drains; with nothing held and a valid token, copy the token's text once | about 150 -> 60 Ir an id | tokenize 1-3 %, by decoded ids |
| v02b | `tokenizer.rs:272 encode_word` | every word is rewritten into a `String` in the GPT-2 alphabet only to be looked up; look up raw bytes, or reuse one buffer | alloc and free ~150 + ~12 a byte, each word | tokenize 10-15 % |
| v02c | `engine.rs:167 bitlinear_batch` | the GEMM writes `[rows, tokens]` integers which a second loop re-reads and scatters | one store and one load of 683,520 i32 a token, ~2-3 Ir each | prefill ~1 %; same loop as v08a, credit one |

### V03 Allocations

| id | site | mechanism | evidence | est. |
|---|---|---|---|---|
| v03a | `tokenizer.rs:97 from_gguf` | `format!("{l}{r}")` per merge | 280,147 x 250-300 Ir = 70-84 M; one reused `String` leaves ~40 each | load ~8-10 % |
| v03b | `tokenizer.rs:423 split_llama3` | the whole text as a `Vec<(usize, char)>`, and a `Vec` of words | 10-15 Ir a char | tokenize ~5 % |
| v03c | `tokenizer.rs:97 from_gguf` | two heap objects a token (`bytes`, the vocabulary key) | 128,256 x ~90 Ir for the `bytes` half = 11.5 M; one arena with offsets | load ~1.5 % (3 % with the keys) |

Too small: the `sums` collect in `bitlinear_batch` (210 a batch).

### V04 Invariants and tables

| id | site | mechanism | evidence | est. |
|---|---|---|---|---|
| v04a | `tokenizer.rs:97 from_gguf` | `HashMap<char, u8>` (SipHash) per char of the vocabulary; the alphabet ends below U+0144, so a flat array | ~0.85 M chars x ~75 = 64 M | load ~8 % |
| v04b | `tokenizer.rs:240 next_special` | `HashSet<char>::contains` per char of text; a 128-bit ASCII map, the set for the rest | ~80 Ir a char | tokenize ~30 % |
| v04c | `tokenizer.rs:395 is_letter`, `:406 is_number` | 2-4 two-level Unicode lookups a char; a 128-entry class table for ASCII | ~20-30 Ir a char -> 3 | tokenize ~8 % |

Below the bar: `rope_table` (~8 k a token); the `f16` table build (~1 M once).

### V05 One walk

| id | site | mechanism | evidence | est. |
|---|---|---|---|---|
| v05a | `simd/x86.rs:701 gemm_avx2` (`*o -= s`, :730; `gemm_vnni` :600, :625) | a second pass over each row's outputs only subtracts the activation sums; subtract in the horizontal sum | 683,520 rows x ~33 Ir = 22 M | prefill 0.36 % |
| v05b | `tokenizer.rs:272 encode_word` | each merge round hashes every pair again; keep the ranks and refresh the two neighbours | n symbols: n^2/2 lookups -> ~3n | tokenize 5-15 % |
| v05c | `tokenizer.rs:97` and `model.rs` load | the GGUF header is parsed once for the model and once for the tokenizer | ~408 k strings stepped over x 12-30 Ir = 5-12 M | load 0.6-1.6 %; needs an added entry point |
| v05d | `head.rs:338 quantise_row` | three passes over a row (widen, max, quantise); widen and max fuse | ~1 load and store an element, 328 M elements | head ~5-10 %; overlaps v13b |

### V06 Facts for the compiler

| id | site | mechanism | evidence | est. |
|---|---|---|---|---|
| v06a | `head.rs:439 intervals` | `scale[r]`, `c[r]`, `sq[r]` checked per row, `keep_lo` tested per row; zip the chunks | ~8 Ir x 128,256 = 1.0 M a step | decode 0.2 % |
| v06b | `engine.rs:1058 better`, `:1072 top_k_ids` | `v[a]`, `v[b]`, `h[0]` checked and reloaded per element; hold the root's value in a local | ~6 x 128,256 = 0.77 M a draw | sample ~35 %, chat 0.16 % |
| v06c | `tokenizer.rs:423 split_llama3` | the `at(i)` closure returns an `Option` per look-ahead | ~5 Ir a char | tokenize 2-3 % |

v06a and v06b are absorbed by v09d and v15a if those land first: take the scalar fact first and
count it alone.

### V07 Frames

| id | site | mechanism | evidence | est. |
|---|---|---|---|---|
| v07a | `simd/x86.rs:641 gemm_tile_avx2`, called from `:701 gemm_avx2` | the tile is entered per (row, tile), building its constants and checking its output slice each time; put the row loop inside the tile | 35 tokens: 683,520 x 7 entries = 4.8 M x up to 20 Ir | prefill up to 1.5 %: needs the census of the entry path |
| v07b | `simd/x86.rs:274 lanes_i64` | not marked `#[inline]`, called twice a screened row | 256,512 calls a step x ~5 | decode ~0.25 % if it is a call today; superseded by v09c |
| v07c | `engine.rs:1072 top_k_ids` | heap fill, scan and sift share one loop, so `h.len() < k` is tested per element; split the fill, outline the sift | 2 x 128,256 = 0.26 M a draw | sample ~12 % |

### V08 Width and reach

| id | site | mechanism | evidence | est. |
|---|---|---|---|---|
| v08a | `engine.rs:167 bitlinear_batch` finish loop | scalar convert, divide, multiply and a transposed scatter; an 8 x 8 AVX2 twin with the same operations | 683,520 x ~10 = 6.8 M a token -> ~2 M | prefill 2.5-4 % |
| v08b | `simd/x86.rs:968 f16_matvec_avx2` | multiply then add; `f16 x f16` is exact in `f32`, so a fused form has the same bits (the aarch64 twin already does this behind an exact-halves check) | 2 of ~11 Ir per 16 elements, 20.5 M trips a step = 41 M | logprobs ~7 %; attention kernels too |
| v08c | `model.rs:438` (`check_codes`) | the scan for the fourth code runs at SSE2 width in the dependency; an AVX2 check in `simd` | 521 MB / 16 x 5.5 = 180 M -> ~70 M | load ~14 % |
| v08d | `head.rs:338 quantise_row` | the error sums run in two `f64` lanes; an AVX2 twin with the same eight lanes in the same order | 10-15 -> ~4 Ir x 328 M | head 30-50 % |

v08b and v08d must keep every stored bit: the head file is checked against this build's rows.

### V09 Reductions

| id | site | mechanism | evidence | est. |
|---|---|---|---|---|
| v09a | `simd/x86.rs:641 gemm_tile_avx2` | eight horizontal sums one by one; a `hadd` tree makes all eight | ~8 -> ~2 Ir a (row, token): 4-5 M a token | prefill ~2-3 % |
| v09b | `simd/x86.rs:225 gemv_avx2` | a horizontal sum a row; reduce four rows together | ~14 -> ~6 x 683,520 = 5 M a step | decode ~1.1 % |
| v09c | `simd/x86.rs:310 i8i16_matvec_avx2` (vnni :334) | `lanes_i64` stores and adds eight `i64` as scalars; widen and add in registers | ~25 -> ~8 x 128,256 = 2.2 M a step | decode ~0.5 % |
| v09d | `head.rs:439 intervals` | the bound and its running maximum are scalar; eight lanes, NaN rows kept | ~25 -> ~4 x 128,256 = 2.7 M a step | decode ~0.6 % |
| v09e | `engine.rs:1002 argmax`, `:1016 log_norm` | scalar folds for the maximum | ~8 x 128,256 = 1.0 M a step | logprobs 0.18 % |

### V10 Transcendentals

| id | site | mechanism | evidence | est. |
|---|---|---|---|---|
| v10a | `engine.rs:1016 log_norm` (and `:1138 top_k`) | `libm::exp` per logit; four `f64` lanes doing libm's own operations, summed in vocabulary order | ~65 -> ~20 x 128,256 = 5.8 M a step | logprobs ~1 % |
| v10b | `sampling.rs:97 weights` | scalar `exp_canon` whose rounding is a libm call on the baseline target | ~70 a draw x 45 = 3 k | sample 0.15 % now, more once v15a lands |
| v10c | `simd/x86.rs:1479 softmax_avx2` | the `n % 8` tail runs the scalar exponential | ~126 k a token at these lengths | prefill ~0.07 %: likely below the bar |

An earlier note says `log_norm` has no SIMD form that keeps libm's bits. That holds for a different
polynomial, not for the same operations in lanes; the oracle is `libm::exp` over all `f32` logits.

### V11 Conversions

| id | site | mechanism | evidence | est. |
|---|---|---|---|---|
| v11a | `head.rs:338 quantise_row` | `f16` to `f32` by a scalar table lookup; `simd::f16_bytes_to_f32` exists | ~5 -> 0.5 Ir x 328 M = 1.5 G (and 5.1 M sampled elements at load) | head ~22 %, load ~3 % |
| v11b | `head.rs:439 intervals` | `i64 -> f64 -> f32` one row at a time; exact in lanes below 2^51 | ~8 -> ~3 x 128,256 = 0.6 M a step | decode ~0.14 % |
| v11c | `head.rs:338 quantise_row` | the code byte is taken out of each lane's float as a scalar; pack 8 or 16 | ~2 x 328 M | head ~8 %, only if apart from v08d |

### V12 Work on zeros

| id | site | mechanism | evidence | est. |
|---|---|---|---|---|
| v12a | `simd/x86.rs:641 gemm_tile_avx2` | each 15-block batch zeroes eight accumulators and adds the first block to them, and the first widened batch is added to zero; start from the first value | 16 Ir per ~10-15 blocks of 76 Ir | prefill ~1.5-2 % |
| v12b | `simd/x86.rs:323` (`i8i16_tail`; vnni :347) | the tail runs per row though 2,560 is a multiple of 16; test once | 10-15 x 128,256 = 1.3-1.9 M a step | decode 0.3-0.4 % |
| v12c | `tokenizer.rs:240 next_special` | text with no special's first character still walks every char; skip by bytes | ~10 Ir a char left after v04b | tokenize ~5 %; count after v04b |

Refuted earlier: skipping zero attention weights. The first `0 + p*v` of the weighted sums must
stay: it turns -0.0 into +0.0.

### V13 Phantom work

| id | site | mechanism | evidence | est. |
|---|---|---|---|---|
| v13a | `engine.rs:635 prefill_batch`, last layer (and `forward` when no logits are wanted) | after a prefill nothing reads `self.x`: the next `forward` starts from its own embedding. In the last layer only K and V are kept, so q, the attention, o, gate, up, down, their norms and the final copy are dead | (1/30) x (1 - 3.28 / 69.5) of the ternary work, plus one layer's attention | prefill ~3.2 % |
| v13b | `head.rs:338 quantise_row` | the finiteness lanes and the float maximum both follow from an integer maximum of the raw `f16` magnitudes | ~1-1.5 Ir x 328 M | head ~5 % |

Below the bar: `ActI16::set`'s split halves, read only by one aarch64 tier (~30 k a step).
v13a's gate: the KV rows and the logits of the next step, against the one-at-a-time path, with and
without an adapter, at batch sizes 1, 8 and 129.

### V14 Tiles and loads

| id | site | mechanism | evidence | est. |
|---|---|---|---|---|
| v14a | `simd/x86.rs:701 gemm_avx2` (vnni :552) | the `m % 8` tail runs one-token tiles, decoding the weights again for each; a 4 / 2 / 1 ladder or an exact tile | 3 x 19 = 57 -> ~35 Ir a block: 22 x 16.28 M = 358 M | prefill ~3-6 % at 35 tokens |
| v14b | `simd/x86.rs:225 gemv_avx2` | every block is widened and carries its own loop step; two blocks a trip, `i16` sums over up to 15 blocks | 20 -> ~17.5 x 16.28 M = 41 M a step | decode ~9 % |
| v14c | `simd/x86.rs:310 i8i16_matvec_avx2` | loop overhead per 16 elements if the compiler did not unroll | 6 -> ~4 x 20.5 M = 41 M a step | decode up to ~9 %: read the census first |
| v14d | `simd/x86.rs:968 f16_matvec_avx2` | a 32-byte load and an extract; two `vcvtph2ps` with memory operands | 2 of ~11 x 20.5 M = 41 M a step | logprobs ~7 % |

`i16` sums alone in the GEMV were tried and counted 20 -> 20. What is new in v14b is the loop
shape; if the unroll alone does not move the block, the earlier refutation stands.

### V15 Control plane

| id | site | mechanism | evidence | est. |
|---|---|---|---|---|
| v15a | `engine.rs:1072 top_k_ids` | the scan compares one element at a time with the heap's root; compare eight and enter the heap on a hit | ~1.9 M -> ~0.15 M a draw | sample ~85-90 %, chat ~0.4 % |
| v15b | `head.rs:499 argmax`, `:536 top_k` | the survivor scan is scalar with a NaN test; compare not-less-than and `movemask` | ~5 x 128,256 = 0.64 M a step | decode ~0.12 % |
| v15c | `tokenizer.rs` maps | SipHash on ~1.25 M map operations at load; a small in-crate hasher | 60-80 Ir saved each | load ~10-12 % |
| v15d | `head.rs:203 open` | the sampled rows' codes are compared byte by byte with an early exit; compare slices | 2,004 x 2,560 x ~4 = 20 M | load ~2.5 % |

v15c: the vocabulary's keys come from the model file and user text only looks them up, but the
merge map must stay sound for a hostile file; say so where the hasher is defined.

## Overlaps: count once

- v02c and v08a; v06a, v09d and v11b; v06b, v07c and v15a; v07b and v09c.
- v04b and v12c; v05d, v11a, v11c, v13b and v08d.
- v14b changes the block that v09b's rows end in: land v14b first, then count v09b.
- v08b and v14d touch the same loop but are separate mechanisms: one commit each.

## Already credited (do not count again)

Quantise and activation sum in one pass; dropped clamp and round; exact fused squares in
`rms_norm`; the 2 x 4 VNNI tile; `i16` sums in the AVX2 GEMM; grouped-query attention; the census
off by default; the paired VNNI GEMV; q, k, v and gate, up joins; the parallel fused finish; the
parallel per-token chain; the shared top-k heap; `log_norm` once a step; grouped adapter updates;
the lazy GGUF parse; the mapped model; the head file. The `int8 x f32` screen's faster load is
credited but is now only the A/B arm: the shipping screen has a 16-bit integer activation, so
work on `i8f_matvec` cannot win a mode.

## Already refuted (do not repeat without a change of form)

Contiguous KV; group-of-four attention on aarch64; a 4-bit screen; an `int8` screen activation;
uneven work splits; grouped decode attention below 1,024 positions; prefill buffer reuse;
threads kept awake for the whole answer; the head built in the background; the activation maximum
fused into the norm; constant statics in softmax; tiled online-softmax prefill attention; `i16`
sums in the GEMV as first tried; a wider adapter dot; a mapped adapter load; skipping zero
attention weights.

## Order

1. v13a and v14a (`prefill`), v14b (`decode`), v15a (`sample`, `chat`): largest, bits kept.
2. The load and tokenizer group (v03a, v04a, v04b, v15c, v08c): cheap, large shares of small modes.
3. The head builder (v11a, then v08d); `load` runs the same function on its sampled rows.
4. The census-gated ones (v01a, v07a, v14c) only if their line is there.

The thin veins are V01 (one candidate, possibly nothing), V10 (one solid candidate) and V13 (two).

## Batch 1, as built (counted since: see Results)

One commit each, in this order; every commit's count is read against the one before it. The
remarks were written before the counts came back; the verdicts are those of the Results section.

| id | vein | what changed | verdict |
|---|---|---|---|
| v13a | V13 | the last block of a prefill, or of a step that needs no logits, stops at its keys and values | win |
| v14a | V14 | the GEMM's leftover tokens run as one tile of exactly that many (x86 tiers) | win |
| v14b | V14 | the AVX2 GEMV takes several blocks a trip with one widening for all | win |
| v11d | V11 | the AVX2 GEMV multiplies half the codes at 4 times their value: one shift a block for three; the VNNI one shifts nothing | win |
| v06b | V06 | the top-k scan compares each value with the heap root's value alone | win |
| v15a | V15 | the top-k scan asks 32 values at once whether any could enter | win |
| v08c | V08 | the loader's search for code 3 has an AVX2 twin | win |
| v03a | V03 | the merge table forms each merged pair in one reused buffer | not credited: tokenize +0.89 % |
| v04a | V04 | chars of the byte alphabet map back through a flat table, not a hash map | win |
| v04b | V04 | the search for special tokens scans bytes against a 256-entry table (v12c folded in) | win |
| v11a | V11 | the head's quantiser widens its halves with the shared f16 twin | win |
| v07a | V07 | GEMM tiles outside, rows inside (AVX2 and AVX-VNNI) | win |
| v12a | V12 | the AVX2 tile's sums start from the first product and the first batch, not from zeros | no gain |
| v09a | V09 | a tile's eight totals are added up together and stored once | win |
| v05a | V05 | the tile subtracts the activation sums as it stores; the second pass is gone | win |
| v02b | V03 | the words of a text share one pair of encoding buffers | win |

Notes for reading the counts:

- v06b and v15a change the same scan, v14b and v11d the same loop, and v07a, v12a, v09a and v05a
  the same product. Each is a mechanism of its own and is judged on its own commit's difference.
- The VNNI halves of v11d, v14a, v07a, v09a and v05a cannot be seen at the AVX2 tier. They rest on
  the oracle tests alone and are not to be quoted.
- v04b tries more places than before where a special token starts with a char of several bytes,
  since many chars share a lead byte. The b1.58 file has none.
- v02b was committed under V02. What it removes is a `String` and a `Vec` made and freed for each
  word, so it is V03's win; every word is still copied into the byte alphabet, and V02 stays open.
- v14b's shape was replaced by v11d, so its count holds only as the step before v11d, and v11d's
  own difference includes going from four to eight blocks a trip. If v14b alone reads under 0.1 %
  it is refuted, not folded into v11d.
- NEON and wasm keep one-token GEMM tails; SSSE3 keeps rows outside. Not worked on in this batch.

Carried to the next batch, in the critic's order: v08d, v08a, v04d, v15e, v15c, v13b, v15d, v09c,
v12b, v06d, v06a, v09d, v09b, v08b, v14d, v14e, v02a, v03b, v04c, v05b, v07d, v10a, v10b, v03c,
v05c, v14c, v14f, v11b, v09e, v15b, v07e, v01b. V01 and V10 have nothing built yet.

Fixed on the way, after the wins:

- The server panicked while streaming with a stop string holding a char of more than one byte.
- The streaming decoder gave out a char that had just begun as U+FFFD when an invalid byte stood
  before it. Streamed text now equals the text decoded whole. Only replies with invalid UTF-8 move.
- The SIMD module notes denied a fused multiply-add that three kernels use, exactly.

## Round 2, as built (counted since: see Results)

One commit each, on top of batch 1, in this order. Neither the base nor
batch 1 had been counted when these were built, so the sites were chosen from the map
above, by arithmetic, and no candidate was dropped on a census. The third column is what each vein
now holds; the verdicts are those of the Results section.

| id | vein | what changed | verdict |
|---|---|---|---|
| v08a | V08 | a prefill's sums become floats eight rows by eight tokens (AVX2) | win |
| v13b | V09 | a head row's scale and finiteness come from one integer maximum over its halves | win |
| v09b | V09 | the AVX2 GEMV adds four rows' lanes up together | no gain |
| v06a | V06 | the screen's bounds walk slices beside the products: no index, no bounds check | win |
| v09d | V09 | those bounds are two vector loops, the maximum in eight lanes | win |
| v12b | V12 | the int8 x int16 product asks once, not once a row, whether there is a tail | no gain |
| v08d | V08 | the head's quantiser codes eight weights a step (AVX2 + FMA) | win |
| v15d | V15 | a head file's sampled codes are compared without an early exit | win |
| v10b | V10 | the sampler's exponential rounds by a constant, not by a libm call | win |
| v10a | V10 | `log_norm` and `top_k` take four of libm's exponentials at a time (AVX2 + FMA) | win |
| v02a | V02 | a streamed token of whole chars is checked and copied once | win |
| v02d | V02 | the splitter reads the text where it lies (v03b in the map) | win |
| v04c | V04 | a char's class is asked once, by comparison for ASCII | no gain |
| v07d | V07 | the encoder's two rare arms are out of line | win |
| v05b | V05 | a merge looks up the two pairs beside it, not every pair of the word | win |
| v15c | V15 | the tokenizer's tables hash with a multiply a word | win |

What each vein holds:

| vein | changes | remark |
|---|---|---|
| V01 Zero-fill | none | **two short.** Looked at again, and confirmed by the review: the only fill left from before is the 2,048 bytes a chunk of the screen's sums, about 110 instructions x 501 chunks, 0.02 % of a step. The rest are fresh pages. To be opened again only if a census shows a `memset` line above 0.1 % |
| V02 Copies | v02a, v02d | tokenize, and the text side of a chat |
| V03 Allocations | v03a, v02b | |
| V04 Invariants and tables | v04a, v04b, v04c | the third for its size: every char of a text |
| V05 One walk | v05a, v05b | |
| V06 Facts for the compiler | v06b, v06a | |
| V07 Frames | v07a, v07d | v07d is the least sure of the round: the compiler may have kept one of the arms out already |
| V08 Width and reach | v08c, v08a, v08d | the third for its size: the head's whole inner loop |
| V09 Reductions | v09a with v09b, v09d, v13b | v09a and v09b are one idea at two sites and count once |
| V10 Transcendentals | v10b, v10a | both on modes that ask for probabilities; greedy decoding has none |
| V11 Conversions | v11d, v11a | |
| V12 Work on zeros | v12a, v12b | |
| V13 Phantom work | v13a | **one short**: v13b was V09's, see below |
| V14 Tiles and loads | v14a, v14b | v14c and v14d wait for the listing: the compiler may do both already |
| V15 Control plane | v15a, v15d, v15c | |

Notes for reading the counts:

- v06a is read before v09d: the second rewrites the loop the first cleans. v04c likewise rewrites
  what v02d leaves, and v05b what v07d moves out of line.
- v08d and v13b share a row's loop but no step of it: v13b is what comes before the codes.
- v07a's risk on the clock: a prompt of about 9 to 16 tokens streams its weights once a tile
  instead of once for all. By arithmetic a few percent of traffic at worst, and none from one tile
  or at many. A paired run at 12, 35 and 128 tokens would settle it; none has been made.
- v07e (one job in place, without the pool) was not built: it helps a pool of one thread only.
- v08a, v09b, v12b, v08d and v10a are x86 only; NEON and wasm run their oracles, or the kernels they
  had. The rest is plain Rust and reaches every target.

Fixed after the wins, each with a test that fails without it:

- A word of thousands of chars without a break took time in the square of its length to encode.
- An empty stop string emptied the server's reply.
- With two stop strings complete at once the server cut at the first in the request, not in the
  text.
- A head file made from a model with a non-finite row was refused as made from another model.

## Round 2, reviewed: rulings and repairs

An independent reading of round 2 found no wrong output and no unsound access. No count, test run
or lint run had finished when it was made or answered, so nothing here rests on one.

Rulings on what counts:

- **v13b is V09's win, not V13's.** The float maximum and the finiteness lanes it removed were both
  read: one gave the scale, the other the early return. What replaces them is a cheaper reduction.
  Only the widening of a row that is all zero or not finite was unread, and such rows are rare. Its
  commit still says V13; this table is right.
- **V13 is one short.** The step, the prefill, the screen and the tokenizer's loading were read again
  for results nobody reads. What is left is the split halves of the 16-bit activation, read by one
  aarch64 tier only: about 30,000 instructions a step, under 0.01 % of `decode`.
- **v09a and v09b are one win**: v09b sends the GEMV's rows through the GEMM tile's pairwise adds.
  Both savings are real and in different modes, but the idea is one. V09 stays full with v09d and
  v13b beside them.
- v06a and v09d are two mechanisms on one loop, v06a first. Each has to clear 0.1 % and 20,000
  instructions on its own commit; if v06a does not, it is refuted and not added to v09d. The same
  holds for v07d before v05b.
- v10a and v10b, v02d and v04c, and v08a, v08c and v08d are separate wins.
- Two fills that are always overwritten came in with this round: the four cleared accumulators for
  every four rows of the GEMV (v09b) and the 192 bytes of `row_codes`' sums (v08d). Taking them out
  would improve those commits and could not be credited to V01. Left as they are until the line
  census shows what the compiler made of them; v09b's, filled in a loop of variable length, may go
  through memory, and a fixed loop of four with a remainder is then the form to try.

Repairs, one commit each:

| of | what was wrong | repair |
|---|---|---|
| v15d | no test that runs would notice if a changed code were accepted | a tiny model's head file with one bit flipped in the first, a middle or the last code of every sampled row, or in one of the row's three numbers, must be refused for that row |
| v10a | the tests compared the sum of four exponentials, which hides a lane wrong in its last bit about three times in four | the four lanes are a function of their own (`libm_exp4`), compared with `libm::exp` lane by lane in the strided, the edge, the logit and the exhaustive test, and they must refuse exactly the arguments outside `libm`'s main path. Same operations; counted as `v10a-fix` |
| v10a | the crate's ledger still said that no SIMD form keeps `libm`'s bits | amended |
| v15c | the hasher's comment, and its commit message, said a file made to collide costs no more than a longer one | the comment now says it: time in the square of the number of such keys at load, and a walk along them for every lookup that meets them. Accepted, because the model file is trusted |

On v15c, a random start for each table was considered and left out. It would cost next to nothing at run time,
but whether it is a defence is unproven for a hash with a fixed public multiplier, and it would make
the counts of `load` and `tokenize` differ from run to run. Files from strangers would need a keyed
hash, not this one with a secret start.

Lints: `clippy-r2` checks the default lints only. This crate is its own workspace, sets no lint
policy in its manifest and is in no clippy job of CI, so a green run says nothing about `pedantic` or
`nursery`. Both groups were run as warnings at the campaign's base (123 warnings) and at the tip (126).
