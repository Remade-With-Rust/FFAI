# Mercury: a map of the 15 veins

Candidates for deterministic instruction-count wins in `crates/ffai-mercury`,
from reading the shipping paths. **Every number outside "Results" is an estimate**
(elements x calls x instructions each), made before any baseline was counted.
What came of each candidate is in "Results". Shares are against rough guesses of
each mode's total.

<!-- results -->
## Results

Instructions counted with callgrind on GitHub's runners, one thread, each commit against the counted commit before it on
the same machine. A win saves at least 0.1 % and 20,000 instructions on one public operation, makes no other more than 0.02 % worse and
leaves the printed results as they were. A larger rise marked "noise" was counted repeatedly on both sides, and the 95 % interval of the
difference reaches zero; other rises beside a win are explained in the notes. The commits are those of the branch before it was merged as one. These are instruction counts, not times.

| id | vein | commit | largest saving | largest loss | verdict |
|---|---|---|---|---|---|
| v08a | V08 | 412991e exact GELU of the aligner in eight lanes | `align` −927,110,308 (−15.14 %) | `lex` +467,323 (+0.08 %) | gain on one mode, loss on another |
| v10a | V10 | ef05106 leaky relu of the decoder without a library call | `tts` −247,916,356 (−5.95 %) | none above 0.02 % | win |
| v10b | V10 | 471e9cc Whisper's GELU without a library call | `asr` −308,101,049 (−3.31 %) | `phon` +8,646 (+0.09 %), noise | win |
| v02a | V02 | ca69b2b speaker convolutions as one product over channel rows | `diarize` −775,007,447 (−17.55 %) | none above 0.02 % | win |
| v06c | V06 | 3ea20f4 the vocabulary kernel knows its block length | `asr30` −286,929,931 (−3.47 %) | none above 0.02 % | win |
| v07a | V07 | c722d7c the vocabulary row loop compiled with its kernel | `asr30` −54,351,052 (−0.68 %) | none above 0.02 % | win |
| v14b | V14 | 5ccf78c vocabulary weights stored eight rows to a tile | `asr30` −234,148,691 (−2.95 %) | none above 0.02 % | win |
| v04a | V04 | 39e6503 pooling context: the statistics go through the net once | `diarize` −219,075,311 (−6.01 %) | `phon` +3,554 (+0.04 %), noise | win |
| v09b | V09 | e958242 layer norm sums eight rows at a time | `asr` −65,563,702 (−0.74 %) | none above 0.02 % | win |
| v11a | V11 | 63045ff cross-attention cache to half precision in lanes | `asr` −114,557,135 (−1.30 %) | `phon` +2,122 (+0.02 %), noise | win |
| v13d | V13 | 7b9398c no packed weights for the convs that never read them | `voice` −5,714,563 (−7.12 %) | none above 0.02 % | win |
| v05c | V05 | bb49ad4 clustering keeps the averages a merge does not touch | `cluster` −178,710,150 (−84.85 %) | none above 0.02 % | win |
| v03c | V03 | a0df511 phoneme ids from a table by codepoint | `phon` −3,984,494 (−40.42 %) | `lex` +234,955 (+0.04 %) | gain on one mode, loss on another |
| v15b | V15 | 4cdeb31 pronunciation rules match on symbol numbers | `phon` −423,991 (−7.22 %) | none above 0.02 % | win |
| v01e | V01 | ea0e60e k=3 conv columns written once, input read in place | `tts` −8,316,495 (−0.21 %) | `phon` +18,036 (+0.33 %), noise | win |
| v05c-fix |  | a46a148 v05c the tie in the clustering update without a float equality | `cluster` −9,211 (−0.03 %) | none above 0.02 % | not a candidate |
| v04a-fix |  | 4b13691 v04a, v02a the oracles cover what the commits claim | none | none above 0.02 % | not a candidate |
| v08b | V08 | 5f9dac2 the upsamplers' multiply-add loop in eight lanes | `tts` −602,873,357 (−15.43 %) | none above 0.02 % | win |
| v04b | V04 | f2c7b73 step to the taps of a phase instead of testing every tap | `tts` −57,334,322 (−1.74 %) | none above 0.02 % | win |
| v09a | V09 | 3e9e7b5 the frame energies of eight frames at a time | `vad` −52,842,804 (−71.66 %) | `phon` +11,122 (+0.20 %), noise | win |
| v04c | V04 | fd1acfb a phone's symbol from its letters, not by binary search | `lex` −182,320,298 (−29.49 %) | none above 0.02 % | win |
| v03b | V03 | 18de544 the dictionary's phones in one list, the map sized up front | `lex` −120,501,244 (−27.65 %) | `phon` +11,946 (+0.22 %), noise | win |
| v11b | V02 | bfc14b9 the dictionary is read in place when it is plain ASCII | `lex` −46,305,096 (−14.69 %) | none above 0.02 % | win |
| v15a | V15 | 4bed6b4 the word tables of the text front end with a short hash | `phon` −1,026,106 (−18.73 %) | none above 0.02 % | win |
| v13b | V05 | a6199eb a word is looked up once, not again when its turn comes | `phon` −214,846 (−4.83 %) | none above 0.02 % | win |
| v14c | V14 | 844a578 encoder self-attention in tiles of six rows, not four | `asr30` −26,601,994 (−0.35 %) | none above 0.02 % | win |
| v06b | V06 | e57490c the mel frame loop knows its lengths before it starts | `mel` −4,916,964 (−8.21 %) | `phon` +1,815 (+0.04 %), noise | win |
| v07b | V07 | 48bd3f1 the half precision product loops over its rows inside the kernel | `asr30` −111,780,686 (−1.49 %) | none above 0.02 % | win |
| v12c | V12 | 15ee9c0 no second sum over text entries that are all suppressed | `asr30` −12,641,069 (−0.17 %) | `phon` +1,320 (+0.03 %), noise | win |
| v02c | V02 | 4aca0a2 the aligner's positional convolution copies its windows as slices | `align` −179,560,583 (−3.47 %) | none above 0.02 % | win |
| v05a | V05 | 2d0d5f4 relu and batch norm of the speaker blocks in one pass | `diarize` −55,456,526 (−1.62 %) | `phon` +9,836 (+0.23 %), noise | win |
| v01c | V01 | e0434ed the voice decoder's stage buffers are not cleared before use | `tts` −23,933,436 (−0.74 %) | none above 0.02 % | win |
| quote-fix |  | d060838 a typographic apostrophe no longer splits the word | `phon` −186 (−0.00 %) | none above 0.02 % | not a candidate |
| quote-fix-a |  | 43a0c1d quote-fix an apostrophe no longer joins two numbers | none | `phon` +71,069 (+1.67 %) | not a candidate |
| possessive-fix |  | b090b0f quote-fix a possessive the dictionary does not list keeps its word | none | `phon` +27,394 (+0.63 %) | not a candidate |
| lex-new |  | c065a7e the review of round 2, its rulings and repairs | `lex` −133 (−0.00 %) | none above 0.02 % | not a candidate |
| v14a | V14 | 5fe0629 the decoder's convolution in strips that fit the registers | `tts` −426,138,104 (−13.22 %) | none above 0.02 % | win |

Notes:

- **v04a**: Float-close: a unit test runs both forms of the pooling to the pooled vector at the network's width and holds them within 1e-5 of its length; the speaker turns of the reference recording are unchanged. The rise in the phoneme mode is noise: over 16 counts of each build the 95 % interval spans zero.

Counted as one idea: v07a and v07b; v01e and v01c.

With at most two wins a vein, 23 count towards 30.
<!-- /results -->

Added after the counts, in #106 and outside the total: the synthesis loop keeps its sums in registers, `tts` −249,543,898 (−8.92 %, three repeats).

## Instrument

`examples/ir_mercury.rs`, one public operation per mode, anchors printed with
each count: `asr` (1.9 s clip), `asr30` (14.4 s clip, full context), `tts` (one
sentence), `diarize`, `align`, `mel`, `vad`, `cluster`, `phon`, `lex`, `voice`.

Guessed totals behind the shares: asr 1.0-1.3 G, asr30 5-6 G, tts 2.2 G, align
3 G, diarize 2.5-3.5 G, mel 33 M, vad 50-60 M, cluster 35-40 M, phon 8 M, lex
300-400 M, voice 60 M or more.

Facts the estimates lean on:

- Builds target baseline x86-64, so a plain loop runs 4 lanes. `mul_add`
  outside a function with the `fma` feature is a library call per element, and
  it stops the loop from becoming vector code.
- The counter may charge a byte-wise string store or move per byte, so shares of
  memset and memcpy can be overstated.
- `fastops` calls its function through a pointer per element.

## Candidates

### V01 Zero-fill then overwrite

- **v01a** `tts/decoder_kernels.rs:pack_quads (133)` [voice]: build the packed copy by pushing into reserved capacity, no zero pass.
  Evidence: decoder weights only, about 1-2 M floats zeroed then all written.
  Estimate: 0.3-2 M (0.5-3 %), depends on how the fill is counted. Gate: bit-identical.
- **v01b** `asr/mel.rs:compute_padded (222)` [mel]: zero only the columns of skipped frames, write live ones once.
  Evidence: 201 x 3000 floats = 2.4 MB cleared, on a full window all of it overwritten.
  Estimate: 75 K or more (0.2 %); disappears if v12a lands. Gate: bit-identical.
- **v01c** `tts/decoder_kernels.rs:FlatDecoder::run (658; lx 708, scratch 710)` [tts]: use the crate's unzeroed buffer helper for both stage buffers.
  Evidence: 2.53 M floats x 2 buffers = 20 MB per sentence, every element written before it is read.
  Estimate: 0.6-20 M (0.03-0.9 %): fresh pages may already cost nothing, read the memset line of the census first. Gate: bit-identical.
- **v01d** `tts/decoder_kernels.rs:FlatFlow::run (1141-1143)` [tts]: cols, acts unzeroed; first skip layer assigns instead of adding to zero.
  Evidence: 4 couplings x (182 K + 36 K + 36 K) floats = 4.1 MB.
  Estimate: 0.15-4 M (0.01-0.2 %), probably below the line. Gate: bit-identical (assigning skip can change the sign of a zero: compare values).

### V02 Copies and layout passes

- **v02a** `asr/speaker.rs:TdnnBlock::forward (138)` [diarize]: k=1 convolutions as W times x directly, no im2col and no result transpose; k=3 dilated by row copies.
  Evidence: per window 4.1 M gathered x about 8 Ir + 2.4 M transposed x about 5 = 45 M; about 6 windows.
  Estimate: about 200-250 M (6-8 %). Gate: float-close + embedding cosine test and turn anchors (same sums if the product keeps its order).
- **v02b** `asr/wav2vec2.rs:ConvLayer::forward (163)` [align]: row-copy im2col plus one product, like audio_encoder::conv1d_gemm, for any k and stride.
  Evidence: 9 M gathered x about 8 + 6.2 M transposed x about 5 = 100 M.
  Estimate: about 80 M (2.5 %). Gate: float-close + word-time anchors.
- **v02c** `asr/wav2vec2.rs:PosConv::forward (424)` [align]: the grouped k=128 convolution reads its taps as slices instead of gathering per element.
  Evidence: 94 x 768 x 128 = 9.2 M gathered x about 8 = 74 M.
  Estimate: about 60 M (2 %). Gate: float-close + word-time anchors.
- **v02d** `tts/decoder_kernels.rs:FlatFlow::from_weights (1024) and tts/vits.rs:from_parts` [voice]: reshape the tensor handle the weight map already holds; now it is copied to a Vec and copied back to a tensor.
  Evidence: 16 layers x (369 K + 74 K) = 7.1 M floats x 2 copies x 0.25-0.5 Ir.
  Estimate: 3.5-7 M (5-10 %); once, at load. Gate: bit-identical.
- **v02e** `tts/decoder_kernels.rs:FlatDecoder::run (716)` [tts]: write y = x + conv(x) in the merge instead of cloning x and accumulating.
  Evidence: 9 clones, 7.6 M floats, 30 MB.
  Estimate: 2-4 M (0.1-0.2 %). Gate: bit-identical if the add order is kept.
- **v02f** `tts/decoder_kernels.rs:conv_transpose1d_flat (492-494)` [tts]: write the interleaved phase accumulators straight to their output rows.
  Evidence: 2.5 M values x about 4.
  Estimate: about 5 M (0.25 %); merges into v14f if that lands. Gate: bit-identical.

### V03 Per-call allocation and op dispatch

- **v03a** `asr/mel.rs:compute_padded (process call)` [mel]: process_with_scratch with one buffer held for the window.
  Evidence: 3000 calls, each malloc + clear 3.2 KB + free, about 300-400 Ir.
  Estimate: about 1 M (3 %). Gate: bit-identical.
- **v03b** `tts/lexicon.rs:Lexicon::load (111)` [lex]: reserve the map from the file size; phones in one flat arena instead of a growing Vec per word.
  Evidence: about 126 K words x 150+ Ir of growth and malloc, rehashing about 25 M.
  Estimate: about 40 M (10 %). Gate: bit-identical (same lookups for every word).
- **v03c** `tts/phoneme_ids.rs:sentence_to_ids (57)` [phon]: table keyed by char; no String and no string hash per character.
  Evidence: about 9 K characters x about 300 Ir = 2.7 M.
  Estimate: about 2.4 M (30 %). Gate: bit-identical.
- **v03d** `tts/phonemize.rs:tokenize (278)` [phon]: lower-case into one String per word, trim before building.
  Evidence: about 1600 words x about 150 Ir for the second allocation and copy.
  Estimate: about 0.2 M (3 %). Gate: bit-identical.
- **v03e** `asr/text_decoder.rs:forward_cross (1046)` [asr30]: flat q and flat output for one query row; no split, scale, transpose, flatten tensors.
  Evidence: about 6 ops x 4 layers x 45 tokens x about 3 K Ir.
  Estimate: about 3 M (0.06 %): thin, count the census before building. Gate: bit-identical.

### V04 Invariants and tables

- **v04a** `asr/speaker.rs:AttentiveStatsPooling::forward (314)` [diarize]: mean and deviation do not change over time: multiply their two thirds of the weights once and add the result to every frame.
  Evidence: 6144 of 9216 input channels, 119 M MAC a window (about 19 M Ir) + 9 M of expand, cat and gather.
  Estimate: about 150 M (5 %). Gate: float-close + embedding cosine test and turn anchors.
- **v04b** `tts/decoder_kernels.rs:conv_transpose1d_flat (472-475)` [tts]: step the taps of a phase directly instead of testing j modulo stride.
  Evidence: 5.2 M tests x about 8 Ir.
  Estimate: about 35 M (1.6 %). Gate: bit-identical.
- **v04c** `tts/lexicon.rs:Phone::parse (59)` [lex]: two-byte key table instead of a binary search over strings.
  Evidence: about 850 K phones x about 120 Ir = 100 M.
  Estimate: about 80 M (20-25 %). Gate: bit-identical.
- **v04d** `tts/lexicon.rs:Phone::is_vowel (39)` [phon]: bit mask over the symbol index instead of 15 string compares.
  Evidence: about 5.6 K phones, asked several times each, x about 60 Ir.
  Estimate: about 1 M (12 %). Gate: bit-identical.

### V05 One walk, not several

- **v05a** `asr/speaker.rs:TdnnBlock::forward (138)` [diarize]: relu and the four broadcast ops of batch norm in one pass; the square root once per channel.
  Evidence: 1.95 M elements a window x about 7 Ir = 14 M; about 6 windows.
  Estimate: about 60 M (2 %). Gate: bit-identical with the same operation order.
- **v05b** `asr/wav2vec2.rs:ConvLayer::forward (163), group norm` [align]: one fused pass per channel for mean, variance, scale and shift.
  Evidence: 3.1 M elements x about 9 passes x about 2 Ir = 60 M.
  Estimate: about 40 M (1.3 %). Gate: bit-identical if the sums keep their order, else float-close + word times.
- **v05c** `asr/diarize.rs:cluster (228)` [cluster]: keep the average of every live pair; recompute only pairs that touch the merged cluster, in the same member order.
  Evidence: 28,680 terms x about 235 rounds x about 2.7 = 15 M.
  Estimate: about 13 M (35 %). Gate: bit-identical (inner and outer order must be kept when the partner has the lower index).
- **v05d** `tts/decoder_kernels.rs:conv1d_flat_prepacked_into (402-409) and add_inplace (1274)` [tts]: the resblock add joins the tile merge of its second convolution.
  Evidence: about 15 M outputs x 1.2 Ir for the separate add.
  Estimate: about 10 M (0.5 %). Gate: bit-identical if the add order is kept.
- **v05e** `tts/vits.rs:from_parts (230)` [voice]: parse the voice config once and hand the value to the id map.
  Evidence: one whole second JSON parse, about 0.3 M.
  Estimate: about 0.3 M (0.5 %); once, at load. Gate: bit-identical.

### V06 Facts for the compiler

- **v06a** `asr/audio_encoder.rs:im2col_k3 (91)` [asr, asr30]: bounds of the stride-2 rows found first, then a plain strided loop.
  Evidence: 576 K / 1.73 M elements x about 6 Ir of index test and checked read.
  Estimate: about 2.5 M / 7 M (0.2 / 0.13 %). Gate: bit-identical.
- **v06b** `asr/mel.rs:compute_padded (window loop)` [mel]: zip three slices of known length instead of three checked indexes.
  Evidence: 400 x 3000 x about 4 Ir = 4.8 M.
  Estimate: about 2.5 M (8 %). Gate: bit-identical.
- **v06c** `asr/vocab_int8.rs:project (231), dot_i8_blocked_x2 (483)` [asr]: block length 32 as a constant: the inner loop and the arrays on the stack go.
  Evidence: 25.9 K row pairs a token x about 360 Ir = 9 M a token.
  Estimate: about 2-3 M a token, 25-35 M (2-3 %); overlaps v14b, build this first. Gate: bit-identical.
- **v06d** `tts/lexicon.rs:Lexicon::load (111)` [lex]: scan bytes for line, comment and space; the text need not go through char iterators.
  Evidence: 3.6 M bytes through lines, split, trim and split_whitespace.
  Estimate: about 20 M (5 %). Gate: bit-identical.
- **v06e** `asr/diarize.rs:cluster (inner sum)` [cluster]: one row slice per member instead of a checked a*n+b read.
  Evidence: about 6.7 M reads x about 1 Ir.
  Estimate: about 5 M (13 %) alone, little left after v05c. Gate: bit-identical.

### V07 Frame economics

- **v07a** `asr/vocab_int8.rs:project (231)` [asr]: row loop inside the function that has the vector features: no call, stack arguments and register clear per pair.
  Evidence: 25.9 K calls a token x about 25 Ir = 0.6 M a token.
  Estimate: about 7 M (0.6 %). Gate: bit-identical.
- **v07b** `asr/f16_gemv.rs:cpu_fwd (176), dot_f16 (224)` [asr]: same: the row loop moves into the featured function.
  Evidence: about 15 K rows a token x 10-15 Ir = 0.15-0.25 M.
  Estimate: about 2.4 M (0.2 %). Gate: bit-identical.
- **v07c** `asr/flash_attn.rs:softmax_row (1122)` [asr30]: softmax of a whole tile of rows per call.
  Evidence: 1500 rows x 6 heads x 4 layers x 24 blocks = 864 K calls x about 15 Ir.
  Estimate: about 13 M (0.25 %); asr 1.4 M. Gate: bit-identical.
- **v07d** `asr/diarize.rs:cosine_distance_with_norms (197)` [cluster]: count distances once per batch, not one checked counter per pair.
  Evidence: 28,680 x about 4 Ir.
  Estimate: about 0.11 M (0.3 %). Gate: bit-identical.

### V08 Vector width and kernel reach

- **v08a** `asr/wav2vec2.rs (172, 341, 433); ffai-core fastops::gelu_erf` [align]: an 8-lane twin of the erf GELU; today one indirect call per element, with a library fused multiply-add and a scalar exponential.
  Evidence: 9.7 M elements x 60-70 Ir = 600 M.
  Estimate: about 500 M (17 %). Gate: bit-identical if every fused step stays fused; scalar stays as the oracle.
- **v08b** `tts/decoder_kernels.rs:conv_transpose1d_flat (487)` [tts]: 8-lane multiply and add twin of the 4-lane inner loop.
  Evidence: 498 M MAC x about 1.2 Ir = 600 M.
  Estimate: about 300 M (13 %). Gate: bit-identical.
- **v08c** `tts/decoder_kernels.rs:FlatFlow::run gate (1187-1198)` [tts]: 8-lane twin of the fused gate.
  Evidence: 584 K elements x 2 exponentials, about 15 M.
  Estimate: about 7 M (0.3 %). Gate: bit-identical.
- **v08d** `asr/text_decoder.rs (1630)` [asr]: the token MLP's GELU uses the vector form that exists.
  Evidence: 6,144 elements a token x about 40 Ir = 0.25 M.
  Estimate: about 2.5 M (0.2 %). Gate: float-close + tests/oracle_decoder.rs token identity.

### V09 Reductions

- **v09a** `asr/vad.rs:frame_energies (93)` [vad]: eight frames in lanes, each summed in its own order.
  Evidence: 46.2 K frames x 400 x about 2.5 Ir = 45 M.
  Estimate: about 30 M (55 %). Gate: bit-identical.
- **v09b** `asr/audio_encoder.rs:Block::forward (178) and final norm` [asr, asr30]: layer norm over 8 rows in lanes; the tensor library sums each row one element at a time.
  Evidence: 1.7 M / 5.2 M elements x about 9 Ir.
  Estimate: about 12 M / 36 M (1.2 / 0.7 %); align about 12 M (0.4 %). Gate: bit-identical.
- **v09c** `asr/diarize.rs:cluster distance matrix` [cluster]: one row against eight others in lanes, each dot in its own order.
  Evidence: 28,680 x 192 x about 2.5 Ir = 14 M.
  Estimate: about 11 M (30 %). Gate: bit-identical.
- **v09d** `tts/vits.rs:rel_attention (530-548)` [tts]: form a row of scores by adding q[d] x K[d][..] over d; no horizontal sum.
  Evidence: 8.9 M MAC x about 3.5 Ir = 31 M.
  Estimate: about 20 M (1 %). Gate: bit-identical.

### V10 Transcendentals and float library calls

- **v10a** `tts/decoder_kernels.rs:leaky_inplace (976), leaky_into (1264)` [tts]: vector twin; outside a featured function mul_add is a library call per sample.
  Evidence: about 12 M calls x 10-12 Ir = 130-150 M.
  Estimate: about 120 M (5 %). Gate: bit-identical.
- **v10b** `asr/text_decoder.rs:gelu_scalar (361)` [asr, asr30]: vector twin with the same fused steps.
  Evidence: 3.65 M / 11 M elements x about 25 Ir.
  Estimate: about 75 M / 230 M (6 / 4 %). Gate: bit-identical.
- **v10c** `tts/decoder_kernels.rs:gelu_erf_flat (1541), erf_as (1556)` [tts]: 8-lane form; five fused library calls and a library exponential per element today.
  Evidence: 405 K elements x about 100 Ir = 40 M.
  Estimate: about 35 M (1.6 %). Gate: float-close + examples/vits_oracle.rs (w_ceil margin); fused steps alone are bit-identical.
- **v10d** `asr/decoder.rs:logsumexp_with_max (1051)` [asr]: exponentials in lanes into a small block, then the same ordered sum.
  Evidence: up to 1,501 entries a token on the timestamp rule and the whole vocabulary for the token's log probability, x about 25 Ir.
  Estimate: about 1 M a token, 12 M (1 %). Gate: bit-identical.
- **v10e** `asr/mel.rs:compute_padded (log_pass)` [mel]: log10 in lanes, peak as a lane maximum.
  Evidence: 240 K x about 28 Ir = 6.7 M.
  Estimate: about 5 M (15 %). Gate: bit-identical (else tests/oracle_mel.rs).
- **v10f** `asr/wav2vec2.rs:Attention::forward (266)` [align]: the crate's own softmax instead of the library exponential per element.
  Evidence: 12 x 12 x 94 x 94 = 1.27 M x about 22 Ir.
  Estimate: about 24 M (0.8 %). Gate: float-close + word-time anchors.
- **v10g** `tts/vits.rs:GaussRng::gauss (1363)` [tts]: logarithm, root, sine and cosine for a block of pairs.
  Evidence: about 18 K pairs x about 250 Ir = 4.5 M.
  Estimate: about 3 M (0.14 %). Gate: float-close + vits_oracle; changes the noise in the last bits.

### V11 Number conversions

- **v11a** `asr/text_decoder.rs:forward_cross (1123-1124)` [asr, asr30]: convert the cross-attention cache to half precision 8 at a time; today a feature test and a one-lane conversion per element.
  Evidence: T x 384 x 2 x 4 layers = 1.5 M / 4.6 M elements x 12-20 Ir.
  Estimate: about 17-28 M / 50-85 M (1.5-2 / 1-1.6 %). Gate: bit-identical.
- **v11b** `tts/lexicon.rs:Lexicon::load (114)` [lex]: keep the bytes; widen only the few entries that are not ASCII, not every byte to a char pushed into a String.
  Evidence: 3.6 M bytes x 10-12 Ir = 40 M.
  Estimate: about 35 M (10 %). Gate: bit-identical.
- **v11c** `tts/onnx.rs:parse_tensor (raw_data decode)` [voice]: bulk copy of little-endian floats, with the element loop kept for big-endian targets.
  Evidence: 15.8 M floats x about 1 Ir; the loop may already be vector code, read its assembly first.
  Estimate: up to 8-10 M (10-15 %); once, at load. Gate: bit-identical.
- **v11d** `tts/vits.rs:rel_attention (484)` [tts]: scale q in one precision instead of through f64 and back.
  Evidence: 101 K elements x about 6 Ir = 0.6 M.
  Estimate: about 0.4 M (0.02 %): below the line, listed for honesty. Gate: float-close.

### V12 Zero hero (zeros, ones, padding, masked entries)

- **v12a** `asr/mel.rs:compute_padded, filterbank product` [mel]: at most two filters touch a bin: sum the support only.
  Evidence: 80 x 201 x 3000 = 48 M MAC for about 1.2 M that are not zero, about 7.5 M Ir.
  Estimate: about 6 M (18 %). Gate: float-close + tests/oracle_mel.rs.
- **v12b** `asr/mel.rs:compute_padded, transform input` [mel]: the imaginary half is always zero: two real frames in one complex transform.
  Evidence: 3000 transforms x about 3 K Ir = 9 M.
  Estimate: 2-4 M (6-12 %). Gate: float-close + tests/oracle_mel.rs.
- **v12c** `asr/decoder.rs:logsumexp_with_max (1051)` [asr]: skip the text half when the filter has just set it to -inf.
  Evidence: about 3 of 12 tokens x 50,363 x about 24 Ir = 3.6 M.
  Estimate: about 3.5 M (0.3 %); about 0.06 % after v10d, so only one of the two counts here. Gate: token identity; -inf adds 2^-125 today, not zero.

### V13 Phantom work (computed or stored, never read)

- **v13a** `asr/vocab_int8.rs:project (231), asr/decoder.rs:decode_once (664)` [asr, asr30]: after a closing timestamp the next token must be a timestamp or the end: do not compute the 50,256 text scores that are then set to -inf.
  Evidence: 97 % of the rows for about one token per segment, about 9 M each.
  Estimate: about 9 M / 30 M (0.8 / 0.5 %), a quarter of that after v14b. Gate: bit-identical on tokens and log probabilities; first step excluded (no-speech score is read).
- **v13b** `tts/phonemize.rs:phonemize (61), starts_with_vowel_sound (197)` [phon]: the next word is looked up for its first sound and looked up again when its turn comes: keep the result.
  Evidence: about 1600 words x one extra lookup of about 150 Ir.
  Estimate: about 0.25 M (3 %). Gate: bit-identical.
- **v13c** `tts/decoder_kernels.rs:FlatConv::new (525)` [voice]: hold the unpacked decoder weights only for the rows the packed kernel does not cover.
  Evidence: the scaling pass and the copy walk both sets, about 1-2 M floats x about 1 Ir.
  Estimate: about 1 M (1.5 %); once, at load. Gate: bit-identical.

### V14 Loads, tiles and layout

- **v14a** `tts/decoder_kernels.rs:conv_quad_avx2 (834)` [tts]: 4 x 24 tile: the 4 x 32 tile needs 21 registers and has 16.
  Evidence: 3.7 G MAC, about 1 G Ir with spills.
  Estimate: about 200 M (9 %). Gate: bit-identical.
- **v14b** `asr/vocab_int8.rs:dot_i8_blocked_x2 (483)` [asr, asr30]: store the blocks of 8 rows together and reduce across rows.
  Evidence: 51.9 K rows x about 175 Ir today against about 43.
  Estimate: about 2.5-6 M a token, 30-70 M asr (3-6 %). Gate: bit-identical.
- **v14c** `asr/flash_attn.rs:scores_tile (961), accum_pv (1045)` [asr30, asr]: 6 x 16 tile instead of 4 x 16.
  Evidence: 17 Ir per 64 MAC against 23 per 96; 3.46 G MAC x 2.
  Estimate: about 200 M asr30 (3.5 %), 20 M asr (2 %). Gate: bit-identical.
- **v14d** `asr/f16_gemv.rs:dot_f16 (224)` [asr]: 32 weights a turn, same two accumulators.
  Evidence: 8.26 M weights a token at 7 Ir per 16.
  Estimate: about 0.75 M a token, 9 M (0.8 %). Gate: bit-identical.
- **v14e** `tts/decoder_kernels.rs:layer_norm_flat (1472)` [tts]: four columns in f64 lanes along the rows instead of a strided walk, three times, per column.
  Evidence: 36 calls x 192 x 88 = 608 K x about 30 Ir = 18 M.
  Estimate: about 13 M (0.6 %). Gate: bit-identical.
- **v14f** `tts/decoder_kernels.rs:conv_transpose1d_flat (487)` [tts]: hold the phase accumulators in registers across channels and taps.
  Evidence: after v08b about 300 M is left, half of it loads and stores.
  Estimate: about 140 M (6 %). Gate: bit-identical.
- **v14g** `asr/flash_attn.rs:xattn_head_f16 (878)` [asr30]: four keys rows added per pass over the scores.
  Evidence: about 72 K Ir a head x 24 heads a token x 45 %.
  Estimate: about 0.8 M a token, 35 M (0.6 %); asr 3 M (0.3 %). Gate: bit-identical.

### V15 Control plane

- **v15a** `tts/phonemize.rs:from_manifest maps (33, 36); tts/lexicon.rs:lookup (141)` [phon]: sorted static table or a cheap hash instead of the keyed default hash.
  Evidence: about 1600 words x 4-5 lookups x about 70 Ir.
  Estimate: about 0.4 M (5 %). Gate: bit-identical.
- **v15b** `tts/phonemize.rs:arpa_to_espeak (323)` [phon]: match on the symbol index, not on its string.
  Evidence: about 5.6 K phones x about 100-150 Ir.
  Estimate: about 0.5 M (6 %). Gate: bit-identical.
- **v15c** `tts/phonemize.rs:espeak_lexical_exceptions (580)` [phon]: reject on length and first letter before the string match.
  Evidence: about 800 words x about 200 Ir.
  Estimate: about 0.13 M (1.6 %). Gate: bit-identical.
- **v15d** `asr/decoder.rs:apply_logit_filters, suppress_range (929)` [asr]: fill a slice instead of a checked write per token id.
  Evidence: up to 50,363 x about 4 Ir = 0.2 M when it fires, about 3 of 12 tokens.
  Estimate: about 0.55 M (0.05 %): below the line alone. Gate: bit-identical.
- **v15e** `asr/diarizer.rs:content_key (470)` [diarize]: hash 8-byte words, not one sample at a time.
  Evidence: about 6 windows x 24 K samples x about 15 Ir.
  Estimate: about 2 M (0.07 %): below the line. Gate: bit-identical.

## Where the map is thin

- **V01**: earlier work removed most of it. The large buffers may already come
  from fresh pages at no cost; only the census can say.
- **V03**: in the neural modes the tensor glue is small beside the products. The
  front ends carry this vein.
- **V07**: four sites, all calls into featured functions from a baseline caller,
  plus a counter.
- **V11**: two good sites (half-precision cache, dictionary text), one doubtful,
  one below the line.
- **V12**: all three are in mel or overlap v10d.
- **V15**: only the text front end; the two recogniser sites are below 0.1 %.

## Overlaps, so a saving is not counted twice

- v06c, v07a, v13a and v14b share the vocabulary projection. v06c and v07a first,
  then v14b, then v13a on what is left.
- v04b, v02f, v08b and v14f share the transposed convolution. v14f replaces v02f.
- v12a removes the need for v01b. v05c leaves little of v06e.
- v10d and v12c share one loop.

## Already credited, not to be counted again

Flat self-attention cache; logits into the caller's buffer and one shared
maximum; bias fused into the half-precision product; mel zero frames, held
filter tensor and one padding allocation; GELU, softmax, im2col and merged
attention without a zero pass; quad kernel direct stores and edge-only tile
clears; flow and depthwise operands read in place; int8 four-block reduction and
two rows per load; environment knobs read once; convolution and norm name caches;
cluster distance matrix and norms; top-k; fbank support dot; one-sweep spans;
percentile by selection; relative attention maximum, unzeroed buffers and
in-band term. The ledger holds the full list of 45.

## Refuted or measured before

Query-tiled attention of the tensor library, int8 on every decoder projection
(word errors), int8 MLP (noise), hoisted decoder scratch buffers, parallel
spline, flat feed-forward scratch, Pade tanh in the flow gates, reciprocal layer
norm in f32 (quality), shortened encoder context, half-precision and q8_0 aligner,
padded products on decoder projections, batched windows, threads across
cross-attention heads, the `-en` phoneme rule.

## Stale comments and dead code seen on the way

- `tts/decoder_kernels.rs` 227-232 says the tile and its merge pass are gone;
  402-409 still merge. 938-942 claims 2e-7 for the exponential whose own docs say
  4.2e-6. 1580 `im2col_k3_into` has no caller.
- `tts/vits.rs` 967-973 says the flat flow is off by default; it is on.
- `tts/piper_candle.rs` module docs name a converter the loader no longer needs.
- `asr/decoder.rs` 1042 says suppressed entries are skipped; each adds 2^-125.
  `decode_once` has an `else if` whose two arms are the same.
- `asr/diarizer.rs` 384-386: the docs of `embed_windows` sit on `sample_rate`.
- `asr/align.rs` 131-141 builds a list and drops it.
- `asr/text_decoder.rs` near 1133 says the kernel declines a half-precision cache;
  it serves one.
- `ffai-core` `fastmath::exp` documents a clamp to [-87, 88]; the code clamps at
  about 86.6 on both sides.

## Built, first batch

Status: counted, see "Results". One commit each, in this
order, on top of the instrument. Where the bits should hold, the anchors of every
mode must stay as they are; the one exception is marked.

| Id | Vein | What changed | Mode | Bits | Test |
|---|---|---|---|---|---|
| v08a | V08 | exact GELU of the aligner in eight lanes | align | same | `gelu_erf_into_matches_scalar`, `gelu_erf_wide_matches_scalar` (both in `ffai-core`) |
| v10a | V10 | leaky relu of the voice decoder compiled with FMA, no library call | tts | same | `leaky_twins_match_scalar` |
| v10b | V10 | Whisper's GELU span compiled with FMA, no library call | asr, asr30 | same | `gelu_span_matches_scalar` |
| v02a | V02 | speaker convolutions as one product over channel rows | diarize | same | `conv1d_rows_matches_candle` |
| v06c | V06 | vocabulary kernel takes its block length as a constant | asr, asr30 | same | `grouped_and_paired_kernels_match_legacy_bitwise` |
| v07a | V07 | vocabulary row loop compiled with its kernel's features | asr, asr30 | same | `grouped_and_paired_kernels_match_legacy_bitwise` |
| v14b | V14 | vocabulary weights stored eight rows to a tile | asr, asr30 | same | `grouped_rows_match_legacy_rows_bitwise` |
| v04a | V04 | pooling context: the statistics go through the net once | diarize | **float-close** | `context_split_matches_the_concatenation`, 2e-5 of the largest output |
| v09b | V09 | layer norm sums eight rows in lanes | asr, asr30, align | same | `lanes_match_candle_bitwise` |
| v11a | V11 | cross-attention cache narrowed to half precision in lanes | asr, asr30 | same | `to_f16_matches_scalar` |
| v13d | V13 | no packed weights for the convolutions that never read them | voice | same | `the_packed_copy_belongs_to_plain_convs_only` |
| v05c | V05 | clustering keeps averages and nearest neighbours a merge does not touch | cluster | same labels | `merge_closest_matches_the_reference_loop` |
| v12a | V12 | mel filters multiply only where they have weight | mel, asr, asr30 | same with FMA | `projection_over_the_support_matches_scalar`, 2e-6 relative; `tests/oracle_mel.rs` |
| v03c | V03 | phoneme ids from a table by codepoint | phon, tts | same | `table_matches_the_string_map` |
| v15b | V15 | pronunciation rules match on symbol numbers, not strings | phon, tts | same | `symbol_indices_match_their_names`, `a_consonant_without_a_rule_is_its_own_letter` |
| v01e | V01 | text encoder's column matrix written once, input read in place | tts | same | `im2col_k3_writes_every_element`, `conv1d_k3_gemm_matches_candle` |

To look at when the counts are in:

- v04a moves the `embed` checksum of `diarize`. The speaker turns must not move.
- v05c pays for the time with memory: half a matrix more while it clusters.
- v12a on a CPU without FMA adds products that are rounded first, as the matrix
  product did there; the last bit may differ.
- v06c, v07a and v14b touch one kernel. A loss in one may be repaid by the next, so
  read the three together before dropping any.

Fixed after the wins, each in its own commit: `fast_gelu` read a strided tensor as
if it were dense and now refuses it; the stale comments and dead statements listed
above, all but the one in `ffai-core`, whose file other crates share.

Not built in this batch, next in order: v08b, v04c, v02g, v09a, v14c, v11b, v13a,
v05a, v03b, v12b.

## Round 2: built

Status: counted, see "Results". Every commit is type-checked for x86-64; for aarch64
and wasm32 only the last of the changes is, library alone, wasm32 without the default
features (their download client does not build there). No kernel has run on either.

### Repairs of the first batch

| Id | Repairs | What |
|---|---|---|
| v05c-fix | v05c | a tie in the clustering update no longer compares floats with `==`, which the lints refuse |
| (docs) | the comment fix | the gate's tanh is off by less than 2e-6, not 3.6e-5; the test's bounds are ten times tighter |
| v04a-fix | v04a, v02a | a test takes both forms of the pooling context to the pooled vector at the real width: under 1e-5 of its length apart, cosine distance under 1e-9; the speaker convolutions are asked for the bits, not for 2e-5 |

### New changes

One commit each, in this order. All claim the same bits; for v12c that means the same
bits on every row its test measures, not on every row there could be (see the review
below). The veins are as they were booked after that review.

| Id | Vein | What changed | Mode | Estimate | Test |
|---|---|---|---|---|---|
| v08b | V08 | the transposed convolutions' multiply-add loop in eight lanes | tts | 13 % | `transpose_channel_matches_every_tap` |
| v04b | V04 | the taps of a phase are stepped to, not tested for | tts | 1.6 % | `transpose_channel_matches_every_tap` and the tests against the framework |
| v09a | V09 | frame energies of eight frames, one per lane | vad only | 55 % of vad, 0.02 % of a transcription | `square_sums_matches_scalar` |
| v04c | V04 | a phone's symbol from two tables by letter, no binary search | lex | 20 % | `parse_matches_the_search` |
| v03b | V03 | the dictionary's phones in one list, the map sized up front | lex | 10 % | `load_matches_word_by_word` |
| v11b | V02 | the dictionary's text read in place when it is ASCII | lex | 10 % | `load_matches_word_by_word` (both forms) |
| v15a | V15 | a short hash for the word tables, whose keys are the crate's own | lex, phon | 5-10 % | `different_words_hash_apart`, `pairs_keep_their_boundary_and_order` |
| v13b | V05 | a word of the sentence is looked up once, not twice | phon | 3 % | `a_function_word_always_has_a_form` and the phonemizer's own tests |
| v14c | V14 | encoder self-attention in tiles of six rows | asr30, asr | 2-3 % | `tiles_match_scalar_bitwise` |
| v06b | V06 | the mel frame loop walks slices of known length | mel | 8 % | `tests/oracle_mel.rs` |
| v07b | V07 | the half precision product loops over its rows inside the kernel | asr | 0.2 % | `rows_match_scalar_bitwise` |
| v12c | V12 | no second sum over text entries that are all suppressed | asr | 0.3 % | `mass_after_the_timestamp_rule_matches_the_whole_sum` |
| v02c | V02 | the aligner's positional convolution copies its windows as slices | align | 2 % | `pos_conv_by_slices_matches_the_convolution` |
| v05a | V05 | relu and batch norm of the speaker blocks in one pass | diarize | 2 % | `relu_norm_matches_the_five_ops` |
| v01c | V01 | stage buffers of the voice decoder and the flow are not cleared first | tts | 0.03-0.9 % | `refill_writes_a_new_buffer_and_then_the_same_one` |

The estimates are the map's, made by reading; the census of the baseline was not in
when these were built, so none of them could be ranked by it.

What aarch64 and wasm32 do: v08b and v05a run the same body in their own four
lanes; v09a, v14c and v07b keep the paths they had.

### Coverage of the veins

| Vein | Changes on the chain | Weak point |
|---|---|---|
| V01 | v01e + v01c, one win | **one short**: one remedy in one file and one mode; report the summed delta, and only the part the census shows as clearing memory; the input copy v01e takes away is V02 |
| V02 | v02a, v02c, v11b | v02a and v02c share the diagnosis (windows gathered element by element), not the remedy |
| V03 | v03c, v03b | |
| V04 | v04a, v04b, v04c | v04a is float-close |
| V05 | v05c, v05a, v13b | |
| V06 | v06c, v06b | v06c is overtaken by v14b |
| V07 | v07a + v07b, one win | **one short**: one remedy in one mode; v07a is overtaken by v14b, v07b is thin |
| V08 | v08a, v08b | |
| V09 | v09b, v09a | v09a counts on `vad` alone |
| V10 | v10a, v10b | the closest call: one patch (a fused multiply-add as a library call) on two kernels in two modes; a third commit of it would not count |
| V11 | v11a | **one short** since v11b moved |
| V12 | v12a, v12c | v12c pays only on tokens where a timestamp is forced |
| V13 | v13d | **one short** since v13b moved; v13a is a true candidate; v13d has to be read on the anchors of `voice` and `tts` together |
| V14 | v14b, v14c | |
| V15 | v15b, v15a | v15b used up v04d |

v06c, v07a and v14b replace one another in one kernel: report them as a chain, and
never add v14b against the first baseline to the other two.

Fixed after the wins, with a test that fails without it: a typographic apostrophe
split the word, so the voice read `don’t` as "don" and the letter t; and a sentence
opening with a typographic quote was not cut from the one before. The three
tests were run with the fix taken back, and fail there as they must. The fix
itself had two faults, repaired below.

Not built, next in order: v13a, and a second change each for V01, V07 and V11, which
the review left one short; then v02b, v09c, v10h (the speaker pooling's softmax),
v02g, v05b, v06a, v12b. v10c only as far as it is more than the patch of v10a and
v10b.

## Review of round 2: rulings and repairs

Every finding was checked against the code; none was refused. Status of the repairs:
in the branch, and its tests pass.

| Finding | Ruling | Repair |
|---|---|---|
| `5’10”` became the one word "five'ten" | right, and an old fault of the ASCII `5'10"` | `quote-fix-a`: in front of a digit the mark is a space, in every spelling. Tests `an_apostrophe_does_not_join_two_numbers`, `a_mark_between_numbers_separates_them` |
| `canoe’s` lost the dictionary's word | right; 6,292 of 117,493 plain words have a possessive listed | `possessive-fix`: the stem is looked up and the plural sound put behind it. Test `an_unlisted_possessive_keeps_the_word` |
| v12c: "to a sum of at least 1" | right: the 50,000 smallest values come first. A crafted chain of ties can move the last bits of the log probability, never the token | comments corrected. The commit's "bit for bit" reads: on every measured row, `mass_after_the_timestamp_rule_matches_the_whole_sum` being the oracle |
| v04b: the test never calls the kernel | right, and the bit test of v08b ran one body on both sides | the loop that asks every tap is the oracle now, by bits, for the dispatched kernel and the plain body: `transpose_channel_matches_every_tap` takes the place of both tests |
| the `lex` anchor hashed eight words | right | the instrument hashes the phones behind every line of the dictionary, outside the region, in a field of its own |
| v14c: comments still said 4x16 | right | corrected |
| v13b is not V13 | right: both lookups were read, one repeats the other | booked under V05 |
| v11b is not V11 | right: the text was copied, no value changed its representation | booked under V02 |
| v09a is no win in a transcription | right: about 190 frames, at most 0.2 M of 1.0-1.3 G | credited on `vad` alone |

Same idea or not: v07a and v07b are one win, v01e and v01c are one win. v02a and v02c,
v10a and v10b, v08b and v04b, v09a and v09b, v06b and v06c are two each. v04c, v03b,
v11b and v15a are four, each against the commit before it; their shares of the first
`lex` total do not add up.

To look at when the results are in:

- `phon` and `tts` must keep their anchors through both apostrophe repairs: the 200
  sentences have no digit, and all three of their possessives are listed.
- The `lex` line has a new field, so it cannot equal an older one as a whole. The old
  loader was run under the new instrument beside the tip: the two agree over all
  126,052 words.
- The branch `red3-r3` takes the first tap, the digit rule and the stem back; the four
  new tests must fail there, and with them the comparison of the upsamplers with the
  framework.
- How sure the possessive rule is: of the 6,352 possessives the dictionary lists
  beside their stem, 5,900 are the stem's phones and exactly the sound the rule adds.
  Most of the others give the stem itself other phones, a few another ending.

Seen on the way, not changed: a plural in `-ies` keeps a long vowel (`ladies` is
lˈeɪdiːz, the reference says lˈeɪdiz), and so does a listed possessive such as
`city's`; a listed possessive after a sibilant has ɪz or əz where the rule has ᵻz.
