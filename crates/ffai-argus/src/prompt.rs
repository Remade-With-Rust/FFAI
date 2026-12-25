//! Sequence assembly: turning an image + a question into the exact token
//! sequence the model was trained on.
//!
//! Step 4 of `docs/plans/argus-launch-plan.md`. §3.3 names this
//!
//! > "the actual 'multimodal' step and the one most likely to be silently
//! > wrong (wrong offset = plausible but degraded output)"
//!
//! and §2.2 calls the chat template "the highest-risk silent failure in the
//! whole build". That is not a guess — §7 measured it on this model: **43 of
//! 50 answers changed on identical weights**, from prompt formatting alone,
//! with nothing raising an error.
//!
//! So this module is gated on TOKEN IDS, not on a tolerance. Ids are integers:
//! they match the reference exactly or they do not.
//!
//! # The layout, read off the reference rather than guessed
//!
//! `corpora/refs/dump_smolvlm_prompt.py` dumps what the real processor
//! produces. For a 512x512 image at `scale_factor` 4 that is 1142 tokens:
//!
//! ```text
//! <|im_start|>User:
//!   <fake_token_around_image><row_1_col_1>[64 x <image>]
//!   <fake_token_around_image><row_1_col_2>[64 x <image>]
//!   ...                                                     16 tiles, ROW-MAJOR
//!   <fake_token_around_image><row_4_col_4>[64 x <image>]
//!   "\n\n"
//!   <fake_token_around_image><global-img>[64 x <image>]      the thumbnail is LAST
//!   <fake_token_around_image>
//!   {question}<end_of_utterance>\nAssistant:
//! ```
//!
//! Two details that a reasonable person would get wrong by guessing, and which
//! would produce fluent-but-degraded output rather than an error:
//!
//! * **The global thumbnail comes LAST**, after all 16 tiles — not first, as
//!   "a thumbnail then the detail" would suggest.
//! * **There is a bare `\n\n` between the tile grid and the thumbnail**, and a
//!   closing `<fake_token_around_image>` after the thumbnail before the text.
//!   The `<fake_token_around_image>` count is the check: 16 + 1 + 1 = **18**,
//!   which is what the reference dump reports.

/// The pieces of the layout that vary by checkpoint, read from `config.json`
/// and the processor rather than hard-coded.
#[derive(Debug, Clone)]
pub struct PromptLayout {
    /// Repeated `tokens_per_tile` times per image block.
    pub image_token: String,
    /// Wraps every image block and closes the run.
    pub fake_token: String,
    /// Marks the global thumbnail's block.
    pub global_token: String,
    /// `<row_{r}_col_{c}>`, 1-based.
    pub row_col_fmt: fn(usize, usize) -> String,
    /// `(image_size / patch_size)^2 / scale_factor^2` — 64 for SmolVLM-256M.
    pub tokens_per_tile: usize,
}

impl Default for PromptLayout {
    fn default() -> Self {
        Self {
            image_token: "<image>".into(),
            fake_token: "<fake_token_around_image>".into(),
            global_token: "<global-img>".into(),
            row_col_fmt: |r, c| format!("<row_{r}_col_{c}>"),
            tokens_per_tile: 64,
        }
    }
}

impl PromptLayout {
    /// Derive `tokens_per_tile` from the vision geometry.
    ///
    /// Computed rather than constant: it is
    /// `(image_size / patch_size)^2 / scale_factor^2`, so a different `SmolVLM`
    /// size changes it and a hard-coded 64 would be silently wrong there — the
    /// same class of defect this whole module is guarding against.
    #[must_use]
    pub const fn with_geometry(
        mut self,
        image_size: usize,
        patch_size: usize,
        scale_factor: usize,
    ) -> Self {
        let side = image_size / patch_size;
        self.tokens_per_tile = (side * side) / (scale_factor * scale_factor);
        self
    }

    /// The image-block run: 16 tiles row-major, then `\n\n`, then the global
    /// thumbnail, then a closing fake token.
    ///
    /// `rows`/`cols` describe the tile grid the preprocessor chose. `rows == 0`
    /// means the image was small enough that only the thumbnail exists — the
    /// reference emits just the global block then, with no grid and no `\n\n`.
    #[must_use]
    pub fn image_block(&self, rows: usize, cols: usize) -> String {
        let imgs = self.image_token.repeat(self.tokens_per_tile);
        let mut s = String::new();
        for r in 1..=rows {
            for c in 1..=cols {
                s.push_str(&self.fake_token);
                s.push_str(&(self.row_col_fmt)(r, c));
                s.push_str(&imgs);
            }
            // EVERY row of the grid is newline-terminated, including the last.
            //
            // Found by the token gate rather than by reading. The first
            // assembly omitted these and produced 1139 tokens against the
            // reference's 1142 — three missing terminators, one each for rows
            // 1..3. The fourth was invisible to a structural read because it
            // MERGES with the separator below into a single `\n\n` token, so
            // inspecting the reference's token stream showed one `ĊĊ` and
            // suggested one separator where there are in fact two newlines.
            s.push('\n');
        }
        if rows > 0 {
            // One more before the thumbnail. Adjacent to the final row's
            // terminator this becomes `\n\n`, which the tokenizer emits as the
            // single token the earlier read saw.
            s.push('\n');
        }
        s.push_str(&self.fake_token);
        s.push_str(&self.global_token);
        s.push_str(&imgs);
        s.push_str(&self.fake_token);
        s
    }

    /// The full user turn, chat template included.
    ///
    /// The template is `SmolVLM`'s own — `<|im_start|>User:` … `Assistant:` — and
    /// it is written here only because the tokenizer's Jinja template is not
    /// available to this crate. It is checked against the reference's own
    /// output, which is the only thing that makes writing it acceptable at all.
    #[must_use]
    pub fn user_turn(&self, question: &str, rows: usize, cols: usize) -> String {
        format!(
            "<|im_start|>User:{}{question}<end_of_utterance>\nAssistant:",
            self.image_block(rows, cols)
        )
    }
}

/// How many image tokens a prompt should contain for a given grid.
///
/// The arithmetic the assembly must satisfy, kept separate so a test can state
/// it independently of the string building: every tile plus the global
/// thumbnail contributes `tokens_per_tile`.
#[must_use]
pub const fn expected_image_tokens(layout: &PromptLayout, rows: usize, cols: usize) -> usize {
    (rows * cols + 1) * layout.tokens_per_tile
}

/// How many `<fake_token_around_image>` a prompt should contain.
///
/// One before each tile, one before the thumbnail, one closing the run. The
/// count is a cheap structural check that catches a dropped separator, which a
/// token-count check alone would not.
#[must_use]
pub const fn expected_fake_tokens(rows: usize, cols: usize) -> usize {
    rows * cols + 2
}

/// Splice image embeddings into the text embedding sequence.
///
/// This is §3.3's "actual multimodal step". The reference implements it as a
/// `masked_scatter`: every position where `input_ids == image_token_id` takes
/// the next vector from the image hidden states, in order.
///
/// # Why it is written as an explicit walk rather than a clever gather
///
/// The failure this guards against is an OFF-BY-ONE, and an off-by-one here
/// does not crash — it shifts every image block by one position and yields
/// fluent, plausible, degraded output. So the walk is deliberately literal,
/// and it **fails loudly on any count mismatch** instead of truncating to the
/// shorter of the two, which is exactly how a silent misalignment would enter.
///
/// `image_hidden` is `(tiles, tokens_per_tile, dim)` or any shape whose
/// flattened row count equals the number of image positions; it is consumed in
/// row-major order, matching `masked_scatter` on a contiguous tensor.
///
/// # Errors
/// If the number of image positions differs from the number of supplied image
/// vectors, or if the dimensions disagree.
pub fn merge_image_embeddings(
    text_embeds: &candle_core::Tensor,
    image_hidden: &candle_core::Tensor,
    input_ids: &[i64],
    image_token_id: i64,
) -> candle_core::Result<candle_core::Tensor> {
    use candle_core::Tensor;

    let (batch, seq, dim) = text_embeds.dims3()?;
    if batch != 1 {
        candle_core::bail!("merge expects batch 1, got {batch}");
    }
    if seq != input_ids.len() {
        candle_core::bail!(
            "input_ids has {} tokens but text_embeds has {seq} positions",
            input_ids.len()
        );
    }
    // Flatten the image side to (n_vectors, dim) so tiles are consumed in
    // order, exactly as a contiguous masked_scatter would.
    let img = image_hidden.flatten_to(image_hidden.rank() - 2)?;
    let (n_img, img_dim) = img.dims2()?;
    if img_dim != dim {
        candle_core::bail!("image vectors are {img_dim}-dim but text embeds are {dim}-dim");
    }
    let positions: Vec<usize> = input_ids
        .iter()
        .enumerate()
        .filter(|&(_, &t)| t == image_token_id)
        .map(|(i, _)| i)
        .collect();
    if positions.len() != n_img {
        candle_core::bail!(
            "{} image positions in the prompt but {n_img} image vectors supplied — \
             a mismatch here would misalign every block that follows, so it is an \
             error rather than a truncation",
            positions.len()
        );
    }

    // Build the merged sequence row by row. `index_select` on the text side
    // plus a scatter would be terser; this is chosen for auditability, and the
    // sequence is ~1k rows so the cost is irrelevant next to a vision tower.
    // ONE output buffer, one row copy per position. The form this replaces
    // made a `Tensor::i` view per position (a tensor, a layout, an Arc bump)
    // and then `Tensor::stack`ed ~1142 of them; the floats are the same.
    let text = text_embeds.contiguous()?;
    let img = img.contiguous()?;
    let (ts, tl) = text.storage_and_layout();
    let (is, il) = img.storage_and_layout();
    let (
        candle_core::Storage::Cpu(candle_core::CpuStorage::F32(tv)),
        candle_core::Storage::Cpu(candle_core::CpuStorage::F32(iv)),
        Some((to, _)),
        Some((io, _)),
    ) = (&*ts, &*is, tl.contiguous_offsets(), il.contiguous_offsets())
    else {
        candle_core::bail!("merge expects contiguous f32 CPU tensors");
    };
    let mut out: Vec<f32> = Vec::with_capacity(seq * dim);
    let mut next = 0usize;
    for (i, &tok) in input_ids.iter().enumerate() {
        let src = if tok == image_token_id {
            next += 1;
            &iv[io + (next - 1) * dim..io + next * dim]
        } else {
            &tv[to + i * dim..to + (i + 1) * dim]
        };
        out.extend_from_slice(src);
    }
    debug_assert_eq!(next, n_img, "every image vector must be consumed");
    let device = text_embeds.device().clone();
    drop((ts, is));
    Tensor::from_vec(out, (1, seq, dim), &device)
}

/// [`merge_image_embeddings`] for `text_rows` that hold ONLY the text
/// positions' embeddings, in order — the image positions' rows were never
/// looked up. Same output as embedding every id and merging.
///
/// # Errors
/// If the counts disagree with `input_ids`.
pub fn merge_compact(
    text_rows: &candle_core::Tensor,
    image_hidden: &candle_core::Tensor,
    input_ids: &[i64],
    image_token_id: i64,
) -> candle_core::Result<candle_core::Tensor> {
    use candle_core::Tensor;
    let tr = text_rows.flatten_to(text_rows.rank() - 2)?.contiguous()?;
    let img = image_hidden.flatten_to(image_hidden.rank() - 2)?.contiguous()?;
    let (n_text, dim) = tr.dims2()?;
    let (n_img, img_dim) = img.dims2()?;
    let n_img_pos = input_ids.iter().filter(|&&t| t == image_token_id).count();
    if img_dim != dim || n_img_pos != n_img || n_text + n_img != input_ids.len() {
        candle_core::bail!(
            "merge: {n_text} text rows + {n_img} image vectors for {} ids ({n_img_pos} image positions)",
            input_ids.len()
        );
    }
    let (ts, tl) = tr.storage_and_layout();
    let (is, il) = img.storage_and_layout();
    let (
        candle_core::Storage::Cpu(candle_core::CpuStorage::F32(tv)),
        candle_core::Storage::Cpu(candle_core::CpuStorage::F32(iv)),
        Some((to, _)),
        Some((io, _)),
    ) = (&*ts, &*is, tl.contiguous_offsets(), il.contiguous_offsets())
    else {
        candle_core::bail!("merge expects contiguous f32 CPU tensors");
    };
    let mut out: Vec<f32> = Vec::with_capacity(input_ids.len() * dim);
    let (mut ti, mut ii) = (0usize, 0usize);
    for &tok in input_ids {
        let src = if tok == image_token_id {
            ii += 1;
            &iv[io + (ii - 1) * dim..io + ii * dim]
        } else {
            ti += 1;
            &tv[to + (ti - 1) * dim..to + ti * dim]
        };
        out.extend_from_slice(src);
    }
    let device = text_rows.device().clone();
    drop((ts, is));
    Tensor::from_vec(out, (1, input_ids.len(), dim), &device)
}

/// One stretch of an assembled prompt.
///
/// A 17-tile still is 1142 tokens and 1088 of them are `<image>`, in runs of
/// 64 whose places the tokenizer has already said. Carrying the runs spares
/// every later step a walk over the ids to find them again.
///
/// Eight bytes, so that the list of a whole prompt stays among the small
/// allocations, which an allocator hands out from a list and not by a search.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Slot {
    /// A text or marker token.
    Id(u32),
    /// This many consecutive `<image>` positions.
    Image(u32),
}

/// Append tokenizer output to `slots`, joining neighbouring `<image>` tokens.
pub(crate) fn push_ids(slots: &mut Vec<Slot>, ids: &[u32], image_token_id: u32) {
    for &id in ids {
        if id != image_token_id {
            slots.push(Slot::Id(id));
        } else if let Some(Slot::Image(n)) = slots.last_mut() {
            *n += 1;
        } else {
            slots.push(Slot::Image(1));
        }
    }
}

/// How many `(text, image)` positions a prompt holds.
pub(crate) fn count_slots(slots: &[Slot]) -> (usize, usize) {
    slots.iter().fold((0, 0), |(text, image), slot| match slot {
        Slot::Id(_) => (text + 1, image),
        Slot::Image(n) => (text, image + *n as usize),
    })
}

/// Where [`merge_blocks`] finds a text position's vector.
#[derive(Clone, Copy)]
pub(crate) enum TextRows<'a> {
    /// The `(vocab, dim)` embedding table: a token's row is its id. Looking the
    /// ids up into a tensor first wrote every row twice, once into zeroed
    /// memory and once into the prompt.
    Table(&'a candle_core::Tensor),
    /// One row a text position, in prompt order, already looked up.
    Embedded(&'a candle_core::Tensor),
}

/// [`merge_compact`] straight from the tower's blocks, one `(tokens, dim)`
/// tensor a tile, in tile order.
///
/// Stacking the blocks into one tensor first copied every image vector once
/// more, 2.5 MB for a 17-tile still, only for the merge to copy it again.
///
/// `counts` is [`count_slots`] of `slots`, which the caller has had to ask for.
///
/// # Errors
/// If the rows and blocks disagree with `counts`, a block is not `dim` wide, or
/// an id is not in the table.
pub(crate) fn merge_blocks(
    text_rows: TextRows<'_>,
    blocks: &[candle_core::Tensor],
    slots: &[Slot],
    counts: (usize, usize),
) -> candle_core::Result<candle_core::Tensor> {
    use candle_core::Tensor;
    let (TextRows::Table(rows) | TextRows::Embedded(rows)) = text_rows;
    let tr = rows.flatten_to(rows.rank() - 2)?.contiguous()?;
    let (n_rows, dim) = tr.dims2()?;
    let blocks = blocks.iter().map(Tensor::contiguous).collect::<candle_core::Result<Vec<_>>>()?;
    let mut n_img = 0;
    for b in &blocks {
        let (n, d) = b.dims2()?;
        if d != dim {
            candle_core::bail!("image vectors are {d}-dim but text embeds are {dim}-dim");
        }
        n_img += n;
    }
    let (n_text, n_img_pos) = counts;
    if n_img_pos != n_img || (matches!(text_rows, TextRows::Embedded(_)) && n_rows != n_text) {
        candle_core::bail!(
            "merge: {n_rows} text rows + {n_img} image vectors for {n_text} text and {n_img_pos} image positions"
        );
    }
    let positions = n_text + n_img;
    let (ts, tl) = tr.storage_and_layout();
    let text = host_f32(&ts, tl)?;
    let held: Vec<_> = blocks.iter().map(Tensor::storage_and_layout).collect();
    let imgs = held.iter().map(|(s, l)| host_f32(s, l)).collect::<candle_core::Result<Vec<_>>>()?;
    let mut image = imgs.iter().flat_map(|b| b.chunks_exact(dim));
    let mut out: Vec<f32> = Vec::with_capacity(positions * dim);
    let mut seen = 0;
    for &slot in slots {
        match slot {
            Slot::Id(id) => {
                let at = match text_rows {
                    TextRows::Table(_) => id as usize,
                    TextRows::Embedded(_) => seen,
                };
                seen += 1;
                let Some(row) = text.get(at * dim..(at + 1) * dim) else {
                    candle_core::bail!("merge: token id {id} is not in the {n_rows}-row embedding table");
                };
                out.extend_from_slice(row);
            }
            // A vector at a time, because a run need not end where a block does.
            Slot::Image(n) => {
                for row in image.by_ref().take(n as usize) {
                    out.extend_from_slice(row);
                }
            }
        }
    }
    Tensor::from_vec(out, (1, positions, dim), rows.device())
}

/// The floats of a contiguous CPU `f32` tensor, where they lie.
fn host_f32<'a>(
    storage: &'a candle_core::Storage,
    layout: &candle_core::Layout,
) -> candle_core::Result<&'a [f32]> {
    match (storage, layout.contiguous_offsets()) {
        (candle_core::Storage::Cpu(candle_core::CpuStorage::F32(v)), Some((o, e))) => Ok(&v[o..e]),
        _ => candle_core::bail!("merge expects contiguous f32 CPU tensors"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{Device, Tensor};

    /// `blocks` image tiles of `per` vectors between text runs, as (text rows,
    /// tiles, ids). Every row is distinct, so a shifted copy cannot pass.
    fn fixture(tiles: usize, per: usize, dim: usize) -> (Tensor, Vec<Tensor>, Vec<i64>) {
        let d = Device::Cpu;
        let mut ids = vec![1i64, 2];
        for t in 0..tiles {
            ids.push(10 + t as i64);
            ids.extend(std::iter::repeat_n(99, per));
        }
        ids.extend([3, 4, 5]);
        let n_text = ids.iter().filter(|&&i| i != 99).count();
        let text = Tensor::arange(0f32, (n_text * dim) as f32, &d).expect("text");
        let img = Tensor::arange(1e5f32, 1e5 + (tiles * per * dim) as f32, &d).expect("img");
        let img = img.reshape((tiles, per, dim)).expect("tiles");
        // Views at an offset into one tensor, as the tower's tiles can be.
        let blocks = (0..tiles).map(|t| img.get(t).expect("block")).collect();
        (text.reshape((1, n_text, dim)).expect("rows"), blocks, ids)
    }

    /// The same prompt as the engine holds it, 99 being `<image>`.
    fn slots(ids: &[i64]) -> Vec<Slot> {
        let ids: Vec<u32> = ids.iter().map(|&i| i as u32).collect();
        let mut s = Vec::new();
        // In two parts, split inside a run where there is one: runs must join.
        let cut = ids.iter().position(|&i| i == 99).map_or(0, |p| p + 1);
        push_ids(&mut s, &ids[..cut], 99);
        push_ids(&mut s, &ids[cut..], 99);
        s
    }

    fn merge(rows: TextRows<'_>, blocks: &[Tensor], ids: &[i64]) -> candle_core::Result<Tensor> {
        let s = slots(ids);
        merge_blocks(rows, blocks, &s, count_slots(&s))
    }

    fn bits(t: &Tensor) -> Vec<u32> {
        let v = t.flatten_all().expect("flat").to_vec1::<f32>().expect("vec");
        v.into_iter().map(f32::to_bits).collect()
    }

    #[test]
    fn merging_from_the_blocks_matches_merging_from_their_stack() {
        for (tiles, per, dim) in [(1, 4, 3), (5, 7, 8), (17, 64, 24)] {
            let (text, blocks, ids) = fixture(tiles, per, dim);
            let stacked = Tensor::stack(&blocks, 0).expect("stack");
            let want = merge_compact(&text, &stacked, &ids, 99).expect("stacked");
            let got = merge(TextRows::Embedded(&text), &blocks, &ids).expect("blocks");
            assert_eq!(got.dims(), want.dims());
            assert_eq!(bits(&got), bits(&want), "{tiles} tiles of {per}");
        }
    }

    #[test]
    fn rows_read_from_the_table_match_rows_embedded_first() {
        let (_, blocks, ids) = fixture(5, 7, 8);
        let table = Tensor::rand(-1f32, 1.0, (40, 8), &Device::Cpu).expect("table");
        let text_ids: Vec<u32> = ids.iter().filter(|&&i| i != 99).map(|&i| i as u32).collect();
        let n = text_ids.len();
        let picked = Tensor::from_vec(text_ids, n, &Device::Cpu).expect("ids");
        let embedded = table.index_select(&picked, 0).expect("lookup").unsqueeze(0).expect("batch");
        let want = merge(TextRows::Embedded(&embedded), &blocks, &ids).expect("embedded");
        let got = merge(TextRows::Table(&table), &blocks, &ids).expect("table");
        assert_eq!(bits(&got), bits(&want));

        let mut ids = ids;
        ids[0] = 40;
        let e = merge(TextRows::Table(&table), &blocks, &ids).expect_err("id 40 of 40");
        assert!(e.to_string().contains("token id 40"), "{e}");
    }

    #[test]
    fn image_tokens_become_runs_and_nothing_is_lost() {
        let (_, _, ids) = fixture(3, 4, 6);
        let s = slots(&ids);
        assert_eq!(s[..4], [Slot::Id(1), Slot::Id(2), Slot::Id(10), Slot::Image(4)]);
        assert_eq!(count_slots(&s), (ids.len() - 12, 12));
        let back: Vec<i64> = s
            .iter()
            .flat_map(|slot| match slot {
                Slot::Id(i) => vec![i64::from(*i)],
                Slot::Image(n) => vec![99; *n as usize],
            })
            .collect();
        assert_eq!(back, ids);
        assert_eq!(size_of::<Slot>(), 8);
    }

    #[test]
    fn a_missing_block_is_refused() {
        let (text, blocks, ids) = fixture(3, 4, 6);
        let e = merge(TextRows::Embedded(&text), &blocks[..2], &ids).expect_err("two tiles for three");
        assert!(e.to_string().contains("image positions"), "{e}");
    }

    #[test]
    fn geometry_gives_smolvlm_64_tokens_per_tile() {
        // 512 / 16 = 32 patches a side, 1024 patches, / 4^2 = 64 tokens.
        let l = PromptLayout::default().with_geometry(512, 16, 4);
        assert_eq!(l.tokens_per_tile, 64);
    }

    #[test]
    fn the_block_has_the_counts_the_reference_reports() {
        let l = PromptLayout::default();
        let s = l.image_block(4, 4);
        assert_eq!(
            s.matches("<image>").count(),
            expected_image_tokens(&l, 4, 4),
            "17 blocks of 64"
        );
        assert_eq!(s.matches("<image>").count(), 1088);
        assert_eq!(
            s.matches("<fake_token_around_image>").count(),
            expected_fake_tokens(4, 4),
            "16 tiles + global + closing"
        );
        assert_eq!(s.matches("<fake_token_around_image>").count(), 18);
    }

    /// The ordering detail most likely to be guessed wrong.
    #[test]
    fn the_global_thumbnail_comes_after_every_tile() {
        let s = PromptLayout::default().image_block(4, 4);
        let global = s.find("<global-img>").expect("global marker");
        let last_tile = s.find("<row_4_col_4>").expect("last tile marker");
        assert!(
            global > last_tile,
            "the thumbnail must follow the grid — reversing it produces fluent, \
             degraded output rather than an error"
        );
        // …and there is a bare newline pair between the grid and the thumbnail.
        assert!(s[last_tile..global].contains("\n\n"));
    }

    #[test]
    fn a_thumbnail_only_image_has_no_grid_and_no_separator() {
        let s = PromptLayout::default().image_block(0, 0);
        assert!(!s.contains("<row_"));
        assert!(!s.contains("\n\n"));
        assert_eq!(s.matches("<fake_token_around_image>").count(), 2);
    }

    #[test]
    fn the_user_turn_carries_the_chat_markers() {
        let t = PromptLayout::default().user_turn("What is written in this image?", 4, 4);
        assert!(t.starts_with("<|im_start|>User:"));
        assert!(t.ends_with("<end_of_utterance>\nAssistant:"));
    }
}
