//! Text in and text out: the model file's own byte-level BPE tokenizer
//! (`tokenizer.ggml.model = gpt2`, the Llama 3 pre-tokenizer), its detokenizer, a streaming
//! detokenizer that holds back incomplete UTF-8, and the file's chat template.
//!
//! Encoding, as Hugging Face `tokenizers` and llama.cpp do it for this vocabulary:
//!
//! 1. Special-token strings in the text (`<|eot_id|>`, ...) become their ids; the text between
//!    them is encoded normally.
//! 2. The Llama 3 split ([`split_llama3`]) cuts each piece into words.
//! 3. Each word's bytes map to GPT-2's printable byte alphabet. A word that is itself in the
//!    vocabulary is one token (Llama 3 sets `ignore_merges`); otherwise the lowest-ranked
//!    adjacent pair merges first, leftmost on a tie, until no pair has a rank.
//!
//! Gated on reference data from two independent oracles (Hugging Face and bitnet.cpp's server).

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::hash::{BuildHasherDefault, Hasher};

use rusty_ternary::gguf::{Gguf, Value};
use unicode_general_category::{GeneralCategory, get_general_category};

/// What can go wrong reading a tokenizer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TokenizerError(pub String);

impl std::fmt::Display for TokenizerError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for TokenizerError {}

fn err(s: impl Into<String>) -> TokenizerError {
    TokenizerError(s.into())
}

/// `tokenizer.ggml.token_type` values that are special (matched whole in text, never merged).
const TYPE_CONTROL: u64 = 3;
const TYPE_USER_DEFINED: u64 = 4;

/// The tokenizer's tables: hashed by [`Fold`].
type Table<K, V> = HashMap<K, V, BuildHasherDefault<Fold>>;

/// A hash of a few multiplies for the tokenizer's short keys, where the standard one keeps a
/// secret and pays for it at every lookup. No secret is needed: only the model file puts keys into
/// these tables, and a text's words are looked up, never stored.
///
/// The price: keys that all hash alike are cheap to make, and `n` of them cost time in the square
/// of `n` to load, then up to `n` comparisons for each lookup that meets them. So a hostile model
/// file can stall whoever loads it, though never change a result (the tables still compare whole
/// keys). That is accepted because a model file is trusted here, as its weights are; a caller who
/// loads files from strangers needs a keyed hash instead.
#[derive(Clone)]
struct Fold(u64);

/// An odd constant with no pattern in its bits (`2^64` over the golden ratio).
const GOLDEN: u64 = 0x9e37_79b9_7f4a_7c15;

impl Default for Fold {
    fn default() -> Self {
        // Pi's digits: any value that is not zero.
        Self(0x243f_6a88_85a3_08d3)
    }
}

impl Fold {
    /// Fold the 128-bit product, so every bit of `x` reaches the low bits a table starts at and
    /// the high ones it tags with.
    #[inline]
    fn mix(&mut self, x: u64) {
        let p = u128::from(self.0 ^ x) * u128::from(GOLDEN);
        #[expect(clippy::cast_possible_truncation, reason = "the two halves")]
        let (low, high) = (p as u64, (p >> 64) as u64);
        self.0 = low ^ high;
    }
}

impl Hasher for Fold {
    #[inline]
    fn write(&mut self, b: &[u8]) {
        let n = b.len();
        self.0 = self
            .0
            .wrapping_add((n as u64).wrapping_mul(0xd6e8_feb8_6659_fd93));
        // Eight bytes a step; the last step reads back over bytes already in, not a short tail.
        if let Some(last) = b.last_chunk::<8>() {
            for word in b[..n - 1].as_chunks::<8>().0 {
                self.mix(u64::from_le_bytes(*word));
            }
            self.mix(u64::from_le_bytes(*last));
        } else if let (Some(a), Some(z)) = (b.first_chunk::<4>(), b.last_chunk::<4>()) {
            self.mix(u64::from(u32::from_le_bytes(*a)) | u64::from(u32::from_le_bytes(*z)) << 32);
        } else if n > 0 {
            self.mix(u64::from(b[0]) | u64::from(b[n / 2]) << 8 | u64::from(b[n - 1]) << 16);
        }
    }

    /// What ends a `str`: the length is in already.
    #[inline]
    fn write_u8(&mut self, x: u8) {
        self.0 = self.0.wrapping_add(u64::from(x));
    }

    #[inline]
    fn write_u32(&mut self, x: u32) {
        self.mix(u64::from(x));
    }

    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
}

/// A model's tokenizer.
#[derive(Debug, Clone)]
pub struct Tokenizer {
    /// Each id's bytes when decoded (a special's own text).
    bytes: Vec<Vec<u8>>,
    /// Token text (GPT-2 byte alphabet) to id.
    vocab: Table<String, u32>,
    /// A mergeable pair of ids to (rank, merged id).
    merges: Table<(u32, u32), (u32, u32)>,
    /// Special-token text to id.
    specials: Table<String, u32>,
    /// Longest special-token text, in chars.
    special_max: usize,
    /// The bytes a special-token text starts with (never a continuation byte).
    special_first: [bool; 256],
    /// Byte to its GPT-2 alphabet char.
    byte_char: [char; 256],
    /// Beginning of text, if the file names one.
    pub bos: Option<u32>,
    /// End of a turn / of text (`tokenizer.ggml.eos_token_id`).
    pub eos: Option<u32>,
    /// Whether to prepend [`Self::bos`] when encoding a prompt.
    pub add_bos: bool,
    /// The file's `tokenizer.chat_template`, if any.
    pub chat_template: Option<String>,
}

/// One word's work space, kept across the words of a text.
#[derive(Default)]
struct WordBuf {
    /// The word in the byte alphabet.
    mapped: String,
    /// Its tokens as pairs merge.
    syms: Vec<u32>,
    /// What each token and the next merge to: (rank, id), [`NO_MERGE`] where they do not.
    pairs: Vec<(u32, u32)>,
}

/// Words of more tokens than this merge through a heap: each merge of a shorter one walks and moves
/// all its pairs, time in the square of its length.
const LONG_WORD: usize = 64;

/// Above every rank.
const NO_MERGE: (u32, u32) = (u32::MAX, 0);

/// GPT-2's map from bytes to printable chars: printable Latin-1 bytes map to themselves, the
/// rest to U+0100 onwards in byte order.
fn byte_alphabet() -> [char; 256] {
    let mut out = ['\0'; 256];
    let mut next = 256u32;
    for b in 0u32..256 {
        let printable =
            (0x21..=0x7e).contains(&b) || (0xa1..=0xac).contains(&b) || (0xae..=0xff).contains(&b);
        let c = if printable {
            b
        } else {
            next += 1;
            next - 1
        };
        out[b as usize] = char::from_u32(c).unwrap_or('\0');
    }
    out
}

/// One past the alphabet's last char: 68 bytes have no printable form of their own.
const ALPHABET_END: usize = 256 + 68;

fn strings<'a>(g: &Gguf<'a>, key: &str) -> Result<Vec<&'a str>, TokenizerError> {
    g.strings(key)
        .map_err(|_| err(format!("no {key} (an array of text)")))
}

impl Tokenizer {
    /// The tokenizer in a model file's metadata.
    ///
    /// # Errors
    /// When the file is not a `GGUF`, or holds no `gpt2` (byte-level BPE) tokenizer.
    pub fn from_gguf(bytes: &[u8]) -> Result<Self, TokenizerError> {
        let g = Gguf::parse_lazy(bytes).map_err(|e| err(format!("not a readable GGUF: {e:?}")))?;
        let model = g
            .get("tokenizer.ggml.model")
            .and_then(Value::as_str)
            .unwrap_or("");
        if model != "gpt2" {
            return Err(err(format!(
                "tokenizer `{model}`: only byte-level BPE (gpt2) is supported"
            )));
        }
        let pre = g
            .get("tokenizer.ggml.pre")
            .and_then(Value::as_str)
            .unwrap_or("");
        if !matches!(pre, "llama-bpe" | "llama3" | "") {
            return Err(err(format!(
                "pre-tokenizer `{pre}`: only llama-bpe is supported"
            )));
        }
        let tokens = strings(&g, "tokenizer.ggml.tokens")?;
        let merges_text = strings(&g, "tokenizer.ggml.merges")?;
        let types: Vec<u64> = g.array("tokenizer.ggml.token_type").map_or_else(
            |_| vec![1; tokens.len()],
            |a| a.iter().map(|v| v.as_u64().unwrap_or(1)).collect(),
        );
        let byte_char = byte_alphabet();
        // The alphabet's inverse, indexed by the char itself.
        let mut char_byte = [None; ALPHABET_END];
        for (b, &c) in (0u8..=255).zip(&byte_char) {
            char_byte[c as usize] = Some(b);
        }
        let mut vocab =
            Table::with_capacity_and_hasher(tokens.len(), BuildHasherDefault::default());
        let mut specials = Table::default();
        let mut bytes = Vec::with_capacity(tokens.len());
        for (i, t) in tokens.iter().enumerate() {
            let id = u32::try_from(i).map_err(|_| err("vocabulary too large"))?;
            let ty = types.get(i).copied().unwrap_or(1);
            if ty == TYPE_CONTROL || ty == TYPE_USER_DEFINED {
                specials.insert((*t).to_owned(), id);
                bytes.push(t.as_bytes().to_vec());
            } else {
                // A normal token is GPT-2 alphabet text; a char outside it is kept as UTF-8.
                let mut b = Vec::with_capacity(t.len());
                for c in t.chars() {
                    match char_byte.get(c as usize) {
                        Some(&Some(x)) => b.push(x),
                        _ => b.extend_from_slice(c.encode_utf8(&mut [0; 4]).as_bytes()),
                    }
                }
                bytes.push(b);
            }
            vocab.insert((*t).to_owned(), id);
        }
        let mut merges =
            Table::with_capacity_and_hasher(merges_text.len(), BuildHasherDefault::default());
        let mut pair = String::new();
        for (rank, m) in merges_text.iter().enumerate() {
            let Some((l, r)) = m.split_once(' ') else {
                continue;
            };
            pair.clear();
            pair.push_str(l);
            pair.push_str(r);
            let (Some(&a), Some(&b), Some(&ab)) =
                (vocab.get(l), vocab.get(r), vocab.get(pair.as_str()))
            else {
                continue;
            };
            let rank = u32::try_from(rank).unwrap_or(u32::MAX);
            merges.entry((a, b)).or_insert((rank, ab));
        }
        let id = |k: &str| {
            g.get(k)
                .and_then(Value::as_u64)
                .and_then(|v| u32::try_from(v).ok())
        };
        let special_max = specials
            .keys()
            .map(|s| s.chars().count())
            .max()
            .unwrap_or(0);
        let mut special_first = [false; 256];
        for b in specials.keys().filter_map(|s| s.bytes().next()) {
            special_first[usize::from(b)] = true;
        }
        Ok(Self {
            bytes,
            vocab,
            merges,
            specials,
            special_max,
            special_first,
            byte_char,
            bos: id("tokenizer.ggml.bos_token_id"),
            eos: id("tokenizer.ggml.eos_token_id"),
            add_bos: !matches!(
                g.get("tokenizer.ggml.add_bos_token"),
                Some(Value::Bool(false))
            ),
            chat_template: g
                .get("tokenizer.chat_template")
                .and_then(Value::as_str)
                .map(str::to_owned),
        })
    }

    /// Vocabulary size.
    #[must_use]
    pub fn len(&self) -> usize {
        self.bytes.len()
    }

    /// Whether the vocabulary is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }

    /// The id of a special token's text (`<|eot_id|>`), if it is one.
    #[must_use]
    pub fn special(&self, text: &str) -> Option<u32> {
        self.specials.get(text).copied()
    }

    /// Encode `text`, special-token strings becoming their ids; with `bos`, [`Self::bos`] first.
    #[must_use]
    pub fn encode(&self, text: &str, bos: bool) -> Vec<u32> {
        let mut out = Vec::new();
        if bos && let Some(b) = self.bos {
            out.push(b);
        }
        let mut buf = WordBuf::default();
        let mut rest = text;
        while !rest.is_empty() {
            match self.next_special(rest) {
                Some((at, len, id)) => {
                    self.encode_plain(&rest[..at], &mut buf, &mut out);
                    out.push(id);
                    rest = &rest[at + len..];
                }
                None => {
                    self.encode_plain(rest, &mut buf, &mut out);
                    break;
                }
            }
        }
        out
    }

    /// The first special-token string in `s`: its byte offset, byte length and id (the longest
    /// at the first position that has one).
    fn next_special(&self, s: &str) -> Option<(usize, usize, u32)> {
        // By bytes: a marked byte starts a char, so `at` is a char boundary.
        for (at, b) in s.bytes().enumerate() {
            if self.special_first[usize::from(b)]
                && let Some((e, id)) = self.special_at_start(&s[at..])
            {
                return Some((at, e, id));
            }
        }
        None
    }

    /// The longest special-token string `tail` starts with: its byte length and id. Out of line:
    /// its registers are not the byte scan's.
    #[cold]
    #[inline(never)]
    fn special_at_start(&self, tail: &str) -> Option<(usize, u32)> {
        // Char boundaries after 1..=special_max chars, longest first.
        let mut ends: Vec<usize> = tail
            .char_indices()
            .map(|(i, ch)| i + ch.len_utf8())
            .take(self.special_max)
            .collect();
        ends.reverse();
        ends.into_iter()
            .find_map(|e| self.specials.get(&tail[..e]).map(|&id| (e, id)))
    }

    fn encode_plain(&self, text: &str, buf: &mut WordBuf, out: &mut Vec<u32>) {
        for word in words(text) {
            self.encode_word(word, buf, out);
        }
    }

    fn encode_word(&self, word: &str, buf: &mut WordBuf, out: &mut Vec<u32>) {
        let WordBuf {
            mapped,
            syms,
            pairs,
        } = buf;
        mapped.clear();
        mapped.extend(word.bytes().map(|b| self.byte_char[b as usize]));
        if let Some(&id) = self.vocab.get(mapped.as_str()) {
            out.push(id);
        } else {
            self.merge_word(mapped, syms, pairs, out);
        }
    }

    /// The tokens of a word that is not one itself. Out of line, as [`Self::special_at_start`] is:
    /// most words are one token, and their path keeps only its own registers.
    #[inline(never)]
    fn merge_word(
        &self,
        mapped: &str,
        syms: &mut Vec<u32>,
        pairs: &mut Vec<(u32, u32)>,
        out: &mut Vec<u32>,
    ) {
        syms.clear();
        syms.extend(
            mapped
                .chars()
                .filter_map(|c| self.vocab.get(c.encode_utf8(&mut [0; 4]) as &str).copied()),
        );
        if syms.len() > LONG_WORD {
            self.merge_long(syms);
            out.extend_from_slice(syms);
            return;
        }
        // Each pair is looked up once, and again only when a merge beside it changes a half.
        let look = |a: u32, b: u32| self.merges.get(&(a, b)).copied().unwrap_or(NO_MERGE);
        pairs.clear();
        pairs.extend(syms.windows(2).map(|p| look(p[0], p[1])));
        // The lowest rank, the leftmost of equals.
        while let Some((i, &(rank, merged))) =
            pairs.iter().enumerate().min_by_key(|(_, pair)| pair.0)
            && rank < NO_MERGE.0
        {
            syms[i] = merged;
            syms.remove(i + 1);
            pairs.remove(i);
            if i > 0 {
                pairs[i - 1] = look(syms[i - 1], merged);
            }
            if i < pairs.len() {
                pairs[i] = look(merged, syms[i + 1]);
            }
        }
        out.extend_from_slice(syms);
    }

    /// [`Self::merge_word`]'s merges for a word of any length, in `n log n`: the lowest rank
    /// first, the leftmost of equals.
    fn merge_long(&self, syms: &mut Vec<u32>) {
        /// In the place of a token that went into the one on its left.
        const GONE: u32 = u32::MAX;
        let n = syms.len();
        // The tokens as a list both ways; `n` and above are its ends.
        let mut next: Vec<usize> = (1..=n).collect();
        let mut prev: Vec<usize> = (0..n).map(|i| i.checked_sub(1).unwrap_or(n)).collect();
        // (rank, the left one's place, the two ids it was ranked for, the merged id).
        let mut heap = BinaryHeap::new();
        let ranked = |syms: &[u32], i: usize, j: usize| {
            let (&a, &b) = (syms.get(i)?, syms.get(j)?);
            let &(rank, merged) = self.merges.get(&(a, b))?;
            Some(Reverse((rank, i, a, b, merged)))
        };
        heap.extend((1..n).filter_map(|j| ranked(syms, j - 1, j)));
        while let Some(Reverse((_, i, a, b, merged))) = heap.pop() {
            let j = next[i];
            // A pair one of whose halves has merged since.
            if syms[i] != a || syms.get(j) != Some(&b) {
                continue;
            }
            syms[i] = merged;
            syms[j] = GONE;
            next[i] = next[j];
            if let Some(p) = prev.get_mut(next[j]) {
                *p = i;
            }
            heap.extend(ranked(syms, prev[i], i));
            heap.extend(ranked(syms, i, next[i]));
        }
        syms.retain(|&s| s != GONE);
    }

    /// The bytes `id` decodes to (a special's own text); empty for an unknown id.
    #[must_use]
    pub fn token_bytes(&self, id: u32) -> &[u8] {
        self.bytes.get(id as usize).map_or(&[], Vec::as_slice)
    }

    /// Decode `ids` to text (invalid UTF-8, as from a cut multi-byte char, becomes U+FFFD).
    #[must_use]
    pub fn decode(&self, ids: &[u32]) -> String {
        let b: Vec<u8> = ids
            .iter()
            .flat_map(|&i| self.token_bytes(i).iter().copied())
            .collect();
        String::from_utf8_lossy(&b).into_owned()
    }

    /// Render a conversation with the file's chat template. `messages` are (role, content).
    ///
    /// # Errors
    /// When the file has no template, or one this renderer does not know.
    pub fn apply_chat_template(
        &self,
        messages: &[(String, String)],
        add_generation_prompt: bool,
    ) -> Result<String, TokenizerError> {
        let t = self
            .chat_template
            .as_deref()
            .ok_or_else(|| err("the model has no chat template"))?;
        if t != BITNET_TEMPLATE {
            return Err(err(
                "chat template not supported by this renderer (only BitNet b1.58 2B-4T's)",
            ));
        }
        let mut s = String::new();
        for (role, content) in messages {
            s.push_str(&capitalize(role));
            s.push_str(": ");
            s.push_str(content.trim());
            s.push_str("<|eot_id|>");
        }
        if add_generation_prompt {
            s.push_str("Assistant: ");
        }
        Ok(s)
    }
}

/// BitNet b1.58 2B-4T's `tokenizer.chat_template`, rendered by [`Tokenizer::apply_chat_template`].
const BITNET_TEMPLATE: &str = "{% set loop_messages = messages %}{% for message in loop_messages %}{% set content = message['role'] | capitalize + ': '+ message['content'] | trim + '<|eot_id|>' %}{{ content }}{% endfor %}{% if add_generation_prompt %}{{ 'Assistant: ' }}{% endif %}";

/// Jinja's `capitalize`: the first char upper case, the rest lower case.
fn capitalize(s: &str) -> String {
    let mut c = s.chars();
    c.next().map_or_else(String::new, |f| {
        f.to_uppercase()
            .chain(c.flat_map(char::to_lowercase))
            .collect()
    })
}

/// Decodes a token stream to text as it arrives, holding back bytes until they complete a
/// UTF-8 char (a char can span tokens), so every returned piece is valid text.
#[derive(Debug, Default, Clone)]
pub struct StreamDecoder {
    pending: Vec<u8>,
}

impl StreamDecoder {
    /// A decoder with nothing held.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Add `id`'s bytes; return the text that is now complete.
    pub fn push(&mut self, t: &Tokenizer, id: u32) -> String {
        let bytes = t.token_bytes(id);
        // Nearly every token: whole chars, with nothing held before them.
        if self.pending.is_empty()
            && let Ok(whole) = std::str::from_utf8(bytes)
        {
            return whole.to_owned();
        }
        self.pending.extend_from_slice(bytes);
        // Only an incomplete char at the very end is held. Bytes before it that can never become
        // valid are emitted (as U+FFFD) rather than held for ever.
        let mut at = 0;
        let valid = loop {
            match std::str::from_utf8(&self.pending[at..]) {
                Ok(rest) => break at + rest.len(),
                Err(e) => {
                    at += e.valid_up_to();
                    match e.error_len() {
                        Some(bad) => at += bad,
                        None => break at,
                    }
                }
            }
        };
        let out = String::from_utf8_lossy(&self.pending[..valid]).into_owned();
        self.pending.drain(..valid);
        out
    }

    /// Whatever is still held (an incomplete char at the end), as text.
    pub fn finish(&mut self) -> String {
        let out = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        out
    }
}

/// What the splitter asks of a char.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Class {
    /// `\p{L}`
    Letter,
    /// `\p{N}`
    Number,
    /// `\s`
    Space,
    Other,
}

/// ASCII by comparisons, the rest by the Unicode tables.
fn class(c: char) -> Class {
    if c.is_ascii() {
        return match c {
            'a'..='z' | 'A'..='Z' => Class::Letter,
            '0'..='9' => Class::Number,
            '\t'..='\r' | ' ' => Class::Space,
            _ => Class::Other,
        };
    }
    match get_general_category(c) {
        GeneralCategory::UppercaseLetter
        | GeneralCategory::LowercaseLetter
        | GeneralCategory::TitlecaseLetter
        | GeneralCategory::ModifierLetter
        | GeneralCategory::OtherLetter => Class::Letter,
        GeneralCategory::DecimalNumber
        | GeneralCategory::LetterNumber
        | GeneralCategory::OtherNumber => Class::Number,
        _ if c.is_whitespace() => Class::Space,
        _ => Class::Other,
    }
}

fn is_newline(c: char) -> bool {
    c == '\r' || c == '\n'
}

/// The Llama 3 pre-tokenizer, by hand (the regex
/// `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`,
/// whose last alternatives need a look-ahead), cutting `text` into the words BPE encodes.
#[must_use]
pub fn split_llama3(text: &str) -> Vec<&str> {
    words(text).collect()
}

/// [`split_llama3`]'s words, each found as it is asked for.
fn words(mut rest: &str) -> impl Iterator<Item = &str> {
    std::iter::from_fn(move || {
        let c = rest.chars().next()?;
        let word;
        (word, rest) = rest.split_at(first_word(rest, c));
        Some(word)
    })
}

/// The bytes of `s`'s leading chars that are all `of`.
fn run(s: &str, of: impl Fn(char) -> bool) -> usize {
    s.find(|c| !of(c)).unwrap_or(s.len())
}

/// The bytes of the word that `text`, whose first char is `c`, begins with.
fn first_word(text: &str, c: char) -> usize {
    let one = c.len_utf8();
    let after = &text[one..];
    let mut ahead = after.chars();
    let next = ahead.next();
    // Contractions, ASCII case-insensitive (so a byte a char).
    if c == '\''
        && let Some(c1) = next
    {
        let l1 = c1.to_ascii_lowercase();
        if let Some(c2) = ahead.next() {
            let l2 = c2.to_ascii_lowercase();
            if matches!((l1, l2), ('r', 'e') | ('v', 'e') | ('l', 'l')) {
                return 3;
            }
        }
        if matches!(l1, 's' | 't' | 'm' | 'd') {
            return 2;
        }
    }
    let (kind, next) = (class(c), next.map(class));
    let letter = |x: char| class(x) == Class::Letter;
    // [^\r\n\p{L}\p{N}]?\p{L}+
    let lead = kind != Class::Number && !is_newline(c);
    if kind == Class::Letter || (lead && next == Some(Class::Letter)) {
        return one + run(after, letter);
    }
    // \p{N}{1,3}
    if kind == Class::Number {
        let more = after
            .chars()
            .take(2)
            .take_while(|&x| class(x) == Class::Number);
        return one + more.map(char::len_utf8).sum::<usize>();
    }
    // ` ?[^\s\p{L}\p{N}]+[\r\n]*`
    let other = |x: char| class(x) == Class::Other;
    if kind == Class::Other || (c == ' ' && next == Some(Class::Other)) {
        let end = one + run(after, other);
        return end + run(&text[end..], is_newline);
    }
    // Whitespace: c is whitespace here.
    let end = run(text, char::is_whitespace);
    let space = &text[..end];
    // \s*[\r\n]+ : up to the last newline in the run.
    if let Some(last) = space.rfind(is_newline) {
        return last + 1;
    }
    // \s+(?!\S) : the run, less its last char when a non-space follows; \s+ when that is all.
    match space.char_indices().next_back() {
        Some((last, _)) if end < text.len() && last > 0 => last,
        _ => end,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_matches_the_llama3_regex_on_known_cases() {
        assert_eq!(split_llama3("Hello world"), vec!["Hello", " world"]);
        assert_eq!(split_llama3("  two"), vec![" ", " two"]);
        assert_eq!(split_llama3("trailing   "), vec!["trailing", "   "]);
        assert_eq!(split_llama3("a 1234567"), vec!["a", " ", "123", "456", "7"]);
        assert_eq!(split_llama3("don't I'm"), vec!["don", "'t", " I", "'m"]);
        assert_eq!(split_llama3("x\r\n\r\ny"), vec!["x", "\r\n\r\n", "y"]);
        assert_eq!(split_llama3("ok!!! ?"), vec!["ok", "!!!", " ?"]);
        assert_eq!(split_llama3("a\n  b"), vec!["a", "\n", " ", " b"]);
        assert_eq!(split_llama3(""), Vec::<&str>::new());
    }

    fn is_letter(c: char) -> bool {
        matches!(
            get_general_category(c),
            GeneralCategory::UppercaseLetter
                | GeneralCategory::LowercaseLetter
                | GeneralCategory::TitlecaseLetter
                | GeneralCategory::ModifierLetter
                | GeneralCategory::OtherLetter
        )
    }

    fn is_number(c: char) -> bool {
        matches!(
            get_general_category(c),
            GeneralCategory::DecimalNumber
                | GeneralCategory::LetterNumber
                | GeneralCategory::OtherNumber
        )
    }

    #[test]
    fn every_chars_class_is_the_unicode_tables() {
        for c in '\0'..=char::MAX {
            let want = match (is_letter(c), is_number(c), c.is_whitespace()) {
                (true, ..) => Class::Letter,
                (_, true, _) => Class::Number,
                (.., true) => Class::Space,
                _ => Class::Other,
            };
            assert_eq!(class(c), want, "{c:?}");
        }
    }

    /// The splitter as first gated on the reference data, over the text's chars by index.
    fn split_by_index(text: &str) -> Vec<&str> {
        let cs: Vec<(usize, char)> = text.char_indices().collect();
        let n = cs.len();
        let at = |i: usize| cs.get(i).map(|x| x.1);
        let byte = |i: usize| cs.get(i).map_or(text.len(), |x| x.0);
        let mut out = Vec::new();
        let mut i = 0;
        while i < n {
            let c = cs[i].1;
            let end = 'm: {
                // Contractions, ASCII case-insensitive.
                if c == '\''
                    && let Some(c1) = at(i + 1)
                {
                    let l1 = c1.to_ascii_lowercase();
                    if let Some(c2) = at(i + 2) {
                        let l2 = c2.to_ascii_lowercase();
                        if matches!((l1, l2), ('r', 'e') | ('v', 'e') | ('l', 'l')) {
                            break 'm i + 3;
                        }
                    }
                    if matches!(l1, 's' | 't' | 'm' | 'd') {
                        break 'm i + 2;
                    }
                }
                // [^\r\n\p{L}\p{N}]?\p{L}+
                let lead = !is_newline(c) && !is_letter(c) && !is_number(c);
                if is_letter(c) || (lead && at(i + 1).is_some_and(is_letter)) {
                    let mut j = i + 1;
                    while at(j).is_some_and(is_letter) {
                        j += 1;
                    }
                    break 'm j;
                }
                // \p{N}{1,3}
                if is_number(c) {
                    let mut j = i + 1;
                    while j < i + 3 && at(j).is_some_and(is_number) {
                        j += 1;
                    }
                    break 'm j;
                }
                // ` ?[^\s\p{L}\p{N}]+[\r\n]*`
                let other = |x: char| !x.is_whitespace() && !is_letter(x) && !is_number(x);
                let start = if c == ' ' && at(i + 1).is_some_and(other) {
                    Some(i + 1)
                } else if other(c) {
                    Some(i)
                } else {
                    None
                };
                if let Some(s) = start {
                    let mut j = s;
                    while at(j).is_some_and(other) {
                        j += 1;
                    }
                    while at(j).is_some_and(is_newline) {
                        j += 1;
                    }
                    break 'm j;
                }
                // Whitespace: c is whitespace here.
                let mut e = i;
                while at(e).is_some_and(char::is_whitespace) {
                    e += 1;
                }
                // \s*[\r\n]+ : up to the last newline in the run.
                if let Some(last) = (i..e).rev().find(|&k| is_newline(cs[k].1)) {
                    break 'm last + 1;
                }
                // \s+(?!\S) : the run, less its last char when a non-space follows.
                if e == n {
                    break 'm e;
                }
                if e - i >= 2 {
                    break 'm e - 1;
                }
                // \s+
                e
            };
            let end = end.max(i + 1);
            out.push(&text[byte(i)..byte(end)]);
            i = end;
        }
        out
    }

    #[test]
    fn the_words_are_the_plain_splitters() {
        let pieces = [
            "a",
            "Z",
            "it",
            "\u{e9}",
            "\u{65e5}",
            "\u{2b0}",
            "e\u{301}",
            "'",
            "'s",
            "'RE",
            "'v",
            "'l",
            "'\u{17f}",
            "1",
            "23",
            "4567",
            "\u{b2}",
            "\u{2167}",
            "\u{0663}",
            " ",
            "  ",
            "\t",
            "\u{a0}",
            "\u{3000}",
            "\u{85}",
            "\n",
            "\r\n",
            "\r",
            "\u{2028}",
            "!",
            "?!",
            "_",
            "\0",
            "\u{1f600}",
            "\u{200b}",
            "\u{10ffff}",
        ];
        for a in pieces {
            for b in pieces {
                for c in pieces {
                    let s = [a, b, c].concat();
                    assert_eq!(split_llama3(&s), split_by_index(&s), "{s:?}");
                }
            }
        }
        let mut rng = crate::tiny::Rng(17);
        for _ in 0..4000 {
            let s: String = (0..rng.next() % 40)
                .map(|_| pieces[rng.next() as usize % pieces.len()])
                .collect();
            let words = split_llama3(&s);
            assert_eq!(words, split_by_index(&s), "{s:?}");
            assert_eq!(words.concat(), s);
        }
    }

    #[test]
    fn byte_alphabet_is_gpt2s() {
        let a = byte_alphabet();
        assert_eq!(a[b'A' as usize], 'A');
        assert_eq!(a[b' ' as usize], '\u{120}');
        assert_eq!(a[b'\n' as usize], '\u{10a}');
        let mut seen: Vec<char> = a.to_vec();
        seen.sort_unstable();
        seen.dedup();
        assert_eq!(seen.len(), 256);
        assert_eq!(seen[255] as usize, ALPHABET_END - 1);
    }

    #[test]
    fn capitalize_is_jinjas() {
        assert_eq!(capitalize("user"), "User");
        assert_eq!(capitalize("ASSISTANT"), "Assistant");
        assert_eq!(capitalize(""), "");
    }

    /// A small tokenizer's parts: the byte alphabet, words reached by merges and one that is
    /// not, chars outside the alphabet, and specials that start alike, nest, and start with a
    /// char of more than one byte.
    fn parts() -> (Vec<String>, Vec<i32>, Vec<String>) {
        let mut tokens: Vec<String> = byte_alphabet().iter().map(char::to_string).collect();
        let mut merges: Vec<String> = Vec::new();
        for m in [
            "h e",
            "l l",
            "he ll",
            "hell o",
            "\u{120} w",
            "o r",
            "\u{120}w or",
            "l d",
            "\u{120}wor ld",
            "t h",
            "th e",
            "e l",
            "\u{120} the",
            "\u{c3} \u{a9}",
            "l o",
            "1 2",
        ] {
            tokens.push(m.replace(' ', ""));
            merges.push(m.into());
        }
        // A pair ranked twice (the first rank holds), one whose result is not a token, one with
        // an unknown half, and a line that is no pair.
        merges.extend(["h e", "x y", "zz q", "nospace"].map(String::from));
        tokens.extend(
            ["\u{120}quick", "\u{65e5}x", "\u{120}\u{143}\u{144}\u{17f}"].map(String::from),
        );
        let mut types = vec![1; tokens.len()];
        for (s, ty) in [
            ("<|eot_id|>", 3),
            ("<|eot", 3),
            ("<s>", 3),
            ("##", 4),
            ("\u{e9}!", 3),
            ("\u{201c}tool\u{201d}", 3),
        ] {
            tokens.push(s.into());
            types.push(ty);
        }
        (tokens, types, merges)
    }

    fn tiny_tokenizer() -> Tokenizer {
        use crate::tiny::{File, Meta};
        let (tokens, types, merges) = parts();
        let mut f = File::default();
        f.meta("tokenizer.ggml.model", Meta::Text("gpt2".into()));
        f.meta("tokenizer.ggml.pre", Meta::Text("llama-bpe".into()));
        f.meta("tokenizer.ggml.tokens", Meta::Texts(tokens));
        f.meta("tokenizer.ggml.token_type", Meta::I32s(types));
        f.meta("tokenizer.ggml.merges", Meta::Texts(merges));
        f.meta("tokenizer.ggml.bos_token_id", Meta::U32(7));
        Tokenizer::from_gguf(&f.bytes()).expect("the tiny tokenizer loads")
    }

    /// The plain form of the tables and the encoder, as first gated on the reference data: every
    /// faster form must give what this gives.
    struct Plain {
        bytes: Vec<Vec<u8>>,
        vocab: HashMap<String, u32>,
        merges: HashMap<(u32, u32), (u32, u32)>,
        specials: Vec<(String, u32)>,
    }

    impl Plain {
        fn new() -> Self {
            let (tokens, types, merges_text) = parts();
            let alphabet = byte_alphabet();
            let mut p = Self {
                bytes: Vec::new(),
                vocab: HashMap::new(),
                merges: HashMap::new(),
                specials: Vec::new(),
            };
            for ((t, ty), id) in tokens.iter().zip(types).zip(0u32..) {
                p.vocab.insert(t.clone(), id);
                p.bytes.push(if ty == 1 {
                    let mut b = Vec::new();
                    for c in t.chars() {
                        match alphabet.iter().position(|&a| a == c) {
                            Some(x) => b.push(x as u8),
                            None => b.extend(c.to_string().as_bytes()),
                        }
                    }
                    b
                } else {
                    p.specials.push((t.clone(), id));
                    t.as_bytes().to_vec()
                });
            }
            for (rank, m) in (0u32..).zip(&merges_text) {
                if let Some((l, r)) = m.split_once(' ')
                    && let Some(&a) = p.vocab.get(l)
                    && let Some(&b) = p.vocab.get(r)
                    && let Some(&ab) = p.vocab.get(&format!("{l}{r}"))
                {
                    p.merges.entry((a, b)).or_insert((rank, ab));
                }
            }
            p
        }

        /// The longest special at the first position that has one.
        fn next_special(&self, s: &str) -> Option<(usize, usize, u32)> {
            s.char_indices().find_map(|(at, _)| {
                self.specials
                    .iter()
                    .filter(|(t, _)| s[at..].starts_with(t.as_str()))
                    .max_by_key(|(t, _)| t.len())
                    .map(|(t, id)| (at, t.len(), *id))
            })
        }

        fn encode(&self, text: &str) -> Vec<u32> {
            let mut out = Vec::new();
            let mut rest = text;
            loop {
                let next = self.next_special(rest);
                let plain = next.map_or(rest, |(at, _, _)| &rest[..at]);
                for w in split_by_index(plain) {
                    self.word(w, &mut out);
                }
                let Some((at, len, id)) = next else {
                    return out;
                };
                out.push(id);
                rest = &rest[at + len..];
            }
        }

        fn word(&self, w: &str, out: &mut Vec<u32>) {
            let alphabet = byte_alphabet();
            let mapped: String = w.bytes().map(|b| alphabet[b as usize]).collect();
            if let Some(&id) = self.vocab.get(&mapped) {
                out.push(id);
                return;
            }
            let mut syms: Vec<u32> = mapped.chars().map(|c| self.vocab[&c.to_string()]).collect();
            while let Some((_, i, merged)) = (1..syms.len())
                .filter_map(|i| {
                    let &(rank, ab) = self.merges.get(&(syms[i - 1], syms[i]))?;
                    Some((rank, i - 1, ab))
                })
                .min()
            {
                syms[i] = merged;
                syms.remove(i + 1);
            }
            out.extend(syms);
        }
    }

    /// Keys as a vocabulary's and a merge table's spread as chance would: no two alike in all 64
    /// bits, no crowd in the low bits a table starts at, nor in the high seven it tags with.
    #[test]
    fn the_tables_hash_spreads_their_keys() {
        use std::hash::Hash;
        fn hash(k: impl Hash) -> u64 {
            let mut h = Fold::default();
            k.hash(&mut h);
            h.finish()
        }
        let letters: Vec<char> = ('a'..='z')
            .chain('0'..='9')
            .chain(['\u{120}', '.'])
            .collect();
        let mut short: Vec<String> = letters.iter().map(char::to_string).collect();
        for start in [0, letters.len()] {
            for i in start..short.len() {
                let longer: Vec<String> = letters
                    .iter()
                    .map(|&c| format!("{}{c}", short[i]))
                    .collect();
                short.extend(longer);
            }
        }
        short.sort_unstable();
        short.dedup();
        let sets: [Vec<u64>; 4] = [
            short.iter().map(hash).collect(),
            (0..60_000)
                .map(|i| hash(format!("\u{120}token{i}")))
                .collect(),
            (0..4_000).map(|n| hash("x".repeat(n))).collect(),
            (0..65_536u32).map(|i| hash((i >> 8, i & 255))).collect(),
        ];
        for (at, mut set) in sets.into_iter().enumerate() {
            let n = set.len();
            // Sixteen slots' worth of keys on average in each low part, and 1/128 in each high.
            let parts = (n / 16).next_power_of_two();
            let (mut low, mut high) = (vec![0usize; parts], vec![0usize; 128]);
            for &h in &set {
                low[(h % parts as u64) as usize] += 1;
                high[(h >> 57) as usize] += 1;
            }
            let (low, high) = (low.iter().max(), high.iter().max());
            assert!(low < Some(&48), "set {at}: {low:?} keys start alike");
            assert!(
                high < Some(&(n / 128 * 2)),
                "set {at}: {high:?} of {n} tagged alike"
            );
            set.sort_unstable();
            set.dedup();
            assert_eq!(set.len(), n, "set {at}: two keys with one hash");
        }
    }

    #[test]
    fn the_tables_and_the_encoder_match_the_plain_ones() {
        let (t, p) = (tiny_tokenizer(), Plain::new());
        assert_eq!(t.bos, Some(7));
        assert_eq!(t.bytes, p.bytes);
        assert_eq!(
            t.vocab.clone().into_iter().collect::<HashMap<_, _>>(),
            p.vocab
        );
        assert_eq!(
            t.merges.clone().into_iter().collect::<HashMap<_, _>>(),
            p.merges
        );
        assert_eq!(t.merges.len(), 16);
        let pieces = [
            "hello",
            " world",
            " the",
            "the",
            "llo",
            " quick",
            "1212",
            "12",
            " ",
            "\n",
            "\u{e9}",
            "\u{e9}!",
            "\u{e8}!",
            "!",
            "\u{65e5}x",
            "\u{1f600}",
            "\u{201c}",
            "\u{201d}",
            "\u{201c}tool\u{201d}",
            "\u{201c}tool",
            "<",
            "<|",
            "<|eot",
            "<|eot_id|>",
            "<|eot_id|",
            "<s>",
            "<s",
            "#",
            "##",
            "xy",
            "\u{c3}",
            "'ll",
        ];
        for s in pieces {
            assert_eq!(t.encode(s, false), p.encode(s), "{s:?}");
        }
        let mut rng = crate::tiny::Rng(5);
        for _ in 0..600 {
            let s: String = (0..rng.next() % 14)
                .map(|_| pieces[rng.next() as usize % pieces.len()])
                .collect();
            let want = p.encode(&s);
            assert_eq!(t.encode(&s, false), want, "{s:?}");
            assert_eq!(t.encode(&s, true)[..], [&[7], &want[..]].concat(), "{s:?}");
            assert_eq!(t.decode(&want), s);
        }
    }

    /// Words on both sides of where the heap takes over, and one far too long
    /// for the walk over all its pairs at every merge.
    #[test]
    fn long_words_merge_as_short_ones_do() {
        let (t, p) = (tiny_tokenizer(), Plain::new());
        let pieces = [
            "hello", "he", "ll", "o", "l", "or", "the", "th", "ld", "e", "w", "x",
        ];
        let mut rng = crate::tiny::Rng(23);
        for n in (LONG_WORD - 8..=LONG_WORD + 8).chain([200, 517]) {
            for _ in 0..12 {
                let mut s = String::new();
                while s.len() < n {
                    s.push_str(pieces[rng.next() as usize % pieces.len()]);
                }
                s.truncate(n);
                assert_eq!(t.encode(&s, false), p.encode(&s), "{s:?}");
            }
        }
        let word = "hello".repeat((1 << 19) / 5);
        let start = std::time::Instant::now();
        let ids = t.encode(&word, false);
        assert!(start.elapsed().as_secs() < 10, "{:?}", start.elapsed());
        assert_eq!(ids, vec![t.vocab["hello"]; word.len() / 5]);
    }

    /// Streamed text is the decoded text, whatever bytes the tokens cut it into: every four
    /// bytes from a set of lead, continuation, invalid and plain ones, a byte a token.
    #[test]
    fn a_stream_of_any_bytes_joins_to_the_decoded_text() {
        let t = tiny_tokenizer();
        let set = [b'a', 0xc3, 0xa9, 0xe2, 0x82, 0xac, 0xf0, 0x9f, 0xff];
        for n in 0..set.len().pow(4) {
            // The first 256 ids are the bytes themselves.
            let ids: Vec<u32> = (0..4u32)
                .map(|i| u32::from(set[n / set.len().pow(i) % set.len()]))
                .collect();
            let mut d = StreamDecoder::new();
            let mut joined: String = ids.iter().map(|&i| d.push(&t, i)).collect();
            joined.push_str(&d.finish());
            assert_eq!(joined, t.decode(&ids), "{ids:x?}");
        }
    }

    /// The reference gate: every text's `ids`, `ids_bos` and `decoded`, every chat's rendering
    /// and `ids_bos`, and the streamed pieces, exactly. Needs `MINERVA_GGUF` (the model) and
    /// `MINERVA_TOKREF` (the reference JSON).
    #[test]
    #[ignore = "needs MINERVA_GGUF and MINERVA_TOKREF"]
    fn reproduces_the_reference_exactly() {
        use serde_json::Value as J;
        let bytes =
            std::fs::read(std::env::var("MINERVA_GGUF").expect("MINERVA_GGUF")).expect("model");
        let t = Tokenizer::from_gguf(&bytes).expect("tokenizer");
        let r: J = serde_json::from_str(
            &std::fs::read_to_string(std::env::var("MINERVA_TOKREF").expect("MINERVA_TOKREF"))
                .expect("reference"),
        )
        .expect("json");
        let ids = |v: &J| -> Vec<u32> {
            v.as_array()
                .expect("ids")
                .iter()
                .map(|x| u32::try_from(x.as_u64().expect("id")).expect("u32"))
                .collect()
        };
        let mut bad = Vec::new();
        let texts = r["texts"].as_array().expect("texts");
        for c in texts {
            let text = c["text"].as_str().expect("text");
            let got = t.encode(text, false);
            if got != ids(&c["ids"]) {
                bad.push(format!(
                    "ids {text:?}: got {got:?} want {:?}",
                    ids(&c["ids"])
                ));
            }
            if t.encode(text, true) != ids(&c["ids_bos"]) {
                bad.push(format!("ids_bos {text:?}"));
            }
            let dec = t.decode(&ids(&c["ids"]));
            if dec != c["decoded"].as_str().expect("decoded") {
                bad.push(format!("decoded {text:?}: got {dec:?}"));
            }
        }
        let chats = r["chats"].as_array().expect("chats");
        for c in chats {
            let msgs: Vec<(String, String)> = c["messages"]
                .as_array()
                .expect("messages")
                .iter()
                .map(|m| {
                    (
                        m["role"].as_str().expect("role").to_owned(),
                        m["content"].as_str().expect("content").to_owned(),
                    )
                })
                .collect();
            let add_gen = c["add_generation_prompt"].as_bool().expect("flag");
            let rendered = t.apply_chat_template(&msgs, add_gen).expect("template");
            if rendered != c["rendered"].as_str().expect("rendered") {
                bad.push(format!("rendered: got {rendered:?}"));
            }
            if t.encode(&rendered, true) != ids(&c["ids_bos"]) {
                bad.push(format!("chat ids_bos for {rendered:?}"));
            }
        }
        for c in r["partial_pieces"].as_array().expect("pieces") {
            let mut d = StreamDecoder::new();
            let mut joined = String::new();
            for id in ids(&c["ids"]) {
                joined.push_str(&d.push(&t, id));
            }
            joined.push_str(&d.finish());
            if joined != c["joined_decoded"].as_str().expect("joined") {
                bad.push(format!("stream {joined:?}"));
            }
        }
        assert!(
            bad.is_empty(),
            "{} of {} cases differ:
{}",
            bad.len(),
            texts.len() * 3 + chats.len() * 2,
            bad.join(
                "
"
            )
        );
    }

    /// What building the tokenizer costs on a mapped model (best of 5). Needs `MINERVA_GGUF`.
    #[test]
    #[ignore = "a benchmark; needs MINERVA_GGUF"]
    fn bench_from_gguf() {
        let m = crate::model::Model::load(std::path::Path::new(
            &std::env::var("MINERVA_GGUF").expect("MINERVA_GGUF"),
        ))
        .expect("model");
        let mut best = f64::MAX;
        for _ in 0..5 {
            let t = std::time::Instant::now();
            let tok = Tokenizer::from_gguf(m.file_bytes()).expect("tokenizer");
            best = best.min(t.elapsed().as_secs_f64() * 1e3);
            assert!(tok.len() > 100_000);
        }
        eprintln!("tokenizer build: {best:.1} ms (best of 5)");
    }
}
