//! Token ids to text by table.
//!
//! `Tokenizer::decode` clones each token's string out of a map, looks it up in
//! the set of special tokens, and maps its characters back to the bytes they
//! stand for one hash lookup at a time. None of that depends on the answer: the
//! bytes of an id are worked out for the whole vocabulary once, at load.

use tokenizers::Tokenizer;
use tokenizers::decoders::DecoderWrapper;

/// The bytes every token id adds to a text; none, for a special token.
pub(crate) struct Pieces {
    bytes: Vec<u8>,
    /// Where each id's bytes start, and where the last one's end.
    starts: Vec<u32>,
}

impl Pieces {
    /// `None` when the tokenizer's decoder is not the byte-level one, which this
    /// is a table of.
    pub(crate) fn new(tokenizer: &Tokenizer) -> Option<Self> {
        if !matches!(tokenizer.get_decoder(), Some(DecoderWrapper::ByteLevel(_))) {
            return None;
        }
        let special = tokenizer.get_added_vocabulary();
        let ids = u32::try_from(tokenizer.get_vocab_size(true)).ok()?;
        let mut all = Self { bytes: Vec::new(), starts: vec![0] };
        for id in 0..ids {
            // An id without a token adds nothing either.
            if let Some(token) = tokenizer.id_to_token(id).filter(|t| !special.is_special_token(t)) {
                let from = all.bytes.len();
                for c in token.chars() {
                    if let Some(b) = byte_of(c) {
                        all.bytes.push(b);
                    } else {
                        // An added token in plain text: its own bytes, all of it.
                        all.bytes.truncate(from);
                        all.bytes.extend_from_slice(token.as_bytes());
                        break;
                    }
                }
            }
            all.starts.push(u32::try_from(all.bytes.len()).ok()?);
        }
        Some(all)
    }

    /// What `Tokenizer::decode(ids, true)` returns, or `None` for an id past the
    /// table, which is then the tokenizer's to answer for.
    pub(crate) fn text(&self, ids: &[u32]) -> Option<String> {
        let mut bytes = Vec::with_capacity(8 * ids.len());
        for &id in ids {
            let &[from, to] = self.starts.get(id as usize..)?.first_chunk::<2>()?;
            bytes.extend_from_slice(&self.bytes[from as usize..to as usize]);
        }
        Some(String::from_utf8(bytes).unwrap_or_else(|e| String::from_utf8_lossy(e.as_bytes()).into_owned()))
    }
}

/// The byte a character of a byte-level vocabulary stands for: itself where the
/// byte prints, and otherwise the characters from U+0100 on, in the order of the
/// bytes that do not.
const fn byte_of(c: char) -> Option<u8> {
    let c = c as u32;
    let byte = match c {
        0x21..=0x7E | 0xA1..=0xAC | 0xAE..=0xFF => c,
        0x100..=0x120 => c - 0x100,
        0x121..=0x142 => c - 0x121 + 0x7F,
        0x143 => 0xAD,
        _ => return None,
    };
    Some(byte as u8)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_table_is_the_alphabet_of_the_tokenizer() {
        let alphabet = tokenizers::pre_tokenizers::byte_level::ByteLevel::alphabet();
        assert_eq!(alphabet.len(), 256);
        let mut seen = [false; 256];
        for c in alphabet {
            seen[usize::from(byte_of(c).expect("a byte"))] = true;
        }
        assert!(seen.iter().all(|&s| s), "every byte once");
        assert!([' ', '\u{7F}', '\u{A0}', '\u{AD}', '\u{144}', '\u{732B}'].iter().all(|&c| byte_of(c).is_none()));
        // The tokenizer writes a space as U+0120 and a newline as U+010A.
        assert_eq!((byte_of('\u{120}'), byte_of('\u{10A}')), (Some(b' '), Some(b'\n')));
    }

    #[test]
    fn text_by_table_is_what_the_tokenizer_decodes() {
        let tk = crate::engine::tests::mini_tokenizer();
        let pieces = Pieces::new(&tk).expect("a byte-level tokenizer");
        let n = u32::try_from(tk.get_vocab_size(true)).expect("small");
        let same = |ids: &[u32]| assert_eq!(pieces.text(ids).as_deref(), tk.decode(ids, true).ok().as_deref(), "{ids:?}");
        same(&[]);
        for id in 0..n {
            same(&[id]);
        }
        for text in ["What is this?\n", "caf\u{e9} \u{732b} User  What", "x<image>y<end_of_utterance>\nAssistant: no"] {
            let ids = tk.encode(text, true).expect("ids");
            same(ids.get_ids());
        }
        // Half a character, and bytes in no order that makes text.
        let mut id = 7;
        let mix: Vec<u32> = (0..500).map(|_| { id = (id * 31 + 11) % n; id }).collect();
        for part in mix.chunks(7) {
            same(part);
        }
        assert_eq!(pieces.text(&[0, n]), None, "past the vocabulary");
    }
}
