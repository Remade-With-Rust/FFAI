//! `CMUdict`: word → ARPABET pronunciations.
//!
//! The permissively-licensed (BSD-2-Clause) lexicon backbone of Mercury's
//! G2P. The dictionary is DATA, not code — fetched into the model cache and
//! declared by `models/cmudict.toml` with its license and sha256, never
//! vendored (principle 4). ~134k entries parse in well under 100 ms and cost
//! ~15 MiB resident, which is noise next to any acoustic model.

use std::collections::hash_map::Entry;
use std::hash::BuildHasherDefault;
use std::ops::Range;
use std::path::Path;

use ffai_core::error::{Error, Result};

use super::word_map::WordMap;

/// One ARPABET phone: symbol without the stress digit, plus the stress.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Phone {
    /// Symbol index into [`SYMBOLS`] — stored as an index so a `Phone` is
    /// `Copy` and comparisons are integer comparisons.
    pub sym: u8,
    /// 0 = unstressed, 1 = primary, 2 = secondary; consonants carry 0.
    pub stress: u8,
}

/// One list for the names and their indices, so that the two cannot drift.
macro_rules! arpabet {
    ($($sym:ident)*) => {
        /// The 39 ARPABET symbols, alphabetical. Index = `Phone::sym`.
        pub const SYMBOLS: &[&str] = &[$(stringify!($sym)),*];

        /// Each symbol's index, by name: `arpa::AH` is what `Phone::sym` holds
        /// for `AH`. The mapping rules match on these, not on strings.
        // The rules name most of the symbols, not all: a consonant that maps to
        // its own letter needs no arm.
        #[allow(dead_code)]
        pub(crate) mod arpa {
            #[repr(u8)]
            enum Index { $($sym),* }
            $(pub const $sym: u8 = Index::$sym as u8;)*
        }
    };
}

arpabet! {
    AA AE AH AO AW AY B CH D DH EH ER EY F G HH
    IH IY JH K L M N NG OW OY P R S SH T TH UH
    UW V W Y Z ZH
}

/// What the tables below hold where no symbol has that spelling.
const NO_SYMBOL: u8 = u8::MAX;

/// The index of every symbol by its letters: the first table for the names of
/// one letter, the second for those of two. No name is longer.
const SYMBOL_BY_LETTERS: ([u8; 26], [[u8; 26]; 26]) = {
    let mut one = [NO_SYMBOL; 26];
    let mut two = [[NO_SYMBOL; 26]; 26];
    let mut i = 0u8;
    while (i as usize) < SYMBOLS.len() {
        match *SYMBOLS[i as usize].as_bytes() {
            [a] => one[(a - b'A') as usize] = i,
            [a, b] => two[(a - b'A') as usize][(b - b'A') as usize] = i,
            _ => panic!("a symbol of more than two letters"),
        }
        i += 1;
    }
    (one, two)
};

impl Phone {
    #[must_use]
    pub fn symbol(&self) -> &'static str {
        SYMBOLS[self.sym as usize]
    }

    /// ARPABET vowels are exactly the symbols that carry stress digits.
    #[must_use]
    pub const fn is_vowel(&self) -> bool {
        matches!(
            self.sym,
            arpa::AA
                | arpa::AE
                | arpa::AH
                | arpa::AO
                | arpa::AW
                | arpa::AY
                | arpa::EH
                | arpa::ER
                | arpa::EY
                | arpa::IH
                | arpa::IY
                | arpa::OW
                | arpa::OY
                | arpa::UH
                | arpa::UW
        )
    }

    fn parse(token: &str) -> Option<Self> {
        let (name, stress) = match token.as_bytes() {
            [name @ .., d @ b'0'..=b'2'] => (name, d - b'0'),
            name => (name, 0),
        };
        // Below 'A' wraps to a large number, so anything that is not a capital
        // letter falls outside the tables.
        let letter = |c: u8| usize::from(c.wrapping_sub(b'A'));
        let (one, two) = &SYMBOL_BY_LETTERS;
        let sym = match *name {
            [a] => *one.get(letter(a))?,
            [a, b] => *two.get(letter(a))?.get(letter(b))?,
            _ => NO_SYMBOL,
        };
        // What is left is an index INTO `SYMBOLS`, put in the tables from that
        // array. That invariant is what makes `symbol()`'s
        // `SYMBOLS[self.sym as usize]` unreachable-by-panic
        // (docs/panic-audit.md).
        (sym != NO_SYMBOL).then_some(Self { sym, stress })
    }
}

/// The dictionary: lowercase word → first-listed pronunciation.
///
/// `CMUdict` orders variants by frequency of use; espeak likewise picks one
/// form per word. Only the first is kept — variant selection by context is
/// out of scope until a corpus shows it costing intelligibility.
pub struct Lexicon {
    /// Where in `phones` each word's pronunciation lies.
    entries: WordMap<String, Range<usize>>,
    /// Every pronunciation, one behind the other.
    phones: Vec<Phone>,
}

impl Lexicon {
    /// Load from the `cmudict` manifest in a manifest directory (`models/`).
    pub fn from_manifest_dir(dir: &Path) -> Result<Self> {
        let manifests = ffai_models::load_dir(dir)?;
        let manifest = manifests
            .into_iter()
            .find(|m| m.name == "cmudict")
            .ok_or_else(|| {
                Error::Model(format!(
                    "no `cmudict` manifest in {} — see models/cmudict.toml",
                    dir.display()
                ))
            })?;
        Self::from_manifest(&manifest)
    }

    /// Load from an already-parsed manifest — the path taken by
    /// [`crate::tts::PiperCandle`], whose manifests are compiled in and so
    /// need no directory at all.
    pub fn from_manifest(manifest: &ffai_models::ModelManifest) -> Result<Self> {
        let resolved = manifest.fetch()?;
        Self::load(resolved.file("cmudict.dict")?)
    }

    /// Parse a cmudict.dict file: `word PH0 PH1 ...` per line, variants as
    /// `word(2)`, comments after `#`.
    pub fn load(path: &Path) -> Result<Self> {
        // Latin-1: some editions have entries (déjà, café...) that are not
        // UTF-8, and there every byte is one character. The pinned edition is
        // plain ASCII, where the bytes are the text already.
        let bytes = std::fs::read(path)?;
        let text = if bytes.is_ascii() {
            String::from_utf8_lossy(&bytes)
        } else {
            bytes.iter().map(|&b| b as char).collect()
        };
        // The real file has 28.7 bytes per word and 4.5 per phone. Reserving a
        // little more than that spares growing (and rehashing) on the way; both
        // are bounded by the size of the file.
        let mut entries =
            WordMap::with_capacity_and_hasher(text.len() / 28, BuildHasherDefault::new());
        let mut all: Vec<Phone> = Vec::with_capacity(text.len() / 4);
        for line in text.lines() {
            let line = line.split('#').next().unwrap_or("").trim();
            let Some((word, phones)) = line.split_once(' ') else {
                continue;
            };
            // `word(2)`+ are alternates; first listed wins (see type docs).
            if word.ends_with(')') {
                continue;
            }
            let start = all.len();
            let known = phones.split_whitespace().all(|token| {
                let phone = Phone::parse(token);
                all.extend(phone);
                phone.is_some()
            });
            if known
                && all.len() > start
                && let Entry::Vacant(slot) = entries.entry(word.to_ascii_lowercase())
            {
                slot.insert(start..all.len());
            } else {
                // An unknown symbol, no phones at all, or a word listed before.
                all.truncate(start);
            }
        }
        if entries.is_empty() {
            return Err(Error::Model(format!(
                "{} parsed to an empty lexicon — wrong file?",
                path.display()
            )));
        }
        Ok(Self {
            entries,
            phones: all,
        })
    }

    #[must_use]
    pub fn lookup(&self, word: &str) -> Option<&[Phone]> {
        let at = self.entries.get(word)?;
        self.phones.get(at.clone())
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn write_temp(content: &str) -> std::path::PathBuf {
        let path = std::env::temp_dir().join("ffai_lexicon_test.dict");
        std::fs::write(&path, content).unwrap();
        path
    }

    #[test]
    fn parses_words_stress_and_skips_variants() {
        let path =
            write_temp("canoe K AH0 N UW1\nbirch B ER1 CH\nthe DH AH0\nthe(2) DH IY0\n# comment\n");
        let lex = Lexicon::load(&path).unwrap();
        std::fs::remove_file(&path).ok();

        // Content assertions, not shape: the exact phones and stresses.
        let canoe = lex.lookup("canoe").unwrap();
        assert_eq!(
            canoe
                .iter()
                .map(|p| (p.symbol(), p.stress))
                .collect::<Vec<_>>(),
            vec![("K", 0), ("AH", 0), ("N", 0), ("UW", 1)]
        );
        assert!(canoe[1].is_vowel() && !canoe[0].is_vowel());
        // First variant wins; `the(2)` must not override.
        assert_eq!(lex.lookup("the").unwrap()[1].symbol(), "AH");
        assert_eq!(lex.lookup("missing"), None);
    }

    /// The loader written word by word: a `Vec` per pronunciation, every byte
    /// widened. What `Lexicon::load` has to agree with.
    fn load_word_by_word(bytes: &[u8]) -> HashMap<String, Vec<Phone>> {
        let text: String = bytes.iter().map(|&b| b as char).collect();
        let mut entries = HashMap::new();
        for line in text.lines() {
            let line = line.split('#').next().unwrap_or("").trim();
            let Some((word, phones)) = line.split_once(' ') else {
                continue;
            };
            if word.ends_with(')') {
                continue;
            }
            let parsed: Option<Vec<Phone>> = phones.split_whitespace().map(Phone::parse).collect();
            if let Some(p) = parsed.filter(|p| !p.is_empty()) {
                entries.entry(word.to_ascii_lowercase()).or_insert(p);
            }
        }
        entries
    }

    /// Hand-made lines for every way a line can be refused, then a few thousand
    /// made-up ones: the same words with the same phones, whether the bytes are
    /// ASCII or not.
    #[test]
    fn load_matches_word_by_word() {
        let mut content = b"canoe K AH0 N UW1\r\n  Birch B ER1 CH  \nthe DH AH0\nthe DH IY0\n\
            the(2) DH IY0\nTHE DH IY1\nbad K QQ1 T\nbad K AE1 T # second try\nempty  # none\n\
            alone\n# a comment line\ntab\tK AE1\nspaced  K   AE1\tT\n\nlast L AE1 S T"
            .to_vec();
        for i in 0..4000usize {
            // Some words come up twice, some symbols do not exist.
            content.extend_from_slice(format!("\nword{}", i % 3100).as_bytes());
            for j in 0..i % 9 {
                let sym = SYMBOLS.get((i * 7 + j * 13) % 41).unwrap_or(&"XX");
                content.extend_from_slice(format!(" {sym}{}", j % 3).as_bytes());
            }
        }
        let mut latin = content.clone();
        latin.extend_from_slice(b"\nd\xe9j\xe0 D EY1 ZH AA2\n\xa0nbsp K AE1\x85T\nK\xc9 K EY1");
        for bytes in [content, latin] {
            let path =
                std::env::temp_dir().join(format!("ffai_lexicon_{}.dict", std::process::id()));
            std::fs::write(&path, &bytes).unwrap();
            let lex = Lexicon::load(&path).unwrap();
            std::fs::remove_file(&path).ok();
            let want = load_word_by_word(&bytes);
            assert!(want.len() > 2000 && want.contains_key("last"));
            assert_eq!(lex.len(), want.len());
            for (word, phones) in &want {
                assert_eq!(lex.lookup(word), Some(phones.as_slice()), "{word:?}");
            }
        }
    }

    /// The definition `Phone::parse` has to agree with: a binary search in the
    /// sorted names.
    fn parse_by_search(token: &str) -> Option<Phone> {
        let (sym, stress) = match token.as_bytes().last() {
            Some(d @ b'0'..=b'2') => (&token[..token.len() - 1], d - b'0'),
            _ => (token, 0),
        };
        SYMBOLS.binary_search(&sym).ok().map(|i| Phone {
            sym: u8::try_from(i).unwrap(),
            stress,
        })
    }

    /// Every token of up to two ASCII characters, each with and without a
    /// digit behind it, and longer ones: known names, unknown names, small
    /// letters and signs on either side of the alphabet.
    #[test]
    fn parse_matches_the_search() {
        let check = |token: &str| {
            assert_eq!(Phone::parse(token), parse_by_search(token), "{token:?}");
        };
        check("");
        let mut found = 0;
        for a in (0u8..128).map(char::from) {
            check(&a.to_string());
            for b in (0u8..128).map(char::from) {
                let token = format!("{a}{b}");
                check(&token);
                for tail in ["0", "1", "2", "3", "A", "\u{e9}"] {
                    check(&format!("{token}{tail}"));
                }
                found += usize::from(Phone::parse(&format!("{token}1")).is_some());
            }
        }
        // With a digit behind two characters, only the names of two letters.
        assert_eq!(found, SYMBOLS.iter().filter(|s| s.len() == 2).count());
        for token in ["\u{e9}", "A\u{e9}", "AHH", "AH01", "NG\u{e9}1"] {
            check(token);
        }
    }

    #[test]
    fn symbol_indices_match_their_names() {
        assert!(SYMBOLS.is_sorted());
        assert_eq!(SYMBOLS.len(), 39);
        for (name, index) in [("AA", arpa::AA), ("NG", arpa::NG), ("ZH", arpa::ZH)] {
            assert_eq!(SYMBOLS[usize::from(index)], name);
        }
        // The string form of `is_vowel`: the vowels are the symbols that begin
        // with a vowel letter.
        for (sym, name) in (0u8..).zip(SYMBOLS) {
            let phone = Phone { sym, stress: 0 };
            assert_eq!(phone.symbol(), *name);
            assert_eq!(
                phone.is_vowel(),
                name.starts_with(['A', 'E', 'I', 'O', 'U']),
                "{name}"
            );
        }
    }
}
