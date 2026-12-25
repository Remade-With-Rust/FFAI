//! IPA phoneme string → the voice's model-input id sequence.
//!
//! A piper voice's `.onnx.json` carries `phoneme_id_map`: one espeak IPA
//! codepoint-cluster → id. The model was trained on sequences interleaved
//! with pad (id 0) and framed by BOS `^` / EOS `$`:
//!
//! ```text
//! ^ _ p1 _ p2 _ ... pN _ $      (ids: 1, 0, i1, 0, i2, 0, ..., iN, 0, 2)
//! ```
//!
//! — verified character-for-character against piper's own `phonemes_to_ids`
//! on the pinned fixtures (the `ids` tensor in tests/fixtures/vits).

use std::collections::HashMap;
use std::path::Path;

use ffai_core::error::{Error, Result};

/// Codepoints below this are looked up by index: ASCII, Latin, the IPA block,
/// the stress and length marks, the combining marks and Greek. That is all of
/// espeak's IPA but a handful (`ᵻ`, the arrows), which go through a map.
const DIRECT: usize = 0x400;

/// Codepoint → ids, resolved when the voice is loaded.
///
/// The lookup is per character, so only keys of one codepoint can match; a
/// longer key in the config was never reachable and is not kept.
pub struct PhonemeIdMap {
    direct: Vec<Option<Box<[i64]>>>,
    rest: HashMap<char, Box<[i64]>>,
    pad: i64,
    bos: i64,
    eos: i64,
}

impl PhonemeIdMap {
    /// Parse from a voice config JSON (the `.onnx.json` shipped beside every
    /// piper voice, staged as `voice-config.json` in the model cache).
    pub fn load(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)?;
        Self::from_json(&text)
    }

    pub fn from_json(text: &str) -> Result<Self> {
        let v: serde_json::Value = serde_json::from_str(text)
            .map_err(|e| Error::Model(format!("voice config parse: {e}")))?;
        let obj = v
            .get("phoneme_id_map")
            .and_then(|m| m.as_object())
            .ok_or_else(|| Error::Model("voice config has no phoneme_id_map".into()))?;
        let mut map = Self {
            direct: vec![None; DIRECT],
            rest: HashMap::new(),
            pad: 0,
            bos: 1,
            eos: 2,
        };
        for (k, ids) in obj {
            let ids: Box<[i64]> = ids
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(serde_json::Value::as_i64)
                .collect();
            let mut chars = k.chars();
            if let (Some(c), None) = (chars.next(), chars.next()) {
                map.insert(c, ids);
            }
        }
        map.pad = map.first_id('_').unwrap_or(map.pad);
        map.bos = map.first_id('^').unwrap_or(map.bos);
        map.eos = map.first_id('$').unwrap_or(map.eos);
        Ok(map)
    }

    /// One sentence of IPA (one codepoint cluster per char, as
    /// [`crate::tts::phonemize`] emits) → interleaved id sequence.
    /// Unknown codepoints are skipped, counted, and reported — piper does the
    /// same (logs and drops); a hard error mid-sentence would turn one exotic
    /// character into no audio at all.
    #[must_use]
    pub fn sentence_to_ids(&self, ipa: &str) -> (Vec<i64>, usize) {
        // A pad and an id for each codepoint. The byte length is at least the
        // number of codepoints, so this does not grow unless a key has several
        // ids.
        let mut ids = Vec::with_capacity(2 * ipa.len() + 3);
        ids.push(self.bos);
        let mut unknown = 0usize;
        for c in ipa.chars() {
            match self.ids_of(c) {
                Some(&[id]) => ids.extend([self.pad, id]),
                Some(several) => {
                    ids.push(self.pad);
                    ids.extend_from_slice(several);
                }
                None => unknown += 1,
            }
        }
        ids.extend([self.pad, self.eos]);
        (ids, unknown)
    }

    fn insert(&mut self, c: char, ids: Box<[i64]>) {
        match self.direct.get_mut(c as usize) {
            Some(slot) => *slot = Some(ids),
            None => {
                self.rest.insert(c, ids);
            }
        }
    }

    fn ids_of(&self, c: char) -> Option<&[i64]> {
        self.direct
            .get(c as usize)
            .map_or_else(|| self.rest.get(&c).map(|v| &**v), Option::as_deref)
    }

    fn first_id(&self, c: char) -> Option<i64> {
        self.ids_of(c).and_then(|v| v.first().copied())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interleaves_pad_and_frames_with_bos_eos() {
        // The exact framing piper's phonemes_to_ids produces (verified
        // against the pinned fixture ids for hvd-01-01).
        let map = PhonemeIdMap::from_json(
            r#"{"phoneme_id_map": {"^": [1], "$": [2], "_": [0], "ð": [41], "ə": [59], " ": [3]}}"#,
        )
        .unwrap();
        let (ids, unknown) = map.sentence_to_ids("ðə ə");
        assert_eq!(ids, vec![1, 0, 41, 0, 59, 0, 3, 0, 59, 0, 2]);
        assert_eq!(unknown, 0);

        let (_, unknown) = map.sentence_to_ids("ðəQ");
        assert_eq!(unknown, 1, "unknown codepoints are counted, not fatal");
    }

    /// The lookup before it was resolved at load: one `String` and one hash of
    /// it per character.
    fn by_string(map: &HashMap<String, Vec<i64>>, ipa: &str) -> (Vec<i64>, usize) {
        let id_of = |key: &str| map.get(key).and_then(|v| v.first().copied());
        let pad = id_of("_").unwrap_or(0);
        let mut ids = vec![id_of("^").unwrap_or(1)];
        let mut unknown = 0;
        for c in ipa.chars() {
            match map.get(c.to_string().as_str()) {
                Some(v) => {
                    ids.push(pad);
                    ids.extend(v);
                }
                None => unknown += 1,
            }
        }
        ids.push(pad);
        ids.push(id_of("$").unwrap_or(2));
        (ids, unknown)
    }

    #[test]
    fn table_matches_the_string_map() {
        // Keys on both sides of the direct table's end, keys with several ids
        // and with none, and a key of two codepoints that no character reaches.
        let configs = [
            r#"{"phoneme_id_map": {"^": [1], "$": [2], "_": [0], " ": [3], "ð": [41],
                "ˈ": [120], "ː": [122], "θ": [126], "Ͽ": [7], "Ѐ": [8], "ᵻ": [128],
                "↓": [9, 10], "ʔ": [11, 12, 13], "ɡ": [], "n̩": [77], "": [78]}}"#,
            // No framing keys, or framing keys without ids: the defaults hold.
            r#"{"phoneme_id_map": {"a": [5], "_": []}}"#,
            r#"{"phoneme_id_map": {"^": [30, 31], "$": [32], "_": [33, 34], "a": [5]}}"#,
        ];
        let every: String = (0..0x3000u32).filter_map(char::from_u32).collect();
        for json in configs {
            let map = PhonemeIdMap::from_json(json).unwrap();
            let v: serde_json::Value = serde_json::from_str(json).unwrap();
            let strings: HashMap<String, Vec<i64>> =
                serde_json::from_value(v["phoneme_id_map"].clone()).unwrap();
            for ipa in ["", "ˈaʔn̩↓ ᵻθ", "😀a", every.as_str()] {
                assert_eq!(map.sentence_to_ids(ipa), by_string(&strings, ipa));
            }
        }
    }
}
