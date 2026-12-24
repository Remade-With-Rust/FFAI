//! The hash behind the word tables of the text front end.
//!
//! The standard map hashes with `SipHash`, which is made to hold against keys
//! chosen to collide. The keys of these maps are the crate's own word lists and
//! the pinned pronunciation dictionary: text to be spoken is looked up in them
//! and never put in. So the front end can afford a hash of a few instructions,
//! one multiplication per eight bytes.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

/// A map keyed by words, or by pairs of words.
pub type WordMap<K, V> = HashMap<K, V, BuildHasherDefault<WordHasher>>;

/// See the module docs. For string keys: bytes that arrive together count as
/// one word, and its length goes in with it.
#[derive(Default)]
pub struct WordHasher(u64);

impl WordHasher {
    #[inline(always)]
    const fn add(&mut self, v: u64) {
        self.0 = (self.0.rotate_left(5) ^ v).wrapping_mul(0xf135_7aea_2e62_a9c5);
    }
}

impl Hasher for WordHasher {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        // Two loads that may overlap cover any length without a loop over the
        // last bytes.
        if let Some(tail) = bytes.last_chunk::<8>() {
            let (blocks, _) = bytes[..bytes.len() - 1].as_chunks::<8>();
            for block in blocks {
                self.add(u64::from_le_bytes(*block));
            }
            self.add(u64::from_le_bytes(*tail));
        } else if let (Some(head), Some(tail)) = (bytes.first_chunk::<4>(), bytes.last_chunk::<4>())
        {
            let (head, tail) = (u32::from_le_bytes(*head), u32::from_le_bytes(*tail));
            self.add(u64::from(head) | u64::from(tail) << 32);
        } else if let (Some(first), Some(last)) = (bytes.first(), bytes.last()) {
            let middle = bytes[bytes.len() / 2];
            self.add(u64::from(*first) | u64::from(middle) << 8 | u64::from(*last) << 16);
        }
        self.0 = self.0.wrapping_add(bytes.len() as u64);
    }

    /// The mark `str` writes behind its bytes. The length is in already.
    #[inline]
    fn write_u8(&mut self, _: u8) {}

    #[inline]
    fn finish(&self) -> u64 {
        // The map takes its bucket from the low bits; the multiplication mixes
        // best into the high ones.
        self.0.rotate_left(20)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;
    use std::hash::{BuildHasher, Hash};

    fn hash_of(key: impl Hash) -> u64 {
        BuildHasherDefault::<WordHasher>::default().hash_one(key)
    }

    /// Words made of few letters, of every length up to 20: no two share a
    /// hash, and they spread over the buckets of a map about as evenly as
    /// random numbers would.
    #[test]
    fn different_words_hash_apart() {
        let mut words = HashSet::new();
        for n in 0..60_000usize {
            let (mut v, mut word) = (n, String::new());
            for _ in 0..n % 21 {
                word.push(char::from(b'a' + (v % 5) as u8));
                v = v / 5 + n % 7;
            }
            words.insert(word);
        }
        assert!(words.len() > 20_000, "{}", words.len());
        let hashes: HashSet<u64> = words.iter().map(hash_of).collect();
        assert_eq!(hashes.len(), words.len());

        let buckets = words.len().next_power_of_two();
        let used: HashSet<u64> = hashes.iter().map(|h| h % buckets as u64).collect();
        let load = words.len() as f64 / buckets as f64;
        let expected = buckets as f64 * (1.0 - (-load).exp());
        assert!(
            used.len() as f64 > 0.95 * expected,
            "{} buckets of {expected}",
            used.len()
        );
    }

    /// A pair is not the two words run together, nor the pair turned round.
    #[test]
    fn pairs_keep_their_boundary_and_order() {
        assert_ne!(hash_of(("on", "the")), hash_of(("ont", "he")));
        assert_ne!(hash_of(("on", "the")), hash_of(("the", "on")));
        assert_ne!(hash_of(("on", "the")), hash_of("onthe"));
        assert_ne!(hash_of("abcd"), hash_of("abcdabcd"));
        assert_eq!(hash_of("on"), hash_of(String::from("on")));
    }
}
