//! Test fixtures: small random models as real `GGUF` bytes, so the loader, the engine and the
//! tokenizer are tested whole without the 1.2 GB file.

use rusty_ternary::gguf::{ARCHITECTURE, TYPE_F16, TYPE_F32, TYPE_I2_S};
use rusty_ternary::i2s::pack;

use crate::model::Model;

/// A deterministic stream (PCG-ish).
pub struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0 >> 33
    }

    /// In `[-scale, scale)`.
    pub fn f32(&mut self, scale: f32) -> f32 {
        let u = self.next() as f32 / 2_147_483_648.0;
        (u * 2.0 - 1.0) * scale
    }
}

/// A metadata value.
pub enum Meta {
    Text(String),
    U32(u32),
    F32(f32),
    I32s(Vec<i32>),
    Texts(Vec<String>),
}

/// The parts of a `GGUF` v3 file.
#[derive(Default)]
pub struct File {
    pub meta: Vec<(String, Meta)>,
    /// Name, dims (innermost first), type, bytes.
    pub tensors: Vec<(String, Vec<u64>, u32, Vec<u8>)>,
}

fn text(out: &mut Vec<u8>, s: &str) {
    out.extend((s.len() as u64).to_le_bytes());
    out.extend(s.as_bytes());
}

impl File {
    pub fn meta(&mut self, key: &str, v: Meta) {
        self.meta.push((key.to_owned(), v));
    }

    pub fn f32s(&mut self, name: &str, dims: Vec<u64>, v: &[f32]) {
        let b = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        self.tensors.push((name.to_owned(), dims, TYPE_F32, b));
    }

    /// The file's bytes: header, metadata, tensor entries, then the data on 32-byte boundaries.
    pub fn bytes(&self) -> Vec<u8> {
        let mut f = Vec::new();
        f.extend(b"GGUF");
        f.extend(3u32.to_le_bytes());
        f.extend((self.tensors.len() as u64).to_le_bytes());
        f.extend((self.meta.len() as u64).to_le_bytes());
        for (k, v) in &self.meta {
            text(&mut f, k);
            match v {
                Meta::Text(s) => {
                    f.extend(8u32.to_le_bytes());
                    text(&mut f, s);
                }
                Meta::U32(x) => {
                    f.extend(4u32.to_le_bytes());
                    f.extend(x.to_le_bytes());
                }
                Meta::F32(x) => {
                    f.extend(6u32.to_le_bytes());
                    f.extend(x.to_le_bytes());
                }
                Meta::I32s(v) => {
                    f.extend([9u32, 5].map(u32::to_le_bytes).concat());
                    f.extend((v.len() as u64).to_le_bytes());
                    f.extend(v.iter().flat_map(|x| x.to_le_bytes()));
                }
                Meta::Texts(v) => {
                    f.extend([9u32, 8].map(u32::to_le_bytes).concat());
                    f.extend((v.len() as u64).to_le_bytes());
                    for s in v {
                        text(&mut f, s);
                    }
                }
            }
        }
        let mut at = 0usize;
        for (name, dims, ty, b) in &self.tensors {
            text(&mut f, name);
            f.extend((dims.len() as u32).to_le_bytes());
            for d in dims {
                f.extend(d.to_le_bytes());
            }
            f.extend(ty.to_le_bytes());
            f.extend((at as u64).to_le_bytes());
            at = (at + b.len()).next_multiple_of(32);
        }
        for (_, _, _, b) in &self.tensors {
            f.resize(f.len().next_multiple_of(32), 0);
            f.extend(b);
        }
        // A file with no tensors still ends on the data's boundary.
        f.resize(f.len().next_multiple_of(32), 0);
        f
    }
}

/// Vocabulary, width, blocks, query heads, key/value heads and feed-forward width of [`model`].
pub const VOCAB: usize = 300;
pub const EMBD: usize = 256;
pub const LAYERS: usize = 3;
pub const HEADS: usize = 8;
pub const KV_HEADS: usize = 2;
pub const FFN: usize = 384;

/// A random `BitNet` b1.58 model file: groups of 4 query heads, heads 32 wide.
pub fn model_file(seed: u64) -> File {
    let mut r = Rng(seed);
    let mut f = File::default();
    let key = |k: &str| format!("{ARCHITECTURE}.{k}");
    f.meta("general.architecture", Meta::Text(ARCHITECTURE.into()));
    for (k, v) in [
        ("embedding_length", EMBD),
        ("block_count", LAYERS),
        ("attention.head_count", HEADS),
        ("attention.head_count_kv", KV_HEADS),
        ("feed_forward_length", FFN),
    ] {
        f.meta(&key(k), Meta::U32(v as u32));
    }
    f.meta(&key("attention.layer_norm_rms_epsilon"), Meta::F32(1e-5));
    f.meta(&key("rope.freq_base"), Meta::F32(500_000.0));
    let emb = (0..VOCAB * EMBD)
        .flat_map(|_| half::f16::from_f32(r.f32(1.5)).to_bits().to_le_bytes())
        .collect();
    f.tensors.push((
        "token_embd.weight".into(),
        vec![EMBD as u64, VOCAB as u64],
        TYPE_F16,
        emb,
    ));
    let kv = EMBD / HEADS * KV_HEADS;
    for l in 0..LAYERS {
        for (n, len) in [
            ("attn_norm", EMBD),
            ("attn_sub_norm", EMBD),
            ("ffn_norm", EMBD),
            ("ffn_sub_norm", FFN),
        ] {
            let v: Vec<f32> = (0..len).map(|_| 1.0 + r.f32(0.5)).collect();
            f.f32s(&format!("blk.{l}.{n}.weight"), vec![len as u64], &v);
        }
        for (n, rows, cols) in [
            ("attn_q", EMBD, EMBD),
            ("attn_k", kv, EMBD),
            ("attn_v", kv, EMBD),
            ("attn_output", EMBD, EMBD),
            ("ffn_gate", FFN, EMBD),
            ("ffn_up", FFN, EMBD),
            ("ffn_down", EMBD, FFN),
        ] {
            let trits: Vec<i8> = (0..rows * cols).map(|_| (r.next() % 3) as i8 - 1).collect();
            let b = pack(&trits, rows, cols, 0.05 + r.f32(0.02).abs()).expect("pack");
            f.tensors.push((
                format!("blk.{l}.{n}.weight"),
                vec![cols as u64, rows as u64],
                TYPE_I2_S,
                b,
            ));
        }
    }
    let v: Vec<f32> = (0..EMBD).map(|_| 1.0 + r.f32(0.5)).collect();
    f.f32s("output_norm.weight", vec![EMBD as u64], &v);
    f
}

/// [`model_file`], loaded.
pub fn model(seed: u64) -> Model {
    Model::from_bytes(model_file(seed).bytes()).expect("the tiny model loads")
}

/// A LoRA adapter file for [`model`]: rank 4 on every projection of every block.
pub fn adapter_file(seed: u64) -> File {
    const RANK: usize = 4;
    let mut r = Rng(seed);
    let mut f = File::default();
    f.meta("general.type", Meta::Text("adapter".into()));
    f.meta("general.architecture", Meta::Text(ARCHITECTURE.into()));
    f.meta("adapter.type", Meta::Text("lora".into()));
    f.meta("adapter.lora.alpha", Meta::F32(8.0));
    let kv = EMBD / HEADS * KV_HEADS;
    for l in 0..LAYERS {
        for (n, rows, cols) in [
            ("attn_q", EMBD, EMBD),
            ("attn_k", kv, EMBD),
            ("attn_v", kv, EMBD),
            ("attn_output", EMBD, EMBD),
            ("ffn_gate", FFN, EMBD),
            ("ffn_up", FFN, EMBD),
            ("ffn_down", EMBD, FFN),
        ] {
            let a: Vec<f32> = (0..RANK * cols).map(|_| r.f32(0.05)).collect();
            let b: Vec<f32> = (0..rows * RANK).map(|_| r.f32(0.05)).collect();
            let name = format!("blk.{l}.{n}.weight");
            f.f32s(
                &format!("{name}.lora_a"),
                vec![cols as u64, RANK as u64],
                &a,
            );
            f.f32s(
                &format!("{name}.lora_b"),
                vec![RANK as u64, rows as u64],
                &b,
            );
        }
    }
    f
}
