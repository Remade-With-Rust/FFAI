//! Instruction-count instrument: one mode a run, one region a mode, one thread.
//!
//! ```text
//! MINERVA_GGUF=model.gguf MINERVA_HEAD_FILE=model.mnvh ir_minerva <mode>
//! ```
//!
//! | mode | the counted region |
//! |---|---|
//! | `prefill` | [`Session::prefill`] of a 35-token chat prompt |
//! | `decode` | 4 greedy tokens through the head screen, after an uncounted 24-token prefill |
//! | `chat` | 4 sampled tokens as the server draws them by default (top-k through the screen, one seeded draw, the streamed text) |
//! | `logprobs` | 3 tokens through the full `f16` head with their log-probabilities (`generate --logprobs`) |
//! | `load` | what the server does before it listens: map and check the model, open the head file, build the tokenizer, make a session |
//! | `head` | [`HeadQ8::build`]: the screen made from the `f16` head (the first token's one-time cost without a head file) |
//! | `tokenize` | encode a document of mixed text, then stream its ids back to text |
//! | `sample` | 48 seeded draws from real logits, full vocabulary in, default settings |
//!
//! Count with `valgrind --tool=callgrind --collect-atstart=no --toggle-collect='*ir_region_<mode>*'`.
//! Everything outside the region (loading, the prompt before a decode, the hashes) is not
//! counted. The anchors on stdout must not move when the work is the same.
//!
//! `MINERVA_HEAD_FILE` is the prepared screen; it is made on the first run if it is missing.

use std::path::{Path, PathBuf};

use ffai_minerva::engine::{self, Session};
use ffai_minerva::head::HeadQ8;
use ffai_minerva::model::Model;
use ffai_minerva::sampling::{Rng, Sampling, sample, sample_from};
use ffai_minerva::simd::Isa;
use ffai_minerva::tokenizer::{StreamDecoder, Tokenizer};

/// Prompt tokens the `prefill` mode feeds: four tiles of eight and a tail of three, as an
/// arbitrary prompt has.
const PREFILL: usize = 35;
/// Prompt tokens before the decode modes start.
const CONTEXT: usize = 24;
/// Tokens a decode mode generates.
const STEPS: usize = 4;
/// The server's default sampling settings, with a fixed seed.
const SETTINGS: Sampling = Sampling {
    temperature: 0.8,
    top_k: 40,
    top_p: 0.95,
    min_p: 0.05,
    seed: 42,
};

const QUESTION: &str = "I have a small vegetable garden behind the house, about four metres by \
six, and last summer the tomatoes split before they were ripe. Could you explain what causes \
that, how often I should water in July, and which 2 or 3 varieties cope best with heavy rain?";

/// The document the `tokenize` mode encodes, repeated [`COPIES`] times: prose, code, numbers,
/// a table, other scripts, and special-token text.
const DOCUMENT: &str = "\
The harbour had been quiet since morning. Two boats lay against the inner wall, and the \
third, which belonged to Marta's uncle, was up on the slip with half its planks off. She'd \
promised to help him finish before the weather turned; it hadn't turned yet, but the swallows \
were flying low and the old men on the bench weren't talking much.

\"You're late,\" he said, without looking round.

\"I'm not. It's ten past eight.\" She put the bag down and counted what was left: 14 planks, \
3 boxes of copper nails, one tin of varnish (nearly empty), and the plane that nobody was \
allowed to touch. \"We'll need more varnish. Antidisestablishmentarianism wouldn't fill a \
bigger tin.\"

## Tides, week 32

| day | high water | height (m) | low water |
|-----|-----------:|-----------:|----------:|
| Mon | 04:17      | 5.82       | 10:41     |
| Tue | 05:02      | 5.61       | 11:23     |
| Wed | 05:49      | 5.33       | 12:06     |

```rust
fn next_high(prev: u32, table: &[(u32, f32)]) -> Option<(u32, f32)> {
    // Entries are minutes after midnight, ascending.
    table.iter().copied().find(|&(t, _)| t > prev)
}

#[derive(Debug, Clone, PartialEq)]
struct Reading { station_id: u64, depth_mm: i32, taken_at: String }
```

{\"station\": 20417, \"readings\": [1021.5, 1019.75, 1018.0], \"ok\": true, \"note\": null}
https://example.org/tides?week=32&unit=m#table  user@example.org  C:\\data\\tides\\w32.csv

Der Wetterbericht sagte für den Nachmittag Böen bis 65 km/h voraus; l'après-midi serait plus \
calme, d'après la radio. El niño preguntó: ¿cuándo volverán los barcos? Лодки вернулись к \
вечеру, и дождь начался только ночью. 潮位表は毎週月曜日に更新されます。바다는 조용했다. \
كان البحر هادئا.  🌊⛵🙂

User: And what did the uncle say?<|eot_id|>Assistant: He said that a boat waits for nobody, \
and that the varnish could be bought on Thursday.<|eot_id|>

";

/// Copies of [`DOCUMENT`] in the encoded text.
const COPIES: usize = 64;
/// Draws the `sample` mode makes.
const DRAWS: usize = 48;

/// FNV-1a, over bytes.
struct Fnv(u64);

impl Fnv {
    const fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }
    fn eat(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0 ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
        }
    }
    fn floats(&mut self, v: &[f32]) {
        for x in v {
            self.eat(&x.to_bits().to_le_bytes());
        }
    }
    fn ids(&mut self, v: &[u32]) {
        for x in v {
            self.eat(&x.to_le_bytes());
        }
    }
}

type Res<T> = Result<T, Box<dyn std::error::Error>>;

#[inline(never)]
fn ir_region_prefill(s: &mut Session<'_>, ids: &[u32]) -> Result<(), engine::StepError> {
    s.prefill(ids)
}

#[inline(never)]
fn ir_region_decode(s: &mut Session<'_>, first: u32) -> Result<Vec<u32>, engine::StepError> {
    let mut out = Vec::with_capacity(STEPS);
    let mut next = first;
    for _ in 0..STEPS {
        next = s.step_argmax(next)?;
        out.push(next);
    }
    Ok(out)
}

#[inline(never)]
fn ir_region_chat(
    s: &mut Session<'_>,
    tok: &Tokenizer,
    first: u32,
) -> Result<(Vec<u32>, String, usize), engine::StepError> {
    let (mut out, mut text, mut rows) = (Vec::with_capacity(STEPS), String::new(), 0);
    let mut rng = Rng::new(SETTINGS.seed);
    let mut dec = StreamDecoder::new();
    let mut next = first;
    for _ in 0..STEPS {
        let (cands, n) = s.step_top_k(next, SETTINGS.top_k)?;
        next = sample_from(&cands, &SETTINGS, &mut rng);
        out.push(next);
        rows += n;
        text.push_str(&dec.push(tok, next));
    }
    text.push_str(&dec.finish());
    Ok((out, text, rows))
}

/// Each step's token, its log-probability and its top 8.
type Scored = Vec<(u32, f64, Vec<(u32, f64)>)>;

#[inline(never)]
fn ir_region_logprobs(s: &mut Session<'_>, first: u32) -> Result<Scored, engine::StepError> {
    let mut out = Vec::with_capacity(STEPS);
    let mut next = first;
    for _ in 0..STEPS - 1 {
        let logits = s.step(next, true)?.unwrap_or_default();
        next = engine::argmax(logits);
        let norm = engine::log_norm(logits);
        let top = engine::top_k_logprobs_norm(logits, 8, norm);
        out.push((next, engine::logprob(logits, norm, next), top));
    }
    Ok(out)
}

/// The server's start: the model, the head file, the tokenizer, a session of 4,096 positions.
#[inline(never)]
fn ir_region_load(gguf: &Path, head: &Path) -> Res<(Model, Tokenizer)> {
    let m = Model::load(gguf)?;
    m.screen.attach(HeadQ8::open(&m, head)?);
    let tok = Tokenizer::from_gguf(m.file_bytes())?;
    std::hint::black_box(Session::new(&m, 4096).pos());
    Ok((m, tok))
}

#[inline(never)]
fn ir_region_head(m: &Model) -> HeadQ8 {
    HeadQ8::build(m)
}

#[inline(never)]
fn ir_region_tokenize(tok: &Tokenizer, text: &str) -> (Vec<u32>, String) {
    let ids = tok.encode(text, true);
    let mut dec = StreamDecoder::new();
    let mut back = String::with_capacity(text.len() + 64);
    for &id in &ids {
        back.push_str(&dec.push(tok, id));
    }
    back.push_str(&dec.finish());
    (ids, back)
}

#[inline(never)]
fn ir_region_sample(logits: &[Vec<f32>]) -> Vec<u32> {
    let mut rng = Rng::new(SETTINGS.seed);
    (0..DRAWS)
        .map(|i| sample(&logits[i % logits.len()], &SETTINGS, &mut rng))
        .collect()
}

fn env_path(name: &str) -> Res<PathBuf> {
    std::env::var_os(name)
        .map(PathBuf::from)
        .ok_or_else(|| format!("set {name}").into())
}

/// The prepared screen's file. If it is missing, a child process makes it (`prepare`), so this
/// process does the same work, and holds the same tables, whether or not the file was there.
fn head_file() -> Res<PathBuf> {
    let path = env_path("MINERVA_HEAD_FILE")?;
    if !path.exists() {
        let exe = std::env::args_os().next().ok_or("no program name")?;
        let status = std::process::Command::new(exe).arg("prepare").status()?;
        if !status.success() {
            return Err("the head file could not be made".into());
        }
    }
    Ok(path)
}

/// `prepare`: build the screen and write it (aside, then renamed: two runs may start together).
fn prepare(gguf: &Path) -> Res<()> {
    let path = env_path("MINERVA_HEAD_FILE")?;
    let m = Model::load(gguf)?;
    let tmp = path.with_extension(format!("{}.tmp", std::process::id()));
    HeadQ8::build(&m).write(&m, &tmp)?;
    std::fs::rename(&tmp, &path)?;
    Ok(())
}

/// The question as the chat template renders it, cut to `n` tokens.
fn prompt(tok: &Tokenizer, n: usize) -> Res<Vec<u32>> {
    let text = tok.apply_chat_template(&[("user".into(), QUESTION.into())], true)?;
    let mut ids = tok.encode(&text, true);
    if ids.len() < n {
        return Err(format!("the prompt has {} tokens, want {n}", ids.len()).into());
    }
    ids.truncate(n);
    Ok(ids)
}

fn hash_ids(ids: &[u32]) -> u64 {
    let mut f = Fnv::new();
    f.ids(ids);
    f.0
}

fn run() -> Res<()> {
    let mode = std::env::args().nth(1).unwrap_or_default();
    // One worker, and it is this thread: every parallel region then runs inside the toggled
    // function's thread, and nested regions fork through its own deque, as in the binaries.
    rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .use_current_thread()
        .build_global()?;
    let gguf = env_path("MINERVA_GGUF")?;
    let isa = Isa::from_env().name();

    if mode == "prepare" {
        return prepare(&gguf);
    }
    if mode == "load" {
        let head = head_file()?;
        let (m, tok) = ir_region_load(&gguf, &head)?;
        let ids = tok.encode(DOCUMENT, true);
        let mut f = Fnv::new();
        for l in &m.layers {
            f.floats(&l.attn_norm);
            for t in [&l.q, &l.k, &l.v, &l.o, &l.gate, &l.up, &l.down] {
                f.eat(&(t.codes as u64).to_le_bytes());
                f.floats(&[t.scale]);
            }
        }
        println!(
            "load: isa {isa} | {} layers fnv {:016x} | {} tokens, document {} ids fnv {:016x} | screen {} {} bytes",
            m.cfg.layers,
            f.0,
            tok.len(),
            ids.len(),
            hash_ids(&ids),
            m.screen.source(),
            m.screen.get(&m).bytes()
        );
        return Ok(());
    }

    let m = Model::load(&gguf)?;
    if mode == "head" {
        let h = ir_region_head(&m);
        // The whole screen, by way of its file format.
        let tmp = std::env::temp_dir().join(format!("ir_minerva-{}.mnvh", std::process::id()));
        h.write(&m, &tmp)?;
        let bytes = std::fs::read(&tmp)?;
        std::fs::remove_file(&tmp)?;
        let mut f = Fnv::new();
        f.eat(&bytes);
        println!("head: isa {isa} | {} bytes fnv {:016x}", bytes.len(), f.0);
        return Ok(());
    }

    let tok = Tokenizer::from_gguf(m.file_bytes())?;
    if mode == "tokenize" {
        let text = DOCUMENT.repeat(COPIES);
        let (ids, back) = ir_region_tokenize(&tok, &text);
        println!(
            "tokenize: {} bytes -> {} ids fnv {:016x} | round trip {}",
            text.len(),
            ids.len(),
            hash_ids(&ids),
            back.strip_prefix("<|begin_of_text|>") == Some(text.as_str())
        );
        return Ok(());
    }

    let mut s = Session::new(&m, 128);
    match mode.as_str() {
        "prefill" => {
            let ids = prompt(&tok, PREFILL + 1)?;
            ir_region_prefill(&mut s, &ids[..PREFILL])?;
            let logits = s.step(ids[PREFILL], true)?.unwrap_or_default();
            let mut f = Fnv::new();
            f.floats(logits);
            println!(
                "prefill: isa {isa} | {PREFILL} tokens fnv {:016x} | next logits fnv {:016x} argmax {}",
                hash_ids(&ids[..PREFILL]),
                f.0,
                engine::argmax(logits)
            );
        }
        "decode" | "chat" => {
            m.screen.attach(HeadQ8::open(&m, &head_file()?)?);
            let ids = prompt(&tok, CONTEXT + 1)?;
            s.prefill(&ids[..CONTEXT])?;
            if mode == "decode" {
                let out = ir_region_decode(&mut s, ids[CONTEXT])?;
                println!(
                    "decode: isa {isa} | ids {out:?} | screen stats {:?} | {}",
                    s.screen_stats,
                    tok.decode(&out).escape_debug()
                );
            } else {
                let (out, text, rows) = ir_region_chat(&mut s, &tok, ids[CONTEXT])?;
                println!(
                    "chat: isa {isa} | ids {out:?} | rows {rows} | {}",
                    text.escape_debug()
                );
            }
        }
        "logprobs" => {
            let ids = prompt(&tok, 2)?;
            s.prefill(&ids[..1])?;
            let out = ir_region_logprobs(&mut s, ids[1])?;
            let mut f = Fnv::new();
            for (t, lp, top) in &out {
                f.ids(&[*t]);
                f.eat(&lp.to_bits().to_le_bytes());
                for (i, v) in top {
                    f.ids(&[*i]);
                    f.eat(&v.to_bits().to_le_bytes());
                }
            }
            println!(
                "logprobs: isa {isa} | ids {:?} | fnv {:016x} | first {:.6}",
                out.iter().map(|o| o.0).collect::<Vec<_>>(),
                f.0,
                out.first().map_or(0.0, |o| o.1)
            );
        }
        "sample" => {
            let ids = prompt(&tok, 8)?;
            let mut logits = Vec::new();
            for (i, &t) in ids.iter().enumerate() {
                if let Some(l) = s.step(t, i % 2 == 1)? {
                    logits.push(l.to_vec());
                }
            }
            let out = ir_region_sample(&logits);
            println!(
                "sample: {} logit vectors, {} draws fnv {:016x} | first {:?}",
                logits.len(),
                out.len(),
                hash_ids(&out),
                &out[..8]
            );
        }
        _ => {
            return Err(format!(
                "mode `{mode}`: want prefill, decode, chat, logprobs, load, head, tokenize or sample"
            )
            .into());
        }
    }
    Ok(())
}

fn main() -> Res<()> {
    run()
}
