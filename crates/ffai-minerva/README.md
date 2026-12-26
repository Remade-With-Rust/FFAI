# ffai-minerva

[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue)](https://github.com/Remade-With-Rust/FFAI)
[![Remade With Rust](https://img.shields.io/badge/Remade%20With-Rust-000?logo=rust&logoColor=fff)](https://github.com/Remade-With-Rust)
[![By Mata Network](https://img.shields.io/badge/by-Mata%20Network-5b2be0)](https://www.mata.network/)

> **Ternary language models on any CPU, in pure Rust.** Minerva runs BitNet b1.58
> models, whose weights are only -1, 0 or +1, on x86, ARM and in the browser. No
> GPU, no Python, no C. The same file gives the same tokens on every device.

Minerva is named for the Roman goddess of wisdom and craft. It is the language
model component of the [FFai](https://github.com/Remade-With-Rust/FFAI) toolkit,
part of **[Remade With Rust](https://github.com/Remade-With-Rust)** by
**[Mata Network](https://www.mata.network/)**.

## What it does

- **Runs `I2_S` GGUF files**, the format of Microsoft's bitnet.cpp, with LoRA
  adapters (llama.cpp's adapter GGUF) on top.
- **Chats and serves.** Seeded sampling (temperature, top-k, top-p, min-p), a
  terminal chat, and a server that takes llama-server's flags and answers its
  `/completion` API, streaming included.
- **Reports log-probabilities** over the full vocabulary, the same bits on every
  device.
- **Runs in a browser tab** as WebAssembly: see [`web/`](https://github.com/Remade-With-Rust/FFAI/tree/master/crates/ffai-minerva/web).

## Use it

```sh
cargo install ffai-minerva      # the programs `minerva` and `minerva-server`

minerva chat --gguf model-i2_s.gguf
minerva-server -m model-i2_s.gguf --port 8080
minerva generate --gguf model-i2_s.gguf --ids prompt.ids --new 128
```

`minerva prepare-head` writes a small file beside the model once, so later starts
skip building it.

From Rust, after `cargo add ffai-minerva` ([`examples/quickstart.rs`](https://github.com/Remade-With-Rust/FFAI/blob/master/crates/ffai-minerva/examples/quickstart.rs)):

```rust,no_run
use ffai_minerva::engine::Session;
use ffai_minerva::model::Model;
use ffai_minerva::sampling::{Rng, Sampling, sample_from};
use ffai_minerva::tokenizer::{StreamDecoder, Tokenizer};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args().nth(1).ok_or("give a GGUF file")?;
    let model = Model::load(path.as_ref())?;
    let tok = Tokenizer::from_gguf(model.file_bytes())?;

    let question = "Why do tomatoes split?".to_owned();
    let text = tok.apply_chat_template(&[("user".into(), question)], true)?;
    let ids = tok.encode(&text, true);
    let (&last, before) = ids.split_last().ok_or("an empty prompt")?;

    let mut session = Session::new(&model, 2048);
    session.prefill(before)?;

    let settings = Sampling {
        temperature: 0.8,
        top_k: 40,
        top_p: 0.95,
        min_p: 0.05,
        seed: 42,
    };
    let mut rng = Rng::new(settings.seed);
    let mut stream = StreamDecoder::new();
    let mut next = last;
    for _ in 0..200 {
        let (candidates, _) = session.step_top_k(next, settings.top_k)?;
        next = sample_from(&candidates, &settings, &mut rng);
        if Some(next) == tok.eos {
            break;
        }
        print!("{}", stream.push(&tok, next));
    }
    println!("{}", stream.finish());
    Ok(())
}
```

## What 0.2.0 made faster

| operation | one core | four virtual cores |
|---|---:|---:|
| reading a prompt, Intel | **−22 to −26 %** | −19 to −22 % |
| reading a prompt, AMD | **−34 %** | −31 % |
| writing text, Intel | **−21 %** | −7 to −8 % |
| writing text, AMD | −3 % | −2 to −4 % |
| chat with sampling, Intel | **−21 %** | −7 to −9 % |
| chat with sampling, AMD | −3 to −4 % | −2 to −4 % |
| log-probabilities, Intel | −16 to −17 % | −7 to −8 % |
| log-probabilities, AMD | −1 % | −4 to −5 % |
| loading a model | −30 to −31 % | −30 to −31 % |
| preparing the output layer, once per model | −50 to −62 % | −57 to −66 % |
| splitting a text into tokens | −59 to −61 % | not timed |
| choosing the next token | −87 to −88 % | not timed |

Measured on GitHub's runners in December 2026 with Microsoft's BitNet b1.58 2B-4T:
the version that was in this repository before against 0.2.0, 100 pairs of runs
each, taken in turn on the same machine. The machines were two Intel Xeon (6973P-C
and 6975P-C) and two AMD EPYC 7763. ARM and the browser were not timed. The output
is the same as before.

## How it is checked

- **Against bitnet.cpp.** Minerva's tokens are fed through bitnet.cpp's own
  server. 189 of 192 steps agree; the other three are near-ties, with a
  probability gap of 0.011 at most.
- **Against itself.** Every SIMD kernel (SSSE3, AVX2, AVX-VNNI, NEON, WebAssembly)
  must give the exact bits of a plain scalar version kept for that purpose.
- **Format.** The file format and the reference integer arithmetic come from
  [`rusty_ternary`](https://crates.io/crates/rusty_ternary).

Every measurement, including the ideas that did not work, is in
[the ledger](https://github.com/Remade-With-Rust/FFAI/blob/master/crates/ffai-minerva/docs/ledger.md).

## Limits

- Only BitNet b1.58 models in `I2_S` GGUF files. Other quantisations are refused.
- `minerva chat` knows one chat template, the one of the original BitNet b1.58
  2B-4T model. Microsoft's own GGUF carries a different one, which is refused;
  that file works with `minerva generate`.
- Model files are trusted input. A file built on purpose to be slow can make
  loading slow.

## Licence

MIT OR Apache-2.0, at your option.
