//! Answer one question: `cargo run --release --example quickstart -- model-i2_s.gguf`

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
