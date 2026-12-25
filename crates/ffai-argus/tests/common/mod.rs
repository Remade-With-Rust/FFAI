//! Where the oracle tests find what they compare with, and what it means when it
//! is not there.
//!
//! The reference dumps and the checkpoint are not in the repository. The
//! checkpoint is downloaded where a test needs the whole engine; a machine that
//! still lacks something has found no defect, so the test says so and passes. A run that is meant to check something sets `FFAI_ARGUS_ORACLE` to the
//! directory of the dumps, and then everything missing is a failure.
#![allow(dead_code)]

use std::path::{Path, PathBuf};

const ORACLE: &str = "FFAI_ARGUS_ORACLE";

/// The dump `name`: under `FFAI_ARGUS_ORACLE`, or `.oracle` in the workspace.
pub fn dump(name: &str) -> PathBuf {
    let root = std::env::var_os(ORACLE)
        .map_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("../../.oracle"), PathBuf::from);
    root.join(name)
}

/// Something is missing: say so, or fail where that was asked for. The caller
/// returns after it.
pub fn skip(why: impl std::fmt::Display) {
    assert!(std::env::var_os(ORACLE).is_none(), "{ORACLE} is set, and there is something missing: {why}");
    eprintln!("SKIP: {why}");
}

pub fn manifests() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models")
}

/// A file of the checkpoint. The first call downloads what this machine lacks,
/// as in CI, where these tests are the only ones that run the whole model. `None`
/// means that it is not here and the download failed.
pub fn file(name: &str) -> Option<PathBuf> {
    static MODEL: std::sync::OnceLock<Option<ffai_models::ModelManifest>> = std::sync::OnceLock::new();
    let model = MODEL.get_or_init(|| {
        let model = ffai_models::load_dir(&manifests())
            .expect("the manifests")
            .into_iter()
            .find(|m| m.name == ffai_argus::engine::MODEL)
            .expect("the engine's manifest");
        if !model.is_cached() {
            if let Err(e) = model.fetch() {
                eprintln!("no checkpoint on this machine, and no download: {e}");
                return None;
            }
        }
        Some(model)
    });
    model.as_ref()?.local_path(name)
}

/// The weights and the text of `config.json`.
pub fn checkpoint() -> Option<(PathBuf, String)> {
    let config = std::fs::read_to_string(file("config.json")?).ok()?;
    Some((file("model.safetensors")?, config))
}

/// An engine with its checkpoint loaded, or `None` after [`skip`] when there is
/// none to be had. A checkpoint that is there and does not load is a failure.
pub fn engine() -> Option<ffai_argus::SmolVlm> {
    if checkpoint().is_none() || file("tokenizer.json").is_none() {
        skip("no checkpoint on this machine");
        return None;
    }
    let engine = ffai_argus::SmolVlm::with_manifest_dir(manifests());
    if let Err(e) = engine.warm() {
        panic!("the checkpoint is there, and the engine does not load: {e}");
    }
    Some(engine)
}
