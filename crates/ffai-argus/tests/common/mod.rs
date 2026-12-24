//! Where the oracle tests find what they compare with, and what it means when it
//! is not there.
//!
//! The reference dumps and the checkpoint are not in the repository. A machine
//! that has neither has found no defect, so a test without them says so and
//! passes. A run that is meant to check something sets `FFAI_ARGUS_ORACLE` to the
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

/// A file of the checkpoint, wherever the engine would find it without a
/// download.
pub fn file(name: &str) -> Option<PathBuf> {
    ffai_models::load_dir(&manifests())
        .ok()?
        .into_iter()
        .find(|m| m.name == ffai_argus::engine::MODEL)?
        .local_path(name)
}

/// The weights and the text of `config.json`.
pub fn checkpoint() -> Option<(PathBuf, String)> {
    let config = std::fs::read_to_string(file("config.json")?).ok()?;
    Some((file("model.safetensors")?, config))
}

/// An engine with its checkpoint loaded, or `None` after [`skip`] when there is
/// none on this machine. A checkpoint that is there and does not load is a
/// failure.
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
