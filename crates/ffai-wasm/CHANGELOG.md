# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.5.3](https://github.com/Remade-With-Rust/FFAI/compare/ffai-wasm-v0.5.2...ffai-wasm-v0.5.3) - 2026-12-25

### Other

- *(deps)* house crates at their latest releases ([#97](https://github.com/Remade-With-Rust/FFAI/pull/97))

## [0.5.2](https://github.com/Remade-With-Rust/FFAI/compare/ffai-wasm-v0.5.1...ffai-wasm-v0.5.2) - 2026-11-28

### Other

- bump rff-codec to 0.8.4 ([#60](https://github.com/Remade-With-Rust/FFAI/pull/60))
- licence files in the repository and every published crate ([#64](https://github.com/Remade-With-Rust/FFAI/pull/64))

## [0.5.1](https://github.com/Remade-With-Rust/FFAI/compare/ffai-wasm-v0.5.0...ffai-wasm-v0.5.1) - 2026-11-08

### Other

- updated the following local packages: ffai-diana

## [0.5.0](https://github.com/Remade-With-Rust/FFAI/compare/ffai-wasm-v0.4.0...ffai-wasm-v0.5.0) - 2026-11-07

### Changed

- rusty_alloc-api `=2.2.5` -> `=2.4.0` (the `rusty-alloc` feature). Commit and purge are no-ops on wasm32, so what changes here is 2.3.0's shorter allocation paths; 2.4.0 keeps the wasm module under its size gate. The pin is exact, so a consumer that pins rusty_alloc itself must move to 2.4.0 too.
- Requires `ffai-diana` 0.11.

## [0.4.0](https://github.com/Remade-With-Rust/FFAI/compare/ffai-wasm-v0.3.0...ffai-wasm-v0.4.0) - 2026-11-07

### Changed

- Requires `ffai-diana` 0.10: about a third fewer instructions per detection, and Winograd 3x3 convolutions plus a polynomial softmax `exp` by default (see ffai-diana's CHANGELOG for the knobs that restore the old arithmetic).

## [0.3.0](https://github.com/Remade-With-Rust/FFAI/compare/ffai-wasm-v0.2.0...ffai-wasm-v0.3.0) - 2026-10-31

### Changed

- Requires `ffai-core` 0.9: `OcrOptions` gained `deskew` and `OcrOutput` gained `skew_degrees` and `turns`, so the core types this crate exposes changed.

## [0.2.0](https://github.com/Remade-With-Rust/FFAI/compare/ffai-wasm-v0.1.5...ffai-wasm-v0.2.0) - 2026-10-08

### Changed

- rusty_alloc and rusty_alloc-api `=2.2.0` -> `=2.2.5`: builds on MSVC with LTO and unwinding, frees model memory stranded by exited loader threads, purges freed huge blocks, and fails cleanly when Windows refuses a re-commit. The pin is exact, so a consumer that pins rusty_alloc itself must move to 2.2.5 too

## [0.1.5](https://github.com/Remade-With-Rust/FFAI/compare/ffai-wasm-v0.1.4...ffai-wasm-v0.1.5) - 2026-09-25

### Other

- dependency bump only: ffai-core 0.8 / ffai-carmenta 0.11 / ffai-models 0.6.6 (see the workspace CHANGELOG)

## [0.1.4](https://github.com/Remade-With-Rust/FFAI/compare/ffai-wasm-v0.1.3...ffai-wasm-v0.1.4) - 2026-09-20

### Other

- Merge remote-tracking branch 'origin/master' into docs/reconcile-claims
- bring every Remade-With-Rust crate to its latest published version

## [0.1.3](https://github.com/Remade-With-Rust/FFAI/compare/ffai-wasm-v0.1.2...ffai-wasm-v0.1.3) - 2026-08-29

### Other

- updated the following local packages: ffai-core, ffai-diana

## [0.1.2](https://github.com/Remade-With-Rust/FFAI/compare/ffai-wasm-v0.1.1...ffai-wasm-v0.1.2) - 2026-08-28

### Other

- carmenta 0.10.0 + wasm 0.2.0: the 4 GB wall was the allocator, and the detector had no ceiling
- vision round 4: the 15% is not available, with the arithmetic that bounds it
