# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.7.5](https://github.com/Remade-With-Rust/FFAI/compare/ffai-media-v0.7.4...ffai-media-v0.7.5) - 2026-12-25

### Other

- *(deps)* house crates at their latest releases ([#97](https://github.com/Remade-With-Rust/FFAI/pull/97))

## [0.7.4](https://github.com/Remade-With-Rust/FFAI/compare/ffai-media-v0.7.3...ffai-media-v0.7.4) - 2026-11-29

### Other

- *(media)* rusty_pdf_core 0.2.1, rusty_jpeg 0.5.2 ([#85](https://github.com/Remade-With-Rust/FFAI/pull/85))
- *(media)* rusty_pdf_core 0.2 ([#80](https://github.com/Remade-With-Rust/FFAI/pull/80))

## [0.7.3](https://github.com/Remade-With-Rust/FFAI/compare/ffai-media-v0.7.2...ffai-media-v0.7.3) - 2026-11-28

### Added

- *(media)* read PDFs with the house reader, rusty_pdf_core ([#77](https://github.com/Remade-With-Rust/FFAI/pull/77))

## [0.7.2](https://github.com/Remade-With-Rust/FFAI/compare/ffai-media-v0.7.1...ffai-media-v0.7.2) - 2026-11-28

### Added

- *(media)* JBIG2 and JPEG 2000 scans in PDF pages (rusty_jbig2, rusty_jpx) ([#74](https://github.com/Remade-With-Rust/FFAI/pull/74))

### Other

- bump rff-codec to 0.9.4 ([#70](https://github.com/Remade-With-Rust/FFAI/pull/70))

## [0.7.1](https://github.com/Remade-With-Rust/FFAI/compare/ffai-media-v0.7.0...ffai-media-v0.7.1) - 2026-11-28

### Other

- bump rff-codec to 0.8.4 ([#60](https://github.com/Remade-With-Rust/FFAI/pull/60))
- png 0.18 (supersedes #10) ([#66](https://github.com/Remade-With-Rust/FFAI/pull/66))
- licence files in the repository and every published crate ([#64](https://github.com/Remade-With-Rust/FFAI/pull/64))

## [0.7.0](https://github.com/Remade-With-Rust/FFAI/compare/ffai-media-v0.6.8...ffai-media-v0.7.0) - 2026-10-31

### Changed

- Requires `ffai-core` 0.9: `OcrOptions` gained `deskew` and `OcrOutput` gained `skew_degrees` and `turns`, so the core types this crate exposes changed.

## [0.6.8](https://github.com/Remade-With-Rust/FFAI/compare/ffai-media-v0.6.7...ffai-media-v0.6.8) - 2026-09-25

### Added

- `decode_image(&[u8])`
- opt-in `pdf` feature: pages composited as a viewer shows them, so redactions are painted in rather than read through; `redaction_risk` on text layers; allocations from untrusted PDF values are bounded

## [0.6.7](https://github.com/Remade-With-Rust/FFAI/compare/ffai-media-v0.6.6...ffai-media-v0.6.7) - 2026-09-20

### Other

- Merge remote-tracking branch 'origin/master' into docs/reconcile-claims
- bring every Remade-With-Rust crate to its latest published version

## [0.6.6](https://github.com/Remade-With-Rust/FFAI/compare/ffai-media-v0.6.5...ffai-media-v0.6.6) - 2026-08-29

### Other

- *(ci)* the last three clippy findings, two of them Linux-only

## [0.6.5](https://github.com/Remade-With-Rust/FFAI/compare/ffai-media-v0.6.4...ffai-media-v0.6.5) - 2026-08-28

### Other

- restore the two crates the Format gate blocks on
