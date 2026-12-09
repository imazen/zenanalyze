# Changelog

All notable changes to `zenpicker` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### QUEUED BREAKING CHANGES

<!-- Breaking changes that ship together in the next minor release. -->

## [0.1.0] - 2026-12-09

Initial crates.io release of `zenpicker` (targeting `zenpredict 0.3.0` and `zenanalyze-api 0.1.1`).

### Added

- Cross-codec family router (`MetaPicker`, `default_route`, `family_rule`, `CodecFamily`, `AllowedFamilies`, `QualityTarget`, `content_capability`) over baked ZNPR v3 models via `zenpredict`.
- Explicit heuristic fallback reporting (`RouteSource::Heuristic(FallbackReason::FeatureDrift { .. })`) when shipped baked routers cannot score a drifted feature offer, so callers never receive a silent `None`.
- `no_std + alloc` compatibility (default features `std`, `api`; `#![forbid(unsafe_code)]`).
