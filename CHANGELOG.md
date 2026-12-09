# Changelog

[![commits since latest release](https://img.shields.io/github/commits-since/imazen/zenanalyze/latest?style=flat-square)](https://github.com/imazen/zenanalyze/releases)

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### zenanalyze 0.2.0 (`zenpixels 0.6` & release readiness)

- **Migrated to `zenpixels 0.6.0` + `zenpixels-convert 0.6.1` (`PixelView`, `PlanarView`, `ImageSignalView`)** (`#102`, `1d67dd1`):
  - Packed analysis entry points (`analyze_features`, `feature_vector`, `feature_vector_all`, `versioning::descriptor_hash`, `versioning::descriptor_hash_of`) now take `PixelView` / `PixelFormat`; `AnalysisResults::source_descriptor()` is replaced by `source_format(&self) -> &PixelFormat` and `source_planar_layout(&self) -> Option<&PlanarLayout>`.
  - Added first-class `PlanarView` and `ImageSignalView` entry points (`analyze_planar`, `analyze_signal`, `feature_vector_planar`, `feature_vector_planar_all`, `feature_vector_signal`, `feature_vector_signal_all`, `versioning::planar_descriptor_hash`, `versioning::signal_descriptor_hash`) and `api` producer helpers (`extract_offer_{view,planar,signal}`, `offer_for_request_{view,planar,signal}`).
  - Implemented banded `PlanarView` streaming via `reconstruct_planar_rows_into` (0-bit parity vs full-frame reconstruction, ~240 KB scratch at 4K), zero-alloc native RGB8 `RowStream`, zero-`RowPlan` SIMD fast paths for full-range 8-bit RGBA/BGRA/BGR/Gray/GrayA, `Accelerators::ALL`, and O(1) `SampleClaims::{all_opaque, all_grayscale}` short-circuits.
  - Added accurate `BitPacking::{Full, Lsb, Msb, Shifted}` and `SignalRange::Narrow` handling in `alpha.rs` and `tier_depth.rs`, extended `Primaries` + `CustomPrimaries` support in `luma.rs` and `tier_depth.rs`, non-panicking `descriptor_hash` (1,400/1,400 legacy 0.2.14 FNV-1a parity), and byte-exact 0.2.14 HDR/linear compatibility oracle parity (91.6 MB HDR + 1.28 GB linear, 0 differing bytes).
  - Aligned all published crates.io dependencies (`zenpixels 0.6.0`, `zenpixels-convert 0.6.1`, `garb 0.3.0`, `linear-srgb 0.7.1`, `zenresize 0.4.0` dev-dep), removed `[patch.crates-io]` git pins, and switched Tier 1 RGB24 chunk-8 deinterleave from removed `garb::deinterleave` to `magetypes`'s `f32x8::load_rgb_u8_t` (zero duplicate normal deps across all 5 publishable crates).
  - Re-blessed `src/versioning_golden.tsv` and `benchmarks/feature_qualified_names.tsv` for the 0.6 / `linear-srgb 0.7` baseline (0.0000% drift across native x86_64 and forced scalar), fixed detached rustdoc comments on `analyze_features` / `feature_vector`, and tightened `.crate` packaging exclusions.

### Workspace

- Upgrade `archmage` and `magetypes` to `0.9.33` and `magemath` to `0.1.1`.
- Use explicit fused multiply-add in analyzer kernels, including WebAssembly.
- Replace temporary PR144 `archmage`/`magetypes` git patches with released
  `archmage = "0.9.32"`, `magetypes = "0.9.32"`, and `magemath = "0.1.0"`.
- Bump compatible dependencies (`lz4_flex` 0.14.2, `arrow`/`parquet` 60.2.0,
  `rand` 0.10.4), add `CROSS_CONTAINER_OPTS: --security-opt seccomp=unconfined`
  to CI `cross` jobs, fix `clippy::needless_range_loop` in `zenpicker-train`,
  and refresh `docs/public-api/` snapshots.

### zenpredict / zenpredict-bake

- Add required input programs for products, monotone damage shapers and
  nonnegative reference gates, with source-input prediction and typed JSON.
  Required programs use ZNPR v4; ordinary bakes retain v3.
- Add byte-preserving attachment of composition to existing bakes and typed
  program inspection. Share transformed forwarding and output finalization.
- Handle Drop-only preprocessing without parameter metadata and reserve raw-width
  parameter scratch at predictor construction.
- Reject unsupported visualizer traces and input-program ONNX exports explicitly.
- Validate hidden-unit permutations and empty optimized requests before indexing;
  remap max-pair declarations together with hidden-unit order.

### Added

- zenpredict: opt-in research ReLU max-pair operator (wire code 6), validated
  pair metadata and `InvalidResearchMaxPair` errors. Existing bakes keep their
  arithmetic; marked research bakes use direct maxima.

- zenpredict / zenpredict-bake: native unit-temperature Softplus and ordinary
  SiLU activation operators and JSON names. Existing wire codes retain their
  arithmetic; older runtimes reject models using the new codes.

### Changed

- Preserve the existing archmage minimums with caret-compatible requirements,
  admitting every later stable 0.9.x patch. Enforce the no-cap policy across
  tracked Cargo manifests in CI and `just dependency-policy`.

- zenpredict: release 0.2.0, the first crates.io publish of the ZNPR v3 runtime.

- Accept the archmage and magetypes 0.9.31 stable release.

- Trainer: align Arrow/Parquet at 60.1.0, refresh serialization/TOML/hashing
  and the optional tree experiment, and alias the renamed canonical
  zenmetrics-stats crate. Retain linfa's matching ndarray/rand family.
  Document dependency prerequisites and the verified compatibility gates.

- Tooling: update WASM bindings, visualizer Arrow/Parquet 60.1.0, benchmark,
  fuzz and API-documentation dependencies. Preserve the ONNX/prost coupling.

- zenpredict / zenpredict-bake: update lz4_flex to 0.14.0 with safe, checked
  decoding and explicit encoder allocation support. A frozen 0.11.6-compressed
  ZNPR bake protects historical loading in std/no_std builds. Refresh bytemuck,
  serialization, fitting (Arrow/Parquet 60.1.0) and test dependencies; correct
  obsolete per-layer compression documentation.

- Analyzer: converge on zenpixels/convert 0.3.1 while preserving descriptor hashes and the historical HDR content-feature representation, with independent old-runtime byte parity (`21a0a987`).

- Admit archmage/magetypes 0.9.31-beta.1 alongside compatible stable versions; use explicit-token aliases where needed. Formatting, strict library lint and library tests pass (`9dfdcc1a`).

> **Everything under `[Unreleased]` ships as part of `0.2.0`.** `Cargo.toml` is
> already at `0.2.0` and **nothing after `0.1.0` has ever been published** —
> crates.io still serves `zenanalyze 0.1.0` (2026-04-28). The `[0.2.0]` section
> below carries the same not-yet-released work and the verified break list;
> `docs/RELEASE_0.2.0.md` is the checklist.

### QUEUED BREAKING CHANGES

- zenpredict: `Predictor::new` returns `Result`; metadata entries are returned
  by value. Producer wire types and input-program construction require `baking`.
- zenpredict-bake: use root exports instead of implementation module paths.
- zenpredict: fused no_std arithmetic and shared libm transforms deliberately
  replace platform-dependent math. `generic-powf` is a distinct opt-in numeric
  policy, not a byte-equivalent optimization.

- zenpredict: gate controller policy behind `experimental` (also enabled by
  `advanced`), and add the hard constraint mask to `resolve_pre_argmin`. This
  landed through PR 92 (`a64f298`) and shipped in zenpredict 0.2.0.

- Extending ActivationJson with SmoothHinge adds a variant to its exhaustive JSON-side enum; review match sites before release.

### Added

- zenpredict/zenpredict-bake: fixed SmoothHinge activation (wire code3, tau1/8), JSON baking/inspection and runtime support for the zensim steering experiment. Existing activation codes/arithmetic are unchanged.

### Fixed

- Analyzer: retain historical stored-color alpha and matrix arithmetic for linear-light feature extraction; include both CI reference-golden modes in local cohort checks (`8046a052`).

- **zenpicker: `default_route` no longer returns a silent `None` when a router cannot score
  the offer.** The three shipped routers pin `chroma_subsample_dct_loss@48f0f976` (drifted
  2026-07-03/05) and the pre-version-2 chroma–luma covariances, so since early July every live
  offer made `default_route` return `Ok(None)`. Callers then fell back to `family_rule` without
  knowing why. `default_route` now runs the `family_rule` heuristic itself and marks the decision
  `RouteSource::Heuristic(FallbackReason::FeatureDrift { router, features })`, listing every
  unsatisfied column with the offer's own identity for it. `Ok(None)` now only means that no
  family survives the masks. `MetaPicker::route` keeps its re-extract contract (`Ok(None)` on a
  miss). The routers are disabled pending a retrain on a new dataset; see zenpicker/README.md
  "Router status". New CI step and `just zenpicker-live-route`: real codec-corpus `gb82` images
  through `default_route`. It fails on a silent `None` or on a change to the known drift set.

- **`chroma_luma_covariance_cb` / `_cr` are exactly 0.0 for grayscale input
  (feature value change, `feature_defs_version` 1 → 2).** Chroma was
  `(B − Y)/255` with the rounded f32 luma, so gray pixels carried a
  value-dependent rounding residue, and the degeneracy guard (an absolute floor
  on `sqrt(var_Y · var_C)`) let a gray *gradient's* large luma variance carry
  that noise through: the golden's gray gradient read −0.166 (gamma) / +0.081
  (linear) instead of the documented 0.0, and constant-colour or gray HDR
  inputs read noise Pearsons up to −0.65. The covariance now uses gray-exact
  chroma from channel differences (`kr·(B−R) + kg·(B−G)`, exactly 0 when
  R = G = B) and a scale-free test (a marginal is degenerate when its variance
  is ≤ 1e-6 of its own power). Changed golden values: 0.0 now for the gray
  gradient, the gray HDR PQ cases and the constant-colour RGBA case; last-digit
  shifts (≤ 1.3e-4) on the other coloured cases. Only these two rows of the
  golden and their qualified names (`cb@3e5ca2e1→@733d0d14`,
  `cr@ca45d43f→@256868ee`) change; every other feature is bit-identical on
  v3/v4. `chroma_complexity` keeps its `(B − Y)/255` chroma, unchanged. Stored
  vectors and models trained on these two columns need a refresh.
- **The scalar SIMD tier now matches v3/v4/NEON bit for bit in the analyzer
  kernels.** magetypes' scalar `mul_add` rounds twice (`a * b + c`) where the
  FMA tiers round once, so CPUs without AVX2+FMA and every i686 build drifted
  up to ~11 % (x86-64 scalar) / ~27 % (i686) on `spectral_slope_y`,
  `patch_fraction` and the covariances — the i686 spread had been attributed to
  x87. `simd_math::TierMulAdd` uses `mul_add_portable` (software `fmaf`) on the
  scalar tier only; v3/v4/NEON/wasm128 keep `mul_add` (same instruction, same
  values). Forced-scalar x86-64 and native i686 now match the golden to ≤ 1e-6
  relative; the i686 tolerance overrides are removed (tightened to the global
  0.5 %), and the golden-reference CI job also runs with the scalar tier forced.
- Docs: corrected claims that `fixed_reduce8` made the covariances
  deterministic on every 64-bit platform, that the i686 spread came from x87,
  that scalar `mul_add` uses `fmaf`, the stale covariance-exemption / 15 %
  override text, and (zenpredict) that `std` and `no_std` compute identically
  — `no_std` Dense rounds twice and its transforms use the `libm` crate.

- Migrate analyzer and SIMD-example constructors to magetypes 0.9.30 token-taking `_t` forms, preserving feature bits at v4/v3/scalar. See [the qualification record](benchmarks/magetypes030_2026-10-09.md).

- The library no longer enables `archmage/testable_dispatch` for its consumers. Cargo unifies features, so it reached every downstream build and turned each archmage `summon()` there into a cache read, even for the x86-64 baseline token. The tier benches get it from the new dev-only `_dev` feature: `cargo bench --bench tier_isolation --features _dev`.

### Added

- zenpicker (additive public API, for owner review): `RouteDecision::source()`,
  `RouteSource` {`Model`, `Heuristic(FallbackReason)`} (`Eq`), `FallbackReason`
  {`FeatureDrift { router, features }`, `UnqualifiedColumns { router }`} (`Eq`, `Display`),
  `RouterKind` {`Gate`, `Lossy`, `Lossless`} with `label()`, `FeatureMismatch { wanted, offered }`,
  and `MetaPicker::route_or_heuristic`. The new enums, both struct-like variants and the struct
  are `#[non_exhaustive]`, so fields and variants can be added without a break.

- Local `zenpicker-train`: opt-in measured encode-time budgets keep byte and scalar targets on the same eligible candidate and refuse unreachable image targets (`545bea48`).

- **Sampling-budget scaling study** — measures whether analysis thoroughness
  should scale with image size, and what it would cost.
  `benchmarks/budget_scaling_2026-08-30.md` + the per-feature
  `budget_drift_summary_2026-08-30.tsv`. **Verdict: leave the budgets alone.**
  Full sampling costs 24× at 4096² (16.1 ms → 381.6 ms, 2.7× a fast JPEG encode
  of the same bytes) and changes the zenjpeg pick 0 % of the time there. Below
  1024² every feature is bit-identical across every budget arm. New instruments:
  `examples/budget_drift_grid.rs`, `examples/budget_decision_ab.rs`,
  `benches/budget_cost.rs`, `tools/budget_drift.py`. No default, budget, or
  feature definition changed.
  - A **convergence floor** (option 2 of the three designs considered) is ruled
    out: of 65 features that move at 4096², only 4 converge monotonically along
    their driving knob's ladder, and 3 of those barely move. The percentile /
    max statistics dominate the non-converging group, as expected.
  - The dominant knob is **`hf_max_blocks`, not `pixel_budget`** — every one of
    the 25 largest drifts at 4096² is tier-3 block-cap driven.
  - **Found (imazen/zenjpeg#200): the zenjpeg picker bake is out of distribution
    above 2048².** At 4096² it predicts a median **151 GB** for a JPEG whose
    measured size is 2.3–8.7 MB (~20 000× off) and collapses to **one** output
    cell for every input at every target; median predicted bytes grow 28× then
    80 700× per 4× pixel step where truth is ≈ 4×. Not a near-tie — worst/best
    cell spread widens with size (1.45 → 1.85 → 7.28), so it is confidently
    wrong. The bake ships no `feature_bounds`, so the `first_out_of_distribution`
    seam `run_model` already calls is dormant and cannot catch it. Diagnosed with
    the new `AB_DUMP_SCORES=1` mode; raw scores committed as
    `benchmarks/budget_zenjpeg_cell_scores_2026-08-30.tsv`.
  - **Found (#88): the three shipped `zenpicker` routers cannot reuse any offer
    from current `main`.** They were baked against
    `chroma_subsample_dct_loss@48f0f976`; this build emits `@fabc9776`, and
    `Select::Features` is all-or-nothing, so `default_route` returns `Ok(None)`
    universally and consumers silently fall back to `family_rule`. Needs a
    re-bake plus a CI tripwire asserting every shipped bake's columns resolve
    against `feature_qualified_names()`; the gate itself is behaving correctly.
  - Verified along the way: `__analyze_internal` at the default budgets is
    **bit-identical** to `analyze_features_rgb8(FeatureSet::SUPPORTED)` across
    4 content classes × {1024, 2048, 4096}², zero differing features — so the
    study's baseline arm is the shipping path, not a proxy for it.

### Fixed

- **`benches/tier_isolation.rs` comment was inverted** — it credited the default
  `experimental` feature with raising the sampling budget to full. That is
  `full-budgets`, which is off by default; `experimental` gates feature
  *definitions*. The comment then drew the opposite conclusion about which sizes
  are capped. Corrected, with a pointer to `benches/budget_cost.rs` for the
  uncapped size axis.

### Changed

- **Third-party dependency pass** (809ac0d). `arrow` + `parquet` 58.3.0 → 59.2.0
  in `zenpredict-bake` (the `fit-yj` Yeo-Johnson MLE binary's training-parquet
  reader) and `zenpredict-viz` (`sample-pack`), no source change needed;
  `rand` 0.9.2 → 0.10.2 as a dev-dependency in `zenpredict` and
  `zenpredict-bake` — `small_rng` is obsolete in 0.10 so it comes off the
  feature list, and `random_range` moved from `Rng` to the new `RngExt` trait,
  a one-line import change in `zenpredict-bake/benches/predict.rs` (the only
  file in either crate that uses `rand`); and `image` `"0.25"` → `"0.25.10"`,
  a truncated requirement written in full. **The bit-lock held**: `just bitlock`
  reports 3740 values byte-identical over 16 fixtures against the committed
  `benchmarks/feature_bits_aarch64.tsv`, before and after, so no feature value
  moved by a bit and no baked picker is invalidated. A local `cargo update`
  alongside this moved 30 third-party packages and zero zen-family ones.
  Two dependencies are deliberately held: `lz4_flex` stays at 0.11.6 because
  0.14 stops re-exporting `compress` as a function from `lz4_flex::block` under
  this crate's feature set, which makes it a source migration on the ZNPR
  payload encode path rather than a version bump; and `prost` stays at 0.6.1
  because `onnx-pb` 0.1.4 (the latest, from 2020) hard-requires `prost ^0.6.1`,
  so `cargo outdated` flagging it is a false positive.
- **`zenpixels` / `zenpixels-convert` requirements now span the published minor
  and the next one**: both move from `"0.2.14"` to `">=0.2.14, <0.4.0"`. For a
  `0.x` crate Cargo treats the minor as the major, so the plain requirement meant
  `^0.2.14` = `>=0.2.14, <0.3.0` and a `zenpixels 0.3.0` release would have been
  invisible until this manifest was hand-edited. The floor is unchanged and
  nothing newer is published, so resolution is identical — `cargo metadata` still
  resolves exactly one `zenpixels 0.2.16` and one `zenpixels-convert 0.2.16`.
  Widening uniformly across consumers is what prevents the split-graph failure
  this repo already hit once, where two copies of a `0.x` crate coexist and their
  types do not unify. The standing current-plus-next rule is documented in the
  zencodec repo's `CLAUDE.md`.

### Performance

- **zenpredict: f16 layers run at f32-kernel speed, bit-identical.** `Model` decodes each f16
  layer's weights to f32 once at load, using the same `f16_bits_to_f32`, and `forward` runs those
  layers through `saxpy_matmul_f32`, which has the f16 kernel's exact loop, zero-skip and `fma`
  order. The per-call branchy software decode had kept the f16 loop from vectorizing: about
  0.74 ns per weight per call on a v3 (AVX2) host. The cost is 4 bytes per f16 weight. The new
  test `decoded_f16_through_f32_kernel_matches_f16_kernel_bitwise` covers every binary16 pattern
  on the dispatched and scalar tiers. Found by zensim's E33 runtime gate, where an 820×128 f16
  first layer cost about 40 µs more per call than a 410×128 one.

- **`analyze_features(SUPPORTED)` is 1.04× faster at 1 MP, 1.11× at 4 MP and up
  to 1.35× at 16 MP, with byte-identical output** (`c84ab5c6`, `da8ee2bd`).
  Two changes, each measured as an interleaved A/B of two prebuilt binaries over
  real codec-corpus content at 64²–4096² × four content classes:
  `tier3::luma_histogram_stats` now uses four interleaved bin arrays instead of
  one (the `bins[b] += 1` read-modify-write serialized on store-to-load
  forwarding; u32 counts make the final sum exact), and
  `xyb_color_loss::xyb_bquarter_chroma_loss_from_stream` borrows its 2-row
  window instead of copying it (it copied ~50 MB per call at 4096² to sample
  ~1.5 KB). Full table, profile, and the reasoning for what was *not* changed:
  `benchmarks/perf_2026-08-28.md`.
- New `RowStream::try_borrow_row(&self) -> Option<&[u8]>` (crate-internal) — a
  `&self` receiver, so a caller can hold several rows at once. `borrow_row`
  needs `&mut self` because the converting variants share one scratch row,
  which is why every multi-row consumer copies; `Inner::Native` has nothing to
  materialize and can lend rows directly.
- **Correction:** the "α = 2.7 ms + 0.98 ns/px" cost model for `SUPPORTED`
  quoted in `docs/dispatch-axes.md` is a **fit artifact, not a per-call floor**
  — the measured 64² call is 0.63 ms. Sampling budgets cap several passes, so
  marginal cost per pixel falls 26× across the sweep. Corrected in place.

### Testing

- **A `Fuzz` workflow that compile-gates `zenpredict/fuzz/` on every push and
  PR.** That directory declares its own `[workspace]` table — it has to, since
  cargo-fuzz's RUSTFLAGS conflict with this repo's release profile — which makes
  it invisible to every root-level cargo invocation, so ci.yml's tests, clippy,
  and `--all-targets` checks never compiled its two targets. They could rot
  against a `zenpredict` API change with CI still green; a workspace-wide audit
  on 2026-08-29 found 35 such uncompiled targets across 11 repos, one set of
  which had been broken for about seven weeks. The gate runs `cargo check
  --all-targets` on stable rather than `cargo fuzz build` (nightly + per-target
  sanitizer codegen), because the rot it catches is plain type or resolution
  error. Both targets did still compile when the gate was added.
- **`examples/feature_bits.rs` — a byte-exact feature-vector lock**
  (`just bitlock` / `just bitlock-bless`). Feature values are training inputs,
  and `versioning::golden_is_stable` compares at `REL_TOLERANCE = 0.5 %`, so a
  1-ULP change from a "pure refactor" could silently invalidate every baked
  picker. The lock compares `f32::to_bits()` over 3,740 values × 16 fixtures.
  Mutation-verified: a 1.7e-7 perturbation of one luma weight moves 218 locked
  values while the tolerance golden reports 4. It is a per-HOST artifact by
  design (SIMD-reduced features diverge per tier across arches) and therefore
  deliberately not a CI test.
- **The `screen` content class in the cost grids was sourced from `gb82`, which
  is the *photographic* set** — so every photo-vs-screen split before
  2026-08-28, including `benchmarks/per_feature_cost_grid_2026-08-28.tsv` and
  the "Cost vs use" section of `docs/feature-consumption.md` that reads it,
  compared photos against photos. `screen` now reads `gb82-sc`; `gb82` is still
  measured as `photohard`; a `mixed` class is added. The loader moved to
  `examples/common/mod.rs` so the grid and the bit lock share one copy.

### Added

- **`zenpicker` learns the family×mode cell contract — INERT** (criterion 8).
  A `zenpicker-train` meta-picker bake does not score families, it scores
  `family × {lossy, lossless}` **cells** declared by name in its own metadata,
  so feeding one to `MetaPicker::pick` would read `CodecFamily::ALL[cell_index]`
  and mis-map every output. New `zenpicker::cell` (re-exported at the root):
  `CellContract` (validates `zenpicker_train.cell_labels` /
  `.image_feature_names` / `.input_order` against the model's real widths and
  refuses on any mismatch), `CellContract::build_input` (**the** contract
  mapping — one pass over the input order, each source-feature name read
  exactly once, `zq_norm` placed exactly once, a missing feature is a loud
  error not a silent zero), `CellPicker::from_znpr_bytes[_with_schema]`
  (owns the parsed bake + validated contract), `CellPicker::predict_cells`
  (one forward pass → every cell's `bytes_log` + the masked argmin cell, over
  the caller's family mask ∩ an optional per-cell reach mask), plus
  `FamilyModeCell` / `CellMode` / `CellPrediction` and the three metadata-key
  consts. `MetaPickerError` gains `CellContract(String)`.
  **Nothing existing changed**: `default_route`, `MetaPicker::route`,
  `MetaPicker::default_routers` and the three shipped routers are untouched,
  and the shipped routers are *refused* as cell bakes by a test. The bake
  itself stays out of git (104 KB, block storage — see
  `benchmarks/metapicker_v1_2026-08-30.pointer.md`).
- **`zenpicker` touch-once contract test** —
  `zenpicker/tests/metapicker_v1_contract.rs` runs the real `metapicker_v1`
  bake through `CellContract` and asserts the mapping is a **bijection**: each
  of the 61 declared source features is requested from the caller's source
  **exactly once**, `zq_norm` is placed exactly once at its declared index and
  never requested from the source, no name outside the contract is ever read,
  and every input slot carries the value belonging to the name declared there
  (the probe source is injective by construction, so a mis-ordered mapping
  cannot hide). Alongside it: the registered 7-cell shape, a missing source
  feature failing loudly, the schema-hash gate, and the masked-argmin forward
  pass (family mask, per-cell reach mask, wrong-width input and wrong-width
  reach mask all refused). The bake is located via
  `ZENPICKER_METAPICKER_V1_BAKE`; unset ⇒ the tests **fail loudly**, never
  self-skip. Run with `just metapicker-v1-test`; CI (no block storage) makes
  the skip decision explicitly with `-- --skip metapicker_v1_`.
- **The metapicker_v1 slot→feature identity, recovered** —
  `benchmarks/metapicker_v1_feature_slots_2026-08-30.tsv`. The bake declares
  its inputs as positional placeholders (`feat_0..feat_60`), so the bake alone
  cannot say which analyzer feature belongs in which slot: the qualified
  `name@hex8` identities were dropped by the meta-input builder (zensim
  `scripts/canonical_corpus/build_metapicker_input_2026-08-30.py:59` renames
  the source columns to `feat_<j>` and records the original names nowhere).
  The table recovers all 61 by re-running the builder's own deterministic
  column rule against the sha256-pinned source TSV, and a test keeps it in
  lockstep with the bake: one row per declared slot in the same order, every
  name a well-formed zenanalyze-api identity (also checked through
  `NamedFeature::parse` under the `api` feature), no duplicates — and an
  assertion that fires when a future bake declares qualified names directly,
  which is the signal to retire the table.
- **`zenpicker/examples/cell_pick_demo.rs`** — the inert cell path end to end
  from REAL analyzer values: reads one rendition's features keyed by their
  qualified `name@hex8` identities, resolves them to the bake's positional
  slots through the compiled-in recovery table, builds the input via
  `CellContract::build_input`, and prints all 7 cell `bytes_log` scores plus
  the pick. Verified against the real bake and corpus (a 36×64 rendition at
  target zq 82 routes to `zenavif_lossy`).
- **metapicker_v1 k-seed spread (k = 5)** —
  `benchmarks/metapicker_kseed_spread_2026-08-30.tsv`. The grid winner
  retrained at 5 seeds with the identical recipe (`--hidden 128,128 --seed N`;
  only the seed varies) and each bake scored on the full origin-validate view.
  **Two reproduction gates first**: seed 0 reproduces `metapicker_v1.bin`
  **byte-for-byte** (sha256 `4479ef9c874ebf1c…`) with an identical `[heldout]`
  block to every digit, and seed 1 reproduces the v1 manifest's grid candidate
  #4 exactly — so the wave provably varies nothing but the seed and training is
  bit-deterministic. **Band**: argmin median 0.7519 sd 0.0021 [0.7500–0.7551];
  overhead mean median 0.0445 sd 0.0012 [0.0427–0.0456]; **p50 0.0000 at every
  seed**; p90 median 0.1453 sd 0.0039 [0.1370–0.1469]; bytes-SROCC median
  0.9859 sd 0.0010 [0.9843–0.9869]. The picker is seed-stable on every decision
  metric. **Selection** by the trainer's registered rule (max held-out argmin,
  ties → bytes-SROCC) run on the honest panel picks **seed 4**, sha256
  `4485cf37da8f…` (argmin 0.7551, overhead 4.27 % / 0 / 13.70 %). **Finding**:
  the trainer's *internal* held-out split and the honest origin-validate panel
  rank the seeds in opposite order — the internal-best seed (seed 0, the
  shipped v1) is the honest-worst — so selection must run on the honest panel.
  **Baseline gate re-run at the band's worst seed passes**: 4.47 % mean vs
  always-avif's 19.75 % (4.4×), median pick free; the ledger's coarse-grid
  20.4 % holds on the dense grid, with the correction that avif covers only
  94.44 % of cells rather than all of them.
- **`zenpicker/tests/cell_contract.rs`** — 13 CI-runnable tests that bake tiny
  models in-process (`zenpredict-bake`) and exercise **every** refusal path the
  cell contract promises: missing metadata keys, a cell label that is not
  `<family>_<mode>`, a repeated `(family, mode)`, a cell count that disagrees
  with `n_outputs`, an input order whose length disagrees with the model, an
  order with no `zq_norm`, one that repeats a feature, one naming an undeclared
  feature, `zq_norm` declared as a source feature, a repeated source-feature
  name, a short *or* long input vector, a wrong-width reach mask, and the
  schema gate. Plus the positive path end to end (contract → `build_input` →
  masked argmin, with family and reach masks). No block storage needed, so the
  validation surface is covered on every CI run.

- **`zenanalyze-api` is the sole contract and intermediary** (owner directive
  2026-08-28). `src/offer.rs` gains `Analyzer` — this build as a
  `zenanalyze_api::FeatureProvider` — so a codec can run its own analysis pass
  through the contract instead of naming a `zenanalyze` type, and a host can
  pick the version by choosing which `Analyzer` it injects. Exported as
  `zenanalyze::Analyzer` behind the `api` feature. The contract crate grew the
  surface this needs — see `zenanalyze-api/CHANGELOG.md`.
  - **Corrected 2026-09-04:** this entry used to list that surface as
    `FeatureProvider`, `ProviderError`, `OwnedCatalog` and `Select::Names`.
    Three of those four were **cut before 0.1.1 shipped** (`4f41907`), so only
    `Select::Names` actually landed; the api crate's own CHANGELOG has carried
    the accurate "Removed before publication" list since. The stale wording had
    propagated downstream — zenpipe's `[patch.crates-io]` comment justified its
    zenanalyze-api git patch by citing `FeatureProvider` as a needed addition,
    which no longer exists and has no consumer anywhere in that graph.

- **`zenanalyze-api 0.1.1` being unpublished is what keeps every downstream
  consumer off crates.io** (measured 2026-09-04 from the zenpipe graph). 0.1.1
  is `0.1.0` plus one variant on an already `#[non_exhaustive]` enum, so the
  frozen-0.1.x contract is intact and the `cargo public-api` item diff against
  the published crate is EMPTY. But `zenanalyze` 0.2.x **matches** on
  `Select::Names` (`src/offer.rs`) and therefore requires `^0.1.1`, which the
  registry cannot satisfy — so zenpipe, zencodecs, zenpicker and zenavif all
  have to reach the contract through a git patch instead of the registry, and
  a stale lock among those git edges silently splits `Offer` into two types.
  Publishing zenanalyze-api 0.1.1 (a patch release, no API break) removes the
  patch tables from every consumer at once. Nothing else blocks it.
- CI now clippies `zenanalyze-api --all-targets -D warnings` and runs
  `cargo test --features api,hdr --doc`, so the contract crate's lints and the
  `Analyzer` doctest can't rot.

### Documentation

- **Policy correction (owner, 2026-08-28, verbatim: "a direct dep is okay though, a
  reanalysis might be needed anyway if the upstream provided features are
  insufficient").** The sole-contract rule as first written forbade a codec's library
  code from naming `zenanalyze` at all. Revised everywhere it was stated
  (`docs/sole-contract.md`, `zenanalyze-api/README.md`, `README.md`, `everything.md` §0,
  `CLAUDE.md`): `zenanalyze-api` is the **preferred contract and interchange boundary**,
  and a direct `zenanalyze` dep in a codec is **permitted** — specifically for
  re-analysis when host-provided features are insufficient. Three rules stay hard:
  registry-version deps (never a git rev), no absolute-path pins, and interchange types
  at crate boundaries from `zenanalyze-api`. No code reverted; the audit table is
  re-scored against the corrected policy and the audit recipe now greps for the three
  hard rules instead of for direct deps.
- `docs/sole-contract.md` carries the **2026-08-28 cross-repo audit** — the
  before/after state of every consumer, plus the two findings worth keeping:
  "pin every codec to the same rev" is the trap rather than the fix (Cargo
  unifies by source, and a rev pin cannot rewrite zenanalyze's own internal
  `{ version, path }` dep on the contract), and a rev pin silently freezes the
  contract *API*, not just the version — zenavif and zenjpeg were both compiling
  against a `Request::new` shape that no longer exists.
- `docs/sole-contract.md` — the rule of record: which crates may depend on
  `zenanalyze` directly (host/orchestrator + dev tooling only), why version skew
  breaks otherwise, the four compatibility rules, `Features`-vs-`Names`
  guidance, and an audit recipe. Summarised in `README.md`, `everything.md` §0,
  and `CLAUDE.md`.
- **Correction:** `everything.md` claimed `zenanalyze` ships under 0.1.x
  "forever" and that "there will never be a 0.2.x". That was retired on
  2026-05-17 and the crate is on 0.2.x; the frozen thing is `zenanalyze-api`.
  Fixed in place.

- **Per-(image, size_class) metric ceilings end to end** (#51).
  `canonical_to_pareto.py` emits `effective_max_zensim` / `effective_max_ssim2`
  (max over every `(cell, q)` row of the key — a free byproduct of the sweep);
  `train_hybrid.load_pareto` reads `effective_max_<METRIC_COLUMN>` via the new
  `ceiling_column_for` (an ssim2 picker never borrows the zensim ceiling —
  different units) and `UNCAPPED_ZQ_GRID` names the column it wants.
  Measured on the canonical zenwebp data
  (`benchmarks/zensim_ceiling_zenwebp_canonical_2026-08-28.md`): 97 % of 4,497
  (image, size) pairs cannot reach zensim 94, median ceiling ≈ 90, and 21 % of
  the default ZQ grid's decision cells are physically unreachable — those rows
  never trained (nothing reaches them), but the trainer now knows why:
  re-training the rd_time bake on the regenerated Pareto gives an identical
  bake with `UNCAPPED_ZQ_GRID` gone. The 30 remaining DATA_STARVED_SIZE cells are
  all `tiny`: 636 / 4,497 keys are dropped for residual NaN features (#49
  percentile skips, no tiled fill in the canonical features TSV). New
  `zentrain/tools/fit_zensim_ceiling.py` (work item 3, the
  `PredictedZensimCeiling` idea as a BAKE instead of a new analyzer feature):
  features → ceiling HistGB teacher + optional MLP student in `bake_picker.py`'s
  JSON shape, reporting R² / MAE / p90 and the over-prediction rate per safety
  margin; zenwebp canonical (`benchmarks/zensim_ceiling_fit_zenwebp_2026-08-28.md`):
  teacher val R² 0.891, MAE 0.91, 6.4 % over by > 2 points, 0.9 % by > 5 — the
  64×64 student distils poorly (val R² 0.63) and is not shippable as-is. Runtime
  contract documented: FOR_NEW_CODECS Step 6.5 (`UnreachableAction { Error,
  ReturnClosest, Lossless }` + ceiling sources) and SAFETY_PLANE
  (`UnreachableTargetZensim`). Tests: `zentrain/tools/test_train_hybrid_ceilings.py`
  (5, CI) + a ceiling-emission test in `test_canonical_tools.py`.
- **zenpredict-viz: bit-exact forward pass, real parity tests, CI, Pages
  workflow, P2 polish** (#79). `forward_with_taps` now mirrors
  `zenpredict::inference` operation for operation (`f32::mul_add` SAXPY in the
  runtime's order, zero-input skip, i8 epilogue) and adds the bake-declared
  `feature_transforms` stage (mirrors `predict_transformed`) and the
  `output_specs` stage (mirrors `predict_with_specs`); `parse_bake` reports
  `feature_names` (from `zentrain.feature_columns`), `caller_input_width` and
  stage presence. `tests/forward_parity.rs` was silently passing everywhere
  (it looked for four zensim bakes at a `/home/lilith` path that no longer
  exist and `continue`d): it now composes bakes in-test via `zenpredict-bake`
  (3 dtypes × 3 activations, ± transforms, ± specs) and asserts `to_bits()`
  equality; `shipped_bakes_parity` reads `ZENPREDICT_VIZ_BAKES` and fails
  loud when unset (skipped explicitly in CI / `just viz-test`; `just
  viz-test-shipped` runs it — 7/7 shipped zensim weights + the rd_time
  picker bit-identical). `tests/onnx_parity.rs` (was: assert-finite on a
  missing bake) drives `znpr2onnx` on synthetic bakes, checks the graph
  shape and evaluates it against `Predictor::predict`; the converter's
  dropped-stage notice now includes `output_specs`. New CI job
  `zenpredict-viz` (fmt, clippy `-D warnings` with `onnx-export,feature-catalog`
  — the crate was never in CI and had 3 latent lints —, tests, wasm32 build);
  `.github/workflows/pages.yml` publishes `web/` on manual dispatch only.
  Web: feature names prefer the bake's own columns over the zensim layout,
  `#panel=…&bake=…` permalink, CSV upload for the forward panel, PNG export
  of the active panel's canvases, forward waterfall shows the transform /
  spec stages, quick-load list built from `web/bakes/index.json` (written by
  `build.sh` from whatever `*.bin` the zensim weights dir has — the four
  hard-coded names were stale). README rewritten; `STATUS_2026-05-25.md`
  folded into it.
- **`train_hybrid.py --objective rd_time` / `time_budgeted` + time-head bake
  contract** (#56, #43). `rd_time` is size_optimal with a REQUIRED per-cell
  `time_log` head (fails fast, exit 2, when the Pareto has no time column) and a
  `--time-loss-weight` α (default 0.5 under the time-aware objectives; the time
  block's soft targets are scaled by √α for the student fit and the inverse is
  absorbed into the final layer, so the shipped head stays `log(encode_ms)`; 0
  drops the block from the fit and re-inserts the teacher's per-cell mean).
  `time_budgeted` is rd_time plus the existing `--time-budget-multiplier`
  label filter, now REQUIRED > 0. TIME_HEAD_R2 / METRIC_HEAD_R2 are gated on the
  shipped STUDENT's held-out per-cell R² (was the teacher's) via the new
  `time_gate_violations` helper; new diagnostics `time_head_teacher_r2`,
  `time_head_rel_err` (p50/p90/p99 of |Δms|/ms, the #56 acceptance numbers),
  `encode_ms_p99` (per target_zq × cell, train corpus) and
  `median_cell_ms_per_mp` (val, training-time CPU; also in
  `training_objective`). `tools/bake_picker.py` emits
  `zentrain.median_cell_ms_per_mp`, `zentrain.encode_ms_p99` (+
  `_zq_targets`, −1.0 where a cell never reached) and `zentrain.profile` 2/3 for
  the new objectives, and **fixes `zentrain.hybrid_heads_layout`**: `head_kinds`
  now follows `output_layout` (0 bytes, 1 scalar, 2 time, 3 metric) — every bake
  with a time head previously declared one block too few. First real bake on the
  canonical zenwebp data, `benchmarks/rd_time_bake_zenwebp_2026-08-28.md`:
  student time head val R² median 0.993, |Δms|/ms p50 6.6 % / p99 38.9 %
  (n = 841,943) against the #56 bar of 25 % / 50 %. Tests:
  `zentrain/tools/test_train_hybrid_time_heads.py` (20, CI `zentrain-pytests`;
  includes the #43 synthetic budget smoke test through `build_dataset`) and
  `tools/test_bake_roundtrip.py` now runs an rd_time-shaped model across the
  3 activations × 3 dtypes (18/18 pass).

- **Per-feature cost grid on real content + cost × use cross-reference**
  (#41 "per-feature cost vs use", #50 Sub-A). `examples/per_feature_cost_grid.rs`
  measures every `SUPPORTED` feature's solo and leave-one-out wall-clock at
  64²/256²/1024²/2048²/4096² on codec-corpus photo (CID22, clic2025) and screen
  (gb82) crops — no synthetic noise — and writes the raw per-crop rows to
  `benchmarks/per_feature_cost_grid_<date>.tsv` (`just per-feature-cost-grid`).
  `tools/feature_inventory.py --cost <tsv>` joins it to the consumption
  inventory: solo/LOO µs columns in the matrix, "Cost vs use" rankings
  (supported-but-unused, single-consumer, shared hot path) with a
  `loo = α + β·pixels` fit per feature and a photo/screen split, and — from
  `list_features -- --variants` — per-family `FeatureSet` preset PROPOSALS
  (`JPEG_FAMILY`, …) rendered as compilable Rust (not shipped API: adding them is
  a public-API change awaiting sign-off). Measured on aarch64 (2026-08-28):
  `SUPPORTED` = 617 µs at 64² and 8.5 ms at 2048² (fit 2.7 ms + 0.98 ns/px —
  the fixed intercept dominates below ~2 MP); the three never-consumed XYB /
  chroma-subsample loss features cost 240 + 207 + 71 µs LOO at 2048² (6 % of
  the baseline) for no reader; `feat_grayscale_score` (8 bakes) is the single
  most expensive consumed feature at 456 µs LOO. `docs/feature-consumption.md`
  regenerated with the new sections; 7 new tests in
  `zentrain/tools/test_feature_inventory.py` (CI `zentrain-pytests`).

- **Canonical dataset → `train_hybrid` shape, in tree** (#68, #85 groundwork).
  `zentrain/tools/canonical_to_pareto.py` turns the canonical 2026-06-27 per-codec
  parquets into the PARETO parquet + FEATURES TSV `train_hybrid.py` consumes
  (`config_name` = `cell`, `size_class` re-derived from `width × height` — the
  canonical column is `large` on every row — named `feat_*` only, one features row
  per image, verified constant). The 2026-07-03 zenjxl-modular bake did this in
  a scratch script that was never committed. `examples/canonical_picker_config.py`
  is the matching categorical-cell config, one module for every codec
  (`ZENCANONICAL_CODEC`, `ZENCANONICAL_DIR`).
- **Per-family effort-cap degradation + cost tables** (#85, the "per-family
  degradation" half). `zentrain/tools/fit_family_degradation.py` measures, from a
  canonical dataset, `δ(cap) = ln bytes_at(cap) − ln bytes_at(reference effort)`
  per image × quality target (aggregated per size class, with reach) and
  `encode_ms / MP` + `ln ms = a + b·ln px` per effort; knob semantics per codec
  (webp `m` / jxl `e` ascending, rav1e `s` inverted). Committed:
  `benchmarks/family_degradation_{zenwebp,zenjxl,zenavif}_2026-08-28.{tsv,md}` —
  capping WebP at m4 costs +4–8 % bytes, JXL at e5 +5–14 %, AVIF at s6 +12–17 %
  (target 50–85). `docs/meta-picker-degradation-2026-08-28.md` records why the
  offsets cannot yet be threaded into `RouteDecision::resolve` (the shipped lossy
  router emits logistic-regression logits, not a bytes-space score) and the two
  trainer-contract options that need a decision. Found en route: the zenjxl
  canonical's `encode_ms` is ~10 s per 0.33 MP image and flat across e1…e9 — not
  encoder wall time; its cost table is unusable until re-timed. zenjpeg has no
  effort axis in `modes_full` (no table).
- **#68 re-measured with per-head normalization on, n=3 seeds, canonical data**
  (`benchmarks/train_hybrid_backend_gap_zenwebp_2026-08-28.md`, zenwebp
  30-cell canonical config, hidden 128×3, seeds CAFE/BEEF/FACE): val argmin_acc
  sklearn `relu` 11.2 ± 1.2 %, torch `leakyrelu` 9.1 ± 0.6 %, `leakyrelu
  --weight-decay 1e-4` 12.3 ± 1.0 %; mean overhead 4.82 / 4.71 / 4.58 %. The
  original 12.4 pp gap (n=1, pre-#67) does not reproduce — the residual 2 pp
  argmin_acc gap is closed (and inverted) by weight decay, and the torch
  student is never worse on mean overhead. Confirmed on a second codec
  (`benchmarks/train_hybrid_backend_gap_zenjpeg_2026-08-28.md`, 54-cell zenjpeg
  canonical, n=1): relu 24.6 % / leakyrelu 21.7 % / +wd 25.2 % argmin_acc at
  mean overhead 12.04 / 12.71 / 12.37 %. **`--weight-decay` now defaults to
  `1e-4` for the torch student** (`DEFAULT_TORCH_WEIGHT_DECAY`,
  `resolve_weight_decay`; pass `0.0` to reproduce an earlier unregularized
  bake; sklearn relu is unchanged). `--activation` / `--weight-decay` help and
  `zentrain/tools/README.md` now state the measured numbers.
- `zentrain/tools/leakyrelu_seeds_runner.py` rewritten as a general multi-arm
  runner (`--arms relu,leakyrelu,leakyrelu+wd=1e-4`, `--reuse`, report path); the
  old one hard-coded zenjpeg paths under `/home/lilith` and a train_hybrid location
  that no longer exists, so it could not run. 6 tests in
  `zentrain/tools/test_canonical_tools.py` (CI `zentrain-pytests`).

### Fixed

- **`train_hybrid.py` crashed on a corpus with an empty test bucket.** The origin
  even/odd split built `tr` / `va` / `te` with `np.array([...])`, so an empty
  bucket (no 7/9-digit origins — e.g. the canonical train + validate parquets
  without test) was a float64 array and `Xe[te]` raised "arrays used as indices
  must be of integer (or boolean) type". dtype pinned to `int64`.
- **CI green again on rustc/clippy 1.98.0.** The new
  `clippy::chunks_exact_to_as_chunks` lint fired at ~65 pixel-loop sites; it
  is now `allow`ed crate-wide in `Cargo.toml` (as in zenwebp #76 / zenjxl-decoder)
  because migrating to `as_chunks` is a real bounds-check-elimination candidate
  that must land as a measured change. Also: `clone()` on the `Copy` `FeatureSet`
  in `examples/print_features.rs`, an aarch64-only `unused_imports` in
  `src/tier1.rs`, and two rustfmt drifts (`benches/tier_isolation.rs`,
  `examples/print_features.rs`). CI run 33056042865 on a6802a33 was the red one.
- **Python tooling's `cargo` fallbacks named the wrong package for the bake /
  inspect binaries** (the aside on #85). `tools/test_bake_roundtrip.py`,
  `tools/bake_picker.py`'s `cargo run` fallback and
  `zentrain/tools/inspect_picker.py`'s loader all passed
  `-p zenpredict --bin zenpredict-bake` / `--bin zenpredict-inspect`; those bins
  live in the `zenpredict-bake` package, so cargo refused with "no bin target
  named `zenpredict-bake` in `zenpredict` package" and the end-to-end bake
  round-trip regression never ran. The round-trip now stages its two Rust halves
  with one build per owning package (`zenpredict-bake` bin + `zenpredict`
  `load_baked_model` example), and `zentrain/tools/test_cargo_invocations.py`
  (in the CI `zentrain-pytests` job) pins every such `(package, target)` pair to
  the workspace `Cargo.toml`s.

### Added

- **`docs/dispatch-axes.md` — what `analyze_features` runs for a given
  request** (#50 Sub-C / Sub-G documentation deliverable). Codifies the 4
  const-bool axes (`PAL`/`T2`/`T3`/`ALPHA` → 16 arms), every runtime sub-gate
  of `analyze_specialized_raw` with the `FeatureSet` constant that flips it,
  the in-arm pass order, the measured 4 MP per-tier costs, and what is
  deliberately not implemented (implication short-circuits, an analyzer-owned
  cross-call cache). `zentrain/FOR_NEW_CODECS.md` gains Step 7.5 — build the
  query from the bake's `feat_cols` via `AnalysisFeature::from_name`, don't
  analyze when the picker isn't consulted, reuse `AnalysisResults` across
  verify/rescue re-encodes (Sub-B / Sub-G / Sub-E, all caller-side).
  `tests/docs_dispatch_axes.rs` parses the specialization site's signature and
  fails when a knob is added without being documented (or dropped from the
  doc).
- **`tools/feature_inventory.py` + `docs/feature-consumption.md` — the
  downstream feature-consumption inventory, generated from the bake artifacts**
  (#41). Reads `feat_cols` from `.manifest.json`s, `zentrain.feature_columns` /
  `zenpicker_train.image_feature_names` from `.bin`s (via `zenpredict-inspect`)
  or their inspect dumps, and `idx<TAB>name` feature-order files; drops the
  engineered axes; reports the feature × bake matrix, the ≥2-bake intersection
  (#41's hot-path candidates), per-bake exclusives and — against
  `examples/list_features` (new: prints this build's `FeatureSet::SUPPORTED` as
  `feat_*` names) — the features no bake consumes plus the bake columns this
  build no longer produces. `just feature-inventory` regenerates the doc over
  the in-repo manifests and the sibling codec checkouts' shipped bakes. First
  run: 121 features across 9 bakes, 104 shared by ≥2, 9 supported-but-unused
  (the XYB color-loss pair + `chroma_subsample_dct_loss` + the 6 `highlight_*`
  HDR features), and the shipped zenavif `rav1e_picker_v0_1_1.bin` (extracted
  with zenanalyze 0.2.0) consumes 6 columns this build does not produce.
  Tests: `zentrain/tools/test_feature_inventory.py` (CI light job).
- **`train_hybrid.py` records which student trainer produced a bake, and the
  torch student can be L2-regularized** (#68). `--activation leakyrelu` (torch:
  Kaiming init, no L2) and `--activation relu` (sklearn `MLPRegressor`: Glorot
  init, always `alpha=1e-4`) are two trainers, and #68 measured a 12.4pp
  argmin_acc gap between them on identical zenwebp v0.2 data. Every bake now
  carries `safety_report.diagnostics.student_backend` (also top-level
  `student_backend`) = `{backend, activation, init, l2:{kind, value}}`; new
  `--weight-decay` (default `0.0`, i.e. unchanged bakes) threads Adam
  `weight_decay` into the torch student, with `1e-4` as sklearn's nearest
  analogue for the #68 hypothesis-2 experiment. The `--activation` help and
  `zentrain/tools/README.md` now state the measured tradeoff instead of framing
  the flag as a speed knob. The re-measurement on current data with per-head
  normalization (#67) active is still open — the gap is an n=1 finding.
- **`FeatureTransform::Drop` (token `drop`) — the arity-0 sink that makes
  dead-column pruning expressible.** A bake declaring `drop` on line `k` of
  `zentrain.feature_transforms` still accepts the caller's full raw feature
  vector, but stores no `W0` row, no `scaler_mean[k]` / `scaler_scale[k]` and no
  `feature_bounds[k]` for input `k` — the post-transform layer-0 width is
  `raw_width − n_dropped`. Second variable-arity variant alongside `Sinusoidal`
  (which expands); `is_expander()` now means "needs the variable-arity
  pipeline". No wire-format change: `Drop` is a new token in the existing
  metadata blob, and the loader's existing `sum(arity) == n_inputs` cross-check
  validates it. `zensim`'s `bake_dial_refit pack` emits these.
- **`Model::caller_input_width()`** — the number of features the CALLER must
  supply to `predict_transformed`, i.e. `feature_transforms().len()` when
  transforms are present and `n_inputs()` otherwise. Diverges from `n_inputs()`
  in both directions once variable-arity transforms are in play (`Sinusoidal`
  ⇒ larger, `Drop` ⇒ smaller). **Size feature vectors by this, not by
  `n_inputs()`.** Mis-sizing fails loud (`FeatureLenMismatch`) rather than
  scoring a prefix.
- **`bake_picker.py` propagates the K=1 picker knob vetoes into the bake (phase 2
  deploy wiring).** Reads `hybrid_heads_manifest.knob_vetoes` (the feature-gated
  per-(categorical-axis-value) safety rules `train_hybrid` derives), resolves each
  rule to deployable form — `feat` name → `feat_cols` index, `axis=value` → the
  cell ids carrying that value (decomposed from `hybrid_heads_manifest.cells`) —
  and emits a packed `zenpicker.knob_vetoes` metadata entry into the `.bin` plus
  the resolved rules into the sibling `.manifest.json`. The runtime
  (`zenpredict::apply_knob_vetoes`) then enforces exactly the vetoes the bake gate
  evaluated. Fails loud on wire-width overflow (`>255` vetoes/cells, `>65535`
  feat_cols). Backward-compatible: no `knob_vetoes` → no metadata entry / manifest
  field, bake byte-identical to before.
- **zenpicker `default_route` — the blessed one-call cross-codec route**, masked by available
  format: `default_route(offer, target, &available, mode, latency, est_ms)` ≡
  `MetaPicker::default_routers().route(.., AllowedFamilies::from_allowed(available), ..)`. Composes
  the format mask with the content-capability + latency-viable masks. Plus the public
  `LOSSY_PAIRWISE_KEY` metadata-key const.

### Changed

- **zenpicker lossy router is now 6 pairwise linear discriminants + round-robin** (`f08f2ca0`),
  replacing the MLP family-score router. Each of the 6 lossy pairs (jpeg/webp/jxl/avif) gets a
  linear discriminant of the 101 qualified zenanalyze features + target quality;
  `route::pairwise_round_robin` combines them (sigmoid → round-robin tally) into per-family scores
  for `RouteDecision::resolve`. Held-out one-shot RD overhead **3.55% mean / 12.41% p90** vs the
  perfect oracle at the time (V0_2 scoring), interpretable (size-dependence isolated to the
  jxl-vs-avif pair, the rest pure content), any-subset robust. Baked **f32**, not i8 — i8 quant
  flips the near-boundary jxl:avif margin (−0.117); the f32 `.bin` is 6827 bytes (vs the old 27 KB
  i8 MLP). `feat_cols` and offer-materialization are unchanged; the lossless + auto-gate routers are
  unchanged. `family_rule` (the fixed codec-reality prior, now data-confirmed) remains the
  no-features fallback. Trained on corrected data (no re-sweep) — zenmetrics
  `scripts/picker/{corrected_ranking,pairwise_discriminants}.py`. **Superseded by the zensim-A
  retrain below (`f14031e`) — see that entry for the current numbers.**
- **zenpicker's 3 cross-codec routers (lossy/lossless/gate) retrained on zensim-A scoring**
  (`f14031e`, replacing the V0_2-scored bakes; same paths/architectures/wiring, only weights +
  the lossy fixture margins change). Held-out on A labels: lossy (6 pairwise discriminants +
  round-robin, f32) RD overhead **7.16% mean / 22.05% p90** vs the perfect oracle (V0_2 measured
  3.55% / 12.41% — a real V0_2-vs-A metric shift, not a picker regression); lossless (i8 MLP)
  **89.73%** family-acc (V0_2 88.4%); gate (i8 MLP) **98.18%** (V0_2 98.1%, i8 == f32). Lossless-ness
  is read from cell semantics rather than a `score >= 99.999` threshold (A saturates at 97.6893 and
  never reaches 100 even on byte-identical lossless encodes) — metric-free, 100.00% precision vs
  V0_2.
- **`MetaPicker::pick` now refuses a pairwise lossy router** (`MetaPickerError::PairwiseRouterNeedsRoute`):
  its 6 outputs are per-pair margins, not per-family scores, so a raw argmin would silently mis-pick.
  Use `route` / `default_route` (which round-robin the margins). Family-score models (gate, lossless,
  per-codec pickers) are unaffected.

### Documentation

- **README overhaul across the three published library crates** (`zenanalyze`,
  `zenpredict`, `zenpicker`): standardized shields.io badge rows (CI / crates.io /
  lib.rs / docs.rs / MSRV / license — flat-square, no `branch=`, dual-license
  badge for the AGPL/Commercial crates), `## Quick start` dependency + minimal
  example blocks, the canonical crosslink footer, and a generated crates.io
  `README.crates.md` (no badges, absolute links) wired via
  `readme = "README.crates.md"` in each crate's `Cargo.toml`.
- **Stale-claim fixes:** zenpicker now documents ZNPR **v3** (was v2, but it
  depends on the v3-only zenpredict 0.2.0) and `MetaPicker::new(&model)` (was the
  pre-0.2.0 by-value form); the root companion-crate table lists zenpredict at
  `0.2.x` / ZNPR v3; the `experimental + hdr` surface is described as 116 features
  (was a stale 110, pre the 6 `highlight_*` descriptors). zenpicker `Cargo.toml`
  description corrected v2 → v3.
- **Feature-count claims corrected again** (README.md / README.crates.md): the
  default build's `FeatureSet::SUPPORTED` count was documented as 97, which
  became stale when `f123e9ea` (2026-06-29) made the `experimental` cargo
  feature ON by default (that commit itself carried no CHANGELOG entry — added
  one here) — the actual default is now 101 (97 only with
  `--no-default-features`). Also corrected the downstream `experimental + hdr`
  count from a stale 116 to 117 (the `chroma_subsample_dct_loss` feature, id
  140, landed in `038700e` after the 116 count was last measured). All four
  numbers (97 / 101 / 113 `hdr`-only / 117 `experimental + hdr`) verified live
  via `FeatureSet::SUPPORTED.len()` under each cargo-feature combination.

### Fixed

- **#49 — tiny inputs now produce content-aware features intrinsically, with zero
  external handling.** `analyze_features` mirror-tiles any input below the
  percentile sample floors (`min(w,h) < 128 px`) up to ≥128 px and fills only the
  would-be-NaN percentile / windowed features from the tiled pass (native-primary),
  so training, every codec's inference path, and any future caller get content-aware
  values at ANY size by construction. Fixed the two silent-`0.0` sources that
  previously masked the floor (a too-small image reported a misleading `0.0` instead
  of "undefined"): tier3 `dct_stats` zero-block early returns now emit `NaN`, and
  `populate_tier3` is no longer gated on `width/height >= 8` (the per-pixel luma
  histogram now runs sub-8); the tier1 laplacian-percentile / kurtosis floor now
  checks the geometric interior count `(w-2)*(h-2)` (the SIMD pass over-counts padded
  stripe lanes at tiny widths) and NaNs on the sub-stripe `n<1` bail. Recovery is
  generalized over bytes-per-pixel, so `u16 ≡ u8` holds at tiny sizes. Canonical
  `mirror_tile` spec lives in `mirror_tile_packed`; the interim Python
  `tile_fill_tiny_features.py` is retired. Golden re-blessed; new
  `sample_count_floor` recovery tests (byte-match an explicit mirror-tile reference
  across 4×4 … 127×10, incl. 2×32 / 64×4).

## [0.2.0] - unreleased

> Work in this section is dated 2026-06-23 and later; **the version was never
> published.** crates.io still serves `0.1.0`. Release checklist:
> `docs/RELEASE_0.2.0.md`.

### Breaking changes since published 0.1.0 — the complete, measured list

Measured, not asserted, on 2026-08-28 with
`cargo semver-checks check-release -p zenanalyze --baseline-version 0.1.0
--release-type patch` (`--release-type patch` is what forces the checks to run;
the honest `0.1.0 → 0.2.0` invocation skips all 253 of them because a 0.x minor
bump is *allowed* to break, which means it reports nothing). Identical result
with `--all-features`. **223 checks: 220 pass, 3 fail** — the three failures,
covering seven public items, are the entire 0.1 → 0.2 break surface:

| # | Break | Lint | Deliberate because |
|---|---|---|---|
| 1 | `AnalysisFeature::TextLikelihood` (id 27), `ScreenContentLikelihood` (28), `NaturalLikelihood` (29), `LineArtScore` (45) removed | `enum_variant_missing` | The `composites` cargo feature was culled: these were hand-tuned weighted sums whose coefficients drifted faster than the API could expose, and a raw signal (`PatchFraction`, AUC 0.88) beat `ScreenContentLikelihood` as a single discriminator. Detail + migration in "[0.2.0] — breaking changes since 0.1.0 (detail)" below. |
| 2 | `AnalysisFeature::IndexedPaletteWidth` (id 30) removed | `enum_variant_missing` | Replaced by `PaletteLog2Size` (id 121): the old codomain `{0,2,4,8}` was too coarse to be a useful model input; the new one is `[1,15] ∪ {24}`. |
| 3 | `composites` cargo feature removed | `feature_missing` | The feature gated exactly the four variants in row 1; with them gone it gated nothing. |
| 4 | `AnalysisFeature::PaletteDensity` (id 12) is now `#[deprecated]` | `enum_variant_marked_deprecated` | Superseded by `DistinctColorBins` (raw count) / `PaletteLog2Size` (discrete BPP). The variant still exists and still computes — this is a warning for consumers, not a removal, and it is the only *minor*-level finding of the three. |

All five retired ids (27, 28, 29, 30, 45) are in `RESERVED_RETIRED_IDS`
(`src/feature.rs`) and are **never recycled**, so a stored feature vector keyed
by id can still be read back unambiguously.

Two more changes are breaking in effect but invisible to `semver-checks`,
because they move an item between cargo features rather than removing it:

- **`tier_depth` moved from `experimental` to a new `hdr` feature** — the 10
  HDR / wide-gamut / depth features (ids 32–39, 46, 47) are now
  `cfg(feature = "hdr")`. A 0.1 caller who enabled `experimental` to get them
  must now enable `hdr`. SDR callers see no behavioural change.
- **`experimental` became default-on** (2026-06-29). This *grows*
  `FeatureSet::SUPPORTED` for a default build rather than shrinking it, so it
  breaks nobody at compile time, but a caller who pinned the old default set's
  size will see a different `SUPPORTED`.

Numeric drift across the whole 0.1 → 0.2 window is governed by the crate's
threshold contract (`src/lib.rs` crate docs), not by semver: a consumer
compiling in a fitted model pins a patch and re-validates on bump.

### Added

- **HDR "clip-and-separate" feature representation + per-feature transform floor.**
  An A/B worktree investigation (`benchmarks/sdr_hdr_gamut_consistency_2026-06-23.md`)
  measured two ways to represent HDR features for a downstream picker:
  *extend-and-condition* (content features extend with super-white; the model
  conditions on the regime) vs *clip-and-separate* (content features clipped to
  display-white stay SDR-invariant, the HDR signal living in separate descriptors).
  Extend-and-condition is **provably lossy** for ~12 high-frequency
  chroma-sharpness features (no regime *scalar* reconstructs them — identical
  `hdr_pixel_fraction` with a different highlight pixel-set yields different
  features); clip-and-separate disentangles cleanly (the descriptors recover the
  extension at median R²≈0.95) and is robust to HDR data scarcity (76 sources), so
  it is the better picker-facing representation — and it sidesteps the
  learn-a-conditioning-from-scarce-data trap that falsified the content-class
  FiLM metric. Three additive (0.2.x, non-breaking) capabilities:
  - **`AnalysisQuery::with_diffuse_white_clip(true)`** (clip mode) — clamps the
    linear-light content tiers at diffuse white (`min(1.0)` before the sRGB OETF)
    so super-white highlights flatten and the content features stay SDR-invariant.
    `+∞` no-op when off, so the un-clipped linear-light path is byte-identical
    (golden unchanged); `config_hash` mixes the flag on deviation.
  - **6 highlight descriptors** (depth tier, ids 212–217, `hdr` feature):
    `highlight_luma_mean` / `_std`, `highlight_chroma_mean` / `_std`,
    `highlight_edge_count`, `highlight_orientation_ratio` — the bounded, additive
    HDR signal computed over the super-white mask (chroma + orientation are what
    recover the chroma-sharpness family). Golden re-bless was **purely additive**
    (golden 110→116 rows; the 110 existing rows byte-identical, so existing hashes
    + qualified names are unchanged).
  - **`AnalysisFeature::recommended_transform() -> TransformHint`** (+ `as_str`) —
    the structural pre-standardization transform every per-codec bake converged on
    (dimensions → `log`, the variance / laplacian / edge-slope family → `log1p`,
    chroma-luma covariances → `signed_cbrt`), so a model fitter inherits a
    principled default rather than leaving heavy-tailed features (which dominate
    the z-scored gradient) as identity.
- **HDR-native f32 tier kernels + sRGB-OETF linear-light re-encode.** On HDR
  (PQ/HLG) input the default analyzer narrows to gamma RGB8, which treats the PQ
  peak as display-white and crushes content toward black (the imazen-26 HDR
  features measured `variance` ~0.09× / `edge_density` ~0.006× of the SDR
  equivalent). Tier 1/2/3 are now generic over a `ChunkInput` load type
  (`tier1::ChunkInput`): `u8` keeps garb's tuned `vpshufb` deinterleave (SDR fast
  path, byte-identical) while `f32` feeds the kernels unclamped display-scaled
  rows, so super-white HDR survives at f32 precision instead of clipping to 255.
  The shared `f32x8` compute body is unchanged (one implementation, no drift). The
  opt-in linear-light path (`with_linear_light(true)`) now re-encodes through the
  sRGB OETF **after** the diffuse-white exposure anchor (`linear → ×anchor → sRGB
  OETF → ×255`, via `linear_srgb::precise::linear_to_srgb_extended`): below diffuse
  white an SDR scene scores the same whether delivered as SDR or carried in an HDR
  envelope (to sRGB round-trip precision — the displayable range is perceptually
  identical to the default gamma path); above it super-white extends past 255 as
  the genuine HDR-only signal. Re-extracting the imazen-26 HDR features under
  linear-light recovers realistic content values (`variance` +31×, `edge_density`
  +27× vs the crushed gamma extraction). The golden now extracts every corpus case
  under **both** configs (gamma + linear-light), versioning the f32 linear-light
  code: re-blessed `src/versioning_golden.tsv` (26→52 values/feature; the gamma
  columns are byte-identical, so SDR is provably untouched) bumps all 110 feature
  hashes and the committed `benchmarks/feature_qualified_names.tsv`. `config_hash`
  still tags which config produced an on-disk value; the golden versions the code.
- **Content-hash feature versioning + golden test set** (`versioning` module).
  `feature_version_hash(feature) -> Option<u64>` fingerprints each feature's
  computation from a committed golden (its values over a fixed synthetic corpus)
  mixed with the crate's caret-compatibility root (`0.MINOR` / `MAJOR`) — so
  features serialized to disk can be checked, feature-by-feature, for
  reuse-compatibility years later, and only *changed* features change their hash.
  The golden test (`src/versioning_golden.tsv`, blessed via
  `ZENANALYZE_BLESS_GOLDEN=1`) is a tripwire: it fails when current code stops
  reproducing the golden within `REL_TOLERANCE`, forcing a deliberate re-bless
  (which bumps the hash) on any behaviour change. The keystone
  `every_feature_varies` lint requires every feature to take ≥2 distinct values
  across the corpus (a constant feature is unversioned), mechanically forcing
  corpus diversity — tiny/photo/screen/line-art/palette/alpha plus HDR PQ, Bt2020
  wide-gamut, and super-white RGBF32 cases that exercise the depth tier. Closed
  two coverage gaps: descriptor *path* coverage (Native u16 SDR, DisplayP3 PQ,
  HLG Bt2020, premultiplied-alpha cases — same logical content under framings the
  code branches on) and a per-feature `f32` tolerance hook
  (`F32_TOLERANCE_OVERRIDES` / `f32_tolerance`) for features whose reductions drift
  more than the global budget. Tolerances were then **sized from the measured CI
  spread** across the matrix (x86 AVX-512/AVX2, i686, ARM/NEON): `REL_TOLERANCE`
  0.5 % covers the 6 well-conditioned drifters; 3 cancellation-prone outliers
  (`edge_slope_stdev`, the two `chroma_luma_covariance_*`) get 10–20 % overrides.
  `golden_is_stable` (the live re-extraction tripwire) is scoped to an **x86-64
  reference** CI job and `--skip`ped on the portable matrix — SIMD-reduced features
  diverge per tier, and a few cross a decision threshold to 0.0-vs-nonzero that no
  tolerance bridges; the version *hash* (text-derived) stays platform-independent.
  Diagnosis: `docs/feature-cross-platform-divergence-2026-06-20.md`.
- **`zenanalyze-api` feature contract (published `0.1.0`) + the opt-in `api` feature.**
  The cross-version contract that lets a dozen codecs on different zenanalyze versions
  share one feature-extraction pass. The producer
  `extract_offer(rgb, w, h, &query, descriptor_hash) -> OwnedOffer` runs one analysis
  pass and yields a self-describing `Offer` whose cells are **qualified `name@hex8`
  identities** (the per-feature code version folded into the name via
  `zenanalyze_api::NamedFeature::fold_hash`) carrying native `Value`s; a consumer builds
  a `zenanalyze_api::Request` from its baked model's qualified columns and negotiates
  reuse **purely by qualified name** (`reuse_for` / `satisfies`), own-passing on any
  miss. The contract crate (zero-dep, `no_std + alloc`) carries only transport types —
  `NamedFeature`, `Value`, `FeatureResult` / `OwnedFeatureResult`, `Offer` /
  `OwnedOffer`, `Provenance`, `Select` / `Request`, `Catalog` — and is at **0.1.x**
  (settles in 0.x, freezes at 1.0). The `(analyzer_version, feature_defs_version,
  config_hash)` stamps are now **informational `Provenance`**, not a reuse gate: reuse
  keys on per-feature qualified name, so drift in one feature only misses that feature.
- **Qualified column names end-to-end.** `versioning::feature_qualified_names()` (behind
  `api`) maps every feature `name -> name@hex8`, blessed into the committed
  `benchmarks/feature_qualified_names.tsv` (a golden tripwire keeps it synced). The
  `extract_features_*` examples emit qualified `name@hex8` headers under `--features
  api`; the zentrain loaders (`_picker_lib`, `train_hybrid`, …) accept **both** bare
  `feat_*` and qualified columns, matching a bare keep-list against qualified columns by
  canonical name. The imazen-26 feature parquets were regenerated with qualified columns
  (`benchmarks/qualify_parquet_columns.py` + the now canonical-aware
  `validate_reextract.py`). Note: the later two-config golden re-bless (gamma +
  linear-light) bumped every feature hash again, so the qualified column names are
  those of the final blessed set; SDR/gamma values stay byte-identical, while the
  HDR parquets carry the corrected linear-light values.
- **`AnalysisQuery::config_hash() -> u64`** — opaque digest of the value-affecting
  analysis config, feeding the informational `Provenance`. `0` = canonical default
  (gamma); `with_linear_light(true)` deviates to a stable nonzero.
- **Type-free codec-bind helpers** (core types only, so several zenanalyze majors can
  link in one build): `AnalysisFeature::from_name` / `feature_id_by_name`,
  `resolve_feature_ids(&[S]) -> Option<Vec<u16>>`, `feature_vector` (`&[u16]` in, `&[f32]`
  out), and `feature_defs_version()` (the within-major numeric-defs backstop; cross-major
  drift is guaranteed by the Cargo pin).
- **zentrain provenance plumbing.** `extract_features_for_picker --features api` writes a
  `<table>.provenance` sidecar (the `zenanalyze-provenance/1` block — analyzer version +
  config + RGB8-sRGB framing + per-feature version hash, built from the public API);
  `benchmarks/tsv_to_parquet.py` carries it into Parquet key-value metadata;
  `zentrain/tools/_provenance.py` mirrors the format in pure Python and `train_hybrid.py`
  records + checks it. A `zentrain-pytests` CI job runs the zentrain tool tests.

- **Linear-light Variance is now HDR-correct (diffuse-white normalized).** The
  opt-in linear path (below) was generalized from RGB8-only/sRGB to **any format
  / bit depth / HDR transfer**, via `zenpixels-convert`'s `RowConverter →
  RGBF32_LINEAR` (all colour math) plus a **diffuse-white anchor** — a linear
  exposure scale (`10000/diffuse_white` for PQ), *not* a tone curve — read from
  the source `ColorContext.diffuse_white` (default BT.2408 = 203). SDR content in
  an HDR (PQ) envelope reads back the **same** Variance as the plain SDR image
  (`sdr_in_hdr_envelope_matches_sdr_normal`, `honors_signaled_diffuse_white`);
  highlights above diffuse white survive as `>1.0` signal. Bumps the `zenpixels`
  / `zenpixels-convert` deps `0.2.11 → 0.2.14` (for `ColorContext.diffuse_white`).
- **Opt-in linear-light analysis** — `AnalysisQuery::with_linear_light(bool)`
  + `linear_light()` accessor (additive; `cargo semver-checks`: no breaking
  changes). Off by default; when set, the row stream becomes
  `RowStream::new_normalized_linear`, so **every content tier (1/2/3 + palette)
  reads diffuse-white-normalized linear bytes** in its existing combined pass —
  all the luminance / contrast / chroma / edge / texture features are computed in
  linear light, across any layout / bit depth / transfer (sRGB / PQ / HLG), not
  just `Variance` (verified by
  `linear_light_moves_all_rowstream_tiers_not_just_variance`, which moves 13
  tier-1/2/3/palette features on a dark textured field). The source-direct depth
  tier is unaffected — it already reads HDR signals straight from the source.
  Flipping it changes feature *values* and would invalidate fitted
  thresholds/models, so it's per-call opt-in and gated on a downstream picker
  A/B before any default flip. Provenance: the review + A/B + representation
  bench at `benchmarks/linear_light_precision_review_2026-06-14.md`,
  `benchmarks/linear_light_ab_2026-06-14.md`,
  `benchmarks/linear_repr_bench_2026-06-14.md` (verdict: i16/i12 linear
  intermediate for the production kernel).

### Changed

- **Promote 58 mature image features out of the `experimental` cargo
  feature onto the default surface** (additive — `cargo semver-checks`:
  no breaking changes). These had pinned, deterministic definitions and
  a month-plus of multi-codec ablation; the gate was being used to
  encode per-codec signal / redundancy / unproven-usefulness, which are
  consumer-selection concerns, not definition maturity. Covers the
  `aq_map_*`, `noise_floor_*`, `quant_survival_*`, `laplacian_variance_*`
  families (incl. percentiles), `dct_compressibility_y/uv`,
  `patch_fraction(_fast)`, `gradient_fraction(_smooth)`, `colourfulness`,
  `variance_spread`, `edge_slope_stdev`, `grayscale_score`,
  `skin_tone_fraction`, `luma_kurtosis`, `palette_fits_in_256`,
  `palette_log2_size`, and the HVS/spectral pack (`chroma_luma_covariance_*`,
  `info_weight_*`, `orientation_energy_ratio`, `spectral_slope_y`). The
  `experimental` gate now scopes to only `palette_density` (deprecated)
  and the still-settling XYB color-loss pair (`xyb444_color_loss`,
  `xyb_bquarter_chroma_loss`). Provenance: `benchmarks/experimental_maturity_audit_2026-06-13.md`.
  Fixes a latent `PALETTE_FULL_FEATURES` dispatch bug that left
  `grayscale_score` / `palette_log2_size` silent-zero on default builds.
- Per-codec feature redundancy reference + advisory KEEP_FEATURES lint
  (`benchmarks/feature_redundancy_clusters_2026-06-13.{md,json}`,
  `zentrain/tools/lint_keep_features.py`) — guides selection away from
  ρ≥0.9 twins without gating features.
- Trim published package contents: exclude benchmarks/, docs/, scripts/, tools/, zentrain/, .github/, and dev-only root markdown files from the `zenanalyze` crate tarball; exclude tests/, benches/ from `zenpredict-bake` and `zenpicker-train`; exclude fuzz/ and deny.toml from `zenpredict`. No Rust source, examples, or model bakes were touched.

### Fixed

- **README no longer contradicts itself on versioning and now defines the
  picker output-vector shape** (docs only; found via an insulated
  external-developer usability test). The prose claimed "There is no 0.2.x —
  0.1.x forever, additive only" while the crate is on `0.2.0`; replaced with the
  actual 0.2.x semver policy. Added a "The picker feature vector" section
  documenting `FeatureSet::SUPPORTED` (97 default / 100 `experimental` / 110
  `experimental + hdr`) as the canonical set, `AnalysisFeature::id()`-ascending
  column order, and `AnalysisResults::pack()` as the emit method. Corrected the
  stale "experimental gates AqMap*/NoiseFloor*/etc." and "108-feature set"
  claims to match the 2026-06-13 promotion (experimental now scopes to
  `Xyb444ColorLoss` / `XybBquarterChromaLoss` / `PaletteDensity`). Documented
  the `zenpixels = "0.2.11"` direct dep needed to name `source_descriptor()`'s
  return type, `get_f32`'s coercion of bool/u32 values, and the real
  `Cb/Cr*Sharpness` variant identifiers (was globbed).

### Added

- Versioned public-API surface snapshots at `docs/public-api/<crate>.txt`
  for zenanalyze / zenpredict / zenpicker / zenpredict-bake, regenerated on
  every `cargo test` by `tests/public_api_doc.rs` (`ZEN_API_DOC=check`
  verifies in CI's lint leg, `=off` skips elsewhere); `just api-doc` /
  `api-doc-check` recipes.

- **`zenpicker-train` scalar hybrid heads (`--scalar-axes`)** — restores the
  continuous-knob regression the Rust port had dropped vs zentrain's
  hybrid-heads trainer. The picker can now regress per-cell *scalar* knobs
  (zenjpeg `chroma_scale`, trellis `lambda`) alongside the bytes-log argmin:
  the output widens to `n_cells·(1+K)`, each scalar block carries the
  within-cell-optimal config's value (sentinel-masked), is standardized for
  the fit then rescaled to natural units on the search winner, and bakes
  per-output `output_specs` (bounds / discrete-snap / sentinel) that
  zenpredict applies via `predict_with_specs`. New public API:
  `ScalarAxisSpec`, `build_picker_dataset_with`, `Mlp::rescale_output_block`,
  `ScalarHeadSpec`, `ScalarHeadEval` / `evaluate_scalar_heads`. The bytes-only
  categorical path is the default and byte-for-byte unchanged. Real-data
  parity vs the Python joint-trunk SOTA in
  `benchmarks/zenpicker_scalar_parity_2026-06-09.md` (9ca7dcd, b313dfe,
  61b760f, 7b4a734, 4054f7e).

- **`AnalysisFeature::XybBquarterChromaLoss` (id 139, `experimental`)** — the
  favor-XYB-Full discriminant for the XYB chroma-subsampling decision (Full vs
  BQuarter): mean `J·|Δsb|` over 2×2 blocks, where `Δsb` is each pixel's scaled-B
  (blue-yellow) deviation from its 2×2 block mean and `J = |∂RGB/∂scaled_b|` is the
  per-color sensitivity (cube-root pre-paid into a 12 KiB LUT). High ⇒ blue-yellow
  detail XYB-BQuarter's 2× B-subsample would drop. Distinct from the chroma-sharpness
  family (strongest correlate is chroma *noise*, ρ≈0.84 vs cb_sharpness). Validated
  all-GPU butteraugli (459 imgs, 2026-06-06): cuts a lean-model's prediction RMSE
  12–20% and still trims the full-model RMSE 0.5–2.7% (Spearman alone hid the latter).
  L2/RMSE pooling and a graded-perceptual (Oklab-ΔE) reformulation were both tested
  and rejected — the L1 `J·|Δsb|` is best. Runtime: one 2×2-block pass of LUT reads —
  no `cbrt`, no allocation. Additive — no break; experimental-gated.
- **`AnalysisFeature::Xyb444ColorLoss` (id 138, `experimental`)** — the
  favor-YCbCr color signal for the zenjpeg XYB-vs-YCbCr mode picker: the mean
  perceptual **Oklab ΔE** between an image's colors and XYB's 4:4:4
  (unsubsampled) opsin → cube-root → 8-bit-sample round trip, scaled to
  `[0, 1]`. Measured *vs the original* color, not as a vs-YCbCr differential
  (YCbCr 4:4:4 is not lossless — its own round-trip ΔE is comparable to XYB's,
  so subtracting it injects noise; the absolute ΔE is cleaner and predicts the
  RD outcome better on a lean feature set). Orthogonal to the chroma-sharpness
  family (gamut/saturation clipping, not chroma spatial detail). Runtime is a
  strided sample of a 4 KiB offline-baked ΔE LUT — no `cbrt`, no allocation;
  the exact f64 predicate + LUT regenerator are test-only. Validated all-GPU
  (butteraugli, 459 images, 2026-06-06): residual +0.17/+0.22 over a lean
  curated model (~2× the earlier binary predicate). Four sibling
  subsampling-loss variants the prototype explored were measured redundant
  with the chroma-sharpness family and dropped (preserved on
  `research/xyb-color-loss-features`). Additive — no break; gated behind
  `experimental` like the other picker-candidate features (ids 132–137).
- **`AnalysisResults::pack` / `from_packed` / `require`** — a version-stable
  `(u16 stable_id, f32 value)` wire form for analysis output. `pack` emits
  id-sorted pairs (the lossless `to_f32` view); `from_packed` reconstructs a
  feature table from them, skipping ids unknown to the reader (forward-tolerant
  across major versions, per the retired-keeps-its-slot id rule) and erroring on
  duplicate ids / non-finite values; `require(FeatureSet)` asserts a needed set
  is present, returning the missing ids. Lets a consumer (e.g. a codec quality
  picker) accept pre-computed features and skip re-running analysis, and lets two
  crates pinned to semver-incompatible zenanalyze versions exchange analysis
  output as plain data rather than as a clashing `AnalysisResults` type. New
  public items: `feature::{PackError, MissingFeatures}`. Additive — no break.

### Earlier 0.2.0-line milestone (2026-06-01)

### BREAKING (semver-correct minor bump; the "0.1.x-forever" freeze is retired for this release)

- **Removed the `composites` cargo feature** and the `LineArtScore`
  `AnalysisFeature` enum variant. `LineArtScore` (the sole composite the
  feature gated) was retired pre-0.1.0; its numeric feature id stays
  reserved for ABI stability, but the named variant and the `composites`
  feature flag are gone. Downstream code that enabled
  `features = ["composites"]` or referenced `AnalysisFeature::LineArtScore`
  must drop those references. `cargo semver-checks` flagged both
  (`feature_missing` + `enum_variant_missing`); 0.2.0 is the correct bump.

### Added

- **`hdr` cargo feature** — opt-in HDR / wide-gamut / depth features (10
  features, ids 32–39, 46, 47) via the source-direct depth tier (`tier_depth`).
  Off by default (every default sweep corpus is SDR, so the analyzer hot path
  skips the tier). With `experimental + hdr`, `FeatureSet::SUPPORTED` is the
  full **108-feature** set — the input contract the zenjpeg / zenwebp /
  zenavif / zenjxl codec quality pickers (`zenpredict` runtime) train and
  infer against.

### Fixed (2026-06-01 — zenpicker-train held-out eval O(n²) memory blow-up)

- **`zenpicker-train` no longer OOMs on the held-out picker panel.** The
  evaluator's full Mohammadi-2025 panel (`evaluate_picker` /
  `evaluate_picker_bake`) was computed via `zenstats::compute_panel`,
  whose PWRC term (`pwrc_sa_st_auc` → `sa_st_curve`) materialises a
  `Vec<(f64, bool)>` of **all `n·(n−1)/2` pairs** — O(n²) memory. The
  panel is fed one entry per `(held-out row, reachable cell)`, so for the
  dense zenjpeg sweep `n ≈ val_rows × n_cells = 1633 × 36 = 58_788` and
  the all-pairs vector is `58_788² / 2 × 16 B ≈ 27 GB`. Measured VmHWM
  **23.0 GB** on a single `--hidden 128,128` distilled fit (the bounded
  grid hit the same ceiling per candidate), OOM-killing the trainer.
  Replaced the panel call with a local `compute_panel_lowmem` that
  delegates every term to the same public `zenstats` functions
  `compute_panel` calls (SROCC/KROCC/PLCC/OR/Z-RMSE, same order, same
  inputs) and computes the PWRC SA-ST AUC with an O(`PWRC_N_POINTS`=128)
  difference-array sweep instead of the all-pairs vector — same O(n²)
  *time*, O(128) *memory*, **bit-for-bit identical output** (proven by
  `picker_eval::panel_parity_tests`, which assert exact `f64::to_bits`
  equality vs `zenstats::compute_panel` across seeds/sizes/edge cases up
  to n=3000). Peak RSS: single fit **23.0 GB → 0.62 GB** (37×); full
  6-candidate grid search now peaks at **0.62 GB**. Held-out metrics
  (and therefore selected candidate) unchanged.

### Added (2026-05-27 — zenpicker-train teacher → student distillation)

- **Ported zentrain's teacher → student distillation** (the part the
  hard-target MLP port skipped). `zenpicker-train --distill` faithfully
  replicates `train_hybrid.py`: a per-cell HistGradientBoostingRegressor
  teacher (`HISTGB_FULL`: `max_iter=400, max_depth=8, lr=0.05,
  l2=0.5`, `< 50` reaching-row cells fall back to the per-cell nanmean),
  `teacher_predict_all` → DENSE per-(row,cell) soft `bytes_log`, then the
  pure-Rust LeakyReLU MLP student distills via **pure soft-target MSE**
  (no hard blend / temperature / sample weighting — zentrain's default).
  Held-out eval is `argmin(prediction, mask=reach)` vs the HARD oracle.
  New `distill.rs` (`export_teacher_dataset`, `load_soft_targets`,
  `TeacherParams`), `run_search_distill` in `search.rs`,
  `scripts/teacher_soft_targets.py` (the offline sklearn teacher — the
  Rust runtime gains NO Python dep), `DistillManifest` + a distilled
  ZNPR-v3 bake metadata flag. `--soft-weight α` adds a soft↔hard blend
  knob. The teacher dataset export + soft targets are content-addressed
  (sha256-gated, zstd parquet). New test `tests/distill.rs`.
- **Honest result — distillation does NOT close the gap (data-limited).**
  Same `unified_v13_zenjpeg_cvvdp.parquet` (5109 rows, 36 cells, 301
  inputs, grouped 0.25 holdout). HistGB teacher held-out argmin
  **0.476** (overhead 0.063); distilled MLP student (α=1.0) **0.161**
  (overhead 0.108) — WORSE than the direct hard-target MLP **0.216**
  (`e1e7ab4`); the measured soft↔hard blends (α=1.0, 0.7) are below
  baseline too. This reproduces zentrain's own behavior (its distilled student 0.187 ≪ its teacher
  0.392): the teacher's argmin advantage is a tree-structure property
  the smooth MLP can't absorb on a 5-q-level corpus. The gap is
  data-limited (sweep has only q {10,30,60,80,90}), not
  distillation-implementation-limited; closing it is blocked on the
  dense q + size sweep (separate data-gen task). Ship recommendation:
  keep the direct hard-target MLP. Full numbers + verdict:
  `benchmarks/zenpicker_train_distill_2026-05-27.md`.

### Changed (2026-05-27 — zenpicker-train MLP port, q-leakage fix)

- **`zenpicker-train` advanced from the linear ridge skeleton to a real
  per-codec picker by porting zentrain's within-cell-optimal
  formulation** (`zentrain/tools/train_hybrid.py build_dataset`) to
  Rust. The picker now factors each codec config into a categorical cell
  (zenjpeg: `subsampling|progressive|sharp_yuv|effort` → 36 cells),
  builds per-`(image, target_zq)` `bytes_log[cell]` targets (= ln of the
  min encoded bytes over configs in the cell that reach the requested
  quality, with a `reach` mask), trains a LeakyReLU MLP `(image feat_*,
  zq_norm) → bytes_log[0..N]` via a bounded grid search ranked by
  held-out argmin accuracy, and bakes a multi-output ZNPR v3 model. The
  codec picks via `argmin(bytes_log, mask=reach)`. New modules
  `mlp.rs` (MLP + Adam + masked MSE), `pareto_dataset.rs` (within-cell
  dataset builder), `picker_eval.rs` (argmin acc + byte overhead +
  bytes-log panel), `search.rs` (bounded grid). New `bake_mlp_picker`
  path + `MlpPickerManifest`. The ridge baseline is preserved behind
  `--mode ridge`.
- **THE q-LEAKAGE FIX.** The skeleton put the codec's chosen `q` in the
  input features → inflated SROCC 0.9988 (q is monotone with score). The
  MLP picker never sees `q`: inputs are image features + `zq_norm` (the
  user's *requested* quality); `q` is the decision the picker makes. The
  bake manifest records `q_is_input = false`. Honest held-out numbers on
  `unified_v13_zenjpeg_cvvdp.parquet` (5109 decision rows, grouped-by-
  image holdout): Rust MLP **argmin accuracy 0.216, mean byte overhead
  0.087**; zentrain's MLP student on the SAME data: argmin 0.187,
  overhead 0.087 — same ballpark, port is faithful. `cmaes` is not a
  zenanalyze workspace dep, so the bounded search is a grid (the spec's
  offered alternative). Comparison + numbers:
  `benchmarks/zenpicker_train_mlp_port_2026-05-27.md`; adapter for the
  Rust-vs-zentrain comparison: `zenpicker-train/scripts/unified_to_zentrain.py`.
- **Data-coverage caveat (honest):** the parquet sweeps only 5 q levels
  {10,30,60,80,90}, so the reach ladder is COARSE — this validates the
  FORMULATION + port, NOT a production picker. Dense q + size sweep is a
  documented follow-on.

### Added (2026-05-27 — spec §4 chunk 1)

- **New `zenpicker-train` workspace member** — the bounded first chunk
  of the per-codec quality picker trainer from §4 of
  `zenmetrics/docs/ZEN_CLOUD_AND_CONSOLIDATION_SPEC_2026-05-26.md`. A
  binary + library that loads a unified sweep parquet
  (`image_path, codec, q, knob_tuple_json, score_*, feat_0..feat_N`),
  filters to one codec, builds `(feat_* [+ q] → --target-column)` rows,
  trains a deterministic ridge linear baseline, and emits a **ZNPR v3**
  bake via the `zenpredict-bake` JSON pipeline (`bake_from_json_str` —
  no hand-rolled wire format) plus a sibling `<out>.toml` reproduce-this
  manifest. Held-out evaluation uses a grouped-by-image split (≥20%) and
  the canonical `zenstats` Mohammadi 2025 panel. CLI: `--input`,
  `--codec`, `--target-column`, `--out`, `--manifest`, `--lambda`,
  `--val-frac`, `--include-q`. New path dep on
  `../../zenmetrics/crates/zenstats` (zero zenmetrics-root deps).
  Smoke-run on `unified_v13_zenjpeg_cvvdp.parquet` (36 000 rows ×
  301 features, codec=zenjpeg, target=score_zensim): bake loads through
  `zenpredict::Model` + `zenpicker::MetaPicker`. End-to-end test (2/2
  PASS) mints a tiny synthetic parquet → train → bake → load → assert
  finite + ZNPR v3 header (`0x03`). **This is a skeleton baseline, not
  the full picker trainer** — the scikit-learn-parity hyperparameter
  search, CubeCL acceleration, cross-codec MetaPicker auto-regen, and
  dense size/quality sampling are documented follow-ons in
  `zenpicker-train/README.md`.

### Changed (2026-05-26 — DEDUP-B3)

- **`zentrain/tools/_picker_lib.load_features_raw` grew `drop_nan_rows:
  bool = False`** (mirrors DEDUP-B's `strict: bool = True` extension
  pattern). When True, rows whose feature values contain any NaN are
  silently dropped and a "Dropped N (image, size) keys with NaN
  feature values." stderr message is emitted (verbatim format match
  with the pre-extraction `student_permutation.load_features`). The
  flag also makes empty-string cells parse to NaN regardless of
  whether they're kept or dropped. Default False preserves every
  existing caller's contract. New regression tests in
  `zentrain/tools/test_picker_lib_strict.py` cover 4 new cases
  (drop_nan combinations × keep_features filter × strict flag);
  total 9/9 PASS.
- **Migrated `zentrain/tools/student_permutation.load_features`** to
  delegate to `_picker_lib.load_features_raw(strict=False,
  drop_nan_rows=True)`. ~30 LOC saved; behaviour byte-identical per
  the new regression-gate cases. Evidence appended to
  `zentrain/tools/student_permutation_migration_evidence.txt` (the
  same file the DEDUP-B2 forward-pass migration wrote to).
- **Audited + deprecated 12 retired `tools/v*` / `tools/picker_v06_*`
  scripts** per the May 17, 2026 ecosystem cleanliness review
  (`docs/ecosystem_cleanliness_review_2026-05-17.md`): none are
  imported by the canonical trainer (`zentrain/tools/train_hybrid.py`)
  or covered by CI. Each script received a stderr deprecation banner
  at module load pointing callers at the canonical replacement
  (`train_hybrid.py` / `v14_metapicker_train.py` /
  `validate_schema.py`). Source bodies preserved per CLAUDE.md
  NEVER-DESTROY discipline. Affected scripts:
  `tools/v0_2_zenjpeg_picker_train.py`,
  `tools/v06_champ_per_class.py`,
  `tools/v06_zenjxl_picker_mlp_train.py`,
  `tools/v07_zenjxl_picker_with_cclass.py`,
  `tools/v07b_zenjxl_picker_no_screen.py`,
  `tools/v10_router_mlp_train.py`,
  `tools/v15_zenjpeg_picker_train.py`,
  `tools/picker_v06_classifier_prototype.py`,
  `tools/picker_v06_mlp_prototype.py`,
  `tools/picker_v06_multi.py`,
  `tools/picker_v06_v07_union.py`,
  `tools/picker_v07_explore.py`.
- Updated `docs/PICKER_LIB_MIGRATION.md` with the DEDUP-B3 addendum
  documenting the full audit + migration narrative + LOC totals.

### Changed (2026-05-26 — DEDUP-B2)

- **New canonical `zentrain/tools/_predict_lib.py`** (Tier-1 #6 second
  half — closes the "DEFERRED — numpy forward-pass duplication" item
  from the DEDUP-B status table). Exposes
  `forward(model_json, X, *, dtype=np.float32)` +
  `forward_from_layers(X, mean, scale, layers, *, default_activation,
  dtype)` — the canonical home for the numpy forward-pass shared by
  every picker / metapicker JSON consumer. Auto-detects three
  layer-dict schemas (`W`/`b`, `weights`/`biases` + in_dim/out_dim,
  `weights_f32`/`biases` + i8 re-quant) and three activation
  conventions (model-level string, per-layer string, per-layer
  numeric code 1/2). Optional `dtype` keyword preserves
  `holdout_ab_lookup`'s pre-extraction f64 chain bit-for-bit.
- **Migrated 4 tools to delegate forward-pass** to `_predict_lib`:
  - `zentrain/tools/inspect_picker.py` (`forward` + `forward_batch`)
  - `zentrain/tools/zerobias_rebake.py` (`forward`)
  - `tools/holdout_ab_lookup.py` (`forward`, dtype=np.float64)
  - `zentrain/tools/student_permutation.py` (`make_forward_fn`
    closure body — feature engineering + shape checks stay local)
- **`_metapicker_lib.forward_metapicker`** now thin-wraps
  `_predict_lib.forward` then takes argmax (the metapicker-specific
  tail). Public callers see no API change.
- All migrations produce **bit-identical output** (max |ours - theirs|
  = 0.0) on per-tool paired tests. Documented in adjacent
  `<tool>_migration_evidence.txt` files. Regression-gated by
  `zentrain/tools/test_predict_lib.py` (13 tests) which carries
  verbatim copies of each pre-extraction `forward()` and asserts
  equality on 30 random MLPs per schema variant.

### Security / Changed (2026-05-26 — DEDUP-L)

- **`zentrain/tools/zensim_metric_train.py::attach_zenanalyze_features`** now
  routes its `ref_basename` sidecar attach through
  `zensim::scripts::canonical_corpus::join_safety::attach_per_source_features`
  (the post-2026-05-25-corpus-corruption shared guard). Calls
  `guard_metric_table` after the attach to catch Mode-A (mock + human-copy
  leak) regressions. A duplicated sidecar row now `SystemExit`s with a
  diagnostic instead of silently picking one row at random per `ref_basename`.
  See `zensim/benchmarks/joinsafety-migration-2026-05-26/MIGRATION_EVIDENCE.md`.

> **Cross-crate cadence:** zenpredict and zenanalyze publish
> independently from this workspace. Each crate has its own
> per-crate subsection below; tag the dated section per crate when
> shipping. Most QUEUED items have shipped — moved to the
> per-crate "Changed (breaking — landed since 0.1.0)" sections.

## [zenpredict 0.2.0] - 2026-06-11

### Changed (breaking — landed since 0.1.0)

> The 0.1.0 → 0.2.0 transition is structurally breaking on the
> binary wire format and on a small number of public types. zenpredict
> shipped on 2026-05-01; downstream consumers are still all in-tree at
> the time of writing, so the break is contained — but a one-time
> rebake is required for every consumer.

- **ZNPR format bumped v2 → v3.** `FORMAT_VERSION = 3`. v2 bins
  fail to load with `PredictError::UnsupportedVersion`. The
  formerly-reserved bytes 72..96 of the header now carry three
  optional sections: `output_specs` (per-output activation / clamp /
  snap-to-discrete pipeline), `discrete_sets` (f32 pool referenced
  by OutputSpecs), and `sparse_overrides` (hand-tune `(idx, value)`
  patches). All three sections are optional; bakes that omit them
  parse and predict identically to a 0.1.0 bake. Downstream codec
  crates (zenwebp, zenjpeg, zenavif, zenjxl) must rebake their
  pickers.
- **`pub struct Header` shape changed and is now `#[non_exhaustive]`.**
  `reserved` shrank from `[u32; 14]` to `[u32; 8]`; new public
  fields `output_specs: Section`, `discrete_sets: Section`,
  `sparse_overrides: Section`. Direct construction was never the
  supported path (`Header` is `#[repr(C)] Pod, Zeroable` and is
  read by the zero-copy parser); `#[non_exhaustive]` blocks
  external struct-literal construction so future v3.x section
  additions don't repeat this break. Consumers that pattern-matched
  `Header` exhaustively need a wildcard arm.
- **`pub struct BakeRequest<'a>` is now `#[non_exhaustive]` and
  gained 3 fields** (`output_specs`, `discrete_sets`,
  `sparse_overrides`). External struct-literal construction is no
  longer permitted; use the new `BakeRequest::builder(schema_hash,
  flags, scaler_mean, scaler_scale, layers)` fluent builder (or the
  lower-level `BakeRequest::new(...)` + field assignment on a `mut`
  binding). `#[non_exhaustive]` seals future v3.x section additions
  against the same break.
- **`pub enum BakeError` is now `#[non_exhaustive]` and gained 4
  variants:** `OutputSpecsLengthMismatch`,
  `OutputSpecDiscreteOutOfRange`, `UnknownOutputTransform`,
  `SparseOverrideIndexOutOfRange`. Downstream exhaustive matches
  need a wildcard arm.

### Added

- **`Predictor::predict_transformed` and
  `Predictor::predict_with_specs_transformed`** (issue #52) —
  apply per-feature `identity`/`log`/`log1p` transforms read from
  the `zentrain.feature_transforms` metadata key BEFORE forward
  pass. Closes the train/serve skew where the trainer's
  `scaler_mean`/`scaler_scale` reflected the post-transform
  distribution but the runtime was feeding raw (untransformed)
  features. New public types: `FeatureTransform` enum,
  `apply_feature_transforms` helper. New `Model::feature_transforms`
  / `Model::has_nontrivial_feature_transforms` /
  `Predictor::feature_transforms` accessors. New
  `keys::FEATURE_TRANSFORMS` constant. Bakes that omit the key
  parse cleanly and the transformed entry points behave as
  synonyms for the untransformed ones (no copy, no allocation —
  same memory profile as 0.1.0). Bakes whose key carries unknown
  tokens or a length that doesn't match `n_inputs` hard-fail at
  load. New `PredictError::UnknownFeatureTransform` and
  `PredictError::FeatureTransformsLenMismatch` variants.
- **`Predictor::predict_with_specs`** — runs forward pass then
  applies the per-output `OutputSpec` pipeline (activation, clamp,
  snap-to-discrete, sentinel) and finally the `SparseOverride`
  patches. Returns `&[OutputValue]` — `Override(f32)` carrying the
  post-processed value or `Default` indicating "use the codec's
  built-in default for this parameter". Bakes without
  `output_specs` get raw passthrough wrapped in `Override`; sparse
  overrides still apply.
- **`output_spec` module (public).** New types: `OutputSpec`
  (32-byte POD: bounds + transform + params + discrete-set range +
  sentinel), `OutputTransform` enum (Identity / Sigmoid /
  SigmoidScaled / Exp / Round), `OutputValue` enum
  (`Override(f32)` / `Default`), `SparseOverride` (8-byte POD
  `(idx, value)`), `apply_spec` helper.
- **JSON bake schema additions.** `BakeRequestJson` now accepts
  `output_specs` and `sparse_overrides` arrays. New types:
  `OutputSpecJson`, `OutputTransformJson`, `SparseOverrideJson`.
- **`BakeRequest::new(...)` constructor + `BakeRequest::builder(...)`
  fluent builder.** `new` initializes the v3 mandatory fields and
  zeroes the optional sections; `builder` returns a
  `BakeRequestBuilder` with one setter per optional section
  (`feature_bounds` / `metadata` / `output_specs` / `discrete_sets`
  / `sparse_overrides`) and a terminating `.build()` or `.bake()`.
  Both APIs are how external callers construct a `BakeRequest` now
  that the struct is `#[non_exhaustive]`.
- **`libm` dependency** for `f32::ln` / `f32::ln_1p` on `no_std`
  builds (used by `feature_transform::FeatureTransform::apply`).
  `std` builds use the existing intrinsic-backed methods.

### Internal

- `Predictor::new` allocates a `spec_output: Vec<OutputValue>` of
  length `n_outputs` and a `feat_scratch: Vec<f32>` of length
  `n_inputs` only when the bake declares `feature_transforms`
  (otherwise zero). Old (no-transforms, no-specs) bakes keep the
  same memory profile they had at 0.1.0.
- `Model::from_bytes` now pre-parses `feature_transforms` and
  validates `output_specs` / `discrete_sets` / `sparse_overrides`
  ranges before returning. Adversarial bakes whose specs slice
  outside the discrete pool fail at load time, not at prediction.

## [0.2.0] — breaking changes since 0.1.0 (detail)

> The summary table with the measured `cargo semver-checks` result is in the
> `[0.2.0]` section above; this is the long-form entry each break landed with.
> (This section was headed "zenanalyze (Unreleased)" until 2026-08-28, which
> read as a *second* unreleased bucket — there is only one, and it is 0.2.0.)

### Changed (breaking — landed since 0.1.0)

> Stable feature ids retired below are reserved forever
> (`RESERVED_RETIRED_IDS` in `feature.rs`); they are never recycled.
> Picker configs in `tools/` and `zentrain/FOR_NEW_CODECS.md` have
> been updated.

- **`composites` cargo feature removed.** Five `AnalysisFeature`
  variants gone with it: `TextLikelihood` (id 27),
  `ScreenContentLikelihood` (28), `NaturalLikelihood` (29),
  `LineArtScore` (45), and `IndexedPaletteWidth` (30, replaced by
  `PaletteLog2Size` — see Added). The composite scores were
  hand-tuned weighted sums whose coefficients drifted faster than
  the API could usefully expose; empirically `PatchFraction`
  (AUC 0.88) outperformed `ScreenContentLikelihood` as a single
  discriminator. Migration: consume raw signals directly
  (LumaHistogramEntropy, EdgeDensity, ChromaComplexity,
  PatchFraction, FlatColorBlockRatio, DistinctColorBins) or train a
  small zenpredict model on a labeled corpus and ship the `.bin`.
- **`tier_depth` module gating moved from `experimental` to a new
  `hdr` cargo feature.** All 10 HDR / wide-gamut / depth features
  (ids 32–39, 46, 47) are now `cfg(feature = "hdr")`. Default
  builds skip the depth tier walk entirely. SDR-only callers see
  no behavioural change; HDR callers must enable `hdr`.
- **`AnalysisFeature` variants removed for cross-codec Tier-0
  redundancy.** `ChromaKurtosis` (117), `UniformitySmooth` (118),
  `FlatColorSmooth` (119) — Tier-0 redundant on ≥3/4 codecs in the
  2026-05-01 ablation against existing features (`Uniformity`,
  `FlatColorBlockRatio`, the chroma_grad_sum-derived sharpness
  signals). The two replacements that EARNED their keep
  (`LumaKurtosis` 116, `GradientFractionSmooth` 120) remain — see
  Added.
- **`AnalysisFeature` block-misalignment variants collapsed.**
  `BlockMisalignment16` (64), `BlockMisalignment64` (66) collapsed
  into the kept `_8` (63) and `_32` (65) anchors — Spearman
  0.96 / 0.998 with the kept variants on zenavif's non-power-of-2
  corpus.
- **`AnalysisFeature` pixel-count transforms removed.**
  `Log2Pixels` (94), `Log10Pixels` (95), `LogPixelsRounded` (96),
  `SqrtPixels` (97), `LogBitmapBytes` (98), `LogMinDim` (99),
  `LogMaxDim` (100), `LogPaddedPixels64` (104). All recoverable by
  a tiny ReLU MLP from `LogPixels` / `PixelCount` at constant
  factor; `LogPaddedPixels64` separately dropped on a 13.6 pp LOO
  retrain regression on zenwebp.
- **`tier3::populate_tier3` signature change** (crate-internal —
  module is `pub(crate)`): added `run_dct: bool` parameter to gate
  the per-block DCT walk. `tier3::compute_derived_likelihoods`
  removed (it computed the now-deleted composite features). No
  public-API impact.

### Added — cargo features

- **`hdr` cargo feature.** Off by default. Opts in to the
  `tier_depth` module and the 10 HDR / wide-gamut / depth features
  (ids 32–39, 46, 47). SDR-only callers see no behavioural change.

### Added — internal modules

- **`src/dimensions.rs`** — pure descriptor math for dimension /
  aspect / block-padding / channel features (always populated; the
  `into_results` filter drops fields the caller didn't request).
  ~10 ns per call. Implements `block_loss(N)` for 8/16/32 grids.
- **`src/grayscale.rs`** — strict `R == G == B` classifier with
  early exit per row. `#[autoversion(v4x, v4, v3, neon, scalar)]`
  per-row OR-reduction of `(r ^ g) | (g ^ b)`. Codec selectors use
  `feat_is_grayscale` to drop chroma planes entirely (YUV400 /
  single-plane JXL / monochrome JPEG). Zero-copy on Native RGB8
  sources; ~6 µs on colored content (exits row 1).

### Added — AnalysisFeature variants

Stable feature ids reserve their slot when retired; new features
slot in at the next free id. All `experimental` unless noted.

- **Dimension features** (default-on; pure descriptor math, ~10 ns):
  `PixelCount` (56), `LogPixels` (57), `MinDim` (58), `MaxDim` (59),
  `BitmapBytes` (60), `AspectMinOverMax` (61), `LogAspectAbs` (62
  — deprecated, see below), `BlockMisalignment8` (63),
  `BlockMisalignment32` (65), `ChannelCount` (67).
- **`IsGrayscale`** (55, `bool`, default-on) — strict `R == G == B`
  classifier; see `grayscale` module note above.
- **`PatchFractionFast`** (52, `f32`) — 64-bit dHash → 32-bit folded
  per-block fingerprint. ~10× cheaper per block than DCT-based
  `PatchFraction`; AUC 0.852 (vs 0.880 DCT), peak F1 **0.779**
  (vs 0.763 DCT) on the 219-image labeled corpus, Pearson 0.99
  with `PatchFraction`. Pick on cost.
- **`QuantSurvivalY`** (53, `f32`) and **`QuantSurvivalUv`** (54,
  `f32`) — mean fraction of luma / chroma AC coefficients surviving
  jpegli-default quantization at d=2.0 (q≈75). See
  imazen/zenanalyze#1.
- **`PaletteLog2Size`** (121, `u32`) — replacement for retired
  `IndexedPaletteWidth` (30). Emits `ceil(log2(distinct))` clamped
  to `[1, 15]` with **`24` as the truecolor saturation sentinel**.
  Adds the 1-BPP case for binary content (PNG-1) and surfaces JXL
  Modular palette breakpoints at 9..15 (≤512..32768 colors). In
  `PALETTE_FULL_FEATURES` so requesting it forces the full-scan
  path; callers do NOT need to manually co-request
  `DistinctColorBins`.
- **`LumaKurtosis`** (116, `f32`) — kept after the 2026-05-01
  cross-codec ablation. Replacement for the retired
  `ChromaKurtosis` (117).
- **`GradientFractionSmooth`** (120, `f32`) — kept after the
  2026-05-01 cross-codec ablation.
- **AqMap percentiles** (68–72): `AqMapP{50,75,90,95,99}`. Drives
  picker training — the multi-codec ablations want the full
  distributional shape, not just the mean.
- **AqMap low-tail percentiles** (108–110):
  `AqMapP{1,5,10}`.
- **NoiseFloor luma percentiles** (73–76):
  `NoiseFloorYP{25,50,75,90}`.
- **NoiseFloor luma low-tail** (111–113): `NoiseFloorYP{1,5,10}`.
- **NoiseFloor chroma percentiles** (77–80):
  `NoiseFloorUvP{25,50,75,90}`.
- **LaplacianVariance percentiles** (81–85):
  `LaplacianVarianceP{50,75,90,99}` and `LaplacianVariancePeak`.
- **LaplacianVariance low-tail** (105–107):
  `LaplacianVarianceP{1,5,10}`.
- **QuantSurvival luma percentiles** (86–89):
  `QuantSurvivalYP{10,25,50,75}`.
- **QuantSurvival luma low-tail** (114, 115):
  `QuantSurvivalYP{1,5}`.
- **QuantSurvival chroma percentiles** (90–93):
  `QuantSurvivalUvP{10,25,50,75}`.
- **`LogPaddedPixels{8,16,32}`** (101, 102, 103) — restored from
  the 2026-05-01 cull (see "Restored 2026-05-02" below). Encodes
  the codec's actual encoded surface area at each transform-block
  grid (JPEG 8×8, JXL DCT16/32, AV1 32×32 superblocks). The 64
  variant (id 104) stays retired — 13.6 pp negative LOO on zenwebp.

### Added — public-API additions

- **`feature::FeatureValue::as_u64()`** — convenience accessor
  matching the existing `as_*` family.
- **`feature::FeatureSet::ZENJPEG_PICKER_V1_1`** — preset feature
  set for the v1.1 zenjpeg picker. Avoids hand-rolling the same
  `with(...)` chain at every call site.

### Added — dispatch + crate hygiene

- **`feature::DCT_NEEDED_BY` const-bool axis.** `analyze_features`
  now skips Tier 3's per-block DCT pass when no DCT-derived feature
  is requested. The cheap luma-histogram pass (entropy / line-art)
  still runs whenever any T3 feature is asked for. Saves ~0.97
  ms/Mpx for callers that only want the histogram-derived signals.
- **`Cargo.toml` hardening.** `unsafe_code = "forbid"` (was
  `"allow"`); `garb` bumped to `0.2.7`; repository URL corrected
  from `imazen/zenjpeg` to `imazen/zenanalyze`. Workspace declares
  `zenpicker, zenpredict` as members. New `[profile.dev]
  opt-level = 2` so debug builds still exercise SIMD codegen — the
  perf tripwire on `2048×2048 default-budget analyze` was firing
  spuriously on weaker runners under `opt-level=0`.

### Deprecated (still emitted in 0.1.x)

- **`PaletteDensity`** (id 12, `f32`). Use `DistinctColorBins`
  (raw count) or `PaletteLog2Size` (discrete BPP). Density is
  corpus-bound redundant per the 2026-05-02 cross-codec Tier 0 +
  multi-seed LOO. Stable id stays reserved when retired.
- **`LogAspectAbs`** (id 62, `f32`). Use `AspectMinOverMax` —
  same signal, bounded `[0, 1]`.

### Removed — 13 mathematical transforms of `feat_pixel_count` (cull complete 2026-05-02)

The full list of redundant pixel-count transforms originally queued
for cull (`log_pixels`, `log2_pixels`, `log10_pixels`,
`log_pixels_rounded`, `sqrt_pixels`, `bitmap_bytes`,
`log_bitmap_bytes`, `log_min_dim`, `log_max_dim`,
`log_padded_pixels_{8,16,32,64}`) are now removed:

- ids 94..104 (the 11 secondary transforms) retired in commit
  `6f74a86` (2026-05-01).
- ids 57 (`LogPixels`) and 60 (`BitmapBytes`) retired in this
  commit (2026-05-02), after the 4-codec cross-codec ablation on
  the expanded multi-axis corpus confirmed Spearman 1.0 with
  `feat_pixel_count` on all four codecs at min |r| 0.9656–1.0000
  and no LOO impact. Tier 1.5 caveat surfaced during the run:
  `feat_log_pixels` showed +0.596 Δpp on zenjpeg permutation
  importance despite Spearman 1.0 with `feat_pixel_count` —
  permutation importance mis-attributes signal across redundant
  pairs, so **Tier 0 correlation is the load-bearing test, not
  Tier 1.5**.

All retired ids are added to `RESERVED_RETIRED_IDS` and never
recycled. **Kept** (still load-bearing in zenwebp at LOO Δ
+0.10–0.14pp on m4/m5/m6 method choice): `feat_min_dim` (58),
`feat_max_dim` (59), `feat_aspect_min_over_max` (61),
`feat_log_aspect_abs` (62).

Picker configs and `zentrain/FOR_NEW_CODECS.md` updated to drop the
removed feature names from `KEEP_FEATURES`.

### Restored 2026-05-02 — `LogPixels` (id 57) + `LogPaddedPixels{8,16,32,64}` (ids 101..104)

Reconsidered after a tiny-model expressivity review: a 3-layer
128-unit MLP with ~11 k params split across 24 output heads
(≈ 450 params/head) cannot recover algebraic transforms (`ln`, `sqrt`,
ratio/division, `ceil(w / block) * block`) from the source variable.
Spearman 1.0 is "redundant for an infinitely-expressive learner",
not "redundant for our actual production picker". The +0.596 Δpp
permutation finding on `feat_log_pixels` in the 2026-05-02 zenjpeg
ablation was the model reporting that it uses both `LogPixels` and
`PixelCount` as separate numerical handles (different scales attend
to different regions of feature space) — not measurement noise.

Restored:

- `feat_log_pixels` (id 57) — `ln(w * h)`. Removed from
  `RESERVED_RETIRED_IDS`.
- `feat_log_padded_pixels_8` (id 101) — `ln(padded_w * padded_h)`
  at 8×8 grid alignment.
- `feat_log_padded_pixels_16` (id 102) — same at 16×16.
- `feat_log_padded_pixels_32` (id 103) — same at 32×32.
- `feat_log_padded_pixels_64` (id 104) — same at 64×64.

The block-padded variants encode the codec's actual encoded surface
area at each transform-block grid (JPEG 8×8, JXL DCT16/32, AV1
32×32 / 64×64 superblocks), which the picker MLP cannot recover from
`PixelCount` + a constant block size — it would have to learn modular
arithmetic from a finite sample.

**NOT restored** (still appropriately retired):

- ids 94..100: `Log2Pixels`, `Log10Pixels`, `LogPixelsRounded`,
  `SqrtPixels`, `LogBitmapBytes`, `LogMinDim`, `LogMaxDim`. These
  ARE recoverable by a tiny MLP — constant-factor scalings of
  `LogPixels`, or rgb8-channel-constant scalings of `BitmapBytes`.
  A linear ReLU layer can apply them.
- id 60: `BitmapBytes`. Linear in `PixelCount` for fixed-channel
  rgb8 corpora (= 3·`pixel_count`); may be reinstated for
  multi-format consumers.

**Revised cull policy** (see commit message): for tiny picker MLPs,
the cull gate is **Tier 3 LOO retrain Δ < 0.05pp on accuracy**, not
Tier 0 ρ ≥ 0.95. Algebraic transforms (`log`, `sqrt`, ratio,
division) are NEVER pure redundancy — they get the same Tier 3 test
as anything else. Smooth-vs-hard threshold pairs require LOO before
either is dropped (the smooth one's continuous gradient and the
hard one's tree-friendly threshold are different inductive biases).

### Added — picker training principles + cross-codec defaults (will ship with next zenanalyze release)

- **`zentrain/PRINCIPLES.md`** — single source of truth for what's
  invariant across codec pickers (zenjpeg / zenwebp / zenavif /
  zenjxl / zenpng / zengif / zenpicker / zensim). Covers the data
  discipline (sweep four dimensions, per-(image, size) zensim
  ceiling, sample-count floors, OOD bounds), argmin score
  composition (default size-optimal, RD-vs-time, hard time cap,
  time-to-percent-saved, multi-metric bakes for ssim2 / butter /
  zensim), per-codec adoption notes (each codec's categorical /
  scalar axes + rescue strategy default), default settings cheat
  sheet (trainer / bake / sweep / runtime), validation gates that
  block release, and known landmines (re-bake triggers, OOD
  necessity, composite-features stability, metadata necessity).
  Cross-linked from `zentrain/README.md`, `zentrain/FOR_NEW_CODECS.md`
  (now points at PRINCIPLES first), and the top-level `README.md`.

### Added — zenpredict 0.1.0 (new Rust runtime crate)

- **`zenpredict/`** — zero-copy MLP runtime: ZNPR v2 binary format
  parser, forward pass (f32 / f16 / i8 weights, Identity / ReLU /
  LeakyReLU activations), `Predictor` scratch wrapper, masked argmin
  with `ScoreTransform` + `ArgminOffsets`, top-K with confidence,
  `FeatureBound` + `first_out_of_distribution`, typed-TLV metadata
  blob, `RescuePolicy` / `should_rescue` two-shot decision logic,
  Rust-side `bake::bake_v2` composer + JSON-driven `bake_from_json`
  + `zenpredict-bake` CLI binary. 80 Rust tests (63 unit + 7
  lifecycle + 8 json_bake + 5 doc tests). Cargo features: `std`
  (default), `bake` (default).
- **ZNPR v2 binary format** — fixed `#[repr(C)]` 128-byte header,
  packed `[LayerEntry; n_layers]` table, aligned data blobs at
  Section-described offsets, optional zero-copy `feature_bounds`
  Section, typed-TLV metadata blob with `bytes` / `utf8` / `numeric`
  value types. Magic changed from `ZNPK` to `ZNPR`; v1 bakes do not
  load (rebake required).

### Added — zenpicker 0.1.0 (codec-family meta-picker)

- **`zenpicker/`** — Rust crate. `MetaPicker` wraps a
  `zenpredict::Predictor` whose output dimension equals the
  `CodecFamily` count. Given features + target quality + an
  `AllowedFamilies` mask, picks one of `{jpeg, webp, jxl, avif, png,
  gif}`. Per-codec config pickers run after, resolving the family
  into a concrete encoder config. Bake declares the family order via
  `zenpicker.family_order` metadata key; runtime validates via
  `MetaPicker::validate_family_order`.
- **Layered picker architecture**: `zenpicker::MetaPicker` chooses
  the family → per-codec `zenpredict::Predictor` resolves the family
  into a concrete config. Both layers use the same ZNPR v2 format
  and the same `zenpredict` runtime.

### Renamed — three-crate cleanup

- **The unpublished `zenpicker` Rust shell** (the placeholder runtime
  that path-dep'd from `zenwebp`) → split into `zenpredict` (generic
  Rust runtime) and `zenpicker` (codec-family meta-picker; was
  briefly named `zenpickerchoose` in earlier drafts). The old shell's
  `Cargo.toml` and `src/` are deleted.
- **`zenpicker/tools/`, `zenpicker/examples/`** (the Python training
  pipeline) → moved to **[`zentrain/`](zentrain/)**. The Python
  pipeline is unambiguously named after what it does (train); the
  `zenpicker` name now belongs to the meta-picker call site.
- **Trainer-emitted metadata-key namespace** → moved from
  `zenpicker.*` (in v2 design drafts) to **`zentrain.*`**. Producer
  matches the namespace. Affected keys (all in
  `zenpredict::keys::*`):
  `zenpicker.profile` → `zentrain.profile`,
  `zenpicker.schema_version_tag` → `zentrain.schema_version_tag`,
  `zenpicker.feature_columns` → `zentrain.feature_columns`,
  `zenpicker.hybrid_heads_layout` → `zentrain.hybrid_heads_layout`,
  `zenpicker.provenance` → `zentrain.provenance`,
  `zenpicker.calibration_metrics` → `zentrain.calibration_metrics`,
  `zenpicker.safety_report` → `zentrain.safety_report`,
  `zenpicker.bake_name` → `zentrain.bake_name`,
  `zenpicker.reach_rates` → `zentrain.reach_rates`,
  `zenpicker.reach_zq_targets` → `zentrain.reach_zq_targets`.
- **Constant rename**: `zenpredict::keys::PICKER_PROFILE` →
  `zenpredict::keys::PROFILE`. The `PICKER_` prefix was redundant
  given the producer-namespace rename.
- The `zenpicker.*` namespace is reserved for the **meta-picker**
  (currently just `zenpicker.family_order`); codec-private keys live
  under `<codec>.*` (e.g. `zenjpeg.cell_config`).

### Changed — Python training pipeline

- **dedup: extract `_metapicker_lib` from v12/v14/v15 metapicker forks**
  (Tier-1 #5,
  `zensim/benchmarks/dedup_VERIFIED_synthesis_2026-05-26.md`). New
  `zentrain/tools/_metapicker_lib.py` (~451 LOC, 18-symbol API) hosts
  the shared meta-picker scaffolding (classify_stem byte-identical
  v12/v14/v15, cclass_one_hot, load_features, load_sweep_tsvs,
  build_band_winners, image_disjoint_split, cell_bytes_for,
  bytes_delta_vs_baseline, format_per_class_report / per_codec_accuracy
  / per_class_winner_distribution, write_metapicker_json,
  forward_metapicker). Sibling to `_picker_lib.py` because the
  meta-picker concern (cross-codec classifier learning argmin-bytes at a
  target zensim band) is structurally distinct from the per-codec
  picker concern (cross-config knob-tuple regression). Migrated:
  `tools/v14_metapicker_train.py` (430 → 280 LOC, -34.9%),
  `tools/v15_metapicker_train.py` (839 → 582 LOC, -30.6%),
  `tools/v15_compare_pickers.py` (357 → 267 LOC, -25.2%).
  `tools/v12_metapicker_train.py` DEPRECATED with a startup-banner
  warning pointing callers at v14 (4-codec superseding) — source kept
  for audit. Aggregate: -482 LOC removed from the 4 wrapper scripts,
  +650 LOC in the new shared lib + tests (regression harness gained).
  New `zentrain/tools/test_metapicker_lib.py` ships 8 unit tests
  (PASS); the parity tests carry verbatim copies of the v12 and v14
  pre-migration `classify_stem` and the v15_compare pre-migration
  `forward()` body to assert byte-equivalence on 26 probe stems + 30
  random MLP inputs. Per-script `_migration_evidence.txt` documents
  the 9-point inline-vs-lib structural equivalence. Tracking doc
  `docs/PICKER_LIB_MIGRATION.md` extended with a full DEDUP-C
  addendum + follow-on candidates (`_predict_lib`, Tier-1 #4 zensim
  recipe forks, Tier-2 #9 CodecFamily enum consistency).
- **dedup: migrate 4 ablation tools to `_picker_lib`** (Tier-1 #6,
  `zensim/benchmarks/dedup_VERIFIED_synthesis_2026-05-26.md`).
  `zentrain/tools/{feature_ablation,feature_group_ablation,validate_schema,capacity_sweep}.py`
  replaced their local byte-identical `load_pareto` / `load_features`
  copies with delegations to
  `_picker_lib.load_pareto_raw` / `load_features_raw`. Extended
  `load_features_raw` with `strict: bool = True` kwarg (default
  preserves SystemExit on missing cols; `strict=False` enables the
  silent-drop behavior `capacity_sweep` needs for schema-version
  probes). New `zentrain/tools/test_picker_lib_strict.py` covers all
  5 modes. Per-tool `_migration_evidence.txt` shipped alongside each
  migrated script with summary stats showing BYTE-IDENTICAL output
  before/after migration on the live `zq_pareto_2026-04-29.tsv`
  fixture (1388 cells × 3,497,409 samples × 120 configs × 19 feat
  cols). Tracking doc `docs/PICKER_LIB_MIGRATION.md` lists what
  shipped + 3 forward-pass duplicates deferred to a future chunk
  (need a new `_predict_lib` runtime helper before they can
  migrate).
- **`tools/bake_picker.py` rewritten** to emit a portable
  `BakeRequestJson` and shell out to `zenpredict-bake`. Byte-packing
  (struct.pack, magic constants, i8 quantization, alignment padding)
  all moved to Rust. Drops ~180 lines.
- **`tools/bake_roundtrip_check.py`** runs against the new
  `zenpredict load_baked_model` example, handles all three
  activations (`relu` / `leakyrelu` / `identity`) in the numpy
  reference forward pass.
- **`tools/test_bake_roundtrip.py`** (new) — regression test that
  exercises the full bake → CLI → load → forward chain across
  3 activations × 3 dtypes = 9 combinations on synthetic models.
  All pass with f32 max-abs-diff ≤ 6e-8, f16 ≤ 2.4e-7, i8 ≤ 6e-8.

### Documentation

- **`MIGRATION.md`** — full walkthrough at the repo root: rename
  table, Cargo dep diff, source diffs (argmin / hybrid-heads /
  top-K / reach-rate gate / rescue / bounds / metadata),
  alignment note, layered-picker architecture, timeline.
- **`README.md`** — "Companion crates in this repo" table now lists
  `zenpredict`, `zenpicker`, and `zentrain`.

### Added — zenpicker size-invariance discipline (legacy training-pipeline notes; will ship with next zenanalyze release)

- **Size invariance is a safety property.** The picker is now
  *required* to be near-optimal at every image `(width, height)`, not
  just at the four sample sizes (`tiny / small / medium / large`)
  sampled at training time. This is now structural, not a "be
  thorough" guideline.
- **`tools/train_hybrid.py`: new safety-gate violations.** Two new
  thresholds in `DEFAULT_SAFETY_THRESHOLDS`:
  - `max_per_size_p99_overhead_pct` (default 80) — `PER_SIZE_TAIL`
    fires when any single `size_class`'s p99 overhead exceeds the
    ceiling.
  - `min_train_rows_per_size_zq` (default 50) — `DATA_STARVED_SIZE`
    fires when any `(size_class, target_zq)` training cell has fewer
    rows than the floor. Catches sweep harnesses that silently skip a
    size class for a chunk of the corpus.
- **`safety_report.diagnostics.train_rows_by_size_zq`**: new dict in
  the diagnostics block exposing per-`(size, zq)` training-row counts.
  Forwarded into the bake manifest by `bake_picker.py` (passes through
  the existing `safety_report` plumbing — no bake-tool change needed).
- **`zenpicker/tools/size_invariance_probe.py`** — post-bake
  generalization gate. Resizes a fixture corpus to each of `tiny /
  small / medium / large` and asserts the picker's argmin cell stays
  stable across sizes per `(image, target_zq)`. `--strict` exits 1
  when stability < threshold (default 90 %). Counterpart to the
  in-trainer `PER_SIZE_TAIL` / `DATA_STARVED_SIZE` violations.
- **Documentation updates.** `SAFETY_PLANE.md` gains a "Size
  invariance is a safety property" section; `FOR_NEW_CODECS.md` gains
  Step 1.5 ("sweep at all four size classes") between Steps 1 and 2;
  `tools/README.md` extends the canonical command sequence with the
  size-invariance probe; `README.md` marks the size-invariance gate
  ✅ v0.1; `lib.rs` docstring documents that size invariance is
  enforced at the codec edge, not in the picker runtime.

### Changed — zenpicker

- **`tools/train_hybrid.py`: codec-agnostic `CATEGORICAL_AXES` + `SCALAR_AXES`.**
  The trainer was documented as codec-agnostic but had `(color, sub,
  trellis_on, sa)` and `(chroma_scale, lambda)` hardcoded. New behavior
  reads `CATEGORICAL_AXES` and `SCALAR_AXES` (and optional
  `SCALAR_SENTINELS`, `SCALAR_DISPLAY_RANGES`) from the codec config
  module. zenjpeg metrics reproduce bit-exactly when its config
  declares the prior shape (now done in
  `examples/zenjpeg_picker_config.py`). New consumers like zenwebp
  declare their own (e.g. `["method", "segments"]` ×
  `["sns_strength", "filter_strength", "filter_sharpness"]`) without
  forking the trainer. Manifest gains `categorical_axes`,
  `scalar_axes`, `scalar_sentinels` fields; `lambda_notrellis_sentinel`
  is preserved as a back-compat alias. Closes the gap surfaced when
  wiring zenwebp through FOR_NEW_CODECS.md.

### Added — patch fingerprint cost-efficient sibling + quant-survival signals

- **`PatchFractionFast`** (`patch_fraction_fast`, id 52, experimental).
  Cost-efficient sibling of `PatchFraction`: same sort-and-sweep
  collision-fraction construction, but the per-block fingerprint is a
  64-bit dHash of raw 8×8 luma folded to 32 bits. **~10× cheaper per
  block** than the DCT-based `patch_fraction`. AUC 0.852 (DCT 0.880);
  peak F1 **0.779** (DCT 0.763) on the 219-image labeled corpus.
  Pearson correlation with `patch_fraction`: 0.99 — same content
  signal at lower cost. Pick on cost.
- **`QuantSurvivalY` / `QuantSurvivalUv`** (id 53 / 54, experimental).
  Mean fraction of luma / chroma AC coefficients surviving jpegli-
  default quantization at d=2.0 (q≈75). Approximates per-block JPEG
  file-size cost. Direction is **inverted** vs initial hypothesis on
  this corpus: photos preserve slightly MORE coefficients than screens
  (photo sensor noise gives every block some survivable ACs; true-flat
  screen regions hash to 0% survival). Standalone AUC vs is_screen:
  Y = 0.413 (|−0.5| = 0.087, weak), Uv = 0.336 (|−0.5| = 0.164,
  decent in inverted direction). Both genuinely orthogonal to the
  patch_fraction family (correlation −0.23 to −0.32) — useful as
  inputs to multi-feature classifiers even if standalone AUC is
  modest. See imazen/zenanalyze#1 for the ablation.

### Reserved feature IDs

- **id 51** reserved (was `PatchFractionWht`, removed pre-stabilization).
  WHT-based variant correlated 0.997 with `patch_fraction`, AUC 0.864
  vs DCT's 0.880, ~2.5× cheaper than DCT but ~4× more expensive than
  dHash with no AUC win over dHash. Cut in favor of the cheaper
  `patch_fraction_fast`. ID reserved so future wire-format compat
  isn't broken if a different WHT-shaped feature wants the slot.

### Changed (operating thresholds — superseded by composites removal)

> **All three composite features and `LineArtScore` were removed**
> in the `composites` cargo-feature cull above (variants `TextLikelihood`,
> `ScreenContentLikelihood`, `NaturalLikelihood`, `LineArtScore`).
> The threshold work below is preserved as historical context only —
> the recalibrated composites never shipped to a published patch and
> there is no longer a feature to threshold against. Consumers that
> wanted the scores should consume the raw signals
> (`PatchFraction` for screen content, `EdgeDensity` /
> `LumaHistogramEntropy` for text vs natural) or train a small
> `zenpredict` classifier and ship the `.bin`.

## [zenpredict 0.1.0] - 2026-05-01

First crates.io release of `zenpredict`. The runtime, format, and
public API were described above under `[Unreleased]` (kept there for
narrative continuity with the rest of the workspace); this section
enumerates the prepublish hardening on top of that work.

### Hardened (prepublish audit)

- **Format-parse safety.** `Model::from_bytes` now uses `checked_mul`
  + a typed `PredictError::DimensionOverflow` for every dimension
  multiplication that previously could wrap on i686 / wasm32 (n_inputs
  * 2 for feature_bounds, expected_count * 4 for f32 sections,
  expected_count * 2 for f16). `from_bytes_with_schema` checks the
  header's `schema_hash` BEFORE walking the layer table — adversarial
  bakes with a wrong schema and giant `n_layers` bail in O(1) instead
  of allocating.
- **Scaler /0 guard.** `inference::forward` mirrors sklearn's
  `_handle_zeros_in_scale`: a `scaler_scale[i] == 0.0` (zero-variance
  column) is treated as `1.0`, so the column passes through as
  `(x - mean)` instead of producing NaN/inf. Cost is one branch per
  input dim per predict.
- **argmin contract tightened.** `argmin_masked` /
  `argmin_masked_top_k` / `_with_scorer` / `threshold_mask` now
  **panic on `mask.len() < predictions.len()`** in both debug AND
  release. Short masks used to silently deny high-index cells, which
  hid real bugs. Documented NaN-skip semantics, lowest-index tie-break,
  and the `ScoreTransform::Exp` no_std fallthrough behavior.
- **`scratch buffer` reuse documented.** `Predictor::predict` does
  not zero scratch between calls; every layer's matmul writes biases
  before accumulating, so stale data never leaks. Calling `predict`
  twice with the same features is deterministic.
- **Reserved fields documented.** Header `_pad0` / `reserved[14]` /
  `flags`, LayerEntry `reserved[3]` / `flags` are ignored on read
  (forward-compat) and bakers MUST zero them. `value_type=3..=15` in
  the metadata TLV is reserved for future compressed payloads.

### CI / packaging

- **CI matrix expanded** to build + test zenpredict on
  `ubuntu-latest`, `windows-11-arm`, `macos-15-intel`, `macos-latest`
  with three feature combos (`""`, `"std"`, `"std,bake"`). Cross job
  also runs zenpredict on `i686-unknown-linux-gnu` (32-bit overflow
  guards needed live-fire validation) and `aarch64-unknown-linux-gnu`.
- **`zenpredict/deny.toml`** — cargo-deny configuration enforcing
  permissive licenses on transitive deps (MIT / Apache / BSD / ISC /
  Zlib / Unicode / 0BSD / CC0). First-party AGPL workspace crates
  are exempted via per-name exception. Yanked crates and unknown
  registries / git sources are denied.
- **Dependency versions pinned** to full triplets per CLAUDE.md:
  bytemuck 1.25.0, serde 1.0.228, serde_json 1.0.149, rand 0.9.2.

### Tests

- 91 lib tests (was 80 at original landing), +5 NaN/tie/short-mask
  argmin regressions, +3 schema-early-bail / scaler /0 / from_bytes
  agreement tests.
- 8 integration tests (json_bake), 7 lifecycle tests, 7 doc tests.

### Bake side

- **`tools/bake_picker.py --dtype` default flipped from `f32` to
  `i8`**. Typical bake size: ~30 KB f32 → ~15 KB f16 → ~8 KB i8;
  most consuming binaries (codec wasm, mobile builds) don't want
  > 80 KB of weights. Held-out argmin-acc delta from f32→i8 is < 0.5
  pp on every bake shipped, well inside calibration-noise.
- **`zentrain/examples/zenwebp_picker_config.py`** — reference codec
  config for hybrid-heads training (PR #57 follow-up).
- Docs lead with `--activation leakyrelu` as the fast trainer path
  (10–20× wall-clock vs sklearn-relu default).

## [0.1.0] - 2026-04-28

First public release. Published to crates.io as
[zenanalyze 0.1.0](https://crates.io/crates/zenanalyze/0.1.0); GitHub
release [zenanalyze-v0.1.0](https://github.com/imazen/zenjpeg/releases/tag/zenanalyze-v0.1.0).

### Cargo features

- **default** — stable raw signals (variance, edge density, chroma
  sharpness, DCT energy, alpha, palette, distinct-color bins). Numeric
  drift in 0.1.x bounded by the threshold contract; signatures frozen.
- **`experimental`** — research-stage signals (PatchFraction,
  AqMapMean / AqMapStd, NoiseFloorY / UV, GradientFraction, source-direct
  HDR / wide-gamut / bit-depth tier). Metric definition or scale may
  change in 0.1.x patches.
- **`composites`** — classifier-style scores (TextLikelihood,
  ScreenContentLikelihood, NaturalLikelihood, LineArtScore). Hand-tuned
  weighted combinators of stable raw signals; the *combinator
  coefficients* drift as the corpus calibration matures. The raw signals
  these consume are stable.

### Added (since the rest of this section)

- **`composites` cargo feature** gating `TextLikelihood` /
  `ScreenContentLikelihood` / `NaturalLikelihood` / `LineArtScore`. The
  three likelihood enum variants and `LineArtScore` now require this
  cargo feature. Variants stay defined either way; without the flag
  their `RawAnalysis` fields, `into_results` writes, and SUPPORTED
  entries cfg out together. `compute_derived_likelihoods()` body is
  cfg-gated with a no-op stub when the flag is off.
- **Tier 1 SKIN const-bool axis.** `accumulate_row_simd` was
  `<BT601, FULL>`; now `<BT601, FULL, SKIN>`. Splitting `SkinToneFraction`
  off the `FULL` accumulators frees AVX2 register pressure (joint kernel
  spilled 12 vmovups + 13 vbroadcastss because all accumulators —
  luma stats, Hasler M3, BT.601 chroma matrix, Chai-Ngan thresholds —
  were live at once). Callers can now request just Variance /
  Colourfulness / EdgeSlope or just SkinToneFraction without paying for
  the other half. New `feature::TIER1_FULL_FEATURES` and
  `feature::TIER1_SKIN_FEATURES` sets drive an 8-arm match on
  (BT601, FULL, SKIN). 1 MP Tier 1 Variance only: 3.15 ms → 3.01 ms
  (-4 %).

### Added

- Initial release. Image content analyzers extracted from `zenjpeg::analyze`
  so other zen codecs can share the same oracle-trained feature pipeline.
- `analyze(PixelSlice)` and `analyze_rgb8(&[u8], w, h)` entry points returning
  `AnalyzerOutput`.
- **Alpha analysis** (`alpha_present`, `alpha_used_fraction`, `alpha_bimodal_score`).
  Mirrors zenwebp's classifier alpha-histogram bimodality detector — bypasses
  the RowStream RGB8 conversion and reads the source `PixelSlice` alpha
  channel directly via `PixelFormat`-keyed byte offsets. Supports RGBA8/BGRA8/
  RGBA16/RGBAF32/GrayA8/GrayA16/GrayAF32; premultiplied alpha is treated as
  opaque (`alpha_present = false`) per coefficient's convention. Stride-sampled
  to share the `pixel_budget`.
- **Cross-codec features** added per the prior-art audit (Hasler-Süsstrunk 2003,
  Pech-Pacheco, libwebp `analysis_enc.c`, libjxl modular):
  - `colourfulness` — Hasler-Süsstrunk M3 colourfulness metric
    (σ_rg² + σ_yb² and μ_rg + μ_yb in opponent space). Drives JXL VarDCT
    chroma quant scale, GIF palette size, JPEG chroma subsampling.
  - `laplacian_variance` — variance of discrete 5-tap Laplacian over
    sampled luma. Classical Pech-Pacheco blur/sharpness axis. Drives JXL
    noise synthesis, AVIF film-grain, JPEG trellis effort.
  - `variance_spread` — `(max − min) / (max + 1)` of per-block luma
    variance, free piggyback on the existing tier-1 SIMD block-stats
    kernel. Captures spatial heterogeneity. Drives JPEG AQ, WebP SNS,
    AVIF cdef strength.
  - `dct_compressibility_y` — **libwebp `GetAlpha` exact algorithm** now:
    per-block 64-bin histogram of `|AC|/16`, α = `256 * last_non_zero / max_count`,
    averaged across sampled blocks. Folded into tier-3's existing DCT pass.
  - `dct_compressibility_uv` — **real chroma DCT pass** now: extends the
    block-extract loop to compute Cb/Cr per pixel (BT.601 integer-quantized,
    matching the luma scale), runs the same separable 1D-DCT + transpose,
    computes per-block α, takes `max(α_cb, α_cr)` per block. Reuses
    `dct1d_8` and `dct2d_8` so it's still LLVM-autovec-friendly. **Histogram
    bin divisor = 8 for chroma vs 16 for luma** because chroma DCT
    coefficients run ~half luma's; finer binning lifts chroma α from p50≈1
    into the same dynamic range as luma α (p50≈5).
  - `palette_density` — `distinct_color_bins / min(pixel_count, 32 768)`,
    a **scale-aware** fraction of populated 5-bit-per-channel bin space.
    Avoids the absolute-count saturation that makes raw `distinct_color_bins`
    drift with image resolution. Real-corpus discrimination: photos p50 ≈
    0.06–0.09, screen content p50 ≈ 0.009 — clean ~7× separation.
  - `distinct_color_bins_chao1` — **Chao1 estimator** (Chao 1984) of the
    true full-image distinct-bin count, derived from singletons and
    doubletons in the budget-sampled histogram. Reduces sampling error
    on multi-megapixel images at default budget: corpus convergence
    study (139 images, 1-50% sampling rates) shows raw count p50 error
    27%/13%/4% at 25%/50%/100% sampling vs Chao1 p50 error 12%/4%/0% —
    **2-3× improvement**. At full sampling, Chao1 = raw count.
    Implementation: 32 KB per-bin u8 saturating-counter array tracked
    alongside the existing presence-bitset, no extra row fetches.
  - `patch_fraction` — **real perceptual-hash patch detection** now:
    each sampled block produces a 32-bit DCT signature from the lowest
    16 zigzag-positioned AC coefficients (sign bit + above-threshold
    bit per coefficient). Sort-and-sweep across the small sampled set
    (≤256 by default) gives the fraction of blocks whose signature
    matches at least one other block. Real perceptual matching, ~10 µs
    overhead total.

  Implementation notes: colourfulness and Laplacian fold into tier-1's
  per-row SIMD pass (4 + 3 new f64 accumulators). The Laplacian
  precomputes BT.601 luma into 3 row-scratch buffers in a single linear
  pass before the 5-tap stencil — avoids computing luma 5× per pixel.
  variance_spread piggybacks on the existing tier-1 block-stats kernel.
  dct_compressibility_y reuses tier-3's already-extracted DCT
  coefficients. Net cost: +1.2 ms on a 4 MP image versus the pre-feature
  baseline.
- `analyze_with(slice, &AnalyzerConfig)` and `analyze_rgb8_with(...)` entry
  points accepting an explicit budget config. Mirrors the
  `coefficient::analysis::feature_extract::ExtractConfig` surface so callers
  migrating from coefficient see the same shape.
- `AnalyzerConfig` (`#[non_exhaustive]`) with `pixel_budget` (default
  500_000, the trained value) and `hf_max_blocks` (default 256, the trained
  value). `AnalyzerConfig::full()` disables sampling for reference scans.
- `AnalyzerOutput` is now `#[non_exhaustive]` so future tier additions
  (HDR luminance histogram, Oklab chroma stats, etc.) can land without a
  0.x-major bump.
- Pixel-format coverage tests across the descriptor matrix every zen* codec
  uses at its encoder boundary: RGB8/RGBA8/BGRA8, RGB16/RGBA16, RGBF32/RGBAF32,
  GRAY8/GRAY16/GRAYF32 — all sRGB and linear transfer paths exercised through
  `RowConverter`.
- CI now runs `cargo test -p zenanalyze` on every Test platform (ubuntu,
  ubuntu-arm, macos, macos-intel, windows, windows-arm), `cross test` on
  i686, and `cargo build` on wasm32-wasip1 (scalar + SIMD128).
- Sanity tests across image-size regimes (`tiny_*`, `medium_*`, `large_*`):
  defends well-formedness invariants (geometry, range bounds on every
  feature) at 1×1, 2×2, 3×3, 7×7, 8×8, 8×16, 16×8, 256×256, 512×256,
  2048×2048. Includes a determinism test (same input → bit-identical
  output) and a timing tripwire on 2048×2048 default-budget analyze
  (must complete in <1 s — flags accidentally O(N²) regressions or
  budget-plumbing breakage).

### Fixed (breaking — feature numerics shift)

The 0.1.x line is explicitly *not* a frozen contract; downstream
consumers that compile-in fitted models (oracle decision trees,
selectors) must pin to a specific zenanalyze patch version and
re-validate / retrain when bumping. The fixes below all change Tier 2
or Tier 3 feature outputs.

- **Tier 2 Cb/Cr asymmetry repaired.** `rgb_to_ycbcr_q` no longer
  halves Cb/Cr when `cr < 0`. Previously, gradient energies for
  cool/green-dominant edges were systematically half those of
  warm/red-dominant edges of equal magnitude. `cb_peak_sharpness`
  and `cr_peak_sharpness` may now be up to 2× higher on average for
  images whose dominant color edges fall in the `cr < 0` half-plane.
- **Tier 2 odd-width edge-column drop fixed.** `span = (width − 2) / 2`
  → `(width − 1) / 2`. Pre-fix, odd widths (3, 5, 7, …) systematically
  dropped the rightmost triplet column from horizontal chroma
  sampling. Most affected: tiny images and any image whose right
  edge holds the dominant chroma transition.
- **Tier 2 trailing-fragment drop fixed.** Trailing partial fragments
  are now flushed if they have any rows (`> 0`), not only if they
  exceed 16 triplet-rows (`> 16`). Pre-fix, **any image with
  `height ≤ 32`** silently emitted zero for every Tier 2 field, and
  taller images undersampled the bottom by up to ~32 pixel rows.
- **Tier 3 high-frequency split changed from raster `k ≥ 16` to
  zigzag `k ≥ 16`.** Previously the metric used JPEG raster order,
  which puts `(u=4, v=0)` ("highest horizontal frequency, zero
  vertical") on the *low* side and `(u=0, v=2)` ("low horizontal,
  low-mid vertical") on the *high* side — biasing toward vertical
  detail. The new zigzag split matches JPEG's natural "drop high AC
  first" scan order and is symmetric in horizontal/vertical detail.
- **Threshold contract relaxed during 0.1.x.** `lib.rs` doc no longer
  calls the contract "frozen". It now states the contract is
  iterating and downstream consumers must pin patch versions.

### Documentation

- Rewrote the misleading "the codegen pass can emit `if features.<name>`"
  claim in `AnalyzerOutput` doc. There is no codegen today: zenjpeg's
  `encode::adaptive::infer_bucket` hand-distills the oracle into
  thresholds. Doc now says so explicitly.

### Downstream impact

- `zenjpeg::encode::adaptive::infer_bucket` carries hand-derived
  cutoffs against the *old* analyzer outputs (`cb_peak_sharpness > 5.0`,
  `> 8.0`; `high_freq_energy_ratio > 0.30`). These are flagged
  `CALIBRATION-PENDING` in source — neither bucket choice is
  catastrophic (PhotoDetailed and PhotoNatural both ship sensible
  configs), but a corpus sweep should tighten the boundary before the
  next adaptive-quality recalibration pass.
- coefficient continues to vendor its own `evalchroma_ext.rs` copy.
  When it migrates to depend on zenanalyze, it picks up these fixes
  automatically.

### BREAKING — opaque feature-set API is now the only API

Legacy `AnalyzerOutput` / `AnalyzerConfig` / `analyze` / `analyze_with`
/ `analyze_rgb8` / `analyze_rgb8_with` are deleted from the public
surface. The only public entries are:

- `analyze_features(slice, &AnalysisQuery) -> Result<AnalysisResults, _>`
- `analyze_features_rgb8(rgb, w, h, &AnalysisQuery) -> AnalysisResults`

All public types are opaque (no `pub` fields anywhere on
[`feature::AnalysisQuery`] / [`feature::AnalysisResults`] /
[`feature::ImageGeometry`]). Sampling budgets are crate invariants;
the `#[doc(hidden)]` `__internal_with_overrides` backdoor exists for
oracle re-extraction tests but is not public-stable.

SIMD tier signatures changed from `&mut AnalyzerOutput` to
`&mut feature::RawAnalysis`. The dense flat record is now
`pub(crate)` and macro-generated alongside the rest of the feature
table — adding a feature is a single row at `features_table!`.

Side-effect-free property guaranteed: requesting feature *F* alone
produces the same numeric value as requesting *{F, …}*. Verified by
the `requesting_more_features_does_not_change_existing_values` test,
which runs every supported feature alone and against
`FeatureSet::SUPPORTED` and asserts bit-equality.

`compute_derived_likelihoods` is const-bool gated on `<T3, PAL>`
axes — likelihoods whose dependencies didn't run are left at default
and dropped by `into_results`. Dispatch axes use precomputed
[`feature::T3_NEEDED_BY`] / [`feature::PAL_NEEDED_BY`] supersets so
asking for a derived feature gates the right tier on. Layered defense:
even if dispatch is wrong, the gate prevents garbage; even if the
gate were bypassed, `into_results` only emits requested features.
**Caller never sees garbage — only `Some(real_value)` or `None`.**

### Opaque feature-set API (initial draft)

New public types (in module `feature`, draft — not yet promoted to
the crate root):

- `AnalysisFeature` — `#[non_exhaustive] #[repr(u16)]` enum with
  sequential discriminants `0..30`. Discriminants are **immutable
  once shipped**; retired variants keep their slot. `name()` is the
  only public accessor (matches the legacy `AnalyzerOutput` field
  names for JSON-sidecar continuity); `id` / `from_u16` /
  `is_active` are `pub(crate)`.
- `FeatureValue` — `#[non_exhaustive]` `Copy` enum (`F32` / `U32` /
  `Bool`) with type-checked `as_*` accessors and a lossless
  `to_f32()` coercion.
- `FeatureSet` — opaque `[u64; 4]` bitset, full `const fn` set math
  (`union` / `intersect` / `difference` / `intersects` / `contains`
  / `contains_all` / `is_empty` / `len`). The only "all features"
  entry point is `FeatureSet::SUPPORTED` (which intentionally may
  shrink with future cargo-feature gating); there is no `all()`.
- `AnalysisQuery` — opaque request handle. **Only public knob is
  the feature set** — sampling budgets are crate invariants
  calibrated against shipped oracle / threshold tables, exposed
  only via a `#[doc(hidden)]` `__internal_with_overrides` backdoor
  for tests / oracle re-extraction.
- `ImageGeometry` — opaque, `width()` / `height()` / `pixels()` /
  `megapixels()` / `aspect_ratio()`.
- `AnalysisResults` — opaque container; sparse
  `Vec<(AnalysisFeature, FeatureValue)>` storage sized to the
  requested set, no over-allocation. Public API is
  `get(feature) -> Option<FeatureValue>`, `get_f32` convenience,
  `requested()`, `geometry()`, `Debug`.

New entry points (additive — legacy `analyze` / `analyze_with` /
`AnalyzerOutput` / `AnalyzerConfig` retained for now):

- `analyze_features(slice, &AnalysisQuery) -> Result<AnalysisResults, _>`
- `analyze_features_rgb8(rgb, w, h, &AnalysisQuery) -> AnalysisResults`

Single-source-of-truth `features_table!` macro: one invocation in
`feature.rs` generates the `AnalysisFeature` enum, its
`id`/`from_u16`/`is_active`/`name` impls, the `pub(crate)` dense
`RawAnalysis` SIMD-target struct, the `RawAnalysis::into_results`
sparse-translator, `FeatureSet::SUPPORTED`, and
`From<&AnalyzerOutput> for RawAnalysis` — all in lockstep. Adding a
feature is one row at the table.

`analyze_features` dispatches via four `const bool` axes
(`PAL`/`T2`/`T3`/`ALPHA`). Each axis becomes straight-line
const-eval inside the monomorphized `analyze_specialized` body —
unrequested tiers are dead-code, no runtime branch, no tier-stats
computation. Sixteen monomorphizations cover all combinations.
Tier 1 is always-on (cheap, almost every caller wants something
from it). Measured at 8 MP, default target-cpu, runtime archmage
dispatch:

| Query | Time | ms/MP | vs legacy |
|-------|-----:|------:|----------:|
| Legacy (all features always) | 14.10 ms | 1.68 | 1.00× |
| **`Variance` only** | **3.35 ms** | **0.40** | **4.2×** |
| `DistinctColorBins` only | 6.55 ms | 0.78 | 2.2× |
| `DctCompressibilityY` only | 7.46 ms | 0.89 | 1.9× |
| `FeatureSet::SUPPORTED` (all) | 12.77 ms | 1.52 | 1.10× |

`AnalyzerConfig::pixel_budget` and `hf_max_blocks` demoted from
`pub` to `pub(crate)`. The legacy struct is now `Default`-only from
outside the crate; arbitrary budget overrides were silently
producing features that drifted from oracle-trained thresholds.

### Default — `hf_max_blocks` back to 1024 (accurate DCT features)

The cross-block f32x8 DCT cut Tier 3's per-block cost ~8-15× vs the
prior scalar separable DCT, so the convergence-elbow setting (1024
blocks, 4-6 % p50 error on DCT-energy features) now costs only ~+1 ms
at 8 MP over the 256-block sloppy default (11-16 % p50 error). The
earlier session reverted the default to 256 *because* of the scalar
DCT's perf cliff at 1024 (~+3 ms); with SIMD that pressure is gone,
and accurate features are unconditionally the right default.

| `hf_max_blocks` | DCT-energy p50 err | `patch_fraction` p50 err | 8 MP cost |
|---:|---:|---:|---:|
| 256 (old default) | 11-16 % | ~100 % | 0.95 ms |
| **1024 (new default)** | **4-6 %** | ~57 % | **1.95 ms** |
| 4096 | converged | structural limit | ~4 ms |

`patch_fraction` is still sample-limited at any block cap below
dense-scan and stays at 57 % p50 error at 1024 — acceptable for
content classification when combined with the other DCT features;
bump to 4096+ via `AnalyzerConfig::hf_max_blocks` if that single
feature dominates a downstream decision.

Total 8 MP runtime moves 9.40 → 11.38 ms (1.36 ms/MP) under the
accurate default. Non-Tier-3 work is still 1.08 ms/MP — the Tier 3
DCT pass at 1024 blocks accounts for the entire delta.

### Performance — palette flag-array + chunked autoversion

Replaced the 4 KB `[u64; 512]` presence bitset with a 32 KB `[u8; 32_768]`
flag array indexed by the 15-bit RGB-bin id. Each pixel does one
unconditional `flags[idx] = 1` byte store instead of the bitset's
read-modify-write `bits[i>>6] |= 1<<(i&63)` chain. Wrapped the entire
scan-and-count in a single `#[autoversion(v4x, v4, v3, neon, scalar)]`
function — one runtime dispatch per `scan_palette` call covering the
row loop, chunked-by-24-byte index compute, all the byte stores, and
the final `iter().sum()` reduction together.

The chunk pattern is a fixed-size `[u8; 24]` view with 8 unrolled
index computes per chunk. That fixed-size proof + the lack of
inter-iteration dependencies lets the v3/v4 autovectorizer issue the
shifts and ORs as a SIMD batch and emit the 8 byte stores together.
The 32 KB-byte reduction at the end SIMD-sums on the same v4 / v4x
path.

Standalone palette-only bench (4096×2048, 50-iter median):

| variant | photo input | saturated input | ratio |
|---------|-------------|-----------------|-------|
| bitset RMW (scalar) | 6.05 ms | 5.65 ms | 1.00× |
| bitset SIMD index | 6.08 ms | 5.69 ms | 1.00× *(no win — RMW dominates)* |
| flag array (scalar) | 4.12 ms | 4.82 ms | **1.47× / 1.17×** |
| flag array SIMD index | 4.59 ms | 5.20 ms | 1.32× / 1.09× *(slower than scalar)* |

Integrated zenanalyze 8 MP RGB8 (Ryzen 9 7950X, default target-cpu,
runtime archmage dispatch):

- Before this change: 12.13 ms (1.45 ms/MP)
- After flag array, no autoversion: 10.80 ms (1.29 ms/MP)
- After autoversion + chunks-of-24: **9.40 ms (1.12 ms/MP)**

Tier 3 contributes ~0.95 ms; the non-Tier-3 work runs at exactly
1.00 ms/MP. We're now at the pre-stated 1 ms/MP target for all
non-DCT analyzer work, and within ~12 % overall. **`-C target-cpu=
native` is now 10.86 ms — *slower* than the default-target build at
9.40 ms** because autoversion specializes the palette path to v4x
while letting the rest of the binary keep its smaller code-cache
footprint at v3. Confirmed bench, not measurement noise.

Three findings from this round, validated by bench:

- **SIMD index-compute is *slower* than scalar with the flag array.**
  An earlier magetypes `u32x8` shift+OR path that fed 8 stores per
  chunk ran ~10–15 % slower than the plain scalar loop. Once the
  bitset RMW dependency was gone, LLVM's autovec on the scalar path
  was already near-optimal — the deinterleave to arrays + vector
  load + store back round-trip costs more than just letting the
  autovectorizer see the linear pattern.
- **`#[autoversion]` per-row dispatch regressed.** Putting autoversion
  on a per-row helper paid the dispatch cost `height` times and went
  *slower* than plain scalar (10.80 → 12.72 ms at 8 MP). Wrapping the
  whole row+count loop reverses that — one dispatch amortizes over
  the entire scan and inside the v4x boundary the autovec is real.
- **`chunks_exact(3)` is too narrow for LLVM.** Switching to
  `chunks_exact(24)` with a `[u8; 24]` fixed-size view + 8 unrolled
  pixel-index computes was the unlock that let the autovectorizer
  see structure. Without that the bare 3-byte loop body looked too
  small to vectorize even under v4x.

The 32 KB working set is the only real cost: 8× larger than the
bitset, but still fits in L1D on every modern x86-64 / ARM core. One
`Box<[u8; 32_768]>` allocation per call, no per-row heap traffic.

### Performance — Tier 3 DCT + palette SIMD round

Tier 3's `dct2d_8` rewritten as a magetypes f32x8 kernel — three planes
batched per `incant!` call so dispatch cost amortizes 3× and the eight
column-of-D vectors stay hot in YMM registers. Each plane is now
`Y_row[v] = Σ_n splat(X[v][n]) * d_col[n]` (8 fmas per row) for the row
pass and `Z_row[v] = Σ_w splat(D[v][w]) * Y_row[w]` for the column pass —
no transpose, no horizontal reduction, no scalar dot products. ~128 fmas
per plane vs ~1920 scalar ops in the old separable-scalar version.

Palette tier moved from a per-pixel scalar loop to an `incant!`-per-row
magetypes u32x8 kernel that computes eight 15-bit
`((r>>3)<<10)|((g>>3)<<5)|(b>>3)` indices in parallel via lane-wise
shifts and ORs, then does eight scalar bitset ORs (the bitset-OR half
stays scalar — random scatter into a 4 KB table doesn't vectorize).

Measured on a Ryzen 9 7950X (release build, default target-cpu —
runtime archmage dispatch, no `-C target-cpu=native`):

| Image | Pre-DCT/palette | Post | Speedup | ms/MP |
|-------|-----------------|------|---------|-------|
| 1024×1024 | 4.49 ms | 4.45 ms | 1.01× | 4.24 |
| 2048×2048 | 7.93 ms | 7.79 ms | 1.02× | 1.86 |
| 4096×2048 | 12.67 ms | 12.13 ms | 1.04× | **1.45** |

Tier 3 alone dropped from ~1.0 ms to ~0.95 ms at 8 MP — small absolute
movement because Tier 3 was already well-bounded by the 256-block cap.
The DCT cleanup is mostly preparation for raising `hf_max_blocks` in a
future revision; at 1024 blocks the kernel cost would otherwise quadruple.

Palette improvement was modest (~5–8 %) because the bitset OR — eight
random 64-bit scatters per chunk — dominates over the index
computation. The SIMD index pipeline does help, but the OR latency is
the structural floor on this tier.

To reach the 1 ms/MP target, the remaining levers from the prior
analysis still apply: rayon parallelism across tiers, or a smarter
palette algorithm that batches the bitset writes (sort-and-sweep, or a
larger flag array with a final pop-count). With `-C target-cpu=native`
the same 8 MP run hits 1.33 ms/MP; that's the LLVM autovec ceiling
without further algorithmic work.

### Performance — full magetypes SIMD pass

Measured on a Ryzen 9 7950X (release build). Adds explicit
`#[magetypes(define(f32x8), v4, v3, neon, wasm128, scalar)]`-driven
SIMD on Tier 1's `accumulate_row` and Laplacian passes; reverts
`hf_max_blocks` back to 256 (1024 didn't fix `patch_fraction`'s
structural sample-sensitivity, just made it ~57 % vs ~100 %); drops
Chao1's redundant 32 KB counter array (raw count IS truth at full
scan).

| Image | Original | Final | Speedup | ms/MP |
|-------|----------|-------|---------|-------|
| 512×512 | 3.31 ms | 2.07 ms | **1.6×** | 7.9 |
| 1024×1024 | 6.82 ms | 4.46 ms | **1.5×** | 4.3 |
| 2048×2048 | 14.1 ms | 7.82 ms | **1.8×** | 1.9 |
| 4096×2048 | 25.3 ms | 12.6 ms | **2.0×** | **1.50** |

**2× faster overall** at 4 MP+ vs the original. ms/MP improves
super-linearly because per-image fixed overheads (alpha scan
allocations, `RowStream` setup) amortize across more pixels.

To reach the 1 ms/MP target, the remaining levers are all bigger:
- **Tier 3 cross-block DCT** (8 blocks per f32x8 batch): est. 3-4 ms
  savings at 4 MP+. Multi-day rewrite.
- **Rayon parallelism** across tiers: est. 2× via multi-core.
  Architectural change.
- **Skip palette full-pass for big images** (use Chao1 + budget at
  >2 MP): saves 4-5 ms but reintroduces palette sampling error.

The full-pass palette tier (~5 ms at 4 MP+) and the bumped block cap
(~3 ms) replace the earlier budget-sampled implementations whose corpus
convergence study showed **never-converging** behaviour for palette
features and 11-16 % p50 error on Tier 3 features. The new pipeline is
slower than the mid-stage 7.93 ms but produces correct outputs:
- exact `distinct_color_bins` and `palette_density` (was 27 % p50 error)
- DCT energy features at 4-6 % p50 error (was 11-16 %)
- usable `patch_fraction` (was 100 % p50 error at 256 blocks)

Tier-by-tier:

- **Tier 2 stride sampling (`pixel_budget` plumbing).** Same
  `compute_stripe_step` pattern Tier 1 uses, now applied to Tier 2.
  Caps Tier 2 at ~0.5 ms (with SIMD) regardless of image size. At
  4096×2048, Tier 2 went from 17.4 ms → 0.48 ms (36×). Pass
  `usize::MAX` as `pixel_budget` to disable.
- **Tier 2 magetypes f32x8 SIMD inner loop.** Replaced the scalar
  every-other-column triplet loop with explicit f32x8 vectorization
  via `#[magetypes(define(f32x8), v4, v3, neon, wasm128, scalar)]`.
  Processes 8 column triplets per iter, deinterleaves each row once
  into per-channel f32 scratch (10 pixels for row0, 8 each for
  row1/row2), then takes overlapping `f32x8::load` slices for the
  a/b/c triplet positions. Periodic reduce to f64 every 32 iters
  bounds precision loss. **2× over scalar** at every size; 4096×2048
  full scan dropped 16.5 ms → 8.5 ms. Also processes every column
  triplet (was every other) — same data, denser sampling, no extra
  cost.
- **Tier 3 fast DCT.** Replaced the per-iteration `.cos()` calls in
  the naive 8×8 DCT with a precomputed `DCT_COEF[8][8]` constant
  matrix and a clean `dct1d_8` matrix-vector helper. LLVM
  auto-vectorizes the 8-element inner products into AVX2 mul-add
  chains. Tier 3 dropped 9-10× at small images and 1.4× at 4 MP+
  (where the entropy-histogram pass dominates over DCT).

- **Tier 1 magetypes f32x8 block-stats kernel.** The 8×8 block stats
  loop (luma uniformity + per-channel flat-color detection) was fully
  scalar. Replaced with a `#[magetypes(define(f32x8), v4, v3, neon,
  wasm128, scalar)]` kernel that processes one block-row (8 pixels)
  per iter using lane-wise `min` / `max` / `mul_add` accumulators
  reduced to scalar at end-of-block. ~10-15% on Tier 1.

Tier 1's `accumulate_row` (luma/chroma/edges) is already
`#[archmage::autoversion]`-vectorized and dominates the remaining ~3.6
ms. Further wins require switching the seven f64 accumulators to
f32x8 with periodic reductions — non-trivial precision work, filed as
follow-up. The color-bins update (gather-bound histogram) is the
other significant remaining cost; SIMD-ing the index calculation
without a scatter primitive is also follow-up.

### Tests

- 5 new regression tests lock the FIXED behavior:
  `tier2_cb_cr_no_longer_asymmetric_under_cr_sign_flip`,
  `tier2_odd_width_5_includes_right_edge_triplet`,
  `tier2_small_height_no_longer_silently_zeroes`,
  `tier2_bottom_edge_partial_fragment_is_counted`,
  `tier3_zigzag_split_is_symmetric_in_horiz_vs_vert_detail`.
  Any regression that re-introduces one of the four bugs fails the
  matching test.
- Tier 1: stripe-sampled variance, edge density, chroma complexity,
  uniformity, flat-color blocks, 5-bit palette bins. `archmage::autoversion`
  on the inner row scan (v3 / NEON / WASM128 / scalar).
- Tier 2: per-channel per-axis chroma sharpness (`cb_horiz`/`cb_vert`/`cb_peak`
  and `cr_*`). Three-row sliding-window port of evalchroma 1.0.3
  `image_sharpness` with fragment-based normalization.
- Tier 3: 32-bin luma histogram entropy, naive 8×8 DCT high-freq energy ratio
  (capped at 256 sampled blocks), derived text/screen/natural likelihoods.
- `RowStream`: pulls RGB8 rows on demand from any `zenpixels::PixelSlice`,
  zero-copy on RGB8/RGB8_SRGB inputs and one-row scratch on every other
  format via `zenpixels-convert::RowConverter`.
