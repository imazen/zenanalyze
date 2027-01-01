//! Public API surface: a stable, opaque, set-composable feature
//! interface that lets multiple codecs share one analysis pass.
//!
//! **Stability contract: there is no 0.2.x.** Every change in 0.1.x
//! is additive — new variants on `#[non_exhaustive]` enums, new
//! parallel functions, never a signature change to a shipped item.
//! See `CLAUDE.md`.
//!
//! Stability contract:
//! - [`AnalysisFeature`] discriminants are **immutable once shipped**.
//!   A retired variant keeps its `u16` slot forever; new variants get
//!   the next sequential number. Never reuse a number — that would
//!   silently break callers persisting [`FeatureSet`] bits to disk or
//!   wire.
//! - [`FeatureSet`] storage is opaque. Future versions may grow the
//!   backing bitset; the public ops are `const fn` set math.
//! - [`FeatureValue`] is `#[non_exhaustive]` — future structured
//!   feature types (small histograms, vectors) can land via additional
//!   variants without a major bump.
//!
//! Composition pattern:
//! ```ignore
//! // Each codec exposes the features it cares about.
//! const JPEG_FEATURES: FeatureSet = FeatureSet::new()
//!     .with(AnalysisFeature::Variance)
//!     .with(AnalysisFeature::EdgeDensity)
//!     .with(AnalysisFeature::DctCompressibilityY);
//! const WEBP_FEATURES: FeatureSet = FeatureSet::new()
//!     .with(AnalysisFeature::Variance)
//!     .with(AnalysisFeature::AlphaPresent)
//!     .with(AnalysisFeature::AlphaBimodalScore);
//!
//! // Orchestrator unions and runs once.
//! let needed = JPEG_FEATURES.union(WEBP_FEATURES);
//! // analyze(slice, &AnalysisQuery::new(needed)) → AnalysisResults …
//! ```
//!
//! Design note — typed-feature path (deferred):
//!
//! A separate sealed-trait `Feature` + `IsActive` system was
//! prototyped alongside this enum, with one zero-sized struct per
//! feature (`pub struct Variance(_)`). It would let callers write
//! `results.get_typed::<Variance>() -> Option<f32>` (no runtime
//! variant match) and would make `FeatureSet::just_typed::<F>()`
//! refuse to compile when `F` is a retired feature. Deferred to a
//! later round so we can settle the dynamic surface first; the macro
//! that generates the witnesses is straightforward when the enum
//! variants are stable. **Action item before adding it:** decide
//! whether the 30 extra public type names are worth the compile-time
//! gating, or whether `#[deprecated]` warnings on the enum variant +
//! `None` at runtime is enough.

/// Single-source-of-truth macro: generates the [`AnalysisFeature`]
/// enum, its `id` / `from_u16` / `is_active` / `name` impls, the
/// internal [`RawAnalysis`] dense struct that the SIMD tiers write
/// into, the `RawAnalysis::into_results` translator, and the
/// [`FeatureSet::SUPPORTED`] preset — all in lockstep so adding a
/// feature is a one-line edit at the invocation site.
///
/// Per-feature row syntax:
/// `$(#[$attr:meta])* $Variant = $id : $type => $field`
/// The `$field` ident is the snake_case name (also used for
/// `AnalysisFeature::name`'s string return via `stringify!`).
macro_rules! features_table {
    (
        $(
            $(#[$variant_attr:meta])*
            $(@decl[$($decl_attr:meta),* $(,)?])?
            $variant:ident = $id:literal : $ty:ty => $field:ident
        ),* $(,)?
    ) => {
        /// Stable identifier for every feature zenanalyze can compute.
        ///
        /// Discriminants are explicit sequential `u16` values that
        /// **must never change** once shipped. Adding a feature uses
        /// the next free number; retiring a feature keeps its number
        /// reserved (the variant stays for ABI stability). Persisted
        /// [`FeatureSet`]s round-trip through major versions correctly.
        ///
        /// `#[non_exhaustive]` so adding variants is not a breaking
        /// change; callers must use a `_` arm in any `match`.
        #[non_exhaustive]
        #[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
        #[repr(u16)]
        pub enum AnalysisFeature {
            $(
                $(#[$variant_attr])*
                $($(#[$decl_attr])*)?
                $variant = $id,
            )*
            // Future features take the next free sequential id (30, 31, …).
        }

        impl AnalysisFeature {
            /// The feature's stable `u16` discriminant — the wire
            /// format. Sequential since 0, immutable once shipped.
            /// Retired ids stay reserved (their variant is removed
            /// from the enum but the number is never recycled). New
            /// variants take the next free number.
            ///
            /// Sidecars / Python fitters / JSON dumps that key
            /// features by stable id should read this.
            #[inline]
            pub const fn id(self) -> u16 {
                self as u16
            }

            /// Inverse of [`Self::id`]. Returns `None` for unknown
            /// numbers — including ids whose variants are retired
            /// or gated behind a cargo feature that isn't enabled
            /// in this build. Sidecars deserializing a wire-format
            /// id must accept the `None` arm gracefully (older /
            /// newer / cfg-disabled builds).
            #[inline]
            #[allow(unused_doc_comments, deprecated)]
            pub const fn from_u16(n: u16) -> Option<Self> {
                // `unused_doc_comments` allow: variants in the
                // table carry `///` docstrings that the macro forwards
                // here so that `#[cfg(...)]` attrs stay in lockstep;
                // doc comments don't render on match arms but are
                // valid syntax there.
                match n {
                    $(
                        $(#[$variant_attr])*
                        $id => Some(Self::$variant),
                    )*
                    _ => None,
                }
            }

            /// Run-time check: is this feature *currently* computable
            /// in this build? Crate-internal — public callers learn
            /// "feature is missing" by getting `None` from
            /// [`AnalysisResults::get`].
            #[inline]
            pub(crate) const fn is_active(self) -> bool {
                // Today every variant in this build is active. The
                // experimental cargo feature gates whole variants out
                // at compile time, so a variant existing implies it's
                // active. Variant-level deprecation that keeps the
                // variant in the enum but marks it inactive would
                // wire its arm here.
                match self {
                    _ => true,
                }
            }

            /// Stable, machine-readable name (snake_case). Matches
            /// the internal field names so JSON sidecars and downstream
            /// Python fitters keep working. Generated from the field-name
            /// token via `stringify!`.
            #[allow(unused_doc_comments, deprecated)]
            pub const fn name(self) -> &'static str {
                match self {
                    $(
                        $(#[$variant_attr])*
                        Self::$variant => stringify!($field),
                    )*
                }
            }

            /// Inverse of [`name`](Self::name): resolve a snake_case feature
            /// name to its variant. This is the bridge a codec uses to map a
            /// baked model's feature-column names onto this build's features
            /// without hardcoding ids or re-implementing the lookup (which
            /// every codec currently does). An optional `feat_` prefix is
            /// accepted (training columns are written `feat_<name>`). Returns
            /// `None` for an unknown, retired, or not-compiled-in (cfg-gated
            /// off) name — the caller falls back to its heuristic.
            #[allow(unused_doc_comments, deprecated)]
            pub fn from_name(name: &str) -> Option<Self> {
                let name = match name.strip_prefix("feat_") {
                    Some(rest) => rest,
                    None => name,
                };
                $(
                    $(#[$variant_attr])*
                    if name == stringify!($field) {
                        return Some(Self::$variant);
                    }
                )*
                None
            }
        }

        impl FeatureSet {
            /// The set of [`AnalysisFeature`]s this build can compute.
            ///
            /// Built by walking the `features_table!` rows in order;
            /// per-row `#[cfg(feature = "...")]` propagates here, so
            /// disabling a cargo feature shrinks `SUPPORTED`
            /// automatically. Always intersect a caller's wish-list
            /// against `FeatureSet::SUPPORTED` before passing to
            /// [`AnalysisQuery`] — asking for an unsupported feature
            /// isn't an error, just yields `None` from
            /// [`AnalysisResults::get`].
            ///
            /// Use this rather than enumerating every variant by hand.
            /// It's the only "all features" entry point in the public
            /// API; there is intentionally no `FeatureSet::all()`
            /// because production callers should request only what
            /// they need.
            #[allow(unused_doc_comments, unused_mut, unused_assignments, deprecated)]
            pub const SUPPORTED: Self = {
                // Const block with `let mut` so individual `with`
                // calls can be cfg-gated. The chain form
                // `Self::new().with(X).with(Y)` doesn't allow
                // attributes on individual method calls; this form
                // does. Per-row doc comments forward here too — they
                // don't render on a block expression but are valid
                // syntax. `unused_mut` covers the
                // `experimental`-fully-disabled build where every
                // gated arm vanishes.
                let mut s = Self::new();
                $(
                    $(#[$variant_attr])*
                    {
                        s = s.with(AnalysisFeature::$variant);
                    }
                )*
                s
            };
        }

        /// Dense flat record the SIMD tiers write to with zero
        /// overhead. Each SIMD inner loop already produces a single
        /// `f32`/`u32`/`bool` per feature; storing those into named
        /// struct fields is one mov per feature and lets LLVM keep
        /// accumulators in registers across the loop boundary.
        ///
        /// `pub(crate)` only — never crosses the public API.
        /// Translated once at the end of `analyze_features` into the
        /// sparse [`AnalysisResults`] based on the caller's requested
        /// [`FeatureSet`] (only requested features are copied).
        /// Default = zero / `false` for every field. Cfg-gated rows in
        /// the table become cfg-gated fields here.
        ///
        /// Generated from the [`features_table!`] invocation in
        /// lockstep with [`AnalysisFeature`] and
        /// [`FeatureSet::SUPPORTED`].
        #[derive(Default, Debug, Clone, Copy)]
        pub(crate) struct RawAnalysis {
            $(
                $(#[$variant_attr])*
                pub $field: $ty,
            )*
        }

        impl RawAnalysis {
            /// Translate this dense struct into the sparse public
            /// results, copying **only** the features the caller
            /// asked for. Iteration is in id order, so
            /// [`AnalysisResults`]' insertion-sort hits the
            /// append-at-end fast path on every call. Cfg-gated rows
            /// drop out of the copy list when their feature is
            /// disabled.
            #[allow(unused_doc_comments, deprecated)]
            pub(crate) fn into_results(
                self,
                requested: FeatureSet,
                geometry: ImageGeometry,
                source_format: zenpixels::PixelFormat,
                source_planar_layout: Option<zenpixels::PlanarLayout>,
            ) -> AnalysisResults {
                let mut r = AnalysisResults::new(
                    requested,
                    geometry,
                    source_format,
                    source_planar_layout,
                );
                $(
                    $(#[$variant_attr])*
                    #[allow(deprecated)]
                    {
                        if requested.contains(AnalysisFeature::$variant) {
                            r.set(AnalysisFeature::$variant, self.$field);
                        }
                    }
                )*
                r
            }
        }

    };
}

// ---------------------- Single source of truth -----------------------
// Editing this table updates the AnalysisFeature enum, the
// `id`/`from_u16`/`is_active`/`name` impls, the RawAnalysis dense
// record, the `into_results` translator, and FeatureSet::SUPPORTED —
// all in lockstep. Per-row format:
//   /// docstring
//   Variant = id : type => raw_field_name,
//
// The Rust `$ty` and the snake-case field name double as the
// AnalysisResults value type and the `name()` string. Adding a
// feature here is the only edit needed inside feature.rs.

features_table! {
    // ---------------- Tier 1: sparse stripe scan (pixel_budget) ------
    /// `f32`. Luma variance on the BT.601 [0, 255] scale.
    Variance = 0 : f32 => variance,
    /// `f32`. Fraction of sampled interior pixels with `|∇L| > 20`.
    EdgeDensity = 1 : f32 => edge_density,
    /// `f32`. `√(Var(Cb) + Var(Cr))` over sampled pixels.
    ChromaComplexity = 2 : f32 => chroma_complexity,
    /// `f32`. Mean `|∇Cb|` over horizontally-paired sampled pixels.
    CbSharpness = 3 : f32 => cb_sharpness,
    /// `f32`. Mean `|∇Cr|` over horizontally-paired sampled pixels.
    CrSharpness = 4 : f32 => cr_sharpness,
    /// `f32`. Fraction of 8×8 blocks with luma variance < 25.
    Uniformity = 5 : f32 => uniformity,
    /// `f32`. Fraction of 8×8 blocks with R, G, B ranges all ≤ 4.
    FlatColorBlockRatio = 6 : f32 => flat_color_block_ratio,
    /// `f32`. Hasler-Süsstrunk M3 colourfulness.
    Colourfulness = 7 : f32 => colourfulness,
    /// `f32`. Variance of the 5-tap Laplacian over sampled luma.
    LaplacianVariance = 8 : f32 => laplacian_variance,
    /// `f32`. `log10(1 + max_var / max(1, mean_var))` over 8×8 blocks.
    VarianceSpread = 9 : f32 => variance_spread,

    // ---------------- Palette: always full-scan ----------------------
    /// `u32`. Distinct 5-bit-per-channel RGB bins observed in
    /// `[0, 32_768]` (the bin storage caps at 32³ = 32 768 cells, one
    /// per L1D way). **This under-counts the true 8-bit distinct
    /// colour count whenever two 8-bit colours fold into the same
    /// 5-bit cell.** Bias is always toward undercounting, never over.
    ///
    /// Quantitative collision rate (uniformly-distributed colours):
    /// - true count 256 → expected bins ≈ 253 (~1 % undercount)
    /// - true count 1 024 → ≈ 1 009 (~1.5 %)
    /// - true count 4 096 → ≈ 3 611 (~12 %)
    /// - true count 8 192 → ≈ 7 308 (~11 %)
    /// - true count > 32 768 → saturates at 32 768
    ///
    /// Consequence for downstream features:
    /// - [`Self::PaletteFitsIn256`] can return `true` for sources with
    ///   257–~300 true 8-bit colours when collisions pull the binned
    ///   count back under 257. Encoders that try indexed mode based
    ///   on this signal would fail to fit the actual colour set and
    ///   fall back to truecolor — correctness preserved, one wasted
    ///   attempt per false positive.
    /// - [`Self::PaletteLog2Size`] (which buckets `ceil(log2)` of this
    ///   value) tends to land in the same bucket as the true count
    ///   except at exact-power-of-2 boundaries, where the undercount
    ///   can shift one bucket smaller.
    ///
    /// 5-bit was chosen so the 32 KB flag array fits in one L1D way;
    /// 6-bit (256 KB) would cache-thrash the entire scan. The
    /// accuracy tradeoff was paid intentionally.
    DistinctColorBins = 10 : u32 => distinct_color_bins,
    // id 11 reserved (was `DistinctColorBinsChao1`, removed pre-0.1.0).
    // Today's full-pass scan made the Chao1 correction term degenerate
    // — it always returned the same value as `DistinctColorBins`, with
    // no path to diverge until a budget-sampled palette variant is
    // implemented. Keeping a permanently-equal field invited callers
    // to write `if chao1 > distinct` checks that would silently break
    // when the divergence-producing path lands. The id is reserved so
    // the future budget-sampled variant can re-introduce the variant
    // at the same number for FeatureSet wire-format compatibility.
    /// `f32`. `DistinctColorBins / min(pixel_count, 32 768)`.
    ///
    /// **Deprecated 2026-05-02.** Tier 0 cross-codec analysis showed
    /// perfect-Jaccard clustering with [`Self::DistinctColorBins`] on
    /// 3 of 4 codecs (zenjpeg / zenavif / zenjxl) at ρ=1.0000 —
    /// algebraically `density = distinct / min(pixels, 32 768)` is
    /// a corpus-bound rescaling of the count when image sizes are
    /// roughly uniform (the 4th codec, zenwebp, also clustered them
    /// near ρ=1.0). Tier 3 multi-seed LOO retrain (5 seeds, zenwebp)
    /// showed mean ΔAC = +0.78 ± 7.62 pp with `distinct_color_bins`
    /// already in the base — within noise; no measurable signal
    /// beyond what the count alone provides.
    ///
    /// Migrate consumers to one or both of:
    /// - [`Self::DistinctColorBins`] for the raw count, or
    /// - [`Self::PaletteLog2Size`] for the discrete-bucket version
    ///   matching codec palette modes (PNG-1/2/4/8, GIF BPP,
    ///   JXL Modular palette tiers).
    ///
    /// Still computed and emitted in 0.1.x; new picker configs
    /// should drop from `KEEP_FEATURES`. Stable id 12 stays
    /// reserved when the variant is eventually retired.
    #[cfg(feature = "experimental")]
    @decl[deprecated(
        since = "0.1.0",
        note = "use DistinctColorBins (raw count) or PaletteLog2Size (discrete BPP); \
                density is corpus-bound redundant per cross-codec Tier 0 + multi-seed LOO. \
                See benchmarks/feature_groups_cross_codec_2026-05-02.md."
    )]
    PaletteDensity = 12 : f32 => palette_density,

    // ---------------- Tier 2: per-channel per-axis chroma ------------
    /// `f32`. Cb horizontal second-difference chroma energy ÷ 1e5.
    ///
    /// Together with [`Self::CbVertSharpness`], [`Self::CrHorizSharpness`],
    /// and [`Self::CrVertSharpness`], this is the SIMD, symmetry-repaired
    /// (no `Cr < 0` damping), resolution-normalized chroma-sharpness signal
    /// derived from `evalchroma`'s 3×3 gradient kernel. Pair with
    /// [`AnalysisQuery::with_matte`] for alpha-bearing inputs; callers can
    /// derive directional subsampling directly from the horizontal mean
    /// `0.5 * (cb_h + cr_h)` and vertical mean `0.5 * (cb_v + cr_v)` (or
    /// pass a 5-feature `zenanalyze-api` offer to a codec router such as
    /// `zenjpeg::encoder::ChromaSubsampling::from_offer`).
    CbHorizSharpness = 13 : f32 => cb_horiz_sharpness,
    /// `f32`. Cb vertical gradient energy / 1e5.
    CbVertSharpness = 14 : f32 => cb_vert_sharpness,
    /// `f32`. Cb peak gradient magnitude. Calibrated so natural
    /// photographic content lands `< 100`; saturated synthetic
    /// inputs (alternating-channel chroma stripes) can reach
    /// `~666`. Renormalising onto a stable `[0, 100]` ceiling is a
    /// follow-up calibration task — until then, code that wants
    /// "is this peak unusually high?" should compare against a
    /// content-class-appropriate threshold rather than clamping.
    CbPeakSharpness = 15 : f32 => cb_peak_sharpness,
    /// `f32`. Cr horizontal gradient energy / 1e5.
    CrHorizSharpness = 16 : f32 => cr_horiz_sharpness,
    /// `f32`. Cr vertical gradient energy / 1e5.
    CrVertSharpness = 17 : f32 => cr_vert_sharpness,
    /// `f32`. Cr peak gradient magnitude. Same calibration story as
    /// [`Self::CbPeakSharpness`] — natural photographs `< 100`,
    /// saturated synthetic content up to `~666`.
    CrPeakSharpness = 18 : f32 => cr_peak_sharpness,

    // ---------------- Tier 3: DCT energy + entropy -------------------
    /// `f32`. `Σ AC[k≥16] / Σ AC[k∈1..16]` over sampled 8×8 luma blocks.
    HighFreqEnergyRatio = 19 : f32 => high_freq_energy_ratio,
    /// `f32`. Shannon entropy of a 32-bin luma histogram, in bits.
    LumaHistogramEntropy = 20 : f32 => luma_histogram_entropy,
    /// `f32`. Mean libwebp α on sampled luma 8×8 DCT blocks. Higher
    /// = harder to compress (more spread AC, fewer near-zero coefs).
    /// **Range:** theoretical `[0, ~8064]` from `256 * last_non_zero
    /// / max_count`; on real photo corpora the median sits at ~16,
    /// p90 at ~30. Downstream calibration must NOT clamp / normalise
    /// against 255 (earlier docs were wrong about that).
    DctCompressibilityY = 21 : f32 => dct_compressibility_y,
    /// `f32`. Same shape on chroma DCT blocks, `max(α_cb, α_cr)` per
    /// block. Same `[0, ~8064]` theoretical range; chroma values run
    /// lower in practice (median ~5 on photos). Scale matches
    /// [`Self::DctCompressibilityY`].
    DctCompressibilityUV = 22 : f32 => dct_compressibility_uv,
    /// `f32`. Fraction `[0, 1]` of sampled blocks matching another.
    /// Strongest single photo-vs-screen-content discriminator on
    /// real corpora.
    ///
    /// **Empirical AUC = 0.880** for screen-vs-photo on a 219-image
    /// labeled corpus (cid22 + clic2025 + gb82 + gb82-sc + imageflow
    /// + kadid10k + qoi-benchmark) — higher than the now-retired
    /// `ScreenContentLikelihood` composite (AUC 0.83) was. Photos:
    /// p50 = 0.002, p90 = 0.037. Screens: p50 = 0.726, p90 = 0.906.
    /// **Recommended operating threshold: `patch_fraction >= 0.27`**
    /// (F1 = 0.769, P = 0.91, R = 0.67) for screen-like classification.
    ///
    /// Originally validated on a smaller 50-photo / 10-screen pilot
    /// corpus where the default-budget classifier scored ROC-AUC =
    /// 0.978 (vs 0.980 at dense scan) and Spearman ρ between
    /// default and dense = 0.887. The 219-image labeled-corpus AUC
    /// is lower because that corpus includes screen-like
    /// illustrations and edge-case "uniform photos" that genuinely
    /// sit closer to the boundary; the rank order remains correct
    /// and the 1024-block default budget is fit for codec dispatch
    /// as shipped.
    ///
    /// Bumping `hf_max_blocks` to 4096+ tightens absolute error
    /// further but doesn't materially improve the classifier — see
    /// `docs/calibration-corpus-2026-04-27.md` for the full
    /// per-class distribution and AUC ranking.
    ///
    /// Promoted to the default surface 2026-06-13 — consumed by
    /// zenjpeg's screen-content heuristic (`encode/adaptive.rs`) and
    /// the zenwebp picker.
    PatchFraction = 23 : f32 => patch_fraction,

    // ---------------- Alpha (always full-scan when present) ----------
    /// `bool`. True iff the source has straight (unassociated) alpha.
    AlphaPresent = 24 : bool => alpha_present,
    /// `f32`. Fraction of sampled pixels with alpha < 255.
    AlphaUsedFraction = 25 : f32 => alpha_used_fraction,
    /// `f32`. Bimodal-ness of the alpha histogram, `[0, 0.5]`.
    AlphaBimodalScore = 26 : f32 => alpha_bimodal_score,

    // ---------------- Derived likelihoods ----------------------------

    // ---------------- Quick-path palette signals --------------------
    /// `bool`. Source fits in 256 distinct 5-bit-per-channel RGB
    /// bins — an indexed-mode codec can represent it without further
    /// colour quantization at this resolution. Drives the binary
    /// "encode as indexed?" decision when the caller doesn't care
    /// about palette size. Computed via an early-exit scan that bails
    /// at the 257th distinct bin (~half-image walk on truecolor, full
    /// walk on indexed-class content).
    ///
    /// **Bin-storage bias.** Inherits the under-count bias documented
    /// on [`Self::DistinctColorBins`]: this can return `true` for
    /// sources with 257–~300 true 8-bit colours when 5-bit-cell
    /// collisions pull the binned count back under 257. An encoder
    /// consuming this would attempt indexed mode and fall back to
    /// truecolor on the failed fit — correct, but slightly wasteful.
    /// Callers who can't tolerate the false-positive rate should
    /// run their own exact-8-bit pass on the borderline cases.
    PaletteFitsIn256 = 31 : bool => palette_fits_in_256,

    // ---------------- Depth tier (source-direct HDR / bit-depth) -----
    /// `f32`. Peak luminance over sampled pixels in nits. Computed
    /// against source samples directly (no `RowConverter` tonemap),
    /// honoring the descriptor's transfer function. SDR sources hit
    /// ~80 nits; PQ ~10 000; HLG ~1 000.
    #[cfg(feature = "hdr")]
    PeakLuminanceNits = 32 : f32 => peak_luminance_nits,
    /// `f32`. 99th-percentile luminance in nits (robust against single
    /// hot pixels).
    #[cfg(feature = "hdr")]
    P99LuminanceNits = 33 : f32 => p99_luminance_nits,
    /// `f32`. HDR headroom in stops: `log2(peak_nits / 80)`. SDR ⇒ 0;
    /// 1 000-nit HLG ⇒ ~3.6; 10 000-nit PQ ⇒ ~6.97.
    #[cfg(feature = "hdr")]
    HdrHeadroomStops = 34 : f32 => hdr_headroom_stops,
    /// `f32`. Fraction `[0, 1]` of sampled pixels above 100 nits.
    #[cfg(feature = "hdr")]
    HdrPixelFraction = 35 : f32 => hdr_pixel_fraction,
    /// `f32`. Largest single-channel linear value across sampled
    /// pixels. `> 1.0` ⇒ source carries above-sRGB values that would
    /// clip if narrowed to sRGB primaries.
    #[cfg(feature = "hdr")]
    WideGamutPeak = 36 : f32 => wide_gamut_peak,
    /// `f32`. Fraction `[0, 1]` of sampled pixels with at least one
    /// channel above 1.0 in linear light.
    #[cfg(feature = "hdr")]
    WideGamutFraction = 37 : f32 => wide_gamut_fraction,
    /// `u32`. Effective bit depth: smallest power-of-2 quantization
    /// grid the sampled values populate. `{8, 10, 12, 14, 16, 32}`.
    /// For u8 sources always 8; u8-promoted u16 detected as 8 via the
    /// low-byte distinct-count probe.
    #[cfg(feature = "hdr")]
    EffectiveBitDepth = 38 : u32 => effective_bit_depth,
    /// `bool`. `true` iff peak luminance well exceeds the SDR threshold
    /// AND the source transfer function can carry HDR
    /// (`Pq` / `Hlg` / `Linear`). Catches the hard case the standard
    /// tiers miss: PQ-encoded content whose tonemapped rendition looks
    /// like SDR but whose source carries far more dynamic range.
    #[cfg(feature = "hdr")]
    HdrPresent = 39 : bool => hdr_present,
    /// `f32`. Fraction `[0, 1]` of sampled pixels whose linear-RGB,
    /// projected from the source primaries into BT.709 / sRGB, has
    /// every channel within `[-ε, 1 + ε]`. **Descriptor-gap signal:**
    /// `1.0` ⇒ the source declares wider primaries (P3 / Rec.2020 /
    /// AdobeRGB) but its pixels actually live in the sRGB sub-gamut,
    /// so codecs can encode it with sRGB primaries and save bits on
    /// the colour-metadata + drop the gamut-extended encoder modes.
    /// For sRGB-declared sources this is trivially `1.0`. Threshold
    /// of `≥ 0.99` is a reasonable "downcast safe" cutoff.
    #[cfg(feature = "hdr")]
    GamutCoverageSrgb = 46 : f32 => gamut_coverage_srgb,
    /// `f32`. Same shape, projecting into Display P3. **Descriptor-
    /// gap signal:** for a Rec.2020-declared source, `1.0` here means
    /// the content is encodable in P3 (smaller container than
    /// Rec.2020). Useful as a middle tier when the image isn't sRGB-
    /// safe but doesn't actually use the full Rec.2020 gamut either.
    #[cfg(feature = "hdr")]
    GamutCoverageP3 = 47 : f32 => gamut_coverage_p3,
    // -- Highlight descriptors (the "separate" half of clip-and-separate) -------
    // Computed over the super-white highlight mask (pixels above the SDR
    // threshold). With the content tiers clipped at diffuse white
    // (`AnalysisQuery::with_diffuse_white_clip`), these carry the HDR extension
    // signal as a small, bounded, additive group — measured to recover the
    // content-feature extension at median R²≈0.95, far better-conditioned for a
    // picker than entangling the extension into every content feature. All `0`
    // for SDR (no highlights). Ids 212–217 (the dense-percentile branch reserves
    // 122–211).
    /// `f32`. Mean luminance (nits) of the super-white highlight pixels. `0` for SDR.
    #[cfg(feature = "hdr")]
    HighlightLumaMean = 212 : f32 => highlight_luma_mean,
    /// `f32`. Std-dev of highlight luminance (nits) — how spread the highlight
    /// brightness is.
    #[cfg(feature = "hdr")]
    HighlightLumaStd = 213 : f32 => highlight_luma_std,
    /// `f32`. Mean linear saturation `(max−min)/max` of the highlight pixels — how
    /// colourful the highlights are. Recovers chroma-sensitive content features the
    /// luma-only descriptors miss.
    #[cfg(feature = "hdr")]
    HighlightChromaMean = 214 : f32 => highlight_chroma_mean,
    /// `f32`. Std-dev of highlight saturation.
    #[cfg(feature = "hdr")]
    HighlightChromaStd = 215 : f32 => highlight_chroma_std,
    /// `f32`. Strong-edge density within the highlight region: adjacent-sample
    /// relative-luma jumps `> 10 %` (horizontal + vertical), per highlight pixel.
    /// Recovers the texture / laplacian-variance extension.
    #[cfg(feature = "hdr")]
    HighlightEdgeCount = 216 : f32 => highlight_edge_count,
    /// `f32`. Fraction `[0, 1]` of highlight edges that are horizontal,
    /// `H / (H + V)`. `0.5` ≈ isotropic; the directional signal that recovers the
    /// chroma-sharpness family (`cb/cr_horiz/vert_sharpness`). `0` for no highlights.
    #[cfg(feature = "hdr")]
    HighlightOrientationRatio = 217 : f32 => highlight_orientation_ratio,
    /// `f32`. Fraction `[0, 1]` of sampled luma 8×8 blocks where
    /// ≥ 90 % of AC energy lives in the lowest-zigzag positions —
    /// **smooth-content / gradient signal**. Drives JXL
    /// `with_force_strategy` (DCT16 / DCT32 selection — large
    /// transforms pay off when most energy is in the lowest
    /// frequencies) and zenrav1e deblock-strength scaling. Distinct
    /// from `high_freq_energy_ratio` (global mean): this is per-
    /// block-thresholded, robust to a few high-detail blocks dragging
    /// the mean.
    GradientFraction = 48 : f32 => gradient_fraction,

    // ---------------- Tier 1 piggyback: cheap secondary signals -----
    /// `f32`. Fraction `[0, 1]` of sampled pixels whose
    /// `max(|R-G|, |G-B|, |R-B|) ≤ 4`. ≥ 0.99 ⇒ effectively grayscale.
    /// Drives zenjpeg `ColorMode::Grayscale`, png/avif/jxl single-
    /// channel encode paths.
    GrayscaleScore = 40 : f32 => grayscale_score,

    // ---------------- Tier 3 piggyback: AQ-map signals --------------
    /// `f32`. Mean of `log10(1 + Σ AC²)` over sampled luma 8×8 blocks.
    /// Image-average busyness signal; AQ orchestrators read this for
    /// the global "how textured is the image" baseline.
    AqMapMean = 41 : f32 => aq_map_mean,
    /// `f32`. Standard deviation of the same per-block log-AC-energy.
    /// Drives zenjpeg hybrid trellis lambda scaling, webp
    /// segments+sns_strength, avif vaq_strength — high std ⇒
    /// heterogeneous content where AQ pays off.
    AqMapStd = 42 : f32 => aq_map_std,
    /// `f32`. Robust luma noise floor estimate, normalized to
    /// `[0, 1]`. 10th percentile of √(low-AC-energy / 15) across
    /// sampled luma 8×8 blocks ÷ 32. Drives zenjpeg `pre_blur`,
    /// jxl `noise/denoise`, webp `sns_strength`.
    NoiseFloorY = 43 : f32 => noise_floor_y,
    /// `f32`. Same on chroma — `max(p10_cb, p10_cr)`. Drives chroma-
    /// channel denoise scheduling.
    NoiseFloorUV = 44 : f32 => noise_floor_uv,

    /// `f32`. Fraction `[0, 1]` of sampled pixels in the canonical
    /// chrominance-only skin-tone region. The chroma gates are
    /// **invariant to skin pigmentation** (Cb / Cr quantify hue, not
    /// brightness), so the same thresholds work across light, medium,
    /// and dark skin. Luma covers a wide range to span every tone:
    ///
    /// - `Y  ∈ [40,  240]` — spans deep shadow on dark skin to bright
    ///   highlight on light skin without rejecting either end
    /// - `Cb ∈ [77,  127]` — Chai & Ngan (1999) chrominance bound
    /// - `Cr ∈ [133, 173]` — Chai & Ngan (1999) chrominance bound
    ///
    /// Computed per-pixel in Tier 1 alongside the existing grayscale
    /// counter, reusing the BT.601 fixed-point YCbCr conversion. Zero
    /// added allocations; ~2 ns/pixel on a 7950X.
    ///
    /// **One-direction signal.** Non-zero fraction is strong evidence
    /// of a natural photograph (humans, animals, food). Zero fraction
    /// is **not** evidence against a photograph — landscapes,
    /// architecture, and macro shots without skin tones all score
    /// zero. Use as a positive-only confirmation, never as a negative
    /// classifier.
    ///
    /// **Why YCbCr instead of CIELAB.** CIELAB skin classifiers
    /// (Garcia & Tziritas 1999) outperform YCbCr by ~2 percentage
    /// points on standard skin-detection benchmarks but cost a
    /// non-linear sRGB → XYZ → LAB conversion per pixel. The Chai-Ngan
    /// YCbCr classifier is within ~5 % of LAB at zero extra
    /// arithmetic — already paid for by `chroma_complexity`,
    /// `cb_sharpness`, and the BT.601 luma the analyzer needs anyway.
    ///
    /// **Empirical ranges** (from a 219-image labeled corpus —
    /// `docs/calibration-corpus-2026-04-27.md`):
    ///
    /// - `photo_natural`:   p10 = 0.009, p50 = 0.130, p90 = 0.543
    /// - `photo_portrait`:  p10 = 0.047, p50 = 0.241, p90 = 0.541 — 94 % > 1 %
    /// - `photo_detailed`:  p10 = 0.021, p50 = 0.300, p90 = 0.470
    /// - `screen_document`: p10 = 0.000, p50 = 0.006, p90 = 0.077
    /// - `screen_ui`:       p10 = 0.000, p50 = 0.027, p90 = 0.127
    /// - `illustration`:    p10 = 0.001, p50 = 0.081, p90 = 0.323
    ///
    /// AUC = `0.799` for photo-vs-other classification — comparable
    /// to the now-retired `NaturalLikelihood` composite (0.814).
    ///
    /// **Operating threshold:** `skin_tone_fraction >= 0.05` gives
    /// `P = 0.89, R = 0.76, F1 = 0.82` for photo classification.
    /// Lower thresholds (`> 0`) maximize recall (`F1 = 0.882`).
    ///
    /// References: Chai & Ngan, "Face segmentation using skin-color
    /// map in videophone applications", IEEE TCSVT 1999;
    /// Vezhnevets et al., "A Survey on Pixel-Based Skin Color
    /// Detection Techniques", Graphicon 2003.
    SkinToneFraction = 49 : f32 => skin_tone_fraction,

    /// `f32`. Standard deviation of luma gradient magnitudes across
    /// pixels that crossed the [`Self::EdgeDensity`] threshold
    /// (`|∇L|² > 400`, i.e. `|∇L| > 20`). Range `[0, ~150]` on the
    /// 0–255 luma scale.
    ///
    /// Tier 1 piggyback: the same SIMD edge sweep that produces
    /// `edge_density` accumulates `Σ g` and `Σ g²` over the threshold-
    /// crossing subset. Stddev is computed at row close from those
    /// running sums. Returns `0.0` if zero edges crossed (smooth
    /// image or below-threshold-only gradients).
    ///
    /// **Physical signal.** Natural photographs have edges anti-
    /// aliased by lens MTF + sensor pixel pitch — gradient magnitudes
    /// cluster tightly around the optical cutoff (typical stddev
    /// ~`8–18` on 0–255 luma). Digital artwork has either no edges
    /// (smooth gradients), single-pixel edges (line art — flagged by
    /// the now-retired `LineArtScore` composite), or **bimodal** gradients
    /// from variable-pressure brushwork or stylization (typical
    /// stddev `> 25`). JPEG-roundtripped artwork's blocking artifacts
    /// also widen this stddev relative to a pristine PNG photograph.
    ///
    /// **Empirical ranges** (from a 219-image labeled corpus —
    /// `docs/calibration-corpus-2026-04-27.md`):
    ///
    /// - `photo_natural`:   p10 = 15.9, p50 = 24.2, p90 = 31.8
    /// - `photo_portrait`:  p10 = 15.3, p50 = 20.7, p90 = 27.0
    /// - `photo_detailed`:  p10 = 18.2, p50 = 23.1, p90 = 32.0
    /// - `illustration`:    p10 = 12.9, p50 = 20.9, p90 = 26.7
    /// - `screen_document`: p10 = 42.0, p50 = 55.3, p90 = 57.5
    /// - `screen_ui`:       p10 = 31.6, p50 = 42.1, p90 = 54.4
    ///
    /// AUC = `0.843` for screen-vs-photo classification (high values →
    /// screen content). The strongest single screen-content signal
    /// after [`Self::PatchFraction`].
    ///
    /// **Operating thresholds:**
    /// - `edge_slope_stdev > 35` ⇒ very likely screen / chart / UI
    /// - `15 ≤ edge_slope_stdev ≤ 32` ⇒ photographic-edge distribution
    /// - `< 15` with low [`Self::EdgeDensity`] ⇒ smooth content
    ///   (illustrations or low-detail photos overlap here, ~13–27)
    ///
    /// Tracks the issue #123 proposal `EdgeSlopeStdev`.
    EdgeSlopeStdev = 50 : f32 => edge_slope_stdev,

    // ---------------- Tier 3 patch-fingerprint experiments ----------
    // id 51 reserved (was `PatchFractionWht`, removed pre-stabilization
    // because dHash dominated it on cost without AUC loss; ablation
    // results in imazen/zenanalyze#1).
    /// `f32`. Cost-efficient sibling of
    /// [`Self::PatchFraction`]: same sort-and-sweep collision-fraction
    /// construction, but the per-block fingerprint is the 64-bit dHash
    /// of raw 8×8 luma (`bit[i*8+j] = pixels[i][j+1] > pixels[i][j]`)
    /// folded to 32 bits via XOR of high/low halves. Pure pixel
    /// comparisons — **~10× cheaper per block** than the DCT-based
    /// `patch_fraction`. Brightness-invariant; captures gradient
    /// direction and edge layout.
    ///
    /// **Validated AUC** on the 219-image labeled corpus (vs is_screen):
    /// 0.852 (DCT version: 0.880). **Peak F1: 0.779** at threshold ≥ 0.40
    /// (DCT version: 0.763 at ≥ 0.40 — `patch_fraction_fast` wins).
    /// Pearson correlation with `patch_fraction`: 0.99 — same content
    /// signal, different cost / noise-floor profile. See zenanalyze#1
    /// for the full ablation.
    PatchFractionFast = 52 : f32 => patch_fraction_fast,

    // ---------------- Tier 3 quant-survival compressibility ---------
    /// `f32`. Mean fraction of luma AC coefficients
    /// (zigzag 1..63) that survive jpegli-default quantization at
    /// distance 2.0 (q=75 area). Approximates per-block JPEG file-size
    /// cost. Photos: ~0.10–0.25; UI / text edges: ~0.30–0.50; flat
    /// regions: ~0.0. Drives codec dispatch decisions about whether
    /// JPEG-style quantization will preserve content (high survival ⇒
    /// JPEG keeps the detail) vs other codecs.
    QuantSurvivalY = 53 : f32 => quant_survival_y,
    /// `f32`. Same for chroma — `max(survival_cb,
    /// survival_cr)` per block, mean across blocks. Useful for
    /// separating low-chroma photos (clear sky) from high-chroma
    /// screens (UI accent colors).
    QuantSurvivalUv = 54 : f32 => quant_survival_uv,

    // ---------------- Strict-equality grayscale classifier ----------
    /// `bool`. **True iff every pixel in the image has `R == G == B`**
    /// (no tolerance). Distinct from [`Self::GrayscaleScore`] which
    /// surfaces a 4-unit-tolerance fraction; this is the binary signal
    /// codec selectors use to decide whether to encode without chroma
    /// planes (YUV400 JPEG / monochrome JXL / single-plane WebP).
    ///
    /// Computed as a row-by-row OR-reduction
    /// of `(r ^ g) | (g ^ b)` with **early exit** on the first
    /// non-gray row. Typical photo: bails on row 1, ~6 µs at 4 MP.
    /// Truly grayscale 4 MP image: walks every row, ~3-5 ms. Mean
    /// across a mixed corpus: < 100 µs at any size.
    ///
    /// Independent of the palette tier — does not require
    /// [`Self::GrayscaleScore`] / [`Self::DistinctColorBins`] to be
    /// requested. Set both if you want both the binary classifier and
    /// the tolerance fraction.
    IsGrayscale = 55 : bool => is_grayscale,

    // ---------------- Dimension features ----------------------------
    // Pure descriptor math — no per-pixel work. Computed once per
    // call from `(width, height, descriptor)`. Always-on, no cargo
    // feature gate. Issue #42.
    /// `u32`. Total pixel count `w * h`. Saturates at `u32::MAX` for
    /// images larger than ~4.29 gigapixels (rare; we don't support
    /// images that big elsewhere).
    PixelCount = 56 : u32 => pixel_count,
    /// `f32`. `ln(w * h)`, natural log. Restored 2026-05-02 after
    /// the initial cull (`e9cd04d0`) was reconsidered: the cull was
    /// motivated by Spearman 1.0 with `PixelCount`, but rank-equality
    /// is only redundant for an infinitely-expressive learner. Our
    /// production picker MLPs are tiny (3 layers × 128 units, ~11k
    /// params split across 24 output heads ≈ 450 params/head) and
    /// cannot recover `ln(x)` from `x`. The two columns give the
    /// model different numerical handles: `PixelCount` saturates
    /// attention at large images; `LogPixels` keeps resolution at
    /// small ones. The +0.596 Δpp permutation finding on this
    /// feature in the 2026-05-02 zenjpeg ablation is the model
    /// reporting that it uses both columns, not measurement noise.
    /// Tier 0 correlation surfaces redundancy *candidates* — for
    /// algebraic transforms, the gate is Tier 3 LOO retrain.
    LogPixels = 57 : f32 => log_pixels,
    /// `f32`. Uncompressed bitmap byte count: `w * h * channels *
    /// bytes_per_sample`, cast to f32. Restored 2026-05-02 after LOO
    /// retrain: even though it's `3·pixel_count` for fixed-channel
    /// rgb8 sources, the LOO-paired retrain on the zenwebp pareto
    /// sweep showed the strongest single-feature signal in the entire
    /// experiment — adding it dropped student mean overhead from
    /// 2.83% → 1.93% (ΔOH +0.90pp) and lifted argmin accuracy from
    /// 43.4% → 52.0% (ΔAC −8.6pp). Same class of error as the
    /// `LogPixels` cull: tiny picker MLPs (450 params/head) use
    /// numerically-rescaled handles even when one is a constant
    /// multiple of another. f32 is exact for values ≤ 2²⁴ ≈ 16 MB;
    /// larger images lose ~ULP-level precision but stay correct in
    /// log space (≤ 1 ULP drift in log10) — fine for ML features.
    BitmapBytes = 60 : f32 => bitmap_bytes,
    /// `u32`. `min(w, h)`. Catches strips and thumbnails directly —
    /// a 1024×1 image and a 32×32 image have very different
    /// per-pixel codec costs but the same `PixelCount`.
    MinDim = 58 : u32 => min_dim,
    /// `u32`. `max(w, h)`. Pairs with `MinDim` for shape-aware
    /// reasoning.
    MaxDim = 59 : u32 => max_dim,
    /// `f32`. `min(w, h) / max(w, h)` ∈ `(0, 1]`. Square = `1.0`,
    /// extreme strip → 0. Bounded and smooth — well-conditioned for
    /// MLPs and tree models alike.
    AspectMinOverMax = 61 : f32 => aspect_min_over_max,
    /// `f32`. `|ln(w / h)|` ∈ `[0, ∞)`. Square = `0`, larger =
    /// more extreme. Symmetric (no sign ambiguity between landscape
    /// and portrait) and unbounded above.
    ///
    /// **Deprecated 2026-05-02.** The 2026-05-02 cross-codec
    /// dendrogram analysis (zenwebp + zenjxl) showed perfect-Jaccard
    /// clustering with [`Self::AspectMinOverMax`] at ρ≥0.95 on both
    /// codecs (cluster #001 in both feature_groups TSVs). The two
    /// features carry the same aspect-ratio signal: one bounded in
    /// `(0, 1]`, the other unbounded above. Tiny picker MLPs have
    /// no way to use both without redundancy. Migrate consumers to
    /// `AspectMinOverMax` (numerically better-conditioned for
    /// gradient-based training and well-defined at the
    /// `min == max == 1` square boundary).
    ///
    /// Still computed and emitted; new picker configs should drop
    /// from `KEEP_FEATURES`. The id (62) stays reserved when the
    /// variant is eventually retired in a future cull pass.
    @decl[deprecated(
        since = "0.1.0",
        note = "use AspectMinOverMax — same signal, bounded `[0, 1]`; \
                see benchmarks/feature_groups_cross_codec_2026-05-02.md"
    )]
    LogAspectAbs = 62 : f32 => log_aspect_abs,
    /// `f32`. Fraction of padding pixels needed to round the
    /// image up to a complete 8×8 grid. `0.0` for images whose
    /// dimensions are both multiples of 8; positive otherwise. The
    /// codec's per-block overhead (DCT, prediction, signaling)
    /// applies to padded blocks too — this captures that "wasted"
    /// fraction. Hits JPEG 8×8 DCT and WebP/AVIF 8×8 partitions.
    BlockMisalignment8 = 63 : f32 => block_misalignment_8,
    /// `f32`. Same as `BlockMisalignment8` but for 32×32 blocks.
    /// Hits JXL DCT32 and AV1 32×32 partitions.
    BlockMisalignment32 = 65 : f32 => block_misalignment_32,
    /// `u32`. Number of color channels in the source descriptor:
    /// 1 (grayscale), 3 (RGB), or 4 (RGBA). Pure descriptor lookup.
    ChannelCount = 67 : u32 => channel_count,

    // ---------------- AqMap percentiles -----------------------------
    // [`Self::AqMapMean`] / [`Self::AqMapStd`] already buffer
    // per-block AC energy in `block_acs`. These percentiles sort the
    // same buffer and read at the listed quantile, in log10 space
    // matching `aq_map_mean`. Free incremental compute. Issue #42 →
    // distributional features analysis 2026-04-30.
    /// `f32`. log10 AC energy at the 50th percentile (median) over
    /// 8×8 blocks. See [`Self::AqMapMean`] for the underlying
    /// per-block accumulator.
    AqMapP50 = 68 : f32 => aq_map_p50,
    /// `f32`. log10 AC energy p75. Detail-floor signal —
    /// distinguishes "uniformly busy" (high p75) from "mostly flat
    /// with a few hard blocks" (low p75) where mean alone collapses
    /// both into one number.
    AqMapP75 = 69 : f32 => aq_map_p75,
    /// `f32`. log10 AC energy p90.
    AqMapP90 = 70 : f32 => aq_map_p90,
    /// `f32`. log10 AC energy p95.
    AqMapP95 = 71 : f32 => aq_map_p95,
    /// `f32`. log10 AC energy p99 — peak-block detail. Picks up
    /// localized hard blocks that drive the worst-case JPEG cost.
    AqMapP99 = 72 : f32 => aq_map_p99,

    // ---------------- NoiseFloor percentiles ------------------------
    // [`Self::NoiseFloorY`] / [`Self::NoiseFloorUV`] already sort
    // `block_low_*` buffers and read at p10. Same scaling
    // (`sqrt(arr[idx]/15) / 32`, clamped to [0,1]) at additional
    // quantiles surfaces noise *texture* (uniform vs streaky) to
    // the picker. Zero added compute beyond per-quantile array
    // index reads.
    /// `f32`. Noise floor (Y) at the 25th percentile of per-block
    /// low-AC energy. Same `[0, 1]` scaling as
    /// [`Self::NoiseFloorY`] (which is p10).
    NoiseFloorYP25 = 73 : f32 => noise_floor_y_p25,
    /// `f32`. Noise floor (Y) at the 50th percentile (median).
    NoiseFloorYP50 = 74 : f32 => noise_floor_y_p50,
    /// `f32`. Noise floor (Y) at the 75th percentile.
    NoiseFloorYP75 = 75 : f32 => noise_floor_y_p75,
    /// `f32`. Noise floor (Y) at the 90th percentile — top-quartile
    /// busy blocks. Higher = noisier in the dirtiest regions of the
    /// image.
    NoiseFloorYP90 = 76 : f32 => noise_floor_y_p90,
    /// `f32`. Noise floor (UV) at p25 — `max(noise_floor_cb_p25,
    /// noise_floor_cr_p25)`, same shape as [`Self::NoiseFloorUV`].
    NoiseFloorUvP25 = 77 : f32 => noise_floor_uv_p25,
    /// `f32`. Noise floor (UV) at p50.
    NoiseFloorUvP50 = 78 : f32 => noise_floor_uv_p50,
    /// `f32`. Noise floor (UV) at p75.
    NoiseFloorUvP75 = 79 : f32 => noise_floor_uv_p75,
    /// `f32`. Noise floor (UV) at p90.
    NoiseFloorUvP90 = 80 : f32 => noise_floor_uv_p90,

    // ---------------- LaplacianVariance percentiles -----------------
    // Tier 1 piggyback. Driven by a 256-bin histogram over `|∇²L|`
    // (clamped to `[0, 255]`) accumulated alongside the existing
    // Laplacian variance pass — see
    // `src/tier1.rs::accumulate_laplacian_simd`. The histogram lives
    // in `PixelStats` and adds 8 scalar adds per SIMD iter (lane
    // scatter); no per-pixel branching, no allocation.
    /// `f32`. `|∇²L|` at the 50th percentile (median) over interior
    /// pixels. Range `[0, 255]` (saturated at the ceiling).
    LaplacianVarianceP50 = 81 : f32 => laplacian_variance_p50,
    /// `f32`. `|∇²L|` p75. Sharpness floor — distinguishes "single
    /// sharp edge in a smooth image" (low p75 + high p99) from
    /// "uniformly textured" (high p75) where the variance alone
    /// can't tell them apart.
    LaplacianVarianceP75 = 82 : f32 => laplacian_variance_p75,
    /// `f32`. `|∇²L|` p90.
    LaplacianVarianceP90 = 83 : f32 => laplacian_variance_p90,
    /// `f32`. `|∇²L|` p99 — peak-edge magnitude. Picks up the
    /// rare-but-loud sharpness events that drive the codec's
    /// per-block trellis decision.
    LaplacianVarianceP99 = 84 : f32 => laplacian_variance_p99,
    /// `f32`. Highest histogram bin (`0`–`255`) with at least one
    /// observation. Saturates at `255` when any pixel hit the
    /// histogram-clamp ceiling — flag value for "extreme edge
    /// present somewhere in the image". Size-dependent (larger
    /// images roll more chances at extremes); see issue #42 size
    /// features for cross-term cushioning.
    LaplacianVariancePeak = 85 : f32 => laplacian_variance_peak,

    // ---------------- QuantSurvival percentiles ---------------------
    // Per-block buffer of `quant_survival(...)` values is collected
    // alongside the existing streaming mean (one f32 per block, ≤4096
    // entries on a 4 MP image, ≤16 KB transient per channel). Sorted
    // once at end of pass, indexed at fixed quantiles. p10 ⇒
    // worst-block survival ⇒ trellis ROI proxy; p75 ⇒ best-block
    // survival ⇒ compression ceiling.
    QuantSurvivalYP10 = 86 : f32 => quant_survival_y_p10,
    QuantSurvivalYP25 = 87 : f32 => quant_survival_y_p25,
    QuantSurvivalYP50 = 88 : f32 => quant_survival_y_p50,
    QuantSurvivalYP75 = 89 : f32 => quant_survival_y_p75,
    QuantSurvivalUvP10 = 90 : f32 => quant_survival_uv_p10,
    QuantSurvivalUvP25 = 91 : f32 => quant_survival_uv_p25,
    QuantSurvivalUvP50 = 92 : f32 => quant_survival_uv_p50,
    QuantSurvivalUvP75 = 93 : f32 => quant_survival_uv_p75,

    // ---------------- Dimension log/derivative variants -------------
    // ids 94..100 retired in commit `e5c3c39` (log2/log10/sqrt/rounded
    // pixel transforms + log_bitmap_bytes + log_min/max_dim) — these
    // are constant-factor scalings of LogPixels (linear-recoverable
    // by the MLP) or rgb8-channel-constant scalings of BitmapBytes.
    // The block-padded variants at ids 101..104 are NOT recoverable
    // from PixelCount + block size alone (require ceil-pad math the
    // tiny MLP can't compute), so they were restored after the
    // tiny-model expressivity review.

    /// `f32`. `ln(padded_w * padded_h)` where the source is conceptually
    /// padded up to a multiple-of-8 grid in each axis — i.e., the log
    /// of the encoder's actual encoded-block surface area for codecs
    /// with 8×8 transforms (JPEG, the JXL DCT8 mode, the WebP 4×4 / 8×8
    /// hybrid, AVIF's 4×4 inner blocks). For aligned sources equals
    /// `LogPixels`; for off-bucket sizes (e.g., 257×257 → padded 264×264)
    /// it's slightly larger, exposing the marginal cost the codec pays
    /// for the under-utilised tail row + column.
    ///
    /// Restored 2026-05-02 after the initial cull (`e5c3c39`) was
    /// reconsidered: a 3-layer 128-unit MLP can't compute
    /// `ceil(w / block) * block` from `w` and a constant `block` —
    /// it would have to learn modular arithmetic from a finite sample.
    /// The four padded-pixel variants give the picker direct numerical
    /// handles for "what surface area does this codec actually pay
    /// per encoded block size".
    LogPaddedPixels8 = 101 : f32 => log_padded_pixels_8,
    /// `f32`. As `LogPaddedPixels8` but for 16×16 grid alignment —
    /// matches WebP-VP8L lossless tile boundaries and JXL DCT16 mode.
    LogPaddedPixels16 = 102 : f32 => log_padded_pixels_16,
    /// `f32`. As above for 32×32 — matches JXL DCT32 mode and AV1's
    /// 32×32 transform breakpoints.
    LogPaddedPixels32 = 103 : f32 => log_padded_pixels_32,
    // id 104 retired 2026-05-02: `LogPaddedPixels64`. The 2026-05-02
    // LOO retrain on zenwebp showed adding this column dropped
    // student argmin accuracy by 13.6pp — the largest negative
    // contribution in the experiment. At our codec set's data scale
    // the 64×64 grid is past the useful resolution; signal is mostly
    // aliased to `LogPixels` except on the very largest images, but
    // the model spends parameters on it anyway. The sweet spot is
    // the {8,16,32} triplet matching JPEG / WebP / JXL DCT16-32 grids;
    // 64×64 was AV1-only and AV1 doesn't surface this signal in our
    // current pareto. May be reinstated if AV1-large-image content
    // becomes a common-case workload. Stable id reserved.

    // ---------------- Low-tail percentile companions ---------------
    // Adds P1/P5/P10 to LaplacianVariance / AqMap / NoiseFloorY (and
    // P1/P5 to QuantSurvivalY which already ships P10). Same
    // histograms / sorted block buffers already computed for the
    // upper-tail percentiles — the additions are pure index lookups
    // (or one extra prefix-sum threshold for Laplacian's histogram).
    // Provisional: ablation on subset100 will prune the redundant
    // ones via Spearman ρ > 0.95 with adjacent percentiles.
    /// `f32`. `|∇²L|` p1 — fraction of *very* flat blocks. Different
    /// signal from `Uniformity` (mean): captures presence of large
    /// smooth regions even when the rest of the image is busy.
    /// Codec-relevant — flat blocks compress to ~few bits via DC +
    /// early-zero AC.
    LaplacianVarianceP1 = 105 : f32 => laplacian_variance_p1,
    /// `f32`. `|∇²L|` p5.
    LaplacianVarianceP5 = 106 : f32 => laplacian_variance_p5,
    /// `f32`. `|∇²L|` p10.
    LaplacianVarianceP10 = 107 : f32 => laplacian_variance_p10,
    /// `f32`. AC-energy log10 p1. Encoder-floor signal — blocks the
    /// encoder treats as easiest. May saturate at the AQ floor on
    /// most images (hypothesis to validate via ablation).
    AqMapP1 = 108 : f32 => aq_map_p1,
    /// `f32`. AC-energy log10 p5.
    AqMapP5 = 109 : f32 => aq_map_p5,
    /// `f32`. AC-energy log10 p10.
    AqMapP10 = 110 : f32 => aq_map_p10,
    /// `f32`. Y noise floor at p1.
    NoiseFloorYP1 = 111 : f32 => noise_floor_y_p1,
    /// `f32`. Y noise floor at p5.
    NoiseFloorYP5 = 112 : f32 => noise_floor_y_p5,
    /// `f32`. Y noise floor at p10. Same scaling as parent
    /// [`Self::NoiseFloorY`] (which is also p10) — reserved as a
    /// distinct slot in case the parent's scaling drifts.
    NoiseFloorYP10 = 113 : f32 => noise_floor_y_p10,
    /// `f32`. Y quant-survival at p1 — the worst-block tail. Sharper
    /// trellis-ROI signal than [`Self::QuantSurvivalYP10`].
    QuantSurvivalYP1 = 114 : f32 => quant_survival_y_p1,
    /// `f32`. Y quant-survival at p5.
    QuantSurvivalYP5 = 115 : f32 => quant_survival_y_p5,

    // ---------------- Distribution-shape (kurtosis) signals ----------
    // L4-moment-based features. Capture "how peaked" a distribution
    // is — a single scalar that distinguishes Gaussian-ish (~ 3) from
    // heavy-tailed (≫ 3, e.g. screen content with bimodal AC) without
    // needing a sort. Differentiable; smoother than percentile features
    // for MLP picker training.
    /// `f32`. Excess kurtosis of `|∇²L|` over the 256-bin Laplacian
    /// histogram already computed for `LaplacianVariance*P*` features.
    /// Computed post-hoc from the histogram with no per-pixel cost —
    /// `(E[X⁴] / E[X²]²) − 3` where `X = |∇²L|` clamped to `[0, 255]`.
    /// Captures texture-energy distribution shape: ~ 0 for natural
    /// photos (Gaussian-ish gradient distribution); ≫ 0 for screen
    /// content (heavy tail from sharp transitions on flat backgrounds).
    /// Complementary to `LaplacianVariance` (which measures spread, not
    /// shape).
    LumaKurtosis = 116 : f32 => luma_kurtosis,

    // ---------------- Smooth replacements for hard thresholds --------
    // Threshold-counting features (var < 25 / range ≤ 4 / etc.) have
    // piecewise-constant gradients that fight MLP training. Smooth
    // counterparts using exp-decay or direct ratios are differentiable
    // everywhere and capture the same "fraction-of-mass" signal.
    /// `f32`. Smooth analog of `GradientFraction`: mean of
    /// `block_low_y_ac / max(block_ac, 16)` over sampled 8×8 DCT blocks.
    /// The hard `GradientFraction` only counts blocks where the ratio
    /// is `≥ 0.9` AND `block_ac > 16`; this smooth version returns the
    /// continuous ratio for every block. Captures "what fraction of
    /// luma AC energy lives in the low-zigzag positions" as a smooth
    /// signal — drives JXL DCT16/DCT32 enable decisions.
    GradientFractionSmooth = 120 : f32 => gradient_fraction_smooth,

    // ---------------- Palette: ceiling-log2 of distinct-bin count ----
    /// `u32`. Smallest indexed-palette bits-per-pixel that
    /// representationally contains the source's distinct-colour set,
    /// computed from `ceil(log2(distinct_color_bins))` over the
    /// analyzer's 5-bit-per-channel bin storage. **Codomain:
    /// `[1, 15] ∪ {24}`.** Value 24 is the truecolor saturation
    /// sentinel — see below.
    ///
    /// Bucket meanings:
    ///
    /// - `1`  ⇒ ≤ 2 colours          (PNG-1, true monochrome)
    /// - `2`  ⇒ ≤ 4 colours          (PNG-2)
    /// - `3`  ⇒ ≤ 8 colours          (GIF BPP=3 — PNG rounds to 4)
    /// - `4`  ⇒ ≤ 16 colours         (PNG-4)
    /// - `5..7` ⇒ ≤ 32..128 colours  (GIF BPP, PNG rounds to 8)
    /// - `8`  ⇒ ≤ 256 colours        (PNG-8, GIF, WebP-lossless palette)
    /// - `9..15` ⇒ ≤ 512..32768      (JXL Modular palette transform tiers)
    /// - `24` ⇒ bin array saturated  (truecolor; true 8-bit count is
    ///                                somewhere in `[32 768, 2²⁴]`)
    ///
    /// **Why 24 and not 0 for truecolor.** A trained-MLP picker treats
    /// this as a numeric input; a discontinuous `..., 14, 15, 0` jump
    /// fights the gradient signal. Emitting `24` keeps the scale
    /// monotonic — `..., 14, 15, [9-unit gap], 24` — and the gap
    /// itself is meaningful ("we ran out of measurement resolution;
    /// this is unambiguously truecolor"). 24 is the bit-width the
    /// source would need with no palette compression at all (8 bits
    /// per channel × 3 channels), so it's a defensible upper bound.
    ///
    /// **Bin-storage bias.** The 5-bit-per-channel quantization
    /// (32 768 cells) under-counts the true 8-bit distinct-colour
    /// count when colours collapse into the same 5-bit cell. Bias is
    /// always toward undercounting, so `palette_log2_size` is biased
    /// toward smaller buckets — encoders consuming the value will
    /// pick a slightly smaller indexed BPP than ideal, and an indexed
    /// encoder building its own palette will quickly discover the
    /// extra colours and either expand the palette or fall back to
    /// truecolor. Self-correcting.
    ///
    /// **Cost.** Always full-scan: this feature is in
    /// `PALETTE_FULL_FEATURES`, so requesting it forces the full
    /// per-pixel walk that builds the bin array. The reduction itself
    /// is one `leading_zeros` instruction. Callers who only need the
    /// cheap "fits in 256?" signal should request `PaletteFitsIn256`
    /// instead, which uses the early-exit quick-path scan.
    ///
    /// Drives PNG-indexed bit-width choice (round up to {1, 2, 4, 8}),
    /// GIF LZW initial-code-size (matches BPP exactly), JXL Modular
    /// palette/delta-palette enable decisions. Promoted to the
    /// default surface 2026-06-13.
    ///
    /// Replaces the pre-2026-05-02 `IndexedPaletteWidth` (id 30,
    /// codomain `{0, 2, 4, 8}`) which lacked the 1-BPP case for
    /// binary content and didn't surface JXL's high-cap breakpoints.
    /// That id is reserved retired.
    PaletteLog2Size = 121 : u32 => palette_log2_size,

    // ---------------- HVS-derived features (proposal 2026-05-17) ----
    // Top-3 candidates from `benchmarks/hvs_feature_proposals_2026-05-17.md`,
    // implemented behind `experimental` for ablation. All piggyback on
    // existing tier passes — no new full-image walks.

    /// `f32`. Pearson correlation between BT.601 luma `Y` and the
    /// stripe-sampled chroma channel `Cb = (B − Y) / 255` over the
    /// Tier-1 sweep. Range `[−1, 1]`; `0.0` means uncorrelated; a
    /// strongly negative or positive value means chroma tracks luma
    /// (or its inverse) and a chroma-from-luma prediction mode pays
    /// off.
    ///
    /// **Why:** AVIF / AV1 CfL and JXL XYB exploit Y↔Cb / Y↔Cr
    /// covariance; baseline JPEG cannot. A picker that sees high
    /// `|covariance|` should bias toward those codecs.
    ///
    /// **Edge cases:** returns `0.0` when either Y or Cb has zero
    /// variance (constant-colour or grayscale images) — undefined
    /// Pearson, but `0.0` ("no exploitable signal") is the right
    /// fallback for the picker.
    ///
    /// **Cost:** ~0.1 ms/MP — adds `ΣY·Cb` to the existing Tier-1
    /// SIMD accumulators; one FMA per chunk inside the already-AVX2
    /// region.
    ///
    /// Cite: Bross et al., AV1 CfL design, IEEE TIP 2018.
    ChromaLumaCovarianceCb = 132 : f32 => chroma_luma_covariance_cb,

    /// `f32`. Pearson correlation between luma `Y` and `Cr = (R − Y) /
    /// 255` — same construction as
    /// [`Self::ChromaLumaCovarianceCb`].
    ChromaLumaCovarianceCr = 133 : f32 => chroma_luma_covariance_cr,

    /// `f32`. Mean of the Wang-Li 2011 IW-SSIM local-information
    /// weight `w(x) = log2(1 + σ²_p(x) / σ²_e)` over sampled 8×8 luma
    /// blocks. `σ²_p` is the per-block luma variance; `σ²_e` is a
    /// noise-floor reference (uses the existing
    /// [`Self::NoiseFloorY`] scaled to the 0-255 luma variance scale
    /// when that feature is requested, else a constant `25.0` on the
    /// 0-255 luma scale).
    ///
    /// **Why:** measures where the eye attends; high spread between
    /// mean and p90 predicts AVIF / JXL adaptive-quant wins.
    /// zensim's `iw_pool.rs` runs the same formula internally.
    ///
    /// **Cost:** ~1.5 ms/MP — piggybacks on the Tier-3 sampled-block
    /// DCT pass that already computes per-block luma values.
    /// Cite: Wang & Li, IEEE TIP 2011.
    InfoWeightMean = 134 : f32 => info_weight_mean,

    /// `f32`. 90th-percentile of the same per-block IW-SSIM weight as
    /// [`Self::InfoWeightMean`]. High p90 with low mean ⇒ heterogeneous
    /// content (a few highly-informative blocks among many flat ones)
    /// — AQ pays off. Returns `f32::NAN` below the Tier-3
    /// minimum-blocks-for-percentile floor.
    InfoWeightP90 = 135 : f32 => info_weight_p90,

    /// `f32`. Anisotropy of the luma gradient field, computed as
    /// `max(Σ |G_θ|) / mean(Σ |G_θ|)` over `θ ∈ {0°, 45°, 90°,
    /// 135°}`. Axis-aligned content (text / UI / charts) ⇒ values
    /// `≫ 1` (one orientation dominates); isotropic photographic
    /// content ⇒ `≈ 1.0`.
    ///
    /// **Why:** AV1 / JXL have directional transforms that pay off
    /// on axis-aligned content; JPEG's separable 8×8 DCT doesn't.
    /// Existing [`Self::EdgeSlopeStdev`] measures magnitude spread,
    /// not direction; this is the missing axis.
    ///
    /// **Cost:** ~1.0 ms/MP — reuses the Tier-1 stripe-sampled
    /// gradient sweep. Discrete kernels: `0°: L_right − L_left`,
    /// `90°: L_down − L_up`, `45°: L_dr − L_ul`, `135°: L_dl − L_ur`.
    /// Cite: Freeman & Adelson, IEEE TPAMI 1991.
    OrientationEnergyRatio = 136 : f32 => orientation_energy_ratio,

    /// `f32`. Mean spectral-slope exponent β per sampled 8×8 luma DCT
    /// block, where `|F(r)| ∝ r^(−β)` is the 1/f^β model fit across
    /// radial frequency bins. For each AC coefficient `(u, v)` we
    /// build `r = √(u² + v²)` and `log|F(r)| = log(|coef| + ε)`;
    /// coefficients are averaged in 5 radial bins (`r ∈ [1, 2)`,
    /// `[2, 3)`, `[3, 4.5)`, `[4.5, 6)`, `[6, √98]`) and a linear
    /// regression `log|F| = a − β · log r` extracts β per block.
    /// Returned value is the mean β across the sampled blocks
    /// (blocks with <2 populated bins skip, contributing nothing).
    ///
    /// **Why:** natural-photo content has β ≈ 0.8–1.2 (1/f
    /// roll-off); text / UI / screen captures sit far from that range
    /// (typically flatter or with structured peaks). Photographic vs
    /// screen-content distinction sharper than DCT-energy ratios
    /// because the slope reads the *shape* of the AC spectrum, not
    /// just one HF/LF split.
    ///
    /// **Edge cases:** returns `f32::NAN` when no sampled block had
    /// at least 2 populated radial bins (flat content / tiny image).
    /// Per-block contributions drop out cleanly when the block's
    /// own AC energy is below `ε = 1e-6` in every bin.
    ///
    /// **Cost:** ~0.5 ms/MP — piggybacks on the Tier-3 sampled-block
    /// DCT pass that already extracts per-block AC coefficients.
    /// Cite: Field, "Relations between the statistics of natural
    /// images and the response properties of cortical cells",
    /// J. Opt. Soc. Am. A 1987.
    SpectralSlopeY = 137 : f32 => spectral_slope_y,

    /// `f32`. Mean perceptual noticeability of XYB's 4:4:4 (unsubsampled)
    /// color round trip: the average **Oklab ΔE** between an image's colors
    /// and what XYB's opsin → cube-root → 8-bit-sample round trip turns them
    /// into, scaled into `[0, 1]`. High ⇒ the image lives in colors XYB
    /// reproduces less faithfully. Computed from the tier `RowStream` in
    /// [`crate::analyze_features`] — any pixel format produces it (RGB8
    /// native or converted), not just the RGB8 convenience wrapper.
    ///
    /// **Why:** the **favor-YCbCr** color signal for the zenjpeg
    /// XYB-vs-YCbCr mode picker. XYB's transform clips a sliver of warm,
    /// saturated gamut (red/orange/yellow). Measured *vs the original* color
    /// (not as a vs-YCbCr differential — YCbCr 4:4:4's own round-trip ΔE,
    /// mean ~0.0013, is comparable to XYB's ~0.0012, so subtracting it injects
    /// noise). *Orthogonal* to the chroma-sharpness family
    /// ([`Self::CbHorizSharpness`] et al.), which measure chroma spatial
    /// detail (the subsampling axis) — this measures gamut/saturation
    /// clipping in the unsubsampled transform. Validation (all-GPU
    /// butteraugli, 459 images, 2026-06-06) found a residual `+0.17`/`+0.22`
    /// over a lean curated model the chroma-sharpness features don't provide.
    ///
    /// **Cost:** ~Tier-1. The opsin+cbrt+Oklab predicate is baked offline into
    /// a 4 KiB ΔE LUT; runtime is a strided sample of table lookups — no
    /// `cbrt`, no allocation (see the `xyb_color_loss` module).
    #[cfg(feature = "experimental")]
    Xyb444ColorLoss = 138 : f32 => xyb444_color_loss,

    /// `f32`. Mean XYB-BQuarter B-channel **subsampling** loss: `J·|Δsb|`
    /// averaged over 2×2 blocks, where `Δsb` is each pixel's scaled-B (XYB
    /// blue-yellow) deviation from its 2×2 block mean and `J` is the per-color
    /// RGB sensitivity to scaled-B (the cube-root pre-paid into a 12 KiB LUT).
    /// High ⇒ the image has blue-yellow chroma detail XYB-BQuarter's 2× B
    /// subsample would drop. Computed from the tier `RowStream` in
    /// [`crate::analyze_features`] (any pixel format).
    ///
    /// **Why:** the **favor-XYB-Full** discriminant for the XYB chroma-
    /// subsampling decision (Full vs BQuarter). XYB-BQuarter wins on RD for
    /// most images (B is perceptually cheap), so a picker defaults to BQuarter
    /// and switches to Full only where this feature is high. *Distinct* from
    /// the chroma-sharpness family (its strongest correlate is chroma noise,
    /// not sharpness; ρ≈0.84 vs cb_sharpness). On the all-GPU butteraugli RD
    /// target it cuts a lean-model's prediction RMSE 12–20% and still trims the
    /// full-model RMSE 0.5–2.7% (2026-06-06).
    ///
    /// **Cost:** ~Tier-1. One pass over 2×2 blocks of cheap LUT reads — no
    /// `cbrt`, no allocation (see the `xyb_color_loss` module).
    #[cfg(feature = "experimental")]
    XybBquarterChromaLoss = 139 : f32 => xyb_bquarter_chroma_loss,

    /// `f32`. Mean IDCT-roundtrip 4:2:0 chroma-subsampling loss over sampled 8×8
    /// blocks (Cb and Cr averaged). Per block: forward DCT → quantize/dequantize
    /// at jpegli chroma distance 2 → inverse DCT, then the RMS energy a 2× box
    /// subsample+upsample removes from that reconstruction. High ⇒ chroma detail
    /// survives 4:4:4 quantization but dies under 4:2:0 (favor 4:4:4); low ⇒
    /// quantization already removed it, so 4:2:0 is free. Computed from the tier
    /// `RowStream` in [`crate::analyze_features`] (any pixel format).
    ///
    /// **Why:** the **favor-4:4:4** discriminant for the YCbCr chroma-subsampling
    /// decision — the direct codec-spectral-path signal the spatial
    /// [`Self::XybBquarterChromaLoss`] proxy cannot provide. It captures the
    /// quality-dependence (coarse quant → smooth recon → cheap subsample) that
    /// multi-cell pickers (webp/avif) need to discriminate 4:2:0 vs 4:4:4 at equal
    /// quality (the off-frontier RD tail).
    ///
    /// **Cost:** ~Tier-3. A scalar 8×8 FDCT+IDCT per sampled chroma block (no
    /// allocation beyond the row buffer; see the `chroma_subsample_loss` module).
    #[cfg(feature = "experimental")]
    ChromaSubsampleDctLoss = 140 : f32 => chroma_subsample_dct_loss,
}

/// A scalar feature value — discriminated by the value type, not by
/// the feature it came from. Most callers want [`Self::to_f32`] (the
/// lossless coercion that maps `Bool(false) → 0.0`, `Bool(true) →
/// 1.0`, and `U32(n) → n as f32`).
///
/// `#[non_exhaustive]` so future structured feature types (small
/// histograms, vectors) can land via additional variants without a
/// major bump. Today the variants cover every scalar field on the
/// legacy `AnalyzerOutput`.
#[non_exhaustive]
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum FeatureValue {
    F32(f32),
    U32(u32),
    /// `u64` for features whose natural domain exceeds `u32::MAX`.
    /// (No 0.1.0 variant currently emits `U64` — the slot is reserved
    /// for future features whose domain genuinely needs it, e.g.,
    /// pixel-byte counts on 16K+ HDR images.) Lossless `to_f32`
    /// coercion is only exact for `n ≤ 2⁵³`; values beyond are
    /// rounded to the nearest f64-representable then cast.
    U64(u64),
    Bool(bool),
}

impl FeatureValue {
    /// Type-checked accessor: returns `Some(x)` only if the value is
    /// `F32(_)`. Use when the caller knows the underlying type.
    #[inline]
    pub const fn as_f32(self) -> Option<f32> {
        match self {
            Self::F32(x) => Some(x),
            _ => None,
        }
    }

    /// Type-checked accessor for `U32`.
    #[inline]
    pub const fn as_u32(self) -> Option<u32> {
        match self {
            Self::U32(x) => Some(x),
            _ => None,
        }
    }

    /// Type-checked accessor for `U64`.
    #[inline]
    pub const fn as_u64(self) -> Option<u64> {
        match self {
            Self::U64(x) => Some(x),
            _ => None,
        }
    }

    /// Type-checked accessor for `Bool`.
    #[inline]
    pub const fn as_bool(self) -> Option<bool> {
        match self {
            Self::Bool(x) => Some(x),
            _ => None,
        }
    }

    /// Lossless coercion to `f32`. `Bool(false) → 0.0`, `Bool(true) →
    /// 1.0`, `U32(n) → n as f32` (lossless for `n ≤ 2²⁴`, which
    /// covers every current and foreseeable feature). Convenience for
    /// ML pipelines / threshold comparisons that don't care about the
    /// underlying type.
    #[inline]
    pub fn to_f32(self) -> f32 {
        match self {
            Self::F32(x) => x,
            Self::U32(x) => x as f32,
            // u64 → f32 via f64 to keep precision near 2^53 boundary.
            Self::U64(x) => x as f64 as f32,
            Self::Bool(false) => 0.0,
            Self::Bool(true) => 1.0,
        }
    }
}

impl From<f32> for FeatureValue {
    fn from(x: f32) -> Self {
        Self::F32(x)
    }
}
impl From<u32> for FeatureValue {
    fn from(x: u32) -> Self {
        Self::U32(x)
    }
}
impl From<u64> for FeatureValue {
    fn from(x: u64) -> Self {
        Self::U64(x)
    }
}
impl From<bool> for FeatureValue {
    fn from(x: bool) -> Self {
        Self::Bool(x)
    }
}

/// Opaque set of [`AnalysisFeature`]s, supporting `const fn` set math.
///
/// Backed by a 256-bit (4 × `u64`) presence bitmap indexed by the
/// feature's `u16` discriminant. The size is an internal detail —
/// future versions may grow it transparently. Public callers only see
/// the set ops and [`Self::contains`].
///
/// Deliberately no `all()` constructor: callers must enumerate the
/// features they actually need. "Compute everything" is rarely the
/// right choice and disables the runtime dispatch optimisation that
/// skips entire passes when none of their outputs were requested.
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
pub struct FeatureSet {
    bits: [u64; 4],
}

impl FeatureSet {
    /// Empty set.
    pub const fn new() -> Self {
        Self { bits: [0; 4] }
    }

    /// Singleton set containing exactly one feature.
    pub const fn just(f: AnalysisFeature) -> Self {
        Self::new().with(f)
    }

    /// Return a copy with `f` inserted. `const fn` so it composes in
    /// `const`-context preset definitions.
    pub const fn with(mut self, f: AnalysisFeature) -> Self {
        let id = f as u16 as usize;
        self.bits[id >> 6] |= 1u64 << (id & 63);
        self
    }

    /// Return a copy with `f` removed.
    pub const fn without(mut self, f: AnalysisFeature) -> Self {
        let id = f as u16 as usize;
        self.bits[id >> 6] &= !(1u64 << (id & 63));
        self
    }

    /// Set union (`A ∪ B`).
    pub const fn union(mut self, other: Self) -> Self {
        let mut i = 0;
        while i < 4 {
            self.bits[i] |= other.bits[i];
            i += 1;
        }
        self
    }

    /// Set intersection (`A ∩ B`).
    pub const fn intersect(mut self, other: Self) -> Self {
        let mut i = 0;
        while i < 4 {
            self.bits[i] &= other.bits[i];
            i += 1;
        }
        self
    }

    /// Set difference (`A − B`).
    pub const fn difference(mut self, other: Self) -> Self {
        let mut i = 0;
        while i < 4 {
            self.bits[i] &= !other.bits[i];
            i += 1;
        }
        self
    }

    /// `true` iff `self` and `other` share any feature.
    pub const fn intersects(self, other: Self) -> bool {
        let mut i = 0;
        while i < 4 {
            if self.bits[i] & other.bits[i] != 0 {
                return true;
            }
            i += 1;
        }
        false
    }

    /// `true` iff `self` contains every feature in `other`.
    pub const fn contains_all(self, other: Self) -> bool {
        let mut i = 0;
        while i < 4 {
            if self.bits[i] & other.bits[i] != other.bits[i] {
                return false;
            }
            i += 1;
        }
        true
    }

    /// `true` iff the set contains `f`.
    pub const fn contains(self, f: AnalysisFeature) -> bool {
        let id = f as u16 as usize;
        (self.bits[id >> 6] >> (id & 63)) & 1 != 0
    }

    /// `true` iff the set has no features.
    pub const fn is_empty(self) -> bool {
        let mut i = 0;
        while i < 4 {
            if self.bits[i] != 0 {
                return false;
            }
            i += 1;
        }
        true
    }

    /// Number of features in the set.
    pub const fn len(self) -> u32 {
        let mut total = 0;
        let mut i = 0;
        while i < 4 {
            total += self.bits[i].count_ones();
            i += 1;
        }
        total
    }

    /// Iterate the contained features in ascending [`AnalysisFeature::id`]
    /// order.
    ///
    /// Skips ids that don't correspond to a variant in this build —
    /// retired discriminants are never re-mapped, and cfg-disabled
    /// experimental variants legitimately return `None` from
    /// [`AnalysisFeature::from_u16`]. This means the iterator length
    /// is **at most** [`Self::len`]; on a cross-feature build it
    /// equals it. Sidecars / Python fitters / harness code can use
    /// this to walk every supported feature without hand-listing the
    /// enum.
    pub fn iter(self) -> FeatureSetIter {
        FeatureSetIter {
            bits: self.bits,
            next_id: 0,
        }
    }
    // `SUPPORTED` is generated by the [`features_table!`] invocation
    // above so it stays in lockstep with the enum.

    /// Reduced 8-feature schema used by the zenjpeg Zq picker (v1.1).
    ///
    /// An ablation study against the picker's RD oracle (PR
    /// `imazen/zenjpeg#129`) showed that 11 of the 19 features the
    /// picker originally consumed are droppable without measurable
    /// quality loss. The 8 retained features all live in Tier 1 +
    /// Tier 3, so requesting this set lets the analyzer's existing
    /// tier-gating skip three full passes:
    ///
    /// - **Tier 2** (per-axis Cb/Cr horiz/vert/peak sharpness — the
    ///   most expensive zenanalyze pass, full-image 3-row sliding
    ///   window).
    /// - **Palette** (full-image distinct-color scan).
    /// - **Alpha** (stride-sampled alpha pass).
    ///
    /// Composition (all 8 are non-experimental; const-buildable on
    /// default features):
    ///
    /// **Tier 1 — basic stripe-sampled signals**
    /// - [`AnalysisFeature::Variance`]
    /// - [`AnalysisFeature::EdgeDensity`]
    /// - [`AnalysisFeature::Uniformity`]
    /// - [`AnalysisFeature::ChromaComplexity`]
    ///
    /// **Tier 1 — chroma sharpness (mean `|∇Cb|` / `|∇Cr|`)**
    /// - [`AnalysisFeature::CbSharpness`]
    /// - [`AnalysisFeature::CrSharpness`]
    ///
    /// **Tier 3 — DCT energy + entropy (sampled 8×8 blocks)**
    /// - [`AnalysisFeature::HighFreqEnergyRatio`]
    /// - [`AnalysisFeature::LumaHistogramEntropy`]
    ///
    /// Pin to a specific patch when compiling-in fitted models —
    /// numeric thresholds drift across 0.1.x per the crate-level
    /// threshold contract. Re-validate downstream when bumping.
    pub const ZENJPEG_PICKER_V1_1: Self = Self::new()
        .with(AnalysisFeature::Variance)
        .with(AnalysisFeature::EdgeDensity)
        .with(AnalysisFeature::Uniformity)
        .with(AnalysisFeature::ChromaComplexity)
        .with(AnalysisFeature::CbSharpness)
        .with(AnalysisFeature::CrSharpness)
        .with(AnalysisFeature::HighFreqEnergyRatio)
        .with(AnalysisFeature::LumaHistogramEntropy);
}

/// Iterator over the [`AnalysisFeature`]s in a [`FeatureSet`], in
/// ascending [`AnalysisFeature::id`] order. Built by
/// [`FeatureSet::iter`].
pub struct FeatureSetIter {
    bits: [u64; 4],
    next_id: u16,
}

impl Iterator for FeatureSetIter {
    type Item = AnalysisFeature;
    fn next(&mut self) -> Option<Self::Item> {
        // Walk bits in id-ascending order, skipping ids the bitset
        // doesn't have set, AND ids whose variants aren't in this
        // build (cfg-gated experimentals on default features).
        loop {
            let id = self.next_id as usize;
            if id >= 256 {
                return None;
            }
            let bit = (self.bits[id >> 6] >> (id & 63)) & 1;
            self.next_id += 1;
            if bit == 1
                && let Some(f) = AnalysisFeature::from_u16(id as u16)
            {
                return Some(f);
            }
        }
    }
}

impl IntoIterator for FeatureSet {
    type Item = AnalysisFeature;
    type IntoIter = FeatureSetIter;
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl Default for FeatureSet {
    fn default() -> Self {
        Self::new()
    }
}

// --- Internal: tier-membership constants used by the runtime const-bool
// dispatch in `analyze_with`. Not public — codecs name their features
// individually, not via tier bundles, so the tier split stays an
// implementation detail and can be refactored without breaking callers.

/// Palette features whose computation requires an **exact** distinct-
/// colour count. Asking for any of these forces the full-scan path
/// (every pixel walked). Const-block style so individual `.with()`
/// calls can be cfg-gated when their variant is experimental.
#[allow(deprecated)]
pub(crate) const PALETTE_FULL_FEATURES: FeatureSet = {
    let mut s = FeatureSet::new();
    s = s.with(AnalysisFeature::DistinctColorBins);
    // GrayscaleScore is computed on the same full-scan walk that
    // builds the palette histogram. It needs 100 % coverage —
    // stripe-sampling at ~5 % budget would let a single colour
    // pixel slip past the gate ~95 % of the time and produce a
    // false-positive grayscale classification.
    s = s.with(AnalysisFeature::GrayscaleScore);
    // PaletteLog2Size's full codomain (1..15 ∪ 24) requires an
    // exact distinct count — the quick-path scan saturates at 8
    // (early-exit at 257 bins) and can't surface JXL palette
    // breakpoints at 9..15 or the truecolor saturation sentinel
    // at 24. Including it here forces the full-scan path so
    // callers get the resolution the feature promises without
    // having to manually co-request `DistinctColorBins`.
    s = s.with(AnalysisFeature::PaletteLog2Size);
    #[cfg(feature = "experimental")]
    {
        // PaletteDensity is `#[deprecated]` (2026-05-02) but still
        // computed during the deprecation window; allow the warning
        // here so PALETTE_FULL_FEATURES continues to include it for
        // existing pickers that haven't migrated yet.
        s = s.with(AnalysisFeature::PaletteDensity);
    }
    s
};

/// Palette features that only need the running count, with an early-
/// exit at 256. On photographic content these typically resolve in
/// ~10 rows; on indexed content they walk to the end. Both members
/// are experimental in 0.1.0; this set is empty when the feature is
/// off, which makes the quick-path dispatch never fire.
#[allow(unused_mut, unused_assignments)]
pub(crate) const PALETTE_QUICK_FEATURES: FeatureSet = {
    let mut s = FeatureSet::new();
    {
        s = s.with(AnalysisFeature::PaletteFitsIn256);
    }
    s
};

/// Union: any palette feature triggers the palette pass. The quick
/// path runs when the request is exclusively in `PALETTE_QUICK_FEATURES`;
/// any overlap with `PALETTE_FULL_FEATURES` forces the full path
/// (which produces both signal classes).
pub(crate) const PALETTE_FEATURES: FeatureSet = PALETTE_FULL_FEATURES.union(PALETTE_QUICK_FEATURES);

/// Tier 1 "extras" — the optional accumulators that elevate the
/// SIMD kernel from `Minimal` to `Full`. When the requested
/// `FeatureSet` doesn't intersect this set, `accumulate_row_simd`
/// is dispatched as `<FULL = false>` and skips the per-chunk
/// luma_sum / Hasler-Süsstrunk M3 (rg/yb) / skin-tone / edge-slope
/// accumulators — and `extract_tier1_into` skips the separate
/// Laplacian SIMD row pass entirely. Drops ~10 lane-wise f32x8
/// accumulators on AVX2, freeing register pressure on the Tier 1
/// hot path.
///
/// Driven by zenjpeg's actual `ADAPTIVE_FEATURES` query — neither
/// `Variance`, `Colourfulness`, `LaplacianVariance`,
/// `SkinToneFraction`, nor `EdgeSlopeStdev` is in that set, so
/// every zenjpeg analyze call lands in the `Minimal` bucket.
#[allow(unused_mut, unused_assignments)]
pub(crate) const TIER1_EXTRAS_FEATURES: FeatureSet = {
    let mut s = FeatureSet::new();
    s = s.with(AnalysisFeature::Variance);
    {
        s = s.with(AnalysisFeature::Colourfulness);
        s = s.with(AnalysisFeature::LaplacianVariance);
        s = s.with(AnalysisFeature::SkinToneFraction);
        s = s.with(AnalysisFeature::EdgeSlopeStdev);
        // HVS 2026-05-17: Pearson cross-products need luma sums →
        // gate the Tier-1 FULL kernel on.
        s = s.with(AnalysisFeature::ChromaLumaCovarianceCb);
        s = s.with(AnalysisFeature::ChromaLumaCovarianceCr);
        // HVS 2026-05-17: orientation kernels piggyback the edge
        // sweep — gated through `wants_full_kernel` for the per-axis
        // sums + their writeback in `extract_tier1_into_dispatch`.
        s = s.with(AnalysisFeature::OrientationEnergyRatio);
    }
    s
};

/// Subset of [`TIER1_EXTRAS_FEATURES`] gated by the
/// `accumulate_row_simd` `FULL` const-bool: luma stats (Variance) +
/// Hasler M3 (Colourfulness) + edge-slope batching
/// (EdgeSlopeStdev) + the separate Laplacian SIMD pass
/// (LaplacianVariance). `SkinToneFraction` is peeled off into
/// [`TIER1_SKIN_FEATURES`] so the two halves share register
/// pressure on AVX2 only when both are requested.
#[allow(unused_mut, unused_assignments)]
pub(crate) const TIER1_FULL_FEATURES: FeatureSet = {
    let mut s = FeatureSet::new();
    s = s.with(AnalysisFeature::Variance);
    {
        s = s.with(AnalysisFeature::Colourfulness);
        s = s.with(AnalysisFeature::LaplacianVariance);
        s = s.with(AnalysisFeature::EdgeSlopeStdev);
        // HVS 2026-05-17: Y·Cb / Y·Cr cross-product accumulators
        // and orientation-energy kernels both ride the FULL pass.
        s = s.with(AnalysisFeature::ChromaLumaCovarianceCb);
        s = s.with(AnalysisFeature::ChromaLumaCovarianceCr);
        s = s.with(AnalysisFeature::OrientationEnergyRatio);
    }
    s
};

/// Subset of [`TIER1_EXTRAS_FEATURES`] gated by the
/// `accumulate_row_simd` `SKIN` const-bool: BT.601 chroma matrix
/// (2 fma chains) + 6 Chai-Ngan threshold compares + 5 mask
/// AND-chain + masked counter. Independent of `FULL` — a caller
/// that only wants `SkinToneFraction` dispatches with
/// `<*, false, true>` and skips luma stats / Hasler M3 entirely.
#[allow(unused_mut, unused_assignments)]
pub(crate) const TIER1_SKIN_FEATURES: FeatureSet = {
    let mut s = FeatureSet::new();
    {
        s = s.with(AnalysisFeature::SkinToneFraction);
    }
    s
};

pub(crate) const TIER2_FEATURES: FeatureSet = FeatureSet::new()
    .with(AnalysisFeature::CbHorizSharpness)
    .with(AnalysisFeature::CbVertSharpness)
    .with(AnalysisFeature::CbPeakSharpness)
    .with(AnalysisFeature::CrHorizSharpness)
    .with(AnalysisFeature::CrVertSharpness)
    .with(AnalysisFeature::CrPeakSharpness);

#[allow(unused_mut, unused_assignments)]
pub(crate) const TIER3_FEATURES: FeatureSet = {
    let mut s = FeatureSet::new();
    s = s.with(AnalysisFeature::HighFreqEnergyRatio);
    s = s.with(AnalysisFeature::LumaHistogramEntropy);
    {
        s = s.with(AnalysisFeature::DctCompressibilityY);
        s = s.with(AnalysisFeature::DctCompressibilityUV);
        s = s.with(AnalysisFeature::PatchFraction);
        s = s.with(AnalysisFeature::AqMapMean);
        s = s.with(AnalysisFeature::AqMapStd);
        s = s.with(AnalysisFeature::NoiseFloorY);
        s = s.with(AnalysisFeature::NoiseFloorUV);
        s = s.with(AnalysisFeature::GradientFraction);
        s = s.with(AnalysisFeature::PatchFractionFast);
        s = s.with(AnalysisFeature::QuantSurvivalY);
        s = s.with(AnalysisFeature::QuantSurvivalUv);
        // Percentile variants (#42 / #49). Same per-block buffers
        // as the means; dispatch must drag Tier 3 in when only a
        // percentile is requested, otherwise the per-feature
        // sample-count floor in `tier3.rs` never fires and the
        // result-map gets the default 0.0.
        s = s.with(AnalysisFeature::AqMapP50);
        s = s.with(AnalysisFeature::AqMapP75);
        s = s.with(AnalysisFeature::AqMapP90);
        s = s.with(AnalysisFeature::AqMapP95);
        s = s.with(AnalysisFeature::AqMapP99);
        s = s.with(AnalysisFeature::NoiseFloorYP25);
        s = s.with(AnalysisFeature::NoiseFloorYP50);
        s = s.with(AnalysisFeature::NoiseFloorYP75);
        s = s.with(AnalysisFeature::NoiseFloorYP90);
        s = s.with(AnalysisFeature::NoiseFloorUvP25);
        s = s.with(AnalysisFeature::NoiseFloorUvP50);
        s = s.with(AnalysisFeature::NoiseFloorUvP75);
        s = s.with(AnalysisFeature::NoiseFloorUvP90);
        s = s.with(AnalysisFeature::QuantSurvivalYP10);
        s = s.with(AnalysisFeature::QuantSurvivalYP25);
        s = s.with(AnalysisFeature::QuantSurvivalYP50);
        s = s.with(AnalysisFeature::QuantSurvivalYP75);
        s = s.with(AnalysisFeature::QuantSurvivalUvP10);
        s = s.with(AnalysisFeature::QuantSurvivalUvP25);
        s = s.with(AnalysisFeature::QuantSurvivalUvP50);
        s = s.with(AnalysisFeature::QuantSurvivalUvP75);
        // HVS info-weight (2026-05-17). Driven by per-block luma
        // variance computed alongside the existing Tier-3 DCT block
        // pass.
        s = s.with(AnalysisFeature::InfoWeightMean);
        s = s.with(AnalysisFeature::InfoWeightP90);
        // Spectral slope β (Field 1987 1/f^β fit) — reads the same
        // per-block luma AC coefficients as `HighFreqEnergyRatio`.
        s = s.with(AnalysisFeature::SpectralSlopeY);
    }
    s
};

/// Subset of [`TIER3_FEATURES`] whose computation requires the full
/// per-block DCT pass (`tier3::dct_stats`). Excludes
/// [`AnalysisFeature::LumaHistogramEntropy`] which comes from the
/// cheap luma-histogram pass alone (the previously co-cheap
/// `LineArtScore` was retired with the `composites` feature pre-cull).
///
/// The dispatcher uses this to set the `DCT` const-bool gate on
/// `populate_tier3<const DCT: bool>` — when false, the
/// ~0.97 ms-per-Mpx DCT pass is skipped entirely, leaving callers who
/// asked for just histogram entropy / line-art on the cheap path.
/// Compile-time const-folding ensures the unused branch contributes
/// zero code in the monomorphized variant.
#[allow(unused_mut, unused_assignments)]
pub(crate) const DCT_NEEDED_BY: FeatureSet = {
    let mut s = FeatureSet::new();
    s = s.with(AnalysisFeature::HighFreqEnergyRatio);
    {
        s = s.with(AnalysisFeature::DctCompressibilityY);
        s = s.with(AnalysisFeature::DctCompressibilityUV);
        s = s.with(AnalysisFeature::PatchFraction);
        s = s.with(AnalysisFeature::AqMapMean);
        s = s.with(AnalysisFeature::AqMapStd);
        s = s.with(AnalysisFeature::NoiseFloorY);
        s = s.with(AnalysisFeature::NoiseFloorUV);
        s = s.with(AnalysisFeature::GradientFraction);
        s = s.with(AnalysisFeature::PatchFractionFast);
        s = s.with(AnalysisFeature::QuantSurvivalY);
        s = s.with(AnalysisFeature::QuantSurvivalUv);
        // Percentile variants (#49) — same per-block source data
        // as the means; gate the DCT pass on them too.
        s = s.with(AnalysisFeature::AqMapP50);
        s = s.with(AnalysisFeature::AqMapP75);
        s = s.with(AnalysisFeature::AqMapP90);
        s = s.with(AnalysisFeature::AqMapP95);
        s = s.with(AnalysisFeature::AqMapP99);
        s = s.with(AnalysisFeature::NoiseFloorYP25);
        s = s.with(AnalysisFeature::NoiseFloorYP50);
        s = s.with(AnalysisFeature::NoiseFloorYP75);
        s = s.with(AnalysisFeature::NoiseFloorYP90);
        s = s.with(AnalysisFeature::NoiseFloorUvP25);
        s = s.with(AnalysisFeature::NoiseFloorUvP50);
        s = s.with(AnalysisFeature::NoiseFloorUvP75);
        s = s.with(AnalysisFeature::NoiseFloorUvP90);
        s = s.with(AnalysisFeature::QuantSurvivalYP10);
        s = s.with(AnalysisFeature::QuantSurvivalYP25);
        s = s.with(AnalysisFeature::QuantSurvivalYP50);
        s = s.with(AnalysisFeature::QuantSurvivalYP75);
        s = s.with(AnalysisFeature::QuantSurvivalUvP10);
        s = s.with(AnalysisFeature::QuantSurvivalUvP25);
        s = s.with(AnalysisFeature::QuantSurvivalUvP50);
        s = s.with(AnalysisFeature::QuantSurvivalUvP75);
        // HVS info-weight (2026-05-17) — needs the per-block luma
        // 8×8 array, which is only built inside `dct_stats`.
        s = s.with(AnalysisFeature::InfoWeightMean);
        s = s.with(AnalysisFeature::InfoWeightP90);
        // Spectral slope β needs the per-block luma DCT coefficients
        // produced only inside `dct_stats`.
        s = s.with(AnalysisFeature::SpectralSlopeY);
    }
    s
};

pub(crate) const ALPHA_FEATURES: FeatureSet = FeatureSet::new()
    .with(AnalysisFeature::AlphaPresent)
    .with(AnalysisFeature::AlphaUsedFraction)
    .with(AnalysisFeature::AlphaBimodalScore);

/// Source-direct depth tier. Reads source samples without going
/// through `RowConverter` so HDR / wide-gamut / high-bit-depth signals
/// survive the analysis. All members are experimental in 0.1.0; the
/// set is empty when the cargo feature is off, which makes the depth-
/// tier dispatch never fire in default builds.
#[allow(unused_mut, unused_assignments)]
pub(crate) const DEPTH_FEATURES: FeatureSet = {
    let mut s = FeatureSet::new();
    #[cfg(feature = "hdr")]
    {
        s = s.with(AnalysisFeature::PeakLuminanceNits);
        s = s.with(AnalysisFeature::P99LuminanceNits);
        s = s.with(AnalysisFeature::HdrHeadroomStops);
        s = s.with(AnalysisFeature::HdrPixelFraction);
        s = s.with(AnalysisFeature::WideGamutPeak);
        s = s.with(AnalysisFeature::WideGamutFraction);
        s = s.with(AnalysisFeature::EffectiveBitDepth);
        s = s.with(AnalysisFeature::HdrPresent);
        s = s.with(AnalysisFeature::GamutCoverageSrgb);
        s = s.with(AnalysisFeature::GamutCoverageP3);
        s = s.with(AnalysisFeature::HighlightLumaMean);
        s = s.with(AnalysisFeature::HighlightLumaStd);
        s = s.with(AnalysisFeature::HighlightChromaMean);
        s = s.with(AnalysisFeature::HighlightChromaStd);
        s = s.with(AnalysisFeature::HighlightEdgeCount);
        s = s.with(AnalysisFeature::HighlightOrientationRatio);
    }
    s
};

#[allow(unused_mut, unused_assignments)]
// DERIVED_FEATURES is empty after the composite-likelihood deletion
// (#6, #59). Kept for now so the dispatch wiring compiles; eligible
// for full removal once the derived-likelihood call site in
// `tier3::compute_derived_likelihoods` is collapsed away.
pub(crate) const DERIVED_FEATURES: FeatureSet = FeatureSet::new();

// --- Derived-feature dependency closures ----------------------------
//
// After the composite-likelihood deletion these collapse to their
// underlying tier supersets. Kept as named aliases so the dispatch
// axes don't need a second sweep.

pub(crate) const T3_NEEDED_BY: FeatureSet = TIER3_FEATURES;
pub(crate) const PAL_NEEDED_BY: FeatureSet = PALETTE_FEATURES;

// `RawAnalysis` and `into_results` are generated by the
// `features_table!` invocation at the top of this file.

// ---------------------- AnalysisQuery ----------------------------

/// A request to the analyzer: what features to compute.
///
/// Opaque — the only public knob is the [`FeatureSet`]. Tier sampling
/// budgets (`pixel_budget`, `hf_max_blocks`) are **invariants of the
/// crate**, not per-call knobs: the convergence-trained defaults are
/// the only values that ship, and shipped oracle / threshold tables
/// are calibrated against them. Refining them is a release-level
/// decision, not a caller decision.
///
/// Use [`Self::new`] to build. There is intentionally no `Default`,
/// no fluent budget setters, and no `full()` shortcut — callers must
/// enumerate the features they need, and "compute everything" must be
/// expressed by enumerating every feature explicitly. The runtime
/// dispatcher uses the requested set to skip entire passes whose
/// outputs aren't needed.
#[derive(Clone, Debug)]
pub struct AnalysisQuery {
    features: FeatureSet,
    linear_light: bool,
    diffuse_white_clip: bool,
    matte: Option<zenpixels::Color>,
}

impl AnalysisQuery {
    /// Build a query for `features`.
    ///
    /// `features` typically comes from `const`-context union of each
    /// codec's preset, e.g. `JPEG_FEATURES.union(WEBP_FEATURES)`.
    pub const fn new(features: FeatureSet) -> Self {
        Self {
            features,
            linear_light: false,
            diffuse_white_clip: false,
            matte: None,
        }
    }

    /// The feature set this query asks for.
    pub const fn features(&self) -> FeatureSet {
        self.features
    }

    /// Opt into **linear-light** computation of the content-tier features.
    ///
    /// **Opt-in (off by default).** The default analyzer runs tier 1/2/3 +
    /// palette on gamma-encoded code values (transfer-blind). When set, the row
    /// stream becomes `RowStream::new_normalized_linear`: every source — any
    /// layout / bit depth / transfer (sRGB, PQ, HLG) — is decoded to linear,
    /// anchored to the signaled `diffuse_white`, and re-emitted in the display
    /// range, so **every content tier reads the same envelope-normalized bytes in
    /// its existing combined pass**. All the luminance / contrast / chroma / edge
    /// / texture features are therefore computed in linear light, not just
    /// `Variance`. Flipping it changes feature *values* and would invalidate
    /// fitted thresholds / models, so callers opt in per-call and re-validate.
    /// (The source-direct depth tier is unaffected — it already reads HDR signals
    /// straight from the source.)
    pub const fn with_linear_light(mut self, on: bool) -> Self {
        self.linear_light = on;
        self
    }

    /// Whether [`Self::with_linear_light`] was requested.
    pub const fn linear_light(&self) -> bool {
        self.linear_light
    }

    /// Opt into **clipping the content tiers at diffuse white** (only meaningful
    /// together with [`with_linear_light`](Self::with_linear_light)).
    ///
    /// When set, the linear-light row stream clamps each pixel's anchored-linear
    /// value at diffuse white (`1.0`) before the sRGB OETF, so super-white HDR
    /// highlights flatten to display-white and the content-tier features (variance,
    /// edges, DCT, chroma, …) stay **SDR-invariant** instead of extending with the
    /// highlights. The HDR signal is then carried separately by the depth tier's
    /// `highlight_*` descriptors — the "clip-and-separate" representation, which is
    /// better-conditioned for a downstream picker than entangling the highlight
    /// extension into every content feature. Off by default; no effect without
    /// `with_linear_light(true)` and none on the gamma path.
    pub const fn with_diffuse_white_clip(mut self, on: bool) -> Self {
        self.diffuse_white_clip = on;
        self
    }

    /// Whether [`Self::with_diffuse_white_clip`] was requested.
    pub const fn diffuse_white_clip(&self) -> bool {
        self.diffuse_white_clip
    }

    /// Composite meaningful source alpha (`Straight` or `Premultiplied`,
    /// unless proven opaque via `SampleClaims`) onto `matte` row-by-row via
    /// `zenpixels-convert` (`AlphaPolicy::CompositeOnto`) before running the
    /// RGB content tiers (Tier 1/2/3, Palette, XYB, grayscale).
    ///
    /// Source-direct alpha features (`AlphaPresent`, `AlphaUsedFraction`,
    /// `AlphaBimodalScore`) and `tier_depth` continue to inspect the original
    /// unmatted source pixels. When `matte` is `None` (default), or when the
    /// source carries no meaningful alpha, the zero-copy / SIMD strip fast
    /// paths run unchanged.
    pub const fn with_matte(mut self, matte: Option<zenpixels::Color>) -> Self {
        self.matte = matte;
        self
    }

    /// The matte color set via [`Self::with_matte`], or `None` when alpha is
    /// discarded rather than composited.
    pub const fn matte(&self) -> Option<zenpixels::Color> {
        self.matte
    }

    /// Opaque digest of the **value-affecting** analysis config, recorded in
    /// an offer's provenance and the model's training metadata. The consumer
    /// checks configuration compatibility separately: contract requests match
    /// qualified names and do not automatically compare this digest.
    ///
    /// Two passes that share this hash compute every feature identically (given
    /// the same image + same crate `major.minor` + same `feature_defs_version`);
    /// two that differ may not. `0` is the **canonical default** (gamma, no mode
    /// flags). Only equality is meaningful; a missing model stamp is not itself
    /// proof that its training used the default configuration.
    ///
    /// What's hashed: the caller-settable flags that change a feature's *value*
    /// for a fixed name — [`linear_light`](Self::linear_light),
    /// [`diffuse_white_clip`](Self::diffuse_white_clip), and
    /// [`matte`](Self::matte). What's **not**: the
    /// [`features`](Self::features) set (that's "which features," handled by the
    /// offer's names, not "what value") and the crate-internal sampling budgets
    /// (those are invariants folded into `feature_defs_version`). A flag mixes in
    /// only when it *deviates from its default*, so the canonical default stays
    /// `0` as new flags land. The byte layout may grow across releases, but it is
    /// stable within a `major.minor`. A caller comparing configurations across
    /// versions must establish that their digest definitions remain compatible.
    #[must_use]
    pub const fn config_hash(&self) -> u64 {
        // FNV-1a over the non-default value-affecting flags.
        const PRIME: u64 = 0x0000_0100_0000_01b3;
        let mut h: u64 = 0xcbf2_9ce4_8422_2325; // offset basis
        let mut any = false;
        if self.linear_light {
            h = (h ^ 0x01).wrapping_mul(PRIME);
            any = true;
        }
        if self.diffuse_white_clip {
            h = (h ^ 0x02).wrapping_mul(PRIME);
            any = true;
        }
        if let Some(c) = self.matte {
            h = (h ^ 0x03).wrapping_mul(PRIME);
            let mut ch = 0;
            while ch < 3 {
                // Canonicalize -0.0 to +0.0 so equal matte colors hash identically.
                let bits = if c.rgb_linear[ch] == 0.0 {
                    0u32
                } else {
                    c.rgb_linear[ch].to_bits()
                };
                let bytes = bits.to_le_bytes();
                let mut i = 0;
                while i < 4 {
                    h = (h ^ bytes[i] as u64).wrapping_mul(PRIME);
                    i += 1;
                }
                ch += 1;
            }
            let p_tag: u64 = match c.primaries {
                zenpixels::Primaries::Bt709 => 1,
                zenpixels::Primaries::Bt470M => 2,
                zenpixels::Primaries::Bt470Bg => 3,
                zenpixels::Primaries::Bt601 => 4,
                zenpixels::Primaries::Smpte240M => 5,
                zenpixels::Primaries::GenericFilm => 6,
                zenpixels::Primaries::Bt2020 => 7,
                zenpixels::Primaries::Xyz => 8,
                zenpixels::Primaries::DciP3 => 9,
                zenpixels::Primaries::DisplayP3 => 10,
                zenpixels::Primaries::Ebu3213 => 11,
                zenpixels::Primaries::AdobeRgb => 12,
                zenpixels::Primaries::Unknown => 13,
                _ => 255,
            };
            h = (h ^ p_tag).wrapping_mul(PRIME);
            any = true;
        }
        // future value-affecting flags mix in here (on deviation from default).
        if any { h } else { 0 }
    }
}

/// Crate-internal: the canonical sampling budgets.
///
/// These are **not** exposed on [`AnalysisQuery`]. They're invariants
/// the crate maintains so shipped oracle / threshold tables stay
/// calibrated. Updating them is a release-level decision (with a
/// retrain or recalibration of every downstream consumer); callers
/// don't get to override per-call.
///
/// Tests / oracle re-extraction that genuinely need different
/// sampling go through the `__internal_with_overrides` ctor —
/// double-underscored, `#[doc(hidden)]`, **not** a stable API.
pub(crate) const DEFAULT_PIXEL_BUDGET: usize = 500_000;
pub(crate) const DEFAULT_HF_MAX_BLOCKS: usize = 1024;

/// A recommended **pre-standardization transform** for a feature, from its
/// structural value distribution — *not* corpus-dependent.
///
/// zenanalyze emits raw feature values (it surfaces signals; the consumer
/// decides). But the *shape* of each feature's distribution is structural:
/// `variance` is a sum-of-squares (heavy-tailed on any corpus), a `*_fraction`
/// is bounded `[0, 1]`, a dimension is a strictly-positive wide-range count. A
/// model fitter should apply this transform before z-scoring — bakes that skip
/// it leave heavy-tailed features dominating the gradient — or override
/// per-corpus when its own ablation finds better. Variant names match the common
/// `FEATURE_TRANSFORMS` vocabulary, so [`Self::as_str`] drops straight into a
/// trainer config.
///
/// This is the structural *floor* every per-codec bake converged on (dimensions
/// → `log`, the variance / laplacian / edge-slope family → `log1p`); per-feature
/// sweep refinement (winsor / clip / quantile) stays a consumer concern.
#[non_exhaustive]
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
pub enum TransformHint {
    /// Already well-scaled — bounded fractions / ratios, small counts, booleans,
    /// the in-`[0, 1]` gamut & highlight-chroma/orientation descriptors.
    Identity,
    /// `log1p(x) = ln(1 + x)` — heavy-tailed non-negative magnitudes that can be
    /// `0` (variance, laplacian-variance, DCT energies, edge-slope, highlight
    /// luma stats).
    Log1p,
    /// `ln(x)` — strictly-positive wide-dynamic-range quantities (pixel
    /// dimensions, luminance nits).
    Log,
    /// `sign(x) · |x|^(1/3)` — signed, heavy-tailed on both sides (the chroma-luma
    /// covariances).
    SignedCbrt,
}

impl TransformHint {
    /// The transform's canonical name, matching the `FEATURE_TRANSFORMS`
    /// vocabulary used by the zentrain / zenpredict transform layer.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Identity => "identity",
            Self::Log1p => "log1p",
            Self::Log => "log",
            Self::SignedCbrt => "signed_cbrt",
        }
    }
}

impl AnalysisFeature {
    /// The recommended [`TransformHint`] for this feature — the structural
    /// pre-standardization transform a model fitter should default to.
    ///
    /// Keyed on the stable [`id`](Self::id), so the table needs no `cfg` gating:
    /// ids of features compiled out of this build simply never occur (the value
    /// you call this on is always a compiled-in variant).
    #[must_use]
    pub const fn recommended_transform(self) -> TransformHint {
        match self.id() {
            // Strictly-positive wide-dynamic-range → log.
            56 | 58 | 59 // pixel_count, min_dim, max_dim
            | 32 | 33 // peak_luminance_nits, p99_luminance_nits
            => TransformHint::Log,
            // Heavy-tailed non-negative magnitudes (can be 0) → log1p.
            0 | 8 | 9 // variance, laplacian_variance, variance_spread
            | 81 | 82 | 83 | 84 | 85 | 105 | 106 | 107 // laplacian_variance pcts + peak
            | 50 | 42 // edge_slope_stdev, aq_map_std
            | 21 | 22 // dct_compressibility_y / _uv
            | 212 | 213 // highlight_luma_mean / _std
            => TransformHint::Log1p,
            // Signed, heavy-tailed both sides → signed cube-root.
            132 | 133 // chroma_luma_covariance_cb / _cr
            => TransformHint::SignedCbrt,
            _ => TransformHint::Identity,
        }
    }
}

#[doc(hidden)]
impl AnalysisQuery {
    /// **Unstable. Tests / oracle re-extraction only.** Lets the
    /// caller override the otherwise-invariant sampling budgets. No
    /// stability guarantee — may be removed or renamed at any time.
    /// Production code that calls this is wrong; if you think you
    /// need it, file an issue describing the use case.
    pub fn __internal_with_overrides(
        features: FeatureSet,
        pixel_budget: usize,
        hf_max_blocks: usize,
    ) -> InternalQuery {
        InternalQuery {
            features,
            pixel_budget,
            hf_max_blocks,
        }
    }
}

/// **Unstable.** Backdoor for oracle / convergence-study work that
/// needs non-default sampling budgets. Constructed only via
/// [`AnalysisQuery::__internal_with_overrides`]; consumed by an
/// internal entry point that public callers don't see.
#[doc(hidden)]
pub struct InternalQuery {
    pub(crate) features: FeatureSet,
    pub(crate) pixel_budget: usize,
    pub(crate) hf_max_blocks: usize,
}

// ---------------------- AnalysisResults ---------------------------

/// Image geometry — width / height / megapixels / aspect ratio.
/// Returned alongside [`AnalysisResults`] regardless of which features
/// were requested (it's a property of the input, not the analysis).
#[derive(Copy, Clone, Debug)]
pub struct ImageGeometry {
    width: u32,
    height: u32,
}

impl ImageGeometry {
    /// Construct from raw width/height. Crate-internal entry; public
    /// callers receive `ImageGeometry` from [`AnalysisResults::geometry`]
    /// rather than building it themselves.
    pub(crate) const fn new(width: u32, height: u32) -> Self {
        Self { width, height }
    }

    /// Image width in pixels.
    pub const fn width(self) -> u32 {
        self.width
    }
    /// Image height in pixels.
    pub const fn height(self) -> u32 {
        self.height
    }
    /// `width × height` as `u64` to avoid overflow on giant images.
    pub const fn pixels(self) -> u64 {
        self.width as u64 * self.height as u64
    }
    /// `pixels / 1e6` as f32. Lossy for >2²⁴ MP (>16 trillion pixels).
    pub fn megapixels(self) -> f32 {
        self.pixels() as f32 / 1_000_000.0
    }
    /// `width / max(1, height)`. Returns 0 if height is 0.
    pub fn aspect_ratio(self) -> f32 {
        if self.height == 0 {
            0.0
        } else {
            self.width as f32 / self.height as f32
        }
    }
}

/// Opaque container for one analysis pass's outputs.
///
/// Query individual features with [`Self::get`], passing the
/// [`AnalysisFeature`] you want. Returns `None` if:
/// - The feature wasn't in the requested set, or
/// - The feature is retired, or
/// - The pass that produces it failed (e.g. image too small).
///
/// Storage is opaque — internally a sparse `Vec<(AnalysisFeature,
/// FeatureValue)>` sized to the requested set, **no over-allocation**.
/// Future versions may switch the backing layout (packed parallel
/// arrays, sorted slice, etc.) without breaking the public API.
pub struct AnalysisResults {
    requested: FeatureSet,
    geometry: ImageGeometry,
    source_format: zenpixels::PixelFormat,
    source_planar_layout: Option<zenpixels::PlanarLayout>,
    /// One entry per *populated* feature, sorted ascending by
    /// `AnalysisFeature::id`. Vec capacity is preallocated to
    /// `requested.len()` so the analyzer's `set` calls never realloc.
    /// Lookup by linear scan over up to ~30 entries (one cache line).
    values: Vec<(AnalysisFeature, FeatureValue)>,
}

impl AnalysisResults {
    /// Build an empty `AnalysisResults` for the given `requested` set,
    /// image geometry, and source descriptor. Crate-internal — public
    /// callers receive results from `analyze_features`, never
    /// construct them directly.
    pub(crate) fn new(
        requested: FeatureSet,
        geometry: ImageGeometry,
        source_format: zenpixels::PixelFormat,
        source_planar_layout: Option<zenpixels::PlanarLayout>,
    ) -> Self {
        Self {
            requested,
            geometry,
            source_format,
            source_planar_layout,
            values: Vec::with_capacity(requested.len() as usize),
        }
    }

    /// Crate-internal: write a value.
    ///
    /// `debug_assert!`s that `f` is in the requested set — analyzer
    /// code is wrong if it tries to store unrequested features (the
    /// dispatcher should have skipped that work entirely). In release
    /// the call silently no-ops to avoid storing data the caller
    /// didn't ask for.
    ///
    /// If `f` is already present (e.g. a tier wrote it twice), the
    /// later value wins; the entry stays sorted by id.
    pub(crate) fn set(&mut self, f: AnalysisFeature, v: impl Into<FeatureValue>) {
        debug_assert!(
            self.requested.contains(f),
            "analyzer wrote unrequested feature {:?} (id={}) — dispatcher gating is broken",
            f,
            f.id()
        );
        if !self.requested.contains(f) {
            return;
        }
        let v = v.into();
        // Skip the `f32::NAN` sentinel. Tiers emit NaN to signal
        // "this feature is unreliable for this image" (e.g. percentile
        // features below their per-feature minimum-sample-count floor;
        // see issue #49). Keeping NaN out of the public results forces
        // the codec's OOD-fallback path on those inputs rather than
        // silently propagating noisy point estimates as if they were
        // real signal. Picker-side `first_out_of_distribution(...)`
        // would also catch the NaN, but skipping at the writer level
        // is the cleaner safety contract: the absence is the signal.
        if let FeatureValue::F32(x) = v
            && x.is_nan()
        {
            return;
        }
        // Insertion-sort by id. Up to ~30 entries; binary search +
        // memmove would be the same cost as a linear walk here.
        let mut i = 0;
        while i < self.values.len() {
            match self.values[i].0.id().cmp(&f.id()) {
                core::cmp::Ordering::Less => i += 1,
                core::cmp::Ordering::Equal => {
                    self.values[i].1 = v;
                    return;
                }
                core::cmp::Ordering::Greater => break,
            }
        }
        self.values.insert(i, (f, v));
    }

    /// The feature set the caller asked for. Useful for asserting
    /// "did the analyzer compute what I asked for" or for joining
    /// results from multiple analyses.
    pub const fn requested(&self) -> FeatureSet {
        self.requested
    }

    /// Image geometry for the analysed input.
    pub const fn geometry(&self) -> ImageGeometry {
        self.geometry
    }

    /// The source [`zenpixels::PixelFormat`] the analyzer ingested (or the
    /// derived interleaved format for a planar input).
    ///
    /// Codecs read this to drive bit-depth, primaries, transfer-function,
    /// color-model, alpha-mode, and signal-range encode decisions.
    #[inline]
    pub fn source_format(&self) -> &zenpixels::PixelFormat {
        &self.source_format
    }

    /// The source [`zenpixels::PlanarLayout`] when the analyzer ingested a
    /// [`zenpixels::PlanarView`], or `None` for packed interleaved inputs.
    #[inline]
    pub fn source_planar_layout(&self) -> Option<&zenpixels::PlanarLayout> {
        self.source_planar_layout.as_ref()
    }

    /// Look up one feature's value. `None` if not requested, retired,
    /// or computation failed.
    #[inline]
    pub fn get(&self, f: AnalysisFeature) -> Option<FeatureValue> {
        // Linear scan — Vec is sorted by id but at ≤ 30 entries the
        // branch-predictor handles a linear walk faster than a
        // binary search.
        self.values.iter().find(|(k, _)| *k == f).map(|(_, v)| *v)
    }

    /// Convenience: get and coerce to `f32`. Returns `None` if the
    /// feature isn't present, or `Some(0.0)` for `Bool(false)`,
    /// `Some(1.0)` for `Bool(true)`, `Some(n as f32)` for `U32(n)`.
    /// Callers that want strict typed access should use
    /// [`Self::get`] + [`FeatureValue::as_f32`] (or `as_u32` /
    /// `as_bool`).
    #[inline]
    pub fn get_f32(&self, f: AnalysisFeature) -> Option<f32> {
        self.get(f).map(FeatureValue::to_f32)
    }

    /// Pack the populated features as `(stable_id, f32_value)` pairs, sorted
    /// ascending by id.
    ///
    /// This is the **version-stable wire form** of a results object. Each
    /// pair's `u16` is [`AnalysisFeature::id`], which follows the
    /// retired-keeps-its-slot rule (a retired feature's id is never reused;
    /// new features get fresh ids). So a blob packed by one zenanalyze
    /// version is readable by any other via [`Self::from_packed`] — features
    /// the reader doesn't know are skipped, and the reader checks for the
    /// ones it needs with [`Self::require`]. Crossing a crate boundary as
    /// this plain `(u16, f32)` data (rather than as an `AnalysisResults`
    /// value) is also how two crates pinned to **semver-incompatible**
    /// zenanalyze versions can hand each other analysis output without a
    /// type clash.
    ///
    /// Carries feature **values only** — not image geometry or the source
    /// pixel descriptor. Values are the lossless [`FeatureValue::to_f32`]
    /// view, so integral / boolean features round-trip exactly through
    /// `f32` (e.g. `Bool(true) → 1.0`).
    #[must_use]
    pub fn pack(&self) -> Vec<(u16, f32)> {
        self.values
            .iter()
            .map(|(f, v)| (f.id(), v.to_f32()))
            .collect()
    }

    /// Reconstruct a results object from [`Self::pack`]ed pairs, for feature
    /// lookup ([`Self::get`], [`Self::get_f32`], [`Self::require`]).
    ///
    /// Lets a consumer (e.g. a codec picker) accept pre-computed features and
    /// skip re-running analysis. Pairs whose id is unknown to **this** build
    /// (a feature added in a newer version, or one this build didn't compile
    /// in) are skipped — that tolerance is what makes the format survive
    /// across major versions. Use [`Self::require`] afterwards to assert the
    /// features you actually need are present.
    ///
    /// Reconstructs values as [`FeatureValue::F32`] (the `to_f32` view; a
    /// later typed [`Self::get`] on an integral feature returns `F32`, not the
    /// original variant). [`Self::geometry`] reads as `0×0` and
    /// [`Self::source_format`] as `RGB8_SRGB` — the packed form carries
    /// neither; treat a `from_packed` result as a feature table, not an image
    /// descriptor.
    ///
    /// # Errors
    /// [`PackError::DuplicateId`] if a known id appears twice, or
    /// [`PackError::NonFiniteValue`] if a value is NaN / ±∞.
    pub fn from_packed(pairs: &[(u16, f32)]) -> Result<Self, PackError> {
        let mut values: Vec<(AnalysisFeature, FeatureValue)> = Vec::with_capacity(pairs.len());
        let mut requested = FeatureSet::new();
        for &(id, v) in pairs {
            // Unknown id → a feature this build doesn't define. Skip it: that
            // forward-tolerance is the whole point of an id-keyed wire form.
            let Some(f) = AnalysisFeature::from_u16(id) else {
                continue;
            };
            if !v.is_finite() {
                return Err(PackError::NonFiniteValue(id));
            }
            if values.iter().any(|(k, _)| *k == f) {
                return Err(PackError::DuplicateId(id));
            }
            values.push((f, FeatureValue::F32(v)));
            requested = requested.with(f);
        }
        values.sort_by_key(|(f, _)| f.id());
        Ok(Self {
            requested,
            geometry: ImageGeometry::new(0, 0),
            source_format: zenpixels::PixelFormat::RGB8_SRGB,
            source_planar_layout: None,
            values,
        })
    }

    /// Assert that every feature in `needed` is present, returning the ids of
    /// any that are missing.
    ///
    /// Works on any results object — freshly analyzed or [`Self::from_packed`].
    /// A consumer that requires a fixed feature set (e.g. a picker's input
    /// vector) calls this on packed input so a caller that supplied an
    /// incomplete pack gets a clear error instead of silently-zeroed inputs.
    ///
    /// # Errors
    /// [`MissingFeatures`] listing the absent ids if any `needed` feature is
    /// not present.
    pub fn require(&self, needed: FeatureSet) -> Result<(), MissingFeatures> {
        let missing: Vec<u16> = needed
            .iter()
            .filter(|f| self.get(*f).is_none())
            .map(AnalysisFeature::id)
            .collect();
        if missing.is_empty() {
            Ok(())
        } else {
            Err(MissingFeatures { missing })
        }
    }
}

/// Error from [`AnalysisResults::from_packed`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PackError {
    /// A known feature id appeared more than once in the packed pairs.
    DuplicateId(u16),
    /// A packed value was non-finite (NaN or ±∞).
    NonFiniteValue(u16),
}

impl core::fmt::Display for PackError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::DuplicateId(id) => write!(f, "duplicate feature id {id} in packed input"),
            Self::NonFiniteValue(id) => {
                write!(f, "non-finite value for feature id {id} in packed input")
            }
        }
    }
}

impl std::error::Error for PackError {}

/// Returned by [`AnalysisResults::require`] when one or more needed features
/// are absent. `missing` holds their stable ids.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MissingFeatures {
    /// Stable ids of the features that were requested but not present.
    pub missing: Vec<u16>,
}

impl core::fmt::Display for MissingFeatures {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "missing {} required feature(s): {:?}",
            self.missing.len(),
            self.missing
        )
    }
}

impl std::error::Error for MissingFeatures {}

impl core::fmt::Debug for AnalysisResults {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let mut d = f.debug_struct("AnalysisResults");
        d.field("requested", &self.requested);
        d.field("geometry", &self.geometry);
        for (feature, v) in &self.values {
            d.field(feature.name(), v);
        }
        d.finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn feature_set_basic_ops() {
        let a = FeatureSet::just(AnalysisFeature::Variance);
        let b = FeatureSet::just(AnalysisFeature::EdgeDensity);
        let u = a.union(b);
        assert!(u.contains(AnalysisFeature::Variance));
        assert!(u.contains(AnalysisFeature::EdgeDensity));
        // Pick a third unrelated variant to spot-check non-membership.
        // ChromaComplexity is unflagged so the test compiles regardless
        // of the experimental feature gate.
        assert!(!u.contains(AnalysisFeature::ChromaComplexity));
        assert_eq!(u.len(), 2);
        assert!(a.intersects(u));
        assert!(u.contains_all(a));
        assert!(!a.contains_all(u));
    }

    #[test]
    fn feature_value_roundtrip() {
        let v: FeatureValue = 1.5f32.into();
        assert_eq!(v.as_f32(), Some(1.5));
        assert_eq!(v.as_u32(), None);
        assert_eq!(v.to_f32(), 1.5);

        let v: FeatureValue = 7u32.into();
        assert_eq!(v.as_u32(), Some(7));
        assert_eq!(v.to_f32(), 7.0);

        let v: FeatureValue = true.into();
        assert_eq!(v.as_bool(), Some(true));
        assert_eq!(v.to_f32(), 1.0);
    }

    /// Discriminant ids that have been retired and reserved — `from_u16`
    /// must return `None` for these so callers don't get a value at a
    /// slot whose meaning has changed.
    const RESERVED_RETIRED_IDS: &[u16] = &[
        // id 11 was `DistinctColorBinsChao1`, removed pre-0.1.0.
        11,
        // ids 27, 28, 29, 45 were `TextLikelihood` /
        // `ScreenContentLikelihood` / `NaturalLikelihood` /
        // `LineArtScore` — composites flag deleted; stable ids reserved.
        27, 28, 29, 45,
        // ids 64, 66 were `BlockMisalignment16` / `BlockMisalignment64`
        // — collapsed into `_8` / `_32` anchors at Spearman 0.96 / 0.998
        // on zenavif's non-power-of-2 corpus.
        64, 66,
        // ids 94..100 were 7 of the 11 mathematical transforms of
        // `feat_pixel_count` (log2 / log10 / log_pixels_rounded /
        // sqrt_pixels / log_bitmap_bytes / log_min_dim / log_max_dim).
        // These ARE recoverable by a tiny MLP (constant-factor
        // scalings of `LogPixels`, or rgb8-channel-constant scalings
        // of `PixelCount`).
        94, 95, 96, 97, 98, 99, 100,
        // id 104 was `LogPaddedPixels64`, retired 2026-05-02 after the
        // LOO retrain showed adding it dropped zenwebp argmin accuracy
        // by 13.6pp — the largest negative contribution in the
        // experiment. The {8,16,32} triplet covers JPEG / WebP / JXL
        // transform grids; 64×64 was AV1-only and aliased to LogPixels
        // at our data scale.
        104,
        // ids 117, 118, 119 were `ChromaKurtosis` /
        // `UniformitySmooth` / `FlatColorSmooth` — Tier-0 redundant
        // with existing features on ≥3/4 codecs in the 2026-05-01
        // cross-codec ablation. Stable ids reserved.
        117, 118, 119,
        // id 30 was `IndexedPaletteWidth` (codomain {0, 2, 4, 8}).
        // Replaced 2026-05-02 by `PaletteLog2Size` (id 121, codomain
        // {0, 1..15}) which adds the 1-BPP case for binary content
        // and surfaces JXL palette breakpoints at 9..15.
        30,
    ];

    #[test]
    fn discriminants_round_trip() {
        // Sequential 0..32 with retired-id and cfg-disabled holes.
        // Active variants round-trip through id() / from_u16; retired
        // and cfg-disabled ids return None. Retired ids must always
        // return None (asserted explicitly); cfg-disabled ones either
        // return Some (when the cargo feature is on) or None (when off)
        // — both legal.
        for id in 0..64u16 {
            if RESERVED_RETIRED_IDS.contains(&id) {
                assert!(
                    AnalysisFeature::from_u16(id).is_none(),
                    "id {id} is retired but from_u16 returned Some — \
                     don't recycle retired discriminants"
                );
                continue;
            }
            // cfg-disabled experimental ids legitimately return None.
            if let Some(f) = AnalysisFeature::from_u16(id) {
                assert_eq!(f.id(), id);
            }
        }
        // Reserved gaps + first unused id past the HVS-feature block
        // (ids 132..137), Xyb444ColorLoss at 138, XybBquarterChromaLoss at
        // 139, ChromaSubsampleDctLoss at 140. Bump when new ids land beyond
        // 140. Note 138/139/140 are experimental-gated, so they return None on
        // default builds and Some under `experimental`; here we only assert ids
        // that are unused in BOTH builds.
        assert!(AnalysisFeature::from_u16(122).is_none());
        assert!(AnalysisFeature::from_u16(123).is_none());
        assert!(AnalysisFeature::from_u16(124).is_none());
        assert!(AnalysisFeature::from_u16(141).is_none());
        assert!(AnalysisFeature::from_u16(255).is_none());
    }

    #[test]
    fn analysis_query_constructor_only() {
        // `AnalysisQuery` exposes only the features it was constructed
        // with; sampling budgets are crate invariants, not knobs.
        let q = AnalysisQuery::new(FeatureSet::just(AnalysisFeature::Variance));
        assert!(q.features().contains(AnalysisFeature::Variance));
        assert!(!q.features().contains(AnalysisFeature::EdgeDensity));
    }

    #[test]
    fn config_hash_zero_for_default_nonzero_for_linear_light() {
        // The zenanalyze-api reuse-key digest: default config == 0 so default
        // models/offers interoperate without stamping; linear-light deviates to
        // a stable nonzero so its features never silently reuse against a
        // gamma-trained model. Independent of which features are requested.
        let gamma_a = AnalysisQuery::new(FeatureSet::just(AnalysisFeature::Variance));
        let gamma_b = AnalysisQuery::new(FeatureSet::just(AnalysisFeature::EdgeDensity));
        assert_eq!(gamma_a.config_hash(), 0);
        assert_eq!(
            gamma_b.config_hash(),
            0,
            "config_hash ignores the feature set"
        );

        let linear = gamma_a.with_linear_light(true);
        assert_ne!(
            linear.config_hash(),
            0,
            "linear-light must deviate from default"
        );
        // stable: same config → same hash
        let linear2 =
            AnalysisQuery::new(FeatureSet::just(AnalysisFeature::Variance)).with_linear_light(true);
        assert_eq!(linear.config_hash(), linear2.config_hash());
    }

    #[test]
    fn raw_analysis_round_trip() {
        // Sanity: filling RawAnalysis and translating drops the
        // unrequested fields and keeps the requested ones, with the
        // right typing per feature.
        let raw = RawAnalysis {
            variance: 12.5,
            distinct_color_bins: 4096,
            alpha_present: true,
            edge_density: 0.5, // not requested below
            ..Default::default()
        };

        let requested = FeatureSet::just(AnalysisFeature::Variance)
            .with(AnalysisFeature::DistinctColorBins)
            .with(AnalysisFeature::AlphaPresent);
        let r = raw.into_results(
            requested,
            ImageGeometry::new(64, 64),
            zenpixels::PixelFormat::RGB8_SRGB,
            None,
        );

        assert_eq!(r.get_f32(AnalysisFeature::Variance), Some(12.5));
        assert_eq!(
            r.get(AnalysisFeature::DistinctColorBins),
            Some(FeatureValue::U32(4096))
        );
        assert_eq!(
            r.get(AnalysisFeature::AlphaPresent),
            Some(FeatureValue::Bool(true))
        );
        // Was zeroed by Default and never requested → None.
        assert_eq!(r.get(AnalysisFeature::EdgeDensity), None);
    }

    #[test]
    fn supported_set_covers_all_active_variants() {
        // Every active variant must round-trip through SUPPORTED.
        // Skip both retired ids (RESERVED_RETIRED_IDS) and ids whose
        // variants are cfg-gated out of this build — `from_u16` already
        // returns `None` for both kinds of holes, so a single
        // `if let Some(f) = …` walk handles them uniformly.
        let mut active = 0u32;
        // Iterate past the highlight-descriptor block (max id 217,
        // HighlightOrientationRatio — ids 212–217, the dense-percentile
        // branch reserves 122–211). Bump the upper bound when new ids
        // land — `assert_eq!` below catches drift between
        // SUPPORTED.len() and this loop's walked range.
        for id in 0..218u16 {
            if RESERVED_RETIRED_IDS.contains(&id) {
                continue;
            }
            let Some(f) = AnalysisFeature::from_u16(id) else {
                // cfg-disabled experimental variant — legitimately
                // absent in this build.
                continue;
            };
            assert!(
                FeatureSet::SUPPORTED.contains(f),
                "{:?} (id={}) is missing from FeatureSet::SUPPORTED",
                f,
                id
            );
            active += 1;
        }
        assert_eq!(FeatureSet::SUPPORTED.len(), active);
    }

    #[test]
    fn analysis_results_get_and_set() {
        let requested = FeatureSet::just(AnalysisFeature::Variance)
            .with(AnalysisFeature::DistinctColorBins)
            .with(AnalysisFeature::AlphaPresent);
        let mut r = AnalysisResults::new(
            requested,
            ImageGeometry::new(1920, 1080),
            zenpixels::PixelFormat::RGB8_SRGB,
            None,
        );
        // Set values for everything in the requested set, deliberately
        // out of id-order to exercise the insertion-sort.
        r.set(AnalysisFeature::AlphaPresent, true);
        r.set(AnalysisFeature::Variance, 42.0_f32);
        r.set(AnalysisFeature::DistinctColorBins, 1234_u32);
        // Overwrite (later wins)
        r.set(AnalysisFeature::Variance, 43.0_f32);

        assert_eq!(
            r.get(AnalysisFeature::Variance),
            Some(FeatureValue::F32(43.0))
        );
        assert_eq!(
            r.get(AnalysisFeature::DistinctColorBins),
            Some(FeatureValue::U32(1234))
        );
        assert_eq!(
            r.get(AnalysisFeature::AlphaPresent),
            Some(FeatureValue::Bool(true))
        );
        // Requested but never set (no analysis ran) → None.
        // ChromaComplexity is unflagged so the assertion compiles
        // regardless of the experimental cargo feature.
        assert_eq!(r.get(AnalysisFeature::ChromaComplexity), None);
        // Not requested at all → None
        assert_eq!(r.get(AnalysisFeature::EdgeDensity), None);

        // get_f32 coercion
        assert_eq!(r.get_f32(AnalysisFeature::Variance), Some(43.0));
        assert_eq!(r.get_f32(AnalysisFeature::DistinctColorBins), Some(1234.0));
        assert_eq!(r.get_f32(AnalysisFeature::AlphaPresent), Some(1.0));

        // Geometry round-trips
        assert_eq!(r.geometry().width(), 1920);
        assert_eq!(r.geometry().pixels(), 1920 * 1080);
        assert!((r.geometry().aspect_ratio() - 1920.0 / 1080.0).abs() < 1e-6);
    }

    fn sample_results() -> AnalysisResults {
        let requested = FeatureSet::just(AnalysisFeature::Variance)
            .with(AnalysisFeature::DistinctColorBins)
            .with(AnalysisFeature::AlphaPresent);
        let mut r = AnalysisResults::new(
            requested,
            ImageGeometry::new(64, 64),
            zenpixels::PixelFormat::RGB8_SRGB,
            None,
        );
        r.set(AnalysisFeature::Variance, 43.0_f32);
        r.set(AnalysisFeature::DistinctColorBins, 1234_u32);
        r.set(AnalysisFeature::AlphaPresent, true);
        r
    }

    #[test]
    fn recommended_transform_floor() {
        use AnalysisFeature::*;
        // Heavy-tailed magnitudes → log1p.
        assert_eq!(Variance.recommended_transform(), TransformHint::Log1p);
        assert_eq!(
            LaplacianVariance.recommended_transform(),
            TransformHint::Log1p
        );
        assert_eq!(VarianceSpread.recommended_transform(), TransformHint::Log1p);
        // Dimensions (strictly-positive wide range) → log.
        assert_eq!(PixelCount.recommended_transform(), TransformHint::Log);
        assert_eq!(MinDim.recommended_transform(), TransformHint::Log);
        assert_eq!(MaxDim.recommended_transform(), TransformHint::Log);
        // A bounded fraction is already well-scaled → identity.
        assert_eq!(EdgeDensity.recommended_transform(), TransformHint::Identity);
        // Names match the FEATURE_TRANSFORMS vocabulary.
        assert_eq!(TransformHint::Identity.as_str(), "identity");
        assert_eq!(TransformHint::Log1p.as_str(), "log1p");
        assert_eq!(TransformHint::Log.as_str(), "log");
        assert_eq!(TransformHint::SignedCbrt.as_str(), "signed_cbrt");
    }

    #[test]
    fn pack_then_from_packed_round_trips_the_f32_view() {
        let r = sample_results();
        let packed = r.pack();
        // Packed pairs are id-sorted and carry the to_f32 view.
        assert_eq!(packed.len(), 3);
        assert!(packed.windows(2).all(|w| w[0].0 < w[1].0));

        let r2 = AnalysisResults::from_packed(&packed).expect("round-trip");
        assert_eq!(r2.get_f32(AnalysisFeature::Variance), Some(43.0));
        assert_eq!(r2.get_f32(AnalysisFeature::DistinctColorBins), Some(1234.0));
        assert_eq!(r2.get_f32(AnalysisFeature::AlphaPresent), Some(1.0));
        // Integral/bool collapse to the F32 view (documented).
        assert_eq!(
            r2.get(AnalysisFeature::DistinctColorBins),
            Some(FeatureValue::F32(1234.0))
        );
        // Geometry/descriptor are NOT carried — read as the documented sentinels.
        assert_eq!(r2.geometry().width(), 0);
    }

    #[test]
    fn from_packed_skips_ids_unknown_to_this_build() {
        // A pack from a newer version may carry ids this build doesn't define.
        // 60000 is well past any real feature id → skipped, not an error.
        let pairs = [(AnalysisFeature::Variance.id(), 5.0_f32), (60000u16, 99.0)];
        let r = AnalysisResults::from_packed(&pairs).expect("unknown id is skipped");
        assert_eq!(r.get_f32(AnalysisFeature::Variance), Some(5.0));
        assert_eq!(r.pack().len(), 1, "only the known feature survives");
    }

    #[test]
    fn from_packed_rejects_duplicate_and_non_finite() {
        let vid = AnalysisFeature::Variance.id();
        // (AnalysisResults isn't PartialEq, so compare the unwrapped error.)
        assert_eq!(
            AnalysisResults::from_packed(&[(vid, 1.0), (vid, 2.0)]).unwrap_err(),
            PackError::DuplicateId(vid)
        );
        assert_eq!(
            AnalysisResults::from_packed(&[(vid, f32::NAN)]).unwrap_err(),
            PackError::NonFiniteValue(vid)
        );
        assert_eq!(
            AnalysisResults::from_packed(&[(vid, f32::INFINITY)]).unwrap_err(),
            PackError::NonFiniteValue(vid)
        );
    }

    #[test]
    fn require_flags_missing_needed_features() {
        let r = sample_results();
        // All present → Ok.
        assert!(
            r.require(FeatureSet::just(AnalysisFeature::Variance))
                .is_ok()
        );
        // EdgeDensity was never set → reported missing by id.
        let err = r
            .require(FeatureSet::just(AnalysisFeature::Variance).with(AnalysisFeature::EdgeDensity))
            .unwrap_err();
        assert_eq!(err.missing, [AnalysisFeature::EdgeDensity.id()]);
    }

    #[test]
    #[cfg(debug_assertions)]
    #[should_panic(expected = "analyzer wrote unrequested feature")]
    fn set_unrequested_feature_panics_in_debug() {
        let mut r = AnalysisResults::new(
            FeatureSet::just(AnalysisFeature::Variance),
            ImageGeometry::new(64, 64),
            zenpixels::PixelFormat::RGB8_SRGB,
            None,
        );
        // EdgeDensity wasn't requested — debug_assert! must fire.
        r.set(AnalysisFeature::EdgeDensity, 0.0_f32);
    }

    #[test]
    fn feature_set_iter_visits_every_set_member_in_id_order() {
        let s = FeatureSet::just(AnalysisFeature::DistinctColorBins)
            .with(AnalysisFeature::Variance)
            .with(AnalysisFeature::EdgeDensity);
        let collected: Vec<_> = s.iter().collect();
        // Iter is ascending by id; Variance=0, EdgeDensity=1, DistinctColorBins=10.
        assert_eq!(
            collected,
            vec![
                AnalysisFeature::Variance,
                AnalysisFeature::EdgeDensity,
                AnalysisFeature::DistinctColorBins,
            ]
        );

        // SUPPORTED iterates with len == count.
        let n = FeatureSet::SUPPORTED.iter().count();
        assert_eq!(n as u32, FeatureSet::SUPPORTED.len());

        // Empty set yields nothing.
        assert_eq!(FeatureSet::new().iter().count(), 0);

        // IntoIterator trait impl mirrors iter().
        let s2 = FeatureSet::just(AnalysisFeature::Variance);
        let v: Vec<_> = s2.into_iter().collect();
        assert_eq!(v, vec![AnalysisFeature::Variance]);
    }

    #[test]
    fn analysis_feature_id_is_public_and_stable() {
        // Wire-format guarantee: ids are sequential u16, immutable
        // once shipped. Public callers (Python fitters, sidecars)
        // must be able to read this.
        assert_eq!(AnalysisFeature::Variance.id(), 0);
        assert_eq!(AnalysisFeature::EdgeDensity.id(), 1);
        assert_eq!(AnalysisFeature::DistinctColorBins.id(), 10);
        assert_eq!(AnalysisFeature::AlphaPresent.id(), 24);

        // from_u16 is the public inverse.
        assert_eq!(
            AnalysisFeature::from_u16(0),
            Some(AnalysisFeature::Variance)
        );
        assert_eq!(AnalysisFeature::from_u16(11), None); // retired
        assert_eq!(AnalysisFeature::from_u16(9999), None);
    }

    #[test]
    fn tier_bundles_are_disjoint() {
        // Each feature should belong to at most one tier bundle.
        let bundles = [
            PALETTE_FEATURES,
            TIER2_FEATURES,
            TIER3_FEATURES,
            ALPHA_FEATURES,
            DERIVED_FEATURES,
        ];
        for (i, a) in bundles.iter().enumerate() {
            for b in bundles.iter().skip(i + 1) {
                assert!(!a.intersects(*b), "tier bundles overlap (this is a bug)");
            }
        }
    }
}
