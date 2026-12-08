//! Feature **content-hash versioning** — so features serialized to disk today
//! can be safely reused for training years from now.
//!
//! # The model
//!
//! Each feature gets a [`feature_version_hash`] derived from a **golden test**:
//! run the feature over a fixed, ordered synthetic corpus and hash the resulting
//! value vector, mixed with the crate's **caret-compatibility root** (`0.MINOR`
//! for a 0.x crate, `MAJOR` for ≥1.0 — the same boundary Cargo uses to decide
//! whether two versions unify). The properties this buys:
//!
//! * **Only changed features change.** A localized math change moves exactly the
//!   features it touches; everything else keeps its hash, so serialized vectors
//!   stay reusable feature-by-feature instead of all-or-nothing.
//! * **The caret-root is a hard reset.** Within a `^`-compatible line the golden
//!   values govern; across the boundary the maintainer is *signaling* a possible
//!   break, so hashes differ even if the golden values happen to match — bounding
//!   the "golden set must fully characterize each feature" burden to one line.
//! * **Self-maintaining, not hand-bumped.** [`golden_is_stable`] fails when the
//!   current code stops reproducing the committed golden (beyond a tolerance).
//!   The maintainer re-blesses the golden, which changes the hash — you cannot
//!   silently ship a behaviour change.
//!
//! # Platform handling
//!
//! The hash is computed from the **committed golden text** (`versioning_golden.tsv`),
//! not from a fresh extraction, so it is identical on every platform — x86, ARM,
//! i686, wasm all read the same bytes. The stability test re-extracts and
//! compares *values* within [`REL_TOLERANCE`], which absorbs cross-platform float
//! noise; that tolerance is precisely "platforms close enough to share a
//! serialized vector."
//!
//! The golden tripwire measures that noise directly on every platform (each
//! prints its per-feature spread vs the x86 golden). Two determinism fixes keep
//! it small. Cancellation-prone sums flush lanes through a fixed-order f64
//! reduction (`simd_math::fixed_reduce8`), so the SIMD tiers agree bit for bit.
//! And the analyzer kernels' multiply-adds go through `simd_math::TierMulAdd`,
//! which makes the **scalar** tier (CPUs without AVX2+FMA / NEON, and every
//! 32-bit x86 build, which dispatches to scalar only) round like the FMA tiers:
//! before 2026-10-09 magetypes' scalar `mul_add` rounded twice, and
//! `spectral_slope_y`, `patch_fraction` and the chroma–luma covariances drifted
//! up to ~11 % on scalar (up to ~27 % on i686) — previously misattributed to
//! x87. What remains is ulp-level noise from the HDR/linear input conversion in
//! `linear-srgb` / `zenpixels-convert`, whose own SIMD has the same scalar
//! `mul_add` gap (≤ 1e-6 relative on the checked columns), so the 0.5 % global
//! budget is generous and no feature needs an override. CI enforces the golden
//! with the scalar tier forced on x86-64 as well as on every SIMD tier.
//!
//! # Coverage
//!
//! The corpus spans tiny/photo/screen/line-art/palette/alpha content **and HDR**
//! — PQ `RGB16`, Bt2020 wide-gamut, and super-white `RGBF32_LINEAR` cases that
//! fire the depth tier under the `hdr` feature. Each case is extracted under **both
//! configs** — default gamma *and* linear-light — since the f32 tier kernels gave
//! tier 1/2/3 real linear paths; the linear-light columns version that code (the HDR
//! cases carry super-white the gamma columns clip, the SDR cases pin the sRGB OETF
//! round-trip). Which config produced an on-disk value is tagged orthogonally by
//! `zenanalyze_api`'s `config_hash`; the golden versions the code regardless. The
//! linear-light columns' *cross-platform live* check is **x86-reference-only** (the
//! sRGB OETF is powf/fmla-heavy and lands threshold/count features on their decision
//! boundary on HDR content, so portable platforms flip them discretely); the
//! deterministic gamma columns are the portable tripwire, and the text-derived hash
//! versions both everywhere. The keystone is the
//! `every_feature_varies` lint: a feature constant across the
//! corpus is *unversioned* (a math change preserving the constant wouldn't move
//! the hash), so every feature must take ≥2 distinct values. That lint is only
//! satisfiable by a genuinely diverse corpus, so it mechanically enforces the
//! coverage rather than trusting good intentions.
//!
//! [`golden_is_stable`]: #the-tripwire

use crate::feature::AnalysisFeature;
use std::sync::OnceLock;

/// The committed golden: `feat_<name>\t<v0>\t<v1>\t…` per feature, one line each,
/// values in corpus order. Re-bless by running the tests with
/// `ZENANALYZE_BLESS_GOLDEN=1` and committing the rewritten file.
const GOLDEN: &str = include_str!("versioning_golden.tsv");

/// Relative tolerance for the value-stability check — the cross-platform float
/// budget below which two extractions are deemed the same version.
///
/// Set to **0.5 %** from the *measured* spread of the golden across the full CI
/// matrix (x86 AVX-512 / AVX2, i686, aarch64+macOS+Windows NEON). The statistical
/// features accumulate sum + sum-of-squares **lane-wise in the SIMD inner loops**,
/// so a different SIMD width sums in a different order; for the well-conditioned
/// features that f64-reduction divergence stays ≤ 0.07 % across every tier
/// (`variance` 0.01 %, `quant_survival_y` 0.03 %, `aq_map_std` 0.04 %,
/// `dct_compressibility_y` 0.07 %). The original `1e-4` was tighter than the
/// hardware could reproduce at the time — a false-failure on every non-AVX-512
/// runner. A *behaviour* change moves a feature far more than 0.5 %, so the
/// tripwire still fires. No feature carries an override today: the covariance
/// exemption and its 15 % budget were retired by the fixed-order reduction
/// (`6cb86df`), and the i686 budgets by making the scalar tier round like the
/// FMA tiers (2026-10-09) — with both, the measured worst spread on any checked
/// column, forced-scalar x86-64 and i686 included, is ≤ 1e-6 relative.
pub const REL_TOLERANCE: f32 = 5.0e-3;

/// The caret-compatibility root of a semver string: `"0.2"` for `0.2.7`, `"1"`
/// for `1.5.3`, `"2"` for `2.0.0`. The boundary across which reuse is forbidden
/// outright (and the boundary Cargo unifies within).
#[must_use]
pub fn caret_root(version: &str) -> &str {
    let major = version.split('.').next().unwrap_or("");
    if major == "0" {
        match version.match_indices('.').nth(1) {
            Some((i, _)) => &version[..i],
            None => version,
        }
    } else {
        major
    }
}

/// FNV-1a-64 over bytes — a stable, dependency-free digest.
fn fnv1a(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h = (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// `fnv1a(caret_root ++ golden_row)` for `feature`.
fn hash_row(version: &str, row_values_text: &str) -> u64 {
    let mut buf = caret_root(version).as_bytes().to_vec();
    buf.push(b'\t');
    buf.extend_from_slice(row_values_text.as_bytes());
    fnv1a(&buf)
}

/// The content-hash version of `feature`.
///
/// Stable across platforms (computed from the committed golden text, not a live
/// extraction) and across patch/minor drift within a caret line that stays inside
/// [`REL_TOLERANCE`]; changes when the maintainer re-blesses the golden after a
/// real behaviour change, or when the caret root bumps. Stamp it alongside
/// serialized features so a future training run can check, feature-by-feature,
/// whether its current analyzer would produce compatible values. `None` if the
/// feature has no golden row (a build whose feature set predates it).
#[must_use]
pub fn feature_version_hash(feature: AnalysisFeature) -> Option<u64> {
    version_hash_for_name(feature.name())
}

/// Like [`feature_version_hash`] but keyed by the feature's canonical **name** —
/// the form serialized in an [`crate::OwnedOffer`] / on disk — so a serialized
/// name list can be re-stamped without re-resolving each [`AnalysisFeature`].
#[must_use]
pub fn feature_version_hash_by_name(name: &str) -> Option<u64> {
    version_hash_for_name(name)
}

/// The qualified `name@hex8` identity of every **versioned** feature in this build (one per
/// golden row), sorted by name — the canonical vocabulary a trainer/baker stamps as a
/// model's `feature_columns` so the picker negotiates per-feature reuse against an
/// [`crate::extract_offer`] result. The hex is
/// [`fold_hash`](zenanalyze_api::NamedFeature::fold_hash) of [`feature_version_hash`];
/// build-stable, changing only when a feature's golden row (its version) changes.
/// `benchmarks/feature_qualified_names.tsv` is a committed copy kept in sync by a golden
/// tripwire test — that file, not a re-derivation, is what Python tooling reads (replicating
/// the hash off-Rust risks a silent mismatch). Requires the `api` feature.
#[cfg(feature = "api")]
#[must_use]
pub fn feature_qualified_names() -> Vec<(&'static str, String)> {
    use zenanalyze_api::NamedFeature;
    let mut out: Vec<(&'static str, String)> = golden_rows()
        .iter()
        .filter_map(|(key, values)| {
            let name = key.strip_prefix("feat_")?;
            let hash = NamedFeature::fold_hash(hash_row(crate::analyzer_version(), values));
            Some((name, NamedFeature::qualified_for(name, hash)))
        })
        .collect();
    out.sort_unstable_by_key(|(name, _)| *name);
    out
}

/// The parsed golden as `(feat_<name>, values_text)` rows, parsed once.
fn golden_rows() -> &'static Vec<(String, String)> {
    static ROWS: OnceLock<Vec<(String, String)>> = OnceLock::new();
    ROWS.get_or_init(|| {
        GOLDEN
            .lines()
            .filter(|l| !l.trim().is_empty())
            .filter_map(|l| {
                l.split_once('\t')
                    .map(|(k, v)| (k.to_string(), v.to_string()))
            })
            .collect()
    })
}

fn version_hash_for_name(name: &str) -> Option<u64> {
    let key = format!("feat_{name}");
    let row = golden_rows().iter().find(|(k, _)| *k == key)?;
    Some(hash_row(crate::analyzer_version(), &row.1))
}

/// A stable digest of the **value-affecting input framing** of `slice`: the
/// descriptor's transfer function, primaries, and alpha mode, plus any signaled
/// diffuse-white. The *same pixels* under different primaries (per-primaries luma
/// weights), transfer (HDR EOTF), alpha mode (premultiplied vs straight), or
/// diffuse-white (the PQ anchor) produce different features — so this is the
/// third leg of a serialized feature set's reuse key, alongside the per-feature
/// [`feature_version_hash`] (code) and `AnalysisQuery::config_hash` (config).
///
/// Bit depth / channel type is deliberately **not** hashed: u8 / u16 / f32 SDR
/// converge to identical features by the consistency contract, so mixing depth in
/// would split a reuse key that should match. Only framing that changes values is
/// folded in. A mismatch costs an own-pass, never a wrong reuse, so the digest
/// errs toward distinguishing (e.g. unsignaled vs signaled-default diffuse-white
/// hash apart even where the PQ anchor would coincide).
#[must_use]
pub fn descriptor_hash(view: &zenpixels::PixelView<'_>) -> u64 {
    let dw_nits = view.format().color().diffuse_white().map(|d| d.nits());
    descriptor_hash_of(view.format(), dw_nits)
}

// Preserve zenpixels 0.2.16's original 11-byte FNV-1a serialization for every
// historical {Linear, Srgb, Bt709, Pq, Hlg(Scene), Gamma22, Unknown} ×
// {Bt709, Bt2020, DisplayP3, AdobeRgb, Unknown} × AlphaMode × SignalRange::Full
// framing. Extended 0.6 framings use a distinct domain-separated FNV-1a digest
// so no valid PixelFormat or PlanarView ever panics.
const fn legacy_transfer_tag(value: zenpixels::Transfer) -> Option<u8> {
    use zenpixels::{HlgMode, Transfer as T};
    match value {
        T::Linear => Some(0),
        T::Srgb => Some(1),
        T::Bt709 => Some(2),
        T::Pq => Some(3),
        T::Hlg(HlgMode::Scene) => Some(4),
        T::Gamma22 => Some(5),
        T::Unknown => Some(255),
        _ => None,
    }
}

const fn legacy_primaries_tag(value: zenpixels::Primaries) -> Option<u8> {
    use zenpixels::Primaries as P;
    match value {
        P::Bt709 => Some(1),
        P::Bt2020 => Some(9),
        P::DisplayP3 => Some(12),
        P::AdobeRgb => Some(13),
        P::Unknown => Some(255),
        _ => None,
    }
}

const fn alpha_tag(value: zenpixels::AlphaMode) -> u8 {
    use zenpixels::AlphaMode as A;
    match value {
        A::None => 0,
        A::Undefined => 1,
        A::Straight => 2,
        A::Premultiplied => 3,
        A::Opaque => 4,
        _ => 254,
    }
}

struct Fnv1a(u64);

impl Fnv1a {
    const fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }

    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 ^= u64::from(b);
            self.0 = self.0.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }

    fn write_u8(&mut self, b: u8) {
        self.write(&[b]);
    }

    fn write_u32(&mut self, v: u32) {
        self.write(&v.to_le_bytes());
    }

    fn write_u64(&mut self, v: u64) {
        self.write(&v.to_le_bytes());
    }

    fn finish(self) -> u64 {
        self.0
    }
}

fn hash_transfer(h: &mut Fnv1a, value: zenpixels::Transfer) {
    use zenpixels::{HlgMode, Transfer as T};
    match value {
        T::Linear => h.write_u8(0),
        T::Srgb => h.write_u8(1),
        T::Bt709 => h.write_u8(2),
        T::Pq => h.write_u8(3),
        T::Hlg(HlgMode::Scene) => h.write_u8(4),
        T::Gamma22 => h.write_u8(5),
        T::Gamma28 => h.write_u8(6),
        T::Bt601 => h.write_u8(7),
        T::Smpte240M => h.write_u8(8),
        T::Log100 => h.write_u8(9),
        T::Log100Sqrt10 => h.write_u8(10),
        T::Iec61966_2_4 => h.write_u8(11),
        T::Bt1361 => h.write_u8(12),
        T::Bt2020_10bit => h.write_u8(13),
        T::Bt2020_12bit => h.write_u8(14),
        T::AdobeRgb => h.write_u8(15),
        T::DciCinema => h.write_u8(16),
        T::Gamma(g) => {
            h.write_u8(17);
            h.write_u32(g.exponent().to_bits());
        }
        T::Hlg(HlgMode::Display(r)) => {
            h.write_u8(18);
            h.write_u32(r.peak().nits().to_bits());
            h.write_u32(r.black_nits().to_bits());
            h.write_u32(r.system_gamma().to_bits());
        }
        T::Unknown => h.write_u8(255),
        other => {
            h.write_u8(254);
            let dbg = format!("{other:?}");
            h.write_u32(dbg.len() as u32);
            h.write(dbg.as_bytes());
        }
    }
}

fn hash_primaries(h: &mut Fnv1a, value: zenpixels::Primaries) {
    use zenpixels::Primaries as P;
    match value {
        P::Bt709 => h.write_u8(1),
        P::Bt470M => h.write_u8(4),
        P::Bt470Bg => h.write_u8(5),
        P::Bt601 => h.write_u8(6),
        P::Smpte240M => h.write_u8(7),
        P::GenericFilm => h.write_u8(8),
        P::Bt2020 => h.write_u8(9),
        P::Xyz => h.write_u8(10),
        P::DciP3 => h.write_u8(11),
        P::DisplayP3 => h.write_u8(12),
        P::AdobeRgb => h.write_u8(13),
        P::Ebu3213 => h.write_u8(22),
        P::Unknown => h.write_u8(255),
        other => {
            h.write_u8(254);
            let dbg = format!("{other:?}");
            h.write_u32(dbg.len() as u32);
            h.write(dbg.as_bytes());
        }
    }
}

fn hash_signal_range(h: &mut Fnv1a, range: zenpixels::SignalRange) {
    match range {
        zenpixels::SignalRange::Full => h.write_u8(0),
        zenpixels::SignalRange::Narrow => h.write_u8(1),
        _ => h.write_u8(254),
    }
}

fn hash_color_space(h: &mut Fnv1a, color: &zenpixels::ColorSpace) {
    use zenpixels::ColorSpace as C;
    match color {
        C::Rgb {
            primaries,
            transfer,
            range,
            alpha,
            ..
        } => {
            h.write_u8(1);
            hash_primaries(h, *primaries);
            hash_transfer(h, *transfer);
            hash_signal_range(h, *range);
            h.write_u8(alpha_tag(*alpha));
        }
        C::RgbCustom {
            primaries,
            transfer,
            range,
            alpha,
            ..
        } => {
            h.write_u8(2);
            h.write(&primaries.to_cicp_extension_bytes());
            hash_transfer(h, *transfer);
            hash_signal_range(h, *range);
            h.write_u8(alpha_tag(*alpha));
        }
        C::Gray {
            transfer,
            range,
            alpha,
            ..
        } => {
            h.write_u8(3);
            hash_transfer(h, *transfer);
            hash_signal_range(h, *range);
            h.write_u8(alpha_tag(*alpha));
        }
        C::Xyz {
            white_point, alpha, ..
        } => {
            h.write_u8(4);
            let dbg = format!("{white_point:?}");
            h.write_u32(dbg.len() as u32);
            h.write(dbg.as_bytes());
            h.write_u8(alpha_tag(*alpha));
        }
        C::Oklab { alpha } => {
            h.write_u8(5);
            h.write_u8(alpha_tag(*alpha));
        }
        C::Perceptual { space, alpha } => {
            h.write_u8(6);
            let dbg = format!("{space:?}");
            h.write_u32(dbg.len() as u32);
            h.write(dbg.as_bytes());
            h.write_u8(alpha_tag(*alpha));
        }
        C::Cmyk {
            inverted,
            alpha,
            icc,
        } => {
            h.write_u8(7);
            h.write_u8(u8::from(*inverted));
            h.write_u8(alpha_tag(*alpha));
            if let Some(bytes) = icc {
                h.write_u8(1);
                h.write_u64(fnv1a(bytes));
                h.write_u32(bytes.len() as u32);
            } else {
                h.write_u8(0);
            }
        }
        C::Icc {
            profile,
            color_channels,
            alpha,
            intent,
        } => {
            h.write_u8(8);
            h.write_u8(*color_channels);
            h.write_u8(alpha_tag(*alpha));
            let dbg = format!("{intent:?}");
            h.write_u32(dbg.len() as u32);
            h.write(dbg.as_bytes());
            h.write_u64(fnv1a(profile));
            h.write_u32(profile.len() as u32);
        }
        C::Untagged {
            total_channels,
            alpha,
        } => {
            h.write_u8(9);
            h.write_u8(*total_channels);
            h.write_u8(alpha_tag(*alpha));
        }
        other => {
            h.write_u8(254);
            let dbg = format!("{other:?}");
            h.write_u32(dbg.len() as u32);
            h.write(dbg.as_bytes());
        }
    }
}

/// The framing digest for an explicit [`zenpixels::PixelFormat`] + optional
/// signaled diffuse-white (in nits) — the same hash [`descriptor_hash`]
/// derives from a [`zenpixels::PixelView`], for callers that have the format
/// directly (e.g. the RGB8 fast path, which is
/// `descriptor_hash_of(&PixelFormat::RGB8_SRGB, None)`).
///
/// Produces the exact historical 11-byte FNV-1a digest for every 0.2.16
/// framing and a deterministic, collision-free, non-panicking digest for all
/// extended `zenpixels 0.6` transfers, primaries, custom primaries, signal
/// ranges, and color models.
#[must_use]
pub fn descriptor_hash_of(format: &zenpixels::PixelFormat, diffuse_white_nits: Option<f32>) -> u64 {
    let dw_nits = diffuse_white_nits.or_else(|| format.color().diffuse_white().map(|d| d.nits()));
    match format.color() {
        zenpixels::ColorSpace::Rgb {
            primaries,
            transfer,
            range: zenpixels::SignalRange::Full,
            alpha,
            ..
        } => {
            if let (Some(t), Some(p)) = (
                legacy_transfer_tag(*transfer),
                legacy_primaries_tag(*primaries),
            ) {
                let dw = dw_nits
                    .map_or(0u64, |n| u64::from(n.to_bits()))
                    .to_le_bytes();
                let bytes = [
                    t,
                    p,
                    alpha_tag(*alpha),
                    dw[0],
                    dw[1],
                    dw[2],
                    dw[3],
                    dw[4],
                    dw[5],
                    dw[6],
                    dw[7],
                ];
                return fnv1a(&bytes);
            }
        }
        zenpixels::ColorSpace::Gray {
            transfer,
            range: zenpixels::SignalRange::Full,
            alpha,
            ..
        } => {
            if let Some(t) = legacy_transfer_tag(*transfer) {
                let dw = dw_nits
                    .map_or(0u64, |n| u64::from(n.to_bits()))
                    .to_le_bytes();
                let bytes = [
                    t,
                    1u8, // Bt709 historical primaries tag for Gray
                    alpha_tag(*alpha),
                    dw[0],
                    dw[1],
                    dw[2],
                    dw[3],
                    dw[4],
                    dw[5],
                    dw[6],
                    dw[7],
                ];
                return fnv1a(&bytes);
            }
        }
        _ => {}
    }

    let mut h = Fnv1a::new();
    h.write(b"zp06ext\0");
    hash_color_space(&mut h, format.color());
    match dw_nits {
        None => h.write_u8(0),
        Some(n) => {
            h.write_u8(1);
            h.write_u32(n.to_bits());
        }
    }
    h.finish()
}

/// A stable, non-panicking framing digest for a [`zenpixels::PlanarView`].
///
/// Folds the planar color space, signal range, alpha mode, YCbCr matrix
/// coefficients, chroma siting, per-plane roles & subsampling divisors, and
/// any signaled diffuse-white anchor. Sample bit depth is omitted so 8-bit
/// and 10-bit inputs sharing framing can share a reuse key where appropriate.
#[must_use]
pub fn planar_descriptor_hash(planar: &zenpixels::PlanarView<'_>) -> u64 {
    let mut h = Fnv1a::new();
    h.write(b"zp06pln\0");
    if let Some(c) = planar.color() {
        h.write_u8(1);
        hash_color_space(&mut h, c);
    } else {
        h.write_u8(0);
    }
    match planar.effective_range() {
        Some(r) => {
            h.write_u8(1);
            hash_signal_range(&mut h, r);
        }
        None => h.write_u8(0),
    }
    match planar.effective_alpha() {
        Some(a) => {
            h.write_u8(1);
            h.write_u8(alpha_tag(a));
        }
        None => h.write_u8(0),
    }
    match planar.matrix_coefficients() {
        Some(mc) => {
            h.write_u8(1);
            let dbg = format!("{mc:?}");
            h.write_u32(dbg.len() as u32);
            h.write(dbg.as_bytes());
        }
        None => h.write_u8(0),
    }
    let siting_dbg = format!("{:?}", planar.chroma_siting());
    h.write_u32(siting_dbg.len() as u32);
    h.write(siting_dbg.as_bytes());

    let planes = planar.planes();
    h.write_u32(planes.len() as u32);
    for plane in planes {
        let pf = plane.format();
        let role_dbg = format!("{:?}", pf.role());
        h.write_u32(role_dbg.len() as u32);
        h.write(role_dbg.as_bytes());
        let (hx, vy) = pf.subsampling_divisors();
        h.write_u8(hx);
        h.write_u8(vy);
    }
    match planar
        .color()
        .and_then(|c| c.diffuse_white())
        .map(|d| d.nits())
    {
        None => h.write_u8(0),
        Some(n) => {
            h.write_u8(1);
            h.write_u32(n.to_bits());
        }
    }
    h.finish()
}

/// Framing digest for any [`zenpixels::ImageSignalView`], dispatching to
/// [`descriptor_hash`] for packed views and [`planar_descriptor_hash`] for
/// planar views.
#[must_use]
pub fn signal_descriptor_hash(signal: &zenpixels::ImageSignalView<'_>) -> u64 {
    match signal {
        zenpixels::ImageSignalView::Packed(v) => descriptor_hash(v),
        zenpixels::ImageSignalView::Planar(p) => planar_descriptor_hash(p),
    }
}

/// The framing digest of the **RGB8 sRGB fast path** —
/// `descriptor_hash_of(&PixelFormat::RGB8_SRGB, None)`. This is the framing of
/// every [`crate::analyze_features_rgb8`] extraction (and the
/// `extract_features_for_picker` example), so the in-workspace extractor can stamp
/// provenance without naming a format.
#[must_use]
pub fn rgb8_srgb_descriptor_hash() -> u64 {
    descriptor_hash_of(&zenpixels::PixelFormat::RGB8_SRGB, None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::feature::{AnalysisQuery, FeatureSet, FeatureValue};
    use zenpixels::{
        AlphaMode, ColorSpace, DiffuseWhite, HlgMode, PixelFormat, PixelView, Primaries,
        SampleLayout, SignalRange, Transfer,
    };

    // ----------------------------------------------------------------------
    // The corpus — deterministic synthetic images exercising every feature.
    // ----------------------------------------------------------------------

    /// One corpus case: owns its pixel bytes + descriptor so it can be analyzed
    /// through whichever entry fits (RGB8 fast path or the generic `PixelSlice`).
    struct Case {
        w: u32,
        h: u32,
        bytes: Vec<u8>,
        format: PixelFormat,
        rgb8_fast: bool,
        diffuse_white: Option<f32>,
    }

    impl Case {
        /// Every [`FeatureSet::SUPPORTED`] feature present in this build, in
        /// ascending feature-id order, under the given config.
        fn extract(&self, linear_light: bool) -> Vec<(u16, FeatureValue)> {
            let query = AnalysisQuery::new(FeatureSet::SUPPORTED).with_linear_light(linear_light);
            let results = if self.rgb8_fast {
                crate::analyze_features_rgb8(&self.bytes, self.w, self.h, &query)
            } else {
                let stride = self.bytes.len() / self.h as usize;
                let fmt = if let Some(dw) = self.diffuse_white {
                    self.format
                        .clone()
                        .with_diffuse_white(DiffuseWhite::new_or_panic(dw))
                } else {
                    self.format.clone()
                };
                let view = PixelView::new(&self.bytes, self.w, self.h, stride, &fmt)
                    .expect("valid corpus view");
                crate::analyze_features(view, &query).expect("corpus analysis")
            };
            let mut out = Vec::new();
            for f in FeatureSet::SUPPORTED.iter() {
                if let Some(v) = results.get(f) {
                    out.push((f.id(), v));
                }
            }
            out
        }
    }

    fn rgb8(w: u32, h: u32, f: impl Fn(u32, u32) -> [u8; 3]) -> Case {
        let mut bytes = Vec::with_capacity((w * h * 3) as usize);
        for y in 0..h {
            for x in 0..w {
                bytes.extend_from_slice(&f(x, y));
            }
        }
        Case {
            w,
            h,
            bytes,
            format: PixelFormat::RGB8_SRGB,
            rgb8_fast: true,
            diffuse_white: None,
        }
    }

    fn rgba8(w: u32, h: u32, f: impl Fn(u32, u32) -> [u8; 4]) -> Case {
        let mut bytes = Vec::with_capacity((w * h * 4) as usize);
        for y in 0..h {
            for x in 0..w {
                bytes.extend_from_slice(&f(x, y));
            }
        }
        Case {
            w,
            h,
            bytes,
            format: PixelFormat::RGBA8_SRGB,
            rgb8_fast: false,
            diffuse_white: None,
        }
    }

    /// A PQ-encoded RGB16 HDR case from an sRGB authoring image at `diffuse_white`
    /// nits, with the top quarter pushed into the HDR range by `peak_scale`.
    fn hdr_pq(w: u32, h: u32, diffuse_white: f32, peak_scale: f32) -> Case {
        use linear_srgb::default::{linear_to_pq, srgb_to_linear};
        let mut u16s: Vec<u16> = Vec::with_capacity((w * h * 3) as usize);
        for y in 0..h {
            for x in 0..w {
                let base = (x * 255 / w.max(1)) as f32 / 255.0;
                let hdr_boost = if y < h / 4 { peak_scale } else { 1.0 };
                for _ in 0..3 {
                    let lin = srgb_to_linear(base) * diffuse_white / 10000.0 * hdr_boost;
                    let pq = linear_to_pq(lin).clamp(0.0, 1.0);
                    u16s.push((pq * 65535.0 + 0.5) as u16);
                }
            }
        }
        let bytes: Vec<u8> = u16s.iter().flat_map(|&v| v.to_le_bytes()).collect();
        Case {
            w,
            h,
            bytes,
            format: PixelFormat::new(
                SampleLayout::RGB16,
                ColorSpace::Rgb {
                    primaries: Primaries::Bt709,
                    transfer: Transfer::Pq,
                    range: SignalRange::Full,
                    alpha: AlphaMode::None,
                    diffuse_white: None,
                },
            )
            .unwrap(),
            rgb8_fast: false,
            diffuse_white: Some(diffuse_white),
        }
    }

    /// Saturated primaries in **Bt2020** PQ — pure-hue pixels that fall outside
    /// the sRGB (and partly the P3) gamut, so the gamut-coverage / wide-gamut
    /// depth features take non-trivial values instead of the in-gamut constant.
    fn hdr_wide_gamut(w: u32, h: u32) -> Case {
        use linear_srgb::default::linear_to_pq;
        let mut u16s: Vec<u16> = Vec::with_capacity((w * h * 3) as usize);
        for y in 0..h {
            for x in 0..w {
                let lum = 0.05 + 0.45 * (x as f32 / w.max(1) as f32);
                let rgb_lin = match (x + y) % 3 {
                    0 => [lum, 0.0, 0.0],
                    1 => [0.0, lum, 0.0],
                    _ => [0.0, 0.0, lum],
                };
                for &c in &rgb_lin {
                    let pq = linear_to_pq(c).clamp(0.0, 1.0);
                    u16s.push((pq * 65535.0 + 0.5) as u16);
                }
            }
        }
        let bytes: Vec<u8> = u16s.iter().flat_map(|&v| v.to_le_bytes()).collect();
        Case {
            w,
            h,
            bytes,
            format: PixelFormat::RGB16_BT2100_PQ,
            rgb8_fast: false,
            diffuse_white: Some(203.0),
        }
    }

    /// RGBF32 **linear-light** with super-white highlights (channel > 1.0) — the
    /// only source kind whose EOTF exceeds 1.0, so `wide_gamut_fraction`
    /// (linear_max > 1.0) and `wide_gamut_peak` take non-zero values. (PQ/HLG
    /// decode to [0,1], so they can't exercise these.)
    fn hdr_linear_float(w: u32, h: u32) -> Case {
        let mut f32s: Vec<f32> = Vec::with_capacity((w * h * 3) as usize);
        for y in 0..h {
            for x in 0..w {
                let bright = if y < h / 3 {
                    1.5 + 2.5 * (x as f32 / w as f32)
                } else {
                    0.3
                };
                f32s.extend_from_slice(&[bright, bright * 0.6, 0.2]);
            }
        }
        let bytes: Vec<u8> = f32s.iter().flat_map(|&v| v.to_le_bytes()).collect();
        Case {
            w,
            h,
            bytes,
            format: PixelFormat::RGBF32_LINEAR,
            rgb8_fast: false,
            diffuse_white: None,
        }
    }

    /// Generic RGB `u16` case with explicit transfer + primaries — covers the
    /// descriptor code-paths (Native-vs-Convert, per-primaries luma, transfer
    /// decode) that change a feature's value for the *same* logical content.
    fn u16_rgb(
        w: u32,
        h: u32,
        transfer: Transfer,
        primaries: Primaries,
        diffuse_white: Option<f32>,
        f: impl Fn(u32, u32) -> [u16; 3],
    ) -> Case {
        let mut u16s: Vec<u16> = Vec::with_capacity((w * h * 3) as usize);
        for y in 0..h {
            for x in 0..w {
                u16s.extend_from_slice(&f(x, y));
            }
        }
        let bytes: Vec<u8> = u16s.iter().flat_map(|&v| v.to_le_bytes()).collect();
        Case {
            w,
            h,
            bytes,
            format: PixelFormat::new(
                SampleLayout::RGB16,
                ColorSpace::Rgb {
                    primaries,
                    transfer,
                    range: SignalRange::Full,
                    alpha: AlphaMode::None,
                    diffuse_white: None,
                },
            )
            .unwrap(),
            rgb8_fast: false,
            diffuse_white,
        }
    }

    /// RGBA8 with **premultiplied** alpha — exercises the premult alpha path
    /// (distinct from the straight-alpha `rgba8` cases above).
    fn rgba8_premult(w: u32, h: u32, f: impl Fn(u32, u32) -> [u8; 4]) -> Case {
        let mut bytes = Vec::with_capacity((w * h * 4) as usize);
        for y in 0..h {
            for x in 0..w {
                bytes.extend_from_slice(&f(x, y));
            }
        }
        Case {
            w,
            h,
            bytes,
            format: PixelFormat::RGBA8_SRGB
                .with_alpha(AlphaMode::Premultiplied)
                .unwrap(),
            rgb8_fast: false,
            diffuse_white: None,
        }
    }

    /// The ordered corpus. Order is part of the contract — only **append**;
    /// reordering rewrites every hash.
    fn corpus() -> Vec<Case> {
        let lcg = |seed: u32| seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        vec![
            rgb8(8, 8, |_, _| [0, 0, 0]),         // solid black
            rgb8(16, 16, |_, _| [128, 128, 128]), // solid gray
            rgb8(8, 8, |_, _| [255, 255, 255]),   // solid white
            rgb8(64, 48, |x, _| {
                let v = (x * 255 / 63) as u8;
                [v, v, v]
            }), // gray h-gradient
            rgb8(48, 64, |_, y| {
                let v = (y * 255 / 63) as u8;
                [v, 255 - v, 128]
            }), // color v-gradient
            rgb8(64, 64, |x, y| {
                if (x / 2 + y / 2) % 2 == 0 {
                    [240, 240, 240]
                } else {
                    [16, 16, 16]
                }
            }), // checkerboard
            rgb8(32, 48, |x, _| {
                if x % 2 == 0 {
                    [255, 200, 50]
                } else {
                    [30, 40, 200]
                }
            }), // v-lines
            rgb8(48, 32, |_, y| {
                if y % 2 == 0 {
                    [255, 255, 255]
                } else {
                    [0, 0, 0]
                }
            }), // h-lines
            rgb8(64, 64, move |x, y| {
                let s = lcg(x.wrapping_mul(7919).wrapping_add(y.wrapping_mul(104_729)));
                [
                    (s & 0xff) as u8,
                    ((s >> 8) & 0xff) as u8,
                    ((s >> 16) & 0xff) as u8,
                ]
            }), // noise
            rgb8(32, 32, |x, y| {
                let j = (x.wrapping_add(y) % 16) as u8;
                [230u8.saturating_add(j / 2), 175 + j, 150 + j]
            }), // skin tone
            rgb8(64, 64, |x, y| {
                if x % 12 == 0 || y % 12 == 0 {
                    [10, 10, 10]
                } else {
                    [250, 250, 250]
                }
            }), // line art
            rgb8(64, 64, |x, y| {
                let idx = ((x / 16) + 4 * (y / 16)) % 16;
                [(idx * 16) as u8, (255 - idx * 16) as u8, (idx * 8) as u8]
            }), // 16-color palette
            rgb8(
                64,
                48,
                |x, _| if x < 32 { [220, 20, 20] } else { [20, 20, 220] },
            ), // chroma split
            rgb8(4, 4, |x, y| [(x * 60) as u8, (y * 60) as u8, 90]), // tiny
            rgb8(128, 16, |x, _| {
                let v = (x * 255 / 127) as u8;
                [v, 90, 255 - v]
            }), // wide
            rgb8(256, 256, move |x, y| {
                let s = lcg(x.wrapping_mul(31).wrapping_add(y.wrapping_mul(131)));
                [
                    ((x ^ y) & 0xff) as u8,
                    (s & 0xff) as u8,
                    ((s >> 16) & 0xff) as u8,
                ]
            }), // large textured
            rgba8(32, 32, |x, y| [(x * 8) as u8, (y * 8) as u8, 128, 255]), // opaque
            rgba8(32, 32, |x, y| {
                let a = ((x + y) * 4).min(255) as u8;
                [200, 100, 50, a]
            }), // semi-transparent
            hdr_pq(64, 48, 203.0, 20.0),          // HDR PQ bright
            hdr_pq(64, 48, 100.0, 4.0),           // HDR PQ dim
            hdr_wide_gamut(64, 48),               // Bt2020 saturated — gamut-coverage features
            hdr_linear_float(48, 48),             // RGBF32 super-white — wide_gamut_fraction/peak
            // --- descriptor path coverage: same logical content, framings the
            //     code branches on (so a per-path change is versioned). ---
            u16_rgb(64, 48, Transfer::Srgb, Primaries::Bt709, None, |x, _| {
                let v = (x * 65535 / 63) as u16;
                [v, v / 2, 65535 - v]
            }), // Native u16 SDR — versions the u8==u16==f32 consistency
            u16_rgb(
                64,
                48,
                Transfer::Pq,
                Primaries::DisplayP3,
                Some(203.0),
                |x, y| {
                    let lum = (3000 + x * 600) as u16;
                    match (x + y) % 3 {
                        0 => [lum, 200, 200],
                        1 => [200, lum, 200],
                        _ => [200, 200, lum],
                    }
                },
            ), // DisplayP3 PQ saturated — P3 luma + gamut_coverage_p3 path
            u16_rgb(
                64,
                48,
                Transfer::Hlg(HlgMode::Scene),
                Primaries::Bt2020,
                Some(203.0),
                |x, y| {
                    let v = ((x ^ y) * 700 % 60000) as u16;
                    [v, 30000u16.saturating_sub(v / 2), v / 3]
                },
            ), // HLG Bt2020 — the HLG decode path
            rgba8_premult(32, 32, |x, y| {
                let a = ((x + y) * 6).min(255) as u8;
                let s = |c: u32| (a as u32 * c / 255) as u8;
                [s(200), s(80), a / 2, a] // premultiplied colour (already × alpha)
            }), // premultiplied alpha path
        ]
    }

    /// Per-feature ordered value vectors across the corpus under **both configs** —
    /// the default gamma pass (`extract(false)`) then the linear-light pass
    /// (`extract(true)`). The linear-light pass is now worth its bytes: the f32
    /// tier kernels gave tier 1/2/3 real linear paths, so on the HDR cases the
    /// linear-light columns carry the super-white-extended values the gamma columns
    /// can't (and the SDR cases pin the sRGB round-trip the OETF re-encode performs).
    /// Folding both into the golden versions the linear-light *code* — a later change
    /// to the OETF / anchor / f32 load moves the hash, so linear-light-extracted
    /// vectors on disk are never silently reinterpreted. (Which config produced a
    /// given on-disk value is still carried orthogonally by `zenanalyze_api`'s
    /// `config_hash`; the golden versions the code, the config_hash tags the run.)
    fn extract_matrix() -> Vec<(String, Vec<FeatureValue>)> {
        let cases = corpus();
        let mut order: Vec<u16> = Vec::new();
        let mut rows: std::collections::BTreeMap<u16, Vec<FeatureValue>> =
            std::collections::BTreeMap::new();
        for linear in [false, true] {
            for case in &cases {
                for (id, v) in case.extract(linear) {
                    if !rows.contains_key(&id) {
                        order.push(id);
                    }
                    rows.entry(id).or_default().push(v);
                }
            }
        }
        order.sort_unstable();
        order.dedup();
        order
            .into_iter()
            .map(|id| {
                let name = format!("feat_{}", crate::feature_name(id).unwrap_or("?"));
                (name, rows.remove(&id).unwrap_or_default())
            })
            .collect()
    }

    /// **Type-canonical** text for one value — discrete types as exact integers
    /// (so a large count round-trips losslessly and an off-by-one is detectable),
    /// `f32` at fixed precision, `NaN` as a sentinel (a real value — e.g. peak
    /// luminance on an SDR image).
    fn format_one(v: FeatureValue) -> String {
        match v {
            FeatureValue::U32(n) => n.to_string(),
            FeatureValue::U64(n) => n.to_string(),
            FeatureValue::Bool(b) => u8::from(b).to_string(),
            FeatureValue::F32(x) if x.is_nan() => "nan".to_string(),
            FeatureValue::F32(x) => format!("{x:.7e}"),
        }
    }

    fn format_values(values: &[FeatureValue]) -> String {
        values
            .iter()
            .map(|&v| format_one(v))
            .collect::<Vec<_>>()
            .join("\t")
    }

    fn golden_text_rows() -> Vec<(String, Vec<String>)> {
        GOLDEN
            .lines()
            .filter(|l| !l.trim().is_empty())
            .map(|l| {
                let mut it = l.split('\t');
                let name = it.next().unwrap_or("").to_string();
                (name, it.map(str::to_string).collect())
            })
            .collect()
    }

    /// Per-feature `f32` relative-tolerance overrides that apply on **every**
    /// platform (the i686-only relaxations live in [`I686_TOLERANCE_OVERRIDES`]).
    ///
    /// **Currently empty.** Both former occupants are retired:
    /// `edge_slope_stdev` (was 10 %, for the old hardware-`rsqrt_approx` 5.3 %
    /// per-arch spread) is deterministic again on `rsqrt_stable`; and the
    /// `chroma_luma_covariance_{cb,cr}` (was 15 %) are bit-identical across the
    /// SIMD tiers via the fixed-order f64 reduction (`fixed_reduce8`) and, since
    /// 2026-10-09, on the scalar tier too (`simd_math::TierMulAdd`).
    const F32_TOLERANCE_OVERRIDES: &[(&str, f32)] = &[];

    /// Features asserted ONLY on the x86-64 reference (reported-not-enforced
    /// elsewhere) because a per-tier value crosses a decision threshold producing
    /// `0.0`-vs-nonzero that no float tolerance can bridge.
    ///
    /// **Currently empty.** The chroma–luma covariances used to live here (their
    /// Pearson degeneracy guard flipped per SIMD tier). The fixed-order f64
    /// reduction (`simd_math::fixed_reduce8`) made their inputs bit-identical across
    /// the SIMD tiers, `TierMulAdd` did the same for the scalar tier, and since
    /// 2026-10-09 the guard is a scale-free variance test on gray-exact chroma, so
    /// they are enforced everywhere. The mechanism (and the `golden-reference`
    /// job's `ZENANALYZE_GOLDEN_REFERENCE`) stays in place for any future
    /// structural feature.
    const XPLAT_STRUCTURAL_EXEMPT: &[&str] = &[];

    /// Per-feature relaxations for **32-bit x86 (i686)** only. **Currently empty.**
    ///
    /// It used to relax `spectral_slope_y` / `patch_fraction` (10 %) and the
    /// chroma–luma covariances (30 %), on the theory that x87 excess precision in
    /// `std`/libm caused the i686 spread. That was wrong: archmage compiles out
    /// every v3/v4 dispatch arm on `target_arch = "x86"`, so i686 always runs the
    /// **scalar** tier, and the spread came from magetypes' scalar `mul_add`
    /// rounding twice (x86-64 with the scalar tier forced reproduced the same
    /// deviations). With `simd_math::TierMulAdd` the i686 worst spread is
    /// ≤ 1e-6 relative (measured 2026-10-09), so i686 enforces the global
    /// tolerance like every other target. Kept as an empty table so a future
    /// 32-bit-only divergence gets a bounded budget, not an exemption.
    const I686_TOLERANCE_OVERRIDES: &[(&str, f32)] = &[];

    /// The bless / reference platform sets this so the structural-exempt features
    /// are still enforced there (against the golden they bless). Set by the
    /// `golden-reference` CI job; absent on the portable / cross matrices.
    fn is_reference_platform() -> bool {
        std::env::var_os("ZENANALYZE_GOLDEN_REFERENCE").is_some()
    }

    /// Relative deviation of an `f32` value vs its golden text (0 for discrete /
    /// NaN / unparseable), matching [`rel_close`]'s denominator.
    fn rel_dev(v: FeatureValue, golden_text: &str) -> f32 {
        match (v, golden_text.parse::<f32>()) {
            (FeatureValue::F32(x), Ok(e)) if !x.is_nan() && !e.is_nan() => {
                (x - e).abs() / x.abs().max(e.abs()).max(1.0)
            }
            _ => 0.0,
        }
    }

    fn f32_tolerance(feat_key: &str) -> f32 {
        // i686-relaxed budgets take precedence on 32-bit x86 (empty elsewhere),
        // then the cross-platform per-feature overrides, then the global floor.
        I686_TOLERANCE_OVERRIDES
            .iter()
            .chain(F32_TOLERANCE_OVERRIDES)
            .find(|(k, _)| *k == feat_key)
            .map_or(REL_TOLERANCE, |(_, t)| *t)
    }

    fn rel_close(a: f32, b: f32, tol: f32) -> bool {
        if a.is_nan() || b.is_nan() {
            return a.is_nan() && b.is_nan();
        }
        (a - b).abs() <= tol * a.abs().max(b.abs()).max(1.0)
    }

    /// Tolerance keyed on the value's TYPE (and, for `f32`, the feature). Discrete
    /// features (counts, bit depths, bools) are computed as integers with no float
    /// noise, so they must match **exactly** — a single relative tolerance would
    /// miss an off-by-one in a large count (e.g. 32768→32769 is 3e-5 relative,
    /// under `REL_TOLERANCE`). Only `f32` features get a relative tolerance, with
    /// an optional per-feature override ([`F32_TOLERANCE_OVERRIDES`]).
    fn value_matches(recomputed: FeatureValue, golden_text: &str, f32_tol: f32) -> bool {
        match recomputed {
            FeatureValue::F32(x) => {
                if golden_text == "nan" {
                    x.is_nan()
                } else {
                    golden_text
                        .parse::<f32>()
                        .map(|e| rel_close(x, e, f32_tol))
                        .unwrap_or(false)
                }
            }
            other => format_one(other) == golden_text,
        }
    }

    /// THE KEYSTONE. Every feature must take ≥2 distinct values across the corpus
    /// — a constant feature is unversioned, since a math change preserving the
    /// constant would never move its hash. Also forces corpus diversity.
    #[test]
    fn every_feature_varies() {
        let matrix = extract_matrix();
        assert!(!matrix.is_empty(), "corpus produced no features");
        let mut constant = Vec::new();
        for (name, values) in &matrix {
            let mut bits: Vec<u32> = values.iter().map(|v| v.to_f32().to_bits()).collect();
            bits.sort_unstable();
            bits.dedup();
            if bits.len() < 2 {
                constant.push(name.clone());
            }
        }
        assert!(
            constant.is_empty(),
            "these features never vary across the corpus → they are unversioned; \
             add a case that exercises them: {constant:?}"
        );
    }

    /// The qualified-name table Python tooling reads (`benchmarks/feature_qualified_names.tsv`)
    /// must match the live computation — re-bless with the SAME `ZENANALYZE_BLESS_GOLDEN=1`
    /// whenever the golden changes (the qualified hex derives from it). `--features api`.
    #[cfg(feature = "api")]
    #[test]
    fn feature_qualified_names_match_committed() {
        let rendered: String = super::feature_qualified_names()
            .iter()
            .map(|(name, qualified)| format!("{name}\t{qualified}\n"))
            .collect();
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/benchmarks/feature_qualified_names.tsv"
        );
        if std::env::var_os("ZENANALYZE_BLESS_GOLDEN").is_some() {
            std::fs::write(path, &rendered).expect("write feature_qualified_names.tsv");
            eprintln!("blessed feature_qualified_names.tsv: {path}");
            return;
        }
        let committed = std::fs::read_to_string(path).unwrap_or_default();
        assert_eq!(
            committed, rendered,
            "benchmarks/feature_qualified_names.tsv is stale — re-bless: \
             ZENANALYZE_BLESS_GOLDEN=1 cargo test --features api feature_qualified_names_match_committed"
        );
    }

    /// THE TRIPWIRE. Current code must reproduce the committed golden within
    /// tolerance; when it doesn't, a behaviour changed — re-bless with
    /// `ZENANALYZE_BLESS_GOLDEN=1` and review. Never relax the tolerance to pass.
    #[test]
    fn golden_is_stable() {
        // Caller-controlled dispatch ceiling (`ZENANALYZE_GOLDEN_TIER`, or the
        // dump's `ZENANALYZE_FEATURE_DUMP_TIER`): `v4` / `v3` / `scalar`. CI runs
        // the golden with `scalar` forced on x86-64 so the scalar tier — what
        // CPUs without AVX2+FMA and every 32-bit x86 build run — is held to the
        // same golden as the SIMD tiers. Needs `_dev` on x86-64; run only this
        // test in a fresh process (the disable is process-wide).
        // Caller-controlled exact dumps reuse this test's corpus and extraction.
        let dump = std::env::var_os("ZENANALYZE_FEATURE_DUMP");
        let forced_tier = std::env::var("ZENANALYZE_GOLDEN_TIER")
            .or_else(|_| std::env::var("ZENANALYZE_FEATURE_DUMP_TIER"))
            .ok();
        assert!(
            dump.is_none() || forced_tier.is_some(),
            "feature dump requires an explicit tier"
        );
        if let Some(tier) = forced_tier {
            #[cfg(all(feature = "_dev", target_arch = "x86_64"))]
            {
                use archmage::{SimdToken, X64V3Token, X64V4Token};
                match tier.as_str() {
                    "v4" => assert!(X64V4Token::summon().is_some(), "v4 unavailable"),
                    "v3" => {
                        X64V4Token::dangerously_disable_token_process_wide(true)
                            .expect("disable v4");
                        assert!(X64V4Token::summon().is_none());
                        assert!(X64V3Token::summon().is_some(), "v3 unavailable");
                    }
                    "scalar" => {
                        X64V3Token::dangerously_disable_token_process_wide(true)
                            .expect("disable v3 and higher tiers");
                        assert!(X64V3Token::summon().is_none());
                        assert!(X64V4Token::summon().is_none());
                    }
                    _ => panic!("unsupported feature dump tier: {tier}"),
                }
            }
            #[cfg(not(all(feature = "_dev", target_arch = "x86_64")))]
            panic!("forced feature dump tier {tier} requires _dev on x86_64");
        }
        let matrix = extract_matrix();
        if let Some(path) = dump {
            let mut out = String::new();
            for (name, values) in &matrix {
                for (sample, &value) in values.iter().enumerate() {
                    let bits = match value {
                        FeatureValue::F32(x) => format!("f32:{:08x}", x.to_bits()),
                        FeatureValue::U32(x) => format!("u32:{x}"),
                        FeatureValue::U64(x) => format!("u64:{x}"),
                        FeatureValue::Bool(x) => format!("bool:{}", u8::from(x)),
                    };
                    out.push_str(&format!("{name}\t{sample}\t{bits}\n"));
                }
            }
            std::fs::write(path, out).expect("write exact feature dump");
            eprintln!(
                "feature dump: {} features, {} corpus images, both light modes",
                matrix.len(),
                corpus().len()
            );
        }

        if std::env::var_os("ZENANALYZE_BLESS_GOLDEN").is_some() {
            let mut out = String::new();
            for (name, values) in &matrix {
                out.push_str(&format!("{name}\t{}\n", format_values(values)));
            }
            let path = concat!(env!("CARGO_MANIFEST_DIR"), "/src/versioning_golden.tsv");
            std::fs::write(path, out).expect("write golden");
            eprintln!("blessed golden: {path} ({} features)", matrix.len());
            return;
        }

        let golden: std::collections::HashMap<String, Vec<String>> =
            golden_text_rows().into_iter().collect();
        assert!(
            !golden.is_empty(),
            "golden is empty — bless it first: ZENANALYZE_BLESS_GOLDEN=1 cargo test --all-features golden_is_stable"
        );
        // One platform (x86-64) defines the golden values; EVERY platform checks
        // its live re-extraction against them within the per-feature tolerance, so
        // cross-platform divergence is bounded — not just measured on the reference.
        // Structural-exempt features (see XPLAT_STRUCTURAL_EXEMPT) are enforced only
        // on the reference platform but their spread is still reported everywhere.
        let reference = is_reference_platform();
        let mut drift = Vec::new();
        let mut spread: Vec<(String, f32)> = Vec::new();
        for (name, values) in &matrix {
            let Some(expected) = golden.get(name) else {
                drift.push(format!("{name}: present in build but missing from golden"));
                continue;
            };
            if expected.len() != values.len() {
                drift.push(format!(
                    "{name}: len {} != golden {}",
                    values.len(),
                    expected.len()
                ));
                continue;
            }
            let tol = f32_tolerance(name);
            // Only the structural-flip features are exempt off the reference (none
            // today); everything else is enforced on every platform.
            let enforce = reference || !XPLAT_STRUCTURAL_EXEMPT.contains(&name.as_str());
            // The golden carries two config passes per feature: gamma (cases 0..N)
            // then linear-light (N..2N). The linear-light path runs the sRGB OETF
            // (powf + fmla) and lands many threshold/count features right on their
            // decision boundary on HDR content, so on portable platforms those
            // columns flip *discretely* (e.g. a 34→35 bin count, not a bounded
            // drift) and no honest tolerance bridges them. They are versioned via
            // the text-derived hash and value-checked on the x86 reference (the
            // golden-reference job, ZENANALYZE_GOLDEN_REFERENCE=1); the deterministic
            // gamma columns are the portable cross-platform tripwire.
            let checked = if reference {
                values.len()
            } else {
                values.len() / 2
            };
            let mut max_dev = 0.0f32;
            let mut first_drift: Option<String> = None;
            for (i, (v, e)) in values.iter().zip(expected).take(checked).enumerate() {
                max_dev = max_dev.max(rel_dev(*v, e));
                if first_drift.is_none() && !value_matches(*v, e, tol) {
                    first_drift = Some(format!(
                        "{name}[{i}]: {} vs golden {} (dev {:.3}%, tol {:.1}%)",
                        format_one(*v),
                        e,
                        rel_dev(*v, e) * 100.0,
                        tol * 100.0
                    ));
                }
            }
            if max_dev > 0.0 {
                spread.push((name.clone(), max_dev));
            }
            if enforce && let Some(d) = first_drift {
                drift.push(d);
            }
        }
        // Report this platform's spread vs the x86 golden — across the CI matrix
        // these logs are how the per-feature tolerances are sized empirically
        // ("shrink tolerances based on CI"). Sorted worst-first.
        spread.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        eprintln!(
            "== golden spread on this platform (max rel-dev vs x86 golden, ref={reference}) =="
        );
        for (n, d) in spread.iter().take(15) {
            let note = if XPLAT_STRUCTURAL_EXEMPT.contains(&n.as_str()) {
                ", xplat-exempt"
            } else if I686_TOLERANCE_OVERRIDES.iter().any(|(k, _)| k == n) {
                ", i686-relaxed"
            } else {
                ""
            };
            eprintln!(
                "  {n:>34}  {:>8.4}%  (tol {:.1}%{note})",
                d * 100.0,
                f32_tolerance(n) * 100.0,
            );
        }
        assert!(
            drift.is_empty(),
            "feature outputs drifted beyond tolerance from the x86 golden — a \
             behaviour changed OR a tolerance is too tight for this platform. \
             Re-bless on x86 (ZENANALYZE_BLESS_GOLDEN=1) if intended, else fix the \
             determinism / widen the measured tolerance:\n{}",
            drift.join("\n")
        );
    }

    /// Proves the version detects change: a changed value moves the hash, and the
    /// caret root participates.
    #[test]
    fn version_hash_is_change_sensitive() {
        let line0 = GOLDEN
            .lines()
            .find(|l| !l.trim().is_empty())
            .expect("golden non-empty");
        let (_, vals0) = line0.split_once('\t').expect("golden row has values");
        let perturbed = format!("{vals0}9");
        assert_ne!(
            hash_row("0.2.0", vals0),
            hash_row("0.2.0", &perturbed),
            "a changed value must change the hash"
        );
        assert_ne!(
            hash_row("0.2.0", vals0),
            hash_row("1.0.0", vals0),
            "the caret root must participate in the hash"
        );
    }

    /// The public API resolves a hash for every present feature.
    #[test]
    fn every_present_feature_has_a_version_hash() {
        for f in FeatureSet::SUPPORTED.iter() {
            assert!(
                feature_version_hash(f).is_some(),
                "feature `{}` has no golden row — re-bless the golden",
                f.name()
            );
        }
    }

    #[test]
    fn caret_root_is_the_compat_boundary() {
        assert_eq!(caret_root("0.2.7"), "0.2");
        assert_eq!(caret_root("0.2.7-rc1"), "0.2");
        assert_eq!(caret_root("0.3.0"), "0.3"); // 0.x minor IS the breaking position
        assert_eq!(caret_root("1.5.3"), "1"); // ≥1.0: minor is non-breaking
        assert_eq!(caret_root("2.0.0"), "2");
        assert_ne!(caret_root("0.2.0"), caret_root("2.0.0")); // not the bare digit
    }

    #[test]
    fn extended_06_formats_never_panic_and_hash_distinctly() {
        use std::collections::HashSet;
        use zenpixels::{
            CustomPrimaries, Gamma, HlgRendering, ImageSignalView, MatrixCoefficients, PlanarBuf,
            PlaneBuf, PlaneFormat, PlaneRole, SampleType,
        };

        let transfers = [
            Transfer::Linear,
            Transfer::Srgb,
            Transfer::Bt709,
            Transfer::Gamma22,
            Transfer::Gamma28,
            Transfer::Bt601,
            Transfer::Smpte240M,
            Transfer::Log100,
            Transfer::Log100Sqrt10,
            Transfer::Iec61966_2_4,
            Transfer::Bt1361,
            Transfer::Bt2020_10bit,
            Transfer::Bt2020_12bit,
            Transfer::AdobeRgb,
            Transfer::DciCinema,
            Transfer::Gamma(Gamma::DCI_2_6),
            Transfer::Pq,
            Transfer::Hlg(HlgMode::Scene),
            Transfer::Hlg(HlgMode::Display(HlgRendering::REFERENCE_1000_NIT)),
            Transfer::Unknown,
        ];
        let mut seen = HashSet::new();
        for tf in transfers {
            let primaries = if matches!(tf, Transfer::Hlg(HlgMode::Display(_))) {
                Primaries::Bt2020
            } else {
                Primaries::Bt709
            };
            let fmt = PixelFormat::new(
                SampleLayout::RGB8,
                ColorSpace::Rgb {
                    primaries,
                    transfer: tf,
                    range: SignalRange::Full,
                    alpha: AlphaMode::None,
                    diffuse_white: None,
                },
            )
            .unwrap();
            let h = descriptor_hash_of(&fmt, None);
            assert!(seen.insert(h), "collision on transfer {tf:?}");
        }

        let primaries_list = [
            Primaries::Bt709,
            Primaries::Bt470M,
            Primaries::Bt470Bg,
            Primaries::Bt601,
            Primaries::Smpte240M,
            Primaries::GenericFilm,
            Primaries::Bt2020,
            Primaries::Xyz,
            Primaries::DciP3,
            Primaries::DisplayP3,
            Primaries::Ebu3213,
            Primaries::AdobeRgb,
            Primaries::Unknown,
        ];
        let mut seen_p = HashSet::new();
        for pr in primaries_list {
            let fmt = PixelFormat::new(
                SampleLayout::RGB8,
                ColorSpace::Rgb {
                    primaries: pr,
                    transfer: Transfer::Srgb,
                    range: SignalRange::Full,
                    alpha: AlphaMode::None,
                    diffuse_white: None,
                },
            )
            .unwrap();
            let h = descriptor_hash_of(&fmt, None);
            assert!(seen_p.insert(h), "collision on primaries {pr:?}");
        }

        // Narrow range differs from Full range
        let full = PixelFormat::RGB8_SRGB;
        let narrow = full.clone().with_range(SignalRange::Narrow).unwrap();
        assert_ne!(
            descriptor_hash_of(&full, None),
            descriptor_hash_of(&narrow, None)
        );

        // Custom primaries differ from standard primaries and from each other
        let aces0 = PixelFormat::new(
            SampleLayout::RGBF32,
            ColorSpace::rgb_custom(
                CustomPrimaries::ACES_AP0,
                Transfer::Linear,
                SignalRange::Full,
                AlphaMode::None,
                None,
            ),
        )
        .unwrap();
        let acescg = PixelFormat::new(
            SampleLayout::RGBF32,
            ColorSpace::rgb_custom(
                CustomPrimaries::ACES_CG,
                Transfer::Linear,
                SignalRange::Full,
                AlphaMode::None,
                None,
            ),
        )
        .unwrap();
        assert_ne!(
            descriptor_hash_of(&aces0, None),
            descriptor_hash_of(&acescg, None)
        );
        assert_ne!(
            descriptor_hash_of(&aces0, None),
            descriptor_hash_of(&PixelFormat::RGBF32_LINEAR, None)
        );

        // Planar & ImageSignalView hashing
        let y = PlaneBuf::new(8, 8, PlaneFormat::new(PlaneRole::Y, SampleType::U8)).unwrap();
        let cb = PlaneBuf::new(
            4,
            4,
            PlaneFormat::new(PlaneRole::Cb, SampleType::U8).with_subsampling_420(),
        )
        .unwrap();
        let cr = PlaneBuf::new(
            4,
            4,
            PlaneFormat::new(PlaneRole::Cr, SampleType::U8).with_subsampling_420(),
        )
        .unwrap();
        let p = PlanarBuf::new(8, 8, vec![y, cb, cr])
            .unwrap()
            .with_color(ColorSpace::SRGB)
            .with_matrix_coefficients(MatrixCoefficients::BT709)
            .with_range_override(SignalRange::Narrow);
        let pv = p.as_view();
        let ph = planar_descriptor_hash(&pv);
        assert_eq!(ph, signal_descriptor_hash(&ImageSignalView::Planar(pv)));
        assert_ne!(ph, rgb8_srgb_descriptor_hash());
    }
}
