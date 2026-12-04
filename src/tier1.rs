//! Tier 1: variance, edges, chroma stats, uniformity, palette.
//!
//! Sparse stripe sampling (8-row stripes, ~500k pixel budget — same
//! heuristic `coefficient::analysis::feature_extract` uses, ported
//! byte-for-byte so the parity test is meaningful).
//!
//! Each active stripe pulls 9 rows (8-row block + lookahead for the
//! vertical-gradient edge term) into a stripe scratch via
//! [`RowStream`], then runs the existing single-pass row scan over
//! that scratch. No full-image RGB8 materialization.
//!
//! Hot loop is `accumulate_row`, dispatched through `archmage::incant!`
//! to v3 / NEON / WASM128 / scalar. The 24-byte fixed-array chunks
//! prove the size to LLVM, eliminating interior bounds checks and
//! letting the autovectorizer fully unroll the 8-pixel batch.

use super::feature::RawAnalysis;
use super::row_stream::RowStream;
use archmage::{incant, magetypes};

use crate::simd_math::{TierMulAdd, fixed_reduce8, rsqrt_stable, rsqrt_stable_scalar};

// ---------------------------------------------------------------------------
// Tier-aware RGB24 chunk-8 deinterleave dispatch
// ---------------------------------------------------------------------------
//
// The hot loops below process 8 packed-RGB24 pixels per chunk and want
// the result as 3 × `[f32; 8]` so the magetypes-generic `f32x8::load`
// can pick them up. The naive `for i in 0..8 { arr[i] = c[i*3] as f32 }`
// scatter compiles to a 21-`vpinsrb` chain on AVX2 (~5× slower than the
// optimal `vpshufb` pattern; see closed PR #17 in zenanalyze and the
// `garb::deinterleave` benches that ship the optimal kernel).
//
// We hide the per-tier choice behind a sealed trait so each magetypes
// monomorphization picks its own impl at compile time:
// - `X64V3Token` / `X64V4Token` route to garb's hand-tuned AVX2 kernel
//   (V4 hardware downcasts to V3 since AVX2 is a strict subset).
// - Other tokens (`NeonToken`, `Wasm128Token`, `ScalarToken`) call the
//   scalar fallback in garb, which inlines into the caller's
//   target_feature region and lets LLVM autovectorize. The inline
//   keeps zenanalyze unsafe-free (`unsafe_code = "forbid"`); the
//   raw intrinsics live behind garb's safe wrappers.
// `garb::deinterleave` is deprecated in 0.2.x ahead of 0.3.0; keep the tuned
// 8-pixel vpshufb path until migrating to zenpixels-convert.
#[allow(deprecated)]
mod deinterleave_dispatch {
    // Only the x86_64 impls below use `#[arcane]`; on other arches the
    // import is dead and trips `unused_imports` under `-D warnings`.
    #[cfg(target_arch = "x86_64")]
    use archmage::arcane;

    /// Sealed trait — implemented for every token magetypes might hand
    /// us in the v4/v3/neon/wasm128/scalar tier list. Sealed because
    /// callers shouldn't extend it; if a new tier is added, add the impl
    /// here at the same time as the `#[magetypes(...)]` axis.
    pub trait DeinterleaveRgb24Chunk8: Copy {
        fn rgb24_chunk8(self, chunk: &[u8; 24]) -> ([f32; 8], [f32; 8], [f32; 8]);
    }

    // `#[arcane]` generates a safe outer wrapper with `#[target_feature]`
    // applied to the body, so callers don't need to be in a matching
    // target_feature region themselves. Inlining keeps the call free of
    // dispatch cost when the magetypes-generated caller happens to share
    // the same features (which is the common case here — the magetypes
    // v3 monomorphization already runs under AVX2 attrs).
    #[cfg(target_arch = "x86_64")]
    #[arcane]
    fn rgb24_chunk8_via_garb_v3(
        _token: archmage::X64V3Token,
        chunk: &[u8; 24],
    ) -> ([f32; 8], [f32; 8], [f32; 8]) {
        garb::deinterleave::rgb24_chunk8_to_planes_tokenless_v3(chunk)
    }

    #[cfg(target_arch = "x86_64")]
    impl DeinterleaveRgb24Chunk8 for archmage::X64V3Token {
        #[inline(always)]
        fn rgb24_chunk8(self, chunk: &[u8; 24]) -> ([f32; 8], [f32; 8], [f32; 8]) {
            rgb24_chunk8_via_garb_v3(self, chunk)
        }
    }

    #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
    impl DeinterleaveRgb24Chunk8 for archmage::X64V4Token {
        #[inline(always)]
        fn rgb24_chunk8(self, chunk: &[u8; 24]) -> ([f32; 8], [f32; 8], [f32; 8]) {
            // AVX-512 hardware runs AVX2 instructions; downcast and reuse the
            // V3 kernel. A bespoke AVX-512 path could pack two 8-pixel chunks
            // into one f32x16, but the surrounding magetypes loop is f32x8 —
            // wider would need a structural change.
            rgb24_chunk8_via_garb_v3(self.v3(), chunk)
        }
    }

    #[cfg(target_arch = "aarch64")]
    impl DeinterleaveRgb24Chunk8 for archmage::NeonToken {
        #[inline(always)]
        fn rgb24_chunk8(self, chunk: &[u8; 24]) -> ([f32; 8], [f32; 8], [f32; 8]) {
            // No 8-pixel NEON kernel in garb yet (vld3_u8 has no safe
            // wrapper; the q-suffix variant is 16-pixel). Scalar fallback
            // inlines and gets autovec'd in the NEON region.
            garb::deinterleave::rgb24_chunk8_to_planes_scalar(chunk)
        }
    }

    #[cfg(target_arch = "wasm32")]
    impl DeinterleaveRgb24Chunk8 for archmage::Wasm128Token {
        #[inline(always)]
        fn rgb24_chunk8(self, chunk: &[u8; 24]) -> ([f32; 8], [f32; 8], [f32; 8]) {
            garb::deinterleave::rgb24_chunk8_to_planes_scalar(chunk)
        }
    }

    impl DeinterleaveRgb24Chunk8 for archmage::ScalarToken {
        #[inline(always)]
        fn rgb24_chunk8(self, chunk: &[u8; 24]) -> ([f32; 8], [f32; 8], [f32; 8]) {
            garb::deinterleave::rgb24_chunk8_to_planes_scalar(chunk)
        }
    }
}
use deinterleave_dispatch::DeinterleaveRgb24Chunk8;

/// Source pixel element for the tier kernels — `u8` (gamma display bytes, the SDR
/// fast path) or `f32` (display-scaled linear, the HDR-correct path where
/// super-white survives as `> 255.0`). Both deinterleave one 8-pixel RGB chunk
/// into 3 × `[f32; 8]` planes for the shared f32x8 compute, so there is ONE kernel
/// body (no drift) — the only per-type difference is this load. `u8` keeps garb's
/// tuned `vpshufb` deinterleave (no SDR regression); `f32` is a plain gather of an
/// already-linear row. `base` is an element index into `rows` either way (the row
/// stride is `width * 3` elements for both).
pub(crate) trait ChunkInput: Copy + Default {
    /// Deinterleave one 8-pixel RGB chunk (`&[Self; 24]`) into 3 × `[f32; 8]` planes.
    fn load_chunk8<Tok: DeinterleaveRgb24Chunk8>(
        chunk: &[Self; 24],
        token: Tok,
    ) -> ([f32; 8], [f32; 8], [f32; 8]);
    /// Widen one channel value to f32 (u8 → `value as f32`; f32 → identity) for the
    /// scalar edge / chroma-gradient stencil.
    fn to_f32(self) -> f32;
    /// Fetch one display-domain row from the stream into `dst` (u8 → `fetch_into`, the
    /// SDR/gamma path; f32 → `fetch_f32_into`, the HDR-correct unclamped path).
    fn fetch_row(stream: &mut RowStream<'_>, y: u32, dst: &mut [Self]);
    /// Narrow back to display-range `u8` (u8 → identity, byte-identical SDR; f32 →
    /// clamp `[0,255]`). Used only by integer-domain scalar tails that can't take f32
    /// (e.g. tier-2's quantized-YCbCr chroma tail); the f32 SIMD bulk stays unclamped.
    fn to_u8_clamped(self) -> u8;
}

impl ChunkInput for u8 {
    #[inline(always)]
    fn load_chunk8<Tok: DeinterleaveRgb24Chunk8>(
        chunk: &[u8; 24],
        token: Tok,
    ) -> ([f32; 8], [f32; 8], [f32; 8]) {
        token.rgb24_chunk8(chunk)
    }
    #[inline(always)]
    fn to_f32(self) -> f32 {
        self as f32
    }
    #[inline(always)]
    fn fetch_row(stream: &mut RowStream<'_>, y: u32, dst: &mut [u8]) {
        stream.fetch_into(y, dst);
    }
    #[inline(always)]
    fn to_u8_clamped(self) -> u8 {
        self
    }
}

impl ChunkInput for f32 {
    #[inline(always)]
    fn load_chunk8<Tok: DeinterleaveRgb24Chunk8>(
        chunk: &[f32; 24],
        _token: Tok,
    ) -> ([f32; 8], [f32; 8], [f32; 8]) {
        let mut r = [0.0f32; 8];
        let mut g = [0.0f32; 8];
        let mut b = [0.0f32; 8];
        for i in 0..8 {
            r[i] = chunk[i * 3];
            g[i] = chunk[i * 3 + 1];
            b[i] = chunk[i * 3 + 2];
        }
        (r, g, b)
    }
    #[inline(always)]
    fn to_f32(self) -> f32 {
        self
    }
    #[inline(always)]
    fn fetch_row(stream: &mut RowStream<'_>, y: u32, dst: &mut [f32]) {
        stream.fetch_f32_into(y, dst);
    }
    #[inline(always)]
    fn to_u8_clamped(self) -> u8 {
        self.clamp(0.0, 255.0) as u8
    }
}

// Luma weights are no longer constants — they're picked per-source-
// primaries by `crate::luma::LumaWeights::for_primaries(...)` and
// threaded into the SIMD kernels as `kr / kg / kb` parameters.
const EDGE_THRESH_SQ: f32 = 400.0; // (|∇L| > 20)²

/// Stripe height. Matches the 8×8 block size used for uniformity so
/// each stripe contributes complete blocks without partial-block
/// artifacts.
const STRIPE_H: usize = 8;

/// Pixel budget for stripe sampling (~1 ms at 4K on a 7950X). This
/// is the value the oracle decision trees were trained against — see
/// the threshold contract in `crate`-level docs. Re-exported as
/// `AnalyzerConfig::default().pixel_budget`.
pub(crate) const DEFAULT_PIXEL_BUDGET: usize = 500_000;

#[derive(Clone, Copy)]
struct PixelStats {
    luma_sum: f64,
    luma_sq_sum: f64,
    cb_sum: f64,
    cb_sq_sum: f64,
    cr_sum: f64,
    cr_sq_sum: f64,
    edge_count: u64,
    cb_grad_sum: f64,
    cr_grad_sum: f64,
    chroma_grad_count: u64,
    /// Hasler-Süsstrunk M3 colourfulness intermediates.
    /// `rg = R − G`, `yb = 0.5·(R + G) − B` per pixel.
    rg_sum: f64,
    rg_sq_sum: f64,
    yb_sum: f64,
    yb_sq_sum: f64,
    /// Discrete Laplacian of luma over interior pixels:
    /// `∇²L = L[x-1] + L[x+1] + L[y-1] + L[y+1] − 4·L[x,y]`.
    /// Sum + sum-of-squares for the variance reduction.
    laplacian_sum: f64,
    laplacian_sq_sum: f64,
    laplacian_count: u64,
    /// 256-bin histogram of `|∇²L|` clamped to `[0, 255]`. Drives
    /// `LaplacianVarianceP{50,75,90,99}` and `…Peak` distributional
    /// features. The clamp absorbs the rare extreme magnitudes
    /// (|lap| > 255 happens at ≤ 0.5% of pixels in natural-image
    /// content) into bin 255 — those pixels are by definition
    /// "peak" anyway, so the lossy clamp doesn't matter for the
    /// peak/p99 use case. Bin width = 1 luma unit.
    laplacian_histogram: [u32; 256],
    /// Skin-tone pixel count: pigmentation-invariant Chai-Ngan YCbCr
    /// gate computed lane-wise in the f32x8 stats pass alongside
    /// luma/chroma stats. Branchless: lane mask → blend(1.0, 0.0) → sum.
    skin_count: u64,
    /// Edge-slope (gradient magnitude) running stats over pixels that
    /// crossed `EDGE_THRESH_SQ`. Accumulated branchlessly inside the
    /// existing edge inner loop — we already know `grad_sq` and
    /// whether it crossed; multiply by the mask to add 0 on misses.
    edge_grad_sum: f64,
    edge_grad_sq_sum: f64,
    edge_grad_count: u64,
    /// Sums for HVS feature `ChromaLumaCovariance{Cb,Cr}` (ids 132/133):
    /// `Σ Y·Cb`, `Σ Y·Cr` and the marginal `Σ Cb`, `Σ Cb²`, `Σ Cr`, `Σ Cr²`
    /// of a **gray-exact** chroma — `Cb = (kr·(B−R) + kg·(B−G))/255`,
    /// `Cr = (kg·(R−G) + kb·(R−B))/255`, algebraically `(B−Y)/255` and
    /// `(R−Y)/255` (the luma weights sum to 1) but computed from channel
    /// differences so `R = G = B` gives exactly `0.0`. The always-on
    /// `cb_sum`/`cr_sum` above use `(B − Y)/255` with the rounded luma and
    /// drive `chroma_complexity` unchanged; on gray input those are a
    /// rounding residue, which made the Pearson of a gray gradient nonzero.
    /// FULL-gated (the SIMD path const-folds them away on `!FULL`).
    y_cb_sum: f64,
    y_cr_sum: f64,
    cov_cb_sum: f64,
    cov_cb_sq_sum: f64,
    cov_cr_sum: f64,
    cov_cr_sq_sum: f64,
    /// Per-orientation absolute-gradient sums for HVS feature
    /// `OrientationEnergyRatio` (proposal 2026-05-17, id 136). Each
    /// holds `Σ |G_θ|` over interior stripe pixels for one of the four
    /// discrete kernels (0°, 45°, 90°, 135°). Computed inside the
    /// existing edge inner loop using neighbours already loaded for
    /// the `edge_count` / `edge_grad_*` accumulators.
    orient_sum_0: f64,
    orient_sum_45: f64,
    orient_sum_90: f64,
    orient_sum_135: f64,
    orient_count: u64,
}

impl Default for PixelStats {
    fn default() -> Self {
        // [u32; 256] doesn't auto-impl Default (the auto-derived
        // arrays cap at length 32). Manually construct a zero state.
        Self {
            luma_sum: 0.0,
            luma_sq_sum: 0.0,
            cb_sum: 0.0,
            cb_sq_sum: 0.0,
            cr_sum: 0.0,
            cr_sq_sum: 0.0,
            edge_count: 0,
            cb_grad_sum: 0.0,
            cr_grad_sum: 0.0,
            chroma_grad_count: 0,
            rg_sum: 0.0,
            rg_sq_sum: 0.0,
            yb_sum: 0.0,
            yb_sq_sum: 0.0,
            laplacian_sum: 0.0,
            laplacian_sq_sum: 0.0,
            laplacian_count: 0,
            laplacian_histogram: [0u32; 256],
            skin_count: 0,
            edge_grad_sum: 0.0,
            edge_grad_sq_sum: 0.0,
            edge_grad_count: 0,
            y_cb_sum: 0.0,
            y_cr_sum: 0.0,
            cov_cb_sum: 0.0,
            cov_cb_sq_sum: 0.0,
            cov_cr_sum: 0.0,
            cov_cr_sq_sum: 0.0,
            orient_sum_0: 0.0,
            orient_sum_45: 0.0,
            orient_sum_90: 0.0,
            orient_sum_135: 0.0,
            orient_count: 0,
        }
    }
}

impl PixelStats {
    fn merge(&mut self, o: &PixelStats) {
        self.luma_sum += o.luma_sum;
        self.luma_sq_sum += o.luma_sq_sum;
        self.cb_sum += o.cb_sum;
        self.cb_sq_sum += o.cb_sq_sum;
        self.cr_sum += o.cr_sum;
        self.cr_sq_sum += o.cr_sq_sum;
        self.edge_count += o.edge_count;
        self.cb_grad_sum += o.cb_grad_sum;
        self.cr_grad_sum += o.cr_grad_sum;
        self.chroma_grad_count += o.chroma_grad_count;
        self.rg_sum += o.rg_sum;
        self.rg_sq_sum += o.rg_sq_sum;
        self.yb_sum += o.yb_sum;
        self.yb_sq_sum += o.yb_sq_sum;
        self.laplacian_sum += o.laplacian_sum;
        self.laplacian_sq_sum += o.laplacian_sq_sum;
        self.laplacian_count += o.laplacian_count;
        for i in 0..256 {
            self.laplacian_histogram[i] += o.laplacian_histogram[i];
        }
        self.skin_count += o.skin_count;
        self.edge_grad_sum += o.edge_grad_sum;
        self.edge_grad_sq_sum += o.edge_grad_sq_sum;
        self.edge_grad_count += o.edge_grad_count;
        self.y_cb_sum += o.y_cb_sum;
        self.y_cr_sum += o.y_cr_sum;
        self.cov_cb_sum += o.cov_cb_sum;
        self.cov_cb_sq_sum += o.cov_cb_sq_sum;
        self.cov_cr_sum += o.cov_cr_sum;
        self.cov_cr_sq_sum += o.cov_cr_sq_sum;
        self.orient_sum_0 += o.orient_sum_0;
        self.orient_sum_45 += o.orient_sum_45;
        self.orient_sum_90 += o.orient_sum_90;
        self.orient_sum_135 += o.orient_sum_135;
        self.orient_count += o.orient_count;
    }
}

/// Populate Tier 1 fields on `out`. Other fields are left untouched.
///
/// `pixel_budget` controls the stripe step (see [`compute_stripe_step`]).
/// Pass [`DEFAULT_PIXEL_BUDGET`] to match the oracle-trained reference
/// behavior; pass a smaller value for proxy-server speed (with reduced
/// feature precision on multi-megapixel inputs).
/// Per-call dispatch knobs for the Tier 1 stripe sweep. Lets the
/// caller skip optional accumulators / passes that the requested
/// `FeatureSet` doesn't need, recovering register pressure on the
/// AVX2 hot path. Computed once per `analyze_features` call from
/// `feature::TIER1_EXTRAS_FEATURES`.
#[derive(Clone, Copy)]
pub(crate) struct Tier1Dispatch {
    /// Skip the separate Laplacian SIMD row pass when
    /// `LaplacianVariance` isn't requested.
    pub(crate) wants_laplacian: bool,
    /// Run the full SIMD kernel's optional accumulators
    /// (luma_sum/sq for Variance, rg/yb for Colourfulness, edge_grad
    /// sums for EdgeSlopeStdev). Gated on the Skin axis below — on
    /// AVX2's 16-register file the kernel runs out of YMM regs when
    /// FULL + SKIN are both live, so peel them apart.
    pub(crate) wants_full_kernel: bool,
    /// Run the BT.601 chroma matrix + Chai-Ngan skin-tone gate.
    /// Independent of `wants_full_kernel` — `SkinToneFraction` can
    /// be queried on its own without paying for Variance /
    /// Colourfulness / EdgeSlope, and likewise `Variance` doesn't
    /// pay for the skin gate's 6 mask compares + 5 ANDs + 2 chroma
    /// FMAs per chunk. Splitting this out off `wants_full_kernel`
    /// is the AVX2-register-pressure relief flagged by `cargo asm`.
    pub(crate) wants_skin: bool,
}

impl Tier1Dispatch {
    pub(crate) fn full() -> Self {
        Self {
            wants_laplacian: true,
            wants_full_kernel: true,
            wants_skin: true,
        }
    }
}

pub fn extract_tier1_into<R: ChunkInput>(
    out: &mut RawAnalysis,
    stream: &mut RowStream<'_>,
    pixel_budget: usize,
) {
    extract_tier1_into_dispatch::<R>(out, stream, pixel_budget, Tier1Dispatch::full());
}

// `unused_assignments` / `unused_variables`: the smooth-soft-sum
// accumulators (#118 / #119) and chroma-grad cubic moments (#117) are
// gated to `cfg(feature = "experimental")` at writeback, but are
// computed unconditionally inside the SIMD/scalar inner loops to
// keep the kernel signature stable across feature combinations.
#[allow(unused_assignments, unused_variables)]
pub(crate) fn extract_tier1_into_dispatch<R: ChunkInput>(
    out: &mut RawAnalysis,
    stream: &mut RowStream<'_>,
    pixel_budget: usize,
    dispatch: Tier1Dispatch,
) {
    let w = stream.width() as usize;
    let h = stream.height() as usize;
    if w < 2 || h < 2 {
        return;
    }

    // Per-primaries luma weights — wide-gamut u8 sources go through
    // RowStream's Native zero-copy path with their bytes intact, so
    // the analyzer must use the right matrix for those bytes (BT.2020
    // for Rec.2020 sources, etc.) rather than the BT.601 sRGB
    // baseline. See `crate::luma::LumaWeights::for_primaries`.
    let weights = crate::luma::LumaWeights::for_primaries(stream.primaries());

    let stripe_step = compute_stripe_step(w, h, pixel_budget);
    let row_bytes = w * 3;
    let blocks_x = w / STRIPE_H;
    let total_stripes = h / STRIPE_H;

    // Stagger the starting stripe by a per-image deterministic phase
    // offset. Without this, fixed-pitch stripe sampling aliases against
    // any image structure that shares a period with the stripe step:
    // a 2 K-wide synthetic with 64-row text bands hit a measured 655 %
    // variance error vs full-scan ground truth at default budget. The
    // staggered version cuts that to ~94 % at zero locality cost and
    // zero accuracy regression on smooth / photographic inputs.
    //
    // Phase derived from `(width, height, sampled-row-byte-prefix)` so
    // the same image always staggers the same way. `stripe_step == 1`
    // (full-scan budget) collapses staggering to a no-op.
    let phase = if stripe_step <= 1 {
        0
    } else {
        compute_stripe_phase(w, h, stream, stripe_step)
    };

    // Stripe scratch holds 9 rows (the 8-row stripe + the lookahead
    // row for vertical gradient at the last interior row of the
    // stripe). Allocated once, reused across every active stripe.
    // 9 × max_width × 3 = ~108 kb at 4K width.
    let stripe_rows = STRIPE_H + 1;
    let mut stripe_buf = vec![R::default(); stripe_rows * row_bytes];

    // Laplacian luma scratch (prev / cur / next row), reused across every
    // sampled interior row instead of re-allocated per row inside the SIMD
    // kernel. DHAT attributed ~1,300 allocs / Mpx — a large share of the
    // analyze-pass `memset` — to these three per-row `vec![0.0; w]`s. Only
    // allocated when the laplacian pass actually runs (`SUPPORTED` requests
    // it; lean orchestrator FeatureSets don't).
    let (mut lap_prev, mut lap_cur, mut lap_next) = if dispatch.wants_laplacian {
        (vec![0.0f32; w], vec![0.0f32; w], vec![0.0f32; w])
    } else {
        (Vec::new(), Vec::new(), Vec::new())
    };

    let mut stats = PixelStats::default();
    let mut sampled_pixels: u64 = 0;
    let mut sampled_interior: u64 = 0;
    let mut uniform_blocks: u32 = 0;
    let mut total_blocks: u32 = 0;
    let mut flat_color_blocks: u32 = 0;
    // Grayscale signal: count pixels where the per-pixel R / G / B
    // range is small. Threshold 4 matches the noise-tolerant range
    // used by FlatColorBlockRatio and absorbs JPEG-grade chroma noise
    // around true neutrals. Ratio computed at the end of the tier.
    // GrayscaleScore moved to the always-full-scan palette tier —
    // 100 % coverage required because downstream uses the score as a
    // binary classifier (`>= 0.99` ⇒ encode as grayscale). Stripe
    // sampling here would let a single colour pixel slip past the
    // gate at ~5 % budget. See `palette::scan_palette` and the
    // grayscale_score writeback in `lib.rs`.
    // SkinToneFraction and EdgeSlopeStdev are now computed inside
    // accumulate_row_simd alongside luma/chroma stats — see the
    // `skin_count`, `edge_grad_sum`, `edge_grad_sq_sum`,
    // `edge_grad_count` fields on `PixelStats`. The previous
    // separate scalar walks (`accumulate_per_pixel_extras_dispatch`,
    // `count_skin_tone_pixels`, `accumulate_edge_slope_sums`) added
    // 1-2 row passes over data already L1-resident from the SIMD
    // pass; folding them in saves the load traffic.
    // Palette counting moved to the always-full-scan `palette` tier
    // (see `palette::scan_palette`). Tier 1 used to do this here but
    // budget-sampled palette undercounts colours; the dedicated tier
    // counts every pixel for an exact `distinct_color_bins`.
    let mut block_var_min: f32 = f32::INFINITY;
    let mut block_var_max: f32 = 0.0;
    let mut block_var_sum: f64 = 0.0;

    let mut stripe_idx = phase;
    while stripe_idx < total_stripes {
        let y_start = stripe_idx * STRIPE_H;
        let stripe_end = (y_start + STRIPE_H).min(h);
        let lookahead_end = (stripe_end + 1).min(h);

        // Pre-fetch 8 stripe rows + 1 lookahead row.
        let avail = lookahead_end - y_start;
        for i in 0..avail {
            R::fetch_row(
                stream,
                (y_start + i) as u32,
                &mut stripe_buf[i * row_bytes..(i + 1) * row_bytes],
            );
        }

        // --- Stats + edges + colourfulness over each row in this stripe ---
        for dy in 0..STRIPE_H {
            let y_local = dy;
            if y_start + y_local >= h {
                break;
            }
            let row_off = y_local * row_bytes;
            let next_row_off = if y_start + y_local + 1 < h {
                Some((y_local + 1) * row_bytes)
            } else {
                None
            };

            accumulate_row_dispatch(
                &stripe_buf,
                row_off,
                next_row_off,
                w,
                &weights,
                dispatch.wants_full_kernel,
                dispatch.wants_skin,
                &mut stats,
            );

            // Laplacian: 3-row window. Skip the topmost row of the
            // image (no `prev_row` available) and the bottom row of
            // the stripe (will be picked up by the lookahead row of
            // *this* stripe — see the prev_row index below).
            //
            // Whole pass elided when the caller's `FeatureSet` doesn't
            // intersect `TIER1_EXTRAS_FEATURES` (no `LaplacianVariance`
            // request) — saves a separate SIMD row walk per interior
            // sampled row. Dominant `LaplacianVariance` consumer is
            // `FeatureSet::SUPPORTED`; orchestrator-style callers like
            // zenjpeg's `ADAPTIVE_FEATURES` don't request it.
            if dispatch.wants_laplacian
                && y_start + y_local >= 1
                && y_start + y_local + 1 < h
                && y_local >= 1
            {
                let prev_off = (y_local - 1) * row_bytes;
                let cur_off = row_off;
                let nxt_off = (y_local + 1) * row_bytes;
                let prev_row = &stripe_buf[prev_off..prev_off + row_bytes];
                let cur_row = &stripe_buf[cur_off..cur_off + row_bytes];
                let nxt_row = &stripe_buf[nxt_off..nxt_off + row_bytes];
                accumulate_laplacian_dispatch(
                    prev_row,
                    cur_row,
                    nxt_row,
                    w,
                    &weights,
                    &mut lap_prev,
                    &mut lap_cur,
                    &mut lap_next,
                    &mut stats,
                );
            }

            // SkinToneFraction + EdgeSlopeStdev were folded INTO
            // `accumulate_row_simd` — see the SIMD pass above and the
            // `skin_count` / `edge_grad_*` accumulators on `PixelStats`.
            // No separate per-pixel-extras row walk; one fewer load
            // pass per row, all classification work inside the
            // already-AVX2-active target_feature region.
            let _ = next_row_off; // still used by the SIMD edge pass
            let _ = row_bytes;
            sampled_pixels += w as u64;
            if next_row_off.is_some() {
                sampled_interior += (w - 1) as u64;
            }
        }

        // --- 8×8 block stats: luma uniformity + per-channel flat color ---
        // One kernel for every stripe. Full stripes pass rows = STRIPE_H (the
        // calibrated 8×8 path); the last short stripe of a non-multiple-of-8
        // image passes rows < 8 and the block is 8×rows. There is no separate
        // floored scalar tail anymore — every stripe uses the same luma
        // definition (so the SIMD and scalar arms agree), and partial stripes
        // normalise by their true pixel count instead of always dividing by 64.
        let stripe_rows = (h - y_start).min(STRIPE_H);
        if stripe_rows > 0 && blocks_x > 0 {
            let s = stripe_block_stats_dispatch(
                &stripe_buf[..stripe_rows * row_bytes],
                row_bytes,
                blocks_x,
                stripe_rows,
            );
            uniform_blocks += s.uniform_blocks;
            flat_color_blocks += s.flat_color_blocks;
            total_blocks += blocks_x as u32;
            if s.min_variance < block_var_min {
                block_var_min = s.min_variance;
            }
            if s.max_variance > block_var_max {
                block_var_max = s.max_variance;
            }
            block_var_sum += s.variance_sum;
        }

        stripe_idx += stripe_step;
    }

    // ---------- Reduce ----------
    let n = sampled_pixels as f64;
    if n < 1.0 {
        // No pixels sampled at all — the image is shorter than one stripe
        // (e.g. a 4-row input), so the tier-1 reduce below would divide by
        // zero. The percentile / windowed features are UNDEFINED here: NaN
        // them (#49) so they drop to None and `analyze_features` recovers
        // them by mirror-tiling, instead of leaving a misleading 0.0. The
        // other tier-1 outputs keep their 0.0 defaults (their value at zero
        // samples).
        out.laplacian_variance_p50 = f32::NAN;
        out.laplacian_variance_p75 = f32::NAN;
        out.laplacian_variance_p90 = f32::NAN;
        out.laplacian_variance_p99 = f32::NAN;
        out.laplacian_variance_peak = f32::NAN;
        out.luma_kurtosis = f32::NAN;
        return;
    }
    let luma_mean = stats.luma_sum / n;
    out.variance = (stats.luma_sq_sum / n - luma_mean * luma_mean).max(0.0) as f32;
    out.edge_density = if sampled_interior > 0 {
        (stats.edge_count as f64 / sampled_interior as f64) as f32
    } else {
        0.0
    };
    let cb_mean = stats.cb_sum / n;
    let cr_mean = stats.cr_sum / n;
    let cb_var = (stats.cb_sq_sum / n - cb_mean * cb_mean).max(0.0);
    let cr_var = (stats.cr_sq_sum / n - cr_mean * cr_mean).max(0.0);
    out.chroma_complexity = (cb_var + cr_var).sqrt() as f32;
    out.uniformity = if total_blocks > 0 {
        uniform_blocks as f32 / total_blocks as f32
    } else {
        1.0
    };
    if stats.chroma_grad_count > 0 {
        let gc = stats.chroma_grad_count as f64;
        out.cb_sharpness = (stats.cb_grad_sum / gc) as f32;
        out.cr_sharpness = (stats.cr_grad_sum / gc) as f32;
    }
    // `distinct_color_bins` is populated by the always-full-scan
    // `palette` tier in `analyze_with`, AFTER tier 1 runs. Tier 1
    // doesn't touch palette features.
    out.flat_color_block_ratio = if total_blocks > 0 {
        flat_color_blocks as f32 / total_blocks as f32
    } else {
        0.0
    };
    // Hasler-Süsstrunk M3 colourfulness:
    //   M3 = sqrt(σ_rg² + σ_yb²) + 0.3 * sqrt(μ_rg² + μ_yb²)
    let mu_rg = stats.rg_sum / n;
    let mu_yb = stats.yb_sum / n;
    let var_rg = (stats.rg_sq_sum / n - mu_rg * mu_rg).max(0.0);
    let var_yb = (stats.yb_sq_sum / n - mu_yb * mu_yb).max(0.0);
    let sigma_term = (var_rg + var_yb).sqrt();
    let mu_term = (mu_rg * mu_rg + mu_yb * mu_yb).sqrt();
    // The three writes below land in `RawAnalysis` fields that are
    // cfg-gated behind the `experimental` cargo feature; the SIMD
    // accumulators that produced them are computed unconditionally
    // (lane-parallel — skipping individual lanes wouldn't save work)
    // but the field doesn't exist when `experimental` is off, so the
    // store is gated to match.
    {
        out.colourfulness = (sigma_term + 0.3 * mu_term) as f32;
    }
    // Laplacian variance: variance of ∇²L over interior pixels.
    // Pixel-scale dependent: a sharp content edge spans more pixels
    // at higher resolution, so the per-pixel ∇² magnitude is smaller.
    // Compensate by scaling by sqrt(megapixels).
    {
        out.laplacian_variance = if stats.laplacian_count > 0 {
            let lc = stats.laplacian_count as f64;
            let mu = stats.laplacian_sum / lc;
            let var = (stats.laplacian_sq_sum / lc - mu * mu).max(0.0);
            let mp = (w as f64 * h as f64 / 1_000_000.0).max(1e-3);
            ((var / 1e3) * mp.sqrt()) as f32
        } else {
            0.0
        };
        // Laplacian percentiles: prefix-sum the 256-bin histogram of
        // `|∇²L|` to find the smallest bin where the cumulative
        // count crosses each quantile. Bin index doubles as the
        // feature value (bin width = 1 luma unit). Peak = highest
        // non-empty bin.
        //
        // Per-feature minimum-sample-count floor (#49): below
        // `MIN_PIXELS_FOR_LAPLACIAN_PERCENTILE` (1024 sampled
        // interior pixels — roughly a 32×32 image at full sampling)
        // the percentile read is statistically meaningless. Emit
        // `f32::NAN` for all five fields so `AnalysisResults::set`
        // drops them out of the result map; codec falls back via
        // its OOD-bounds machinery.
        const MIN_PIXELS_FOR_LAPLACIAN_PERCENTILE: u64 = 1024;
        let total: u64 = stats.laplacian_histogram.iter().map(|&c| c as u64).sum();
        // #49: floor on the GEOMETRIC interior count too, not just the
        // histogram total. At tiny widths the laplacian pass accumulates
        // padded / zero-initialized stripe lanes (inflating `total` past the
        // floor with bogus zero-∇² samples that pile into bin 0), so a
        // `total`-only check would wrongly emit a 0.0 percentile instead of
        // marking it undefined. `(w-2)*(h-2)` is the true ceiling on interior
        // pixels and can't be inflated — below the floor → NaN (dropped to
        // None), which `analyze_features` then recovers by mirror-tiling.
        let geom_interior = (w.saturating_sub(2) as u64) * (h.saturating_sub(2) as u64);
        if geom_interior < MIN_PIXELS_FOR_LAPLACIAN_PERCENTILE
            || total < MIN_PIXELS_FOR_LAPLACIAN_PERCENTILE
        {
            out.laplacian_variance_p50 = f32::NAN;
            out.laplacian_variance_p75 = f32::NAN;
            out.laplacian_variance_p90 = f32::NAN;
            out.laplacian_variance_p99 = f32::NAN;
            out.laplacian_variance_peak = f32::NAN;
        } else {
            let mut acc: u64 = 0;
            let mut p1: u32 = 0;
            let mut p5: u32 = 0;
            let mut p10: u32 = 0;
            let mut p50: u32 = 0;
            let mut p75: u32 = 0;
            let mut p90: u32 = 0;
            let mut p99: u32 = 0;
            let mut peak: u32 = 0;
            let t1 = ((total as f64) * 0.01) as u64;
            let t5 = ((total as f64) * 0.05) as u64;
            let t10 = ((total as f64) * 0.10) as u64;
            let t50 = ((total as f64) * 0.50) as u64;
            let t75 = ((total as f64) * 0.75) as u64;
            let t90 = ((total as f64) * 0.90) as u64;
            let t99 = ((total as f64) * 0.99) as u64;
            let mut found_1 = false;
            let mut found_5 = false;
            let mut found_10 = false;
            let mut found_50 = false;
            let mut found_75 = false;
            let mut found_90 = false;
            let mut found_99 = false;
            for (bin, &count) in stats.laplacian_histogram.iter().enumerate() {
                if count > 0 {
                    peak = bin as u32;
                }
                acc += count as u64;
                if !found_1 && acc >= t1 {
                    p1 = bin as u32;
                    found_1 = true;
                }
                if !found_5 && acc >= t5 {
                    p5 = bin as u32;
                    found_5 = true;
                }
                if !found_10 && acc >= t10 {
                    p10 = bin as u32;
                    found_10 = true;
                }
                if !found_50 && acc >= t50 {
                    p50 = bin as u32;
                    found_50 = true;
                }
                if !found_75 && acc >= t75 {
                    p75 = bin as u32;
                    found_75 = true;
                }
                if !found_90 && acc >= t90 {
                    p90 = bin as u32;
                    found_90 = true;
                }
                if !found_99 && acc >= t99 {
                    p99 = bin as u32;
                    found_99 = true;
                }
            }
            out.laplacian_variance_p1 = p1 as f32;
            out.laplacian_variance_p5 = p5 as f32;
            out.laplacian_variance_p10 = p10 as f32;
            out.laplacian_variance_p50 = p50 as f32;
            out.laplacian_variance_p75 = p75 as f32;
            out.laplacian_variance_p90 = p90 as f32;
            out.laplacian_variance_p99 = p99 as f32;
            out.laplacian_variance_peak = peak as f32;
        }
        // LumaKurtosis (#116): excess kurtosis of `|∇²L|` from the
        // 256-bin histogram. Centered on the histogram mean for
        // numerical stability — central moments cancel out the offset
        // and avoid catastrophic cancellation when E[X²] ≫ Var(X).
        // O(256) reduction; runs once at end of Tier 1.
        if geom_interior < MIN_PIXELS_FOR_LAPLACIAN_PERCENTILE
            || total < MIN_PIXELS_FOR_LAPLACIAN_PERCENTILE
        {
            out.luma_kurtosis = f32::NAN;
        } else {
            let inv_total = 1.0 / total as f64;
            let mut m1 = 0.0;
            for (bin, &count) in stats.laplacian_histogram.iter().enumerate() {
                m1 += (bin as f64) * (count as f64);
            }
            m1 *= inv_total;
            let mut m2 = 0.0;
            let mut m4 = 0.0;
            for (bin, &count) in stats.laplacian_histogram.iter().enumerate() {
                let d = bin as f64 - m1;
                let d2 = d * d;
                m2 += d2 * (count as f64);
                m4 += d2 * d2 * (count as f64);
            }
            m2 *= inv_total;
            m4 *= inv_total;
            // Excess kurtosis = E[(X-μ)⁴] / (E[(X-μ)²])² − 3.
            // Subtract 3 so a Gaussian histogram reads ≈ 0.
            out.luma_kurtosis = if m2 > 1e-9 {
                (m4 / (m2 * m2) - 3.0) as f32
            } else {
                0.0
            };
        }
    }
    // Variance heterogeneity: log10(1 + max_var / max(1, mean_var)).
    // Captures how much louder the loudest block is than typical.
    {
        out.variance_spread = if total_blocks > 0 {
            let mean_var = (block_var_sum / total_blocks as f64) as f32;
            ((1.0 + block_var_max / mean_var.max(1.0)).log10()).max(0.0)
        } else {
            0.0
        };
    }
    // GrayscaleScore is no longer written here — see
    // `palette::scan_palette` and `lib.rs` for the full-scan path.
    // Skin-tone fraction: pigmentation-invariant chroma classifier
    // (Chai & Ngan 1999). Computed lane-wise inside the SIMD stats
    // pass — see `accumulate_row_simd::skin_count_v`.
    {
        out.skin_tone_fraction = if sampled_pixels > 0 {
            (stats.skin_count as f64 / sampled_pixels as f64) as f32
        } else {
            0.0
        };
    }
    // Edge-slope stddev: dispersion of luma gradient magnitudes
    // among pixels that crossed `|∇L| > 20`. Folded branchlessly
    // into the SIMD edge inner loop — see
    // `accumulate_row_simd::edge_grad_*`.
    {
        out.edge_slope_stdev = if stats.edge_grad_count >= 2 {
            let n = stats.edge_grad_count as f64;
            let mean = stats.edge_grad_sum / n;
            let var = (stats.edge_grad_sq_sum / n - mean * mean).max(0.0);
            var.sqrt() as f32
        } else {
            0.0
        };
    }
    // HVS chroma-luma covariance: Pearson(Y, Cb) and Pearson(Y, Cr)
    // over Tier-1 stripe samples, from the FULL-gated `luma_sum/sq`
    // accumulators that drive `Variance` and the gray-exact chroma sums
    // (`cov_cb_*`, `cov_cr_*`, `y_cb_sum`, `y_cr_sum`).
    //
    // Pearson(X, Y) = (n·ΣXY − ΣX·ΣY) / sqrt((n·ΣX² − (ΣX)²) · (n·ΣY² − (ΣY)²))
    //
    // Returns 0.0 when either marginal variance is degenerate: grayscale
    // input (chroma is exactly 0.0 there, so its variance term is exactly
    // 0.0 — including a gray *gradient*, which the old absolute floor on
    // the product let through), and constant patches of any colour. 0.0 is
    // the right fallback for the picker — "no exploitable chroma-luma
    // signal".
    {
        if n >= 2.0 && dispatch.wants_full_kernel {
            let lc = stats.luma_sum;
            let lsq = stats.luma_sq_sum;
            let l_var_term = (n * lsq - lc * lc).max(0.0);
            let cb_term = stats.cov_cb_sum;
            let cb_sq_term = stats.cov_cb_sq_sum;
            let cb_var_term = (n * cb_sq_term - cb_term * cb_term).max(0.0);
            let cr_term = stats.cov_cr_sum;
            let cr_sq_term = stats.cov_cr_sq_sum;
            let cr_var_term = (n * cr_sq_term - cr_term * cr_term).max(0.0);
            let cov_cb_num = n * stats.y_cb_sum - lc * cb_term;
            let cov_cr_num = n * stats.y_cr_sum - lc * cr_term;
            // A marginal is degenerate when its variance term is at most a
            // tiny fraction of its own power `n·Σx²` — i.e. the signal is
            // constant up to f32 accumulation noise (relative ~1e-7). The
            // test is scale-free, so it doesn't depend on image size or on
            // the other marginal (the old floor was absolute and on the
            // product `l_var · cb_var`, so a gray gradient's large luma
            // variance carried noise-level chroma variance past it). Exact
            // zero chroma (gray input) gives `0 <= 0` and trips it.
            const REL_VAR_FLOOR: f64 = 1e-6;
            let degenerate = |var_term: f64, sq_term: f64| var_term <= REL_VAR_FLOOR * n * sq_term;
            let l_degenerate = degenerate(l_var_term, lsq);
            out.chroma_luma_covariance_cb = if l_degenerate || degenerate(cb_var_term, cb_sq_term) {
                0.0
            } else {
                (cov_cb_num / (l_var_term * cb_var_term).sqrt()).clamp(-1.0, 1.0) as f32
            };
            out.chroma_luma_covariance_cr = if l_degenerate || degenerate(cr_var_term, cr_sq_term) {
                0.0
            } else {
                (cov_cr_num / (l_var_term * cr_var_term).sqrt()).clamp(-1.0, 1.0) as f32
            };
        } else {
            out.chroma_luma_covariance_cb = 0.0;
            out.chroma_luma_covariance_cr = 0.0;
        }
    }
    // HVS orientation-energy ratio: max(Σ |G_θ|) / mean(Σ |G_θ|)
    // over θ ∈ {0°, 45°, 90°, 135°}. Bias-free baseline = 1.0
    // (isotropic). Axis-aligned content (text / charts) lifts the
    // max well above the mean. Mean instead of min avoids the
    // degenerate "min = 0" case on perfectly axis-aligned synthetic
    // patterns (horizontal stripes have G_90 ≫ 0 but G_0 ≈ 0).
    {
        out.orientation_energy_ratio = if stats.orient_count > 0 && dispatch.wants_full_kernel {
            let s0 = stats.orient_sum_0;
            let s45 = stats.orient_sum_45;
            let s90 = stats.orient_sum_90;
            let s135 = stats.orient_sum_135;
            let mean_sum = (s0 + s45 + s90 + s135) * 0.25;
            let max_sum = s0.max(s45).max(s90).max(s135);
            if mean_sum > 1e-6 {
                (max_sum / mean_sum) as f32
            } else {
                // All four sums are ~0 → totally flat content;
                // isotropic by definition.
                1.0
            }
        } else {
            // Defaulted-empty; no edge pixels sampled.
            1.0
        };
    }
    // Suppress "unused variable" warnings on the always-computed
    // accumulators when the experimental writes are gated out.
}

fn compute_stripe_step(width: usize, height: usize, pixel_budget: usize) -> usize {
    let total_stripes = height / STRIPE_H;
    if total_stripes == 0 {
        return 1;
    }
    let pixels_per_stripe = width * STRIPE_H;
    if pixels_per_stripe == 0 {
        return 1;
    }
    let target_stripes = (pixel_budget / pixels_per_stripe).max(1).min(total_stripes);
    (total_stripes / target_stripes).max(1)
}

/// Per-image deterministic phase offset in `[0, stripe_step)` for the
/// staggered-stripe sampling pattern.
///
/// Hashes `(width, height, first 256 source bytes)` via FNV-1a so the
/// same image always picks the same phase — analysis stays
/// reproducible — while different images get different phases that
/// break aliasing against periodic image structure (text bands at the
/// stripe pitch, repeating UI elements, etc.).
///
/// The first 256 source bytes come from row 0 via `RowStream::borrow_row`,
/// which is cheap on the Native (RGB8) path and one row of conversion
/// scratch on the Convert path — that one-row cost is amortised before
/// the main stripe loop pulls every sampled stripe.
///
/// Off-corpus benchmarks: this single change cut the worst-case
/// `variance` error on a 64-row banded text input from ~655 % vs
/// full-scan ground truth down to ~94 %, with zero accuracy regression
/// on smooth or photographic inputs and zero added compute or memory
/// outside the 256-byte hash.
fn compute_stripe_phase(
    width: usize,
    height: usize,
    stream: &mut super::row_stream::RowStream<'_>,
    stripe_step: usize,
) -> usize {
    // FNV-1a 64-bit hash. Tiny, no deps, deterministic across builds.
    const FNV_OFFSET: u64 = 0xcbf29ce484222325;
    const FNV_PRIME: u64 = 0x100000001b3;
    let mut h_state: u64 = FNV_OFFSET;
    for &b in &(width as u64).to_le_bytes() {
        h_state ^= b as u64;
        h_state = h_state.wrapping_mul(FNV_PRIME);
    }
    for &b in &(height as u64).to_le_bytes() {
        h_state ^= b as u64;
        h_state = h_state.wrapping_mul(FNV_PRIME);
    }
    // Mix in the first row's leading bytes so two same-dimensions
    // inputs still pick different phases. 256 bytes is enough to
    // distinguish any non-degenerate input; capped to the actual row
    // length on tiny images.
    let row = stream.borrow_row(0);
    let take = row.len().min(256);
    for &b in &row[..take] {
        h_state ^= b as u64;
        h_state = h_state.wrapping_mul(FNV_PRIME);
    }
    (h_state as usize) % stripe_step
}

/// Runtime dispatch wrapper for the magetypes f32x8 row pass.
#[allow(clippy::too_many_arguments)]
fn accumulate_row_dispatch<R: ChunkInput>(
    rgb: &[R],
    row_off: usize,
    next_row_off: Option<usize>,
    width: usize,
    weights: &crate::luma::LumaWeights,
    full: bool,
    skin: bool,
    stats: &mut PixelStats,
) {
    let kr = weights.kr;
    let kg = weights.kg;
    let kb = weights.kb;
    // 8-arm dispatch on (BT601, FULL, SKIN). BT601=true const-folds
    // luma weights to immediate vfmadd operands. FULL=true unlocks
    // luma stats + Hasler M3 + edge-slope batching. SKIN=true unlocks
    // BT.601 chroma matrix + Chai-Ngan gate. Splitting SKIN off FULL
    // is the AVX2-register-pressure relief — `cargo asm` showed the
    // joint kernel spilled 12 vmovups + rebroadcast 13 constants
    // because all accumulators were live at once.
    //
    // Caller dispatch points:
    // - zenjpeg ADAPTIVE_FEATURES → `<true, false, false>` (no extras)
    // - just Variance / Colourfulness / EdgeSlope → `<*, true, false>`
    // - just SkinToneFraction → `<*, false, true>`
    // - FeatureSet::SUPPORTED → `<*, true, true>`
    let is_bt601 = weights.is_bt601_baseline();
    let row_stats = match (is_bt601, full, skin) {
        (true, true, true) => incant!(accumulate_row_simd::<true, true, true, R>(
            rgb,
            row_off,
            next_row_off,
            width,
            kr,
            kg,
            kb
        )),
        (true, true, false) => incant!(accumulate_row_simd::<true, true, false, R>(
            rgb,
            row_off,
            next_row_off,
            width,
            kr,
            kg,
            kb
        )),
        (true, false, true) => incant!(accumulate_row_simd::<true, false, true, R>(
            rgb,
            row_off,
            next_row_off,
            width,
            kr,
            kg,
            kb
        )),
        (true, false, false) => incant!(accumulate_row_simd::<true, false, false, R>(
            rgb,
            row_off,
            next_row_off,
            width,
            kr,
            kg,
            kb
        )),
        (false, true, true) => incant!(accumulate_row_simd::<false, true, true, R>(
            rgb,
            row_off,
            next_row_off,
            width,
            kr,
            kg,
            kb
        )),
        (false, true, false) => incant!(accumulate_row_simd::<false, true, false, R>(
            rgb,
            row_off,
            next_row_off,
            width,
            kr,
            kg,
            kb
        )),
        (false, false, true) => incant!(accumulate_row_simd::<false, false, true, R>(
            rgb,
            row_off,
            next_row_off,
            width,
            kr,
            kg,
            kb
        )),
        (false, false, false) => incant!(accumulate_row_simd::<false, false, false, R>(
            rgb,
            row_off,
            next_row_off,
            width,
            kr,
            kg,
            kb
        )),
    };
    stats.merge(&row_stats);
}

/// Aggregated per-stripe block stats. Returned from the SIMD kernel
/// so the outer reducer can fold across stripes.
#[derive(Default, Clone, Copy)]
pub(crate) struct StripeBlockStats {
    pub uniform_blocks: u32,
    pub flat_color_blocks: u32,
    /// Minimum per-block luma variance seen in this stripe.
    pub min_variance: f32,
    /// Maximum per-block luma variance seen in this stripe.
    pub max_variance: f32,
    /// Sum of per-block luma variance (for mean reduction).
    pub variance_sum: f64,
}

/// SIMD'd block-stats kernel for one full 8-row stripe. Returns
/// counts + variance min/max so the outer pipeline can compute the
/// `variance_spread` heterogeneity feature for free (no extra pass).
fn stripe_block_stats_dispatch<R: ChunkInput>(
    stripe_rows: &[R], // exactly rows * row_bytes elements
    row_bytes: usize,
    blocks_x: usize,
    rows: usize, // stripe height (STRIPE_H for full stripes, < 8 for the tail)
) -> StripeBlockStats {
    incant!(stripe_block_stats_simd::<R>(
        stripe_rows,
        row_bytes,
        blocks_x,
        rows
    ))
}

/// Iterate the `blocks_x` 8×8 blocks in a complete (8-row) stripe and
/// classify each as uniform (luma variance < 25) and/or flat-color
/// (per-channel range ≤ 4). Returns `(uniform_blocks, flat_color_blocks)`.
///
/// Per-block work: 8 SIMD iters of 8 pixels each. Lanes hold f32 R/G/B
/// values for one block-row. Lane-wise min/max plus lane-summed luma /
/// luma² accumulators are reduced to scalar at the end of each block.
#[magetypes(define(f32x8), v4, v3, neon, wasm128, scalar)]
fn stripe_block_stats_simd<R: ChunkInput>(
    token: Token,
    stripe_rows: &[R],
    row_bytes: usize,
    blocks_x: usize,
    rows: usize,
) -> StripeBlockStats {
    let mut uniform_blocks: u32 = 0;
    let mut flat_color_blocks: u32 = 0;
    let mut min_variance: f32 = f32::INFINITY;
    let mut max_variance: f32 = 0.0;
    let mut variance_sum: f64 = 0.0;

    // Normalise by the actual pixel count: full stripes pass rows = STRIPE_H
    // (block_n = 64, the calibrated path); a short tail stripe passes rows < 8
    // and the block is 8×rows. Same luma definition for every stripe — there is
    // no separate floored scalar tail anymore.
    let block_n = (STRIPE_H * rows) as f32;
    let inv_256_v = f32x8::splat_t(token, 1.0 / 256.0);
    let coef_r_v = f32x8::splat_t(token, 77.0);
    let coef_g_v = f32x8::splat_t(token, 150.0);
    let coef_b_v = f32x8::splat_t(token, 29.0);

    for bx in 0..blocks_x {
        let mut sum_v = f32x8::zero_t(token);
        let mut sq_sum_v = f32x8::zero_t(token);
        let mut r_min_v = f32x8::splat_t(token, 255.0);
        let mut r_max_v = f32x8::zero_t(token);
        let mut g_min_v = f32x8::splat_t(token, 255.0);
        let mut g_max_v = f32x8::zero_t(token);
        let mut b_min_v = f32x8::splat_t(token, 255.0);
        let mut b_max_v = f32x8::zero_t(token);

        for dy in 0..rows {
            let base = dy * row_bytes + bx * STRIPE_H * 3;
            // Deinterleave 8 RGB pixels (24 bytes) → 3 × [f32; 8] via
            // garb's tier-specialized chunk primitive. Inlines into the
            // current target_feature region; on AVX2 it emits 6×vpshufb
            // + 3×vpor + 3×vpmovzxbd + 3×vcvtdq2ps in place of the
            // 21×vpinsrb scatter the autovectorizer used to produce.
            let chunk: &[R; 24] = (&stripe_rows[base..base + 24]).try_into().unwrap();
            let (r_arr, g_arr, b_arr) = R::load_chunk8(chunk, token);
            let r_v = f32x8::load_t(token, &r_arr);
            let g_v = f32x8::load_t(token, &g_arr);
            let b_v = f32x8::load_t(token, &b_arr);

            // Luma in same units the scalar uses: (77R + 150G + 29B) >> 8.
            // We compute (77R + 150G + 29B) / 256 in f32; the f32 truncates
            // toward zero on cast back, equivalent to `>> 8` for non-negative
            // integer values that fit in f32 mantissa (always true here).
            let luma_v = (r_v * coef_r_v + g_v * coef_g_v + b_v * coef_b_v) * inv_256_v;
            // Floor to integer to match scalar `>> 8` behavior exactly.
            // f32 doesn't have a direct floor in the magetypes core; the
            // multiplication by 1/256 is exact for inputs that are
            // multiples of 256 (which the integer products are NOT in
            // general). We approximate via cast-to-i32-truncate-then-cast.
            // For this metric the 1-LSB drift is below the threshold's
            // sensitivity, so we skip the floor and use the f32 directly.
            sum_v += luma_v;
            sq_sum_v = luma_v.tier_mul_add(luma_v, sq_sum_v);

            r_min_v = r_min_v.min(r_v);
            r_max_v = r_max_v.max(r_v);
            g_min_v = g_min_v.min(g_v);
            g_max_v = g_max_v.max(g_v);
            b_min_v = b_min_v.min(b_v);
            b_max_v = b_max_v.max(b_v);
        }

        let block_sum = sum_v.reduce_add();
        let block_sq_sum = sq_sum_v.reduce_add();
        let mean = block_sum / block_n;
        let var = (block_sq_sum / block_n - mean * mean).max(0.0);
        if var < 25.0 {
            uniform_blocks += 1;
        }
        if var < min_variance {
            min_variance = var;
        }
        if var > max_variance {
            max_variance = var;
        }
        variance_sum += var as f64;

        let r_min = r_min_v.reduce_min();
        let r_max = r_max_v.reduce_max();
        let g_min = g_min_v.reduce_min();
        let g_max = g_max_v.reduce_max();
        let b_min = b_min_v.reduce_min();
        let b_max = b_max_v.reduce_max();
        let r_range = r_max - r_min;
        let g_range = g_max - g_min;
        let b_range = b_max - b_min;
        if r_range <= 4.0 && g_range <= 4.0 && b_range <= 4.0 {
            flat_color_blocks += 1;
        }
    }

    StripeBlockStats {
        uniform_blocks,
        flat_color_blocks,
        min_variance: if blocks_x == 0 { 0.0 } else { min_variance },
        max_variance,
        variance_sum,
    }
}

/// Single-row accumulator: luma/chroma stats + colourfulness + edge
/// count + per-channel chroma horizontal gradients.
///
/// Stats pass: explicit f32x8 SIMD via `#[magetypes]`. Per chunk we
/// load 8 pixels into r/g/b f32x8 vectors, compute luma/cb/cr/rg/yb
/// in lanes, and accumulate into 10 f32x8 lane-wise running sums.
/// Every `FLUSH` chunks we reduce the lane sums into f64 outer
/// accumulators to bound cumulative precision loss (f32 mantissa is
/// 24 bits; one chunk's contribution to a sum² is up to ~520 k for
/// luma², so 32 chunks keeps the partial sum well below 16 M).
///
/// Edge pass: still scalar (per-tier target_feature region from the
/// `#[magetypes]` macro lets LLVM autovec the simple stencil).
#[allow(clippy::too_many_arguments)] // SIMD kernel — token + slices + strides + accumulators
#[magetypes(define(f32x8), v4, v3, neon, wasm128, scalar)]
fn accumulate_row_simd<const BT601: bool, const FULL: bool, const SKIN: bool, R: ChunkInput>(
    token: Token,
    rgb: &[R],
    row_off: usize,
    next_row_off: Option<usize>,
    width: usize,
    kr: f32,
    kg: f32,
    kb: f32,
) -> PixelStats {
    // Native candidates regressed throughput. Restrict sharing to Wasm,
    // retaining the qualified fused body for every native tier and Scalar.
    #[cfg(target_arch = "wasm32")]
    if core::any::TypeId::of::<Token>() != core::any::TypeId::of::<archmage::ScalarToken>() {
        return {
            // Const-fold luma weights for the BT.601 baseline (sRGB / BT.709 /
            // Unknown sources, the orchestrator hot path). When BT601 is true,
            // the `if` collapses at compile time and `kr/kg/kb` become
            // immediate operands of `vfmadd*` everywhere they appear in this
            // body — no register-loaded splats, three fewer YMM lanes live
            // through the chunk loop. When BT601 is false (BT.2020, P3,
            // AdobeRGB), the runtime values pass through unchanged.
            let (kr, kg, kb) = if BT601 {
                (0.299_f32, 0.587_f32, 0.114_f32)
            } else {
                (kr, kg, kb)
            };
            // Outer f64 accumulators — only touched during the periodic flush.
            let mut luma_sum: f64 = 0.0;
            let mut luma_sq_sum: f64 = 0.0;
            let mut cb_sum: f64 = 0.0;
            let mut cb_sq_sum: f64 = 0.0;
            let mut cr_sum: f64 = 0.0;
            let mut cr_sq_sum: f64 = 0.0;
            let mut rg_sum: f64 = 0.0;
            let mut rg_sq_sum: f64 = 0.0;
            let mut yb_sum: f64 = 0.0;
            let mut yb_sq_sum: f64 = 0.0;
            // HVS chroma-luma covariance accumulators (FULL-gated; ride the
            // same flush as `luma_sum`). Cross-products `Σ Y·Cb` and
            // `Σ Y·Cr` over stripe samples; combined with luma + cb/cr sums
            // and sums-of-squares to form Pearson at row close.
            let mut y_cb_sum: f64 = 0.0;
            let mut y_cr_sum: f64 = 0.0;
            let mut cov_cb_sum: f64 = 0.0;
            let mut cov_cb_sq_sum: f64 = 0.0;
            let mut cov_cr_sum: f64 = 0.0;
            let mut cov_cr_sq_sum: f64 = 0.0;

            let row = &rgb[row_off..row_off + width * 3];

            // Skin tone shares luma and loads with the statistics pass.
            let mut skin_count: u64 = 0;

            // ---- f32x8 stats pass: 8 pixels (24 bytes) per chunk ----
            let kr_v = f32x8::splat_t(token, kr);
            let kg_v = f32x8::splat_t(token, kg);
            let kb_v = f32x8::splat_t(token, kb);
            let inv_255_v = f32x8::splat_t(token, 1.0 / 255.0);
            let half_v = f32x8::splat_t(token, 0.5);

            // BT.601 chroma encoding constants. These are FIXED (independent
            // of source primaries) — they define the encoder's YCbCr space,
            // which is what the Chai-Ngan skin-tone classifier was calibrated
            // against. The per-primaries `kr/kg/kb` only affect luma.
            let cb_kr_v = f32x8::splat_t(token, -0.168736);
            let cb_kg_v = f32x8::splat_t(token, -0.331264);
            let cb_kb_v = f32x8::splat_t(token, 0.500000);
            let cr_kr_v = f32x8::splat_t(token, 0.500000);
            let cr_kg_v = f32x8::splat_t(token, -0.418688);
            let cr_kb_v = f32x8::splat_t(token, -0.081312);
            let off_128_v = f32x8::splat_t(token, 128.0);
            // Chai-Ngan (1999) gates: Y in [40, 240], Cb in [77, 127],
            // Cr in [133, 173]. All compared in float-domain u8 space —
            // the gate margins (≥ 5 units) absorb any 1-LSB rounding drift
            // between the float SIMD path and the integer scalar tail.
            let y_lo_v = f32x8::splat_t(token, 40.0);
            let y_hi_v = f32x8::splat_t(token, 240.0);
            let cb_lo_v = f32x8::splat_t(token, 77.0);
            let cb_hi_v = f32x8::splat_t(token, 127.0);
            let cr_lo_v = f32x8::splat_t(token, 133.0);
            let cr_hi_v = f32x8::splat_t(token, 173.0);
            let one_v = f32x8::splat_t(token, 1.0);
            let zero_v = f32x8::zero_t(token);

            let mut luma_sum_v = f32x8::zero_t(token);
            let mut luma_sq_v = f32x8::zero_t(token);
            let mut cb_sum_v = f32x8::zero_t(token);
            let mut cb_sq_v = f32x8::zero_t(token);
            let mut cr_sum_v = f32x8::zero_t(token);
            let mut cr_sq_v = f32x8::zero_t(token);
            let mut rg_sum_v = f32x8::zero_t(token);
            let mut rg_sq_v = f32x8::zero_t(token);
            let mut yb_sum_v = f32x8::zero_t(token);
            let mut yb_sq_v = f32x8::zero_t(token);
            let mut skin_count_v = f32x8::zero_t(token);
            // HVS cross-product lane accumulators (FULL-gated): `Σ l·cb` /
            // `Σ l·cr` per chunk. One FMA each per 8-pixel chunk on top of
            // the FULL kernel.
            let mut y_cb_sum_v = f32x8::zero_t(token);
            let mut y_cr_sum_v = f32x8::zero_t(token);
            let mut cov_cb_sum_v = f32x8::zero_t(token);
            let mut cov_cb_sq_v = f32x8::zero_t(token);
            let mut cov_cr_sum_v = f32x8::zero_t(token);
            let mut cov_cr_sq_v = f32x8::zero_t(token);

            const FLUSH: usize = 32;
            let mut iters_since_flush = 0usize;

            let chunks = row.chunks_exact(24);
            let remainder = chunks.remainder();
            for chunk in chunks {
                let c: &[R; 24] = chunk.try_into().unwrap();
                // Deinterleave via ChunkInput (u8 → garb's tier-specialized vpshufb
                // primitive, the SDR fast path; f32 → gather of an already-linear row).
                let (r_arr, g_arr, b_arr) = R::load_chunk8(c, token);
                let r = f32x8::load_t(token, &r_arr);
                let g = f32x8::load_t(token, &g_arr);
                let b = f32x8::load_t(token, &b_arr);

                // BT.601 luma: l = 0.299·r + 0.587·g + 0.114·b
                let l = r.tier_mul_add(kr_v, g.tier_mul_add(kg_v, b * kb_v));
                // Chroma stats (simplified): cb_stat = (b − l) / 255;
                // cr_stat = (r − l) / 255. Always-on (drives chroma_complexity
                // and Cb/Cr sharpness shape signals).
                let cb = (b - l) * inv_255_v;
                let cr = (r - l) * inv_255_v;

                cb_sum_v += cb;
                cb_sq_v = cb.tier_mul_add(cb, cb_sq_v);
                cr_sum_v += cr;
                cr_sq_v = cr.tier_mul_add(cr, cr_sq_v);

                // FULL-only accumulators: luma stats (Variance), Hasler M3
                // (Colourfulness). Const-folds away on `!FULL`.
                if FULL {
                    // Hasler M3: rg = r − g; yb = 0.5·(r + g) − b
                    let rg = r - g;
                    let yb = (r + g).tier_mul_add(half_v, -b);
                    luma_sum_v += l;
                    luma_sq_v = l.tier_mul_add(l, luma_sq_v);
                    rg_sum_v += rg;
                    rg_sq_v = rg.tier_mul_add(rg, rg_sq_v);
                    yb_sum_v += yb;
                    yb_sq_v = yb.tier_mul_add(yb, yb_sq_v);
                    // HVS chroma-luma covariance on gray-exact chroma (see
                    // `PixelStats::y_cb_sum`): from channel differences, so
                    // r = g = b gives exactly 0.0 instead of the `b − l`
                    // rounding residue.
                    let cov_cb = (b - r).tier_mul_add(kr_v, (b - g) * kg_v) * inv_255_v;
                    let cov_cr = (r - g).tier_mul_add(kg_v, (r - b) * kb_v) * inv_255_v;
                    cov_cb_sum_v += cov_cb;
                    cov_cb_sq_v = cov_cb.tier_mul_add(cov_cb, cov_cb_sq_v);
                    cov_cr_sum_v += cov_cr;
                    cov_cr_sq_v = cov_cr.tier_mul_add(cov_cr, cov_cr_sq_v);
                    y_cb_sum_v = l.tier_mul_add(cov_cb, y_cb_sum_v);
                    y_cr_sum_v = l.tier_mul_add(cov_cr, y_cr_sum_v);
                }
                // SKIN-only accumulators: BT.601 chroma matrix in [0, 255]
                // for the Chai-Ngan skin-tone gate. Const-folds away on
                // `!SKIN`. Independent of FULL — `cargo asm` showed the
                // joint kernel spilled 12 vmovups + rebroadcast 13 constants
                // because all accumulators were live; peeling SKIN off FULL
                // shrinks the AVX2 register pressure for both halves.
                if SKIN {
                    let cb_u8 = r.tier_mul_add(
                        cb_kr_v,
                        g.tier_mul_add(cb_kg_v, b.tier_mul_add(cb_kb_v, off_128_v)),
                    );
                    let cr_u8 = r.tier_mul_add(
                        cr_kr_v,
                        g.tier_mul_add(cr_kg_v, b.tier_mul_add(cr_kb_v, off_128_v)),
                    );
                    let m_y_lo = l.simd_ge(y_lo_v);
                    let m_y_hi = l.simd_le(y_hi_v);
                    let m_cb_lo = cb_u8.simd_ge(cb_lo_v);
                    let m_cb_hi = cb_u8.simd_le(cb_hi_v);
                    let m_cr_lo = cr_u8.simd_ge(cr_lo_v);
                    let m_cr_hi = cr_u8.simd_le(cr_hi_v);
                    let skin = m_y_lo & m_y_hi & m_cb_lo & m_cb_hi & m_cr_lo & m_cr_hi;
                    skin_count_v += f32x8::blend(skin, one_v, zero_v);
                }

                iters_since_flush += 1;
                if iters_since_flush >= FLUSH {
                    cb_sum += fixed_reduce8(cb_sum_v.to_array());
                    cb_sq_sum += fixed_reduce8(cb_sq_v.to_array());
                    cr_sum += fixed_reduce8(cr_sum_v.to_array());
                    cr_sq_sum += fixed_reduce8(cr_sq_v.to_array());
                    cb_sum_v = f32x8::zero_t(token);
                    cb_sq_v = f32x8::zero_t(token);
                    cr_sum_v = f32x8::zero_t(token);
                    cr_sq_v = f32x8::zero_t(token);
                    if FULL {
                        luma_sum += fixed_reduce8(luma_sum_v.to_array());
                        luma_sq_sum += fixed_reduce8(luma_sq_v.to_array());
                        rg_sum += fixed_reduce8(rg_sum_v.to_array());
                        rg_sq_sum += fixed_reduce8(rg_sq_v.to_array());
                        yb_sum += fixed_reduce8(yb_sum_v.to_array());
                        yb_sq_sum += fixed_reduce8(yb_sq_v.to_array());
                        y_cb_sum += fixed_reduce8(y_cb_sum_v.to_array());
                        y_cr_sum += fixed_reduce8(y_cr_sum_v.to_array());
                        cov_cb_sum += fixed_reduce8(cov_cb_sum_v.to_array());
                        cov_cb_sq_sum += fixed_reduce8(cov_cb_sq_v.to_array());
                        cov_cr_sum += fixed_reduce8(cov_cr_sum_v.to_array());
                        cov_cr_sq_sum += fixed_reduce8(cov_cr_sq_v.to_array());
                        luma_sum_v = f32x8::zero_t(token);
                        luma_sq_v = f32x8::zero_t(token);
                        rg_sum_v = f32x8::zero_t(token);
                        rg_sq_v = f32x8::zero_t(token);
                        yb_sum_v = f32x8::zero_t(token);
                        yb_sq_v = f32x8::zero_t(token);
                        y_cb_sum_v = f32x8::zero_t(token);
                        y_cr_sum_v = f32x8::zero_t(token);
                        cov_cb_sum_v = f32x8::zero_t(token);
                        cov_cb_sq_v = f32x8::zero_t(token);
                        cov_cr_sum_v = f32x8::zero_t(token);
                        cov_cr_sq_v = f32x8::zero_t(token);
                    }
                    if SKIN {
                        skin_count += skin_count_v.reduce_add() as u64;
                        skin_count_v = f32x8::zero_t(token);
                    }
                    iters_since_flush = 0;
                }
            }
            // Final flush of SIMD partials. Fixed-order f64 reduction (see fixed_reduce8)
            // so the cancellation-prone variance / Pearson-covariance finals are
            // bit-identical across SIMD tiers, not just within one.
            cb_sum += fixed_reduce8(cb_sum_v.to_array());
            cb_sq_sum += fixed_reduce8(cb_sq_v.to_array());
            cr_sum += fixed_reduce8(cr_sum_v.to_array());
            cr_sq_sum += fixed_reduce8(cr_sq_v.to_array());
            if FULL {
                luma_sum += fixed_reduce8(luma_sum_v.to_array());
                luma_sq_sum += fixed_reduce8(luma_sq_v.to_array());
                rg_sum += fixed_reduce8(rg_sum_v.to_array());
                rg_sq_sum += fixed_reduce8(rg_sq_v.to_array());
                yb_sum += fixed_reduce8(yb_sum_v.to_array());
                yb_sq_sum += fixed_reduce8(yb_sq_v.to_array());
                y_cb_sum += fixed_reduce8(y_cb_sum_v.to_array());
                y_cr_sum += fixed_reduce8(y_cr_sum_v.to_array());
                cov_cb_sum += fixed_reduce8(cov_cb_sum_v.to_array());
                cov_cb_sq_sum += fixed_reduce8(cov_cb_sq_v.to_array());
                cov_cr_sum += fixed_reduce8(cov_cr_sum_v.to_array());
                cov_cr_sq_sum += fixed_reduce8(cov_cr_sq_v.to_array());
            }
            if SKIN {
                skin_count += skin_count_v.reduce_add() as u64;
            }

            // Scalar tail for ≤7 leftover pixels — same float-domain math as
            // the SIMD lanes for bit-equal cross-tail consistency on the
            // skin-tone gate. FULL-only accumulators are gated identically.
            for px in remainder.chunks_exact(3) {
                let r = px[0].to_f32();
                let g = px[1].to_f32();
                let b = px[2].to_f32();
                let l = kr * r + kg * g + kb * b;
                let cb = (b - l) * (1.0 / 255.0);
                let cr = (r - l) * (1.0 / 255.0);
                cb_sum += cb as f64;
                cb_sq_sum += (cb * cb) as f64;
                cr_sum += cr as f64;
                cr_sq_sum += (cr * cr) as f64;
                if FULL {
                    luma_sum += l as f64;
                    luma_sq_sum += (l * l) as f64;
                    let rg = r - g;
                    let yb = 0.5 * (r + g) - b;
                    rg_sum += rg as f64;
                    rg_sq_sum += (rg * rg) as f64;
                    yb_sum += yb as f64;
                    yb_sq_sum += (yb * yb) as f64;
                    let cov_cb = (kr * (b - r) + kg * (b - g)) * (1.0 / 255.0);
                    let cov_cr = (kg * (r - g) + kb * (r - b)) * (1.0 / 255.0);
                    cov_cb_sum += cov_cb as f64;
                    cov_cb_sq_sum += (cov_cb * cov_cb) as f64;
                    cov_cr_sum += cov_cr as f64;
                    cov_cr_sq_sum += (cov_cr * cov_cr) as f64;
                    y_cb_sum += (l * cov_cb) as f64;
                    y_cr_sum += (l * cov_cr) as f64;
                }
                if SKIN {
                    // BT.601 chroma in u8 representation for the skin gate.
                    let cb_u8 = -0.168736 * r - 0.331264 * g + 0.500 * b + 128.0;
                    let cr_u8 = 0.500 * r - 0.418688 * g - 0.081312 * b + 128.0;
                    let in_skin = (40.0..=240.0).contains(&l)
                        && (77.0..=127.0).contains(&cb_u8)
                        && (133.0..=173.0).contains(&cr_u8);
                    skin_count += in_skin as u64;
                }
            }

            let (
                edge_count,
                cb_grad_sum,
                cr_grad_sum,
                chroma_grad_count,
                edge_grad_sum,
                edge_grad_sq_sum,
                edge_grad_count,
                orient_sum_0,
                orient_sum_45,
                orient_sum_90,
                orient_sum_135,
                orient_count,
            ) = incant!(wasm_row_edges::accumulate_edges_simd::<BT601, FULL, R>(
                rgb,
                row_off,
                next_row_off,
                width,
                kr,
                kg,
                kb
            ));

            PixelStats {
                luma_sum,
                luma_sq_sum,
                cb_sum,
                cb_sq_sum,
                cr_sum,
                cr_sq_sum,
                edge_count,
                cb_grad_sum,
                cr_grad_sum,
                chroma_grad_count,
                skin_count,
                edge_grad_sum,
                edge_grad_sq_sum,
                edge_grad_count,
                rg_sum,
                rg_sq_sum,
                yb_sum,
                yb_sq_sum,
                y_cb_sum,
                y_cr_sum,
                cov_cb_sum,
                cov_cb_sq_sum,
                cov_cr_sum,
                cov_cr_sq_sum,
                orient_sum_0,
                orient_sum_45,
                orient_sum_90,
                orient_sum_135,
                orient_count,
                // Laplacian fields are populated by `accumulate_laplacian_row`
                // below — accumulate_row only sees a 2-row window so it can't
                // compute a 4-neighbour Laplacian.
                laplacian_sum: 0.0,
                laplacian_sq_sum: 0.0,
                laplacian_count: 0,
                laplacian_histogram: [0u32; 256],
            }
        };
    }

    // Const-fold luma weights for the BT.601 baseline (sRGB / BT.709 /
    // Unknown sources, the orchestrator hot path). When BT601 is true,
    // the `if` collapses at compile time and `kr/kg/kb` become
    // immediate operands of `vfmadd*` everywhere they appear in this
    // body — no register-loaded splats, three fewer YMM lanes live
    // through the chunk loop. When BT601 is false (BT.2020, P3,
    // AdobeRGB), the runtime values pass through unchanged.
    let (kr, kg, kb) = if BT601 {
        (0.299_f32, 0.587_f32, 0.114_f32)
    } else {
        (kr, kg, kb)
    };
    // Outer f64 accumulators — only touched during the periodic flush.
    let mut luma_sum: f64 = 0.0;
    let mut luma_sq_sum: f64 = 0.0;
    let mut cb_sum: f64 = 0.0;
    let mut cb_sq_sum: f64 = 0.0;
    let mut cr_sum: f64 = 0.0;
    let mut cr_sq_sum: f64 = 0.0;
    let mut edge_count: u64 = 0;
    let mut rg_sum: f64 = 0.0;
    let mut rg_sq_sum: f64 = 0.0;
    let mut yb_sum: f64 = 0.0;
    let mut yb_sq_sum: f64 = 0.0;
    // HVS chroma-luma covariance accumulators (FULL-gated; ride the
    // same flush as `luma_sum`). Cross-products `Σ Y·Cb` and
    // `Σ Y·Cr` over stripe samples; combined with luma + cb/cr sums
    // and sums-of-squares to form Pearson at row close.
    let mut y_cb_sum: f64 = 0.0;
    let mut y_cr_sum: f64 = 0.0;
    let mut cov_cb_sum: f64 = 0.0;
    let mut cov_cb_sq_sum: f64 = 0.0;
    let mut cov_cr_sum: f64 = 0.0;
    let mut cov_cr_sq_sum: f64 = 0.0;

    let row = &rgb[row_off..row_off + width * 3];
    let next_row = next_row_off.map(|nr| &rgb[nr..nr + width * 3]);

    // Skin-tone + edge-slope accumulators (folded in below). Skin
    // tone is computed lane-wise in the f32x8 stats pass; edge slope
    // is folded into the scalar inner edge loop branchlessly.
    let mut skin_count: u64 = 0;
    let mut edge_grad_sum: f64 = 0.0;
    let mut edge_grad_sq_sum: f64 = 0.0;
    let mut edge_grad_count: u64 = 0;

    // ---- f32x8 stats pass: 8 pixels (24 bytes) per chunk ----
    let kr_v = f32x8::splat_t(token, kr);
    let kg_v = f32x8::splat_t(token, kg);
    let kb_v = f32x8::splat_t(token, kb);
    let inv_255_v = f32x8::splat_t(token, 1.0 / 255.0);
    let half_v = f32x8::splat_t(token, 0.5);

    // BT.601 chroma encoding constants. These are FIXED (independent
    // of source primaries) — they define the encoder's YCbCr space,
    // which is what the Chai-Ngan skin-tone classifier was calibrated
    // against. The per-primaries `kr/kg/kb` only affect luma.
    let cb_kr_v = f32x8::splat_t(token, -0.168736);
    let cb_kg_v = f32x8::splat_t(token, -0.331264);
    let cb_kb_v = f32x8::splat_t(token, 0.500000);
    let cr_kr_v = f32x8::splat_t(token, 0.500000);
    let cr_kg_v = f32x8::splat_t(token, -0.418688);
    let cr_kb_v = f32x8::splat_t(token, -0.081312);
    let off_128_v = f32x8::splat_t(token, 128.0);
    // Chai-Ngan (1999) gates: Y in [40, 240], Cb in [77, 127],
    // Cr in [133, 173]. All compared in float-domain u8 space —
    // the gate margins (≥ 5 units) absorb any 1-LSB rounding drift
    // between the float SIMD path and the integer scalar tail.
    let y_lo_v = f32x8::splat_t(token, 40.0);
    let y_hi_v = f32x8::splat_t(token, 240.0);
    let cb_lo_v = f32x8::splat_t(token, 77.0);
    let cb_hi_v = f32x8::splat_t(token, 127.0);
    let cr_lo_v = f32x8::splat_t(token, 133.0);
    let cr_hi_v = f32x8::splat_t(token, 173.0);
    let one_v = f32x8::splat_t(token, 1.0);
    let zero_v = f32x8::zero_t(token);

    let mut luma_sum_v = f32x8::zero_t(token);
    let mut luma_sq_v = f32x8::zero_t(token);
    let mut cb_sum_v = f32x8::zero_t(token);
    let mut cb_sq_v = f32x8::zero_t(token);
    let mut cr_sum_v = f32x8::zero_t(token);
    let mut cr_sq_v = f32x8::zero_t(token);
    let mut rg_sum_v = f32x8::zero_t(token);
    let mut rg_sq_v = f32x8::zero_t(token);
    let mut yb_sum_v = f32x8::zero_t(token);
    let mut yb_sq_v = f32x8::zero_t(token);
    let mut skin_count_v = f32x8::zero_t(token);
    // HVS cross-product lane accumulators (FULL-gated): `Σ l·cb` /
    // `Σ l·cr` per chunk. One FMA each per 8-pixel chunk on top of
    // the FULL kernel.
    let mut y_cb_sum_v = f32x8::zero_t(token);
    let mut y_cr_sum_v = f32x8::zero_t(token);
    let mut cov_cb_sum_v = f32x8::zero_t(token);
    let mut cov_cb_sq_v = f32x8::zero_t(token);
    let mut cov_cr_sum_v = f32x8::zero_t(token);
    let mut cov_cr_sq_v = f32x8::zero_t(token);

    const FLUSH: usize = 32;
    let mut iters_since_flush = 0usize;

    let chunks = row.chunks_exact(24);
    let remainder = chunks.remainder();
    for chunk in chunks {
        let c: &[R; 24] = chunk.try_into().unwrap();
        // Deinterleave via ChunkInput (u8 → garb's tier-specialized vpshufb
        // primitive, the SDR fast path; f32 → gather of an already-linear row).
        let (r_arr, g_arr, b_arr) = R::load_chunk8(c, token);
        let r = f32x8::load_t(token, &r_arr);
        let g = f32x8::load_t(token, &g_arr);
        let b = f32x8::load_t(token, &b_arr);

        // BT.601 luma: l = 0.299·r + 0.587·g + 0.114·b
        let l = r.tier_mul_add(kr_v, g.tier_mul_add(kg_v, b * kb_v));
        // Chroma stats (simplified): cb_stat = (b − l) / 255;
        // cr_stat = (r − l) / 255. Always-on (drives chroma_complexity
        // and Cb/Cr sharpness shape signals).
        let cb = (b - l) * inv_255_v;
        let cr = (r - l) * inv_255_v;

        cb_sum_v += cb;
        cb_sq_v = cb.tier_mul_add(cb, cb_sq_v);
        cr_sum_v += cr;
        cr_sq_v = cr.tier_mul_add(cr, cr_sq_v);

        // FULL-only accumulators: luma stats (Variance), Hasler M3
        // (Colourfulness). Const-folds away on `!FULL`.
        if FULL {
            // Hasler M3: rg = r − g; yb = 0.5·(r + g) − b
            let rg = r - g;
            let yb = (r + g).tier_mul_add(half_v, -b);
            luma_sum_v += l;
            luma_sq_v = l.tier_mul_add(l, luma_sq_v);
            rg_sum_v += rg;
            rg_sq_v = rg.tier_mul_add(rg, rg_sq_v);
            yb_sum_v += yb;
            yb_sq_v = yb.tier_mul_add(yb, yb_sq_v);
            // HVS chroma-luma covariance on gray-exact chroma (see
            // `PixelStats::y_cb_sum`): from channel differences, so
            // r = g = b gives exactly 0.0 instead of the `b − l`
            // rounding residue.
            let cov_cb = (b - r).tier_mul_add(kr_v, (b - g) * kg_v) * inv_255_v;
            let cov_cr = (r - g).tier_mul_add(kg_v, (r - b) * kb_v) * inv_255_v;
            cov_cb_sum_v += cov_cb;
            cov_cb_sq_v = cov_cb.tier_mul_add(cov_cb, cov_cb_sq_v);
            cov_cr_sum_v += cov_cr;
            cov_cr_sq_v = cov_cr.tier_mul_add(cov_cr, cov_cr_sq_v);
            y_cb_sum_v = l.tier_mul_add(cov_cb, y_cb_sum_v);
            y_cr_sum_v = l.tier_mul_add(cov_cr, y_cr_sum_v);
        }
        // SKIN-only accumulators: BT.601 chroma matrix in [0, 255]
        // for the Chai-Ngan skin-tone gate. Const-folds away on
        // `!SKIN`. Independent of FULL — `cargo asm` showed the
        // joint kernel spilled 12 vmovups + rebroadcast 13 constants
        // because all accumulators were live; peeling SKIN off FULL
        // shrinks the AVX2 register pressure for both halves.
        if SKIN {
            let cb_u8 = r.tier_mul_add(
                cb_kr_v,
                g.tier_mul_add(cb_kg_v, b.tier_mul_add(cb_kb_v, off_128_v)),
            );
            let cr_u8 = r.tier_mul_add(
                cr_kr_v,
                g.tier_mul_add(cr_kg_v, b.tier_mul_add(cr_kb_v, off_128_v)),
            );
            let m_y_lo = l.simd_ge(y_lo_v);
            let m_y_hi = l.simd_le(y_hi_v);
            let m_cb_lo = cb_u8.simd_ge(cb_lo_v);
            let m_cb_hi = cb_u8.simd_le(cb_hi_v);
            let m_cr_lo = cr_u8.simd_ge(cr_lo_v);
            let m_cr_hi = cr_u8.simd_le(cr_hi_v);
            let skin = m_y_lo & m_y_hi & m_cb_lo & m_cb_hi & m_cr_lo & m_cr_hi;
            skin_count_v += f32x8::blend(skin, one_v, zero_v);
        }

        iters_since_flush += 1;
        if iters_since_flush >= FLUSH {
            cb_sum += fixed_reduce8(cb_sum_v.to_array());
            cb_sq_sum += fixed_reduce8(cb_sq_v.to_array());
            cr_sum += fixed_reduce8(cr_sum_v.to_array());
            cr_sq_sum += fixed_reduce8(cr_sq_v.to_array());
            cb_sum_v = f32x8::zero_t(token);
            cb_sq_v = f32x8::zero_t(token);
            cr_sum_v = f32x8::zero_t(token);
            cr_sq_v = f32x8::zero_t(token);
            if FULL {
                luma_sum += fixed_reduce8(luma_sum_v.to_array());
                luma_sq_sum += fixed_reduce8(luma_sq_v.to_array());
                rg_sum += fixed_reduce8(rg_sum_v.to_array());
                rg_sq_sum += fixed_reduce8(rg_sq_v.to_array());
                yb_sum += fixed_reduce8(yb_sum_v.to_array());
                yb_sq_sum += fixed_reduce8(yb_sq_v.to_array());
                y_cb_sum += fixed_reduce8(y_cb_sum_v.to_array());
                y_cr_sum += fixed_reduce8(y_cr_sum_v.to_array());
                cov_cb_sum += fixed_reduce8(cov_cb_sum_v.to_array());
                cov_cb_sq_sum += fixed_reduce8(cov_cb_sq_v.to_array());
                cov_cr_sum += fixed_reduce8(cov_cr_sum_v.to_array());
                cov_cr_sq_sum += fixed_reduce8(cov_cr_sq_v.to_array());
                luma_sum_v = f32x8::zero_t(token);
                luma_sq_v = f32x8::zero_t(token);
                rg_sum_v = f32x8::zero_t(token);
                rg_sq_v = f32x8::zero_t(token);
                yb_sum_v = f32x8::zero_t(token);
                yb_sq_v = f32x8::zero_t(token);
                y_cb_sum_v = f32x8::zero_t(token);
                y_cr_sum_v = f32x8::zero_t(token);
                cov_cb_sum_v = f32x8::zero_t(token);
                cov_cb_sq_v = f32x8::zero_t(token);
                cov_cr_sum_v = f32x8::zero_t(token);
                cov_cr_sq_v = f32x8::zero_t(token);
            }
            if SKIN {
                skin_count += skin_count_v.reduce_add() as u64;
                skin_count_v = f32x8::zero_t(token);
            }
            iters_since_flush = 0;
        }
    }
    // Final flush of SIMD partials. Fixed-order f64 reduction (see fixed_reduce8)
    // so the cancellation-prone variance / Pearson-covariance finals are
    // bit-identical across SIMD tiers, not just within one.
    cb_sum += fixed_reduce8(cb_sum_v.to_array());
    cb_sq_sum += fixed_reduce8(cb_sq_v.to_array());
    cr_sum += fixed_reduce8(cr_sum_v.to_array());
    cr_sq_sum += fixed_reduce8(cr_sq_v.to_array());
    if FULL {
        luma_sum += fixed_reduce8(luma_sum_v.to_array());
        luma_sq_sum += fixed_reduce8(luma_sq_v.to_array());
        rg_sum += fixed_reduce8(rg_sum_v.to_array());
        rg_sq_sum += fixed_reduce8(rg_sq_v.to_array());
        yb_sum += fixed_reduce8(yb_sum_v.to_array());
        yb_sq_sum += fixed_reduce8(yb_sq_v.to_array());
        y_cb_sum += fixed_reduce8(y_cb_sum_v.to_array());
        y_cr_sum += fixed_reduce8(y_cr_sum_v.to_array());
        cov_cb_sum += fixed_reduce8(cov_cb_sum_v.to_array());
        cov_cb_sq_sum += fixed_reduce8(cov_cb_sq_v.to_array());
        cov_cr_sum += fixed_reduce8(cov_cr_sum_v.to_array());
        cov_cr_sq_sum += fixed_reduce8(cov_cr_sq_v.to_array());
    }
    if SKIN {
        skin_count += skin_count_v.reduce_add() as u64;
    }

    // Scalar tail for ≤7 leftover pixels — same float-domain math as
    // the SIMD lanes for bit-equal cross-tail consistency on the
    // skin-tone gate. FULL-only accumulators are gated identically.
    for px in remainder.chunks_exact(3) {
        let r = px[0].to_f32();
        let g = px[1].to_f32();
        let b = px[2].to_f32();
        let l = kr * r + kg * g + kb * b;
        let cb = (b - l) * (1.0 / 255.0);
        let cr = (r - l) * (1.0 / 255.0);
        cb_sum += cb as f64;
        cb_sq_sum += (cb * cb) as f64;
        cr_sum += cr as f64;
        cr_sq_sum += (cr * cr) as f64;
        if FULL {
            luma_sum += l as f64;
            luma_sq_sum += (l * l) as f64;
            let rg = r - g;
            let yb = 0.5 * (r + g) - b;
            rg_sum += rg as f64;
            rg_sq_sum += (rg * rg) as f64;
            yb_sum += yb as f64;
            yb_sq_sum += (yb * yb) as f64;
            let cov_cb = (kr * (b - r) + kg * (b - g)) * (1.0 / 255.0);
            let cov_cr = (kg * (r - g) + kb * (r - b)) * (1.0 / 255.0);
            cov_cb_sum += cov_cb as f64;
            cov_cb_sq_sum += (cov_cb * cov_cb) as f64;
            cov_cr_sum += cov_cr as f64;
            cov_cr_sq_sum += (cov_cr * cov_cr) as f64;
            y_cb_sum += (l * cov_cb) as f64;
            y_cr_sum += (l * cov_cr) as f64;
        }
        if SKIN {
            // BT.601 chroma in u8 representation for the skin gate.
            let cb_u8 = -0.168736 * r - 0.331264 * g + 0.500 * b + 128.0;
            let cr_u8 = 0.500 * r - 0.418688 * g - 0.081312 * b + 128.0;
            let in_skin = (40.0..=240.0).contains(&l)
                && (77.0..=127.0).contains(&cb_u8)
                && (133.0..=173.0).contains(&cr_u8);
            skin_count += in_skin as u64;
        }
    }

    // ---- Edges + chroma gradients: 8-pixel chunks with right & down neighbors ----
    let has_next = next_row.is_some();
    let nr = next_row.unwrap_or(row);

    let mut cb_grad_sum: f64 = 0.0;
    let mut cr_grad_sum: f64 = 0.0;
    let mut chroma_grad_count: u64 = 0;
    // HVS orientation-energy accumulators (FULL-gated). Per pixel:
    //   Gx = L_right − L_cur, Gy = L_down − L_cur
    //   |G_0|   = |Gx|
    //   |G_45|  = |Gx + Gy| · (1 / √2)
    //   |G_90|  = |Gy|
    //   |G_135| = |Gx − Gy| · (1 / √2)
    // These are the steerable-basis projections of the discrete
    // gradient on the four cardinal+diagonal orientations. Sum is
    // taken over edge-loop interior pixels (each row has W−1 such
    // pixels). The ratio `max(sum_θ) / mean(sum_θ)` is the published
    // anisotropy metric.
    let mut orient_sum_0: f64 = 0.0;
    let mut orient_sum_45: f64 = 0.0;
    let mut orient_sum_90: f64 = 0.0;
    let mut orient_sum_135: f64 = 0.0;
    let mut orient_count: u64 = 0;
    const INV_SQRT2: f32 = 0.707_106_77_f32;

    if width > 1 {
        let edge_end = (width - 1) * 3;
        let edge_row = &row[..edge_end];
        let right_row = &row[3..];
        let edge_chunks = edge_row.chunks_exact(24);
        let _edge_rem = edge_chunks.remainder();
        let mut right_iter = right_row.chunks_exact(24);
        let mut nr_iter = nr.chunks_exact(24);

        for chunk in edge_chunks {
            let c: &[R; 24] = chunk.try_into().unwrap();
            let r_chunk: &[R; 24] = right_iter.next().unwrap().try_into().unwrap();
            let d_chunk: &[R; 24] = nr_iter.next().unwrap().try_into().unwrap();
            // Stage gradient and mask values across the 8 lanes so the
            // sqrt + mask-multiply that produces `edge_grad_sum` /
            // `edge_grad_sq_sum` can run as ONE f32x8 sqrt + 2
            // `reduce_add`s instead of 8 sequential scalar sqrts. The
            // scalar inner pass still runs (chroma gradients + branch-
            // free counter increments) — only the per-pixel sqrt is
            // hoisted out of the loop body.
            let mut grad_sq_arr = [0.0f32; 8];
            let mut mask_arr = [0.0f32; 8];
            for i in 0..8 {
                let cr_ = c[i * 3].to_f32();
                let cg_ = c[i * 3 + 1].to_f32();
                let cb_ = c[i * 3 + 2].to_f32();
                let l = kr * cr_ + kg * cg_ + kb * cb_;
                let rr_ = r_chunk[i * 3].to_f32();
                let rg_ = r_chunk[i * 3 + 1].to_f32();
                let rb_ = r_chunk[i * 3 + 2].to_f32();
                let lr = kr * rr_ + kg * rg_ + kb * rb_;
                let gx = lr - l;
                let mut grad_sq = gx * gx;

                let cb_cur = (cb_ - l) / 255.0;
                let cb_right = (rb_ - lr) / 255.0;
                let cr_cur = (cr_ - l) / 255.0;
                let cr_right = (rr_ - lr) / 255.0;
                let cb_g = (cb_right - cb_cur).abs() as f64;
                let cr_g = (cr_right - cr_cur).abs() as f64;
                cb_grad_sum += cb_g;
                cr_grad_sum += cr_g;
                chroma_grad_count += 1;

                let mut gy: f32 = 0.0;
                if has_next {
                    let ld = kr * d_chunk[i * 3].to_f32()
                        + kg * d_chunk[i * 3 + 1].to_f32()
                        + kb * d_chunk[i * 3 + 2].to_f32();
                    gy = ld - l;
                    grad_sq += gy * gy;
                }
                let crossed = grad_sq > EDGE_THRESH_SQ;
                edge_count += crossed as u64;
                if FULL {
                    edge_grad_count += crossed as u64;
                    grad_sq_arr[i] = grad_sq;
                    mask_arr[i] = crossed as u32 as f32;
                    // HVS orientation kernels: steerable projections
                    // of `Gx = gx` (= `lr - l`) and `Gy = gy`
                    // (= `ld - l`, 0 when no `has_next`). Only count
                    // pixels where both neighbours existed so
                    // `mean(Σ_θ)` isn't biased by the bottom row
                    // contributing 0 to two of four sums.
                    if has_next {
                        orient_sum_0 += gx.abs() as f64;
                        orient_sum_90 += gy.abs() as f64;
                        orient_sum_45 += ((gx + gy).abs() * INV_SQRT2) as f64;
                        orient_sum_135 += ((gx - gy).abs() * INV_SQRT2) as f64;
                        orient_count += 1;
                    }
                }
            }
            if FULL {
                // Gradient magnitude `√x = x · rsqrt(x)` for all 8 lanes via the
                // DETERMINISTIC `rsqrt_stable!` (software seed + Newton, pure
                // mul/sub). The hardware `rsqrt_approx()` / Newton-refined `rsqrt()`
                // lower to a different-precision instruction per backend (x86
                // ~12-bit / AVX-512 ~14-bit / NEON ~8-bit seed) and made
                // `edge_slope_stdev` diverge ~6% across arches; this is bit-identical
                // everywhere and matches the scalar tail's `rsqrt_stable_scalar`, so
                // there is no SIMD-vs-tail seam. (A `.rsqrt()` swap was tried for
                // speed and reverted: its measured gain was ~0.02 ns/px — below the
                // per-tier noise floor — not worth losing cross-arch determinism.)
                // Clamp to [1.0, ∞) so non-edge lanes (mask=0) stay finite.
                let grad_sq_v = f32x8::load_t(token, &grad_sq_arr);
                let mask_v = f32x8::load_t(token, &mask_arr);
                let one_v = f32x8::splat_t(token, 1.0);
                let safe_grad_sq = grad_sq_v.max(one_v);
                let inv_sqrt = rsqrt_stable!(f32x8, token, safe_grad_sq);
                let g_mag_v = grad_sq_v * inv_sqrt * mask_v;
                let g_sq_masked_v = grad_sq_v * mask_v;
                edge_grad_sum += g_mag_v.reduce_add() as f64;
                edge_grad_sq_sum += g_sq_masked_v.reduce_add() as f64;
            }
        }

        // Scalar tail for the remaining 0..7 edge pixels.
        //
        // Accumulates the **same** four reductions as the SIMD edge
        // loop above (luma edge_count + cb/cr gradient sums + count).
        // Earlier revisions only updated `edge_count` here, silently
        // dropping the rightmost 1–7 column positions per row from
        // the chroma sharpness signal — a measurable undercount on
        // small or non-multiple-of-8 widths.
        let processed = (width - 1) / 8 * 8;
        for x in processed..width - 1 {
            let off = row_off + x * 3;
            let cr_ = rgb[off].to_f32();
            let cg_ = rgb[off + 1].to_f32();
            let cb_ = rgb[off + 2].to_f32();
            let l = kr * cr_ + kg * cg_ + kb * cb_;
            let roff = row_off + (x + 1) * 3;
            let rr_ = rgb[roff].to_f32();
            let rg_ = rgb[roff + 1].to_f32();
            let rb_ = rgb[roff + 2].to_f32();
            let lr = kr * rr_ + kg * rg_ + kb * rb_;
            let gx = lr - l;
            let mut grad_sq = gx * gx;
            // Chroma gradients (matched against the SIMD edge loop's
            // same definitions: Cb = (B−Y)/255, Cr = (R−Y)/255).
            let cb_cur = (cb_ - l) / 255.0;
            let cb_right = (rb_ - lr) / 255.0;
            let cr_cur = (cr_ - l) / 255.0;
            let cr_right = (rr_ - lr) / 255.0;
            let cb_g = (cb_right - cb_cur).abs() as f64;
            let cr_g = (cr_right - cr_cur).abs() as f64;
            cb_grad_sum += cb_g;
            cr_grad_sum += cr_g;
            chroma_grad_count += 1;
            let mut gy: f32 = 0.0;
            if has_next {
                let doff = next_row_off.unwrap() + x * 3;
                let ld = kr * rgb[doff].to_f32()
                    + kg * rgb[doff + 1].to_f32()
                    + kb * rgb[doff + 2].to_f32();
                gy = ld - l;
                grad_sq += gy * gy;
            }
            let crossed = grad_sq > EDGE_THRESH_SQ;
            edge_count += crossed as u64;
            if FULL {
                let mask = crossed as u32 as f32;
                edge_grad_count += crossed as u64;
                // `rsqrt_stable_scalar` (not exact `sqrt`) so the tail's edge
                // pixels match the SIMD body's magnitude bit-for-bit — no
                // SIMD-vs-tail seam.
                let g_mag = grad_sq * rsqrt_stable_scalar(grad_sq);
                edge_grad_sum += (g_mag * mask) as f64;
                edge_grad_sq_sum += (grad_sq * mask) as f64;
                if has_next {
                    orient_sum_0 += gx.abs() as f64;
                    orient_sum_90 += gy.abs() as f64;
                    orient_sum_45 += ((gx + gy).abs() * INV_SQRT2) as f64;
                    orient_sum_135 += ((gx - gy).abs() * INV_SQRT2) as f64;
                    orient_count += 1;
                }
            }
        }
    }

    PixelStats {
        luma_sum,
        luma_sq_sum,
        cb_sum,
        cb_sq_sum,
        cr_sum,
        cr_sq_sum,
        edge_count,
        cb_grad_sum,
        cr_grad_sum,
        chroma_grad_count,
        skin_count,
        edge_grad_sum,
        edge_grad_sq_sum,
        edge_grad_count,
        rg_sum,
        rg_sq_sum,
        yb_sum,
        yb_sq_sum,
        y_cb_sum,
        y_cr_sum,
        cov_cb_sum,
        cov_cb_sq_sum,
        cov_cr_sum,
        cov_cr_sq_sum,
        orient_sum_0,
        orient_sum_45,
        orient_sum_90,
        orient_sum_135,
        orient_count,
        // Laplacian fields are populated by `accumulate_laplacian_row`
        // below — accumulate_row only sees a 2-row window so it can't
        // compute a 4-neighbour Laplacian.
        laplacian_sum: 0.0,
        laplacian_sq_sum: 0.0,
        laplacian_count: 0,
        laplacian_histogram: [0u32; 256],
    }
}

// Wasm-only code-size sharing; the native kernels above remain fused.
#[cfg(target_arch = "wasm32")]
macro_rules! row_edges {
    ($f32x8:ident, $R:ident, $token:ident, $rgb:ident, $row_off:ident, $next_row_off:ident, $width:ident, $kr:ident, $kg:ident, $kb:ident, $FULL:ident) => {{
        let row = &$rgb[$row_off..$row_off + $width * 3];
        let next_row = $next_row_off.map(|nr| &$rgb[nr..nr + $width * 3]);
        let mut edge_count = 0u64;
        let mut edge_grad_sum = 0.0;
        let mut edge_grad_sq_sum = 0.0;
        let mut edge_grad_count = 0u64;
        // ---- Edges + chroma gradients: 8-pixel chunks with right & down neighbors ----
        let has_next = next_row.is_some();
        let nr = next_row.unwrap_or(row);

        let mut cb_grad_sum: f64 = 0.0;
        let mut cr_grad_sum: f64 = 0.0;
        let mut chroma_grad_count: u64 = 0;
        // HVS orientation-energy accumulators ($FULL-gated). Per pixel:
        //   Gx = L_right − L_cur, Gy = L_down − L_cur
        //   |G_0|   = |Gx|
        //   |G_45|  = |Gx + Gy| · (1 / √2)
        //   |G_90|  = |Gy|
        //   |G_135| = |Gx − Gy| · (1 / √2)
        // These are the steerable-basis projections of the discrete
        // gradient on the four cardinal+diagonal orientations. Sum is
        // taken over edge-loop interior pixels (each row has W−1 such
        // pixels). The ratio `max(sum_θ) / mean(sum_θ)` is the published
        // anisotropy metric.
        let mut orient_sum_0: f64 = 0.0;
        let mut orient_sum_45: f64 = 0.0;
        let mut orient_sum_90: f64 = 0.0;
        let mut orient_sum_135: f64 = 0.0;
        let mut orient_count: u64 = 0;
        const INV_SQRT2: f32 = 0.707_106_77_f32;

        if $width > 1 {
            let edge_end = ($width - 1) * 3;
            let edge_row = &row[..edge_end];
            let right_row = &row[3..];
            let edge_chunks = edge_row.chunks_exact(24);
            let _edge_rem = edge_chunks.remainder();
            let mut right_iter = right_row.chunks_exact(24);
            let mut nr_iter = nr.chunks_exact(24);

            for chunk in edge_chunks {
                let c: &[$R; 24] = chunk.try_into().unwrap();
                let r_chunk: &[$R; 24] = right_iter.next().unwrap().try_into().unwrap();
                let d_chunk: &[$R; 24] = nr_iter.next().unwrap().try_into().unwrap();
                // Stage gradient and mask values across the 8 lanes so the
                // sqrt + mask-multiply that produces `edge_grad_sum` /
                // `edge_grad_sq_sum` can run as ONE $f32x8 sqrt + 2
                // `reduce_add`s instead of 8 sequential scalar sqrts. The
                // scalar inner pass still runs (chroma gradients + branch-
                // free counter increments) — only the per-pixel sqrt is
                // hoisted out of the loop body.
                let mut grad_sq_arr = [0.0f32; 8];
                let mut mask_arr = [0.0f32; 8];
                for i in 0..8 {
                    let cr_ = c[i * 3].to_f32();
                    let cg_ = c[i * 3 + 1].to_f32();
                    let cb_ = c[i * 3 + 2].to_f32();
                    let l = $kr * cr_ + $kg * cg_ + $kb * cb_;
                    let rr_ = r_chunk[i * 3].to_f32();
                    let rg_ = r_chunk[i * 3 + 1].to_f32();
                    let rb_ = r_chunk[i * 3 + 2].to_f32();
                    let lr = $kr * rr_ + $kg * rg_ + $kb * rb_;
                    let gx = lr - l;
                    let mut grad_sq = gx * gx;

                    let cb_cur = (cb_ - l) / 255.0;
                    let cb_right = (rb_ - lr) / 255.0;
                    let cr_cur = (cr_ - l) / 255.0;
                    let cr_right = (rr_ - lr) / 255.0;
                    let cb_g = (cb_right - cb_cur).abs() as f64;
                    let cr_g = (cr_right - cr_cur).abs() as f64;
                    cb_grad_sum += cb_g;
                    cr_grad_sum += cr_g;
                    chroma_grad_count += 1;

                    let mut gy: f32 = 0.0;
                    if has_next {
                        let ld = $kr * d_chunk[i * 3].to_f32()
                            + $kg * d_chunk[i * 3 + 1].to_f32()
                            + $kb * d_chunk[i * 3 + 2].to_f32();
                        gy = ld - l;
                        grad_sq += gy * gy;
                    }
                    let crossed = grad_sq > EDGE_THRESH_SQ;
                    edge_count += crossed as u64;
                    if $FULL {
                        edge_grad_count += crossed as u64;
                        grad_sq_arr[i] = grad_sq;
                        mask_arr[i] = crossed as u32 as f32;
                        // HVS orientation kernels: steerable projections
                        // of `Gx = gx` (= `lr - l`) and `Gy = gy`
                        // (= `ld - l`, 0 when no `has_next`). Only count
                        // pixels where both neighbours existed so
                        // `mean(Σ_θ)` isn't biased by the bottom row
                        // contributing 0 to two of four sums.
                        if has_next {
                            orient_sum_0 += gx.abs() as f64;
                            orient_sum_90 += gy.abs() as f64;
                            orient_sum_45 += ((gx + gy).abs() * INV_SQRT2) as f64;
                            orient_sum_135 += ((gx - gy).abs() * INV_SQRT2) as f64;
                            orient_count += 1;
                        }
                    }
                }
                if $FULL {
                    // Gradient magnitude `√x = x · rsqrt(x)` for all 8 lanes via the
                    // DETERMINISTIC `rsqrt_stable!` (software seed + Newton, pure
                    // mul/sub). The hardware `rsqrt_approx()` / Newton-refined `rsqrt()`
                    // lower to a different-precision instruction per backend (x86
                    // ~12-bit / AVX-512 ~14-bit / NEON ~8-bit seed) and made
                    // `edge_slope_stdev` diverge ~6% across arches; this is bit-identical
                    // everywhere and matches the scalar tail's `rsqrt_stable_scalar`, so
                    // there is no SIMD-vs-tail seam. (A `.rsqrt()` swap was tried for
                    // speed and reverted: its measured gain was ~0.02 ns/px — below the
                    // per-tier noise floor — not worth losing cross-arch determinism.)
                    // Clamp to [1.0, ∞) so non-edge lanes (mask=0) stay finite.
                    let grad_sq_v = $f32x8::load_t($token, &grad_sq_arr);
                    let mask_v = $f32x8::load_t($token, &mask_arr);
                    let one_v = $f32x8::splat_t($token, 1.0);
                    let safe_grad_sq = grad_sq_v.max(one_v);
                    let inv_sqrt = rsqrt_stable!($f32x8, $token, safe_grad_sq);
                    let g_mag_v = grad_sq_v * inv_sqrt * mask_v;
                    let g_sq_masked_v = grad_sq_v * mask_v;
                    edge_grad_sum += g_mag_v.reduce_add() as f64;
                    edge_grad_sq_sum += g_sq_masked_v.reduce_add() as f64;
                }
            }

            // Scalar tail for the remaining 0..7 edge pixels.
            //
            // Accumulates the **same** four reductions as the SIMD edge
            // loop above (luma edge_count + cb/cr gradient sums + count).
            // Earlier revisions only updated `edge_count` here, silently
            // dropping the rightmost 1–7 column positions per row from
            // the chroma sharpness signal — a measurable undercount on
            // small or non-multiple-of-8 widths.
            let processed = ($width - 1) / 8 * 8;
            for x in processed..$width - 1 {
                let off = $row_off + x * 3;
                let cr_ = $rgb[off].to_f32();
                let cg_ = $rgb[off + 1].to_f32();
                let cb_ = $rgb[off + 2].to_f32();
                let l = $kr * cr_ + $kg * cg_ + $kb * cb_;
                let roff = $row_off + (x + 1) * 3;
                let rr_ = $rgb[roff].to_f32();
                let rg_ = $rgb[roff + 1].to_f32();
                let rb_ = $rgb[roff + 2].to_f32();
                let lr = $kr * rr_ + $kg * rg_ + $kb * rb_;
                let gx = lr - l;
                let mut grad_sq = gx * gx;
                // Chroma gradients (matched against the SIMD edge loop's
                // same definitions: Cb = (B−Y)/255, Cr = ($R−Y)/255).
                let cb_cur = (cb_ - l) / 255.0;
                let cb_right = (rb_ - lr) / 255.0;
                let cr_cur = (cr_ - l) / 255.0;
                let cr_right = (rr_ - lr) / 255.0;
                let cb_g = (cb_right - cb_cur).abs() as f64;
                let cr_g = (cr_right - cr_cur).abs() as f64;
                cb_grad_sum += cb_g;
                cr_grad_sum += cr_g;
                chroma_grad_count += 1;
                let mut gy: f32 = 0.0;
                if has_next {
                    let doff = $next_row_off.unwrap() + x * 3;
                    let ld = $kr * $rgb[doff].to_f32()
                        + $kg * $rgb[doff + 1].to_f32()
                        + $kb * $rgb[doff + 2].to_f32();
                    gy = ld - l;
                    grad_sq += gy * gy;
                }
                let crossed = grad_sq > EDGE_THRESH_SQ;
                edge_count += crossed as u64;
                if $FULL {
                    let mask = crossed as u32 as f32;
                    edge_grad_count += crossed as u64;
                    // `rsqrt_stable_scalar` (not exact `sqrt`) so the tail's edge
                    // pixels match the SIMD body's magnitude bit-for-bit — no
                    // SIMD-vs-tail seam.
                    let g_mag = grad_sq * rsqrt_stable_scalar(grad_sq);
                    edge_grad_sum += (g_mag * mask) as f64;
                    edge_grad_sq_sum += (grad_sq * mask) as f64;
                    if has_next {
                        orient_sum_0 += gx.abs() as f64;
                        orient_sum_90 += gy.abs() as f64;
                        orient_sum_45 += ((gx + gy).abs() * INV_SQRT2) as f64;
                        orient_sum_135 += ((gx - gy).abs() * INV_SQRT2) as f64;
                        orient_count += 1;
                    }
                }
            }
        }

        (
            edge_count,
            cb_grad_sum,
            cr_grad_sum,
            chroma_grad_count,
            edge_grad_sum,
            edge_grad_sq_sum,
            edge_grad_count,
            orient_sum_0,
            orient_sum_45,
            orient_sum_90,
            orient_sum_135,
            orient_count,
        )
    }};
}

#[cfg(target_arch = "wasm32")]
mod wasm_row_edges {
    use super::*;
    type RowEdges = (u64, f64, f64, u64, f64, f64, u64, f64, f64, f64, f64, u64);
    /// Shared SIMD edge kernel: no SKIN specialization. `incant!` in the token
    /// body selects the matching tier; scalar keeps the inlined row_edges! path.
    #[allow(clippy::too_many_arguments)]
    #[magetypes(define(f32x8), wasm128, scalar)]
    pub(super) fn accumulate_edges_simd<const BT601: bool, const FULL: bool, R: ChunkInput>(
        token: Token,
        rgb: &[R],
        row_off: usize,
        next_row_off: Option<usize>,
        width: usize,
        kr: f32,
        kg: f32,
        kb: f32,
    ) -> RowEdges {
        let (kr, kg, kb) = if BT601 {
            (0.299_f32, 0.587_f32, 0.114_f32)
        } else {
            (kr, kg, kb)
        };
        row_edges!(
            f32x8,
            R,
            token,
            rgb,
            row_off,
            next_row_off,
            width,
            kr,
            kg,
            kb,
            FULL
        )
    }
}

/// Single-row Laplacian-variance accumulator. magetypes f32x8 SIMD.
///
/// Precomputes BT.601 luma into 3 row-scratch buffers (linear u8→f32),
/// then runs the 5-tap Laplacian stencil over them with 8 pixels per
/// SIMD iter. The stencil reads from contiguous f32 arrays so the
/// shifted-neighbour loads are aligned and pure mul/add — LLVM emits
/// the FMA chain directly.
#[allow(clippy::too_many_arguments)] // SIMD kernel — token + 3 row slices + dims + scratch + accumulators
#[magetypes(define(f32x8), v4, v3, neon, wasm128, scalar)]
fn accumulate_laplacian_simd<const BT601: bool, R: ChunkInput>(
    token: Token,
    prev_row: &[R],
    cur_row: &[R],
    next_row: &[R],
    width: usize,
    kr: f32,
    kg: f32,
    kb: f32,
    // Caller-owned luma scratch (length ≥ `width`), reused across every
    // sampled row so this hot kernel allocates nothing — see the hoist in
    // `extract_tier1_into_dispatch`. All three are fully overwritten by the
    // luma loop below before any read, so stale data never leaks between rows.
    prev_l: &mut [f32],
    cur_l: &mut [f32],
    next_l: &mut [f32],
    histogram: &mut [u32; 256],
) -> (f64, f64, u64) {
    let (kr, kg, kb) = if BT601 {
        (0.299_f32, 0.587_f32, 0.114_f32)
    } else {
        (kr, kg, kb)
    };
    if width < 3 {
        return (0.0, 0.0, 0);
    }
    for x in 0..width {
        let off = x * 3;
        prev_l[x] = kr * prev_row[off].to_f32()
            + kg * prev_row[off + 1].to_f32()
            + kb * prev_row[off + 2].to_f32();
        cur_l[x] = kr * cur_row[off].to_f32()
            + kg * cur_row[off + 1].to_f32()
            + kb * cur_row[off + 2].to_f32();
        next_l[x] = kr * next_row[off].to_f32()
            + kg * next_row[off + 1].to_f32()
            + kb * next_row[off + 2].to_f32();
    }

    // Stencil over interior columns 1..width-1. Process 8 pixels per
    // SIMD iter using f32x8 lanes; tail handled scalar.
    let mut lap_sum: f64 = 0.0;
    let mut lap_sq_sum: f64 = 0.0;
    let four_v = f32x8::splat_t(token, 4.0);
    let mut sum_v = f32x8::zero_t(token);
    let mut sq_v = f32x8::zero_t(token);
    let mut count: u64 = 0;

    let interior_end = width - 1;
    let chunks = (interior_end - 1) / 8;
    const FLUSH: usize = 32;
    let mut iters_since_flush = 0usize;
    for ci in 0..chunks {
        let start = 1 + ci * 8;
        // Overlapping loads from contiguous f32 row arrays — same
        // pattern Tier 2 uses. fixed-size [..; 8] proves length to LLVM.
        let lc_v = f32x8::load_t(token, (&cur_l[start..start + 8]).try_into().unwrap());
        let ll_v = f32x8::load_t(token, (&cur_l[start - 1..start + 7]).try_into().unwrap());
        let lr_v = f32x8::load_t(token, (&cur_l[start + 1..start + 9]).try_into().unwrap());
        let lu_v = f32x8::load_t(token, (&prev_l[start..start + 8]).try_into().unwrap());
        let ld_v = f32x8::load_t(token, (&next_l[start..start + 8]).try_into().unwrap());
        let lap = ll_v + lr_v + lu_v + ld_v - four_v * lc_v;
        sum_v += lap;
        sq_v = lap.tier_mul_add(lap, sq_v);
        // Bin |lap| → histogram[0..256]. Lanes are scattered scalar
        // (no efficient SIMD scatter for this shape on x86 / NEON).
        // 8 scalar adds per SIMD iter — well under the FMA cost
        // already in the loop.
        let lap_arr = lap.to_array();
        for &v in &lap_arr {
            let bin = (v.abs() as u32).min(255) as usize;
            histogram[bin] += 1;
        }
        count += 8;
        iters_since_flush += 1;
        if iters_since_flush >= FLUSH {
            lap_sum += sum_v.reduce_add() as f64;
            lap_sq_sum += sq_v.reduce_add() as f64;
            sum_v = f32x8::zero_t(token);
            sq_v = f32x8::zero_t(token);
            iters_since_flush = 0;
        }
    }
    lap_sum += sum_v.reduce_add() as f64;
    lap_sq_sum += sq_v.reduce_add() as f64;

    // Scalar tail for ≤7 leftover interior pixels.
    let tail_start = 1 + chunks * 8;
    for x in tail_start..interior_end {
        let lc = cur_l[x];
        let ll = cur_l[x - 1];
        let lr = cur_l[x + 1];
        let lu = prev_l[x];
        let ld = next_l[x];
        let lap = ll + lr + lu + ld - 4.0 * lc;
        lap_sum += lap as f64;
        lap_sq_sum += (lap * lap) as f64;
        let bin = (lap.abs() as u32).min(255) as usize;
        histogram[bin] += 1;
        count += 1;
    }

    (lap_sum, lap_sq_sum, count)
}

#[allow(clippy::too_many_arguments)]
fn accumulate_laplacian_dispatch<R: ChunkInput>(
    prev_row: &[R],
    cur_row: &[R],
    next_row: &[R],
    width: usize,
    weights: &crate::luma::LumaWeights,
    prev_l: &mut [f32],
    cur_l: &mut [f32],
    next_l: &mut [f32],
    stats: &mut PixelStats,
) {
    let kr = weights.kr;
    let kg = weights.kg;
    let kb = weights.kb;
    let (s, sq, n) = if weights.is_bt601_baseline() {
        incant!(accumulate_laplacian_simd::<true, R>(
            prev_row,
            cur_row,
            next_row,
            width,
            kr,
            kg,
            kb,
            prev_l,
            cur_l,
            next_l,
            &mut stats.laplacian_histogram
        ))
    } else {
        incant!(accumulate_laplacian_simd::<false, R>(
            prev_row,
            cur_row,
            next_row,
            width,
            kr,
            kg,
            kb,
            prev_l,
            cur_l,
            next_l,
            &mut stats.laplacian_histogram
        ))
    };
    stats.laplacian_sum += s;
    stats.laplacian_sq_sum += sq;
    stats.laplacian_count += n;
}

/// Per-row scalar grayscale-pixel count. A pixel is "grayscale" iff
/// its `max(|R-G|, |G-B|, |R-B|)` is below `GRAYSCALE_THRESHOLD`. The
/// threshold matches FlatColorBlockRatio (4) so the signal is robust
/// to the same JPEG-grade chroma noise that already triggers flat-
/// block classification, without requiring a second tunable.
///
/// Compiled at the per-tier `target_feature` regime via `#[autoversion]`
/// so LLVM autovectorizes the channel-gap compare into pmaxub /
/// pminub on x86_64 (and equivalent on NEON / WASM).
/// Count pixels in the canonical YCbCr skin-tone region. The
/// chrominance bounds `Cb ∈ [77, 127]` and `Cr ∈ [133, 173]` are the
/// Chai & Ngan (1999) values, which generalise across all skin
/// pigmentations because chroma quantifies hue, not lightness. The
/// luma gate `Y ∈ [40, 240]` covers deep shadow on dark skin to
/// bright highlight on light skin without rejecting either end.
///
/// Integer BT.601 conversion matches the rest of the analyzer
/// (matches the qr/qg/qb 77/150/29 fixed-point luma already used by
/// `count_grayscale_pixels` callers, and the Cb/Cr coefficients used
/// by tier3 — `(-43·R - 85·G + 128·B + 128) >> 8` for Cb-128, etc.).
#[archmage::autoversion(v4x, v4, v3, neon, scalar)]
fn count_skin_tone_pixels(row: &[u8]) -> u64 {
    let mut count: u64 = 0;
    for px in row.chunks_exact(3) {
        let r = px[0] as i32;
        let g = px[1] as i32;
        let b = px[2] as i32;
        let y = (77 * r + 150 * g + 29 * b) >> 8;
        // Cb / Cr in [0, 255] u8 representation.
        let cb = ((-43 * r - 85 * g + 128 * b) >> 8) + 128;
        let cr = ((128 * r - 107 * g - 21 * b) >> 8) + 128;
        if (40..=240).contains(&y) && (77..=127).contains(&cb) && (133..=173).contains(&cr) {
            count += 1;
        }
    }
    count
}

/// Output of the fused per-pixel scalar pass.
#[derive(Default, Clone, Copy)]
struct PerPixelExtras {
    skin_tone: u64,
    edge_sum: f64,
    edge_sq_sum: f64,
    edge_count: u64,
}

/// Fused per-pixel scalar pass producing skin-tone count and
/// edge-slope (sum, sum², count) in a single walk over the row.
/// `GrayscaleScore` was promoted to the always-full-scan palette tier
/// (100 % coverage required for the binary classifier — see
/// `palette::scan_palette`).
///
/// Autoversioned to v4x / v4 / v3 / NEON / scalar so each tier picks
/// up the appropriate target_feature region. The `chunks_exact(3)`
/// pattern over the row's RGB triplets gives LLVM bounds-check-free
/// indexing on the inner loads.
#[archmage::autoversion(v4x, v4, v3, neon, scalar)]
fn accumulate_per_pixel_extras_dispatch(
    row: &[u8],
    next_row: Option<&[u8]>,
    width: usize,
    weights: &crate::luma::LumaWeights,
) -> PerPixelExtras {
    let mut out = PerPixelExtras::default();
    if width < 1 {
        return out;
    }
    let qr = weights.qr;
    let qg = weights.qg;
    let qb = weights.qb;
    let row_bytes = width * 3;
    let row_full = &row[..row_bytes];

    // First sweep: skin-tone, no neighbour deps.
    for px in row_full.chunks_exact(3) {
        let r_i = px[0] as i32;
        let g_i = px[1] as i32;
        let b_i = px[2] as i32;
        // Skin-tone: BT.601 fixed-point Y/Cb/Cr in u8.
        let y = (qr * r_i + qg * g_i + qb * b_i) >> 8;
        let cb = ((-43 * r_i - 85 * g_i + 128 * b_i) >> 8) + 128;
        let cr = ((128 * r_i - 107 * g_i - 21 * b_i) >> 8) + 128;
        if (40..=240).contains(&y) && (77..=127).contains(&cb) && (133..=173).contains(&cr) {
            out.skin_tone += 1;
        }
    }

    // Second sweep: edge-slope, needs current + right + below.
    if width >= 2 {
        let row_left = &row[..row_bytes - 3];
        let row_right = &row[3..row_bytes];
        let mut sum: f64 = 0.0;
        let mut sq_sum: f64 = 0.0;
        let mut count: u64 = 0;
        match next_row {
            Some(nr) => {
                let nr = &nr[..row_bytes - 3];
                for ((cur, right), down) in row_left
                    .chunks_exact(3)
                    .zip(row_right.chunks_exact(3))
                    .zip(nr.chunks_exact(3))
                {
                    let l = (qr * cur[0] as i32 + qg * cur[1] as i32 + qb * cur[2] as i32) >> 8;
                    let lr =
                        (qr * right[0] as i32 + qg * right[1] as i32 + qb * right[2] as i32) >> 8;
                    let ld = (qr * down[0] as i32 + qg * down[1] as i32 + qb * down[2] as i32) >> 8;
                    let dx = lr - l;
                    let dy = ld - l;
                    let g_sq = (dx * dx + dy * dy) as f64;
                    if g_sq > 400.0 {
                        let g = g_sq.sqrt();
                        sum += g;
                        sq_sum += g * g;
                        count += 1;
                    }
                }
            }
            None => {
                for (cur, right) in row_left.chunks_exact(3).zip(row_right.chunks_exact(3)) {
                    let l = (qr * cur[0] as i32 + qg * cur[1] as i32 + qb * cur[2] as i32) >> 8;
                    let lr =
                        (qr * right[0] as i32 + qg * right[1] as i32 + qb * right[2] as i32) >> 8;
                    let dx = lr - l;
                    let g_sq = (dx * dx) as f64;
                    if g_sq > 400.0 {
                        let g = g_sq.sqrt();
                        sum += g;
                        sq_sum += g * g;
                        count += 1;
                    }
                }
            }
        }
        out.edge_sum = sum;
        out.edge_sq_sum = sq_sum;
        out.edge_count = count;
    }

    out
}

/// Edge-slope dispatcher: pick the chunked autoversioned kernel based
/// on whether a next row is available. Either kernel walks the row
/// in 3-byte pixel chunks paired with a 3-byte-shifted view of the
/// same row (the bounds-check-free fixed-array indexing the
/// autoversion macro turns into per-arch `pmaddubsw` / `pmullw` /
/// FMA on aligned-by-construction loads).
fn accumulate_edge_slope_sums(
    row: &[u8],
    next_row: Option<&[u8]>,
    width: usize,
    weights: &crate::luma::LumaWeights,
    grad_sum: &mut f64,
    grad_sq_sum: &mut f64,
    grad_count: &mut u64,
) {
    if width < 2 {
        return;
    }
    let row_bytes = width * 3;
    let row_left = &row[..row_bytes - 3];
    let row_right = &row[3..row_bytes];
    let mut sum: f64 = 0.0;
    let mut sq_sum: f64 = 0.0;
    let mut count: u64 = 0;
    let qrgb = [weights.qr, weights.qg, weights.qb];
    match next_row {
        Some(nr) => {
            let nr = &nr[..row_bytes - 3];
            accumulate_edge_slope_with_next(
                row_left,
                row_right,
                nr,
                qrgb,
                EdgeSlopeAcc {
                    sum: &mut sum,
                    sq_sum: &mut sq_sum,
                    count: &mut count,
                },
            );
        }
        None => {
            accumulate_edge_slope_horizontal(
                row_left,
                row_right,
                qrgb,
                EdgeSlopeAcc {
                    sum: &mut sum,
                    sq_sum: &mut sq_sum,
                    count: &mut count,
                },
            );
        }
    }
    *grad_sum += sum;
    *grad_sq_sum += sq_sum;
    *grad_count += count;
}

/// Edge-slope kernel for the "next row exists" case (interior rows).
/// Walks row pixels paired with their right-neighbour and the same
/// column in the next row. `chunks_exact(3)` and `zip` over equal-
/// length slices give LLVM bounds-check-free indexing on the inner
/// triplet of u8 loads, which the per-arch target_feature macro
/// expansion then vectorises.
/// Accumulator triple for the edge-slope kernels — `(sum, sq_sum,
/// count)` of per-pixel gradient magnitudes that crossed the
/// threshold. Bundles three out-params into one to keep the kernel
/// signature under clippy's 7-arg limit while staying allocation-free.
pub(crate) struct EdgeSlopeAcc<'a> {
    pub sum: &'a mut f64,
    pub sq_sum: &'a mut f64,
    pub count: &'a mut u64,
}

#[archmage::autoversion(v4x, v4, v3, neon, scalar)]
fn accumulate_edge_slope_with_next(
    row_left: &[u8],
    row_right: &[u8],
    next_row: &[u8],
    qrgb: [i32; 3],
    acc: EdgeSlopeAcc<'_>,
) {
    let [qr, qg, qb] = qrgb;
    let mut s: f64 = 0.0;
    let mut sq: f64 = 0.0;
    let mut n: u64 = 0;
    for ((cur, right), down) in row_left
        .chunks_exact(3)
        .zip(row_right.chunks_exact(3))
        .zip(next_row.chunks_exact(3))
    {
        let l = (qr * cur[0] as i32 + qg * cur[1] as i32 + qb * cur[2] as i32) >> 8;
        let lr = (qr * right[0] as i32 + qg * right[1] as i32 + qb * right[2] as i32) >> 8;
        let ld = (qr * down[0] as i32 + qg * down[1] as i32 + qb * down[2] as i32) >> 8;
        let dx = lr - l;
        let dy = ld - l;
        let g_sq = (dx * dx + dy * dy) as f64;
        if g_sq > 400.0 {
            let g = g_sq.sqrt();
            s += g;
            sq += g * g;
            n += 1;
        }
    }
    *acc.sum += s;
    *acc.sq_sum += sq;
    *acc.count += n;
}

/// Edge-slope kernel for the "no next row" case (last image row).
/// Same pattern as the `with_next` kernel but without the down-row
/// load, so `dy = 0` and the threshold is purely against `dx²`.
#[archmage::autoversion(v4x, v4, v3, neon, scalar)]
fn accumulate_edge_slope_horizontal(
    row_left: &[u8],
    row_right: &[u8],
    qrgb: [i32; 3],
    acc: EdgeSlopeAcc<'_>,
) {
    let [qr, qg, qb] = qrgb;
    let mut s: f64 = 0.0;
    let mut sq: f64 = 0.0;
    let mut n: u64 = 0;
    for (cur, right) in row_left.chunks_exact(3).zip(row_right.chunks_exact(3)) {
        let l = (qr * cur[0] as i32 + qg * cur[1] as i32 + qb * cur[2] as i32) >> 8;
        let lr = (qr * right[0] as i32 + qg * right[1] as i32 + qb * right[2] as i32) >> 8;
        let dx = lr - l;
        let g_sq = (dx * dx) as f64;
        if g_sq > 400.0 {
            let g = g_sq.sqrt();
            s += g;
            sq += g * g;
            n += 1;
        }
    }
    *acc.sum += s;
    *acc.sq_sum += sq;
    *acc.count += n;
}

#[cfg(test)]
mod block_stats_tests {
    use super::*;

    // Build one 8-wide block, `rows` tall, every row an identical horizontal
    // ramp (vertically uniform). row_bytes = STRIPE_H*3 (single block wide).
    fn vert_uniform_block(rows: usize) -> Vec<u8> {
        let row_bytes = STRIPE_H * 3;
        let mut buf = vec![0u8; rows * row_bytes];
        for dy in 0..rows {
            for dx in 0..STRIPE_H {
                let v = (dx * 32) as u8; // 0,32,..,224 across the 8 px
                let off = dy * row_bytes + dx * 3;
                buf[off] = v;
                buf[off + 1] = v;
                buf[off + 2] = v;
            }
        }
        buf
    }

    #[test]
    fn partial_stripe_normalizes_by_true_pixel_count() {
        // A vertically-uniform block has the same per-block luma variance no
        // matter how many rows are present. The retired floored scalar tail
        // divided by STRIPE_H² (64) even for short stripes, so rows<8 reported
        // an under-normalized variance. The unified kernel divides by
        // STRIPE_H*rows, so rows=4 and rows=8 must agree.
        let row_bytes = STRIPE_H * 3;
        let full = vert_uniform_block(STRIPE_H);
        let part = vert_uniform_block(4);
        let sf = stripe_block_stats_dispatch(&full, row_bytes, 1, STRIPE_H);
        let sp = stripe_block_stats_dispatch(&part, row_bytes, 1, 4);
        let (vf, vp) = (sf.variance_sum as f32, sp.variance_sum as f32);
        assert!(vf > 0.0, "ramp block should have nonzero variance");
        assert!(
            (vf - vp).abs() <= 1e-3 * vf.max(1.0),
            "partial-stripe variance {vp} != full-stripe variance {vf} (normalization regressed)"
        );
    }

    #[test]
    fn flat_block_is_uniform_at_any_height() {
        // A constant block is uniform + flat-color whether full or partial —
        // the tail must not misclassify it.
        let row_bytes = STRIPE_H * 3;
        let buf_full = vec![128u8; STRIPE_H * row_bytes];
        let buf_part = vec![128u8; 3 * row_bytes];
        let sf = stripe_block_stats_dispatch(&buf_full, row_bytes, 1, STRIPE_H);
        let sp = stripe_block_stats_dispatch(&buf_part, row_bytes, 1, 3);
        assert_eq!(sf.uniform_blocks, 1);
        assert_eq!(sp.uniform_blocks, 1);
        assert_eq!(sf.flat_color_blocks, 1);
        assert_eq!(sp.flat_color_blocks, 1);
        assert!(sf.variance_sum < 1e-3 && sp.variance_sum < 1e-3);
    }
}
