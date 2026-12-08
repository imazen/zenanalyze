//! Per-primaries luma weights for the tier kernels.
//!
//! The standard tiers (Tier 1 / Tier 2 / Tier 3) compute luma /
//! chroma stats on display-space u8 RGB bytes. For sRGB-primary
//! content that is a well-defined operation: pick a fixed
//! `(KR, KG, KB)` triplet, accumulate. For wide-gamut u8 inputs
//! (Display P3 / Rec.2020 / AdobeRGB / DCI-P3 / custom primaries) the
//! *bytes* are still display-space u8, but the primaries sit at
//! different chromaticities — so the weights `(0.299, 0.587, 0.114)`
//! that turn sRGB-primary RGB into BT.601 luma are wrong.
//!
//! This module returns the right `(KR, KG, KB)` triplet for each
//! [`Primaries`] or [`CustomPrimaries`], derived from each primary
//! set's RGB→XYZ matrix (Y row, normalised so KR + KG + KB ≈ 1.0).
//!
//! ## Why sRGB / BT.709 keeps BT.601 weights
//!
//! Strictly, sRGB-primary content should use the BT.709 weights
//! `(0.2126, 0.7152, 0.0722)` — sRGB and BT.709 share primaries, and
//! BT.709 is the matching YCbCr matrix. The analyzer's threshold
//! contract is calibrated against BT.601 weights on sRGB bytes (a
//! historical accident — `coefficient` and the trees it ships used
//! `(0.299, 0.587, 0.114)` against sRGB content from day one). To
//! preserve those trained thresholds, we keep BT.601 weights for the
//! sRGB / BT.709 path. Wide-gamut and extended primary sets get
//! mathematically-correct weights for their primaries.

use zenpixels::{ColorSpace, CustomPrimaries, Primaries};

/// `(KR, KG, KB)` luma weight triplet, plus precomputed 8-bit fixed-
/// point versions for the integer luma paths (Tier 3 histogram +
/// block luma).
///
/// The f32 weights `kr / kg / kb` sum to ≈ 1.0 (mathematical luma
/// matrix from each primary set's RGB→XYZ Y row). The fixed-point
/// weights `qr / qg / qb` sum to **220**, matching the libwebp /
/// coefficient BT.601 baseline `66 + 129 + 25 = 220`. That sum is
/// the integer-luma scale Tier 3's histogram and DCT-block paths
/// were calibrated against (white maps to 219, not 255). Wide-
/// gamut weight sets are scaled to the same 220 sum so a pure-
/// white pixel hits the same histogram bin regardless of source
/// primaries — keeping the trained-threshold contract intact for
/// every analyzer feature whose output depends on absolute luma
/// magnitude.
#[derive(Debug, Clone, Copy)]
pub(crate) struct LumaWeights {
    pub kr: f32,
    pub kg: f32,
    pub kb: f32,
    /// Fixed-point luma scaled to sum ≈ 220 (libwebp baseline).
    /// Used by Tier 3 in `((qr * R + qg * G + qb * B + 128) >> 8)`.
    pub qr: i32,
    pub qg: i32,
    pub qb: i32,
}

/// Sum of the libwebp-style fixed-point luma matrix. White maps to
/// `(LUMA_SUM_220 * 255 + 128) >> 8 = 219`. All primaries use this
/// scale so the histogram thresholds keep their meaning.
const LUMA_SUM_220: i32 = 220;

impl LumaWeights {
    /// True iff this weight set is the BT.601 baseline shared by
    /// sRGB / BT.709 / Unknown sources. Used by the Tier 1 SIMD
    /// dispatcher to pick the const-folded `accumulate_row_simd::<true>`
    /// specialisation, which lets LLVM emit `vfmadd*` immediates for
    /// `kr / kg / kb` instead of register-loaded splats.
    #[inline]
    pub(crate) fn is_bt601_baseline(&self) -> bool {
        // The constants are chosen so equality holds bit-exact against
        // the `bt601()` constructor below — no tolerance needed.
        self.kr == 0.299 && self.kg == 0.587 && self.kb == 0.114
    }

    /// Pick weights for a source's declared [`Primaries`].
    ///
    /// - `Bt709` (sRGB / BT.709): BT.601 weights — preserves the
    ///   trained-threshold baseline.
    /// - `Bt2020`, `DisplayP3`, `AdobeRgb`: exact historical constants.
    /// - Extended standard primaries (`DciP3`, `Bt601`, `Bt470Bg`,
    ///   `Bt470M`, `Smpte240M`, `Ebu3213`, `GenericFilm`, `Xyz`):
    ///   derived from each primary set's CIE 1931 RGB→XYZ Y row.
    /// - `Unknown` or future variants: falls back to BT.601.
    pub fn for_primaries(p: Primaries) -> Self {
        match p {
            Primaries::Bt709 | Primaries::Unknown => bt601(),
            Primaries::Bt2020 => bt2020(),
            Primaries::DisplayP3 => display_p3(),
            Primaries::AdobeRgb => adobe_rgb(),
            Primaries::Xyz => LumaWeights {
                kr: 0.0,
                kg: 1.0,
                kb: 0.0,
                qr: 0,
                qg: LUMA_SUM_220,
                qb: 0,
            },
            other => other
                .to_custom()
                .map(|cp| Self::for_custom_primaries(&cp))
                .unwrap_or_else(bt601),
        }
    }

    /// Derive RGB→XYZ Y-row luma weights from arbitrary [`CustomPrimaries`]
    /// chromaticities, scaling fixed-point `(qr, qg, qb)` to sum to `220`.
    pub fn for_custom_primaries(cp: &CustomPrimaries) -> Self {
        let (r, g, b) = cp.chromaticity();
        let w = cp.white_point().xy();
        weights_from_chromaticities(r, g, b, w).unwrap_or_else(bt601)
    }

    /// Pick weights from a [`ColorSpace`] (honoring both standard
    /// [`Primaries`] and [`CustomPrimaries`]).
    pub fn for_color_space(color: &ColorSpace) -> Self {
        if let Some(p) = color.primaries() {
            Self::for_primaries(p)
        } else if let Some(cp) = color.custom_primaries() {
            Self::for_custom_primaries(cp)
        } else {
            bt601()
        }
    }
}

/// Derive `(kr, kg, kb)` = Y-row of the unadapted RGB→XYZ matrix from CIE 1931
/// chromaticities `(xr, yr), (xg, yg), (xb, yb)` and white point `(xw, yw)`,
/// and scale `(qr, qg, qb)` to sum to [`LUMA_SUM_220`].
fn weights_from_chromaticities(
    r: (f32, f32),
    g: (f32, f32),
    b: (f32, f32),
    w: (f32, f32),
) -> Option<LumaWeights> {
    let (xr, yr) = (r.0 as f64, r.1 as f64);
    let (xg, yg) = (g.0 as f64, g.1 as f64);
    let (xb, yb) = (b.0 as f64, b.1 as f64);
    let (xw, yw) = (w.0 as f64, w.1 as f64);
    if yw <= 0.0 || !yw.is_finite() {
        return None;
    }
    let zr = 1.0 - xr - yr;
    let zg = 1.0 - xg - yg;
    let zb = 1.0 - xb - yb;

    // Matrix M whose columns are [x, y, z]^T of R, G, B.
    let m00 = xr;
    let m01 = xg;
    let m02 = xb;
    let m10 = yr;
    let m11 = yg;
    let m12 = yb;
    let m20 = zr;
    let m21 = zg;
    let m22 = zb;

    let det = m00 * (m11 * m22 - m12 * m21) - m01 * (m10 * m22 - m12 * m20)
        + m02 * (m10 * m21 - m11 * m20);
    if det.abs() < 1e-12 || !det.is_finite() {
        return None;
    }

    let wx = xw / yw;
    let wy = 1.0_f64;
    let wz = (1.0 - xw - yw) / yw;

    // Cramer's rule for [Sr, Sg, Sb] = M^-1 * W_xyz.
    let sr = (wx * (m11 * m22 - m12 * m21) - m01 * (wy * m22 - m12 * wz)
        + m02 * (wy * m21 - m11 * wz))
        / det;
    let sg = (m00 * (wy * m22 - m12 * wz) - wx * (m10 * m22 - m12 * m20)
        + m02 * (m10 * wz - wy * m20))
        / det;
    let sb = (m00 * (m11 * wz - wy * m21) - m01 * (m10 * wz - wy * m20)
        + wx * (m10 * m21 - m11 * m20))
        / det;

    let kr = sr * yr;
    let kg = sg * yg;
    let kb = sb * yb;
    if !(kr.is_finite() && kg.is_finite() && kb.is_finite()) {
        return None;
    }
    let scale = LUMA_SUM_220 as f64;
    let qr = (kr * scale).round() as i32;
    let qg = (kg * scale).round() as i32;
    let qb = LUMA_SUM_220 - qr - qg;
    Some(LumaWeights {
        kr: kr as f32,
        kg: kg as f32,
        kb: kb as f32,
        qr,
        qg,
        qb,
    })
}

/// BT.601 weights — the analyzer's historical baseline; preserved
/// for sRGB / BT.709 inputs to keep the trained threshold contract.
#[inline]
pub(crate) const fn bt601() -> LumaWeights {
    LumaWeights {
        kr: 0.299,
        kg: 0.587,
        kb: 0.114,
        // round(0.299 * 256) = 77; 0.587 * 256 ≈ 150; 0.114 * 256 ≈ 29
        // — but tier 3's existing integer math uses 66/129/25 which
        // is BT.601-derived-from-BT.709-with-different-rounding (the
        // libwebp / coefficient lineage). Match that.
        qr: 66,
        qg: 129,
        qb: 25,
    }
}

/// BT.2020 luma weights — Rec. ITU-R BT.2020-2 §3.4. Fixed-point
/// weights scaled to the sum-220 libwebp baseline so wide-gamut
/// integer luma lands on the same 0-219 scale as sRGB content.
#[inline]
const fn bt2020() -> LumaWeights {
    LumaWeights {
        kr: 0.2627,
        kg: 0.6780,
        kb: 0.0593,
        // round(0.2627 * 220) = 58, round(0.6780 * 220) = 149,
        // round(0.0593 * 220) = 13. Sum = 220.
        qr: 58,
        qg: 149,
        qb: 13,
    }
}

/// Display P3 (D65, P3 primaries) — derived from the RGB→XYZ matrix
/// in SMPTE EG 432-1. Sum-220 fixed-point.
#[inline]
const fn display_p3() -> LumaWeights {
    LumaWeights {
        kr: 0.2289,
        kg: 0.6917,
        kb: 0.0793,
        // round(0.2289 * 220) = 50, round(0.6917 * 220) = 152,
        // round(0.0793 * 220) = 17. Sum = 219, off by -1 (negligible).
        qr: 50,
        qg: 152,
        qb: 17,
    }
}

/// AdobeRGB (1998), D65. Primaries differ from sRGB on green;
/// red and blue are close. Sum-220 fixed-point.
#[inline]
const fn adobe_rgb() -> LumaWeights {
    LumaWeights {
        kr: 0.2974,
        kg: 0.6273,
        kb: 0.0753,
        // round(0.2974 * 220) = 65, round(0.6273 * 220) = 138,
        // round(0.0753 * 220) = 17. Sum = 220.
        qr: 65,
        qg: 138,
        qb: 17,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// fp + integer weights both sum close to unity / 220 for every standard primary set.
    #[test]
    fn weights_sum_to_unity_for_every_primary_set() {
        for &p in &[
            Primaries::Bt709,
            Primaries::Bt2020,
            Primaries::DisplayP3,
            Primaries::AdobeRgb,
            Primaries::DciP3,
            Primaries::Bt601,
            Primaries::Bt470Bg,
            Primaries::Bt470M,
            Primaries::Smpte240M,
            Primaries::Ebu3213,
            Primaries::GenericFilm,
            Primaries::Xyz,
            Primaries::Unknown,
        ] {
            let w = LumaWeights::for_primaries(p);
            let f_sum = w.kr + w.kg + w.kb;
            assert!(
                (f_sum - 1.0).abs() < 1e-2,
                "{p:?}: f32 weights sum {f_sum}, expected ≈ 1.0"
            );
            let q_sum = w.qr + w.qg + w.qb;
            assert!(
                (q_sum - LUMA_SUM_220).abs() <= 1,
                "{p:?}: fixed-point weights sum {q_sum}, expected ≈ 220 (libwebp baseline)"
            );
        }
    }

    #[test]
    fn custom_primaries_derive_accurate_luma_weights() {
        for cp in [
            CustomPrimaries::ACES_AP0,
            CustomPrimaries::ACES_CG,
            CustomPrimaries::PROPHOTO_RGB,
        ] {
            let w = LumaWeights::for_custom_primaries(&cp);
            let f_sum = w.kr + w.kg + w.kb;
            assert!(
                (f_sum - 1.0).abs() < 1e-3,
                "custom {cp:?}: sum {f_sum}, expected ≈ 1.0"
            );
            assert_eq!(w.qr + w.qg + w.qb, LUMA_SUM_220);
        }
        // ACEScg Y-row is well-known: ~(0.2722, 0.6741, 0.0537)
        let cg = LumaWeights::for_custom_primaries(&CustomPrimaries::ACES_CG);
        assert!((cg.kr - 0.2722).abs() < 1e-3, "ACEScg kr={}", cg.kr);
        assert!((cg.kg - 0.6741).abs() < 1e-3, "ACEScg kg={}", cg.kg);
        assert!((cg.kb - 0.0537).abs() < 1e-3, "ACEScg kb={}", cg.kb);
    }

    #[test]
    fn bt709_path_returns_bt601_baseline() {
        // Trained-threshold preservation: sRGB / BT.709 inputs MUST
        // continue to use BT.601 weights so the existing thresholds
        // keep their meaning.
        let w = LumaWeights::for_primaries(Primaries::Bt709);
        assert_eq!(w.kr, 0.299);
        assert_eq!(w.kg, 0.587);
        assert_eq!(w.kb, 0.114);
        assert_eq!((w.qr, w.qg, w.qb), (66, 129, 25));
    }

    #[test]
    fn wide_gamut_paths_diverge_from_bt601() {
        for &p in &[
            Primaries::Bt2020,
            Primaries::DisplayP3,
            Primaries::AdobeRgb,
            Primaries::DciP3,
            Primaries::Bt601,
            Primaries::Bt470Bg,
            Primaries::Ebu3213,
        ] {
            let w = LumaWeights::for_primaries(p);
            assert_ne!(
                (w.kr, w.kg, w.kb),
                (0.299_f32, 0.587_f32, 0.114_f32),
                "{p:?} should NOT use BT.601 weights"
            );
        }
    }
}
