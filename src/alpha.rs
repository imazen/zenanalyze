//! Alpha-channel analysis — histogram bimodality + non-opaque fraction.
//!
//! Mirrors `zenwebp::encoder::analysis::classifier`'s alpha-histogram
//! shape detector: an alpha distribution with significant mass at both
//! ends (`alpha ∈ [0, 64)` AND `alpha ∈ [192, 256)`) is a strong
//! signal for text-on-transparent / sprites / synthetic-content
//! masks. Photo-class content typically has alpha = 255 everywhere or
//! a gradual roll-off, not bimodal.
//!
//! Independent of the RGB pipeline (RowStream drops alpha), so this
//! module reads the source [`PixelView`] or [`PlanarView`] alpha plane
//! directly, respecting `BitPacking` (`Full`, `Lsb`, `Msb`, `Shifted`)
//! and honoring `SampleClaims::all_opaque` in O(1).

use zenpixels::{
    AlphaMode, BitPacking, ChannelOrder, PixelView, PlanarView, PlaneRole, SampleType,
};

/// Output of an alpha scan. All fields are zero on inputs without a
/// straight-alpha channel (no alpha at all, or premultiplied alpha —
/// premul's alpha is already baked into the colour and the histogram
/// shape stops being meaningful).
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct AlphaStats {
    pub present: bool,
    pub used_fraction: f32,
    pub bimodal_score: f32,
}

/// Map a [`ChannelOrder`] with a straight-alpha slot to its channel index.
fn alpha_channel_index(order: ChannelOrder) -> Option<usize> {
    match order {
        ChannelOrder::GrayAlpha => Some(1),
        ChannelOrder::Rgba
        | ChannelOrder::Bgra
        | ChannelOrder::OklabA
        | ChannelOrder::XyzA
        | ChannelOrder::Perceptual4 => Some(3),
        ChannelOrder::Cmyka | ChannelOrder::CmykaInverted => Some(4),
        _ => None,
    }
}

/// Bit-for-bit IEEE 754 binary16 → binary32 conversion for F16 alpha samples.
#[inline(always)]
pub(crate) fn f16_to_f32(half: u16) -> f32 {
    let sign = ((half >> 15) & 0x1) as u32;
    let exp = ((half >> 10) & 0x1f) as u32;
    let mant = (half & 0x3ff) as u32;
    let bits = if exp == 0 {
        if mant == 0 {
            sign << 31
        } else {
            let mut m = mant;
            let mut e: i32 = -14;
            while (m & 0x400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x3ff;
            (sign << 31) | (((e + 127) as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        (sign << 31) | (0xff << 23) | (mant << 13)
    } else {
        (sign << 31) | (((exp + 127 - 15) & 0xff) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

/// Convert a single alpha sample to an 8-bit histogram bin `[0..=255]`,
/// respecting `SampleType` (`U8`, `U16`, `F16`, `F32`) and `BitPacking`.
#[inline(always)]
fn alpha_sample_to_u8(bytes: &[u8], sample: SampleType, packing: BitPacking) -> u8 {
    match sample {
        SampleType::U8 => {
            let v = bytes[0];
            match packing {
                BitPacking::Full | BitPacking::Msb { .. } => v,
                BitPacking::Lsb { bits } => {
                    let b = bits.get();
                    if b >= 8 {
                        v
                    } else {
                        let max = (1u32 << b) - 1;
                        ((u32::from(v).min(max) * 255 + max / 2) / max) as u8
                    }
                }
                BitPacking::Shifted { bits, shift } => {
                    let b = bits.get();
                    let shifted = v >> shift.get();
                    if b >= 8 {
                        shifted
                    } else {
                        let max = (1u32 << b) - 1;
                        ((u32::from(shifted).min(max) * 255 + max / 2) / max) as u8
                    }
                }
                _ => v,
            }
        }
        SampleType::U16 => {
            let v = u16::from_le_bytes([bytes[0], bytes[1]]);
            match packing {
                // Bit-identical to 0.2.0 (`pixel[a_off + 1] == (v >> 8) as u8`).
                BitPacking::Full | BitPacking::Msb { .. } => (v >> 8) as u8,
                BitPacking::Lsb { bits } => {
                    let b = bits.get();
                    if b >= 16 {
                        (v >> 8) as u8
                    } else {
                        let max = (1u32 << b) - 1;
                        ((u32::from(v).min(max) * 255 + max / 2) / max) as u8
                    }
                }
                BitPacking::Shifted { bits, shift } => {
                    let b = bits.get();
                    let shifted = v >> shift.get();
                    if b >= 16 {
                        (shifted >> 8) as u8
                    } else {
                        let max = (1u32 << b) - 1;
                        ((u32::from(shifted).min(max) * 255 + max / 2) / max) as u8
                    }
                }
                _ => (v >> 8) as u8,
            }
        }
        SampleType::F16 => {
            let raw = u16::from_le_bytes([bytes[0], bytes[1]]);
            let v = f16_to_f32(raw);
            (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
        }
        SampleType::F32 => {
            let v = f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
            (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
        }
        _ => 255,
    }
}

fn finalize_alpha_histogram(histogram: &[u32; 256], total: u32) -> AlphaStats {
    if total == 0 {
        return AlphaStats {
            present: true,
            ..AlphaStats::default()
        };
    }
    let total_f = total as f32;
    let low_quarter: u32 = histogram[..64].iter().sum();
    let high_quarter: u32 = histogram[192..].iter().sum();
    let fully_opaque: u32 = histogram[255];

    let low_frac = low_quarter as f32 / total_f;
    let high_frac = high_quarter as f32 / total_f;
    let used_fraction = 1.0 - (fully_opaque as f32 / total_f);
    let bimodal_score = low_frac.min(high_frac);

    AlphaStats {
        present: true,
        used_fraction,
        bimodal_score,
    }
}

/// Walk the source view's alpha channel into a 256-bin histogram and
/// derive `AlphaStats`. Stride-samples rows so total work stays within
/// `pixel_budget`.
///
/// Returns `AlphaStats::default()` (`present = false`) for inputs without
/// straight alpha. Short-circuits in O(1) when `attached_claims().all_opaque`.
pub(crate) fn scan_alpha(view: &PixelView<'_>, pixel_budget: usize) -> AlphaStats {
    let format = view.format();
    if format.color().alpha() != AlphaMode::Straight {
        return AlphaStats::default();
    }
    let layout = format.layout();
    let sample = layout.sample();
    if !matches!(
        sample,
        SampleType::U8 | SampleType::U16 | SampleType::F16 | SampleType::F32
    ) {
        return AlphaStats::default();
    }
    let Some(a_idx) = alpha_channel_index(layout.order()) else {
        return AlphaStats::default();
    };
    let width = view.width() as usize;
    let height = view.height() as usize;
    if width == 0 || height == 0 {
        return AlphaStats::default();
    }
    // O(1) SampleClaims short-circuit: caller verified every alpha sample is opaque.
    if view.attached_claims().all_opaque {
        return AlphaStats {
            present: true,
            used_fraction: 0.0,
            bimodal_score: 0.0,
        };
    }

    let ch_bytes = sample.byte_size();
    let bpp = layout.bytes_per_pixel();
    let a_off = a_idx * ch_bytes;
    let packing = layout.packing();

    let pixels_per_row = width.max(1);
    let target_rows = (pixel_budget / pixels_per_row).max(1).min(height);
    let row_step = (height / target_rows).max(1);

    let mut histogram = [0u32; 256];
    let mut total: u32 = 0;
    let mut y = 0usize;
    while y < height {
        let row = view.row(y as u32);
        let mut x = 0usize;
        while x < width {
            let off = x * bpp;
            if off + a_off + ch_bytes > row.len() {
                break;
            }
            let a = alpha_sample_to_u8(&row[off + a_off..off + a_off + ch_bytes], sample, packing);
            histogram[a as usize] += 1;
            total += 1;
            x += 1;
        }
        y += row_step;
    }

    finalize_alpha_histogram(&histogram, total)
}

/// Scan the [`PlaneRole::Alpha`] plane of a [`PlanarView`] for straight-alpha
/// histogram statistics, respecting `BitPacking` and `SampleClaims::all_opaque`.
pub(crate) fn scan_alpha_planar(planar: &PlanarView<'_>, pixel_budget: usize) -> AlphaStats {
    let Some(alpha_plane) = planar.plane_by_role(PlaneRole::Alpha) else {
        return AlphaStats::default();
    };
    if matches!(
        planar.effective_alpha(),
        Some(AlphaMode::Premultiplied | AlphaMode::Opaque | AlphaMode::Undefined | AlphaMode::None)
    ) {
        return AlphaStats::default();
    }
    let pf = alpha_plane.format();
    let sample = pf.sample();
    if !matches!(
        sample,
        SampleType::U8 | SampleType::U16 | SampleType::F16 | SampleType::F32
    ) {
        return AlphaStats::default();
    }
    let width = alpha_plane.width() as usize;
    let height = alpha_plane.height() as usize;
    if width == 0 || height == 0 {
        return AlphaStats::default();
    }
    if planar.attached_claims().all_opaque {
        return AlphaStats {
            present: true,
            used_fraction: 0.0,
            bimodal_score: 0.0,
        };
    }

    let ch_bytes = sample.byte_size();
    let packing = pf.packing();
    let pixels_per_row = width.max(1);
    let target_rows = (pixel_budget / pixels_per_row).max(1).min(height);
    let row_step = (height / target_rows).max(1);

    let mut histogram = [0u32; 256];
    let mut total: u32 = 0;
    let mut y = 0usize;
    while y < height {
        let row = alpha_plane.row(y as u32);
        let mut x = 0usize;
        while x < width {
            let off = x * ch_bytes;
            if off + ch_bytes > row.len() {
                break;
            }
            let a = alpha_sample_to_u8(&row[off..off + ch_bytes], sample, packing);
            histogram[a as usize] += 1;
            total += 1;
            x += 1;
        }
        y += row_step;
    }

    finalize_alpha_histogram(&histogram, total)
}

#[cfg(test)]
mod tests {
    use super::*;
    use zenpixels::{
        ColorSpace, PixelFormat, PlanarBuf, PlaneBuf, PlaneFormat, SampleClaims, SampleLayout,
    };

    #[test]
    fn lsb_10bit_opaque_alpha_reports_zero_used_fraction() {
        // 10-bit LSB opaque = 1023 (0x03FF). Previously `pixel[a_off+1]` read 3 -> transparent!
        let (w, h) = (16u32, 16u32);
        let mut raw = Vec::with_capacity((w * h * 4 * 2) as usize);
        for _ in 0..(w * h) {
            for v in [512u16, 512, 512, 1023] {
                raw.extend_from_slice(&v.to_le_bytes());
            }
        }
        let layout = SampleLayout::RGBA16
            .try_with_packing(BitPacking::lsb(10).unwrap())
            .unwrap();
        let fmt = PixelFormat::new(layout, ColorSpace::SRGB_ALPHA).unwrap();
        let view = PixelView::new(&raw, w, h, (w * 8) as usize, &fmt).unwrap();
        let stats = scan_alpha(&view, 100_000);
        assert!(stats.present);
        assert_eq!(stats.used_fraction, 0.0, "10-bit LSB 1023 must be opaque");
        assert_eq!(stats.bimodal_score, 0.0);
    }

    #[test]
    fn lsb_10bit_bimodal_alpha_scores_half() {
        let (w, h) = (16u32, 16u32);
        let mut raw = Vec::with_capacity((w * h * 4 * 2) as usize);
        for i in 0..(w * h) {
            let a = if i % 2 == 0 { 0u16 } else { 1023u16 };
            for v in [200u16, 300, 400, a] {
                raw.extend_from_slice(&v.to_le_bytes());
            }
        }
        let layout = SampleLayout::RGBA16
            .try_with_packing(BitPacking::lsb(10).unwrap())
            .unwrap();
        let fmt = PixelFormat::new(layout, ColorSpace::SRGB_ALPHA).unwrap();
        let view = PixelView::new(&raw, w, h, (w * 8) as usize, &fmt).unwrap();
        let stats = scan_alpha(&view, 100_000);
        assert!(stats.present);
        assert!((stats.used_fraction - 0.5).abs() < 1e-4);
        assert!((stats.bimodal_score - 0.5).abs() < 1e-4);
    }

    #[test]
    fn msb_and_shifted_10bit_opaque_alpha_work() {
        let (w, h) = (8u32, 8u32);
        // MSB 10-bit opaque = 1023 << 6 = 0xFFC0 -> high byte 255
        let mut raw_msb = Vec::new();
        for _ in 0..(w * h) {
            for v in [0u16, 0, 0, 1023u16 << 6] {
                raw_msb.extend_from_slice(&v.to_le_bytes());
            }
        }
        let msb_layout = SampleLayout::RGBA16
            .try_with_packing(BitPacking::msb(10).unwrap())
            .unwrap();
        let msb_fmt = PixelFormat::new(msb_layout, ColorSpace::SRGB_ALPHA).unwrap();
        let msb_view = PixelView::new(&raw_msb, w, h, (w * 8) as usize, &msb_fmt).unwrap();
        let s = scan_alpha(&msb_view, 100_000);
        assert!(s.present && s.used_fraction == 0.0);

        // Shifted 10-bit at shift=2: opaque = 1023 << 2
        let mut raw_sh = Vec::new();
        for _ in 0..(w * h) {
            for v in [0u16, 0, 0, 1023u16 << 2] {
                raw_sh.extend_from_slice(&v.to_le_bytes());
            }
        }
        let sh_layout = SampleLayout::RGBA16
            .try_with_packing(BitPacking::shifted(10, 2).unwrap())
            .unwrap();
        let sh_fmt = PixelFormat::new(sh_layout, ColorSpace::SRGB_ALPHA).unwrap();
        let sh_view = PixelView::new(&raw_sh, w, h, (w * 8) as usize, &sh_fmt).unwrap();
        let s = scan_alpha(&sh_view, 100_000);
        assert!(s.present && s.used_fraction == 0.0);
    }

    #[test]
    fn rgba_f16_and_bgra8_alpha_scan() {
        let (w, h) = (8u32, 8u32);
        // f16 1.0 = 0x3C00, 0.0 = 0x0000
        let mut f16_raw = Vec::new();
        for i in 0..(w * h) {
            let a = if i % 4 == 0 { 0x0000u16 } else { 0x3C00u16 };
            for v in [0x3800u16, 0x3800, 0x3800, a] {
                f16_raw.extend_from_slice(&v.to_le_bytes());
            }
        }
        let view = PixelView::new(
            &f16_raw,
            w,
            h,
            (w * 8) as usize,
            &zenpixels::formats::RGBAF16_LINEAR,
        )
        .unwrap();
        let s = scan_alpha(&view, 100_000);
        assert!(s.present);
        assert!((s.used_fraction - 0.25).abs() < 1e-4);
        assert!((s.bimodal_score - 0.25).abs() < 1e-4);

        // BGRA8 straight alpha
        let mut bgra = Vec::new();
        for i in 0..(w * h) {
            let a = if i < (w * h) / 2 { 0u8 } else { 255u8 };
            bgra.extend_from_slice(&[10, 20, 30, a]);
        }
        let view = PixelView::new(
            &bgra,
            w,
            h,
            (w * 4) as usize,
            &zenpixels::formats::BGRA8_SRGB,
        )
        .unwrap();
        let s = scan_alpha(&view, 100_000);
        assert!(s.present);
        assert!((s.used_fraction - 0.5).abs() < 1e-4);
        assert!((s.bimodal_score - 0.5).abs() < 1e-4);
    }

    #[test]
    fn sample_claims_all_opaque_short_circuits_alpha_scan() {
        let (w, h) = (8u32, 8u32);
        // Even if raw bytes had 0, the caller-asserted all_opaque claim short-circuits.
        let raw = vec![0u8; (w * h * 4) as usize];
        let view = PixelView::new(
            &raw,
            w,
            h,
            (w * 4) as usize,
            &zenpixels::formats::RGBA8_SRGB,
        )
        .unwrap()
        .with_assumed_claims(SampleClaims::NONE.with_all_opaque(true));
        let s = scan_alpha(&view, 100_000);
        assert!(s.present);
        assert_eq!(s.used_fraction, 0.0);
        assert_eq!(s.bimodal_score, 0.0);
    }

    #[test]
    fn planar_alpha_plane_10bit_lsb_and_claims() {
        let (w, h) = (16u32, 16u32);
        let y = PlaneBuf::new(
            w,
            h,
            PlaneFormat::new(PlaneRole::Y, SampleType::U16)
                .try_with_packing(BitPacking::lsb(10).unwrap())
                .unwrap(),
        )
        .unwrap();
        let mut a_samples = Vec::with_capacity((w * h) as usize);
        for i in 0..(w * h) {
            a_samples.push(if i % 2 == 0 { 0u16 } else { 1023u16 });
        }
        let a_fmt = PlaneFormat::new(PlaneRole::Alpha, SampleType::U16)
            .try_with_packing(BitPacking::lsb(10).unwrap())
            .unwrap();
        let a = PlaneBuf::from_samples(a_samples, w, h, a_fmt).unwrap();
        let p = PlanarBuf::new(w, h, vec![y, a])
            .unwrap()
            .with_alpha_override(AlphaMode::Straight);
        let s = scan_alpha_planar(&p.as_view(), 100_000);
        assert!(s.present);
        assert!((s.used_fraction - 0.5).abs() < 1e-4);
        assert!((s.bimodal_score - 0.5).abs() < 1e-4);

        let v_claimed = p
            .as_view()
            .with_assumed_claims(SampleClaims::NONE.with_all_opaque(true));
        let s2 = scan_alpha_planar(&v_claimed, 100_000);
        assert!(s2.present && s2.used_fraction == 0.0 && s2.bimodal_score == 0.0);
    }
}
