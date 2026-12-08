//! Dimension features — pure format/layout math, no per-pixel work.
//!
//! Computes the dimension features from `(width, height, format)` or
//! `PlanarView`: `PixelCount`, `LogPixels`, `MinDim`, `MaxDim`, `BitmapBytes`,
//! `AspectMinOverMax`, `LogAspectAbs`, `BlockMisalignment{8,32}`,
//! `LogPaddedPixels{8,16,32}`, `ChannelCount`. See issue #42.
//!
//! All cheap enough that we always populate the `RawAnalysis` fields
//! unconditionally — the `into_results` filter then drops any features
//! the caller didn't request. The cost is a handful of integer ops
//! plus one `ln`; under 10 ns per call on a 7950X.

use zenpixels::{PixelFormat, PlanarView};

use crate::feature::RawAnalysis;

/// Populate the dimension fields on `raw` for a packed [`PixelFormat`].
pub(crate) fn populate_dimensions(
    raw: &mut RawAnalysis,
    width: u32,
    height: u32,
    format: &PixelFormat,
) {
    let layout = format.layout();
    let channels = layout.channels() as u32;
    let bpp = layout.bytes_per_pixel() as u64;
    let pixels_u64 = (width as u64) * (height as u64);
    let bitmap_bytes = pixels_u64.saturating_mul(bpp);
    populate_dimensions_common(raw, width, height, channels, bitmap_bytes);
}

/// Populate the dimension fields on `raw` for a [`PlanarView`].
///
/// `channel_count` is the total logical component count across planes
/// (e.g. I420 / NV12 = 3, YUVA420 = 4, Y400 = 1).
/// `bitmap_bytes` sums `(plane.width * plane.height * components * sample_bytes)`
/// across all planes (e.g. I420 8-bit = `W*H + 2*(ceil(W/2)*ceil(H/2))`).
pub(crate) fn populate_dimensions_planar(raw: &mut RawAnalysis, planar: &PlanarView<'_>) {
    let mut channels = 0u32;
    let mut bitmap_bytes = 0u64;
    for plane in planar.planes() {
        let pf = plane.format();
        let comps = u64::from(pf.components());
        channels = channels.saturating_add(u32::from(pf.components()));
        let plane_bytes = (plane.width() as u64)
            .saturating_mul(plane.height() as u64)
            .saturating_mul(comps)
            .saturating_mul(pf.sample().byte_size() as u64);
        bitmap_bytes = bitmap_bytes.saturating_add(plane_bytes);
    }
    populate_dimensions_common(raw, planar.width(), planar.height(), channels, bitmap_bytes);
}

fn populate_dimensions_common(
    raw: &mut RawAnalysis,
    width: u32,
    height: u32,
    channel_count: u32,
    bitmap_bytes: u64,
) {
    let w64 = width as u64;
    let h64 = height as u64;
    let pixels_u64 = w64 * h64;

    raw.pixel_count = pixels_u64.min(u32::MAX as u64) as u32;
    raw.log_pixels = if pixels_u64 == 0 {
        0.0
    } else {
        (pixels_u64 as f64).ln() as f32
    };
    raw.min_dim = width.min(height);
    raw.max_dim = width.max(height);
    raw.channel_count = channel_count;
    raw.bitmap_bytes = bitmap_bytes as f32;

    let (mn, mx) = if width <= height {
        (width as f32, height as f32)
    } else {
        (height as f32, width as f32)
    };
    raw.aspect_min_over_max = if mx == 0.0 { 0.0 } else { mn / mx };
    raw.log_aspect_abs = if mn == 0.0 || mx == 0.0 {
        0.0
    } else {
        (mx / mn).ln()
    };

    raw.block_misalignment_8 = block_misalignment(width, height, 8);
    raw.block_misalignment_32 = block_misalignment(width, height, 32);

    raw.log_padded_pixels_8 = log_padded_pixels(width, height, 8);
    raw.log_padded_pixels_16 = log_padded_pixels(width, height, 16);
    raw.log_padded_pixels_32 = log_padded_pixels(width, height, 32);
}

/// `ln(padded_w * padded_h)` where each dim is rounded up to a
/// multiple of `block`. Returns 0 for degenerate inputs.
fn log_padded_pixels(width: u32, height: u32, block: u32) -> f32 {
    if width == 0 || height == 0 || block == 0 {
        return 0.0;
    }
    let pad_w = (block - width % block) % block;
    let pad_h = (block - height % block) % block;
    let padded_w = (width + pad_w) as u64;
    let padded_h = (height + pad_h) as u64;
    let padded = padded_w * padded_h;
    if padded == 0 {
        0.0
    } else {
        (padded as f64).ln() as f32
    }
}

/// Returns `padded(N) / (w * h) - 1.0` — the fraction of *padding*
/// pixels needed to round up to a complete N×N grid. `0.0` if both
/// dims are exact multiples of N.
fn block_misalignment(width: u32, height: u32, block: u32) -> f32 {
    if width == 0 || height == 0 || block == 0 {
        return 0.0;
    }
    let pad_w = (block - width % block) % block;
    let pad_h = (block - height % block) % block;
    let padded_w = (width + pad_w) as u64;
    let padded_h = (height + pad_h) as u64;
    let pixels = (width as u64) * (height as u64);
    let padded = padded_w * padded_h;
    if pixels == 0 {
        0.0
    } else {
        (padded as f64 / pixels as f64 - 1.0) as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use zenpixels::{PixelFormat, PlanarBuf, PlaneBuf, PlaneFormat, PlaneRole, SampleType};

    fn rgb8() -> PixelFormat {
        PixelFormat::RGB8_SRGB
    }

    #[test]
    fn aligned_square_has_zero_misalignment() {
        let mut raw = RawAnalysis::default();
        populate_dimensions(&mut raw, 256, 256, &rgb8());
        assert_eq!(raw.pixel_count, 65_536);
        assert_eq!(raw.min_dim, 256);
        assert_eq!(raw.max_dim, 256);
        assert!((raw.aspect_min_over_max - 1.0).abs() < 1e-6);
        assert!(raw.log_aspect_abs.abs() < 1e-6);
        assert_eq!(raw.block_misalignment_8, 0.0);
        assert_eq!(raw.block_misalignment_32, 0.0);
    }

    #[test]
    fn off_by_one_257_square_loses_about_5_percent_at_8() {
        let mut raw = RawAnalysis::default();
        populate_dimensions(&mut raw, 257, 257, &rgb8());
        assert!(
            (raw.block_misalignment_8 - 0.0552).abs() < 1e-3,
            "got {}",
            raw.block_misalignment_8
        );
    }

    #[test]
    fn extreme_strip_pegs_aspect_signals() {
        let mut raw = RawAnalysis::default();
        populate_dimensions(&mut raw, 1024, 1, &rgb8());
        assert_eq!(raw.min_dim, 1);
        assert_eq!(raw.max_dim, 1024);
        assert!((raw.aspect_min_over_max - 1.0 / 1024.0).abs() < 1e-6);
        assert!((raw.log_aspect_abs - 6.931_472).abs() < 1e-3);
    }

    #[test]
    fn portrait_and_landscape_have_same_log_aspect_abs() {
        let mut a = RawAnalysis::default();
        let mut b = RawAnalysis::default();
        populate_dimensions(&mut a, 800, 600, &rgb8());
        populate_dimensions(&mut b, 600, 800, &rgb8());
        assert!((a.log_aspect_abs - b.log_aspect_abs).abs() < 1e-6);
        assert!((a.aspect_min_over_max - b.aspect_min_over_max).abs() < 1e-6);
    }

    #[test]
    fn log_pixels_matches_expected() {
        let mut raw = RawAnalysis::default();
        populate_dimensions(&mut raw, 1024, 1024, &rgb8());
        assert!((raw.log_pixels - 13.863).abs() < 1e-2);
    }

    #[test]
    fn log_padded_pixels_aligned_matches_log_pixels() {
        let mut raw = RawAnalysis::default();
        populate_dimensions(&mut raw, 256, 256, &rgb8());
        assert!((raw.log_padded_pixels_8 - raw.log_pixels).abs() < 1e-5);
        assert!((raw.log_padded_pixels_16 - raw.log_pixels).abs() < 1e-5);
        assert!((raw.log_padded_pixels_32 - raw.log_pixels).abs() < 1e-5);
    }

    #[test]
    fn log_padded_pixels_off_by_one_pads_up() {
        let mut raw = RawAnalysis::default();
        populate_dimensions(&mut raw, 257, 257, &rgb8());
        let expect_8 = ((264u64 * 264u64) as f64).ln() as f32;
        let expect_16 = ((272u64 * 272u64) as f64).ln() as f32;
        let expect_32 = ((288u64 * 288u64) as f64).ln() as f32;
        assert!((raw.log_padded_pixels_8 - expect_8).abs() < 1e-5);
        assert!((raw.log_padded_pixels_16 - expect_16).abs() < 1e-5);
        assert!((raw.log_padded_pixels_32 - expect_32).abs() < 1e-5);
    }

    #[test]
    fn bitmap_bytes_includes_channels_and_byte_depth() {
        let mut raw = RawAnalysis::default();
        populate_dimensions(&mut raw, 100, 100, &PixelFormat::RGB8_SRGB);
        assert_eq!(raw.bitmap_bytes, (100 * 100 * 3) as f32);
        assert_eq!(raw.channel_count, 3);

        let mut raw = RawAnalysis::default();
        populate_dimensions(&mut raw, 100, 100, &PixelFormat::RGBA16_SRGB);
        assert_eq!(raw.bitmap_bytes, (100 * 100 * 4 * 2) as f32);
        assert_eq!(raw.channel_count, 4);

        let mut raw = RawAnalysis::default();
        populate_dimensions(&mut raw, 100, 100, &PixelFormat::RGBAF32_LINEAR);
        assert_eq!(raw.bitmap_bytes, (100 * 100 * 4 * 4) as f32);
        assert_eq!(raw.channel_count, 4);
    }

    #[test]
    fn planar_dimensions_count_logical_channels_and_summed_plane_bytes() {
        let (w, h) = (101u32, 99u32);
        let cw = w.div_ceil(2);
        let ch = h.div_ceil(2);
        let y = PlaneBuf::new(w, h, PlaneFormat::new(PlaneRole::Y, SampleType::U8)).unwrap();
        let cb = PlaneBuf::new(
            cw,
            ch,
            PlaneFormat::new(PlaneRole::Cb, SampleType::U8).with_subsampling_420(),
        )
        .unwrap();
        let cr = PlaneBuf::new(
            cw,
            ch,
            PlaneFormat::new(PlaneRole::Cr, SampleType::U8).with_subsampling_420(),
        )
        .unwrap();
        let p = PlanarBuf::new(w, h, vec![y, cb, cr]).unwrap();
        let mut raw = RawAnalysis::default();
        populate_dimensions_planar(&mut raw, &p.as_view());
        assert_eq!(raw.channel_count, 3);
        let expect_bytes = (w * h + 2 * cw * ch) as f32;
        assert_eq!(raw.bitmap_bytes, expect_bytes);

        // YUVA420 = 4 channels
        let y = PlaneBuf::new(w, h, PlaneFormat::new(PlaneRole::Y, SampleType::U8)).unwrap();
        let cb = PlaneBuf::new(
            cw,
            ch,
            PlaneFormat::new(PlaneRole::Cb, SampleType::U8).with_subsampling_420(),
        )
        .unwrap();
        let cr = PlaneBuf::new(
            cw,
            ch,
            PlaneFormat::new(PlaneRole::Cr, SampleType::U8).with_subsampling_420(),
        )
        .unwrap();
        let a = PlaneBuf::new(w, h, PlaneFormat::new(PlaneRole::Alpha, SampleType::U8)).unwrap();
        let pa = PlanarBuf::new(w, h, vec![y, cb, cr, a]).unwrap();
        let mut raw = RawAnalysis::default();
        populate_dimensions_planar(&mut raw, &pa.as_view());
        assert_eq!(raw.channel_count, 4);
        assert_eq!(raw.bitmap_bytes, (2 * w * h + 2 * cw * ch) as f32);
    }

    #[test]
    fn block_misalignment_strict_strip() {
        let mut raw = RawAnalysis::default();
        populate_dimensions(&mut raw, 1000, 1, &rgb8());
        assert!((raw.block_misalignment_8 - 7.0).abs() < 1e-3);
    }

    #[test]
    fn zero_dim_inputs_are_safe() {
        let mut raw = RawAnalysis::default();
        populate_dimensions(&mut raw, 0, 100, &rgb8());
        assert_eq!(raw.pixel_count, 0);
        assert_eq!(raw.log_pixels, 0.0);
        assert_eq!(raw.bitmap_bytes, 0.0);
        assert_eq!(raw.block_misalignment_8, 0.0);
        assert_eq!(raw.aspect_min_over_max, 0.0);
        assert_eq!(raw.log_aspect_abs, 0.0);
        assert_eq!(raw.log_padded_pixels_8, 0.0);
    }
}
