//! On-demand RGB8 / RGBF32 row source for the analyzer.
//!
//! The analyzer never materializes a full RGB8 buffer for non-RGB8 or planar
//! inputs. Each tier asks for one (or a few) rows at a time; a [`RowStream`]
//! either:
//! - borrows rows directly out of an interleaved `RGB8` [`PixelView`]
//!   (zero-copy, zero scratch allocation),
//! - runs a zero-`RowPlan` SIMD fast path (`RGBA8`/`BGRA8`/`BGR8`/`Gray8`/`GrayA8`)
//!   for full-range non-HDR `U8` inputs,
//! - converts row-by-row through `zenpixels-convert::RowPlan` (with full SIMD
//!   `Accelerators::ALL`) or `HdrAnalysisConverter` / `LinearAnalysisConverter`, or
//! - streams seam-free haloed bands (`BAND_ROWS = 16` rounded up to `max_vy`)
//!   from a [`PlanarView`] with zero full-frame allocation and 0-bit parity
//!   against full-frame `reconstruct_to_buf`.

use core::ops::Range;

use archmage::autoversion;
use linear_srgb::precise::linear_to_srgb_extended;
use zenpixels::{
    AlphaMode, ChannelOrder, ChromaSiting, ColorSpace, PixelFormat, PixelView, PixelViewMut,
    PlanarView, PlaneRole, Primaries, SampleLayout, SampleType, SignalRange, Transfer,
};
use zenpixels_convert::{
    Accelerators, ConvertPolicy, PlanarReconstructionOptions, RowPlan, reconstruct_planar_into,
};

use crate::hdr_compat::{HdrAnalysisConverter, LinearAnalysisConverter};
use crate::luma::LumaWeights;

const PQ_PEAK_NITS: f32 = 10000.0;
const DEFAULT_DIFFUSE_WHITE_NITS: f32 = 203.0;
const BAND_ROWS_TARGET: u32 = 16;

/// Canonical planar reconstruction options shared by `RowStream` and
/// `tier_depth::scan_depth_planar`: siting-exact separable bilinear upsampling,
/// falling back to `ChromaSiting::Left` when a subsampled source declares
/// `ChromaSiting::Unknown`.
#[inline]
pub(crate) const fn planar_recon_options() -> PlanarReconstructionOptions {
    PlanarReconstructionOptions::bilinear().with_unknown_siting_fallback(ChromaSiting::Left)
}

/// Diffuse-white exposure anchor for the normalized-linear path.
fn anchor_scale_for_color(color: &ColorSpace) -> f32 {
    if color.transfer() != Some(Transfer::Pq) {
        return 1.0;
    }
    let nits = color
        .diffuse_white()
        .map(|d| d.nits())
        .unwrap_or(DEFAULT_DIFFUSE_WHITE_NITS);
    PQ_PEAK_NITS / nits.max(1.0)
}

/// Quantize one RGBF32_LINEAR row (native-endian f32 bytes, 12 B/px) to
/// display-range RGB8.
#[inline]
fn normalize_linear_row(lin_bytes: &[u8], scale: f32, clip: bool, dst: &mut [u8]) {
    let cap = if clip { 1.0 } else { f32::INFINITY };
    for (px, out) in lin_bytes.chunks_exact(12).zip(dst.chunks_exact_mut(3)) {
        let r = f32::from_ne_bytes([px[0], px[1], px[2], px[3]]);
        let g = f32::from_ne_bytes([px[4], px[5], px[6], px[7]]);
        let b = f32::from_ne_bytes([px[8], px[9], px[10], px[11]]);
        out[0] = (linear_to_srgb_extended((r * scale).min(cap)) * 255.0).clamp(0.0, 255.0) as u8;
        out[1] = (linear_to_srgb_extended((g * scale).min(cap)) * 255.0).clamp(0.0, 255.0) as u8;
        out[2] = (linear_to_srgb_extended((b * scale).min(cap)) * 255.0).clamp(0.0, 255.0) as u8;
    }
}

/// Decode + diffuse-white-anchor one `RGBF32_LINEAR` row to **unclamped**
/// display-scaled f32 (`> 255.0` survives for HDR super-white).
#[inline]
fn normalize_linear_row_f32(lin_bytes: &[u8], scale: f32, clip: bool, dst: &mut [f32]) {
    let cap = if clip { 1.0 } else { f32::INFINITY };
    for (px, out) in lin_bytes.chunks_exact(12).zip(dst.chunks_exact_mut(3)) {
        let r = f32::from_ne_bytes([px[0], px[1], px[2], px[3]]);
        let g = f32::from_ne_bytes([px[4], px[5], px[6], px[7]]);
        let b = f32::from_ne_bytes([px[8], px[9], px[10], px[11]]);
        out[0] = linear_to_srgb_extended((r * scale).min(cap)) * 255.0;
        out[1] = linear_to_srgb_extended((g * scale).min(cap)) * 255.0;
        out[2] = linear_to_srgb_extended((b * scale).min(cap)) * 255.0;
    }
}

/// Zero-`RowPlan` SIMD fast paths for full-range, non-HDR, `BitPacking::Full` `U8` layouts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Fast8Kind {
    Rgba,
    Bgra,
    Bgr,
    Gray,
    GrayAlpha,
}

/// How a reconstructed planar band is turned into RGB8 (or RGBF32_LINEAR).
enum PlanarPost {
    /// `recon_buf` is already packed `RGB8` — zero extra copy/convert!
    DirectRgb8,
    /// `recon_buf` is packed `RGBA8` — strip alpha via `garb::bytes::rgba_to_rgb`.
    StripRgba8,
    /// `recon_buf` is `RGBF32` / `RGBAF32` HDR -> `HdrAnalysisConverter` -> `rgb8_band`.
    Hdr(Box<HdrAnalysisConverter>),
    /// `recon_buf` is `RGBF32` / `RGBAF32` -> `LinearAnalysisConverter` -> `lin_band`.
    Linear {
        converter: Box<LinearAnalysisConverter>,
        scale: f32,
        clip: bool,
    },
}

/// Reusable haloed band cache for [`PlanarView`] streaming.
struct PlanarBandCache<'a> {
    planar: &'a PlanarView<'a>,
    band_rows: u32,
    halo: u32,
    cached_y0: u32,
    cached_y1: u32,
    cached_sub_y0: u32,
    options: PlanarReconstructionOptions,
    recon_format: PixelFormat,
    recon_stride: usize,
    recon_buf: Vec<u8>,
    /// Interior `band_rows * width * 3` RGB8 buffer (used for `StripRgba8` and `Hdr`;
    /// empty for `DirectRgb8` and `Linear`).
    rgb8_band: Vec<u8>,
    /// Interior `band_rows * width * 12` RGBF32_LINEAR buffer (used for `Linear` only).
    lin_band: Vec<u8>,
    post: PlanarPost,
}

impl<'a> PlanarBandCache<'a> {
    fn new(planar: &'a PlanarView<'a>, linear_light: bool, clip: bool) -> Result<Self, String> {
        let width = planar.width();
        let width_usize = width as usize;
        let has_alpha = planar.plane_by_role(PlaneRole::Alpha).is_some();
        let default_color = ColorSpace::SRGB;
        let color = planar.color().unwrap_or(&default_color);
        let tf = color.transfer().unwrap_or(Transfer::Unknown);
        let is_hdr = matches!(tf, Transfer::Pq | Transfer::Hlg(_));

        let use_f32_recon = linear_light || is_hdr;
        let recon_layout = match (use_f32_recon, has_alpha) {
            (true, true) => SampleLayout::RGBAF32,
            (true, false) => SampleLayout::RGBF32,
            (false, true) => SampleLayout::RGBA8,
            (false, false) => SampleLayout::RGB8,
        };
        let recon_format = derive_planar_recon_format(planar, recon_layout)?;
        let recon_bpp = recon_layout.bytes_per_pixel();
        let recon_stride = width_usize
            .checked_mul(recon_bpp)
            .ok_or_else(|| "planar band row stride overflow".to_string())?;

        let max_vy = planar
            .planes()
            .iter()
            .map(|p| u32::from(p.format().subsampling_divisors().1))
            .max()
            .unwrap_or(1)
            .max(1);
        let halo = if max_vy > 1 { max_vy } else { 0 };
        let band_rows = BAND_ROWS_TARGET.div_ceil(max_vy) * max_vy;

        let max_sub_rows = (band_rows + 2 * halo) as usize;
        let recon_bytes = max_sub_rows
            .checked_mul(recon_stride)
            .ok_or_else(|| "planar band buffer size overflow".to_string())?;
        let mut recon_buf = Vec::new();
        recon_buf
            .try_reserve_exact(recon_bytes)
            .map_err(|e| format!("planar band allocation failed: {e}"))?;
        recon_buf.resize(recon_bytes, 0);

        let options = planar_recon_options();

        let (post, rgb8_band, lin_band) = if linear_light {
            let scale = anchor_scale_for_color(color);
            let converter = Box::new(LinearAnalysisConverter::new(&recon_format, width)?);
            let lin_bytes = (band_rows as usize)
                .checked_mul(width_usize)
                .and_then(|n| n.checked_mul(12))
                .ok_or_else(|| "planar linear band overflow".to_string())?;
            let mut lb = Vec::new();
            lb.try_reserve_exact(lin_bytes)
                .map_err(|e| format!("planar linear band allocation failed: {e}"))?;
            lb.resize(lin_bytes, 0);
            (
                PlanarPost::Linear {
                    converter,
                    scale,
                    clip,
                },
                Vec::new(),
                lb,
            )
        } else if is_hdr {
            let converter = Box::new(HdrAnalysisConverter::new(&recon_format, width)?);
            let rgb_bytes = (band_rows as usize)
                .checked_mul(width_usize)
                .and_then(|n| n.checked_mul(3))
                .ok_or_else(|| "planar rgb8 band overflow".to_string())?;
            let mut rb = Vec::new();
            rb.try_reserve_exact(rgb_bytes)
                .map_err(|e| format!("planar rgb8 band allocation failed: {e}"))?;
            rb.resize(rgb_bytes, 0);
            (PlanarPost::Hdr(converter), rb, Vec::new())
        } else if has_alpha {
            let rgb_bytes = (band_rows as usize)
                .checked_mul(width_usize)
                .and_then(|n| n.checked_mul(3))
                .ok_or_else(|| "planar rgb8 band overflow".to_string())?;
            let mut rb = Vec::new();
            rb.try_reserve_exact(rgb_bytes)
                .map_err(|e| format!("planar rgb8 band allocation failed: {e}"))?;
            rb.resize(rgb_bytes, 0);
            (PlanarPost::StripRgba8, rb, Vec::new())
        } else {
            (PlanarPost::DirectRgb8, Vec::new(), Vec::new())
        };

        // Validate the planar view up front on a 1-row slice so unsupported
        // layouts / missing color tags fail cleanly at `RowStream::from_planar`
        // instead of panicking on the first `borrow_row` call.
        if planar.width() > 0 && planar.height() > 0 {
            let probe_h = (1 + halo).min(planar.height());
            let probe_sub = planar
                .sub_rows(0, probe_h)
                .map_err(|e| format!("planar sub_rows validation failed: {e:?}"))?;
            let need = (probe_h as usize) * recon_stride;
            let mut probe_dst = PixelViewMut::new(
                &mut recon_buf[..need],
                width,
                probe_h,
                recon_stride,
                &recon_format,
            )
            .map_err(|e| format!("planar destination view creation failed: {e:?}"))?;
            reconstruct_planar_into(&probe_sub, &mut probe_dst, &options)
                .map_err(|e| format!("planar reconstruction failed: {e:?}"))?;
        }

        Ok(Self {
            planar,
            band_rows,
            halo,
            cached_y0: 0,
            cached_y1: 0,
            cached_sub_y0: 0,
            options,
            recon_format,
            recon_stride,
            recon_buf,
            rgb8_band,
            lin_band,
            post,
        })
    }

    /// Ensure the band covering luma row `y` is materialized in cache.
    fn ensure_band(&mut self, y: u32) {
        if y >= self.cached_y0 && y < self.cached_y1 {
            return;
        }
        let width = self.planar.width();
        let height = self.planar.height();
        let unit = self.halo.max(1);
        let b0 = (y / unit) * unit;
        // Adaptive band height: sequential continuations (`b0 == self.cached_y1`
        // after an active band) reconstruct a full `band_rows` (16-row) band to
        // amortize the vertical chroma halo, while strided / random-access jumps
        // (Tier 1 sparse stripes, Palette, Tier 3 DCT blocks) reconstruct only
        // `unit` (`max_vy`, 1-2 rows) so unused rows are never reconstructed.
        let sequential = self.cached_y1 > self.cached_y0 && b0 == self.cached_y1;
        let span = if sequential { self.band_rows } else { unit };
        let b1 = (b0 + span).min(height);
        let sub_y0 = b0.saturating_sub(self.halo);
        let sub_y1 = (b1 + self.halo).min(height);
        let sub_h = sub_y1 - sub_y0;

        let sub_view = self
            .planar
            .sub_rows(sub_y0, sub_h)
            .expect("valid planar band sub_rows");
        let need = (sub_h as usize) * self.recon_stride;
        let mut dst_mut = PixelViewMut::new(
            &mut self.recon_buf[..need],
            width,
            sub_h,
            self.recon_stride,
            &self.recon_format,
        )
        .expect("valid planar band dst");
        reconstruct_planar_into(&sub_view, &mut dst_mut, &self.options)
            .expect("planar band reconstruction");

        let interior_start = (b0 - sub_y0) as usize;
        let interior_rows = (b1 - b0) as usize;
        let rgb_row_len = (width as usize) * 3;
        let lin_row_len = (width as usize) * 12;

        match &mut self.post {
            PlanarPost::DirectRgb8 => {}
            PlanarPost::StripRgba8 => {
                let rgba_len = (width as usize) * 4;
                for i in 0..interior_rows {
                    let src_off = (interior_start + i) * self.recon_stride;
                    let dst_off = i * rgb_row_len;
                    garb::bytes::rgba_to_rgb(
                        &self.recon_buf[src_off..src_off + rgba_len],
                        &mut self.rgb8_band[dst_off..dst_off + rgb_row_len],
                    )
                    .unwrap();
                }
            }
            PlanarPost::Hdr(converter) => {
                for i in 0..interior_rows {
                    let src_off = (interior_start + i) * self.recon_stride;
                    let dst_off = i * rgb_row_len;
                    converter.convert_row(
                        &self.recon_buf[src_off..src_off + self.recon_stride],
                        &mut self.rgb8_band[dst_off..dst_off + rgb_row_len],
                        width,
                    );
                }
            }
            PlanarPost::Linear { converter, .. } => {
                for i in 0..interior_rows {
                    let src_off = (interior_start + i) * self.recon_stride;
                    let dst_off = i * lin_row_len;
                    converter.convert_row(
                        &self.recon_buf[src_off..src_off + self.recon_stride],
                        &mut self.lin_band[dst_off..dst_off + lin_row_len],
                        width,
                    );
                }
            }
        }

        self.cached_y0 = b0;
        self.cached_y1 = b1;
        self.cached_sub_y0 = sub_y0;
    }

    fn fetch_rgb8(&mut self, y: u32, dst: &mut [u8]) {
        self.ensure_band(y);
        let row_len = (self.planar.width() as usize) * 3;
        match &self.post {
            PlanarPost::DirectRgb8 => {
                let off = ((y - self.cached_sub_y0) as usize) * self.recon_stride;
                dst[..row_len].copy_from_slice(&self.recon_buf[off..off + row_len]);
            }
            PlanarPost::StripRgba8 | PlanarPost::Hdr(_) => {
                let off = ((y - self.cached_y0) as usize) * row_len;
                dst[..row_len].copy_from_slice(&self.rgb8_band[off..off + row_len]);
            }
            PlanarPost::Linear { scale, clip, .. } => {
                let lin_len = (self.planar.width() as usize) * 12;
                let off = ((y - self.cached_y0) as usize) * lin_len;
                normalize_linear_row(
                    &self.lin_band[off..off + lin_len],
                    *scale,
                    *clip,
                    &mut dst[..row_len],
                );
            }
        }
    }

    fn fetch_f32(&mut self, y: u32, dst: &mut [f32]) {
        self.ensure_band(y);
        let row_len = (self.planar.width() as usize) * 3;
        match &self.post {
            PlanarPost::DirectRgb8 => {
                let off = ((y - self.cached_sub_y0) as usize) * self.recon_stride;
                for (d, &b) in dst[..row_len]
                    .iter_mut()
                    .zip(&self.recon_buf[off..off + row_len])
                {
                    *d = b as f32;
                }
            }
            PlanarPost::StripRgba8 | PlanarPost::Hdr(_) => {
                let off = ((y - self.cached_y0) as usize) * row_len;
                for (d, &b) in dst[..row_len]
                    .iter_mut()
                    .zip(&self.rgb8_band[off..off + row_len])
                {
                    *d = b as f32;
                }
            }
            PlanarPost::Linear { scale, clip, .. } => {
                let lin_len = (self.planar.width() as usize) * 12;
                let off = ((y - self.cached_y0) as usize) * lin_len;
                normalize_linear_row_f32(
                    &self.lin_band[off..off + lin_len],
                    *scale,
                    *clip,
                    &mut dst[..row_len],
                );
            }
        }
    }

    fn borrow_rgb8<'b>(&'b mut self, y: u32, scratch: &'b mut [u8]) -> &'b [u8] {
        self.ensure_band(y);
        let row_len = (self.planar.width() as usize) * 3;
        match &self.post {
            PlanarPost::DirectRgb8 => {
                let off = ((y - self.cached_sub_y0) as usize) * self.recon_stride;
                &self.recon_buf[off..off + row_len]
            }
            PlanarPost::StripRgba8 | PlanarPost::Hdr(_) => {
                let off = ((y - self.cached_y0) as usize) * row_len;
                &self.rgb8_band[off..off + row_len]
            }
            PlanarPost::Linear { scale, clip, .. } => {
                let lin_len = (self.planar.width() as usize) * 12;
                let off = ((y - self.cached_y0) as usize) * lin_len;
                normalize_linear_row(
                    &self.lin_band[off..off + lin_len],
                    *scale,
                    *clip,
                    &mut scratch[..row_len],
                );
                &scratch[..row_len]
            }
        }
    }
}

/// Derive the full-range destination [`PixelFormat`] that `reconstruct_planar_into`
/// expects for `planar` reconstructed into `dst_layout`.
pub(crate) fn derive_planar_recon_format(
    planar: &PlanarView<'_>,
    dst_layout: SampleLayout,
) -> Result<PixelFormat, String> {
    let has_alpha = planar.plane_by_role(PlaneRole::Alpha).is_some();
    let dst_alpha = if dst_layout.order().has_padding_slot() {
        AlphaMode::Undefined
    } else if dst_layout.order().has_alpha_slot() {
        if has_alpha {
            match planar.effective_alpha() {
                Some(AlphaMode::Premultiplied) => AlphaMode::Premultiplied,
                Some(AlphaMode::Opaque) => AlphaMode::Opaque,
                _ => AlphaMode::Straight,
            }
        } else {
            AlphaMode::Opaque
        }
    } else {
        AlphaMode::None
    };

    let color = planar.color().ok_or_else(|| {
        "PlanarView has no attached ColorSpace (call with_color before analyzing)".to_string()
    })?;
    let is_gray_dst = dst_layout.order().is_gray_family();

    let dst_color = match color {
        ColorSpace::Gray {
            transfer,
            diffuse_white,
            ..
        } if is_gray_dst => ColorSpace::Gray {
            transfer: *transfer,
            range: SignalRange::Full,
            alpha: dst_alpha,
            diffuse_white: *diffuse_white,
        },
        ColorSpace::Gray {
            transfer,
            diffuse_white,
            ..
        } => ColorSpace::Rgb {
            primaries: Primaries::Bt709,
            transfer: *transfer,
            range: SignalRange::Full,
            alpha: dst_alpha,
            diffuse_white: *diffuse_white,
        },
        ColorSpace::Rgb {
            primaries,
            transfer,
            diffuse_white,
            ..
        } => ColorSpace::Rgb {
            primaries: *primaries,
            transfer: *transfer,
            range: SignalRange::Full,
            alpha: dst_alpha,
            diffuse_white: *diffuse_white,
        },
        ColorSpace::RgbCustom {
            primaries,
            transfer,
            diffuse_white,
            ..
        } => ColorSpace::rgb_custom(
            **primaries,
            *transfer,
            SignalRange::Full,
            dst_alpha,
            *diffuse_white,
        ),
        other => {
            return Err(format!(
                "Unsupported PlanarView ColorSpace for analysis: {other:?}"
            ));
        }
    };

    PixelFormat::new(dst_layout, dst_color)
        .map_err(|e| format!("Invalid planar reconstruction format: {e:?}"))
}

/// Pull RGB8 rows from any [`PixelView`] or [`PlanarView`].
pub struct RowStream<'a> {
    inner: Inner<'a>,
    width: u32,
    height: u32,
    primaries: Primaries,
    luma_weights: LumaWeights,
    known_grayscale: bool,
    /// Row-of-RGB8 scratch reused across `fetch_into` and `borrow_row`.
    /// Empty (`Vec::new()`) for `Inner::Native` and direct planar RGB8!
    scratch: Vec<u8>,
    /// Intermediate `width * 3` f32 (as bytes) row for packed `LinearNormalized` only.
    lin_scratch: Vec<u8>,
}

enum Inner<'a> {
    Native(PixelView<'a>),
    Fast8 {
        view: PixelView<'a>,
        kind: Fast8Kind,
    },
    Convert {
        view: PixelView<'a>,
        plan: Box<RowPlan>,
    },
    HdrCompatibility {
        view: PixelView<'a>,
        converter: Box<HdrAnalysisConverter>,
    },
    LinearNormalized {
        view: PixelView<'a>,
        converter: Box<LinearAnalysisConverter>,
        scale: f32,
        clip: bool,
    },
    Planar(Box<PlanarBandCache<'a>>),
}

impl<'a> RowStream<'a> {
    /// Build a row stream over `view`. Picks the zero-copy path for full-range
    /// non-HDR `RGB8`, zero-`RowPlan` SIMD fast paths for full-range non-HDR
    /// `RGBA8`/`RGBX8`/`BGRA8`/`BGRX8`/`BGR8`/`Gray8`/`GrayA8`, `HdrAnalysisConverter`
    /// for `Pq`/`Hlg`, or `RowPlan` (with `Accelerators::ALL`) otherwise.
    pub fn new(view: PixelView<'a>) -> Result<Self, String> {
        let width = view.width();
        let height = view.height();
        let format = view.format();
        let layout = format.layout();
        let color = format.color();
        let sample = layout.sample();
        let packing = layout.packing();
        let order = layout.order();
        let tf = color.transfer().unwrap_or(Transfer::Unknown);
        let range = color.range().unwrap_or(SignalRange::Full);

        let primaries = color.primaries().unwrap_or(Primaries::Bt709);
        let luma_weights = LumaWeights::for_color_space(color);
        let known_grayscale = matches!(order, ChannelOrder::Gray | ChannelOrder::GrayAlpha)
            || view.attached_claims().all_grayscale;

        let is_u8_full_range =
            sample == SampleType::U8 && packing.is_full() && range == SignalRange::Full;
        let is_hdr = matches!(tf, Transfer::Pq | Transfer::Hlg(_));
        let is_rgb_like_color = matches!(
            color,
            ColorSpace::Rgb { .. }
                | ColorSpace::RgbCustom { .. }
                | ColorSpace::Icc { .. }
                | ColorSpace::Untagged { .. }
        );
        let is_gray_display_color =
            matches!(color, ColorSpace::Gray { .. }) && !matches!(tf, Transfer::Linear) && !is_hdr;

        let (inner, needs_scratch) =
            if is_u8_full_range && is_rgb_like_color && order == ChannelOrder::Rgb && !is_hdr {
                (Inner::Native(view), false)
            } else if is_u8_full_range && is_rgb_like_color && !is_hdr {
                match order {
                    ChannelOrder::Rgba | ChannelOrder::Rgbx => (
                        Inner::Fast8 {
                            view,
                            kind: Fast8Kind::Rgba,
                        },
                        true,
                    ),
                    ChannelOrder::Bgra | ChannelOrder::Bgrx => (
                        Inner::Fast8 {
                            view,
                            kind: Fast8Kind::Bgra,
                        },
                        true,
                    ),
                    ChannelOrder::Bgr => (
                        Inner::Fast8 {
                            view,
                            kind: Fast8Kind::Bgr,
                        },
                        true,
                    ),
                    _ => {
                        let plan = build_rgb8_plan(format)?;
                        (
                            Inner::Convert {
                                view,
                                plan: Box::new(plan),
                            },
                            true,
                        )
                    }
                }
            } else if is_u8_full_range
                && is_gray_display_color
                && matches!(order, ChannelOrder::Gray | ChannelOrder::GrayAlpha)
            {
                let kind = if order == ChannelOrder::Gray {
                    Fast8Kind::Gray
                } else {
                    Fast8Kind::GrayAlpha
                };
                (Inner::Fast8 { view, kind }, true)
            } else if is_hdr {
                let converter = Box::new(HdrAnalysisConverter::new(format, width)?);
                (Inner::HdrCompatibility { view, converter }, true)
            } else {
                let plan = build_rgb8_plan(format)?;
                (
                    Inner::Convert {
                        view,
                        plan: Box::new(plan),
                    },
                    true,
                )
            };

        let scratch = if needs_scratch {
            vec![0u8; (width as usize).saturating_mul(3)]
        } else {
            Vec::new()
        };

        Ok(Self {
            inner,
            width,
            height,
            primaries,
            luma_weights,
            known_grayscale,
            scratch,
            lin_scratch: Vec::new(),
        })
    }

    /// Build a row stream that emits **diffuse-white-normalized linear-light**
    /// RGB8 / f32 (opt-in; for `AnalysisQuery::with_linear_light`).
    pub fn new_normalized_linear(view: PixelView<'a>, clip: bool) -> Result<Self, String> {
        let width = view.width();
        let height = view.height();
        let format = view.format();
        let color = format.color();
        let scale = anchor_scale_for_color(color);
        let converter = Box::new(LinearAnalysisConverter::new(format, width)?);
        let primaries = color.primaries().unwrap_or(Primaries::Bt709);
        let luma_weights = LumaWeights::for_color_space(color);
        let known_grayscale = matches!(
            format.layout().order(),
            ChannelOrder::Gray | ChannelOrder::GrayAlpha
        ) || view.attached_claims().all_grayscale;
        let w = width as usize;
        Ok(Self {
            inner: Inner::LinearNormalized {
                view,
                converter,
                scale,
                clip,
            },
            width,
            height,
            primaries,
            luma_weights,
            known_grayscale,
            scratch: vec![0u8; w * 3],
            lin_scratch: vec![0u8; w * 3 * 4],
        })
    }

    /// Build a seam-free banded row stream over a [`PlanarView`] (zero
    /// full-frame allocation, 0-bit parity with full-frame `reconstruct_to_buf`).
    pub fn from_planar(planar: &'a PlanarView<'a>) -> Result<Self, String> {
        Self::from_planar_inner(planar, false, false)
    }

    /// Build a seam-free banded diffuse-white-normalized linear-light row
    /// stream over a [`PlanarView`].
    pub fn from_planar_normalized_linear(
        planar: &'a PlanarView<'a>,
        clip: bool,
    ) -> Result<Self, String> {
        Self::from_planar_inner(planar, true, clip)
    }

    fn from_planar_inner(
        planar: &'a PlanarView<'a>,
        linear_light: bool,
        clip: bool,
    ) -> Result<Self, String> {
        let width = planar.width();
        let height = planar.height();
        let default_color = ColorSpace::SRGB;
        let color = planar.color().unwrap_or(&default_color);
        let primaries = color.primaries().unwrap_or(Primaries::Bt709);
        let luma_weights = LumaWeights::for_color_space(color);
        let is_mono = planar.plane_by_role(PlaneRole::Y).is_some()
            && planar.plane_by_role(PlaneRole::Cb).is_none()
            && planar.plane_by_role(PlaneRole::Cr).is_none()
            && planar.plane_by_role(PlaneRole::CbCr).is_none()
            && planar.plane_by_role(PlaneRole::CrCb).is_none();
        let known_grayscale = is_mono || planar.attached_claims().all_grayscale;

        let cache = Box::new(PlanarBandCache::new(planar, linear_light, clip)?);
        let scratch = if linear_light {
            vec![0u8; (width as usize).saturating_mul(3)]
        } else {
            Vec::new()
        };

        Ok(Self {
            inner: Inner::Planar(cache),
            width,
            height,
            primaries,
            luma_weights,
            known_grayscale,
            scratch,
            lin_scratch: Vec::new(),
        })
    }

    /// Source primaries for per-primaries luma weight lookup.
    #[inline]
    pub fn primaries(&self) -> Primaries {
        self.primaries
    }

    /// Pre-resolved luma weights (handles both standard [`Primaries`] and
    /// [`zenpixels::CustomPrimaries`]).
    #[inline]
    pub(crate) fn luma_weights(&self) -> LumaWeights {
        self.luma_weights
    }

    /// True when the source is guaranteed grayscale (`Gray`/`GrayAlpha`,
    /// monochrome `PlanarView`, or `SampleClaims::all_grayscale`). Enables O(1)
    /// short-circuits in `grayscale::scan_strict_grayscale` and `palette::scan_palette`.
    #[inline]
    pub(crate) fn is_known_grayscale(&self) -> bool {
        self.known_grayscale
    }

    #[inline]
    pub fn width(&self) -> u32 {
        self.width
    }

    #[inline]
    pub fn height(&self) -> u32 {
        self.height
    }

    /// Fetch row `y` into `dst[..width*3]`.
    pub fn fetch_into(&mut self, y: u32, dst: &mut [u8]) {
        assert!(
            y < self.height,
            "row {y} out of bounds (height={})",
            self.height
        );
        let len = self.width as usize * 3;
        assert!(dst.len() >= len, "dst too small for one RGB8 row");
        match &mut self.inner {
            Inner::Native(view) => {
                let row = view.row(y);
                dst[..len].copy_from_slice(&row[..len]);
            }
            Inner::Fast8 { view, kind } => {
                fast8_row(view.row(y), self.width as usize, *kind, &mut dst[..len]);
            }
            Inner::Convert { view, plan } => {
                let src = view.row(y);
                plan.convert_row_at(y, src, &mut dst[..len], self.width)
                    .expect("RowPlan::convert_row_at");
            }
            Inner::HdrCompatibility { view, converter } => {
                converter.convert_row(view.row(y), &mut dst[..len], self.width);
            }
            Inner::LinearNormalized {
                view,
                converter,
                scale,
                clip,
            } => {
                let src = view.row(y);
                converter.convert_row(src, &mut self.lin_scratch[..len * 4], self.width);
                normalize_linear_row(&self.lin_scratch[..len * 4], *scale, *clip, &mut dst[..len]);
            }
            Inner::Planar(cache) => {
                cache.fetch_rgb8(y, &mut dst[..len]);
            }
        }
    }

    /// Fetch row `y` as **display-scaled f32** into `dst[..width*3]`.
    pub fn fetch_f32_into(&mut self, y: u32, dst: &mut [f32]) {
        assert!(
            y < self.height,
            "row {y} out of bounds (height={})",
            self.height
        );
        let len = self.width as usize * 3;
        assert!(dst.len() >= len, "dst too small for one RGB f32 row");
        match &mut self.inner {
            Inner::LinearNormalized {
                view,
                converter,
                scale,
                clip,
            } => {
                let src = view.row(y);
                converter.convert_row(src, &mut self.lin_scratch[..len * 4], self.width);
                normalize_linear_row_f32(
                    &self.lin_scratch[..len * 4],
                    *scale,
                    *clip,
                    &mut dst[..len],
                );
            }
            Inner::Native(view) => {
                let row = view.row(y);
                for (d, &b) in dst[..len].iter_mut().zip(&row[..len]) {
                    *d = b as f32;
                }
            }
            Inner::Fast8 { view, kind } => {
                fast8_row(
                    view.row(y),
                    self.width as usize,
                    *kind,
                    &mut self.scratch[..len],
                );
                for (d, &b) in dst[..len].iter_mut().zip(&self.scratch[..len]) {
                    *d = b as f32;
                }
            }
            Inner::Convert { view, plan } => {
                let src = view.row(y);
                plan.convert_row_at(y, src, &mut self.scratch[..len], self.width)
                    .expect("RowPlan::convert_row_at");
                for (d, &b) in dst[..len].iter_mut().zip(&self.scratch[..len]) {
                    *d = b as f32;
                }
            }
            Inner::HdrCompatibility { view, converter } => {
                converter.convert_row(view.row(y), &mut self.scratch[..len], self.width);
                for (d, &b) in dst[..len].iter_mut().zip(&self.scratch[..len]) {
                    *d = b as f32;
                }
            }
            Inner::Planar(cache) => {
                cache.fetch_f32(y, &mut dst[..len]);
            }
        }
    }

    /// Borrow row `y` as RGB8.
    pub fn borrow_row(&mut self, y: u32) -> &[u8] {
        assert!(
            y < self.height,
            "row {y} out of bounds (height={})",
            self.height
        );
        let len = self.width as usize * 3;
        match &mut self.inner {
            Inner::Native(view) => &view.row(y)[..len],
            Inner::Fast8 { view, kind } => {
                fast8_row(
                    view.row(y),
                    self.width as usize,
                    *kind,
                    &mut self.scratch[..len],
                );
                &self.scratch[..len]
            }
            Inner::Convert { view, plan } => {
                let src = view.row(y);
                plan.convert_row_at(y, src, &mut self.scratch[..len], self.width)
                    .expect("RowPlan::convert_row_at");
                &self.scratch[..len]
            }
            Inner::HdrCompatibility { view, converter } => {
                converter.convert_row(view.row(y), &mut self.scratch[..len], self.width);
                &self.scratch[..len]
            }
            Inner::LinearNormalized {
                view,
                converter,
                scale,
                clip,
            } => {
                let src = view.row(y);
                converter.convert_row(src, &mut self.lin_scratch[..len * 4], self.width);
                normalize_linear_row(
                    &self.lin_scratch[..len * 4],
                    *scale,
                    *clip,
                    &mut self.scratch[..len],
                );
                &self.scratch[..len]
            }
            Inner::Planar(cache) => cache.borrow_rgb8(y, &mut self.scratch),
        }
    }

    /// Zero-copy borrow of row `y`, or `None` when this stream has to materialize
    /// the row first.
    pub(crate) fn try_borrow_row(&self, y: u32) -> Option<&[u8]> {
        assert!(
            y < self.height,
            "row {y} out of bounds (height={})",
            self.height
        );
        match &self.inner {
            Inner::Native(view) => Some(&view.row(y)[..self.width as usize * 3]),
            _ => None,
        }
    }

    /// Whether [`Self::try_borrow_row`] can answer for this stream.
    pub(crate) fn can_borrow_rows(&self) -> bool {
        matches!(self.inner, Inner::Native(_))
    }

    /// Bulk-fill `dst` with rows `range` packed back-to-back at `width * 3` stride.
    pub fn fetch_range(&mut self, range: Range<u32>, dst: &mut [u8]) {
        let row_bytes = self.width as usize * 3;
        let need = range.len() * row_bytes;
        assert!(dst.len() >= need, "dst too small for {} rows", range.len());
        for (i, y) in range.enumerate() {
            self.fetch_into(y, &mut dst[i * row_bytes..(i + 1) * row_bytes]);
        }
    }
}

/// Build a `RowPlan` converting `src` -> `RGB8_SRGB` with full SIMD
/// `Accelerators::ALL`. Handles `Transfer::Unknown` by matching the historical
/// sRGB display fallback when the target is `RGB8_SRGB`.
fn build_rgb8_plan(src: &PixelFormat) -> Result<RowPlan, String> {
    let policy = ConvertPolicy::permissive().with_accelerators(Accelerators::ALL);
    if src.color().transfer() == Some(Transfer::Unknown)
        && let Some(effective) = src.clone().try_with_transfer(Transfer::Srgb)
    {
        return RowPlan::build(&effective, &zenpixels::formats::RGB8_SRGB, &policy, None)
            .map_err(|e| format!("RowPlan::build failed: {e:?}"));
    }
    RowPlan::build(src, &zenpixels::formats::RGB8_SRGB, &policy, None)
        .map_err(|e| format!("RowPlan::build failed: {e:?}"))
}

#[inline]
fn fast8_row(src: &[u8], width: usize, kind: Fast8Kind, dst: &mut [u8]) {
    let need_dst = width * 3;
    let dst_row = &mut dst[..need_dst];
    match kind {
        Fast8Kind::Rgba => {
            garb::bytes::rgba_to_rgb(&src[..width * 4], dst_row).unwrap();
        }
        Fast8Kind::Bgra => {
            garb::bytes::bgra_to_rgb(&src[..width * 4], dst_row).unwrap();
        }
        Fast8Kind::Bgr => {
            garb::bytes::rgb_to_bgr(&src[..width * 3], dst_row).unwrap();
        }
        Fast8Kind::Gray => {
            gray8_to_rgb8(&src[..width], dst_row);
        }
        Fast8Kind::GrayAlpha => {
            graya8_to_rgb8(&src[..width * 2], dst_row);
        }
    }
}

#[autoversion(v4x, v4, v3, neon, wasm128, scalar)]
fn gray8_to_rgb8(src: &[u8], dst: &mut [u8]) {
    for (&g, px) in src.iter().zip(dst.chunks_exact_mut(3)) {
        px[0] = g;
        px[1] = g;
        px[2] = g;
    }
}

#[autoversion(v4x, v4, v3, neon, wasm128, scalar)]
fn graya8_to_rgb8(src: &[u8], dst: &mut [u8]) {
    for (ga, px) in src.chunks_exact(2).zip(dst.chunks_exact_mut(3)) {
        let g = ga[0];
        px[0] = g;
        px[1] = g;
        px[2] = g;
    }
}

#[cfg(test)]
mod strip_tests {
    use super::*;
    use zenpixels::{PixelFormat, PixelView, SampleClaims};

    #[test]
    fn native_rgb8_has_zero_scratch_allocation() {
        let rgb = vec![42u8; 32 * 16 * 3];
        let v = PixelView::new(&rgb, 32, 16, 32 * 3, &zenpixels::formats::RGB8_SRGB).unwrap();
        let stream = RowStream::new(v).unwrap();
        assert!(stream.can_borrow_rows());
        assert_eq!(
            stream.scratch.capacity(),
            0,
            "Native path must not allocate scratch"
        );
        assert_eq!(stream.lin_scratch.capacity(), 0);
    }

    #[test]
    fn strip_alpha_path_fires_for_rgba8() {
        let w: u32 = 8;
        let h: u32 = 4;
        let mut rgba = Vec::with_capacity((w * h * 4) as usize);
        for i in 0..(w * h) {
            let v = (i & 0xFF) as u8;
            rgba.extend_from_slice(&[v, v.wrapping_add(1), v.wrapping_add(2), 0xFF]);
        }
        let s = PixelView::new(
            &rgba,
            w,
            h,
            (w * 4) as usize,
            &zenpixels::formats::RGBA8_SRGB,
        )
        .unwrap();
        let mut stream = RowStream::new(s).unwrap();
        let row = stream.borrow_row(0);
        assert_eq!(row.len(), (w * 3) as usize);
        for px in 0..(w as usize) {
            assert_eq!(row[px * 3], (px & 0xFF) as u8);
            assert_eq!(row[px * 3 + 1], (px as u8).wrapping_add(1));
            assert_eq!(row[px * 3 + 2], (px as u8).wrapping_add(2));
        }
    }

    #[test]
    fn fast8_paths_handle_bgra8_bgr8_gray8_graya8() {
        let w: u32 = 4;
        let bgra: Vec<u8> = vec![
            10, 20, 30, 0xFF, 11, 21, 31, 0xFF, 12, 22, 32, 0xFF, 13, 23, 33, 0xFF,
        ];
        let s = PixelView::new(
            &bgra,
            w,
            1,
            (w * 4) as usize,
            &zenpixels::formats::BGRA8_SRGB,
        )
        .unwrap();
        let mut stream = RowStream::new(s).unwrap();
        assert_eq!(
            stream.borrow_row(0),
            &[30, 20, 10, 31, 21, 11, 32, 22, 12, 33, 23, 13]
        );

        let bgr: Vec<u8> = vec![10, 20, 30, 11, 21, 31, 12, 22, 32, 13, 23, 33];
        let s =
            PixelView::new(&bgr, w, 1, (w * 3) as usize, &zenpixels::formats::BGR8_SRGB).unwrap();
        let mut stream = RowStream::new(s).unwrap();
        assert_eq!(
            stream.borrow_row(0),
            &[30, 20, 10, 31, 21, 11, 32, 22, 12, 33, 23, 13]
        );

        let gray: Vec<u8> = vec![10, 50, 128, 255];
        let s = PixelView::new(&gray, w, 1, w as usize, &zenpixels::formats::GRAY8_SRGB).unwrap();
        let mut stream = RowStream::new(s).unwrap();
        assert!(stream.is_known_grayscale());
        assert_eq!(
            stream.borrow_row(0),
            &[10, 10, 10, 50, 50, 50, 128, 128, 128, 255, 255, 255]
        );

        let graya: Vec<u8> = vec![10, 200, 50, 0, 128, 255, 255, 128];
        let s = PixelView::new(
            &graya,
            w,
            1,
            (w * 2) as usize,
            &zenpixels::formats::GRAYA8_SRGB,
        )
        .unwrap();
        let mut stream = RowStream::new(s).unwrap();
        assert!(stream.is_known_grayscale());
        assert_eq!(
            stream.borrow_row(0),
            &[10, 10, 10, 50, 50, 50, 128, 128, 128, 255, 255, 255]
        );
    }

    #[test]
    fn narrow_range_u8_does_not_bypass_range_expansion() {
        let rgb_narrow = vec![16u8, 16, 16, 235, 235, 235];
        let fmt = PixelFormat::RGB8_SRGB
            .with_range(SignalRange::Narrow)
            .unwrap();
        let v = PixelView::new(&rgb_narrow, 2, 1, 6, &fmt).unwrap();
        let mut stream = RowStream::new(v).unwrap();
        assert!(
            !stream.can_borrow_rows(),
            "Narrow range must not take Native path"
        );
        let row = stream.borrow_row(0);
        assert_eq!(&row[0..3], &[0, 0, 0], "studio black 16 must expand to 0");
        assert_eq!(
            &row[3..6],
            &[255, 255, 255],
            "studio white 235 must expand to 255"
        );
    }

    #[test]
    fn all_grayscale_claim_sets_known_grayscale() {
        let rgb = vec![100u8; 8 * 8 * 3];
        let v = PixelView::new(&rgb, 8, 8, 24, &zenpixels::formats::RGB8_SRGB)
            .unwrap()
            .with_assumed_claims(SampleClaims::NONE.with_all_grayscale(true));
        let stream = RowStream::new(v).unwrap();
        assert!(stream.is_known_grayscale());
    }
}
