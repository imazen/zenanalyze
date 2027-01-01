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
    AlphaMode, BitPacking, ChannelOrder, ChromaSiting, Color, ColorSpace, PixelFormat, PixelView,
    PixelViewMut, PlanarView, PlaneRole, Primaries, SampleLayout, SampleType, SignalRange,
    Transfer,
};
use zenpixels_convert::{
    Accelerators, AlphaPolicy, ConvertPolicy, PlanarReconstructionOptions, RowPlan,
    reconstruct_planar_rows_into, reconstructed_planar_format,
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
    /// `recon_buf` is packed `RGBA8` — composite alpha onto a matte via `RowPlan`.
    CompositeRgba8(Box<RowPlan>),
    /// `recon_buf` is `RGBF32` / `RGBAF32` HDR -> `HdrAnalysisConverter` -> `rgb8_band`.
    Hdr(Box<HdrAnalysisConverter>),
    /// `recon_buf` is `RGBAF32` HDR with matte -> `LinearAnalysisConverter` +
    /// linear alpha composite + sRGB quant -> `rgb8_band`.
    HdrMatted {
        converter: Box<LinearAnalysisConverter>,
        alpha: AlphaSpec,
        matte_lin: [f32; 3],
        lin_row: Vec<u8>,
        unpremul_row: Vec<u8>,
    },
    /// `recon_buf` is `RGBF32` / `RGBAF32` -> `LinearAnalysisConverter` -> `lin_band`.
    Linear {
        converter: Box<LinearAnalysisConverter>,
        scale: f32,
        clip: bool,
    },
    /// `recon_buf` is `RGBAF32` with matte -> `LinearAnalysisConverter` +
    /// linear alpha composite -> `lin_band`.
    LinearMatted {
        converter: Box<LinearAnalysisConverter>,
        alpha: AlphaSpec,
        matte_lin: [f32; 3],
        scale: f32,
        clip: bool,
        unpremul_row: Vec<u8>,
    },
}

/// Reusable adaptive row-window cache for [`PlanarView`] streaming.
struct PlanarBandCache<'a> {
    planar: &'a PlanarView<'a>,
    band_rows: u32,
    cached_y0: u32,
    cached_y1: u32,
    options: PlanarReconstructionOptions,
    recon_format: PixelFormat,
    recon_stride: usize,
    recon_buf: Vec<u8>,
    /// Cached `band_rows * width * 3` RGB8 buffer (used for `StripRgba8` and `Hdr`;
    /// empty for `DirectRgb8` and `Linear`).
    rgb8_band: Vec<u8>,
    /// Cached `band_rows * width * 12` RGBF32_LINEAR buffer (used for `Linear` only).
    lin_band: Vec<u8>,
    post: PlanarPost,
}

impl<'a> PlanarBandCache<'a> {
    fn new(
        planar: &'a PlanarView<'a>,
        linear_light: bool,
        clip: bool,
        matte: Option<Color>,
    ) -> Result<Self, String> {
        let width = planar.width();
        let width_usize = width as usize;
        let has_alpha = planar.plane_by_role(PlaneRole::Alpha).is_some();
        let default_color = ColorSpace::SRGB;
        let color = planar.color().unwrap_or(&default_color);
        let tf = color.transfer().unwrap_or(Transfer::Unknown);
        let is_hdr = matches!(tf, Transfer::Pq | Transfer::Hlg(_));
        let needs_matte = matte.is_some()
            && has_alpha
            && matches!(
                planar.effective_alpha(),
                Some(AlphaMode::Straight | AlphaMode::Premultiplied) | None
            )
            && !planar.attached_claims().all_opaque;

        let use_f32_recon = linear_light || is_hdr;
        let recon_layout = match (use_f32_recon, has_alpha) {
            (true, true) => SampleLayout::RGBAF32,
            (true, false) => SampleLayout::RGBF32,
            (false, true) => SampleLayout::RGBA8,
            (false, false) => SampleLayout::RGB8,
        };
        let recon_format = reconstructed_planar_format(planar, recon_layout)
            .map_err(|e| format!("Invalid planar reconstruction format: {e:?}"))?;
        let recon_bpp = recon_layout.bytes_per_pixel();
        let recon_stride = width_usize
            .checked_mul(recon_bpp)
            .ok_or_else(|| "planar band row stride overflow".to_string())?;

        let band_rows = BAND_ROWS_TARGET;
        let recon_bytes = (band_rows as usize)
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
            let lin_bytes = (band_rows as usize)
                .checked_mul(width_usize)
                .and_then(|n| n.checked_mul(12))
                .ok_or_else(|| "planar linear band overflow".to_string())?;
            let mut lb = Vec::new();
            lb.try_reserve_exact(lin_bytes)
                .map_err(|e| format!("planar linear band allocation failed: {e}"))?;
            lb.resize(lin_bytes, 0);
            if let (true, Some(matte_color)) = (needs_matte, matte) {
                let converter = Box::new(LinearAnalysisConverter::new(&recon_format, width)?);
                let alpha = AlphaSpec::from_format(&recon_format)
                    .ok_or_else(|| "planar matte requires an alpha channel".to_string())?;
                let matte_lin = matte_in_converter_linear(matte_color, scale);
                let unpremul_row = alloc_unpremul_row(alpha, &converter, width)?;
                (
                    PlanarPost::LinearMatted {
                        converter,
                        alpha,
                        matte_lin,
                        scale,
                        clip,
                        unpremul_row,
                    },
                    Vec::new(),
                    lb,
                )
            } else {
                let converter = Box::new(LinearAnalysisConverter::new(&recon_format, width)?);
                (
                    PlanarPost::Linear {
                        converter,
                        scale,
                        clip,
                    },
                    Vec::new(),
                    lb,
                )
            }
        } else if is_hdr {
            let rgb_bytes = (band_rows as usize)
                .checked_mul(width_usize)
                .and_then(|n| n.checked_mul(3))
                .ok_or_else(|| "planar rgb8 band overflow".to_string())?;
            let mut rb = Vec::new();
            rb.try_reserve_exact(rgb_bytes)
                .map_err(|e| format!("planar rgb8 band allocation failed: {e}"))?;
            rb.resize(rgb_bytes, 0);
            if let (true, Some(matte_color)) = (needs_matte, matte) {
                let converter = Box::new(LinearAnalysisConverter::new(&recon_format, width)?);
                let alpha = AlphaSpec::from_format(&recon_format)
                    .ok_or_else(|| "planar HDR matte requires an alpha channel".to_string())?;
                let matte_lin = matte_in_converter_linear(matte_color, 1.0);
                let lin_row_bytes = width_usize
                    .checked_mul(12)
                    .ok_or_else(|| "planar HDR matte row overflow".to_string())?;
                let mut lin_row = Vec::new();
                lin_row
                    .try_reserve_exact(lin_row_bytes)
                    .map_err(|e| format!("planar HDR matte row allocation failed: {e}"))?;
                lin_row.resize(lin_row_bytes, 0);
                let unpremul_row = alloc_unpremul_row(alpha, &converter, width)?;
                (
                    PlanarPost::HdrMatted {
                        converter,
                        alpha,
                        matte_lin,
                        lin_row,
                        unpremul_row,
                    },
                    rb,
                    Vec::new(),
                )
            } else {
                let converter = Box::new(HdrAnalysisConverter::new(&recon_format, width)?);
                (PlanarPost::Hdr(converter), rb, Vec::new())
            }
        } else if has_alpha {
            let rgb_bytes = (band_rows as usize)
                .checked_mul(width_usize)
                .and_then(|n| n.checked_mul(3))
                .ok_or_else(|| "planar rgb8 band overflow".to_string())?;
            let mut rb = Vec::new();
            rb.try_reserve_exact(rgb_bytes)
                .map_err(|e| format!("planar rgb8 band allocation failed: {e}"))?;
            rb.resize(rgb_bytes, 0);
            if let (true, Some(matte_color)) = (needs_matte, matte) {
                let plan = Box::new(build_rgb8_plan_with_matte(
                    &recon_format,
                    Some(matte_color),
                    true,
                )?);
                (PlanarPost::CompositeRgba8(plan), rb, Vec::new())
            } else {
                (PlanarPost::StripRgba8, rb, Vec::new())
            }
        } else {
            (PlanarPost::DirectRgb8, Vec::new(), Vec::new())
        };

        // Validate the planar view up front on row 0 so unsupported layouts /
        // missing color tags fail cleanly at `RowStream::from_planar` instead of
        // panicking on the first `borrow_row` call.
        if planar.width() > 0 && planar.height() > 0 {
            let mut probe_dst = PixelViewMut::new(
                &mut recon_buf[..recon_stride],
                width,
                1,
                recon_stride,
                &recon_format,
            )
            .map_err(|e| format!("planar destination view creation failed: {e:?}"))?;
            reconstruct_planar_rows_into(planar, 0, &mut probe_dst, &options)
                .map_err(|e| format!("planar reconstruction failed: {e:?}"))?;
        }

        Ok(Self {
            planar,
            band_rows,
            cached_y0: 0,
            cached_y1: 0,
            options,
            recon_format,
            recon_stride,
            recon_buf,
            rgb8_band,
            lin_band,
            post,
        })
    }

    /// Ensure the row window covering luma row `y` is materialized in cache.
    fn ensure_band(&mut self, y: u32) {
        if y >= self.cached_y0 && y < self.cached_y1 {
            return;
        }
        let width = self.planar.width();
        let height = self.planar.height();
        let b0 = y;
        // Adaptive window height: sequential continuations (`b0 == self.cached_y1`
        // after an active window) reconstruct `band_rows` (16 rows) at once, while
        // strided / random-access jumps (Tier 1 sparse stripes, Palette, Tier 3 DCT
        // blocks) reconstruct only 1 row directly via `reconstruct_planar_rows_into`.
        let sequential = self.cached_y1 > self.cached_y0 && b0 == self.cached_y1;
        let span = if sequential { self.band_rows } else { 1 };
        let b1 = (b0 + span).min(height);
        let rows = b1 - b0;

        let need = (rows as usize) * self.recon_stride;
        let mut dst_mut = PixelViewMut::new(
            &mut self.recon_buf[..need],
            width,
            rows,
            self.recon_stride,
            &self.recon_format,
        )
        .expect("valid planar band dst");
        reconstruct_planar_rows_into(self.planar, b0, &mut dst_mut, &self.options)
            .expect("planar band reconstruction");

        let interior_rows = rows as usize;
        let rgb_row_len = (width as usize) * 3;
        let lin_row_len = (width as usize) * 12;

        match &mut self.post {
            PlanarPost::DirectRgb8 => {}
            PlanarPost::StripRgba8 => {
                let rgba_len = (width as usize) * 4;
                for i in 0..interior_rows {
                    let src_off = i * self.recon_stride;
                    let dst_off = i * rgb_row_len;
                    garb::bytes::rgba_to_rgb(
                        &self.recon_buf[src_off..src_off + rgba_len],
                        &mut self.rgb8_band[dst_off..dst_off + rgb_row_len],
                    )
                    .unwrap();
                }
            }
            PlanarPost::CompositeRgba8(plan) => {
                for i in 0..interior_rows {
                    let src_off = i * self.recon_stride;
                    let dst_off = i * rgb_row_len;
                    plan.convert_row_at(
                        b0 + i as u32,
                        &self.recon_buf[src_off..src_off + self.recon_stride],
                        &mut self.rgb8_band[dst_off..dst_off + rgb_row_len],
                        width,
                    )
                    .expect("planar matte composite");
                }
            }
            PlanarPost::Hdr(converter) => {
                for i in 0..interior_rows {
                    let src_off = i * self.recon_stride;
                    let dst_off = i * rgb_row_len;
                    converter.convert_row(
                        &self.recon_buf[src_off..src_off + self.recon_stride],
                        &mut self.rgb8_band[dst_off..dst_off + rgb_row_len],
                        width,
                    );
                }
            }
            PlanarPost::HdrMatted {
                converter,
                alpha,
                matte_lin,
                lin_row,
                unpremul_row,
            } => {
                for i in 0..interior_rows {
                    let src_off = i * self.recon_stride;
                    let dst_off = i * rgb_row_len;
                    let src = &self.recon_buf[src_off..src_off + self.recon_stride];
                    convert_and_composite_linear_row(
                        converter,
                        src,
                        *alpha,
                        *matte_lin,
                        width,
                        unpremul_row,
                        &mut lin_row[..lin_row_len],
                    );
                    quantize_hdr_linear_row(
                        &lin_row[..lin_row_len],
                        false,
                        &mut self.rgb8_band[dst_off..dst_off + rgb_row_len],
                    );
                }
            }
            PlanarPost::Linear { converter, .. } => {
                for i in 0..interior_rows {
                    let src_off = i * self.recon_stride;
                    let dst_off = i * lin_row_len;
                    converter.convert_row(
                        &self.recon_buf[src_off..src_off + self.recon_stride],
                        &mut self.lin_band[dst_off..dst_off + lin_row_len],
                        width,
                    );
                }
            }
            PlanarPost::LinearMatted {
                converter,
                alpha,
                matte_lin,
                unpremul_row,
                ..
            } => {
                for i in 0..interior_rows {
                    let src_off = i * self.recon_stride;
                    let dst_off = i * lin_row_len;
                    let src = &self.recon_buf[src_off..src_off + self.recon_stride];
                    convert_and_composite_linear_row(
                        converter,
                        src,
                        *alpha,
                        *matte_lin,
                        width,
                        unpremul_row,
                        &mut self.lin_band[dst_off..dst_off + lin_row_len],
                    );
                }
            }
        }

        self.cached_y0 = b0;
        self.cached_y1 = b1;
    }

    fn fetch_rgb8(&mut self, y: u32, dst: &mut [u8]) {
        self.ensure_band(y);
        let row_len = (self.planar.width() as usize) * 3;
        match &self.post {
            PlanarPost::DirectRgb8 => {
                let off = ((y - self.cached_y0) as usize) * self.recon_stride;
                dst[..row_len].copy_from_slice(&self.recon_buf[off..off + row_len]);
            }
            PlanarPost::StripRgba8
            | PlanarPost::CompositeRgba8(_)
            | PlanarPost::Hdr(_)
            | PlanarPost::HdrMatted { .. } => {
                let off = ((y - self.cached_y0) as usize) * row_len;
                dst[..row_len].copy_from_slice(&self.rgb8_band[off..off + row_len]);
            }
            PlanarPost::Linear { scale, clip, .. }
            | PlanarPost::LinearMatted { scale, clip, .. } => {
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
                let off = ((y - self.cached_y0) as usize) * self.recon_stride;
                for (d, &b) in dst[..row_len]
                    .iter_mut()
                    .zip(&self.recon_buf[off..off + row_len])
                {
                    *d = b as f32;
                }
            }
            PlanarPost::StripRgba8
            | PlanarPost::CompositeRgba8(_)
            | PlanarPost::Hdr(_)
            | PlanarPost::HdrMatted { .. } => {
                let off = ((y - self.cached_y0) as usize) * row_len;
                for (d, &b) in dst[..row_len]
                    .iter_mut()
                    .zip(&self.rgb8_band[off..off + row_len])
                {
                    *d = b as f32;
                }
            }
            PlanarPost::Linear { scale, clip, .. }
            | PlanarPost::LinearMatted { scale, clip, .. } => {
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
                let off = ((y - self.cached_y0) as usize) * self.recon_stride;
                &self.recon_buf[off..off + row_len]
            }
            PlanarPost::StripRgba8
            | PlanarPost::CompositeRgba8(_)
            | PlanarPost::Hdr(_)
            | PlanarPost::HdrMatted { .. } => {
                let off = ((y - self.cached_y0) as usize) * row_len;
                &self.rgb8_band[off..off + row_len]
            }
            PlanarPost::Linear { scale, clip, .. }
            | PlanarPost::LinearMatted { scale, clip, .. } => {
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
    /// Intermediate `width * 3` f32 (as bytes) row for packed `LinearNormalized` / `HdrMatted`.
    lin_scratch: Vec<u8>,
    /// Optional 1-row encoded-space unpremultiplication scratch (allocated only
    /// for nonlinear `Premultiplied` inputs routed through `LinearAnalysisConverter`).
    unpremul_scratch: Vec<u8>,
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
    HdrMatted {
        view: PixelView<'a>,
        converter: Box<LinearAnalysisConverter>,
        alpha: AlphaSpec,
        matte_lin: [f32; 3],
        fused_u16_quant: bool,
    },
    LinearNormalized {
        view: PixelView<'a>,
        converter: Box<LinearAnalysisConverter>,
        scale: f32,
        clip: bool,
    },
    LinearNormalizedMatted {
        view: PixelView<'a>,
        converter: Box<LinearAnalysisConverter>,
        alpha: AlphaSpec,
        matte_lin: [f32; 3],
        scale: f32,
        clip: bool,
    },
    LinearNormalizedPlanMatted {
        view: PixelView<'a>,
        plan: Box<RowPlan>,
        scale: f32,
        clip: bool,
    },
    Planar(Box<PlanarBandCache<'a>>),
}

#[inline]
fn is_neutral_gray(c: Color) -> bool {
    c.rgb_linear[0] == c.rgb_linear[1] && c.rgb_linear[1] == c.rgb_linear[2]
}

impl<'a> RowStream<'a> {
    /// Build a row stream over `view`. Picks the zero-copy path for full-range
    /// non-HDR `RGB8`, zero-`RowPlan` SIMD fast paths for full-range non-HDR
    /// `RGBA8`/`RGBX8`/`BGRA8`/`BGRX8`/`BGR8`/`Gray8`/`GrayA8`, `HdrAnalysisConverter`
    /// for `Pq`/`Hlg`, or `RowPlan` (with `Accelerators::ALL`) otherwise.
    pub fn new(view: PixelView<'a>) -> Result<Self, String> {
        Self::new_with_matte(view, None)
    }

    /// Build a row stream over `view`, optionally compositing meaningful alpha
    /// (`Straight` or `Premultiplied`, unless proven opaque via `SampleClaims`)
    /// onto `matte` via `zenpixels-convert::AlphaPolicy::CompositeOnto`.
    ///
    /// When `matte` is `None`, or when the source carries no meaningful alpha
    /// (or is proven opaque), this takes the exact same zero-copy / SIMD fast
    /// paths as [`Self::new`].
    pub fn new_with_matte(view: PixelView<'a>, matte: Option<Color>) -> Result<Self, String> {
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
        let has_meaningful_alpha = matches!(
            color.alpha(),
            AlphaMode::Straight | AlphaMode::Premultiplied
        ) && !view.attached_claims().all_opaque;
        let effective_matte = if has_meaningful_alpha { matte } else { None };
        let matte_introduces_chroma = effective_matte.is_some_and(|c| !is_neutral_gray(c));
        let known_grayscale = !matte_introduces_chroma
            && (matches!(order, ChannelOrder::Gray | ChannelOrder::GrayAlpha)
                || view.attached_claims().all_grayscale);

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

        let mut lin_scratch = Vec::new();
        let mut unpremul_scratch = Vec::new();
        let inner = if let Some(matte_color) = effective_matte {
            if is_hdr {
                let converter = Box::new(LinearAnalysisConverter::new(format, width)?);
                let alpha = AlphaSpec::from_format(format)
                    .ok_or_else(|| "HDR matte compositing requires an alpha channel".to_string())?;
                let matte_lin = matte_in_converter_linear(matte_color, 1.0);
                let lin_bytes = (width as usize)
                    .checked_mul(12)
                    .ok_or_else(|| "HDR matte row scratch overflow".to_string())?;
                lin_scratch
                    .try_reserve_exact(lin_bytes)
                    .map_err(|e| format!("HDR matte row scratch allocation failed: {e}"))?;
                lin_scratch.resize(lin_bytes, 0);
                unpremul_scratch = alloc_unpremul_row(alpha, &converter, width)?;
                Inner::HdrMatted {
                    view,
                    converter,
                    alpha,
                    matte_lin,
                    fused_u16_quant: sample == SampleType::U16,
                }
            } else {
                // Match the unmatted / `all_opaque` target color space exactly:
                // formats that take `Inner::Fast8` when unmatted preserve source
                // primaries & transfer; all other non-HDR formats convert to `RGB8_SRGB`.
                let preserve_source_color = is_u8_full_range
                    && ((is_rgb_like_color
                        && matches!(order, ChannelOrder::Rgba | ChannelOrder::Bgra))
                        || (is_gray_display_color && order == ChannelOrder::GrayAlpha));
                let plan =
                    build_rgb8_plan_with_matte(format, Some(matte_color), preserve_source_color)?;
                Inner::Convert {
                    view,
                    plan: Box::new(plan),
                }
            }
        } else if is_u8_full_range && is_rgb_like_color && order == ChannelOrder::Rgb && !is_hdr {
            Inner::Native(view)
        } else if is_u8_full_range && is_rgb_like_color && !is_hdr {
            match order {
                ChannelOrder::Rgba | ChannelOrder::Rgbx => Inner::Fast8 {
                    view,
                    kind: Fast8Kind::Rgba,
                },
                ChannelOrder::Bgra | ChannelOrder::Bgrx => Inner::Fast8 {
                    view,
                    kind: Fast8Kind::Bgra,
                },
                ChannelOrder::Bgr => Inner::Fast8 {
                    view,
                    kind: Fast8Kind::Bgr,
                },
                _ => {
                    let plan = build_rgb8_plan_with_matte(format, None, false)?;
                    Inner::Convert {
                        view,
                        plan: Box::new(plan),
                    }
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
            Inner::Fast8 { view, kind }
        } else if is_hdr {
            let converter = Box::new(HdrAnalysisConverter::new(format, width)?);
            Inner::HdrCompatibility { view, converter }
        } else {
            let plan = build_rgb8_plan_with_matte(format, None, false)?;
            Inner::Convert {
                view,
                plan: Box::new(plan),
            }
        };

        Ok(Self {
            inner,
            width,
            height,
            primaries,
            luma_weights,
            known_grayscale,
            // Allocated lazily on first `borrow_row` / `fetch_f32_into`, so
            // streaming `fetch_into` callers never pay for an unused extra row.
            scratch: Vec::new(),
            lin_scratch,
            unpremul_scratch,
        })
    }

    /// Build a row stream that emits **diffuse-white-normalized linear-light**
    /// RGB8 / f32 (opt-in; for `AnalysisQuery::with_linear_light`).
    pub fn new_normalized_linear(view: PixelView<'a>, clip: bool) -> Result<Self, String> {
        Self::new_normalized_linear_with_matte(view, clip, None)
    }

    /// Build a normalized linear-light row stream, optionally compositing
    /// meaningful alpha onto `matte`.
    pub fn new_normalized_linear_with_matte(
        view: PixelView<'a>,
        clip: bool,
        matte: Option<Color>,
    ) -> Result<Self, String> {
        let width = view.width();
        let height = view.height();
        let format = view.format();
        let color = format.color();
        let scale = anchor_scale_for_color(color);
        let primaries = color.primaries().unwrap_or(Primaries::Bt709);
        let luma_weights = LumaWeights::for_color_space(color);
        let has_meaningful_alpha = matches!(
            color.alpha(),
            AlphaMode::Straight | AlphaMode::Premultiplied
        ) && !view.attached_claims().all_opaque;
        let effective_matte = if has_meaningful_alpha { matte } else { None };
        let matte_introduces_chroma = effective_matte.is_some_and(|c| !is_neutral_gray(c));
        let known_grayscale = !matte_introduces_chroma
            && (matches!(
                format.layout().order(),
                ChannelOrder::Gray | ChannelOrder::GrayAlpha
            ) || view.attached_claims().all_grayscale);
        let lin_bytes = (width as usize)
            .checked_mul(12)
            .ok_or_else(|| "linear row scratch overflow".to_string())?;
        let mut lin_scratch = Vec::new();
        lin_scratch
            .try_reserve_exact(lin_bytes)
            .map_err(|e| format!("linear row scratch allocation failed: {e}"))?;
        lin_scratch.resize(lin_bytes, 0);
        let mut unpremul_scratch = Vec::new();
        let inner = if let Some(matte_color) = effective_matte {
            if let Some(alpha) = AlphaSpec::from_format(format) {
                let converter = Box::new(LinearAnalysisConverter::new(format, width)?);
                let matte_lin = matte_in_converter_linear(matte_color, scale);
                unpremul_scratch = alloc_unpremul_row(alpha, &converter, width)?;
                Inner::LinearNormalizedMatted {
                    view,
                    converter,
                    alpha,
                    matte_lin,
                    scale,
                    clip,
                }
            } else {
                let plan = Box::new(build_linear_f32_plan_with_matte(format, matte_color)?);
                Inner::LinearNormalizedPlanMatted {
                    view,
                    plan,
                    scale,
                    clip,
                }
            }
        } else {
            let converter = Box::new(LinearAnalysisConverter::new(format, width)?);
            Inner::LinearNormalized {
                view,
                converter,
                scale,
                clip,
            }
        };
        Ok(Self {
            inner,
            width,
            height,
            primaries,
            luma_weights,
            known_grayscale,
            scratch: Vec::new(),
            lin_scratch,
            unpremul_scratch,
        })
    }

    /// Build a seam-free banded row stream over a [`PlanarView`] (zero
    /// full-frame allocation, 0-bit parity with full-frame `reconstruct_to_buf`).
    pub fn from_planar(planar: &'a PlanarView<'a>) -> Result<Self, String> {
        Self::from_planar_inner(planar, false, false, None)
    }

    /// Build a seam-free banded row stream over a [`PlanarView`], optionally
    /// compositing an alpha plane onto `matte`.
    pub fn from_planar_with_matte(
        planar: &'a PlanarView<'a>,
        matte: Option<Color>,
    ) -> Result<Self, String> {
        Self::from_planar_inner(planar, false, false, matte)
    }

    /// Build a seam-free banded diffuse-white-normalized linear-light row
    /// stream over a [`PlanarView`].
    pub fn from_planar_normalized_linear(
        planar: &'a PlanarView<'a>,
        clip: bool,
    ) -> Result<Self, String> {
        Self::from_planar_inner(planar, true, clip, None)
    }

    /// Build a seam-free banded diffuse-white-normalized linear-light row
    /// stream over a [`PlanarView`], optionally compositing onto `matte`.
    pub fn from_planar_normalized_linear_with_matte(
        planar: &'a PlanarView<'a>,
        clip: bool,
        matte: Option<Color>,
    ) -> Result<Self, String> {
        Self::from_planar_inner(planar, true, clip, matte)
    }

    fn from_planar_inner(
        planar: &'a PlanarView<'a>,
        linear_light: bool,
        clip: bool,
        matte: Option<Color>,
    ) -> Result<Self, String> {
        let width = planar.width();
        let height = planar.height();
        let default_color = ColorSpace::SRGB;
        let color = planar.color().unwrap_or(&default_color);
        let primaries = color.primaries().unwrap_or(Primaries::Bt709);
        let luma_weights = LumaWeights::for_color_space(color);
        let has_alpha = planar.plane_by_role(PlaneRole::Alpha).is_some();
        let matte_introduces_chroma = has_alpha
            && !planar.attached_claims().all_opaque
            && matte.is_some_and(|c| !is_neutral_gray(c));
        let is_mono = planar.plane_by_role(PlaneRole::Y).is_some()
            && planar.plane_by_role(PlaneRole::Cb).is_none()
            && planar.plane_by_role(PlaneRole::Cr).is_none()
            && planar.plane_by_role(PlaneRole::CbCr).is_none()
            && planar.plane_by_role(PlaneRole::CrCb).is_none();
        let known_grayscale =
            !matte_introduces_chroma && (is_mono || planar.attached_claims().all_grayscale);

        let cache = Box::new(PlanarBandCache::new(planar, linear_light, clip, matte)?);

        Ok(Self {
            inner: Inner::Planar(cache),
            width,
            height,
            primaries,
            luma_weights,
            known_grayscale,
            scratch: Vec::new(),
            lin_scratch: Vec::new(),
            unpremul_scratch: Vec::new(),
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
            Inner::HdrMatted {
                view,
                converter,
                alpha,
                matte_lin,
                fused_u16_quant,
            } => {
                let src = view.row(y);
                convert_and_composite_linear_row(
                    converter,
                    src,
                    *alpha,
                    *matte_lin,
                    self.width,
                    &mut self.unpremul_scratch,
                    &mut self.lin_scratch[..len * 4],
                );
                quantize_hdr_linear_row(
                    &self.lin_scratch[..len * 4],
                    *fused_u16_quant,
                    &mut dst[..len],
                );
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
            Inner::LinearNormalizedMatted {
                view,
                converter,
                alpha,
                matte_lin,
                scale,
                clip,
            } => {
                let src = view.row(y);
                convert_and_composite_linear_row(
                    converter,
                    src,
                    *alpha,
                    *matte_lin,
                    self.width,
                    &mut self.unpremul_scratch,
                    &mut self.lin_scratch[..len * 4],
                );
                normalize_linear_row(&self.lin_scratch[..len * 4], *scale, *clip, &mut dst[..len]);
            }
            Inner::LinearNormalizedPlanMatted {
                view,
                plan,
                scale,
                clip,
            } => {
                let src = view.row(y);
                plan.convert_row_at(y, src, &mut self.lin_scratch[..len * 4], self.width)
                    .expect("RowPlan::convert_row_at");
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
        if !matches!(
            self.inner,
            Inner::Native(_)
                | Inner::LinearNormalized { .. }
                | Inner::LinearNormalizedMatted { .. }
                | Inner::LinearNormalizedPlanMatted { .. }
                | Inner::Planar(_)
        ) && self.scratch.len() < len
        {
            self.scratch.resize(len, 0);
        }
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
            Inner::LinearNormalizedMatted {
                view,
                converter,
                alpha,
                matte_lin,
                scale,
                clip,
            } => {
                let src = view.row(y);
                convert_and_composite_linear_row(
                    converter,
                    src,
                    *alpha,
                    *matte_lin,
                    self.width,
                    &mut self.unpremul_scratch,
                    &mut self.lin_scratch[..len * 4],
                );
                normalize_linear_row_f32(
                    &self.lin_scratch[..len * 4],
                    *scale,
                    *clip,
                    &mut dst[..len],
                );
            }
            Inner::LinearNormalizedPlanMatted {
                view,
                plan,
                scale,
                clip,
            } => {
                let src = view.row(y);
                plan.convert_row_at(y, src, &mut self.lin_scratch[..len * 4], self.width)
                    .expect("RowPlan::convert_row_at");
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
            Inner::HdrMatted {
                view,
                converter,
                alpha,
                matte_lin,
                fused_u16_quant,
            } => {
                let src = view.row(y);
                convert_and_composite_linear_row(
                    converter,
                    src,
                    *alpha,
                    *matte_lin,
                    self.width,
                    &mut self.unpremul_scratch,
                    &mut self.lin_scratch[..len * 4],
                );
                quantize_hdr_linear_row(
                    &self.lin_scratch[..len * 4],
                    *fused_u16_quant,
                    &mut self.scratch[..len],
                );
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
        if !matches!(self.inner, Inner::Native(_)) && self.scratch.len() < len {
            let needs_scratch = match &self.inner {
                Inner::Planar(cache) => matches!(
                    cache.post,
                    PlanarPost::Linear { .. } | PlanarPost::LinearMatted { .. }
                ),
                _ => true,
            };
            if needs_scratch {
                self.scratch.resize(len, 0);
            }
        }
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
            Inner::HdrMatted {
                view,
                converter,
                alpha,
                matte_lin,
                fused_u16_quant,
            } => {
                let src = view.row(y);
                convert_and_composite_linear_row(
                    converter,
                    src,
                    *alpha,
                    *matte_lin,
                    self.width,
                    &mut self.unpremul_scratch,
                    &mut self.lin_scratch[..len * 4],
                );
                quantize_hdr_linear_row(
                    &self.lin_scratch[..len * 4],
                    *fused_u16_quant,
                    &mut self.scratch[..len],
                );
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
            Inner::LinearNormalizedMatted {
                view,
                converter,
                alpha,
                matte_lin,
                scale,
                clip,
            } => {
                let src = view.row(y);
                convert_and_composite_linear_row(
                    converter,
                    src,
                    *alpha,
                    *matte_lin,
                    self.width,
                    &mut self.unpremul_scratch,
                    &mut self.lin_scratch[..len * 4],
                );
                normalize_linear_row(
                    &self.lin_scratch[..len * 4],
                    *scale,
                    *clip,
                    &mut self.scratch[..len],
                );
                &self.scratch[..len]
            }
            Inner::LinearNormalizedPlanMatted {
                view,
                plan,
                scale,
                clip,
            } => {
                let src = view.row(y);
                plan.convert_row_at(y, src, &mut self.lin_scratch[..len * 4], self.width)
                    .expect("RowPlan::convert_row_at");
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

/// Alpha extraction descriptor for in-place linear-light matte compositing
/// on top of `LinearAnalysisConverter` (used for HDR PQ/HLG and linear-light
/// matted analysis where `RowPlan` requires rendering anchors).
#[derive(Clone, Copy, Debug)]
struct AlphaSpec {
    pixel_bytes: usize,
    color_channels: usize,
    channel_bytes: usize,
    alpha_offset: usize,
    sample: SampleType,
    packing: BitPacking,
    premultiplied: bool,
    narrow: bool,
}

impl AlphaSpec {
    fn from_format(format: &PixelFormat) -> Option<Self> {
        let layout = format.layout();
        let (channels, alpha_channel) = match layout.order() {
            ChannelOrder::Rgba | ChannelOrder::Bgra => (4usize, 3usize),
            ChannelOrder::GrayAlpha => (2usize, 1usize),
            _ => return None,
        };
        let sample = layout.sample();
        let ch_bytes = match sample {
            SampleType::U8 => 1usize,
            SampleType::U16 | SampleType::F16 => 2usize,
            SampleType::F32 => 4usize,
            _ => return None,
        };
        let premultiplied = format.color().alpha() == AlphaMode::Premultiplied;
        let narrow = format.color().range() == Some(SignalRange::Narrow);
        Some(Self {
            pixel_bytes: channels * ch_bytes,
            color_channels: alpha_channel,
            channel_bytes: ch_bytes,
            alpha_offset: alpha_channel * ch_bytes,
            sample,
            packing: layout.packing(),
            premultiplied,
            narrow,
        })
    }

    #[inline]
    fn read_alpha(self, pixel: &[u8]) -> f32 {
        let b = &pixel[self.alpha_offset..];
        let raw = match self.sample {
            SampleType::U8 => {
                let v = b[0];
                match self.packing {
                    BitPacking::Full => f32::from(v) / 255.0,
                    BitPacking::Msb { bits } => {
                        let bits = bits.get().min(8);
                        let max = (1u32 << bits) - 1;
                        (u32::from(v >> (8 - bits)).min(max) as f32) / (max as f32)
                    }
                    BitPacking::Lsb { bits } => {
                        let bits = bits.get().min(8);
                        let max = (1u32 << bits) - 1;
                        (u32::from(v).min(max) as f32) / (max as f32)
                    }
                    BitPacking::Shifted { bits, shift } => {
                        let bits = bits.get().min(8);
                        let max = (1u32 << bits) - 1;
                        (u32::from(v >> shift.get()).min(max) as f32) / (max as f32)
                    }
                    _ => f32::from(v) / 255.0,
                }
            }
            SampleType::U16 => {
                let v = u16::from_ne_bytes([b[0], b[1]]);
                match self.packing {
                    BitPacking::Full => f32::from(v) / 65535.0,
                    BitPacking::Msb { bits } => {
                        let bits = bits.get().min(16);
                        let max = (1u32 << bits) - 1;
                        (u32::from(v >> (16 - bits)).min(max) as f32) / (max as f32)
                    }
                    BitPacking::Lsb { bits } => {
                        let bits = bits.get().min(16);
                        let max = (1u32 << bits) - 1;
                        (u32::from(v).min(max) as f32) / (max as f32)
                    }
                    BitPacking::Shifted { bits, shift } => {
                        let bits = bits.get().min(16);
                        let max = (1u32 << bits) - 1;
                        (u32::from(v >> shift.get()).min(max) as f32) / (max as f32)
                    }
                    _ => f32::from(v) / 65535.0,
                }
            }
            SampleType::F16 => crate::alpha::f16_to_f32(u16::from_ne_bytes([b[0], b[1]])),
            SampleType::F32 => f32::from_ne_bytes([b[0], b[1], b[2], b[3]]),
            _ => 1.0,
        };
        if raw.is_finite() {
            raw.clamp(0.0, 1.0)
        } else {
            0.0
        }
    }
}

/// Convert a matte [`Color`] to `LinearAnalysisConverter`'s BT.709 linear units
/// (scaled by `1.0 / anchor_scale` so diffuse-white matte maps to `1.0` after
/// `normalize_linear_row` multiplies by `anchor_scale`).
fn matte_in_converter_linear(matte: Color, anchor_scale: f32) -> [f32; 3] {
    let bt709 = match matte.primaries {
        Primaries::Bt709 | Primaries::Unknown => matte.rgb_linear,
        other => match zenpixels_convert::gamut::GamutMatrix::between(other, Primaries::Bt709) {
            Some(m) => m.apply(matte.rgb_linear),
            None => matte.rgb_linear,
        },
    };
    if !(anchor_scale > 0.0 && anchor_scale.is_finite()) || anchor_scale == 1.0 {
        return bt709;
    }
    bt709.map(|c| {
        let mut q = (f64::from(c) / f64::from(anchor_scale)) as f32;
        // Avoid 1-ULP downward rounding turning `q * anchor_scale` into
        // `0.99999994`, which truncates `Color::WHITE` to 254 in `as u8`.
        if c > 0.0 && q.is_finite() && q * anchor_scale < c {
            q = q.next_up();
        }
        q
    })
}

/// IEEE 754 binary32 -> binary16 (round-to-nearest-even) for encoded-space F16
/// unpremultiplication before EOTF.
#[inline]
fn f32_to_f16(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x007f_ffff;
    if exp == 0xff {
        return if frac == 0 {
            sign | 0x7c00
        } else {
            sign | 0x7e00 | ((frac >> 13) as u16)
        };
    }
    let exp16 = exp - 127 + 15;
    if exp16 >= 31 {
        return sign | 0x7c00;
    }
    if exp16 <= 0 {
        if exp16 < -10 {
            return sign;
        }
        let mant = frac | 0x0080_0000;
        let shift = (14 - exp16) as u32;
        let half = (mant >> shift) as u16;
        let rem = mant & ((1u32 << shift) - 1);
        let halfway = 1u32 << (shift - 1);
        let round = if rem > halfway || (rem == halfway && (half & 1) != 0) {
            1
        } else {
            0
        };
        return sign | (half + round);
    }
    let half_mant = (frac >> 13) as u16;
    let rem = frac & 0x1fff;
    let round = if rem > 0x1000 || (rem == 0x1000 && (half_mant & 1) != 0) {
        1
    } else {
        0
    };
    sign | (((exp16 as u16) << 10) + half_mant + round)
}

/// Fallibly allocate a 1-row encoded-space unpremultiplication buffer when
/// `alpha` is premultiplied on a nonlinear transfer (0 bytes otherwise).
fn alloc_unpremul_row(
    alpha: AlphaSpec,
    converter: &LinearAnalysisConverter,
    width: u32,
) -> Result<Vec<u8>, String> {
    if !alpha.premultiplied || converter.is_linear_input() {
        return Ok(Vec::new());
    }
    let bytes = (width as usize)
        .checked_mul(alpha.pixel_bytes)
        .ok_or_else(|| "unpremul row scratch overflow".to_string())?;
    let mut buf = Vec::new();
    buf.try_reserve_exact(bytes)
        .map_err(|e| format!("unpremul row scratch allocation failed: {e}"))?;
    buf.resize(bytes, 0);
    Ok(buf)
}

/// Unpremultiply an integer sample of `bits`-bit precision, preserving
/// ITU-R narrow-range black level (`16 << (bits - 8)`) when `narrow` is true.
#[inline]
fn unpremul_int_code(v: u32, bits: u8, narrow: bool, a: f32) -> u32 {
    let max = ((1u32 << bits) - 1) as f32;
    let black = if narrow && bits >= 8 {
        (16u32 << (bits - 8)) as f32
    } else {
        0.0
    };
    let unp = black + (v as f32 - black) / a;
    unp.round().clamp(0.0, max) as u32
}

/// Unpremultiply color channels in encoded space (`c_straight = c_premul / a`)
/// for nonlinear transfers prior to `LinearAnalysisConverter::convert_row`.
fn unpremul_encoded_row(src_row: &[u8], alpha: AlphaSpec, dst_row: &mut [u8]) {
    let ch_bytes = alpha.channel_bytes;
    for (src_px, dst_px) in src_row
        .chunks_exact(alpha.pixel_bytes)
        .zip(dst_row.chunks_exact_mut(alpha.pixel_bytes))
    {
        let a = alpha.read_alpha(src_px);
        if a <= 0.0 || a >= 1.0 {
            dst_px.copy_from_slice(src_px);
            continue;
        }
        dst_px[alpha.alpha_offset..].copy_from_slice(&src_px[alpha.alpha_offset..]);
        for ch in 0..alpha.color_channels {
            let off = ch * ch_bytes;
            let s = &src_px[off..off + ch_bytes];
            let d = &mut dst_px[off..off + ch_bytes];
            match alpha.sample {
                SampleType::F32 => {
                    let v = f32::from_ne_bytes([s[0], s[1], s[2], s[3]]);
                    d.copy_from_slice(&(v / a).to_ne_bytes());
                }
                SampleType::F16 => {
                    let v = crate::alpha::f16_to_f32(u16::from_ne_bytes([s[0], s[1]]));
                    d.copy_from_slice(&f32_to_f16(v / a).to_ne_bytes());
                }
                SampleType::U8 => {
                    let v = s[0];
                    d[0] = match alpha.packing {
                        BitPacking::Full => {
                            unpremul_int_code(u32::from(v), 8, alpha.narrow, a) as u8
                        }
                        BitPacking::Msb { bits } => {
                            let bits = bits.get().min(8);
                            let shift = 8 - bits;
                            (unpremul_int_code(u32::from(v >> shift), bits, alpha.narrow, a) as u8)
                                << shift
                        }
                        BitPacking::Lsb { bits } => {
                            let bits = bits.get().min(8);
                            unpremul_int_code(u32::from(v), bits, alpha.narrow, a) as u8
                        }
                        BitPacking::Shifted { bits, shift } => {
                            let bits = bits.get().min(8);
                            let sh = shift.get();
                            (unpremul_int_code(u32::from(v >> sh), bits, alpha.narrow, a) as u8)
                                << sh
                        }
                        _ => unpremul_int_code(u32::from(v), 8, alpha.narrow, a) as u8,
                    };
                }
                SampleType::U16 => {
                    let v = u16::from_ne_bytes([s[0], s[1]]);
                    let out = match alpha.packing {
                        BitPacking::Full => {
                            unpremul_int_code(u32::from(v), 16, alpha.narrow, a) as u16
                        }
                        BitPacking::Msb { bits } => {
                            let bits = bits.get().min(16);
                            let shift = 16 - bits;
                            (unpremul_int_code(u32::from(v >> shift), bits, alpha.narrow, a) as u16)
                                << shift
                        }
                        BitPacking::Lsb { bits } => {
                            let bits = bits.get().min(16);
                            unpremul_int_code(u32::from(v), bits, alpha.narrow, a) as u16
                        }
                        BitPacking::Shifted { bits, shift } => {
                            let bits = bits.get().min(16);
                            let sh = shift.get();
                            (unpremul_int_code(u32::from(v >> sh), bits, alpha.narrow, a) as u16)
                                << sh
                        }
                        _ => unpremul_int_code(u32::from(v), 16, alpha.narrow, a) as u16,
                    };
                    d.copy_from_slice(&out.to_ne_bytes());
                }
                _ => d.copy_from_slice(s),
            }
        }
    }
}

/// Convert `src_row` via `LinearAnalysisConverter` and composite onto
/// `matte_lin` in linear BT.709 light. For nonlinear premultiplied inputs,
/// unpremultiplies in encoded space before applying the EOTF so equivalent
/// straight and premultiplied pixels match across PQ, HLG, and sRGB.
#[inline]
fn convert_and_composite_linear_row(
    converter: &mut LinearAnalysisConverter,
    src_row: &[u8],
    alpha: AlphaSpec,
    matte_lin: [f32; 3],
    width: u32,
    unpremul_buf: &mut [u8],
    lin_bytes: &mut [u8],
) {
    let linear_premul = alpha.premultiplied && converter.is_linear_input();
    if alpha.premultiplied && !converter.is_linear_input() {
        let need = (width as usize) * alpha.pixel_bytes;
        unpremul_encoded_row(&src_row[..need], alpha, &mut unpremul_buf[..need]);
        converter.convert_row(&unpremul_buf[..need], lin_bytes, width);
    } else {
        converter.convert_row(src_row, lin_bytes, width);
    }
    composite_linear_row_inplace(src_row, alpha, linear_premul, matte_lin, lin_bytes);
}

/// Composite a `LinearAnalysisConverter` BT.709 linear-f32 row over `matte_lin`
/// in place using alpha samples extracted from `src_row`.
#[inline]
fn composite_linear_row_inplace(
    src_row: &[u8],
    alpha: AlphaSpec,
    linear_premul: bool,
    matte_lin: [f32; 3],
    lin_bytes: &mut [u8],
) {
    for (src_px, lin_px) in src_row
        .chunks_exact(alpha.pixel_bytes)
        .zip(lin_bytes.chunks_exact_mut(12))
    {
        let a = alpha.read_alpha(src_px);
        if a >= 1.0 {
            continue;
        }
        let out = if a <= 0.0 {
            matte_lin
        } else {
            let r = f32::from_ne_bytes([lin_px[0], lin_px[1], lin_px[2], lin_px[3]]);
            let g = f32::from_ne_bytes([lin_px[4], lin_px[5], lin_px[6], lin_px[7]]);
            let b = f32::from_ne_bytes([lin_px[8], lin_px[9], lin_px[10], lin_px[11]]);
            let inv_a = 1.0 - a;
            if linear_premul {
                [
                    r + matte_lin[0] * inv_a,
                    g + matte_lin[1] * inv_a,
                    b + matte_lin[2] * inv_a,
                ]
            } else {
                [
                    r * a + matte_lin[0] * inv_a,
                    g * a + matte_lin[1] * inv_a,
                    b * a + matte_lin[2] * inv_a,
                ]
            }
        };
        lin_px[0..4].copy_from_slice(&out[0].to_ne_bytes());
        lin_px[4..8].copy_from_slice(&out[1].to_ne_bytes());
        lin_px[8..12].copy_from_slice(&out[2].to_ne_bytes());
    }
}

/// Quantize a matted HDR linear BT.709 f32 row to RGB8 matching
/// `HdrAnalysisConverter`'s sRGB quantization for opaque pixels.
#[inline]
fn quantize_hdr_linear_row(lin_bytes: &[u8], fused_u16_quant: bool, dst: &mut [u8]) {
    if fused_u16_quant {
        for (px, out) in lin_bytes.chunks_exact(12).zip(dst.chunks_exact_mut(3)) {
            let r = f32::from_ne_bytes([px[0], px[1], px[2], px[3]]);
            let g = f32::from_ne_bytes([px[4], px[5], px[6], px[7]]);
            let b = f32::from_ne_bytes([px[8], px[9], px[10], px[11]]);
            out[0] = linear_srgb::default::linear_to_srgb_u8(r);
            out[1] = linear_srgb::default::linear_to_srgb_u8(g);
            out[2] = linear_srgb::default::linear_to_srgb_u8(b);
        }
    } else {
        for (px, out) in lin_bytes.chunks_exact(12).zip(dst.chunks_exact_mut(3)) {
            let r = f32::from_ne_bytes([px[0], px[1], px[2], px[3]]);
            let g = f32::from_ne_bytes([px[4], px[5], px[6], px[7]]);
            let b = f32::from_ne_bytes([px[8], px[9], px[10], px[11]]);
            out[0] = (linear_srgb::default::linear_to_srgb(r).clamp(0.0, 1.0) * 255.0)
                .round_ties_even() as u8;
            out[1] = (linear_srgb::default::linear_to_srgb(g).clamp(0.0, 1.0) * 255.0)
                .round_ties_even() as u8;
            out[2] = (linear_srgb::default::linear_to_srgb(b).clamp(0.0, 1.0) * 255.0)
                .round_ties_even() as u8;
        }
    }
}

/// Destination RGB8 format for SDR matte compositing on paths whose unmatted
/// fast path (`Fast8` / planar `StripRgba8`) preserves source primaries and
/// transfer (including `Transfer::Linear` on U8 RGBA8).
fn matte_rgb8_dst_format(src: &PixelFormat) -> PixelFormat {
    let color = src.color();
    let dst_tf = match color.transfer() {
        Some(Transfer::Unknown | Transfer::Pq | Transfer::Hlg(_)) | None => Transfer::Srgb,
        Some(other) => other,
    };
    let dst_color = if let Some(cp) = color.custom_primaries() {
        ColorSpace::rgb_custom(*cp, dst_tf, SignalRange::Full, AlphaMode::None, None)
    } else if let Some(primaries) = color.primaries() {
        let p = if primaries == Primaries::Unknown {
            Primaries::Bt709
        } else {
            primaries
        };
        ColorSpace::rgb(p, dst_tf, SignalRange::Full, AlphaMode::None, None)
    } else {
        ColorSpace::rgb(
            Primaries::Bt709,
            dst_tf,
            SignalRange::Full,
            AlphaMode::None,
            None,
        )
    };
    PixelFormat::new(SampleLayout::RGB8, dst_color)
        .unwrap_or_else(|_| zenpixels::formats::RGB8_SRGB.clone())
}

/// Build a `RowPlan` converting `src` -> RGB8 with full SIMD
/// `Accelerators::ALL`, optionally compositing alpha onto `matte`.
/// When `matte` is `Some` and `preserve_source_color` is `true` (matching the
/// unmatted `Fast8` / planar `StripRgba8` target), preserves source primaries
/// and transfer via [`matte_rgb8_dst_format`]; otherwise targets `RGB8_SRGB`
/// so opaque pixels match the unmatted `RowPlan` target identically.
fn build_rgb8_plan_with_matte(
    src: &PixelFormat,
    matte: Option<Color>,
    preserve_source_color: bool,
) -> Result<RowPlan, String> {
    let mut policy = ConvertPolicy::permissive().with_accelerators(Accelerators::ALL);
    let dst = if let Some(color) = matte {
        policy = policy.with_alpha(AlphaPolicy::CompositeOnto(color));
        if preserve_source_color {
            matte_rgb8_dst_format(src)
        } else {
            zenpixels::formats::RGB8_SRGB.clone()
        }
    } else {
        zenpixels::formats::RGB8_SRGB.clone()
    };
    if src.color().transfer() == Some(Transfer::Unknown)
        && let Some(effective) = src.clone().try_with_transfer(Transfer::Srgb)
    {
        return RowPlan::build(&effective, &dst, &policy, None)
            .map_err(|e| format!("RowPlan::build failed: {e:?}"));
    }
    RowPlan::build(src, &dst, &policy, None).map_err(|e| format!("RowPlan::build failed: {e:?}"))
}

/// Build a `RowPlan` converting `src` -> `RGBF32_LINEAR` with matte compositing.
fn build_linear_f32_plan_with_matte(src: &PixelFormat, matte: Color) -> Result<RowPlan, String> {
    let policy = ConvertPolicy::permissive()
        .with_accelerators(Accelerators::ALL)
        .with_alpha(AlphaPolicy::CompositeOnto(matte));
    if src.color().transfer() == Some(Transfer::Unknown)
        && let Some(effective) = src.clone().try_with_transfer(Transfer::Srgb)
    {
        return RowPlan::build(
            &effective,
            &zenpixels::formats::RGBF32_LINEAR,
            &policy,
            None,
        )
        .map_err(|e| format!("RowPlan::build failed: {e:?}"));
    }
    RowPlan::build(src, &zenpixels::formats::RGBF32_LINEAR, &policy, None)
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

    #[test]
    fn matted_row_stream_uses_lazy_scratch_for_fetch_into() {
        let (w, h) = (32u32, 64u32);
        let rgba = vec![128u8; (w * h * 4) as usize];
        let v = PixelView::new(
            &rgba,
            w,
            h,
            (w * 4) as usize,
            &zenpixels::formats::RGBA8_SRGB,
        )
        .unwrap();
        let mut stream = RowStream::new_with_matte(v, Some(Color::WHITE)).unwrap();
        assert_eq!(
            stream.scratch.capacity(),
            0,
            "RowStream scratch stays unallocated until borrow_row/fetch_f32_into"
        );
        let mut dst = vec![0u8; (w * 3) as usize];
        stream.fetch_into(0, &mut dst);
        assert_eq!(
            stream.scratch.capacity(),
            0,
            "fetch_into must not allocate internal scratch (bounded caller ring only)"
        );
    }

    #[test]
    fn hdr_pq_and_hlg_matte_row_stream_transparent_is_exact_matte_white() {
        use zenpixels::HlgMode;
        for tf in [Transfer::Pq, Transfer::Hlg(HlgMode::Scene)] {
            let fmt = PixelFormat::new(
                SampleLayout::RGBA16,
                ColorSpace::rgb(
                    Primaries::Bt2020,
                    tf,
                    SignalRange::Full,
                    AlphaMode::Straight,
                    None,
                ),
            )
            .unwrap();
            // 2 pixels: px0 fully transparent carrying bright red; px1 fully opaque mid-gray.
            let mut row = Vec::with_capacity(16);
            for s in [60000u16, 0, 0, 0, 30000, 30000, 30000, 65535] {
                row.extend_from_slice(&s.to_ne_bytes());
            }
            let v = PixelView::new(&row, 2, 1, 16, &fmt).unwrap();

            let mut s_gamma = RowStream::new_with_matte(v.clone(), Some(Color::WHITE)).unwrap();
            let mut s_gamma_unmatted = RowStream::new(v.clone()).unwrap();
            let rg = s_gamma.borrow_row(0);
            let rgu = s_gamma_unmatted.borrow_row(0);
            assert_eq!(&rg[0..3], &[255, 255, 255], "{tf:?} gamma a=0 -> white");
            assert_eq!(&rg[3..6], &rgu[3..6], "{tf:?} gamma a=1 == unmatted");

            let white_px = [255u8, 255, 255];
            let v_white =
                PixelView::new(&white_px, 1, 1, 3, &zenpixels::formats::RGB8_SRGB).unwrap();
            let mut s_white_lin = RowStream::new_normalized_linear(v_white, true).unwrap();
            let mut white_f32 = [0.0f32; 3];
            s_white_lin.fetch_f32_into(0, &mut white_f32);
            let white_u8 = s_white_lin.borrow_row(0).to_vec();

            let mut s_lin =
                RowStream::new_normalized_linear_with_matte(v.clone(), true, Some(Color::WHITE))
                    .unwrap();
            let mut s_lin_unmatted = RowStream::new_normalized_linear(v, true).unwrap();
            let mut rl_f32 = [0.0f32; 6];
            let mut rlu_f32 = [0.0f32; 6];
            s_lin.fetch_f32_into(0, &mut rl_f32);
            s_lin_unmatted.fetch_f32_into(0, &mut rlu_f32);
            assert_eq!(&rl_f32[0..3], &white_f32, "{tf:?} linear f32 a=0 -> white");
            assert_eq!(
                &rl_f32[3..6],
                &rlu_f32[3..6],
                "{tf:?} linear f32 a=1 == unmatted"
            );
            let rl = s_lin.borrow_row(0);
            let rlu = s_lin_unmatted.borrow_row(0);
            assert_eq!(&rl[0..3], &white_u8[..], "{tf:?} linear u8 a=0 -> white");
            assert_eq!(&rl[3..6], &rlu[3..6], "{tf:?} linear u8 a=1 == unmatted");
        }
    }
}
