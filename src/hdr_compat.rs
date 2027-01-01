//! Historical relative-light representation for analyzer model features.
//!
//! Retains zenpixels-convert 0.2.14's EOTF, matrix operation order and
//! quantizers on top of `zenpixels-convert 0.6` (`RowPlan` with SIMD
//! `Accelerators::ALL`). Rendering HDR policy remains with the caller; this
//! operation introduces no scene peak, exposure adjustment or tone curve.

use archmage::{incant, magetypes};
use zenpixels::{
    AlphaMode, ChannelOrder, ColorSpace, DiffuseWhite, HlgMode, PixelFormat, Primaries,
    SampleLayout, SampleType, SignalRange, Transfer,
};
use zenpixels_convert::{Accelerators, ConvertPolicy, GamutPolicy, RowPlan, gamut};

const UNSCALED_PQ_ANCHOR: DiffuseWhite = DiffuseWhite::new_or_panic(10_000.0);
const ADOBE_GAMMA: f32 = 563.0 / 256.0;

const PQ_M1: f32 = 0.159_301_76;
const PQ_M2: f32 = 78.843_75;
const PQ_C1: f32 = 0.835_937_5;
const PQ_C2: f32 = 2413.0 / 128.0;
const PQ_C3: f32 = 18.687_5;

#[magetypes(define(f32x16), v4, v3, neon, wasm128, scalar)]
fn pq_eotf_slice_tier(token: Token, buf: &mut [f32]) {
    let zero = f32x16::splat_t(token, 0.0);
    let c1 = f32x16::splat_t(token, PQ_C1);
    let c2 = f32x16::splat_t(token, PQ_C2);
    let c3 = f32x16::splat_t(token, PQ_C3);
    let (chunks, rem) = buf.as_chunks_mut::<16>();
    for chunk in chunks {
        let v = f32x16::from_array_t(token, *chunk).max(zero);
        let vp = v.pow_midp_precise(1.0 / PQ_M2);
        let num = (vp - c1).max(zero);
        let den = c2 - c3 * vp;
        let lin = (num / den).pow_midp_precise(1.0 / PQ_M1);
        *chunk = f32x16::blend(v.simd_le(zero), zero, lin).to_array();
    }
    for v in rem {
        *v = linear_srgb::default::pq_to_linear(*v);
    }
}

fn pq_eotf_slice(buf: &mut [f32]) {
    incant!(pq_eotf_slice_tier(buf), [v4, v3, neon, wasm128, scalar]);
}

#[magetypes(define(f32x16), v4, v3, neon, wasm128, scalar)]
fn f32_to_u8_ties_even_tier(token: Token, src: &[f32], dst: &mut [u8]) {
    const CFG: u32 = magetypes::numerics::IntConvert::new().saturate_all().bits();
    let zero = f32x16::zero_t(token);
    let one = f32x16::splat_t(token, 1.0);
    let scale = f32x16::splat_t(token, 255.0);
    let (in_chunks, in_rem) = src.as_chunks::<16>();
    let (out_chunks, out_rem) = dst.as_chunks_mut::<16>();
    for (inp, out) in in_chunks.iter().zip(out_chunks.iter_mut()) {
        let v = f32x16::from_array_t(token, *inp).max(zero).min(one);
        *out = (v * scale).to_u8_with::<CFG>();
    }
    for (&v, out) in in_rem.iter().zip(out_rem.iter_mut()) {
        *out = magetypes::scalar::to_u8_with::<CFG>(v.clamp(0.0, 1.0) * 255.0);
    }
}

fn f32_to_u8_ties_even_slice(src: &[f32], dst: &mut [u8]) {
    incant!(
        f32_to_u8_ties_even_tier(src, dst),
        [v4, v3, neon, wasm128, scalar]
    );
}

fn analysis_policy(preserve_extended: bool) -> ConvertPolicy {
    let mut p = ConvertPolicy::permissive()
        .with_accelerators(Accelerators::ALL)
        .with_diffuse_white(UNSCALED_PQ_ANCHOR);
    if preserve_extended {
        p = p.with_gamut(GamutPolicy::PreserveExtended);
    }
    p
}

// Historical 0.2.14 f32-derived RGB→XYZ + gamut matrices for the 3 historical
// wide-gamut primary sets. Preserved verbatim so `tools/descriptor-hash-compat`
// and `versioning_golden.tsv` match 0.2.14 byte-for-byte.
const fn legacy_solve_3x3(a: &[[f32; 3]; 3], b: &[f32; 3]) -> [f32; 3] {
    let det = a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
        - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
        + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]);
    let inv = 1.0 / det;
    let x = (b[0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
        - a[0][1] * (b[1] * a[2][2] - a[1][2] * b[2])
        + a[0][2] * (b[1] * a[2][1] - a[1][1] * b[2]))
        * inv;
    let y = (a[0][0] * (b[1] * a[2][2] - a[1][2] * b[2])
        - b[0] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
        + a[0][2] * (a[1][0] * b[2] - b[1] * a[2][0]))
        * inv;
    let z = (a[0][0] * (a[1][1] * b[2] - b[1] * a[2][1])
        - a[0][1] * (a[1][0] * b[2] - b[1] * a[2][0])
        + b[0] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]))
        * inv;
    [x, y, z]
}

const fn legacy_invert_3x3(m: &[[f32; 3]; 3]) -> [[f32; 3]; 3] {
    let det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    let inv = 1.0 / det;
    [
        [
            (m[1][1] * m[2][2] - m[1][2] * m[2][1]) * inv,
            (m[0][2] * m[2][1] - m[0][1] * m[2][2]) * inv,
            (m[0][1] * m[1][2] - m[0][2] * m[1][1]) * inv,
        ],
        [
            (m[1][2] * m[2][0] - m[1][0] * m[2][2]) * inv,
            (m[0][0] * m[2][2] - m[0][2] * m[2][0]) * inv,
            (m[0][2] * m[1][0] - m[0][0] * m[1][2]) * inv,
        ],
        [
            (m[1][0] * m[2][1] - m[1][1] * m[2][0]) * inv,
            (m[0][1] * m[2][0] - m[0][0] * m[2][1]) * inv,
            (m[0][0] * m[1][1] - m[0][1] * m[1][0]) * inv,
        ],
    ]
}

const fn legacy_mul_3x3(a: &[[f32; 3]; 3], b: &[[f32; 3]; 3]) -> [[f32; 3]; 3] {
    let mut r = [[0.0f32; 3]; 3];
    let mut i = 0;
    while i < 3 {
        let mut j = 0;
        while j < 3 {
            r[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
            j += 1;
        }
        i += 1;
    }
    r
}

const fn legacy_rgb_to_xyz(
    r: (f32, f32),
    g: (f32, f32),
    b: (f32, f32),
    w: (f32, f32),
) -> [[f32; 3]; 3] {
    let xr = r.0 / r.1;
    let zr = (1.0 - r.0 - r.1) / r.1;
    let xg = g.0 / g.1;
    let zg = (1.0 - g.0 - g.1) / g.1;
    let xb = b.0 / b.1;
    let zb = (1.0 - b.0 - b.1) / b.1;
    let xw = w.0 / w.1;
    let zw = (1.0 - w.0 - w.1) / w.1;
    let m = [[xr, xg, xb], [1.0, 1.0, 1.0], [zr, zg, zb]];
    let s = legacy_solve_3x3(&m, &[xw, 1.0, zw]);
    [
        [xr * s[0], xg * s[1], xb * s[2]],
        [s[0], s[1], s[2]],
        [zr * s[0], zg * s[1], zb * s[2]],
    ]
}

const LEGACY_D65: (f32, f32) = (0.3127, 0.3290);
const LEGACY_XYZ_TO_BT709: [[f32; 3]; 3] = legacy_invert_3x3(&legacy_rgb_to_xyz(
    (0.64, 0.33),
    (0.30, 0.60),
    (0.15, 0.06),
    LEGACY_D65,
));
const LEGACY_BT2020_TO_BT709: [[f32; 3]; 3] = legacy_mul_3x3(
    &LEGACY_XYZ_TO_BT709,
    &legacy_rgb_to_xyz((0.708, 0.292), (0.170, 0.797), (0.131, 0.046), LEGACY_D65),
);
const LEGACY_DISPLAYP3_TO_BT709: [[f32; 3]; 3] = legacy_mul_3x3(
    &LEGACY_XYZ_TO_BT709,
    &legacy_rgb_to_xyz((0.680, 0.320), (0.265, 0.690), (0.150, 0.060), LEGACY_D65),
);
const LEGACY_ADOBERGB_TO_BT709: [[f32; 3]; 3] = legacy_mul_3x3(
    &LEGACY_XYZ_TO_BT709,
    &legacy_rgb_to_xyz((0.64, 0.33), (0.21, 0.71), (0.15, 0.06), LEGACY_D65),
);

fn to_linear_srgb(color: &ColorSpace) -> Option<gamut::GamutMatrix> {
    if let Some(p) = color.primaries() {
        return match p {
            Primaries::Bt709 | Primaries::Unknown => None,
            Primaries::Bt2020 => Some(gamut::GamutMatrix::from_rows(LEGACY_BT2020_TO_BT709)),
            Primaries::DisplayP3 => Some(gamut::GamutMatrix::from_rows(LEGACY_DISPLAYP3_TO_BT709)),
            Primaries::AdobeRgb => Some(gamut::GamutMatrix::from_rows(LEGACY_ADOBERGB_TO_BT709)),
            other => gamut::GamutMatrix::between(other, Primaries::Bt709),
        };
    }
    if let Some(cp) = color.custom_primaries() {
        let bt709 = Primaries::Bt709.to_custom()?;
        return cp.gamut_matrix_to(bt709).map(gamut::GamutMatrix::from_rows);
    }
    None
}

fn row_plan_primaries(color: &ColorSpace) -> Primaries {
    match color.primaries() {
        Some(Primaries::Unknown) | None => Primaries::Bt709,
        Some(p) => p,
    }
}

fn rgb_format_with(
    sample: SampleType,
    packing: zenpixels::BitPacking,
    color: &ColorSpace,
    transfer: Transfer,
    range: SignalRange,
) -> Result<PixelFormat, String> {
    let layout = SampleLayout::new(sample, ChannelOrder::Rgb)
        .try_with_packing(packing)
        .map_err(|e| format!("Invalid RGB sample layout: {e:?}"))?;
    let rgb_color = if let Some(cp) = color.custom_primaries() {
        ColorSpace::rgb_custom(*cp, transfer, range, AlphaMode::None, None)
    } else {
        ColorSpace::rgb(
            row_plan_primaries(color),
            transfer,
            range,
            AlphaMode::None,
            None,
        )
    };
    PixelFormat::new(layout, rgb_color).map_err(|e| format!("Invalid RGB format: {e:?}"))
}

fn linear_rgb_format(color: &ColorSpace, transfer: Transfer) -> Result<PixelFormat, String> {
    let rgb_color = if let Some(cp) = color.custom_primaries() {
        ColorSpace::rgb_custom(*cp, transfer, SignalRange::Full, AlphaMode::None, None)
    } else {
        ColorSpace::rgb(
            row_plan_primaries(color),
            transfer,
            SignalRange::Full,
            AlphaMode::None,
            None,
        )
    };
    PixelFormat::new(SampleLayout::RGBF32, rgb_color)
        .map_err(|e| format!("Invalid linear RGB format: {e:?}"))
}

/// Historical 0.2.14 EOTF kinds executed directly over a full aligned `&mut [f32]`
/// row so SIMD lane boundaries & polynomials match `0.2.14` bit-for-bit across
/// every width (`1..=65536`).
#[derive(Clone, Copy, Debug)]
enum LegacyEotf {
    Identity,
    Srgb,
    Bt709,
    Gamma22,
    Pq,
    HlgScene,
}

impl LegacyEotf {
    fn from_transfer(tf: Transfer) -> Option<Self> {
        match tf {
            Transfer::Linear => Some(Self::Identity),
            Transfer::Srgb => Some(Self::Srgb),
            Transfer::Bt709 => Some(Self::Bt709),
            Transfer::Gamma22 => Some(Self::Gamma22),
            Transfer::Pq => Some(Self::Pq),
            Transfer::Hlg(HlgMode::Scene) => Some(Self::HlgScene),
            _ => None,
        }
    }

    fn apply_slice(self, buf: &mut [f32]) {
        match self {
            Self::Identity => {}
            Self::Srgb => linear_srgb::default::srgb_to_linear_slice(buf),
            Self::Bt709 => linear_srgb::default::bt709_to_linear_slice(buf),
            Self::Gamma22 => linear_srgb::default::gamma_to_linear_slice(buf, ADOBE_GAMMA),
            Self::Pq => pq_eotf_slice(buf),
            Self::HlgScene => linear_srgb::default::hlg_to_linear_slice(buf),
        }
    }
}

/// How stage 1 decodes the stored RGB row into `scratch_f32` (`width * 3` f32s).
enum WidenOrDecode {
    /// U8 sRGB fast path (`linear_srgb::default::srgb_u8_to_linear_slice`).
    SrgbU8Direct,
    /// U16 HLG scene direct path (`linear_srgb::default::hlg_to_linear(u / 65535.0)`).
    HlgU16Direct,
    /// Widen via `zenpixels-convert 0.6` `RowPlan` (handles U8/U16/F16/F32,
    /// `BitPacking::Lsb`/`Msb`/`Shifted`, and `SignalRange::Narrow` with SIMD
    /// `Accelerators::ALL`) into `scratch_bytes`, unpack to `scratch_f32`, then
    /// optionally run `LegacyEotf`.
    WidenThenEotf { widen: RowPlan, eotf: LegacyEotf },
    /// Full `zenpixels-convert 0.6` `RowPlan` for extended 0.6 transfers
    /// (`Bt601`, `Bt2020_10bit`, `DciCinema`, `Gamma(g)`, `Hlg(Display)`, etc.).
    Plan06(RowPlan),
}

impl WidenOrDecode {
    fn exec(&self, src: &[u8], scratch_bytes: &mut [u8], scratch_f32: &mut [f32], width: u32) {
        let count = width as usize * 3;
        match self {
            Self::SrgbU8Direct => {
                linear_srgb::default::srgb_u8_to_linear_slice(
                    &src[..count],
                    &mut scratch_f32[..count],
                );
            }
            Self::HlgU16Direct => {
                for (s, d) in src[..count * 2]
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .zip(scratch_f32[..count].iter_mut())
                {
                    let u = u16::from_ne_bytes(*s);
                    *d = linear_srgb::default::hlg_to_linear(f32::from(u) / 65535.0);
                }
            }
            Self::WidenThenEotf { widen, eotf } => {
                widen
                    .convert_row(src, &mut scratch_bytes[..count * 4], width)
                    .expect("analysis widen RowPlan");
                bytes_to_f32(&scratch_bytes[..count * 4], &mut scratch_f32[..count]);
                eotf.apply_slice(&mut scratch_f32[..count]);
            }
            Self::Plan06(plan) => {
                plan.convert_row(src, &mut scratch_bytes[..count * 4], width)
                    .expect("analysis 0.6 RowPlan");
                bytes_to_f32(&scratch_bytes[..count * 4], &mut scratch_f32[..count]);
            }
        }
    }
}

#[inline]
fn bytes_to_f32(src: &[u8], dst: &mut [f32]) {
    for (b, d) in src.as_chunks::<4>().0.iter().zip(dst.iter_mut()) {
        *d = f32::from_ne_bytes(*b);
    }
}

#[inline]
fn f32_to_bytes(src: &[f32], dst: &mut [u8]) {
    for (&v, b) in src.iter().zip(dst.as_chunks_mut::<4>().0.iter_mut()) {
        *b = v.to_ne_bytes();
    }
}

#[inline]
fn apply_matrix_f32(buf: &mut [f32], matrix: &gamut::GamutMatrix) {
    for px in buf.as_chunks_mut::<3>().0 {
        *px = matrix.apply(*px);
    }
}

pub(crate) struct HdrAnalysisConverter {
    first: WidenOrDecode,
    colors: Option<StoredColors>,
    matrix: Option<gamut::GamutMatrix>,
    post_eotf: Option<LegacyEotf>,
    fused_u16_quant: bool,
    scratch_bytes: Vec<u8>,
    scratch_f32: Vec<f32>,
}

impl HdrAnalysisConverter {
    pub(crate) fn new(from: &PixelFormat, width: u32) -> Result<Self, String> {
        let layout = from.layout();
        let color = from.color();
        let sample = layout.sample();
        let packing = layout.packing();
        let tf = color.transfer().unwrap_or(Transfer::Unknown);
        let range = color.range().unwrap_or(SignalRange::Full);

        let linear_bt709 = PixelFormat::RGBF32_LINEAR;
        let matrix = to_linear_srgb(color);
        let colors = StoredColors::new(layout, width)?;

        let encoded_matrix = sample == SampleType::U8 && matrix.is_some();
        let linear_policy = analysis_policy(true);

        let (first, post_eotf) = if let Some(legacy_eotf) = LegacyEotf::from_transfer(tf) {
            if encoded_matrix {
                let src_lin = rgb_format_with(sample, packing, color, Transfer::Linear, range)?;
                let dst_lin = linear_rgb_format(color, Transfer::Linear)?;
                let widen = RowPlan::build(&src_lin, &dst_lin, &linear_policy, None)
                    .map_err(|e| format!("HDR analysis widen failed: {e:?}"))?;
                (
                    WidenOrDecode::WidenThenEotf {
                        widen,
                        eotf: LegacyEotf::Identity,
                    },
                    Some(legacy_eotf),
                )
            } else if matches!(legacy_eotf, LegacyEotf::HlgScene)
                && sample == SampleType::U16
                && packing.is_full()
                && range == SignalRange::Full
            {
                (WidenOrDecode::HlgU16Direct, None)
            } else {
                let src_lin = rgb_format_with(sample, packing, color, Transfer::Linear, range)?;
                let dst_lin = linear_rgb_format(color, Transfer::Linear)?;
                let widen = RowPlan::build(&src_lin, &dst_lin, &linear_policy, None)
                    .map_err(|e| format!("HDR analysis widen failed: {e:?}"))?;
                (
                    WidenOrDecode::WidenThenEotf {
                        widen,
                        eotf: legacy_eotf,
                    },
                    None,
                )
            }
        } else {
            let rgb = rgb_format_with(sample, packing, color, tf, range)?;
            let source_linear = if matrix.is_some() {
                linear_rgb_format(color, Transfer::Linear)?
            } else {
                linear_bt709
            };
            let plan = RowPlan::build(&rgb, &source_linear, &linear_policy, None)
                .map_err(|e| format!("HDR analysis 0.6 linear stage failed: {e:?}"))?;
            (WidenOrDecode::Plan06(plan), None)
        };

        let count = (width as usize)
            .checked_mul(3)
            .ok_or_else(|| "HDR analysis row width overflow".to_string())?;
        let bytes = count
            .checked_mul(4)
            .ok_or_else(|| "HDR analysis row byte size overflow".to_string())?;
        let mut scratch_bytes = Vec::new();
        scratch_bytes
            .try_reserve_exact(bytes)
            .map_err(|e| format!("HDR analysis byte scratch allocation failed: {e}"))?;
        scratch_bytes.resize(bytes, 0);

        let mut scratch_f32 = Vec::new();
        scratch_f32
            .try_reserve_exact(count)
            .map_err(|e| format!("HDR analysis f32 scratch allocation failed: {e}"))?;
        scratch_f32.resize(count, 0.0);

        Ok(Self {
            first,
            colors,
            matrix,
            post_eotf,
            fused_u16_quant: sample == SampleType::U16,
            scratch_bytes,
            scratch_f32,
        })
    }

    pub(crate) fn convert_row(&mut self, from: &[u8], to: &mut [u8], width: u32) {
        let from = if let Some(colors) = &mut self.colors {
            colors.extract(from)
        } else {
            from
        };
        let count = width as usize * 3;
        self.first
            .exec(from, &mut self.scratch_bytes, &mut self.scratch_f32, width);
        if let Some(matrix) = &self.matrix {
            apply_matrix_f32(&mut self.scratch_f32[..count], matrix);
        }
        if let Some(post_eotf) = self.post_eotf {
            post_eotf.apply_slice(&mut self.scratch_f32[..count]);
        }
        if self.fused_u16_quant {
            linear_srgb::default::linear_to_srgb_u8_slice(
                &self.scratch_f32[..count],
                &mut to[..count],
            );
        } else {
            linear_srgb::default::linear_to_srgb_slice(&mut self.scratch_f32[..count]);
            f32_to_u8_ties_even_slice(&self.scratch_f32[..count], &mut to[..count]);
        }
    }
}

impl core::fmt::Debug for HdrAnalysisConverter {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("HdrAnalysisConverter")
            .field("matrix", &self.matrix)
            .field("post_eotf", &self.post_eotf)
            .field("fused_u16_quant", &self.fused_u16_quant)
            .finish()
    }
}

/// Extract encoded color samples without alpha arithmetic or transfer changes.
struct StoredColors {
    bytes: Vec<u8>,
    source_pixel_bytes: usize,
    channel_bytes: usize,
    indices: [usize; 3],
}

impl StoredColors {
    fn new(layout: SampleLayout, width: u32) -> Result<Option<Self>, String> {
        let (channels, indices) = match layout.order() {
            ChannelOrder::Rgb => return Ok(None),
            ChannelOrder::Bgr => (3, [2, 1, 0]),
            ChannelOrder::Rgba | ChannelOrder::Rgbx => (4, [0, 1, 2]),
            ChannelOrder::Bgra | ChannelOrder::Bgrx => (4, [2, 1, 0]),
            ChannelOrder::Gray => (1, [0, 0, 0]),
            ChannelOrder::GrayAlpha => (2, [0, 0, 0]),
            other => return Err(format!("Unsupported HDR analysis layout: {other:?}")),
        };
        let channel_bytes = match layout.sample() {
            SampleType::U8 => 1,
            SampleType::U16 | SampleType::F16 => 2,
            SampleType::F32 => 4,
            other => return Err(format!("Unsupported HDR analysis depth: {other:?}")),
        };
        let len = (width as usize)
            .checked_mul(3 * channel_bytes)
            .ok_or_else(|| "HDR stored-color row size overflow".to_string())?;
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(len)
            .map_err(|e| format!("HDR stored-color row allocation failed: {e}"))?;
        bytes.resize(len, 0);
        Ok(Some(Self {
            bytes,
            source_pixel_bytes: channels * channel_bytes,
            channel_bytes,
            indices,
        }))
    }

    fn extract(&mut self, source: &[u8]) -> &[u8] {
        let required = self.bytes.len() / (3 * self.channel_bytes) * self.source_pixel_bytes;
        assert!(
            source.len() >= required,
            "HDR analysis source row is too short"
        );
        for (pixel, rgb) in source[..required]
            .chunks_exact(self.source_pixel_bytes)
            .zip(self.bytes.chunks_exact_mut(3 * self.channel_bytes))
        {
            for (to, index) in rgb.chunks_exact_mut(self.channel_bytes).zip(self.indices) {
                let at = index * self.channel_bytes;
                to.copy_from_slice(&pixel[at..at + self.channel_bytes]);
            }
        }
        &self.bytes
    }
}

/// Historical linear-light content representation. This preserves measurement
/// arithmetic and stored colors independently of rendering alpha semantics.
pub(crate) struct LinearAnalysisConverter {
    converter: WidenOrDecode,
    colors: Option<StoredColors>,
    matrix: Option<gamut::GamutMatrix>,
    after: Option<LegacyEotf>,
    is_linear_input: bool,
    scratch_bytes: Vec<u8>,
    scratch_f32: Vec<f32>,
}

impl LinearAnalysisConverter {
    pub(crate) fn new(from: &PixelFormat, width: u32) -> Result<Self, String> {
        let layout = from.layout();
        let color = from.color();
        let sample = layout.sample();
        let packing = layout.packing();
        let raw_tf = color.transfer().unwrap_or(Transfer::Unknown);
        let range = color.range().unwrap_or(SignalRange::Full);

        let colors = StoredColors::new(layout, width)?;
        let linear_bt709 = PixelFormat::RGBF32_LINEAR;
        let matrix = to_linear_srgb(color);

        let effective_tf = if raw_tf == Transfer::Unknown {
            if matrix.is_some() && matches!(sample, SampleType::F16 | SampleType::F32) {
                Transfer::Srgb
            } else {
                Transfer::Linear
            }
        } else {
            raw_tf
        };

        let encoded_matrix = matrix.is_some()
            && effective_tf != Transfer::Linear
            && ((sample == SampleType::U8 && effective_tf != Transfer::Srgb)
                || (sample == SampleType::U16
                    && !matches!(effective_tf, Transfer::Pq | Transfer::Hlg(_))));

        let policy = analysis_policy(true);

        let (converter, after) = if let Some(legacy_eotf) = LegacyEotf::from_transfer(effective_tf)
        {
            if encoded_matrix {
                let src_lin = rgb_format_with(sample, packing, color, Transfer::Linear, range)?;
                let dst_lin = linear_rgb_format(color, Transfer::Linear)?;
                let widen = RowPlan::build(&src_lin, &dst_lin, &policy, None)
                    .map_err(|e| format!("Linear analysis widen failed: {e:?}"))?;
                (
                    WidenOrDecode::WidenThenEotf {
                        widen,
                        eotf: LegacyEotf::Identity,
                    },
                    Some(legacy_eotf),
                )
            } else if matches!(legacy_eotf, LegacyEotf::Srgb)
                && sample == SampleType::U8
                && packing.is_full()
                && range == SignalRange::Full
            {
                (WidenOrDecode::SrgbU8Direct, None)
            } else if matches!(legacy_eotf, LegacyEotf::HlgScene)
                && sample == SampleType::U16
                && packing.is_full()
                && range == SignalRange::Full
            {
                (WidenOrDecode::HlgU16Direct, None)
            } else {
                let src_lin = rgb_format_with(sample, packing, color, Transfer::Linear, range)?;
                let dst_lin = linear_rgb_format(color, Transfer::Linear)?;
                let widen = RowPlan::build(&src_lin, &dst_lin, &policy, None)
                    .map_err(|e| format!("Linear analysis widen failed: {e:?}"))?;
                (
                    WidenOrDecode::WidenThenEotf {
                        widen,
                        eotf: legacy_eotf,
                    },
                    None,
                )
            }
        } else {
            let decode_source = rgb_format_with(sample, packing, color, effective_tf, range)?;
            let intermediate = if matrix.is_some() {
                linear_rgb_format(color, Transfer::Linear)?
            } else {
                linear_bt709
            };
            let plan = RowPlan::build(&decode_source, &intermediate, &policy, None)
                .map_err(|e| format!("Linear analysis 0.6 decode failed: {e:?}"))?;
            (WidenOrDecode::Plan06(plan), None)
        };

        let count = (width as usize)
            .checked_mul(3)
            .ok_or_else(|| "Linear analysis row width overflow".to_string())?;
        let bytes = count
            .checked_mul(4)
            .ok_or_else(|| "Linear analysis row byte size overflow".to_string())?;
        let mut scratch_bytes = Vec::new();
        scratch_bytes
            .try_reserve_exact(bytes)
            .map_err(|e| format!("Linear analysis byte scratch allocation failed: {e}"))?;
        scratch_bytes.resize(bytes, 0);

        let mut scratch_f32 = Vec::new();
        scratch_f32
            .try_reserve_exact(count)
            .map_err(|e| format!("Linear analysis f32 scratch allocation failed: {e}"))?;
        scratch_f32.resize(count, 0.0);

        Ok(Self {
            converter,
            colors,
            matrix,
            after,
            is_linear_input: effective_tf == Transfer::Linear,
            scratch_bytes,
            scratch_f32,
        })
    }

    #[inline]
    pub(crate) fn is_linear_input(&self) -> bool {
        self.is_linear_input
    }

    pub(crate) fn convert_row(&mut self, from: &[u8], to: &mut [u8], width: u32) {
        let from = if let Some(colors) = &mut self.colors {
            colors.extract(from)
        } else {
            from
        };
        let count = width as usize * 3;
        self.converter
            .exec(from, &mut self.scratch_bytes, &mut self.scratch_f32, width);
        if let Some(matrix) = &self.matrix {
            apply_matrix_f32(&mut self.scratch_f32[..count], matrix);
        }
        if let Some(after) = self.after {
            after.apply_slice(&mut self.scratch_f32[..count]);
        }
        f32_to_bytes(&self.scratch_f32[..count], &mut to[..count * 4]);
    }
}

impl core::fmt::Debug for LinearAnalysisConverter {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("LinearAnalysisConverter")
            .field("matrix", &self.matrix)
            .field("after", &self.after)
            .finish()
    }
}
