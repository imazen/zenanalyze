//! Source-direct HDR / bit-depth tier.
//!
//! All other tiers read RGB8 (via `RowStream::Native` or row-by-row
//! conversion through `zenpixels-convert::RowPlan`). That works for SDR
//! features whose threshold contract is calibrated on display-space bytes,
//! but it **destroys** the HDR signal on PQ / HLG / linear-light f32
//! sources because display conversion clips into `[0, 1]`.
//!
//! This tier reads the source samples directly from [`PixelView`] (or
//! banded [`PlanarView`] strips), decodes them respecting [`BitPacking`]
//! (`Full`, `Lsb`, `Msb`, `Shifted`) and [`SignalRange`] (`Full`, `Narrow`),
//! applies the transfer EOTF to linear nits, and measures HDR-aware and
//! gamut-downcast statistics without full-frame allocation.

use archmage::{incant, magetypes};
#[cfg(test)]
use linear_srgb::default as tf;
use zenpixels::{
    AlphaMode, BitPacking, ChannelOrder, ChromaSiting, ColorSpace, PixelFormat, PixelView,
    PixelViewMut, PlanarView, PlaneRole, PlaneView, Primaries, SampleLayout, SampleType,
    SignalRange, Transfer,
};
use zenpixels_convert::{PlanarReconstructionOptions, reconstruct_planar_into};

use crate::alpha::f16_to_f32;

/// Reference peak luminance per transfer function.
const PEAK_SRGB_NITS: f32 = 80.0;
const PEAK_PQ_NITS: f32 = 10_000.0;
const PEAK_HLG_NITS: f32 = 1_000.0;

/// Threshold above which a sample counts as "HDR".
const SDR_THRESHOLD_NITS: f32 = 100.0;

/// Output of the depth tier. Default (all-zero) is what gets written
/// when the tier is gated off.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct DepthStats {
    pub peak_nits: f32,
    pub p99_nits: f32,
    pub headroom_stops: f32,
    pub hdr_pixel_fraction: f32,
    pub wide_gamut_peak: f32,
    pub wide_gamut_fraction: f32,
    pub effective_bit_depth: u32,
    pub hdr_present: bool,
    pub gamut_coverage_srgb: f32,
    pub gamut_coverage_p3: f32,
    pub highlight_luma_mean: f32,
    pub highlight_luma_std: f32,
    pub highlight_chroma_mean: f32,
    pub highlight_chroma_std: f32,
    pub highlight_edge_count: f32,
    pub highlight_orientation_ratio: f32,
}

const HIST_BINS: usize = 256;

#[inline]
#[cfg(test)]
fn nits_to_bin(nits: f32) -> usize {
    if !nits.is_finite() || nits <= 0.0 {
        return 0;
    }
    let v = (1.0_f32 + nits).log2() / 14.0;
    let i = (v * HIST_BINS as f32) as usize;
    i.min(HIST_BINS - 1)
}

#[inline]
fn bin_to_nits(bin: usize) -> f32 {
    (((bin as f32 + 0.5) / HIST_BINS as f32) * 14.0).exp2() - 1.0
}

#[inline]
#[cfg(test)]
fn eotf(tf_kind: Transfer, signal: f32) -> f32 {
    match tf_kind {
        Transfer::Linear => signal,
        Transfer::Srgb | Transfer::Unknown => tf::srgb_to_linear(signal),
        Transfer::Bt709 | Transfer::Bt601 | Transfer::Bt2020_10bit | Transfer::Bt2020_12bit => {
            tf::bt709_to_linear(signal)
        }
        Transfer::Gamma22 => signal.max(0.0).powf(2.2),
        Transfer::Gamma28 => signal.max(0.0).powf(2.8),
        Transfer::AdobeRgb => signal.max(0.0).powf(563.0 / 256.0),
        Transfer::DciCinema => (52.37 / 48.0) * signal.max(0.0).powf(2.6),
        Transfer::Gamma(g) => signal.max(0.0).powf(g.exponent()),
        Transfer::Pq => tf::pq_to_linear(signal),
        Transfer::Hlg(_) => tf::hlg_to_linear(signal),
        _ => signal,
    }
}

/// Apply the transfer EOTF to a whole `[f32]` slice **in place** (signal →
/// linear), via linear-srgb's public auto-dispatched SIMD slices.
fn eotf_slice(tf_kind: Transfer, values: &mut [f32]) {
    use linear_srgb::default as d;
    match tf_kind {
        Transfer::Linear => {}
        Transfer::Srgb | Transfer::Unknown => d::srgb_to_linear_slice(values),
        Transfer::Bt709 | Transfer::Bt601 | Transfer::Bt2020_10bit | Transfer::Bt2020_12bit => {
            d::bt709_to_linear_slice(values);
        }
        Transfer::Gamma22 => {
            for v in values.iter_mut() {
                *v = v.max(0.0);
            }
            d::gamma_to_linear_slice(values, 2.2);
        }
        Transfer::Gamma28 => {
            for v in values.iter_mut() {
                *v = v.max(0.0);
            }
            d::gamma_to_linear_slice(values, 2.8);
        }
        Transfer::AdobeRgb => {
            for v in values.iter_mut() {
                *v = v.max(0.0);
            }
            d::gamma_to_linear_slice(values, 563.0 / 256.0);
        }
        Transfer::DciCinema => {
            for v in values.iter_mut() {
                *v = v.max(0.0);
            }
            d::gamma_to_linear_slice(values, 2.6);
            for v in values.iter_mut() {
                *v *= 52.37 / 48.0;
            }
        }
        Transfer::Gamma(g) => {
            for v in values.iter_mut() {
                *v = v.max(0.0);
            }
            d::gamma_to_linear_slice(values, g.exponent());
        }
        Transfer::Pq => d::pq_to_linear_slice(values),
        Transfer::Hlg(_) => d::hlg_to_linear_slice(values),
        _ => {}
    }
}

#[magetypes(define(f32x8), v4, v3, neon, wasm128, scalar)]
fn nits_bin_value_slice(token: Token, nits: &[f32], out: &mut [f32]) {
    const SCALE: f32 = HIST_BINS as f32 / 14.0;
    let scale = f32x8::splat_t(token, SCALE);
    let one = f32x8::splat_t(token, 1.0);
    let zero = f32x8::splat_t(token, 0.0);
    let n = nits.len();
    let nchunks = n / 8;
    for c in 0..nchunks {
        let off = c * 8;
        let arr: &[f32; 8] = nits[off..off + 8].try_into().unwrap();
        let v = (f32x8::load_t(token, arr).max(zero) + one).log2_midp() * scale;
        let mut buf = [0.0f32; 8];
        v.store(&mut buf);
        out[off..off + 8].copy_from_slice(&buf);
    }
    for i in nchunks * 8..n {
        out[i] = (1.0 + nits[i].max(0.0)).log2() * SCALE;
    }
}

#[inline]
fn peak_nits_for(tf_kind: Transfer) -> f32 {
    match tf_kind {
        Transfer::Pq => PEAK_PQ_NITS,
        Transfer::Hlg(_) => PEAK_HLG_NITS,
        _ => PEAK_SRGB_NITS,
    }
}

const M_DISPLAYP3_TO_SRGB: [[f32; 3]; 3] = [
    [1.224_940_2, -0.224_940_4, 0.000_000_0],
    [-0.042_056_9, 1.042_057_1, 0.000_000_0],
    [-0.019_637_6, -0.078_636_1, 1.098_273_7],
];
const M_BT2020_TO_SRGB: [[f32; 3]; 3] = [
    [1.660_491, -0.587_641_1, -0.072_849_9],
    [-0.124_550_5, 1.132_899_9, -0.008_349_4],
    [-0.018_150_8, -0.100_578_9, 1.118_729_7],
];
const M_ADOBERGB_TO_SRGB: [[f32; 3]; 3] = [
    [1.398_287_7, -0.398_287_8, 0.000_000_0],
    [0.000_000_0, 1.000_000_0, 0.000_000_0],
    [0.000_000_0, -0.042_969_2, 1.042_969_3],
];
const M_BT2020_TO_DISPLAYP3: [[f32; 3]; 3] = [
    [1.343_578_8, -0.282_855_8, -0.060_722_6],
    [-0.077_876_4, 1.083_393_2, -0.005_516_5],
    [0.000_307_5, -0.027_209_2, 1.026_901_8],
];
const M_IDENTITY: [[f32; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

#[inline]
fn mat3_mul(m: &[[f32; 3]; 3], r: f32, g: f32, b: f32) -> (f32, f32, f32) {
    (
        m[0][0] * r + m[0][1] * g + m[0][2] * b,
        m[1][0] * r + m[1][1] * g + m[1][2] * b,
        m[2][0] * r + m[2][1] * g + m[2][2] * b,
    )
}

/// Matrix projecting linear RGB in `color`'s primaries into linear sRGB (BT.709).
/// Keeps exact historical matrices for Bt709/DisplayP3/Bt2020/AdobeRgb and
/// derives matrices for extended `Primaries` and `CustomPrimaries`.
fn primaries_to_srgb_matrix(color: &ColorSpace) -> Option<[[f32; 3]; 3]> {
    if let Some(p) = color.primaries() {
        return match p {
            Primaries::Bt709 | Primaries::Unknown => None,
            Primaries::DisplayP3 => Some(M_DISPLAYP3_TO_SRGB),
            Primaries::Bt2020 => Some(M_BT2020_TO_SRGB),
            Primaries::AdobeRgb => Some(M_ADOBERGB_TO_SRGB),
            other => other.gamut_matrix_to(Primaries::Bt709),
        };
    }
    if let Some(cp) = color.custom_primaries() {
        return Primaries::Bt709
            .to_custom()
            .and_then(|dst| cp.gamut_matrix_to(dst));
    }
    None
}

/// Matrix projecting linear RGB in `color`'s primaries into linear Display P3.
fn primaries_to_displayp3_matrix(color: &ColorSpace) -> [[f32; 3]; 3] {
    if let Some(p) = color.primaries() {
        return match p {
            Primaries::DisplayP3 | Primaries::Bt709 | Primaries::AdobeRgb | Primaries::Unknown => {
                M_IDENTITY
            }
            Primaries::Bt2020 => M_BT2020_TO_DISPLAYP3,
            other => other
                .gamut_matrix_to(Primaries::DisplayP3)
                .unwrap_or(M_IDENTITY),
        };
    }
    if let Some(cp) = color.custom_primaries() {
        return Primaries::DisplayP3
            .to_custom()
            .and_then(|dst| cp.gamut_matrix_to(dst))
            .unwrap_or(M_IDENTITY);
    }
    M_IDENTITY
}

#[inline]
fn is_hdr_capable_tf(tf_kind: Transfer) -> bool {
    matches!(tf_kind, Transfer::Pq | Transfer::Hlg(_) | Transfer::Linear)
}

/// Extract unsigned integer code and bit depth `(code, bits)` from a `U8`/`U16`
/// sample respecting `BitPacking`.
#[inline(always)]
fn extract_int_code(sample: SampleType, packing: BitPacking, bytes: &[u8]) -> (u32, u8) {
    match sample {
        SampleType::U8 => {
            let raw = u32::from(bytes[0]);
            match packing {
                BitPacking::Full => (raw, 8),
                BitPacking::Lsb { bits } => {
                    let b = bits.get().min(8);
                    let mask = (1u32 << b) - 1;
                    (raw & mask, b)
                }
                BitPacking::Msb { bits } => {
                    let b = bits.get().min(8);
                    (raw >> (8 - b), b)
                }
                BitPacking::Shifted { bits, shift } => {
                    let b = bits.get().min(8);
                    let mask = (1u32 << b) - 1;
                    ((raw >> shift.get()) & mask, b)
                }
                _ => (raw, 8),
            }
        }
        SampleType::U16 => {
            let raw = u32::from(u16::from_le_bytes([bytes[0], bytes[1]]));
            match packing {
                BitPacking::Full => (raw, 16),
                BitPacking::Lsb { bits } => {
                    let b = bits.get().min(16);
                    let mask = if b == 16 { 0xFFFF } else { (1u32 << b) - 1 };
                    (raw & mask, b)
                }
                BitPacking::Msb { bits } => {
                    let b = bits.get().min(16);
                    (raw >> (16 - b), b)
                }
                BitPacking::Shifted { bits, shift } => {
                    let b = bits.get().min(16);
                    let mask = if b == 16 { 0xFFFF } else { (1u32 << b) - 1 };
                    ((raw >> shift.get()) & mask, b)
                }
                _ => (raw, 16),
            }
        }
        _ => (0, 8),
    }
}

/// Normalize an unsigned `bits`-wide integer code to `[0, 1]` respecting
/// [`SignalRange::Full`] vs [`SignalRange::Narrow`].
#[inline(always)]
fn normalize_code(code: u32, bits: u8, range: SignalRange) -> f32 {
    match range {
        SignalRange::Full => {
            let max = ((1u32 << bits) - 1) as f32;
            code as f32 / max
        }
        SignalRange::Narrow if bits >= 8 => {
            let shift = bits - 8;
            let lo = (16u32 << shift) as f32;
            let span = (219u32 << shift) as f32;
            ((code as f32 - lo) / span).clamp(0.0, 1.0)
        }
        _ => {
            let max = ((1u32 << bits) - 1).max(1) as f32;
            code as f32 / max
        }
    }
}

/// Decode one source sample to `[0, 1]`-normalized signal (or wider for f32/f16
/// HDR linear inputs), respecting [`BitPacking`] and [`SignalRange`].
#[inline(always)]
fn read_sample(sample: SampleType, packing: BitPacking, range: SignalRange, bytes: &[u8]) -> f32 {
    match sample {
        SampleType::U8 | SampleType::U16 => {
            let (code, bits) = extract_int_code(sample, packing, bytes);
            normalize_code(code, bits, range)
        }
        SampleType::F32 => f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
        SampleType::F16 => {
            let raw = u16::from_le_bytes([bytes[0], bytes[1]]);
            f16_to_f32(raw)
        }
        _ => 0.0,
    }
}

/// Tracker for `effective_bit_depth` over `U16` samples, supporting both
/// `BitPacking::Full` (exact 0.2.0 byte-replication + distinct-low-byte probe)
/// and `BitPacking::{Lsb, Msb, Shifted}` (exact populated bit-width capped at
/// `bits`, while still detecting 8-bit promoted content).
struct U16DepthProbe {
    packing: BitPacking,
    // Full-packing state (bit-identical to 0.2.0):
    low_byte_seen: [bool; 256],
    low_byte_distinct: u32,
    byte_replicated: bool,
    // Sub-16-bit packing state (Lsb / Msb / Shifted):
    bits: u8,
    or_codes: u32,
    shifted_8bit: bool,
    replicated_8bit: bool,
    total: u32,
}

impl U16DepthProbe {
    fn new(packing: BitPacking) -> Self {
        let bits = match packing {
            BitPacking::Lsb { bits }
            | BitPacking::Msb { bits }
            | BitPacking::Shifted { bits, .. } => bits.get().min(16),
            _ => 16,
        };
        Self {
            packing,
            low_byte_seen: [false; 256],
            low_byte_distinct: 0,
            byte_replicated: true,
            bits,
            or_codes: 0,
            shifted_8bit: true,
            replicated_8bit: true,
            total: 0,
        }
    }

    #[inline(always)]
    fn observe_bytes(&mut self, bytes: &[u8]) {
        self.total += 1;
        if self.packing.is_full() {
            let low = bytes[0];
            let high = bytes[1];
            if low != high {
                self.byte_replicated = false;
            }
            if !self.low_byte_seen[low as usize] {
                self.low_byte_seen[low as usize] = true;
                self.low_byte_distinct += 1;
            }
        } else {
            let (code, b) = extract_int_code(SampleType::U16, self.packing, bytes);
            self.or_codes |= code;
            if b > 8 {
                let extra = b - 8;
                let low_mask = (1u32 << extra) - 1;
                if (code & low_mask) != 0 {
                    self.shifted_8bit = false;
                }
                let hi8 = code >> extra;
                let expected_rep = (hi8 << extra) | (hi8 >> (8 - extra));
                if code != expected_rep {
                    self.replicated_8bit = false;
                }
            }
        }
    }

    fn finish(&self) -> u32 {
        if self.packing.is_full() {
            if self.total == 0 {
                16
            } else if self.byte_replicated {
                8
            } else {
                effective_depth_from_low_byte(self.low_byte_distinct, self.total)
            }
        } else {
            let b = u32::from(self.bits);
            if b <= 8 {
                return b;
            }
            if self.total == 0 {
                return b;
            }
            if self.shifted_8bit || self.replicated_8bit {
                return 8;
            }
            let tz = self.or_codes.trailing_zeros().min(b);
            b.saturating_sub(tz).clamp(8, b)
        }
    }
}

/// Map a [`ChannelOrder`] to color channel indices (max 3 for RGB/BGR, 1 for Gray).
fn color_channel_indices(order: ChannelOrder) -> (usize, [usize; 3]) {
    match order {
        ChannelOrder::Gray | ChannelOrder::GrayAlpha => (1, [0, 0, 0]),
        ChannelOrder::Bgr | ChannelOrder::Bgra | ChannelOrder::Bgrx => (3, [2, 1, 0]),
        ChannelOrder::Rgb | ChannelOrder::Rgba | ChannelOrder::Rgbx => (3, [0, 1, 2]),
        ChannelOrder::Oklab
        | ChannelOrder::OklabA
        | ChannelOrder::Xyz
        | ChannelOrder::XyzA
        | ChannelOrder::Perceptual3
        | ChannelOrder::Perceptual4 => (3, [0, 1, 2]),
        _ => (0, [0, 0, 0]),
    }
}

/// Shared HDR accumulator fed row-by-row with linearized color samples
/// (`nch` = 1 or 3 floats per sampled pixel).
struct HdrDepthAccumulator {
    peak_nits_unit: f32,
    hdr_capable: bool,
    nch: usize,
    m_to_srgb: Option<[[f32; 3]; 3]>,
    m_to_p3: [[f32; 3]; 3],
    trivial_gamut_bt709: bool,

    hist: [u32; HIST_BINS],
    total: u32,
    hdr_pixels: u32,
    wide_gamut_pixels: u32,
    peak_nits: f32,
    wide_gamut_peak: f32,

    hl_count: u32,
    hl_luma_sum: f64,
    hl_luma_sq: f64,
    hl_chroma_sum: f64,
    hl_chroma_sq: f64,
    hl_h_edges: u32,
    hl_v_edges: u32,

    cur_luma: Vec<f32>,
    cur_hdr: Vec<bool>,
    prev_luma: Vec<f32>,
    prev_hdr: Vec<bool>,
    nits_buf: Vec<f32>,
    binv_buf: Vec<f32>,
    srgb_in: u32,
    p3_in: u32,
}

impl HdrDepthAccumulator {
    fn new(color: &ColorSpace, tf_kind: Transfer, nch: usize, width: usize) -> Self {
        let trivial_gamut_bt709 = matches!(color.primaries(), Some(Primaries::Bt709));
        Self {
            peak_nits_unit: peak_nits_for(tf_kind),
            hdr_capable: is_hdr_capable_tf(tf_kind),
            nch,
            m_to_srgb: primaries_to_srgb_matrix(color),
            m_to_p3: primaries_to_displayp3_matrix(color),
            trivial_gamut_bt709,
            hist: [0u32; HIST_BINS],
            total: 0,
            hdr_pixels: 0,
            wide_gamut_pixels: 0,
            peak_nits: 0.0,
            wide_gamut_peak: 0.0,
            hl_count: 0,
            hl_luma_sum: 0.0,
            hl_luma_sq: 0.0,
            hl_chroma_sum: 0.0,
            hl_chroma_sq: 0.0,
            hl_h_edges: 0,
            hl_v_edges: 0,
            cur_luma: Vec::with_capacity(width),
            cur_hdr: Vec::with_capacity(width),
            prev_luma: Vec::new(),
            prev_hdr: Vec::new(),
            nits_buf: Vec::with_capacity(width),
            binv_buf: Vec::with_capacity(width),
            srgb_in: 0,
            p3_in: 0,
        }
    }

    fn process_linear_row(&mut self, lin_buf: &[f32]) {
        const WL_R: f32 = 0.2627;
        const WL_G: f32 = 0.6780;
        const WL_B: f32 = 0.0593;
        const HL_EDGE_REL: f32 = 0.10;
        const GAMUT_LO: f32 = -0.005;
        const GAMUT_HI: f32 = 1.005;
        #[inline]
        fn in_gamut(r: f32, g: f32, b: f32) -> bool {
            let range = GAMUT_LO..=GAMUT_HI;
            range.contains(&r) && range.contains(&g) && range.contains(&b)
        }

        let nch = self.nch;
        let n_pixels = lin_buf.len() / nch;
        self.nits_buf.clear();
        self.cur_luma.clear();
        self.cur_hdr.clear();

        for pi in 0..n_pixels {
            let linears = &lin_buf[pi * nch..pi * nch + nch];
            let mut linear_max = 0.0f32;
            let mut linear_min = f32::INFINITY;
            for &l in linears {
                if l > linear_max {
                    linear_max = l;
                }
                if l < linear_min {
                    linear_min = l;
                }
            }
            let linear_luma = if nch >= 3 {
                WL_R * linears[0] + WL_G * linears[1] + WL_B * linears[2]
            } else {
                linears[0]
            };

            let nits = linear_luma * self.peak_nits_unit;
            if nits > self.peak_nits {
                self.peak_nits = nits;
            }
            if linear_max > self.wide_gamut_peak {
                self.wide_gamut_peak = linear_max;
            }
            if linear_max > 1.0 {
                self.wide_gamut_pixels += 1;
            }
            let is_hl = nits > SDR_THRESHOLD_NITS;
            if is_hl {
                self.hdr_pixels += 1;
                self.hl_count += 1;
                self.hl_luma_sum += nits as f64;
                self.hl_luma_sq += (nits as f64) * (nits as f64);
                let sat = if linear_max > 1e-6 {
                    ((linear_max - linear_min) / linear_max).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                self.hl_chroma_sum += sat as f64;
                self.hl_chroma_sq += (sat as f64) * (sat as f64);
            }
            self.cur_luma.push(linear_luma);
            self.cur_hdr.push(is_hl);

            if nch >= 3 {
                if self.trivial_gamut_bt709 {
                    self.srgb_in += 1;
                    self.p3_in += 1;
                } else {
                    let (sr_r, sr_g, sr_b) = match &self.m_to_srgb {
                        Some(m) => mat3_mul(m, linears[0], linears[1], linears[2]),
                        None => (linears[0], linears[1], linears[2]),
                    };
                    if in_gamut(sr_r, sr_g, sr_b) {
                        self.srgb_in += 1;
                    }
                    let (p3_r, p3_g, p3_b) =
                        mat3_mul(&self.m_to_p3, linears[0], linears[1], linears[2]);
                    if in_gamut(p3_r, p3_g, p3_b) {
                        self.p3_in += 1;
                    }
                }
            } else {
                self.srgb_in += 1;
                self.p3_in += 1;
            }
            self.nits_buf.push(nits);
            self.total += 1;
        }

        self.binv_buf.resize(self.nits_buf.len(), 0.0);
        incant!(nits_bin_value_slice(&self.nits_buf, &mut self.binv_buf));
        for &v in &self.binv_buf {
            self.hist[(v as usize).min(HIST_BINS - 1)] += 1;
        }

        for pi in 1..self.cur_hdr.len() {
            if self.cur_hdr[pi] && self.cur_hdr[pi - 1] {
                let (a, b) = (self.cur_luma[pi], self.cur_luma[pi - 1]);
                if (a - b).abs() > HL_EDGE_REL * a.max(b).max(1e-6) {
                    self.hl_h_edges += 1;
                }
            }
        }
        if !self.prev_hdr.is_empty() {
            let n = self.cur_hdr.len().min(self.prev_hdr.len());
            for pi in 0..n {
                if self.cur_hdr[pi] && self.prev_hdr[pi] {
                    let (a, b) = (self.cur_luma[pi], self.prev_luma[pi]);
                    if (a - b).abs() > HL_EDGE_REL * a.max(b).max(1e-6) {
                        self.hl_v_edges += 1;
                    }
                }
            }
        }
        std::mem::swap(&mut self.prev_luma, &mut self.cur_luma);
        std::mem::swap(&mut self.prev_hdr, &mut self.cur_hdr);
    }

    fn finalize(self, effective_bit_depth: u32) -> DepthStats {
        if self.total == 0 {
            return DepthStats::default();
        }
        let total_f = self.total as f32;

        let target = (self.total / 100).max(1);
        let mut cum: u32 = 0;
        let mut p99_bin = 0usize;
        for b in (0..HIST_BINS).rev() {
            cum += self.hist[b];
            if cum >= target {
                p99_bin = b;
                break;
            }
        }
        let p99_nits = bin_to_nits(p99_bin).min(self.peak_nits);

        let headroom_stops = if self.peak_nits > 0.0 {
            (self.peak_nits / PEAK_SRGB_NITS).max(1.0).log2()
        } else {
            0.0
        };

        let hdr_pixel_fraction = self.hdr_pixels as f32 / total_f;
        let wide_gamut_fraction = self.wide_gamut_pixels as f32 / total_f;
        let hdr_present = self.hdr_capable
            && self.peak_nits > 1.5 * SDR_THRESHOLD_NITS
            && hdr_pixel_fraction > 0.001;
        let gamut_coverage_srgb = self.srgb_in as f32 / total_f;
        let gamut_coverage_p3 = self.p3_in as f32 / total_f;

        let (
            highlight_luma_mean,
            highlight_luma_std,
            highlight_chroma_mean,
            highlight_chroma_std,
            highlight_edge_count,
            highlight_orientation_ratio,
        ) = if self.hl_count > 0 {
            let n = self.hl_count as f64;
            let lmean = self.hl_luma_sum / n;
            let lstd = (self.hl_luma_sq / n - lmean * lmean).max(0.0).sqrt();
            let cmean = self.hl_chroma_sum / n;
            let cstd = (self.hl_chroma_sq / n - cmean * cmean).max(0.0).sqrt();
            let total_edges = (self.hl_h_edges + self.hl_v_edges) as f32;
            let edge_density = total_edges / self.hl_count as f32;
            let orient = if total_edges > 0.0 {
                self.hl_h_edges as f32 / total_edges
            } else {
                0.0
            };
            (
                lmean as f32,
                lstd as f32,
                cmean as f32,
                cstd as f32,
                edge_density,
                orient,
            )
        } else {
            (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        };

        DepthStats {
            peak_nits: self.peak_nits,
            p99_nits,
            headroom_stops,
            hdr_pixel_fraction,
            wide_gamut_peak: self.wide_gamut_peak,
            wide_gamut_fraction,
            effective_bit_depth,
            hdr_present,
            gamut_coverage_srgb,
            gamut_coverage_p3,
            highlight_luma_mean,
            highlight_luma_std,
            highlight_chroma_mean,
            highlight_chroma_std,
            highlight_edge_count,
            highlight_orientation_ratio,
        }
    }
}

fn sdr_fast_path_stats(color: &ColorSpace, effective_bit_depth: u32) -> DepthStats {
    let trivial_srgb_cover = if matches!(color.primaries(), Some(Primaries::Bt709))
        || matches!(color, ColorSpace::Gray { .. })
    {
        1.0
    } else {
        0.0
    };
    let trivial_p3_cover = if matches!(
        color.primaries(),
        Some(Primaries::Bt709 | Primaries::DisplayP3)
    ) || matches!(color, ColorSpace::Gray { .. })
    {
        1.0
    } else {
        0.0
    };
    DepthStats {
        peak_nits: PEAK_SRGB_NITS,
        p99_nits: PEAK_SRGB_NITS,
        headroom_stops: 0.0,
        hdr_pixel_fraction: 0.0,
        wide_gamut_peak: 1.0,
        wide_gamut_fraction: 0.0,
        effective_bit_depth,
        hdr_present: false,
        gamut_coverage_srgb: trivial_srgb_cover,
        gamut_coverage_p3: trivial_p3_cover,
        ..DepthStats::default()
    }
}

/// Walk source samples directly on a packed [`PixelView`], accumulating depth
/// statistics. Stride-samples rows so total walked pixels ≈ `pixel_budget`.
pub(crate) fn scan_depth(view: &PixelView<'_>, pixel_budget: usize) -> DepthStats {
    let width = view.width() as usize;
    let height = view.height() as usize;
    if width == 0 || height == 0 {
        return DepthStats::default();
    }

    let format = view.format();
    let layout = format.layout();
    let color = format.color();
    let sample = layout.sample();
    let packing = layout.packing();
    let range = color.range().unwrap_or(SignalRange::Full);

    let (nch, ch_idx) = color_channel_indices(layout.order());
    if nch == 0 {
        return DepthStats::default();
    }
    let ch_bytes = sample.byte_size();
    let bpp = layout.bytes_per_pixel();
    let tf_kind = color.transfer().unwrap_or(Transfer::Unknown);
    let hdr_capable = is_hdr_capable_tf(tf_kind);

    if !hdr_capable {
        let effective_bit_depth = match sample {
            SampleType::U8 => match packing {
                BitPacking::Lsb { bits }
                | BitPacking::Msb { bits }
                | BitPacking::Shifted { bits, .. } => u32::from(bits.get().min(8)),
                _ => 8,
            },
            SampleType::F32 => 32,
            SampleType::F16 => 16,
            SampleType::U16 => {
                sdr_u16_effective_depth(view, packing, bpp, width, height, pixel_budget)
            }
            _ => 8,
        };
        return sdr_fast_path_stats(color, effective_bit_depth);
    }

    let pixels_per_row = width.max(1);
    let target_rows = (pixel_budget / pixels_per_row).max(1).min(height);
    let row_step = (height / target_rows).max(1);

    let mut acc = HdrDepthAccumulator::new(color, tf_kind, nch, width);
    let mut lin_buf: Vec<f32> = Vec::with_capacity(width * nch);
    let probe_bits = sample == SampleType::U16;
    let mut depth_probe = U16DepthProbe::new(packing);

    let mut y = 0usize;
    while y < height {
        let row = view.row(y as u32);
        let row_pixel_stride = ((width as u32) / 1024).max(1) as usize;

        lin_buf.clear();
        let mut x = 0usize;
        while x < width {
            let off = x * bpp;
            if off + bpp > row.len() {
                break;
            }
            for &ci in &ch_idx[..nch] {
                lin_buf.push(read_sample(
                    sample,
                    packing,
                    range,
                    &row[off + ci * ch_bytes..],
                ));
            }
            if probe_bits {
                depth_probe.observe_bytes(&row[off..off + 2]);
            }
            x += row_pixel_stride;
        }

        eotf_slice(tf_kind, &mut lin_buf);
        acc.process_linear_row(&lin_buf);
        y += row_step;
    }

    let effective_bit_depth = match sample {
        SampleType::U8 => 8,
        SampleType::F32 => 32,
        SampleType::F16 => 16,
        SampleType::U16 => depth_probe.finish(),
        _ => 0,
    };

    acc.finalize(effective_bit_depth)
}

/// Probe `effective_bit_depth` on a single [`PlaneView`] (luma or R plane).
fn probe_plane_effective_depth(plane: &PlaneView<'_>, pixel_budget: usize) -> u32 {
    let pf = plane.format();
    let sample = pf.sample();
    let packing = pf.packing();
    match sample {
        SampleType::U8 => match packing {
            BitPacking::Lsb { bits }
            | BitPacking::Msb { bits }
            | BitPacking::Shifted { bits, .. } => u32::from(bits.get().min(8)),
            _ => 8,
        },
        SampleType::F32 => 32,
        SampleType::F16 => 16,
        SampleType::U16 => {
            let width = plane.width() as usize;
            let height = plane.height() as usize;
            if width == 0 || height == 0 {
                return match packing {
                    BitPacking::Lsb { bits }
                    | BitPacking::Msb { bits }
                    | BitPacking::Shifted { bits, .. } => u32::from(bits.get().min(16)),
                    _ => 16,
                };
            }
            let comps = usize::from(pf.components());
            let bpp = comps * 2;
            let pixels_per_row = width.max(1);
            let target_rows = (pixel_budget / pixels_per_row).max(1).min(height);
            let row_step = (height / target_rows).max(1);
            let row_pixel_stride = ((width as u32) / 1024).max(1) as usize;

            let mut probe = U16DepthProbe::new(packing);
            let mut y = 0usize;
            while y < height {
                let row = plane.row(y as u32);
                let mut x = 0usize;
                while x < width {
                    let off = x * bpp;
                    if off + 1 >= row.len() {
                        break;
                    }
                    probe.observe_bytes(&row[off..off + 2]);
                    x += row_pixel_stride;
                }
                y += row_step;
            }
            probe.finish()
        }
        _ => 8,
    }
}

/// Depth / HDR / gamut scan for a [`PlanarView`], without full-frame allocation.
///
/// - Probes `effective_bit_depth` directly on the primary luma/R plane
///   (respecting `BitPacking::Lsb`/`Msb`/`Shifted`/`Full`).
/// - SDR transfers take the O(1) fast path (plus cheap plane probe for `U16`).
/// - HDR transfers (`Pq`, `Hlg(_)`, `Linear`) reconstruct sampled bands into a
///   reusable single-band `RGBF32`/`RGBAF32` scratch with a `max_vy` vertical
///   halo, then feed the exact same SIMD EOTF + gamut + highlight accumulator.
pub(crate) fn scan_depth_planar(planar: &PlanarView<'_>, pixel_budget: usize) -> DepthStats {
    let width = planar.width() as usize;
    let height = planar.height() as usize;
    if width == 0 || height == 0 || planar.planes().is_empty() {
        return DepthStats::default();
    }

    let default_color = ColorSpace::SRGB;
    let color = planar.color().unwrap_or(&default_color);
    let tf_kind = color.transfer().unwrap_or(Transfer::Unknown);
    let hdr_capable = is_hdr_capable_tf(tf_kind);

    let primary_plane = planar
        .plane_by_role(PlaneRole::Y)
        .or_else(|| planar.plane_by_role(PlaneRole::R))
        .unwrap_or_else(|| planar.planes()[0]);
    let effective_bit_depth = probe_plane_effective_depth(&primary_plane, pixel_budget);

    if !hdr_capable {
        return sdr_fast_path_stats(color, effective_bit_depth);
    }

    let has_alpha = planar.plane_by_role(PlaneRole::Alpha).is_some();
    let is_mono = planar.plane_by_role(PlaneRole::Y).is_some()
        && planar.plane_by_role(PlaneRole::Cb).is_none()
        && planar.plane_by_role(PlaneRole::Cr).is_none()
        && planar.plane_by_role(PlaneRole::CbCr).is_none()
        && planar.plane_by_role(PlaneRole::CrCb).is_none();

    let dst_layout = if has_alpha {
        SampleLayout::RGBAF32
    } else {
        SampleLayout::RGBF32
    };
    let dst_alpha = if has_alpha {
        match planar.effective_alpha() {
            Some(AlphaMode::Premultiplied) => AlphaMode::Premultiplied,
            Some(AlphaMode::Opaque) => AlphaMode::Opaque,
            _ => AlphaMode::Straight,
        }
    } else {
        AlphaMode::None
    };

    let dst_color = match color {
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
        _ => ColorSpace::Rgb {
            primaries: Primaries::Bt709,
            transfer: tf_kind,
            range: SignalRange::Full,
            alpha: dst_alpha,
            diffuse_white: color.diffuse_white(),
        },
    };
    let Ok(dst_fmt) = PixelFormat::new(dst_layout, dst_color) else {
        return DepthStats::default();
    };

    let max_vy = planar
        .planes()
        .iter()
        .map(|p| u32::from(p.format().subsampling_divisors().1))
        .max()
        .unwrap_or(1)
        .max(1);
    let halo = if max_vy > 1 { max_vy } else { 0 };
    let band_rows = 16u32.div_ceil(max_vy) * max_vy;

    let recon_bpp = dst_layout.bytes_per_pixel();
    let recon_stride = width * recon_bpp;
    let max_sub_rows = (band_rows + 2 * halo) as usize;
    let mut recon_buf = vec![0u8; max_sub_rows * recon_stride];
    let opts =
        PlanarReconstructionOptions::bilinear().with_unknown_siting_fallback(ChromaSiting::Left);

    let pixels_per_row = width.max(1);
    let target_rows = (pixel_budget / pixels_per_row).max(1).min(height);
    let row_step = (height / target_rows).max(1);
    let row_pixel_stride = ((width as u32) / 1024).max(1) as usize;

    let nch = if is_mono { 1 } else { 3 };
    let mut acc = HdrDepthAccumulator::new(color, tf_kind, nch, width);
    let mut lin_buf: Vec<f32> = Vec::with_capacity(width * nch);

    let mut cached_y0 = 0u32;
    let mut cached_y1 = 0u32;
    let mut cached_sub_y0 = 0u32;

    let mut y = 0usize;
    while y < height {
        let yu = y as u32;
        if yu < cached_y0 || yu >= cached_y1 {
            let b0 = (yu / band_rows) * band_rows;
            let b1 = (b0 + band_rows).min(height as u32);
            let sub_y0 = b0.saturating_sub(halo);
            let sub_y1 = (b1 + halo).min(height as u32);
            let sub_h = sub_y1 - sub_y0;
            let Ok(sub_view) = planar.sub_rows(sub_y0, sub_h) else {
                break;
            };
            let need = (sub_h as usize) * recon_stride;
            let Ok(mut dst_mut) = PixelViewMut::new(
                &mut recon_buf[..need],
                planar.width(),
                sub_h,
                recon_stride,
                &dst_fmt,
            ) else {
                break;
            };
            if reconstruct_planar_into(&sub_view, &mut dst_mut, &opts).is_err() {
                break;
            }
            cached_y0 = b0;
            cached_y1 = b1;
            cached_sub_y0 = sub_y0;
        }

        let local_row = (yu - cached_sub_y0) as usize;
        let row = &recon_buf[local_row * recon_stride..(local_row + 1) * recon_stride];

        lin_buf.clear();
        let mut x = 0usize;
        while x < width {
            let off = x * recon_bpp;
            for c in 0..nch {
                let b = &row[off + c * 4..off + c * 4 + 4];
                lin_buf.push(f32::from_ne_bytes([b[0], b[1], b[2], b[3]]));
            }
            x += row_pixel_stride;
        }

        eotf_slice(tf_kind, &mut lin_buf);
        acc.process_linear_row(&lin_buf);
        y += row_step;
    }

    acc.finalize(effective_bit_depth)
}

#[inline]
fn effective_depth_from_low_byte(distinct: u32, total: u32) -> u32 {
    if total < 64 {
        return 16;
    }
    match distinct {
        0..=15 => 8,
        16..=63 => 10,
        64..=191 => 12,
        _ => 14,
    }
}

fn sdr_u16_effective_depth(
    view: &PixelView<'_>,
    packing: BitPacking,
    bpp: usize,
    width: usize,
    height: usize,
    pixel_budget: usize,
) -> u32 {
    let pixels_per_row = width.max(1);
    let target_rows = (pixel_budget / pixels_per_row).max(1).min(height);
    let row_step = (height / target_rows).max(1);
    let row_pixel_stride = ((width as u32) / 1024).max(1) as usize;
    let mut probe = U16DepthProbe::new(packing);
    let mut y = 0usize;
    while y < height {
        let row = view.row(y as u32);
        let mut x = 0usize;
        while x < width {
            let off = x * bpp;
            if off + 1 >= row.len() {
                break;
            }
            probe.observe_bytes(&row[off..off + 2]);
            x += row_pixel_stride;
        }
        y += row_step;
    }
    probe.finish()
}

#[cfg(test)]
mod tests {
    use super::*;
    use zenpixels::{HlgMode, MatrixCoefficients, PlanarBuf, PlaneBuf, PlaneFormat};

    #[test]
    fn pq_eotf_strategy_perf() {
        use std::time::Instant;
        let tf_kind = Transfer::Pq;
        const NSAMPLES: usize = 300_000;
        let samples: Vec<u16> = (0..NSAMPLES)
            .map(|i| ((i as u64 * 2_654_435 + 1) % 65536) as u16)
            .collect();
        const ITERS: u32 = 20;
        let (mut t_pp, mut t_lut, mut t_simd) = (0u128, 0u128, 0u128);
        let mut sink = 0.0f32;
        for _ in 0..ITERS {
            let a = Instant::now();
            let mut s = 0.0f32;
            for &v in &samples {
                s += eotf(tf_kind, v as f32 / 65535.0);
            }
            t_pp += a.elapsed().as_nanos();
            sink += s;

            let b = Instant::now();
            let mut lut = vec![0.0f32; 65536];
            for (i, e) in lut.iter_mut().enumerate() {
                *e = eotf(tf_kind, i as f32 / 65535.0);
            }
            let mut s2 = 0.0f32;
            for &v in &samples {
                s2 += lut[v as usize];
            }
            t_lut += b.elapsed().as_nanos();
            sink += s2;

            let c = Instant::now();
            let mut buf: Vec<f32> = samples.iter().map(|&v| v as f32 / 65535.0).collect();
            linear_srgb::default::pq_to_linear_slice(&mut buf);
            sink += buf.iter().copied().sum::<f32>();
            t_simd += c.elapsed().as_nanos();
        }
        let per = |t: u128| t as f64 / (ITERS as f64 * NSAMPLES as f64);
        println!(
            "PQEOTFPERF ns/sample: scalar={:.2} lut_incl_build={:.2} simd_slice={:.2}  \
             (lut {:.2}x, simd {:.2}x)  sink={sink}",
            per(t_pp),
            per(t_lut),
            per(t_simd),
            per(t_pp) / per(t_lut).max(1e-9),
            per(t_pp) / per(t_simd).max(1e-9),
        );
        assert!(sink.is_finite());
    }

    #[test]
    fn hdr_depth_scan_perf() {
        use std::time::Instant;
        let (w, h) = (1024usize, 1024usize);
        let fmt = PixelFormat::new(
            SampleLayout::RGB16,
            ColorSpace::Rgb {
                primaries: Primaries::Bt709,
                transfer: Transfer::Pq,
                range: SignalRange::Full,
                alpha: AlphaMode::None,
                diffuse_white: None,
            },
        )
        .unwrap();
        let mut buf = vec![0u8; w * h * 6];
        for (i, px) in buf.chunks_exact_mut(2).enumerate() {
            let v = ((i as u64 * 2_654_435 + 1) % 65536) as u16;
            px.copy_from_slice(&v.to_le_bytes());
        }
        let v = PixelView::new(&buf, w as u32, h as u32, w * 6, &fmt).unwrap();
        let npx = (w * h) as f64;
        const ITERS: u32 = 30;
        let mut t = 0u128;
        let mut sink = 0.0f32;
        for _ in 0..ITERS {
            let a = Instant::now();
            let d = scan_depth(&v, 500_000);
            t += a.elapsed().as_nanos();
            sink += d.peak_nits + d.p99_nits;
        }
        let sampled = 500_000u32.min((w * h) as u32);
        let nits_vals: Vec<f32> = (0..sampled).map(|i| (i % 10000) as f32).collect();
        let mut t_log = 0u128;
        let mut bsink = 0usize;
        for _ in 0..ITERS {
            let a = Instant::now();
            for &n in &nits_vals {
                bsink += nits_to_bin(n);
            }
            t_log += a.elapsed().as_nanos();
        }
        println!(
            "HDRDEPTHPERF 1MP PQ-u16: scan_total={:.2} ns/px | nits_to_bin_log2={:.2} ns/sampled-px (~{:.2} ns/px)  sink={sink} {bsink}",
            t as f64 / (ITERS as f64 * npx),
            t_log as f64 / (ITERS as f64 * sampled as f64),
            t_log as f64 / (ITERS as f64 * npx),
        );
        assert!(sink.is_finite());
    }

    #[test]
    fn sdr_fast_path_consistent_across_u8_and_u16() {
        let buf8 = vec![128u8; 32 * 32 * 3];
        let v8 = PixelView::new(&buf8, 32, 32, 32 * 3, &zenpixels::formats::RGB8_SRGB).unwrap();
        let d8 = scan_depth(&v8, 100_000);
        let buf16: Vec<u8> = buf8
            .iter()
            .flat_map(|&b| ((b as u16) * 257).to_le_bytes())
            .collect();
        let v16 = PixelView::new(&buf16, 32, 32, 32 * 6, &zenpixels::formats::RGB16_SRGB).unwrap();
        let d16 = scan_depth(&v16, 100_000);
        assert_eq!(d8.peak_nits, d16.peak_nits);
        assert_eq!(d16.effective_bit_depth, 8);
    }

    #[test]
    fn solid_white_srgb_u8_at_sdr_reference() {
        let buf = vec![255u8; 32 * 32 * 3];
        let v = PixelView::new(&buf, 32, 32, 32 * 3, &zenpixels::formats::RGB8_SRGB).unwrap();
        let d = scan_depth(&v, 100_000);
        assert_eq!(d.peak_nits, PEAK_SRGB_NITS);
        assert_eq!(d.hdr_pixel_fraction, 0.0);
        assert!(!d.hdr_present);
    }

    #[test]
    fn solid_pq_full_signal_is_high_dynamic_range() {
        let mut buf = vec![0u8; 32 * 32 * 3 * 4];
        let one = 1.0_f32.to_le_bytes();
        for px in buf.chunks_exact_mut(12) {
            px[0..4].copy_from_slice(&one);
            px[4..8].copy_from_slice(&one);
            px[8..12].copy_from_slice(&one);
        }
        let fmt = PixelFormat::RGBF32_LINEAR
            .with_transfer(Transfer::Pq)
            .unwrap();
        let v = PixelView::new(&buf, 32, 32, 32 * 12, &fmt).unwrap();
        let d = scan_depth(&v, 100_000);
        assert!((d.peak_nits - 10_000.0).abs() < 5.0, "peak={}", d.peak_nits);
        assert!(d.headroom_stops > 6.0);
        assert_eq!(d.hdr_pixel_fraction, 1.0);
        assert!(d.hdr_present);
    }

    #[test]
    fn solid_hlg_full_signal_is_hdr_at_1000_nits() {
        let mut buf = vec![0u8; 16 * 16 * 12];
        let one = 1.0_f32.to_le_bytes();
        for px in buf.chunks_exact_mut(12) {
            px[0..4].copy_from_slice(&one);
            px[4..8].copy_from_slice(&one);
            px[8..12].copy_from_slice(&one);
        }
        let fmt = PixelFormat::RGBF32_LINEAR
            .with_transfer(Transfer::Hlg(HlgMode::Scene))
            .unwrap();
        let v = PixelView::new(&buf, 16, 16, 16 * 12, &fmt).unwrap();
        let d = scan_depth(&v, 100_000);
        assert!((d.peak_nits - 1_000.0).abs() < 1.0, "peak={}", d.peak_nits);
        assert!(d.hdr_present);
    }

    #[test]
    fn linear_f32_above_one_is_wide_gamut_signal() {
        let mut buf = vec![0u8; 16 * 16 * 12];
        let two = 2.0_f32.to_le_bytes();
        for px in buf.chunks_exact_mut(12) {
            px[0..4].copy_from_slice(&two);
            px[4..8].copy_from_slice(&two);
            px[8..12].copy_from_slice(&two);
        }
        let v = PixelView::new(&buf, 16, 16, 16 * 12, &zenpixels::formats::RGBF32_LINEAR).unwrap();
        let d = scan_depth(&v, 100_000);
        assert!((d.wide_gamut_peak - 2.0).abs() < 1e-3);
        assert_eq!(d.wide_gamut_fraction, 1.0);
    }

    #[test]
    fn u8_promoted_u16_reads_as_8bit_effective_depth() {
        let mut buf = vec![0u8; 16 * 16 * 6];
        for (i, px) in buf.chunks_exact_mut(2).enumerate() {
            let v = ((i % 4) * 64) as u8;
            let u = (v as u16) * 257;
            px.copy_from_slice(&u.to_le_bytes());
        }
        let v = PixelView::new(&buf, 16, 16, 16 * 6, &zenpixels::formats::RGB16_SRGB).unwrap();
        let d = scan_depth(&v, 100_000);
        assert_eq!(d.effective_bit_depth, 8);
    }

    #[test]
    fn genuine_16bit_u16_reads_as_high_effective_depth() {
        let mut buf = vec![0u8; 64 * 64 * 6];
        let mut state = 0xC001_u32;
        for px in buf.chunks_exact_mut(2) {
            state = state.wrapping_mul(1_103_515_245).wrapping_add(12345);
            let u = (state & 0xFFFF) as u16;
            px.copy_from_slice(&u.to_le_bytes());
        }
        let v = PixelView::new(&buf, 64, 64, 64 * 6, &zenpixels::formats::RGB16_SRGB).unwrap();
        let d = scan_depth(&v, 100_000);
        assert!(d.effective_bit_depth >= 14, "got {}", d.effective_bit_depth);
    }

    #[test]
    fn lsb_10bit_and_12bit_pq_and_narrow_range_depth_accuracy() {
        // 10-bit LSB PQ at peak (1023) -> 10,000 nits, effective_bit_depth = 10
        let (w, h) = (32u32, 32u32);
        let mut raw = Vec::with_capacity((w * h * 6) as usize);
        for i in 0..(w * h) {
            let code: u16 = if i == 0 { 1023 } else { (i % 1024) as u16 };
            for _ in 0..3 {
                raw.extend_from_slice(&code.to_le_bytes());
            }
        }
        let layout10 = SampleLayout::RGB16
            .try_with_packing(BitPacking::lsb(10).unwrap())
            .unwrap();
        let fmt10 = PixelFormat::new(layout10, ColorSpace::BT2100_PQ).unwrap();
        let v10 = PixelView::new(&raw, w, h, (w * 6) as usize, &fmt10).unwrap();
        let d10 = scan_depth(&v10, 100_000);
        assert_eq!(d10.effective_bit_depth, 10, "10-bit LSB should report 10");
        assert!(
            (d10.peak_nits - 10_000.0).abs() < 10.0,
            "10-bit LSB peak 1023 should be ~10000 nits, got {}",
            d10.peak_nits
        );
        assert!(d10.hdr_present);

        // 10-bit LSB Narrow-range PQ at studio peak 235<<2 = 940 -> 10,000 nits!
        let mut raw_narrow = Vec::with_capacity((w * h * 6) as usize);
        for i in 0..(w * h) {
            let code: u16 = if i % 2 == 0 {
                940
            } else {
                64 + ((i % 876) as u16)
            };
            for _ in 0..3 {
                raw_narrow.extend_from_slice(&code.to_le_bytes());
            }
        }
        let fmt10_narrow = fmt10.clone().with_range(SignalRange::Narrow).unwrap();
        let vn = PixelView::new(&raw_narrow, w, h, (w * 6) as usize, &fmt10_narrow).unwrap();
        let dn = scan_depth(&vn, 100_000);
        assert_eq!(dn.effective_bit_depth, 10);
        assert!(
            (dn.peak_nits - 10_000.0).abs() < 10.0,
            "narrow 10-bit code 940 must map to 10000 nits, got {}",
            dn.peak_nits
        );

        // 8-bit promoted into 10-bit LSB (v << 2) -> effective_bit_depth == 8
        let mut raw_prom = Vec::with_capacity((w * h * 6) as usize);
        for i in 0..(w * h) {
            let code = ((i % 256) as u16) << 2;
            for _ in 0..3 {
                raw_prom.extend_from_slice(&code.to_le_bytes());
            }
        }
        let vp = PixelView::new(&raw_prom, w, h, (w * 6) as usize, &fmt10).unwrap();
        let dp = scan_depth(&vp, 100_000);
        assert_eq!(
            dp.effective_bit_depth, 8,
            "8-bit promoted into 10-bit must read 8"
        );

        // 12-bit LSB -> effective_bit_depth == 12
        let mut raw12 = Vec::with_capacity((w * h * 6) as usize);
        for i in 0..(w * h) {
            let code = (i % 4096) as u16;
            for _ in 0..3 {
                raw12.extend_from_slice(&code.to_le_bytes());
            }
        }
        let layout12 = SampleLayout::RGB16
            .try_with_packing(BitPacking::lsb(12).unwrap())
            .unwrap();
        let fmt12 = PixelFormat::new(layout12, ColorSpace::SRGB).unwrap();
        let v12 = PixelView::new(&raw12, w, h, (w * 6) as usize, &fmt12).unwrap();
        let d12 = scan_depth(&v12, 100_000);
        assert_eq!(d12.effective_bit_depth, 12);
    }

    #[test]
    fn planar_10bit_pq_depth_scan_reports_hdr_and_10bit_depth() {
        let (w, h) = (32u32, 32u32);
        let cw = w / 2;
        let ch = h / 2;
        let p10 = BitPacking::lsb(10).unwrap();
        let y_fmt = PlaneFormat::new(PlaneRole::Y, SampleType::U16)
            .try_with_packing(p10)
            .unwrap();
        let cb_fmt = PlaneFormat::new(PlaneRole::Cb, SampleType::U16)
            .try_with_packing(p10)
            .unwrap()
            .with_subsampling_420();
        let cr_fmt = PlaneFormat::new(PlaneRole::Cr, SampleType::U16)
            .try_with_packing(p10)
            .unwrap()
            .with_subsampling_420();

        // Neutral gray ramp from studio black (64) to peak white (940) in 10-bit narrow PQ
        let mut y_data = Vec::with_capacity((w * h) as usize);
        for i in 0..(w * h) {
            y_data.push(if i < (w * h) / 2 { 940u16 } else { 513u16 });
        }
        let cb_data = vec![512u16; (cw * ch) as usize];
        let cr_data = vec![512u16; (cw * ch) as usize];

        let p = PlanarBuf::new(
            w,
            h,
            vec![
                PlaneBuf::from_samples(y_data, w, h, y_fmt).unwrap(),
                PlaneBuf::from_samples(cb_data, cw, ch, cb_fmt).unwrap(),
                PlaneBuf::from_samples(cr_data, cw, ch, cr_fmt).unwrap(),
            ],
        )
        .unwrap()
        .with_color(ColorSpace::BT2100_PQ)
        .with_matrix_coefficients(MatrixCoefficients::BT2020_NCL)
        .with_range_override(SignalRange::Narrow)
        .with_chroma_siting(ChromaSiting::Left);

        let d = scan_depth_planar(&p.as_view(), 100_000);
        assert_eq!(d.effective_bit_depth, 10);
        assert!(
            (d.peak_nits - 10_000.0).abs() < 25.0,
            "planar 10-bit PQ peak={}",
            d.peak_nits
        );
        assert!(d.hdr_present);
        assert!(d.hdr_pixel_fraction > 0.4);
    }
}
