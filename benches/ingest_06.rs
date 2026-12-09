//! `zenpixels 0.6` ingest & optimization benchmark suite (`zenbench`).
//!
//! Benchmarks:
//! 1. Packed `PixelView` fast paths vs converting paths (RGB8, strided RGB8,
//!    RGBA8, BGRA8, BGR8, Gray8, RGB16, RGB16-PQ, RGBF32-Linear).
//! 2. O(1) `SampleClaims` short-circuits (`all_opaque`, `all_grayscale`).
//! 3. Seam-free banded `PlanarView` streaming vs full-frame `reconstruct_to_buf`
//!    + `analyze_features` on I420 8-bit & 10-bit LSB at 1024² and 4096².
//!
//! Run: `cargo bench --bench ingest_06 --features api,hdr`

use zenanalyze::feature::{AnalysisFeature, AnalysisQuery, FeatureSet};
use zenbench::prelude::*;
use zenpixels::{
    BitPacking, ChromaSiting, ColorSpace, MatrixCoefficients, PixelFormat, PixelView, PlanarBuf,
    PlaneBuf, PlaneFormat, PlaneRole, SampleClaims, SampleLayout, SampleType, SignalRange,
};
use zenpixels_convert::{PlanarReconstructionOptions, reconstruct_planar_to_buf};

fn make_rgb(w: usize, h: usize) -> Vec<u8> {
    let mut rgb = vec![0u8; w * h * 3];
    let mut state = 0x9e37_79b9u32;
    for y in 0..h {
        for x in 0..w {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let patch = ((x / 32 + y / 32) & 3) as u8;
            let i = (y * w + x) * 3;
            rgb[i] = ((state >> 24) as u8).wrapping_add(patch.wrapping_mul(40));
            rgb[i + 1] = ((state >> 16) as u8).wrapping_add(patch.wrapping_mul(80));
            rgb[i + 2] = ((state >> 8) as u8).wrapping_add(patch.wrapping_mul(120));
        }
    }
    rgb
}

fn make_planar_i420_u8(w: u32, h: u32) -> PlanarBuf {
    let cw = w.div_ceil(2);
    let ch = h.div_ceil(2);
    let mut state = 0x1234_5678u32;
    let mut y = vec![0u8; (w * h) as usize];
    for b in &mut y {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        *b = (16 + ((state >> 24) % 220)) as u8;
    }
    let mut cb = vec![0u8; (cw * ch) as usize];
    let mut cr = vec![0u8; (cw * ch) as usize];
    for (b, r) in cb.iter_mut().zip(cr.iter_mut()) {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        *b = (64 + ((state >> 24) % 128)) as u8;
        *r = (64 + ((state >> 16) % 128)) as u8;
    }
    PlanarBuf::new(
        w,
        h,
        vec![
            PlaneBuf::from_samples(y, w, h, PlaneFormat::new(PlaneRole::Y, SampleType::U8))
                .unwrap(),
            PlaneBuf::from_samples(
                cb,
                cw,
                ch,
                PlaneFormat::new(PlaneRole::Cb, SampleType::U8).with_subsampling_420(),
            )
            .unwrap(),
            PlaneBuf::from_samples(
                cr,
                cw,
                ch,
                PlaneFormat::new(PlaneRole::Cr, SampleType::U8).with_subsampling_420(),
            )
            .unwrap(),
        ],
    )
    .unwrap()
    .with_color(ColorSpace::SRGB)
    .with_matrix_coefficients(MatrixCoefficients::BT709)
    .with_range_override(SignalRange::Narrow)
    .with_chroma_siting(ChromaSiting::Left)
}

fn make_planar_i420_10bit(w: u32, h: u32) -> PlanarBuf {
    let cw = w.div_ceil(2);
    let ch = h.div_ceil(2);
    let p10 = BitPacking::lsb(10).unwrap();
    let mut state = 0x9876_5432u32;
    let mut y = vec![0u16; (w * h) as usize];
    for s in &mut y {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        *s = (64 + ((state >> 22) % 876)) as u16;
    }
    let mut cb = vec![0u16; (cw * ch) as usize];
    let mut cr = vec![0u16; (cw * ch) as usize];
    for (b, r) in cb.iter_mut().zip(cr.iter_mut()) {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        *b = (256 + ((state >> 22) % 512)) as u16;
        *r = (256 + ((state >> 12) % 512)) as u16;
    }
    PlanarBuf::new(
        w,
        h,
        vec![
            PlaneBuf::from_samples(
                y,
                w,
                h,
                PlaneFormat::new(PlaneRole::Y, SampleType::U16)
                    .try_with_packing(p10)
                    .unwrap(),
            )
            .unwrap(),
            PlaneBuf::from_samples(
                cb,
                cw,
                ch,
                PlaneFormat::new(PlaneRole::Cb, SampleType::U16)
                    .try_with_packing(p10)
                    .unwrap()
                    .with_subsampling_420(),
            )
            .unwrap(),
            PlaneBuf::from_samples(
                cr,
                cw,
                ch,
                PlaneFormat::new(PlaneRole::Cr, SampleType::U16)
                    .try_with_packing(p10)
                    .unwrap()
                    .with_subsampling_420(),
            )
            .unwrap(),
        ],
    )
    .unwrap()
    .with_color(ColorSpace::SRGB)
    .with_matrix_coefficients(MatrixCoefficients::BT709)
    .with_range_override(SignalRange::Narrow)
    .with_chroma_siting(ChromaSiting::Left)
}

fn bench_ingest(suite: &mut Suite) {
    let w = 1024usize;
    let h = 1024usize;
    let query: &'static AnalysisQuery =
        Box::leak(Box::new(AnalysisQuery::new(FeatureSet::SUPPORTED)));

    // 1. Packed PixelView formats at 1024x1024
    let rgb: &'static [u8] = Box::leak(make_rgb(w, h).into_boxed_slice());
    let strided_stride = w * 3 + 64;
    let mut strided_vec = vec![0u8; strided_stride * h];
    for y in 0..h {
        strided_vec[y * strided_stride..y * strided_stride + w * 3]
            .copy_from_slice(&rgb[y * w * 3..(y + 1) * w * 3]);
    }
    let strided_rgb: &'static [u8] = Box::leak(strided_vec.into_boxed_slice());

    let rgba: &'static [u8] = Box::leak(
        rgb.chunks_exact(3)
            .flat_map(|p| [p[0], p[1], p[2], 255u8])
            .collect::<Vec<_>>()
            .into_boxed_slice(),
    );
    let bgra: &'static [u8] = Box::leak(
        rgb.chunks_exact(3)
            .flat_map(|p| [p[2], p[1], p[0], 255u8])
            .collect::<Vec<_>>()
            .into_boxed_slice(),
    );
    let bgr: &'static [u8] = Box::leak(
        rgb.chunks_exact(3)
            .flat_map(|p| [p[2], p[1], p[0]])
            .collect::<Vec<_>>()
            .into_boxed_slice(),
    );
    let gray: &'static [u8] = Box::leak(
        rgb.chunks_exact(3)
            .map(|p| p[1])
            .collect::<Vec<_>>()
            .into_boxed_slice(),
    );
    let rgb16: &'static [u8] = Box::leak(
        rgb.iter()
            .flat_map(|&c| ((c as u16) * 257).to_le_bytes())
            .collect::<Vec<_>>()
            .into_boxed_slice(),
    );
    let rgbf32: &'static [u8] = Box::leak(
        rgb.iter()
            .flat_map(|&c| (c as f32 / 255.0).to_ne_bytes())
            .collect::<Vec<_>>()
            .into_boxed_slice(),
    );

    suite.compare("ingest/packed_1024", |g| {
        g.throughput(Throughput::Elements((w * h) as u64));
        g.bench("rgb8_native", move |b| {
            b.iter(|| {
                let v = PixelView::new(
                    rgb,
                    w as u32,
                    h as u32,
                    w * 3,
                    &zenpixels::formats::RGB8_SRGB,
                )
                .unwrap();
                zenanalyze::analyze_features(v, query).unwrap()
            })
        });
        g.bench("rgb8_strided", move |b| {
            b.iter(|| {
                let v = PixelView::new(
                    strided_rgb,
                    w as u32,
                    h as u32,
                    strided_stride,
                    &zenpixels::formats::RGB8_SRGB,
                )
                .unwrap();
                zenanalyze::analyze_features(v, query).unwrap()
            })
        });
        g.bench("rgba8_garb", move |b| {
            b.iter(|| {
                let v = PixelView::new(
                    rgba,
                    w as u32,
                    h as u32,
                    w * 4,
                    &zenpixels::formats::RGBA8_SRGB,
                )
                .unwrap();
                zenanalyze::analyze_features(v, query).unwrap()
            })
        });
        g.bench("bgra8_garb", move |b| {
            b.iter(|| {
                let v = PixelView::new(
                    bgra,
                    w as u32,
                    h as u32,
                    w * 4,
                    &zenpixels::formats::BGRA8_SRGB,
                )
                .unwrap();
                zenanalyze::analyze_features(v, query).unwrap()
            })
        });
        g.bench("bgr8_garb", move |b| {
            b.iter(|| {
                let v = PixelView::new(
                    bgr,
                    w as u32,
                    h as u32,
                    w * 3,
                    &zenpixels::formats::BGR8_SRGB,
                )
                .unwrap();
                zenanalyze::analyze_features(v, query).unwrap()
            })
        });
        g.bench("gray8_simd", move |b| {
            b.iter(|| {
                let v =
                    PixelView::new(gray, w as u32, h as u32, w, &zenpixels::formats::GRAY8_SRGB)
                        .unwrap();
                zenanalyze::analyze_features(v, query).unwrap()
            })
        });
        g.bench("rgb16_rowplan", move |b| {
            b.iter(|| {
                let v = PixelView::new(
                    rgb16,
                    w as u32,
                    h as u32,
                    w * 6,
                    &zenpixels::formats::RGB16_SRGB,
                )
                .unwrap();
                zenanalyze::analyze_features(v, query).unwrap()
            })
        });
        g.bench("rgb16_pq_hdr", move |b| {
            b.iter(|| {
                let v = PixelView::new(
                    rgb16,
                    w as u32,
                    h as u32,
                    w * 6,
                    &zenpixels::formats::RGB16_BT2100_PQ,
                )
                .unwrap();
                zenanalyze::analyze_features(v, query).unwrap()
            })
        });
        g.bench("rgbf32_linear", move |b| {
            b.iter(|| {
                let v = PixelView::new(
                    rgbf32,
                    w as u32,
                    h as u32,
                    w * 12,
                    &zenpixels::formats::RGBF32_LINEAR,
                )
                .unwrap();
                zenanalyze::analyze_features(v, query).unwrap()
            })
        });
    });

    // 2. SampleClaims O(1) short-circuits (alpha + grayscale)
    let alpha_query: &'static AnalysisQuery = Box::leak(Box::new(AnalysisQuery::new(
        FeatureSet::just(AnalysisFeature::AlphaPresent)
            .with(AnalysisFeature::AlphaUsedFraction)
            .with(AnalysisFeature::AlphaBimodalScore),
    )));
    suite.compare("ingest/claims_alpha_1024", |g| {
        g.throughput(Throughput::Elements((w * h) as u64));
        g.bench("unclaimed_scan", move |b| {
            b.iter(|| {
                let v = PixelView::new(
                    rgba,
                    w as u32,
                    h as u32,
                    w * 4,
                    &zenpixels::formats::RGBA8_SRGB,
                )
                .unwrap();
                zenanalyze::analyze_features(v, alpha_query).unwrap()
            })
        });
        g.bench("claimed_all_opaque", move |b| {
            b.iter(|| {
                let v = PixelView::new(
                    rgba,
                    w as u32,
                    h as u32,
                    w * 4,
                    &zenpixels::formats::RGBA8_SRGB,
                )
                .unwrap()
                .with_assumed_claims(SampleClaims::NONE.with_all_opaque(true));
                zenanalyze::analyze_features(v, alpha_query).unwrap()
            })
        });
    });

    let gray_rgb: &'static [u8] = Box::leak(
        gray.iter()
            .flat_map(|&g| [g, g, g])
            .collect::<Vec<_>>()
            .into_boxed_slice(),
    );
    let gray_query: &'static AnalysisQuery = Box::leak(Box::new(AnalysisQuery::new(
        FeatureSet::just(AnalysisFeature::IsGrayscale).with(AnalysisFeature::GrayscaleScore),
    )));
    suite.compare("ingest/claims_grayscale_1024", |g| {
        g.throughput(Throughput::Elements((w * h) as u64));
        g.bench("rgb8_unclaimed_gray", move |b| {
            b.iter(|| {
                let v = PixelView::new(
                    gray_rgb,
                    w as u32,
                    h as u32,
                    w * 3,
                    &zenpixels::formats::RGB8_SRGB,
                )
                .unwrap();
                zenanalyze::analyze_features(v, gray_query).unwrap()
            })
        });
        g.bench("rgb8_claimed_all_gray", move |b| {
            b.iter(|| {
                let v = PixelView::new(
                    gray_rgb,
                    w as u32,
                    h as u32,
                    w * 3,
                    &zenpixels::formats::RGB8_SRGB,
                )
                .unwrap()
                .with_assumed_claims(SampleClaims::NONE.with_all_grayscale(true));
                zenanalyze::analyze_features(v, gray_query).unwrap()
            })
        });
        g.bench("gray8_native_mono", move |b| {
            b.iter(|| {
                let v =
                    PixelView::new(gray, w as u32, h as u32, w, &zenpixels::formats::GRAY8_SRGB)
                        .unwrap();
                zenanalyze::analyze_features(v, gray_query).unwrap()
            })
        });
    });

    // 3. PlanarView I420 8-bit & 10-bit banded streaming vs full-frame convert at 1024² and 4096²
    let opts =
        PlanarReconstructionOptions::bilinear().with_unknown_siting_fallback(ChromaSiting::Left);
    for &(label, side) in &[("1024", 1024u32), ("4096", 4096u32)] {
        let p8: &'static PlanarBuf = Box::leak(Box::new(make_planar_i420_u8(side, side)));
        let p10: &'static PlanarBuf = Box::leak(Box::new(make_planar_i420_10bit(side, side)));
        // Use a realistic codec query (T1+T2+T3 without full-image palette) AND full SUPPORTED
        let codec_q: &'static AnalysisQuery = Box::leak(Box::new(AnalysisQuery::new(
            FeatureSet::just(AnalysisFeature::Variance)
                .with(AnalysisFeature::EdgeDensity)
                .with(AnalysisFeature::ChromaComplexity)
                .with(AnalysisFeature::CbSharpness)
                .with(AnalysisFeature::CrSharpness)
                .with(AnalysisFeature::DctCompressibilityY),
        )));
        suite.compare(format!("ingest/planar_i420_u8_{label}"), |g| {
            g.throughput(Throughput::Elements(u64::from(side) * u64::from(side)));
            g.bench("banded_codec_q", move |b| {
                b.iter(|| zenanalyze::analyze_planar(&p8.as_view(), codec_q).unwrap())
            });
            g.bench("full_frame_codec_q", move |b| {
                b.iter(|| {
                    let full = reconstruct_planar_to_buf(&p8.as_view(), SampleLayout::RGB8, &opts)
                        .unwrap();
                    zenanalyze::analyze_features(full.as_view(), codec_q).unwrap()
                })
            });
            g.bench("banded_supported", move |b| {
                b.iter(|| zenanalyze::analyze_planar(&p8.as_view(), query).unwrap())
            });
            g.bench("full_frame_supported", move |b| {
                b.iter(|| {
                    let full = reconstruct_planar_to_buf(&p8.as_view(), SampleLayout::RGB8, &opts)
                        .unwrap();
                    zenanalyze::analyze_features(full.as_view(), query).unwrap()
                })
            });
        });

        suite.compare(format!("ingest/planar_i420_10bit_{label}"), |g| {
            g.throughput(Throughput::Elements(u64::from(side) * u64::from(side)));
            g.bench("banded_codec_q", move |b| {
                b.iter(|| zenanalyze::analyze_planar(&p10.as_view(), codec_q).unwrap())
            });
            g.bench("full_frame_codec_q", move |b| {
                b.iter(|| {
                    let full = reconstruct_planar_to_buf(&p10.as_view(), SampleLayout::RGB8, &opts)
                        .unwrap();
                    zenanalyze::analyze_features(full.as_view(), codec_q).unwrap()
                })
            });
        });
    }
    let _ = PixelFormat::RGB8_SRGB;
}

zenbench::main!(bench_ingest);
