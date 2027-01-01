use zenanalyze::feature::{AnalysisFeature, AnalysisQuery, FeatureSet};
use zenpixels::{
    AlphaMode, ChromaSiting, Color, ColorSpace, HlgMode, ImageSignalView, MatrixCoefficients,
    PixelFormat, PixelView, PlanarBuf, PlaneBuf, PlaneFormat, PlaneRole, Primaries, SampleClaims,
    SampleLayout, SampleType, SignalRange, Transfer, formats,
};
use zenpixels_convert::{
    Accelerators, AlphaPolicy, ConvertPolicy, PixelPlan, reconstruct_planar_to_buf,
};

fn make_sharp_text_rgb(w: usize, h: usize, fg: [u8; 3], bg: [u8; 3]) -> Vec<u8> {
    let mut rgb = vec![0u8; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let o = (y * w + x) * 3;
            let on_stroke = (x % 4 == 1 && y % 8 >= 1 && y % 8 <= 6)
                || (y % 8 == 3 && x % 6 >= 1 && x % 6 <= 4);
            let c = if on_stroke { fg } else { bg };
            rgb[o..o + 3].copy_from_slice(&c);
        }
    }
    rgb
}

fn make_semitransparent_rgba(w: usize, h: usize) -> Vec<u8> {
    let mut rgba = vec![0u8; w * h * 4];
    for y in 0..h {
        for x in 0..w {
            let o = (y * w + x) * 4;
            let stripe = (x % 2 == 0) ^ (y % 4 == 0);
            if y < h / 3 {
                // Fully transparent region carrying sharp saturated hidden RGB.
                rgba[o] = if stripe { 255 } else { 0 };
                rgba[o + 1] = 0;
                rgba[o + 2] = if stripe { 0 } else { 255 };
                rgba[o + 3] = 0;
            } else if y < 2 * h / 3 {
                // Semi-transparent sharp red strokes over matte.
                let on_text = x % 4 == 1 && y % 6 >= 1 && y % 6 <= 4;
                rgba[o] = if on_text { 240 } else { 40 };
                rgba[o + 1] = if on_text { 20 } else { 40 };
                rgba[o + 2] = if on_text { 20 } else { 40 };
                rgba[o + 3] = if on_text { 180 } else { 32 };
            } else {
                // Opaque smooth region.
                rgba[o] = 128;
                rgba[o + 1] = 132;
                rgba[o + 2] = 124;
                rgba[o + 3] = 255;
            }
        }
    }
    rgba
}

#[test]
fn analysis_query_with_matte_matches_full_frame_compositing_and_updates_config_hash() {
    let (w, h) = (64usize, 64usize);
    let rgba = make_semitransparent_rgba(w, h);
    let bgra: Vec<u8> = rgba
        .chunks_exact(4)
        .flat_map(|c| [c[2], c[1], c[0], c[3]])
        .collect();
    let v_rgba = PixelView::new(&rgba, w as u32, h as u32, w * 4, &formats::RGBA8_SRGB).unwrap();
    let v_bgra = PixelView::new(&bgra, w as u32, h as u32, w * 4, &formats::BGRA8_SRGB).unwrap();

    let features = FeatureSet::new()
        .with(AnalysisFeature::Variance)
        .with(AnalysisFeature::CbHorizSharpness)
        .with(AnalysisFeature::CrHorizSharpness)
        .with(AnalysisFeature::CbPeakSharpness)
        .with(AnalysisFeature::CrPeakSharpness)
        .with(AnalysisFeature::IsGrayscale)
        .with(AnalysisFeature::AlphaPresent)
        .with(AnalysisFeature::AlphaUsedFraction);

    let q_default = AnalysisQuery::new(features);
    assert_eq!(q_default.config_hash(), 0);
    assert_eq!(q_default.matte(), None);

    let q_white = q_default.clone().with_matte(Some(Color::WHITE));
    let q_black = q_default.clone().with_matte(Some(Color::BLACK));
    assert_ne!(q_white.config_hash(), 0);
    assert_ne!(q_white.config_hash(), q_black.config_hash());

    // Canonical -0.0 == +0.0 hash check.
    let q_neg_zero = q_default
        .clone()
        .with_matte(Some(Color::linear([-0.0, 0.0, -0.0], Primaries::Bt709)));
    assert_eq!(q_neg_zero.config_hash(), q_black.config_hash());

    for matte in [
        Color::WHITE,
        Color::BLACK,
        Color::linear([0.05, 0.85, 0.1], Primaries::Bt709),
    ] {
        let q_matted = q_default.clone().with_matte(Some(matte));
        let policy = ConvertPolicy::permissive()
            .with_accelerators(Accelerators::ALL)
            .with_alpha(AlphaPolicy::CompositeOnto(matte));
        let full_matted = PixelPlan::convert(&v_rgba, &formats::RGB8_SRGB, &policy).unwrap();

        let r_rgba = zenanalyze::analyze_features(v_rgba.clone(), &q_matted).unwrap();
        let r_bgra = zenanalyze::analyze_features(v_bgra.clone(), &q_matted).unwrap();
        let r_full = zenanalyze::analyze_features(full_matted.as_view(), &q_default).unwrap();

        for feat in [
            AnalysisFeature::Variance,
            AnalysisFeature::CbHorizSharpness,
            AnalysisFeature::CrHorizSharpness,
            AnalysisFeature::CbPeakSharpness,
            AnalysisFeature::CrPeakSharpness,
        ] {
            assert_eq!(
                r_rgba.get_f32(feat).map(f32::to_bits),
                r_full.get_f32(feat).map(f32::to_bits),
                "RGBA8 streaming matte {matte:?} feature {} drifted from full-frame composite",
                feat.name()
            );
            assert_eq!(
                r_bgra.get_f32(feat).map(f32::to_bits),
                r_full.get_f32(feat).map(f32::to_bits),
                "BGRA8 streaming matte {matte:?} feature {} drifted from full-frame composite",
                feat.name()
            );
        }

        // Source-direct alpha features must still report the original source's alpha.
        assert_eq!(
            r_rgba
                .get(AnalysisFeature::AlphaPresent)
                .and_then(|v| v.as_bool()),
            Some(true)
        );
        assert!(r_rgba.get_f32(AnalysisFeature::AlphaUsedFraction).unwrap() > 0.5);
    }

    // GrayA8 composited onto a vivid red matte must NOT short-circuit as grayscale.
    let graya: Vec<u8> = (0..w * h)
        .flat_map(|i| [((i * 13) % 256) as u8, if i % 3 == 0 { 0 } else { 255 }])
        .collect();
    let v_graya = PixelView::new(&graya, w as u32, h as u32, w * 2, &formats::GRAYA8_SRGB).unwrap();
    let red_matte = Color::linear([1.0, 0.0, 0.0], Primaries::Bt709);
    let policy = ConvertPolicy::permissive()
        .with_accelerators(Accelerators::ALL)
        .with_alpha(AlphaPolicy::CompositeOnto(red_matte));
    let full_graya = PixelPlan::convert(&v_graya, &formats::RGB8_SRGB, &policy).unwrap();
    let q_red = q_default.clone().with_matte(Some(red_matte));
    let r_graya_stream = zenanalyze::analyze_features(v_graya, &q_red).unwrap();
    let r_graya_full = zenanalyze::analyze_features(full_graya.as_view(), &q_default).unwrap();
    assert_eq!(
        r_graya_stream
            .get(AnalysisFeature::IsGrayscale)
            .and_then(|v| v.as_bool()),
        Some(false),
        "GrayA8 matted onto red must not short-circuit as grayscale"
    );
    for feat in [
        AnalysisFeature::Variance,
        AnalysisFeature::CbHorizSharpness,
        AnalysisFeature::CrHorizSharpness,
    ] {
        assert_eq!(
            r_graya_stream.get_f32(feat).map(f32::to_bits),
            r_graya_full.get_f32(feat).map(f32::to_bits),
            "GrayA8 red matte feature {} drifted from full-frame composite",
            feat.name()
        );
    }
}

#[test]
fn planar_and_signal_matte_match_reconstructed_full_frame() {
    let (w, h) = (96u32, 64u32);
    let (cw, ch) = (w / 2, h / 2);
    let y_data: Vec<u8> = (0..w * h).map(|i| (40 + (i * 11) % 180) as u8).collect();
    let cb_data: Vec<u8> = (0..cw * ch)
        .map(|i| if i % 2 == 0 { 40 } else { 220 })
        .collect();
    let cr_data: Vec<u8> = (0..cw * ch)
        .map(|i| if i % 3 == 0 { 220 } else { 50 })
        .collect();
    let a_data: Vec<u8> = (0..w * h)
        .map(|i| if i % 4 == 0 { 0 } else { 200 })
        .collect();

    let planar = PlanarBuf::new(
        w,
        h,
        vec![
            PlaneBuf::from_samples(y_data, w, h, PlaneFormat::new(PlaneRole::Y, SampleType::U8))
                .unwrap(),
            PlaneBuf::from_samples(
                cb_data,
                cw,
                ch,
                PlaneFormat::new(PlaneRole::Cb, SampleType::U8).with_subsampling_420(),
            )
            .unwrap(),
            PlaneBuf::from_samples(
                cr_data,
                cw,
                ch,
                PlaneFormat::new(PlaneRole::Cr, SampleType::U8).with_subsampling_420(),
            )
            .unwrap(),
            PlaneBuf::from_samples(
                a_data,
                w,
                h,
                PlaneFormat::new(PlaneRole::Alpha, SampleType::U8),
            )
            .unwrap(),
        ],
    )
    .unwrap()
    .with_color(ColorSpace::SRGB)
    .with_matrix_coefficients(MatrixCoefficients::BT709)
    .with_range_override(SignalRange::Full)
    .with_chroma_siting(ChromaSiting::Left)
    .with_alpha_override(AlphaMode::Straight);

    let pv = planar.as_view();
    let recon_opts = zenpixels_convert::PlanarReconstructionOptions::bilinear()
        .with_unknown_siting_fallback(ChromaSiting::Left);
    let recon_rgba = reconstruct_planar_to_buf(&pv, SampleLayout::RGBA8, &recon_opts).unwrap();

    let features = FeatureSet::new()
        .with(AnalysisFeature::Variance)
        .with(AnalysisFeature::CbHorizSharpness)
        .with(AnalysisFeature::CrVertSharpness);

    for matte in [None, Some(Color::WHITE)] {
        let q = AnalysisQuery::new(features).with_matte(matte);
        let r_planar = zenanalyze::analyze_planar(&pv, &q).unwrap();
        let r_signal = zenanalyze::analyze_signal(ImageSignalView::Planar(pv.clone()), &q).unwrap();
        let r_packed = zenanalyze::analyze_features(recon_rgba.as_view(), &q).unwrap();
        for feat in [
            AnalysisFeature::Variance,
            AnalysisFeature::CbHorizSharpness,
            AnalysisFeature::CrVertSharpness,
        ] {
            assert_eq!(
                r_planar.get_f32(feat).map(f32::to_bits),
                r_packed.get_f32(feat).map(f32::to_bits),
                "planar vs packed mismatch for matte={matte:?} feat={}",
                feat.name()
            );
            assert_eq!(
                r_signal.get_f32(feat).map(f32::to_bits),
                r_packed.get_f32(feat).map(f32::to_bits),
                "signal vs packed mismatch for matte={matte:?} feat={}",
                feat.name()
            );
        }
    }
}

#[test]
fn hdr_pq_and_hlg_matte_compositing_succeeds_and_matches_unmatted_on_opaque() {
    let (w, h) = (32usize, 32usize);
    let hdr_formats = [
        (
            "pq_bt2020_rgba16",
            PixelFormat::new(
                SampleLayout::RGBA16,
                ColorSpace::rgb(
                    Primaries::Bt2020,
                    Transfer::Pq,
                    SignalRange::Full,
                    AlphaMode::Straight,
                    None,
                ),
            )
            .unwrap(),
        ),
        (
            "hlg_scene_bt2020_rgba16",
            PixelFormat::new(
                SampleLayout::RGBA16,
                ColorSpace::rgb(
                    Primaries::Bt2020,
                    Transfer::Hlg(HlgMode::Scene),
                    SignalRange::Full,
                    AlphaMode::Straight,
                    None,
                ),
            )
            .unwrap(),
        ),
    ];

    let mut mixed_u16 = vec![0u8; w * h * 8];
    let mut opaque_u16 = vec![0u8; w * h * 8];
    for y in 0..h {
        for x in 0..w {
            let off = (y * w + x) * 8;
            let stripe = (x % 2 == 0) ^ (y % 2 == 0);
            let (r, g, b, a): (u16, u16, u16, u16) = if y < h / 2 {
                if stripe {
                    (52000, 4000, 4000, 0)
                } else {
                    (4000, 4000, 52000, 0)
                }
            } else {
                let r = 24000u16.wrapping_add(((x * 400) % 16000) as u16);
                let g = 22000u16.wrapping_add(((y * 400) % 16000) as u16);
                let b = 20000u16.wrapping_add((((x + y) * 300) % 16000) as u16);
                (r, g, b, 65535)
            };
            mixed_u16[off..off + 2].copy_from_slice(&r.to_ne_bytes());
            mixed_u16[off + 2..off + 4].copy_from_slice(&g.to_ne_bytes());
            mixed_u16[off + 4..off + 6].copy_from_slice(&b.to_ne_bytes());
            mixed_u16[off + 6..off + 8].copy_from_slice(&a.to_ne_bytes());

            let or = 24000u16.wrapping_add(((x * 400) % 16000) as u16);
            let og = 22000u16.wrapping_add(((y * 400) % 16000) as u16);
            let ob = 20000u16.wrapping_add((((x + y) * 300) % 16000) as u16);
            opaque_u16[off..off + 2].copy_from_slice(&or.to_ne_bytes());
            opaque_u16[off + 2..off + 4].copy_from_slice(&og.to_ne_bytes());
            opaque_u16[off + 4..off + 6].copy_from_slice(&ob.to_ne_bytes());
            opaque_u16[off + 6..off + 8].copy_from_slice(&65535u16.to_ne_bytes());
        }
    }

    let features = FeatureSet::new()
        .with(AnalysisFeature::ChromaComplexity)
        .with(AnalysisFeature::Variance)
        .with(AnalysisFeature::CbHorizSharpness);

    for (label, fmt) in &hdr_formats {
        let v_mixed = PixelView::new(&mixed_u16, w as u32, h as u32, w * 8, fmt).unwrap();
        let v_opaque = PixelView::new(&opaque_u16, w as u32, h as u32, w * 8, fmt).unwrap();

        let white_rgb = vec![255u8; w * (h / 2) * 3];
        let white_fmt = PixelFormat::new(
            SampleLayout::RGB8,
            ColorSpace::rgb(
                Primaries::Bt2020,
                Transfer::Srgb,
                SignalRange::Full,
                AlphaMode::None,
                None,
            ),
        )
        .unwrap();
        let v_white =
            PixelView::new(&white_rgb, w as u32, (h / 2) as u32, w * 3, &white_fmt).unwrap();
        let r_flat_white =
            zenanalyze::analyze_features(v_white.clone(), &AnalysisQuery::new(features)).unwrap();
        let r_flat_white_lin = zenanalyze::analyze_features(
            v_white,
            &AnalysisQuery::new(features).with_linear_light(true),
        )
        .unwrap();

        let v_transparent = PixelView::new(
            &mixed_u16[..w * (h / 2) * 8],
            w as u32,
            (h / 2) as u32,
            w * 8,
            fmt,
        )
        .unwrap();
        let r_tr_gamma = zenanalyze::analyze_features(
            v_transparent.clone(),
            &AnalysisQuery::new(features).with_matte(Some(Color::WHITE)),
        )
        .unwrap_or_else(|e| panic!("{label} transparent gamma matted failed: {e}"));
        let r_tr_lin = zenanalyze::analyze_features(
            v_transparent,
            &AnalysisQuery::new(features)
                .with_linear_light(true)
                .with_matte(Some(Color::WHITE)),
        )
        .unwrap_or_else(|e| panic!("{label} transparent linear matted failed: {e}"));
        for feat in [
            AnalysisFeature::ChromaComplexity,
            AnalysisFeature::Variance,
            AnalysisFeature::CbHorizSharpness,
        ] {
            assert_eq!(
                r_tr_gamma.get_f32(feat).map(f32::to_bits),
                r_flat_white.get_f32(feat).map(f32::to_bits),
                "{label} fully transparent gamma matted {} must match flat white bit-for-bit",
                feat.name()
            );
            assert_eq!(
                r_tr_lin.get_f32(feat).map(f32::to_bits),
                r_flat_white_lin.get_f32(feat).map(f32::to_bits),
                "{label} fully transparent linear matted {} must match flat white bit-for-bit",
                feat.name()
            );
        }

        // Gamma-space HDR matte: suppresses transparent garbage and matches unmatted on opaque.
        let q_matted = AnalysisQuery::new(features).with_matte(Some(Color::WHITE));
        let q_unmatted = AnalysisQuery::new(features);
        let r_mixed = zenanalyze::analyze_features(v_mixed.clone(), &q_matted)
            .unwrap_or_else(|e| panic!("{label} gamma matted failed: {e}"));
        let r_mixed_unmatted = zenanalyze::analyze_features(v_mixed.clone(), &q_unmatted).unwrap();
        assert_ne!(
            r_mixed.get_f32(AnalysisFeature::ChromaComplexity),
            r_mixed_unmatted.get_f32(AnalysisFeature::ChromaComplexity),
            "{label} gamma matte must replace transparent garbage with white matte"
        );
        let r_opaque_matted = zenanalyze::analyze_features(v_opaque.clone(), &q_matted).unwrap();
        let r_opaque_unmatted =
            zenanalyze::analyze_features(v_opaque.clone(), &q_unmatted).unwrap();
        for feat in [
            AnalysisFeature::ChromaComplexity,
            AnalysisFeature::Variance,
            AnalysisFeature::CbHorizSharpness,
        ] {
            assert_eq!(
                r_opaque_matted.get_f32(feat).map(f32::to_bits),
                r_opaque_unmatted.get_f32(feat).map(f32::to_bits),
                "{label} gamma opaque feature {} must match unmatted bit-for-bit",
                feat.name()
            );
        }

        // Linear-light HDR matte: matches unmatted on opaque.
        let q_lin_matted = AnalysisQuery::new(features)
            .with_linear_light(true)
            .with_matte(Some(Color::WHITE));
        let q_lin_unmatted = AnalysisQuery::new(features).with_linear_light(true);
        let r_lin_mixed = zenanalyze::analyze_features(v_mixed.clone(), &q_lin_matted)
            .unwrap_or_else(|e| panic!("{label} linear matted failed: {e}"));
        let r_lin_mixed_unmatted = zenanalyze::analyze_features(v_mixed, &q_lin_unmatted).unwrap();
        assert_ne!(
            r_lin_mixed.get_f32(AnalysisFeature::ChromaComplexity),
            r_lin_mixed_unmatted.get_f32(AnalysisFeature::ChromaComplexity),
            "{label} linear matte must replace transparent garbage with white matte"
        );
        let r_lin_opaque_matted =
            zenanalyze::analyze_features(v_opaque.clone(), &q_lin_matted).unwrap();
        let r_lin_opaque_unmatted =
            zenanalyze::analyze_features(v_opaque, &q_lin_unmatted).unwrap();
        for feat in [
            AnalysisFeature::ChromaComplexity,
            AnalysisFeature::Variance,
            AnalysisFeature::CbHorizSharpness,
        ] {
            assert_eq!(
                r_lin_opaque_matted.get_f32(feat).map(f32::to_bits),
                r_lin_opaque_unmatted.get_f32(feat).map(f32::to_bits),
                "{label} linear opaque feature {} must match unmatted bit-for-bit",
                feat.name()
            );
        }
    }
}

#[test]
fn wide_gamut_display_p3_matte_preserves_primaries_and_all_opaque_parity() {
    let (w, h) = (64usize, 64usize);
    let p3_rgba_fmt = PixelFormat::new(
        SampleLayout::RGBA8,
        ColorSpace::rgb(
            Primaries::DisplayP3,
            Transfer::Srgb,
            SignalRange::Full,
            AlphaMode::Straight,
            None,
        ),
    )
    .unwrap();
    let p3_rgb_fmt = PixelFormat::new(
        SampleLayout::RGB8,
        ColorSpace::rgb(
            Primaries::DisplayP3,
            Transfer::Srgb,
            SignalRange::Full,
            AlphaMode::None,
            None,
        ),
    )
    .unwrap();

    let rgb = make_sharp_text_rgb(w, h, [245, 25, 20], [30, 195, 220]);
    let opaque_rgba: Vec<u8> = rgb
        .chunks_exact(3)
        .flat_map(|c| [c[0], c[1], c[2], 255])
        .collect();
    let v_plain = PixelView::new(&opaque_rgba, w as u32, h as u32, w * 4, &p3_rgba_fmt).unwrap();
    let mut claims = SampleClaims::default();
    claims.all_opaque = true;
    let v_claimed = v_plain.clone().with_assumed_claims(claims);

    let features = FeatureSet::new()
        .with(AnalysisFeature::Variance)
        .with(AnalysisFeature::CbHorizSharpness)
        .with(AnalysisFeature::CrHorizSharpness);
    let q_white = AnalysisQuery::new(features).with_matte(Some(Color::WHITE));

    let r_plain = zenanalyze::analyze_features(v_plain, &q_white).unwrap();
    let r_claimed = zenanalyze::analyze_features(v_claimed, &q_white).unwrap();
    for feat in [
        AnalysisFeature::Variance,
        AnalysisFeature::CbHorizSharpness,
        AnalysisFeature::CrHorizSharpness,
    ] {
        assert_eq!(
            r_plain.get_f32(feat).map(f32::to_bits),
            r_claimed.get_f32(feat).map(f32::to_bits),
            "DisplayP3 opaque matte must match all_opaque fast path for {}",
            feat.name()
        );
    }

    let semi_rgba = make_semitransparent_rgba(w, h);
    let v_semi = PixelView::new(&semi_rgba, w as u32, h as u32, w * 4, &p3_rgba_fmt).unwrap();
    let policy = ConvertPolicy::permissive()
        .with_accelerators(Accelerators::ALL)
        .with_alpha(AlphaPolicy::CompositeOnto(Color::WHITE));
    let full_p3 = PixelPlan::convert(&v_semi, &p3_rgb_fmt, &policy).unwrap();
    let r_stream = zenanalyze::analyze_features(v_semi, &q_white).unwrap();
    let r_full =
        zenanalyze::analyze_features(full_p3.as_view(), &AnalysisQuery::new(features)).unwrap();
    for feat in [
        AnalysisFeature::Variance,
        AnalysisFeature::CbHorizSharpness,
        AnalysisFeature::CrHorizSharpness,
    ] {
        assert_eq!(
            r_stream.get_f32(feat).map(f32::to_bits),
            r_full.get_f32(feat).map(f32::to_bits),
            "DisplayP3 semitransparent streaming matte drifted from DisplayP3 full composite for {}",
            feat.name()
        );
    }
}

#[test]
fn premultiplied_nonlinear_alpha_matches_straight_across_pq_hlg_and_srgb_planar() {
    let (w, h) = (32usize, 32usize);
    let features = FeatureSet::new()
        .with(AnalysisFeature::Variance)
        .with(AnalysisFeature::CbHorizSharpness)
        .with(AnalysisFeature::CrHorizSharpness);

    let mut straight_f32 = Vec::with_capacity(w * h * 16);
    let mut premul_f32 = Vec::with_capacity(w * h * 16);
    for _y in 0..h {
        for x in 0..w {
            let stripe = (x % 4) < 2;
            let (r, g, b): (f32, f32, f32) = if stripe {
                (0.75, 0.15, 0.15)
            } else {
                (0.35, 0.35, 0.35)
            };
            let a = 0.5f32;
            for c in [r, g, b, a] {
                straight_f32.extend_from_slice(&c.to_ne_bytes());
            }
            for c in [r * a, g * a, b * a, a] {
                premul_f32.extend_from_slice(&c.to_ne_bytes());
            }
        }
    }

    for tf in [Transfer::Pq, Transfer::Hlg(HlgMode::Scene)] {
        let fmt_straight = PixelFormat::new(
            SampleLayout::RGBAF32,
            ColorSpace::rgb(
                Primaries::Bt2020,
                tf,
                SignalRange::Full,
                AlphaMode::Straight,
                None,
            ),
        )
        .unwrap();
        let fmt_premul = PixelFormat::new(
            SampleLayout::RGBAF32,
            ColorSpace::rgb(
                Primaries::Bt2020,
                tf,
                SignalRange::Full,
                AlphaMode::Premultiplied,
                None,
            ),
        )
        .unwrap();
        let v_straight =
            PixelView::new(&straight_f32, w as u32, h as u32, w * 16, &fmt_straight).unwrap();
        let v_premul =
            PixelView::new(&premul_f32, w as u32, h as u32, w * 16, &fmt_premul).unwrap();

        for matte in [Color::BLACK, Color::WHITE] {
            for linear_light in [false, true] {
                let q = AnalysisQuery::new(features)
                    .with_linear_light(linear_light)
                    .with_matte(Some(matte));
                let r_s = zenanalyze::analyze_features(v_straight.clone(), &q).unwrap();
                let r_p = zenanalyze::analyze_features(v_premul.clone(), &q).unwrap();
                for feat in [
                    AnalysisFeature::Variance,
                    AnalysisFeature::CbHorizSharpness,
                    AnalysisFeature::CrHorizSharpness,
                ] {
                    assert_eq!(
                        r_s.get_f32(feat).map(f32::to_bits),
                        r_p.get_f32(feat).map(f32::to_bits),
                        "{tf:?} linear={linear_light} matte={matte:?} {}: straight vs premul diverged",
                        feat.name()
                    );
                }
            }
        }
    }

    let mut r_plane = Vec::with_capacity(w * h);
    let mut g_plane = Vec::with_capacity(w * h);
    let mut b_plane = Vec::with_capacity(w * h);
    let mut a_plane = Vec::with_capacity(w * h);
    for _y in 0..h {
        for x in 0..w {
            let stripe = (x % 4) < 2;
            let (r, g, b) = if stripe {
                (0.75f32, 0.15f32, 0.15f32)
            } else {
                (0.35f32, 0.35f32, 0.35f32)
            };
            let a = 0.5f32;
            r_plane.push(r * a);
            g_plane.push(g * a);
            b_plane.push(b * a);
            a_plane.push(a);
        }
    }
    let planar = PlanarBuf::new(
        w as u32,
        h as u32,
        vec![
            PlaneBuf::from_samples(
                r_plane,
                w as u32,
                h as u32,
                PlaneFormat::new(PlaneRole::R, SampleType::F32),
            )
            .unwrap(),
            PlaneBuf::from_samples(
                g_plane,
                w as u32,
                h as u32,
                PlaneFormat::new(PlaneRole::G, SampleType::F32),
            )
            .unwrap(),
            PlaneBuf::from_samples(
                b_plane,
                w as u32,
                h as u32,
                PlaneFormat::new(PlaneRole::B, SampleType::F32),
            )
            .unwrap(),
            PlaneBuf::from_samples(
                a_plane,
                w as u32,
                h as u32,
                PlaneFormat::new(PlaneRole::Alpha, SampleType::F32),
            )
            .unwrap(),
        ],
    )
    .unwrap()
    .with_color(ColorSpace::SRGB)
    .with_range_override(SignalRange::Full)
    .with_alpha_override(AlphaMode::Premultiplied);

    let srgb_premul_fmt = PixelFormat::new(
        SampleLayout::RGBAF32,
        ColorSpace::rgb(
            Primaries::Bt709,
            Transfer::Srgb,
            SignalRange::Full,
            AlphaMode::Premultiplied,
            None,
        ),
    )
    .unwrap();
    let srgb_straight_fmt = PixelFormat::new(
        SampleLayout::RGBAF32,
        ColorSpace::rgb(
            Primaries::Bt709,
            Transfer::Srgb,
            SignalRange::Full,
            AlphaMode::Straight,
            None,
        ),
    )
    .unwrap();
    let v_packed_premul =
        PixelView::new(&premul_f32, w as u32, h as u32, w * 16, &srgb_premul_fmt).unwrap();
    let v_packed_straight = PixelView::new(
        &straight_f32,
        w as u32,
        h as u32,
        w * 16,
        &srgb_straight_fmt,
    )
    .unwrap();
    let q_lin_black = AnalysisQuery::new(features)
        .with_linear_light(true)
        .with_matte(Some(Color::BLACK));
    let r_packed_p = zenanalyze::analyze_features(v_packed_premul, &q_lin_black).unwrap();
    let r_packed_s = zenanalyze::analyze_features(v_packed_straight, &q_lin_black).unwrap();
    let r_planar_p = zenanalyze::analyze_planar(&planar.as_view(), &q_lin_black).unwrap();
    for feat in [
        AnalysisFeature::Variance,
        AnalysisFeature::CbHorizSharpness,
        AnalysisFeature::CrHorizSharpness,
    ] {
        assert_eq!(
            r_packed_p.get_f32(feat).map(f32::to_bits),
            r_planar_p.get_f32(feat).map(f32::to_bits),
            "sRGB premul linear {}: packed vs planar diverged",
            feat.name()
        );
        assert_eq!(
            r_packed_p.get_f32(feat).map(f32::to_bits),
            r_packed_s.get_f32(feat).map(f32::to_bits),
            "sRGB linear {}: premul vs straight diverged",
            feat.name()
        );
    }
}

#[test]
fn opaque_all_opaque_claim_parity_for_display_p3_rgba16_and_linear_rgba8() {
    let (w, h) = (48usize, 48usize);
    let rgb = make_sharp_text_rgb(w, h, [240, 25, 20], [35, 190, 225]);
    let features = FeatureSet::new()
        .with(AnalysisFeature::Variance)
        .with(AnalysisFeature::CbHorizSharpness)
        .with(AnalysisFeature::CrHorizSharpness);
    let q_white = AnalysisQuery::new(features).with_matte(Some(Color::WHITE));
    let mut claims = SampleClaims::default();
    claims.all_opaque = true;

    let p3_rgba16_fmt = PixelFormat::new(
        SampleLayout::RGBA16,
        ColorSpace::rgb(
            Primaries::DisplayP3,
            Transfer::Srgb,
            SignalRange::Full,
            AlphaMode::Straight,
            None,
        ),
    )
    .unwrap();
    let mut rgba16 = Vec::with_capacity(w * h * 8);
    for c in rgb.chunks_exact(3) {
        for &b in c {
            let u = u16::from(b) * 257;
            rgba16.extend_from_slice(&u.to_ne_bytes());
        }
        rgba16.extend_from_slice(&65535u16.to_ne_bytes());
    }
    let v_p3_16 = PixelView::new(&rgba16, w as u32, h as u32, w * 8, &p3_rgba16_fmt).unwrap();
    let v_p3_16_claimed = v_p3_16.clone().with_assumed_claims(claims);
    let r_a = zenanalyze::analyze_features(v_p3_16, &q_white).unwrap();
    let r_b = zenanalyze::analyze_features(v_p3_16_claimed, &q_white).unwrap();
    for feat in [
        AnalysisFeature::Variance,
        AnalysisFeature::CbHorizSharpness,
        AnalysisFeature::CrHorizSharpness,
    ] {
        assert_eq!(
            r_a.get_f32(feat).map(f32::to_bits),
            r_b.get_f32(feat).map(f32::to_bits),
            "DisplayP3 RGBA16 opaque matte vs all_opaque drifted for {}",
            feat.name()
        );
    }

    let lin_rgba8_fmt = PixelFormat::new(
        SampleLayout::RGBA8,
        ColorSpace::rgb(
            Primaries::Bt709,
            Transfer::Linear,
            SignalRange::Full,
            AlphaMode::Straight,
            None,
        ),
    )
    .unwrap();
    let opaque_rgba8: Vec<u8> = rgb
        .chunks_exact(3)
        .flat_map(|c| [c[0], c[1], c[2], 255])
        .collect();
    let v_lin8 = PixelView::new(&opaque_rgba8, w as u32, h as u32, w * 4, &lin_rgba8_fmt).unwrap();
    let v_lin8_claimed = v_lin8.clone().with_assumed_claims(claims);
    let r_la = zenanalyze::analyze_features(v_lin8, &q_white).unwrap();
    let r_lb = zenanalyze::analyze_features(v_lin8_claimed, &q_white).unwrap();
    for feat in [
        AnalysisFeature::Variance,
        AnalysisFeature::CbHorizSharpness,
        AnalysisFeature::CrHorizSharpness,
    ] {
        assert_eq!(
            r_la.get_f32(feat).map(f32::to_bits),
            r_lb.get_f32(feat).map(f32::to_bits),
            "Linear RGBA8 opaque matte vs all_opaque drifted for {}",
            feat.name()
        );
    }
}

#[test]
fn narrow_range_pq_premultiplied_accounts_for_black_offset() {
    let (w, h) = (32usize, 32usize);
    let fmt_s = PixelFormat::new(
        SampleLayout::RGBA8,
        ColorSpace::rgb(
            Primaries::Bt2020,
            Transfer::Pq,
            SignalRange::Narrow,
            AlphaMode::Straight,
            None,
        ),
    )
    .unwrap();
    let fmt_p = PixelFormat::new(
        SampleLayout::RGBA8,
        ColorSpace::rgb(
            Primaries::Bt2020,
            Transfer::Pq,
            SignalRange::Narrow,
            AlphaMode::Premultiplied,
            None,
        ),
    )
    .unwrap();

    // Narrow 8-bit black=16, span=219. With a = 170/255 == 2/3 exact and
    // (c - 16) divisible by 3, premul <-> straight is algebraically lossless in u8.
    let a_u8 = 170u8;
    let mut straight = Vec::with_capacity(w * h * 4);
    let mut premul = Vec::with_capacity(w * h * 4);
    for _y in 0..h {
        for x in 0..w {
            let stripe = (x % 4) < 2;
            let (r_s, g_s, b_s): (u8, u8, u8) = if stripe {
                (16 + 162, 16 + 30, 16 + 30)
            } else {
                (16 + 75, 16 + 75, 16 + 75)
            };
            let to_premul = |c: u8| -> u8 { 16 + ((u16::from(c - 16) * 2) / 3) as u8 };
            straight.extend_from_slice(&[r_s, g_s, b_s, a_u8]);
            premul.extend_from_slice(&[to_premul(r_s), to_premul(g_s), to_premul(b_s), a_u8]);
        }
    }

    let v_s = PixelView::new(&straight, w as u32, h as u32, w * 4, &fmt_s).unwrap();
    let v_p = PixelView::new(&premul, w as u32, h as u32, w * 4, &fmt_p).unwrap();

    let features = FeatureSet::new()
        .with(AnalysisFeature::CbHorizSharpness)
        .with(AnalysisFeature::CrHorizSharpness);
    for linear_light in [false, true] {
        let q = AnalysisQuery::new(features)
            .with_linear_light(linear_light)
            .with_matte(Some(Color::BLACK));
        let rs = zenanalyze::analyze_features(v_s.clone(), &q).unwrap();
        let rp = zenanalyze::analyze_features(v_p.clone(), &q).unwrap();
        for feat in [
            AnalysisFeature::CbHorizSharpness,
            AnalysisFeature::CrHorizSharpness,
        ] {
            assert_eq!(
                rs.get_f32(feat).map(f32::to_bits),
                rp.get_f32(feat).map(f32::to_bits),
                "Narrow PQ RGBA8 linear={linear_light} {}: straight vs premul diverged",
                feat.name()
            );
        }
    }
}
