//! Live check of the shipped cross-codec routers: real images → a zenanalyze offer from
//! this build → `zenpicker::default_route`. The decision must be a model route or the
//! explicit, reported heuristic fallback; a silent `None` (the pre-2026-10-10 behaviour
//! when a router's pinned features drifted) fails the test.
//!
//! Images come from codec-corpus `gb82` (25 CC0 photographs, 576×576), downloaded on first
//! use; a failed download fails the test. Run with `--features api`.
#![cfg(feature = "api")]

use std::collections::BTreeSet;

use zenanalyze_api::{Offer, OwnedFeatureResult, Request, Select};
use zenpicker::{
    AllowedFamilies, CodecFamily, FallbackReason, QualityTarget, RouteSource, family_rule,
};
use zenpredict::EncodeMode;

/// Router columns this build cannot supply at the pinned version, as of 2026-10-10:
/// `chroma_subsample_dct_loss` drifted on 2026-07-03/05 and the chroma–luma covariances
/// changed in feature-defs version 2 (ZANFIX). While this set is non-empty every live image
/// takes the heuristic path. A retrain on current features empties it; a new drift grows
/// it. Either way this test fails: update this set and the "Router status" section of
/// `zenpicker/README.md` together.
const KNOWN_DRIFT: [&str; 58] = [
    "aq_map_mean",
    "aq_map_p1",
    "aq_map_p10",
    "aq_map_p5",
    "aq_map_p50",
    "aq_map_p75",
    "aq_map_p90",
    "aq_map_p95",
    "aq_map_p99",
    "aq_map_std",
    "cb_horiz_sharpness",
    "cb_sharpness",
    "cb_vert_sharpness",
    "chroma_complexity",
    "chroma_luma_covariance_cb",
    "chroma_luma_covariance_cr",
    "chroma_subsample_dct_loss",
    "colourfulness",
    "cr_horiz_sharpness",
    "cr_sharpness",
    "cr_vert_sharpness",
    "dct_compressibility_uv",
    "dct_compressibility_y",
    "distinct_color_bins",
    "edge_slope_stdev",
    "gradient_fraction",
    "gradient_fraction_smooth",
    "grayscale_score",
    "high_freq_energy_ratio",
    "info_weight_mean",
    "info_weight_p90",
    "laplacian_variance",
    "luma_histogram_entropy",
    "luma_kurtosis",
    "noise_floor_uv",
    "noise_floor_uv_p25",
    "noise_floor_uv_p50",
    "noise_floor_uv_p75",
    "noise_floor_uv_p90",
    "noise_floor_y",
    "noise_floor_y_p1",
    "noise_floor_y_p10",
    "noise_floor_y_p25",
    "noise_floor_y_p5",
    "noise_floor_y_p50",
    "noise_floor_y_p75",
    "noise_floor_y_p90",
    "orientation_energy_ratio",
    "palette_density",
    "patch_fraction",
    "patch_fraction_fast",
    "quant_survival_uv",
    "quant_survival_y",
    "spectral_slope_y",
    "variance",
    "variance_spread",
    "xyb444_color_loss",
    "xyb_bquarter_chroma_loss",
];

fn gb82_images() -> Vec<(String, image::RgbImage)> {
    let corpus = codec_corpus::Corpus::new().expect("codec-corpus cache");
    let dir = corpus.get("gb82").expect("download codec-corpus gb82");
    let mut paths: Vec<_> = std::fs::read_dir(&dir)
        .expect("read gb82")
        .map(|e| e.expect("dir entry").path())
        .filter(|p| p.extension().is_some_and(|x| x.eq_ignore_ascii_case("png")))
        .collect();
    paths.sort();
    assert!(
        paths.len() >= 20,
        "gb82 should hold 25 PNGs, found {} in {}",
        paths.len(),
        dir.display()
    );
    paths
        .iter()
        .map(|p| {
            let img = image::open(p)
                .unwrap_or_else(|e| panic!("decode {}: {e}", p.display()))
                .to_rgb8();
            (p.file_name().unwrap().to_string_lossy().into_owned(), img)
        })
        .collect()
}

#[test]
fn default_route_on_live_offers_is_a_model_route_or_a_reported_fallback() {
    let est = [0u32; CodecFamily::COUNT];
    let mode = EncodeMode::QueuedBalanced;
    let targets = [
        QualityTarget::Zq(40.0),
        QualityTarget::Zq(80.0),
        QualityTarget::Lossless,
    ];
    let (mut model, mut heuristic) = (0usize, 0usize);
    let mut drifted: BTreeSet<String> = BTreeSet::new();
    let mut first_reason: Option<String> = None;
    for (name, img) in gb82_images() {
        let (w, h) = img.dimensions();
        let owned = zenanalyze::offer_for_request(img.as_raw(), w, h, &Request::new(Select::All))
            .unwrap_or_else(|e| panic!("{name}: analysis failed: {e}"));
        let cells: Vec<_> = owned
            .features()
            .iter()
            .map(OwnedFeatureResult::as_ref)
            .collect();
        let offer = Offer::new(&cells, owned.provenance());
        for target in targets {
            let decision =
                zenpicker::default_route(&offer, target, &CodecFamily::ALL, mode, None, &est)
                    .unwrap_or_else(|e| panic!("{name} {target:?}: route error {e:?}"))
                    .unwrap_or_else(|| {
                        panic!("{name} {target:?}: silent None with every family allowed")
                    });
            assert_eq!(decision.ranked().first(), Some(&decision.family()));
            match decision.source() {
                RouteSource::Model => model += 1,
                RouteSource::Heuristic(reason) => {
                    heuristic += 1;
                    let rule =
                        family_rule(&offer, target, AllowedFamilies::all(), mode, None, &est);
                    assert_eq!(
                        Some(decision.family()),
                        rule,
                        "{name} {target:?}: the fallback must be family_rule"
                    );
                    let FallbackReason::FeatureDrift { features, .. } = reason else {
                        panic!("{name} {target:?}: unexpected fallback reason {reason}");
                    };
                    assert!(!features.is_empty(), "{name}: drift with no features");
                    for m in features {
                        let bare = m.wanted.split('@').next().unwrap();
                        let have = offer.get(bare).map(|f| f.feature().qualified_name());
                        assert_eq!(
                            have,
                            m.offered.as_deref(),
                            "{name}: reported offer identity must be the offer's"
                        );
                        assert_ne!(have, Some(m.wanted.as_str()), "{name}: not a drift");
                        drifted.insert(bare.to_string());
                    }
                    first_reason.get_or_insert_with(|| reason.to_string());
                }
                other => panic!("{name} {target:?}: unknown route source {other:?}"),
            }
        }
    }
    eprintln!("zenpicker live routes: {model} model, {heuristic} heuristic; drifted: {drifted:?}");
    if let Some(reason) = &first_reason {
        eprintln!("first fallback reason: {reason}");
    }
    let known: BTreeSet<String> = KNOWN_DRIFT.iter().map(|s| s.to_string()).collect();
    assert_eq!(
        drifted, known,
        "router feature drift changed: update KNOWN_DRIFT and zenpicker/README.md \"Router status\""
    );
    if known.is_empty() {
        assert_eq!(heuristic, 0, "no drift, yet the heuristic path ran");
    } else {
        assert_eq!(model, 0, "known drift, yet a model route ran");
    }
}
