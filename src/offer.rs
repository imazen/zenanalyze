//! Producing a [`zenanalyze_api::OwnedOffer`] from an analysis pass — the producer
//! side of the version-unifying feature contract (gated by the `api` feature).
//!
//! [`extract_offer`], [`extract_offer_view`], [`extract_offer_planar`], and
//! [`extract_offer_signal`] run **one** analysis pass and bundle the result as a
//! [`zenanalyze_api::OwnedOffer`]: every computed feature as a `name@hex8` qualified
//! cell (its **code** version folded into the name) plus the per-offer
//! [`Provenance`](zenanalyze_api::Provenance).
//!
//! [`offer_for_request`], [`offer_for_request_view`], [`offer_for_request_planar`],
//! and [`offer_for_request_signal`] answer a contract [`Request`] directly for the
//! "my handed-down offer wasn't enough, scan it myself" path.

use crate::feature::{AnalysisFeature, AnalysisQuery, AnalysisResults, FeatureSet, FeatureValue};
use crate::versioning::{
    descriptor_hash, feature_version_hash, planar_descriptor_hash, rgb8_srgb_descriptor_hash,
};
use crate::{
    AnalyzeError, analyze_features, analyze_features_rgb8, analyze_planar, analyzer_version,
    feature_name,
};
use zenanalyze_api::{
    NamedFeature, OwnedFeatureResult, OwnedOffer, Provenance, Request, Select, Value,
};
use zenpixels::{ImageSignalView, PixelView, PlanarView};

/// Project zenanalyze's native [`FeatureValue`] onto the contract's [`Value`], preserving the
/// exact type. Exhaustive in-crate — adding a `FeatureValue` variant forces a decision here on
/// how the new native type maps onto the contract.
fn to_api_value(v: FeatureValue) -> Value {
    match v {
        FeatureValue::F32(x) => Value::F32(x),
        FeatureValue::U32(x) => Value::U32(x),
        FeatureValue::U64(x) => Value::U64(x),
        FeatureValue::Bool(b) => Value::Bool(b),
    }
}

fn results_to_offer(
    results: &AnalysisResults,
    query: &AnalysisQuery,
    descriptor_hash: u64,
) -> OwnedOffer {
    let mut cells = Vec::new();
    for feat in query.features().iter() {
        if let (Some(name), Some(version), Some(value)) = (
            feature_name(feat.id()),
            feature_version_hash(feat),
            results.get(feat),
        ) {
            let qualified = NamedFeature::qualified_for(name, NamedFeature::fold_hash(version));
            cells.push(OwnedFeatureResult::new(&qualified, to_api_value(value)));
        }
    }
    let provenance = Provenance::new(analyzer_version())
        .with_config(query.config_hash())
        .with_descriptor(descriptor_hash);
    OwnedOffer::new(cells, provenance)
}

/// Run **one** analysis pass for `query` over a packed RGB8 buffer and bundle it
/// as an offerable [`zenanalyze_api::OwnedOffer`].
#[must_use]
pub fn extract_offer(
    rgb: &[u8],
    width: u32,
    height: u32,
    query: &AnalysisQuery,
    descriptor_hash: u64,
) -> OwnedOffer {
    let results = analyze_features_rgb8(rgb, width, height, query);
    results_to_offer(&results, query, descriptor_hash)
}

/// Run **one** analysis pass for `query` over any [`zenpixels::PixelView`] and
/// bundle it as an offerable [`zenanalyze_api::OwnedOffer`], automatically
/// deriving the framing digest via [`crate::versioning::descriptor_hash`].
pub fn extract_offer_view(
    view: PixelView<'_>,
    query: &AnalysisQuery,
) -> Result<OwnedOffer, AnalyzeError> {
    let desc_hash = descriptor_hash(&view);
    let results = analyze_features(view, query)?;
    Ok(results_to_offer(&results, query, desc_hash))
}

/// Run **one** analysis pass for `query` over a [`zenpixels::PlanarView`] and
/// bundle it as an offerable [`zenanalyze_api::OwnedOffer`], automatically
/// deriving the framing digest via [`crate::versioning::planar_descriptor_hash`].
pub fn extract_offer_planar(
    planar: &PlanarView<'_>,
    query: &AnalysisQuery,
) -> Result<OwnedOffer, AnalyzeError> {
    let desc_hash = planar_descriptor_hash(planar);
    let results = analyze_planar(planar, query)?;
    Ok(results_to_offer(&results, query, desc_hash))
}

/// Run **one** analysis pass for `query` over any [`zenpixels::ImageSignalView`]
/// (packed or planar) and bundle it as an offerable [`zenanalyze_api::OwnedOffer`].
pub fn extract_offer_signal(
    signal: ImageSignalView<'_>,
    query: &AnalysisQuery,
) -> Result<OwnedOffer, AnalyzeError> {
    match signal {
        ImageSignalView::Packed(view) => extract_offer_view(view, query),
        ImageSignalView::Planar(planar) => extract_offer_planar(&planar, query),
    }
}

/// Resolve one bare feature name to a feature this build can actually extract.
fn supported_feature(name: &str) -> Result<AnalysisFeature, AnalyzeError> {
    let f = AnalysisFeature::from_name(name)
        .filter(|f| FeatureSet::SUPPORTED.contains(*f))
        .ok_or_else(|| {
            AnalyzeError::InvalidInput(format!(
                "this zenanalyze build cannot produce feature {name:?}"
            ))
        })?;
    Ok(f)
}

/// Resolve a contract [`Request`] into a validated [`FeatureSet`] BEFORE
/// touching pixels — an unmeetable ask is always an error.
fn resolve_request_features(request: &Request<'_>) -> Result<FeatureSet, AnalyzeError> {
    match request.select() {
        Select::All => Ok(FeatureSet::SUPPORTED),
        Select::Features(wants) => {
            let mut set = FeatureSet::new();
            for want in wants {
                let f = supported_feature(want.name())?;
                let full = feature_version_hash(f).ok_or_else(|| {
                    AnalyzeError::InvalidInput(format!(
                        "feature {:?} has no golden version row in this build",
                        want.name()
                    ))
                })?;
                if NamedFeature::fold_hash(full) != want.version_hash() {
                    return Err(AnalyzeError::InvalidInput(format!(
                        "feature {:?} drifted: this build is a different code version than \
                         the pinned want",
                        want.name()
                    )));
                }
                set = set.with(f);
            }
            Ok(set)
        }
        Select::Names(names) => {
            let mut set = FeatureSet::new();
            for name in names {
                set = set.with(supported_feature(name)?);
            }
            Ok(set)
        }
        _ => Err(AnalyzeError::InvalidInput(
            "this zenanalyze build does not understand the requested Select variant".into(),
        )),
    }
}

/// Run one analysis pass answering a [`Request`] over a packed RGB8 buffer.
///
/// ```no_run
/// # #[cfg(feature = "api")] {
/// use zenanalyze_api::{Request, Select};
///
/// let wants = ["variance", "edge_density"];
/// let offer = zenanalyze::offer_for_request(
///     &[0u8; 8 * 8 * 3], 8, 8, &Request::new(Select::Names(&wants)),
/// ).unwrap();
/// assert!(offer.get("variance").is_some());
/// # }
/// ```
pub fn offer_for_request(
    rgb: &[u8],
    width: u32,
    height: u32,
    request: &Request<'_>,
) -> Result<OwnedOffer, AnalyzeError> {
    let set = resolve_request_features(request)?;
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|px| px.checked_mul(3))
        .ok_or_else(|| AnalyzeError::InvalidInput("dimensions overflow".into()))?;
    if width == 0 || height == 0 || rgb.len() != expected {
        return Err(AnalyzeError::InvalidInput(format!(
            "rgb.len() {} != width {width} * height {height} * 3",
            rgb.len()
        )));
    }
    let query = AnalysisQuery::new(set);
    Ok(extract_offer(
        rgb,
        width,
        height,
        &query,
        rgb8_srgb_descriptor_hash(),
    ))
}

/// Run one analysis pass answering a [`Request`] over any [`zenpixels::PixelView`].
pub fn offer_for_request_view(
    view: PixelView<'_>,
    request: &Request<'_>,
) -> Result<OwnedOffer, AnalyzeError> {
    let set = resolve_request_features(request)?;
    if view.width() == 0 || view.height() == 0 {
        return Err(AnalyzeError::InvalidInput(
            "zero-dimension PixelView".into(),
        ));
    }
    let query = AnalysisQuery::new(set);
    extract_offer_view(view, &query)
}

/// Run one analysis pass answering a [`Request`] over a [`zenpixels::PlanarView`].
pub fn offer_for_request_planar(
    planar: &PlanarView<'_>,
    request: &Request<'_>,
) -> Result<OwnedOffer, AnalyzeError> {
    let set = resolve_request_features(request)?;
    if planar.width() == 0 || planar.height() == 0 {
        return Err(AnalyzeError::InvalidInput(
            "zero-dimension PlanarView".into(),
        ));
    }
    let query = AnalysisQuery::new(set);
    extract_offer_planar(planar, &query)
}

/// Run one analysis pass answering a [`Request`] over any [`zenpixels::ImageSignalView`].
pub fn offer_for_request_signal(
    signal: ImageSignalView<'_>,
    request: &Request<'_>,
) -> Result<OwnedOffer, AnalyzeError> {
    match signal {
        ImageSignalView::Packed(view) => offer_for_request_view(view, request),
        ImageSignalView::Planar(planar) => offer_for_request_planar(&planar, request),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::versioning::feature_qualified_names;
    use zenanalyze_api::{Offer, Value};
    use zenpixels::{
        ChromaSiting, ColorSpace, MatrixCoefficients, PlanarBuf, PlaneBuf, PlaneFormat, PlaneRole,
        SampleType, SignalRange,
    };

    fn img(w: u32, h: u32) -> Vec<u8> {
        (0..w * h * 3).map(|i| (i % 251) as u8).collect()
    }

    #[test]
    fn extract_offer_round_trips_through_reuse() {
        let (w, h) = (64u32, 64u32);
        let query = AnalysisQuery::new(
            FeatureSet::just(AnalysisFeature::Variance).with(AnalysisFeature::EdgeDensity),
        );
        let owned = extract_offer(&img(w, h), w, h, &query, rgb8_srgb_descriptor_hash());

        let variance_q = {
            let v = feature_version_hash(AnalysisFeature::Variance).unwrap();
            NamedFeature::qualified_for("variance", NamedFeature::fold_hash(v))
        };
        let edge_q = {
            let v = feature_version_hash(AnalysisFeature::EdgeDensity).unwrap();
            NamedFeature::qualified_for("edge_density", NamedFeature::fold_hash(v))
        };
        assert!(owned.get("variance").is_some());
        assert_eq!(owned.get("variance").unwrap().qualified_name(), variance_q);

        let wants = [
            NamedFeature::parse(&edge_q).unwrap(),
            NamedFeature::parse(&variance_q).unwrap(),
        ];
        let req = Request::new(Select::Features(&wants));
        assert!(owned.satisfies(&req));
        let v = owned
            .reuse_for(&req)
            .expect("same version + coverage must reuse");
        assert_eq!(v.len(), 2);

        let drift = [NamedFeature::parse("variance@ffffffff").unwrap()];
        assert!(!owned.satisfies(&Request::new(Select::Features(&drift))));
        let missing = [NamedFeature::parse(&variance_q).unwrap(), {
            let q = "noise_floor_y@00000000";
            NamedFeature::parse(q).unwrap()
        }];
        assert!(
            owned
                .reuse_for(&Request::new(Select::Features(&missing)))
                .is_none()
        );
    }

    #[test]
    fn offer_for_request_serves_the_own_scan_path() {
        let (w, h) = (32u32, 32u32);

        let names = ["variance", "edge_density"];
        let by_name = Request::new(Select::Names(&names));
        let offer = offer_for_request(&img(w, h), w, h, &by_name).expect("supported names extract");
        assert_eq!(offer.provenance().analyzer_version(), analyzer_version());
        assert!(offer.satisfies(&by_name));
        assert_eq!(offer.reuse_for(&by_name).map(|v| v.len()), Some(2));

        let pinned: Vec<_> = feature_qualified_names()
            .into_iter()
            .filter(|(_, q)| q.starts_with("variance@"))
            .map(|(_, q)| q)
            .collect();
        assert_eq!(pinned.len(), 1);
        let pinned_named = [NamedFeature::parse(&pinned[0]).unwrap()];
        let pinned_req = Request::new(Select::Features(&pinned_named));
        let pinned_offer = offer_for_request(&img(w, h), w, h, &pinned_req)
            .expect("our own qualified name must be extractable");
        assert!(pinned_offer.satisfies(&pinned_req));
    }

    #[test]
    fn offer_for_request_rejects_unmeetable_asks_and_bad_buffers() {
        let (w, h) = (16u32, 16u32);

        let unknown = ["definitely_not_a_feature"];
        assert!(
            offer_for_request(&img(w, h), w, h, &Request::new(Select::Names(&unknown))).is_err()
        );

        let drift = [NamedFeature::parse("variance@ffffffff").unwrap()];
        assert!(
            offer_for_request(&img(w, h), w, h, &Request::new(Select::Features(&drift))).is_err()
        );

        let names = ["variance"];
        let req = Request::new(Select::Names(&names));
        for (buf, bw, bh) in [(img(w, h), w, h + 1), (img(w, h), 0, h)] {
            assert!(offer_for_request(&buf, bw, bh, &req).is_err());
        }
    }

    #[test]
    fn offer_preserves_native_values_and_lends_borrowed() {
        let (w, h) = (32u32, 32u32);
        let query = AnalysisQuery::new(
            FeatureSet::just(AnalysisFeature::Variance).with(AnalysisFeature::PixelCount),
        );
        let owned = extract_offer(&img(w, h), w, h, &query, rgb8_srgb_descriptor_hash());

        let pc = owned.get("pixel_count").expect("pixel_count present");
        assert_eq!(pc.value(), Value::U32(w * h));
        assert_eq!(pc.float(), (w * h) as f32);

        let cells: Vec<_> = owned
            .features()
            .iter()
            .map(OwnedFeatureResult::as_ref)
            .collect();
        let offer = Offer::new(&cells, owned.provenance());
        assert_eq!(offer.provenance().analyzer_version(), analyzer_version());
        assert_eq!(
            offer.get("variance").map(|f| f.value()),
            owned.get("variance").map(|f| f.value())
        );
    }

    #[test]
    fn offer_producers_work_across_view_planar_and_signal() {
        let (w, h) = (32u32, 32u32);
        let rgb = img(w, h);
        let view =
            PixelView::new(&rgb, w, h, (w * 3) as usize, &zenpixels::formats::RGB8_SRGB).unwrap();
        let names = ["variance", "edge_density", "pixel_count"];
        let req = Request::new(Select::Names(&names));

        let ov = offer_for_request_view(view.clone(), &req).unwrap();
        let os = offer_for_request_signal(ImageSignalView::Packed(view), &req).unwrap();
        assert_eq!(
            ov.get("variance").unwrap().float(),
            os.get("variance").unwrap().float()
        );

        let y = PlaneBuf::from_samples(
            (0..w * h).map(|i| (i % 251) as u8).collect::<Vec<_>>(),
            w,
            h,
            PlaneFormat::new(PlaneRole::Y, SampleType::U8),
        )
        .unwrap();
        let cb = PlaneBuf::from_samples(
            vec![128u8; ((w / 2) * (h / 2)) as usize],
            w / 2,
            h / 2,
            PlaneFormat::new(PlaneRole::Cb, SampleType::U8).with_subsampling_420(),
        )
        .unwrap();
        let cr = PlaneBuf::from_samples(
            vec![128u8; ((w / 2) * (h / 2)) as usize],
            w / 2,
            h / 2,
            PlaneFormat::new(PlaneRole::Cr, SampleType::U8).with_subsampling_420(),
        )
        .unwrap();
        let planar = PlanarBuf::new(w, h, vec![y, cb, cr])
            .unwrap()
            .with_color(ColorSpace::SRGB)
            .with_matrix_coefficients(MatrixCoefficients::BT709)
            .with_range_override(SignalRange::Full)
            .with_chroma_siting(ChromaSiting::Left);
        let pv = planar.as_view();
        let op = offer_for_request_planar(&pv, &req).unwrap();
        let ops = offer_for_request_signal(ImageSignalView::Planar(pv), &req).unwrap();
        assert_eq!(
            op.get("variance").unwrap().float(),
            ops.get("variance").unwrap().float()
        );
        assert_eq!(op.get("pixel_count").unwrap().value(), Value::U32(w * h));
    }
}
