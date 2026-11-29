#[cfg(feature = "metrics")]
use egraph::prelude::*;

#[cfg(feature = "metrics")]
fn grid_2x3() -> Graph<f64> {
    Graph::<f64>::from_edges(
        6,
        &[(0, 1), (1, 2), (3, 4), (4, 5), (0, 3), (1, 4), (2, 5)],
        None,
        false,
        false,
    )
    .expect("valid 2x3 grid")
}

#[cfg(feature = "metrics")]
#[test]
fn manifold_metrics_unified_and_dispatcher_smoke() {
    let g = grid_2x3();
    let mut torus = ManifoldLayout2d::<f64>::torus_spectral_phase_init(&g, 42).expect("torus");
    torus.set_torus_extents(2.0, 1.5).expect("extents");
    let cfg = MetricConfig::new()
        .with_sns_num_pivots(2)
        .with_np_num_samples(16)
        .with_np_seed(77)
        .with_rta_num_landmarks(3)
        .with_rta_num_triplets(128)
        .with_rta_min_degree(1);
    let rep = evaluate_metrics(
        &g,
        &torus,
        &[
            MetricTarget::GeodesicDistortion,
            MetricTarget::ScaleNormalizedStress,
            MetricTarget::SampledScaleNormalizedStress,
            MetricTarget::TorusCrossingNumber,
            MetricTarget::CrossingEdgesTorus,
            MetricTarget::NeighborhoodPreservation1Hop,
            MetricTarget::NeighborhoodPreservation2Hop,
            MetricTarget::SampledNp1,
            MetricTarget::SampledNp2,
            MetricTarget::GabrielGraphProperty,
            MetricTarget::NodeResolution,
            MetricTarget::RelativeNeighborhoodPreservation,
            MetricTarget::GabrielGraphPreservation,
            MetricTarget::LayoutDegeneracy,
            MetricTarget::IdealEdgeLengths,
            MetricTarget::LandmarkStratifiedRta,
        ],
        &cfg,
    )
    .expect("evaluate_metrics");
    assert_eq!(
        rep.geodesic_distortion,
        Some(egraph::metrics::geodesic_distortion(&g, &torus).expect("gd"))
    );
    assert_eq!(
        rep.scale_normalized_stress,
        Some(egraph::metrics::scale_normalized_stress(&g, &torus).expect("sns"))
    );
    assert_eq!(
        rep.torus_crossing_number,
        Some(egraph::metrics::torus_crossing_number(&g, &torus).expect("tc"))
    );
    assert_eq!(
        rep.neighborhood_preservation_2hop,
        Some(egraph::metrics::neighborhood_preservation_2hop(&g, &torus).expect("np2"))
    );
    assert!(matches!(
        evaluate_metrics(&g, &torus, &[MetricTarget::CrossingNumber], &cfg),
        Err(CoreError::UnsupportedOperation(_))
    ));
}

#[cfg(all(feature = "metrics", feature = "eval-baselines"))]
#[test]
fn manifold_metrics_eval_baselines_unified_smoke() {
    let g = grid_2x3();
    let ml =
        ManifoldLayout2d::<f64>::init(ManifoldKind::HyperbolicPoincare, 6, 42, 0.4).expect("p");
    let labels = [0_u32, 0, 0, 1, 1, 1];
    let rep = evaluate_metrics_with_communities(
        &g,
        &ml,
        &[
            MetricTarget::DistanceConsistency,
            MetricTarget::DistributionConsistency,
            MetricTarget::SepmeKnng,
            MetricTarget::SepmeRng,
            MetricTarget::SepmeGab,
            MetricTarget::SepmeGong,
            MetricTarget::NeighborhoodHit,
            MetricTarget::SilhouetteScore,
            MetricTarget::CalinskiHarabaszScore,
            MetricTarget::DaviesBouldinScore,
            MetricTarget::CqKmeansAri,
            MetricTarget::CqHacHom,
            MetricTarget::PairwiseDistanceOverlapError,
        ],
        &MetricConfig::default(),
        Some(&labels),
    )
    .expect("eval-baselines");
    let bl = rep.baseline_metrics().expect("baseline_metrics");
    assert_eq!(
        bl.distance_consistency,
        Some(egraph::metrics::distance_consistency(&ml, &labels).expect("dsc"))
    );
    assert_eq!(
        bl.silhouette_score,
        Some(egraph::metrics::silhouette_score(&ml, &labels).expect("sil"))
    );
    assert!(
        egraph::metrics::calinski_harabasz_score(&ml, &labels)
            .expect("ch")
            .is_finite()
    );
    assert!(
        egraph::metrics::davies_bouldin_score(&ml, &labels)
            .expect("db")
            .is_finite()
    );
    assert!(
        egraph::metrics::cq_kmeans(&ml, &labels, 2, 10, 42)
            .expect("km")
            .ari
            .is_finite()
    );
    assert!(
        egraph::metrics::cq_hac(&ml, &labels)
            .expect("hac")
            .homogeneity
            .is_finite()
    );
}
