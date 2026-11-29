use super::super::*;
use crate::ClusterAreaConfig;
use egraph_core::{CoreError, Graph, Layout2d};

#[test]
fn test_metric_and_baseline_configs_bit_exact_defaults_and_getters() {
    let cb = ClusterBaselineConfig::default();
    assert_eq!(cb.sepme_knng_k(), 2);
    assert_eq!(cb.neighborhood_hit_k(), 7);
    assert_eq!(cb.dc_grid_size(), 20);
    assert_eq!(cb.cdm_grid_size(), 64);
    assert_eq!(cb.cdm_bandwidth(), None);
    assert_eq!(cb.num_bins(), 100);
    assert_eq!(cb.gong_gamma().to_bits(), 0.35_f64.to_bits());
    assert_eq!(cb.kmeans_n_init(), 5);
    assert_eq!(cb.kmeans_max_iters(), 100);
    assert_eq!(cb.seed(), 42);
    assert_eq!(cb.sprawlter_node_radius().to_bits(), 1.0_f64.to_bits());
    assert!(cb.validate().is_ok());

    let cfg = MetricConfig::default();
    assert_eq!(cfg.sns_num_pivots(), 64);
    assert_eq!(cfg.sns_seed(), 42);
    assert_eq!(cfg.crossing_num_samples(), 4096);
    assert_eq!(cfg.crossing_seed(), 42);
    assert_eq!(cfg.np_num_samples(), 4096);
    assert_eq!(cfg.np_seed(), 42);
    assert_eq!(cfg.ideal_edge_length().to_bits(), 1.0_f64.to_bits());
    assert_eq!(cfg.rta_num_landmarks(), 64);
    assert_eq!(cfg.rta_num_triplets(), 1_000_000);
    assert_eq!(cfg.rta_min_degree(), 2);
    assert_eq!(cfg.rta_seed(), 42);
    assert_eq!(cfg.patch_nig_radius(), 8);
    assert_eq!(cfg.patch_nig_canvas_size(), 2048);
    assert_eq!(cfg.patch_nig_pad_frac().to_bits(), 0.04_f64.to_bits());
    assert_eq!(cfg.patch_nig_seed(), 42);
    assert_eq!(cfg.proximity_num_sectors(), 16);
    assert_eq!(cfg.distance_symmetry_tol().to_bits(), 1e-9_f64.to_bits());
    assert_eq!(cfg.cluster_area(), &ClusterAreaConfig::default());
    assert_eq!(cfg.cluster_baselines(), &cb);
    assert_eq!(cfg.baseline_config(), &cb);
    assert!(cfg.validate().is_ok());
}

#[test]
fn test_metric_and_baseline_configs_setters_rollback_and_validate() {
    let mut cb = ClusterBaselineConfig::default();
    let cb_orig = cb.clone();
    assert!(cb.set_sepme_knng_k(0).is_err());
    assert!(cb.set_neighborhood_hit_k(0).is_err());
    assert!(cb.set_dc_grid_size(0).is_err());
    assert!(cb.set_cdm_grid_size(0).is_err());
    assert!(cb.set_cdm_bandwidth(Some(0.0)).is_err());
    assert!(cb.set_cdm_bandwidth(Some(f64::NAN)).is_err());
    assert!(cb.set_num_bins(0).is_err());
    assert!(cb.set_gong_gamma(-0.1).is_err());
    assert!(cb.set_gong_gamma(1.1).is_err());
    assert!(cb.set_kmeans_n_init(0).is_err());
    assert!(cb.set_kmeans_max_iters(0).is_err());
    assert!(cb.set_sprawlter_node_radius(0.0).is_err());
    assert_eq!(cb, cb_orig);

    cb.set_sepme_knng_k(4)
        .unwrap()
        .set_neighborhood_hit_k(9)
        .unwrap()
        .set_gong_gamma(0.5)
        .unwrap()
        .set_seed(77)
        .unwrap();
    assert_eq!(cb.sepme_knng_k(), 4);
    assert_eq!(cb.neighborhood_hit_k(), 9);
    assert_eq!(cb.gong_gamma(), 0.5);
    assert_eq!(cb.seed(), 77);

    let mut cfg = MetricConfig::default();
    let cfg_orig = cfg.clone();
    assert!(cfg.set_sns_num_pivots(0).is_err());
    assert!(cfg.set_crossing_num_samples(0).is_err());
    assert!(cfg.set_np_num_samples(0).is_err());
    assert!(cfg.set_ideal_edge_length(0.0).is_err());
    assert!(cfg.set_ideal_edge_length(f64::NAN).is_err());
    assert!(cfg.set_rta_num_landmarks(0).is_err());
    assert!(cfg.set_rta_num_triplets(0).is_err());
    assert!(cfg.set_patch_nig_radius(0).is_err());
    assert!(cfg.set_patch_nig_canvas_size(0).is_err());
    assert!(cfg.set_patch_nig_pad_frac(0.5).is_err());
    assert!(cfg.set_proximity_num_sectors(0).is_err());
    assert!(cfg.set_distance_symmetry_tol(-1e-9).is_err());
    assert!(cfg.set_distance_symmetry_tol(f64::NAN).is_err());
    assert!(cfg.set_distance_symmetry_tol(f64::INFINITY).is_err());
    assert!(
        cfg.set_cluster_area(ClusterAreaConfig::new().with_g_max(4))
            .is_err()
    );
    assert!(
        cfg.set_cluster_baselines(ClusterBaselineConfig::new().with_num_bins(0))
            .is_err()
    );
    assert!(
        cfg.set_baseline_config(ClusterBaselineConfig::new().with_num_bins(0))
            .is_err()
    );
    assert_eq!(cfg, cfg_orig);

    cfg.set_proximity_num_sectors(24)
        .unwrap()
        .set_distance_symmetry_tol(1e-6)
        .unwrap()
        .set_cluster_baselines(cb.clone())
        .unwrap();
    assert_eq!(cfg.proximity_num_sectors(), 24);
    assert_eq!(cfg.distance_symmetry_tol(), 1e-6);
    assert_eq!(cfg.cluster_baselines(), &cb);

    // Lazy validation: proximity_num_sectors = 0 fails on S_RNG/S_GG even for empty layout,
    // while unrelated targets (AspectRatio) still succeed.
    let g_empty = Graph::<f64>::from_edges(0, &[], None, false, false).unwrap();
    let l_empty = Layout2d::<f64>::zeros(0);
    let bad_sectors = MetricConfig::new().with_proximity_num_sectors(0);
    assert!(
        evaluate_metrics(
            &g_empty,
            &l_empty,
            &[MetricTarget::AspectRatio],
            &bad_sectors
        )
        .is_ok()
    );
    assert!(matches!(
        evaluate_metrics(
            &g_empty,
            &l_empty,
            &[MetricTarget::RelativeNeighborhoodPreservation],
            &bad_sectors
        ),
        Err(CoreError::InvalidInput(_))
    ));
    assert!(matches!(
        evaluate_metrics(
            &g_empty,
            &l_empty,
            &[MetricTarget::GabrielGraphPreservation],
            &bad_sectors
        ),
        Err(CoreError::InvalidInput(_))
    ));
}
