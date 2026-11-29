use egraph_core::Graph;

use super::super::*;
use crate::knn::KnnGraph;
use crate::{compute_fuzzy_simplicial_set_with_config, find_ab_params, find_ab_params_with_config};

#[test]
fn test_perplexity_config_bit_exact_defaults_and_accessors() {
    let cfg = PerplexityConfig::default();
    assert_eq!(cfg.power().to_bits(), 2.0_f64.to_bits());
    assert_eq!(cfg.sigma_iters(), 50);
    assert_eq!(cfg.sigma_tolerance().to_bits(), 1e-5_f64.to_bits());
    assert_eq!(cfg.symmetrization(), SymmetrizationMode::StandardTsne);
    assert_eq!(cfg.nodewise_c().to_bits(), 0.9_f64.to_bits());
    assert_eq!(cfg.nodewise_min_perplexity().to_bits(), 5.0_f64.to_bits());
    assert_eq!(cfg.median_c().to_bits(), 1.5_f64.to_bits());
    assert_eq!(cfg.median_min_perplexity().to_bits(), 15.0_f64.to_bits());
    assert_eq!(cfg.max_perplexity().to_bits(), 1200.0_f64.to_bits());
    assert_eq!(cfg.min_prob_sum().to_bits(), 1e-12_f64.to_bits());
    assert_eq!(cfg.perplexity_margin().to_bits(), 0.01_f64.to_bits());
    assert_eq!(cfg.fuzzy_threshold().to_bits(), 1e-7_f64.to_bits());
    assert_eq!(cfg.ab_fit_num_samples(), 300);
    assert!(cfg.validate().is_ok());

    let built = PerplexityConfig::new()
        .with_power(1.5)
        .with_sigma_iters(80)
        .with_sigma_tolerance(1e-6)
        .with_symmetrization(SymmetrizationMode::RowNormalized)
        .with_nodewise_c(0.8)
        .with_nodewise_min_perplexity(4.0)
        .with_median_c(1.2)
        .with_median_min_perplexity(10.0)
        .with_max_perplexity(600.0)
        .with_min_prob_sum(1e-10)
        .with_perplexity_margin(0.05)
        .with_fuzzy_threshold(1e-5)
        .with_ab_fit_num_samples(150);
    assert_eq!(built.power(), 1.5);
    assert_eq!(built.sigma_iters(), 80);
    assert_eq!(built.sigma_tolerance(), 1e-6);
    assert_eq!(built.symmetrization(), SymmetrizationMode::RowNormalized);
    assert_eq!(built.nodewise_c(), 0.8);
    assert_eq!(built.nodewise_min_perplexity(), 4.0);
    assert_eq!(built.median_c(), 1.2);
    assert_eq!(built.median_min_perplexity(), 10.0);
    assert_eq!(built.max_perplexity(), 600.0);
    assert_eq!(built.min_prob_sum(), 1e-10);
    assert_eq!(built.perplexity_margin(), 0.05);
    assert_eq!(built.fuzzy_threshold(), 1e-5);
    assert_eq!(built.ab_fit_num_samples(), 150);
    assert!(built.validate().is_ok());
}

#[test]
fn test_perplexity_config_setters_validate_and_rollback() {
    let mut cfg = PerplexityConfig::default();
    let original = cfg.clone();

    assert!(cfg.set_power(0.0).is_err());
    assert!(cfg.set_power(f64::NAN).is_err());
    assert!(cfg.set_sigma_iters(0).is_err());
    assert!(cfg.set_sigma_tolerance(0.0).is_err());
    assert!(cfg.set_nodewise_c(-1.0).is_err());
    assert!(cfg.set_nodewise_min_perplexity(0.0).is_err());
    assert!(cfg.set_median_c(f64::INFINITY).is_err());
    assert!(cfg.set_median_min_perplexity(0.0).is_err());
    assert!(cfg.set_max_perplexity(10.0).is_err()); // < median_min_perplexity (15.0)
    assert!(cfg.set_min_prob_sum(0.0).is_err());
    assert!(cfg.set_perplexity_margin(-0.1).is_err());
    assert!(cfg.set_fuzzy_threshold(-0.01).is_err());
    assert!(cfg.set_fuzzy_threshold(1.1).is_err());
    assert!(cfg.set_ab_fit_num_samples(0).is_err());
    assert_eq!(cfg, original);

    cfg.set_perplexity_margin(0.0)
        .unwrap()
        .set_fuzzy_threshold(0.0)
        .unwrap()
        .set_ab_fit_num_samples(120)
        .unwrap();
    assert_eq!(cfg.perplexity_margin(), 0.0);
    assert_eq!(cfg.fuzzy_threshold(), 0.0);
    assert_eq!(cfg.ab_fit_num_samples(), 120);

    let g = Graph::<f64>::from_edges(4, &[(0, 1), (1, 2), (2, 3)], None, false, false).unwrap();
    let bad = PerplexityConfig::default().with_max_perplexity(2.0); // invalid (< nodewise_min_perplexity 5.0)
    assert!(bad.compute_nodewise_2hop_perplexities(&g).is_err());
    assert!(bad.compute_median_2hop_perplexity(&g).is_err());
}

#[test]
fn test_fuzzy_and_ab_with_config_custom_parameters() {
    let knn = KnnGraph::new_validated(
        3,
        vec![0, 2, 4, 6],
        vec![1, 2, 0, 2, 0, 1],
        vec![0.1, 20.0, 0.1, 20.0, 20.0, 20.0],
    )
    .unwrap();

    let strict = PerplexityConfig::new().with_fuzzy_threshold(0.5);
    let loose = PerplexityConfig::new().with_fuzzy_threshold(1e-12);
    let p_strict = compute_fuzzy_simplicial_set_with_config(&knn, &strict).unwrap();
    let p_loose = compute_fuzzy_simplicial_set_with_config(&knn, &loose).unwrap();
    assert!(p_strict.nnz() <= p_loose.nnz());
    assert!(p_strict.values().iter().all(|&v| v > 0.5));

    let bad_knn = PerplexityConfig::new().with_fuzzy_threshold(1.5);
    assert!(compute_fuzzy_simplicial_set_with_config(&knn, &bad_knn).is_err());
    assert!(find_ab_params_with_config(0.1, 1.0, &bad_knn).is_err());

    let (a1, b1) = find_ab_params(0.1, 1.0).unwrap();
    let (a2, b2) = find_ab_params_with_config(0.1, 1.0, &PerplexityConfig::default()).unwrap();
    assert_eq!(a1.to_bits(), a2.to_bits());
    assert_eq!(b1.to_bits(), b2.to_bits());

    let (a_custom, b_custom) = find_ab_params_with_config(
        0.1,
        1.0,
        &PerplexityConfig::new().with_ab_fit_num_samples(120),
    )
    .unwrap();
    assert!(a_custom.is_finite() && b_custom.is_finite());

    let bad_prob_cfg = PerplexityConfig::default().with_perplexity_margin(-0.5);
    assert!(compute_knn_probabilities(&knn, &[1.5, 1.5, 1.5], &bad_prob_cfg).is_err());

    let custom_prob_cfg = PerplexityConfig::new()
        .with_perplexity_margin(0.05)
        .with_min_prob_sum(1e-10);
    let sp = compute_knn_probabilities(&knn, &[1.5, 1.5, 1.5], &custom_prob_cfg).unwrap();
    assert!(sp.values().iter().all(|v| v.is_finite() && *v > 0.0));
}
