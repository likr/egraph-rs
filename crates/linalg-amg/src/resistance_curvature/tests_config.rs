use egraph_core::CoreError;

use super::*;

#[test]
fn test_effective_resistance_and_curvature_config_defaults_and_rollback() {
    let mut er = EffectiveResistanceConfig::default();
    assert_eq!(er.jl_dim(), 128);
    assert_eq!(er.seed(), 42);
    assert!(er.weights_are_lengths());
    assert_eq!(er.exact(), None);
    assert_eq!(er.exact_max_nodes(), 256);
    assert_eq!(er.eig_eps().to_bits(), 1e-12_f64.to_bits());
    assert_eq!(er.max_exact_nodes(), 512);
    assert_eq!(er.exact_jacobi_max_sweeps(), 120);
    assert_eq!(er.exact_jacobi_tol().to_bits(), 1e-12_f64.to_bits());
    assert_eq!(er.link_resistance_eps().to_bits(), 1e-15_f64.to_bits());
    er.validate().unwrap();

    assert!(matches!(
        er.set_max_exact_nodes(0),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(er.max_exact_nodes(), 512);
    assert!(matches!(
        er.set_exact_jacobi_max_sweeps(0),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(er.exact_jacobi_max_sweeps(), 120);
    assert!(matches!(
        er.set_exact_jacobi_tol(0.0),
        Err(CoreError::InvalidInput(_))
    ));
    assert!(matches!(
        er.set_exact_jacobi_tol(f64::NAN),
        Err(CoreError::NonFiniteValue { .. })
    ));
    assert_eq!(er.exact_jacobi_tol(), 1e-12);
    assert!(matches!(
        er.set_link_resistance_eps(-1e-16),
        Err(CoreError::InvalidInput(_))
    ));
    assert!(matches!(
        er.set_link_resistance_eps(f64::INFINITY),
        Err(CoreError::NonFiniteValue { .. })
    ));
    assert_eq!(er.link_resistance_eps(), 1e-15);

    let mut rc = ResistanceCurvatureConfig::default();
    assert_eq!(rc.steps(), 2);
    assert_eq!(rc.eta().to_bits(), 0.2_f64.to_bits());
    assert_eq!(rc.kappa_max().to_bits(), 2.0_f64.to_bits());
    assert_eq!(rc.min_edge_length().to_bits(), 1e-6_f64.to_bits());
    assert_eq!(rc.hyperbolic_threshold().to_bits(), (-0.05_f64).to_bits());
    assert_eq!(rc.spherical_threshold().to_bits(), 0.2_f64.to_bits());
    assert_eq!(rc.torus_std_threshold().to_bits(), 0.05_f64.to_bits());
    assert_eq!(rc.torus_deg_cv_threshold().to_bits(), 0.02_f64.to_bits());
    rc.validate().unwrap();

    assert!(matches!(
        rc.set_torus_deg_cv_threshold(-0.01),
        Err(CoreError::InvalidInput(_))
    ));
    assert!(matches!(
        rc.set_torus_deg_cv_threshold(f64::NAN),
        Err(CoreError::NonFiniteValue { .. })
    ));
    assert_eq!(rc.torus_deg_cv_threshold(), 0.02);
    assert!(matches!(
        rc.set_hyperbolic_threshold(0.5),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(rc.hyperbolic_threshold(), -0.05);
}
