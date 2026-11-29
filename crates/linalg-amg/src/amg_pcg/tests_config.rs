use egraph_core::CoreError;

use super::*;

#[test]
fn test_amg_pcg_config_defaults_and_fail_fast_rollback() {
    let mut cfg = AmgPcgConfig::default();
    assert_eq!(cfg.rel_tol().to_bits(), 1e-8_f64.to_bits());
    assert_eq!(cfg.abs_tol().to_bits(), 0.0_f64.to_bits());
    assert_eq!(cfg.max_iterations(), 500);
    assert_eq!(cfg.theta().to_bits(), 0.25_f64.to_bits());
    assert_eq!(cfg.max_levels(), 32);
    assert_eq!(cfg.max_coarse_size(), 64);
    assert_eq!(cfg.pre_sweeps(), 1);
    assert_eq!(cfg.post_sweeps(), 1);
    assert_eq!(cfg.max_agg_size(), 8);
    assert_eq!(cfg.diag_eps().to_bits(), 1e-14_f64.to_bits());
    assert_eq!(cfg.eig_eps().to_bits(), 1e-12_f64.to_bits());
    assert_eq!(cfg.sym_tol().to_bits(), 1e-10_f64.to_bits());
    assert_eq!(cfg.seed(), 42);
    assert!(!cfg.randomize_ties());
    assert_eq!(cfg.residual_recompute_interval(), 50);
    assert_eq!(cfg.stalled_coarsest_sgs_sweeps(), 10);
    assert_eq!(cfg.smoother_diag_eps().to_bits(), 1e-30_f64.to_bits());
    assert_eq!(cfg.jacobi_coarsest_max_sweeps(), 120);
    assert_eq!(cfg.jacobi_coarsest_tol().to_bits(), 1e-12_f64.to_bits());
    cfg.validate().unwrap();

    // Invalid updates reject fail-fast without mutating stored values.
    assert!(matches!(
        cfg.set_residual_recompute_interval(0),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg.residual_recompute_interval(), 50);
    assert!(matches!(
        cfg.set_stalled_coarsest_sgs_sweeps(0),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg.stalled_coarsest_sgs_sweeps(), 10);
    assert!(matches!(
        cfg.set_smoother_diag_eps(-1.0),
        Err(CoreError::InvalidInput(_))
    ));
    assert!(matches!(
        cfg.set_smoother_diag_eps(f64::NAN),
        Err(CoreError::NonFiniteValue { .. })
    ));
    assert_eq!(cfg.smoother_diag_eps(), 1e-30);
    assert!(matches!(
        cfg.set_jacobi_coarsest_max_sweeps(0),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg.jacobi_coarsest_max_sweeps(), 120);
    assert!(matches!(
        cfg.set_jacobi_coarsest_tol(0.0),
        Err(CoreError::InvalidInput(_))
    ));
    assert!(matches!(
        cfg.set_jacobi_coarsest_tol(f64::INFINITY),
        Err(CoreError::NonFiniteValue { .. })
    ));
    assert_eq!(cfg.jacobi_coarsest_tol(), 1e-12);
}
