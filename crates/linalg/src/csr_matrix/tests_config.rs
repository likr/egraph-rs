use egraph_core::{CoreError, Graph};

use super::*;

#[test]
fn test_spectrum_estimate_config_defaults_validation_and_methods() {
    let mut cfg = SpectrumEstimateConfig::default();
    assert_eq!(cfg.power_iters(), 10);
    assert_eq!(cfg.power_safety_factor().to_bits(), 1.02_f64.to_bits());
    assert_eq!(cfg.lanczos_steps(), 16);
    assert_eq!(cfg.lanczos_safety_factor().to_bits(), 1.05_f64.to_bits());
    assert_eq!(cfg.seed(), 42);
    assert_eq!(SpectrumEstimateConfig::new(), cfg);
    cfg.validate().unwrap();

    // Invalid set_* rejects fail-fast and rolls back without leaving partial mutations.
    assert!(matches!(
        cfg.set_power_iters(0),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg.power_iters(), 10);
    assert!(matches!(
        cfg.set_power_safety_factor(0.99),
        Err(CoreError::InvalidInput(_))
    ));
    assert!(matches!(
        cfg.set_power_safety_factor(f64::NAN),
        Err(CoreError::NonFiniteValue { .. })
    ));
    assert_eq!(cfg.power_safety_factor(), 1.02);
    assert!(matches!(
        cfg.set_lanczos_steps(0),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg.lanczos_steps(), 16);
    assert!(matches!(
        cfg.set_lanczos_safety_factor(0.5),
        Err(CoreError::InvalidInput(_))
    ));
    assert!(matches!(
        cfg.set_lanczos_safety_factor(f64::INFINITY),
        Err(CoreError::NonFiniteValue { .. })
    ));
    assert_eq!(cfg.lanczos_safety_factor(), 1.05);

    cfg.set_seed(99).unwrap();
    assert_eq!(cfg.seed(), 99);

    let g = Graph::<f64>::from_edges(
        6,
        &[(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)],
        None,
        false,
        false,
    )
    .unwrap();
    let l_sym = symmetric_normalized_laplacian(&g).0;
    let custom = SpectrumEstimateConfig::new()
        .with_power_iters(12)
        .with_power_safety_factor(1.03)
        .with_lanczos_steps(8)
        .with_lanczos_safety_factor(1.04)
        .with_seed(7);
    assert_eq!(
        l_sym.estimate_lambda_max_with_config(&custom).unwrap(),
        l_sym.estimate_lambda_max(12, 1.03, 7).unwrap()
    );
    assert_eq!(
        l_sym
            .estimate_lambda_max_lanczos_with_config(&custom)
            .unwrap(),
        l_sym.estimate_lambda_max_lanczos(8, 1.04, 7).unwrap()
    );
    let mut op1 = &l_sym;
    let mut op2 = &l_sym;
    assert_eq!(
        estimate_lambda_max_operator_with_config(&mut op1, &custom).unwrap(),
        estimate_lambda_max_operator(&mut op2, 8, 1.04, 7).unwrap()
    );

    let invalid = SpectrumEstimateConfig::new().with_lanczos_steps(0);
    assert!(
        l_sym
            .estimate_lambda_max_lanczos_with_config(&invalid)
            .is_err()
    );
    assert!(estimate_lambda_max_operator_with_config(&mut op1, &invalid).is_err());
}
