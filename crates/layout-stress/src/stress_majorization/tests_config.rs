use egraph_core::{CoreError, Graph, IterativeSolver, Layout2d, ManifoldKind, ManifoldLayout2d};

use super::{StressMajorizationConfig, StressMajorizationSolver};

#[test]
fn test_stress_majorization_config_r1_defaults_accessors_rollback_and_solver_config() {
    let def = StressMajorizationConfig::default();
    assert_eq!(def.epsilon().to_bits(), 1e-4_f64.to_bits());
    assert_eq!(def.max_iterations(), 100);
    assert_eq!(def.pcg_tolerance().to_bits(), 1e-6_f64.to_bits());
    assert_eq!(def.pcg_max_iterations(), None);
    assert_eq!(def.min_norm().to_bits(), 1e-4_f64.to_bits());
    let expected_alphas = [0.75_f64, 0.5, 0.25, 0.125, 0.0625, 0.03125];
    assert_eq!(def.backtrack_alphas().len(), expected_alphas.len());
    for (a, b) in def.backtrack_alphas().iter().zip(expected_alphas.iter()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }

    let mut cfg = StressMajorizationConfig::new()
        .with_epsilon(1e-5)
        .with_max_iterations(25)
        .with_pcg_tolerance(1e-7)
        .with_pcg_max_iterations(Some(32))
        .with_min_norm(1e-5)
        .with_backtrack_alphas(vec![0.5, 0.25, 0.1]);
    cfg.validate().unwrap();

    cfg.set_epsilon(0.0)
        .unwrap()
        .set_max_iterations(15)
        .unwrap()
        .set_pcg_tolerance(0.0)
        .unwrap()
        .set_pcg_max_iterations(None)
        .unwrap()
        .set_min_norm(1e-6)
        .unwrap()
        .set_backtrack_alphas(vec![0.8, 0.4])
        .unwrap();

    let snapshot = cfg.clone();
    assert!(matches!(
        cfg.set_epsilon(-1e-4),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_epsilon(f64::NAN),
        Err(CoreError::NonFiniteValue { .. })
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_pcg_tolerance(-1e-6),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_pcg_tolerance(f64::INFINITY),
        Err(CoreError::NonFiniteValue { .. })
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_pcg_max_iterations(Some(0)),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_min_norm(0.0),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_backtrack_alphas(vec![]),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_backtrack_alphas(vec![0.5, 0.0]),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_backtrack_alphas(vec![0.5, -0.25]),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg, snapshot);
    assert!(matches!(
        cfg.set_backtrack_alphas(vec![0.5, f64::NAN]),
        Err(CoreError::NonFiniteValue { .. })
    ));
    assert_eq!(cfg, snapshot);

    let g = Graph::<()>::from_unweighted_edges(4, &[(0, 1), (1, 2), (2, 3)], false, false).unwrap();
    let mut s_euclid =
        StressMajorizationSolver::<Layout2d<f64>>::from_unweighted_graph(&g, cfg.clone()).unwrap();
    assert_eq!(s_euclid.config(), &cfg);
    let mut l_euclid = Layout2d::init(4, 7, 1.0).unwrap();
    assert!(s_euclid.run(&mut l_euclid).unwrap().is_finished());

    let mut s_riem =
        StressMajorizationSolver::<ManifoldLayout2d<f64>>::from_unweighted_graph(&g, cfg.clone())
            .unwrap();
    assert_eq!(s_riem.config(), &cfg);
    let mut l_riem = ManifoldLayout2d::<f64>::init(ManifoldKind::Spherical, 4, 7, 1.0).unwrap();
    assert!(s_riem.run(&mut l_riem).unwrap().is_finished());
    l_riem.validate_finite().unwrap();
}
