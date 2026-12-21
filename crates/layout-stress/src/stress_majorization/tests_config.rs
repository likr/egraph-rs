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
    assert!(!def.coincident_escape());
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
        .with_backtrack_alphas(vec![0.5, 0.25, 0.1])
        .with_coincident_escape(true);
    assert!(cfg.coincident_escape());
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
        .unwrap()
        .set_coincident_escape(false);
    assert!(!cfg.coincident_escape());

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

#[test]
fn test_stress_majorization_min_norm_and_twin_coincident_escape() {
    use egraph_core::{Layout3d, LayoutNd, MetricSpace};

    // Structural twins (2, 3) connected identically to (0, 1) with target distance 2 between twins.
    let twin_graph = Graph::<()>::from_unweighted_edges(
        4,
        &[(0, 1), (0, 2), (0, 3), (1, 2), (1, 3)],
        false,
        false,
    )
    .unwrap();

    // 1) Default config preserves v6.0.0 min_norm=1e-4 guard: exact coincident twins stay collapsed.
    let default_cfg = StressMajorizationConfig::default();
    assert_eq!(default_cfg.min_norm, 1e-4);
    assert!(!default_cfg.coincident_escape);
    let mut l_def =
        Layout2d::from_xy(vec![-0.5, 0.5, 0.0, 0.0], vec![0.0, 0.0, 0.25, 0.25]).unwrap();
    let mut s_def =
        StressMajorizationSolver::<Layout2d<f64>>::from_unweighted_graph(&twin_graph, default_cfg)
            .unwrap();
    s_def.run(&mut l_def).unwrap();
    let sep_def = (l_def.x()[2] - l_def.x()[3]).hypot(l_def.y()[2] - l_def.y()[3]);
    assert!(
        sep_def < 1e-4,
        "default min_norm must preserve legacy behavior on coincident twins, got {sep_def}"
    );

    // 2) Lowering min_norm via with_min_norm separates near-coincident twins (sep=1e-6 < 1e-4).
    let mut l_near_def =
        Layout2d::from_xy(vec![-0.5, 0.5, 0.0, 0.0], vec![0.0, 0.0, 0.25, 0.25 + 1e-6]).unwrap();
    let mut s_near_def = StressMajorizationSolver::<Layout2d<f64>>::from_unweighted_graph(
        &twin_graph,
        StressMajorizationConfig::default(),
    )
    .unwrap();
    s_near_def.run(&mut l_near_def).unwrap();
    let sep_near_def =
        (l_near_def.x()[2] - l_near_def.x()[3]).hypot(l_near_def.y()[2] - l_near_def.y()[3]);
    assert!(sep_near_def < 1e-4);

    let mut l_near_low =
        Layout2d::from_xy(vec![-0.5, 0.5, 0.0, 0.0], vec![0.0, 0.0, 0.25, 0.25 + 1e-6]).unwrap();
    let mut s_near_low = StressMajorizationSolver::<Layout2d<f64>>::from_unweighted_graph(
        &twin_graph,
        StressMajorizationConfig::default().with_min_norm(1e-10),
    )
    .unwrap();
    s_near_low.run(&mut l_near_low).unwrap();
    let sep_near_low =
        (l_near_low.x()[2] - l_near_low.x()[3]).hypot(l_near_low.y()[2] - l_near_low.y()[3]);
    assert!(
        sep_near_low > 1.5
            && s_near_low.compute_stress(&l_near_low).unwrap()
                < s_near_def.compute_stress(&l_near_def).unwrap(),
        "with_min_norm(1e-10) should separate near-coincident twins and reduce stress, got {sep_near_low}"
    );

    // 3) Opt-in coincident_escape deterministically separates exact coincident vertices across
    //    2D, 3D, Nd, and Riemannian manifolds.
    let escape_cfg = StressMajorizationConfig::default()
        .with_coincident_escape(true)
        .with_max_iterations(120);
    let mut l_2d_a = Layout2d::from_xy(vec![0.0; 4], vec![0.0; 4]).unwrap();
    let mut l_2d_b = l_2d_a.clone();
    let mut s_2d_a = StressMajorizationSolver::<Layout2d<f64>>::from_unweighted_graph(
        &twin_graph,
        escape_cfg.clone(),
    )
    .unwrap();
    let mut s_2d_b = StressMajorizationSolver::<Layout2d<f64>>::from_unweighted_graph(
        &twin_graph,
        escape_cfg.clone(),
    )
    .unwrap();
    s_2d_a.run(&mut l_2d_a).unwrap();
    s_2d_b.run(&mut l_2d_b).unwrap();
    assert_eq!(l_2d_a.x(), l_2d_b.x());
    assert_eq!(l_2d_a.y(), l_2d_b.y());
    let sep_2d = (l_2d_a.x()[2] - l_2d_a.x()[3]).hypot(l_2d_a.y()[2] - l_2d_a.y()[3]);
    assert!(sep_2d > 1.0, "2D coincident escape sep={sep_2d}");

    let mut l_3d = Layout3d::from_xyz(vec![0.0; 4], vec![0.0; 4], vec![0.0; 4]).unwrap();
    let mut s_3d = StressMajorizationSolver::<Layout3d<f64>>::from_unweighted_graph(
        &twin_graph,
        escape_cfg.clone(),
    )
    .unwrap();
    s_3d.run(&mut l_3d).unwrap();
    let sep_3d = ((l_3d.x()[2] - l_3d.x()[3]).powi(2)
        + (l_3d.y()[2] - l_3d.y()[3]).powi(2)
        + (l_3d.z()[2] - l_3d.z()[3]).powi(2))
    .sqrt();
    assert!(sep_3d > 1.0, "3D coincident escape sep={sep_3d}");

    let mut l_nd = LayoutNd::<f64>::zeros(4, 4).unwrap();
    let mut s_nd = StressMajorizationSolver::<LayoutNd<f64>>::from_unweighted_graph(
        &twin_graph,
        escape_cfg.clone(),
    )
    .unwrap();
    s_nd.run(&mut l_nd).unwrap();
    let sep_nd = l_nd.distance(2, 3);
    assert!(sep_nd > 1.0, "Nd coincident escape sep={sep_nd}");

    let mut l_sph = ManifoldLayout2d::<f64>::from_xy(
        ManifoldKind::Spherical,
        vec![0.5, 0.9, 0.7, 0.7],
        vec![0.2, 0.4, 0.3, 0.3],
    )
    .unwrap();
    let mut s_sph = StressMajorizationSolver::<ManifoldLayout2d<f64>>::from_unweighted_graph(
        &twin_graph,
        escape_cfg,
    )
    .unwrap();
    s_sph.run(&mut l_sph).unwrap();
    let sep_sph = l_sph.distance(2, 3);
    assert!(sep_sph > 0.2, "Spherical coincident escape sep={sep_sph}");
}
