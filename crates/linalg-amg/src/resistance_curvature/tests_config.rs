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
    assert_eq!(rc.kappa_max().to_bits(), 4.0_f64.to_bits());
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

#[test]
fn test_t57_centered_flow_tree_star_branching_and_kn_no_kink() {
    use egraph_core::Graph;

    // 1. Tree Gauss-Bonnet invariance & leaf vs internal branch separation.
    // Two degree-3 hubs (0, 1) with 2 leaves each (2,3 on 0; 4,5 on 1):
    // bridge (0,1) has d_u+d_v=6 -> kappa=-2 < mean, leaves have d_u+d_v=4 -> kappa=0 > mean.
    let tree = Graph::<()>::from_unweighted_edges(
        6,
        &[(0, 1), (0, 2), (0, 3), (1, 4), (1, 5)],
        false,
        false,
    )
    .unwrap();
    let res_tree = resistance_curvature_flow(
        &tree,
        &ResistanceCurvatureConfig::default()
            .with_steps(4)
            .with_eta(0.2),
    )
    .unwrap();
    let sum_p: f64 = res_tree.vertex_curvatures.iter().sum();
    assert!((sum_p - 1.0).abs() < 1e-11);
    // Bridge edge (0,1) lengthens > 1.0 while leaf edges shorten < 1.0.
    assert!(res_tree.edge_lengths[0] > 1.0);
    for &l_leaf in &res_tree.edge_lengths[1..] {
        assert!(l_leaf < 1.0);
    }

    // 2. Star K_{1, 6}: centered equilibrium holds cleanly across steps = 2..=10, and
    // perturbed lengths exhibit smooth contraction for eta*(6-3) < 2 vs sign flip for eta*(6-3) > 2.
    let star_edges: Vec<(u32, u32)> = (1..=6u32).map(|v| (0, v)).collect();
    let pert_lens = vec![1.01, 0.99, 1.0, 1.0, 1.0, 1.0];
    let star_pert = Graph::from_edges(7, &star_edges, Some(&pert_lens), false, false).unwrap();
    let star_stable = resistance_curvature_flow(
        &star_pert,
        &ResistanceCurvatureConfig::default()
            .with_steps(1)
            .with_eta(0.2),
    )
    .unwrap();
    // lambda_perp = 1 - 0.2*(6-3) = +0.4 > 0 => edge 0 stays > edge 1.
    assert!(star_stable.edge_lengths[0] > star_stable.edge_lengths[1]);
    let star_flip = resistance_curvature_flow(
        &star_pert,
        &ResistanceCurvatureConfig::default()
            .with_steps(1)
            .with_eta(0.8),
    )
    .unwrap();
    // lambda_perp = 1 - 0.8*(6-3) = -1.4 < 0 => sign flip: edge 0 < edge 1.
    assert!(star_flip.edge_lengths[0] < star_flip.edge_lengths[1]);

    // 3. K_6 with centered update and kappa_max = 4.0 eliminates the kappa_max = 2.0 one-sided kink
    // across steps = 2..=10.
    let mut k6_edges = Vec::new();
    for u in 0..6u32 {
        for v in (u + 1)..6u32 {
            k6_edges.push((u, v));
        }
    }
    let k6_unif = Graph::<()>::from_unweighted_edges(6, &k6_edges, false, false).unwrap();
    for steps in [2usize, 5, 10] {
        let res_k6 = resistance_curvature_flow(
            &k6_unif,
            &ResistanceCurvatureConfig::default().with_steps(steps),
        )
        .unwrap();
        for &len in &res_k6.edge_lengths {
            assert!((len - 1.0).abs() < 1e-11);
        }
        for &k in &res_k6.link_curvatures {
            assert!((k - 2.0).abs() < 1e-10);
        }
    }
    // Check symmetric derivative around kappa = 2.0: +eps and -eps perturbations have matching |delta_len|.
    let mut lens_pos = vec![1.0_f64; k6_edges.len()];
    let mut lens_neg = vec![1.0_f64; k6_edges.len()];
    lens_pos[0] = 1.0 + 1e-4;
    lens_neg[0] = 1.0 - 1e-4;
    let k6_pos = Graph::from_edges(6, &k6_edges, Some(&lens_pos), false, false).unwrap();
    let k6_neg = Graph::from_edges(6, &k6_edges, Some(&lens_neg), false, false).unwrap();
    let cfg1 = ResistanceCurvatureConfig::default()
        .with_steps(1)
        .with_eta(0.2);
    let r_pos = resistance_curvature_flow(&k6_pos, &cfg1).unwrap();
    let r_neg = resistance_curvature_flow(&k6_neg, &cfg1).unwrap();
    let d_pos = (r_pos.edge_lengths[0] - 1.0).abs();
    let d_neg = (r_neg.edge_lengths[0] - 1.0).abs();
    assert!(
        (d_pos - d_neg).abs() / d_pos < 1e-3,
        "one-sided kink detected on K_6: d_pos={d_pos}, d_neg={d_neg}"
    );
}
