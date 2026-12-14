use egraph_core::{CoreError, Layout2d};

use crate::backends::Exact;

use super::super::ib_umap_config::{IbUmapConfig, IbUmapHubDamping};
use super::super::ib_umap_repulsion::IbUmapRepulsion;
use super::super::quadtree::FieldQuadtree;

#[test]
fn test_ib_umap_config_bit_exact_defaults_and_r1_rollback() {
    let def = IbUmapConfig::default();
    assert_eq!(def.iterations(), 200);
    assert_eq!(def.learning_rate().to_bits(), 1.0_f64.to_bits());
    assert_eq!(def.min_dist().to_bits(), 0.1_f64.to_bits());
    assert_eq!(def.spread().to_bits(), 1.0_f64.to_bits());
    assert_eq!(def.a(), None);
    assert_eq!(def.b(), None);
    assert_eq!(def.c_k().to_bits(), 4.0_f64.to_bits());
    assert_eq!(def.repulsive_eps().to_bits(), 0.05_f64.to_bits());
    assert_eq!(def.tau_scale().to_bits(), 4.0_f64.to_bits());
    assert!(def.hub_damping());
    assert_eq!(def.hub_damping_mode(), &IbUmapHubDamping::InverseDegree);
    assert!(!def.normalize_attraction_by_median_row_sum());
    assert_eq!(def.max_2hop_per_node(), 32);
    assert_eq!(def.sigma_iters(), 64);
    assert_eq!(def.sigma_tolerance().to_bits(), 1e-5_f64.to_bits());
    assert_eq!(def.tier2_margin().to_bits(), 1.1_f64.to_bits());
    assert_eq!(def.min_dist_sq_clamp().to_bits(), 1e-8_f64.to_bits());
    assert_eq!(def.eps_dist().to_bits(), 1e-6_f64.to_bits());
    assert_eq!(def.seed(), 42);

    let mut cfg = def.clone();

    cfg.set_iterations(50).unwrap();
    assert_eq!(cfg.iterations(), 50);

    assert!(cfg.set_learning_rate(0.0).is_err());
    assert_eq!(cfg.learning_rate(), 1.0);
    cfg.set_learning_rate(0.5).unwrap();
    assert_eq!(cfg.learning_rate(), 0.5);

    assert!(cfg.set_min_dist(-0.1).is_err());
    assert_eq!(cfg.min_dist(), 0.1);
    assert!(cfg.set_spread(0.0).is_err());
    assert_eq!(cfg.spread(), 1.0);

    assert!(cfg.set_a(Some(-1.0)).is_err());
    assert_eq!(cfg.a(), None);
    cfg.set_a(Some(1.5)).unwrap();
    assert_eq!(cfg.a(), Some(1.5));

    assert!(cfg.set_b(Some(0.0)).is_err());
    assert_eq!(cfg.b(), None);
    cfg.set_b(Some(0.9)).unwrap();
    assert_eq!(cfg.b(), Some(0.9));

    assert!(cfg.set_c_k(-0.1).is_err());
    assert_eq!(cfg.c_k(), 4.0);
    cfg.set_c_k(2.5).unwrap();
    assert_eq!(cfg.c_k(), 2.5);

    assert!(cfg.set_repulsive_eps(0.0).is_err());
    assert_eq!(cfg.repulsive_eps(), 0.05);
    cfg.set_repulsive_eps(0.1).unwrap();
    assert_eq!(cfg.repulsive_eps(), 0.1);

    assert!(cfg.set_tau_scale(f64::NAN).is_err());
    assert_eq!(cfg.tau_scale(), 4.0);
    cfg.set_tau_scale(3.0).unwrap();
    assert_eq!(cfg.tau_scale(), 3.0);

    // Hub damping sync & rollback on invalid explicit vector.
    cfg.set_hub_damping(false).unwrap();
    assert!(!cfg.hub_damping());
    assert_eq!(cfg.hub_damping_mode(), &IbUmapHubDamping::None);
    assert!(cfg.set_hub_eta(vec![1.0, -0.5]).is_err());
    assert!(!cfg.hub_damping());
    assert_eq!(cfg.hub_damping_mode(), &IbUmapHubDamping::None);
    cfg.set_hub_eta(vec![1.0, 0.5]).unwrap();
    assert!(cfg.hub_damping());
    assert_eq!(
        cfg.hub_damping_mode(),
        &IbUmapHubDamping::Explicit(vec![1.0, 0.5])
    );

    cfg.set_normalize_attraction_by_median_row_sum(true)
        .unwrap();
    assert!(cfg.normalize_attraction_by_median_row_sum());

    cfg.set_max_2hop_per_node(16).unwrap();
    assert_eq!(cfg.max_2hop_per_node(), 16);

    assert!(cfg.set_sigma_iters(0).is_err());
    assert_eq!(cfg.sigma_iters(), 64);
    cfg.set_sigma_iters(32).unwrap();
    assert_eq!(cfg.sigma_iters(), 32);

    assert!(matches!(
        cfg.set_sigma_tolerance(f64::NAN),
        Err(CoreError::NonFiniteValue { .. })
    ));
    assert_eq!(cfg.sigma_tolerance(), 1e-5);
    cfg.set_sigma_tolerance(1e-6).unwrap();
    assert_eq!(cfg.sigma_tolerance(), 1e-6);

    assert!(cfg.set_tier2_margin(0.0).is_err());
    assert_eq!(cfg.tier2_margin(), 1.1);
    cfg.set_tier2_margin(1.25).unwrap();
    assert_eq!(cfg.tier2_margin(), 1.25);

    assert!(cfg.set_min_dist_sq_clamp(0.0).is_err());
    assert_eq!(cfg.min_dist_sq_clamp(), 1e-8);
    cfg.set_min_dist_sq_clamp(1e-7).unwrap();
    assert_eq!(cfg.min_dist_sq_clamp(), 1e-7);

    assert!(cfg.set_eps_dist(-1e-6).is_err());
    assert_eq!(cfg.eps_dist(), 1e-6);
    cfg.set_eps_dist(1e-5).unwrap();
    assert_eq!(cfg.eps_dist(), 1e-5);

    cfg.set_seed(777).unwrap();
    assert_eq!(cfg.seed(), 777);
}

#[test]
fn test_field_quadtree_deep_depth_no_panic_and_matches_exact() {
    let mut qt = FieldQuadtree::new();
    assert!(qt.set_max_depth(0).is_err());
    assert!(qt.set_coincident_dist_sq(-1.0).is_err());
    assert!(matches!(
        qt.set_coincident_dist_sq(f64::NAN),
        Err(CoreError::NonFiniteValue { .. })
    ));
    qt.set_max_depth(128).unwrap();
    qt.set_coincident_dist_sq(0.0).unwrap();

    // Multi-scale nested cluster forcing deep subdivision (> 45 levels).
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    for k in 0..48 {
        let s = 2.0_f64.powi(-k);
        xs.push(s);
        ys.push(s * 0.5);
    }
    xs.push(4.0);
    ys.push(4.0);
    let n = xs.len();

    qt.build_xy(&xs, &ys).unwrap();
    let mut fx_qt = vec![0.0_f64; n];
    let mut fy_qt = vec![0.0_f64; n];
    let eps = 0.05;
    let a = 1.6;
    let b = 0.9;
    let c_k = 4.0;
    let two_b_ck = 2.0 * b * c_k;
    qt.compute_isotropic_repulsion(
        0.0,
        |d2| {
            let d2_pos = d2.max(0.0);
            two_b_ck / ((eps + d2_pos) * (1.0 + a * d2_pos.powf(b)))
        },
        &mut fx_qt,
        &mut fy_qt,
    )
    .unwrap();

    let layout = Layout2d::from_xy(xs, ys).unwrap();
    let mut exact_forces = vec![0.0_f64; n * 2];
    let mut ex_st =
        <Exact as IbUmapRepulsion<Layout2d<f64>>>::init_state(&Exact::new(), n).unwrap();
    Exact::new()
        .compute_repulsion(
            &mut ex_st,
            &layout,
            a,
            b,
            c_k,
            eps,
            egraph_core::ForceBufferMut::Interleaved {
                values: &mut exact_forces,
                num_nodes: n,
                dims: 2,
            },
        )
        .unwrap();

    for i in 0..n {
        assert!(fx_qt[i].is_finite() && fy_qt[i].is_finite());
        assert!(
            (fx_qt[i] - exact_forces[2 * i]).abs() < 1e-10,
            "x[{i}] mismatch: qt={} exact={}",
            fx_qt[i],
            exact_forces[2 * i]
        );
        assert!(
            (fy_qt[i] - exact_forces[2 * i + 1]).abs() < 1e-10,
            "y[{i}] mismatch: qt={} exact={}",
            fy_qt[i],
            exact_forces[2 * i + 1]
        );
    }
}
