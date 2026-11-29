//! Integration tests for Wave 3 R1 config accessors, rollback validation, `Exact` and
//! `BarnesHut` configurability, `Auto2d`/`Auto3d`, and solver `.config()` getters.

use egraph_core::{CoreError, Graph, Layout2d, Layout3d};
use egraph_layout_neighbor::{
    Auto2d, Auto3d, BarnesHut, Exact, GuMapConfig, GuMapSolver, IbUmapBackend2d, IbUmapConfig,
    IbUmapSolver, LinearFft, TFdpBackend2d, TFdpBackend3d, TFdpConfig, TFdpSolver, TsNetBackend2d,
    TsNetBackend3d, TsNetConfig, TsNetSolver,
};
use egraph_spatial_fft::IbFftConfig;

fn make_triangle() -> Graph<f64> {
    Graph::<f64>::from_edges(3, &[(0, 1), (1, 2), (0, 2)], None, false, false).unwrap()
}

#[test]
fn exact_backend_defaults_accessors_rollback_and_solver_validation() {
    let exact = Exact::default();
    assert_eq!(exact, Exact::new());
    assert_eq!(exact.min_total_z().to_bits(), 1e-12_f64.to_bits());
    assert_eq!(exact.entropy_min_dist().to_bits(), 1e-12_f64.to_bits());
    exact.validate().unwrap();

    let mut e = exact
        .clone()
        .with_min_total_z(1e-9)
        .with_entropy_min_dist(1e-10);
    assert_eq!(e.min_total_z(), 1e-9);
    assert_eq!(e.entropy_min_dist(), 1e-10);
    e.validate().unwrap();

    assert!(e.set_min_total_z(0.0).is_err());
    assert_eq!(e.min_total_z(), 1e-9);
    assert!(matches!(
        e.set_min_total_z(f64::NAN),
        Err(CoreError::NonFiniteValue { .. })
    ));
    assert_eq!(e.min_total_z(), 1e-9);
    e.set_min_total_z(1e-8).unwrap();
    assert_eq!(e.min_total_z(), 1e-8);

    assert!(e.set_entropy_min_dist(-1e-6).is_err());
    assert_eq!(e.entropy_min_dist(), 1e-10);
    assert!(matches!(
        e.set_entropy_min_dist(f64::INFINITY),
        Err(CoreError::NonFiniteValue { .. })
    ));
    assert_eq!(e.entropy_min_dist(), 1e-10);
    e.set_entropy_min_dist(0.0).unwrap();
    assert_eq!(e.entropy_min_dist(), 0.0);

    let bad_exact = Exact::new().with_min_total_z(0.0);
    assert!(TsNetBackend2d::Exact(bad_exact.clone()).validate().is_err());
    assert!(TsNetBackend3d::Exact(bad_exact.clone()).validate().is_err());
    assert!(TFdpBackend2d::Exact(bad_exact.clone()).validate().is_err());
    assert!(TFdpBackend3d::Exact(bad_exact.clone()).validate().is_err());
    assert!(
        IbUmapBackend2d::Exact(bad_exact.clone())
            .validate()
            .is_err()
    );

    let g = make_triangle();
    assert!(
        TsNetSolver::<Layout2d<f64>, Exact>::new_with_backend(
            &g,
            TsNetConfig::new(),
            bad_exact.clone(),
        )
        .is_err()
    );
    assert!(
        TFdpSolver::<Layout2d<f64>, Exact>::new_with_backend(
            &g,
            TFdpConfig::new(),
            bad_exact.clone(),
        )
        .is_err()
    );
    assert!(
        IbUmapSolver::<Layout2d<f64>, Exact>::new_with_backend(&g, IbUmapConfig::new(), bad_exact)
            .is_err()
    );
}

#[test]
fn barnes_hut_backend_defaults_accessors_rollback_and_3d_init() {
    let bh = BarnesHut::default();
    assert_eq!(bh.theta().to_bits(), 0.5_f64.to_bits());
    assert_eq!(bh.quadtree_max_depth(), 32);
    assert_eq!(bh.coincident_dist_sq().to_bits(), 1e-12_f64.to_bits());
    bh.validate().unwrap();

    let mut mut_bh = BarnesHut::new(0.4)
        .with_quadtree_max_depth(48)
        .with_coincident_dist_sq(1e-10);
    assert_eq!(mut_bh.theta(), 0.4);
    assert_eq!(mut_bh.quadtree_max_depth(), 48);
    assert_eq!(mut_bh.coincident_dist_sq(), 1e-10);
    mut_bh.validate().unwrap();

    assert!(mut_bh.set_theta(-0.1).is_err());
    assert_eq!(mut_bh.theta(), 0.4);
    assert!(mut_bh.set_theta(f64::NAN).is_err());
    assert_eq!(mut_bh.theta(), 0.4);

    assert!(mut_bh.set_quadtree_max_depth(0).is_err());
    assert_eq!(mut_bh.quadtree_max_depth(), 48);
    assert!(mut_bh.set_quadtree_max_depth(usize::MAX).is_err());
    assert_eq!(mut_bh.quadtree_max_depth(), 48);

    assert!(mut_bh.set_coincident_dist_sq(-1e-12).is_err());
    assert_eq!(mut_bh.coincident_dist_sq(), 1e-10);
    assert!(matches!(
        mut_bh.set_coincident_dist_sq(f64::NAN),
        Err(CoreError::NonFiniteValue { .. })
    ));
    assert_eq!(mut_bh.coincident_dist_sq(), 1e-10);

    mut_bh.set_quadtree_max_depth(64).unwrap();
    mut_bh.set_coincident_dist_sq(1e-14).unwrap();
    assert_eq!(mut_bh.quadtree_max_depth(), 64);
    assert_eq!(mut_bh.coincident_dist_sq(), 1e-14);

    let g = make_triangle();
    let s_ts3 = TsNetSolver::<Layout3d<f64>, BarnesHut>::new_with_backend(
        &g,
        TsNetConfig::new(),
        mut_bh.clone(),
    )
    .unwrap();
    assert_eq!(s_ts3.backend().quadtree_max_depth(), 64);
    let s_tf3 = TFdpSolver::<Layout3d<f64>, BarnesHut>::new_with_backend(
        &g,
        TFdpConfig::new(),
        mut_bh.clone(),
    )
    .unwrap();
    assert_eq!(s_tf3.backend().coincident_dist_sq(), 1e-14);
}

#[test]
fn auto2d_auto3d_setters_rollback_and_solver_config_getters() {
    let mut a2 = Auto2d::default();
    assert_eq!(a2.exact_threshold(), 256);
    a2.set_exact_threshold(128).unwrap();
    assert_eq!(a2.exact_threshold(), 128);

    let invalid_lin = LinearFft::new().with_ibfft(IbFftConfig::default().with_intervals(0));
    assert!(a2.set_linear_fft(invalid_lin).is_err());
    assert_eq!(a2.linear_fft().intervals(), 25);
    assert!(
        a2.set_ibfft(IbFftConfig::default().with_intervals(0))
            .is_err()
    );
    assert_eq!(a2.linear_fft().intervals(), 25);
    a2.set_ibfft(IbFftConfig::default().with_intervals(32))
        .unwrap();
    assert_eq!(a2.linear_fft().intervals(), 32);

    let mut a3 = Auto3d::default();
    assert_eq!(a3.exact_threshold(), 256);
    assert_eq!(a3.theta(), 0.5);
    a3.set_exact_threshold(64).unwrap();
    assert_eq!(a3.exact_threshold(), 64);
    assert!(a3.set_theta(-0.5).is_err());
    assert_eq!(a3.theta(), 0.5);
    assert!(a3.set_barnes_hut(BarnesHut::new(f64::NAN)).is_err());
    assert_eq!(a3.theta(), 0.5);
    a3.set_barnes_hut(BarnesHut::new(0.3).with_quadtree_max_depth(40))
        .unwrap();
    assert_eq!(a3.barnes_hut().quadtree_max_depth(), 40);

    let g = make_triangle();
    let ts_cfg = TsNetConfig::new().with_min_lambda_sum(1e-10);
    let tf_cfg = TFdpConfig::new().with_iterations(12);
    let ib_cfg = IbUmapConfig::new().with_max_2hop_per_node(16);
    let gu_cfg = GuMapConfig::new().with_grad_clamp(5.0);

    let ts = TsNetSolver::<Layout2d<f64>, Exact>::new(&g, ts_cfg).unwrap();
    assert_eq!(ts.config().min_lambda_sum(), 1e-10);

    let tf = TFdpSolver::<Layout2d<f64>, Exact>::new(&g, tf_cfg).unwrap();
    assert_eq!(tf.config().iterations, 12);

    let ib = IbUmapSolver::<Layout2d<f64>, Exact>::new(&g, ib_cfg).unwrap();
    assert_eq!(ib.config().max_2hop_per_node(), 16);

    let gu = GuMapSolver::<Layout2d<f64>>::new(&g, gu_cfg).unwrap();
    assert_eq!(gu.config().grad_clamp(), 5.0);
}
