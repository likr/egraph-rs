use egraph::core::{ManifoldKind, ManifoldLayout2d, ManifoldMetric};
#[cfg(any(feature = "linalg", feature = "neighborhood"))]
use egraph::prelude::Graph;
use egraph::prelude::{
    ManifoldKind as PreludeManifoldKind, ManifoldLayout2d as PreludeManifoldLayout2d,
    ManifoldMetric as PreludeManifoldMetric,
};

#[cfg(any(feature = "linalg", feature = "neighborhood"))]
fn cycle_graph(n: usize) -> Graph<f64> {
    let edges: Vec<(u32, u32)> = (0..n as u32).map(|i| (i, (i + 1) % (n as u32))).collect();
    Graph::<f64>::from_edges(n, &edges, None, false, false).expect("valid cycle graph")
}

#[test]
fn core_manifold_metric_and_layout_poincare_eps_contract() {
    // Verify prelude and core domain exports agree.
    let metric = ManifoldMetric::default();
    let _: PreludeManifoldMetric = metric.clone();
    assert_eq!(metric.poincare_eps_f64().to_bits(), 1e-5_f64.to_bits());
    assert_eq!(metric.poincare_eps_f32().to_bits(), 1e-4_f32.to_bits());
    assert_eq!(metric.scale().to_bits(), 1.0_f64.to_bits());
    assert_eq!(metric.aspect().to_bits(), 1.0_f64.to_bits());

    // Verify with_* builders and set_* rollback on invalid inputs.
    let mut custom = ManifoldMetric::default()
        .with_poincare_eps_f64(1e-3)
        .with_poincare_eps_f32(1e-2);
    assert_eq!(custom.poincare_eps_f64().to_bits(), 1e-3_f64.to_bits());
    assert_eq!(custom.poincare_eps_f32().to_bits(), 1e-2_f32.to_bits());

    for bad in [0.0, -1e-6, 0.5, 0.75, f64::NAN, f64::INFINITY] {
        assert!(custom.set_poincare_eps_f64(bad).is_err());
        assert_eq!(custom.poincare_eps_f64().to_bits(), 1e-3_f64.to_bits());
    }
    for bad in [0.0_f32, -1e-6, 0.5, 0.75, f32::NAN, f32::INFINITY] {
        assert!(custom.set_poincare_eps_f32(bad).is_err());
        assert_eq!(custom.poincare_eps_f32().to_bits(), 1e-2_f32.to_bits());
    }
    assert!(
        custom
            .clone()
            .with_poincare_eps_f64(0.5)
            .validate()
            .is_err()
    );
    assert!(custom.with_poincare_eps_f32(0.0).validate().is_err());

    // ManifoldLayout2d::<f64> and <f32> poincare_eps accessor, setter, and rollback.
    let mut l64 =
        ManifoldLayout2d::<f64>::init(PreludeManifoldKind::HyperbolicPoincare, 4, 42, 0.25)
            .expect("poincare f64");
    assert_eq!(l64.poincare_eps().to_bits(), 1e-5_f64.to_bits());
    for bad in [0.0, -0.1, 0.5, f64::NAN, f64::INFINITY] {
        assert!(l64.set_poincare_eps(bad).is_err());
        assert_eq!(l64.poincare_eps().to_bits(), 1e-5_f64.to_bits());
    }
    l64.set_poincare_eps(0.05).expect("valid eps f64");
    assert_eq!(l64.poincare_eps().to_bits(), 0.05_f64.to_bits());
    l64.set_point(0, 0.99, 0.99).expect("set_point");
    l64.project_all().expect("project_all");
    assert!(l64.x()[0].hypot(l64.y()[0]) <= 1.0 - 0.05 + 1e-12);

    let mut l32: PreludeManifoldLayout2d<f32> =
        ManifoldLayout2d::<f32>::init(ManifoldKind::HyperbolicPoincare, 4, 42, 0.25)
            .expect("poincare f32");
    assert_eq!((l32.poincare_eps() as f32).to_bits(), 1e-4_f32.to_bits());
    for bad in [0.0, 0.5, 1e-50, 0.499_999_999, f64::NAN, f64::INFINITY] {
        assert!(l32.set_poincare_eps(bad).is_err());
        assert_eq!((l32.poincare_eps() as f32).to_bits(), 1e-4_f32.to_bits());
    }
    l32.set_poincare_eps(0.05).expect("valid eps f32");
    assert_eq!((l32.poincare_eps() as f32).to_bits(), 0.05_f32.to_bits());
}

#[cfg(feature = "spatial")]
#[test]
fn spatial_trees_configs_and_octree_arbitrary_depth_contract() {
    use egraph::core::{Layout2d, Layout3d};
    use egraph::prelude::{ArenaOctree3d, ArenaQuadtree2d};
    use egraph::spatial::{DynamicKdTree, StaticKdTree};

    let mut qt = ArenaQuadtree2d::<f64>::new();
    assert_eq!(qt.max_depth(), 32);
    assert_eq!(qt.coincident_dist_sq().to_bits(), 1e-12_f64.to_bits());
    assert_eq!(qt.entropy_min_dist().to_bits(), 1e-6_f64.to_bits());
    assert!(qt.set_max_depth(0).is_err());
    assert_eq!(qt.max_depth(), 32);
    assert!(qt.set_coincident_dist_sq(-1.0).is_err());
    assert_eq!(qt.coincident_dist_sq().to_bits(), 1e-12_f64.to_bits());
    assert!(qt.set_entropy_min_dist(f64::NAN).is_err());
    assert_eq!(qt.entropy_min_dist().to_bits(), 1e-6_f64.to_bits());
    assert!(
        ArenaQuadtree2d::<f64>::new()
            .with_max_depth(0)
            .validate()
            .is_err()
    );
    assert!(
        ArenaQuadtree2d::<f64>::new()
            .with_coincident_dist_sq(-1.0)
            .validate()
            .is_err()
    );
    assert!(
        ArenaQuadtree2d::<f64>::new()
            .with_entropy_min_dist(f64::NAN)
            .validate()
            .is_err()
    );
    let layout2 = Layout2d::<f64>::init(4, 7, 1.0).expect("layout2");
    assert!(
        ArenaQuadtree2d::<f64>::new()
            .with_max_depth(0)
            .build(&layout2)
            .is_err()
    );

    // ArenaOctree3d defaults, rollback, and arbitrary max_depth (1, 32, 64) on tight clusters.
    let mut oct = ArenaOctree3d::<f64>::new();
    assert_eq!(oct.max_depth(), 32);
    assert_eq!(oct.coincident_dist_sq().to_bits(), 1e-12_f64.to_bits());
    assert_eq!(oct.entropy_min_dist().to_bits(), 1e-6_f64.to_bits());
    assert_eq!(oct.traversal_stack_cap(), 256);

    assert!(oct.set_max_depth(0).is_err());
    assert!(oct.set_max_depth(usize::MAX).is_err());
    assert_eq!(oct.max_depth(), 32);
    assert!(oct.set_coincident_dist_sq(-1e-3).is_err());
    assert_eq!(oct.coincident_dist_sq().to_bits(), 1e-12_f64.to_bits());
    assert!(oct.set_entropy_min_dist(f64::NAN).is_err());
    assert_eq!(oct.entropy_min_dist().to_bits(), 1e-6_f64.to_bits());
    assert!(oct.set_traversal_stack_cap(0).is_err());
    assert_eq!(oct.traversal_stack_cap(), 256);
    assert!(
        ArenaOctree3d::<f64>::new()
            .with_max_depth(0)
            .validate()
            .is_err()
    );
    assert!(
        ArenaOctree3d::<f64>::new()
            .with_traversal_stack_cap(0)
            .validate()
            .is_err()
    );
    assert!(
        ArenaOctree3d::<f64>::new()
            .with_coincident_dist_sq(f64::NAN)
            .validate()
            .is_err()
    );
    let layout3 = Layout3d::<f64>::init(4, 7, 1.0).expect("layout3");
    assert!(
        ArenaOctree3d::<f64>::new()
            .with_max_depth(0)
            .build_3d(&layout3)
            .is_err()
    );

    let tight_cluster = [
        0.0,
        0.0,
        0.0, //
        1e-7,
        2e-7,
        -1e-7, //
        -2e-7,
        1e-7,
        2e-7, //
        1.0,
        1.0,
        1.0, //
        1.0 + 1e-8,
        1.0,
        1.0, //
    ];
    let n = tight_cluster.len() / 3;
    for depth in [1_usize, 32, 64] {
        let mut t = ArenaOctree3d::<f64>::new()
            .with_max_depth(depth)
            .with_traversal_stack_cap(1);
        t.build_flat(&tight_cluster, n).expect("build octree");
        let mut forces = vec![0.0_f64; n * 3];
        let z = t
            .compute_kl_repulsion_flat(0.5, &mut forces)
            .expect("kl repulsion");
        assert!(z.is_finite() && z >= 0.0);
        assert!(forces.iter().all(|v| v.is_finite()));

        t.set_max_depth(depth).expect("set_max_depth");
        let (fx, fy, fz, zi) = t.eval_point_kl_raw(0, 0.5).expect("eval_point_kl_raw");
        assert!(fx.is_finite() && fy.is_finite() && fz.is_finite() && zi.is_finite());
    }

    let pts2 = [[0.0_f64, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]];
    let mut skd = StaticKdTree::<2, f64>::build(&pts2).expect("static kdtree");
    assert_eq!(skd.leaf_size(), 16);
    assert!(skd.set_leaf_size(0).is_err());
    assert_eq!(skd.leaf_size(), 16);
    assert!(skd.clone().with_leaf_size(0).validate().is_err());
    skd.set_leaf_size(4).expect("static set_leaf_size(4)");
    assert_eq!(skd.leaf_size(), 4);
    assert_eq!(skd.with_leaf_size(2).leaf_size(), 2);

    let flat2 = [0.0_f64, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0];
    let mut dkd = DynamicKdTree::<f64>::from_flat(&flat2, 4, 2).expect("dynamic kdtree");
    assert_eq!(dkd.leaf_size(), 16);
    assert!(dkd.set_leaf_size(0).is_err());
    assert_eq!(dkd.leaf_size(), 16);
    assert!(dkd.clone().with_leaf_size(0).validate().is_err());
    dkd.set_leaf_size(4).expect("dynamic set_leaf_size(4)");
    assert_eq!(dkd.leaf_size(), 4);
    assert_eq!(dkd.with_leaf_size(2).leaf_size(), 2);
}

#[cfg(feature = "linalg")]
#[test]
fn linalg_spectrum_chebyshev_amg_and_pivot_mds_configs_contract() {
    use egraph::linalg::{
        AmgPcgConfig, ChebyshevDogConfig, ChebyshevWorkspace, EffectiveResistanceConfig,
        FnOperator, LanczosEigen, PivotMds, PivotMdsConfig, ResistanceCurvatureConfig,
        SpectrumEstimateConfig as DomainSpectrumConfig, estimate_lambda_max_operator_with_config,
        symmetric_normalized_laplacian,
    };
    use egraph::prelude::SpectrumEstimateConfig;

    let mut spec: DomainSpectrumConfig = SpectrumEstimateConfig::default();
    assert_eq!(spec.power_iters(), 10);
    assert_eq!(spec.power_safety_factor().to_bits(), 1.02_f64.to_bits());
    assert_eq!(spec.lanczos_steps(), 16);
    assert_eq!(spec.lanczos_safety_factor().to_bits(), 1.05_f64.to_bits());
    assert_eq!(spec.seed(), 42);

    assert!(spec.set_power_iters(0).is_err());
    assert_eq!(spec.power_iters(), 10);
    assert!(spec.set_lanczos_steps(0).is_err());
    assert_eq!(spec.lanczos_steps(), 16);
    for bad in [0.99, 0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(spec.set_power_safety_factor(bad).is_err());
        assert_eq!(spec.power_safety_factor().to_bits(), 1.02_f64.to_bits());
        assert!(spec.set_lanczos_safety_factor(bad).is_err());
        assert_eq!(spec.lanczos_safety_factor().to_bits(), 1.05_f64.to_bits());
    }

    let g = cycle_graph(12);
    let (l_sym, _) = symmetric_normalized_laplacian(&g);
    let upper = l_sym.gershgorin_spectral_bound() * 1.05 + 1e-12;
    let lmax_p = l_sym
        .estimate_lambda_max_with_config(&spec)
        .expect("power lambda_max");
    let lmax_l = l_sym
        .estimate_lambda_max_lanczos_with_config(&spec)
        .expect("lanczos lambda_max");
    let mut op = FnOperator::new(l_sym.num_nodes(), |x: &[f64], y: &mut [f64]| {
        l_sym.spmv(x, y)
    });
    let lmax_op =
        estimate_lambda_max_operator_with_config(&mut op, &spec).expect("operator lambda_max");
    for val in [lmax_p, lmax_l, lmax_op] {
        assert!(val.is_finite() && val > 0.0 && val <= upper);
    }
    let bad_spec = SpectrumEstimateConfig::new().with_power_iters(0);
    assert!(l_sym.estimate_lambda_max_with_config(&bad_spec).is_err());
    assert!(estimate_lambda_max_operator_with_config(&mut op, &bad_spec).is_err());

    let mut dog = ChebyshevDogConfig::default();
    assert_eq!(dog.tail_l1_tol().to_bits(), 1e-12_f64.to_bits());
    assert_eq!(dog.tile_cols(), 16);
    assert!(dog.set_tail_l1_tol(-1.0).is_err());
    assert_eq!(dog.tail_l1_tol().to_bits(), 1e-12_f64.to_bits());
    assert!(dog.set_tile_cols(0).is_err());
    assert_eq!(dog.tile_cols(), 16);

    let mut ws = ChebyshevWorkspace::default();
    assert_eq!(ws.tail_l1_tol().to_bits(), 1e-12_f64.to_bits());
    assert_eq!(ws.tile_cols(), 16);
    assert!(ws.set_tail_l1_tol(f64::NAN).is_err());
    assert_eq!(ws.tail_l1_tol().to_bits(), 1e-12_f64.to_bits());
    assert!(ws.set_tile_cols(0).is_err());
    assert_eq!(ws.tile_cols(), 16);
    assert!(
        ChebyshevWorkspace::default()
            .with_tail_l1_tol(-1.0)
            .validate()
            .is_err()
    );
    assert!(
        ChebyshevWorkspace::default()
            .with_tail_l1_tol(f64::NAN)
            .validate()
            .is_err()
    );
    assert!(
        ChebyshevWorkspace::default()
            .with_tile_cols(0)
            .validate()
            .is_err()
    );
    let v_in = vec![1.0_f64; l_sym.num_nodes()];
    let mut v_out = vec![7.0_f64; l_sym.num_nodes()];
    assert!(
        ChebyshevWorkspace::default()
            .with_tail_l1_tol(-1.0)
            .apply_vec(&l_sym, &[1.0], &v_in, &mut v_out)
            .is_err()
    );
    assert!(v_out.iter().all(|&x| x.to_bits() == 7.0_f64.to_bits()));
    assert!(
        ChebyshevWorkspace::default()
            .with_tile_cols(0)
            .apply_vec(&l_sym, &[1.0], &v_in, &mut v_out)
            .is_err()
    );
    assert!(v_out.iter().all(|&x| x.to_bits() == 7.0_f64.to_bits()));

    let mut lanczos = LanczosEigen::default();
    assert_eq!(lanczos.laplacian_shift().to_bits(), 2.5_f64.to_bits());
    assert!(lanczos.set_laplacian_shift(f64::NAN).is_err());
    assert!(lanczos.set_laplacian_shift(-1.0).is_err());
    assert_eq!(lanczos.laplacian_shift().to_bits(), 2.5_f64.to_bits());

    let mut amg = AmgPcgConfig::default();
    assert_eq!(amg.residual_recompute_interval(), 50);
    assert_eq!(amg.stalled_coarsest_sgs_sweeps(), 10);
    assert_eq!(amg.smoother_diag_eps().to_bits(), 1e-30_f64.to_bits());
    assert_eq!(amg.jacobi_coarsest_max_sweeps(), 120);
    assert_eq!(amg.jacobi_coarsest_tol().to_bits(), 1e-12_f64.to_bits());
    assert!(amg.set_residual_recompute_interval(0).is_err());
    assert_eq!(amg.residual_recompute_interval(), 50);
    assert!(amg.set_smoother_diag_eps(-1.0).is_err());
    assert!(amg.set_smoother_diag_eps(f64::NAN).is_err());
    assert_eq!(amg.smoother_diag_eps().to_bits(), 1e-30_f64.to_bits());
    assert!(amg.set_jacobi_coarsest_tol(-1.0).is_err());
    assert_eq!(amg.jacobi_coarsest_tol().to_bits(), 1e-12_f64.to_bits());

    let mut er = EffectiveResistanceConfig::default();
    assert_eq!(er.max_exact_nodes(), 512);
    assert_eq!(er.exact_jacobi_max_sweeps(), 120);
    assert_eq!(er.exact_jacobi_tol().to_bits(), 1e-12_f64.to_bits());
    assert_eq!(er.link_resistance_eps().to_bits(), 1e-15_f64.to_bits());
    assert!(er.set_max_exact_nodes(0).is_err());
    assert!(er.set_exact_jacobi_tol(0.0).is_err());
    assert!(er.set_link_resistance_eps(-1.0).is_err());
    assert!(er.set_link_resistance_eps(f64::NAN).is_err());
    assert_eq!(er.max_exact_nodes(), 512);
    assert_eq!(er.exact_jacobi_tol().to_bits(), 1e-12_f64.to_bits());
    assert_eq!(er.link_resistance_eps().to_bits(), 1e-15_f64.to_bits());

    let mut rc = ResistanceCurvatureConfig::default();
    assert_eq!(rc.torus_deg_cv_threshold().to_bits(), 0.02_f64.to_bits());
    assert!(rc.set_torus_deg_cv_threshold(-0.1).is_err());
    assert_eq!(rc.torus_deg_cv_threshold().to_bits(), 0.02_f64.to_bits());

    let mut pmds_cfg = PivotMdsConfig::default();
    assert_eq!(pmds_cfg.tile_nodes(), 256);
    assert!(pmds_cfg.set_tile_nodes(0).is_err());
    assert_eq!(pmds_cfg.tile_nodes(), 256);
    let pmds = PivotMds::<egraph::core::Layout2d<f64>>::new(&g).with_tile_nodes(64);
    assert_eq!(pmds.config().tile_nodes(), 64);
}

#[cfg(feature = "neighborhood")]
#[test]
fn neighborhood_perplexity_and_varadhan_configs_contract() {
    use egraph::neighborhood::{DogVaradhanConfig, PerplexityConfig as DomainPerplexityConfig};
    use egraph::prelude::PerplexityConfig;

    let mut perp: DomainPerplexityConfig = PerplexityConfig::default();
    assert_eq!(perp.nodewise_c().to_bits(), 0.9_f64.to_bits());
    assert_eq!(perp.nodewise_min_perplexity().to_bits(), 5.0_f64.to_bits());
    assert_eq!(perp.median_c().to_bits(), 1.5_f64.to_bits());
    assert_eq!(perp.median_min_perplexity().to_bits(), 15.0_f64.to_bits());
    assert_eq!(perp.max_perplexity().to_bits(), 1200.0_f64.to_bits());
    assert_eq!(perp.min_prob_sum().to_bits(), 1e-12_f64.to_bits());
    assert_eq!(perp.perplexity_margin().to_bits(), 0.01_f64.to_bits());
    assert_eq!(perp.fuzzy_threshold().to_bits(), 1e-7_f64.to_bits());
    assert_eq!(perp.ab_fit_num_samples(), 300);

    assert!(perp.set_max_perplexity(4.0).is_err());
    assert_eq!(perp.max_perplexity().to_bits(), 1200.0_f64.to_bits());
    assert!(perp.set_fuzzy_threshold(1.5).is_err());
    assert_eq!(perp.fuzzy_threshold().to_bits(), 1e-7_f64.to_bits());
    assert!(perp.set_nodewise_c(f64::NAN).is_err());
    assert_eq!(perp.nodewise_c().to_bits(), 0.9_f64.to_bits());
    assert!(perp.clone().with_ab_fit_num_samples(0).validate().is_err());

    let g = cycle_graph(60);
    let node_p = perp
        .compute_nodewise_2hop_perplexities(&g)
        .expect("nodewise 2hop perplexities");
    assert_eq!(node_p.len(), g.num_nodes());
    assert!(node_p.iter().all(|v| v.is_finite() && *v >= 5.0));
    let med_p = perp
        .compute_median_2hop_perplexity(&g)
        .expect("median 2hop perplexity");
    assert!(med_p.is_finite() && med_p >= 15.0);

    let mut dog = DogVaradhanConfig::default();
    assert_eq!(dog.spectrum_config().lanczos_steps(), 16);
    assert!(
        dog.set_spectrum_config(
            egraph::linalg::SpectrumEstimateConfig::new().with_lanczos_steps(0)
        )
        .is_err()
    );
    assert_eq!(dog.spectrum_config().lanczos_steps(), 16);
}

#[cfg(feature = "metrics")]
#[test]
fn metrics_cluster_area_and_metric_configs_contract() {
    use egraph::metrics::{ClusterAreaConfig, MetricConfig};

    let mut ca = ClusterAreaConfig::default();
    assert_eq!(ca.max_grid_bins(), 1024);
    assert_eq!(ca.coh_dominance_min().to_bits(), 0.30_f64.to_bits());
    assert!(ca.set_max_grid_bins(0).is_err());
    assert_eq!(ca.max_grid_bins(), 1024);
    assert!(ca.set_coh_dominance_min(1.5).is_err());
    assert_eq!(ca.coh_dominance_min().to_bits(), 0.30_f64.to_bits());

    let mut mc = MetricConfig::default();
    assert_eq!(mc.proximity_num_sectors(), 16);
    assert_eq!(mc.distance_symmetry_tol().to_bits(), 1e-9_f64.to_bits());
    assert!(mc.set_proximity_num_sectors(0).is_err());
    assert_eq!(mc.proximity_num_sectors(), 16);
    assert!(mc.set_distance_symmetry_tol(-1e-6).is_err());
    assert_eq!(mc.distance_symmetry_tol().to_bits(), 1e-9_f64.to_bits());
}

#[cfg(feature = "layout")]
#[test]
fn layout_constraint_projector_config_contract() {
    use egraph::layout::{ConstraintProjector, SeparationConstraint};

    let mut proj = ConstraintProjector::<f64>::new(3);
    assert_eq!(proj.violation_tol().to_bits(), 1e-9_f64.to_bits());
    assert_eq!(proj.split_lm_tol().to_bits(), 1e-9_f64.to_bits());

    assert!(proj.set_violation_tol(-1e-9).is_err());
    assert!(proj.set_violation_tol(f64::NAN).is_err());
    assert_eq!(proj.violation_tol().to_bits(), 1e-9_f64.to_bits());
    assert!(proj.set_split_lm_tol(-1e-9).is_err());
    assert!(proj.set_split_lm_tol(f64::INFINITY).is_err());
    assert_eq!(proj.split_lm_tol().to_bits(), 1e-9_f64.to_bits());

    assert!(
        ConstraintProjector::<f64>::new(3)
            .with_violation_tol(-1.0)
            .validate()
            .is_err()
    );
    assert!(
        ConstraintProjector::<f64>::new(3)
            .with_split_lm_tol(f64::NAN)
            .validate()
            .is_err()
    );

    let constraints = [SeparationConstraint::new(0, 1, 1.0).expect("valid constraint")];
    let mut coords = [3.0_f64, 1.0, 0.0];
    assert!(
        ConstraintProjector::<f64>::new(3)
            .with_violation_tol(-1.0)
            .project_1d(&mut coords, &constraints)
            .is_err()
    );
    assert_eq!(coords, [3.0, 1.0, 0.0]);
    assert!(
        ConstraintProjector::<f64>::new(3)
            .with_split_lm_tol(f64::NAN)
            .project_1d(&mut coords, &constraints)
            .is_err()
    );
    assert_eq!(coords, [3.0, 1.0, 0.0]);
}
