#![cfg(all(feature = "linalg", feature = "layout", feature = "neighborhood"))]

use egraph::core::{
    CoreResult, CsrGraph, IterativeSolver, Layout2d, LayoutGenerator, SolverStatus,
};
use egraph::layout::{
    FieldRepulsionKernel, FitFft, ForceAtlas2Config, ForceAtlas2Solver, GraphCneConfig,
    GraphCneSolver, IbUmapConfig, IbUmapHubDamping, IbUmapSolver, MetricAnchorWeighting,
    OrtmannSparseProblem, OrtmannSparseStressConfig, Sgd2Config, Sgd2Solver, SgdSolver,
    StressMajorizationConfig, StressMajorizationSolver, TsNetConfig, TsNetSolver, TsNetStage,
    UnifiedMetricAnchor, extract_1hop_tether_weights,
};
use egraph::linalg::{
    AmgPcgConfig, AmgPcgSolver, BfsWorkspace, GeneralizedDavidsonEigen, LanczosEigen,
    LaplacianKind, PivotMds, PivotMdsConfig, RdMds, RdMdsConfig, select_maxmin_sp_pivots,
    smallest_eigenpairs_from_inverse_operator, smallest_sym_laplacian_eigenpairs_amg,
    smallest_sym_laplacian_eigenpairs_preconditioned, symmetric_normalized_laplacian,
};
use egraph::neighborhood::graph_12hop_row_normalized_probabilities;

fn make_grid_unit(rows: usize, cols: usize) -> CsrGraph<()> {
    let n = rows * cols;
    let mut edges = Vec::new();
    for r in 0..rows {
        for c in 0..cols {
            let u = (r * cols + c) as u32;
            if c + 1 < cols {
                edges.push((u, u + 1));
            }
            if r + 1 < rows {
                edges.push((u, u + cols as u32));
            }
        }
    }
    CsrGraph::<()>::from_unweighted_edges(n, &edges, false, false).unwrap()
}

#[test]
fn facade_end_to_end_u32_pivots_amg_eigen_edge_weight_and_conformal_tsnet() -> CoreResult<()> {
    let g = make_grid_unit(8, 5); // 40 nodes, CsrGraph<()>
    let n = g.num_nodes();

    // 1) Shared u32 BFS pivots -> PivotMds::from_pivot_distances_u32 + generate_with_report (rho_2D)
    //    AND OrtmannSparseProblem::from_pivots_u32 + SgdSolver.
    let pivots = select_maxmin_sp_pivots(&g, 12, 42, 2)?;
    let mut dists_u32 = vec![u32::MAX; pivots.len() * n];
    let mut bfs = BfsWorkspace::new(n);
    for (k, &p) in pivots.iter().enumerate() {
        bfs.bfs_from_u32(&g, p as usize, &mut dists_u32[k * n..(k + 1) * n])?;
    }

    let (init_layout, report) =
        PivotMds::<Layout2d<f64>>::from_pivot_distances_u32(&dists_u32, n, pivots.len())
            .with_config(PivotMdsConfig::default().with_seed(42))
            .generate_with_report()?;
    assert!(report.embeddability_2d > 0.7 && report.embeddability_2d <= 1.0);
    assert!(init_layout.is_all_finite());

    let ortmann_cfg = OrtmannSparseStressConfig::default()
        .with_iterations(5)
        .with_seed(42);
    let ortmann =
        OrtmannSparseProblem::<f64>::from_pivots_u32(&g, &pivots, &dists_u32, ortmann_cfg.clone())?;
    let mut sgd =
        SgdSolver::<Layout2d<f64>>::ortmann_sparse_stress_from_problem(&ortmann, ortmann_cfg)?;
    let mut l_sgd = init_layout.clone();
    assert_eq!(sgd.run(&mut l_sgd)?, SolverStatus::Completed);
    assert!(l_sgd.is_all_finite());

    // 2) AMG-PCG Generalized Davidson + Shift-Invert Lanczos via AmgPcgInverseOperator
    //    + Preconditioned Generalized Davidson -> RdMds::from_eigenpairs.
    let eig_amg = smallest_sym_laplacian_eigenpairs_amg(
        &g,
        4,
        1e-4,
        &GeneralizedDavidsonEigen::default(),
        AmgPcgConfig::default(),
    )?;
    assert_eq!(eig_amg.lambdas.len(), 4);

    let (_, inv_sqrt_deg) = symmetric_normalized_laplacian(&g);
    let mut precond = AmgPcgSolver::from_laplacian(
        &g,
        LaplacianKind::SymmetricNormalized,
        1e-4,
        AmgPcgConfig::default(),
    )?;
    let mut inv_op = precond.as_inverse_operator();
    let eig_si = smallest_eigenpairs_from_inverse_operator(
        &mut inv_op,
        inv_sqrt_deg,
        4,
        1e-4,
        &LanczosEigen::default(),
    )?;
    assert_eq!(eig_si.lambdas.len(), 4);

    let eig_gd = smallest_sym_laplacian_eigenpairs_preconditioned(
        &g,
        &mut precond,
        4,
        &GeneralizedDavidsonEigen::default(),
    )?;
    assert_eq!(eig_gd.lambdas.len(), 4);
    for (i, ((a, b), c)) in eig_amg
        .lambdas
        .iter()
        .zip(eig_gd.lambdas.iter())
        .zip(eig_si.lambdas.iter())
        .enumerate()
    {
        assert!(
            (a - b).abs() < 1e-3,
            "mode {i} AMG vs GD mismatch: {a} vs {b}"
        );
        assert!(
            (a - c).abs() < 1e-3,
            "mode {i} AMG vs SI-Lanczos mismatch: {a} vs {c}"
        );
    }

    let rd_layout = RdMds::<Layout2d<f64>>::from_eigenpairs(
        &eig_gd.lambdas,
        &eig_gd.vectors,
        &eig_gd.inv_sqrt_deg,
        n,
        eig_gd.num_modes,
    )
    .with_config(RdMdsConfig::default())
    .generate()?;
    assert!(rd_layout.is_all_finite());

    // 3) Unified CsrGraph<()> across embedding, force, stress, and sgd2 solvers.
    let mut l_fa2 = init_layout.clone();
    ForceAtlas2Solver::<Layout2d<f64>>::new(&g, ForceAtlas2Config::new().with_iterations(3))?
        .run(&mut l_fa2)?;
    let mut l_cne = init_layout.clone();
    GraphCneSolver::<Layout2d<f64>>::new(&g, GraphCneConfig::default().with_iterations(3))?
        .run(&mut l_cne)?;
    let mut l_sm = init_layout.clone();
    StressMajorizationSolver::<Layout2d<f64>>::new(
        &g,
        StressMajorizationConfig::default().with_max_iterations(3),
    )?
    .run(&mut l_sm)?;
    let mut l_sgd2 = init_layout.clone();
    Sgd2Solver::<Layout2d<f64>>::new(&g, Sgd2Config::default().with_iterations(3))?
        .run(&mut l_sgd2)?;
    assert!(
        l_fa2.is_all_finite()
            && l_cne.is_all_finite()
            && l_sm.is_all_finite()
            && l_sgd2.is_all_finite()
    );

    // 4) Conformal TsNet (GeneralizedCauchy + FitFft + tether + metric anchor + cosine LR) & IbUmap MedianRowSum.
    let probs = graph_12hop_row_normalized_probabilities(&g, 0.25, Some(16), 42)?;
    let tether = extract_1hop_tether_weights(&g, &probs, 2.0)?;
    let anchor = UnifiedMetricAnchor::from_hop_pivots(
        n,
        &pivots,
        &dists_u32,
        8,
        MetricAnchorWeighting::RelativeLongRangeGated {
            median_frac: 0.35,
            power: 1.5,
        },
        0.05,
    )?;
    let ts_cfg = TsNetConfig::conformal_gamma_preset(1.5, 0.1, 0.25)
        .with_repulsion_kernel(FieldRepulsionKernel::GeneralizedCauchy { gamma: 1.5 })
        .with_stages(vec![
            TsNetStage::new()
                .with_iterations(6)
                .with_lambda_metric(0.25)
                .with_coercive_1hop(0.1),
        ]);
    let mut ts =
        TsNetSolver::<Layout2d<f64>, FitFft>::from_probabilities_with_conformal_and_backend(
            probs.clone(),
            Some(tether),
            Some(anchor),
            ts_cfg,
            FitFft::default(),
        )?;
    let mut l_ts = init_layout.clone();
    assert_eq!(ts.run(&mut l_ts)?, SolverStatus::Completed);
    assert!(l_ts.is_all_finite());

    let mut ib = IbUmapSolver::<Layout2d<f64>>::from_fuzzy_set_ref(
        &probs,
        None,
        IbUmapConfig::new()
            .with_iterations(5)
            .with_hub_damping_mode(IbUmapHubDamping::MedianRowSum)
            .with_normalize_attraction_by_median_row_sum(true),
    )?;
    let mut l_ib = init_layout;
    assert_eq!(ib.run(&mut l_ib)?, SolverStatus::Completed);
    assert!(l_ib.is_all_finite());
    Ok(())
}

#[test]
fn facade_unit_edge_weight_multilevel_and_pacmap_backbone() -> CoreResult<()> {
    use egraph::layout::{
        CoarseBackbone, CoarseBackboneConfig, PacmapGraphConfig, pacmap_graph_with_backbone,
    };

    let g_unit = make_grid_unit(6, 5);
    let edges: Vec<(u32, u32)> = g_unit.canonical_undirected_edges();
    let unit_w = vec![1.0_f64; edges.len()];
    let g_f64 =
        CsrGraph::<f64>::from_edges(g_unit.num_nodes(), &edges, Some(&unit_w), false, false)?;

    let cb_cfg = CoarseBackboneConfig::new().with_seed(42);
    let r_unit = CoarseBackbone::<f64, ()>::from_config(&g_unit, cb_cfg.clone()).generate()?;
    let r_f64 = CoarseBackbone::<f64, f64>::from_config(&g_f64, cb_cfg.clone()).generate()?;
    assert_eq!(r_unit.fine_layout.x(), r_f64.fine_layout.x());
    assert_eq!(r_unit.fine_layout.y(), r_f64.fine_layout.y());

    let (mut s_unit, mut l_unit, _) = pacmap_graph_with_backbone::<f64, ()>(
        &g_unit,
        PacmapGraphConfig::new().with_phase_iterations([2, 2, 2]),
        &cb_cfg,
    )?;
    let (mut s_f64, mut l_f64, _) = pacmap_graph_with_backbone::<f64, f64>(
        &g_f64,
        PacmapGraphConfig::new().with_phase_iterations([2, 2, 2]),
        &cb_cfg,
    )?;
    assert_eq!(s_unit.run(&mut l_unit)?, SolverStatus::Completed);
    assert_eq!(s_f64.run(&mut l_f64)?, SolverStatus::Completed);
    assert_eq!(l_unit.x(), l_f64.x());
    assert_eq!(l_unit.y(), l_f64.y());
    Ok(())
}

#[cfg(feature = "baselines")]
#[test]
fn facade_unit_edge_weight_sfc_and_composite_baselines() -> CoreResult<()> {
    use egraph::layout::{
        BackboneConfig, BackboneSolver, GibBoxLayoutMode, GroupInABoxConfig, GroupInABoxSolver,
        SelConfig, SelLayoutSolver, SfcConfig, SfcLayout, extract_quadrilateral_backbone,
    };

    let g_unit = make_grid_unit(4, 4);
    let n = g_unit.num_nodes();
    let edges = g_unit.canonical_undirected_edges();
    let unit_w = vec![1.0_f64; edges.len()];
    let g_f64 = CsrGraph::<f64>::from_edges(n, &edges, Some(&unit_w), false, false)?;

    // SfcLayout
    let sfc_cfg = SfcConfig::new().with_seed(7);
    let sfc_u = SfcLayout::<f64, ()>::from_config(&g_unit, sfc_cfg.clone()).generate()?;
    let sfc_f = SfcLayout::<f64, f64>::from_config(&g_f64, sfc_cfg).generate()?;
    assert_eq!(sfc_u.x(), sfc_f.x());
    assert_eq!(sfc_u.y(), sfc_f.y());

    // Quadrilateral Backbone & BackboneSolver::new
    let bb_cfg = BackboneConfig::new().with_iterations(5);
    let b_u = extract_quadrilateral_backbone(&g_unit, &bb_cfg)?;
    let b_f = extract_quadrilateral_backbone(&g_f64, &bb_cfg)?;
    assert_eq!(b_u.backbone_csr.indptr(), b_f.backbone_csr.indptr());
    assert_eq!(b_u.backbone_csr.indices(), b_f.backbone_csr.indices());
    let mut bb_s = BackboneSolver::<f64>::new(&g_unit, bb_cfg)?;
    let mut l_bb = Layout2d::<f64>::init(n, 7, 1.0)?;
    assert_eq!(bb_s.run(&mut l_bb)?, SolverStatus::Completed);
    assert!(l_bb.is_all_finite());

    // SelLayoutSolver::new
    let sel_cfg = SelConfig::new().with_iterations(5).with_seed(7);
    let mut sel_u = SelLayoutSolver::<f64>::new(&g_unit, sel_cfg.clone())?;
    let mut sel_f = SelLayoutSolver::<f64>::new(&g_f64, sel_cfg)?;
    let mut l_su = Layout2d::<f64>::init(n, 7, 1.0)?;
    let mut l_sf = l_su.clone();
    assert_eq!(sel_u.run(&mut l_su)?, SolverStatus::Completed);
    assert_eq!(sel_f.run(&mut l_sf)?, SolverStatus::Completed);
    assert_eq!(l_su.x(), l_sf.x());
    assert_eq!(l_su.y(), l_sf.y());

    // GroupInABoxSolver::new (both Treemap & ForceDirected)
    let labels: Vec<u32> = (0..n).map(|i| if i < n / 2 { 0 } else { 1 }).collect();
    for mode in [
        GibBoxLayoutMode::SquarifiedTreemap,
        GibBoxLayoutMode::ForceDirected,
    ] {
        let gib_cfg = GroupInABoxConfig::new()
            .with_box_mode(mode)
            .with_intra_iterations(5)
            .with_seed(7);
        let mut g_u = GroupInABoxSolver::<f64>::new(&g_unit, &labels, gib_cfg.clone())?;
        let mut g_f = GroupInABoxSolver::<f64>::new(&g_f64, &labels, gib_cfg)?;
        let mut l_gu = Layout2d::<f64>::zeros(n);
        let mut l_gf = Layout2d::<f64>::zeros(n);
        assert_eq!(g_u.run(&mut l_gu)?, SolverStatus::Completed);
        assert_eq!(g_f.run(&mut l_gf)?, SolverStatus::Completed);
        assert_eq!(l_gu.x(), l_gf.x());
        assert_eq!(l_gu.y(), l_gf.y());
    }
    Ok(())
}
