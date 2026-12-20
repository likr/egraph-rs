use egraph_core::{
    CoreError, CoreResult, Graph, IterativeSolver, Layout2d, Layout3d, LayoutNd, LayoutStorage,
    ManifoldKind, ManifoldLayout2d, SolverStatus,
};
use egraph_neighborhood::SparseProbabilities;
use egraph_spatial_fft::EntropyKernel;

use crate::backends::{BarnesHut, Exact, FitFft, LinearFft, TsNetBackend2d, TsNetBackend3d};

use super::super::{TsNetAffinityIr, TsNetConfig, TsNetRepulsion, TsNetSolver, TsNetStage};
use super::adaptive_gains_and_hooks::CustomRiemannian2d;
use super::{make_grid_graph, make_stages, seeded_layout};

#[test]
fn test_rn_tsnet_fast_coarse_to_fine_ir_and_error_guards() {
    let fast_cfg = TsNetConfig::rn_tsnet_fast(91);
    assert_eq!(fast_cfg.stages().len(), 3);
    assert_eq!(fast_cfg.stages()[0].iterations, 125);
    assert_eq!(fast_cfg.stages()[1].iterations, 125);
    assert_eq!(fast_cfg.stages()[2].iterations, 250);
    assert!(fast_cfg.stages()[0].use_coarse_2hop());
    assert!(fast_cfg.stages()[1].use_coarse_2hop());
    assert!(!fast_cfg.stages()[2].use_coarse_2hop());
    assert!((fast_cfg.learning_rate() - 45.5).abs() < 1e-12);
    assert!(fast_cfg.jacobi_precondition());
    assert_eq!(fast_cfg.lr_warmup_steps(), 25);
    assert_eq!(fast_cfg.max_step_norm(), Some(2.0));
    assert_eq!(fast_cfg.final_lr_floor(), 0.02);
    assert_eq!(fast_cfg.coarse_max_2hop_per_node(), Some(64));
    fast_cfg.validate().unwrap();

    // Star+ring with 90 nodes gives high 2-hop counts (> 4) so coarse cap Some(4) differs from fine.
    let mut edges = Vec::new();
    for v in 1..=90u32 {
        edges.push((0, v));
        let next = if v == 90 { 1 } else { v + 1 };
        edges.push((v, next));
    }
    let graph = Graph::<()>::from_unweighted_edges(91, &edges, false, true).unwrap();
    let cfg = fast_cfg
        .with_coarse_max_2hop_per_node(Some(4))
        .with_stages(vec![
            TsNetStage::new()
                .with_iterations(2)
                .with_exaggeration(4.0)
                .with_lambda_c(0.1)
                .with_coarse_2hop(true),
            TsNetStage::new()
                .with_iterations(2)
                .with_lambda_c(0.0)
                .with_lambda_r(0.6)
                .with_coarse_2hop(false),
        ]);
    let mut solver = TsNetSolver::<Layout2d<f64>, Exact>::rn_tsnet_fast(&graph, cfg).unwrap();
    assert!(solver.probabilities_csr().is_none());
    let TsNetAffinityIr::UndirectedFactorized12Hop { affinities } = solver.affinity_ir() else {
        panic!("expected factorized 1+2-hop IR");
    };
    assert_eq!(
        solver.num_edges(),
        2 * (affinities.num_undirected_1hop() + affinities.num_undirected_2hop())
    );
    assert_eq!(
        solver.num_undirected_edges(),
        affinities.num_undirected_1hop() + affinities.num_undirected_2hop()
    );
    let p_coarse = solver.to_stage_sparse_probabilities(0).unwrap();
    let p_fine = solver.to_stage_sparse_probabilities(1).unwrap();
    assert_eq!(p_fine, solver.to_sparse_probabilities().unwrap());
    assert!(p_coarse.indices().len() < p_fine.indices().len());
    assert!(matches!(
        solver.to_stage_sparse_probabilities(2),
        Err(CoreError::IndexOutOfBounds { .. })
    ));

    let mut layout = seeded_layout::<f64>(91, 0.5, 42);
    assert_eq!(solver.run(&mut layout).unwrap(), SolverStatus::Completed);
    assert!(layout.is_all_finite());

    // Error guards: coarse cap with CSR/conformal or use_coarse_2hop without coarse cap.
    assert!(matches!(
        TsNetSolver::<Layout2d<f64>>::from_probabilities(
            SparseProbabilities::empty(4),
            TsNetConfig::rn_tsnet_fast(4),
        ),
        Err(CoreError::InvalidInput(_))
    ));
    assert!(matches!(
        TsNetSolver::<Layout2d<f64>>::rn_tsnet_fast(
            &graph,
            TsNetConfig::rn_tsnet_fast(91).with_coarse_max_2hop_per_node(None),
        ),
        Err(CoreError::InvalidInput(_))
    ));
}

#[test]
fn test_entropy_kernel_across_all_backends_and_spaces_plus_fft_cache() {
    let grid = make_grid_graph(4, 4);
    let n = grid.num_nodes();

    for ek in [
        EntropyKernel::InverseDistanceLinear,
        EntropyKernel::InverseSquaredSoftened,
    ] {
        let cfg = TsNetConfig::pure_2hop()
            .with_stages(make_stages(2, 2, 2, 0.6))
            .with_entropy_kernel(ek);
        let mut l2_ex = seeded_layout::<f64>(n, 0.5, 11);
        let mut l2_bh = l2_ex.clone();
        let mut l2_fit = l2_ex.clone();
        let mut l2_lin = l2_ex.clone();
        let mut l2_dyn = l2_ex.clone();
        TsNetSolver::<Layout2d<f64>, Exact>::new_with_backend(&grid, cfg.clone(), Exact::new())
            .unwrap()
            .run(&mut l2_ex)
            .unwrap();
        TsNetSolver::<Layout2d<f64>, BarnesHut>::new_with_backend(
            &grid,
            cfg.clone(),
            BarnesHut::default(),
        )
        .unwrap()
        .run(&mut l2_bh)
        .unwrap();
        TsNetSolver::<Layout2d<f64>, FitFft>::new_with_backend(&grid, cfg.clone(), FitFft::new())
            .unwrap()
            .run(&mut l2_fit)
            .unwrap();
        TsNetSolver::<Layout2d<f64>, LinearFft>::new_with_backend(
            &grid,
            cfg.clone(),
            LinearFft::new(),
        )
        .unwrap()
        .run(&mut l2_lin)
        .unwrap();
        TsNetSolver::<Layout2d<f64>, TsNetBackend2d>::new_with_backend(
            &grid,
            cfg.clone(),
            TsNetBackend2d::FitFft(FitFft::new()),
        )
        .unwrap()
        .run(&mut l2_dyn)
        .unwrap();
        for l in [&l2_ex, &l2_bh, &l2_fit, &l2_lin, &l2_dyn] {
            assert!(l.is_all_finite());
        }

        let mut l3_ex = Layout3d::<f64>::init(n, 11, 0.5).unwrap();
        let mut l3_bh = l3_ex.clone();
        let mut l3_dyn = l3_ex.clone();
        TsNetSolver::<Layout3d<f64>, Exact>::new_with_backend(&grid, cfg.clone(), Exact::new())
            .unwrap()
            .run(&mut l3_ex)
            .unwrap();
        TsNetSolver::<Layout3d<f64>, BarnesHut>::new_with_backend(
            &grid,
            cfg.clone(),
            BarnesHut::default(),
        )
        .unwrap()
        .run(&mut l3_bh)
        .unwrap();
        TsNetSolver::<Layout3d<f64>, TsNetBackend3d>::new_with_backend(
            &grid,
            cfg.clone(),
            TsNetBackend3d::BarnesHut(BarnesHut::default()),
        )
        .unwrap()
        .run(&mut l3_dyn)
        .unwrap();
        for l in [&l3_ex, &l3_bh, &l3_dyn] {
            assert!(l.is_all_finite());
        }

        let mut l_nd = LayoutNd::<f64>::init(n, 3, 11, 0.5).unwrap();
        TsNetSolver::<LayoutNd<f64>, Exact>::new_with_backend(&grid, cfg.clone(), Exact::new())
            .unwrap()
            .run(&mut l_nd)
            .unwrap();
        assert!(l_nd.is_all_finite());

        let mut l_man =
            ManifoldLayout2d::<f64>::init(ManifoldKind::HyperbolicPoincare, n, 11, 0.3).unwrap();
        TsNetSolver::<ManifoldLayout2d<f64>, Exact>::new_with_backend(
            &grid,
            cfg.clone(),
            Exact::new(),
        )
        .unwrap()
        .run(&mut l_man)
        .unwrap();
        assert!(LayoutStorage::validate_finite(&l_man).is_ok());

        let mut l_riem = CustomRiemannian2d::new(n, 0.5);
        TsNetSolver::<CustomRiemannian2d, Exact>::new_with_backend(&grid, cfg, Exact::new())
            .unwrap()
            .run(&mut l_riem)
            .unwrap();
        assert!(l_riem.validate_finite().is_ok());
    }

    struct LinearEntropyOnlyBackend;

    impl TsNetRepulsion<Layout2d<f64>> for LinearEntropyOnlyBackend {
        type State = ();
        fn validate(&self) -> CoreResult<()> {
            Ok(())
        }
        fn init_state(
            &self,
            _: usize,
            _: f64,
            _: bool,
            _: bool,
            _: EntropyKernel,
        ) -> CoreResult<()> {
            Ok(())
        }
        fn evaluate_repulsion(
            &self,
            _: &mut (),
            _: &Layout2d<f64>,
            _: egraph_spatial_fft::FieldRepulsionKernel,
            _: EntropyKernel,
            _: f64,
            _: bool,
            mut rep_out: egraph_core::ForceBufferMut<'_>,
            mut ent_out: egraph_core::ForceBufferMut<'_>,
        ) -> CoreResult<()> {
            rep_out.zero_fill();
            ent_out.zero_fill();
            Ok(())
        }
    }

    // Custom backend that does not opt into InverseSquaredSoftened rejects it upfront.
    assert!(matches!(
        TsNetSolver::<Layout2d<f64>, LinearEntropyOnlyBackend>::new_with_backend(
            &grid,
            TsNetConfig::pure_2hop().with_entropy_kernel(EntropyKernel::InverseSquaredSoftened),
            LinearEntropyOnlyBackend,
        ),
        Err(CoreError::UnsupportedOperation(_))
    ));

    // FitField2d kernel cache survives stage transitions when backend kernel_cache_tolerance > 0.
    let cache_cfg = TsNetConfig::rn_tsnet(n)
        .with_stages(make_stages(3, 3, 3, 0.6))
        .with_learning_rate(0.01);
    let fit_cached = FitFft::new();
    assert_eq!(fit_cached.kernel_cache_tolerance(), 0.005);
    let mut s_cached = TsNetSolver::<Layout2d<f64>, FitFft>::rn_tsnet_with_backend(
        &grid,
        cache_cfg.clone(),
        fit_cached,
    )
    .unwrap();
    let mut s_uncached = TsNetSolver::<Layout2d<f64>, FitFft>::rn_tsnet_with_backend(
        &grid,
        cache_cfg,
        FitFft::new().with_kernel_cache_tolerance(0.0),
    )
    .unwrap();
    let mut l_cached = seeded_layout::<f64>(n, 0.5, 77);
    let mut l_uncached = l_cached.clone();
    s_cached.run(&mut l_cached).unwrap();
    s_uncached.run(&mut l_uncached).unwrap();
    assert!(s_cached.last_fft_stats().unwrap().kernel_cache_hits > 0);
    assert_eq!(s_uncached.last_fft_stats().unwrap().kernel_cache_hits, 0);
    assert!(s_cached.total_fft_2d_calls() < s_uncached.total_fft_2d_calls());
}

#[test]
fn test_tiled_f64_matches_reference_exact_and_permuted_run_steps() {
    use super::super::step2d_attraction_tiled::{Factorized2dCache, compute_factorized_tiled_2d};
    use egraph_neighborhood::{
        Hop2Budget, RowNormalized12HopAffinities, TwoHopSamplingMode,
        extract_sparse_1hop_2hop_pairs_with_mode,
    };

    fn ref_attr_f64(
        n: usize,
        aff: &RowNormalized12HopAffinities,
        xs: &[f64],
        ys: &[f64],
        stage: &TsNetStage,
    ) -> (Vec<f64>, Vec<f64>) {
        let mut ax = vec![0.0_f64; n];
        let mut ay = vec![0.0_f64; n];
        let rs = if stage.use_coarse_2hop && aff.coarse_2hop_len().is_some() {
            aff.coarse_row_scale()
        } else {
            aff.row_scale()
        };
        let scale1 = stage.exaggeration;
        for (&u, &v) in aff.u1().iter().zip(aff.v1().iter()) {
            let (ui, vi) = (u as usize, v as usize);
            let (dx, dy) = (xs[ui] - xs[vi], ys[ui] - ys[vi]);
            let m = scale1 * (rs[ui] + rs[vi]) / (1.0 + dx * dx + dy * dy);
            let (fx, fy) = (m * dx, m * dy);
            ax[ui] += fx;
            ay[ui] += fy;
            ax[vi] -= fx;
            ay[vi] -= fy;
        }
        let u2_len = if stage.use_coarse_2hop {
            aff.coarse_2hop_len().unwrap_or(aff.u2().len())
        } else {
            aff.u2().len()
        };
        let scale2 = scale1 * aff.w2();
        for (&u, &v) in aff.u2()[..u2_len].iter().zip(aff.v2()[..u2_len].iter()) {
            let (ui, vi) = (u as usize, v as usize);
            let (dx, dy) = (xs[ui] - xs[vi], ys[ui] - ys[vi]);
            let m = scale2 * (rs[ui] + rs[vi]) / (1.0 + dx * dx + dy * dy);
            let (fx, fy) = (m * dx, m * dy);
            ax[ui] += fx;
            ay[ui] += fy;
            ax[vi] -= fx;
            ay[vi] -= fy;
        }
        (ax, ay)
    }

    for (n, coarse_cap) in [
        (300usize, None),
        (300usize, Some(16usize)),
        (9000usize, Some(16usize)),
    ] {
        let mut edges = Vec::new();
        for i in 0..n {
            for off in [1usize, 3, 7] {
                edges.push((i as u32, ((i + off) % n) as u32));
            }
        }
        let g = Graph::<()>::from_unweighted_edges(n, &edges, false, true).unwrap();
        let sp = extract_sparse_1hop_2hop_pairs_with_mode(
            &g,
            64,
            TwoHopSamplingMode::TwoStepRandomWalk,
            None,
            42,
        )
        .unwrap();
        let aff = match coarse_cap {
            Some(cap) => RowNormalized12HopAffinities::build_with_coarse_cap(n, sp, 0.5, 0.0, cap),
            None => RowNormalized12HopAffinities::build(n, sp, 0.5, 0.0),
        }
        .unwrap();
        let layout = seeded_layout::<f64>(n, 5.0, 99);
        for use_coarse in [false, true] {
            if use_coarse && coarse_cap.is_none() {
                continue;
            }
            let stage = TsNetStage::new()
                .with_exaggeration(if use_coarse { 4.0 } else { 1.0 })
                .with_coarse_2hop(use_coarse);
            let mut cache: Option<Factorized2dCache> = None;
            let mut attr_x = vec![0.0_f64; n];
            let mut attr_y = vec![0.0_f64; n];
            let rs = if use_coarse && aff.coarse_2hop_len().is_some() {
                aff.coarse_row_scale()
            } else {
                aff.row_scale()
            };
            let (u2, v2) = if use_coarse && let Some(split) = aff.coarse_2hop_len() {
                (&aff.u2()[..split], &aff.v2()[..split])
            } else {
                (aff.u2(), aff.v2())
            };
            compute_factorized_tiled_2d(
                &mut cache,
                n,
                aff.u1(),
                aff.v1(),
                u2,
                v2,
                aff.w2(),
                rs,
                rs,
                Hop2Budget::Uncapped,
                1,
                false,
                None,
                layout.x(),
                layout.y(),
                stage.exaggeration,
                1.0,
                &mut attr_x,
                &mut attr_y,
            );
            let (rx, ry) = ref_attr_f64(n, &aff, layout.x(), layout.y(), &stage);
            for i in 0..n {
                let err_x = (attr_x[i] - rx[i]).abs();
                let err_y = (attr_y[i] - ry[i]).abs();
                let tol_x = 1e-12 * rx[i].abs().max(1.0);
                let tol_y = 1e-12 * ry[i].abs().max(1.0);
                assert!(
                    err_x <= tol_x,
                    "n={n} coarse={use_coarse} i={i} x err={err_x}"
                );
                assert!(
                    err_y <= tol_y,
                    "n={n} coarse={use_coarse} i={i} y err={err_y}"
                );
            }
        }
    }

    // Verify permuted run_steps(20) matches 20 unpermuted step() calls for both rn_tsnet & rn_tsnet_fast.
    let n_large = 4200usize;
    let mut edges = Vec::with_capacity(n_large * 3);
    for i in 0..n_large {
        for off in [1usize, 5, 19] {
            edges.push((i as u32, ((i + off) % n_large) as u32));
        }
    }
    let g_large = Graph::<()>::from_unweighted_edges(n_large, &edges, false, true).unwrap();
    for (cfg, use_fast) in [
        (TsNetConfig::rn_tsnet(n_large), false),
        (
            TsNetConfig::rn_tsnet_fast(n_large).with_coarse_max_2hop_per_node(Some(16)),
            true,
        ),
    ] {
        let mut s_step = if use_fast {
            TsNetSolver::<Layout2d<f64>, FitFft>::rn_tsnet_fast(&g_large, cfg.clone()).unwrap()
        } else {
            TsNetSolver::<Layout2d<f64>, FitFft>::rn_tsnet(&g_large, cfg.clone()).unwrap()
        };
        let mut s_batch = if use_fast {
            TsNetSolver::<Layout2d<f64>, FitFft>::rn_tsnet_fast(&g_large, cfg).unwrap()
        } else {
            TsNetSolver::<Layout2d<f64>, FitFft>::rn_tsnet(&g_large, cfg).unwrap()
        };
        let mut l_step = seeded_layout::<f64>(n_large, 1.0, 42);
        let mut l_batch = l_step.clone();
        for _ in 0..20 {
            s_step.step(&mut l_step).unwrap();
        }
        s_batch.run_steps(&mut l_batch, 20).unwrap();
        for i in 0..n_large {
            assert!((l_step.x()[i] - l_batch.x()[i]).abs() <= 1e-12);
            assert!((l_step.y()[i] - l_batch.y()[i]).abs() <= 1e-12);
        }
    }
}
