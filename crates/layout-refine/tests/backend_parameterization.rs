use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use egraph_core::{
    CoreError, CoreResult, EuclideanLayout, Graph, IterativeSolver, Layout2d, Scalar, SolverStatus,
};
use egraph_layout_refine::{
    BasicSpatialIntruderBackend, ScreenedPoissonRefiner, ScreenedPoissonRefinerConfig,
    SpatialIntruderBackend, SpatialIntruderRefiner, SpatialRefinerConfig,
    SpatialRefinerRoundParams, SpatialRefinerRoundStats, TwoHopRefinerStrategy,
};
use egraph_spatial_fft::{
    ScreenedPoissonConfig, ScreenedPoissonEvaluator, ScreenedPoissonField2d, ScreenedPoissonOutput,
    ScreenedPoissonStats,
};

#[derive(Debug, Clone)]
struct MockScreenedPoissonEvaluator {
    config: ScreenedPoissonConfig,
    eval_calls: usize,
    force_scale: f64,
    energy: f64,
    early_exit: bool,
    workspace_bytes: usize,
}

impl MockScreenedPoissonEvaluator {
    fn new(config: ScreenedPoissonConfig) -> Self {
        Self {
            config,
            eval_calls: 0,
            force_scale: 0.05,
            energy: 0.25,
            early_exit: false,
            workspace_bytes: 4096,
        }
    }
}

impl<S: Scalar> ScreenedPoissonEvaluator<S> for MockScreenedPoissonEvaluator {
    fn config(&self) -> &ScreenedPoissonConfig {
        &self.config
    }

    fn set_config(&mut self, config: ScreenedPoissonConfig) -> CoreResult<()> {
        config.validate()?;
        self.config = config;
        Ok(())
    }

    fn evaluate_xy(
        &mut self,
        xs: &[S],
        ys: &[S],
        out: &mut ScreenedPoissonOutput<S>,
    ) -> CoreResult<()> {
        if xs.len() != ys.len() {
            return Err(CoreError::dimension_mismatch(
                xs.len(),
                ys.len(),
                "MockScreenedPoissonEvaluator::evaluate_xy",
            ));
        }
        self.eval_calls += 1;
        out.force_x.resize(xs.len(), S::ZERO);
        out.force_y.resize(ys.len(), S::ZERO);
        for (i, (&x, &y)) in xs.iter().zip(ys.iter()).enumerate() {
            out.force_x[i] = S::from_f64(self.force_scale * x.to_f64());
            out.force_y[i] = S::from_f64(self.force_scale * y.to_f64());
        }
        out.energy = self.energy;
        out.stats = ScreenedPoissonStats::default();
        out.stats.energy = self.energy;
        out.stats.kappa_used = 1.0;
        out.stats.early_exit_no_excess = self.early_exit;
        Ok(())
    }

    fn evaluate_euclidean<L: EuclideanLayout<Scalar = S> + ?Sized>(
        &mut self,
        layout: &L,
        out: &mut ScreenedPoissonOutput<S>,
    ) -> CoreResult<()> {
        let mut xs = Vec::with_capacity(layout.len());
        let mut ys = Vec::with_capacity(layout.len());
        for i in 0..layout.len() {
            xs.push(S::from_f64(layout.coord(i, 0)?));
            ys.push(S::from_f64(layout.coord(i, 1)?));
        }
        self.evaluate_xy(&xs, &ys, out)
    }

    fn evaluate_xy_in_bounds(
        &mut self,
        xs: &[S],
        ys: &[S],
        _bounds: [f64; 4],
        out: &mut ScreenedPoissonOutput<S>,
    ) -> CoreResult<()> {
        self.evaluate_xy(xs, ys, out)
    }

    fn evaluate_euclidean_in_bounds<L: EuclideanLayout<Scalar = S> + ?Sized>(
        &mut self,
        layout: &L,
        _bounds: [f64; 4],
        out: &mut ScreenedPoissonOutput<S>,
    ) -> CoreResult<()> {
        self.evaluate_euclidean(layout, out)
    }

    fn density_grid(&self) -> Option<&[S]> {
        None
    }

    fn density_grid_dim(&self) -> usize {
        0
    }

    fn workspace_memory_bytes(&self) -> usize {
        self.workspace_bytes
    }
}

#[derive(Debug, Clone)]
struct MockSpatialBackend {
    fail_validate: bool,
    fail_init_state: bool,
    fail_round: bool,
    skip_on_round: Option<usize>,
    init_calls: Arc<AtomicUsize>,
    step_delta: f64,
}

impl Default for MockSpatialBackend {
    fn default() -> Self {
        Self {
            fail_validate: false,
            fail_init_state: false,
            fail_round: false,
            skip_on_round: None,
            init_calls: Arc::new(AtomicUsize::new(0)),
            step_delta: 0.25,
        }
    }
}

#[derive(Debug, Clone)]
struct MockSpatialState {
    calls: usize,
    observed_rounds: Vec<usize>,
    observed_k_eff: Vec<usize>,
    observed_tree_len: Vec<usize>,
}

impl<S: Scalar> SpatialIntruderBackend<S> for MockSpatialBackend {
    type State = MockSpatialState;

    fn validate(&self) -> CoreResult<()> {
        if self.fail_validate {
            return Err(CoreError::invalid_input("mock spatial backend invalid"));
        }
        Ok(())
    }

    fn init_state(&self, _num_nodes: usize) -> CoreResult<Self::State> {
        self.init_calls.fetch_add(1, Ordering::SeqCst);
        if self.fail_init_state {
            return Err(CoreError::invalid_input("mock spatial init_state failed"));
        }
        Ok(MockSpatialState {
            calls: 0,
            observed_rounds: Vec::new(),
            observed_k_eff: Vec::new(),
            observed_tree_len: Vec::new(),
        })
    }

    fn run_round(
        &self,
        state: &mut Self::State,
        params: &SpatialRefinerRoundParams<'_>,
        layout: &mut Layout2d<S>,
    ) -> CoreResult<SpatialRefinerRoundStats> {
        if self.fail_round {
            return Err(CoreError::numerical_breakdown("mock spatial round failure"));
        }
        state.calls += 1;
        state.observed_rounds.push(params.round);
        state.observed_k_eff.push(params.k_eff_round);
        state.observed_tree_len.push(params.tree.len());
        assert_eq!(params.coords_f64.len(), layout.len());
        assert!(params.d_floor > 0.0);
        assert!(params.initial_scale > 0.0);
        assert!(!params.u1.is_empty());
        assert_eq!(params.u1.len(), params.v1.len());
        assert_eq!(params.deg.len(), layout.len());
        assert_eq!(params.k_arr.len(), layout.len());
        let _ = params.row_k(0);

        if self.skip_on_round == Some(params.round) {
            return Ok(SpatialRefinerRoundStats::skipped(params.round + 1));
        }

        let (xs, ys) = layout.xy_mut();
        for i in 0..xs.len() {
            let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
            xs[i] = S::from_f64(xs[i].to_f64() + sign * self.step_delta);
            ys[i] = S::from_f64(ys[i].to_f64() - sign * self.step_delta);
        }

        Ok(SpatialRefinerRoundStats::new(
            params.round + 1,
            params.u1.len(),
            0,
            1,
            0,
            params.u1.len() + 1,
            false,
        ))
    }
}

fn grid_graph(rows: usize, cols: usize) -> Graph<()> {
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
    Graph::from_unweighted_edges(n, &edges, false, false).unwrap()
}

fn layout_from_f64<S: Scalar>(xs: &[f64], ys: &[f64]) -> Layout2d<S> {
    Layout2d::from_xy(
        xs.iter().copied().map(S::from_f64).collect(),
        ys.iter().copied().map(S::from_f64).collect(),
    )
    .unwrap()
}

fn exercise_screened_poisson_mock<S: Scalar>() {
    let cfg = ScreenedPoissonRefinerConfig::default()
        .with_iterations(3)
        .with_anchor_weight(0.1)
        .with_energy_tol(1e-12);
    let mock = MockScreenedPoissonEvaluator::new(ScreenedPoissonConfig::default());
    let mut refiner = ScreenedPoissonRefiner::<S, _>::with_backend(4, cfg.clone(), mock).unwrap();
    assert_eq!(refiner.workspace_memory_bytes(), 4096);
    assert_eq!(refiner.backend().eval_calls, 0);

    let mut layout = layout_from_f64::<S>(&[-1.0, 1.0, 1.0, -1.0], &[-1.0, -1.0, 1.0, 1.0]);
    let initial_x0 = layout.x()[0].to_f64();

    assert_eq!(refiner.run(&mut layout).unwrap(), SolverStatus::Completed);
    assert_eq!(refiner.backend().eval_calls, 3);
    assert_eq!(refiner.last_energy(), 0.25);
    assert!(layout.x()[0].to_f64() < initial_x0);

    // Verify with_graph_and_backend and backend_mut early-exit convergence.
    let g = Graph::<()>::from_unweighted_edges(4, &[(0, 1), (1, 2), (2, 3), (3, 0)], false, false)
        .unwrap();
    let mock_g = MockScreenedPoissonEvaluator::new(ScreenedPoissonConfig::default());
    let mut ref_g =
        ScreenedPoissonRefiner::<S, _>::with_graph_and_backend(&g, cfg, mock_g).unwrap();
    ref_g.backend_mut().early_exit = true;
    let mut layout_g = layout_from_f64::<S>(&[0.0, 1.0, 1.0, 0.0], &[0.0, 0.0, 1.0, 1.0]);
    assert_eq!(ref_g.step(&mut layout_g).unwrap(), SolverStatus::Converged);
    assert_eq!(ref_g.backend().eval_calls, 1);

    // Fail-fast on invalid backend ScreenedPoissonConfig.
    let mut invalid_field = ScreenedPoissonConfig::default();
    invalid_field.grid_size = 0;
    let bad_mock = MockScreenedPoissonEvaluator::new(invalid_field);
    assert!(matches!(
        ScreenedPoissonRefiner::<S, _>::with_backend(
            4,
            ScreenedPoissonRefinerConfig::default(),
            bad_mock.clone()
        ),
        Err(CoreError::InvalidInput(_))
    ));
    assert!(matches!(
        ScreenedPoissonRefiner::<S, _>::with_graph_and_backend(
            &g,
            ScreenedPoissonRefinerConfig::default(),
            bad_mock
        ),
        Err(CoreError::InvalidInput(_))
    ));
}

#[test]
fn test_screened_poisson_custom_backend_pluggability_and_type_inference() {
    exercise_screened_poisson_mock::<f64>();
    exercise_screened_poisson_mock::<f32>();

    // Default B = ScreenedPoissonField2d<S> infers effortlessly with and without turbofish.
    let g = grid_graph(3, 3);
    let field_cfg = ScreenedPoissonConfig::default()
        .with_grid_size(64)
        .with_padding_factor(2);
    let cfg = ScreenedPoissonRefinerConfig::default()
        .with_field(field_cfg.clone())
        .with_iterations(4)
        .with_anchor_weight(0.1);

    let mut r_default = ScreenedPoissonRefiner::new(9, cfg.clone()).unwrap();
    let mut r_explicit = ScreenedPoissonRefiner::with_backend(
        9,
        cfg.clone(),
        ScreenedPoissonField2d::<f64>::new(field_cfg.clone()).unwrap(),
    )
    .unwrap();
    let mut r_graph_def = ScreenedPoissonRefiner::<f32>::with_graph(&g, cfg.clone()).unwrap();
    let mut r_graph_exp = ScreenedPoissonRefiner::with_graph_and_backend(
        &g,
        cfg,
        ScreenedPoissonField2d::<f32>::new(field_cfg).unwrap(),
    )
    .unwrap();

    let mut l1 = Layout2d::from_xy(
        vec![0.0, 0.1, 0.2, 0.0, 0.1, 0.2, 0.0, 0.1, 0.2],
        vec![0.0, 0.0, 0.0, 0.1, 0.1, 0.1, 0.2, 0.2, 0.2],
    )
    .unwrap();
    let mut l2 = l1.clone();
    r_default.run(&mut l1).unwrap();
    r_explicit.run(&mut l2).unwrap();
    assert_eq!(l1, l2);

    let mut l32_a = Layout2d::from_xy(
        l1.x().iter().map(|&v| v as f32).collect(),
        l1.y().iter().map(|&v| v as f32).collect(),
    )
    .unwrap();
    let mut l32_b = l32_a.clone();
    r_graph_def.run(&mut l32_a).unwrap();
    r_graph_exp.run(&mut l32_b).unwrap();
    assert_eq!(l32_a, l32_b);
}

#[test]
fn test_spatial_intruder_custom_backend_pluggability_and_fail_fast() {
    let g = grid_graph(3, 3);
    let cfg = SpatialRefinerConfig::default()
        .with_iterations(3)
        .with_k_cap(4);

    // 1. validate(&self) failure rejects fail-fast BEFORE init_state is invoked.
    let bad_validate = MockSpatialBackend {
        fail_validate: true,
        ..MockSpatialBackend::default()
    };
    let init_calls = bad_validate.init_calls.clone();
    assert!(matches!(
        SpatialIntruderRefiner::<f64, _>::new_with_backend(&g, cfg.clone(), bad_validate),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(init_calls.load(Ordering::SeqCst), 0);

    // 2. init_state failure rejects fail-fast at construction.
    let bad_init = MockSpatialBackend {
        fail_init_state: true,
        ..MockSpatialBackend::default()
    };
    let init_calls = bad_init.init_calls.clone();
    assert!(matches!(
        SpatialIntruderRefiner::<f64, _>::new_with_backend(&g, cfg.clone(), bad_init),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(init_calls.load(Ordering::SeqCst), 1);

    // 3. run_round failure transitions solver to SolverStatus::Failed.
    let bad_round = MockSpatialBackend {
        fail_round: true,
        ..MockSpatialBackend::default()
    };
    let mut r_fail =
        SpatialIntruderRefiner::<f64, _>::new_with_backend(&g, cfg.clone(), bad_round).unwrap();
    let mut l_fail = Layout2d::<f64>::zeros(9);
    assert!(matches!(
        r_fail.step(&mut l_fail),
        Err(CoreError::NumericalBreakdown(_))
    ));
    assert_eq!(r_fail.status(), SolverStatus::Failed);

    // 4. Custom mock execution and early skip -> SolverStatus::Converged (f64 and f32).
    let mock_ok = MockSpatialBackend {
        skip_on_round: Some(1),
        ..MockSpatialBackend::default()
    };
    let mut r_ok = SpatialIntruderRefiner::<f32, _>::new_with_backend(&g, cfg, mock_ok).unwrap();
    assert_eq!(r_ok.backend().step_delta, 0.25);
    r_ok.backend_mut().step_delta = 0.5;
    let mut l_ok = Layout2d::from_xy(
        vec![0.0f32, 1.0, 2.0, 0.0, 1.0, 2.0, 0.0, 1.0, 2.0],
        vec![0.0f32, 0.0, 0.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0],
    )
    .unwrap();
    assert_eq!(r_ok.step(&mut l_ok).unwrap(), SolverStatus::Running);
    assert!((l_ok.x()[0] - 0.5).abs() < 1e-6);
    assert!((l_ok.x()[1] - 0.5).abs() < 1e-6);
    assert_eq!(r_ok.step(&mut l_ok).unwrap(), SolverStatus::Converged);
    assert_eq!(r_ok.stats().rounds_executed, 1);
    assert_eq!(r_ok.stats().round_stats.len(), 2);
    assert!(r_ok.stats().round_stats[1].skipped);
}

#[test]
fn test_basic_spatial_intruder_backend_bit_exact_equivalence_f64_and_f32() {
    let g = grid_graph(3, 4);
    let mut base_x = Vec::with_capacity(12);
    let mut base_y = Vec::with_capacity(12);
    for r in 0..3 {
        for c in 0..4 {
            base_x.push(c as f64);
            base_y.push(r as f64);
        }
    }
    // Create both an overlap intruder and coincident pair to exercise jitter + active-set SGD.
    base_x[11] = 0.0;
    base_y[11] = 0.0;
    base_x[10] = 0.05;
    base_y[10] = 0.05;

    for strategy in [
        TwoHopRefinerStrategy::ExactNonHubCsr {
            non_hub_degree_threshold: Some(64),
        },
        TwoHopRefinerStrategy::SampledCapped {
            max_2hop_per_node: 8,
            non_hub_degree_threshold: Some(64),
        },
        TwoHopRefinerStrategy::OneHopOnly,
    ] {
        let cfg = SpatialRefinerConfig::default()
            .with_iterations(3)
            .with_k_cap(6)
            .with_k_cap_decay(0.75)
            .with_w_fn(0.15)
            .with_w_anchor2(0.1)
            .with_min_sep_ratio(0.1)
            .with_w_sep(0.5)
            .with_two_hop_strategy(strategy)
            .with_seed(123);

        // f64 equivalence (including type inference without turbofish).
        let mut r_def = SpatialIntruderRefiner::new(&g, cfg.clone()).unwrap();
        let mut r_exp =
            SpatialIntruderRefiner::new_with_backend(&g, cfg.clone(), BasicSpatialIntruderBackend)
                .unwrap();
        let mut l_def = Layout2d::from_xy(base_x.clone(), base_y.clone()).unwrap();
        let mut l_exp = l_def.clone();

        assert_eq!(
            r_def.run(&mut l_def).unwrap(),
            r_exp.run(&mut l_exp).unwrap()
        );
        assert_eq!(r_def.stats(), r_exp.stats());
        for i in 0..12 {
            assert_eq!(l_def.x()[i].to_bits(), l_exp.x()[i].to_bits());
            assert_eq!(l_def.y()[i].to_bits(), l_exp.y()[i].to_bits());
        }

        // f32 equivalence.
        let mut r32_def = SpatialIntruderRefiner::<f32>::new(&g, cfg.clone()).unwrap();
        let mut r32_exp = SpatialIntruderRefiner::<f32, _>::new_with_backend(
            &g,
            cfg,
            BasicSpatialIntruderBackend,
        )
        .unwrap();
        let mut l32_def = Layout2d::from_xy(
            base_x.iter().map(|&v| v as f32).collect(),
            base_y.iter().map(|&v| v as f32).collect(),
        )
        .unwrap();
        let mut l32_exp = l32_def.clone();

        assert_eq!(
            r32_def.run(&mut l32_def).unwrap(),
            r32_exp.run(&mut l32_exp).unwrap()
        );
        assert_eq!(r32_def.stats(), r32_exp.stats());
        for i in 0..12 {
            assert_eq!(l32_def.x()[i].to_bits(), l32_exp.x()[i].to_bits());
            assert_eq!(l32_def.y()[i].to_bits(), l32_exp.y()[i].to_bits());
        }
    }
}
