use std::cell::Cell;
use std::rc::Rc;

use egraph_core::{
    CoreError, CoreResult, IterativeSolver, Layout2d, Layout3d, ManifoldKind, ManifoldLayout2d,
    SolverStatus,
};
use egraph_layout_neighbor::{
    Exact, FieldRepulsionKernel, MetricAnchorWeighting, TsNetConfig, TsNetMetricAnchorParams,
    TsNetRepulsion, TsNetSolver, TsNetStage, UnifiedMetricAnchor, extract_1hop_tether_weights,
};
use egraph_neighborhood::graph_12hop_row_normalized_probabilities;

use super::{bfs_u32, make_grid};

#[derive(Debug, Clone)]
enum MetricAnchorMode {
    DelegateNone,
    ComputeExact,
    ReturnError,
    ReturnNonFinite,
}

#[derive(Debug, Clone)]
struct MetricAnchorHookBackend {
    mode: MetricAnchorMode,
    calls: Rc<Cell<usize>>,
    seen_zero_mean: Rc<Cell<Option<bool>>>,
}

impl MetricAnchorHookBackend {
    fn new(mode: MetricAnchorMode) -> Self {
        Self {
            mode,
            calls: Rc::new(Cell::new(0)),
            seen_zero_mean: Rc::new(Cell::new(None)),
        }
    }
}

impl TsNetRepulsion<Layout2d<f64>> for MetricAnchorHookBackend {
    type State = <Exact as TsNetRepulsion<Layout2d<f64>>>::State;

    fn validate_config(&self) -> CoreResult<()> {
        Ok(())
    }

    fn init_state(
        &self,
        num_nodes: usize,
        epsilon_r: f64,
        any_entropy: bool,
        init_entropy: bool,
    ) -> CoreResult<Self::State> {
        <Exact as TsNetRepulsion<Layout2d<f64>>>::init_state(
            &Exact::default(),
            num_nodes,
            epsilon_r,
            any_entropy,
            init_entropy,
        )
    }

    fn supports_repulsion_kernel(&self, _kernel: FieldRepulsionKernel) -> bool {
        true
    }

    fn compute_repulsion(
        &self,
        state: &mut Self::State,
        layout: &Layout2d<f64>,
        epsilon_r: f64,
        compute_entropy: bool,
        rep_forces: &mut [f64],
        ent_forces: &mut [f64],
    ) -> CoreResult<()> {
        <Exact as TsNetRepulsion<Layout2d<f64>>>::compute_repulsion(
            &Exact::default(),
            state,
            layout,
            epsilon_r,
            compute_entropy,
            rep_forces,
            ent_forces,
        )
    }

    fn compute_repulsion_with_kernel(
        &self,
        state: &mut Self::State,
        layout: &Layout2d<f64>,
        kernel: FieldRepulsionKernel,
        epsilon_r: f64,
        compute_entropy: bool,
        rep_forces: &mut [f64],
        ent_forces: &mut [f64],
    ) -> CoreResult<()> {
        <Exact as TsNetRepulsion<Layout2d<f64>>>::compute_repulsion_with_kernel(
            &Exact::default(),
            state,
            layout,
            kernel,
            epsilon_r,
            compute_entropy,
            rep_forces,
            ent_forces,
        )
    }

    fn try_compute_metric_anchor(
        &self,
        _state: &mut Self::State,
        layout: &Layout2d<f64>,
        params: &TsNetMetricAnchorParams<'_>,
        met_forces: &mut [f64],
    ) -> Option<CoreResult<()>> {
        self.calls.set(self.calls.get() + 1);
        self.seen_zero_mean.set(Some(params.zero_mean));
        assert_eq!(params.num_nodes, layout.len());
        assert_eq!(params.pivots, params.anchor.pivots());
        assert_eq!(params.piv_dists_f32, params.anchor.pivot_distances());
        assert_eq!(params.weights, params.anchor.weights());
        assert_eq!(params.scale_alpha, params.anchor.scale_alpha());
        assert_eq!(params.soft_eps, params.anchor.soft_eps());

        match self.mode {
            MetricAnchorMode::DelegateNone => None,
            MetricAnchorMode::ComputeExact => {
                params
                    .anchor
                    .accumulate_forces_2d(layout.x(), layout.y(), met_forces);
                Some(Ok(()))
            }
            MetricAnchorMode::ReturnError => Some(Err(CoreError::numerical_breakdown(
                "injected metric anchor error",
            ))),
            MetricAnchorMode::ReturnNonFinite => {
                met_forces.fill(0.0);
                met_forces[0] = f64::NAN;
                Some(Ok(()))
            }
        }
    }
}

macro_rules! impl_metric_anchor_hook_delegating {
    ($layout:ty) => {
        impl TsNetRepulsion<$layout> for MetricAnchorHookBackend {
            type State = <Exact as TsNetRepulsion<$layout>>::State;

            fn validate_config(&self) -> CoreResult<()> {
                Ok(())
            }

            fn init_state(
                &self,
                num_nodes: usize,
                epsilon_r: f64,
                any_entropy: bool,
                init_entropy: bool,
            ) -> CoreResult<Self::State> {
                <Exact as TsNetRepulsion<$layout>>::init_state(
                    &Exact::default(),
                    num_nodes,
                    epsilon_r,
                    any_entropy,
                    init_entropy,
                )
            }

            fn supports_repulsion_kernel(&self, _kernel: FieldRepulsionKernel) -> bool {
                true
            }

            fn compute_repulsion(
                &self,
                state: &mut Self::State,
                layout: &$layout,
                epsilon_r: f64,
                compute_entropy: bool,
                rep_forces: &mut [f64],
                ent_forces: &mut [f64],
            ) -> CoreResult<()> {
                <Exact as TsNetRepulsion<$layout>>::compute_repulsion(
                    &Exact::default(),
                    state,
                    layout,
                    epsilon_r,
                    compute_entropy,
                    rep_forces,
                    ent_forces,
                )
            }

            fn compute_repulsion_with_kernel(
                &self,
                state: &mut Self::State,
                layout: &$layout,
                kernel: FieldRepulsionKernel,
                epsilon_r: f64,
                compute_entropy: bool,
                rep_forces: &mut [f64],
                ent_forces: &mut [f64],
            ) -> CoreResult<()> {
                <Exact as TsNetRepulsion<$layout>>::compute_repulsion_with_kernel(
                    &Exact::default(),
                    state,
                    layout,
                    kernel,
                    epsilon_r,
                    compute_entropy,
                    rep_forces,
                    ent_forces,
                )
            }

            fn try_compute_metric_anchor(
                &self,
                _state: &mut Self::State,
                _layout: &$layout,
                params: &TsNetMetricAnchorParams<'_>,
                met_forces: &mut [f64],
            ) -> Option<CoreResult<()>> {
                self.calls.set(self.calls.get() + 1);
                self.seen_zero_mean.set(Some(params.zero_mean));
                match self.mode {
                    MetricAnchorMode::DelegateNone => None,
                    MetricAnchorMode::ComputeExact => {
                        met_forces.fill(0.0);
                        Some(Ok(()))
                    }
                    MetricAnchorMode::ReturnError => Some(Err(CoreError::numerical_breakdown(
                        "injected metric anchor error",
                    ))),
                    MetricAnchorMode::ReturnNonFinite => {
                        met_forces.fill(0.0);
                        met_forces[0] = f64::NAN;
                        Some(Ok(()))
                    }
                }
            }
        }
    };
}

impl_metric_anchor_hook_delegating!(Layout3d<f64>);
impl_metric_anchor_hook_delegating!(ManifoldLayout2d<f64>);

#[test]
fn metric_anchor_hook_parity_delegation_and_fail_fast() -> CoreResult<()> {
    let g = make_grid(4, 4);
    let n = g.num_nodes();
    let probs = graph_12hop_row_normalized_probabilities(&g, 0.25, Some(16), 11)?;
    let tether = extract_1hop_tether_weights(&g, &probs, 2.0)?;
    let pivots = [0u32, 3, 12, 15];
    let mut piv_dists = Vec::with_capacity(pivots.len() * n);
    for &p in &pivots {
        piv_dists.extend(bfs_u32(&g, p as usize));
    }
    let anchor = UnifiedMetricAnchor::from_hop_pivots(
        n,
        &pivots,
        &piv_dists,
        4,
        MetricAnchorWeighting::RelativeLongRangeGated {
            median_frac: 0.4,
            power: 1.5,
        },
        0.05,
    )?;
    let cfg = TsNetConfig::pure_2hop()
        .with_repulsion_kernel(FieldRepulsionKernel::GeneralizedCauchy { gamma: 1.5 })
        .with_alpha_update_interval(2)
        .with_stages(vec![
            TsNetStage::new()
                .with_iterations(4)
                .with_exaggeration(2.0)
                .with_lambda_metric(0.3),
        ]);

    let mut s_ref =
        TsNetSolver::<Layout2d<f64>, Exact>::from_probabilities_with_conformal_and_backend(
            probs.clone(),
            Some(tether.clone()),
            Some(anchor.clone()),
            cfg.clone(),
            Exact::default(),
        )?;
    let mut l_ref = Layout2d::<f64>::init(n, 17, 2.0)?;
    s_ref.run(&mut l_ref)?;

    for mode in [
        MetricAnchorMode::DelegateNone,
        MetricAnchorMode::ComputeExact,
    ] {
        let hook = MetricAnchorHookBackend::new(mode);
        let mut s_hook = TsNetSolver::<Layout2d<f64>, MetricAnchorHookBackend>::from_probabilities_with_conformal_and_backend(
            probs.clone(),
            Some(tether.clone()),
            Some(anchor.clone()),
            cfg.clone(),
            hook.clone(),
        )?;
        let mut l_hook = Layout2d::<f64>::init(n, 17, 2.0)?;
        s_hook.run(&mut l_hook)?;
        assert_eq!(hook.calls.get(), 4);
        assert_eq!(hook.seen_zero_mean.get(), Some(true));
        assert_eq!(l_ref.x(), l_hook.x());
        assert_eq!(l_ref.y(), l_hook.y());
    }

    for (bad_mode, expect_non_finite) in [
        (MetricAnchorMode::ReturnError, false),
        (MetricAnchorMode::ReturnNonFinite, true),
    ] {
        let mut s_bad = TsNetSolver::<Layout2d<f64>, MetricAnchorHookBackend>::from_probabilities_with_conformal_and_backend(
            probs.clone(),
            Some(tether.clone()),
            Some(anchor.clone()),
            cfg.clone(),
            MetricAnchorHookBackend::new(bad_mode),
        )?;
        let mut l_bad = Layout2d::<f64>::init(n, 17, 2.0)?;
        let before_x = l_bad.x().to_vec();
        let before_y = l_bad.y().to_vec();
        let err = s_bad.step(&mut l_bad).unwrap_err();
        if expect_non_finite {
            assert!(matches!(err, CoreError::NonFiniteValue { .. }));
        } else {
            assert!(matches!(err, CoreError::NumericalBreakdown(_)));
        }
        assert_eq!(s_bad.status(), SolverStatus::Failed);
        assert_eq!(l_bad.x(), before_x.as_slice());
        assert_eq!(l_bad.y(), before_y.as_slice());
    }

    // Verify 3D (`zero_mean == true`) and manifold (`zero_mean == false`) callers propagate
    // `Option<CoreResult<()>>` delegation, override, error, and non-finite fail-fast.
    let mut s3_ref =
        TsNetSolver::<Layout3d<f64>, Exact>::from_probabilities_with_conformal_and_backend(
            probs.clone(),
            Some(tether.clone()),
            Some(anchor.clone()),
            cfg.clone(),
            Exact::default(),
        )?;
    let mut l3_ref = Layout3d::<f64>::init(n, 17, 2.0)?;
    s3_ref.run(&mut l3_ref)?;

    let hook3 = MetricAnchorHookBackend::new(MetricAnchorMode::DelegateNone);
    let mut s3_hook = TsNetSolver::<Layout3d<f64>, MetricAnchorHookBackend>::from_probabilities_with_conformal_and_backend(
        probs.clone(),
        Some(tether.clone()),
        Some(anchor.clone()),
        cfg.clone(),
        hook3.clone(),
    )?;
    let mut l3_hook = Layout3d::<f64>::init(n, 17, 2.0)?;
    s3_hook.run(&mut l3_hook)?;
    assert_eq!(hook3.calls.get(), 4);
    assert_eq!(hook3.seen_zero_mean.get(), Some(true));
    assert_eq!(l3_ref.x(), l3_hook.x());
    assert_eq!(l3_ref.y(), l3_hook.y());
    assert_eq!(l3_ref.z(), l3_hook.z());

    let mut s3_bad = TsNetSolver::<Layout3d<f64>, MetricAnchorHookBackend>::from_probabilities_with_conformal_and_backend(
        probs.clone(),
        Some(tether.clone()),
        Some(anchor.clone()),
        cfg.clone(),
        MetricAnchorHookBackend::new(MetricAnchorMode::ReturnError),
    )?;
    let mut l3_bad = Layout3d::<f64>::init(n, 17, 2.0)?;
    let before_z = l3_bad.z().to_vec();
    assert!(matches!(
        s3_bad.step(&mut l3_bad).unwrap_err(),
        CoreError::NumericalBreakdown(_)
    ));
    assert_eq!(s3_bad.status(), SolverStatus::Failed);
    assert_eq!(l3_bad.z(), before_z.as_slice());

    let hook_m = MetricAnchorHookBackend::new(MetricAnchorMode::DelegateNone);
    let mut sm_hook = TsNetSolver::<ManifoldLayout2d<f64>, MetricAnchorHookBackend>::from_probabilities_with_conformal_and_backend(
        probs.clone(),
        Some(tether.clone()),
        Some(anchor.clone()),
        cfg.clone(),
        hook_m.clone(),
    )?;
    let mut lm_hook = ManifoldLayout2d::<f64>::init(ManifoldKind::HyperbolicPoincare, n, 17, 0.25)?;
    sm_hook.run(&mut lm_hook)?;
    assert_eq!(hook_m.calls.get(), 4);
    assert_eq!(hook_m.seen_zero_mean.get(), Some(false));

    let mut sm_bad = TsNetSolver::<ManifoldLayout2d<f64>, MetricAnchorHookBackend>::from_probabilities_with_conformal_and_backend(
        probs,
        Some(tether),
        Some(anchor),
        cfg,
        MetricAnchorHookBackend::new(MetricAnchorMode::ReturnNonFinite),
    )?;
    let mut lm_bad = ManifoldLayout2d::<f64>::init(ManifoldKind::HyperbolicPoincare, n, 17, 0.25)?;
    let before_mx = lm_bad.x().to_vec();
    assert!(matches!(
        sm_bad.step(&mut lm_bad).unwrap_err(),
        CoreError::NonFiniteValue { .. }
    ));
    assert_eq!(sm_bad.status(), SolverStatus::Failed);
    assert_eq!(lm_bad.x(), before_mx.as_slice());
    Ok(())
}
