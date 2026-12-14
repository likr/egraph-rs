use std::cell::Cell;
use std::rc::Rc;

use egraph_core::{
    CoreError, CoreResult, ForceBufferMut, IterativeSolver, Layout2d, Layout3d, ManifoldKind,
    ManifoldLayout2d, SolverStatus,
};
use egraph_layout_neighbor::{
    BasicTsNetKernels, Exact, FieldRepulsionKernel, MetricAnchorWeighting, TsNetAttractionParams,
    TsNetConfig, TsNetKernelInit, TsNetMetricAnchorParams, TsNetSolver, TsNetStage,
    TsNetStepKernels, TsNetUpdateParams, UnifiedMetricAnchor, extract_1hop_tether_weights,
};
use egraph_neighborhood::graph_12hop_row_normalized_probabilities;

use super::{bfs_u32, make_grid};

#[derive(Debug, Clone)]
enum MetricAnchorMode {
    DelegateBuiltin,
    ComputeExact,
    ReturnError,
    ReturnNonFinite,
}

#[derive(Debug, Clone)]
struct MetricAnchorHookKernels {
    mode: MetricAnchorMode,
    calls: Rc<Cell<usize>>,
    seen_zero_mean: Rc<Cell<Option<bool>>>,
}

impl MetricAnchorHookKernels {
    fn new(mode: MetricAnchorMode) -> Self {
        Self {
            mode,
            calls: Rc::new(Cell::new(0)),
            seen_zero_mean: Rc::new(Cell::new(None)),
        }
    }
}

macro_rules! impl_metric_anchor_kernels {
    ($layout:ty) => {
        impl TsNetStepKernels<$layout> for MetricAnchorHookKernels {
            type State = <BasicTsNetKernels as TsNetStepKernels<$layout>>::State;

            fn validate(&self) -> CoreResult<()> {
                Ok(())
            }

            fn init_state(
                &self,
                num_nodes: usize,
                params: &TsNetKernelInit<'_>,
            ) -> CoreResult<Self::State> {
                <BasicTsNetKernels as TsNetStepKernels<$layout>>::init_state(
                    &BasicTsNetKernels::new(),
                    num_nodes,
                    params,
                )
            }

            fn compute_attraction(
                &self,
                state: &mut Self::State,
                layout: &$layout,
                params: &TsNetAttractionParams<'_>,
                attr_out: ForceBufferMut<'_>,
            ) -> CoreResult<()> {
                <BasicTsNetKernels as TsNetStepKernels<$layout>>::compute_attraction(
                    &BasicTsNetKernels::new(),
                    state,
                    layout,
                    params,
                    attr_out,
                )
            }

            fn compute_metric_anchor(
                &self,
                state: &mut Self::State,
                layout: &$layout,
                params: &TsNetMetricAnchorParams<'_>,
                met_out: ForceBufferMut<'_>,
            ) -> CoreResult<()> {
                self.calls.set(self.calls.get() + 1);
                self.seen_zero_mean.set(Some(params.zero_mean));
                assert_eq!(params.num_nodes, layout.len());
                assert_eq!(params.pivots, params.anchor.pivots());
                assert_eq!(params.piv_dists_f32, params.anchor.pivot_distances());
                assert_eq!(params.weights, params.anchor.weights());
                assert!(
                    params.scale_alpha.is_finite() && (1e-4..=1e4).contains(&params.scale_alpha),
                    "expected finite clamped scale_alpha, got {}",
                    params.scale_alpha
                );
                assert_eq!(params.soft_eps, params.anchor.soft_eps());

                match self.mode {
                    MetricAnchorMode::DelegateBuiltin | MetricAnchorMode::ComputeExact => {
                        <BasicTsNetKernels as TsNetStepKernels<$layout>>::compute_metric_anchor(
                            &BasicTsNetKernels::new(),
                            state,
                            layout,
                            params,
                            met_out,
                        )
                    }
                    MetricAnchorMode::ReturnError => Err(CoreError::numerical_breakdown(
                        "injected metric anchor error",
                    )),
                    MetricAnchorMode::ReturnNonFinite => {
                        match met_out {
                            ForceBufferMut::Soa2d { x, y } => {
                                x.fill(0.0);
                                y.fill(0.0);
                                x[0] = f64::NAN;
                            }
                            ForceBufferMut::Soa3d { x, y, z } => {
                                x.fill(0.0);
                                y.fill(0.0);
                                z.fill(0.0);
                                x[0] = f64::NAN;
                            }
                            ForceBufferMut::Interleaved { values, .. } => {
                                values.fill(0.0);
                                values[0] = f64::NAN;
                            }
                            _ => unreachable!(),
                        }
                        Ok(())
                    }
                }
            }

            fn apply_update(
                &self,
                state: &mut Self::State,
                layout: &mut $layout,
                vel: ForceBufferMut<'_>,
                gains: ForceBufferMut<'_>,
                params: &TsNetUpdateParams<'_>,
            ) -> CoreResult<()> {
                <BasicTsNetKernels as TsNetStepKernels<$layout>>::apply_update(
                    &BasicTsNetKernels::new(),
                    state,
                    layout,
                    vel,
                    gains,
                    params,
                )
            }
        }
    };
}

impl_metric_anchor_kernels!(Layout2d<f64>);
impl_metric_anchor_kernels!(Layout3d<f64>);
impl_metric_anchor_kernels!(ManifoldLayout2d<f64>);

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
        MetricAnchorMode::DelegateBuiltin,
        MetricAnchorMode::ComputeExact,
    ] {
        let hook = MetricAnchorHookKernels::new(mode);
        let mut s_hook = TsNetSolver::<
            Layout2d<f64>,
            Exact,
            MetricAnchorHookKernels,
        >::from_probabilities_with_conformal_and_backend_and_kernels(
            probs.clone(),
            Some(tether.clone()),
            Some(anchor.clone()),
            cfg.clone(),
            Exact::default(),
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
        let mut s_bad = TsNetSolver::<
            Layout2d<f64>,
            Exact,
            MetricAnchorHookKernels,
        >::from_probabilities_with_conformal_and_backend_and_kernels(
            probs.clone(),
            Some(tether.clone()),
            Some(anchor.clone()),
            cfg.clone(),
            Exact::default(),
            MetricAnchorHookKernels::new(bad_mode),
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

    let hook3 = MetricAnchorHookKernels::new(MetricAnchorMode::DelegateBuiltin);
    let mut s3_hook = TsNetSolver::<
        Layout3d<f64>,
        Exact,
        MetricAnchorHookKernels,
    >::from_probabilities_with_conformal_and_backend_and_kernels(
        probs.clone(),
        Some(tether.clone()),
        Some(anchor.clone()),
        cfg.clone(),
        Exact::default(),
        hook3.clone(),
    )?;
    let mut l3_hook = Layout3d::<f64>::init(n, 17, 2.0)?;
    s3_hook.run(&mut l3_hook)?;
    assert_eq!(hook3.calls.get(), 4);
    assert_eq!(hook3.seen_zero_mean.get(), Some(true));
    assert_eq!(l3_ref.x(), l3_hook.x());
    assert_eq!(l3_ref.y(), l3_hook.y());
    assert_eq!(l3_ref.z(), l3_hook.z());

    let mut s3_bad = TsNetSolver::<
        Layout3d<f64>,
        Exact,
        MetricAnchorHookKernels,
    >::from_probabilities_with_conformal_and_backend_and_kernels(
        probs.clone(),
        Some(tether.clone()),
        Some(anchor.clone()),
        cfg.clone(),
        Exact::default(),
        MetricAnchorHookKernels::new(MetricAnchorMode::ReturnError),
    )?;
    let mut l3_bad = Layout3d::<f64>::init(n, 17, 2.0)?;
    let before_z = l3_bad.z().to_vec();
    assert!(matches!(
        s3_bad.step(&mut l3_bad).unwrap_err(),
        CoreError::NumericalBreakdown(_)
    ));
    assert_eq!(s3_bad.status(), SolverStatus::Failed);
    assert_eq!(l3_bad.z(), before_z.as_slice());

    let hook_m = MetricAnchorHookKernels::new(MetricAnchorMode::DelegateBuiltin);
    let mut sm_hook = TsNetSolver::<
        ManifoldLayout2d<f64>,
        Exact,
        MetricAnchorHookKernels,
    >::from_probabilities_with_conformal_and_backend_and_kernels(
        probs.clone(),
        Some(tether.clone()),
        Some(anchor.clone()),
        cfg.clone(),
        Exact::default(),
        hook_m.clone(),
    )?;
    let mut lm_hook = ManifoldLayout2d::<f64>::init(ManifoldKind::HyperbolicPoincare, n, 17, 0.25)?;
    sm_hook.run(&mut lm_hook)?;
    assert_eq!(hook_m.calls.get(), 4);
    assert_eq!(hook_m.seen_zero_mean.get(), Some(false));

    let mut sm_bad = TsNetSolver::<
        ManifoldLayout2d<f64>,
        Exact,
        MetricAnchorHookKernels,
    >::from_probabilities_with_conformal_and_backend_and_kernels(
        probs,
        Some(tether),
        Some(anchor),
        cfg,
        Exact::default(),
        MetricAnchorHookKernels::new(MetricAnchorMode::ReturnNonFinite),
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
