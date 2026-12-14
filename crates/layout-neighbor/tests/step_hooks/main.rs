mod field_backends;
mod metric_anchor_hook;
mod tsnet_backend;

use std::cell::Cell;
use std::collections::VecDeque;
use std::rc::Rc;

use egraph_core::{CoreError, CoreResult, Graph, IterativeSolver, Layout2d, SolverStatus};
use egraph_layout_neighbor::{
    Exact, FieldRepulsionKernel, IbUmapConfig, IbUmapHubDamping, IbUmapSolver,
    MetricAnchorWeighting, TFdpConfig, TFdpSolver, TsNetConfig, TsNetSolver, TsNetStage,
    UnifiedMetricAnchor, extract_1hop_tether_weights,
};
use egraph_neighborhood::graph_12hop_row_normalized_probabilities;

fn make_grid(rows: usize, cols: usize) -> Graph<()> {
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
    Graph::<()>::from_unweighted_edges(n, &edges, false, false).unwrap()
}

fn bfs_u32(g: &Graph<()>, src: usize) -> Vec<u32> {
    let n = g.num_nodes();
    let mut dist = vec![u32::MAX; n];
    let mut q = VecDeque::new();
    dist[src] = 0;
    q.push_back(src);
    while let Some(u) = q.pop_front() {
        let nd = dist[u] + 1;
        for &v in g.neighbors(u) {
            let vi = v as usize;
            if dist[vi] == u32::MAX {
                dist[vi] = nd;
                q.push_back(vi);
            }
        }
    }
    dist
}

#[derive(Debug, Clone)]
pub(crate) struct HookedExactBackend {
    pub(crate) fail_on_attr: bool,
    pub(crate) fail_on_update: bool,
    pub(crate) attr_calls: Rc<Cell<usize>>,
    pub(crate) update_calls: Rc<Cell<usize>>,
}

impl HookedExactBackend {
    fn new(fail_on_attr: bool, fail_on_update: bool) -> Self {
        Self {
            fail_on_attr,
            fail_on_update,
            attr_calls: Rc::new(Cell::new(0)),
            update_calls: Rc::new(Cell::new(0)),
        }
    }
}

#[derive(Debug)]
pub(crate) struct HookState<S> {
    pub(crate) inner: S,
}

#[test]
fn step_hooks_match_builtin_bit_exact_and_fail_fast_without_mutation() -> CoreResult<()> {
    let g = make_grid(4, 4);
    let n = g.num_nodes();
    let probs = graph_12hop_row_normalized_probabilities(&g, 0.25, Some(16), 11)?;

    // 1) TFdpSolver kernel parity + call counts + zero-layout error non-mutation.
    {
        let cfg = TFdpConfig::new().with_iterations(5).with_seed(9);
        let hook_ok = HookedExactBackend::new(false, false);
        let mut s_ref = TFdpSolver::<Layout2d<f64>, Exact>::new_with_backend(
            &g,
            cfg.clone(),
            Exact::default(),
        )?;
        let mut s_hook =
            TFdpSolver::<Layout2d<f64>, HookedExactBackend, HookedExactBackend>::new_with_backend_and_kernels(
                &g,
                cfg.clone(),
                hook_ok.clone(),
                hook_ok.clone(),
            )?;
        let mut l_ref = Layout2d::<f64>::zeros(n);
        let mut l_hook = Layout2d::<f64>::zeros(n);
        s_ref.run(&mut l_ref)?;
        s_hook.run(&mut l_hook)?;
        assert_eq!(hook_ok.attr_calls.get(), 5);
        assert_eq!(hook_ok.update_calls.get(), 5);
        assert_eq!(l_ref.x(), l_hook.x());
        assert_eq!(l_ref.y(), l_hook.y());

        for bad in [
            HookedExactBackend::new(true, false),
            HookedExactBackend::new(false, true),
        ] {
            let mut s_bad = TFdpSolver::<
                Layout2d<f64>,
                HookedExactBackend,
                HookedExactBackend,
            >::new_with_backend_and_kernels(&g, cfg.clone(), bad.clone(), bad)?;
            let mut l_zero = Layout2d::<f64>::zeros(n);
            assert!(matches!(
                s_bad.step(&mut l_zero),
                Err(CoreError::NumericalBreakdown(_))
            ));
            assert_eq!(s_bad.status(), SolverStatus::Failed);
            assert!(l_zero.x().iter().all(|&v| v == 0.0));
            assert!(l_zero.y().iter().all(|&v| v == 0.0));
        }
    }

    // 2) IbUmapSolver kernel parity + call counts + zero-layout error non-mutation.
    {
        let cfg = IbUmapConfig::new()
            .with_iterations(5)
            .with_hub_damping_mode(IbUmapHubDamping::MedianRowSum)
            .with_normalize_attraction_by_median_row_sum(true)
            .with_seed(13);
        let hook_ok = HookedExactBackend::new(false, false);
        let mut s_ref = IbUmapSolver::<Layout2d<f64>, Exact>::from_fuzzy_set_ref_with_backend(
            &probs,
            None,
            cfg.clone(),
            Exact::default(),
        )?;
        let mut s_hook = IbUmapSolver::<
            Layout2d<f64>,
            HookedExactBackend,
            HookedExactBackend,
        >::from_fuzzy_set_ref_with_backend_and_kernels(
            &probs,
            None,
            cfg.clone(),
            hook_ok.clone(),
            hook_ok.clone(),
        )?;
        let mut l_ref = Layout2d::<f64>::zeros(n);
        let mut l_hook = Layout2d::<f64>::zeros(n);
        s_ref.run(&mut l_ref)?;
        s_hook.run(&mut l_hook)?;
        assert_eq!(hook_ok.attr_calls.get(), 5);
        assert_eq!(hook_ok.update_calls.get(), 5);
        assert_eq!(l_ref.x(), l_hook.x());
        assert_eq!(l_ref.y(), l_hook.y());

        let bad = HookedExactBackend::new(false, true);
        let mut s_bad = IbUmapSolver::<
            Layout2d<f64>,
            HookedExactBackend,
            HookedExactBackend,
        >::from_fuzzy_set_ref_with_backend_and_kernels(
            &probs,
            None,
            cfg,
            bad.clone(),
            bad,
        )?;
        let mut l_zero = Layout2d::<f64>::zeros(n);
        assert!(matches!(
            s_bad.step(&mut l_zero),
            Err(CoreError::NumericalBreakdown(_))
        ));
        assert_eq!(s_bad.status(), SolverStatus::Failed);
        assert!(l_zero.x().iter().all(|&v| v == 0.0));
        assert!(l_zero.y().iter().all(|&v| v == 0.0));
    }

    // 3) TsNetSolver conformal kernel parity (including trailing 0-iteration stage) + call counts.
    {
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
            .with_final_lr_floor(0.25)
            .with_alpha_update_interval(2)
            .with_stages(vec![
                TsNetStage::new()
                    .with_iterations(4)
                    .with_exaggeration(2.0)
                    .with_lambda_metric(0.3)
                    .with_coercive_1hop(0.2)
                    .with_spring_1hop(0.1)
                    .with_spring_deadzone(0.5),
                TsNetStage::new().with_iterations(0),
            ]);
        let hook_ok = HookedExactBackend::new(false, false);

        let mut s_ref =
            TsNetSolver::<Layout2d<f64>, Exact>::from_probabilities_with_conformal_and_backend(
                probs.clone(),
                Some(tether.clone()),
                Some(anchor.clone()),
                cfg.clone(),
                Exact::default(),
            )?;
        let mut s_hook = TsNetSolver::<
            Layout2d<f64>,
            HookedExactBackend,
            HookedExactBackend,
        >::from_probabilities_with_conformal_and_backend_and_kernels(
            probs.clone(),
            Some(tether.clone()),
            Some(anchor.clone()),
            cfg.clone(),
            hook_ok.clone(),
            hook_ok.clone(),
        )?;
        let mut l_ref = Layout2d::<f64>::init(n, 17, 2.0)?;
        let mut l_hook = Layout2d::<f64>::init(n, 17, 2.0)?;
        s_ref.run(&mut l_ref)?;
        s_hook.run(&mut l_hook)?;
        assert_eq!(hook_ok.attr_calls.get(), 4);
        assert_eq!(hook_ok.update_calls.get(), 4);
        assert_eq!(l_ref.x(), l_hook.x());
        assert_eq!(l_ref.y(), l_hook.y());

        let bad = HookedExactBackend::new(true, false);
        let mut s_bad = TsNetSolver::<
            Layout2d<f64>,
            HookedExactBackend,
            HookedExactBackend,
        >::from_probabilities_with_conformal_and_backend_and_kernels(
            probs,
            Some(tether),
            Some(anchor),
            cfg,
            bad.clone(),
            bad,
        )?;
        let mut l_bad = Layout2d::<f64>::init(n, 17, 2.0)?;
        let before_x = l_bad.x().to_vec();
        let before_y = l_bad.y().to_vec();
        assert!(matches!(
            s_bad.step(&mut l_bad),
            Err(CoreError::NumericalBreakdown(_))
        ));
        assert_eq!(s_bad.status(), SolverStatus::Failed);
        assert_eq!(l_bad.x(), before_x.as_slice());
        assert_eq!(l_bad.y(), before_y.as_slice());
    }
    Ok(())
}
