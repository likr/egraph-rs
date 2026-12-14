use std::cell::Cell;

use egraph_core::{
    CoreError, CoreResult, ForceBufferMut, Graph, IterativeSolver, Layout2d, SolverStatus,
};

use crate::backends::Exact;

use super::super::{
    BasicTsNetKernels, TsNetAffinityIr, TsNetAttractionParams, TsNetConfig, TsNetKernelInit,
    TsNetMetricAnchorParams, TsNetSolver, TsNetStage, TsNetStepKernels, TsNetUpdateParams,
};
use super::{make_grid_graph, make_stages, seeded_layout};

pub(super) struct SpyLrAndNormHook(pub(super) Option<usize>, pub(super) Cell<usize>);

impl TsNetStepKernels<Layout2d<f64>> for SpyLrAndNormHook {
    type State = (
        <BasicTsNetKernels as TsNetStepKernels<Layout2d<f64>>>::State,
        Vec<f64>,
    );

    fn validate(&self) -> CoreResult<()> {
        Ok(())
    }

    fn init_state(&self, n: usize, params: &TsNetKernelInit<'_>) -> CoreResult<Self::State> {
        Ok((
            <BasicTsNetKernels as TsNetStepKernels<Layout2d<f64>>>::init_state(
                &BasicTsNetKernels,
                n,
                params,
            )?,
            Vec::new(),
        ))
    }

    fn compute_attraction(
        &self,
        state: &mut Self::State,
        layout: &Layout2d<f64>,
        params: &TsNetAttractionParams<'_>,
        attr_out: ForceBufferMut<'_>,
    ) -> CoreResult<()> {
        BasicTsNetKernels.compute_attraction(&mut state.0, layout, params, attr_out)
    }

    fn compute_metric_anchor(
        &self,
        state: &mut Self::State,
        layout: &Layout2d<f64>,
        params: &TsNetMetricAnchorParams<'_>,
        met_out: ForceBufferMut<'_>,
    ) -> CoreResult<()> {
        BasicTsNetKernels.compute_metric_anchor(&mut state.0, layout, params, met_out)
    }

    fn apply_update(
        &self,
        state: &mut Self::State,
        _: &mut Layout2d<f64>,
        _: ForceBufferMut<'_>,
        _: ForceBufferMut<'_>,
        params: &TsNetUpdateParams<'_>,
    ) -> CoreResult<()> {
        let step_idx = self.1.get();
        self.1.set(step_idx + 1);
        state
            .1
            .extend([params.effective_lr, params.max_step_norm.unwrap_or(-1.0)]);
        if self.0 == Some(step_idx) {
            return Err(CoreError::numerical_breakdown("injected failure"));
        }
        Ok(())
    }
}

#[test]
fn test_current_effective_lr_lifecycle_and_graph_tsne_parity() {
    type SHook = TsNetSolver<Layout2d<f64>, Exact, SpyLrAndNormHook>;
    type SExact = TsNetSolver<Layout2d<f64>, Exact>;

    let grid = make_grid_graph(4, 4);
    let n = grid.num_nodes();
    let cfg = TsNetConfig::rn_tsnet(n)
        .with_stages(vec![
            TsNetStage::new()
                .with_iterations(4)
                .with_exaggeration(4.0)
                .with_lambda_c(0.1),
            TsNetStage::new()
                .with_iterations(3)
                .with_lambda_c(0.0)
                .with_lambda_r(0.6),
        ])
        .with_learning_rate(30.0)
        .with_lr_warmup_steps(3)
        .with_final_lr_floor(0.25);

    let mut solver = SHook::rn_tsnet_with_backend_and_kernels(
        &grid,
        cfg,
        Exact::new(),
        SpyLrAndNormHook(None, Cell::new(0)),
    )
    .unwrap();
    let mut layout = seeded_layout::<f64>(n, 0.5, 21);
    let mut predicted = Vec::new();
    for _ in 0..7 {
        predicted.push(solver.current_effective_lr());
        solver.step(&mut layout).unwrap();
    }
    assert_eq!(solver.status(), SolverStatus::Completed);
    assert_eq!(solver.current_effective_lr(), 0.0);
    let actual: Vec<f64> = solver.kernel_state.1.iter().step_by(2).copied().collect();
    for (step, (p, a)) in predicted.iter().zip(actual.iter()).enumerate() {
        assert_eq!(p.to_bits(), a.to_bits(), "step {step}: {p} vs {a}");
    }
    assert_eq!(predicted[0].to_bits(), (30.0_f64 * (1.0 / 3.0)).to_bits());
    assert_eq!(predicted[1].to_bits(), (30.0_f64 * (2.0 / 3.0)).to_bits());
    assert_eq!(predicted[2].to_bits(), 30.0_f64.to_bits());
    assert_eq!(predicted[4].to_bits(), 30.0_f64.to_bits());
    assert_eq!(predicted[6].to_bits(), 7.5_f64.to_bits());

    let mut s_fail = SHook::rn_tsnet_with_backend_and_kernels(
        &grid,
        TsNetConfig::rn_tsnet(n),
        Exact::new(),
        SpyLrAndNormHook(Some(0), Cell::new(0)),
    )
    .unwrap();
    assert!(s_fail.step(&mut layout).is_err());
    assert_eq!(s_fail.status(), SolverStatus::Failed);
    assert_eq!(s_fail.current_effective_lr(), 0.0);

    let s_zero = TsNetSolver::<Layout2d<f64>>::rn_tsnet(
        &grid,
        TsNetConfig::rn_tsnet(n).with_stages(Vec::new()),
    )
    .unwrap();
    assert_eq!(s_zero.status(), SolverStatus::Completed);
    assert_eq!(s_zero.current_effective_lr(), 0.0);

    let st = make_stages(5, 5, 5, 0.0);
    let s_gt =
        SExact::graph_tsne(&grid, TsNetConfig::graph_tsne(n).with_stages(st.clone())).unwrap();
    let s_gt_ovr =
        SExact::graph_tsne(&grid, TsNetConfig::rn_tsnet(n).with_stages(st.clone())).unwrap();
    let s_rn = SExact::rn_tsnet_with_options(
        &grid,
        0.0,
        Some(0),
        TsNetConfig::rn_tsnet(n).with_stages(st.clone()),
    )
    .unwrap();
    assert!(s_gt.probabilities_csr().is_none() && s_rn.probabilities_csr().is_none());
    assert!(matches!(
        s_gt.affinity_ir(),
        TsNetAffinityIr::UndirectedFactorized12Hop { .. }
    ));
    assert_eq!(
        s_gt.to_sparse_probabilities().unwrap(),
        s_rn.to_sparse_probabilities().unwrap()
    );
    assert_eq!(
        s_gt_ovr.to_sparse_probabilities().unwrap(),
        s_rn.to_sparse_probabilities().unwrap()
    );

    let s_rn_default =
        SExact::rn_tsnet(&grid, TsNetConfig::rn_tsnet(n).with_stages(st.clone())).unwrap();
    let s_rn_explicit = SExact::rn_tsnet_with_options(
        &grid,
        0.5,
        Some(256),
        TsNetConfig::rn_tsnet(n).with_stages(st.clone()),
    )
    .unwrap();
    assert_eq!(
        s_rn_default.to_sparse_probabilities().unwrap(),
        s_rn_explicit.to_sparse_probabilities().unwrap()
    );
    for bad_w2 in [-0.1, f64::NAN, f64::INFINITY] {
        assert!(
            SExact::rn_tsnet_with_options(&grid, bad_w2, None, TsNetConfig::rn_tsnet(n)).is_err()
        );
    }

    // Star+ring with 301 nodes (every ring node has 297 2-hop neighbors via center 0, >256)
    // verifies rn_tsnet defaults to max_2hop_per_node=Some(256) rather than Some(32) or None.
    let mut hub300_edges = Vec::new();
    for v in 1..=300u32 {
        hub300_edges.push((0, v));
        let next = if v == 300 { 1 } else { v + 1 };
        hub300_edges.push((v, next));
    }
    let hub300 = Graph::<()>::from_unweighted_edges(301, &hub300_edges, false, true).unwrap();
    let s_hub_def =
        SExact::rn_tsnet(&hub300, TsNetConfig::rn_tsnet(301).with_stages(st.clone())).unwrap();
    let s_hub_256 = SExact::rn_tsnet_with_options(
        &hub300,
        0.5,
        Some(256),
        TsNetConfig::rn_tsnet(301).with_stages(st.clone()),
    )
    .unwrap();
    let s_hub_32 = SExact::rn_tsnet_with_options(
        &hub300,
        0.5,
        Some(32),
        TsNetConfig::rn_tsnet(301).with_stages(st.clone()),
    )
    .unwrap();
    let s_hub_uncap = SExact::rn_tsnet_with_options(
        &hub300,
        0.5,
        None,
        TsNetConfig::rn_tsnet(301).with_stages(st),
    )
    .unwrap();
    assert_eq!(
        s_hub_def.to_sparse_probabilities().unwrap(),
        s_hub_256.to_sparse_probabilities().unwrap()
    );
    assert_ne!(
        s_hub_def.to_sparse_probabilities().unwrap(),
        s_hub_32.to_sparse_probabilities().unwrap()
    );
    assert_ne!(
        s_hub_def.to_sparse_probabilities().unwrap(),
        s_hub_uncap.to_sparse_probabilities().unwrap()
    );
}
