use egraph_core::{
    CoreError, CoreResult, ForceBufferMut, ForceBufferRef, IterativeSolver, Layout2d, Layout3d,
    LayoutNd, LayoutStorage, ManifoldKind, ManifoldLayout2d, MetricSpace, RiemannianLayout,
    SolverStatus,
};
use egraph_spatial_fft::{EntropyKernel, FieldRepulsionKernel};

use crate::backends::Exact;

use super::super::{
    DefaultTsNetBackend, RiemannianTsNetKernels, TsNetAttractionGraph, TsNetAttractionParams,
    TsNetConfig, TsNetKernelInit, TsNetMetricAnchorParams, TsNetRepulsion, TsNetSolver, TsNetStage,
    TsNetStepKernels, TsNetUpdateParams, l_tsnet_knn_params,
};
use super::{make_grid_graph, seeded_layout};

#[derive(Clone)]
pub(super) struct CustomRiemannian2d(Vec<f64>, usize);

impl CustomRiemannian2d {
    pub(super) fn new(n: usize, scale: f64) -> Self {
        let mut coords = Vec::with_capacity(n * 2);
        for i in 0..n {
            let a = (i as f64) * 0.65;
            coords.push(scale * a.cos());
            coords.push(scale * a.sin());
        }
        Self(coords, n)
    }

    pub(super) fn coords(&self) -> &[f64] {
        &self.0
    }
}

impl LayoutStorage for CustomRiemannian2d {
    type Scalar = f64;
    fn len(&self) -> usize {
        self.1
    }
    fn validate_finite(&self) -> CoreResult<()> {
        self.0
            .iter()
            .all(|v| v.is_finite())
            .then_some(())
            .ok_or_else(|| CoreError::non_finite("CustomRiemannian2d"))
    }
}

impl MetricSpace for CustomRiemannian2d {
    fn distance(&self, i: usize, j: usize) -> f64 {
        let dx = self.0[2 * i] - self.0[2 * j];
        let dy = self.0[2 * i + 1] - self.0[2 * j + 1];
        dx.hypot(dy)
    }
}

impl RiemannianLayout for CustomRiemannian2d {
    fn tangent_dim(&self) -> usize {
        2
    }
    fn log_map_into(&self, i: usize, j: usize, out: &mut [f64]) -> CoreResult<()> {
        out[0] = self.0[2 * j] - self.0[2 * i];
        out[1] = self.0[2 * j + 1] - self.0[2 * i + 1];
        Ok(())
    }
    fn exp_map(&mut self, i: usize, delta: &[f64]) -> CoreResult<()> {
        self.0[2 * i] += delta[0];
        self.0[2 * i + 1] += delta[1];
        Ok(())
    }
    fn parallel_transport_into(&self, _: usize, _: &[f64], _: &mut [f64]) -> CoreResult<()> {
        Ok(())
    }
}

impl DefaultTsNetBackend for CustomRiemannian2d {
    type Backend = Exact;
    type StepKernels = RiemannianTsNetKernels;
}

struct Planar2dCustomBackend;

impl TsNetRepulsion<Layout2d<f64>> for Planar2dCustomBackend {
    type State = usize;

    fn validate(&self) -> CoreResult<()> {
        Ok(())
    }

    fn init_state(
        &self,
        _num_nodes: usize,
        _: f64,
        _: bool,
        _: bool,
        _: EntropyKernel,
    ) -> CoreResult<Self::State> {
        Ok(0)
    }

    fn supports_entropy_kernel(&self, _: EntropyKernel) -> bool {
        true
    }

    fn evaluate_repulsion(
        &self,
        state: &mut Self::State,
        _: &Layout2d<f64>,
        _: FieldRepulsionKernel,
        _: EntropyKernel,
        _: f64,
        compute_entropy: bool,
        mut rep_out: ForceBufferMut<'_>,
        mut ent_out: ForceBufferMut<'_>,
    ) -> CoreResult<()> {
        assert!(matches!(rep_out, ForceBufferMut::Soa2d { .. }));
        rep_out.zero_fill();
        if compute_entropy {
            assert!(matches!(ent_out, ForceBufferMut::Soa2d { .. }));
            ent_out.zero_fill();
        }
        *state += 1;
        Ok(())
    }
}

struct Planar2dCustomKernels;

impl TsNetStepKernels<Layout2d<f64>> for Planar2dCustomKernels {
    type State = (usize, bool);

    fn validate(&self) -> CoreResult<()> {
        Ok(())
    }

    fn init_state(&self, _: usize, _: &TsNetKernelInit<'_>) -> CoreResult<Self::State> {
        Ok((0, false))
    }

    fn compute_attraction(
        &self,
        state: &mut Self::State,
        _: &Layout2d<f64>,
        params: &TsNetAttractionParams<'_>,
        mut attr_out: ForceBufferMut<'_>,
    ) -> CoreResult<()> {
        if matches!(
            params.graph(),
            TsNetAttractionGraph::UndirectedFactorized12Hop { .. }
        ) {
            state.1 = true;
        }
        assert!(matches!(attr_out, ForceBufferMut::Soa2d { .. }));
        attr_out.zero_fill();
        Ok(())
    }

    fn compute_metric_anchor(
        &self,
        _: &mut Self::State,
        _: &Layout2d<f64>,
        _: &TsNetMetricAnchorParams<'_>,
        mut met_out: ForceBufferMut<'_>,
    ) -> CoreResult<()> {
        met_out.zero_fill();
        Ok(())
    }

    fn apply_update(
        &self,
        state: &mut Self::State,
        _: &mut Layout2d<f64>,
        vel: ForceBufferMut<'_>,
        gains: ForceBufferMut<'_>,
        params: &TsNetUpdateParams<'_>,
    ) -> CoreResult<()> {
        assert!(matches!(vel, ForceBufferMut::Soa2d { .. }));
        assert!(matches!(gains, ForceBufferMut::Soa2d { .. }));
        assert!(matches!(params.attr_forces, ForceBufferRef::Soa2d { .. }));
        assert!(matches!(params.rep_forces, ForceBufferRef::Soa2d { .. }));
        assert!(params.adaptive_gains());
        state.0 += 1;
        Ok(())
    }
}

#[test]
fn test_adaptive_gains_all_five_spaces_and_soa_custom_kernels() {
    let grid = make_grid_graph(3, 3);
    let n = grid.num_nodes();
    let cfg = TsNetConfig::l_tsnet().with_stages(vec![
        TsNetStage::new()
            .with_iterations(4)
            .with_exaggeration(12.0)
            .with_lambda_c(0.1)
            .with_momentum(Some(0.5)),
        TsNetStage::new()
            .with_iterations(4)
            .with_lambda_c(0.01)
            .with_lambda_r(0.6)
            .with_momentum(Some(0.8)),
    ]);

    let (k, perp) = l_tsnet_knn_params(n).unwrap();
    let mut l2 = seeded_layout::<f64>(n, 0.5, 31);
    TsNetSolver::<Layout2d<f64>, Exact>::l_tsnet(&grid, k, perp, cfg.clone())
        .unwrap()
        .run(&mut l2)
        .unwrap();
    let mut l3 = Layout3d::<f64>::init(n, 31, 0.5).unwrap();
    TsNetSolver::<Layout3d<f64>, Exact>::l_tsnet(&grid, k, perp, cfg.clone())
        .unwrap()
        .run(&mut l3)
        .unwrap();
    let mut lnd = LayoutNd::<f64>::init(n, 3, 31, 0.5).unwrap();
    TsNetSolver::<LayoutNd<f64>, Exact>::l_tsnet(&grid, k, perp, cfg.clone())
        .unwrap()
        .run(&mut lnd)
        .unwrap();
    let mut lm =
        ManifoldLayout2d::<f64>::init(ManifoldKind::HyperbolicPoincare, n, 31, 0.3).unwrap();
    TsNetSolver::<ManifoldLayout2d<f64>, Exact>::l_tsnet(&grid, k, perp, cfg.clone())
        .unwrap()
        .run(&mut lm)
        .unwrap();
    let mut lr = CustomRiemannian2d::new(n, 0.5);
    TsNetSolver::<CustomRiemannian2d, Exact>::l_tsnet(&grid, k, perp, cfg.clone())
        .unwrap()
        .run(&mut lr)
        .unwrap();
    assert!(l2.is_all_finite() && l3.is_all_finite() && lnd.is_all_finite());
    assert!(LayoutStorage::validate_finite(&lm).is_ok());
    assert!(lr.validate_finite().is_ok());

    let mut s_soa =
        TsNetSolver::<Layout2d<f64>, Planar2dCustomBackend, Planar2dCustomKernels>::rn_tsnet_with_backend_and_kernels(
            &grid,
            cfg,
            Planar2dCustomBackend,
            Planar2dCustomKernels,
        )
        .unwrap();
    let mut l_soa = seeded_layout::<f64>(n, 0.5, 31);
    assert_eq!(s_soa.run(&mut l_soa).unwrap(), SolverStatus::Completed);
    assert_eq!(s_soa.backend_state, 8);
    assert_eq!(s_soa.kernel_state.0, 8);
    assert!(s_soa.kernel_state.1);
}
