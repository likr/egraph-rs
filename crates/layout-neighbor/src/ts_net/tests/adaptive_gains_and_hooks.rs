use egraph_core::{
    CoreError, CoreResult, IterativeSolver, Layout2d, Layout3d, LayoutNd, LayoutStorage,
    ManifoldKind, ManifoldLayout2d, MetricSpace, RiemannianLayout, SolverStatus,
};
use egraph_spatial_fft::{EntropyKernel, FieldRepulsionKernel};

use crate::backends::Exact;

use super::super::{
    DefaultTsNetBackend, TsNetAttractionGraph, TsNetAttractionParams, TsNetConfig,
    TsNetForceLayout, TsNetRepulsion, TsNetRepulsion2dView, TsNetSolver, TsNetStage,
    TsNetUpdateParams, l_tsnet_knn_params,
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
}

#[derive(Default)]
pub(super) struct LegacyOnlyCustomBackend;

impl TsNetRepulsion<Layout2d<f64>> for LegacyOnlyCustomBackend {
    type State = ();
    fn validate_config(&self) -> CoreResult<()> {
        Ok(())
    }
    fn init_state(&self, _: usize, _: f64, _: bool, _: bool) -> CoreResult<()> {
        Ok(())
    }
    fn compute_repulsion(
        &self,
        _: &mut (),
        _: &Layout2d<f64>,
        _: f64,
        _: bool,
        rep: &mut [f64],
        ent: &mut [f64],
    ) -> CoreResult<()> {
        rep.fill(0.0);
        ent.fill(0.0);
        Ok(())
    }
    fn try_apply_update(
        &self,
        _: &mut (),
        _: &mut Layout2d<f64>,
        _: &mut [f64],
        _: &TsNetUpdateParams<'_>,
    ) -> Option<CoreResult<()>> {
        Some(Ok(()))
    }
}

struct Planar2dCustomBackend;

impl TsNetRepulsion<Layout2d<f64>> for Planar2dCustomBackend {
    type State = (usize, usize, bool, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>);

    fn validate_config(&self) -> CoreResult<()> {
        Ok(())
    }

    fn init_state(&self, num_nodes: usize, _: f64, _: bool, _: bool) -> CoreResult<Self::State> {
        Ok((
            0,
            0,
            false,
            vec![0.0; num_nodes],
            vec![0.0; num_nodes],
            vec![0.0; num_nodes],
            vec![0.0; num_nodes],
        ))
    }

    fn supports_entropy_kernel(&self, _: EntropyKernel) -> bool {
        true
    }

    fn compute_repulsion(
        &self,
        _: &mut Self::State,
        _: &Layout2d<f64>,
        _: f64,
        _: bool,
        rep: &mut [f64],
        ent: &mut [f64],
    ) -> CoreResult<()> {
        rep.fill(0.0);
        ent.fill(0.0);
        Ok(())
    }

    fn try_compute_repulsion_2d_soa<'a>(
        &self,
        state: &'a mut Self::State,
        layout: &Layout2d<f64>,
        _: FieldRepulsionKernel,
        _: EntropyKernel,
        _: f64,
        compute_entropy: bool,
    ) -> Option<CoreResult<TsNetRepulsion2dView<'a>>> {
        state.0 += 1;
        let n = layout.len();
        state.3.resize(n, 0.0);
        state.4.resize(n, 0.0);
        state.3.fill(0.0);
        state.4.fill(0.0);
        if compute_entropy {
            state.5.resize(n, 0.0);
            state.6.resize(n, 0.0);
            state.5.fill(0.0);
            state.6.fill(0.0);
            Some(Ok(TsNetRepulsion2dView::new(
                &state.3, &state.4, &state.5, &state.6,
            )))
        } else {
            Some(Ok(TsNetRepulsion2dView::new(&state.3, &state.4, &[], &[])))
        }
    }

    fn try_compute_attraction_2d_soa(
        &self,
        state: &mut Self::State,
        _: &Layout2d<f64>,
        params: &TsNetAttractionParams<'_>,
        attr_x: &mut [f64],
        attr_y: &mut [f64],
    ) -> Option<CoreResult<()>> {
        if matches!(
            params.graph(),
            TsNetAttractionGraph::UndirectedFactorized12Hop { .. }
        ) {
            state.2 = true;
        }
        attr_x.fill(0.0);
        attr_y.fill(0.0);
        Some(Ok(()))
    }

    fn try_apply_update_2d_soa(
        &self,
        state: &mut Self::State,
        _: &mut Layout2d<f64>,
        _: &mut [f64],
        _: &mut [f64],
        _: &mut [f64],
        _: &mut [f64],
        params: &TsNetUpdateParams<'_>,
    ) -> Option<CoreResult<()>> {
        assert!(matches!(params.forces(), TsNetForceLayout::Planar2d { .. }));
        assert!(params.adaptive_gains());
        state.1 += 1;
        Some(Ok(()))
    }
}

#[test]
fn test_adaptive_gains_all_five_spaces_and_soa_custom_hooks() {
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

    // Legacy custom backend without try_apply_update_with_gains fails fast on adaptive_gains=true.
    let mut s_legacy = TsNetSolver::<Layout2d<f64>, LegacyOnlyCustomBackend>::l_tsnet(
        &grid,
        k,
        perp,
        cfg.clone()
            .with_entropy_kernel(EntropyKernel::InverseDistanceLinear),
    )
    .unwrap();
    let mut l_leg = seeded_layout::<f64>(n, 0.5, 31);
    assert!(matches!(
        s_legacy.step(&mut l_leg),
        Err(CoreError::UnsupportedOperation(_))
    ));

    // Planar 2D SoA custom backend receives TsNetAttractionGraph::UndirectedFactorized12Hop and
    // TsNetForceLayout::Planar2d with adaptive_gains=true.
    let mut s_soa = TsNetSolver::<Layout2d<f64>, Planar2dCustomBackend>::rn_tsnet_with_backend(
        &grid,
        cfg,
        Planar2dCustomBackend,
    )
    .unwrap();
    let mut l_soa = seeded_layout::<f64>(n, 0.5, 31);
    assert_eq!(s_soa.run(&mut l_soa).unwrap(), SolverStatus::Completed);
    assert_eq!(s_soa.backend_state.0, 8);
    assert_eq!(s_soa.backend_state.1, 8);
    assert!(s_soa.backend_state.2);
}
