mod tsnet_poison;

use egraph_core::{
    CoreError, CoreResult, ForceBufferMut, Graph, IterativeSolver, Layout2d, Layout3d, LayoutNd,
    LayoutStorage, ManifoldKind, ManifoldLayout2d, MetricSpace, RiemannianLayout, SolverStatus,
};
use egraph_layout_neighbor::{
    BasicIbUmapKernels, BasicTFdpKernels, DefaultTsNetBackend, Exact, IbUmapAttractionParams,
    IbUmapConfig, IbUmapSolver, IbUmapStepKernels, IbUmapUpdateParams, RiemannianTsNetKernels,
    TFdpAttractionParams, TFdpConfig, TFdpSolver, TFdpStepKernels, TFdpUpdateParams, TsNetConfig,
    TsNetSolver, TsNetStage,
};
use egraph_neighborhood::graph_12hop_row_normalized_probabilities;

use tsnet_poison::PoisonRepulsion;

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

#[derive(Debug, Clone)]
pub(crate) struct FlatRiemannian2d(pub(crate) Vec<[f64; 2]>);

impl LayoutStorage for FlatRiemannian2d {
    type Scalar = f64;
    fn len(&self) -> usize {
        self.0.len()
    }
    fn validate_finite(&self) -> CoreResult<()> {
        if self
            .0
            .iter()
            .any(|p| !p[0].is_finite() || !p[1].is_finite())
        {
            return Err(CoreError::non_finite("FlatRiemannian2d"));
        }
        Ok(())
    }
}

impl MetricSpace for FlatRiemannian2d {
    fn distance(&self, i: usize, j: usize) -> f64 {
        (self.0[j][0] - self.0[i][0]).hypot(self.0[j][1] - self.0[i][1])
    }
}

impl RiemannianLayout for FlatRiemannian2d {
    fn tangent_dim(&self) -> usize {
        2
    }
    fn log_map_into(&self, i: usize, j: usize, out: &mut [f64]) -> CoreResult<()> {
        out[0] = self.0[j][0] - self.0[i][0];
        out[1] = self.0[j][1] - self.0[i][1];
        Ok(())
    }
    fn exp_map(&mut self, i: usize, delta: &[f64]) -> CoreResult<()> {
        self.0[i][0] += delta[0];
        self.0[i][1] += delta[1];
        Ok(())
    }
    fn parallel_transport_into(
        &self,
        _i: usize,
        _delta: &[f64],
        _vec: &mut [f64],
    ) -> CoreResult<()> {
        Ok(())
    }
}

impl DefaultTsNetBackend for FlatRiemannian2d {
    type Backend = Exact;
    type StepKernels = RiemannianTsNetKernels;
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum PoisonMode {
    AttrNaN,
    UpdateLayoutNaN,
    UpdateVelNaN,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct PoisonKernels(pub(crate) PoisonMode);

pub(crate) fn poison_first(buf: &mut ForceBufferMut<'_>, val: f64) {
    match buf {
        ForceBufferMut::Soa2d { x, .. } | ForceBufferMut::Soa3d { x, .. } => x[0] = val,
        ForceBufferMut::Interleaved { values, .. } => values[0] = val,
        _ => unreachable!(),
    }
}

impl TFdpStepKernels<Layout2d<f64>> for PoisonKernels {
    type State = <BasicTFdpKernels as TFdpStepKernels<Layout2d<f64>>>::State;
    fn validate(&self) -> CoreResult<()> {
        Ok(())
    }
    fn init_state(&self, n: usize) -> CoreResult<Self::State> {
        <BasicTFdpKernels as TFdpStepKernels<Layout2d<f64>>>::init_state(
            &BasicTFdpKernels::new(),
            n,
        )
    }
    fn compute_attraction(
        &self,
        s: &mut Self::State,
        l: &Layout2d<f64>,
        p: &TFdpAttractionParams<'_>,
        mut attr: ForceBufferMut<'_>,
    ) -> CoreResult<()> {
        <BasicTFdpKernels as TFdpStepKernels<Layout2d<f64>>>::compute_attraction(
            &BasicTFdpKernels::new(),
            s,
            l,
            p,
            attr.reborrow(),
        )?;
        if matches!(self.0, PoisonMode::AttrNaN) {
            poison_first(&mut attr, f64::NAN);
        }
        Ok(())
    }
    fn apply_update(
        &self,
        s: &mut Self::State,
        l: &mut Layout2d<f64>,
        mut vel: ForceBufferMut<'_>,
        p: &TFdpUpdateParams<'_>,
    ) -> CoreResult<()> {
        match self.0 {
            PoisonMode::UpdateLayoutNaN => {
                l.x_mut()[0] = f64::INFINITY;
                Ok(())
            }
            PoisonMode::UpdateVelNaN => {
                poison_first(&mut vel, f64::NAN);
                Ok(())
            }
            PoisonMode::AttrNaN => {
                <BasicTFdpKernels as TFdpStepKernels<Layout2d<f64>>>::apply_update(
                    &BasicTFdpKernels::new(),
                    s,
                    l,
                    vel,
                    p,
                )
            }
        }
    }
}

impl TFdpStepKernels<Layout3d<f64>> for PoisonKernels {
    type State = <BasicTFdpKernels as TFdpStepKernels<Layout3d<f64>>>::State;
    fn validate(&self) -> CoreResult<()> {
        Ok(())
    }
    fn init_state(&self, n: usize) -> CoreResult<Self::State> {
        <BasicTFdpKernels as TFdpStepKernels<Layout3d<f64>>>::init_state(
            &BasicTFdpKernels::new(),
            n,
        )
    }
    fn compute_attraction(
        &self,
        s: &mut Self::State,
        l: &Layout3d<f64>,
        p: &TFdpAttractionParams<'_>,
        attr: ForceBufferMut<'_>,
    ) -> CoreResult<()> {
        <BasicTFdpKernels as TFdpStepKernels<Layout3d<f64>>>::compute_attraction(
            &BasicTFdpKernels::new(),
            s,
            l,
            p,
            attr,
        )
    }
    fn apply_update(
        &self,
        s: &mut Self::State,
        l: &mut Layout3d<f64>,
        mut vel: ForceBufferMut<'_>,
        p: &TFdpUpdateParams<'_>,
    ) -> CoreResult<()> {
        match self.0 {
            PoisonMode::UpdateLayoutNaN => {
                l.z_mut()[0] = f64::NAN;
                Ok(())
            }
            PoisonMode::UpdateVelNaN => {
                poison_first(&mut vel, f64::NEG_INFINITY);
                Ok(())
            }
            PoisonMode::AttrNaN => {
                <BasicTFdpKernels as TFdpStepKernels<Layout3d<f64>>>::apply_update(
                    &BasicTFdpKernels::new(),
                    s,
                    l,
                    vel,
                    p,
                )
            }
        }
    }
}

impl IbUmapStepKernels<Layout2d<f64>> for PoisonKernels {
    type State = <BasicIbUmapKernels as IbUmapStepKernels<Layout2d<f64>>>::State;
    fn validate(&self) -> CoreResult<()> {
        Ok(())
    }
    fn init_state(&self, n: usize) -> CoreResult<Self::State> {
        <BasicIbUmapKernels as IbUmapStepKernels<Layout2d<f64>>>::init_state(
            &BasicIbUmapKernels::new(),
            n,
        )
    }
    fn compute_attraction(
        &self,
        s: &mut Self::State,
        l: &Layout2d<f64>,
        p: &IbUmapAttractionParams<'_>,
        mut attr: ForceBufferMut<'_>,
    ) -> CoreResult<()> {
        <BasicIbUmapKernels as IbUmapStepKernels<Layout2d<f64>>>::compute_attraction(
            &BasicIbUmapKernels::new(),
            s,
            l,
            p,
            attr.reborrow(),
        )?;
        if matches!(self.0, PoisonMode::AttrNaN) {
            poison_first(&mut attr, f64::NAN);
        }
        Ok(())
    }
    fn apply_update(
        &self,
        s: &mut Self::State,
        l: &mut Layout2d<f64>,
        p: &IbUmapUpdateParams<'_>,
    ) -> CoreResult<()> {
        if matches!(self.0, PoisonMode::UpdateLayoutNaN) {
            l.y_mut()[0] = f64::NAN;
            Ok(())
        } else {
            <BasicIbUmapKernels as IbUmapStepKernels<Layout2d<f64>>>::apply_update(
                &BasicIbUmapKernels::new(),
                s,
                l,
                p,
            )
        }
    }
}

#[test]
fn hooks_poisoning_nonfinite_outputs_fail_fast_across_all_solvers() -> CoreResult<()> {
    let g = make_grid(3, 3);
    let n = g.num_nodes();
    let probs = graph_12hop_row_normalized_probabilities(&g, 0.25, Some(16), 42)?;

    for poison in [
        PoisonMode::AttrNaN,
        PoisonMode::UpdateLayoutNaN,
        PoisonMode::UpdateVelNaN,
    ] {
        let mut s = TFdpSolver::<Layout2d<f64>, Exact, PoisonKernels>::new_with_kernels(
            &g,
            TFdpConfig::new().with_iterations(4).with_seed(5),
            PoisonKernels(poison),
        )?;
        let mut l0 = Layout2d::<f64>::zeros(n);
        assert!(matches!(
            s.step(&mut l0),
            Err(CoreError::NonFiniteValue { .. })
        ));
        assert_eq!(s.status(), SolverStatus::Failed);
        assert!(l0.x().iter().all(|&v| v == 0.0) && l0.y().iter().all(|&v| v == 0.0));
    }

    for poison in [PoisonMode::UpdateLayoutNaN, PoisonMode::UpdateVelNaN] {
        let mut s = TFdpSolver::<Layout3d<f64>, Exact, PoisonKernels>::new_with_kernels(
            &g,
            TFdpConfig::new().with_iterations(4).with_seed(5),
            PoisonKernels(poison),
        )?;
        let mut l0 = Layout3d::<f64>::zeros(n);
        assert!(matches!(
            s.step(&mut l0),
            Err(CoreError::NonFiniteValue { .. })
        ));
        assert_eq!(s.status(), SolverStatus::Failed);
        assert!(l0.z().iter().all(|&v| v == 0.0));
    }

    for poison in [PoisonMode::AttrNaN, PoisonMode::UpdateLayoutNaN] {
        let mut s =
            IbUmapSolver::<Layout2d<f64>, Exact, PoisonKernels>::from_fuzzy_set_ref_with_backend_and_kernels(
                &probs,
                None,
                IbUmapConfig::new().with_iterations(4).with_seed(5),
                Exact::default(),
                PoisonKernels(poison),
            )?;
        let mut l0 = Layout2d::<f64>::zeros(n);
        assert!(matches!(
            s.step(&mut l0),
            Err(CoreError::NonFiniteValue { .. })
        ));
        assert_eq!(s.status(), SolverStatus::Failed);
        assert!(l0.x().iter().all(|&v| v == 0.0) && l0.y().iter().all(|&v| v == 0.0));
    }

    let ts_cfg = TsNetConfig::pure_2hop().with_stages(vec![
        TsNetStage::new().with_iterations(4).with_lambda_c(0.0),
    ]);
    for poison in [
        PoisonMode::AttrNaN,
        PoisonMode::UpdateLayoutNaN,
        PoisonMode::UpdateVelNaN,
    ] {
        macro_rules! check_tsnet {
            ($ty:ty, $init:expr) => {{
                let mut s = TsNetSolver::<$ty, PoisonRepulsion, PoisonKernels>::from_probabilities_with_backend_and_kernels(
                    probs.clone(),
                    ts_cfg.clone(),
                    PoisonRepulsion(poison),
                    PoisonKernels(poison),
                )?;
                let mut l = $init;
                assert!(matches!(
                    s.step(&mut l),
                    Err(CoreError::NonFiniteValue { .. })
                ));
                assert_eq!(s.status(), SolverStatus::Failed);
            }};
        }
        check_tsnet!(Layout2d<f64>, Layout2d::<f64>::init(n, 3, 1.0)?);
        check_tsnet!(Layout3d<f64>, Layout3d::<f64>::init(n, 3, 1.0)?);
        check_tsnet!(LayoutNd<f64>, LayoutNd::<f64>::init(n, 4, 3, 1.0)?);
        check_tsnet!(
            ManifoldLayout2d<f64>,
            ManifoldLayout2d::<f64>::init(ManifoldKind::Spherical, n, 3, 1.0)?
        );
        check_tsnet!(
            FlatRiemannian2d,
            FlatRiemannian2d((0..n).map(|i| [(i % 3) as f64, (i / 3) as f64]).collect())
        );
    }
    Ok(())
}
