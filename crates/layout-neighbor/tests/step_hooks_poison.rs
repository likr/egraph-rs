use egraph_core::{
    CoreError, CoreResult, CsrGraph, IterativeSolver, Layout2d, Layout3d, LayoutNd, LayoutStorage,
    ManifoldKind, ManifoldLayout2d, MetricSpace, RiemannianLayout, SolverStatus,
};
use egraph_layout_neighbor::{
    DefaultTsNetBackend, Exact, FieldRepulsionKernel, IbUmapAttractionParams, IbUmapConfig,
    IbUmapRepulsion, IbUmapSolver, IbUmapUpdateParams, TFdpAttractionParams, TFdpConfig,
    TFdpRepulsion, TFdpSolver, TFdpUpdateParams, TsNetAttractionParams, TsNetConfig,
    TsNetRepulsion, TsNetSolver, TsNetStage, TsNetUpdateParams,
};
use egraph_neighborhood::graph_12hop_row_normalized_probabilities;

fn make_grid(rows: usize, cols: usize) -> CsrGraph<()> {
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

#[derive(Debug, Clone)]
struct FlatRiemannian2d(Vec<[f64; 2]>);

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
}

#[derive(Debug, Clone, Copy)]
enum PoisonMode {
    AttrNaN,
    UpdateLayoutNaN,
    UpdateVelNaN,
}

#[derive(Debug, Clone, Copy)]
struct PoisonBackend(PoisonMode);

#[derive(Debug)]
struct Wrap<S>(S);

impl TFdpRepulsion<Layout2d<f64>> for PoisonBackend {
    type State = Wrap<<Exact as TFdpRepulsion<Layout2d<f64>>>::State>;
    fn validate_config(&self) -> CoreResult<()> {
        Ok(())
    }
    fn init_state(&self, n: usize) -> CoreResult<Self::State> {
        Ok(Wrap(<Exact as TFdpRepulsion<Layout2d<f64>>>::init_state(
            &Exact::default(),
            n,
        )?))
    }
    fn compute_repulsion(
        &self,
        s: &mut Self::State,
        l: &Layout2d<f64>,
        g: f64,
        rep: &mut [f64],
    ) -> CoreResult<()> {
        TFdpRepulsion::compute_repulsion(&Exact::default(), &mut s.0, l, g, rep)
    }
    fn try_compute_attraction(
        &self,
        _s: &mut Self::State,
        _l: &Layout2d<f64>,
        _p: &TFdpAttractionParams<'_>,
        attr: &mut [f64],
    ) -> Option<CoreResult<()>> {
        matches!(self.0, PoisonMode::AttrNaN).then(|| {
            attr[0] = f64::NAN;
            Ok(())
        })
    }
    fn try_apply_update(
        &self,
        _s: &mut Self::State,
        l: &mut Layout2d<f64>,
        vel: &mut [f64],
        _p: &TFdpUpdateParams<'_>,
    ) -> Option<CoreResult<()>> {
        match self.0 {
            PoisonMode::UpdateLayoutNaN => {
                l.x_mut()[0] = f64::INFINITY;
                Some(Ok(()))
            }
            PoisonMode::UpdateVelNaN => {
                vel[0] = f64::NAN;
                Some(Ok(()))
            }
            PoisonMode::AttrNaN => None,
        }
    }
}

impl TFdpRepulsion<Layout3d<f64>> for PoisonBackend {
    type State = Wrap<<Exact as TFdpRepulsion<Layout3d<f64>>>::State>;
    fn validate_config(&self) -> CoreResult<()> {
        Ok(())
    }
    fn init_state(&self, n: usize) -> CoreResult<Self::State> {
        Ok(Wrap(<Exact as TFdpRepulsion<Layout3d<f64>>>::init_state(
            &Exact::default(),
            n,
        )?))
    }
    fn compute_repulsion(
        &self,
        s: &mut Self::State,
        l: &Layout3d<f64>,
        g: f64,
        rep: &mut [f64],
    ) -> CoreResult<()> {
        TFdpRepulsion::compute_repulsion(&Exact::default(), &mut s.0, l, g, rep)
    }
    fn try_apply_update(
        &self,
        _s: &mut Self::State,
        l: &mut Layout3d<f64>,
        vel: &mut [f64],
        _p: &TFdpUpdateParams<'_>,
    ) -> Option<CoreResult<()>> {
        match self.0 {
            PoisonMode::UpdateLayoutNaN => {
                l.z_mut()[0] = f64::NAN;
                Some(Ok(()))
            }
            PoisonMode::UpdateVelNaN => {
                vel[0] = f64::NEG_INFINITY;
                Some(Ok(()))
            }
            PoisonMode::AttrNaN => None,
        }
    }
}

impl IbUmapRepulsion<Layout2d<f64>> for PoisonBackend {
    type State = Wrap<<Exact as IbUmapRepulsion<Layout2d<f64>>>::State>;
    fn validate_config(&self) -> CoreResult<()> {
        Ok(())
    }
    fn init_state(&self, n: usize) -> CoreResult<Self::State> {
        Ok(Wrap(<Exact as IbUmapRepulsion<Layout2d<f64>>>::init_state(
            &Exact::default(),
            n,
        )?))
    }
    fn compute_repulsion(
        &self,
        s: &mut Self::State,
        l: &Layout2d<f64>,
        a: f64,
        b: f64,
        rg: f64,
        re: f64,
        rep: &mut [f64],
    ) -> CoreResult<()> {
        IbUmapRepulsion::compute_repulsion(&Exact::default(), &mut s.0, l, a, b, rg, re, rep)
    }
    fn try_compute_attraction(
        &self,
        _s: &mut Self::State,
        _l: &Layout2d<f64>,
        _p: &IbUmapAttractionParams<'_>,
        attr: &mut [f64],
    ) -> Option<CoreResult<()>> {
        matches!(self.0, PoisonMode::AttrNaN).then(|| {
            attr[0] = f64::NAN;
            Ok(())
        })
    }
    fn try_apply_update(
        &self,
        _s: &mut Self::State,
        l: &mut Layout2d<f64>,
        _p: &IbUmapUpdateParams<'_>,
    ) -> Option<CoreResult<()>> {
        matches!(self.0, PoisonMode::UpdateLayoutNaN).then(|| {
            l.y_mut()[0] = f64::NAN;
            Ok(())
        })
    }
}

macro_rules! impl_tsnet_poison {
    ($layout:ty, |$l:ident| $poison_layout:expr) => {
        impl TsNetRepulsion<$layout> for PoisonBackend {
            type State = Wrap<<Exact as TsNetRepulsion<$layout>>::State>;
            fn validate_config(&self) -> CoreResult<()> {
                Ok(())
            }
            fn init_state(&self, n: usize, er: f64, ae: bool, ie: bool) -> CoreResult<Self::State> {
                Ok(Wrap(<Exact as TsNetRepulsion<$layout>>::init_state(
                    &Exact::default(),
                    n,
                    er,
                    ae,
                    ie,
                )?))
            }
            fn supports_repulsion_kernel(&self, _: FieldRepulsionKernel) -> bool {
                true
            }
            fn compute_repulsion(
                &self,
                s: &mut Self::State,
                l: &$layout,
                er: f64,
                ce: bool,
                rep: &mut [f64],
                ent: &mut [f64],
            ) -> CoreResult<()> {
                TsNetRepulsion::compute_repulsion(&Exact::default(), &mut s.0, l, er, ce, rep, ent)
            }
            fn try_compute_attraction(
                &self,
                _s: &mut Self::State,
                _l: &$layout,
                _p: &TsNetAttractionParams<'_>,
                attr: &mut [f64],
            ) -> Option<CoreResult<()>> {
                matches!(self.0, PoisonMode::AttrNaN).then(|| {
                    attr[0] = f64::NAN;
                    Ok(())
                })
            }
            fn try_apply_update(
                &self,
                _s: &mut Self::State,
                $l: &mut $layout,
                vel: &mut [f64],
                _p: &TsNetUpdateParams<'_>,
            ) -> Option<CoreResult<()>> {
                match self.0 {
                    PoisonMode::UpdateLayoutNaN => Some($poison_layout),
                    PoisonMode::UpdateVelNaN => {
                        vel[0] = f64::INFINITY;
                        Some(Ok(()))
                    }
                    PoisonMode::AttrNaN => None,
                }
            }
        }
    };
}

impl_tsnet_poison!(Layout2d<f64>, |l| {
    l.x_mut()[0] = f64::NAN;
    Ok(())
});
impl_tsnet_poison!(Layout3d<f64>, |l| {
    l.z_mut()[0] = f64::NAN;
    Ok(())
});
impl_tsnet_poison!(LayoutNd<f64>, |l| {
    l.coords_mut()[0] = f64::NAN;
    Ok(())
});
impl_tsnet_poison!(ManifoldLayout2d<f64>, |l| {
    let mut v = [0.0, 0.0];
    l.exp_map_and_transport(0, &[f64::NAN, 0.0], &mut v)
});
impl_tsnet_poison!(FlatRiemannian2d, |l| {
    l.0[0][0] = f64::NAN;
    Ok(())
});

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
        let mut s = TFdpSolver::<Layout2d<f64>, PoisonBackend>::new_with_backend(
            &g,
            TFdpConfig::new().with_iterations(4).with_seed(5),
            PoisonBackend(poison),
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
        let mut s = TFdpSolver::<Layout3d<f64>, PoisonBackend>::new_with_backend(
            &g,
            TFdpConfig::new().with_iterations(4).with_seed(5),
            PoisonBackend(poison),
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
        let mut s = IbUmapSolver::<Layout2d<f64>, PoisonBackend>::from_fuzzy_set_ref_with_backend(
            &probs,
            None,
            IbUmapConfig::new().with_iterations(4).with_seed(5),
            PoisonBackend(poison),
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
                let mut s = TsNetSolver::<$ty, PoisonBackend>::from_probabilities_with_backend(
                    probs.clone(),
                    ts_cfg.clone(),
                    PoisonBackend(poison),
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
