use std::cell::Cell;
use std::rc::Rc;

use egraph_core::{
    CoreError, CoreResult, ForceBufferMut, ForceBufferRef, Graph, IterativeSolver, Layout2d,
    Layout3d, LayoutNd, LayoutStorage, ManifoldKind, ManifoldLayout2d, MetricSpace,
    RiemannianLayout, SolverStatus,
};
use egraph_layout_neighbor::{
    BasicIbUmapKernels, BasicTFdpKernels, BasicTsNetKernels, DefaultTsNetBackend, Exact,
    IbUmapAttractionParams, IbUmapConfig, IbUmapRepulsion, IbUmapSolver, IbUmapStepKernels,
    IbUmapUpdateParams, RiemannianTsNetKernels, TFdpAttractionParams, TFdpConfig, TFdpRepulsion,
    TFdpSolver, TFdpStepKernels, TFdpUpdateParams, TsNetAttractionParams, TsNetConfig,
    TsNetKernelInit, TsNetMetricAnchorParams, TsNetRepulsion, TsNetSolver, TsNetStage,
    TsNetStepKernels, TsNetUpdateParams,
};
use egraph_spatial_fft::{EntropyKernel, FieldRepulsionKernel};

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

#[derive(Debug, Clone, PartialEq)]
struct CustomManifoldSurface(Vec<[f64; 2]>);

impl LayoutStorage for CustomManifoldSurface {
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
            return Err(CoreError::non_finite("CustomManifoldSurface"));
        }
        Ok(())
    }
}

impl MetricSpace for CustomManifoldSurface {
    fn distance(&self, i: usize, j: usize) -> f64 {
        (self.0[j][0] - self.0[i][0]).hypot(self.0[j][1] - self.0[i][1])
    }
}

impl RiemannianLayout for CustomManifoldSurface {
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
    fn parallel_transport_into(&self, _: usize, _: &[f64], _: &mut [f64]) -> CoreResult<()> {
        Ok(())
    }
}

impl DefaultTsNetBackend for CustomManifoldSurface {
    type Backend = Exact;
    type StepKernels = RiemannianTsNetKernels;
}

#[derive(Debug, Clone, Default)]
struct SoaProbeCounts {
    rep_soa2d: Rc<Cell<usize>>,
    attr_soa2d: Rc<Cell<usize>>,
    update_soa2d: Rc<Cell<usize>>,
}

#[derive(Debug, Clone)]
struct SoaProbeRepulsion(SoaProbeCounts);

impl TsNetRepulsion<Layout2d<f64>> for SoaProbeRepulsion {
    type State = <Exact as TsNetRepulsion<Layout2d<f64>>>::State;
    fn validate(&self) -> CoreResult<()> {
        Ok(())
    }
    fn init_state(
        &self,
        n: usize,
        er: f64,
        ae: bool,
        ie: bool,
        ek: EntropyKernel,
    ) -> CoreResult<Self::State> {
        TsNetRepulsion::<Layout2d<f64>>::init_state(&Exact::default(), n, er, ae, ie, ek)
    }
    fn supports_repulsion_kernel(&self, _: FieldRepulsionKernel) -> bool {
        true
    }
    fn supports_entropy_kernel(&self, _: EntropyKernel) -> bool {
        true
    }
    fn evaluate_repulsion(
        &self,
        s: &mut Self::State,
        l: &Layout2d<f64>,
        k: FieldRepulsionKernel,
        ek: EntropyKernel,
        er: f64,
        ce: bool,
        mut rep_out: ForceBufferMut<'_>,
        mut ent_out: ForceBufferMut<'_>,
    ) -> CoreResult<()> {
        if matches!(rep_out, ForceBufferMut::Soa2d { .. })
            && (!ce || matches!(ent_out, ForceBufferMut::Soa2d { .. }))
        {
            self.0.rep_soa2d.set(self.0.rep_soa2d.get() + 1);
        }
        Exact::default().evaluate_repulsion(
            s,
            l,
            k,
            ek,
            er,
            ce,
            rep_out.reborrow(),
            ent_out.reborrow(),
        )
    }
}

impl IbUmapRepulsion<Layout2d<f64>> for SoaProbeRepulsion {
    type State = <Exact as IbUmapRepulsion<Layout2d<f64>>>::State;
    fn validate(&self) -> CoreResult<()> {
        Ok(())
    }
    fn init_state(&self, n: usize) -> CoreResult<Self::State> {
        IbUmapRepulsion::<Layout2d<f64>>::init_state(&Exact::default(), n)
    }
    fn compute_repulsion(
        &self,
        s: &mut Self::State,
        l: &Layout2d<f64>,
        a: f64,
        b: f64,
        ck: f64,
        eps: f64,
        rep_out: ForceBufferMut<'_>,
    ) -> CoreResult<()> {
        if matches!(rep_out, ForceBufferMut::Soa2d { .. }) {
            self.0.rep_soa2d.set(self.0.rep_soa2d.get() + 1);
        }
        IbUmapRepulsion::compute_repulsion(&Exact::default(), s, l, a, b, ck, eps, rep_out)
    }
}

impl TFdpRepulsion<Layout2d<f64>> for SoaProbeRepulsion {
    type State = <Exact as TFdpRepulsion<Layout2d<f64>>>::State;
    fn validate(&self) -> CoreResult<()> {
        Ok(())
    }
    fn init_state(&self, n: usize) -> CoreResult<Self::State> {
        TFdpRepulsion::<Layout2d<f64>>::init_state(&Exact::default(), n)
    }
    fn compute_repulsion(
        &self,
        s: &mut Self::State,
        l: &Layout2d<f64>,
        gamma: f64,
        rep_out: ForceBufferMut<'_>,
    ) -> CoreResult<()> {
        if matches!(rep_out, ForceBufferMut::Soa2d { .. }) {
            self.0.rep_soa2d.set(self.0.rep_soa2d.get() + 1);
        }
        TFdpRepulsion::compute_repulsion(&Exact::default(), s, l, gamma, rep_out)
    }
}

#[derive(Debug, Clone)]
struct SoaProbeKernels(SoaProbeCounts);

impl TsNetStepKernels<Layout2d<f64>> for SoaProbeKernels {
    type State = <BasicTsNetKernels as TsNetStepKernels<Layout2d<f64>>>::State;
    fn validate(&self) -> CoreResult<()> {
        Ok(())
    }
    fn init_state(&self, n: usize, p: &TsNetKernelInit<'_>) -> CoreResult<Self::State> {
        <BasicTsNetKernels as TsNetStepKernels<Layout2d<f64>>>::init_state(
            &BasicTsNetKernels::new(),
            n,
            p,
        )
    }
    fn compute_attraction(
        &self,
        s: &mut Self::State,
        l: &Layout2d<f64>,
        p: &TsNetAttractionParams<'_>,
        attr_out: ForceBufferMut<'_>,
    ) -> CoreResult<()> {
        if matches!(attr_out, ForceBufferMut::Soa2d { .. }) {
            self.0.attr_soa2d.set(self.0.attr_soa2d.get() + 1);
        }
        BasicTsNetKernels::new().compute_attraction(s, l, p, attr_out)
    }
    fn compute_metric_anchor(
        &self,
        s: &mut Self::State,
        l: &Layout2d<f64>,
        p: &TsNetMetricAnchorParams<'_>,
        met_out: ForceBufferMut<'_>,
    ) -> CoreResult<()> {
        BasicTsNetKernels::new().compute_metric_anchor(s, l, p, met_out)
    }
    fn apply_update(
        &self,
        s: &mut Self::State,
        l: &mut Layout2d<f64>,
        vel: ForceBufferMut<'_>,
        gains: ForceBufferMut<'_>,
        p: &TsNetUpdateParams<'_>,
    ) -> CoreResult<()> {
        if matches!(vel, ForceBufferMut::Soa2d { .. })
            && matches!(gains, ForceBufferMut::Soa2d { .. })
            && matches!(p.attr_forces, ForceBufferRef::Soa2d { .. })
            && matches!(p.rep_forces, ForceBufferRef::Soa2d { .. })
        {
            self.0.update_soa2d.set(self.0.update_soa2d.get() + 1);
        }
        BasicTsNetKernels::new().apply_update(s, l, vel, gains, p)
    }
}

impl IbUmapStepKernels<Layout2d<f64>> for SoaProbeKernels {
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
        attr_out: ForceBufferMut<'_>,
    ) -> CoreResult<()> {
        if matches!(attr_out, ForceBufferMut::Soa2d { .. }) {
            self.0.attr_soa2d.set(self.0.attr_soa2d.get() + 1);
        }
        BasicIbUmapKernels::new().compute_attraction(s, l, p, attr_out)
    }
    fn apply_update(
        &self,
        s: &mut Self::State,
        l: &mut Layout2d<f64>,
        p: &IbUmapUpdateParams<'_>,
    ) -> CoreResult<()> {
        if matches!(p.attr_forces, ForceBufferRef::Soa2d { .. })
            && matches!(p.rep_forces, ForceBufferRef::Soa2d { .. })
        {
            self.0.update_soa2d.set(self.0.update_soa2d.get() + 1);
        }
        BasicIbUmapKernels::new().apply_update(s, l, p)
    }
}

impl TFdpStepKernels<Layout2d<f64>> for SoaProbeKernels {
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
        attr_out: ForceBufferMut<'_>,
    ) -> CoreResult<()> {
        if matches!(attr_out, ForceBufferMut::Soa2d { .. }) {
            self.0.attr_soa2d.set(self.0.attr_soa2d.get() + 1);
        }
        BasicTFdpKernels::new().compute_attraction(s, l, p, attr_out)
    }
    fn apply_update(
        &self,
        s: &mut Self::State,
        l: &mut Layout2d<f64>,
        vel: ForceBufferMut<'_>,
        p: &TFdpUpdateParams<'_>,
    ) -> CoreResult<()> {
        if matches!(vel, ForceBufferMut::Soa2d { .. })
            && matches!(p.attr_forces, ForceBufferRef::Soa2d { .. })
            && matches!(p.rep_forces, ForceBufferRef::Soa2d { .. })
        {
            self.0.update_soa2d.set(self.0.update_soa2d.get() + 1);
        }
        BasicTFdpKernels::new().apply_update(s, l, vel, p)
    }
}

#[test]
fn native_soa2d_zero_copy_and_orthogonal_pluggability_across_all_solvers() -> CoreResult<()> {
    let g = make_grid(4, 4);
    let n = g.num_nodes();

    // 1) TsNetSolver 2D SoA2d probe + Exact parity
    {
        let counts = SoaProbeCounts::default();
        let cfg = TsNetConfig::rn_tsnet(n).with_stages(vec![
            TsNetStage::new()
                .with_iterations(4)
                .with_exaggeration(2.0)
                .with_lambda_r(0.5),
        ]);
        let mut s_ref = TsNetSolver::<Layout2d<f64>, Exact>::rn_tsnet(&g, cfg.clone())?;
        let mut s_probe = TsNetSolver::<Layout2d<f64>, SoaProbeRepulsion, SoaProbeKernels>::rn_tsnet_with_backend_and_kernels(
            &g,
            cfg,
            SoaProbeRepulsion(counts.clone()),
            SoaProbeKernels(counts.clone()),
        )?;
        let mut l_ref = Layout2d::<f64>::init(n, 7, 1.0)?;
        let mut l_probe = l_ref.clone();
        assert_eq!(s_ref.run(&mut l_ref)?, SolverStatus::Completed);
        assert_eq!(s_probe.run(&mut l_probe)?, SolverStatus::Completed);
        assert_eq!(counts.rep_soa2d.get(), 4);
        assert_eq!(counts.attr_soa2d.get(), 4);
        assert_eq!(counts.update_soa2d.get(), 4);
        assert_eq!(l_ref, l_probe);
    }

    // 2) IbUmapSolver 2D SoA2d probe + Exact parity
    {
        let counts = SoaProbeCounts::default();
        let cfg = IbUmapConfig::new().with_iterations(4).with_seed(11);
        let mut s_ref = IbUmapSolver::<Layout2d<f64>, Exact>::new_with_backend(
            &g,
            cfg.clone(),
            Exact::default(),
        )?;
        let mut s_probe =
            IbUmapSolver::<Layout2d<f64>, SoaProbeRepulsion, SoaProbeKernels>::new_with_backend_and_kernels(
                &g,
                cfg,
                SoaProbeRepulsion(counts.clone()),
                SoaProbeKernels(counts.clone()),
            )?;
        let mut l_ref = Layout2d::<f64>::init(n, 7, 1.0)?;
        let mut l_probe = l_ref.clone();
        assert_eq!(s_ref.run(&mut l_ref)?, SolverStatus::Completed);
        assert_eq!(s_probe.run(&mut l_probe)?, SolverStatus::Completed);
        assert_eq!(counts.rep_soa2d.get(), 4);
        assert_eq!(counts.attr_soa2d.get(), 4);
        assert_eq!(counts.update_soa2d.get(), 4);
        assert_eq!(l_ref, l_probe);
    }

    // 3) TFdpSolver 2D SoA2d probe + Exact parity
    {
        let counts = SoaProbeCounts::default();
        let cfg = TFdpConfig::new().with_iterations(4).with_seed(13);
        let mut s_ref = TFdpSolver::<Layout2d<f64>, Exact>::new_with_backend(
            &g,
            cfg.clone(),
            Exact::default(),
        )?;
        let mut s_probe =
            TFdpSolver::<Layout2d<f64>, SoaProbeRepulsion, SoaProbeKernels>::new_with_backend_and_kernels(
                &g,
                cfg,
                SoaProbeRepulsion(counts.clone()),
                SoaProbeKernels(counts.clone()),
            )?;
        let mut l_ref = Layout2d::<f64>::init(n, 7, 1.0)?;
        let mut l_probe = l_ref.clone();
        assert_eq!(s_ref.run(&mut l_ref)?, SolverStatus::Completed);
        assert_eq!(s_probe.run(&mut l_probe)?, SolverStatus::Completed);
        assert_eq!(counts.rep_soa2d.get(), 4);
        assert_eq!(counts.attr_soa2d.get(), 4);
        assert_eq!(counts.update_soa2d.get(), 4);
        assert_eq!(l_ref, l_probe);
    }

    // 4) Non-2D spaces + external RiemannianLayout with RiemannianTsNetKernels
    {
        let cfg = TsNetConfig::rn_tsnet(n).with_stages(vec![
            TsNetStage::new().with_iterations(3).with_lambda_c(0.0),
        ]);
        let mut s3 = TsNetSolver::<Layout3d<f64>, Exact, BasicTsNetKernels>::rn_tsnet_with_kernels(
            &g,
            cfg.clone(),
            BasicTsNetKernels::new(),
        )?;
        let mut l3 = Layout3d::<f64>::init(n, 5, 1.0)?;
        assert_eq!(s3.run(&mut l3)?, SolverStatus::Completed);

        let mut snd =
            TsNetSolver::<LayoutNd<f64>, Exact, BasicTsNetKernels>::rn_tsnet_with_kernels(
                &g,
                cfg.clone(),
                BasicTsNetKernels::new(),
            )?;
        let mut lnd = LayoutNd::<f64>::init(n, 4, 5, 1.0)?;
        assert_eq!(snd.run(&mut lnd)?, SolverStatus::Completed);

        let mut sm =
            TsNetSolver::<ManifoldLayout2d<f64>, Exact, BasicTsNetKernels>::rn_tsnet_with_kernels(
                &g,
                cfg.clone(),
                BasicTsNetKernels::new(),
            )?;
        let mut lm = ManifoldLayout2d::<f64>::init(ManifoldKind::Spherical, n, 5, 0.5)?;
        assert_eq!(sm.run(&mut lm)?, SolverStatus::Completed);

        let mut sr = TsNetSolver::<CustomManifoldSurface, Exact, RiemannianTsNetKernels>::rn_tsnet_with_kernels(
            &g,
            cfg,
            RiemannianTsNetKernels::new(),
        )?;
        let mut lr =
            CustomManifoldSurface((0..n).map(|i| [(i % 4) as f64, (i / 4) as f64]).collect());
        assert_eq!(sr.run(&mut lr)?, SolverStatus::Completed);
    }

    Ok(())
}
