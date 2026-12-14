#![cfg(feature = "baselines")]

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use egraph_core::{
    CoreError, CoreResult, DeterministicRng, ForceBufferMut, ForceBufferRef, Graph,
    IterativeSolver, Layout2d, LayoutStorage, RiemannianLayout, Scalar, SolverStatus,
};
use egraph_layout_force::{
    BarnesHut, BasicFrKernels, BasicLinLogKernels, Exact, FrAttractionParams, FrRepulsion,
    FrStepKernels, FruchtermanReingoldConfig, FruchtermanReingoldSolver, LinLogAttractionParams,
    LinLogConfig, LinLogRepulsionBackend, LinLogSolver, LinLogStepKernels, LinLogUpdateParams,
};

fn grid_graph(rows: usize, cols: usize) -> Graph<f64> {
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
    Graph::from_edges(n, &edges, None, false, false).unwrap()
}

#[derive(Debug, Clone)]
struct BaselineProbeBackend {
    valid: bool,
    rep_calls: Arc<AtomicUsize>,
    saw_soa2d: Arc<AtomicBool>,
}

impl BaselineProbeBackend {
    fn new(valid: bool) -> Self {
        Self {
            valid,
            rep_calls: Arc::new(AtomicUsize::new(0)),
            saw_soa2d: Arc::new(AtomicBool::new(false)),
        }
    }
}

#[derive(Debug, Clone)]
struct BaselineProbeKernels {
    valid: bool,
    attr_calls: Arc<AtomicUsize>,
    update_calls: Arc<AtomicUsize>,
    saw_attr_soa2d: Arc<AtomicBool>,
    saw_update_soa2d: Arc<AtomicBool>,
}

impl BaselineProbeKernels {
    fn new(valid: bool) -> Self {
        Self {
            valid,
            attr_calls: Arc::new(AtomicUsize::new(0)),
            update_calls: Arc::new(AtomicUsize::new(0)),
            saw_attr_soa2d: Arc::new(AtomicBool::new(false)),
            saw_update_soa2d: Arc::new(AtomicBool::new(false)),
        }
    }
}

impl<L: RiemannianLayout + ?Sized> FrRepulsion<L> for BaselineProbeBackend {
    type State = ();

    fn validate(&self) -> CoreResult<()> {
        if self.valid {
            Ok(())
        } else {
            Err(CoreError::invalid_input("invalid FrRepulsion probe"))
        }
    }

    fn init_state(&self, _num_nodes: usize) -> CoreResult<Self::State> {
        Ok(())
    }

    fn accumulate_repulsion(
        &self,
        _state: &mut Self::State,
        _layout: &L,
        _k: f64,
        _iter: usize,
        _rng: &mut DeterministicRng,
        disp: ForceBufferMut<'_>,
    ) -> CoreResult<()> {
        self.rep_calls.fetch_add(1, Ordering::Relaxed);
        if let ForceBufferMut::Soa2d { x, y } = disp {
            self.saw_soa2d.store(true, Ordering::Relaxed);
            for (xi, yi) in x.iter_mut().zip(y.iter_mut()) {
                *xi += 0.01;
                *yi -= 0.01;
            }
        }
        Ok(())
    }
}

impl<L: RiemannianLayout> FrStepKernels<L> for BaselineProbeKernels {
    type State = <BasicFrKernels as FrStepKernels<L>>::State;

    fn validate(&self) -> CoreResult<()> {
        if self.valid {
            Ok(())
        } else {
            Err(CoreError::invalid_input("invalid FrStepKernels probe"))
        }
    }

    fn init_state(&self, num_nodes: usize) -> CoreResult<Self::State> {
        <BasicFrKernels as FrStepKernels<L>>::init_state(&BasicFrKernels::new(), num_nodes)
    }

    fn compute_attraction_and_gravity(
        &self,
        state: &mut Self::State,
        layout: &L,
        params: &FrAttractionParams<'_>,
        disp: ForceBufferMut<'_>,
    ) -> CoreResult<()> {
        self.attr_calls.fetch_add(1, Ordering::Relaxed);
        if matches!(disp, ForceBufferMut::Soa2d { .. }) {
            self.saw_attr_soa2d.store(true, Ordering::Relaxed);
        }
        BasicFrKernels::new().compute_attraction_and_gravity(state, layout, params, disp)
    }

    fn apply_update(
        &self,
        state: &mut Self::State,
        layout: &mut L,
        disp: ForceBufferRef<'_>,
        temp: f64,
    ) -> CoreResult<()> {
        self.update_calls.fetch_add(1, Ordering::Relaxed);
        if matches!(disp, ForceBufferRef::Soa2d { .. }) {
            self.saw_update_soa2d.store(true, Ordering::Relaxed);
        }
        BasicFrKernels::new().apply_update(state, layout, disp, temp)
    }
}

impl<L: LayoutStorage + ?Sized> LinLogRepulsionBackend<L> for BaselineProbeBackend {
    type State = ();

    fn validate(&self) -> CoreResult<()> {
        if self.valid {
            Ok(())
        } else {
            Err(CoreError::invalid_input("invalid LinLogRepulsion probe"))
        }
    }

    fn init_state(&self, _num_nodes: usize) -> CoreResult<Self::State> {
        Ok(())
    }

    fn accumulate_repulsion(
        &self,
        _state: &mut Self::State,
        _layout: &L,
        _masses: &[f64],
        _repulsion_exponent: f64,
        _eps_sq: f64,
        forces: ForceBufferMut<'_>,
    ) -> CoreResult<()> {
        self.rep_calls.fetch_add(1, Ordering::Relaxed);
        if let ForceBufferMut::Soa2d { x, y } = forces {
            self.saw_soa2d.store(true, Ordering::Relaxed);
            for (xi, yi) in x.iter_mut().zip(y.iter_mut()) {
                *xi += 0.01;
                *yi -= 0.01;
            }
        }
        Ok(())
    }
}

impl<L> LinLogStepKernels<L> for BaselineProbeKernels
where
    L: LayoutStorage + ?Sized,
    BasicLinLogKernels: LinLogStepKernels<L>,
{
    type State = <BasicLinLogKernels as LinLogStepKernels<L>>::State;

    fn validate(&self) -> CoreResult<()> {
        if self.valid {
            Ok(())
        } else {
            Err(CoreError::invalid_input("invalid LinLogStepKernels probe"))
        }
    }

    fn init_state(&self, num_nodes: usize) -> CoreResult<Self::State> {
        <BasicLinLogKernels as LinLogStepKernels<L>>::init_state(
            &BasicLinLogKernels::new(),
            num_nodes,
        )
    }

    fn compute_attraction_and_gravity(
        &self,
        state: &mut Self::State,
        layout: &L,
        params: &LinLogAttractionParams<'_>,
        forces: ForceBufferMut<'_>,
        att_hess: &mut [f64],
    ) -> CoreResult<()> {
        self.attr_calls.fetch_add(1, Ordering::Relaxed);
        if matches!(forces, ForceBufferMut::Soa2d { .. }) {
            self.saw_attr_soa2d.store(true, Ordering::Relaxed);
        }
        BasicLinLogKernels::new()
            .compute_attraction_and_gravity(state, layout, params, forces, att_hess)
    }

    fn apply_update(
        &self,
        state: &mut Self::State,
        layout: &mut L,
        swing_buf: &mut [f64],
        global_speed: &mut f64,
        params: &mut LinLogUpdateParams<'_>,
    ) -> CoreResult<()> {
        self.update_calls.fetch_add(1, Ordering::Relaxed);
        if matches!(params.forces, ForceBufferRef::Soa2d { .. })
            && matches!(params.prev_forces, ForceBufferMut::Soa2d { .. })
        {
            self.saw_update_soa2d.store(true, Ordering::Relaxed);
        }
        BasicLinLogKernels::new().apply_update(state, layout, swing_buf, global_speed, params)
    }
}

#[test]
fn fr_and_linlog_custom_r_k_pluggability_soa2d_and_validate() {
    let g = grid_graph(3, 3);
    let n = g.num_nodes();

    let _fr1 =
        FruchtermanReingoldSolver::<Layout2d<f64>>::new(&g, FruchtermanReingoldConfig::new())
            .unwrap();
    let _fr2 = FruchtermanReingoldSolver::<Layout2d<f64>, Exact, _>::with_kernels(
        &g,
        FruchtermanReingoldConfig::new(),
        BasicFrKernels::new(),
    )
    .unwrap();
    let _ll1 = LinLogSolver::<Layout2d<f64>>::new(&g, LinLogConfig::new()).unwrap();
    let _ll2 = LinLogSolver::<Layout2d<f64>, BarnesHut, _>::with_kernels(
        &g,
        LinLogConfig::new(),
        BasicLinLogKernels::new(),
    )
    .unwrap();

    // validate(&self) fail-fast rejection on R and K.
    assert!(matches!(
        FruchtermanReingoldSolver::<Layout2d<f64>, _, _>::with_backend_and_kernels(
            &g,
            FruchtermanReingoldConfig::new(),
            BaselineProbeBackend::new(false),
            BaselineProbeKernels::new(true),
        ),
        Err(CoreError::InvalidInput(_))
    ));
    assert!(matches!(
        FruchtermanReingoldSolver::<Layout2d<f64>, Exact, _>::with_kernels(
            &g,
            FruchtermanReingoldConfig::new(),
            BaselineProbeKernels::new(false),
        ),
        Err(CoreError::InvalidInput(_))
    ));
    assert!(matches!(
        LinLogSolver::<Layout2d<f64>, _, _>::with_backend_and_kernels(
            &g,
            LinLogConfig::new(),
            BaselineProbeBackend::new(false),
            BaselineProbeKernels::new(true),
        ),
        Err(CoreError::InvalidInput(_))
    ));
    assert!(matches!(
        LinLogSolver::<Layout2d<f64>, BarnesHut, _>::with_kernels(
            &g,
            LinLogConfig::new(),
            BaselineProbeKernels::new(false),
        ),
        Err(CoreError::InvalidInput(_))
    ));

    // Soa2d zero-copy dispatch + step() == run() determinism for FR and LinLog.
    let fr_b = BaselineProbeBackend::new(true);
    let fr_k = BaselineProbeKernels::new(true);
    let mut fr_run = FruchtermanReingoldSolver::<Layout2d<f64>, _, _>::with_backend_and_kernels(
        &g,
        FruchtermanReingoldConfig::new().with_iterations(5),
        fr_b.clone(),
        fr_k.clone(),
    )
    .unwrap();
    let mut fr_step = FruchtermanReingoldSolver::<Layout2d<f64>, _, _>::with_backend_and_kernels(
        &g,
        FruchtermanReingoldConfig::new().with_iterations(5),
        BaselineProbeBackend::new(true),
        BaselineProbeKernels::new(true),
    )
    .unwrap();
    let _ = fr_run.kernels();

    let mut l_fr_run = Layout2d::<f64>::init(n, 3, 1.0).unwrap();
    let mut l_fr_step = l_fr_run.clone();
    assert_eq!(fr_run.run(&mut l_fr_run).unwrap(), SolverStatus::Completed);
    while !fr_step.status().is_finished() {
        fr_step.step(&mut l_fr_step).unwrap();
    }
    assert_eq!(l_fr_run.x(), l_fr_step.x());
    assert_eq!(l_fr_run.y(), l_fr_step.y());
    assert_eq!(fr_b.rep_calls.load(Ordering::Relaxed), 5);
    assert_eq!(fr_k.attr_calls.load(Ordering::Relaxed), 5);
    assert_eq!(fr_k.update_calls.load(Ordering::Relaxed), 5);
    assert!(fr_b.saw_soa2d.load(Ordering::Relaxed));
    assert!(fr_k.saw_attr_soa2d.load(Ordering::Relaxed));
    assert!(fr_k.saw_update_soa2d.load(Ordering::Relaxed));

    let ll_b = BaselineProbeBackend::new(true);
    let ll_k = BaselineProbeKernels::new(true);
    let mut ll_run = LinLogSolver::<Layout2d<f64>, _, _>::with_backend_and_kernels(
        &g,
        LinLogConfig::new().with_iterations(5),
        ll_b.clone(),
        ll_k.clone(),
    )
    .unwrap();
    let mut ll_step = LinLogSolver::<Layout2d<f64>, _, _>::with_backend_and_kernels(
        &g,
        LinLogConfig::new().with_iterations(5),
        BaselineProbeBackend::new(true),
        BaselineProbeKernels::new(true),
    )
    .unwrap();
    let _ = ll_run.kernels();

    let mut l_ll_run = Layout2d::<f64>::init(n, 5, 1.0).unwrap();
    let mut l_ll_step = l_ll_run.clone();
    assert_eq!(ll_run.run(&mut l_ll_run).unwrap(), SolverStatus::Completed);
    while !ll_step.status().is_finished() {
        ll_step.step(&mut l_ll_step).unwrap();
    }
    assert_eq!(l_ll_run.x(), l_ll_step.x());
    assert_eq!(l_ll_run.y(), l_ll_step.y());
    assert_eq!(ll_b.rep_calls.load(Ordering::Relaxed), 5);
    assert_eq!(ll_k.attr_calls.load(Ordering::Relaxed), 5);
    assert_eq!(ll_k.update_calls.load(Ordering::Relaxed), 5);
    assert!(ll_b.saw_soa2d.load(Ordering::Relaxed));
    assert!(ll_k.saw_attr_soa2d.load(Ordering::Relaxed));
    assert!(ll_k.saw_update_soa2d.load(Ordering::Relaxed));
}

#[test]
fn fr_and_linlog_f64_f32_parity() {
    let g = grid_graph(3, 3);
    let n = g.num_nodes();

    let mut fr64_l = Layout2d::<f64>::init(n, 31, 1.0).unwrap();
    let mut fr32_l = Layout2d::<f32>::from_xy(
        fr64_l.x().iter().map(|&v| v as f32).collect(),
        fr64_l.y().iter().map(|&v| v as f32).collect(),
    )
    .unwrap();
    let fr_cfg = FruchtermanReingoldConfig::new().with_iterations(8);
    let mut fr64 = FruchtermanReingoldSolver::<Layout2d<f64>>::new(&g, fr_cfg.clone()).unwrap();
    let mut fr32 = FruchtermanReingoldSolver::<Layout2d<f32>>::new(&g, fr_cfg).unwrap();
    fr64.run(&mut fr64_l).unwrap();
    fr32.run(&mut fr32_l).unwrap();
    for i in 0..n {
        assert!((fr64_l.x()[i] - fr32_l.x()[i].to_f64()).abs() < 1e-4);
        assert!((fr64_l.y()[i] - fr32_l.y()[i].to_f64()).abs() < 1e-4);
    }

    let mut ll64_l = Layout2d::<f64>::init(n, 32, 1.0).unwrap();
    let mut ll32_l = Layout2d::<f32>::from_xy(
        ll64_l.x().iter().map(|&v| v as f32).collect(),
        ll64_l.y().iter().map(|&v| v as f32).collect(),
    )
    .unwrap();
    let ll_cfg = LinLogConfig::new().with_iterations(8);
    let mut ll64 = LinLogSolver::<Layout2d<f64>>::new(&g, ll_cfg.clone()).unwrap();
    let mut ll32 = LinLogSolver::<Layout2d<f32>>::new(&g, ll_cfg).unwrap();
    ll64.run(&mut ll64_l).unwrap();
    ll32.run(&mut ll32_l).unwrap();
    for i in 0..n {
        assert!((ll64_l.x()[i] - ll32_l.x()[i].to_f64()).abs() < 1e-3);
        assert!((ll64_l.y()[i] - ll32_l.y()[i].to_f64()).abs() < 1e-3);
    }
}
