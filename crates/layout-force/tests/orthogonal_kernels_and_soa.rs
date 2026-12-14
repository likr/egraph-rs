use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use egraph_core::{
    CoreError, CoreResult, ForceBufferMut, ForceBufferRef, Graph, IterativeSolver, Layout2d,
    Layout3d, LayoutNd, LayoutStorage, Scalar, SolverStatus,
};
use egraph_layout_force::{
    BarnesHut, BasicForceAtlas2Kernels, BasicYifanHuKernels, Exact, ForceAtlas2AttractionParams,
    ForceAtlas2Config, ForceAtlas2Solver, ForceAtlas2StepKernels, ForceAtlas2UpdateParams,
    ForceRepulsion, ForceRepulsionParams, YifanHuAttractionParams, YifanHuConfig,
    YifanHuLevelCoords, YifanHuLevelStepOutcome, YifanHuLevelStepParams, YifanHuRepulsion,
    YifanHuSolver, YifanHuStepKernels,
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
struct SoaProbeBackend {
    valid: bool,
    rep_calls: Arc<AtomicUsize>,
    saw_soa2d: Arc<AtomicBool>,
}

impl SoaProbeBackend {
    fn new(valid: bool) -> Self {
        Self {
            valid,
            rep_calls: Arc::new(AtomicUsize::new(0)),
            saw_soa2d: Arc::new(AtomicBool::new(false)),
        }
    }
}

#[derive(Debug, Clone)]
struct SoaProbeKernels {
    valid: bool,
    attr_calls: Arc<AtomicUsize>,
    update_calls: Arc<AtomicUsize>,
    saw_attr_soa2d: Arc<AtomicBool>,
    saw_update_soa2d: Arc<AtomicBool>,
}

impl SoaProbeKernels {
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

impl<L: LayoutStorage + ?Sized> ForceRepulsion<L> for SoaProbeBackend {
    type State = ();

    fn validate(&self) -> CoreResult<()> {
        if self.valid {
            Ok(())
        } else {
            Err(CoreError::invalid_input("invalid ForceRepulsion probe"))
        }
    }

    fn init_state(&self, _num_nodes: usize) -> CoreResult<Self::State> {
        Ok(())
    }

    fn accumulate_repulsion(
        &self,
        _state: &mut Self::State,
        _layout: &L,
        _params: &ForceRepulsionParams<'_>,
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

impl<L> ForceAtlas2StepKernels<L> for SoaProbeKernels
where
    L: LayoutStorage + ?Sized,
    BasicForceAtlas2Kernels: ForceAtlas2StepKernels<L>,
{
    type State = <BasicForceAtlas2Kernels as ForceAtlas2StepKernels<L>>::State;

    fn validate(&self) -> CoreResult<()> {
        if self.valid {
            Ok(())
        } else {
            Err(CoreError::invalid_input(
                "invalid ForceAtlas2StepKernels probe",
            ))
        }
    }

    fn init_state(&self, num_nodes: usize) -> CoreResult<Self::State> {
        <BasicForceAtlas2Kernels as ForceAtlas2StepKernels<L>>::init_state(
            &BasicForceAtlas2Kernels::new(),
            num_nodes,
        )
    }

    fn compute_attraction_and_gravity(
        &self,
        state: &mut Self::State,
        layout: &L,
        params: &ForceAtlas2AttractionParams<'_>,
        attr_out: ForceBufferMut<'_>,
    ) -> CoreResult<()> {
        self.attr_calls.fetch_add(1, Ordering::Relaxed);
        if matches!(attr_out, ForceBufferMut::Soa2d { .. }) {
            self.saw_attr_soa2d.store(true, Ordering::Relaxed);
        }
        BasicForceAtlas2Kernels::new()
            .compute_attraction_and_gravity(state, layout, params, attr_out)
    }

    fn apply_update(
        &self,
        state: &mut Self::State,
        layout: &mut L,
        swing_buf: &mut [f64],
        global_speed: &mut f64,
        params: &mut ForceAtlas2UpdateParams<'_>,
    ) -> CoreResult<()> {
        self.update_calls.fetch_add(1, Ordering::Relaxed);
        if matches!(params.forces, ForceBufferRef::Soa2d { .. })
            && matches!(params.prev_forces, ForceBufferMut::Soa2d { .. })
        {
            self.saw_update_soa2d.store(true, Ordering::Relaxed);
        }
        BasicForceAtlas2Kernels::new().apply_update(state, layout, swing_buf, global_speed, params)
    }
}

impl<L: LayoutStorage + ?Sized> YifanHuRepulsion<L> for SoaProbeBackend {
    type State = ();

    fn validate(&self) -> CoreResult<()> {
        if self.valid {
            Ok(())
        } else {
            Err(CoreError::invalid_input("invalid YifanHuRepulsion probe"))
        }
    }

    fn init_state(&self, _num_nodes: usize) -> CoreResult<Self::State> {
        Ok(())
    }

    fn accumulate_level_repulsion(
        &self,
        _state: &mut Self::State,
        _coords: &YifanHuLevelCoords<'_>,
        _eps_sq: f64,
        _rep_scale: f64,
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

impl<L: LayoutStorage + ?Sized> YifanHuStepKernels<L> for SoaProbeKernels {
    type State = <BasicYifanHuKernels as YifanHuStepKernels<L>>::State;

    fn validate(&self) -> CoreResult<()> {
        if self.valid {
            Ok(())
        } else {
            Err(CoreError::invalid_input("invalid YifanHuStepKernels probe"))
        }
    }

    fn init_state(&self, num_nodes: usize) -> CoreResult<Self::State> {
        <BasicYifanHuKernels as YifanHuStepKernels<L>>::init_state(
            &BasicYifanHuKernels::new(),
            num_nodes,
        )
    }

    fn compute_level_attraction(
        &self,
        state: &mut Self::State,
        params: &YifanHuAttractionParams<'_>,
        forces: ForceBufferMut<'_>,
    ) -> CoreResult<()> {
        self.attr_calls.fetch_add(1, Ordering::Relaxed);
        if matches!(forces, ForceBufferMut::Soa2d { .. }) {
            self.saw_attr_soa2d.store(true, Ordering::Relaxed);
        }
        <BasicYifanHuKernels as YifanHuStepKernels<L>>::compute_level_attraction(
            &BasicYifanHuKernels::new(),
            state,
            params,
            forces,
        )
    }

    fn apply_level_step(
        &self,
        state: &mut Self::State,
        active_coords: ForceBufferMut<'_>,
        prev_energy: &mut f64,
        level_progress: &mut usize,
        level_step_len: &mut f64,
        params: &YifanHuLevelStepParams<'_>,
    ) -> CoreResult<YifanHuLevelStepOutcome> {
        self.update_calls.fetch_add(1, Ordering::Relaxed);
        if matches!(active_coords, ForceBufferMut::Soa2d { .. })
            && matches!(params.forces, ForceBufferRef::Soa2d { .. })
        {
            self.saw_update_soa2d.store(true, Ordering::Relaxed);
        }
        <BasicYifanHuKernels as YifanHuStepKernels<L>>::apply_level_step(
            &BasicYifanHuKernels::new(),
            state,
            active_coords,
            prev_energy,
            level_progress,
            level_step_len,
            params,
        )
    }
}

#[test]
fn fa2_and_yifan_hu_custom_r_k_pluggability_soa2d_and_validate() {
    let g = grid_graph(3, 3);
    let n = g.num_nodes();
    let radii = vec![0.4; n];

    // 1-, 2-, and 3-type-argument source compatibility.
    let _s1 = ForceAtlas2Solver::<Layout2d<f64>>::new(&g, ForceAtlas2Config::new()).unwrap();
    let _s1_k = ForceAtlas2Solver::<Layout2d<f64>, BarnesHut, _>::with_kernels(
        &g,
        ForceAtlas2Config::new(),
        BasicForceAtlas2Kernels::new(),
    )
    .unwrap();
    let _s2 = ForceAtlas2Solver::<Layout2d<f64>, Exact>::with_node_radii(
        &g,
        ForceAtlas2Config::new(),
        &radii,
    )
    .unwrap();
    let _s3 = ForceAtlas2Solver::<Layout2d<f64>, Exact, BasicForceAtlas2Kernels>::with_node_radii_and_kernels(
        &g,
        ForceAtlas2Config::new(),
        &radii,
        BasicForceAtlas2Kernels::new(),
    )
    .unwrap();

    // Fail-fast validate(&self) rejection for both R and K.
    assert!(matches!(
        ForceAtlas2Solver::<Layout2d<f64>, _, _>::with_backend_and_kernels(
            &g,
            ForceAtlas2Config::new(),
            SoaProbeBackend::new(false),
            SoaProbeKernels::new(true),
        ),
        Err(CoreError::InvalidInput(_))
    ));
    assert!(matches!(
        ForceAtlas2Solver::<Layout2d<f64>, BarnesHut, _>::with_node_radii_and_kernels(
            &g,
            ForceAtlas2Config::new(),
            &radii,
            SoaProbeKernels::new(false),
        ),
        Err(CoreError::InvalidInput(_))
    ));
    assert!(matches!(
        YifanHuSolver::<Layout2d<f64>, _, _>::with_backend_and_kernels(
            &g,
            YifanHuConfig::new(),
            SoaProbeBackend::new(false),
            SoaProbeKernels::new(true),
        ),
        Err(CoreError::InvalidInput(_))
    ));
    assert!(matches!(
        YifanHuSolver::<Layout2d<f64>, BarnesHut, _>::with_kernels(
            &g,
            YifanHuConfig::new(),
            SoaProbeKernels::new(false),
        ),
        Err(CoreError::InvalidInput(_))
    ));

    // Soa2d zero-copy dispatch + step() == run() determinism.
    let backend = SoaProbeBackend::new(true);
    let kernels = SoaProbeKernels::new(true);
    let mut fa_run =
        ForceAtlas2Solver::<Layout2d<f64>, _, _>::with_node_radii_and_backend_and_kernels(
            &g,
            ForceAtlas2Config::new().with_iterations(6),
            &radii,
            backend.clone(),
            kernels.clone(),
        )
        .unwrap();
    let mut fa_step =
        ForceAtlas2Solver::<Layout2d<f64>, _, _>::with_node_radii_and_backend_and_kernels(
            &g,
            ForceAtlas2Config::new().with_iterations(6),
            &radii,
            SoaProbeBackend::new(true),
            SoaProbeKernels::new(true),
        )
        .unwrap();
    let _ = fa_run.kernels();

    let mut l_run = Layout2d::<f64>::init(n, 7, 1.0).unwrap();
    let mut l_step = l_run.clone();
    assert_eq!(fa_run.run(&mut l_run).unwrap(), SolverStatus::Completed);
    while !fa_step.status().is_finished() {
        fa_step.step(&mut l_step).unwrap();
    }
    assert_eq!(l_run.x(), l_step.x());
    assert_eq!(l_run.y(), l_step.y());
    assert_eq!(backend.rep_calls.load(Ordering::Relaxed), 6);
    assert_eq!(kernels.attr_calls.load(Ordering::Relaxed), 6);
    assert_eq!(kernels.update_calls.load(Ordering::Relaxed), 6);
    assert!(backend.saw_soa2d.load(Ordering::Relaxed));
    assert!(kernels.saw_attr_soa2d.load(Ordering::Relaxed));
    assert!(kernels.saw_update_soa2d.load(Ordering::Relaxed));

    let yh_backend = SoaProbeBackend::new(true);
    let yh_kernels = SoaProbeKernels::new(true);
    let mut yh_run = YifanHuSolver::<Layout2d<f64>, _, _>::with_backend_and_kernels(
        &g,
        YifanHuConfig::new().with_max_iterations_per_level(5),
        yh_backend.clone(),
        yh_kernels.clone(),
    )
    .unwrap();
    let mut yh_step = YifanHuSolver::<Layout2d<f64>, _, _>::with_backend_and_kernels(
        &g,
        YifanHuConfig::new().with_max_iterations_per_level(5),
        SoaProbeBackend::new(true),
        SoaProbeKernels::new(true),
    )
    .unwrap();
    let _ = yh_run.kernels();

    let mut ly_run = Layout2d::<f64>::init(n, 11, 1.0).unwrap();
    let mut ly_step = ly_run.clone();
    assert!(yh_run.run(&mut ly_run).unwrap().is_finished());
    while !yh_step.status().is_finished() {
        yh_step.step(&mut ly_step).unwrap();
    }
    assert_eq!(ly_run.x(), ly_step.x());
    assert_eq!(ly_run.y(), ly_step.y());
    assert!(yh_backend.saw_soa2d.load(Ordering::Relaxed));
    assert!(yh_kernels.saw_attr_soa2d.load(Ordering::Relaxed));
    assert!(yh_kernels.saw_update_soa2d.load(Ordering::Relaxed));
}

#[test]
fn fa2_and_yifan_hu_f64_f32_parity_and_3d_nd_step_run() {
    let g = grid_graph(3, 3);
    let n = g.num_nodes();

    let mut l64 = Layout2d::<f64>::init(n, 21, 1.0).unwrap();
    let mut l32 = Layout2d::<f32>::from_xy(
        l64.x().iter().map(|&v| v as f32).collect(),
        l64.y().iter().map(|&v| v as f32).collect(),
    )
    .unwrap();
    let cfg_fa = ForceAtlas2Config::new().with_iterations(10);
    let mut s64 = ForceAtlas2Solver::<Layout2d<f64>, BarnesHut>::new(&g, cfg_fa.clone()).unwrap();
    let mut s32 = ForceAtlas2Solver::<Layout2d<f32>, BarnesHut>::new(&g, cfg_fa).unwrap();
    s64.run(&mut l64).unwrap();
    s32.run(&mut l32).unwrap();
    for i in 0..n {
        assert!((l64.x()[i] - l32.x()[i].to_f64()).abs() < 1e-4);
        assert!((l64.y()[i] - l32.y()[i].to_f64()).abs() < 1e-4);
    }

    let mut l3_64 = Layout3d::<f64>::init(n, 22, 1.0).unwrap();
    let mut l3_32 = Layout3d::<f32>::init(n, 22, 1.0).unwrap();
    let cfg_yh = YifanHuConfig::new().with_max_iterations_per_level(6);
    let mut y3_64 = YifanHuSolver::<Layout3d<f64>, Exact>::new(&g, cfg_yh.clone()).unwrap();
    let mut y3_32 = YifanHuSolver::<Layout3d<f32>, Exact>::new(&g, cfg_yh).unwrap();
    y3_64.run(&mut l3_64).unwrap();
    y3_32.run(&mut l3_32).unwrap();
    assert!(l3_64.is_all_finite() && l3_32.is_all_finite());

    let mut lnd = LayoutNd::<f64>::init(n, 4, 23, 1.0).unwrap();
    let mut fnd =
        ForceAtlas2Solver::<LayoutNd<f64>>::new(&g, ForceAtlas2Config::new().with_iterations(4))
            .unwrap();
    assert_eq!(fnd.run(&mut lnd).unwrap(), SolverStatus::Completed);
    assert!(lnd.is_all_finite());
}
