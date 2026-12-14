//! Integration tests verifying repulsion traits allow non-`Clone` workspace state
//! and solvers conditionally implement `Clone` when their backend does.

use egraph_core::{CoreResult, ForceBufferMut, Graph, IterativeSolver, Layout2d, SolverStatus};
use egraph_layout_neighbor::{
    Exact, IbUmapConfig, IbUmapRepulsion, IbUmapSolver, TFdpConfig, TFdpRepulsion, TFdpSolver,
    TsNetConfig, TsNetRepulsion, TsNetSolver, TsNetStage,
};
use egraph_spatial_fft::{EntropyKernel, FieldRepulsionKernel};

fn make_grid(rows: usize, cols: usize) -> Graph<f64> {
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
    Graph::<f64>::from_edges(n, &edges, None, false, false).unwrap()
}

#[test]
fn neighbor_repulsion_traits_support_non_clone_state_and_conditional_solver_clone() {
    #[derive(Debug)]
    struct NonCloneState {
        calls: usize,
        last_eps: f64,
    }

    #[derive(Debug, Default)]
    struct NonCloneBackend;

    impl IbUmapRepulsion<Layout2d<f64>> for NonCloneBackend {
        type State = NonCloneState;

        fn validate(&self) -> CoreResult<()> {
            Ok(())
        }

        fn init_state(&self, _num_nodes: usize) -> CoreResult<Self::State> {
            Ok(NonCloneState {
                calls: 0,
                last_eps: 0.0,
            })
        }

        fn compute_repulsion(
            &self,
            state: &mut Self::State,
            _layout: &Layout2d<f64>,
            _a: f64,
            _b: f64,
            _c_k: f64,
            repulsive_eps: f64,
            mut rep_out: ForceBufferMut<'_>,
        ) -> CoreResult<()> {
            state.calls += 1;
            state.last_eps = repulsive_eps;
            rep_out.zero_fill();
            Ok(())
        }
    }

    impl TFdpRepulsion<Layout2d<f64>> for NonCloneBackend {
        type State = NonCloneState;

        fn validate(&self) -> CoreResult<()> {
            Ok(())
        }

        fn init_state(&self, _num_nodes: usize) -> CoreResult<Self::State> {
            Ok(NonCloneState {
                calls: 0,
                last_eps: 0.0,
            })
        }

        fn compute_repulsion(
            &self,
            state: &mut Self::State,
            _layout: &Layout2d<f64>,
            _gamma: f64,
            mut rep_out: ForceBufferMut<'_>,
        ) -> CoreResult<()> {
            state.calls += 1;
            rep_out.zero_fill();
            Ok(())
        }
    }

    impl TsNetRepulsion<Layout2d<f64>> for NonCloneBackend {
        type State = NonCloneState;

        fn validate(&self) -> CoreResult<()> {
            Ok(())
        }

        fn init_state(
            &self,
            _num_nodes: usize,
            _epsilon_r: f64,
            _any_entropy: bool,
            _init_entropy: bool,
            _entropy_kernel: EntropyKernel,
        ) -> CoreResult<Self::State> {
            Ok(NonCloneState {
                calls: 0,
                last_eps: 0.0,
            })
        }

        fn evaluate_repulsion(
            &self,
            state: &mut Self::State,
            _layout: &Layout2d<f64>,
            _kernel: FieldRepulsionKernel,
            _entropy_kernel: EntropyKernel,
            epsilon_r: f64,
            compute_entropy: bool,
            mut rep_out: ForceBufferMut<'_>,
            mut ent_out: ForceBufferMut<'_>,
        ) -> CoreResult<()> {
            state.calls += 1;
            state.last_eps = epsilon_r;
            rep_out.zero_fill();
            if compute_entropy {
                ent_out.zero_fill();
            }
            Ok(())
        }
    }

    fn assert_clone<T: Clone>(v: &T) -> T {
        v.clone()
    }

    let g = make_grid(3, 3);
    let mut l_ib = Layout2d::<f64>::init(9, 1, 1.0).unwrap();
    let mut s_ib = IbUmapSolver::<Layout2d<f64>, NonCloneBackend>::new_with_backend(
        &g,
        IbUmapConfig::new()
            .with_iterations(3)
            .with_repulsive_eps(0.25),
        NonCloneBackend,
    )
    .unwrap();
    assert_eq!(s_ib.run(&mut l_ib).unwrap(), SolverStatus::Completed);
    assert!(l_ib.is_all_finite());

    let mut l_tf = Layout2d::<f64>::init(9, 2, 1.0).unwrap();
    let mut s_tf = TFdpSolver::<Layout2d<f64>, NonCloneBackend>::new_with_backend(
        &g,
        TFdpConfig::new().with_iterations(3),
        NonCloneBackend,
    )
    .unwrap();
    assert_eq!(s_tf.run(&mut l_tf).unwrap(), SolverStatus::Completed);
    assert!(l_tf.is_all_finite());

    let mut l_ts = Layout2d::<f64>::init(9, 3, 1.0).unwrap();
    let mut s_ts = TsNetSolver::<Layout2d<f64>, NonCloneBackend>::new_with_backend(
        &g,
        TsNetConfig::pure_2hop().with_stages(vec![TsNetStage::new().with_iterations(3)]),
        NonCloneBackend,
    )
    .unwrap();
    assert_eq!(s_ts.run(&mut l_ts).unwrap(), SolverStatus::Completed);
    assert!(l_ts.is_all_finite());

    // Solvers whose backends and states implement Clone remain Clone.
    let s_ib_clone = IbUmapSolver::<Layout2d<f64>, Exact>::new(&g, IbUmapConfig::new()).unwrap();
    let _ = assert_clone(&s_ib_clone);
    let s_tf_clone = TFdpSolver::<Layout2d<f64>, Exact>::new(&g, TFdpConfig::new()).unwrap();
    let _ = assert_clone(&s_tf_clone);
    let s_ts_clone = TsNetSolver::<Layout2d<f64>, Exact>::new(&g, TsNetConfig::new()).unwrap();
    let _ = assert_clone(&s_ts_clone);
}
