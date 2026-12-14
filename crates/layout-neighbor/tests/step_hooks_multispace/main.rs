mod backends;
mod manifold_backends;

use std::cell::Cell;
use std::rc::Rc;

use egraph_core::{
    CoreError, CoreResult, Graph, IterativeSolver, Layout3d, LayoutNd, LayoutStorage, ManifoldKind,
    ManifoldLayout2d, MetricSpace, RiemannianLayout,
};
use egraph_layout_neighbor::{
    DefaultTsNetBackend, Exact, RiemannianTsNetKernels, TsNetConfig, TsNetSolver, TsNetStage,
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

/// Custom user-defined Riemannian layout (flat 2D manifold) exercising `TsNetSolver`'s generic
/// `RiemannianLayout` path.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct CustomRiemannian2d {
    pub(crate) pts: Vec<[f64; 2]>,
}

impl LayoutStorage for CustomRiemannian2d {
    type Scalar = f64;
    fn len(&self) -> usize {
        self.pts.len()
    }
    fn validate_finite(&self) -> CoreResult<()> {
        for &[x, y] in &self.pts {
            if !x.is_finite() || !y.is_finite() {
                return Err(CoreError::non_finite("CustomRiemannian2d"));
            }
        }
        Ok(())
    }
}

impl MetricSpace for CustomRiemannian2d {
    fn distance(&self, i: usize, j: usize) -> f64 {
        (self.pts[j][0] - self.pts[i][0]).hypot(self.pts[j][1] - self.pts[i][1])
    }
}

impl RiemannianLayout for CustomRiemannian2d {
    fn tangent_dim(&self) -> usize {
        2
    }
    fn log_map_into(&self, i: usize, j: usize, out: &mut [f64]) -> CoreResult<()> {
        out[0] = self.pts[j][0] - self.pts[i][0];
        out[1] = self.pts[j][1] - self.pts[i][1];
        Ok(())
    }
    fn exp_map(&mut self, i: usize, delta: &[f64]) -> CoreResult<()> {
        self.pts[i][0] += delta[0];
        self.pts[i][1] += delta[1];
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

impl DefaultTsNetBackend for CustomRiemannian2d {
    type Backend = Exact;
    type StepKernels = RiemannianTsNetKernels;
}

#[derive(Debug, Clone)]
pub(crate) struct ParityHookBackend {
    pub(crate) attr_calls: Rc<Cell<usize>>,
    pub(crate) update_calls: Rc<Cell<usize>>,
}

impl ParityHookBackend {
    fn new() -> Self {
        Self {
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
fn tsnet_hooks_match_builtin_across_3d_nd_manifold_and_custom_riemannian() -> CoreResult<()> {
    let g = make_grid(3, 3);
    let n = g.num_nodes();
    let probs = graph_12hop_row_normalized_probabilities(&g, 0.25, Some(16), 42)?;
    let cfg = TsNetConfig::pure_2hop()
        .with_jacobi_precondition(true)
        .with_learning_rate(0.05)
        .with_stages(vec![
            TsNetStage::new().with_iterations(4).with_lambda_c(0.0),
        ]);

    // 1) Layout3d
    {
        let hook = ParityHookBackend::new();
        let mut s_ref = TsNetSolver::<Layout3d<f64>, Exact>::from_probabilities_with_backend(
            probs.clone(),
            cfg.clone(),
            Exact::default(),
        )?;
        let mut s_hook =
            TsNetSolver::<Layout3d<f64>, ParityHookBackend, ParityHookBackend>::from_probabilities_with_backend_and_kernels(
                probs.clone(),
                cfg.clone(),
                hook.clone(),
                hook.clone(),
            )?;
        let mut l_ref = Layout3d::<f64>::init(n, 7, 1.5)?;
        let mut l_hook = l_ref.clone();
        s_ref.run(&mut l_ref)?;
        s_hook.run(&mut l_hook)?;
        assert_eq!(hook.attr_calls.get(), 4);
        assert_eq!(hook.update_calls.get(), 4);
        assert_eq!(l_ref, l_hook);
    }

    // 2) LayoutNd (4D)
    {
        let hook = ParityHookBackend::new();
        let mut s_ref = TsNetSolver::<LayoutNd<f64>, Exact>::from_probabilities_with_backend(
            probs.clone(),
            cfg.clone(),
            Exact::default(),
        )?;
        let mut s_hook =
            TsNetSolver::<LayoutNd<f64>, ParityHookBackend, ParityHookBackend>::from_probabilities_with_backend_and_kernels(
                probs.clone(),
                cfg.clone(),
                hook.clone(),
                hook.clone(),
            )?;
        let mut l_ref = LayoutNd::<f64>::init(n, 4, 7, 1.5)?;
        let mut l_hook = l_ref.clone();
        s_ref.run(&mut l_ref)?;
        s_hook.run(&mut l_hook)?;
        assert_eq!(hook.attr_calls.get(), 4);
        assert_eq!(hook.update_calls.get(), 4);
        assert_eq!(l_ref, l_hook);
    }

    // 3) ManifoldLayout2d (Poincare, Spherical, Torus2d)
    for kind in [
        ManifoldKind::HyperbolicPoincare,
        ManifoldKind::Spherical,
        ManifoldKind::Torus2d,
    ] {
        let hook = ParityHookBackend::new();
        let mut s_ref =
            TsNetSolver::<ManifoldLayout2d<f64>, Exact>::from_probabilities_with_backend(
                probs.clone(),
                cfg.clone(),
                Exact::default(),
            )?;
        let mut s_hook =
            TsNetSolver::<ManifoldLayout2d<f64>, ParityHookBackend, ParityHookBackend>::from_probabilities_with_backend_and_kernels(
                probs.clone(),
                cfg.clone(),
                hook.clone(),
                hook.clone(),
            )?;
        let scale = if kind == ManifoldKind::HyperbolicPoincare {
            0.4
        } else {
            1.0
        };
        let mut l_ref = ManifoldLayout2d::<f64>::init(kind, n, 11, scale)?;
        let mut l_hook = l_ref.clone();
        s_ref.run(&mut l_ref)?;
        s_hook.run(&mut l_hook)?;
        assert_eq!(hook.attr_calls.get(), 4, "{kind:?}: attr kernel must fire");
        assert_eq!(
            hook.update_calls.get(),
            4,
            "{kind:?}: update kernel must fire"
        );
        assert_eq!(l_ref.x(), l_hook.x(), "{kind:?}: x mismatch");
        assert_eq!(l_ref.y(), l_hook.y(), "{kind:?}: y mismatch");
    }

    // 4) Custom RiemannianLayout
    {
        let hook = ParityHookBackend::new();
        let mut s_ref = TsNetSolver::<CustomRiemannian2d, Exact>::from_probabilities_with_backend(
            probs.clone(),
            cfg.clone(),
            Exact::default(),
        )?;
        let mut s_hook =
            TsNetSolver::<CustomRiemannian2d, ParityHookBackend, ParityHookBackend>::from_probabilities_with_backend_and_kernels(
                probs,
                cfg,
                hook.clone(),
                hook.clone(),
            )?;
        let init_pts: Vec<[f64; 2]> = (0..n).map(|i| [(i % 3) as f64, (i / 3) as f64]).collect();
        let mut l_ref = CustomRiemannian2d {
            pts: init_pts.clone(),
        };
        let mut l_hook = CustomRiemannian2d { pts: init_pts };
        s_ref.run(&mut l_ref)?;
        s_hook.run(&mut l_hook)?;
        assert_eq!(hook.attr_calls.get(), 4);
        assert_eq!(hook.update_calls.get(), 4);
        assert_eq!(l_ref, l_hook);
    }
    Ok(())
}
