//! WebAssembly `SgdSolver` Ortmann et al. (2016) Sparse Stress constructor.

use egraph::core::{Layout2d, Layout3d, LayoutNd, ManifoldLayout2d};
use egraph::layout::{OrtmannSparseStressConfig, SgdSolver};
use wasm_bindgen::prelude::*;

use crate::csr_graph::JsCsrGraph;
use crate::enums::{OrtmannPivotStrategy, TargetKind};
use crate::js_convert::{core_err_to_js, parse_u32_sequence};
use crate::js_options::{
    check_options_arg, opt_enum_prop, opt_f64_prop, opt_maybe_f64_prop, opt_seed_prop,
    opt_target_kind, opt_usize_prop,
};
use crate::pivot_dist_parse::{JsPivotDistBuf, parse_pivot_distances};
use crate::sgd::{JsSgdSolver, SgdInner};

macro_rules! dispatch_ortmann_from_pivots {
    ($target:expr, $graph:expr, $pivots:expr, $dists:expr, $cfg:expr, $method:ident) => {
        match $target {
            TargetKind::Layout2d => SgdInner::Dim2(
                SgdSolver::<Layout2d<f32>>::$method($graph, $pivots, $dists, $cfg)
                    .map_err(core_err_to_js)?,
            ),
            TargetKind::Layout3d => SgdInner::Dim3(
                SgdSolver::<Layout3d<f32>>::$method($graph, $pivots, $dists, $cfg)
                    .map_err(core_err_to_js)?,
            ),
            TargetKind::LayoutNd => SgdInner::DimN(
                SgdSolver::<LayoutNd<f32>>::$method($graph, $pivots, $dists, $cfg)
                    .map_err(core_err_to_js)?,
            ),
            TargetKind::Manifold2d => SgdInner::Manifold(
                SgdSolver::<ManifoldLayout2d<f32>>::$method($graph, $pivots, $dists, $cfg)
                    .map_err(core_err_to_js)?,
            ),
        }
    };
}

#[wasm_bindgen(js_class = SgdSolver)]
impl JsSgdSolver {
    /// Constructs an Ortmann et al. (2016) Sparse Stress SGD solver.
    #[wasm_bindgen(js_name = ortmannSparseStress)]
    pub fn ortmann_sparse_stress(
        graph: &JsCsrGraph,
        options: &JsValue,
    ) -> Result<JsSgdSolver, JsValue> {
        let mut cfg = OrtmannSparseStressConfig::default();
        let mut target = TargetKind::Layout2d;
        if check_options_arg(options, "SgdSolver.ortmannSparseStress")? {
            cfg.num_pivots = opt_usize_prop(options, "numPivots", cfg.num_pivots)?;
            if let Some(strat) = opt_enum_prop::<OrtmannPivotStrategy>(
                options,
                "pivotStrategy",
                "SgdSolver.ortmannSparseStress",
            )? {
                cfg.pivot_strategy = strat.into();
            }
            cfg.iterations = opt_usize_prop(options, "iterations", cfg.iterations)?;
            cfg.eta_max = opt_maybe_f64_prop(options, "etaMax")?;
            cfg.eta_min = opt_maybe_f64_prop(options, "etaMin")?;
            cfg.eps = opt_f64_prop(options, "eps", cfg.eps)?;
            cfg.seed = opt_seed_prop(options)?;
            target = opt_target_kind(options, "SgdSolver.ortmannSparseStress")?;
        }
        let inner = match target {
            TargetKind::Layout2d => SgdInner::Dim2(
                SgdSolver::<Layout2d<f32>>::ortmann_sparse_stress(graph.inner(), cfg)
                    .map_err(core_err_to_js)?,
            ),
            TargetKind::Layout3d => SgdInner::Dim3(
                SgdSolver::<Layout3d<f32>>::ortmann_sparse_stress(graph.inner(), cfg)
                    .map_err(core_err_to_js)?,
            ),
            TargetKind::LayoutNd => SgdInner::DimN(
                SgdSolver::<LayoutNd<f32>>::ortmann_sparse_stress(graph.inner(), cfg)
                    .map_err(core_err_to_js)?,
            ),
            TargetKind::Manifold2d => SgdInner::Manifold(
                SgdSolver::<ManifoldLayout2d<f32>>::ortmann_sparse_stress(graph.inner(), cfg)
                    .map_err(core_err_to_js)?,
            ),
        };
        Ok(JsSgdSolver::from_inner(inner))
    }

    /// Constructs an Ortmann et al. (2016) Sparse Stress SGD solver from preselected `pivots`
    /// and a precomputed pivot-major `(pivots.length * numNodes)` distance buffer
    /// (`Float64Array`/`Uint32Array`/`Uint16Array`/`Uint8Array`/`number[]`).
    #[wasm_bindgen(js_name = ortmannSparseStressFromPivots)]
    pub fn ortmann_sparse_stress_from_pivots(
        graph: &JsCsrGraph,
        pivots: &JsValue,
        pivot_distances_kn: &JsValue,
        options: &JsValue,
    ) -> Result<JsSgdSolver, JsValue> {
        let piv_vec = parse_u32_sequence(pivots, "pivots")?;
        let dist_buf = parse_pivot_distances(pivot_distances_kn, "pivotDistancesKn")?;
        let mut cfg = OrtmannSparseStressConfig::default().with_num_pivots(piv_vec.len().max(1));
        let mut target = TargetKind::Layout2d;
        if check_options_arg(options, "SgdSolver.ortmannSparseStressFromPivots")? {
            cfg.iterations = opt_usize_prop(options, "iterations", cfg.iterations)?;
            cfg.eta_max = opt_maybe_f64_prop(options, "etaMax")?;
            cfg.eta_min = opt_maybe_f64_prop(options, "etaMin")?;
            cfg.eps = opt_f64_prop(options, "eps", cfg.eps)?;
            cfg.seed = opt_seed_prop(options)?;
            target = opt_target_kind(options, "SgdSolver.ortmannSparseStressFromPivots")?;
        }
        let g = graph.inner();
        let inner = match &dist_buf {
            JsPivotDistBuf::F64(d) => dispatch_ortmann_from_pivots!(
                target,
                g,
                &piv_vec,
                d,
                cfg,
                ortmann_sparse_stress_from_pivots
            ),
            JsPivotDistBuf::U32(d) => dispatch_ortmann_from_pivots!(
                target,
                g,
                &piv_vec,
                d,
                cfg,
                ortmann_sparse_stress_from_pivots_u32
            ),
            JsPivotDistBuf::U16(d) => dispatch_ortmann_from_pivots!(
                target,
                g,
                &piv_vec,
                d,
                cfg,
                ortmann_sparse_stress_from_pivots_u16
            ),
            JsPivotDistBuf::U8(d) => dispatch_ortmann_from_pivots!(
                target,
                g,
                &piv_vec,
                d,
                cfg,
                ortmann_sparse_stress_from_pivots_u8
            ),
        };
        Ok(JsSgdSolver::from_inner(inner))
    }
}
