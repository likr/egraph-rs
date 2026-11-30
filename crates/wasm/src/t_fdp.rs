//! Cooperative bounded Student-$t$ force-directed placement (`t-FDP`) WebAssembly bindings (`f32`)
//! supporting Policy 1A + Option 1 `(target, backend)` dispatch across 2D, 3D, and N-D.

use egraph::core::{CoreError, Layout2d, Layout3d, LayoutNd};
use egraph::layout::{
    TFdpSolver,
    neighbor::{Exact as NeighborExact, TFdpBackend2d, TFdpBackend3d},
};
use egraph::neighborhood::KnnGraph;
use wasm_bindgen::prelude::*;

use crate::csr_graph::JsGraph;
use crate::enums::{FieldRepulsionBackend, SolverStatus, TargetKind};
use crate::field_fft_stats::JsFieldFftStats;
use crate::js_convert::{
    core_err_to_js, invalid_input_err, parse_f64_sequence, parse_u32_sequence, unsupported_err,
};
use crate::js_options::is_plain_js_object;
use crate::layout_buffers::{JsLayout2d, JsLayoutNd};
use crate::layout3d::JsLayout3d;
use crate::solver_runner::{
    run_layout_in_place, run_layout3d_in_place, run_nd_in_place, run_steps_layout_in_place,
    run_steps_layout3d_in_place, run_steps_nd_in_place, step_layout_in_place,
    step_layout3d_in_place, step_nd_in_place,
};
use crate::t_fdp_options::{TFdpBackendChoice, parse_t_fdp_target_backend, try_extract_knn_graph};
pub(crate) use crate::t_fdp_options::{parse_ibfft_from_options, parse_t_fdp_config_with_ctx};

#[derive(Debug, Clone)]
enum TFdpInner {
    Dim2(TFdpSolver<Layout2d<f32>, TFdpBackend2d>),
    Dim3(TFdpSolver<Layout3d<f32>, TFdpBackend3d>),
    DimN(TFdpSolver<LayoutNd<f32>, NeighborExact>),
}

/// Cooperative bounded Student-$t$ force-directed placement (`t-FDP`) solver (`f32`)
/// supporting `ibFft`, `barnesHut`, and `exact` repulsion backends across 2D, 3D, and N-D.
#[wasm_bindgen(js_name = TFdpSolver)]
#[derive(Debug, Clone)]
pub struct JsTFdpSolver {
    inner: TFdpInner,
}

#[wasm_bindgen(js_class = TFdpSolver)]
impl JsTFdpSolver {
    /// Constructs a `TFdpSolver` directly from a `Graph`.
    #[wasm_bindgen(constructor)]
    pub fn new(graph: &JsGraph, options: &JsValue) -> Result<JsTFdpSolver, JsValue> {
        let cfg = parse_t_fdp_config_with_ctx(options, "TFdpSolver")?;
        let (_, backend) = parse_t_fdp_target_backend(options)?;
        let inner = match backend {
            TFdpBackendChoice::Dim2(b) => TFdpInner::Dim2(
                TFdpSolver::<Layout2d<f32>, TFdpBackend2d>::new_with_backend(graph.inner(), cfg, b)
                    .map_err(core_err_to_js)?,
            ),
            TFdpBackendChoice::Dim3(b) => TFdpInner::Dim3(
                TFdpSolver::<Layout3d<f32>, TFdpBackend3d>::new_with_backend(graph.inner(), cfg, b)
                    .map_err(core_err_to_js)?,
            ),
            TFdpBackendChoice::DimN(b) => TFdpInner::DimN(
                TFdpSolver::<LayoutNd<f32>, NeighborExact>::new_with_backend(graph.inner(), cfg, b)
                    .map_err(core_err_to_js)?,
            ),
        };
        Ok(Self { inner })
    }

    /// Constructs a `TFdpSolver` from a `KnnGraph` (`fromKnn(knn, options?)`) or CSR slices
    /// (`fromKnn(indptr, indices, weights?, options?)`).
    #[wasm_bindgen(js_name = fromKnn)]
    pub fn from_knn(
        knn_or_indptr: &JsValue,
        indices_or_options: &JsValue,
        weights_or_options: &JsValue,
        options: &JsValue,
    ) -> Result<JsTFdpSolver, JsValue> {
        let (knn, opts_val) = if let Some(knn) = try_extract_knn_graph(knn_or_indptr)? {
            if (!weights_or_options.is_undefined() && !weights_or_options.is_null())
                || (!options.is_undefined() && !options.is_null())
            {
                return Err(invalid_input_err(
                    "TFdpSolver.fromKnn(knn, options?): unexpected extra positional arguments",
                ));
            }
            (knn, indices_or_options)
        } else {
            let indptr = parse_u32_sequence(knn_or_indptr, "indptr")?;
            if indptr.is_empty() {
                return Err(core_err_to_js(CoreError::invalid_csr(
                    "TFdpSolver.fromKnn: indptr must have length numNodes + 1 >= 1",
                )));
            }
            let indices = parse_u32_sequence(indices_or_options, "indices")?;
            let n = indptr.len() - 1;
            let (weights_vec, opts_val) = if is_plain_js_object(weights_or_options) {
                if !options.is_undefined() && !options.is_null() {
                    return Err(invalid_input_err(
                        "TFdpSolver.fromKnn: unexpected trailing argument after options object",
                    ));
                }
                (vec![0.0_f64; indices.len()], weights_or_options)
            } else if weights_or_options.is_undefined() || weights_or_options.is_null() {
                (vec![0.0_f64; indices.len()], options)
            } else {
                let ws = parse_f64_sequence(weights_or_options, "weights")?;
                (ws, options)
            };
            let knn =
                KnnGraph::new_validated(n, indptr, indices, weights_vec).map_err(core_err_to_js)?;
            (knn, opts_val)
        };

        let cfg = parse_t_fdp_config_with_ctx(opts_val, "TFdpSolver.fromKnn")?;
        let (_, backend) = parse_t_fdp_target_backend(opts_val)?;
        let inner = match backend {
            TFdpBackendChoice::Dim2(b) => TFdpInner::Dim2(
                TFdpSolver::<Layout2d<f32>, TFdpBackend2d>::from_knn_with_backend(&knn, cfg, b)
                    .map_err(core_err_to_js)?,
            ),
            TFdpBackendChoice::Dim3(b) => TFdpInner::Dim3(
                TFdpSolver::<Layout3d<f32>, TFdpBackend3d>::from_knn_with_backend(&knn, cfg, b)
                    .map_err(core_err_to_js)?,
            ),
            TFdpBackendChoice::DimN(b) => TFdpInner::DimN(
                TFdpSolver::<LayoutNd<f32>, NeighborExact>::from_knn_with_backend(&knn, cfg, b)
                    .map_err(core_err_to_js)?,
            ),
        };
        Ok(Self { inner })
    }

    #[wasm_bindgen(js_name = _step2d)]
    pub fn step_2d(&mut self, layout: &mut JsLayout2d) -> Result<SolverStatus, JsValue> {
        match &mut self.inner {
            TFdpInner::Dim2(s) => step_layout_in_place(s, layout),
            _ => Err(unsupported_err(
                "TFdpSolver was not configured for target 'layout2d'",
            )),
        }
    }

    #[wasm_bindgen(js_name = _runSteps2d)]
    pub fn run_steps_2d(
        &mut self,
        layout: &mut JsLayout2d,
        steps: f64,
    ) -> Result<SolverStatus, JsValue> {
        match &mut self.inner {
            TFdpInner::Dim2(s) => {
                run_steps_layout_in_place(s.num_nodes(), s, layout, steps, "TFdpSolver::run_steps")
            }
            _ => Err(unsupported_err(
                "TFdpSolver was not configured for target 'layout2d'",
            )),
        }
    }

    #[wasm_bindgen(js_name = _run2d)]
    pub fn run_2d(&mut self, layout: &mut JsLayout2d) -> Result<SolverStatus, JsValue> {
        match &mut self.inner {
            TFdpInner::Dim2(s) => run_layout_in_place(s.num_nodes(), s, layout, "TFdpSolver::run"),
            _ => Err(unsupported_err(
                "TFdpSolver was not configured for target 'layout2d'",
            )),
        }
    }

    #[wasm_bindgen(js_name = _step3d)]
    pub fn step_3d(&mut self, layout: &mut JsLayout3d) -> Result<SolverStatus, JsValue> {
        match &mut self.inner {
            TFdpInner::Dim3(s) => step_layout3d_in_place(s, layout),
            _ => Err(unsupported_err(
                "TFdpSolver was not configured for target 'layout3d'",
            )),
        }
    }

    #[wasm_bindgen(js_name = _runSteps3d)]
    pub fn run_steps_3d(
        &mut self,
        layout: &mut JsLayout3d,
        steps: f64,
    ) -> Result<SolverStatus, JsValue> {
        match &mut self.inner {
            TFdpInner::Dim3(s) => run_steps_layout3d_in_place(
                s.num_nodes(),
                s,
                layout,
                steps,
                "TFdpSolver::run_steps_3d",
            ),
            _ => Err(unsupported_err(
                "TFdpSolver was not configured for target 'layout3d'",
            )),
        }
    }

    #[wasm_bindgen(js_name = _run3d)]
    pub fn run_3d(&mut self, layout: &mut JsLayout3d) -> Result<SolverStatus, JsValue> {
        match &mut self.inner {
            TFdpInner::Dim3(s) => {
                run_layout3d_in_place(s.num_nodes(), s, layout, "TFdpSolver::run_3d")
            }
            _ => Err(unsupported_err(
                "TFdpSolver was not configured for target 'layout3d'",
            )),
        }
    }

    #[wasm_bindgen(js_name = _stepNd)]
    pub fn step_nd(&mut self, layout: &mut JsLayoutNd) -> Result<SolverStatus, JsValue> {
        match &mut self.inner {
            TFdpInner::DimN(s) => step_nd_in_place(s, layout),
            _ => Err(unsupported_err(
                "TFdpSolver was not configured for target 'layoutNd'",
            )),
        }
    }

    #[wasm_bindgen(js_name = _runStepsNd)]
    pub fn run_steps_nd(
        &mut self,
        layout: &mut JsLayoutNd,
        steps: f64,
    ) -> Result<SolverStatus, JsValue> {
        match &mut self.inner {
            TFdpInner::DimN(s) => {
                run_steps_nd_in_place(s.num_nodes(), s, layout, steps, "TFdpSolver::run_steps_nd")
            }
            _ => Err(unsupported_err(
                "TFdpSolver was not configured for target 'layoutNd'",
            )),
        }
    }

    #[wasm_bindgen(js_name = _runNd)]
    pub fn run_nd(&mut self, layout: &mut JsLayoutNd) -> Result<SolverStatus, JsValue> {
        match &mut self.inner {
            TFdpInner::DimN(s) => run_nd_in_place(s.num_nodes(), s, layout, "TFdpSolver::run_nd"),
            _ => Err(unsupported_err(
                "TFdpSolver was not configured for target 'layoutNd'",
            )),
        }
    }

    #[wasm_bindgen(getter)]
    pub fn target(&self) -> TargetKind {
        match &self.inner {
            TFdpInner::Dim2(_) => TargetKind::Layout2d,
            TFdpInner::Dim3(_) => TargetKind::Layout3d,
            TFdpInner::DimN(_) => TargetKind::LayoutNd,
        }
    }

    #[wasm_bindgen(getter)]
    pub fn backend(&self) -> FieldRepulsionBackend {
        match &self.inner {
            TFdpInner::Dim2(s) => match s.backend() {
                TFdpBackend2d::IbFft(_) => FieldRepulsionBackend::IbFft,
                TFdpBackend2d::BarnesHut(_) => FieldRepulsionBackend::BarnesHut,
                TFdpBackend2d::Exact(_) => FieldRepulsionBackend::Exact,
                _ => FieldRepulsionBackend::IbFft,
            },
            TFdpInner::Dim3(s) => match s.backend() {
                TFdpBackend3d::BarnesHut(_) => FieldRepulsionBackend::BarnesHut,
                TFdpBackend3d::Exact(_) => FieldRepulsionBackend::Exact,
                _ => FieldRepulsionBackend::BarnesHut,
            },
            TFdpInner::DimN(_) => FieldRepulsionBackend::Exact,
        }
    }

    #[wasm_bindgen(getter)]
    pub fn status(&self) -> SolverStatus {
        let st = match &self.inner {
            TFdpInner::Dim2(s) => s.status(),
            TFdpInner::Dim3(s) => s.status(),
            TFdpInner::DimN(s) => s.status(),
        };
        st.into()
    }

    #[wasm_bindgen(getter)]
    pub fn iteration(&self) -> usize {
        match &self.inner {
            TFdpInner::Dim2(s) => s.iteration(),
            TFdpInner::Dim3(s) => s.iteration(),
            TFdpInner::DimN(s) => s.iteration(),
        }
    }

    #[wasm_bindgen(getter, js_name = totalIterations)]
    pub fn total_iterations(&self) -> Option<usize> {
        match &self.inner {
            TFdpInner::Dim2(s) => s.total_iterations(),
            TFdpInner::Dim3(s) => s.total_iterations(),
            TFdpInner::DimN(s) => s.total_iterations(),
        }
    }

    #[wasm_bindgen(getter, js_name = isFinished)]
    pub fn is_finished(&self) -> bool {
        let st = match &self.inner {
            TFdpInner::Dim2(s) => s.status(),
            TFdpInner::Dim3(s) => s.status(),
            TFdpInner::DimN(s) => s.status(),
        };
        st.is_finished()
    }

    #[wasm_bindgen(getter, js_name = numNodes)]
    pub fn num_nodes(&self) -> usize {
        match &self.inner {
            TFdpInner::Dim2(s) => s.num_nodes(),
            TFdpInner::Dim3(s) => s.num_nodes(),
            TFdpInner::DimN(s) => s.num_nodes(),
        }
    }

    #[wasm_bindgen(getter, js_name = currentRho)]
    pub fn current_rho(&self) -> f64 {
        match &self.inner {
            TFdpInner::Dim2(s) => s.current_rho(),
            TFdpInner::Dim3(s) => s.current_rho(),
            TFdpInner::DimN(s) => s.current_rho(),
        }
    }

    #[wasm_bindgen(getter, js_name = numEdges)]
    pub fn num_edges(&self) -> usize {
        match &self.inner {
            TFdpInner::Dim2(s) => s.num_edges(),
            TFdpInner::Dim3(s) => s.num_edges(),
            TFdpInner::DimN(s) => s.num_edges(),
        }
    }

    #[wasm_bindgen(getter, js_name = totalFft2dCalls)]
    pub fn total_fft_2d_calls(&self) -> f64 {
        match &self.inner {
            TFdpInner::Dim2(s) => s.total_fft_2d_calls() as f64,
            TFdpInner::Dim3(s) => s.total_fft_2d_calls() as f64,
            TFdpInner::DimN(s) => s.total_fft_2d_calls() as f64,
        }
    }

    #[wasm_bindgen(js_name = lastFftStats)]
    pub fn last_fft_stats(&self) -> Option<JsFieldFftStats> {
        let st = match &self.inner {
            TFdpInner::Dim2(s) => s.last_fft_stats(),
            TFdpInner::Dim3(s) => s.last_fft_stats(),
            TFdpInner::DimN(s) => s.last_fft_stats(),
        };
        st.map(JsFieldFftStats::from_core)
    }
}
