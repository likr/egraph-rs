//! Cooperative interpolation-based batch Graph UMAP (`ibUMAP`) WebAssembly bindings (`f32`).
//!
//! `IbUmapSolver` targets `"layout2d"` exclusively (`"layout3d"`, `"layoutNd"`, and
//! `"manifold2d"` fail fast with `UnsupportedOperation`).

use egraph::core::Layout2d;
use egraph::layout::{
    IbFft, IbUmapBackend2d, IbUmapConfig, IbUmapHubDamping, IbUmapSolver,
    neighbor::{BarnesHut as NeighborBarnesHut, Exact as NeighborExact},
};
use egraph::neighborhood::DogVaradhanConfig;
use egraph::spatial::IbFftConfig;
use wasm_bindgen::prelude::*;

use crate::csr_graph::JsCsrGraph;
use crate::dog_varadhan::JsDogVaradhanLandmarks;
use crate::enums::{FieldRepulsionBackend, SolverStatus, TargetKind};
use crate::ib_umap_damping::parse_ib_umap_hub_damping;
use crate::js_convert::{
    DEFAULT_SEED, core_err_to_js, invalid_input_err, parse_f64_sequence, parse_non_negative_usize,
    parse_u32_sequence, unsupported_err,
};
use crate::js_options::{
    check_options_arg, get_prop, is_plain_js_object, opt_bool_prop, opt_enum_prop, opt_f64_prop,
    opt_maybe_f64_prop, opt_seed_prop, opt_target_kind, opt_usize_prop,
    parse_dog_config_from_options,
};
use crate::layout_buffers::JsLayout2d;
use crate::neighborhood_types::{JsKnnGraph, JsSparseProbabilities};
use crate::solver_runner::{run_layout_in_place, run_steps_layout_in_place, step_layout_in_place};

use super::t_fdp::parse_ibfft_from_options;

const DEFAULT_IBUMAP_MAX_2HOP: usize = 30;
const DEFAULT_IBUMAP_LANDMARKS_MAX_2HOP: usize = 32;
const DEFAULT_IBUMAP_SIGMA_ITERS: usize = 64;
const DEFAULT_IBUMAP_SIGMA_TOL: f64 = 1e-5;

fn parse_ib_umap_config(
    options: &JsValue,
    ctx: &str,
) -> Result<(IbUmapConfig, IbUmapBackend2d), JsValue> {
    let mut cfg = IbUmapConfig::default();
    let mut theta = NeighborBarnesHut::default().theta;
    let mut ibfft_cfg = IbFftConfig::default();
    let mut backend_opt: Option<FieldRepulsionBackend> = None;

    if check_options_arg(options, ctx)? {
        let target = opt_target_kind(options, ctx)?;
        if target != TargetKind::Layout2d {
            return Err(unsupported_err(
                "IbUmapSolver only supports target TargetKind.Layout2d",
            ));
        }
        backend_opt = opt_enum_prop::<FieldRepulsionBackend>(options, "backend", ctx)?;
        cfg.iterations = opt_usize_prop(options, "iterations", cfg.iterations)?;
        cfg.learning_rate = opt_f64_prop(options, "learningRate", cfg.learning_rate)?;
        cfg.min_dist = opt_f64_prop(options, "minDist", cfg.min_dist)?;
        cfg.spread = opt_f64_prop(options, "spread", cfg.spread)?;
        cfg.a = opt_maybe_f64_prop(options, "a")?;
        cfg.b = opt_maybe_f64_prop(options, "b")?;
        cfg.c_k = opt_f64_prop(options, "cK", cfg.c_k)?;
        cfg.repulsive_eps = opt_f64_prop(options, "repulsiveEps", cfg.repulsive_eps)?;
        cfg.tau_scale = opt_f64_prop(options, "tauScale", cfg.tau_scale)?;
        let hub_damping = opt_bool_prop(options, "hubDamping", cfg.hub_damping)?;
        let mode_val = get_prop(options, "hubDampingMode")?;
        let has_mode = !mode_val.is_undefined() && !mode_val.is_null();
        let eta_val = get_prop(options, "hubEta")?;
        let has_eta = !eta_val.is_undefined() && !eta_val.is_null();
        if has_mode && has_eta {
            return Err(invalid_input_err(
                "IbUmapSolver: cannot specify both hubDampingMode and hubEta",
            ));
        }
        if has_eta {
            if !hub_damping {
                return Err(invalid_input_err(
                    "IbUmapSolver: hubDamping=false conflicts with explicit hubEta",
                ));
            }
            cfg = cfg.with_hub_eta(parse_f64_sequence(&eta_val, "hubEta")?);
        } else if has_mode {
            let parsed_mode = parse_ib_umap_hub_damping(&mode_val)?;
            if !hub_damping && !matches!(parsed_mode, IbUmapHubDamping::None) {
                return Err(invalid_input_err(
                    "IbUmapSolver: hubDamping=false conflicts with explicit hubDampingMode",
                ));
            }
            cfg = cfg.with_hub_damping_mode(parsed_mode);
        } else {
            cfg = cfg.with_hub_damping(hub_damping);
        }
        cfg.normalize_attraction_by_median_row_sum = opt_bool_prop(
            options,
            "normalizeAttractionByMedianRowSum",
            cfg.normalize_attraction_by_median_row_sum,
        )?;
        theta = opt_f64_prop(options, "theta", theta)?;
        ibfft_cfg = parse_ibfft_from_options(options)?;
        cfg.seed = opt_seed_prop(options)?;
    }

    NeighborBarnesHut::new(theta)
        .validate()
        .map_err(core_err_to_js)?;
    ibfft_cfg.validate().map_err(core_err_to_js)?;

    let backend = match backend_opt {
        None | Some(FieldRepulsionBackend::Auto | FieldRepulsionBackend::IbFft) => {
            IbUmapBackend2d::IbFft(IbFft::new().with_ibfft(ibfft_cfg))
        }
        Some(FieldRepulsionBackend::BarnesHut) => {
            IbUmapBackend2d::BarnesHut(NeighborBarnesHut::new(theta))
        }
        Some(FieldRepulsionBackend::Exact) => IbUmapBackend2d::Exact(NeighborExact::new()),
    };
    cfg.validate().map_err(core_err_to_js)?;
    cfg.effective_hub_damping_mode().map_err(core_err_to_js)?;
    backend.validate().map_err(core_err_to_js)?;
    Ok((cfg, backend))
}

/// Cooperative interpolation-based batch Graph UMAP (`ibUMAP`) solver (`f32`, `layout2d`).
#[wasm_bindgen(js_name = IbUmapSolver)]
#[derive(Debug, Clone)]
pub struct JsIbUmapSolver {
    inner: IbUmapSolver<Layout2d<f32>, IbUmapBackend2d>,
}

#[wasm_bindgen(js_class = IbUmapSolver)]
impl JsIbUmapSolver {
    /// Constructs an `IbUmapSolver` from a `CsrGraph` using $O(|E|)$ 1+2-hop pairs and
    /// regularized DoG Varadhan landmark ALT distances.
    #[wasm_bindgen(constructor)]
    pub fn new(graph: &JsCsrGraph, options: &JsValue) -> Result<JsIbUmapSolver, JsValue> {
        let (cfg, backend) = parse_ib_umap_config(options, "IbUmapSolver")?;
        let (max_2hop, mut dog_cfg) = if is_plain_js_object(options) {
            let max_2hop_val = opt_usize_prop(options, "max2hopPerNode", DEFAULT_IBUMAP_MAX_2HOP)?;
            let d_cfg = parse_dog_config_from_options(options, "IbUmapSolver")?;
            (max_2hop_val, d_cfg)
        } else {
            (
                DEFAULT_IBUMAP_MAX_2HOP,
                DogVaradhanConfig::default().with_seed(DEFAULT_SEED),
            )
        };
        dog_cfg.seed = cfg.seed;
        let inner = IbUmapSolver::<Layout2d<f32>, IbUmapBackend2d>::from_graph_dog_with_backend(
            graph.inner(),
            max_2hop,
            &dog_cfg,
            cfg,
            backend,
        )
        .map_err(core_err_to_js)?;
        Ok(Self { inner })
    }

    /// Constructs an `IbUmapSolver` from precomputed `DogVaradhanLandmarks` and 1+2-hop pairs.
    #[wasm_bindgen(js_name = fromLandmarks)]
    pub fn from_landmarks(
        graph: &JsCsrGraph,
        landmarks: &JsDogVaradhanLandmarks,
        max_2hop_or_options: &JsValue,
        options: &JsValue,
    ) -> Result<JsIbUmapSolver, JsValue> {
        let (max_2hop, opts_val) = if is_plain_js_object(max_2hop_or_options) {
            if !options.is_undefined() && !options.is_null() {
                return Err(invalid_input_err(
                    "IbUmapSolver.fromLandmarks: unexpected trailing argument after options object",
                ));
            }
            let max_2hop_val = opt_usize_prop(
                max_2hop_or_options,
                "max2hopPerNode",
                DEFAULT_IBUMAP_LANDMARKS_MAX_2HOP,
            )?;
            (max_2hop_val, max_2hop_or_options)
        } else {
            let max_2hop_val = if max_2hop_or_options.is_undefined()
                || max_2hop_or_options.is_null()
            {
                if is_plain_js_object(options) {
                    opt_usize_prop(options, "max2hopPerNode", DEFAULT_IBUMAP_LANDMARKS_MAX_2HOP)?
                } else {
                    DEFAULT_IBUMAP_LANDMARKS_MAX_2HOP
                }
            } else {
                let v = max_2hop_or_options.as_f64().ok_or_else(|| {
                    invalid_input_err(
                        "max2hopOrOptions must be a non-negative integer, options object, null, or undefined",
                    )
                })?;
                parse_non_negative_usize(v, "max2hopPerNode")?
            };
            (max_2hop_val, options)
        };
        let (cfg, backend) = parse_ib_umap_config(opts_val, "IbUmapSolver.fromLandmarks")?;
        let inner = IbUmapSolver::<Layout2d<f32>, IbUmapBackend2d>::from_landmarks_with_backend(
            graph.inner(),
            landmarks.inner(),
            max_2hop,
            cfg,
            backend,
        )
        .map_err(core_err_to_js)?;
        Ok(Self { inner })
    }

    /// Constructs an `IbUmapSolver` from a `KnnGraph` via `computeFuzzySimplicialSet`.
    #[wasm_bindgen(js_name = fromKnn)]
    pub fn from_knn(knn: &JsKnnGraph, options: &JsValue) -> Result<JsIbUmapSolver, JsValue> {
        let (cfg, backend) = parse_ib_umap_config(options, "IbUmapSolver.fromKnn")?;
        let (sigma_iters, sigma_tol) = if is_plain_js_object(options) {
            (
                opt_usize_prop(options, "sigmaIters", DEFAULT_IBUMAP_SIGMA_ITERS)?,
                opt_f64_prop(options, "sigmaTolerance", DEFAULT_IBUMAP_SIGMA_TOL)?,
            )
        } else {
            (DEFAULT_IBUMAP_SIGMA_ITERS, DEFAULT_IBUMAP_SIGMA_TOL)
        };
        let inner = IbUmapSolver::<Layout2d<f32>, IbUmapBackend2d>::from_knn_with_backend(
            knn.inner(),
            sigma_iters,
            sigma_tol,
            cfg,
            backend,
        )
        .map_err(core_err_to_js)?;
        Ok(Self { inner })
    }

    /// Constructs an `IbUmapSolver` directly from a fuzzy simplicial set `SparseProbabilities`
    /// and optional per-node `degrees` for inverse-degree hub damping.
    #[wasm_bindgen(js_name = fromFuzzySet)]
    pub fn from_fuzzy_set(
        probs: &JsSparseProbabilities,
        degrees_or_options: &JsValue,
        options: &JsValue,
    ) -> Result<JsIbUmapSolver, JsValue> {
        let (pos_degrees, opts_val) = if is_plain_js_object(degrees_or_options) {
            if !options.is_undefined() && !options.is_null() {
                return Err(invalid_input_err(
                    "IbUmapSolver.fromFuzzySet: unexpected trailing argument after options object",
                ));
            }
            (None, degrees_or_options)
        } else if degrees_or_options.is_undefined() || degrees_or_options.is_null() {
            (None, options)
        } else {
            let degs = parse_u32_sequence(degrees_or_options, "degrees")?;
            (Some(degs), options)
        };

        let (cfg, backend) = parse_ib_umap_config(opts_val, "IbUmapSolver.fromFuzzySet")?;
        let degrees = if let Some(degs) = pos_degrees {
            Some(degs)
        } else if is_plain_js_object(opts_val) {
            let deg_val = get_prop(opts_val, "degrees")?;
            if deg_val.is_undefined() || deg_val.is_null() {
                None
            } else {
                Some(parse_u32_sequence(&deg_val, "degrees")?)
            }
        } else {
            None
        };

        let inner = IbUmapSolver::<Layout2d<f32>, IbUmapBackend2d>::from_fuzzy_set_with_backend(
            probs.inner().clone(),
            degrees.as_deref(),
            cfg,
            backend,
        )
        .map_err(core_err_to_js)?;
        Ok(Self { inner })
    }

    pub fn step(&mut self, layout: &mut JsLayout2d) -> Result<SolverStatus, JsValue> {
        step_layout_in_place(&mut self.inner, layout)
    }

    #[wasm_bindgen(js_name = runSteps)]
    pub fn run_steps(
        &mut self,
        layout: &mut JsLayout2d,
        steps: f64,
    ) -> Result<SolverStatus, JsValue> {
        run_steps_layout_in_place(
            self.inner.num_nodes(),
            &mut self.inner,
            layout,
            steps,
            "IbUmapSolver::run_steps",
        )
    }

    pub fn run(&mut self, layout: &mut JsLayout2d) -> Result<SolverStatus, JsValue> {
        run_layout_in_place(
            self.inner.num_nodes(),
            &mut self.inner,
            layout,
            "IbUmapSolver::run",
        )
    }

    #[wasm_bindgen(getter)]
    pub fn target(&self) -> TargetKind {
        TargetKind::Layout2d
    }

    #[wasm_bindgen(getter)]
    pub fn backend(&self) -> FieldRepulsionBackend {
        match self.inner.backend() {
            IbUmapBackend2d::IbFft(_) => FieldRepulsionBackend::IbFft,
            IbUmapBackend2d::BarnesHut(_) => FieldRepulsionBackend::BarnesHut,
            IbUmapBackend2d::Exact(_) => FieldRepulsionBackend::Exact,
            _ => FieldRepulsionBackend::IbFft,
        }
    }

    #[wasm_bindgen(getter)]
    pub fn status(&self) -> SolverStatus {
        self.inner.status().into()
    }

    #[wasm_bindgen(getter)]
    pub fn iteration(&self) -> usize {
        self.inner.iteration()
    }

    #[wasm_bindgen(getter, js_name = totalIterations)]
    pub fn total_iterations(&self) -> Option<usize> {
        self.inner.total_iterations()
    }

    #[wasm_bindgen(getter, js_name = isFinished)]
    pub fn is_finished(&self) -> bool {
        self.inner.status().is_finished()
    }

    #[wasm_bindgen(getter, js_name = numNodes)]
    pub fn num_nodes(&self) -> usize {
        self.inner.num_nodes()
    }

    #[wasm_bindgen(getter, js_name = numEdges)]
    pub fn num_edges(&self) -> usize {
        self.inner.num_edges()
    }

    #[wasm_bindgen(getter, js_name = totalFft2dCalls)]
    pub fn total_fft_2d_calls(&self) -> f64 {
        self.inner.total_fft_2d_calls() as f64
    }

    #[wasm_bindgen(getter)]
    pub fn a(&self) -> f64 {
        self.inner.ab().0
    }

    #[wasm_bindgen(getter)]
    pub fn b(&self) -> f64 {
        self.inner.ab().1
    }

    #[wasm_bindgen(getter)]
    pub fn ab(&self) -> Vec<f64> {
        let (a, b) = self.inner.ab();
        vec![a, b]
    }

    /// Returns the effective per-vertex hub damping factors $\eta_i$ (`Float64Array`).
    #[wasm_bindgen(js_name = hubEta)]
    pub fn hub_eta(&self) -> Vec<f64> {
        self.inner.hub_eta().to_vec()
    }
}
