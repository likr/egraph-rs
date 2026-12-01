//! Constructor builders for `IbUmapSolver`.

use egraph::core::{CoreError, CoreResult, IterativeSolver, Layout2d, SolverStatus};
use egraph::layout::{IbUmapBackend2d, IbUmapSolver};
use egraph::neighborhood::DogVaradhanConfig;
use pyo3::prelude::*;

use crate::csr_graph::PyGraph;
use crate::errors::core_error_to_py;
use crate::ffi_convert::{ScalarDtype, StrictF64, StrictU64, StrictUsize, extract_u32_1d};
use crate::layout_buffers::PyLayout2d;
use crate::neighborhood::{PyDogVaradhanLandmarks, PyKnnGraph, PySparseProbabilities};
use crate::solver_common::{DualIterativeSolver, SolverLayout, extract_solver_layout};

use super::fit_field_stats::PyFieldFftStats;
use super::ib_umap_damping::{IbUmapCommonOpts, build_ib_umap_config};

pub(super) enum IbUmapInner {
    F64(IbUmapSolver<Layout2d<f64>, IbUmapBackend2d>),
    F32(IbUmapSolver<Layout2d<f32>, IbUmapBackend2d>),
}

impl IbUmapInner {
    pub(super) fn validate_target_py(
        &self,
        py: Python<'_>,
        layout: &Bound<'_, PyLayout2d>,
    ) -> PyResult<()> {
        let soa = extract_solver_layout(layout, self.dtype())?;
        py.detach(|| match (self, &soa) {
            (Self::F64(s), SolverLayout::F64(l)) => s.validate_target(l),
            (Self::F32(s), SolverLayout::F32(l)) => s.validate_target(l),
            _ => unreachable!(),
        })
        .map_err(core_error_to_py)
    }

    pub(super) fn last_fft_stats(&self) -> Option<PyFieldFftStats> {
        match self {
            Self::F64(s) => s.last_fft_stats().map(PyFieldFftStats::from_core),
            Self::F32(s) => s.last_fft_stats().map(PyFieldFftStats::from_core),
        }
    }

    pub(super) fn hub_eta(&self) -> &[f64] {
        match self {
            Self::F64(s) => s.hub_eta(),
            Self::F32(s) => s.hub_eta(),
        }
    }

    pub(super) fn num_nodes(&self) -> usize {
        match self {
            Self::F64(s) => s.num_nodes(),
            Self::F32(s) => s.num_nodes(),
        }
    }

    pub(super) fn num_edges(&self) -> usize {
        match self {
            Self::F64(s) => s.num_edges(),
            Self::F32(s) => s.num_edges(),
        }
    }

    pub(super) fn total_fft_2d_calls(&self) -> u64 {
        match self {
            Self::F64(s) => s.total_fft_2d_calls(),
            Self::F32(s) => s.total_fft_2d_calls(),
        }
    }

    pub(super) fn a(&self) -> f64 {
        match self {
            Self::F64(s) => s.a(),
            Self::F32(s) => s.a(),
        }
    }

    pub(super) fn b(&self) -> f64 {
        match self {
            Self::F64(s) => s.b(),
            Self::F32(s) => s.b(),
        }
    }

    pub(super) fn ab(&self) -> (f64, f64) {
        match self {
            Self::F64(s) => s.ab(),
            Self::F32(s) => s.ab(),
        }
    }
}

impl DualIterativeSolver for IbUmapInner {
    fn dtype(&self) -> ScalarDtype {
        match self {
            Self::F64(_) => ScalarDtype::F64,
            Self::F32(_) => ScalarDtype::F32,
        }
    }

    fn validate_target_layout(&self, layout: &SolverLayout) -> CoreResult<()> {
        match (self, layout) {
            (Self::F64(s), SolverLayout::F64(l)) => IterativeSolver::validate_target(s, l),
            (Self::F32(s), SolverLayout::F32(l)) => IterativeSolver::validate_target(s, l),
            _ => Err(CoreError::invalid_input(
                "internal solver layout dtype mismatch",
            )),
        }
    }

    fn step_layout(&mut self, layout: &mut SolverLayout) -> CoreResult<SolverStatus> {
        match (self, layout) {
            (Self::F64(s), SolverLayout::F64(l)) => IterativeSolver::step(s, l),
            (Self::F32(s), SolverLayout::F32(l)) => IterativeSolver::step(s, l),
            _ => Err(CoreError::invalid_input(
                "internal solver layout dtype mismatch",
            )),
        }
    }

    fn run_steps_layout(
        &mut self,
        layout: &mut SolverLayout,
        steps: usize,
    ) -> CoreResult<SolverStatus> {
        match (self, layout) {
            (Self::F64(s), SolverLayout::F64(l)) => IterativeSolver::run_steps(s, l, steps),
            (Self::F32(s), SolverLayout::F32(l)) => IterativeSolver::run_steps(s, l, steps),
            _ => Err(CoreError::invalid_input(
                "internal solver layout dtype mismatch",
            )),
        }
    }

    fn run_layout(&mut self, layout: &mut SolverLayout) -> CoreResult<SolverStatus> {
        match (self, layout) {
            (Self::F64(s), SolverLayout::F64(l)) => IterativeSolver::run(s, l),
            (Self::F32(s), SolverLayout::F32(l)) => IterativeSolver::run(s, l),
            _ => Err(CoreError::invalid_input(
                "internal solver layout dtype mismatch",
            )),
        }
    }

    fn solver_status(&self) -> SolverStatus {
        match self {
            Self::F64(s) => IterativeSolver::status(s),
            Self::F32(s) => IterativeSolver::status(s),
        }
    }

    fn solver_iteration(&self) -> usize {
        match self {
            Self::F64(s) => IterativeSolver::iteration(s),
            Self::F32(s) => IterativeSolver::iteration(s),
        }
    }

    fn solver_total_iterations(&self) -> Option<usize> {
        match self {
            Self::F64(s) => IterativeSolver::total_iterations(s),
            Self::F32(s) => IterativeSolver::total_iterations(s),
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn build_ib_umap_new(
    py: Python<'_>,
    graph: &PyGraph,
    max_2hop_per_node: StrictUsize,
    degree: Option<StrictUsize>,
    num_landmarks: StrictUsize,
    min_degree: StrictUsize,
    jl_dim: StrictUsize,
    degree_normalize: bool,
    p_exp: StrictF64,
    eps_psd: StrictF64,
    t_coarse: StrictF64,
    t1: Option<StrictF64>,
    t2: Option<StrictF64>,
    alpha: Option<StrictF64>,
    beta_floor: Option<StrictF64>,
    seed: StrictU64,
    opts: IbUmapCommonOpts<'_, '_>,
    dtype: ScalarDtype,
) -> PyResult<IbUmapInner> {
    let (cfg, backend_2d) = build_ib_umap_config(opts)?;
    let dog_cfg = DogVaradhanConfig::new()
        .with_t1(t1.map(|v| v.0))
        .with_t2(t2.map(|v| v.0))
        .with_alpha(alpha.map(|v| v.0))
        .with_beta_floor(beta_floor.map(|v| v.0))
        .with_degree(degree.map(|v| v.0))
        .with_n_landmarks(num_landmarks.0)
        .with_min_degree(min_degree.0)
        .with_jl_dim(jl_dim.0)
        .with_eps_psd(eps_psd.0)
        .with_degree_normalize(degree_normalize)
        .with_p_exp(p_exp.0)
        .with_t_coarse(t_coarse.0)
        .with_seed(seed.0);
    let g = graph.inner();
    py.detach(|| match dtype {
        ScalarDtype::F64 => {
            IbUmapSolver::<Layout2d<f64>, IbUmapBackend2d>::from_graph_dog_with_backend(
                &*g,
                max_2hop_per_node.0,
                &dog_cfg,
                cfg,
                backend_2d,
            )
            .map(IbUmapInner::F64)
        }
        ScalarDtype::F32 => {
            IbUmapSolver::<Layout2d<f32>, IbUmapBackend2d>::from_graph_dog_with_backend(
                &*g,
                max_2hop_per_node.0,
                &dog_cfg,
                cfg,
                backend_2d,
            )
            .map(IbUmapInner::F32)
        }
    })
    .map_err(core_error_to_py)
}

pub(super) fn build_ib_umap_from_landmarks(
    py: Python<'_>,
    graph: &PyGraph,
    landmarks: &PyDogVaradhanLandmarks,
    max_2hop_per_node: StrictUsize,
    opts: IbUmapCommonOpts<'_, '_>,
    dtype: ScalarDtype,
) -> PyResult<IbUmapInner> {
    let (cfg, backend_2d) = build_ib_umap_config(opts)?;
    let g = graph.inner();
    let lm = landmarks.inner();
    py.detach(|| match dtype {
        ScalarDtype::F64 => {
            IbUmapSolver::<Layout2d<f64>, IbUmapBackend2d>::from_landmarks_with_backend(
                &*g,
                lm,
                max_2hop_per_node.0,
                cfg,
                backend_2d,
            )
            .map(IbUmapInner::F64)
        }
        ScalarDtype::F32 => {
            IbUmapSolver::<Layout2d<f32>, IbUmapBackend2d>::from_landmarks_with_backend(
                &*g,
                lm,
                max_2hop_per_node.0,
                cfg,
                backend_2d,
            )
            .map(IbUmapInner::F32)
        }
    })
    .map_err(core_error_to_py)
}

pub(super) fn build_ib_umap_from_knn(
    py: Python<'_>,
    knn: &PyKnnGraph,
    opts: IbUmapCommonOpts<'_, '_>,
    dtype: ScalarDtype,
) -> PyResult<IbUmapInner> {
    let (sigma_iters, sigma_tolerance) = (opts.sigma_iters, opts.sigma_tolerance);
    let (cfg, backend_2d) = build_ib_umap_config(opts)?;
    let knn_ref = knn.inner();
    py.detach(|| match dtype {
        ScalarDtype::F64 => IbUmapSolver::<Layout2d<f64>, IbUmapBackend2d>::from_knn_with_backend(
            knn_ref,
            sigma_iters,
            sigma_tolerance,
            cfg,
            backend_2d,
        )
        .map(IbUmapInner::F64),
        ScalarDtype::F32 => IbUmapSolver::<Layout2d<f32>, IbUmapBackend2d>::from_knn_with_backend(
            knn_ref,
            sigma_iters,
            sigma_tolerance,
            cfg,
            backend_2d,
        )
        .map(IbUmapInner::F32),
    })
    .map_err(core_error_to_py)
}

pub(super) fn build_ib_umap_from_fuzzy_set(
    py: Python<'_>,
    probs: &PySparseProbabilities,
    degrees: Option<&Bound<'_, PyAny>>,
    opts: IbUmapCommonOpts<'_, '_>,
    dtype: ScalarDtype,
) -> PyResult<IbUmapInner> {
    let (cfg, backend_2d) = build_ib_umap_config(opts)?;
    let degs_opt = match degrees {
        Some(obj) if !obj.is_none() => Some(extract_u32_1d(obj, "degrees")?),
        _ => None,
    };
    let probs_ref = probs.inner();
    py.detach(|| match dtype {
        ScalarDtype::F64 => {
            IbUmapSolver::<Layout2d<f64>, IbUmapBackend2d>::from_fuzzy_set_ref_with_backend(
                probs_ref,
                degs_opt.as_deref(),
                cfg,
                backend_2d,
            )
            .map(IbUmapInner::F64)
        }
        ScalarDtype::F32 => {
            IbUmapSolver::<Layout2d<f32>, IbUmapBackend2d>::from_fuzzy_set_ref_with_backend(
                probs_ref,
                degs_opt.as_deref(),
                cfg,
                backend_2d,
            )
            .map(IbUmapInner::F32)
        }
    })
    .map_err(core_error_to_py)
}
