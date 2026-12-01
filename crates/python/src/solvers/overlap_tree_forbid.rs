//! Tree and SGD-based node overlap removal (`GTreeOverlapRemoval`, `ForbidOverlapRemoval`).

use egraph::core::NodeExtents2d;
use egraph::layout::{ForbidConfig, ForbidOverlapRemoval, GTreeConfig, GTreeOverlapRemoval};
use pyo3::prelude::*;

use crate::array_extract::extract_f64_1d;
use crate::enums::{PyDtype, PyForbidVariant, PySolverStatus};
use crate::errors::core_error_to_py;
use crate::ffi_convert::{ScalarDtype, StrictF64, StrictU64, StrictUsize};
use crate::impl_dual_solver;
use crate::layout_buffers::PyLayout2d;
use crate::solver_common::{
    DualIterativeSolver, SolverAction, execute_solver_action, execute_validate_target,
    format_optional_usize, vec_f64_to_f32_checked,
};

impl_dual_solver!(GTreeInner, GTreeOverlapRemoval);
impl_dual_solver!(ForbidInner, ForbidOverlapRemoval);

/// Cooperative Nachmanson et al. (2016) GTree proximity-MST node overlap removal solver.
#[pyclass(name = "GTreeOverlapRemoval", module = "egraph._core")]
pub struct PyGTreeOverlapRemoval {
    inner: GTreeInner,
}

#[pymethods]
impl PyGTreeOverlapRemoval {
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(
        signature = (
            half_widths,
            half_heights,
            *,
            max_iterations = StrictUsize(GTreeConfig::default().max_iterations),
            padding = StrictF64(GTreeConfig::default().padding),
            compact_t_max = None,
            min_edge_dist = StrictF64(GTreeConfig::default().min_edge_dist),
            max_stage2_final_iters = StrictUsize(GTreeConfig::default().max_stage2_final_iters),
            seed = StrictU64(GTreeConfig::default().seed),
            dtype = None
        ),
        text_signature = "(half_widths, half_heights, *, max_iterations=20, padding=0.0, compact_t_max=None, min_edge_dist=1e-9, max_stage2_final_iters=32, seed=42, dtype=None)"
    )]
    fn new(
        py: Python<'_>,
        half_widths: &Bound<'_, PyAny>,
        half_heights: &Bound<'_, PyAny>,
        max_iterations: StrictUsize,
        padding: StrictF64,
        compact_t_max: Option<StrictF64>,
        min_edge_dist: StrictF64,
        max_stage2_final_iters: StrictUsize,
        seed: StrictU64,
        dtype: Option<ScalarDtype>,
    ) -> PyResult<Self> {
        let dtype = dtype.unwrap_or(ScalarDtype::F64);
        let cfg = GTreeConfig::new()
            .with_max_iterations(max_iterations.0)
            .with_padding(padding.0)
            .with_compact_t_max(compact_t_max.map(|v| v.0))
            .with_min_edge_dist(min_edge_dist.0)
            .with_max_stage2_final_iters(max_stage2_final_iters.0)
            .with_seed(seed.0);
        cfg.validate().map_err(core_error_to_py)?;
        let hw_f64 = extract_f64_1d(half_widths, "half_widths")?;
        let hh_f64 = extract_f64_1d(half_heights, "half_heights")?;
        let inner = match dtype {
            ScalarDtype::F64 => py
                .detach(|| {
                    let ext = NodeExtents2d::new(&hw_f64, &hh_f64)?;
                    GTreeOverlapRemoval::<f64>::new(ext, cfg).map(GTreeInner::F64)
                })
                .map_err(core_error_to_py)?,
            ScalarDtype::F32 => {
                let hw_f32 = vec_f64_to_f32_checked(&hw_f64, "half_widths")?;
                let hh_f32 = vec_f64_to_f32_checked(&hh_f64, "half_heights")?;
                py.detach(|| {
                    let ext = NodeExtents2d::new(&hw_f32, &hh_f32)?;
                    GTreeOverlapRemoval::<f32>::new(ext, cfg).map(GTreeInner::F32)
                })
                .map_err(core_error_to_py)?
            }
        };
        Ok(Self { inner })
    }

    #[staticmethod]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(
        signature = (
            radii,
            *,
            max_iterations = StrictUsize(GTreeConfig::default().max_iterations),
            padding = StrictF64(GTreeConfig::default().padding),
            compact_t_max = None,
            min_edge_dist = StrictF64(GTreeConfig::default().min_edge_dist),
            max_stage2_final_iters = StrictUsize(GTreeConfig::default().max_stage2_final_iters),
            seed = StrictU64(GTreeConfig::default().seed),
            dtype = None
        ),
        text_signature = "(radii, *, max_iterations=20, padding=0.0, compact_t_max=None, min_edge_dist=1e-9, max_stage2_final_iters=32, seed=42, dtype=None)"
    )]
    fn from_radii(
        py: Python<'_>,
        radii: &Bound<'_, PyAny>,
        max_iterations: StrictUsize,
        padding: StrictF64,
        compact_t_max: Option<StrictF64>,
        min_edge_dist: StrictF64,
        max_stage2_final_iters: StrictUsize,
        seed: StrictU64,
        dtype: Option<ScalarDtype>,
    ) -> PyResult<Self> {
        let dtype = dtype.unwrap_or(ScalarDtype::F64);
        let cfg = GTreeConfig::new()
            .with_max_iterations(max_iterations.0)
            .with_padding(padding.0)
            .with_compact_t_max(compact_t_max.map(|v| v.0))
            .with_min_edge_dist(min_edge_dist.0)
            .with_max_stage2_final_iters(max_stage2_final_iters.0)
            .with_seed(seed.0);
        cfg.validate().map_err(core_error_to_py)?;
        let r_f64 = extract_f64_1d(radii, "radii")?;
        let inner = match dtype {
            ScalarDtype::F64 => py
                .detach(|| GTreeOverlapRemoval::<f64>::from_radii(&r_f64, cfg).map(GTreeInner::F64))
                .map_err(core_error_to_py)?,
            ScalarDtype::F32 => {
                let r_f32 = vec_f64_to_f32_checked(&r_f64, "radii")?;
                py.detach(|| {
                    GTreeOverlapRemoval::<f32>::from_radii(&r_f32, cfg).map(GTreeInner::F32)
                })
                .map_err(core_error_to_py)?
            }
        };
        Ok(Self { inner })
    }

    #[pyo3(signature = (layout), text_signature = "($self, layout)")]
    fn validate_target(&self, py: Python<'_>, layout: &Bound<'_, PyLayout2d>) -> PyResult<()> {
        execute_validate_target(&self.inner, py, layout)
    }

    #[pyo3(signature = (layout), text_signature = "($self, layout)")]
    fn step(&mut self, py: Python<'_>, layout: &Bound<'_, PyLayout2d>) -> PyResult<PySolverStatus> {
        execute_solver_action(&mut self.inner, py, layout, SolverAction::Step)
    }

    #[pyo3(signature = (layout, steps), text_signature = "($self, layout, steps)")]
    fn run_steps(
        &mut self,
        py: Python<'_>,
        layout: &Bound<'_, PyLayout2d>,
        steps: StrictUsize,
    ) -> PyResult<PySolverStatus> {
        execute_solver_action(&mut self.inner, py, layout, SolverAction::RunSteps(steps.0))
    }

    #[pyo3(signature = (layout), text_signature = "($self, layout)")]
    fn run(&mut self, py: Python<'_>, layout: &Bound<'_, PyLayout2d>) -> PyResult<PySolverStatus> {
        execute_solver_action(&mut self.inner, py, layout, SolverAction::Run)
    }

    #[getter]
    fn last_overlap_count(&self) -> usize {
        match &self.inner {
            GTreeInner::F64(s) => s.last_overlap_count(),
            GTreeInner::F32(s) => s.last_overlap_count(),
        }
    }

    #[getter]
    fn status(&self) -> PySolverStatus {
        PySolverStatus::from_core(self.inner.solver_status())
    }

    #[getter]
    fn iteration(&self) -> usize {
        self.inner.solver_iteration()
    }

    #[getter]
    fn total_iterations(&self) -> Option<usize> {
        self.inner.solver_total_iterations()
    }

    #[getter]
    fn is_finished(&self) -> bool {
        self.inner.solver_status().is_finished()
    }

    #[getter]
    fn num_nodes(&self) -> usize {
        match &self.inner {
            GTreeInner::F64(s) => s.num_nodes(),
            GTreeInner::F32(s) => s.num_nodes(),
        }
    }

    #[getter]
    fn dtype(&self) -> PyDtype {
        self.inner.dtype().to_py()
    }

    fn __repr__(&self) -> String {
        format!(
            "GTreeOverlapRemoval(num_nodes={}, last_overlap_count={}, status={}, iteration={}/{}, dtype={})",
            self.num_nodes(),
            self.last_overlap_count(),
            self.status().repr_str(),
            self.iteration(),
            format_optional_usize(self.total_iterations()),
            self.dtype().repr_str()
        )
    }
}

/// Cooperative Giovannangeli et al. (2023) FORBID stochastic gradient descent overlap removal solver.
#[pyclass(name = "ForbidOverlapRemoval", module = "egraph._core")]
pub struct PyForbidOverlapRemoval {
    inner: ForbidInner,
}

#[pymethods]
impl PyForbidOverlapRemoval {
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(
        signature = (
            half_widths,
            half_heights,
            *,
            variant = None,
            max_scale_iters = StrictUsize(ForbidConfig::default().max_scale_iters),
            sgd_iterations = StrictUsize(ForbidConfig::default().sgd_iterations),
            sparse_k = StrictUsize(ForbidConfig::default().sparse_k),
            overlap_weight_k = StrictF64(ForbidConfig::default().overlap_weight_k),
            scale_step = StrictF64(ForbidConfig::default().scale_step),
            padding = StrictF64(ForbidConfig::default().padding),
            min_edge_dist = StrictF64(ForbidConfig::default().min_edge_dist),
            min_target_dist = StrictF64(ForbidConfig::default().min_target_dist),
            sgd2_eps = StrictF64(ForbidConfig::default().sgd2_eps),
            seed = StrictU64(ForbidConfig::default().seed),
            dtype = None
        ),
        text_signature = "(half_widths, half_heights, *, variant=None, max_scale_iters=20, sgd_iterations=30, sparse_k=30, overlap_weight_k=1.0, scale_step=0.1, padding=0.0, min_edge_dist=1e-9, min_target_dist=1e-6, sgd2_eps=0.01, seed=42, dtype=None)"
    )]
    fn new(
        py: Python<'_>,
        half_widths: &Bound<'_, PyAny>,
        half_heights: &Bound<'_, PyAny>,
        variant: Option<PyForbidVariant>,
        max_scale_iters: StrictUsize,
        sgd_iterations: StrictUsize,
        sparse_k: StrictUsize,
        overlap_weight_k: StrictF64,
        scale_step: StrictF64,
        padding: StrictF64,
        min_edge_dist: StrictF64,
        min_target_dist: StrictF64,
        sgd2_eps: StrictF64,
        seed: StrictU64,
        dtype: Option<ScalarDtype>,
    ) -> PyResult<Self> {
        let parsed_variant = variant.unwrap_or(PyForbidVariant::SparseForbid).to_core();
        let dtype = dtype.unwrap_or(ScalarDtype::F64);
        let cfg = ForbidConfig::new()
            .with_variant(parsed_variant)
            .with_max_scale_iters(max_scale_iters.0)
            .with_sgd_iterations(sgd_iterations.0)
            .with_sparse_k(sparse_k.0)
            .with_overlap_weight_k(overlap_weight_k.0)
            .with_scale_step(scale_step.0)
            .with_padding(padding.0)
            .with_min_edge_dist(min_edge_dist.0)
            .with_min_target_dist(min_target_dist.0)
            .with_sgd2_eps(sgd2_eps.0)
            .with_seed(seed.0);
        cfg.validate().map_err(core_error_to_py)?;
        let hw_f64 = extract_f64_1d(half_widths, "half_widths")?;
        let hh_f64 = extract_f64_1d(half_heights, "half_heights")?;
        let inner = match dtype {
            ScalarDtype::F64 => py
                .detach(|| {
                    let ext = NodeExtents2d::new(&hw_f64, &hh_f64)?;
                    ForbidOverlapRemoval::<f64>::new(ext, cfg).map(ForbidInner::F64)
                })
                .map_err(core_error_to_py)?,
            ScalarDtype::F32 => {
                let hw_f32 = vec_f64_to_f32_checked(&hw_f64, "half_widths")?;
                let hh_f32 = vec_f64_to_f32_checked(&hh_f64, "half_heights")?;
                py.detach(|| {
                    let ext = NodeExtents2d::new(&hw_f32, &hh_f32)?;
                    ForbidOverlapRemoval::<f32>::new(ext, cfg).map(ForbidInner::F32)
                })
                .map_err(core_error_to_py)?
            }
        };
        Ok(Self { inner })
    }

    #[staticmethod]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(
        signature = (
            radii,
            *,
            variant = None,
            max_scale_iters = StrictUsize(ForbidConfig::default().max_scale_iters),
            sgd_iterations = StrictUsize(ForbidConfig::default().sgd_iterations),
            sparse_k = StrictUsize(ForbidConfig::default().sparse_k),
            overlap_weight_k = StrictF64(ForbidConfig::default().overlap_weight_k),
            scale_step = StrictF64(ForbidConfig::default().scale_step),
            padding = StrictF64(ForbidConfig::default().padding),
            min_edge_dist = StrictF64(ForbidConfig::default().min_edge_dist),
            min_target_dist = StrictF64(ForbidConfig::default().min_target_dist),
            sgd2_eps = StrictF64(ForbidConfig::default().sgd2_eps),
            seed = StrictU64(ForbidConfig::default().seed),
            dtype = None
        ),
        text_signature = "(radii, *, variant=None, max_scale_iters=20, sgd_iterations=30, sparse_k=30, overlap_weight_k=1.0, scale_step=0.1, padding=0.0, min_edge_dist=1e-9, min_target_dist=1e-6, sgd2_eps=0.01, seed=42, dtype=None)"
    )]
    fn from_radii(
        py: Python<'_>,
        radii: &Bound<'_, PyAny>,
        variant: Option<PyForbidVariant>,
        max_scale_iters: StrictUsize,
        sgd_iterations: StrictUsize,
        sparse_k: StrictUsize,
        overlap_weight_k: StrictF64,
        scale_step: StrictF64,
        padding: StrictF64,
        min_edge_dist: StrictF64,
        min_target_dist: StrictF64,
        sgd2_eps: StrictF64,
        seed: StrictU64,
        dtype: Option<ScalarDtype>,
    ) -> PyResult<Self> {
        let parsed_variant = variant.unwrap_or(PyForbidVariant::SparseForbid).to_core();
        let dtype = dtype.unwrap_or(ScalarDtype::F64);
        let cfg = ForbidConfig::new()
            .with_variant(parsed_variant)
            .with_max_scale_iters(max_scale_iters.0)
            .with_sgd_iterations(sgd_iterations.0)
            .with_sparse_k(sparse_k.0)
            .with_overlap_weight_k(overlap_weight_k.0)
            .with_scale_step(scale_step.0)
            .with_padding(padding.0)
            .with_min_edge_dist(min_edge_dist.0)
            .with_min_target_dist(min_target_dist.0)
            .with_sgd2_eps(sgd2_eps.0)
            .with_seed(seed.0);
        cfg.validate().map_err(core_error_to_py)?;
        let r_f64 = extract_f64_1d(radii, "radii")?;
        let inner = match dtype {
            ScalarDtype::F64 => py
                .detach(|| {
                    ForbidOverlapRemoval::<f64>::from_radii(&r_f64, cfg).map(ForbidInner::F64)
                })
                .map_err(core_error_to_py)?,
            ScalarDtype::F32 => {
                let r_f32 = vec_f64_to_f32_checked(&r_f64, "radii")?;
                py.detach(|| {
                    ForbidOverlapRemoval::<f32>::from_radii(&r_f32, cfg).map(ForbidInner::F32)
                })
                .map_err(core_error_to_py)?
            }
        };
        Ok(Self { inner })
    }

    #[pyo3(signature = (layout), text_signature = "($self, layout)")]
    fn validate_target(&self, py: Python<'_>, layout: &Bound<'_, PyLayout2d>) -> PyResult<()> {
        execute_validate_target(&self.inner, py, layout)
    }

    #[pyo3(signature = (layout), text_signature = "($self, layout)")]
    fn step(&mut self, py: Python<'_>, layout: &Bound<'_, PyLayout2d>) -> PyResult<PySolverStatus> {
        execute_solver_action(&mut self.inner, py, layout, SolverAction::Step)
    }

    #[pyo3(signature = (layout, steps), text_signature = "($self, layout, steps)")]
    fn run_steps(
        &mut self,
        py: Python<'_>,
        layout: &Bound<'_, PyLayout2d>,
        steps: StrictUsize,
    ) -> PyResult<PySolverStatus> {
        execute_solver_action(&mut self.inner, py, layout, SolverAction::RunSteps(steps.0))
    }

    #[pyo3(signature = (layout), text_signature = "($self, layout)")]
    fn run(&mut self, py: Python<'_>, layout: &Bound<'_, PyLayout2d>) -> PyResult<PySolverStatus> {
        execute_solver_action(&mut self.inner, py, layout, SolverAction::Run)
    }

    #[getter]
    fn last_overlap_count(&self) -> usize {
        match &self.inner {
            ForbidInner::F64(s) => s.last_overlap_count(),
            ForbidInner::F32(s) => s.last_overlap_count(),
        }
    }

    #[getter]
    fn status(&self) -> PySolverStatus {
        PySolverStatus::from_core(self.inner.solver_status())
    }

    #[getter]
    fn iteration(&self) -> usize {
        self.inner.solver_iteration()
    }

    #[getter]
    fn total_iterations(&self) -> Option<usize> {
        self.inner.solver_total_iterations()
    }

    #[getter]
    fn is_finished(&self) -> bool {
        self.inner.solver_status().is_finished()
    }

    #[getter]
    fn num_nodes(&self) -> usize {
        match &self.inner {
            ForbidInner::F64(s) => s.num_nodes(),
            ForbidInner::F32(s) => s.num_nodes(),
        }
    }

    #[getter]
    fn dtype(&self) -> PyDtype {
        self.inner.dtype().to_py()
    }

    fn __repr__(&self) -> String {
        format!(
            "ForbidOverlapRemoval(num_nodes={}, last_overlap_count={}, status={}, iteration={}/{}, dtype={})",
            self.num_nodes(),
            self.last_overlap_count(),
            self.status().repr_str(),
            self.iteration(),
            format_optional_usize(self.total_iterations()),
            self.dtype().repr_str()
        )
    }
}
