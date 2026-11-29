//! `RdMds` and `KorenSpectral` `LayoutGenerator` class bindings.

use egraph::core::{Graph, Layout2d, Layout3d, LayoutGenerator as _, LayoutNd};
use egraph::linalg::{KorenSpectral, KorenSpectralConfig, RdMds, RdMdsConfig};
use pyo3::prelude::*;

use crate::csr_graph::PyGraph;
use crate::enums::{PyDtype, PyTargetKind};
use crate::errors::{core_error_to_py, dimension_mismatch_err, unsupported_operation_err};
use crate::ffi_convert::{ScalarDtype, StrictF64, StrictU64, StrictUsize};
use crate::layout_buffers::PyLayout2d;
use crate::layout_nd::PyLayoutNd;
use crate::layout3d::PyLayout3d;

fn resolve_dims(
    target: PyTargetKind,
    dims: Option<StrictUsize>,
    cls_name: &str,
) -> PyResult<Option<usize>> {
    match target {
        PyTargetKind::Layout2d => {
            if let Some(d) = dims
                && d.0 != 2
            {
                return Err(dimension_mismatch_err(format!(
                    "{cls_name} with TargetKind.Layout2d requires dims=2 or None, got {}",
                    d.0
                )));
            }
            Ok(Some(2))
        }
        PyTargetKind::Layout3d => {
            if let Some(d) = dims
                && d.0 != 3
            {
                return Err(dimension_mismatch_err(format!(
                    "{cls_name} with TargetKind.Layout3d requires dims=3 or None, got {}",
                    d.0
                )));
            }
            Ok(Some(3))
        }
        PyTargetKind::LayoutNd => Ok(Some(dims.map_or(2, |d| d.0))),
        PyTargetKind::Manifold2d => Err(unsupported_operation_err(format!(
            "{cls_name} does not support TargetKind.Manifold2d; expected Layout2d, Layout3d, or LayoutNd"
        ))),
    }
}

/// Cooperative Resistance-Distance Multidimensional Scaling (``RdMds``, Onoue, 2026) layout
/// generator.
#[pyclass(name = "RdMds", module = "egraph._core")]
pub struct PyRdMds {
    graph: Graph<f64>,
    target: PyTargetKind,
    dtype: ScalarDtype,
    config: RdMdsConfig,
}

#[pymethods]
impl PyRdMds {
    /// Construct an `RdMds` layout generator over `graph`.
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(
        signature = (
            graph,
            *,
            target = None,
            dims = None,
            eig_eps = StrictF64(1e-10),
            tol = StrictF64(1e-6),
            max_iters = StrictUsize(1000),
            seed = StrictU64(42),
            degree_normalize = true,
            target_std = None,
            dtype = None
        ),
        text_signature = "(graph, *, target=None, dims=None, eig_eps=1e-10, tol=1e-6, max_iters=1000, seed=42, degree_normalize=True, target_std=None, dtype=None)"
    )]
    fn new(
        graph: &PyGraph,
        target: Option<PyTargetKind>,
        dims: Option<StrictUsize>,
        eig_eps: StrictF64,
        tol: StrictF64,
        max_iters: StrictUsize,
        seed: StrictU64,
        degree_normalize: bool,
        target_std: Option<StrictF64>,
        dtype: Option<ScalarDtype>,
    ) -> PyResult<Self> {
        let target_kind = target.unwrap_or(PyTargetKind::Layout2d);
        let dtype = dtype.unwrap_or(ScalarDtype::F64);
        let resolved_dims = resolve_dims(target_kind, dims, "RdMds")?;
        let config = RdMdsConfig::new()
            .with_dims(resolved_dims)
            .with_eig_eps(eig_eps.0)
            .with_tol(tol.0)
            .with_max_iters(max_iters.0)
            .with_seed(seed.0)
            .with_degree_normalize(degree_normalize)
            .with_target_std(target_std.map(|v| v.0));
        Ok(Self {
            graph: graph.inner().into_owned(),
            target: target_kind,
            dtype,
            config,
        })
    }

    #[getter]
    fn target(&self) -> PyTargetKind {
        self.target
    }

    #[getter]
    fn dtype(&self) -> PyDtype {
        self.dtype.to_py()
    }

    /// Generate the target layout (`Layout2d`, `Layout3d`, or `LayoutNd`).
    #[pyo3(signature = (), text_signature = "($self)")]
    fn generate<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let cfg = self.config.clone();
        let g = &self.graph;
        match (self.target, self.dtype) {
            (PyTargetKind::Layout2d, ScalarDtype::F64) => {
                let layout = py
                    .detach(|| RdMds::<Layout2d<f64>, _>::from_config(g, cfg).generate())
                    .map_err(core_error_to_py)?;
                Py::new(py, PyLayout2d::from_f64_layout(&layout))
                    .map(|o| o.into_bound(py).into_any())
            }
            (PyTargetKind::Layout2d, ScalarDtype::F32) => {
                let layout = py
                    .detach(|| RdMds::<Layout2d<f32>, _>::from_config(g, cfg).generate())
                    .map_err(core_error_to_py)?;
                Py::new(py, PyLayout2d::from_f32_layout(&layout))
                    .map(|o| o.into_bound(py).into_any())
            }
            (PyTargetKind::Layout3d, ScalarDtype::F64) => {
                let layout = py
                    .detach(|| RdMds::<Layout3d<f64>, _>::from_config(g, cfg).generate())
                    .map_err(core_error_to_py)?;
                Py::new(py, PyLayout3d::from_f64_layout(&layout))
                    .map(|o| o.into_bound(py).into_any())
            }
            (PyTargetKind::Layout3d, ScalarDtype::F32) => {
                let layout = py
                    .detach(|| RdMds::<Layout3d<f32>, _>::from_config(g, cfg).generate())
                    .map_err(core_error_to_py)?;
                Py::new(py, PyLayout3d::from_f32_layout(&layout))
                    .map(|o| o.into_bound(py).into_any())
            }
            (PyTargetKind::LayoutNd, ScalarDtype::F64) => {
                let layout = py
                    .detach(|| RdMds::<LayoutNd<f64>, _>::from_config(g, cfg).generate())
                    .map_err(core_error_to_py)?;
                Py::new(py, PyLayoutNd::from_f64_nd(layout)).map(|o| o.into_bound(py).into_any())
            }
            (PyTargetKind::LayoutNd, ScalarDtype::F32) => {
                let layout = py
                    .detach(|| RdMds::<LayoutNd<f32>, _>::from_config(g, cfg).generate())
                    .map_err(core_error_to_py)?;
                Py::new(py, PyLayoutNd::from_f32_nd(layout)).map(|o| o.into_bound(py).into_any())
            }
            (PyTargetKind::Manifold2d, _) => Err(unsupported_operation_err(
                "RdMds does not support TargetKind.Manifold2d",
            )),
        }
    }
}

/// Cooperative Koren degree-normalized spectral layout generator (`KorenSpectral`).
#[pyclass(name = "KorenSpectral", module = "egraph._core")]
pub struct PyKorenSpectral {
    graph: Graph<f64>,
    target: PyTargetKind,
    dtype: ScalarDtype,
    config: KorenSpectralConfig,
}

#[pymethods]
impl PyKorenSpectral {
    /// Construct a `KorenSpectral` layout generator over `graph`.
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(
        signature = (
            graph,
            *,
            target = None,
            dims = None,
            target_std = KorenSpectralConfig::default().target_std.map(StrictF64),
            tol = StrictF64(KorenSpectralConfig::default().tol),
            max_iters = StrictUsize(KorenSpectralConfig::default().max_iters),
            seed = StrictU64(KorenSpectralConfig::default().seed),
            dtype = None
        ),
        text_signature = "(graph, *, target=None, dims=None, target_std=1.0, tol=1e-6, max_iters=300, seed=42, dtype=None)"
    )]
    fn new(
        graph: &PyGraph,
        target: Option<PyTargetKind>,
        dims: Option<StrictUsize>,
        target_std: Option<StrictF64>,
        tol: StrictF64,
        max_iters: StrictUsize,
        seed: StrictU64,
        dtype: Option<ScalarDtype>,
    ) -> PyResult<Self> {
        let target_kind = target.unwrap_or(PyTargetKind::Layout2d);
        let dtype = dtype.unwrap_or(ScalarDtype::F64);
        let resolved_dims = resolve_dims(target_kind, dims, "KorenSpectral")?;
        let config = KorenSpectralConfig::new()
            .with_dims(resolved_dims)
            .with_target_std(target_std.map(|v| v.0))
            .with_tol(tol.0)
            .with_max_iters(max_iters.0)
            .with_seed(seed.0);
        Ok(Self {
            graph: graph.inner().into_owned(),
            target: target_kind,
            dtype,
            config,
        })
    }

    #[getter]
    fn target(&self) -> PyTargetKind {
        self.target
    }

    #[getter]
    fn dtype(&self) -> PyDtype {
        self.dtype.to_py()
    }

    /// Generate the target layout (`Layout2d`, `Layout3d`, or `LayoutNd`).
    #[pyo3(signature = (), text_signature = "($self)")]
    fn generate<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let cfg = self.config.clone();
        let g = &self.graph;
        match (self.target, self.dtype) {
            (PyTargetKind::Layout2d, ScalarDtype::F64) => {
                let layout = py
                    .detach(|| KorenSpectral::<Layout2d<f64>, _>::from_config(g, cfg).generate())
                    .map_err(core_error_to_py)?;
                Py::new(py, PyLayout2d::from_f64_layout(&layout))
                    .map(|o| o.into_bound(py).into_any())
            }
            (PyTargetKind::Layout2d, ScalarDtype::F32) => {
                let layout = py
                    .detach(|| KorenSpectral::<Layout2d<f32>, _>::from_config(g, cfg).generate())
                    .map_err(core_error_to_py)?;
                Py::new(py, PyLayout2d::from_f32_layout(&layout))
                    .map(|o| o.into_bound(py).into_any())
            }
            (PyTargetKind::Layout3d, ScalarDtype::F64) => {
                let layout = py
                    .detach(|| KorenSpectral::<Layout3d<f64>, _>::from_config(g, cfg).generate())
                    .map_err(core_error_to_py)?;
                Py::new(py, PyLayout3d::from_f64_layout(&layout))
                    .map(|o| o.into_bound(py).into_any())
            }
            (PyTargetKind::Layout3d, ScalarDtype::F32) => {
                let layout = py
                    .detach(|| KorenSpectral::<Layout3d<f32>, _>::from_config(g, cfg).generate())
                    .map_err(core_error_to_py)?;
                Py::new(py, PyLayout3d::from_f32_layout(&layout))
                    .map(|o| o.into_bound(py).into_any())
            }
            (PyTargetKind::LayoutNd, ScalarDtype::F64) => {
                let layout = py
                    .detach(|| KorenSpectral::<LayoutNd<f64>, _>::from_config(g, cfg).generate())
                    .map_err(core_error_to_py)?;
                Py::new(py, PyLayoutNd::from_f64_nd(layout)).map(|o| o.into_bound(py).into_any())
            }
            (PyTargetKind::LayoutNd, ScalarDtype::F32) => {
                let layout = py
                    .detach(|| KorenSpectral::<LayoutNd<f32>, _>::from_config(g, cfg).generate())
                    .map_err(core_error_to_py)?;
                Py::new(py, PyLayoutNd::from_f32_nd(layout)).map(|o| o.into_bound(py).into_any())
            }
            (PyTargetKind::Manifold2d, _) => Err(unsupported_operation_err(
                "KorenSpectral does not support TargetKind.Manifold2d",
            )),
        }
    }
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyRdMds>()?;
    m.add_class::<PyKorenSpectral>()?;
    Ok(())
}
