//! `RdMds` and `KorenSpectral` `LayoutGenerator` class bindings.

use egraph::core::{Graph, Layout2d, Layout3d, LayoutGenerator as _, LayoutNd};
use egraph::linalg::{KorenSpectral, KorenSpectralConfig, RdMds, RdMdsConfig};
use pyo3::prelude::*;

use crate::array_extract::{extract_f64_1d, extract_f64_2d};
use crate::csr_graph::PyGraph;
use crate::enums::{PyDtype, PyTargetKind};
use crate::errors::{
    core_error_to_py, dimension_mismatch_err, invalid_input_err, non_finite_value_err,
    unsupported_operation_err,
};
use crate::ffi_convert::{ScalarDtype, StrictF64, StrictU64, StrictUsize};
use crate::layout_buffers::PyLayout2d;
use crate::layout_nd::PyLayoutNd;
use crate::layout3d::PyLayout3d;
use crate::solver_common::format_optional_usize;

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

enum RdMdsSource {
    Graph(Graph<f64>),
    Eigenpairs {
        lambdas: Vec<f64>,
        vectors_nm: Vec<f64>,
        inv_sqrt_deg: Vec<f64>,
        num_nodes: usize,
        num_modes: usize,
    },
}

macro_rules! run_rd_mds {
    ($layout_ty:ty, $source:expr, $cfg:expr) => {
        match $source {
            RdMdsSource::Graph(g) => RdMds::<$layout_ty, _>::from_config(g, $cfg).generate(),
            RdMdsSource::Eigenpairs {
                lambdas,
                vectors_nm,
                inv_sqrt_deg,
                num_nodes,
                num_modes,
            } => RdMds::<$layout_ty, f64>::from_eigenpairs(
                lambdas,
                vectors_nm,
                inv_sqrt_deg,
                *num_nodes,
                *num_modes,
            )
            .with_config($cfg)
            .generate(),
        }
    };
}

/// Cooperative Resistance-Distance Multidimensional Scaling (``RdMds``, Onoue, 2026) layout
/// generator.
#[pyclass(name = "RdMds", module = "egraph._core")]
pub struct PyRdMds {
    source: RdMdsSource,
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
            source: RdMdsSource::Graph(graph.inner().into_owned()),
            target: target_kind,
            dtype,
            config,
        })
    }

    /// Construct an `RdMds` layout generator directly from precomputed smallest nontrivial
    /// symmetric-Laplacian eigenpairs `(lambdas, vectors, inv_sqrt_deg)`.
    #[staticmethod]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(
        signature = (
            lambdas,
            vectors,
            inv_sqrt_deg = None,
            *,
            target = None,
            dims = None,
            eig_eps = StrictF64(1e-10),
            degree_normalize = true,
            target_std = None,
            seed = StrictU64(42),
            dtype = None
        ),
        text_signature = "(lambdas, vectors, inv_sqrt_deg=None, *, target=None, dims=None, eig_eps=1e-10, degree_normalize=True, target_std=None, seed=42, dtype=None)"
    )]
    fn from_eigenpairs(
        lambdas: &Bound<'_, PyAny>,
        vectors: &Bound<'_, PyAny>,
        inv_sqrt_deg: Option<Bound<'_, PyAny>>,
        target: Option<PyTargetKind>,
        dims: Option<StrictUsize>,
        eig_eps: StrictF64,
        degree_normalize: bool,
        target_std: Option<StrictF64>,
        seed: StrictU64,
        dtype: Option<ScalarDtype>,
    ) -> PyResult<Self> {
        let target_kind = target.unwrap_or(PyTargetKind::Layout2d);
        let dtype = dtype.unwrap_or(ScalarDtype::F64);
        let resolved_dims = resolve_dims(target_kind, dims, "RdMds")?;
        if resolved_dims == Some(0) {
            return Err(invalid_input_err("RdMds dims must be >= 1"));
        }
        if !eig_eps.0.is_finite() {
            return Err(non_finite_value_err("RdMds.from_eigenpairs::eig_eps"));
        }
        if eig_eps.0 < 0.0 {
            return Err(invalid_input_err(
                "RdMds.from_eigenpairs: eig_eps must be >= 0",
            ));
        }
        if let Some(t_std) = target_std {
            let val = t_std.0;
            let val_ok = match dtype {
                ScalarDtype::F64 => val.is_finite(),
                ScalarDtype::F32 => val.is_finite() && (val as f32).is_finite(),
            };
            if !val_ok {
                return Err(non_finite_value_err("RdMds.from_eigenpairs::target_std"));
            }
            if val <= 0.0 {
                return Err(invalid_input_err(
                    "RdMds.from_eigenpairs: target_std must be strictly positive",
                ));
            }
        }

        let lambdas_vec = extract_f64_1d(lambdas, "lambdas")?;
        if lambdas_vec.iter().any(|v| !v.is_finite()) {
            return Err(non_finite_value_err("RdMds.from_eigenpairs::lambdas"));
        }
        let (vectors_nm, num_nodes, num_modes) = extract_f64_2d(vectors, "vectors")?;
        if lambdas_vec.len() != num_modes {
            return Err(dimension_mismatch_err(format!(
                "lambdas length {} does not match vectors columns {num_modes}",
                lambdas_vec.len()
            )));
        }
        let inv_sqrt_deg_vec = match inv_sqrt_deg.as_ref().filter(|obj| !obj.is_none()) {
            Some(obj) => {
                let v = extract_f64_1d(obj, "inv_sqrt_deg")?;
                if v.iter().any(|x| !x.is_finite()) {
                    return Err(non_finite_value_err("RdMds.from_eigenpairs::inv_sqrt_deg"));
                }
                if v.len() != num_nodes {
                    return Err(dimension_mismatch_err(format!(
                        "inv_sqrt_deg length {} does not match vectors rows {num_nodes}",
                        v.len()
                    )));
                }
                v
            }
            None => {
                if degree_normalize {
                    return Err(invalid_input_err(
                        "inv_sqrt_deg is required when degree_normalize=True",
                    ));
                }
                vec![1.0; num_nodes]
            }
        };

        let config = RdMdsConfig::new()
            .with_dims(resolved_dims)
            .with_eig_eps(eig_eps.0)
            .with_seed(seed.0)
            .with_degree_normalize(degree_normalize)
            .with_target_std(target_std.map(|v| v.0));
        Ok(Self {
            source: RdMdsSource::Eigenpairs {
                lambdas: lambdas_vec,
                vectors_nm,
                inv_sqrt_deg: inv_sqrt_deg_vec,
                num_nodes,
                num_modes,
            },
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
        let src = &self.source;
        match (self.target, self.dtype) {
            (PyTargetKind::Layout2d, ScalarDtype::F64) => {
                let layout = py
                    .detach(|| run_rd_mds!(Layout2d<f64>, src, cfg))
                    .map_err(core_error_to_py)?;
                Py::new(py, PyLayout2d::from_f64_layout(&layout))
                    .map(|o| o.into_bound(py).into_any())
            }
            (PyTargetKind::Layout2d, ScalarDtype::F32) => {
                let layout = py
                    .detach(|| run_rd_mds!(Layout2d<f32>, src, cfg))
                    .map_err(core_error_to_py)?;
                Py::new(py, PyLayout2d::from_f32_layout(&layout))
                    .map(|o| o.into_bound(py).into_any())
            }
            (PyTargetKind::Layout3d, ScalarDtype::F64) => {
                let layout = py
                    .detach(|| run_rd_mds!(Layout3d<f64>, src, cfg))
                    .map_err(core_error_to_py)?;
                Py::new(py, PyLayout3d::from_f64_layout(&layout))
                    .map(|o| o.into_bound(py).into_any())
            }
            (PyTargetKind::Layout3d, ScalarDtype::F32) => {
                let layout = py
                    .detach(|| run_rd_mds!(Layout3d<f32>, src, cfg))
                    .map_err(core_error_to_py)?;
                Py::new(py, PyLayout3d::from_f32_layout(&layout))
                    .map(|o| o.into_bound(py).into_any())
            }
            (PyTargetKind::LayoutNd, ScalarDtype::F64) => {
                let layout = py
                    .detach(|| run_rd_mds!(LayoutNd<f64>, src, cfg))
                    .map_err(core_error_to_py)?;
                Py::new(py, PyLayoutNd::from_f64_nd(layout)).map(|o| o.into_bound(py).into_any())
            }
            (PyTargetKind::LayoutNd, ScalarDtype::F32) => {
                let layout = py
                    .detach(|| run_rd_mds!(LayoutNd<f32>, src, cfg))
                    .map_err(core_error_to_py)?;
                Py::new(py, PyLayoutNd::from_f32_nd(layout)).map(|o| o.into_bound(py).into_any())
            }
            (PyTargetKind::Manifold2d, _) => Err(unsupported_operation_err(
                "RdMds does not support TargetKind.Manifold2d",
            )),
        }
    }

    fn __repr__(&self) -> String {
        let (source_kind, num_nodes) = match &self.source {
            RdMdsSource::Graph(g) => ("graph", g.num_nodes()),
            RdMdsSource::Eigenpairs { num_nodes, .. } => ("eigenpairs", *num_nodes),
        };
        format!(
            "RdMds(source={source_kind:?}, num_nodes={}, target={}, dims={}, dtype={})",
            num_nodes,
            self.target.repr_str(),
            format_optional_usize(self.config.dims),
            self.dtype.to_py().repr_str(),
        )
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

    fn __repr__(&self) -> String {
        format!(
            "KorenSpectral(num_nodes={}, target={}, dims={}, dtype={})",
            self.graph.num_nodes(),
            self.target.repr_str(),
            format_optional_usize(self.config.dims),
            self.dtype.to_py().repr_str(),
        )
    }
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyRdMds>()?;
    m.add_class::<PyKorenSpectral>()?;
    Ok(())
}
