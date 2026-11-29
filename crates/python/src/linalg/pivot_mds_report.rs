//! `PivotMdsReport` and pivot-major source support for Python `PivotMds` bindings.

use egraph::core::{CsrGraph, Layout2d, Layout3d, LayoutNd};
use egraph::linalg::{PivotMds, PivotMdsConfig, PivotMdsReport};
use numpy::PyArray1;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::enums::PyTargetKind;
use crate::errors::{core_error_to_py, unsupported_operation_err};
use crate::ffi_convert::{ScalarDtype, StrictUsize};
use crate::layout_buffers::PyLayout2d;
use crate::layout_nd::PyLayoutNd;
use crate::layout3d::PyLayout3d;
use crate::pivot_distance_extract::PivotDistanceMatrix;

/// Spectral summary returned by `PivotMds.generate_with_report()`.
#[pyclass(
    name = "PivotMdsReport",
    module = "egraph._core",
    frozen,
    from_py_object
)]
#[derive(Debug, Clone)]
pub struct PyPivotMdsReport {
    inner: PivotMdsReport,
}

impl PyPivotMdsReport {
    pub(super) fn from_core(inner: PivotMdsReport) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyPivotMdsReport {
    /// Descending Gram-matrix eigenvalues of $C^T C$ as a 1D `float64` NumPy array.
    #[getter]
    fn eigenvalues<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.eigenvalues)
    }

    /// 2D spectral metric embeddability ratio $\rho_{2\mathrm{D}} \in [0, 1]$.
    #[getter]
    fn embeddability_2d(&self) -> f64 {
        self.inner.embeddability_2d
    }

    /// Fraction of positive Gram-matrix variance explained by the top `dims` modes.
    #[pyo3(signature = (dims), text_signature = "($self, dims)")]
    fn explained_variance_ratio(&self, dims: StrictUsize) -> f64 {
        self.inner.explained_variance_ratio(dims.0)
    }

    /// Convert this report into a Python dictionary.
    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("eigenvalues", self.eigenvalues(py))?;
        d.set_item("embeddability_2d", self.inner.embeddability_2d)?;
        Ok(d)
    }

    fn __repr__(&self) -> String {
        format!(
            "PivotMdsReport(num_eigenvalues={}, embeddability_2d={:.6})",
            self.inner.eigenvalues.len(),
            self.inner.embeddability_2d
        )
    }
}

pub(super) enum PivotSource {
    Graph(CsrGraph<f64>),
    Distances {
        flat: Vec<f64>,
        num_nodes: usize,
        num_cols: usize,
    },
    PivotDistances {
        matrix: PivotDistanceMatrix,
        num_nodes: usize,
        num_pivots: usize,
    },
}

macro_rules! run_pivot_source {
    ($layout_ty:ty, $source:expr, $pivots:expr, $cfg:expr) => {
        match $source {
            PivotSource::Graph(g) => {
                let mut generator = PivotMds::<$layout_ty, _>::from_config(g, $cfg);
                if let Some(p) = $pivots {
                    generator = generator.with_pivots(p);
                }
                generator.generate_with_report()
            }
            PivotSource::Distances {
                flat,
                num_nodes,
                num_cols,
            } => PivotMds::<$layout_ty, f64>::from_distances(flat, *num_nodes, *num_cols)
                .with_config($cfg)
                .generate_with_report(),
            PivotSource::PivotDistances {
                matrix,
                num_nodes,
                num_pivots,
            } => match matrix {
                PivotDistanceMatrix::F64(v) => {
                    PivotMds::<$layout_ty, f64>::from_pivot_distances(v, *num_nodes, *num_pivots)
                        .with_config($cfg)
                        .generate_with_report()
                }
                PivotDistanceMatrix::U32(v) => {
                    PivotMds::<$layout_ty, f64>::from_pivot_distances_u32(
                        v,
                        *num_nodes,
                        *num_pivots,
                    )
                    .with_config($cfg)
                    .generate_with_report()
                }
                PivotDistanceMatrix::U16(v) => {
                    PivotMds::<$layout_ty, f64>::from_pivot_distances_u16(
                        v,
                        *num_nodes,
                        *num_pivots,
                    )
                    .with_config($cfg)
                    .generate_with_report()
                }
                PivotDistanceMatrix::U8(v) => {
                    PivotMds::<$layout_ty, f64>::from_pivot_distances_u8(v, *num_nodes, *num_pivots)
                        .with_config($cfg)
                        .generate_with_report()
                }
            },
        }
    };
}

pub(super) fn run_pivot_mds_with_report<'py>(
    py: Python<'py>,
    source: &PivotSource,
    pivots: Option<&[u32]>,
    target: PyTargetKind,
    dtype: ScalarDtype,
    cfg: PivotMdsConfig,
) -> PyResult<(Bound<'py, PyAny>, PyPivotMdsReport)> {
    match (target, dtype) {
        (PyTargetKind::Layout2d, ScalarDtype::F64) => {
            let (l, r) = py
                .detach(|| run_pivot_source!(Layout2d<f64>, source, pivots, cfg))
                .map_err(core_error_to_py)?;
            let obj = Py::new(py, PyLayout2d::from_f64_layout(&l))?
                .into_bound(py)
                .into_any();
            Ok((obj, PyPivotMdsReport::from_core(r)))
        }
        (PyTargetKind::Layout2d, ScalarDtype::F32) => {
            let (l, r) = py
                .detach(|| run_pivot_source!(Layout2d<f32>, source, pivots, cfg))
                .map_err(core_error_to_py)?;
            let obj = Py::new(py, PyLayout2d::from_f32_layout(&l))?
                .into_bound(py)
                .into_any();
            Ok((obj, PyPivotMdsReport::from_core(r)))
        }
        (PyTargetKind::Layout3d, ScalarDtype::F64) => {
            let (l, r) = py
                .detach(|| run_pivot_source!(Layout3d<f64>, source, pivots, cfg))
                .map_err(core_error_to_py)?;
            let obj = Py::new(py, PyLayout3d::from_f64_layout(&l))?
                .into_bound(py)
                .into_any();
            Ok((obj, PyPivotMdsReport::from_core(r)))
        }
        (PyTargetKind::Layout3d, ScalarDtype::F32) => {
            let (l, r) = py
                .detach(|| run_pivot_source!(Layout3d<f32>, source, pivots, cfg))
                .map_err(core_error_to_py)?;
            let obj = Py::new(py, PyLayout3d::from_f32_layout(&l))?
                .into_bound(py)
                .into_any();
            Ok((obj, PyPivotMdsReport::from_core(r)))
        }
        (PyTargetKind::LayoutNd, ScalarDtype::F64) => {
            let (l, r) = py
                .detach(|| run_pivot_source!(LayoutNd<f64>, source, pivots, cfg))
                .map_err(core_error_to_py)?;
            let obj = Py::new(py, PyLayoutNd::from_f64_nd(l))?
                .into_bound(py)
                .into_any();
            Ok((obj, PyPivotMdsReport::from_core(r)))
        }
        (PyTargetKind::LayoutNd, ScalarDtype::F32) => {
            let (l, r) = py
                .detach(|| run_pivot_source!(LayoutNd<f32>, source, pivots, cfg))
                .map_err(core_error_to_py)?;
            let obj = Py::new(py, PyLayoutNd::from_f32_nd(l))?
                .into_bound(py)
                .into_any();
            Ok((obj, PyPivotMdsReport::from_core(r)))
        }
        (PyTargetKind::Manifold2d, _) => Err(unsupported_operation_err(
            "PivotMds does not support TargetKind.Manifold2d",
        )),
    }
}
