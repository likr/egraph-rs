//! Row-major spectral embedding coordinates (`SpectralCoords`) bindings.

use egraph::core::{Graph, Layout2d, LayoutNd};
use egraph::linalg::{
    EigenResult, SpectralCoords, SpectralCoordsConfig, smallest_sym_laplacian_eigenpairs,
};
use numpy::ndarray::Array2;
use numpy::{PyArray1, PyArray2};
use pyo3::exceptions::{PyIndexError, PyTypeError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyMapping};

use crate::array_extract::{extract_f64_1d, extract_f64_2d};
use crate::csr_graph::PyGraph;
use crate::errors::{
    core_error_to_py, dimension_mismatch_err, invalid_input_err, non_finite_value_err,
};
use crate::ffi_convert::{ScalarDtype, StrictUsize, is_non_sequence_container};
use crate::layout_buffers::PyLayout2d;
use crate::layout_nd::PyLayoutNd;

use super::spectral_coords_types::{PySpectralCoordsConfig, PySpectralCoordsReport};

fn extract_eigen_components(
    eigen: &Bound<'_, PyAny>,
    apply_deg_inv_sqrt: bool,
) -> PyResult<EigenResult> {
    let (lambdas_obj, vectors_obj, inv_obj): (
        Bound<'_, PyAny>,
        Bound<'_, PyAny>,
        Option<Bound<'_, PyAny>>,
    ) = if let Ok(dict) = eigen.cast::<PyDict>() {
        let l = dict
            .get_item("lambdas")?
            .ok_or_else(|| PyTypeError::new_err("eigen dict must contain 'lambdas'"))?;
        let v = dict
            .get_item("vectors")?
            .ok_or_else(|| PyTypeError::new_err("eigen dict must contain 'vectors'"))?;
        let inv = dict.get_item("inv_sqrt_deg")?;
        (l, v, inv)
    } else if eigen.cast::<PyMapping>().is_ok() {
        let l = eigen
            .get_item("lambdas")
            .map_err(|_| PyTypeError::new_err("eigen mapping must contain 'lambdas'"))?;
        let v = eigen
            .get_item("vectors")
            .map_err(|_| PyTypeError::new_err("eigen mapping must contain 'vectors'"))?;
        let inv = eigen.get_item("inv_sqrt_deg").ok();
        (l, v, inv)
    } else if eigen.hasattr("lambdas")? && eigen.hasattr("vectors")? {
        let l = eigen.getattr("lambdas")?;
        let v = eigen.getattr("vectors")?;
        let inv = if eigen.hasattr("inv_sqrt_deg")? {
            let attr = eigen.getattr("inv_sqrt_deg")?;
            if attr.is_none() { None } else { Some(attr) }
        } else {
            None
        };
        (l, v, inv)
    } else {
        if is_non_sequence_container(eigen) {
            return Err(PyTypeError::new_err(
                "eigen must be a tuple (lambdas, vectors[, inv_sqrt_deg[, used_dense]]), mapping, or object with lambdas/vectors",
            ));
        }
        let items: Vec<Bound<'_, PyAny>> = eigen
            .try_iter()
            .map_err(|_| {
                PyTypeError::new_err(
                    "eigen must be a tuple (lambdas, vectors[, inv_sqrt_deg[, used_dense]]), mapping, or object with lambdas/vectors",
                )
            })?
            .collect::<PyResult<Vec<_>>>()?;
        match items.len() {
            2 => (items[0].clone(), items[1].clone(), None),
            3 | 4 => {
                let inv = if items[2].is_none() {
                    None
                } else {
                    Some(items[2].clone())
                };
                (items[0].clone(), items[1].clone(), inv)
            }
            n => {
                return Err(PyTypeError::new_err(format!(
                    "eigen sequence must have 2, 3, or 4 elements (lambdas, vectors[, inv_sqrt_deg[, used_dense]]), got {n}"
                )));
            }
        }
    };

    let lambdas = extract_f64_1d(&lambdas_obj, "lambdas")?;
    let (vectors, num_nodes, num_modes) = extract_f64_2d(&vectors_obj, "vectors")?;
    let inv_sqrt_deg = match inv_obj {
        Some(obj) if !obj.is_none() => extract_f64_1d(&obj, "inv_sqrt_deg")?,
        _ => {
            if apply_deg_inv_sqrt {
                return Err(invalid_input_err(
                    "inv_sqrt_deg is required when apply_deg_inv_sqrt=True; pass (lambdas, vectors, inv_sqrt_deg) or set apply_deg_inv_sqrt=False",
                ));
            }
            vec![1.0; num_nodes]
        }
    };

    let empty =
        Graph::<()>::from_unweighted_edges(0, &[], false, false).map_err(core_error_to_py)?;
    let mut eig =
        smallest_sym_laplacian_eigenpairs(&empty, 1, 1e-6, 1, 42).map_err(core_error_to_py)?;
    eig.lambdas = lambdas;
    eig.vectors = vectors;
    eig.inv_sqrt_deg = inv_sqrt_deg;
    eig.num_nodes = num_nodes;
    eig.num_modes = num_modes;
    Ok(eig)
}

/// Row-major spectral embedding coordinates constructed from `L_sym` eigenpairs.
#[pyclass(
    name = "SpectralCoords",
    module = "egraph._core",
    frozen,
    from_py_object
)]
#[derive(Debug, Clone)]
pub struct PySpectralCoords {
    inner: SpectralCoords,
}

#[pymethods]
impl PySpectralCoords {
    /// Build filtered spectral coordinates from precomputed `eigen` pairs and optional `graph` and `config`.
    #[staticmethod]
    #[pyo3(
        signature = (eigen, graph = None, config = None),
        text_signature = "(eigen, graph=None, config=None)"
    )]
    fn from_eigenpairs(
        py: Python<'_>,
        eigen: &Bound<'_, PyAny>,
        graph: Option<&PyGraph>,
        config: Option<&PySpectralCoordsConfig>,
    ) -> PyResult<Self> {
        let cfg = config.map_or_else(SpectralCoordsConfig::default, |c| c.inner.clone());
        cfg.validate().map_err(core_error_to_py)?;
        let eig = extract_eigen_components(eigen, cfg.apply_deg_inv_sqrt)?;
        let inner = match graph {
            Some(py_g) => {
                let g = py_g.inner();
                py.detach(|| SpectralCoords::from_eigenpairs(&eig, Some(&*g), &cfg))
            }
            None => py.detach(|| SpectralCoords::from_eigenpairs(&eig, None::<&Graph<()>>, &cfg)),
        }
        .map_err(core_error_to_py)?;
        Ok(Self { inner })
    }

    /// Spectral coordinate matrix of shape `(num_nodes, dim)` as a `float64` NumPy array.
    #[getter]
    fn coords<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let arr = Array2::from_shape_vec(
            (self.inner.num_nodes, self.inner.dim),
            self.inner.coords.clone(),
        )
        .map_err(|e| dimension_mismatch_err(e.to_string()))?;
        Ok(PyArray2::from_owned_array(py, arr))
    }

    /// Number of vertices.
    #[getter]
    fn num_nodes(&self) -> usize {
        self.inner.num_nodes
    }

    /// Embedding dimensionality (`used_modes`).
    #[getter]
    fn dim(&self) -> usize {
        self.inner.dim
    }

    /// Construction diagnostics and filter metadata (`SpectralCoordsReport`).
    #[getter]
    fn report(&self) -> PySpectralCoordsReport {
        PySpectralCoordsReport {
            inner: self.inner.report.clone(),
        }
    }

    /// Return the 1D coordinate row of length `dim` for vertex `i`.
    #[pyo3(signature = (i), text_signature = "($self, i)")]
    fn row<'py>(&self, py: Python<'py>, i: StrictUsize) -> PyResult<Bound<'py, PyArray1<f64>>> {
        if i.0 >= self.inner.num_nodes {
            return Err(PyIndexError::new_err(format!(
                "vertex index {} out of bounds for num_nodes={}",
                i.0, self.inner.num_nodes
            )));
        }
        Ok(PyArray1::from_slice(py, self.inner.row(i.0)))
    }

    /// Return the squared Euclidean spectral distance `||z_u - z_v||_2^2`.
    #[pyo3(signature = (u, v), text_signature = "($self, u, v)")]
    fn squared_distance(&self, u: StrictUsize, v: StrictUsize) -> PyResult<f64> {
        let n = self.inner.num_nodes;
        if u.0 >= n || v.0 >= n {
            return Err(PyIndexError::new_err(format!(
                "vertex indices ({}, {}) out of bounds for num_nodes={n}",
                u.0, v.0
            )));
        }
        Ok(self.inner.squared_distance(u.0, v.0))
    }

    /// Return the Euclidean spectral distance `||z_u - z_v||_2`.
    #[pyo3(signature = (u, v), text_signature = "($self, u, v)")]
    fn distance(&self, u: StrictUsize, v: StrictUsize) -> PyResult<f64> {
        let n = self.inner.num_nodes;
        if u.0 >= n || v.0 >= n {
            return Err(PyIndexError::new_err(format!(
                "vertex indices ({}, {}) out of bounds for num_nodes={n}",
                u.0, v.0
            )));
        }
        Ok(self.inner.distance(u.0, v.0))
    }

    /// Convert the leading 2 spectral modes (zero-padded if `dim < 2`) into a `Layout2d`.
    #[pyo3(signature = (dtype = None), text_signature = "($self, dtype=None)")]
    fn to_layout_2d(&self, dtype: Option<ScalarDtype>) -> PyResult<PyLayout2d> {
        let dtype = dtype.unwrap_or(ScalarDtype::F64);
        let (n, dim) = (self.inner.num_nodes, self.inner.dim);
        match dtype {
            ScalarDtype::F64 => {
                let mut x = vec![0.0_f64; n];
                let mut y = vec![0.0_f64; n];
                for i in 0..n {
                    if dim >= 1 {
                        x[i] = self.inner.coords[i * dim];
                    }
                    if dim >= 2 {
                        y[i] = self.inner.coords[i * dim + 1];
                    }
                }
                let layout = Layout2d::from_xy(x, y).map_err(core_error_to_py)?;
                Ok(PyLayout2d::from_f64_layout(&layout))
            }
            ScalarDtype::F32 => {
                let mut x = vec![0.0_f32; n];
                let mut y = vec![0.0_f32; n];
                for i in 0..n {
                    if dim >= 1 {
                        let vx = self.inner.coords[i * dim] as f32;
                        if !vx.is_finite() {
                            return Err(non_finite_value_err(
                                "SpectralCoords.to_layout_2d(float32) overflowed",
                            ));
                        }
                        x[i] = vx;
                    }
                    if dim >= 2 {
                        let vy = self.inner.coords[i * dim + 1] as f32;
                        if !vy.is_finite() {
                            return Err(non_finite_value_err(
                                "SpectralCoords.to_layout_2d(float32) overflowed",
                            ));
                        }
                        y[i] = vy;
                    }
                }
                let layout = Layout2d::from_xy(x, y).map_err(core_error_to_py)?;
                Ok(PyLayout2d::from_f32_layout(&layout))
            }
        }
    }

    /// Convert all `dim` spectral modes into a `LayoutNd` (`dim >= 1`).
    #[pyo3(signature = (dtype = None), text_signature = "($self, dtype=None)")]
    fn to_layout_nd(&self, dtype: Option<ScalarDtype>) -> PyResult<PyLayoutNd> {
        let dtype = dtype.unwrap_or(ScalarDtype::F64);
        let (n, dim) = (self.inner.num_nodes, self.inner.dim);
        if dim == 0 {
            return Err(invalid_input_err(
                "SpectralCoords.to_layout_nd requires dim >= 1",
            ));
        }
        match dtype {
            ScalarDtype::F64 => {
                let nd = LayoutNd::from_flat_vec(n, dim, self.inner.coords.clone())
                    .map_err(core_error_to_py)?;
                Ok(PyLayoutNd::from_f64_nd(nd))
            }
            ScalarDtype::F32 => {
                let mut flat = Vec::with_capacity(self.inner.coords.len());
                for &v in &self.inner.coords {
                    let vf = v as f32;
                    if !vf.is_finite() {
                        return Err(non_finite_value_err(
                            "SpectralCoords.to_layout_nd(float32) overflowed",
                        ));
                    }
                    flat.push(vf);
                }
                let nd = LayoutNd::from_flat_vec(n, dim, flat).map_err(core_error_to_py)?;
                Ok(PyLayoutNd::from_f32_nd(nd))
            }
        }
    }

    fn __len__(&self) -> usize {
        self.inner.num_nodes
    }

    fn __repr__(&self) -> String {
        format!(
            "SpectralCoords(num_nodes={}, dim={}, applied_scale={:.6})",
            self.inner.num_nodes, self.inner.dim, self.inner.report.applied_scale
        )
    }
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PySpectralCoords>()?;
    Ok(())
}
