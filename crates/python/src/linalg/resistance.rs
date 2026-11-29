//! Effective edge resistance and Foster diagnostics bindings.

use egraph::linalg::{
    AmgPcgConfig, EffectiveResistanceConfig, EffectiveResistanceResult,
    compute_effective_resistances as linalg_compute_effective_resistances,
};
use numpy::PyArray1;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::csr_graph::PyGraph;
use crate::ffi_convert::{StrictF64, StrictU64, StrictUsize, core_error_to_py};

/// Effective edge resistances and Foster's theorem diagnostics for canonical simple undirected edges.
#[pyclass(
    name = "EffectiveResistanceResult",
    module = "egraph._core",
    from_py_object
)]
#[derive(Clone)]
pub struct PyEffectiveResistanceResult {
    inner: EffectiveResistanceResult,
}

#[pymethods]
impl PyEffectiveResistanceResult {
    /// Number of vertices in the graph.
    #[getter]
    fn num_nodes(&self) -> usize {
        self.inner.num_nodes
    }

    /// Number of canonical undirected simple edges (`u < v`).
    #[getter]
    fn num_edges(&self) -> usize {
        self.inner.num_edges
    }

    /// Number of connected components (including isolated vertices).
    #[getter]
    fn num_components(&self) -> usize {
        self.inner.num_components
    }

    /// Observed Foster sum `sum_e w_e * R_e`.
    #[getter]
    fn foster_sum(&self) -> f64 {
        self.inner.foster_sum
    }

    /// Exact theoretical Foster sum `num_nodes - num_components`.
    #[getter]
    fn expected_foster(&self) -> f64 {
        self.inner.expected_foster
    }

    /// Relative Foster error `|foster_sum - expected_foster| / max(1, expected_foster)`.
    #[getter]
    fn foster_rel_err(&self) -> f64 {
        self.inner.foster_rel_err
    }

    /// Whether the exact dense pseudoinverse solver path was used.
    #[getter]
    fn used_exact(&self) -> bool {
        self.inner.used_exact
    }

    /// Total AMG-PCG iterations executed across all JL RHS columns.
    #[getter]
    fn amg_total_iterations(&self) -> usize {
        self.inner.amg_total_iterations
    }

    /// Maximum relative residual across all JL RHS columns.
    #[getter]
    fn amg_max_relative_residual(&self) -> f64 {
        self.inner.amg_max_relative_residual
    }

    /// Whether every JL PCG column converged within tolerance.
    #[getter]
    fn amg_all_converged(&self) -> bool {
        self.inner.amg_all_converged
    }

    /// Return a `uint32` NumPy copy of canonical edge source endpoints `u < v`.
    fn edge_u<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<u32>> {
        PyArray1::from_slice(py, &self.inner.edge_u)
    }

    /// Return a `uint32` NumPy copy of canonical edge target endpoints `v > u`.
    fn edge_v<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<u32>> {
        PyArray1::from_slice(py, &self.inner.edge_v)
    }

    /// Return a `float64` NumPy copy of canonical edge lengths `l_e`.
    fn edge_lengths<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.edge_lengths)
    }

    /// Return a `float64` NumPy copy of canonical edge conductances `w_e = 1 / l_e`.
    fn conductances<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.conductances)
    }

    /// Return a `float64` NumPy copy of effective resistances `R_e`.
    fn effective_resistances<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.effective_resistances)
    }

    /// Return scalar Foster and solver diagnostics as a Python dictionary.
    fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let dict = PyDict::new(py);
        dict.set_item("num_nodes", self.inner.num_nodes)?;
        dict.set_item("num_edges", self.inner.num_edges)?;
        dict.set_item("num_components", self.inner.num_components)?;
        dict.set_item("foster_sum", self.inner.foster_sum)?;
        dict.set_item("expected_foster", self.inner.expected_foster)?;
        dict.set_item("foster_rel_err", self.inner.foster_rel_err)?;
        dict.set_item("used_exact", self.inner.used_exact)?;
        dict.set_item("amg_total_iterations", self.inner.amg_total_iterations)?;
        dict.set_item(
            "amg_max_relative_residual",
            self.inner.amg_max_relative_residual,
        )?;
        dict.set_item("amg_all_converged", self.inner.amg_all_converged)?;
        Ok(dict.unbind())
    }

    /// Return `num_edges`.
    fn __len__(&self) -> usize {
        self.inner.num_edges
    }

    /// Return a concise string representation of the `EffectiveResistanceResult`.
    fn __repr__(&self) -> String {
        format!(
            "EffectiveResistanceResult(num_nodes={}, num_edges={}, num_components={}, foster_rel_err={:.3e}, used_exact={})",
            self.inner.num_nodes,
            self.inner.num_edges,
            self.inner.num_components,
            self.inner.foster_rel_err,
            if self.inner.used_exact {
                "True"
            } else {
                "False"
            },
        )
    }
}

/// Compute effective edge resistances and Foster's theorem diagnostics via exact pseudoinverse
/// (for small graphs) or Spielman-Srivastava JL projection solved with `AmgPcgSolver`.
///
/// Releases the Python GIL during computation.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(
    signature = (
        graph,
        *,
        jl_dim = StrictUsize(EffectiveResistanceConfig::default().jl_dim),
        seed = StrictU64(EffectiveResistanceConfig::default().seed),
        weights_are_lengths = EffectiveResistanceConfig::default().weights_are_lengths,
        exact = EffectiveResistanceConfig::default().exact,
        exact_max_nodes = StrictUsize(EffectiveResistanceConfig::default().exact_max_nodes),
        eig_eps = StrictF64(EffectiveResistanceConfig::default().eig_eps),
        rel_tol = StrictF64(AmgPcgConfig::default().rel_tol),
        max_iterations = StrictUsize(AmgPcgConfig::default().max_iterations),
        max_exact_nodes = StrictUsize(EffectiveResistanceConfig::default().max_exact_nodes),
        exact_jacobi_max_sweeps = StrictUsize(EffectiveResistanceConfig::default().exact_jacobi_max_sweeps),
        exact_jacobi_tol = StrictF64(EffectiveResistanceConfig::default().exact_jacobi_tol),
        link_resistance_eps = StrictF64(EffectiveResistanceConfig::default().link_resistance_eps),
    ),
    text_signature = "(graph, *, jl_dim=128, seed=42, weights_are_lengths=True, exact=None, exact_max_nodes=256, eig_eps=1e-12, rel_tol=1e-8, max_iterations=500, max_exact_nodes=512, exact_jacobi_max_sweeps=120, exact_jacobi_tol=1e-12, link_resistance_eps=1e-15)"
)]
fn compute_effective_resistances(
    py: Python<'_>,
    graph: &PyGraph,
    jl_dim: StrictUsize,
    seed: StrictU64,
    weights_are_lengths: bool,
    exact: Option<bool>,
    exact_max_nodes: StrictUsize,
    eig_eps: StrictF64,
    rel_tol: StrictF64,
    max_iterations: StrictUsize,
    max_exact_nodes: StrictUsize,
    exact_jacobi_max_sweeps: StrictUsize,
    exact_jacobi_tol: StrictF64,
    link_resistance_eps: StrictF64,
) -> PyResult<PyEffectiveResistanceResult> {
    let amg_cfg = AmgPcgConfig::new()
        .with_rel_tol(rel_tol.0)
        .with_max_iterations(max_iterations.0)
        .with_eig_eps(eig_eps.0)
        .with_seed(seed.0);
    let cfg = EffectiveResistanceConfig::new()
        .with_jl_dim(jl_dim.0)
        .with_seed(seed.0)
        .with_weights_are_lengths(weights_are_lengths)
        .with_exact(exact)
        .with_exact_max_nodes(exact_max_nodes.0)
        .with_eig_eps(eig_eps.0)
        .with_amg_config(amg_cfg)
        .with_max_exact_nodes(max_exact_nodes.0)
        .with_exact_jacobi_max_sweeps(exact_jacobi_max_sweeps.0)
        .with_exact_jacobi_tol(exact_jacobi_tol.0)
        .with_link_resistance_eps(link_resistance_eps.0);
    cfg.validate().map_err(core_error_to_py)?;
    let g = graph.inner();
    let res = py
        .detach(|| linalg_compute_effective_resistances(&*g, &cfg))
        .map_err(core_error_to_py)?;
    Ok(PyEffectiveResistanceResult { inner: res })
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyEffectiveResistanceResult>()?;
    m.add_function(wrap_pyfunction!(compute_effective_resistances, m)?)?;
    Ok(())
}
